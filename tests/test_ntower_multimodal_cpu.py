# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""CPU contract suite for N-tower synthetic modalities, multi-audio chunks, & cross-plugin isolation."""

from __future__ import annotations

import pytest
import torch
from torch import nn

import omnispeed
from omnispeed.backbones._decode_graph_plan import compile_decode_plan
from omnispeed.backbones._mm_streams import MediaStream, StreamMeta, prepare_mm_lm_inputs
from omnispeed.backbones._qwen_mm_common import EncodedTowerInput, assemble_multimodal_llm_v0
from omnispeed.backbones.spec import (
    ModelSpec,
    add_decoder_layer_specs,
    add_encoder_layer_specs,
    locate_backbone_module,
    make_b1_modality_map,
)
from omnispeed.backbones.tiny_llm import TinyLLM, TinyLLMConfig
from omnispeed.compressors import (
    AttnMassProbe,
    LowRankFFNReplace,
    ShortVSkip,
    TokenSelectPruner,
)
from omnispeed.core import (
    AttnScoreQuery,
    BackendCapabilityError,
    ComponentSpec,
    ConfigValidationError,
    ENC_ATTN_MASS,
    ENC_ATTN_NODIAG,
    ENC_ATTN_VMASS,
    INFER_ALL,
    MediaGeometry,
    Modality,
    ModalityMap,
    PREFILL_ONLY,
    Region,
    SiteBinding,
    SiteContext,
    Skip,
    TokenPrune,
    TowerSpec,
    VIT_ATTN_MASS,
    VIT_ATTN_NODIAG,
    VIT_ATTN_VMASS,
    allocate_modality_budget,
)
from omnispeed.core.modality import (
    TAG_AUDIO,
    TAG_PAD,
    TAG_POST_AUDIO_TEXT,
    TAG_POST_VIS_AND_MEDIA,
    TAG_POST_VIS_TEXT,
    TAG_SYSTEM,
    TAG_TEXT,
    TAG_VIDEO,
    TAG_VISION,
    _modality_registry_scope,
    canonical_scope,
    is_non_decode_scope,
)
from omnispeed.core.regions import (
    decode_query_scope_matches,
    kv_tags_to_scope_mask_2d,
    region_overlap_2d,
    scope_atoms,
    scopes_overlap,
)
from omnispeed.core.state import RequestState


def test_n_tower_synthetic_pointcloud_and_shared_token_id_isolation() -> None:
    """Prove 3-tower (`vision` + `pointcloud` + `llm`) extensibility with 0 core edits, B2 single-media owner, & B7 shared token_id."""
    with _modality_registry_scope():
        mod_pc = omnispeed.register_modality("pointcloud")
        # 1. Generic locate_backbone_module resolves arbitrary component names (`pointcloud`, `projector_pointcloud`):
        sites: dict = {}
        projs: dict = {}
        add_encoder_layer_specs(sites, projs, component="pointcloud", depth=1, merge_unit=1, num_heads=2, head_dim=8, inter_size=32)
        from omnispeed.core.types import SiteSpec

        sites["projector_pointcloud"] = SiteSpec("projector_pointcloud", "projector_pointcloud", None, "projector", "stateless", 1, ("pre", "post"))
        add_decoder_layer_specs(sites, projs, num_layers=1, num_heads=2, num_kv_heads=2, head_dim=8, inter_size=32)
        spec = ModelSpec(
            model_type="synthetic_pc",
            components={
                "pointcloud": ComponentSpec("pointcloud", 1, is_frontend=True, stream_group="pc_pipe", stream_order=0),
                "projector_pointcloud": ComponentSpec("projector_pointcloud", 1, is_frontend=True, stream_group="pc_pipe", stream_order=1),
                "llm": ComponentSpec("llm", 1),
            },
            sites=sites,
            projections=projs,
            layer_state_types=("token_kv_cache",),
            towers=(TowerSpec("pointcloud", "pointcloud", "projector_pointcloud", ("pointcloud",)),),
        )
        pc_blk = nn.Module()
        pc_blk.attn = nn.Linear(16, 16)
        pc_blk.mlp = nn.Linear(16, 16)
        pc_proj = nn.Module()
        pc_proj.fc1 = nn.Linear(16, 16)
        pc_proj.fc2 = nn.Linear(16, 16)
        assert locate_backbone_module(spec, "pointcloud.layer.0.attn", layer_lists={"pointcloud": [pc_blk]}) is pc_blk.attn
        assert locate_backbone_module(spec, "pointcloud.layer.0.ffn", layer_lists={"pointcloud": [pc_blk]}) is pc_blk.mlp
        assert locate_backbone_module(spec, "projector_pointcloud", role="fc1", heads={"projector_pointcloud": pc_proj}) is pc_proj.fc1

        # 2. B2 + B7: B=2 heterogeneous batch ([pure text], [vision + pointcloud sharing SAME placeholder token_id=999]) with 1D coords!
        bsz, l0, h_dim = 2, 6, 8
        # Sample 0: 4 text tokens + 2 right-pad; Sample 1: 1 text + 2 vision(999) + 2 pointcloud(999) + 1 text:
        input_ids = torch.tensor([[1, 2, 3, 4, 0, 0], [5, 999, 999, 999, 999, 6]], dtype=torch.int64)
        q_valid = torch.tensor([[True, True, True, True, False, False], [True, True, True, True, True, True]])
        inputs_embeds = torch.zeros((bsz, l0, h_dim), dtype=torch.float32)
        pos_1d = torch.arange(l0, dtype=torch.int64)[None, :].expand(bsz, -1)
        req = RequestState(phase="prefill")

        vis_h = torch.full((2, h_dim), 2.0)
        pc_h = torch.full((2, h_dim), 7.0)
        vis_pmap = make_b1_modality_map(
            domain="projector", version=0, layout="packed_1d", num_tokens=2, device=torch.device("cpu"),
            media_id=torch.tensor([0, 0]), modality=torch.full((2,), int(Modality.VISION), dtype=torch.int8),
            protected=torch.zeros(2, dtype=torch.bool), native_coords=torch.tensor([[1, 2]]),
            host_protected_count=0, host_modality_counts={Modality.VISION: 2},
            host_unprotected_modality_counts={Modality.VISION: 2}, host_media_counts=None,
            chunk_id=torch.tensor([0, 1]), host_chunk_counts=(1, 1),
        )
        pc_pmap = make_b1_modality_map(
            domain="projector_pointcloud", version=0, layout="packed_1d", num_tokens=2, device=torch.device("cpu"),
            media_id=torch.tensor([1, 1]), modality=torch.full((2,), int(mod_pc), dtype=torch.int8),
            protected=torch.zeros(2, dtype=torch.bool), native_coords=torch.tensor([[3, 4]]),
            host_protected_count=0, host_modality_counts={mod_pc: 2},
            host_unprotected_modality_counts={mod_pc: 2}, host_media_counts=None,
            chunk_id=torch.tensor([0, 1]), host_chunk_counts=(1, 1),
        )
        # Register dummy `input_ids(v0)` and `projector*` domains so lineage edges compose cleanly:
        req.register_domain(
            ModalityMap(
                domain="input_ids", version=0, layout="padded_3d", batch_size=2, seq_len=6,
                sample_id=torch.tensor([0]*6 + [1]*6), media_id=torch.full((12,), -1),
                chunk_id=torch.zeros(12, dtype=torch.int64),
                modality=torch.tensor([1, 1, 1, 1, 0, 0, 1, 2, 2, int(mod_pc), int(mod_pc), 1], dtype=torch.int8),
                valid_mask=q_valid.reshape(-1), protected=torch.zeros(12, dtype=torch.bool),
                native_coords=pos_1d.reshape(1, 12), mass=torch.ones(12),
                host_valid_count=10, host_protected_count=6,
            )
        )
        req.register_domain(vis_pmap)
        req.register_domain(pc_pmap)

        t_vis = EncodedTowerInput(
            modality=Modality.VISION, token_id=999, vis_domain="projector", proj_domain="projector",
            merge_unit=1, media_id_offset=0, media_group_counts=(2,), media_owner_samples=(1,),
            sample_orig_counts=(0, 2), sample_sup_counts=(0, 0), media_prot_counts=None,
            orig_slots=torch.tensor([7, 8]), orig_media_id_global=torch.tensor([0, 0]),
            orig_chunk_id=torch.tensor([0, 1]), grp_media_id_local=torch.tensor([0, 0]),
            grp_local_offset=torch.tensor([0, 1]), proj_hidden=vis_h, proj_map=vis_pmap,
        )
        t_pc = EncodedTowerInput(
            modality=mod_pc, token_id=999, vis_domain="projector_pointcloud", proj_domain="projector_pointcloud",
            merge_unit=1, media_id_offset=1, media_group_counts=(2,), media_owner_samples=(1,),
            sample_orig_counts=(0, 2), sample_sup_counts=(0, 0), media_prot_counts=None,
            orig_slots=torch.tensor([9, 10]), orig_media_id_global=torch.tensor([1, 1]),
            orig_chunk_id=torch.tensor([0, 1]), grp_media_id_local=torch.tensor([0, 0]),
            grp_local_offset=torch.tensor([0, 1]), proj_hidden=pc_h, proj_map=pc_pmap,
        )
        is_txt = q_valid.reshape(-1).clone()
        is_txt[[7, 8, 9, 10]] = False
        lm_emb, lm_pos, _, _ = assemble_multimodal_llm_v0(
            req_state=req, input_ids=input_ids, inputs_embeds=inputs_embeds, mrope_0=pos_1d,
            cache_position=torch.arange(l0), flat_valid=q_valid.reshape(-1), is_txt_flat=is_txt,
            sample_id_flat=torch.tensor([0]*6 + [1]*6), pad_side="right",
            sample_valid_cnts=(4, 6), towers=(t_vis, t_pc),
        )
        # B7: shared token_id=999 did NOT overwrite each other; 1D coords preserved:
        assert lm_pos.shape == (2, 6)
        assert torch.allclose(lm_emb[1, 1:3], vis_h)
        assert torch.allclose(lm_emb[1, 3:5], pc_h)
        # B2: single-media ownership routed cleanly to sample 1 (sample 0 stays pure text of len 4):
        llm_m = req.current_map("llm")
        assert llm_m.host_sample_valid_counts == (4, 6)
        assert llm_m.count(Modality.VISION, sample=0) == 0 and llm_m.count(Modality.VISION, sample=1) == 2
        assert llm_m.count(mod_pc, sample=0) == 0 and llm_m.count(mod_pc, sample=1) == 2

        # 3. End-to-end `prepare_mm_lm_inputs` N-stream template with MediaGeometry.extras:
        req2 = RequestState(phase="prefill")
        dummy_rt = type("_DummyRT", (), {"notify_hot_path_enter": lambda self: None})()
        input_ids2 = torch.tensor([[1, 100, 100, 200, 200, 2]], dtype=torch.int64)
        emb2 = torch.zeros((1, 6, h_dim), dtype=torch.float32)
        mrope2 = torch.arange(6, dtype=torch.int64).view(1, 1, 6).expand(3, 1, 6).clone()

        def _make_stream(name: str, mod_c: omnispeed.Modality | omnispeed.ModalityId, tok_id: int, fill_v: float, dom: str, pdom: str) -> MediaStream:
            def _prep(s_cnts: tuple[int, ...], m_off: int, _slots: torch.Tensor) -> StreamMeta:
                g = sum(s_cnts)
                return StreamMeta(
                    merge_unit=1, total_groups=g, media_group_counts=(g,), media_owner_samples=(0,),
                    grp_media_id_local=torch.zeros(g, dtype=torch.int64), grp_local_offset=torch.arange(g),
                    group_media_id=torch.full((g,), m_off, dtype=torch.int64),
                    group_chunk_id=torch.arange(g, dtype=torch.int64),
                )

            def _enc(sm: StreamMeta, coords: torch.Tensor, _gp: torch.Tensor | None, _pc: int, _mp: tuple[int, ...] | None) -> tuple[torch.Tensor, ModalityMap]:
                pm = make_b1_modality_map(
                    domain=pdom, version=0, layout="packed_1d", num_tokens=sm.total_groups, device=torch.device("cpu"),
                    media_id=sm.group_media_id, modality=torch.full((sm.total_groups,), int(mod_c), dtype=torch.int8),
                    protected=torch.zeros(sm.total_groups, dtype=torch.bool), native_coords=coords,
                    host_protected_count=0, host_modality_counts={mod_c: sm.total_groups},
                    host_unprotected_modality_counts={mod_c: sm.total_groups}, host_media_counts=sm.media_group_counts,
                    chunk_id=sm.group_chunk_id,
                )
                req2.register_domain(pm)
                return torch.full((sm.total_groups, h_dim), fill_v), pm

            return MediaStream(name, mod_c, tok_id, dom, pdom, _prep, _enc)

        s_vis = _make_stream("vision", Modality.VISION, 100, 3.0, "projector", "projector")
        s_pc = _make_stream("pointcloud", mod_pc, 200, 9.0, "projector_pointcloud", "projector_pointcloud")
        out_emb, _, _, _ = prepare_mm_lm_inputs(
            streams=[s_vis, s_pc], input_ids=input_ids2, inputs_embeds=emb2, mrope_0=mrope2,
            cache_position=torch.arange(6), req_state=req2, runtime=dummy_rt,
            parsed_pad=(None, "right", (6,), False),
            build_geometry_fn=lambda ms, offs: MediaGeometry(extras=(("pc_counts", ms["pointcloud"].media_group_counts), ("pc_offset", (offs["pointcloud"],)))),
        )
        assert torch.allclose(out_emb[0, 1:3], torch.full((2, h_dim), 3.0))
        assert torch.allclose(out_emb[0, 3:5], torch.full((2, h_dim), 9.0))
        assert req2.media_geometry is not None and req2.media_geometry.get("pc_counts") == (2,)
        assert req2.media_geometry.get("pc_offset") == (1,)

    # 3. Verify all 7 multimodal backbones consistently declare `ModelSpec.towers` and `is_frontend=True`:
    from omnispeed.backbones import llava_ov, qwen25_omni, qwen25_vl, qwen35, qwen3_omni_moe, qwen3_vl, qwen3_vl_moe

    base_txt = {"num_hidden_layers": 2, "hidden_size": 64, "intermediate_size": 128, "num_attention_heads": 4, "num_key_value_heads": 2}
    vis_c = {"depth": 2, "hidden_size": 32, "intermediate_size": 64, "num_heads": 4, "spatial_merge_size": 2}
    aud_c = {"encoder_layers": 2, "d_model": 32, "encoder_ffn_dim": 64, "encoder_attention_heads": 4}
    for mod_b, cfg_b, exp_towers in (
        (qwen25_vl, {"model_type": "qwen2_5_vl", "text_config": base_txt, "vision_config": vis_c}, ("vision",)),
        (qwen3_vl, {"model_type": "qwen3_vl", "text_config": base_txt, "vision_config": vis_c}, ("vision",)),
        (qwen3_vl_moe, {"model_type": "qwen3_vl_moe", "text_config": {**base_txt, "num_experts": 4, "moe_intermediate_size": 64}, "vision_config": vis_c}, ("vision",)),
        (qwen35, {"model_type": "qwen3_5", "text_config": base_txt, "vision_config": vis_c}, ("vision",)),
        (llava_ov, {"model_type": "llava", **base_txt, "mm_hidden_size": 32, "vision_config": {"num_hidden_layers": 4, "hidden_size": 32, "num_attention_heads": 4, "intermediate_size": 64}}, ("vision",)),
        (qwen25_omni, {"model_type": "qwen2_5_omni", "thinker_config": {"text_config": base_txt, "vision_config": vis_c, "audio_config": aud_c}}, ("vision", "audio")),
        (qwen3_omni_moe, {"model_type": "qwen3_omni_moe", "thinker_config": {"text_config": {**base_txt, "num_experts": 4, "moe_intermediate_size": 64}, "vision_config": vis_c, "audio_config": aud_c}}, ("vision", "audio")),
    ):
        sp = mod_b.build_spec(cfg_b)
        assert tuple(t.name for t in sp.towers) == exp_towers, f"{mod_b.__name__}: {sp.towers}"
        for tw in sp.towers:
            assert sp.components[tw.encoder_component].is_frontend is True
            if tw.projector_component is not None:
                assert sp.components[tw.projector_component].is_frontend is True



def test_water_filling_multi_audio_compose_path_loop_pad_and_moe_bind() -> None:
    """Invariants for box-constrained water-filling, multi-audio chunks, compose_path rep_old, LoopCache padding, & MoE bind."""
    import yaml
    from omnispeed.backbones.spec import make_b1_modality_map
    from omnispeed.compressors.prune.basic import TokenSelectPruner
    from omnispeed.core import (
        BackendCapabilityError,
        Compressor,
        ConfigValidationError,
        IndexSelection,
        LayoutGraph,
        Modality,
        Region,
        RequestState,
        SiteBinding,
        SiteContext,
        Skip,
        TokenPrune,
    )
    from omnispeed.core._loop_cache import LoopCacheManager
    from omnispeed.core.compressor import SingleSitePruner, allocate_modality_budget
    from omnispeed.core.layout import LayoutDelta
    from omnispeed.recipe import dump_recipe
    from omnispeed.backbones.tiny_llm import TinyLLM, TinyLLMConfig

    # 1. Exact box-constrained water-filling allocator (GPT-6-Astra & Neon 3-modality counterexamples):
    a1 = allocate_modality_budget(
        [(Modality.VISION, 1), (Modality.AUDIO, 1), (Modality.VIDEO, 3)],
        4,
        weights={Modality.VISION: 100.0, Modality.AUDIO: 100.0, Modality.VIDEO: 0.01},
        min_per_modality=1,
    )
    assert sum(a1.values()) == 4 and a1[Modality.VISION] == 1 and a1[Modality.AUDIO] == 1 and a1[Modality.VIDEO] == 2
    a2 = allocate_modality_budget(
        [(Modality.VISION, 10), (Modality.AUDIO, 1), (Modality.VIDEO, 10)],
        4,
        weights={Modality.VISION: 0.01, Modality.AUDIO: 100.0, Modality.VIDEO: 0.01},
        min_per_modality=1,
    )
    assert sum(a2.values()) == 4 and a2[Modality.AUDIO] == 1 and a2[Modality.VISION] >= 1 and a2[Modality.VIDEO] >= 1
    a3 = allocate_modality_budget(
        [(Modality.VISION, 12), (Modality.AUDIO, 2), (Modality.VIDEO, 16)],
        18,
        unit=2,
        weights={Modality.VISION: 0.5, Modality.AUDIO: 100.0, Modality.VIDEO: 0.25},
        min_per_modality=1,
    )
    assert sum(a3.values()) == 18 and all(v % 2 == 0 and v >= 2 for v in a3.values()) and a3[Modality.AUDIO] == 2

    # 2. Multi-audio SingleSitePruner with `host_chunk_media_ids` (fixes a0b774e multi-audio crash):
    from dataclasses import replace as dc_replace

    aud_mmap = make_b1_modality_map(
        domain="audio", version=0, layout="packed_1d", num_tokens=8, device=torch.device("cpu"),
        media_id=torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.int64),
        modality=torch.full((8,), int(Modality.AUDIO), dtype=torch.int8),
        protected=torch.zeros(8, dtype=torch.bool),
        native_coords=torch.arange(8, dtype=torch.int64).unsqueeze(0),
        host_protected_count=0,
        host_modality_counts={Modality.AUDIO: 8},
        host_unprotected_modality_counts={Modality.AUDIO: 8},
        host_media_counts=(4, 4),
        merge_unit=2,
        merge_group_id=torch.tensor([0, 0, 1, 1, 2, 2, 3, 3], dtype=torch.int64),
        chunk_id=torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.int64),
        host_chunk_counts=(4, 4),
        host_chunk_media_ids=(0, 1),
    )
    req_a = RequestState(phase="prefill")
    req_a.register_domain(aud_mmap)
    act_a = TokenSelectPruner(site="audio.layer.0.block", keep_ratio=0.5, min_keep=1, target_modality="audio", timing="pre").on_pre_site(
        SiteContext(
            site="audio.layer.0.block", timing="pre", phase="prefill", call_key=("audio", 0),
            hidden=torch.randn(8, 8), modality_map=aud_mmap, request_state=req_a, compressor_id=1,
        )
    )
    assert isinstance(act_a, TokenPrune) and act_a.keep_indices is not None and int(act_a.keep_indices.numel()) == 4
    assert act_a.media_counts == (2, 2) and act_a.chunk_counts == (2, 2)

    # 3. Mid-encoder `LayoutGraph.compose_path` preserves `rep_old` across identity & Restore edges:
    lg = LayoutGraph()
    m0 = make_b1_modality_map(
        domain="vision", version=0, layout="packed_1d", num_tokens=4, device=torch.device("cpu"),
        media_id=torch.zeros(4, dtype=torch.int64),
        modality=torch.full((4,), int(Modality.VISION), dtype=torch.int8),
        protected=torch.zeros(4, dtype=torch.bool),
        native_coords=torch.arange(4, dtype=torch.int64).unsqueeze(0),
        host_protected_count=0,
        host_modality_counts={Modality.VISION: 4},
        host_unprotected_modality_counts={Modality.VISION: 4},
        host_media_counts=(4,),
    )
    lg.register_map(m0)
    m1, d_m, _ = m0.apply_merge(torch.tensor([0, 0, 1, 1], dtype=torch.int64), None, num_out=2, position_policy="first_source")
    lg.add_edge(d_m, m1)
    m2, d_r, _ = m1.apply_restore(anchor_map=m0, bubble_delta=d_m)
    lg.add_edge(d_r, m2)
    comp_id = lg.compose_path("vision", 0, "vision", 0)
    comp_rt = lg.compose_path("vision", 0, "vision", 2)
    assert comp_id.rep_old is not None and comp_rt.rep_old is not None and int(comp_rt.rep_old.numel()) == 4

    # 4. `SiteBinding.declares_action`, `LoopCacheManager` padding guard, & `Region.experts` Fail-Fast:
    b_sk = SiteBinding(site="llm.layer.0.attn", timing="pre", phases=("prefill",), static_actions=(Skip(Region(target="attn", heads=(0,))),))
    assert b_sk.declares_action("skip") and not b_sk.declares_action("token_prune")
    lc_pad = LoopCacheManager(max_rounds=2)
    p_pref = lc_pad.init_step_positions(2, 4, torch.device("cpu"), valid_mask_2d=torch.tensor([[False, True, True, True], [True, True, True, True]]))
    k_p = torch.randn(2, 2, 4, 4)
    lc_pad.store_and_assemble_round_kv_batched(layer_idx=0, round_idx=0, k_new=k_p, v_new=k_p, active_positions_2d=p_pref)
    p_dec = lc_pad.init_step_positions(2, 1, torch.device("cpu"))
    _, _, _, m_dec, fast_dec = lc_pad.store_and_assemble_round_kv_batched(
        layer_idx=0, round_idx=0, k_new=torch.randn(2, 2, 1, 4), v_new=torch.randn(2, 2, 1, 4), active_positions_2d=p_dec
    )
    assert not fast_dec and not bool(m_dec[0, 0]) and bool(m_dec[0, 1:].all())

    # MoE whole-FFN Skip allowed; Region.experts raises BackendCapabilityError:
    moe_cfg = {
        "model_type": "qwen3_vl_moe",
        "text_config": {
            "num_hidden_layers": 2, "hidden_size": 32, "intermediate_size": 64,
            "moe_intermediate_size": 32, "num_experts": 4, "num_experts_per_tok": 2,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 8,
        },
        "vision_config": {"depth": 2, "hidden_size": 16, "out_hidden_size": 32, "intermediate_size": 32, "num_heads": 2},
    }
    class _MoEFFNSkip(Compressor):
        def bindings(self, spec: Any) -> tuple[SiteBinding, ...]:
            return (SiteBinding(site="llm.layer.0.ffn", timing="pre", phases=("prefill",), static_actions=(Skip(Region(target="ffn", token_scope="vision")),)),)

    assert omnispeed.bind(moe_cfg, _MoEFFNSkip()).spec.model_type == "qwen3_vl_moe"

    class _ExpertSkip(Compressor):
        def bindings(self, spec: Any) -> tuple[SiteBinding, ...]:
            return (SiteBinding(site="llm.layer.0.ffn", timing="pre", phases=("prefill",), static_actions=(Skip(Region(target="ffn", experts=(0,))),)),)

    assert omnispeed.bind(moe_cfg, _ExpertSkip()).spec.model_type == "qwen3_vl_moe"

    class _ExpertSkipTrain(Compressor):
        def bindings(self, spec: Any) -> tuple[SiteBinding, ...]:
            return (SiteBinding(site="llm.layer.0.ffn", timing="pre", phases=("train",), static_actions=(Skip(Region(target="ffn", experts=(0,))),)),)

    with pytest.raises(BackendCapabilityError, match="train"):
        omnispeed.bind(moe_cfg, _ExpertSkipTrain(), workload="train")


def test_double_prune_batch_invariance_and_low_rank_down_in_isolation() -> None:
    """Invariants for multi-action hooks, session guards, packed B=1 vs B=2 invariance, & LowRank + DOWN_IN isolation."""
    import yaml
    from omnispeed.backbones.spec import make_b1_modality_map
    from omnispeed.compressors.prune.basic import TokenSelectPruner
    from omnispeed.core import (
        BackendCapabilityError,
        Compressor,
        ConfigValidationError,
        IndexSelection,
        LayoutGraph,
        Modality,
        Region,
        RequestState,
        SiteBinding,
        SiteContext,
        Skip,
        TokenPrune,
    )
    from omnispeed.core._loop_cache import LoopCacheManager
    from omnispeed.core.compressor import SingleSitePruner, allocate_modality_budget
    from omnispeed.core.layout import LayoutDelta
    from omnispeed.recipe import dump_recipe
    from omnispeed.backbones.tiny_llm import TinyLLM, TinyLLMConfig

    # 5. Single hook returning 2 TokenPrunes + multi-skip exact zeroing + IndexSelection + heads + Recipe/Session guards:
    class _DoublePrune(Compressor):
        def __init__(self, site: str = "llm.layer.0.block", drop_n: int = 1) -> None:
            self.site = site
            self.drop_n = drop_n

        def bindings(self, spec: Any) -> tuple[SiteBinding, ...]:
            return (SiteBinding(site=self.site, timing="pre", phases=("prefill",)),)

        def on_pre_site(self, ctx: SiteContext) -> tuple[TokenPrune, TokenPrune]:
            n = int(ctx.hidden.shape[1])
            return (
                TokenPrune.select(torch.arange(n - self.drop_n, device=ctx.hidden.device), sample_counts=(n - self.drop_n,)),
                TokenPrune.select(torch.arange(n - 2 * self.drop_n, device=ctx.hidden.device), sample_counts=(n - 2 * self.drop_n,)),
            )

    dumped_custom = dump_recipe([_DoublePrune(site="llm.layer.1.block", drop_n=2)])
    assert dumped_custom[0]["site"] == "llm.layer.1.block" and dumped_custom[0]["drop_n"] == 2

    m_tiny = TinyLLM(TinyLLMConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)).eval()
    ids = torch.randint(4, 60, (1, 8))
    with omnispeed.apply(m_tiny, _DoublePrune()) as rt_dp:
        with torch.no_grad():
            out_dp = m_tiny(ids)
        assert out_dp.logits.shape == (1, 6, 64)
        # Nested phase_scope around generate restores explicit phase:
        with rt_dp.phase_scope("calibrate"):
            assert rt_dp._explicit_phase == "calibrate"
            rt_dp.begin_generation_session()
            rt_dp.end_generation_session()
            assert rt_dp._explicit_phase == "calibrate"
    # Static streaming_session without cache/max_cache_len fails fast:
    with omnispeed.apply(m_tiny, _DoublePrune(), cache_mode="static") as rt_st:
        with pytest.raises(ConfigValidationError, match="max_cache_len"):
            with rt_st.streaming_session():
                pass
    # YAML export with ModalityCode dict keys:
    pr_w = TokenSelectPruner(site="llm.layer.0.block", keep_ratio=0.5, modality_weights={Modality.VISION: 2.0})
    with omnispeed.apply(m_tiny, pr_w) as rt_y:
        yml_txt = yaml.safe_dump(rt_y.export_recipe())
        assert "vision" in yml_txt

    # IndexSelection + heads Skip on TinyLLM runs without error:
    class _IdxHeadSkip(Compressor):
        def bindings(self, spec: Any) -> tuple[SiteBinding, ...]:
            return (
                SiteBinding(
                    site="llm.layer.0.attn", timing="pre", phases=("prefill",),
                    static_actions=(Skip(Region(target="attn", heads=(0,), kv_scope=IndexSelection(indices=torch.tensor([0, 1], dtype=torch.int64)))),),
                ),
            )

    with omnispeed.apply(m_tiny, _IdxHeadSkip()):
        with torch.no_grad():
            out_ih = m_tiny(ids)
        assert out_ih.logits.shape == (1, 8, 64)

    # 6. Stage-2 Opus P1-1/P1-2/P1-3 + P2 regressions:
    # 6a. P1-2 packed B=1 vs B=2 batch invariance on multi-image projector:
    torch.manual_seed(99)
    h_s0 = torch.randn(8, 8)
    h_s1 = torch.randn(4, 8)
    m_b1 = make_b1_modality_map(
        domain="projector", version=0, layout="packed_1d", num_tokens=8, device=torch.device("cpu"),
        media_id=torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.int64),
        modality=torch.full((8,), int(Modality.VISION), dtype=torch.int8),
        protected=torch.zeros(8, dtype=torch.bool),
        native_coords=torch.arange(8, dtype=torch.int64).unsqueeze(0),
        host_protected_count=0, host_modality_counts={Modality.VISION: 8},
        host_unprotected_modality_counts={Modality.VISION: 8}, host_media_counts=(4, 4),
    )
    m_b2 = ModalityMap(
        domain="projector", version=0, layout="packed_1d", batch_size=2, seq_len=None,
        sample_id=torch.tensor([0] * 8 + [1] * 4, dtype=torch.int64),
        media_id=torch.tensor([0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2], dtype=torch.int64),
        chunk_id=torch.zeros(12, dtype=torch.int64),
        modality=torch.full((12,), int(Modality.VISION), dtype=torch.int8),
        valid_mask=torch.ones(12, dtype=torch.bool), protected=torch.zeros(12, dtype=torch.bool),
        native_coords=torch.arange(12, dtype=torch.int64).unsqueeze(0),
        mass=torch.ones(12, dtype=torch.float32),
        host_valid_count=12, host_protected_count=0,
        host_modality_counts={Modality.VISION: 12}, host_unprotected_modality_counts={Modality.VISION: 12},
        host_media_counts=(4, 4, 4), host_sample_valid_counts=(8, 4), host_sample_protected_counts=(0, 0),
        host_sample_modality_counts=({Modality.VISION: 8}, {Modality.VISION: 4}),
        host_sample_unprotected_modality_counts=({Modality.VISION: 8}, {Modality.VISION: 4}),
    )
    pr_bi = TokenSelectPruner(site="projector", keep_ratio=0.5, min_keep=1, target_modality="vision", timing="post")
    r_b1 = RequestState(phase="prefill")
    r_b1.register_domain(m_b1)
    r_b2 = RequestState(phase="prefill")
    r_b2.register_domain(m_b2)
    act_b1 = pr_bi.on_post_site(SiteContext(site="projector", timing="post", phase="prefill", call_key=("projector",), hidden=h_s0, modality_map=m_b1, request_state=r_b1, compressor_id=1))
    act_b2 = pr_bi.on_post_site(SiteContext(site="projector", timing="post", phase="prefill", call_key=("projector",), hidden=torch.cat([h_s0, h_s1], dim=0), modality_map=m_b2, request_state=r_b2, compressor_id=1))
    assert isinstance(act_b1, TokenPrune) and isinstance(act_b2, TokenPrune)
    assert act_b1.keep_indices is not None and act_b2.keep_indices is not None
    assert torch.equal(act_b1.keep_indices, act_b2.keep_indices[:4])
    assert act_b2.sample_counts == (4, 2) and act_b2.media_counts == (2, 2, 2)

    # 6b. P1-3 train + LLM_FFN_DOWN_IN does NOT overwrite scoped LowRankFFNReplace with dense down_proj:
    from omnispeed.compressors.replace.low_rank_ffn import LowRankFFNReplace
    from omnispeed.core.types import LLM_FFN_DOWN_IN

    class _DownInObserver(Compressor):
        def bindings(self, spec: Any) -> tuple[SiteBinding, ...]:
            return (SiteBinding(site="llm.layer.0.ffn", timing="post", phases=("train",), mode="read_only", signals=(LLM_FFN_DOWN_IN,), autograd="retain"),)

    m_lr_t = TinyLLM(TinyLLMConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)).train()
    ids_t = torch.randint(4, 60, (1, 6))
    with omnispeed.apply(m_lr_t, [LowRankFFNReplace(layers=(0,), rank=4, token_scope="text", phases=("train",))], workload="train"):
        out_lr_only = m_lr_t(ids_t).logits.detach().clone()
    with omnispeed.apply(m_lr_t, [LowRankFFNReplace(layers=(0,), rank=4, token_scope="text", phases=("train",)), _DownInObserver()], workload="train"):
        out_lr_obs = m_lr_t(ids_t).logits.detach().clone()
    assert torch.allclose(out_lr_only, out_lr_obs, atol=1e-5)

    # 6c. P2-2 non-finite weight rejection & P2-14 dump_recipe non-init attr filter:
    with pytest.raises(ConfigValidationError, match="finite"):
        allocate_modality_budget([(Modality.VISION, 4), (Modality.AUDIO, 4)], 4, weights={Modality.VISION: float("nan")})
    dp_extra = _DoublePrune(site="llm.layer.0.block", drop_n=1)
    dp_extra.calib_stats = torch.ones(4)
    assert "calib_stats" not in dump_recipe([dp_extra])[0]


