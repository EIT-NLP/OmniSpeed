# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""CPU contract suite for 5-atom subset algebra, water-filling budget allocation, & audio geometry."""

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


def test_subset_algebra_5atom_lattice_kv_masks_and_decode_graph() -> None:
    """Lock D3/D4/B8/B11: atomic media subsets, `'media'` Region scope, 5-atom lattice, ENC_ATTN identity, & DecodeGraph."""
    # D4: ENC_ATTN_* canonical names and `is`-identical VIT_ATTN_* aliases:
    assert ENC_ATTN_MASS is VIT_ATTN_MASS and ENC_ATTN_MASS.name == "enc_attn_mass"
    assert ENC_ATTN_VMASS is VIT_ATTN_VMASS and ENC_ATTN_VMASS.name == "enc_attn_vmass"
    assert ENC_ATTN_NODIAG is VIT_ATTN_NODIAG and ENC_ATTN_NODIAG.name == "enc_attn_nodiag"

    with _modality_registry_scope():
        mod_pc = omnispeed.register_modality("pointcloud")
        assert int(mod_pc) >= 16

        # Canonicalization: deduplicate, lexical sort, single-element collapse, reject invalid subsets:
        assert canonical_scope(["video", "vision", "vision"]) == ("video", "vision")
        assert canonical_scope(["pointcloud", "vision"]) == ("pointcloud", "vision")
        assert canonical_scope(["audio"]) == "audio"
        assert canonical_scope("media") == "media"
        assert is_non_decode_scope("media")
        assert is_non_decode_scope(("audio", "pointcloud", "vision"))
        assert not is_non_decode_scope("text")

        for bad in ([], ["vision", "text"], ["vision", "all"], ["vision", "media"], ["vision", "post_media_text"], [["vision"]]):
            with pytest.raises(ConfigValidationError):
                canonical_scope(bad)

        # Region accepts `'media'` and atomic subsets; YAML dump/parse round-trips cleanly:
        r_sub = Region(target="block", token_scope=["vision", "pointcloud"])
        assert r_sub.token_scope == ("pointcloud", "vision")
        assert r_sub.is_static()
        r_med = Region(target="ffn", token_scope="media")
        assert r_med.token_scope == "media"

        comp_sv = ShortVSkip(replaced_layers=(0,), token_scope=["vision", "pointcloud"])
        dumped = omnispeed.dump_recipe([comp_sv])
        assert dumped[0]["token_scope"] == ["pointcloud", "vision"]
        reloaded = omnispeed.parse_recipe(dumped)
        assert isinstance(reloaded[0], ShortVSkip) and reloaded[0].token_scope == ("pointcloud", "vision")

        # B8: 5-atom text lattice separates post_vision_text vs post_media_text accurately:
        pv_atoms = scope_atoms("post_vision_text")
        pm_atoms = scope_atoms("post_media_text")
        txt_atoms = scope_atoms("text")
        assert pv_atoms is not None and pm_atoms is not None and txt_atoms is not None
        assert pv_atoms != pm_atoms
        assert (pv_atoms & pm_atoms) == frozenset({"post_vis_and_media_text"})
        assert pv_atoms < txt_atoms and pm_atoms < txt_atoms
        assert scopes_overlap(("pointcloud", "vision"), "media")
        assert scopes_overlap(("pointcloud", "vision"), ("audio", "pointcloud"))
        assert not scopes_overlap(("pointcloud", "vision"), "audio")
        assert not scopes_overlap(("pointcloud", "vision"), "text")
        assert not region_overlap_2d(
            Region(target="ffn", token_scope=("vision", "video"), channels=(0, 1)),
            Region(target="ffn", token_scope="audio", channels=(0, 1)),
            width=4,
            is_attn=False,
        )

        # L1 single-source KV tag mask & Decode query scope match (including custom code >= 16):
        tags = torch.tensor(
            [[TAG_PAD, TAG_TEXT, TAG_VISION, TAG_VIDEO, TAG_AUDIO, TAG_SYSTEM, TAG_POST_VIS_TEXT, TAG_POST_AUDIO_TEXT, TAG_POST_VIS_AND_MEDIA, int(mod_pc)]],
            dtype=torch.int8,
        )
        m_sub = kv_tags_to_scope_mask_2d(tags, ("audio", "pointcloud"))
        expected_sub = (tags == TAG_AUDIO) | (tags == int(mod_pc))
        assert torch.equal(m_sub, expected_sub)
        m_med = kv_tags_to_scope_mask_2d(tags, "media")
        expected_med = (tags == TAG_VISION) | (tags == TAG_VIDEO) | (tags == TAG_AUDIO) | (tags == int(mod_pc))
        assert torch.equal(m_med, expected_med)
        assert not bool(decode_query_scope_matches(torch.tensor([[TAG_TEXT]], dtype=torch.int8), ("audio", "pointcloud")).any())

        # B11: DecodeGraph plan accepts atomic media tuple Skip in Decode without rejecting as non-media:
        model = TinyLLM(TinyLLMConfig(num_hidden_layers=2, hidden_size=32, intermediate_size=64, num_attention_heads=4, num_key_value_heads=2)).eval()
        sv_dec = ShortVSkip(replaced_layers=(0,), token_scope=("audio", "pointcloud"), phases=INFER_ALL)
        with omnispeed.apply(model, [sv_dec]) as rt:
            ok, reason, _ = compile_decode_plan(model, rt.plan, rt)
            assert ok, f"Expected media-subset DecodeGraph plan to compile, got: {reason}"


def test_budget_allocator_conservation_unit_and_tie_break_invariants() -> None:
    """Lock D2 allocator invariants + B1 (packed unit>1), B2 (B>1 single media), B3 (padded chunk), B4 (LowRank unknown), B6 (encoder AttnScoreQuery), B9 (AttnMassProbe)."""
    # 1. allocate_modality_budget invariants (conservation, capacity bounds, unit multiples, weights, deterministic tie-break):
    with _modality_registry_scope():
        mod_pc = omnispeed.register_modality("pointcloud")
        alloc_eq = allocate_modality_budget([(Modality.VISION, 100), (Modality.AUDIO, 20)], total_keep=60, unit=1)
        assert alloc_eq == {Modality.VISION: 50, Modality.AUDIO: 10}
        alloc_w = allocate_modality_budget(
            [(Modality.VISION, 40), (Modality.AUDIO, 40)],
            total_keep=30,
            unit=2,
            weights={Modality.VISION: 1.0, Modality.AUDIO: 3.0},
        )
        assert sum(alloc_w.values()) == 30
        assert all(v % 2 == 0 and 0 <= v <= 40 for v in alloc_w.values())
        assert alloc_w[Modality.AUDIO] > alloc_w[Modality.VISION]
        alloc_tie1 = allocate_modality_budget([(Modality.VISION, 10), (mod_pc, 10)], total_keep=5, unit=1)
        alloc_tie2 = allocate_modality_budget([(mod_pc, 10), (Modality.VISION, 10)], total_keep=5, unit=1)
        assert alloc_tie1 == alloc_tie2 and sum(alloc_tie1.values()) == 5

        # 2. B1: packed_1d unit=2 multi-modality SingleSitePruner uses proportional quota (never drops modality_counts):
        n_tok = 16  # 4 vision groups (8 tok) + 4 audio groups (8 tok)
        mmap_pk = ModalityMap(
            domain="mixed",
            version=0,
            layout="packed_1d",
            batch_size=1,
            seq_len=None,
            sample_id=torch.zeros(n_tok, dtype=torch.int64),
            media_id=torch.zeros(n_tok, dtype=torch.int64),
            chunk_id=torch.zeros(n_tok, dtype=torch.int64),
            modality=torch.tensor([int(Modality.VISION)] * 8 + [int(Modality.AUDIO)] * 8, dtype=torch.int8),
            valid_mask=torch.ones(n_tok, dtype=torch.bool),
            protected=torch.zeros(n_tok, dtype=torch.bool),
            native_coords=torch.zeros((3, n_tok), dtype=torch.int64),
            mass=torch.ones(n_tok, dtype=torch.float32),
            host_valid_count=n_tok,
            host_protected_count=0,
            host_modality_counts={Modality.VISION: 8, Modality.AUDIO: 8},
            host_unprotected_modality_counts={Modality.VISION: 8, Modality.AUDIO: 8},
            host_media_counts=(n_tok,),
            merge_unit=2,
        )
        pruner_b1 = TokenSelectPruner(
            site="llm.layer.0.block",
            keep_ratio=0.5,
            target_modality=("vision", "audio"),
            score_mode="first_k",
        )
        req_b1 = RequestState(phase="prefill")
        req_b1.register_domain(mmap_pk)
        ctx_b1 = SiteContext(
            site="mixed.layer.0.block", timing="post", phase="prefill", call_key=("mixed", 0),
            hidden=torch.randn(n_tok, 8), modality_map=mmap_pk, request_state=req_b1, compressor_id=id(pruner_b1),
        )
        act_b1 = pruner_b1._select_indices(ctx_b1)
        assert act_b1.modality_counts == {Modality.VISION: 4, Modality.AUDIO: 4}
        # B2: single-media packed_1d preserves `media_counts=(8,)`:
        assert act_b1.media_counts == (8,)

        # Competitive budget_mode statically rejected in M4.5:
        tiny = TinyLLM(TinyLLMConfig(num_hidden_layers=2, hidden_size=32, intermediate_size=64, num_attention_heads=4, num_key_value_heads=2)).eval()
        bad_pr = TokenSelectPruner(site="llm.layer.0.block", keep_ratio=0.5, budget_mode="competitive")  # type: ignore[arg-type]
        with pytest.raises(ConfigValidationError, match="proportional"):
            omnispeed.bind(tiny, [bad_pr])

        # 3. B3: B=2 padded_3d repacking preserves host_chunk_counts / host_chunk_protected_counts / host_chunk_media_ids:
        mmap_b2 = ModalityMap(
            domain="llm", version=0, layout="padded_3d", batch_size=2, seq_len=4,
            sample_id=torch.tensor([0, 0, 0, 0, 1, 1, 1, 1]),
            media_id=torch.tensor([0, 0, -1, -1, 1, 1, -1, -1]),
            chunk_id=torch.tensor([0, 1, 0, 0, 0, 1, 0, 0]),
            modality=torch.tensor([int(Modality.VISION), int(Modality.VISION), int(Modality.TEXT), int(Modality.TEXT)] * 2, dtype=torch.int8),
            valid_mask=torch.ones(8, dtype=torch.bool),
            protected=torch.tensor([False, False, True, True, False, False, True, True]),
            native_coords=torch.zeros((3, 8), dtype=torch.int64),
            mass=torch.ones(8, dtype=torch.float32),
            host_valid_count=8, host_protected_count=4,
            host_modality_counts={Modality.VISION: 4, Modality.TEXT: 4},
            host_unprotected_modality_counts={Modality.VISION: 4, Modality.TEXT: 0},
            host_media_counts=(2, 2),
            host_sample_valid_counts=(4, 4), host_sample_protected_counts=(2, 2),
            host_sample_modality_counts=({Modality.VISION: 2, Modality.TEXT: 2}, {Modality.VISION: 2, Modality.TEXT: 2}),
            host_sample_unprotected_modality_counts=({Modality.VISION: 2, Modality.TEXT: 0}, {Modality.VISION: 2, Modality.TEXT: 0}),
            host_chunk_counts=(1, 1, 1, 1),
            host_chunk_protected_counts=(0, 0, 0, 0),
            host_chunk_media_ids=(0, 0, 1, 1),
        )
        new_b2, _ = mmap_b2.apply_select(
            torch.tensor([0, 2, 3, 4, 6, 7]),
            sample_counts=(3, 3),
            updated_chunk_counts=(1, 0, 1, 0),
        )
        assert new_b2.host_chunk_counts == (1, 0, 1, 0)
        assert new_b2.host_chunk_protected_counts == (0, 0, 0, 0)
        assert new_b2.host_chunk_media_ids == (0, 0, 1, 1)
        assert new_b2.count(Modality.VISION) == 2 and new_b2.count((Modality.VISION, Modality.TEXT)) == 6

        # 4. B4: LowRankFFNReplace + modality-partitioned channel Skip rejects unknown host_modality_counts (never zeros out):
        with omnispeed.apply(
            tiny,
            [
                LowRankFFNReplace(site="llm.layer.0.ffn", rank=8),
                ShortVSkip(site="llm.layer.0.ffn", target="ffn", token_scope="vision"),
            ],
        ) as rt_b4:
            # Manually invoke execute_ffn_skips with host_modality_counts=None and channel skip:
            from omnispeed._runtime.dynamic import execute_ffn_skips

            mmap_unk = ModalityMap(
                domain="llm", version=0, layout="padded_3d", batch_size=1, seq_len=4,
                sample_id=torch.zeros(4, dtype=torch.int64), media_id=torch.full((4,), -1, dtype=torch.int64),
                chunk_id=torch.zeros(4, dtype=torch.int64),
                modality=torch.tensor([int(Modality.VISION), int(Modality.VISION), int(Modality.TEXT), int(Modality.TEXT)], dtype=torch.int8),
                valid_mask=torch.ones(4, dtype=torch.bool), protected=torch.zeros(4, dtype=torch.bool),
                native_coords=torch.zeros((3, 4), dtype=torch.int64), mass=torch.ones(4, dtype=torch.float32),
                host_valid_count=4, host_protected_count=0,
                host_modality_counts=None, host_unprotected_modality_counts=None,
            )
            req_b4 = RequestState(phase="prefill")
            req_b4.register_domain(mmap_unk)
            lr_op = next(iter(rt_b4._prepared_state.operators.values())).op_module
            with pytest.raises(ConfigValidationError, match="host_modality_counts"):
                execute_ffn_skips(
                    rt_b4, req_state=req_b4, site="llm.layer.0.ffn",
                    hidden=torch.randn(1, 4, 32), domain="llm",
                    skips=(Skip(region=Region(target="ffn", token_scope="vision", channels=(0, 1))),),
                    run_native_ffn=tiny.layers[0].mlp,
                    gate_proj=tiny.layers[0].mlp.gate_proj, up_proj=tiny.layers[0].mlp.up_proj,
                    down_proj=tiny.layers[0].mlp.down_proj, act_fn=torch.nn.functional.silu,
                    inter_size=64, in_map=mmap_unk, low_rank_branch=lr_op,
                )

        # 5. B6 & B9: Encoder unsupported AttnScoreQuery rejected in bind(); AttnMassProbe recognizes non-vision encoders:
        sites: dict = {}
        projs: dict = {}
        add_encoder_layer_specs(sites, projs, component="audio", depth=2, merge_unit=2, num_heads=4, head_dim=8, inter_size=64)
        add_encoder_layer_specs(sites, projs, component="pointcloud", depth=2, merge_unit=1, num_heads=4, head_dim=8, inter_size=64)
        add_decoder_layer_specs(sites, projs, num_layers=2, num_heads=4, num_kv_heads=2, head_dim=8, inter_size=64)
        spec_3t = ModelSpec(
            model_type="synthetic_3tower",
            components={
                "audio": ComponentSpec("audio", 2, is_frontend=True, stream_group="audio_pipe", stream_order=0),
                "pointcloud": ComponentSpec("pointcloud", 2, is_frontend=True, stream_group="pc_pipe", stream_order=0),
                "llm": ComponentSpec("llm", 2),
            },
            sites=sites,
            projections=projs,
            layer_state_types=("token_kv_cache", "token_kv_cache"),
            towers=(
                TowerSpec("audio", "audio", None, ("audio",)),
                TowerSpec("pointcloud", "pointcloud", None, ("pointcloud",)),
            ),
        )
        # B9: AttnMassProbe on audio & pointcloud subscribes to ENC_ATTN_MASS (not LLM AttnScoreQuery):
        probe_aud = AttnMassProbe(site="audio.layer.0.block")
        b_aud = probe_aud.bindings(spec_3t)
        assert b_aud[0].signals == (ENC_ATTN_MASS,) and "audio.layer.0.block" in probe_aud._encoder_sites
        probe_pc = AttnMassProbe(site="pointcloud.layer.1.block")
        b_pc = probe_pc.bindings(spec_3t)
        assert b_pc[0].signals == (ENC_ATTN_MASS,) and "pointcloud.layer.1.block" in probe_pc._encoder_sites

        # B6: unsupported AttnScoreQuery on frontend encoder rejected by bind():
        class _BadEncQuery(omnispeed.Compressor):
            def bindings(self, spec: omnispeed.ModelSpec) -> tuple[SiteBinding, ...]:
                del spec
                return (
                    SiteBinding(
                        site="pointcloud.layer.0.block", timing="post", phases=PREFILL_ONLY, mode="read_only",
                        signals=(AttnScoreQuery(query_mode="last_token", reduce_heads="max"),),
                    ),
                )

        with pytest.raises(BackendCapabilityError, match="ENC_ATTN_MASS"):
            omnispeed.bind(spec_3t, [_BadEncQuery()])


def test_audio_parity_projector_pre_and_media_geometry_cpu() -> None:
    """Moat regression for P0 per-audio parity, P1 Qwen3 projector:pre + buckets, and MediaGeometry."""
    from types import SimpleNamespace
    from omnispeed.backbones._omni_audio import (
        compute_span_chunk_counts,
        encode_omni_audio_tower,
        prepare_omni_audio_meta,
    )
    from omnispeed.backbones._qwen_vision import encode_qwen3_vision_tower, prepare_qwen3_vision_meta
    from omnispeed.core._alignment import MediaGeometry
    from omnispeed.core.state import RequestState
    from omnispeed.core.types import ConfigValidationError

    # 1. MediaGeometry.video_frame_token_counts + interleaved span chunk counts:
    mg = MediaGeometry(
        grid_thw=((1, 4, 4),),
        video_grid_thw=((2, 4, 4),),
        frame_token_counts=(4, 4, 4),
        video_frame_token_counts=((4, 4),),
    )
    assert mg.video_frame_token_counts == ((4, 4),)
    assert compute_span_chunk_counts(torch.tensor([0, 0, 1, 1, 1, 2]), merge_unit=2) == (4, 6, 2)

    # 2. P0: B=2 odd+odd audio counts (3 + 3 = 6, divisible by 2 in total but odd per item) must fail fast:
    class _TinyAudLayer(nn.Module):
        def __init__(self, drop_odd: bool) -> None:
            super().__init__()
            self._drop_odd = drop_odd

        def forward(self, h: torch.Tensor, cu_seqlens: torch.Tensor, attention_mask: torch.Tensor | None = None, **kw: Any):
            if self._drop_odd and "_omni_req" in kw:
                req: RequestState = kw["_omni_req"]
                amap = req.current_map("audio")
                keep = torch.tensor([0, 1, 2, 4, 5, 6], dtype=torch.int64)
                new_m, d = amap.apply_select(keep, updated_media_counts=(3, 3))
                req.layout_graph.add_edge(d, new_m)
                h = h.index_select(0, keep)
            return (h,)

    class _TinyAudTower(nn.Module):
        def __init__(self, drop_odd: bool) -> None:
            super().__init__()
            self.n_window = 100
            self.config = SimpleNamespace(_attn_implementation="eager")
            self.conv1 = nn.Conv1d(4, 8, kernel_size=1)
            self.conv2 = nn.Conv1d(8, 8, kernel_size=3, stride=2, padding=1)
            self.positional_embedding = SimpleNamespace(positional_embedding=torch.zeros(64, 8))
            self.layers = nn.ModuleList([_TinyAudLayer(drop_odd)])
            self.avg_pooler = nn.AvgPool1d(2, stride=2)
            self.ln_post = nn.LayerNorm(8)
            self.proj = nn.Linear(8, 8)

    class _NoopRT:
        plan = SimpleNamespace(spec=SimpleNamespace(sites={}), signals_for_site=lambda *a, **k: ())

    aud_ok = _TinyAudTower(drop_odd=False)
    meta_a = prepare_omni_audio_meta(aud_ok, (8, 8), torch.device("cpu"), sample_aud_tok_counts=(2, 2), tokens_per_chunk=2, drop_odd_tail_in_tower=True)
    assert meta_a.audio_cnn_counts == (4, 4) and meta_a.audio_chunk_counts == (4, 4)
    req_ok = RequestState(phase="prefill")
    h_ok, m_ok = encode_omni_audio_tower(
        audio_tower=aud_ok, input_features=torch.randn(2, 4, 8), meta=meta_a,
        aud_mrope_groups=torch.zeros(3, 4, dtype=torch.int64), req_state=req_ok, runtime=_NoopRT(),
        touched_audio_layers={0}, has_audio_token_prune=True, has_projector_audio_hooks=False, batch_size=2,
    )
    assert h_ok.shape == (4, 8) and m_ok.num_tokens == 4
    assert req_ok.layout_graph.get_map("audio", 0).host_chunk_counts == (4, 4)

    aud_odd = _TinyAudTower(drop_odd=True)
    req_odd = RequestState(phase="prefill")
    with pytest.raises(ConfigValidationError, match="not divisible by merge_unit=2"):
        encode_omni_audio_tower(
            audio_tower=aud_odd, input_features=torch.randn(2, 4, 8), meta=meta_a,
            aud_mrope_groups=torch.zeros(3, 4, dtype=torch.int64), req_state=req_odd, runtime=_NoopRT(),
            touched_audio_layers={0}, has_audio_token_prune=True, has_projector_audio_hooks=False, batch_size=2,
        )

    # 3. P1: Qwen3 vision `projector:pre` runs in `vis_domain` (`[P, D_vis]`) before `p1 % mu == 0` + populates buckets:
    class _TinyQ3Vis(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.spatial_merge_size = 2
            self.config = SimpleNamespace(hidden_size=4, _attn_implementation="eager")
            self.patch_embed = nn.Linear(4, 4)
            self.blocks = nn.ModuleList([nn.Identity()])
            self.merger = nn.Linear(4, 6)

        def fast_pos_embed_interpolate(self, grid_thw: torch.Tensor) -> torch.Tensor:
            return torch.zeros(int((grid_thw[:, 0] * grid_thw[:, 1] * grid_thw[:, 2]).sum().item()), 4)

        def rot_pos_emb(self, grid_thw: torch.Tensor) -> torch.Tensor:
            return torch.zeros(int((grid_thw[:, 0] * grid_thw[:, 1] * grid_thw[:, 2]).sum().item()), 2)

        def forward_merger(self, h: torch.Tensor) -> torch.Tensor:
            return self.merger(h.view(-1, 4, 4).mean(dim=1))

    class _Shrink6(nn.Module):
        def forward(self, h: torch.Tensor, **kw: Any) -> torch.Tensor:
            return h[:6]

    class _TinyQ3Merger(nn.Module):
        def forward(self, h: torch.Tensor) -> torch.Tensor:
            return torch.ones((int(h.shape[0]) // 4, 6), dtype=h.dtype)

    vis = _TinyQ3Vis()
    vis.merger = _TinyQ3Merger()
    vis.blocks = nn.ModuleList([_Shrink6()])  # Simulate temporary merge leaving 6 patches (not % 4)!
    grid = torch.tensor([[2, 2, 2]], dtype=torch.int64)  # 2 frames x 4 patches = 8 patches = 2 groups
    vmeta = prepare_qwen3_vision_meta(vis, grid, torch.device("cpu"))
    assert vmeta.media_frame_group_counts == ((1, 1),)
    seen_calls: list[tuple[str, str, tuple[int, ...]]] = []

    class _PreRestoreRT:
        plan = SimpleNamespace(spec=SimpleNamespace(sites={}), signals_for_site=lambda *a, **k: ())

        def execute_stream_site(self, *, req_state: RequestState, site: str, timing: str, hidden: torch.Tensor, domain: str, **kw: Any) -> torch.Tensor:
            seen_calls.append((timing, domain, tuple(hidden.shape)))
            if timing == "pre":
                # Restore 6 patches back to intact 8 patches before PatchMerger!
                return torch.cat([hidden, hidden[:2]], dim=0)
            return hidden

    req_v = RequestState(phase="prefill")
    proj_h, proj_m = encode_qwen3_vision_tower(
        visual=vis, pixel_values=torch.randn(8, 4), meta=vmeta,
        vis_mrope_groups=torch.zeros(3, 2, dtype=torch.int64), req_state=req_v, runtime=_PreRestoreRT(),
        touched_vis_layers=set(), has_projector_hooks=True, vis_domain="vision_video", proj_domain="projector_video",
        mod_enum=Modality.VIDEO, batch_size=1,
    )
    assert proj_h.shape == (2, 6)
    assert seen_calls == [("pre", "vision_video", (6, 4)), ("post", "projector_video", (2, 6))]
    assert proj_m.host_bucket_counts == (1, 1) and proj_m.host_sample_bucket_counts == ((1, 1),)


