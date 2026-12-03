# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""CPU contract suite for multimodal backbones: `DeepStack` 4-position math, `Omni` 2s audio/AV spans, & `LLaVA` `grid_locked`."""

from __future__ import annotations

from pathlib import Path
import time

import pytest
import torch

from _factories import (
    llava_ov_cfg as _llava_ov_cfg,
    qwen25_omni_cfg as _omni_cfg_factory,
    qwen3_vl_cfg as _qwen3_vl_cfg,
)
import omnispeed
from omnispeed.backbones._omni_audio import prepare_omni_audio_meta
from omnispeed.backbones._packed_varlen import pack_padded_llm_entry
from omnispeed.backbones._qwen_mm_common import (
    QwenEncodedTowerInput,
    assemble_qwen_multimodal_llm_v0,
    inject_coindexed_slots,
)
from omnispeed.compressors import BlockDropSkip, ToMePruner, TokenMergePruner, TokenSelectPruner
from omnispeed.core import (
    ActionEffectSpec,
    Compressor,
    ConfigValidationError,
    Modality,
    ModalityMap,
    PlanConflictError,
    PREFILL_AND_TRAIN,
    RequestState,
    SiteBinding,
    SiteContext,
    TokenPrune,
)
from omnispeed.integrations.llava_next import resolve_llava_vision_tower_path


def _omni_cfg(outer: bool = True) -> dict[str, object]:
    return _omni_cfg_factory(outer=outer, num_layers=8, vision_depth=8, audio_layers=8, hidden_size=128)


class _MockCustomTransformPruner(Compressor):
    def __init__(self, site: str) -> None:
        self.site = site

    def bindings(self, spec):
        return (
            SiteBinding(
                site=self.site,
                timing="post",
                phases=PREFILL_AND_TRAIN,
                declared_effects=(ActionEffectSpec(action_kind="token_prune", custom_transform=True),),
            ),
        )

    def on_post_site(self, ctx: SiteContext):
        del ctx
        return ()


def test_qwen3_vl_deepstack_four_positions_and_packed_1d_cpu() -> None:
    """Verify `<0.1s` `DeepStack` `bind()` guards + 4-position quotient/slot math + `Packed 1D` slot remapping."""
    cfg = _qwen3_vl_cfg()
    t0 = time.perf_counter()

    # 1. Valid 4-position recipe (`pre-export` layer 2, `inter-export` layer 8, `projector`, `llm.layer.1`):
    plan = omnispeed.bind(
        cfg,
        [
            TokenSelectPruner(site="vision.layer.2.block", keep_ratio=0.75),
            TokenSelectPruner(site="vision.layer.8.block", keep_ratio=0.75),
            TokenMergePruner(site="projector", position_policy="first_source", merge_factor=2, weight_by_mass=False),
            TokenSelectPruner(site="llm.layer.1.block", keep_ratio=0.5),
        ],
    )
    assert time.perf_counter() - t0 < 0.1
    assert len(plan.spec.side_paths) == 1 and plan.spec.side_paths[0].name == "deepstack"

    # 2. Temporary `Merge -> Restore` bubble crossing `vision.layer.5.block` MUST fail fast:
    with pytest.raises(PlanConflictError, match="deepstack"):
        omnispeed.bind(cfg, [ToMePruner(merge_site="vision.layer.3.block", restore_site="vision.layer.8.block", keep_ratio=0.5)])

    # Non-crossing bubble (`[vision.layer.6 -> vision.layer.9]` strictly between exports 5 and 11) is legal:
    omnispeed.bind(cfg, [ToMePruner(merge_site="vision.layer.6.block", restore_site="vision.layer.9.block", keep_ratio=0.5)])

    # `CustomTransform` touching `deepstack` domains MUST fail fast:
    for bad_site in ("vision.layer.2.block", "projector", "llm.layer.1.block"):
        with pytest.raises(PlanConflictError, match="CustomTransform"):
            omnispeed.bind(cfg, [_MockCustomTransformPruner(bad_site)])

    # 3. Verify `unit_ratio=4` quotient `Select` & `Merge` + `Packed 1D` integer-slot remapping on CPU:
    dev = torch.device("cpu")
    req = RequestState(phase="prefill")
    mu = 4
    g0 = 6  # 6 groups = 24 patches
    p0 = g0 * mu
    vis_m0 = ModalityMap(
        domain="vision_image", version=0, layout="packed_1d", batch_size=1, seq_len=None,
        sample_id=torch.zeros(p0, dtype=torch.int64), media_id=torch.zeros(p0, dtype=torch.int64),
        chunk_id=torch.zeros(p0, dtype=torch.int64), modality=torch.full((p0,), int(Modality.VISION), dtype=torch.int8),
        valid_mask=torch.ones(p0, dtype=torch.bool), protected=torch.zeros(p0, dtype=torch.bool),
        native_coords=torch.arange(p0, dtype=torch.int64).unsqueeze(0), mass=torch.ones(p0, dtype=torch.float32),
        merge_unit=mu, merge_group_id=torch.arange(g0, dtype=torch.int64).repeat_interleave(mu),
        host_valid_count=p0, host_protected_count=0,
        host_modality_counts={Modality.VISION: p0}, host_unprotected_modality_counts={Modality.VISION: p0},
        host_media_counts=(p0,),
    )
    req.register_domain(vis_m0)
    ds_0_init = torch.arange(g0 * 8, dtype=torch.float32).view(g0, 8)
    req.register_coindexed("vision_image", "deepstack_img_0", ds_0_init, seq_dim=0, unit_ratio=mu)

    # Inter-export quotient `Select`: keep groups `[1, 3, 4, 5]` (16 patches):
    keep_grps = torch.tensor([1, 3, 4, 5], dtype=torch.int64)
    keep_patches = (keep_grps[:, None] * mu + torch.arange(mu)[None, :]).reshape(-1)
    vis_m1, d_sel = vis_m0.apply_select(keep_patches, updated_modality_counts={Modality.VISION: 16}, updated_media_counts=(16,))
    req.layout_graph.add_edge(d_sel, vis_m1)
    req.transform_coindexed_streams("vision_image", kind="select", in_map=vis_m0, new_map=vis_m1, delta=d_sel, site="vision.layer.8.block", keep_indices=keep_patches)
    st_after_sel = req.get_coindexed("vision_image", "deepstack_img_0")
    assert st_after_sel is not None and torch.equal(st_after_sel.tensor, ds_0_init.index_select(0, keep_grps))

    # Inter-export quotient equal-weight `LinearMerge`: merge group 0 & 1 -> dst 0, group 2 -> dst 1, group 3 -> dst 2 (12 patches):
    src_to_dst_grp = torch.tensor([0, 0, 1, 2], dtype=torch.int64)
    src_to_dst_patch = src_to_dst_grp[:, None].expand(4, mu) * mu + torch.arange(mu)[None, :]
    src_to_dst_flat = src_to_dst_patch.reshape(-1)
    vis_m2, d_mrg, _ = vis_m1.apply_merge(
        src_to_dst_flat, None, num_out=12, position_policy="first_source",
        updated_modality_counts={Modality.VISION: 12}, updated_media_counts=(12,),
    )
    req.layout_graph.add_edge(d_mrg, vis_m2)
    req.transform_coindexed_streams(
        "vision_image", kind="merge", in_map=vis_m1, new_map=vis_m2, delta=d_mrg,
        site="vision.layer.10.block", src_to_dst=src_to_dst_flat, weights=None, num_out=12,
    )
    expected_mrg = torch.stack([(ds_0_init[1] + ds_0_init[3]) * 0.5, ds_0_init[4], ds_0_init[5]], dim=0)
    st_after_mrg = req.get_coindexed("vision_image", "deepstack_img_0")
    assert st_after_mrg is not None and torch.allclose(st_after_mrg.tensor, expected_mrg)

    # Inter-export temporary `Merge -> Restore` (`unit_ratio=4` anchor snapshot rollback + ungrouped rejection):
    req_bubble = RequestState(phase="prefill")
    req_bubble.register_domain(vis_m0)
    ds_bub_init = torch.randn(g0, 8, requires_grad=True)
    req_bubble.register_coindexed("vision_image", "deepstack_img_0", ds_bub_init, seq_dim=0, unit_ratio=mu)
    with pytest.raises(ConfigValidationError, match="unit_ratio"):
        req_bubble.transform_coindexed_streams(
            "vision_image", kind="select", in_map=vis_m0, new_map=vis_m1, delta=d_sel,
            site="vision.layer.6.block", keep_indices=torch.arange(15, dtype=torch.int64),
        )
    s2d_b = (torch.tensor([0, 0, 1, 1, 2, 2], dtype=torch.int64)[:, None] * mu + torch.arange(mu)[None, :]).reshape(-1)
    vis_mb, d_mb, _ = vis_m0.apply_merge(
        s2d_b, None, num_out=12, position_policy="first_source",
        updated_modality_counts={Modality.VISION: 12}, updated_media_counts=(12,),
    )
    req_bubble.layout_graph.add_edge(d_mb, vis_mb)
    req_bubble.transform_coindexed_streams(
        "vision_image", kind="merge", in_map=vis_m0, new_map=vis_mb, delta=d_mb,
        site="vision.layer.6.block", src_to_dst=s2d_b, weights=None, num_out=12, record_restore_anchor=True,
    )
    n2o_b = torch.arange(12, dtype=torch.int64).repeat_interleave(2)
    req_bubble.transform_coindexed_streams(
        "vision_image", kind="restore", in_map=vis_mb, new_map=vis_m0, delta=d_mb,
        site="vision.layer.9.block", new_to_old=n2o_b, restore_from_site="vision.layer.6.block",
    )
    st_restored = req_bubble.get_coindexed("vision_image", "deepstack_img_0")
    assert st_restored is not None and torch.equal(st_restored.tensor, ds_bub_init)

    # `B=2` left-padded `llm(v0)` -> `pack_padded_llm_entry` (`[2, 5, 8] -> [1, 8, 8]`) slot remapping + differentiable `index_add`:
    req_llm = RequestState(phase="train")
    valid_b2 = torch.tensor([False, False, True, True, True, True, True, True, True, True], dtype=torch.bool, device=dev)
    mod_b2 = torch.tensor(
        [int(Modality.PAD), int(Modality.PAD), int(Modality.TEXT), int(Modality.VISION), int(Modality.TEXT),
         int(Modality.TEXT), int(Modality.VISION), int(Modality.VISION), int(Modality.TEXT), int(Modality.TEXT)],
        dtype=torch.int8, device=dev,
    )
    llm_m0 = ModalityMap(
        domain="llm", version=0, layout="padded_3d", batch_size=2, seq_len=5,
        sample_id=torch.tensor([0] * 5 + [1] * 5, dtype=torch.int64),
        media_id=torch.tensor([-1, -1, -1, 0, -1, -1, 1, 1, -1, -1], dtype=torch.int64),
        chunk_id=torch.zeros(10, dtype=torch.int64), modality=mod_b2, valid_mask=valid_b2,
        protected=(valid_b2 & (mod_b2 != int(Modality.VISION))),
        native_coords=torch.zeros((3, 10), dtype=torch.int64),
        mass=valid_b2.to(torch.float32),
        host_valid_count=8, host_protected_count=5,
        host_modality_counts={Modality.TEXT: 5, Modality.VISION: 3},
        host_unprotected_modality_counts={Modality.TEXT: 0, Modality.VISION: 3},
        host_media_counts=(1, 2), pad_side="left",
        host_sample_valid_counts=(3, 5), host_sample_protected_counts=(2, 3),
        host_sample_unprotected_modality_counts=({Modality.TEXT: 0, Modality.VISION: 1}, {Modality.TEXT: 0, Modality.VISION: 2}),
        host_sample_modality_counts=({Modality.TEXT: 2, Modality.VISION: 1}, {Modality.TEXT: 3, Modality.VISION: 2}),
    )
    req_llm.register_domain(llm_m0)
    ds_rows = torch.randn(3, 8, requires_grad=True)
    req_llm.register_coindexed(
        "llm", "deepstack_img_0", ds_rows, seq_dim=0, unit_ratio=1,
        slot_positions=torch.tensor([3, 6, 7], dtype=torch.int64), slot_modality=Modality.VISION,
    )
    h_pad = torch.randn(2, 5, 8, requires_grad=True)
    h_pack, _, _, _ = pack_padded_llm_entry(
        hidden_states=h_pad, position_ids_norm=torch.zeros((3, 2, 5), dtype=torch.int64),
        cur_map=llm_m0, req_state=req_llm, rope_seq_dim=1,
    )
    st_pack = req_llm.consume_coindexed("llm", "deepstack_img_0")
    assert st_pack is not None and st_pack.slot_positions is not None
    # After stripping 2 leading PAD tokens from sample 0, slots `[3, 6, 7]` become `[1, 4, 5]` in `[1, 8, 8]`!
    assert torch.equal(st_pack.slot_positions, torch.tensor([1, 4, 5], dtype=torch.int64))
    h_inj = inject_coindexed_slots(h_pack, st_pack.slot_positions, st_pack.tensor)
    (h_inj.sum()).backward()
    assert h_pad.grad is not None and ds_rows.grad is not None


def test_qwen25_omni_deferral_audio_pairs_and_interleaved_av_spans_cpu() -> None:
    """Verify `<0.1s` `talker/token2wav` deferral, odd-tail `merge_unit=2`, and `[V_0, A_0, V_1, A_1]` span contraction."""
    for outer in (True, False):
        spec = omnispeed.get_model_spec(_omni_cfg(outer=outer))
        assert {"vision", "projector", "audio", "projector_audio", "llm"} == set(spec.components)
        for bad in ("talker.layer.0.block", "token2wav.layer.0.block", "talker.layer.[0:2].block"):
            with pytest.raises(ConfigValidationError, match="deferred"):
                omnispeed.bind(spec, [BlockDropSkip(site=bad)])

    # Odd mel length `249` -> `aftercnn = (249-1)//2 + 1 = 125` (odd!) -> `62` pairs (`50` in chunk 0 + `12` in chunk 1):
    meta_keep = prepare_omni_audio_meta(torch.nn.Module(), (249, 100), torch.device("cpu"), drop_odd_tail_in_tower=False)
    assert meta_keep.audio_cnn_counts == (125, 50)
    assert meta_keep.audio_group_counts == (62, 25)
    meta_drop = prepare_omni_audio_meta(torch.nn.Module(), (249, 100), torch.device("cpu"), drop_odd_tail_in_tower=True)
    assert meta_drop.audio_cnn_counts == (124, 50)
    assert meta_drop.total_frames == 2 * meta_drop.total_groups == 174
    # First 50 pairs (`100` frames) have `chunk_id == 0`, next 12 pairs (`24` frames) have `chunk_id == 1`:
    assert torch.equal(meta_drop.frame_chunk_id[:100], torch.zeros(100, dtype=torch.int64))
    assert torch.equal(meta_drop.frame_chunk_id[100:124], torch.ones(24, dtype=torch.int64))

    # Interleaved `use_audio_in_video=True` sequence: `[BOS, V0(3), A0(4), V1(3), A1(2), EOS]` (`L_0 = 14`):
    # Prune `V0 -> 1`, `A0 -> 2` (timestamps 11, 13), `V1 -> 2` (timestamps 60, 61), `A1 -> 1` (timestamp 71)!
    dev = torch.device("cpu")
    VID, AUD = 151656, 151646
    input_ids = torch.tensor([[1, VID, VID, VID, AUD, AUD, AUD, AUD, VID, VID, VID, AUD, AUD, 2]], dtype=torch.int64)
    mrope_0 = torch.tensor(
        [[0, 10, 10, 10, 10, 11, 12, 13, 60, 60, 61, 70, 71, 80]], dtype=torch.int64
    ).expand(3, 1, 14).clone()
    embeds_0 = torch.zeros((1, 14, 4), dtype=torch.float32)
    embeds_0[0, 0] = 100.0
    embeds_0[0, 13] = 200.0

    req = RequestState(phase="prefill")
    req.register_domain(
        ModalityMap(
            domain="input_ids", version=0, layout="padded_3d", batch_size=1, seq_len=14,
            sample_id=torch.zeros(14, dtype=torch.int64),
            media_id=torch.tensor([-1, 0, 0, 0, 1, 1, 1, 1, 0, 0, 0, 1, 1, -1], dtype=torch.int64),
            chunk_id=torch.tensor([0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 0], dtype=torch.int64),
            modality=torch.tensor(
                [int(Modality.TEXT), *[int(Modality.VIDEO)] * 3, *[int(Modality.AUDIO)] * 4, *[int(Modality.VIDEO)] * 3, *[int(Modality.AUDIO)] * 2, int(Modality.TEXT)],
                dtype=torch.int8,
            ),
            valid_mask=torch.ones(14, dtype=torch.bool),
            protected=torch.tensor([True] + [False] * 12 + [True]),
            native_coords=mrope_0.reshape(3, 14), mass=torch.ones(14),
            host_valid_count=14, host_protected_count=2,
            host_modality_counts={Modality.TEXT: 2, Modality.VIDEO: 6, Modality.AUDIO: 6},
            host_unprotected_modality_counts={Modality.TEXT: 0, Modality.VIDEO: 6, Modality.AUDIO: 6},
            host_media_counts=(6, 6), host_sample_valid_counts=(14,), host_sample_protected_counts=(2,),
            host_sample_unprotected_modality_counts=({Modality.TEXT: 0, Modality.VIDEO: 6, Modality.AUDIO: 6},),
            host_sample_modality_counts=({Modality.TEXT: 2, Modality.VIDEO: 6, Modality.AUDIO: 6},),
        )
    )
    # Register `vision_video(v0) -> projector_video(v0)` (3 surviving: 1 in chunk 0, 2 in chunk 1):
    for dom, p_dom, mod_e, m_id, mu_t, g_orig, surv_c, surv_coords, val_fill in (
        ("vision_video", "projector_video", Modality.VIDEO, 0, 1, 6, [0, 1, 1], [10, 60, 61], 1.0),
        ("audio", "projector_audio", Modality.AUDIO, 1, 1, 6, [0, 0, 1], [11, 13, 71], 2.0),
    ):
        v0_m = ModalityMap(
            domain=dom, version=0, layout="packed_1d", batch_size=1, seq_len=None,
            sample_id=torch.zeros(g_orig, dtype=torch.int64), media_id=torch.full((g_orig,), m_id, dtype=torch.int64),
            chunk_id=torch.zeros(g_orig, dtype=torch.int64), modality=torch.full((g_orig,), int(mod_e), dtype=torch.int8),
            valid_mask=torch.ones(g_orig, dtype=torch.bool), protected=torch.zeros(g_orig, dtype=torch.bool),
            native_coords=torch.zeros((3, g_orig), dtype=torch.int64), mass=torch.ones(g_orig),
            host_valid_count=g_orig, host_protected_count=0,
            host_modality_counts={mod_e: g_orig}, host_unprotected_modality_counts={mod_e: g_orig}, host_media_counts=(g_orig,),
        )
        req.register_domain(v0_m)
        keep_i = torch.tensor([0, 3, 5] if mod_e == Modality.VIDEO else [1, 3, 5], dtype=torch.int64)
        pm, dl = v0_m.apply_select(keep_i, updated_modality_counts={mod_e: 3}, updated_media_counts=(3,))
        pm = ModalityMap(
            domain=p_dom, version=0, layout="packed_1d", batch_size=1, seq_len=None,
            sample_id=pm.sample_id, media_id=pm.media_id, chunk_id=torch.tensor(surv_c, dtype=torch.int64),
            modality=pm.modality, valid_mask=pm.valid_mask, protected=pm.protected,
            native_coords=torch.tensor([surv_coords], dtype=torch.int64).expand(3, 3).clone(), mass=pm.mass,
            host_valid_count=3, host_protected_count=0,
            host_modality_counts={mod_e: 3}, host_unprotected_modality_counts={mod_e: 3}, host_media_counts=(3,),
        )
        req.register_domain(pm)
        from omnispeed.core.layout import LayoutDelta

        req.layout_graph.add_edge(
            LayoutDelta.from_old_to_new(
                src_domain=dom, src_version=0, dst_domain=p_dom, dst_version=0,
                num_in=g_orig, num_out=3, old_to_new=dl.old_to_new,
            )
        )

    vid_tower = QwenEncodedTowerInput(
        modality=Modality.VIDEO, token_id=VID, vis_domain="vision_video", proj_domain="projector_video",
        merge_unit=1, media_id_offset=0, media_group_counts=(6,), media_owner_samples=(0,),
        sample_orig_counts=(6,), sample_sup_counts=(0,), media_prot_counts=None,
        orig_slots=torch.tensor([1, 2, 3, 8, 9, 10], dtype=torch.int64),
        orig_media_id_global=torch.zeros(6, dtype=torch.int64),
        orig_chunk_id=torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.int64),
        grp_media_id_local=torch.zeros(6, dtype=torch.int64), grp_local_offset=torch.arange(6, dtype=torch.int64),
        proj_hidden=torch.full((3, 4), 11.0), proj_map=req.current_map("projector_video"),
        max_chunks_per_media=2, grp_span_id=torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.int64),
        grp_span_offset=torch.tensor([0, 1, 2, 0, 1, 2], dtype=torch.int64),
    )
    aud_tower = QwenEncodedTowerInput(
        modality=Modality.AUDIO, token_id=AUD, vis_domain="audio", proj_domain="projector_audio",
        merge_unit=1, media_id_offset=1, media_group_counts=(6,), media_owner_samples=(0,),
        sample_orig_counts=(6,), sample_sup_counts=(0,), media_prot_counts=None,
        orig_slots=torch.tensor([4, 5, 6, 7, 11, 12], dtype=torch.int64),
        orig_media_id_global=torch.ones(6, dtype=torch.int64),
        orig_chunk_id=torch.tensor([0, 0, 0, 0, 1, 1], dtype=torch.int64),
        grp_media_id_local=torch.zeros(6, dtype=torch.int64), grp_local_offset=torch.arange(6, dtype=torch.int64),
        proj_hidden=torch.full((3, 4), 22.0), proj_map=req.current_map("projector_audio"),
        max_chunks_per_media=2, grp_span_id=torch.tensor([0, 0, 0, 0, 1, 1], dtype=torch.int64),
        grp_span_offset=torch.tensor([0, 1, 2, 3, 0, 1], dtype=torch.int64),
    )
    _, lm_mrope, _, _ = assemble_qwen_multimodal_llm_v0(
        req_state=req, input_ids=input_ids, inputs_embeds=embeds_0, mrope_0=mrope_0,
        cache_position=torch.arange(14, dtype=torch.int64),
        flat_valid=torch.ones(14, dtype=torch.bool),
        is_txt_flat=torch.tensor([True] + [False] * 12 + [True]),
        sample_id_flat=torch.zeros(14, dtype=torch.int64),
        pad_side="right", sample_valid_cnts=(14,), towers=(vid_tower, aud_tower),
    )
    llm_m = req.current_map("llm")
    # Must preserve `[TEXT, V_0(1), A_0(2), V_1(2), A_1(1), TEXT]` order AND `keep_native` timestamps `[0, 10, 11, 13, 60, 61, 71, 80]`!
    assert torch.equal(
        llm_m.modality,
        torch.tensor([int(Modality.TEXT), int(Modality.VIDEO), int(Modality.AUDIO), int(Modality.AUDIO), int(Modality.VIDEO), int(Modality.VIDEO), int(Modality.AUDIO), int(Modality.TEXT)], dtype=torch.int8),
    )
    assert torch.equal(lm_mrope[0, 0], torch.tensor([0, 10, 11, 13, 60, 61, 71, 80], dtype=torch.int64))


def test_llava_ov_26layer_grid_locked_dispatch_and_tower_resolution_cpu(tmp_path: Path) -> None:
    """Verify `(model_type, architectures)` dispatch, `26`-layer `grid_locked` SigLip, and relative `mm_vision_tower`."""
    # Plain LLaVA-1.5 (`LlavaForConditionalGeneration`) MUST NOT collide with `LlavaQwenForCausalLM`:
    with pytest.raises(ConfigValidationError, match="LlavaQwenForCausalLM"):
        omnispeed.get_model_spec(_llava_ov_cfg(arch="LlavaForConditionalGeneration", model_type="llava"))

    for mt in ("llava", "llava_qwen"):
        spec = omnispeed.get_model_spec(_llava_ov_cfg(arch="LlavaQwenForCausalLM", model_type=mt))
        assert spec.components["vision"].num_layers == 26
        assert spec.components["vision"].grid_locked is True

    # Permanent `TokenPrune` inside `grid_locked` SigLip MUST fail fast, whereas `projector` & paired `ToMe` succeed:
    with pytest.raises(PlanConflictError, match="grid_locked"):
        omnispeed.bind(_llava_ov_cfg(), [TokenSelectPruner(site="vision.layer.4.block", keep_ratio=0.5)])
    with pytest.raises(PlanConflictError, match="Restore"):
        omnispeed.bind(_llava_ov_cfg(), [ToMePruner(merge_site="vision.layer.4.block", restore_site=None, keep_ratio=0.5)])

    plan_ok = omnispeed.bind(
        _llava_ov_cfg(),
        [
            BlockDropSkip(site="vision.layer.2.block", token_scope="all"),
            ToMePruner(merge_site="vision.layer.4.block", restore_site="vision.layer.20.block", keep_ratio=0.5),
            TokenSelectPruner(site="projector", keep_ratio=0.5),
        ],
    )
    assert not plan_ok.is_noop

    # Offline relative sibling resolution of stale `mm_vision_tower`:
    ckpt_root = tmp_path / "official"
    llava_dir = ckpt_root / "llava-onevision-qwen2-0.5b-ov"
    siglip_dir = ckpt_root / "siglip-so400m-patch14-384"
    llava_dir.mkdir(parents=True)
    siglip_dir.mkdir(parents=True)
    resolved = resolve_llava_vision_tower_path(
        llava_dir, {"mm_vision_tower": "/stale/author/machine/siglip-so400m-patch14-384"}
    )
    assert resolved == str(siglip_dir.resolve())

    # Mixed `B=2` (row 0 has 0 `<image>`, row 1 has 1 `<image>`) with `[dummy0, real1]` + `tokenizer_model_max_length`:
    from omnispeed.backbones._llava_mm import expand_and_register_llava_multimodal

    class _DummyLLaVA(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.embed_tokens = torch.nn.Embedding(32, 4)
            self.config = type("Cfg", (), {"hidden_size": 4, "tokenizer_padding_side": "left", "tokenizer_model_max_length": 6})()

        def get_model(self) -> _DummyLLaVA:
            return self

    dummy_model = _DummyLLaVA()
    dummy_rt = type("RT", (), {"bind_active_request": lambda _s, _r: torch.enable_grad()})()

    def _fake_orig_prep(d_ids: torch.Tensor, _p: object, _a: object, pkv: object, _l: object, imgs: list[torch.Tensor], *_rest: object) -> tuple[object, ...]:
        # Native LLaVA would truncate to `tokenizer_model_max_length` if still set!
        max_l = dummy_model.config.tokenizer_model_max_length
        rows = []
        for r_i in range(int(d_ids.shape[0])):
            if int(d_ids[r_i, 0].item()) == -200:
                rows.append(torch.cat([imgs[r_i], torch.zeros((1, 4))], dim=0))
            else:
                rows.append(torch.zeros((2, 4)))
        m_max = max(int(r.shape[0]) for r in rows)
        if isinstance(max_l, int):
            m_max = min(m_max, max_l)
        emb = torch.zeros((len(rows), m_max, 4))
        att = torch.zeros((len(rows), m_max), dtype=torch.long)
        for r_i, r in enumerate(rows):
            rc = r[:m_max]
            emb[r_i, -int(rc.shape[0]) :] = rc
            att[r_i, -int(rc.shape[0]) :] = 1
        return None, None, att, pkv, emb, None

    dummy0_feat = torch.full((5, 4), -99.0)
    real1_feat = torch.full((5, 4), 7.5)
    mix_ids = torch.tensor([[3, 4, 5], [3, -200, 5]], dtype=torch.int64)
    req_ll = RequestState(phase="prefill")
    _, _, out_attn_ll, _, out_emb_ll, _ = expand_and_register_llava_multimodal(
        model=dummy_model, orig_prepare_fn=_fake_orig_prep, req_state=req_ll, runtime=dummy_rt,
        has_projector_hooks=False, input_ids=mix_ids, position_ids=None, attention_mask=None,
        past_key_values=None, labels=None, images=[dummy0_feat, real1_feat], modalities=["image", "image"], image_sizes=None,
    )
    assert dummy_model.config.tokenizer_model_max_length == 6
    assert out_attn_ll is not None and tuple(out_attn_ll.shape) == (2, 6)
    assert torch.equal(out_attn_ll[0], torch.tensor([0, 0, 0, 1, 1, 1], dtype=torch.long))
    # Row 1 must contain `real1_feat` (7.5), NEVER `dummy0_feat` (-99.0), truncated cleanly to `max_tok_len=6` (`1 txt + 5 vis`):
    assert torch.allclose(out_emb_ll[1, 1:6], real1_feat)
    assert req_ll.current_map("llm").host_media_counts == (5,)
