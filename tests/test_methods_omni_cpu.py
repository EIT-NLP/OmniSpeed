# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""CPU contract suite for omni primitives, 10 omni token compressors, and AudioVisualFlowProbe."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from torch import nn

import omnispeed
from omnispeed.backbones._tiny_modules import TinyLLM, TinyLLMConfig
from omnispeed.compressors.functional._omni_ops import cross_modal_cosine, temporal_linear_cka
from omnispeed.compressors.probes import av_flow
from omnispeed.compressors.probes.av_flow import AudioVisualFlowProbe
from omnispeed.compressors.prune import omni_frontend, omni_llm
from omnispeed.compressors.prune.omni_frontend import (
    APACKPruner,
    DASHPruner,
    OmniFocusPruner,
    OmniTrimPruner,
    OmniZipPruner,
)
from omnispeed.compressors.prune.omni_llm import (
    MoCoPruner,
    OmniFitPruner,
    OmniPackPruner,
    OmniSIFTPruner,
    SEATSPruner,
)
from omnispeed.core.compressor import Compressor, SiteBinding
from omnispeed.core.layout import Modality, ModalityMap
from omnispeed.core.state import PrepareContext, PreparedState, RequestState, SiteContext
from omnispeed.core.types import AttnScoreQuery, ConfigValidationError, INFER_ALL


from _factories import (
    qwen25_omni_spec as _qwen25_omni_spec,
    qwen35_hybrid_spec as _qwen35_hybrid_spec,
    qwen3_omni_moe_spec as _qwen3_omni_30b_spec,
)


def _make_projector_map(*, batch_size: int = 1, tokens_per_sample: int = 12, domain: str = "projector_video") -> ModalityMap:
    n = batch_size * tokens_per_sample
    mod = Modality.AUDIO if domain == "projector_audio" else Modality.VIDEO
    sample_id = torch.arange(batch_size, dtype=torch.int64).repeat_interleave(tokens_per_sample)
    chunk_id = (torch.arange(tokens_per_sample, dtype=torch.int64) // 3).repeat(batch_size)
    return ModalityMap(
        domain=domain,
        version=0,
        layout="packed_1d",
        batch_size=batch_size,
        seq_len=None,
        sample_id=sample_id,
        media_id=sample_id.clone(),
        chunk_id=chunk_id,
        modality=torch.full((n,), int(mod), dtype=torch.int8),
        valid_mask=torch.ones(n, dtype=torch.bool),
        protected=torch.zeros(n, dtype=torch.bool),
        native_coords=torch.arange(n, dtype=torch.int64).unsqueeze(0),
        mass=torch.ones(n, dtype=torch.float32),
        host_valid_count=n,
        host_protected_count=0,
        host_modality_counts={mod: n},
        host_unprotected_modality_counts={mod: n},
        host_media_counts=tuple(tokens_per_sample for _ in range(batch_size)),
        host_sample_valid_counts=tuple(tokens_per_sample for _ in range(batch_size)),
        host_sample_protected_counts=tuple(0 for _ in range(batch_size)),
        host_sample_modality_counts=tuple({mod: tokens_per_sample} for _ in range(batch_size)),
        host_sample_unprotected_modality_counts=tuple({mod: tokens_per_sample} for _ in range(batch_size)),
    )


def _make_omni_llm_map(
    *,
    batch_size: int = 1,
    n_text_pre: int = 2,
    n_vis: int = 12,
    n_aud: int = 8,
    n_text_post: int = 2,
    vis_mod: Modality = Modality.VIDEO,
    pad_left: int = 0,
) -> ModalityMap:
    valid_len = n_text_pre + n_vis + n_aud + n_text_post
    seq_l = pad_left + valid_len
    n = batch_size * seq_l
    row_mod = (
        [int(Modality.PAD)] * pad_left
        + [int(Modality.TEXT)] * n_text_pre
        + [int(vis_mod)] * n_vis
        + [int(Modality.AUDIO)] * n_aud
        + [int(Modality.TEXT)] * n_text_post
    )
    row_valid = [False] * pad_left + [True] * valid_len
    row_prot = [False] * pad_left + [True] * n_text_pre + [False] * (n_vis + n_aud) + [True] * n_text_post
    n_txt = n_text_pre + n_text_post
    return ModalityMap(
        domain="llm",
        version=0,
        layout="padded_3d",
        batch_size=batch_size,
        seq_len=seq_l,
        sample_id=torch.arange(batch_size, dtype=torch.int64).repeat_interleave(seq_l),
        media_id=torch.full((n,), -1, dtype=torch.int64),
        chunk_id=torch.zeros(n, dtype=torch.int64),
        modality=torch.tensor(row_mod * batch_size, dtype=torch.int8),
        valid_mask=torch.tensor(row_valid * batch_size, dtype=torch.bool),
        protected=torch.tensor(row_prot * batch_size, dtype=torch.bool),
        native_coords=torch.arange(seq_l, dtype=torch.int64).repeat(batch_size).unsqueeze(0),
        mass=torch.tensor([0.0 if not v else 1.0 for v in row_valid] * batch_size, dtype=torch.float32),
        host_valid_count=batch_size * valid_len,
        host_protected_count=batch_size * n_txt,
        host_modality_counts={Modality.TEXT: batch_size * n_txt, vis_mod: batch_size * n_vis, Modality.AUDIO: batch_size * n_aud},
        host_unprotected_modality_counts={Modality.TEXT: 0, vis_mod: batch_size * n_vis, Modality.AUDIO: batch_size * n_aud},
        host_sample_valid_counts=(valid_len,) * batch_size,
        host_sample_protected_counts=(n_txt,) * batch_size,
        host_sample_modality_counts=tuple({Modality.TEXT: n_txt, vis_mod: n_vis, Modality.AUDIO: n_aud} for _ in range(batch_size)),
        host_sample_unprotected_modality_counts=tuple({Modality.TEXT: 0, vis_mod: n_vis, Modality.AUDIO: n_aud} for _ in range(batch_size)),
    )


def _apply_action_to_map(mmap: ModalityMap, act: Any) -> ModalityMap:
    if act.kind == "select":
        assert act.keep_indices is not None
        assert torch.equal(act.keep_indices, act.keep_indices.sort().values)
        new_m, _ = mmap.apply_select(
            act.keep_indices,
            sample_counts=act.sample_counts,
            updated_modality_counts=act.modality_counts,
            updated_sample_modality_counts=act.sample_modality_counts,
            updated_media_counts=act.media_counts,
        )
        return new_m
    assert act.kind == "merge" and act.src_to_dst is not None and act.rep_indices is not None
    assert torch.equal(act.rep_indices, act.rep_indices.sort().values)
    new_m, _, _ = mmap.apply_merge(
        act.src_to_dst,
        act.weights,
        num_out=act.num_out,
        position_policy="anchor",
        rep_indices=act.rep_indices,
        sample_counts=act.sample_counts,
        updated_modality_counts=act.modality_counts,
        updated_sample_modality_counts=act.sample_modality_counts,
        updated_media_counts=act.media_counts,
    )
    return new_m


def test_cross_modal_cosine_nan_chunking_empty_and_dim_mismatch() -> None:
    torch.manual_seed(11)
    xp = torch.randn(15, 8)
    xg = torch.randn(7, 8)
    vp = torch.ones(15, dtype=torch.bool)
    vg = torch.ones(7, dtype=torch.bool)
    vp[3] = False
    vg[2] = False
    xp_nan = xp.clone()
    xg_nan = xg.clone()
    xp_nan[3] = float("nan")
    xg_nan[2] = float("nan")

    for reduce in ("max", "mean", "top_k"):
        ref = cross_modal_cosine(xp_nan, xg_nan, reduce=reduce, top_k=3, valid_primary=vp, valid_guide=vg, chunk_size=1024)
        chk = cross_modal_cosine(xp_nan, xg_nan, reduce=reduce, top_k=3, valid_primary=vp, valid_guide=vg, chunk_size=4)
        assert ref.shape == (15,) and ref.dtype == torch.float32
        assert torch.isfinite(ref).all()
        assert float(ref[3]) == 0.0
        assert torch.allclose(ref, chk, atol=1e-6)

    # Empty guide and all-invalid guide return zeros:
    z_empty = cross_modal_cosine(xp, torch.empty(0, 8))
    assert torch.equal(z_empty, torch.zeros(15, dtype=torch.float32))
    z_inv = cross_modal_cosine(xp, xg, valid_guide=torch.zeros(7, dtype=torch.bool))
    assert torch.equal(z_inv, torch.zeros(15, dtype=torch.float32))

    # top_k > valid guide count stays finite:
    tk_big = cross_modal_cosine(xp, xg, reduce="top_k", top_k=20, valid_guide=vg)
    assert torch.isfinite(tk_big).all()

    # Dimension mismatch raises ValueError:
    with pytest.raises(ValueError, match="dimension mismatch"):
        cross_modal_cosine(xp, torch.randn(7, 6))


def test_temporal_linear_cka_invariance_orthogonal_diff_dims_and_zero_variance() -> None:
    torch.manual_seed(22)
    xa = torch.randn(16, 6)

    # Identical streams -> ~1.0 (clamped <= 1.0):
    cka_id = temporal_linear_cka(xa, xa, num_bins=8)
    assert cka_id.ndim == 0 and cka_id.dtype == torch.float32
    assert 0.999 <= float(cka_id) <= 1.0

    # Different feature dims D_a != D_b via orthonormal projection + isotropic scaling -> ~1.0:
    q_mat, _ = torch.linalg.qr(torch.randn(12, 6))
    xb_proj = (xa @ q_mat.t()) * 7.5 + 3.0  # [16, 12]
    cka_diff_dim = temporal_linear_cka(xa, xb_proj, num_bins=8)
    assert 0.999 <= float(cka_diff_dim) <= 1.0

    # Variable lengths N_a != N_b (2x upsampled temporal stream) -> ~1.0:
    xb_up = xb_proj.repeat_interleave(2, dim=0)  # [32, 12]
    cka_var_len = temporal_linear_cka(xa, xb_up, num_bins=8)
    assert 0.999 <= float(cka_var_len) <= 1.0

    # Orthogonal Gram structure across bins -> ~0.0:
    # A changes along bin pairs (0,1 vs 2,3), B alternates inside each pair (even vs odd) -> orthogonal centered Gram!
    a_orth = torch.tensor([[1.0, 0.0], [1.0, 0.0], [-1.0, 0.0], [-1.0, 0.0]])
    b_orth = torch.tensor([[1.0, 0.0, 0.0], [-1.0, 0.0, 0.0], [1.0, 0.0, 0.0], [-1.0, 0.0, 0.0]])
    cka_orth = temporal_linear_cka(a_orth, b_orth, num_bins=4)
    assert float(cka_orth) < 1e-5

    # Zero-variance / constant inputs -> exact 0.0 (never NaN, even with large offset or N < num_bins):
    for const_x in (
        torch.zeros(16, 6),
        torch.ones(16, 6),
        torch.full((16, 6), 3141.5926),
        torch.full((3, 6), 42.0),
    ):
        cka_c = temporal_linear_cka(const_x, xa, num_bins=8)
        assert torch.isfinite(cka_c) and float(cka_c) == 0.0

    # Invalid NaN slots masked cleanly:
    xa_nan = xa.clone()
    va = torch.ones(16, dtype=torch.bool)
    va[0] = False
    xa_nan[0] = float("nan")
    cka_masked = temporal_linear_cka(xa_nan, xa_nan, num_bins=6, valid_a=va, valid_b=va)
    assert torch.isfinite(cka_masked) and 0.999 <= float(cka_masked) <= 1.0
    assert float(temporal_linear_cka(xa, xa, num_bins=6, valid_a=torch.zeros(16, dtype=torch.bool))) == 0.0


def test_bindings_cross_tower_scheduling_and_hybrid_auto_snap() -> None:
    q25 = _qwen25_omni_spec()
    q3m = _qwen3_omni_30b_spec()
    q35 = _qwen35_hybrid_spec()

    for spec in (q25, q3m):
        # Unidirectional cross-tower depends_on_towers:
        oz = OmniZipPruner()
        b_oz = oz.bindings(spec)
        assert any(b.site == "projector" and b.depends_on_towers == ("audio",) for b in b_oz)
        assert omnispeed.bind(spec, [oz]).tower_execution_order() == ("audio", "vision")

        ap = APACKPruner(audio_prune_layer=2)
        b_ap = ap.bindings(spec)
        assert any(b.site == "projector" and b.depends_on_towers == ("audio",) for b in b_ap)
        assert omnispeed.bind(spec, [ap]).tower_execution_order() == ("audio", "vision")

        osift = OmniSIFTPruner(mode="similarity_approx")
        b_os = osift.bindings(spec)
        assert any(b.site == "projector_audio" and b.depends_on_towers == ("vision",) for b in b_os)
        assert omnispeed.bind(spec, [osift]).tower_execution_order() == ("vision", "audio")

        # Bidirectional joint audio-visual methods bind llm.layer.0.block:pre:
        for cls in (DASHPruner, OmniFocusPruner, OmniTrimPruner):
            inst = cls()
            bs = inst.bindings(spec)
            assert len(bs) == 1 and bs[0].site == "llm.layer.0.block" and bs[0].timing == "pre"
            assert not omnispeed.bind(spec, [inst]).is_noop

        # Multi-stage & LLM omni pruners + probe bind cleanly on both Qwen2.5-Omni & Qwen3-Omni-30B-A3B:
        for inst in (SEATSPruner(), OmniPackPruner(), OmniFitPruner(), MoCoPruner(), AudioVisualFlowProbe()):
            plan = omnispeed.bind(spec, [inst])
            assert not plan.is_noop

    # Hybrid Qwen3.5 full-attn auto_snap (layer 2 is linear -> snaps to full_attention layer 3):
    for inst in (
        SEATSPruner(mid_layer=2, withdraw_layer=None, auto_snap_full_attn=True),
        OmniPackPruner(llm_layer=2, auto_snap_full_attn=True),
        OmniFitPruner(stages=(2,), auto_snap_full_attn=True),
        MoCoPruner(audio_layer=1, vision_layer=2, auto_snap_full_attn=True),
    ):
        plan_h = omnispeed.bind(q35, [inst])
        assert "llm.layer.3.block" in plan_h.touched_sites("llm")

    # Strict auto_snap_full_attn=False rejects linear layer 2:
    with pytest.raises(ConfigValidationError):
        omnispeed.bind(q35, [MoCoPruner(audio_layer=2, vision_layer=3, auto_snap_full_attn=False)])

    # AudioVisualFlowProbe filters linear-attention layers on hybrid Qwen3.5 (only full-attn 3 & 7 for attn):
    probe_h = AudioVisualFlowProbe(num_bins=4)
    pb_h = probe_h.bindings(q35)
    assert [b.site for b in pb_h if b.site.endswith(".attn")] == ["llm.layer.3.attn", "llm.layer.7.attn"]
    assert len([b for b in pb_h if b.site.endswith(".block")]) == 8


@pytest.mark.parametrize("batch_size", [1, 2])
def test_all_10_omni_compressors_forward_b1_b2_reduction_and_text_preservation(batch_size: int) -> None:
    torch.manual_seed(33)
    spec = _qwen25_omni_spec()

    # 1. Cross-tower frontend methods: OmniZip, APACK (projector + deferred LLM audio), OmniSIFT (approx):
    aud_map = _make_projector_map(batch_size=batch_size, tokens_per_sample=12, domain="projector_audio")
    vis_map = _make_projector_map(batch_size=batch_size, tokens_per_sample=12, domain="projector_video")
    h_aud = torch.randn(aud_map.num_tokens, 16)
    h_vis = torch.randn(vis_map.num_tokens, 16)

    # OmniZip: projector_audio(read_only, grad-safe detach) -> projector(prune/merge)
    oz = OmniZipPruner(keep_ratio=0.5, num_bins=4, merge_dropped=True)
    oz.bindings(spec)
    req_oz = RequestState(phase="prefill")
    assert oz.on_post_site(SiteContext(site="projector_audio", timing="post", phase="prefill", call_key="a", hidden=h_aud.clone().requires_grad_(True), modality_map=aud_map, request_state=req_oz, compressor_id=id(oz))) is None
    assert all(not t.requires_grad for lst in req_oz.state_for(id(oz)).values() for t in lst)
    act_oz = oz.on_post_site(SiteContext(site="projector", timing="post", phase="prefill", call_key="v", hidden=h_vis, modality_map=vis_map, request_state=req_oz, compressor_id=id(oz)))
    assert act_oz is not None
    new_oz = _apply_action_to_map(vis_map, act_oz)
    assert new_oz.host_valid_count == vis_map.host_valid_count // 2

    # APACK: projector_audio -> projector (CKA with different dim D_a=12 != D_v=16) -> LLM audio prune
    ap = APACKPruner(video_keep_ratio=0.5, audio_keep_ratio=0.5, audio_prune_layer=2, num_bins=4)
    ap.bindings(spec)
    req_ap = RequestState(phase="prefill")
    h_aud_diff = torch.randn(aud_map.num_tokens, 12)
    assert ap.on_post_site(SiteContext(site="projector_audio", timing="post", phase="prefill", call_key="a", hidden=h_aud_diff, modality_map=aud_map, request_state=req_ap, compressor_id=id(ap))) is None
    act_ap_v = ap.on_post_site(SiteContext(site="projector", timing="post", phase="prefill", call_key="v", hidden=h_vis, modality_map=vis_map, request_state=req_ap, compressor_id=id(ap)))
    assert act_ap_v is not None and _apply_action_to_map(vis_map, act_ap_v).host_valid_count == vis_map.host_valid_count // 2

    llm_map = _make_omni_llm_map(batch_size=batch_size, n_text_pre=2, n_vis=12, n_aud=8, n_text_post=2, pad_left=(2 if batch_size == 2 else 0))
    h_llm = torch.randn(batch_size, llm_map.seq_len, 16)
    ap_q = [s for b in ap.bindings(spec) if b.site == "llm.layer.2.block" for s in b.signals][0]
    req_ap.signals[("llm", "llm.layer.2.block", ap_q)] = torch.rand(batch_size, llm_map.seq_len)
    act_ap_a = ap.on_post_site(SiteContext(site="llm.layer.2.block", timing="post", phase="prefill", call_key="llm", hidden=h_llm, modality_map=llm_map, request_state=req_ap, compressor_id=id(ap)))
    assert act_ap_a is not None
    new_ap_a = _apply_action_to_map(llm_map, act_ap_a)
    assert new_ap_a.count(Modality.AUDIO) == batch_size * 4
    assert new_ap_a.count(Modality.VIDEO) == batch_size * 12  # Video untouched at deferred audio site
    assert new_ap_a.count(Modality.TEXT) == batch_size * 4

    # 2. Joint llm.layer.0.block:pre methods: DASH, OmniFocus, OmniTrim
    for comp in (
        DASHPruner(keep_ratio=0.5, num_chunks=4, merge_dropped=True),
        OmniFocusPruner(keep_ratio=0.5, audio_share=0.4, num_blocks=4),
        OmniTrimPruner(keep_ratio=0.5, merge_dropped=True),
    ):
        comp.bindings(spec)
        ctx0 = SiteContext(site="llm.layer.0.block", timing="pre", phase="prefill", call_key="l0", hidden=h_llm, modality_map=llm_map, request_state=RequestState(phase="prefill"), compressor_id=id(comp))
        act0 = comp.on_pre_site(ctx0)
        assert act0 is not None, f"{type(comp).__name__} returned None"
        new_m0 = _apply_action_to_map(llm_map, act0)
        assert new_m0.host_valid_count < llm_map.host_valid_count
        assert new_m0.count(Modality.TEXT) == batch_size * 4
        assert new_m0.count(Modality.VIDEO) < batch_size * 12
        assert new_m0.count(Modality.AUDIO) < batch_size * 8

    # OmniFocus audio_share quota balancing: higher audio_share allocates strictly more audio tokens:
    f_lo, f_hi = OmniFocusPruner(keep_ratio=0.5, audio_share=0.2), OmniFocusPruner(keep_ratio=0.5, audio_share=0.8)
    m_lo = _apply_action_to_map(llm_map, f_lo.on_pre_site(SiteContext(site="llm.layer.0.block", timing="pre", phase="prefill", call_key="l0", hidden=h_llm, modality_map=llm_map, request_state=RequestState(phase="prefill"), compressor_id=id(f_lo))))
    m_hi = _apply_action_to_map(llm_map, f_hi.on_pre_site(SiteContext(site="llm.layer.0.block", timing="pre", phase="prefill", call_key="l0", hidden=h_llm, modality_map=llm_map, request_state=RequestState(phase="prefill"), compressor_id=id(f_hi))))
    assert m_hi.count(Modality.AUDIO) > m_lo.count(Modality.AUDIO)

    # 3. LLM & multi-stage methods: SEATS, OmniPack, OmniFit, MoCo
    for comp in (
        SEATSPruner(frontend_keep_ratio=0.75, mid_keep_ratio=0.5, withdraw_keep_ratio=0.5, mid_layer=1, withdraw_layer=3),
        OmniPackPruner(frontend_keep_ratio=0.75, llm_keep_ratio=0.5, llm_layer=2),
        OmniFitPruner(keep_ratio=0.5, stages=(1, 2)),
        MoCoPruner(audio_layer=1, vision_layer=2, audio_keep_ratio=0.5, vision_keep_ratio=0.5),
    ):
        bs = comp.bindings(spec)
        req_c = RequestState(phase="prefill")
        cur_map = llm_map
        for b in bs:
            if b.site == "projector":
                act_p = comp.on_post_site(SiteContext(site="projector", timing="post", phase="prefill", call_key="pv", hidden=h_vis, modality_map=vis_map, request_state=req_c, compressor_id=id(comp)))
                assert act_p is not None and _apply_action_to_map(vis_map, act_p).host_valid_count < vis_map.host_valid_count
            elif b.site == "projector_audio":
                act_pa = comp.on_post_site(SiteContext(site="projector_audio", timing="post", phase="prefill", call_key="pa", hidden=h_aud, modality_map=aud_map, request_state=req_c, compressor_id=id(comp)))
                assert act_pa is not None and _apply_action_to_map(aud_map, act_pa).host_valid_count < aud_map.host_valid_count
            elif b.site.startswith("llm."):
                for sig in b.signals:
                    if isinstance(sig, AttnScoreQuery):
                        req_c.signals[("llm", b.site, sig)] = torch.rand(batch_size, cur_map.seq_len)
                h_cur = torch.randn(batch_size, cur_map.seq_len, 16)
                act_l = comp.on_post_site(SiteContext(site=b.site, timing="post", phase="prefill", call_key="llm", hidden=h_cur, modality_map=cur_map, request_state=req_c, compressor_id=id(comp)))
                assert act_l is not None, f"{type(comp).__name__} returned None at {b.site}"
                cur_map = _apply_action_to_map(cur_map, act_l)
                assert cur_map.count(Modality.TEXT) == batch_size * 4
        assert cur_map.host_valid_count < llm_map.host_valid_count
        if isinstance(comp, MoCoPruner):
            assert cur_map.count(Modality.AUDIO) == batch_size * 4
            assert cur_map.count(Modality.VIDEO) == batch_size * 6


def test_omnisift_ste_router_fail_fast_train_grad_prepare_and_similarity_approx() -> None:
    torch.manual_seed(44)
    spec = _qwen25_omni_spec()
    vis_map = _make_projector_map(batch_size=2, tokens_per_sample=10, domain="projector_video")
    aud_map = _make_projector_map(batch_size=2, tokens_per_sample=12, domain="projector_audio")
    h_vis = torch.randn(vis_map.num_tokens, 32)
    h_aud = torch.randn(aud_map.num_tokens, 32)

    # 1. Fail-fast on inference when mode='ste_router' and weights_loaded=False:
    sift_untrained = OmniSIFTPruner(keep_ratio=0.5, mode="ste_router", weights_loaded=False)
    sift_untrained.bindings(spec)
    req_inf = RequestState(phase="prefill")
    assert sift_untrained.on_post_site(SiteContext(site="projector", timing="post", phase="prefill", call_key="v", hidden=h_vis, modality_map=vis_map, request_state=req_inf, compressor_id=id(sift_untrained))) is None
    with pytest.raises(ConfigValidationError, match="weights_loaded"):
        sift_untrained.on_post_site(SiteContext(site="projector_audio", timing="post", phase="prefill", call_key="a", hidden=h_aud, modality_map=aud_map, request_state=req_inf, compressor_id=id(sift_untrained)))

    # 2. Train phase works, attaches submodule via PrepareContext.attach_submodule, & produces gradients:
    class _FakeRt:
        def __init__(self, mod: nn.Module) -> None:
            self.mod = mod
            self.attached: list[tuple[nn.Module, str, nn.Module]] = []

        def locate_site_module(self, site: str, role: str = "site") -> nn.Module:
            assert site == "projector_audio"
            return self.mod

        def apply_managed_submodule_patch(self, owner: nn.Module, attr: str, module: nn.Module, *, attach_only: bool) -> None:
            assert attach_only is True
            setattr(owner, attr, module)
            self.attached.append((owner, attr, module))

    fake_aud_proj = nn.Linear(32, 32)
    fake_rt = _FakeRt(fake_aud_proj)
    pctx = PrepareContext(spec=spec, prepared_state=PreparedState(), _runtime=fake_rt)
    sift_untrained.on_prepare(pctx)
    assert len(fake_rt.attached) == 1 and hasattr(fake_aud_proj, "_omnisift_ste_router")

    req_tr = RequestState(phase="train")
    assert sift_untrained.on_post_site(SiteContext(site="projector", timing="post", phase="train", call_key="v", hidden=h_vis, modality_map=vis_map, request_state=req_tr, compressor_id=id(sift_untrained))) is None
    act_tr = sift_untrained.on_post_site(SiteContext(site="projector_audio", timing="post", phase="train", call_key="a", hidden=h_aud.requires_grad_(True), modality_map=aud_map, request_state=req_tr, compressor_id=id(sift_untrained)))
    assert act_tr is not None and _apply_action_to_map(aud_map, act_tr).host_valid_count == aud_map.host_valid_count // 2
    assert "omnisift_ste_gate" in req_tr.trainable_outputs and len(req_tr.aux_losses) == 1
    loss = req_tr.aux_losses[0] + 0.01 * req_tr.trainable_outputs["omnisift_ste_gate"].mean()
    loss.backward()
    router_mod = fake_rt.attached[0][2]
    assert any(p.grad is not None and float(p.grad.abs().sum()) > 0.0 for p in router_mod.parameters())

    # 3. Inference succeeds once weights_loaded=True:
    sift_untrained.weights_loaded = True
    act_loaded = sift_untrained.on_post_site(SiteContext(site="projector_audio", timing="post", phase="prefill", call_key="a", hidden=h_aud.detach(), modality_map=aud_map, request_state=req_inf, compressor_id=id(sift_untrained)))
    assert act_loaded is not None and _apply_action_to_map(aud_map, act_loaded).host_valid_count == aud_map.host_valid_count // 2
    sift_untrained.on_teardown(pctx)

    # 4. Explicit training-free mode='similarity_approx' runs in inference without weights_loaded:
    sift_approx = OmniSIFTPruner(keep_ratio=0.5, mode="similarity_approx", weights_loaded=False)
    sift_approx.bindings(spec)
    req_apx = RequestState(phase="prefill")
    assert sift_approx.on_post_site(SiteContext(site="projector", timing="post", phase="prefill", call_key="v", hidden=h_vis, modality_map=vis_map, request_state=req_apx, compressor_id=id(sift_approx))) is None
    act_apx = sift_approx.on_post_site(SiteContext(site="projector_audio", timing="post", phase="prefill", call_key="a", hidden=h_aud.detach(), modality_map=aud_map, request_state=req_apx, compressor_id=id(sift_approx)))
    assert act_apx is not None and _apply_action_to_map(aud_map, act_apx).host_valid_count == aud_map.host_valid_count // 2


class _InjectOmniModality(Compressor):
    """Test helper marking TEXT + VISION + AUDIO tokens on TinyLLM without mutating hidden states."""

    def __init__(self, mod_row: list[int]) -> None:
        self._mod_row = mod_row

    def bindings(self, spec: Any) -> tuple[SiteBinding, ...]:
        del spec
        return (SiteBinding(site="llm.layer.0.block", phases=INFER_ALL, timing="pre", mode="read_only"),)

    def on_pre_site(self, ctx: SiteContext) -> None:
        cur = ctx.modality_map
        reps = cur.batch_size
        mods = torch.tensor(self._mod_row * reps, dtype=torch.int8, device=cur.modality.device)
        cur.modality.copy_(mods)


def test_audio_visual_flow_probe_bit_identical_parity_and_results() -> None:
    torch.manual_seed(55)
    cfg = TinyLLMConfig(vocab_size=64, hidden_size=16, intermediate_size=32, num_hidden_layers=3, num_attention_heads=4, num_key_value_heads=2)
    model = TinyLLM(cfg).eval()
    ids = torch.randint(1, 64, (2, 16))
    mod_row = [int(Modality.TEXT)] * 2 + [int(Modality.VISION)] * 6 + [int(Modality.AUDIO)] * 6 + [int(Modality.TEXT)] * 2

    with torch.no_grad():
        base_out = model(ids, use_cache=False)

    probe = AudioVisualFlowProbe(num_bins=4)
    with omnispeed.apply(model, [_InjectOmniModality(mod_row), probe]) as rt:
        with torch.no_grad():
            probe_out = model(ids, use_cache=False)
        assert torch.equal(base_out.logits, probe_out.logits)
        summary = rt.results["av_flow"]
        attn_by_l = summary["attn_mass_by_modality"]
        cka_by_l = summary["temporal_cka_by_layer"]
        assert set(attn_by_l.keys()) == {0, 1, 2}
        assert set(cka_by_l.keys()) == {0, 1, 2}
        for l_idx in (0, 1, 2):
            m = attn_by_l[l_idx]
            assert set(m.keys()) == {"vision_mass", "audio_mass", "text_mass", "total_mass"}
            assert all(isinstance(v, torch.Tensor) and v.ndim == 0 and torch.isfinite(v) for v in m.values())
            assert torch.allclose(m["vision_mass"] + m["audio_mass"] + m["text_mass"], m["total_mass"], atol=1e-5)
            cka_v = cka_by_l[l_idx]
            assert isinstance(cka_v, torch.Tensor) and cka_v.ndim == 0 and torch.isfinite(cka_v)
            assert 0.0 <= float(cka_v) <= 1.0

    # Absent audio modality -> CKA returns 0.0 (never NaN):
    mod_no_audio = [int(Modality.TEXT)] * 2 + [int(Modality.VISION)] * 12 + [int(Modality.TEXT)] * 2
    probe_no_a = AudioVisualFlowProbe(num_bins=4)
    with omnispeed.apply(model, [_InjectOmniModality(mod_no_audio), probe_no_a]) as rt2:
        with torch.no_grad():
            _ = model(ids, use_cache=False)
        for l_idx in (0, 1, 2):
            assert float(rt2.results["av_flow"]["temporal_cka_by_layer"][l_idx]) == 0.0
            assert float(rt2.results["av_flow"]["attn_mass_by_modality"][l_idx]["audio_mass"]) == 0.0


def test_omni_catalog_membership_and_domain_tags() -> None:
    from omnispeed.compressors._catalog import BUILTIN_COMPRESSOR_CATALOG, BUILTIN_METHOD_PROVENANCE

    expected_fe = {"omnizip", "dash_omni", "apack", "omnifocus", "omnitrim"}
    expected_llm = {"seats", "omnipack", "omnifit", "moco_omni", "omnisift"}
    expected_probe = {"av_flow_probe"}
    fe_keys = {k for k, (m, _) in BUILTIN_COMPRESSOR_CATALOG.items() if m == omni_frontend.__name__}
    llm_keys = {k for k, (m, _) in BUILTIN_COMPRESSOR_CATALOG.items() if m == omni_llm.__name__}
    probe_keys = {k for k, (m, _) in BUILTIN_COMPRESSOR_CATALOG.items() if m == av_flow.__name__}
    assert fe_keys == expected_fe
    assert llm_keys == expected_llm
    assert probe_keys == expected_probe
    for key in fe_keys | llm_keys | probe_keys:
        prov = BUILTIN_METHOD_PROVENANCE[key]
        assert prov.kind == "clean_room" and prov.domain_tags == ("omni",)
        assert prov.category == ("probe" if key == "av_flow_probe" else "token")
