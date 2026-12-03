# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""CPU contract suite for video operation compression methods (STC, ComputeOnce, VideoNSA, AdaSpark)."""

from __future__ import annotations

from typing import Any

import pytest
import torch
from torch import nn
from torch.nn import functional as F

from _factories import make_tiny_llm, qwen25_vl_spec as _qwen25_vl_spec, qwen35_hybrid_spec as _qwen35_hybrid_spec
import omnispeed
from omnispeed._runtime.attn import run_attn_site_impl
from omnispeed._runtime.ffn import run_ffn_site_impl
from omnispeed._runtime.stream import execute_block_site_impl
from omnispeed.compressors._catalog import BUILTIN_COMPRESSOR_CATALOG, BUILTIN_METHOD_PROVENANCE
from omnispeed.compressors.replace.video_ops import (
    AdaSparkCompressor,
    ComputeOnceCompressor,
    STCCompressor,
    VideoNSAReplace,
)
from omnispeed.core.layout import Modality, ModalityMap
from omnispeed.core.state import LayeredCache, RequestState, SiteContext
from omnispeed.core.types import ConfigValidationError

pytestmark = pytest.mark.usefixtures("one_cpu_thread")


def _tiny_model(num_layers: int = 2, hidden: int = 16, inter: int = 32, heads: int = 4, kv_heads: int = 2):
    return make_tiny_llm(
        vocab_size=64,
        num_hidden_layers=num_layers,
        hidden_size=hidden,
        intermediate_size=inter,
        num_attention_heads=heads,
        num_key_value_heads=kv_heads,
        seed=17,
    )


def _make_video_block_map(
    *, batch_size: int = 1, num_frames: int = 3, patches_per_frame: int = 4, layout: str = "padded_3d", domain: str = "llm"
) -> ModalityMap:
    per_sample = num_frames * patches_per_frame
    n = batch_size * per_sample
    sample_id = torch.arange(batch_size, dtype=torch.int64).repeat_interleave(per_sample)
    chunk_id = torch.arange(num_frames, dtype=torch.int64).repeat_interleave(patches_per_frame).repeat(batch_size)
    return ModalityMap(
        domain=domain, version=0, layout=layout, batch_size=batch_size,
        seq_len=(per_sample if layout == "padded_3d" else None),
        sample_id=sample_id, media_id=sample_id.clone(), chunk_id=chunk_id,
        modality=torch.full((n,), int(Modality.VIDEO), dtype=torch.int8),
        valid_mask=torch.ones(n, dtype=torch.bool),
        protected=torch.zeros(n, dtype=torch.bool),
        native_coords=torch.arange(per_sample, dtype=torch.int64).repeat(batch_size).unsqueeze(0),
        mass=torch.ones(n, dtype=torch.float32),
        host_valid_count=n, host_protected_count=0,
        host_modality_counts={Modality.VIDEO: n},
        host_unprotected_modality_counts={Modality.VIDEO: n},
        host_chunk_counts=(patches_per_frame,) * (batch_size * num_frames),
        host_sample_valid_counts=(per_sample,) * batch_size,
        host_sample_protected_counts=(0,) * batch_size,
        host_sample_modality_counts=tuple({Modality.VIDEO: per_sample} for _ in range(batch_size)),
        host_sample_unprotected_modality_counts=tuple({Modality.VIDEO: per_sample} for _ in range(batch_size)),
    )


def _make_llm_video_map(*, batch_size: int = 1, n_text_pre: int = 2, n_video: int = 12, n_text_post: int = 2) -> ModalityMap:
    seq_l = n_text_pre + n_video + n_text_post
    n = batch_size * seq_l
    row_mod = [int(Modality.TEXT)] * n_text_pre + [int(Modality.VIDEO)] * n_video + [int(Modality.TEXT)] * n_text_post
    row_chunk = [0] * n_text_pre + [i // 4 for i in range(n_video)] + [0] * n_text_post
    row_prot = [True] * n_text_pre + [False] * n_video + [True] * n_text_post
    n_prot = n_text_pre + n_text_post
    return ModalityMap(
        domain="llm", version=0, layout="padded_3d", batch_size=batch_size, seq_len=seq_l,
        sample_id=torch.arange(batch_size, dtype=torch.int64).repeat_interleave(seq_l),
        media_id=torch.cat([torch.where(torch.tensor(row_mod) == int(Modality.VIDEO), b, -1) for b in range(batch_size)]),
        chunk_id=torch.tensor(row_chunk * batch_size, dtype=torch.int64),
        modality=torch.tensor(row_mod * batch_size, dtype=torch.int8),
        valid_mask=torch.ones(n, dtype=torch.bool),
        protected=torch.tensor(row_prot * batch_size, dtype=torch.bool),
        native_coords=torch.arange(seq_l, dtype=torch.int64).repeat(batch_size).unsqueeze(0),
        mass=torch.ones(n, dtype=torch.float32),
        host_valid_count=n, host_protected_count=batch_size * n_prot,
        host_modality_counts={Modality.TEXT: batch_size * n_prot, Modality.VIDEO: batch_size * n_video},
        host_unprotected_modality_counts={Modality.TEXT: 0, Modality.VIDEO: batch_size * n_video},
        host_sample_valid_counts=(seq_l,) * batch_size,
        host_sample_protected_counts=(n_prot,) * batch_size,
        host_sample_modality_counts=tuple({Modality.TEXT: n_prot, Modality.VIDEO: n_video} for _ in range(batch_size)),
        host_sample_unprotected_modality_counts=tuple({Modality.TEXT: 0, Modality.VIDEO: n_video} for _ in range(batch_size)),
    )


def _attn_proj_kwargs(hidden: int = 16, heads: int = 4, kv_heads: int = 2, seed: int = 11) -> dict[str, Any]:
    torch.manual_seed(seed)
    head_dim = hidden // heads
    return dict(
        q_proj=nn.Linear(hidden, heads * head_dim, bias=False),
        k_proj=nn.Linear(hidden, kv_heads * head_dim, bias=False),
        v_proj=nn.Linear(hidden, kv_heads * head_dim, bias=False),
        o_proj=nn.Linear(heads * head_dim, hidden, bias=False),
        num_heads=heads,
        num_kv_heads=kv_heads,
        head_dim=head_dim,
        scaling=head_dim ** -0.5,
        apply_rope_fn=lambda q, k, qr=None, kr=None: (q, k),
    )


def _dense_causal_attn(hidden: torch.Tensor, kw: dict[str, Any], *, past_kv: tuple[torch.Tensor, torch.Tensor] | None = None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    bsz, q_len, _ = hidden.shape
    h_cnt, kv_cnt, h_dim = kw["num_heads"], kw["num_kv_heads"], kw["head_dim"]
    q = kw["q_proj"](hidden).view(bsz, q_len, h_cnt, h_dim).transpose(1, 2)
    k = kw["k_proj"](hidden).view(bsz, q_len, kv_cnt, h_dim).transpose(1, 2)
    v = kw["v_proj"](hidden).view(bsz, q_len, kv_cnt, h_dim).transpose(1, 2)
    q, k = kw["apply_rope_fn"](q, k, None, None)
    if past_kv is not None:
        k_all = torch.cat((past_kv[0], k), dim=2)
        v_all = torch.cat((past_kv[1], v), dim=2)
    else:
        k_all, v_all = k, v
    grp = h_cnt // kv_cnt
    kr = k_all.repeat_interleave(grp, dim=1) if grp > 1 else k_all
    vr = v_all.repeat_interleave(grp, dim=1) if grp > 1 else v_all
    kv_tot = kr.shape[2]
    past_len = kv_tot - q_len
    k_pos = torch.arange(kv_tot)[None, :]
    q_pos = past_len + torch.arange(q_len)[:, None]
    allow = (k_pos <= q_pos)[None, None, :, :]
    scores = (q.float() @ kr.float().transpose(-1, -2) * kw["scaling"]).masked_fill(~allow, float("-inf"))
    probs = torch.softmax(scores, dim=-1).to(vr.dtype)
    ctx_out = (probs @ vr).transpose(1, 2).contiguous().view(bsz, q_len, h_cnt * h_dim)
    return kw["o_proj"](ctx_out), k_all, v_all


# =============================================================================
# 1. Catalog, Provenance, Signature & Knob Roundtrip Hygiene
# =============================================================================


def test_video_op_catalog_membership_and_knobs() -> None:
    expected_keys = {"stc", "compute_once", "video_nsa", "adaspark"}
    vo_keys = {k for k, (m, _) in BUILTIN_COMPRESSOR_CATALOG.items() if m == "omnispeed.compressors.replace.video_ops"}
    assert vo_keys == expected_keys
    cls_map = {
        "stc": STCCompressor,
        "compute_once": ComputeOnceCompressor,
        "video_nsa": VideoNSAReplace,
        "adaspark": AdaSparkCompressor,
    }
    for key, cls in cls_map.items():
        prov = BUILTIN_METHOD_PROVENANCE[key]
        assert prov.kind == "clean_room" and prov.category == "operation" and "video" in prov.domain_tags
        inst = cls()
        assert hasattr(inst, "token_scope")
        raw_knobs = dict(inst.knobs())
        inst.set_knobs(**raw_knobs)
        assert dict(inst.knobs()) == raw_knobs


def test_hybrid_and_multimodal_spec_bindings() -> None:
    q25_spec = _qwen25_vl_spec()
    stc = STCCompressor(prune_ratio=0.5)
    stc_sites = [b.site for b in stc.bindings(q25_spec)]
    assert "vision.layer.0.block" in stc_sites and "projector" in stc_sites

    hyb_spec = _qwen35_hybrid_spec()
    co = ComputeOnceCompressor(attn_carrier_ratio=0.5, ffn_carrier_ratio=0.5)
    co_bindings = co.bindings(hyb_spec)
    attn_sites = [b.site for b in co_bindings if b.site.endswith(".attn")]
    ffn_sites = [b.site for b in co_bindings if b.site.endswith(".ffn")]
    assert attn_sites == ["llm.layer.3.attn", "llm.layer.7.attn"]
    assert len(ffn_sites) == 8
    assert pytest.approx(co.sharing_level(8), abs=1e-6) == 0.5

    vnsa = VideoNSAReplace(weights_loaded=True)
    assert [b.site for b in vnsa.bindings(hyb_spec)] == ["llm.layer.3.attn", "llm.layer.7.attn"]

    ada = AdaSparkCompressor(keep_channel_ratio=0.5, token_keep_ratio=0.5, prune_layer=1)
    ada_sites = [b.site for b in ada.bindings(hyb_spec)]
    assert "llm.layer.3.block" in ada_sites  # auto-snapped to nearest full-attention layer


# =============================================================================
# 2. STCCompressor Tests (Offline Multi-Frame + Streaming Cross-Call + Replay)
# =============================================================================


@pytest.mark.parametrize("bsz,layout,seq_dim", [(1, "padded_3d", 1), (2, "padded_3d", 1), (1, "packed_1d", 0)])
def test_stc_offline_multiframe_causal_reuse_ascending_idx_and_op_count(bsz: int, layout: str, seq_dim: int) -> None:
    torch.manual_seed(21)
    num_frames, p_size, width = 3, 4, 8
    mmap = _make_video_block_map(batch_size=bsz, num_frames=num_frames, patches_per_frame=p_size, layout=layout)
    comp = STCCompressor(recompute_ratio=0.5, min_recompute=1, site="llm.layer.0.block")
    model = _tiny_model(num_layers=1, hidden=width, inter=16, heads=2, kv_heads=2)

    # Frame 0: base; Frame 1: identical to frame 0 except patches 1 and 3 changed; Frame 2: completely static (= Frame 1).
    f0 = torch.randn(bsz, p_size, width)
    f1 = f0.clone()
    f1[:, [1, 3], :] += 5.0
    f2 = f1.clone()
    h = torch.cat((f0, f1, f2), dim=1)
    if layout == "packed_1d":
        h = h.reshape(-1, width)
    h = h.requires_grad_(True)

    seen_indices: list[torch.Tensor] = []

    def _native_block(x: torch.Tensor, active_idx: torch.Tensor | None) -> tuple[torch.Tensor]:
        if active_idx is not None:
            assert torch.equal(active_idx, active_idx.sort().values), "recompute_idx must be strictly ascending"
            seen_indices.append(active_idx.detach().clone())
        return (x * 2.0 + 1.0,)

    with omnispeed.apply(model, [comp]) as rt:
        req = RequestState(phase="train")
        req.register_domain(mmap)
        out = execute_block_site_impl(
            rt, req_state=req, site="llm.layer.0.block", call_key=0,
            hidden_states=h, domain="llm", run_native=_native_block, seq_dim=seq_dim,
        )[0]
        # Every token matches 2*h + 1 because static patches reuse exact prior output and changed patches recompute!
        torch.testing.assert_close(out, h * 2.0 + 1.0)
        # OpExecutionCount strictly reduced: frame 0 = 4*B, frame 1 = 2*B, frame 2 = 2*B -> 8*B < 12*B.
        assert req.op_counts[-1].input_tokens == bsz * num_frames * p_size
        assert req.op_counts[-1].active_tokens == bsz * (p_size + 2 + 2)
        if bsz == 1:
            assert seen_indices[1].tolist() == [5, 7]  # Frame 1 changed patches 1, 3 -> global indices 4+1, 4+3
        out.sum().backward()
        assert h.grad is not None and torch.isfinite(h.grad).all()


def test_stc_streaming_cross_call_static_exact_reuse_and_replay_safety() -> None:
    torch.manual_seed(22)
    p_size, width = 4, 8
    mmap = _make_video_block_map(batch_size=1, num_frames=1, patches_per_frame=p_size, layout="padded_3d")
    comp = STCCompressor(recompute_ratio=0.0, min_recompute=0, site="llm.layer.0.block")
    model = _tiny_model(num_layers=1, hidden=width, inter=16, heads=2, kv_heads=2)

    calls = 0

    def _native_block(x: torch.Tensor, _idx: torch.Tensor | None) -> tuple[torch.Tensor]:
        nonlocal calls
        calls += 1
        return (x * 3.0 + calls,)

    with omnispeed.apply(model, [comp]) as rt:
        req = RequestState(phase="prefill")
        req.register_domain(mmap)
        frame0 = torch.randn(1, p_size, width)
        out0 = execute_block_site_impl(
            rt, req_state=req, site="llm.layer.0.block", call_key=0,
            hidden_states=frame0, domain="llm", run_native=_native_block, seq_dim=1,
        )[0]
        assert calls == 1 and req.op_counts[-1].active_tokens == p_size

        # Streaming next chunk with identical static frame -> exact prev_out reuse (0 recomputes!).
        out1 = execute_block_site_impl(
            rt, req_state=req, site="llm.layer.0.block", call_key=1,
            hidden_states=frame0.clone(), domain="llm", run_native=_native_block, seq_dim=1,
        )[0]
        assert calls == 1
        assert torch.equal(out1, out0)
        assert req.op_counts[-1].active_tokens == 0

        # Replay of call_key=1 must NOT double-report op_counts or invoke native again!
        n_counts_before = len(req.op_counts)
        out1_rep = execute_block_site_impl(
            rt, req_state=req, site="llm.layer.0.block", call_key=1,
            hidden_states=frame0.clone(), domain="llm", run_native=_native_block, seq_dim=1,
        )[0]
        assert torch.equal(out1_rep, out0)
        assert len(req.op_counts) == n_counts_before


def test_stc_optional_projector_pruning() -> None:
    torch.manual_seed(23)
    mmap = _make_video_block_map(batch_size=1, num_frames=2, patches_per_frame=4, layout="packed_1d", domain="projector_video")
    comp = STCCompressor(recompute_ratio=0.5, prune_ratio=0.5, min_keep=1)
    req = RequestState(phase="prefill")
    req.register_domain(mmap)
    ctx = SiteContext(
        site="projector_video", timing="post", phase="prefill", call_key=0,
        hidden=torch.randn(8, 16), modality_map=mmap, request_state=req, compressor_id=id(comp),
    )
    act = comp.on_post_site(ctx)
    assert act is not None and act.kind == "select" and act.keep_indices is not None
    assert int(act.keep_indices.shape[0]) == 4


# =============================================================================
# 3. ComputeOnceCompressor Tests (Attn + FFN + Full KV + Reuse Across Layers)
# =============================================================================


@pytest.mark.parametrize("bsz", [1, 2])
@pytest.mark.parametrize("soft_share", [False, True])
def test_compute_once_attn_exact_nonvisual_carrier_kv_and_reuse(bsz: int, soft_share: bool) -> None:
    torch.manual_seed(31)
    hidden_sz, heads, kv_heads = 16, 4, 2
    model = _tiny_model(num_layers=2, hidden=hidden_sz, inter=32, heads=heads, kv_heads=kv_heads)
    comp = ComputeOnceCompressor(
        attn_carrier_ratio=0.5, ffn_carrier_ratio=0.5,
        soft_share=soft_share, top_m=(2 if soft_share else 1),
        token_scope=("vision", "video"),
    )
    mmap = _make_llm_video_map(batch_size=bsz, n_text_pre=2, n_video=12, n_text_post=2)
    seq_len = 16
    h = torch.randn(bsz, seq_len, hidden_sz, requires_grad=True)
    kw0 = _attn_proj_kwargs(hidden_sz, heads, kv_heads, seed=32)
    kw1 = _attn_proj_kwargs(hidden_sz, heads, kv_heads, seed=33)

    dense_out0, dense_k0, dense_v0 = _dense_causal_attn(h.detach(), kw0)
    dense_out1, _, _ = _dense_causal_attn(h.detach(), kw1)

    with omnispeed.apply(model, [comp]) as rt:
        req = RequestState(phase="prefill")
        req.register_domain(mmap)
        cache = LayeredCache(2)
        req.cache = cache

        out0, _ = run_attn_site_impl(
            rt, req_state=req, site="llm.layer.0.attn", layer_idx=0, call_key=0,
            hidden_states=h, domain="llm", run_native_attn=lambda: (dense_out0, None),
            past_key_values=cache, use_cache=True, **kw0,
        )
        out1, _ = run_attn_site_impl(
            rt, req_state=req, site="llm.layer.1.attn", layer_idx=1, call_key=1,
            hidden_states=h, domain="llm", run_native_attn=lambda: (dense_out1, None),
            past_key_values=cache, use_cache=True, **kw1,
        )

        # 1. Non-visual tokens [0, 1] and [14, 15] match dense Attention EXACTLY!
        for pos in (0, 1, 14, 15):
            torch.testing.assert_close(out0[:, pos], dense_out0[:, pos], atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(out1[:, pos], dense_out1[:, pos], atol=1e-5, rtol=1e-5)

        # 2. Visual carrier tokens match dense Attention EXACTLY (exact passthrough)!
        comp_state = req.state_for(id(comp))
        plan = next(v for k, v in comp_state.items() if isinstance(k, tuple) and k[0] == "compute_once_plan" and k[1] == "attn")
        c_seq = plan["carrier_seq_idx"]  # [B, 6]
        for b in range(bsz):
            torch.testing.assert_close(out0[b, c_seq[b]], dense_out0[b, c_seq[b]], atol=1e-5, rtol=1e-5)
            torch.testing.assert_close(out1[b, c_seq[b]], dense_out1[b, c_seq[b]], atol=1e-5, rtol=1e-5)

        # 3. Full KV retention in LayeredCache (all 16 tokens preserved bit-for-bit!).
        assert cache.layer_length(0) == seq_len and cache.layer_length(1) == seq_len
        cached_k0, cached_v0 = cache.update(dense_k0[:, :, :0, :], dense_v0[:, :, :0, :], 0)
        torch.testing.assert_close(cached_k0, dense_k0, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(cached_v0, dense_v0, atol=1e-6, rtol=1e-6)

        # 4. Assignment reuse across layer 0 -> layer 1 sharing the same ratio!
        assert comp_state.get("reuse_hits", 0) >= 1

        # 5. Reduced OpExecutionCount: 4 non-visual + 6 carriers = 10 active < 16 total per sample!
        assert req.op_counts[0].input_tokens == bsz * 16 and req.op_counts[0].active_tokens == bsz * 10
        assert req.op_counts[1].active_tokens == bsz * 10

        # 6. Subsequent decode step (q_len=1) runs seamlessly against full retained KV cache!
        dec_map = ModalityMap.for_text_only(batch_size=bsz, seq_len=1, device=torch.device("cpu"))
        req_dec = RequestState(phase="decode")
        req_dec.register_domain(dec_map)
        req_dec.cache = cache
        h_dec = torch.randn(bsz, 1, hidden_sz)
        dec_ref, _, _ = _dense_causal_attn(h_dec, kw0, past_kv=(dense_k0, dense_v0))
        dec_out, _ = run_attn_site_impl(
            rt, req_state=req_dec, site="llm.layer.0.attn", layer_idx=0, call_key=0,
            hidden_states=h_dec, domain="llm", run_native_attn=lambda: (dec_ref, None),
            past_key_values=cache, use_cache=True, **kw0,
        )
        torch.testing.assert_close(dec_out, dec_ref, atol=1e-5, rtol=1e-5)

        # 7. Differentiable autograd flow.
        (out0.square().sum() + out1.square().sum()).backward()
        assert h.grad is not None and torch.isfinite(h.grad).all()


@pytest.mark.parametrize("bsz", [1, 2])
def test_compute_once_ffn_exact_nonvisual_carrier_reuse_and_op_count(bsz: int) -> None:
    torch.manual_seed(34)
    hidden_sz, inter_sz = 16, 32
    model = _tiny_model(num_layers=2, hidden=hidden_sz, inter=inter_sz)
    comp = ComputeOnceCompressor(attn_carrier_ratio=0.5, ffn_carrier_ratio=0.5, token_scope=("vision", "video"))
    mmap = _make_llm_video_map(batch_size=bsz, n_text_pre=2, n_video=12, n_text_post=2)
    h = torch.randn(bsz, 16, hidden_sz, requires_grad=True)

    gate, up, down = nn.Linear(hidden_sz, inter_sz), nn.Linear(hidden_sz, inter_sz), nn.Linear(inter_sz, hidden_sz)
    dense_ffn = lambda x: down(F.silu(gate(x)) * up(x))
    ref = dense_ffn(h.detach())

    with omnispeed.apply(model, [comp]) as rt:
        req = RequestState(phase="prefill")
        req.register_domain(mmap)
        out0 = run_ffn_site_impl(
            rt, req_state=req, site="llm.layer.0.ffn", call_key=0, hidden_states=h, domain="llm",
            run_native_ffn=dense_ffn, gate_proj=gate, up_proj=up, down_proj=down, act_fn=F.silu, inter_size=inter_sz,
        )
        out1 = run_ffn_site_impl(
            rt, req_state=req, site="llm.layer.1.ffn", call_key=1, hidden_states=h, domain="llm",
            run_native_ffn=dense_ffn, gate_proj=gate, up_proj=up, down_proj=down, act_fn=F.silu, inter_size=inter_sz,
        )
        # Non-visual tokens & carriers exact!
        for pos in (0, 1, 14, 15):
            torch.testing.assert_close(out0[:, pos], ref[:, pos], atol=1e-5, rtol=1e-5)
        comp_state = req.state_for(id(comp))
        plan = next(v for k, v in comp_state.items() if isinstance(k, tuple) and k[0] == "compute_once_plan" and k[1] == "ffn")
        for b in range(bsz):
            torch.testing.assert_close(out0[b, plan["carrier_seq_idx"][b]], ref[b, plan["carrier_seq_idx"][b]], atol=1e-5, rtol=1e-5)
        assert comp_state.get("reuse_hits", 0) >= 1
        assert req.op_counts[0].active_tokens == bsz * 10
        assert req.op_counts[1].active_tokens == bsz * 10
        (out0.sum() + out1.sum()).backward()
        assert h.grad is not None and torch.isfinite(h.grad).all()


# =============================================================================
# 4. VideoNSAReplace Tests (Train-Only Fail-Fast + Gradients + Inference)
# =============================================================================


def test_video_nsa_train_only_fail_fast_and_training_gradients() -> None:
    model = _tiny_model(num_layers=2, hidden=16, inter=32, heads=4, kv_heads=2)
    comp = VideoNSAReplace(block_size=4, top_k_blocks=1, window_size=4, weights_loaded=False)

    # 1. Inference apply without weights_loaded=True MUST fail-fast at prepare time with ConfigValidationError!
    with pytest.raises(ConfigValidationError, match="Train-Only"):
        with omnispeed.apply(model, [comp]):
            pass

    # 2. Training workload attaches gate cleanly, still rejects eval prefill before weights_loaded=True, and trains!
    with omnispeed.apply(model, [comp], workload="train") as rt:
        with pytest.raises(ConfigValidationError, match="Train-Only"):
            with torch.no_grad():
                model(input_ids=torch.randint(0, 64, (1, 16)), use_cache=False)

        # Attached gate submodule exists on self_attn while applied.
        assert hasattr(model.layers[0].self_attn, "video_nsa_gate")
        gate_mod = model.layers[0].self_attn.video_nsa_gate

        # 2. Training phase runs forward+backward cleanly and delivers gradients into attached gate!
        model.train()
        out = model(input_ids=torch.randint(0, 64, (2, 16)), use_cache=False)
        loss = out.logits.square().mean()
        loss.backward()
        assert gate_mod.branch_gate.weight.grad is not None and gate_mod.branch_gate.weight.grad.abs().sum() > 0
        assert gate_mod.head_gate_bias.grad is not None and gate_mod.head_gate_bias.grad.abs().sum() > 0

        # 3. After marking weights_loaded=True, inference with use_cache=True succeeds and reduces OpExecutionCount!
        model.eval()
        comp.set_knobs(weights_loaded=True)
        cache = rt.create_cache()
        with torch.no_grad():
            res = model(input_ids=torch.randint(0, 64, (1, 20)), past_key_values=cache, use_cache=True)
        assert torch.isfinite(res.logits).all()
        assert cache.layer_length(0) == 20
        op_counts = rt.online_stats()  # smoke stats check
        assert isinstance(op_counts, dict)
        # 20 tokens, block_size=4 (5 blocks), top_k=1 (4 fine), window=4 => eff_keys=13 < 20!
        last_ops = [c for c in rt._stats.get("op_counts", []) if c.op_name.startswith("video_nsa:")]
        assert last_ops and all(c.active_tokens < c.input_tokens for c in last_ops)

        # Decode step with cached KV succeeds cleanly.
        with torch.no_grad():
            dec_res = model(input_ids=torch.randint(0, 64, (1, 1)), past_key_values=cache, use_cache=True)
        assert torch.isfinite(dec_res.logits).all() and cache.layer_length(0) == 21

    # 4. Teardown cleanly detaches submodule!
    assert not hasattr(model.layers[0].self_attn, "video_nsa_gate")


def test_video_nsa_unprepared_fail_fast_and_replay_safety() -> None:
    comp = VideoNSAReplace(block_size=4, top_k_blocks=1, window_size=4, weights_loaded=True)
    mmap = _make_llm_video_map(batch_size=1, n_text_pre=2, n_video=12, n_text_post=2)
    req = RequestState(phase="prefill")
    req.register_domain(mmap)
    ctx = SiteContext(
        site="llm.layer.0.attn", timing="pre", phase="prefill", call_key=0,
        hidden=torch.randn(1, 16, 16), modality_map=mmap, request_state=req, compressor_id=id(comp),
    )
    with pytest.raises(ConfigValidationError, match="Train-Only"):
        comp.on_pre_site(ctx)

    # Replay safety check via direct run_attn_site_impl with q_norm/k_norm and LayeredCache.
    model = _tiny_model(num_layers=1, hidden=16, inter=32, heads=4, kv_heads=2)
    kw = _attn_proj_kwargs(16, 4, 2, seed=41)
    q_norm, k_norm = nn.LayerNorm(4), nn.LayerNorm(4)
    with omnispeed.apply(model, [comp]) as rt:
        req_r = RequestState(phase="prefill")
        req_r.register_domain(mmap)
        cache = LayeredCache(1)
        req_r.cache = cache
        h = torch.randn(1, 16, 16)
        out1, _ = run_attn_site_impl(
            rt, req_state=req_r, site="llm.layer.0.attn", layer_idx=0, call_key=0,
            hidden_states=h, domain="llm", run_native_attn=lambda: (h, None),
            past_key_values=cache, use_cache=True, extra={"q_norm": q_norm, "k_norm": k_norm}, **kw,
        )
        n_cnt = len(req_r.op_counts)
        out2, _ = run_attn_site_impl(
            rt, req_state=req_r, site="llm.layer.0.attn", layer_idx=0, call_key=0,
            hidden_states=h, domain="llm", run_native_attn=lambda: (h, None),
            past_key_values=cache, use_cache=True, extra={"q_norm": q_norm, "k_norm": k_norm}, **kw,
        )
        torch.testing.assert_close(out1, out2, atol=1e-6, rtol=1e-6)
        assert cache.layer_length(0) == 16 and len(req_r.op_counts) == n_cnt


# =============================================================================
# 5. AdaSparkCompressor Tests (Compensation vs Zero-Mask, B=1/2, Replay, Train)
# =============================================================================


@pytest.mark.parametrize("bsz", [1, 2])
def test_adaspark_compensation_beats_zero_mask_and_replay_safe(bsz: int) -> None:
    torch.manual_seed(51)
    hidden_sz, inter_sz = 16, 32
    model = _tiny_model(num_layers=1, hidden=hidden_sz, inter=inter_sz)
    comp = AdaSparkCompressor(keep_channel_ratio=0.5, mode="calibrated", token_scope="all")
    mmap = _make_llm_video_map(batch_size=bsz, n_text_pre=2, n_video=12, n_text_post=2)

    # Correlated positive-mean video activations where disabled channels carry a nonzero shared residual.
    shared = torch.randn(1, 1, hidden_sz) * 1.5
    h = (shared + 0.25 * torch.randn(bsz, 16, hidden_sz)).requires_grad_(True)
    gate = nn.Linear(hidden_sz, inter_sz)
    up = nn.Linear(hidden_sz, inter_sz)
    down = nn.Linear(inter_sz, hidden_sz)
    with torch.no_grad():
        gate.bias.fill_(0.8)
        up.bias.fill_(0.8)
    native = lambda x: down(F.silu(gate(x)) * up(x))
    dense_ref = native(h.detach())

    # Naive uncompensated zero-masking reference using the exact same core_neuron_select kept channels.
    from omnispeed.compressors.functional import core_neuron_select

    act_ref = F.silu(gate(h.detach())) * up(h.detach())
    _, kept_ch = core_neuron_select(act_ref, 16, valid_mask=mmap.valid_mask.view(bsz, 16), norm="l2")
    mask = torch.zeros(inter_sz)
    mask[kept_ch] = 1.0
    zero_masked_ref = down(act_ref * mask)

    with omnispeed.apply(model, [comp]) as rt:
        req = RequestState(phase="prefill")
        req.register_domain(mmap)
        out = run_ffn_site_impl(
            rt, req_state=req, site="llm.layer.0.ffn", call_key=0, hidden_states=h, domain="llm",
            run_native_ffn=native, gate_proj=gate, up_proj=up, down_proj=down, act_fn=F.silu, inter_size=inter_sz,
        )
        err_adaspark = (out.detach() - dense_ref).square().mean().item()
        err_zero_mask = (zero_masked_ref - dense_ref).square().mean().item()
        assert err_adaspark < err_zero_mask, f"Expected AdaSpark ({err_adaspark:.6f}) < zero-mask ({err_zero_mask:.6f})"
        assert req.op_counts[-1].input_tokens == bsz * 16
        assert req.op_counts[-1].active_tokens == bsz * 8

        # Replay safety: second invocation with same call_key=0 matches output and does not double-count!
        n_before = len(req.op_counts)
        out_rep = run_ffn_site_impl(
            rt, req_state=req, site="llm.layer.0.ffn", call_key=0, hidden_states=h, domain="llm",
            run_native_ffn=native, gate_proj=gate, up_proj=up, down_proj=down, act_fn=F.silu, inter_size=inter_sz,
        )
        torch.testing.assert_close(out, out_rep, atol=1e-6, rtol=1e-6)
        assert len(req.op_counts) == n_before

        out.square().sum().backward()
        assert h.grad is not None and torch.isfinite(h.grad).all()


def test_adaspark_trainable_mode_scope_and_teardown() -> None:
    torch.manual_seed(52)
    model = _tiny_model(num_layers=2, hidden=16, inter=32, heads=4, kv_heads=2)
    comp = AdaSparkCompressor(keep_channel_ratio=0.5, mode="trainable", token_scope="all")
    with omnispeed.apply(model, [comp]):
        assert hasattr(model.layers[0].mlp, "adaspark_comp")
        comp_mod = model.layers[0].mlp.adaspark_comp
        model.train()
        out = model(input_ids=torch.randint(0, 64, (2, 10)), use_cache=False)
        out.logits.square().mean().backward()
        assert comp_mod.comp_scale.grad is not None and torch.isfinite(comp_mod.comp_scale.grad).all()
        assert comp_mod.comp_proj.weight.grad is not None and comp_mod.comp_proj.weight.grad.abs().sum() > 0
    assert not hasattr(model.layers[0].mlp, "adaspark_comp")

    # Video-scoped AdaSpark leaves non-video tokens bit-for-bit identical to dense!
    comp_vid = AdaSparkCompressor(keep_channel_ratio=0.5, mode="calibrated", token_scope="video")
    mmap = _make_llm_video_map(batch_size=1, n_text_pre=2, n_video=12, n_text_post=2)
    h = torch.randn(1, 16, 16)
    gate, up, down = nn.Linear(16, 32), nn.Linear(16, 32), nn.Linear(32, 16)
    native = lambda x: down(F.silu(gate(x)) * up(x))
    dense = native(h)
    with omnispeed.apply(model, [comp_vid]) as rt:
        req = RequestState(phase="prefill")
        req.register_domain(mmap)
        out_v = run_ffn_site_impl(
            rt, req_state=req, site="llm.layer.0.ffn", call_key=0, hidden_states=h, domain="llm",
            run_native_ffn=native, gate_proj=gate, up_proj=up, down_proj=down, act_fn=F.silu, inter_size=32,
        )
        for pos in (0, 1, 14, 15):
            torch.testing.assert_close(out_v[:, pos], dense[:, pos], atol=1e-6, rtol=1e-6)
        assert req.op_counts[-1].active_tokens == 4 + 6  # 4 dense text + 12 * 0.5 video


def test_signed_proj_adaspark_batch_isolation_and_hybrid_schedule() -> None:
    """Invariants for deterministic signed projection, AdaSpark B=2 isolation, and Hybrid DOP/HalfV schedules."""
    from omnispeed.compressors.replace._video_op_modules import _deterministic_signed_proj
    from omnispeed.compressors.skip.static_schedule import DOPCompressor, HalfVCompressor

    # 1. Non-degenerate deterministic signed projection (distinct columns & antipodal separation).
    z = _deterministic_signed_proj(torch.tensor([[1.0, -1.0, 1.0, -1.0], [-1.0, 1.0, -1.0, 1.0]]), proj_dim=4)
    assert float(z.std(dim=-1).max()) > 0.5 and float((z[0] - z[1]).abs().max()) > 1.0

    # 2. AdaSpark B=2 sample isolation (sample 0 identical to B=1 regardless of sample 1 magnitude).
    torch.manual_seed(61)
    model = _tiny_model(num_layers=1, hidden=8, inter=16, heads=2, kv_heads=2)
    comp = AdaSparkCompressor(keep_channel_ratio=0.5, mode="calibrated", token_scope="all")
    gate, up, down = nn.Linear(8, 16, bias=False), nn.Linear(8, 16, bias=False), nn.Linear(16, 8, bias=False)
    h0, h1 = torch.randn(1, 6, 8), torch.randn(1, 6, 8) * 50.0
    with omnispeed.apply(model, [comp]) as rt:
        r1 = RequestState(phase="prefill"); r1.register_domain(_make_llm_video_map(batch_size=1, n_text_pre=1, n_video=4, n_text_post=1))
        o1 = run_ffn_site_impl(rt, req_state=r1, site="llm.layer.0.ffn", call_key=0, hidden_states=h0, domain="llm",
                               run_native_ffn=lambda x: down(F.silu(gate(x)) * up(x)), gate_proj=gate, up_proj=up, down_proj=down, act_fn=F.silu, inter_size=16)
        r2 = RequestState(phase="prefill"); r2.register_domain(_make_llm_video_map(batch_size=2, n_text_pre=1, n_video=4, n_text_post=1))
        o2 = run_ffn_site_impl(rt, req_state=r2, site="llm.layer.0.ffn", call_key=0, hidden_states=torch.cat((h0, h1), dim=0), domain="llm",
                               run_native_ffn=lambda x: down(F.silu(gate(x)) * up(x)), gate_proj=gate, up_proj=up, down_proj=down, act_fn=F.silu, inter_size=16)
        torch.testing.assert_close(o1[0], o2[0], atol=0.0, rtol=0.0)

    # 3. Hybrid GDN full-attention filtering on DOP and zero duplicate bindings on HalfV.
    hyb = _qwen35_hybrid_spec()
    dop_attn = [b.site for b in DOPCompressor(attn_cutoff_layer=0).bindings(hyb) if b.site.endswith(".attn")]
    assert dop_attn == ["llm.layer.3.attn", "llm.layer.7.attn"]
    hv_sites = [b.site for b in HalfVCompressor(saturation_layer=2, tail_keep_ratio=0.5).bindings(hyb)]
    assert len(hv_sites) == len(set(hv_sites))
