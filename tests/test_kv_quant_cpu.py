# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""CPU contract suite for KIVI KV-4bit state machine, 4-state routing, & static orthogonality."""

from __future__ import annotations

from typing import Any

import pytest
import torch

import omnispeed
from omnispeed.backbones._packed_varlen import can_use_packed_1d_llm
from omnispeed.backbones.tiny_llm import TinyLLM, TinyLLMConfig
from omnispeed.compressors.ops_kv_quant import KV4_DECODE_ATTN_OP
from omnispeed.compressors.prune.attn_pruners import FastVPruner, SnapKVPruner
from omnispeed.compressors.quant.kv_quant import KVCacheQuantCompressor
from omnispeed.compressors.replace.window import WindowAttentionReplace
from omnispeed.core import (
    Compressor,
    DECODE_ONLY,
    INFER_ALL,
    KVPrune,
    PREFILL_ONLY,
    Region,
    SiteBinding,
    Skip,
)
from omnispeed.core._kv_quant_cache import (
    KV4LayerSpec,
    allocate_kv4_buffer,
    append_decode_step_kv4_ref,
    dequant_kv4_layer_ref,
    kv4_packed_groups_int,
    pack_prefill_into_kv4_ref,
)
from omnispeed.core.types import BackendCapabilityError, ConfigValidationError, LoopSpec, PlanConflictError


def _make_tiny(*, head_dim: int = 32, num_layers: int = 3) -> TinyLLM:
    torch.manual_seed(0)
    cfg = TinyLLMConfig(
        vocab_size=64,
        hidden_size=head_dim * 4,
        intermediate_size=head_dim * 8,
        num_hidden_layers=num_layers,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    return TinyLLM(cfg).eval()


# ---------------------------------------------------------------------------
# 1. Closed-form state machine & step-by-step vs one-shot bit-exact parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("g,r", [(32, 128), (32, 32), (64, 128)])
def test_kv4_closed_form_boundary_invariants(g: int, r: int) -> None:
    boundary_lens = sorted(
        {0, 1, g - 1, g, g + 1, r - 1, r, r + 1, 127, 128, 129, r + g - 1, r + g, r + g + 1, r + 3 * g + 5}
    )
    for length in boundary_lens:
        ng = kv4_packed_groups_int(length, g, r)
        packed = ng * g
        res_len = length - packed
        assert 0 <= res_len < r, f"L={length}, G={g}, R={r} violated res_len={res_len}"
        if length < r:
            assert ng == 0 and packed == 0
        else:
            assert packed > 0
            # Guard against eager over-packing: residual must stay within [r - g, r) once packing starts.
            assert res_len >= r - g, f"Over-packed at L={length}, G={g}, R={r}: res_len={res_len}"
        slots = [(t % r) for t in range(packed, length)]
        assert len(slots) == len(set(slots))

    # Independent hand-computed reference table (prevents tautological closed-form drift):
    if (g, r) == (32, 128):
        for length, expected_ng in ((0, 0), (127, 0), (128, 1), (159, 1), (160, 2), (191, 2), (192, 3)):
            assert kv4_packed_groups_int(length, g, r) == expected_ng


def test_kv4_step_by_step_matches_oneshot_prefill_bit_exact() -> None:
    torch.manual_seed(7)
    spec = KV4LayerSpec(bits=4, group_size=32, residual_length=128)
    bsz, h_kv, head_dim = 1, 2, 64
    total_len = 200  # crosses 127 -> 128 (flush g0) -> 160 (flush g1) -> 192 (flush g2)
    k_all = torch.randn(bsz, h_kv, total_len, head_dim, dtype=torch.float32)
    v_all = torch.randn(bsz, h_kv, total_len, head_dim, dtype=torch.float32)

    buf_step = allocate_kv4_buffer(
        spec=spec, batch_size=bsz, num_kv_heads=h_kv, head_dim=head_dim,
        max_groups=8, dtype=torch.float32, device=torch.device("cpu"),
    )
    for t in range(total_len):
        append_decode_step_kv4_ref(buf_step, k_all[:, :, t : t + 1, :], v_all[:, :, t : t + 1, :])

    buf_one = allocate_kv4_buffer(
        spec=spec, batch_size=bsz, num_kv_heads=h_kv, head_dim=head_dim,
        max_groups=8, dtype=torch.float32, device=torch.device("cpu"),
    )
    pack_prefill_into_kv4_ref(buf_one, k_all, v_all)

    assert torch.equal(buf_step.seqused_k, buf_one.seqused_k)
    assert torch.equal(buf_step.k_pack, buf_one.k_pack)
    assert torch.equal(buf_step.k_scale, buf_one.k_scale)
    assert torch.equal(buf_step.k_zp, buf_one.k_zp)
    assert torch.equal(buf_step.v_pack, buf_one.v_pack)
    assert torch.equal(buf_step.v_scale, buf_one.v_scale)
    assert torch.equal(buf_step.v_zp, buf_one.v_zp)

    k_s, v_s, vm_s = dequant_kv4_layer_ref(buf_step, total_len)
    k_o, v_o, vm_o = dequant_kv4_layer_ref(buf_one, total_len)
    assert torch.equal(vm_s, vm_o)
    assert torch.allclose(k_s, k_o, atol=0.0, rtol=0.0)
    assert torch.allclose(v_s, v_o, atol=0.0, rtol=0.0)


def test_kv4_heterogeneous_batch_staggered_flush_and_decode_attn_ref() -> None:
    torch.manual_seed(11)
    spec = KV4LayerSpec(bits=4, group_size=32, residual_length=64)
    bsz, h_q, h_kv, head_dim = 3, 4, 2, 64
    s_pad = 72
    counts = (68, 63, 40)  # b0 already packed g0; b1 flushes at step +1; b2 stays in ring!
    k_in = torch.randn(bsz, h_kv, s_pad, head_dim, dtype=torch.float32)
    v_in = torch.randn(bsz, h_kv, s_pad, head_dim, dtype=torch.float32)
    # Left-padded valid mask:
    vm = torch.zeros(bsz, s_pad, dtype=torch.bool)
    for b, c in enumerate(counts):
        vm[b, s_pad - c :] = True

    buf = allocate_kv4_buffer(
        spec=spec, batch_size=bsz, num_kv_heads=h_kv, head_dim=head_dim,
        max_groups=6, dtype=torch.float32, device=torch.device("cpu"),
    )
    max_l, eff_c = pack_prefill_into_kv4_ref(buf, k_in, v_in, valid_mask_2d=vm, sample_counts=counts)
    assert max_l == 68 and eff_c == counts

    # Append 5 staggered decode steps (b1 crosses 64 at step 0 -> flushes g0; b0 stays in ring; b2 stays in ring):
    k_steps = [torch.randn(bsz, h_kv, 1, head_dim) for _ in range(5)]
    v_steps = [torch.randn(bsz, h_kv, 1, head_dim) for _ in range(5)]
    for ks, vs in zip(k_steps, v_steps):
        append_decode_step_kv4_ref(buf, ks, vs)

    assert buf.seqused_k.tolist() == [c + 5 for c in counts]
    q = torch.randn(bsz, h_q, 1, head_dim, dtype=torch.float32)
    scaling = head_dim ** -0.5
    out_op, cnt = KV4_DECODE_ATTN_OP(q, buf, scaling=scaling, max_len=max_l + 5, prefer_ref=True)
    assert cnt.backend == "ref"
    assert out_op.shape == (bsz, h_q, 1, head_dim) and torch.isfinite(out_op).all()

    # Cross-check against manual per-sample dequantized attention:
    k_deq, v_deq, val_2d = dequant_kv4_layer_ref(buf, max_l + 5)
    for b in range(bsz):
        lb = counts[b] + 5
        assert int(val_2d[b].sum().item()) == lb
        kb = k_deq[b, :, :lb, :].repeat_interleave(h_q // h_kv, dim=0)
        vb = v_deq[b, :, :lb, :].repeat_interleave(h_q // h_kv, dim=0)
        sc = torch.matmul(q[b], kb.transpose(-2, -1)) * scaling
        ref_b = torch.matmul(torch.softmax(sc, dim=-1), vb)
        assert torch.allclose(out_op[b], ref_b, atol=1e-5, rtol=1e-5)


# ---------------------------------------------------------------------------
# 2. End-to-end TinyLLM: side-car guard, SnapKV delayed pack, warm prefill, trace & VRAM
# ---------------------------------------------------------------------------


def test_kv4_tiny_llm_sidecar_guard_snapkv_warm_prefill_and_trace() -> None:
    mdl = _make_tiny(head_dim=32, num_layers=3)
    comp = KVCacheQuantCompressor(layers="all", bits=4, group_size=32, residual_length=32)

    ids = torch.randint(1, 60, (1, 48))
    with omnispeed.apply(mdl, [comp], trace=True) as rt:
        pkv = rt.create_cache(raw_q_len=48, max_new_tokens=8)
        assert pkv.is_kv_quant_layer(0) and pkv.is_kv_quant_layer(2)
        with pytest.raises(BackendCapabilityError, match="KV-4bit side-car"):
            pkv.update(torch.zeros(1, 2, 1, 32), torch.zeros(1, 2, 1, 32), 0)

        rt.begin_generation_session()
        try:
            out_p = mdl(ids, past_key_values=pkv, use_cache=True)
            assert pkv._k_store[0] is None and pkv._v_store[0] is None
            assert pkv.get_kv4_buffer(0) is not None and pkv.layer_length(0) == 48
            nxt = out_p.logits[:, -1:, :].argmax(dim=-1)
            for _ in range(4):
                nxt = mdl(nxt, past_key_values=pkv, use_cache=True).logits[:, -1:, :].argmax(dim=-1)
        finally:
            rt.end_generation_session(pkv)

        assert pkv.layer_length(0) == 52
        tr = rt.last_trace()
        assert tr is not None
        tr.assert_healthy()
        assert tr.kv_quant_layers == (0, 1, 2)

        # Multi-turn Warm-Cache Prefill (`past_phys > 0, q_len > 1`):
        turn2 = torch.randint(1, 60, (1, 10))
        out_t2 = mdl(turn2, past_key_values=pkv, use_cache=True)
        assert torch.isfinite(out_t2.logits).all()
        assert pkv.layer_length(0) == 62
        assert rt.stats.get("warm_prefill_dequant", 0) >= 3

    # Delayed single-shot Prefill 1D KVPrune (`SnapKVPruner` + `KVCacheQuantCompressor`):
    mdl2 = _make_tiny(head_dim=32, num_layers=3)
    with omnispeed.apply(
        mdl2,
        [comp, SnapKVPruner(max_capacity_prompt=20, window_size=4, min_keep=4)],
        trace=True,
    ) as rt2:
        pkv2 = rt2.create_cache(raw_q_len=48, max_new_tokens=4)
        rt2.begin_generation_session()
        try:
            out_s = mdl2(ids, past_key_values=pkv2, use_cache=True)
            assert pkv2.layer_length(0) == 20  # evicted BEFORE packing!
            nxt2 = out_s.logits[:, -1:, :].argmax(dim=-1)
            _ = mdl2(nxt2, past_key_values=pkv2, use_cache=True)
        finally:
            rt2.end_generation_session(pkv2)
        assert pkv2.layer_length(0) == 21
        rt2.last_trace().assert_healthy()

    # Verify theoretical ~3.2x KV memory reduction on long sequence L=2048:
    spec_l = KV4LayerSpec(bits=4, group_size=32, residual_length=128)
    buf_long = allocate_kv4_buffer(
        spec=spec_l, batch_size=1, num_kv_heads=4, head_dim=128,
        max_groups=kv4_packed_groups_int(2048, 32, 128), dtype=torch.bfloat16, device=torch.device("cpu"),
    )
    bf16_bytes = 2 * 1 * 4 * 2048 * 128 * 2
    ratio = bf16_bytes / buf_long.memory_bytes()
    assert 2.6 < ratio < 3.4, f"Expected ~2.8-3.2x KV4 compression at L=2048, got {ratio:.2f}x"


# ---------------------------------------------------------------------------
# 3. Hybrid auto-filter & full static orthogonality rejection matrix
# ---------------------------------------------------------------------------


def test_kv4_hybrid_auto_filter_and_orthogonality_rejections() -> None:
    # Hybrid Qwen3.5 config (layers 0,1,2 linear_attention; layer 3 full_attention):
    hybrid_cfg = {
        "model_type": "qwen3_5",
        "text_config": {
            "num_hidden_layers": 4, "hidden_size": 256, "intermediate_size": 512,
            "num_attention_heads": 4, "num_key_value_heads": 2, "head_dim": 64,
            "full_attention_interval": 4, "linear_num_key_heads": 2, "linear_num_value_heads": 4,
            "linear_key_head_dim": 64, "linear_value_head_dim": 64, "linear_conv_kernel_dim": 4,
            "vocab_size": 1024,
        },
    }
    plan_h = omnispeed.bind(hybrid_cfg, [KVCacheQuantCompressor(layers="all", group_size=32, residual_length=128)])
    assert plan_h.kv_quant_layers() == frozenset({3})
    assert any(k == "auto_filter" for k, _ in plan_h.binding_notes)

    # Explicit linear-attention layer strictly rejected:
    with pytest.raises(PlanConflictError, match="recurrent_conv_state"):
        omnispeed.bind(hybrid_cfg, [KVCacheQuantCompressor(layers=(0,), group_size=32, residual_length=128)])

    # Training / RL strictly rejected:
    mdl = _make_tiny(head_dim=32, num_layers=3)
    kv_c = KVCacheQuantCompressor(layers="all", group_size=32, residual_length=32)
    with pytest.raises(BackendCapabilityError, match="inference-only"):
        omnispeed.bind(mdl, [kv_c], workload="train")
    with pytest.raises(BackendCapabilityError, match="inference-only"):
        omnispeed.bind(mdl, [kv_c], workload="rl")

    # head_dim % group_size != 0 rejected:
    with pytest.raises(ConfigValidationError, match="does not divide head_dim"):
        omnispeed.bind(mdl, [KVCacheQuantCompressor(layers="all", group_size=64, residual_length=64)])

    # packed_1d explicitly rejected (auto degrades to padded_3d):
    ok_pk, _ = can_use_packed_1d_llm(omnispeed.bind(mdl, [kv_c]))
    assert not ok_pk

    # Same-layer WindowAttentionReplace rejected:
    with pytest.raises(PlanConflictError, match="Replace"):
        omnispeed.bind(mdl, [kv_c, WindowAttentionReplace(site="llm.layer.1.attn", window_size=8)])

    # Same-layer routing Skip (query_scope / kv_scope) rejected:
    class _RouteSkip(Compressor):
        def bindings(self, spec: Any) -> list[SiteBinding]:
            return [
                SiteBinding(
                    site="llm.layer.1.attn", timing="pre", phases=INFER_ALL,
                    static_actions=(Skip(Region(target="attn", query_scope="text", kv_scope="vision")),),
                )
            ]

    with pytest.raises(PlanConflictError, match="routing Skip"):
        omnispeed.bind(mdl, [kv_c, _RouteSkip()])

    # Decode KVPrune rejected:
    class _DecKVPrune(Compressor):
        def bindings(self, spec: Any) -> list[SiteBinding]:
            return [
                SiteBinding(
                    site="llm.layer.1.attn", timing="post", phases=DECODE_ONLY,
                    static_actions=(KVPrune.evict(torch.arange(4)),),
                )
            ]

    with pytest.raises(PlanConflictError, match="Decode KVPrune"):
        omnispeed.bind(mdl, [kv_c, _DecKVPrune()])

    # KVPrune(kind="merge") & 2D per-head KVPrune rejected:
    class _MergeKV(Compressor):
        def bindings(self, spec: Any) -> list[SiteBinding]:
            return [
                SiteBinding(
                    site="llm.layer.1.attn", timing="post", phases=PREFILL_ONLY,
                    static_actions=(KVPrune.merge_kv(torch.zeros(4, dtype=torch.long), num_out=2),),
                )
            ]

    with pytest.raises(PlanConflictError, match="Prefill KVPrune"):
        omnispeed.bind(mdl, [kv_c, _MergeKV()])

    class _HeadKV(Compressor):
        def bindings(self, spec: Any) -> list[SiteBinding]:
            return [
                SiteBinding(
                    site="llm.layer.1.attn", timing="post", phases=PREFILL_ONLY,
                    static_actions=(KVPrune.evict(torch.arange(4), heads=(0,)),),
                )
            ]

    with pytest.raises(PlanConflictError, match="Prefill KVPrune"):
        omnispeed.bind(mdl, [kv_c, _HeadKV()])

    # 2D per-head KVPrune(batch_aligned=False) strictly rejected:
    class _PerHead2DKV(Compressor):
        def bindings(self, spec: Any) -> list[SiteBinding]:
            return [
                SiteBinding(
                    site="llm.layer.1.attn", timing="post", phases=PREFILL_ONLY,
                    static_actions=(KVPrune.evict(torch.zeros((2, 4), dtype=torch.long), batch_aligned=False),),
                )
            ]

    with pytest.raises(PlanConflictError, match="batch_aligned"):
        omnispeed.bind(mdl, [kv_c, _PerHead2DKV()])

    # Skip(target="attn", kv_mode="drop") strictly rejected on KV4 layer:
    class _DropAttnKV(Compressor):
        def bindings(self, spec: Any) -> list[SiteBinding]:
            return [
                SiteBinding(
                    site="llm.layer.1.attn", timing="pre", phases=INFER_ALL,
                    static_actions=(Skip(Region(target="attn", token_scope="all", heads="all"), kv_mode="drop"),),
                )
            ]

    with pytest.raises(PlanConflictError, match="kv_mode='drop'"):
        omnispeed.bind(mdl, [kv_c, _DropAttnKV()])

    # LoopSpec rejected:
    loop_cfg = {
        "model_type": "qwen2_5_vl",
        "omnispeed_loop": {"body_layers": [1, 2], "max_rounds": 2},
        "text_config": {
            "num_hidden_layers": 4, "hidden_size": 256, "intermediate_size": 512,
            "num_attention_heads": 4, "num_key_value_heads": 2, "vocab_size": 1024,
        },
        "vision_config": {"depth": 2, "hidden_size": 128, "intermediate_size": 256, "num_heads": 4, "spatial_merge_size": 2},
    }
    with pytest.raises(BackendCapabilityError, match="LoopSpec"):
        omnispeed.bind(loop_cfg, [KVCacheQuantCompressor(layers=(1,), group_size=32, residual_length=32)])


def test_kv4_dynamic_growth_warm_chunk_left_pad_snapkv_and_mwop_regressions() -> None:
    """Regressions for 4-way blind review P0/P1 catches (dynamic growth seqused_k, warm chunk, left-pad SnapKV, MWOP, static cap)."""
    # 1. Dynamic growth preserves seqused_k across geometric reallocations (P0-1 regression):
    mdl = _make_tiny(head_dim=32, num_layers=2)
    comp = KVCacheQuantCompressor(layers="all", bits=4, group_size=32, residual_length=32)
    with omnispeed.apply(mdl, [comp], cache_mode="dynamic") as rt:
        pkv = rt.create_cache(raw_q_len=32, max_new_tokens=4)
        ids = torch.randint(1, 60, (1, 32))
        out = mdl(ids, past_key_values=pkv, use_cache=True)
        nxt = out.logits[:, -1:, :].argmax(dim=-1)
        # Step 45 decode tokens -> crosses multiple G=32 flushes AND triggers ensure_kv4_capacity() growth!
        for step_i in range(45):
            out = mdl(nxt, past_key_values=pkv, use_cache=True)
            nxt = out.logits[:, -1:, :].argmax(dim=-1)
            buf0 = pkv.get_kv4_buffer(0)
            assert buf0 is not None
            assert int(buf0.seqused_k[0].item()) == 32 + step_i + 1
            assert pkv.layer_length(0) == 32 + step_i + 1

        # 2. Warm-cache prefill chunk keeps existing [0, old_ng) packed bytes BIT-EXACT (no double quantization):
        buf0 = pkv.get_kv4_buffer(0)
        assert buf0 is not None
        old_kp = buf0.k_pack[:, :, :2].clone()
        old_vp = buf0.v_pack[:, :, :2].clone()
        _ = mdl(torch.randint(1, 60, (1, 10)), past_key_values=pkv, use_cache=True)
        buf0_after = pkv.get_kv4_buffer(0)
        assert buf0_after is not None
        assert torch.equal(buf0_after.k_pack[:, :, :2], old_kp)
        assert torch.equal(buf0_after.v_pack[:, :, :2], old_vp)

    # 3. Static cache allows exact max_cache_len without +16 false overflow & strictly rejects > max_cache_len:
    with omnispeed.apply(mdl, [comp], cache_mode="static", max_cache_len=48) as rt_st:
        pkv_s = rt_st.create_cache(raw_q_len=48, max_new_tokens=0, max_cache_len=48)
        _ = mdl(torch.randint(1, 60, (1, 48)), past_key_values=pkv_s, use_cache=True)
        assert pkv_s.layer_length(0) == 48
        with pytest.raises(ConfigValidationError, match="overflow"):
            _ = mdl(torch.randint(1, 60, (1, 1)), past_key_values=pkv_s, use_cache=True)

    # 4. Left-padded B=2 SnapKV + KV4 packs valid trailing tokens (NOT leading PADs):
    snapkv = SnapKVPruner(keep_ratio=0.5, window_size=4, min_keep=4)
    with omnispeed.apply(mdl, [comp, snapkv], cache_mode="dynamic") as rt_sk:
        ids2 = torch.randint(1, 60, (2, 40))
        amask2 = torch.ones((2, 40), dtype=torch.long)
        amask2[1, :16] = 0  # sample 1 has 16 leading PADs, 24 valid tokens!
        pkv2 = rt_sk.create_cache(raw_q_len=40, max_new_tokens=4)
        _ = mdl(ids2, attention_mask=amask2, past_key_values=pkv2, use_cache=True)
        buf2 = pkv2.get_kv4_buffer(0)
        assert buf2 is not None
        sc2 = pkv2.get_sample_kv_lengths(0)
        assert sc2 is not None and sc2[0] > sc2[1] and sc2[1] <= 24
        assert buf2.seqused_k.tolist() == list(sc2)

    # 5. KV4 + vision-scoped Skip(target="attn", heads=(0,)) zeroes ONLY vision tokens' head 0, preserving pure-text output:
    class _VisHead0Skip(Compressor):
        def bindings(self, spec: Any) -> list[SiteBinding]:
            return [
                SiteBinding(
                    site="llm.layer.0.attn", timing="pre", phases=INFER_ALL,
                    static_actions=(Skip(Region(target="attn", token_scope="vision", heads=(0,)), kv_mode="keep"),),
                )
            ]

    ids_txt = torch.randint(1, 60, (1, 16))
    with omnispeed.apply(mdl, [comp], cache_mode="dynamic") as rt_ref:
        out_ref = mdl(ids_txt, past_key_values=rt_ref.create_cache(raw_q_len=16, max_new_tokens=2), use_cache=True).logits
    with omnispeed.apply(mdl, [comp, _VisHead0Skip()], cache_mode="dynamic") as rt_mw:
        out_mw = mdl(ids_txt, past_key_values=rt_mw.create_cache(raw_q_len=16, max_new_tokens=2), use_cache=True).logits
    assert torch.allclose(out_ref, out_mw, atol=1e-5, rtol=1e-5)
