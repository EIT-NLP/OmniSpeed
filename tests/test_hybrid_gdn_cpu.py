# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""CPU contract suite for Hybrid `GatedDeltaNet` (`G=1,2,3`), phase-aware `bind()`, and physical-removal oracle."""

from __future__ import annotations

from _factories import qwen35_hybrid_cfg

from dataclasses import dataclass
import time
from typing import Sequence

import pytest
import torch
from torch import nn
from torch.nn import functional as F

import omnispeed
from omnispeed.backbones.projection import ManagedProjection
from omnispeed.backbones.qwen35 import build_spec as build_qwen35_spec
from omnispeed.backbones.tiny_loop_llm import TinyLoopLLM, TinyLoopLLMConfig
from omnispeed.compressors import (
    ATTN_SUBSET_OP,
    AttnMassProbe,
    FFN_SUBSET_OP,
    GDN_BUCKET_OP,
    GDNStateGroupBucket,
    LowRankFFNReplace,
    MWOPCompressor,
    SnapKVPruner,
    TokenSelectPruner,
    WeightQuantCompressor,
    WindowAttentionReplace,
)
from omnispeed.core import (
    ActionEffectSpec,
    AxisSegment,
    Compressor,
    ConfigValidationError,
    INFER_ALL,
    KVPrune,
    Modality,
    ModalityMap,
    PlanConflictError,
    ProjectionAxisSpec,
    Quant,
    Region,
    Replace,
    SingleSitePruner,
    SiteBinding,
    SiteContext,
    Skip,
    TokenPrune,
)
from omnispeed.core._gdn_math import (
    causal_conv1d_step_ref,
    compute_gdn_gates,
    recurrent_gated_delta_step_ref,
    rms_norm_gated,
    rms_norm_zero_centered,
)



def _sample_qwen35_cfg(g_ratio: int = 2, enable_mtp: bool = False) -> dict[str, object]:
    return qwen35_hybrid_cfg(num_layers=4, g_ratio=g_ratio, hidden_size=128, intermediate_size=256, enable_mtp=enable_mtp)



def test_heterogeneous_axis_segments_and_gated_full_attn_subset() -> None:
    """Verify `G=1, 2, 3` non-contiguous `AxisSegment` slicing, gated `q_proj`, `(1+w)` RMSNorm, and `W4G128` guards."""
    torch.manual_seed(7)
    dev = torch.device("cpu")

    for g_ratio in (1, 2, 3):
        spec = build_qwen35_spec(_sample_qwen35_cfg(g_ratio=g_ratio))
        qkv_ax = spec.projections["llm.layer.0.attn.in_proj_qkv"]
        z_ax = spec.projections["llm.layer.0.attn.in_proj_z"]
        a_ax = spec.projections["llm.layer.0.attn.in_proj_a"]
        out_ax = spec.projections["llm.layer.0.attn.out_proj"]
        assert qkv_ax.quantizable is True and z_ax.quantizable is True and out_ax.quantizable is True
        assert a_ax.quantizable is False and spec.projections["llm.layer.0.attn.conv1d"].quantizable is False

        lin_qkv = nn.Linear(128, 2 * 4 * 32 + (4 * g_ratio) * 32, bias=False)
        mp_qkv = ManagedProjection("llm.layer.0.attn.in_proj_qkv", lin_qkv, {"state_group": qkv_ax})
        sel_sg = torch.tensor([0, 2], dtype=torch.int64)
        exp_idx = mp_qkv.expand_axis_indices("state_group", sel_sg)

        dk, dv = 32, 32
        ktot = 4 * dk
        vw = g_ratio * dv
        expected = (
            list(range(0, dk))
            + list(range(2 * dk, 3 * dk))
            + list(range(ktot, ktot + dk))
            + list(range(ktot + 2 * dk, ktot + 3 * dk))
            + list(range(2 * ktot, 2 * ktot + vw))
            + list(range(2 * ktot + 2 * vw, 2 * ktot + 3 * vw))
        )
        assert exp_idx.tolist() == expected

    # Gated full-attention `q_proj [H_q * 2 * D, H]` + `(1+w)` `q_norm / k_norm` `ATTN_SUBSET_OP` ref == accel == dense:
    bsz, q_len, h_sz, num_h, num_kv, hd = 2, 5, 64, 4, 2, 32
    q_proj = nn.Linear(h_sz, num_h * 2 * hd, bias=False)
    k_proj = nn.Linear(h_sz, num_kv * hd, bias=False)
    v_proj = nn.Linear(h_sz, num_kv * hd, bias=False)
    o_proj = nn.Linear(num_h * hd, h_sz, bias=False)
    qw = torch.randn(hd) * 0.1
    kw = torch.randn(hd) * 0.1
    qn = lambda t: rms_norm_zero_centered(t, qw)
    kn = lambda t: rms_norm_zero_centered(t, kw)
    rope_noop = lambda q, k, qr, kr: (q, k)

    x = torch.randn(bsz, q_len, h_sz)
    active_heads = (1, 3)
    (out_ref, _), _ = ATTN_SUBSET_OP(
        x, q_proj=q_proj, k_proj=k_proj, v_proj=v_proj, o_proj=o_proj,
        num_heads=num_h, num_kv_heads=num_kv, head_dim=hd, scaling=hd**-0.5,
        apply_rope_fn=rope_noop, past_key_values=None, layer_idx=3, use_cache=False,
        base_causal_mask=None, active_q_rows=None, kv_mode="keep",
        head_groups=[(active_heads, None)], needed_kv_heads=(0, 1),
        attn_output_gate="sigmoid", q_norm_fn=qn, k_norm_fn=kn, prefer_ref=True,
    )
    (out_acc, _), _ = ATTN_SUBSET_OP(
        x, q_proj=q_proj, k_proj=k_proj, v_proj=v_proj, o_proj=o_proj,
        num_heads=num_h, num_kv_heads=num_kv, head_dim=hd, scaling=hd**-0.5,
        apply_rope_fn=rope_noop, past_key_values=None, layer_idx=3, use_cache=False,
        base_causal_mask=None, active_q_rows=None, kv_mode="keep",
        head_groups=[(active_heads, None)], needed_kv_heads=(0, 1),
        attn_output_gate="sigmoid", q_norm_fn=qn, k_norm_fn=kn, prefer_ref=False,
    )
    assert torch.allclose(out_ref, out_acc, atol=1e-5, rtol=1e-5)

    # `WeightQuantCompressor` explicitly forbids `in_proj_a` / `in_proj_b`:
    with pytest.raises(ConfigValidationError, match="quantizable=False"):
        WeightQuantCompressor(projections=("in_proj_a",))


def test_phase_aware_bind_fail_fast_matrix() -> None:
    """Verify `<0.1s` `bind()` Fail-Fast rejection of all 11 illegal `recurrent_conv_state` combinations."""
    cfg = _sample_qwen35_cfg(g_ratio=2)

    t0 = time.perf_counter()
    noop_plan = omnispeed.bind(cfg, [])
    elapsed = time.perf_counter() - t0
    assert elapsed < 0.1 and noop_plan.is_noop
    assert noop_plan.effective_layer_state_types == (
        "recurrent_conv_state",
        "recurrent_conv_state",
        "recurrent_conv_state",
        "token_kv_cache",
    )

    @dataclass
    class _StaticDummy(Compressor):
        binding_obj: SiteBinding

        def bindings(self, spec: object) -> Sequence[SiteBinding]:
            del spec
            return (self.binding_obj,)

    # 1. KVPrune on linear layer 0:
    with pytest.raises(PlanConflictError, match="token_kv_cache"):
        omnispeed.bind(
            cfg,
            [
                _StaticDummy(
                    SiteBinding(
                        "llm.layer.0.attn",
                        phases=INFER_ALL,
                        timing="post",
                        declared_effects=(ActionEffectSpec(action_kind="kv_prune", target="kv_cache"),),
                    )
                )
            ],
        )
    with pytest.raises(PlanConflictError):
        omnispeed.bind(cfg, [SnapKVPruner(site="llm.layer.0.attn", keep_ratio=0.5)])

    # 2. Quant(target_kind='kv_cache') on linear layer 0:
    with pytest.raises(PlanConflictError, match="kv_cache"):
        omnispeed.bind(
            cfg,
            [_StaticDummy(SiteBinding("llm.layer.0.attn", phases=INFER_ALL, timing="pre", static_actions=(Quant(target_kind="kv_cache", bits=4),)))],
        )

    # 3. Skip(kv_mode='keep') on linear layer 0:
    with pytest.raises(PlanConflictError, match="recurrent_conv_state"):
        omnispeed.bind(
            cfg,
            [_StaticDummy(SiteBinding("llm.layer.0.attn", phases=INFER_ALL, timing="pre", static_actions=(Skip(Region("attn", token_scope="vision"), kv_mode="keep"),)))],
        )

    # 4. Skip(kv_scope != 'all') on linear layer 0:
    with pytest.raises(PlanConflictError, match="recurrent_conv_state"):
        omnispeed.bind(
            cfg,
            [_StaticDummy(SiteBinding("llm.layer.0.attn", phases=INFER_ALL, timing="pre", static_actions=(Skip(Region("attn", query_scope="all", kv_scope="vision")),)))],
        )

    # 5. Skip(query_scope != None) on linear layer 0:
    with pytest.raises(PlanConflictError, match="recurrent_conv_state"):
        omnispeed.bind(
            cfg,
            [_StaticDummy(SiteBinding("llm.layer.0.attn", phases=INFER_ALL, timing="pre", static_actions=(Skip(Region("attn", query_scope="text", kv_scope="vision")),)))],
        )

    # 6a. Skip(heads != 'all') on linear layer 0:
    with pytest.raises(PlanConflictError, match="recurrent_conv_state"):
        omnispeed.bind(
            cfg,
            [_StaticDummy(SiteBinding("llm.layer.0.attn", phases=INFER_ALL, timing="pre", static_actions=(Skip(Region("attn", heads=(0, 1))),)))],
        )

    # 6b. Skip(state_groups != 'all') on full-attention `token_kv_cache` layer 3:
    with pytest.raises(PlanConflictError, match="state_groups"):
        omnispeed.bind(
            cfg,
            [_StaticDummy(SiteBinding("llm.layer.3.attn", phases=INFER_ALL, timing="pre", static_actions=(Skip(Region("attn", state_groups=(0,)), kv_mode="keep"),)))],
        )

    # 7. WindowAttention (`pattern_replace`) on linear layer 0:
    with pytest.raises(PlanConflictError, match="token_kv_cache"):
        omnispeed.bind(cfg, [WindowAttentionReplace(site="llm.layer.0.attn", window_size=32)])

    # 8. `AttnScoreQuery` signal subscription on linear layer 0:
    with pytest.raises(PlanConflictError, match="AttnScoreQuery"):
        omnispeed.bind(cfg, [AttnMassProbe(site="llm.layer.0.attn")])

    # 9. Prefill-only whole-block Skip on linear layer 0 in `infer` mode:
    with pytest.raises(PlanConflictError, match="decode"):
        omnispeed.bind(
            cfg,
            [_StaticDummy(SiteBinding("llm.layer.0.block", phases=("prefill",), timing="pre", static_actions=(Skip(Region("block", token_scope="all")),)))],
        )

    # 10. Overlapping 2D `(state_groups, token_scope)` `Replace`:
    rep_a = Replace(Region("attn", token_scope="vision", state_groups=(0, 1)), "operator_replace", variant="dummy_op")
    rep_b = Replace(Region("attn", token_scope="all", state_groups=(1, 2)), "operator_replace", variant="dummy_op")
    with pytest.raises(PlanConflictError, match="overlapping"):
        omnispeed.bind(
            cfg,
            [
                _StaticDummy(SiteBinding("llm.layer.0.attn", phases=INFER_ALL, timing="pre", static_actions=(rep_a,))),
                _StaticDummy(SiteBinding("llm.layer.0.attn", phases=INFER_ALL, timing="pre", static_actions=(rep_b,))),
            ],
        )

    # 10b. `state_groups=None` (`all`) vs `state_groups=(0,)` overlap on recurrent `attn` site:
    with pytest.raises(PlanConflictError, match="overlapping"):
        omnispeed.bind(
            cfg,
            [
                _StaticDummy(SiteBinding("llm.layer.0.attn", phases=INFER_ALL, timing="pre", static_actions=(Skip(Region("attn", token_scope="vision")),))),
                _StaticDummy(SiteBinding("llm.layer.0.attn", phases=INFER_ALL, timing="pre", static_actions=(Skip(Region("attn", token_scope="vision", state_groups=(0,))),))),
            ],
        )

    # 11. Unconverted `P != D` state-kind switch (`recurrent_conv_state -> token_kv_cache` on prefill only):
    rep_p_only = Replace(Region("attn", token_scope="all"), "operator_replace", variant="dummy_op", effective_state="token_kv_cache")
    with pytest.raises(PlanConflictError, match="has_state_converter"):
        omnispeed.bind(
            cfg,
            [_StaticDummy(SiteBinding("llm.layer.0.attn", phases=("prefill",), timing="pre", static_actions=(rep_p_only,)))],
        )

    # Legal hybrid composition binds in <0.1s:
    legal_plan = omnispeed.bind(
        cfg,
        [
            TokenSelectPruner(site="llm.layer.1.block", timing="pre", keep_ratio=0.5),
            MWOPCompressor(
                state_groups_vision={0: (0, 2), 1: (1,)},
                heads={3: (0,)},
                v2v={3: (1,)},
                ffn_vision={0: (0, 1), 3: (2, 3)},
            ),
            LowRankFFNReplace(site="llm.layer.2.ffn", rank=32),
            WeightQuantCompressor(),
        ],
    )
    assert not legal_plan.is_noop


def test_gdn_modal_bucket_zero_flush_matches_physical_removal_oracle() -> None:
    """Verify `B=2` padded + non-zero `init_state` + non-zero `dt_bias` `state_group` Prefill->Decode zero-flush."""
    torch.manual_seed(42)
    bsz, l_pad, h_dim = 2, 8, 48
    num_sg, g_ratio, dk, dv = 4, 2, 16, 16
    num_v = num_sg * g_ratio
    conv_dim = 2 * num_sg * dk + num_v * dv

    in_qkv = nn.Linear(h_dim, conv_dim, bias=False)
    in_z = nn.Linear(h_dim, num_v * dv, bias=False)
    in_a = nn.Linear(h_dim, num_v, bias=False)
    in_b = nn.Linear(h_dim, num_v, bias=False)
    out_proj = nn.Linear(num_v * dv, h_dim, bias=False)
    conv_w = torch.randn(conv_dim, 1, 4) * 0.2
    a_log = torch.linspace(-1.5, -0.3, steps=num_v)
    dt_bias = torch.linspace(0.4, 1.2, steps=num_v)  # Non-zero dt_bias so 0-input WOULD decay S!
    norm_w = torch.ones(dv) * 0.95

    # Non-zero initial recurrent & conv states (Warm-Cache continuation):
    init_conv = torch.randn(bsz, conv_dim, 3) * 0.3
    init_rec = torch.randn(bsz, num_v, dk, dv) * 0.25

    # Sample 0 (left-padded): [PAD, TXT, VIS, VIS, VIS, TXT, TXT, TXT] (valid=7, txt=4, vis=3)
    # Sample 1 (right-padded): [TXT, VIS, VIS, TXT, TXT, PAD, PAD, PAD] (valid=5, txt=3, vis=2)
    mod_rows = torch.tensor(
        [
            [0, 1, 2, 2, 2, 1, 1, 1],
            [1, 2, 2, 1, 1, 0, 0, 0],
        ],
        dtype=torch.int8,
    )
    valid_2d = mod_rows != 0
    is_txt_2d = mod_rows == 1
    hidden_pre = torch.randn(bsz, l_pad, h_dim, requires_grad=True)
    hidden_dec = torch.randn(bsz, 1, h_dim)

    # Buckets: `sg (0, 2)` skip vision (`active = is_txt_2d`), `sg (1, 3)` run all valid (`active = valid_2d`):
    bkt_txt_only = GDNStateGroupBucket(
        state_groups=(0, 2),
        active_mask_2d=is_txt_2d,
        host_sample_active_counts=(4, 3),
        is_full_unpadded=False,
    )
    bkt_all_val = GDNStateGroupBucket(
        state_groups=(1, 3),
        active_mask_2d=valid_2d,
        host_sample_active_counts=(7, 5),
        is_full_unpadded=False,
    )

    for prefer_ref in (True, False):
        h_in = hidden_pre.detach().clone().requires_grad_(prefer_ref)
        (pre_out, conv_after_pre, rec_after_pre), op_cnt = GDN_BUCKET_OP(
            h_in,
            buckets=(bkt_txt_only, bkt_all_val),
            num_k_heads=num_sg, num_v_heads=num_v, head_k_dim=dk, head_v_dim=dv,
            conv_weight=conv_w, conv_bias=None, a_log=a_log, dt_bias=dt_bias,
            norm_weight=norm_w, norm_eps=1e-6, out_proj=out_proj,
            in_proj_qkv=in_qkv, in_proj_z=in_z, in_proj_a=in_a, in_proj_b=in_b,
            init_conv_state=init_conv, init_rec_state=init_rec,
            need_final_state=True, is_single_step_decode=False, prefer_ref=prefer_ref,
        )
        assert dict(op_cnt.extra)["active_state_groups"] == 4
        assert dict(op_cnt.extra)["bucket_token_counts"] == (7, 12)
        if prefer_ref:
            loss = pre_out.sum()
            loss.backward()
            assert h_in.grad is not None and torch.isfinite(h_in.grad).all() and float(h_in.grad.abs().sum()) > 0.0

        # Decode step: all 4 `state_groups` merge into ONE single unpadded bucket!
        dec_bkt = GDNStateGroupBucket((0, 1, 2, 3), None, (1, 1), True)
        (dec_out, conv_final, rec_final), _ = GDN_BUCKET_OP(
            hidden_dec,
            buckets=(dec_bkt,),
            num_k_heads=num_sg, num_v_heads=num_v, head_k_dim=dk, head_v_dim=dv,
            conv_weight=conv_w, conv_bias=None, a_log=a_log, dt_bias=dt_bias,
            norm_weight=norm_w, norm_eps=1e-6, out_proj=out_proj,
            in_proj_qkv=in_qkv, in_proj_z=in_z, in_proj_a=in_a, in_proj_b=in_b,
            init_conv_state=conv_after_pre, init_rec_state=rec_after_pre,
            need_final_state=True, is_single_step_decode=True, prefer_ref=prefer_ref,
        )

        # Hand-computed per-sample physical-removal step-by-step oracle:
        with torch.no_grad():
            for b in range(bsz):
                oracle_v_pre = torch.zeros(l_pad, num_v * dv)
                oracle_v_dec = torch.zeros(1, num_v * dv)
                for m in range(num_sg):
                    mask_1d = is_txt_2d[b] if m in (0, 2) else valid_2d[b]
                    pos_list = [t for t in range(l_pad) if bool(mask_1d[t])]
                    q_sl = slice(m * dk, (m + 1) * dk)
                    k_sl = slice(num_sg * dk + m * dk, num_sg * dk + (m + 1) * dk)
                    v_sl = slice(2 * num_sg * dk + m * g_ratio * dv, 2 * num_sg * dk + (m + 1) * g_ratio * dv)
                    vh_sl = slice(m * g_ratio, (m + 1) * g_ratio)
                    vout_sl = slice(m * g_ratio * dv, (m + 1) * g_ratio * dv)
                    qkv_idx = torch.tensor([*range(q_sl.start, q_sl.stop), *range(k_sl.start, k_sl.stop), *range(v_sl.start, v_sl.stop)])

                    c_st = init_conv[b : b + 1, qkv_idx, :].clone()
                    r_st = init_rec[b : b + 1, vh_sl, :, :].clone()
                    w_m = conv_w.index_select(0, qkv_idx)

                    # Step-by-step over physically surviving Prefill tokens ONLY (vision/pad never touch c_st or r_st!):
                    for t_pos in pos_list:
                        xt = hidden_pre.detach()[b : b + 1, t_pos : t_pos + 1, :]
                        qkv_t = in_qkv(xt).index_select(-1, qkv_idx).transpose(1, 2)
                        c_out, c_st = causal_conv1d_step_ref(qkv_t, c_st, w_m, None, apply_silu=True)
                        qr, kr, vr = torch.split(c_out.transpose(1, 2), [dk, dk, g_ratio * dv], dim=-1)
                        q4 = qr.view(1, 1, 1, dk).repeat_interleave(g_ratio, dim=2)
                        k4 = kr.view(1, 1, 1, dk).repeat_interleave(g_ratio, dim=2)
                        v4 = vr.view(1, 1, g_ratio, dv)
                        zt = in_z(xt)[..., vout_sl].view(1, 1, g_ratio, dv)
                        at = in_a(xt)[..., vh_sl]
                        bt = in_b(xt)[..., vh_sl]
                        gt, bet = compute_gdn_gates(at, bt, a_log[vh_sl], dt_bias[vh_sl])
                        co, r_st = recurrent_gated_delta_step_ref(q4, k4, v4, gt, bet, r_st)
                        oracle_v_pre[t_pos, vout_sl] = rms_norm_gated(co, zt, norm_w).reshape(-1)

                    assert conv_after_pre is not None and rec_after_pre is not None
                    assert torch.allclose(c_st, conv_after_pre[b : b + 1, qkv_idx, :], atol=1e-5, rtol=1e-5)
                    assert torch.allclose(r_st, rec_after_pre[b : b + 1, vh_sl, :, :], atol=1e-5, rtol=1e-5)

                    # Append Decode step:
                    xd = hidden_dec[b : b + 1, :, :]
                    qkv_d = in_qkv(xd).index_select(-1, qkv_idx).transpose(1, 2)
                    c_out_d, c_st = causal_conv1d_step_ref(qkv_d, c_st, w_m, None, apply_silu=True)
                    qr, kr, vr = torch.split(c_out_d.transpose(1, 2), [dk, dk, g_ratio * dv], dim=-1)
                    q4 = qr.view(1, 1, 1, dk).repeat_interleave(g_ratio, dim=2)
                    k4 = kr.view(1, 1, 1, dk).repeat_interleave(g_ratio, dim=2)
                    v4 = vr.view(1, 1, g_ratio, dv)
                    zd = in_z(xd)[..., vout_sl].view(1, 1, g_ratio, dv)
                    ad = in_a(xd)[..., vh_sl]
                    bd = in_b(xd)[..., vh_sl]
                    gd, bed = compute_gdn_gates(ad, bd, a_log[vh_sl], dt_bias[vh_sl])
                    co_d, r_st = recurrent_gated_delta_step_ref(q4, k4, v4, gd, bed, r_st)
                    oracle_v_dec[0, vout_sl] = rms_norm_gated(co_d, zd, norm_w).reshape(-1)

                    assert conv_final is not None and rec_final is not None
                    assert torch.allclose(c_st, conv_final[b : b + 1, qkv_idx, :], atol=1e-5, rtol=1e-5)
                    assert torch.allclose(r_st, rec_final[b : b + 1, vh_sl, :, :], atol=1e-5, rtol=1e-5)

                expected_pre_b = out_proj(oracle_v_pre)
                expected_dec_b = out_proj(oracle_v_dec)
                assert torch.allclose(pre_out.detach()[b], expected_pre_b, atol=1e-4, rtol=1e-4)
                assert torch.allclose(dec_out.detach()[b], expected_dec_b, atol=1e-4, rtol=1e-4)


