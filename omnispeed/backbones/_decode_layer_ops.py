# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Per-layer CUDA-Graph-capturable execution helpers (`token_kv_cache`, `GatedDeltaNet`, and `FFN`).

Layer L2 (`omnispeed.backbones`): internal companion to `omnispeed.backbones._decode_graph`.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from omnispeed.backbones._decode_graph_plan import (
    CompiledDecodeLayer,
    decode_query_scope_matches,
    kv_tags_mask_2d,
)
from omnispeed._kernels.gdn import causal_conv1d_step_accel, recurrent_gated_delta_step_accel
from omnispeed._kernels.kv4 import kv4_decode_attn_accel, kv4_ring_flush_accel
from omnispeed.core._gdn_math import compute_gdn_gates, rms_norm_gated


def _proj_apply(
    proj: Any,
    x: torch.Tensor,
    *,
    in_sel: torch.Tensor | None = None,
    out_sel: torch.Tensor | None = None,
    x_is_compact: bool = False,
) -> torch.Tensor:
    if hasattr(proj, "project"):
        return proj.project(x, in_sel=in_sel, out_sel=out_sel, x_is_compact=x_is_compact, prefer_ref=False)
    if in_sel is None and out_sel is None:
        return proj(x)
    sub_fn = getattr(proj, "project_subset", None)
    if callable(sub_fn):
        return sub_fn(x, in_sel=in_sel, out_sel=out_sel, x_is_compact=x_is_compact, prefer_ref=False)
    w = proj.weight
    b = getattr(proj, "bias", None)
    if out_sel is not None:
        w = w.index_select(0, out_sel)
        if isinstance(b, torch.Tensor):
            b = b.index_select(0, out_sel)
    if in_sel is not None:
        w = w.index_select(1, in_sel)
        if not x_is_compact:
            x = x.index_select(-1, in_sel)
    return F.linear(x, w, b)


def run_decode_gdn_layer(
    runner: Any,
    *,
    meta: CompiledDecodeLayer,
    dec_layer: nn.Module,
    normed: torch.Tensor,
    bsz: int,
    dev: torch.device,
) -> torch.Tensor:
    """Execute a single-step `recurrent_conv_state` (`GatedDeltaNet`) layer inside CUDA Graph capture/replay."""
    l_idx = meta.layer_idx
    la_mod = dec_layer.linear_attn
    p_pfx = f"{runner._component}.layer.{l_idx}"
    rec_spec = runner._plan.spec.recurrent_state_specs[l_idx]
    num_sg = rec_spec.num_state_groups
    g_ratio = rec_spec.v_heads_per_group
    dk = rec_spec.k_head_dim
    dv = rec_spec.v_head_dim
    act_sg = meta.active_state_groups
    m_cnt = len(act_sg)
    if m_cnt == 0:
        o_p = runner._rt.get_projection_or_module(f"{p_pfx}.attn.out_proj", getattr(la_mod, "out_proj", None))
        b_o = getattr(getattr(o_p, "module", o_p), "bias", None)
        return b_o.view(1, 1, -1).expand_as(normed).clone() if isinstance(b_o, torch.Tensor) else torch.zeros_like(normed)

    in_qkv = runner._rt.get_projection_or_module(f"{p_pfx}.attn.in_proj_qkv", getattr(la_mod, "in_proj_qkv", None))
    in_z = runner._rt.get_projection_or_module(f"{p_pfx}.attn.in_proj_z", getattr(la_mod, "in_proj_z", None))
    in_a = runner._rt.get_projection_or_module(f"{p_pfx}.attn.in_proj_a", getattr(la_mod, "in_proj_a", None))
    in_b = runner._rt.get_projection_or_module(f"{p_pfx}.attn.in_proj_b", getattr(la_mod, "in_proj_b", None))
    in_qkvz = runner._rt.get_projection_or_module(f"{p_pfx}.attn.in_proj_qkvz", getattr(la_mod, "in_proj_qkvz", None))
    in_ba = runner._rt.get_projection_or_module(f"{p_pfx}.attn.in_proj_ba", getattr(la_mod, "in_proj_ba", None))
    out_p = runner._rt.get_projection_or_module(f"{p_pfx}.attn.out_proj", getattr(la_mod, "out_proj", None))

    qkv_sel = None if meta.gdn_qkv_sel is None else runner._dev_i64(meta.gdn_qkv_sel, dev)
    v_sel = None if meta.gdn_v_sel is None else runner._dev_i64(meta.gdn_v_sel, dev)
    vh_sel = None if meta.gdn_vh_sel is None else runner._dev_i64(meta.gdn_vh_sel, dev)
    hv_sub = m_cnt * g_ratio
    v_sub_dim = hv_sub * dv

    if in_qkv is not None:
        mixed_qkv = _proj_apply(in_qkv, normed, out_sel=qkv_sel)
        z_4d = _proj_apply(in_z, normed, out_sel=v_sel).view(bsz, 1, hv_sub, dv)
        a_3d = _proj_apply(in_a, normed, out_sel=vh_sel)
        b_3d = _proj_apply(in_b, normed, out_sel=vh_sel)
    else:
        grp_qkvz = 2 * dk + 2 * g_ratio * dv
        grp_ba = 2 * g_ratio
        qkvz_sel = (
            None
            if m_cnt == num_sg
            else runner._dev_i64(tuple(m * grp_qkvz + d for m in act_sg for d in range(grp_qkvz)), dev)
        )
        ba_sel = (
            None
            if m_cnt == num_sg
            else runner._dev_i64(tuple(m * grp_ba + d for m in act_sg for d in range(grp_ba)), dev)
        )
        pq = _proj_apply(in_qkvz, normed, out_sel=qkvz_sel).view(bsz, 1, m_cnt, grp_qkvz)
        pb = _proj_apply(in_ba, normed, out_sel=ba_sel).view(bsz, 1, m_cnt, grp_ba)
        qp, kp, vp, zp = torch.split(pq, [dk, dk, g_ratio * dv, g_ratio * dv], dim=-1)
        bp, ap = torch.split(pb, [g_ratio, g_ratio], dim=-1)
        mixed_qkv = torch.cat([qp.reshape(bsz, 1, -1), kp.reshape(bsz, 1, -1), vp.reshape(bsz, 1, -1)], dim=-1)
        z_4d = zp.reshape(bsz, 1, hv_sub, dv)
        a_3d = ap.reshape(bsz, 1, hv_sub)
        b_3d = bp.reshape(bsz, 1, hv_sub)

    conv_buf = runner.conv_pool[l_idx]
    rec_buf = runner.rec_pool[l_idx]
    conv_w = la_mod.conv1d.weight
    conv_b = la_mod.conv1d.bias

    if qkv_sel is None:
        conv_out_bcl, _ = causal_conv1d_step_accel(
            mixed_qkv.transpose(1, 2), conv_buf, conv_w, conv_b, apply_silu=True, inplace_state=True
        )
    else:
        c_sub = conv_buf.index_select(1, qkv_sel)
        w_sub = conv_w.index_select(0, qkv_sel)
        b_sub = conv_b.index_select(0, qkv_sel) if isinstance(conv_b, torch.Tensor) else None
        conv_out_bcl, c_next = causal_conv1d_step_accel(
            mixed_qkv.transpose(1, 2), c_sub, w_sub, b_sub, apply_silu=True, inplace_state=False
        )
        conv_buf.index_copy_(1, qkv_sel, c_next)

    k_sub_tot = m_cnt * dk
    q_r, k_r, v_r = torch.split(conv_out_bcl.transpose(1, 2), [k_sub_tot, k_sub_tot, v_sub_dim], dim=-1)
    q_4d = q_r.view(bsz, 1, m_cnt, dk)
    k_4d = k_r.view(bsz, 1, m_cnt, dk)
    v_4d = v_r.view(bsz, 1, hv_sub, dv)
    if g_ratio > 1:
        q_4d = q_4d.repeat_interleave(g_ratio, dim=2)
        k_4d = k_4d.repeat_interleave(g_ratio, dim=2)

    alog = la_mod.A_log if vh_sel is None else la_mod.A_log.index_select(0, vh_sel)
    dtb = la_mod.dt_bias if vh_sel is None else la_mod.dt_bias.index_select(0, vh_sel)
    g_3d, beta_3d = compute_gdn_gates(a_3d, b_3d, alog, dtb)

    if vh_sel is None:
        core_out, _ = recurrent_gated_delta_step_accel(
            q_4d, k_4d, v_4d, g_3d, beta_3d, rec_buf,
            output_final_state=True, use_qk_l2norm=True, inplace_state=True,
        )
    else:
        r_sub = rec_buf.index_select(1, vh_sel)
        core_out, r_next = recurrent_gated_delta_step_accel(
            q_4d, k_4d, v_4d, g_3d, beta_3d, r_sub,
            output_final_state=True, use_qk_l2norm=True, inplace_state=False,
        )
        assert r_next is not None
        rec_buf.index_copy_(1, vh_sel, r_next)

    norm_eps = float(getattr(la_mod.norm, "eps", getattr(la_mod.norm, "variance_epsilon", 1e-6)))
    normed_v = rms_norm_gated(core_out, z_4d, la_mod.norm.weight, eps=norm_eps).reshape(bsz, 1, v_sub_dim)
    return _proj_apply(out_p, normed_v, in_sel=v_sel, x_is_compact=(v_sel is not None))


def run_decode_kv_attn_layer(
    runner: Any,
    *,
    meta: CompiledDecodeLayer,
    dec_layer: nn.Module,
    normed: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    cu_k: torch.Tensor,
    col_arange: torch.Tensor,
    bsz: int,
    b_cap: int,
    dev: torch.device,
) -> torch.Tensor | None:
    """Execute a single-step `token_kv_cache` layer (with optional `q_norm / k_norm` & gated `q_proj`)."""
    l_idx = meta.layer_idx
    s_attn = dec_layer.self_attn
    p_pfx = f"{runner._component}.layer.{l_idx}"
    q_p = runner._rt.get_projection_or_module(f"{p_pfx}.attn.q_proj", getattr(s_attn, "q_proj", None))
    k_p = runner._rt.get_projection_or_module(f"{p_pfx}.attn.k_proj", getattr(s_attn, "k_proj", None))
    v_p = runner._rt.get_projection_or_module(f"{p_pfx}.attn.v_proj", getattr(s_attn, "v_proj", None))
    o_p = runner._rt.get_projection_or_module(f"{p_pfx}.attn.o_proj", getattr(s_attn, "o_proj", None))
    qn_fn = getattr(s_attn, "q_norm", None)
    kn_fn = getattr(s_attn, "k_norm", None)

    if meta.kv_quant_spec is not None:
        kv4_buf = runner.kv4_pool[l_idx]
        if meta.writes_kv:
            k_4d = _proj_apply(k_p, normed).view(bsz, 1, runner.num_kv_heads, runner.head_dim)
            v_new = _proj_apply(v_p, normed).view(bsz, 1, runner.num_kv_heads, runner.head_dim).transpose(1, 2)
            if kn_fn is not None:
                k_4d = kn_fn(k_4d)
            k_new = runner._rotate_single(s_attn, k_4d.transpose(1, 2), cos, sin)
            kv4_ring_flush_accel(kv4_buf, k_new, v_new)
        num_act_h = len(meta.active_heads)
        if num_act_h == 0:
            return None
        q_raw = _proj_apply(q_p, normed)
        gate_4d_q: torch.Tensor | None = None
        if meta.attn_output_gate != "none":
            q_4d_q, gate_4d_q = q_raw.view(bsz, 1, runner.num_heads, 2 * runner.head_dim).chunk(2, dim=-1)
        else:
            q_4d_q = q_raw.view(bsz, 1, runner.num_heads, runner.head_dim)
        if qn_fn is not None:
            q_4d_q = qn_fn(q_4d_q)
        q_rot = runner._rotate_single(s_attn, q_4d_q.transpose(1, 2), cos, sin)
        ctx_bhsd = kv4_decode_attn_accel(q_rot, kv4_buf, scaling=float(s_attn.scaling))
        assert ctx_bhsd is not None
        if num_act_h < runner.num_heads:
            act_h_t = runner._dev_i64(meta.active_heads, dev)
            zero_ctx = torch.zeros_like(ctx_bhsd)
            ctx_bhsd = zero_ctx.index_copy(1, act_h_t, ctx_bhsd.index_select(1, act_h_t))
        ctx_4d_q = ctx_bhsd.transpose(1, 2)
        if gate_4d_q is not None:
            ctx_4d_q = ctx_4d_q * (torch.sigmoid(gate_4d_q) if meta.attn_output_gate == "sigmoid" else F.silu(gate_4d_q))
        return _proj_apply(o_p, ctx_4d_q.contiguous().view(bsz, 1, runner.num_heads * runner.head_dim))

    k_pool_l = runner.k_pool[l_idx]
    v_pool_l = runner.v_pool[l_idx]
    assert k_pool_l is not None and v_pool_l is not None

    if meta.writes_kv:
        if len(meta.needed_kv_heads) == runner.num_kv_heads:
            k_4d = _proj_apply(k_p, normed).view(bsz, 1, runner.num_kv_heads, runner.head_dim)
            v_new = _proj_apply(v_p, normed).view(bsz, 1, runner.num_kv_heads, runner.head_dim).transpose(1, 2)
        else:
            kv_cols = runner._dev_i64(
                tuple(g * runner.head_dim + d for g in meta.needed_kv_heads for d in range(runner.head_dim)), dev
            )
            kv_h_dev = runner._dev_i64(meta.needed_kv_heads, dev)
            ks_4d = _proj_apply(k_p, normed, out_sel=kv_cols).view(bsz, 1, len(meta.needed_kv_heads), runner.head_dim)
            vs = _proj_apply(v_p, normed, out_sel=kv_cols).view(bsz, 1, len(meta.needed_kv_heads), runner.head_dim).transpose(1, 2)
            k_4d = normed.new_zeros((bsz, 1, runner.num_kv_heads, runner.head_dim)).index_copy(2, kv_h_dev, ks_4d)
            v_new = normed.new_zeros((bsz, runner.num_kv_heads, 1, runner.head_dim)).index_copy(1, kv_h_dev, vs)
        if kn_fn is not None:
            k_4d = kn_fn(k_4d)
        k_new = runner._rotate_single(s_attn, k_4d.transpose(1, 2), cos, sin)

        cur_seq = runner.seqused_k_pool[l_idx]
        slot_i64 = cur_seq.to(torch.int64)
        slot_4d = slot_i64.view(bsz, 1, 1, 1).expand(bsz, 1, runner.num_kv_heads, runner.head_dim)
        k_pool_l.scatter_(1, slot_4d, k_new.transpose(1, 2))
        v_pool_l.scatter_(1, slot_4d, v_new.transpose(1, 2))
        if l_idx in runner.tags_pool:
            runner.tags_pool[l_idx].scatter_(1, slot_i64[:, None], runner.static_step_tag)
        if l_idx in runner.pos_pool:
            runner.pos_pool[l_idx].scatter_(1, slot_i64[:, None], runner.static_step_src_pos)
        cur_seq.add_(1)

    num_act_h = len(meta.active_heads)
    if num_act_h == 0:
        return None

    qp_sel = None if meta.q_proj_sel is None else runner._dev_i64(meta.q_proj_sel, dev)
    o_in_sel = None if meta.q_col_sel is None else runner._dev_i64(meta.q_col_sel, dev)
    q_raw = _proj_apply(q_p, normed, out_sel=qp_sel)
    gate_4d: torch.Tensor | None = None
    if meta.attn_output_gate != "none":
        q_4d, gate_4d = q_raw.view(bsz, 1, num_act_h, 2 * runner.head_dim).chunk(2, dim=-1)
    else:
        q_4d = q_raw.view(bsz, 1, num_act_h, runner.head_dim)
    if qn_fn is not None:
        q_4d = qn_fn(q_4d)
    q_act = runner._rotate_single(s_attn, q_4d.transpose(1, 2), cos, sin)

    k_bkt = k_pool_l[:, :b_cap]
    v_bkt = v_pool_l[:, :b_cap]
    seq_used = runner.seqused_k_pool[l_idx]

    if len(meta.clusters) == 1 and meta.clusters[0].use_aten_varlen and num_act_h == runner.num_heads:
        cl0 = meta.clusters[0]
        q_3d = q_act.transpose(1, 2).reshape(bsz, runner.num_heads, runner.head_dim)
        k_3d = k_bkt.reshape(bsz * b_cap, runner.num_kv_heads, runner.head_dim)
        v_3d = v_bkt.reshape(bsz * b_cap, runner.num_kv_heads, runner.head_dim)
        out_3d = torch.ops.aten._flash_attention_forward(
            q_3d, k_3d, v_3d, runner._cu_q, cu_k, 1, b_cap, 0.0, True, False,
            scale=float(s_attn.scaling), window_size_left=cl0.aten_win_left,
            window_size_right=cl0.aten_win_right, seqused_k=seq_used,
        )[0]
        ctx_4d = out_3d.view(bsz, 1, runner.num_heads, runner.head_dim)
    else:
        ctx_act = normed.new_zeros((bsz, num_act_h, 1, runner.head_dim))
        for cl in meta.clusters:
            loc_i = runner._dev_i64(cl.local_q_indices, dev)
            q_grp = q_act.index_select(1, loc_i)
            if cl.use_aten_varlen:
                if len(cl.heads) == runner.num_heads:
                    k_fa, v_fa = k_bkt, v_bkt
                    h_kv_g = runner.num_kv_heads
                else:
                    kv_i = runner._dev_i64(cl.kv_head_indices, dev)
                    k_fa = k_bkt.index_select(2, kv_i)
                    v_fa = v_bkt.index_select(2, kv_i)
                    h_kv_g = len(cl.kv_head_indices)
                out_g = torch.ops.aten._flash_attention_forward(
                    q_grp.transpose(1, 2).reshape(bsz, len(cl.heads), runner.head_dim),
                    k_fa.reshape(bsz * b_cap, h_kv_g, runner.head_dim),
                    v_fa.reshape(bsz * b_cap, h_kv_g, runner.head_dim),
                    runner._cu_q, cu_k, 1, b_cap, 0.0, True, False,
                    scale=float(s_attn.scaling), window_size_left=cl.aten_win_left,
                    window_size_right=cl.aten_win_right, seqused_k=seq_used,
                )[0].view(bsz, 1, len(cl.heads), runner.head_dim).transpose(1, 2)
                ctx_act = ctx_act.index_copy(1, loc_i, out_g.to(ctx_act.dtype))
            else:
                all_h_ordered = len(cl.heads) == runner.num_heads
                valid_slot = col_arange[None, :] < seq_used[:, None]
                allow = valid_slot
                tags_bkt = runner.tags_pool[l_idx][:, :b_cap] if l_idx in runner.tags_pool else None
                pos_bkt = runner.pos_pool[l_idx][:, :b_cap] if l_idx in runner.pos_pool else None

                for q_sc, k_sc, wp in cl.win_rules:
                    if wp.coord_mode == "source" and pos_bkt is not None:
                        pq = (
                            runner.static_step_src_pos
                            if not meta.writes_kv
                            else pos_bkt.gather(1, (seq_used - 1).clamp(min=0).to(torch.int64)[:, None])
                        )
                        pk = pos_bkt
                    else:
                        pq = (seq_used - 1).clamp(min=0)[:, None]
                        pk = col_arange[None, :]
                    diff = pq - pk
                    rule_ok = (diff >= -wp.window_right) & (diff < wp.window_size)
                    if wp.sink_size > 0:
                        if wp.sink_referential == "kv_scope" and k_sc != "all" and tags_bkt is not None:
                            km_s = kv_tags_mask_2d(tags_bkt, k_sc) & valid_slot
                            kr = km_s.to(torch.int32).cumsum(dim=1) - 1
                            rule_ok = rule_ok | (km_s & (kr < wp.sink_size))
                        else:
                            rule_ok = rule_ok | (pk < wp.sink_size)
                    if q_sc == "all" and k_sc == "all":
                        allow = allow & rule_ok
                    else:
                        qm = decode_query_scope_matches(runner.static_step_tag, q_sc)
                        km = torch.ones_like(allow) if k_sc == "all" else kv_tags_mask_2d(tags_bkt, k_sc)  # type: ignore[arg-type]
                        in_sc = qm & km
                        allow = allow & ((~in_sc) | rule_ok)

                for q_sc, k_sc in cl.route_cuts:
                    qm = decode_query_scope_matches(runner.static_step_tag, q_sc)
                    km = torch.ones_like(allow) if k_sc == "all" else kv_tags_mask_2d(tags_bkt, k_sc)  # type: ignore[arg-type]
                    allow = allow & (~(qm & km))

                if all_h_ordered:
                    kv_g = runner.num_heads // runner.num_kv_heads
                    k_gqa = k_bkt.permute(0, 2, 3, 1).to(torch.float32)
                    v_gqa = v_bkt.permute(0, 2, 1, 3)
                    q_gqa = q_grp.contiguous().view(bsz, runner.num_kv_heads, kv_g, runner.head_dim).to(torch.float32)
                    scores = (torch.matmul(q_gqa, k_gqa) * float(s_attn.scaling)).view(bsz, runner.num_heads, 1, b_cap)
                else:
                    kv_i = runner._dev_i64(cl.kv_head_indices, dev)
                    k_sub = k_bkt.index_select(2, kv_i).permute(0, 2, 3, 1).to(torch.float32)
                    v_sub = v_bkt.index_select(2, kv_i).permute(0, 2, 1, 3)
                    scores = torch.matmul(q_grp.to(torch.float32), k_sub) * float(s_attn.scaling)
                allow_4d = allow[:, None, None, :]
                neg_inf = torch.full((), float("-inf"), dtype=torch.float32, device=dev)
                scores = torch.where(allow_4d, scores, neg_inf)
                has_k = allow_4d.any(dim=-1, keepdim=True)
                probs = torch.where(has_k, torch.softmax(torch.where(has_k, scores, 0.0), dim=-1), 0.0)
                if all_h_ordered:
                    out_g = torch.matmul(probs.to(v_gqa.dtype).view(bsz, runner.num_kv_heads, kv_g, b_cap), v_gqa).view(
                        bsz, runner.num_heads, 1, runner.head_dim
                    )
                else:
                    out_g = torch.matmul(probs.to(v_sub.dtype), v_sub)
                ctx_act = ctx_act.index_copy(1, loc_i, out_g.to(ctx_act.dtype))
        ctx_4d = ctx_act.transpose(1, 2)

    if gate_4d is not None:
        ctx_4d = ctx_4d * (torch.sigmoid(gate_4d) if meta.attn_output_gate == "sigmoid" else F.silu(gate_4d))
    flat_ctx = ctx_4d.contiguous().view(bsz, 1, num_act_h * runner.head_dim)
    return _proj_apply(o_p, flat_ctx, in_sel=o_in_sel, x_is_compact=(o_in_sel is not None))


def run_decode_ffn_layer(
    runner: Any,
    *,
    meta: CompiledDecodeLayer,
    dec_layer: nn.Module,
    h_ln2: torch.Tensor,
    dev: torch.device,
) -> torch.Tensor:
    p_pfx = f"{runner._component}.layer.{meta.layer_idx}"
    mlp_mod = dec_layer.mlp
    if meta.low_rank_branch is not None:
        c_sel = None if meta.ffn_ret_txt is None else runner._dev_i64(meta.ffn_ret_txt, dev)
        r_sel = None if meta.ffn_rank_txt is None else runner._dev_i64(meta.ffn_rank_txt, dev)
        return meta.low_rank_branch.forward_subset(h_ln2, ch_sel=c_sel, rank_sel=r_sel, prefer_ref=False)
    if meta.ffn_ret_txt is not None:
        g_p = runner._rt.get_projection_or_module(f"{p_pfx}.ffn.gate_proj", getattr(mlp_mod, "gate_proj", None))
        u_p = runner._rt.get_projection_or_module(f"{p_pfx}.ffn.up_proj", getattr(mlp_mod, "up_proj", None))
        d_p = runner._rt.get_projection_or_module(f"{p_pfx}.ffn.down_proj", getattr(mlp_mod, "down_proj", None))
        ch_dev = runner._dev_i64(meta.ffn_ret_txt, dev)
        if len(meta.ffn_ret_txt) == 0:
            b_d = getattr(getattr(d_p, "module", d_p), "bias", None)
            return b_d.view(1, 1, -1).expand_as(h_ln2).clone() if isinstance(b_d, torch.Tensor) else torch.zeros_like(h_ln2)
        act_fn = getattr(mlp_mod, "act_fn", F.silu)
        us = _proj_apply(u_p, h_ln2, out_sel=ch_dev)
        mid = (act_fn(_proj_apply(g_p, h_ln2, out_sel=ch_dev)) * us) if g_p is not None else act_fn(us)
        return _proj_apply(d_p, mid, in_sel=ch_dev, x_is_compact=True)
    return mlp_mod(h_ln2)


__all__ = [
    "_proj_apply",
    "run_decode_ffn_layer",
    "run_decode_gdn_layer",
    "run_decode_kv_attn_layer",
]
