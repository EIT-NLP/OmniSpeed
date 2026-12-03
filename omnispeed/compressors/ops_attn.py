# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Attention subset / route / keep-KV physical realizations (`ops_attn`).

Layer L3 (`omnispeed.compressors`): depends ONLY on `omnispeed.core`, `torch`, and stdlib.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from typing import Any, Callable

import torch
from torch.nn import functional as F

from omnispeed.core.regions import register_contiguous_span
from omnispeed.core.types import ConfigValidationError, IndexSelection

Sequence_Attn_HeadGroups = (
    list[tuple[tuple[int, ...], torch.Tensor | None]]
    | tuple[tuple[tuple[int, ...], torch.Tensor | None], ...]
)


def _tuple_to_dev_i64(values: tuple[int, ...] | list[int], dev: torch.device) -> torch.Tensor:
    """Materialize sorted/general int64 indices on `dev` via coalesced `torch.arange` spans (zero H2D sync, safe for autograd)."""
    with torch.inference_mode(False):
        if not values:
            return torch.empty(0, dtype=torch.int64, device=dev)
        spans: list[torch.Tensor] = []
        start = prev = int(values[0])
        for raw in values[1:]:
            v = int(raw)
            if v == prev + 1:
                prev = v
            else:
                spans.append(
                    torch.full((1,), start, dtype=torch.int64, device=dev)
                    if start == prev
                    else torch.arange(start, prev + 1, dtype=torch.int64, device=dev)
                )
                start = prev = v
        spans.append(
            torch.full((1,), start, dtype=torch.int64, device=dev)
            if start == prev
            else torch.arange(start, prev + 1, dtype=torch.int64, device=dev)
        )
        if len(spans) == 1:
            out = spans[0]
            register_contiguous_span(out, start, prev + 1)
            return out
        return torch.cat(spans, dim=0)


def _subset_linear_accel(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    in_sel: torch.Tensor | None = None,
    out_sel: torch.Tensor | None = None,
) -> tuple[torch.Tensor, int, int, int | None]:
    """Compact sub-matrix GEMM slicing `weight / bias / x` prior to `F.linear`."""
    w_sub = weight
    b_sub = bias
    x_sub = x
    if out_sel is not None:
        out_idx = out_sel.to(device=weight.device, dtype=torch.int64)
        w_sub = w_sub.index_select(0, out_idx)
        if b_sub is not None:
            b_sub = b_sub.index_select(0, out_idx)
    if in_sel is not None:
        in_idx = in_sel.to(device=weight.device, dtype=torch.int64)
        w_sub = w_sub.index_select(1, in_idx)
        x_sub = x_sub.index_select(-1, in_idx.to(device=x.device))
    out = F.linear(x_sub, w_sub, b_sub)
    n_tok = int(x.numel() // x.shape[-1])
    return out, n_tok, n_tok, n_tok


def _call_proj(
    proj: Any,
    x: torch.Tensor,
    in_sel: torch.Tensor | None = None,
    out_sel: torch.Tensor | None = None,
    *,
    x_is_compact: bool = False,
    prefer_ref: bool = False,
) -> torch.Tensor:
    if hasattr(proj, "project"):
        return proj.project(x, in_sel=in_sel, out_sel=out_sel, x_is_compact=x_is_compact, prefer_ref=prefer_ref)
    if in_sel is None and out_sel is None:
        return proj(x)
    if x_is_compact and in_sel is not None:
        w_sub = proj.weight.index_select(1, in_sel.to(device=proj.weight.device, dtype=torch.int64))
        b_sub = getattr(proj, "bias", None)
        if out_sel is not None:
            o_idx = out_sel.to(device=w_sub.device, dtype=torch.int64)
            w_sub = w_sub.index_select(0, o_idx)
            if isinstance(b_sub, torch.Tensor):
                b_sub = b_sub.index_select(0, o_idx)
        return F.linear(x, w_sub, b_sub)
    out, *_ = _subset_linear_accel(x, proj.weight, getattr(proj, "bias", None), in_sel, out_sel)
    return out


def _apply_attn_gate(ctx_bshd: torch.Tensor, gate_bshd: torch.Tensor | None, gate_kind: str) -> torch.Tensor:
    if gate_bshd is None or gate_kind == "none":
        return ctx_bshd
    if gate_kind == "sigmoid":
        return ctx_bshd * torch.sigmoid(gate_bshd)
    if gate_kind == "silu":
        return ctx_bshd * F.silu(gate_bshd)
    raise ConfigValidationError(f"Unsupported attn_output_gate={gate_kind!r}.")


def _safe_masked_attn_matmul(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    scaling: float,
    additive_mask: torch.Tensor | None,
    cut_mask_2d: torch.Tensor | None,
    dropout_p: float = 0.0,
    training: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-sync attention matmul safe on fully-masked rows across fp16/bf16/fp32 (`~has_key` -> exact 0, zero causal leak)."""
    scores = torch.matmul(q.to(torch.float32), k.to(torch.float32).transpose(-1, -2)) * scaling
    neg_inf = torch.full((), float("-inf"), dtype=torch.float32, device=scores.device)
    if additive_mask is not None:
        m_cutoff = torch.finfo(additive_mask.dtype).min * 0.5
        scores = torch.where(additive_mask <= m_cutoff, neg_inf, scores + additive_mask.to(torch.float32))
    if cut_mask_2d is not None:
        c_view = cut_mask_2d[:, None, :, :] if cut_mask_2d.ndim == 3 else cut_mask_2d[None, None, :, :]
        scores = torch.where(c_view, neg_inf, scores)
    has_key = torch.isfinite(scores).any(dim=-1, keepdim=True)
    safe_scores = torch.where(has_key, scores, torch.zeros_like(scores))
    probs = torch.softmax(safe_scores, dim=-1)
    probs = torch.where(has_key, probs, torch.zeros_like(probs))
    probs_cast = probs.to(v.dtype)
    if training and dropout_p > 0.0:
        probs_cast = F.dropout(probs_cast, p=dropout_p, training=True)
    return torch.matmul(probs_cast, v), probs_cast


def _slice_attn_mask_cols(
    base_mask: torch.Tensor | None,
    past_phys: int,
    q_len: int,
    kv_rows: torch.Tensor | None,
    kv_total: int,
    dev: torch.device,
) -> torch.Tensor | None:
    if base_mask is None:
        return None
    if kv_rows is not None and past_phys >= 0 and base_mask.shape[-1] == past_phys + q_len and int(kv_rows.shape[0]) == kv_total - past_phys:
        col_idx = torch.cat(
            [torch.arange(past_phys, device=dev, dtype=torch.int64), past_phys + kv_rows.to(device=dev, dtype=torch.int64)],
            dim=0,
        )
        return base_mask.index_select(-1, col_idx)
    return base_mask[..., :kv_total] if base_mask.shape[-1] > kv_total else base_mask


def _update_cache_generic(past_key_values: Any, k: torch.Tensor, v: torch.Tensor, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
    if hasattr(past_key_values, "update"):
        k_out, v_out = past_key_values.update(k, v, layer_idx)
        if getattr(past_key_values, "mode", None) == "static" and hasattr(past_key_values, "layer_length"):
            used = int(past_key_values.layer_length(layer_idx))
            return k_out[:, :, :used, :], v_out[:, :, :used, :]
        return k_out, v_out
    prev = past_key_values[layer_idx]
    if prev is not None:
        k = torch.cat([prev[0], k], dim=2)
        v = torch.cat([prev[1], v], dim=2)
    past_key_values[layer_idx] = (k, v)
    return k, v


def _attn_subset_ref(
    hidden: torch.Tensor,
    *,
    q_proj: Any,
    k_proj: Any,
    v_proj: Any,
    o_proj: Any,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    scaling: float,
    apply_rope_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None], tuple[torch.Tensor, torch.Tensor]],
    past_key_values: Any,
    layer_idx: int,
    use_cache: bool,
    base_causal_mask: torch.Tensor | None,
    active_q_rows: torch.Tensor | None,
    kv_mode: str,
    head_groups: Sequence_Attn_HeadGroups,
    needed_kv_heads: tuple[int, ...] | None = None,
    sparse_kv_sel: IndexSelection | None = None,
    dropout_p: float = 0.0,
    training: bool = False,
    attn_output_gate: str = "none",
    q_norm_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    k_norm_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    capture_o_in_cb: Callable[[torch.Tensor], None] | None = None,
    capture_qk_cb: Callable[[torch.Tensor, torch.Tensor], None] | None = None,
) -> tuple[tuple[torch.Tensor, torch.Tensor | None], int, int, int | None]:
    """Dense multi-head reference evaluating full Q/K/V/O and masking disabled heads/routes/rows."""
    bsz, q_len, _ = hidden.shape
    dev = hidden.device
    kv_rows = active_q_rows if (kv_mode == "drop" and active_q_rows is not None) else None
    h_kv = hidden if kv_rows is None else hidden.index_select(1, kv_rows)
    eff_kv_heads = tuple(range(num_kv_heads)) if needed_kv_heads is None else needed_kv_heads
    kv_in_len = int(h_kv.shape[1]) if len(eff_kv_heads) > 0 else 0

    if attn_output_gate != "none":
        q_raw, gate_full = _call_proj(q_proj, hidden).view(bsz, q_len, num_heads, 2 * head_dim).chunk(2, dim=-1)
    else:
        q_raw = _call_proj(q_proj, hidden).view(bsz, q_len, num_heads, head_dim)
        gate_full = None
    if q_norm_fn is not None:
        q_raw = q_norm_fn(q_raw)
    q_full = q_raw.transpose(1, 2)

    if kv_in_len > 0:
        k_raw = _call_proj(k_proj, h_kv).view(bsz, kv_in_len, num_kv_heads, head_dim)
        if k_norm_fn is not None:
            k_raw = k_norm_fn(k_raw)
        k_new = k_raw.transpose(1, 2)
        v_new = _call_proj(v_proj, h_kv).view(bsz, kv_in_len, num_kv_heads, head_dim).transpose(1, 2)
        if len(eff_kv_heads) < num_kv_heads:
            kv_h_dev = _tuple_to_dev_i64(eff_kv_heads, dev)
            k_mask = torch.zeros((1, num_kv_heads, 1, 1), dtype=k_new.dtype, device=dev)
            k_mask.index_fill_(1, kv_h_dev, 1.0)
            k_new = k_new * k_mask
            v_new = v_new * k_mask
        q_full, k_new = apply_rope_fn(q_full, k_new, None, kv_rows)
        if use_cache and past_key_values is not None:
            k_all, v_all = _update_cache_generic(past_key_values, k_new, v_new, layer_idx)
        else:
            k_all, v_all = k_new, v_new
    else:
        q_full, _ = apply_rope_fn(q_full, q_full[:, :num_kv_heads, :0, :], None, kv_rows)
        if use_cache and past_key_values is not None and kv_mode == "keep":
            empty_kv = hidden.new_empty((bsz, num_kv_heads, 0, head_dim))
            k_all, v_all = _update_cache_generic(past_key_values, empty_kv, empty_kv, layer_idx)
        elif use_cache and past_key_values is not None and getattr(past_key_values, "layer_length", lambda _: 0)(layer_idx) > 0:
            empty_kv = hidden.new_empty((bsz, num_kv_heads, 0, head_dim))
            k_all, v_all = _update_cache_generic(past_key_values, empty_kv, empty_kv, layer_idx)
        else:
            k_all = v_all = hidden.new_empty((bsz, num_kv_heads, 0, head_dim))
    if capture_qk_cb is not None:
        capture_qk_cb(q_full, k_all)

    kv_groups = num_heads // num_kv_heads
    k_rep = k_all.repeat_interleave(kv_groups, dim=1) if kv_groups > 1 else k_all
    v_rep = v_all.repeat_interleave(kv_groups, dim=1) if kv_groups > 1 else v_all

    kv_total = int(k_rep.shape[2])
    eff_mask = _slice_attn_mask_cols(base_causal_mask, kv_total - kv_in_len, q_len, kv_rows, kv_total, dev)
    ctx_full = torch.zeros((bsz, num_heads, q_len, head_dim), dtype=hidden.dtype, device=dev)
    probs_full = torch.zeros((bsz, num_heads, q_len, kv_total), dtype=hidden.dtype, device=dev)
    act_head_cnt = 0

    if kv_total > 0:
        sparse_cut_3d: torch.Tensor | None = None
        if sparse_kv_sel is not None:
            sel_2d = sparse_kv_sel.indices.to(device=dev, dtype=torch.int64)
            if sel_2d.ndim == 1:
                sel_2d = sel_2d[None, :].expand(bsz, -1)
            cap_s = int(sel_2d.shape[1])
            cnt_s = (
                sparse_kv_sel.counts.to(device=dev, dtype=torch.int64).clamp(0, cap_s)
                if sparse_kv_sel.counts is not None
                else torch.full((bsz,), cap_s, dtype=torch.int64, device=dev)
            )
            valid_e = torch.arange(cap_s, device=dev, dtype=torch.int64)[None, :] < cnt_s[:, None]
            keep_kv_2d = torch.zeros((bsz, kv_total + 1), dtype=torch.bool, device=dev)
            safe_idx_r = torch.where(
                valid_e & (sel_2d >= 0) & (sel_2d < kv_total), sel_2d, torch.full_like(sel_2d, kv_total)
            )
            keep_kv_2d.scatter_(1, safe_idx_r, valid_e)
            sparse_cut_3d = (~keep_kv_2d[:, :kv_total]).unsqueeze(1).expand(bsz, q_len, kv_total)

        for grp_heads, cut_mask_2d in head_groups:
            if not grp_heads:
                continue
            act_head_cnt += len(grp_heads)
            h_dev = _tuple_to_dev_i64(grp_heads, dev)
            eff_cut = cut_mask_2d
            if sparse_cut_3d is not None:
                eff_cut = sparse_cut_3d if eff_cut is None else (eff_cut | sparse_cut_3d)
            c_grp, p_grp = _safe_masked_attn_matmul(
                q_full.index_select(1, h_dev),
                k_rep.index_select(1, h_dev),
                v_rep.index_select(1, h_dev),
                scaling=scaling,
                additive_mask=eff_mask,
                cut_mask_2d=eff_cut,
                dropout_p=dropout_p,
                training=training,
            )
            ctx_full = ctx_full.index_copy(1, h_dev, c_grp.to(ctx_full.dtype))
            probs_full = probs_full.index_copy(1, h_dev, p_grp.to(probs_full.dtype))

    ctx_bshd = _apply_attn_gate(ctx_full.transpose(1, 2), gate_full, attn_output_gate)
    o_in_3d = ctx_bshd.contiguous().view(bsz, q_len, num_heads * head_dim)
    if capture_o_in_cb is not None:
        capture_o_in_cb(o_in_3d)
    out_full = _call_proj(o_proj, o_in_3d)
    if active_q_rows is not None:
        r_idx = active_q_rows.to(device=dev, dtype=torch.int64)
        masked_out = torch.zeros_like(out_full)
        if int(r_idx.shape[0]) > 0:
            masked_out = masked_out.index_copy(1, r_idx, out_full.index_select(1, r_idx))
        out_full = masked_out
        q_eff = int(r_idx.shape[0])
    else:
        q_eff = q_len
    act_equiv = (q_eff * bsz * act_head_cnt + max(1, num_heads) - 1) // max(1, num_heads) if act_head_cnt > 0 else 0
    return (out_full, probs_full), q_len * bsz, q_len * bsz, act_equiv


def _attn_subset_accel(
    hidden: torch.Tensor,
    *,
    q_proj: Any,
    k_proj: Any,
    v_proj: Any,
    o_proj: Any,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    scaling: float,
    apply_rope_fn: Callable[[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None], tuple[torch.Tensor, torch.Tensor]],
    past_key_values: Any,
    layer_idx: int,
    use_cache: bool,
    base_causal_mask: torch.Tensor | None,
    active_q_rows: torch.Tensor | None,
    kv_mode: str,
    head_groups: Sequence_Attn_HeadGroups,
    needed_kv_heads: tuple[int, ...] | None = None,
    sparse_kv_sel: IndexSelection | None = None,
    dropout_p: float = 0.0,
    training: bool = False,
    attn_output_gate: str = "none",
    q_norm_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    k_norm_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    capture_o_in_cb: Callable[[torch.Tensor], None] | None = None,
    capture_qk_cb: Callable[[torch.Tensor, torch.Tensor], None] | None = None,
) -> tuple[tuple[torch.Tensor, torch.Tensor | None], int, int, int | None]:
    """Zero-sync physical subset attention skipping disabled Q/O heads, K/V heads, and frozen Q rows."""
    bsz, q_len, _ = hidden.shape
    dev = hidden.device
    r_idx = active_q_rows.to(device=dev, dtype=torch.int64) if active_q_rows is not None else None
    q_act_len = q_len if r_idx is None else int(r_idx.shape[0])

    kv_rows = r_idx if (kv_mode == "drop" and r_idx is not None) else None
    h_kv = hidden if kv_rows is None else hidden.index_select(1, kv_rows)
    kv_in_len = int(h_kv.shape[1])

    eff_kv_heads = tuple(range(num_kv_heads)) if needed_kv_heads is None else needed_kv_heads
    if kv_in_len > 0 and len(eff_kv_heads) > 0:
        if len(eff_kv_heads) == num_kv_heads:
            k_raw = _call_proj(k_proj, h_kv).view(bsz, kv_in_len, num_kv_heads, head_dim)
            if k_norm_fn is not None:
                k_raw = k_norm_fn(k_raw)
            k_new = k_raw.transpose(1, 2)
            v_new = _call_proj(v_proj, h_kv).view(bsz, kv_in_len, num_kv_heads, head_dim).transpose(1, 2)
        else:
            kv_h_dev = _tuple_to_dev_i64(eff_kv_heads, dev)
            kv_dim_sel = (kv_h_dev[:, None] * head_dim + torch.arange(head_dim, device=dev, dtype=torch.int64)[None, :]).reshape(-1)
            k_sub = _call_proj(k_proj, h_kv, out_sel=kv_dim_sel).view(bsz, kv_in_len, len(eff_kv_heads), head_dim)
            if k_norm_fn is not None:
                k_sub = k_norm_fn(k_sub)
            k_sub_t = k_sub.transpose(1, 2)
            v_sub = _call_proj(v_proj, h_kv, out_sel=kv_dim_sel).view(bsz, kv_in_len, len(eff_kv_heads), head_dim).transpose(1, 2)
            k_new = torch.zeros((bsz, num_kv_heads, kv_in_len, head_dim), dtype=k_sub_t.dtype, device=dev).index_copy(1, kv_h_dev, k_sub_t)
            v_new = torch.zeros((bsz, num_kv_heads, kv_in_len, head_dim), dtype=v_sub.dtype, device=dev).index_copy(1, kv_h_dev, v_sub)
    else:
        k_new = hidden.new_empty((bsz, num_kv_heads, 0, head_dim))
        v_new = hidden.new_empty((bsz, num_kv_heads, 0, head_dim))

    all_q_heads: list[int] = [h for grp, _ in head_groups for h in grp]
    h_act_cnt = len(all_q_heads)

    if q_act_len == 0 or h_act_cnt == 0:
        if kv_in_len > 0 and len(eff_kv_heads) > 0:
            dummy_q = hidden.new_empty((bsz, 1, 0, head_dim))
            _, k_new = apply_rope_fn(dummy_q, k_new, r_idx if q_act_len == 0 else None, kv_rows)
        if use_cache and past_key_values is not None and (kv_in_len > 0 or kv_mode == "keep"):
            _update_cache_generic(past_key_values, k_new, v_new, layer_idx)
        out_zero = torch.zeros_like(hidden)
        o_base = getattr(o_proj, "module", o_proj)
        o_bias = getattr(o_base, "bias", None)
        if isinstance(o_bias, torch.Tensor) and q_act_len > 0:
            b_val = o_bias.to(device=dev, dtype=hidden.dtype).view(1, 1, -1).expand(bsz, q_act_len, -1)
            out_zero = b_val if r_idx is None else out_zero.index_copy(1, r_idx, b_val)
        if capture_o_in_cb is not None:
            capture_o_in_cb(hidden.new_zeros((bsz, q_len, num_heads * head_dim)))
        return (out_zero, None), q_len * bsz, q_len * bsz, 0

    h_q = hidden if r_idx is None else hidden.index_select(1, r_idx)
    q_heads_dev = _tuple_to_dev_i64(all_q_heads, dev)
    is_gated_q = attn_output_gate != "none"
    q_unit = (2 * head_dim) if is_gated_q else head_dim
    if h_act_cnt == num_heads and all_q_heads == list(range(num_heads)):
        o_col_sel: torch.Tensor | None = None
        q_proj_out = _call_proj(q_proj, h_q)
    else:
        o_col_sel = (q_heads_dev[:, None] * head_dim + torch.arange(head_dim, device=dev, dtype=torch.int64)[None, :]).reshape(-1)
        q_proj_sel = (
            (q_heads_dev[:, None] * q_unit + torch.arange(q_unit, device=dev, dtype=torch.int64)[None, :]).reshape(-1)
            if is_gated_q
            else o_col_sel
        )
        q_proj_out = _call_proj(q_proj, h_q, out_sel=q_proj_sel)

    if is_gated_q:
        q_raw_act, gate_act = q_proj_out.view(bsz, q_act_len, h_act_cnt, 2 * head_dim).chunk(2, dim=-1)
    else:
        q_raw_act = q_proj_out.view(bsz, q_act_len, h_act_cnt, head_dim)
        gate_act = None
    if q_norm_fn is not None:
        q_raw_act = q_norm_fn(q_raw_act)
    q_act = q_raw_act.transpose(1, 2)

    q_act, k_new = apply_rope_fn(q_act, k_new, r_idx, kv_rows)
    if use_cache and past_key_values is not None:
        k_all, v_all = _update_cache_generic(past_key_values, k_new, v_new, layer_idx)
    else:
        k_all, v_all = k_new, v_new
    if capture_qk_cb is not None:
        if r_idx is not None or h_act_cnt < num_heads:
            q_c_h = (
                q_act.new_zeros((bsz, num_heads, q_act_len, head_dim)).index_copy(
                    1, _tuple_to_dev_i64(all_q_heads, dev), q_act
                )
                if h_act_cnt < num_heads
                else q_act
            )
            q_full_cb = (
                q_act.new_zeros((bsz, num_heads, q_len, head_dim)).index_copy(2, r_idx, q_c_h)
                if r_idx is not None
                else q_c_h
            )
            capture_qk_cb(q_full_cb, k_all)
        else:
            capture_qk_cb(q_act, k_all)

    def _emit_o_in(c_sub: torch.Tensor | None) -> None:
        if capture_o_in_cb is None:
            return
        if c_sub is None:
            capture_o_in_cb(hidden.new_zeros((bsz, q_len, num_heads * head_dim)))
            return
        c_h = hidden.new_zeros((bsz, q_act_len, num_heads * head_dim)).index_copy(2, o_col_sel, c_sub) if o_col_sel is not None else c_sub
        c_full = hidden.new_zeros((bsz, q_len, num_heads * head_dim)).index_copy(1, r_idx, c_h) if r_idx is not None else c_h
        capture_o_in_cb(c_full)

    kv_total = int(k_all.shape[2])
    if kv_total == 0:
        _emit_o_in(None)
        out_empty = _call_proj(
            o_proj,
            torch.zeros((bsz, q_act_len, h_act_cnt * head_dim), dtype=hidden.dtype, device=dev),
            in_sel=o_col_sel,
            x_is_compact=True,
        )
        full_out = out_empty if r_idx is None else torch.zeros_like(hidden).index_copy(1, r_idx, out_empty.to(hidden.dtype))
        return (full_out, None), q_len * bsz, q_len * bsz, 0

    if sparse_kv_sel is not None:
        sel_2d = sparse_kv_sel.indices.to(device=dev, dtype=torch.int64)
        if sel_2d.ndim == 1:
            sel_2d = sel_2d[None, :].expand(bsz, -1)
        cap_s = int(sel_2d.shape[1])
        cnt_i32 = (
            sparse_kv_sel.counts.to(device=dev, dtype=torch.int32).clamp(0, min(cap_s, kv_total))
            if sparse_kv_sel.counts is not None
            else torch.full((bsz,), min(cap_s, kv_total), dtype=torch.int32, device=dev)
        )
        if cap_s == 0:
            _emit_o_in(None)
            out_e = _call_proj(
                o_proj,
                torch.zeros((bsz, q_act_len, h_act_cnt * head_dim), dtype=hidden.dtype, device=dev),
                in_sel=o_col_sel,
                x_is_compact=True,
            )
            full_e = out_e if r_idx is None else torch.zeros_like(hidden).index_copy(1, r_idx, out_e.to(hidden.dtype))
            return (full_e, None), q_len * bsz, q_len * bsz, 0
        safe_sel = sel_2d.clamp(0, max(0, kv_total - 1))
        valid_r = (
            (torch.arange(cap_s, device=dev, dtype=torch.int64)[None, :] < cnt_i32.to(torch.int64)[:, None])
            & (sel_2d >= 0)
            & (sel_2d < kv_total)
        )

        can_fa2_sparse = (
            q_act.is_cuda
            and q_act.dtype in (torch.float16, torch.bfloat16)
            and not training
            and not torch.is_grad_enabled()
            and base_causal_mask is None
            and sparse_kv_sel.counts is not None
            and q_act_len == 1
            and r_idx is None
            and len(head_groups) == 1
            and head_groups[0][1] is None
            and h_act_cnt == num_heads
            and all_q_heads == list(range(num_heads))
            and hasattr(torch.ops.aten, "_flash_attention_forward")
        )
        if can_fa2_sparse:
            order_fa2 = torch.argsort((~valid_r).to(torch.uint8), dim=-1, stable=True)
            pack_sel = torch.gather(sel_2d, 1, order_fa2).clamp(0, max(0, kv_total - 1))
            eff_cnt_i32 = valid_r.to(torch.int32).sum(dim=-1)
            idx_fa2 = pack_sel[:, None, :, None].expand(bsz, num_kv_heads, cap_s, head_dim)
            k_fa2 = torch.gather(k_all, 2, idx_fa2)
            v_fa2 = torch.gather(v_all, 2, idx_fa2)
            cu_q = torch.arange(bsz + 1, device=dev, dtype=torch.int32)
            cu_k = torch.arange(bsz + 1, device=dev, dtype=torch.int32) * cap_s
            q_3d = q_act.transpose(1, 2).reshape(bsz, num_heads, head_dim).contiguous()
            k_3d = k_fa2.transpose(1, 2).reshape(bsz * cap_s, num_kv_heads, head_dim).contiguous()
            v_3d = v_fa2.transpose(1, 2).reshape(bsz * cap_s, num_kv_heads, head_dim).contiguous()
            out_3d = torch.ops.aten._flash_attention_forward(
                q_3d, k_3d, v_3d, cu_q, cu_k, 1, cap_s, 0.0, False, False,
                scale=float(scaling), window_size_left=-1, window_size_right=-1, seqused_k=eff_cnt_i32,
            )[0]
            out_3d = torch.where((eff_cnt_i32 > 0)[:, None, None], out_3d, torch.zeros_like(out_3d))
            ctx_bshd_act = _apply_attn_gate(out_3d.view(bsz, 1, num_heads, head_dim), gate_act, attn_output_gate)
        else:
            idx_4d = safe_sel[:, None, :, None].expand(bsz, num_kv_heads, cap_s, head_dim)
            k_gath = torch.gather(k_all, 2, idx_4d)
            v_gath = torch.gather(v_all, 2, idx_4d)
            past_phys = kv_total - (kv_in_len if len(eff_kv_heads) > 0 else 0)
            mask_s = _slice_attn_mask_cols(base_causal_mask, past_phys, q_len, kv_rows, kv_total, dev)
            if mask_s is not None and r_idx is not None and mask_s.shape[-2] == q_len:
                mask_s = mask_s.index_select(-2, r_idx)
            gath_add_mask: torch.Tensor | None = None
            if mask_s is not None:
                m4 = mask_s if mask_s.ndim == 4 else mask_s.view(1, 1, q_act_len, kv_total)
                m4_exp = m4.expand(bsz, int(m4.shape[1]), q_act_len, kv_total)
                gath_add_mask = torch.gather(m4_exp, 3, safe_sel[:, None, None, :].expand(bsz, int(m4.shape[1]), q_act_len, cap_s))
            q_positions = (
                (past_phys + r_idx)[None, :].expand(bsz, -1)
                if r_idx is not None
                else (past_phys + torch.arange(q_act_len, device=dev, dtype=torch.int64))[None, :].expand(bsz, -1)
            )
            causal_ok = safe_sel[:, None, :] <= q_positions[:, :, None]
            gather_cut = ~(valid_r[:, None, :] & causal_ok)
            kv_group_size = num_heads // num_kv_heads
            ctx_chunks_s: list[torch.Tensor] = []
            cursor_s = 0
            for grp_heads, cut_mask_2d in head_groups:
                g_len = len(grp_heads)
                if g_len == 0:
                    continue
                q_grp = q_act[:, cursor_s : cursor_s + g_len, :, :]
                cursor_s += g_len
                kv_idx_dev = _tuple_to_dev_i64([h // kv_group_size for h in grp_heads], dev)
                k_grp = k_gath.index_select(1, kv_idx_dev)
                v_grp = v_gath.index_select(1, kv_idx_dev)
                eff_c = gather_cut
                if cut_mask_2d is not None:
                    c_src = (
                        cut_mask_2d.index_select(-2, r_idx)
                        if (r_idx is not None and cut_mask_2d.shape[-2] == q_len)
                        else cut_mask_2d
                    )
                    c_3d = c_src if c_src.ndim == 3 else c_src.unsqueeze(0).expand(bsz, -1, -1)
                    eff_c = eff_c | torch.gather(c_3d, 2, safe_sel[:, None, :].expand(bsz, q_act_len, cap_s))
                c_grp, _ = _safe_masked_attn_matmul(
                    q_grp, k_grp, v_grp, scaling=scaling, additive_mask=gath_add_mask, cut_mask_2d=eff_c, dropout_p=dropout_p, training=training
                )
                ctx_chunks_s.append(c_grp.to(hidden.dtype))
            ctx_bshd_act = _apply_attn_gate(torch.cat(ctx_chunks_s, dim=1).transpose(1, 2), gate_act, attn_output_gate)

        ctx_cat = ctx_bshd_act.contiguous().view(bsz, q_act_len, h_act_cnt * head_dim)
        _emit_o_in(ctx_cat)
        out_act = _call_proj(o_proj, ctx_cat, in_sel=o_col_sel, x_is_compact=True)
        full_out = out_act if r_idx is None else torch.zeros_like(hidden).index_copy(1, r_idx, out_act.to(hidden.dtype))
        act_equiv = max(1, (q_act_len * bsz * min(cap_s, kv_total) + max(1, kv_total) - 1) // max(1, kv_total))
        return (full_out, None), q_len * bsz, q_len * bsz, act_equiv

    mask_sub = _slice_attn_mask_cols(
        base_causal_mask, kv_total - (kv_in_len if len(eff_kv_heads) > 0 else 0), q_len, kv_rows, kv_total, dev
    )
    if mask_sub is not None and r_idx is not None and mask_sub.shape[-2] == q_len:
        mask_sub = mask_sub.index_select(-2, r_idx)

    kv_group_size = num_heads // num_kv_heads
    ctx_chunks: list[torch.Tensor] = []
    cursor = 0
    for grp_heads, cut_mask_2d in head_groups:
        g_len = len(grp_heads)
        if g_len == 0:
            continue
        q_grp = q_act[:, cursor : cursor + g_len, :, :]
        cursor += g_len
        kv_idx_dev = _tuple_to_dev_i64([h // kv_group_size for h in grp_heads], dev)
        k_grp = k_all.index_select(1, kv_idx_dev)
        v_grp = v_all.index_select(1, kv_idx_dev)
        cut_sub = (
            cut_mask_2d.index_select(-2, r_idx)
            if (cut_mask_2d is not None and r_idx is not None and cut_mask_2d.shape[-2] == q_len)
            else cut_mask_2d
        )
        c_grp, _ = _safe_masked_attn_matmul(
            q_grp, k_grp, v_grp, scaling=scaling, additive_mask=mask_sub, cut_mask_2d=cut_sub, dropout_p=dropout_p, training=training
        )
        ctx_chunks.append(c_grp.to(hidden.dtype))

    ctx_bshd_act = _apply_attn_gate(torch.cat(ctx_chunks, dim=1).transpose(1, 2), gate_act, attn_output_gate)
    ctx_cat = ctx_bshd_act.contiguous().view(bsz, q_act_len, h_act_cnt * head_dim)
    _emit_o_in(ctx_cat)
    out_act = _call_proj(o_proj, ctx_cat, in_sel=o_col_sel, x_is_compact=True)
    full_out = out_act if r_idx is None else torch.zeros_like(hidden).index_copy(1, r_idx, out_act.to(hidden.dtype))
    act_equiv = (q_act_len * bsz * h_act_cnt + num_heads - 1) // num_heads
    return (full_out, None), q_len * bsz, q_len * bsz, act_equiv


__all__ = [
    "Sequence_Attn_HeadGroups",
    "_apply_attn_gate",
    "_attn_subset_accel",
    "_attn_subset_ref",
    "_call_proj",
    "_safe_masked_attn_matmul",
    "_slice_attn_mask_cols",
    "_subset_linear_accel",
    "_tuple_to_dev_i64",
    "_update_cache_generic",
]
