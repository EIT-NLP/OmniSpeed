# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Single-Softmax `Window / Sink-Window` + `MWOP` attention `OpImpl` (`ATTN_PATTERN_OP`).

Layer L3 (`omnispeed.compressors`): depends ONLY on `omnispeed.core`, `omnispeed.compressors.ops`,
`torch`, and stdlib (zero third-party imports).
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import torch
from torch.nn import functional as F

from omnispeed.compressors.ops import (
    OpImpl,
    _apply_attn_gate,
    _call_proj,
    _slice_attn_mask_cols,
    _tuple_to_dev_i64,
    _update_cache_generic,
)
from omnispeed.core.regions import WindowPattern


@dataclass(frozen=True)
class CustomAttnPatternHook:
    """Request-local or prepared scoped attention allow/bias callbacks."""

    allow_fn: Callable[[int, int, int], torch.Tensor] | None = None
    bias_fn: Callable[[int, int, int], torch.Tensor | None] | None = None


@dataclass(frozen=True, eq=False)
class AttnHeadPatternGroup:
    """Compiled head equivalence cluster merging `Skip` route cuts and non-overlapping `WindowPattern`s."""

    heads: tuple[int, ...]
    cut_mask: torch.Tensor | None = None
    window_rules: tuple[tuple[torch.Tensor | None, torch.Tensor | None, WindowPattern], ...] = ()
    can_use_fa2_window: bool = False
    custom_rules: tuple[tuple[torch.Tensor | None, torch.Tensor | None, Callable | None, Callable | None], ...] = ()


def _eval_group_allow_chunk(
    *,
    bsz: int,
    qs: int,
    qe: int,
    kv_total: int,
    dev: torch.device,
    eff_mask_chunk: torch.Tensor | None,
    cut_mask: torch.Tensor | None,
    window_rules: tuple[tuple[torch.Tensor | None, torch.Tensor | None, WindowPattern], ...],
    pos_q_slot: torch.Tensor,
    pos_k_slot: torch.Tensor,
    pos_q_src: torch.Tensor,
    pos_k_src: torch.Tensor,
    coords_2d_q: torch.Tensor | None = None,
    coords_2d_k: torch.Tensor | None = None,
    media_id_q: torch.Tensor | None = None,
    media_id_k: torch.Tensor | None = None,
    kv_log_mass: torch.Tensor | None = None,
    custom_rules: tuple = (),
    grp_heads: tuple[int, ...] = (),
    num_heads: int = 0,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Compute `[B, 1, qe - qs, kv_total]` boolean `allow` mask + optional additive bias for one Q tile."""
    q_t = qe - qs
    allow = torch.ones((bsz, q_t, kv_total), dtype=torch.bool, device=dev)
    add_bias: torch.Tensor | None = None

    if eff_mask_chunk is not None:
        m_cut = torch.finfo(eff_mask_chunk.dtype).min * 0.5
        base_ok = (eff_mask_chunk > m_cut).expand(bsz, 1, q_t, kv_total).squeeze(1)
        allow = allow & base_ok
        # Preserve non-binary finite additive attention biases if present:
        finite_nonzero = (eff_mask_chunk > m_cut) & (eff_mask_chunk != 0)
        if eff_mask_chunk.is_floating_point():
            add_bias = torch.where(finite_nonzero, eff_mask_chunk.to(torch.float32), torch.zeros((), dtype=torch.float32, device=dev))
    else:
        # Default bottom-right causal condition on physical positions when no 4D mask is supplied:
        pq_s = pos_q_slot[:, qs:qe, None]
        pk_s = pos_k_slot[:, None, :]
        allow = allow & (pk_s <= pq_s)

    for q_sc_m, k_sc_m, wpat in window_rules:
        if wpat.coord_mode == "native_2d" and coords_2d_q is not None and coords_2d_k is not None:
            dr = (coords_2d_q[:, qs:qe, 0:1] - coords_2d_k[:, None, :, 0]).abs()
            dc = (coords_2d_q[:, qs:qe, 1:2] - coords_2d_k[:, None, :, 1]).abs()
            in_win = (dr < wpat.window_size) & (dc < wpat.window_size)
            if media_id_q is not None and media_id_k is not None:
                in_win = in_win & (media_id_q[:, qs:qe, None] == media_id_k[:, None, :])
        else:
            pq = (pos_q_src if wpat.coord_mode == "source" else pos_q_slot)[:, qs:qe, None]
            pk = (pos_k_src if wpat.coord_mode == "source" else pos_k_slot)[:, None, :]
            diff = pq - pk
            in_win = (diff >= -wpat.window_right) & (diff < wpat.window_size)

        if wpat.sink_size > 0:
            if wpat.sink_referential == "kv_scope" and k_sc_m is not None:
                kv_rank = k_sc_m.to(torch.int32).cumsum(dim=1) - 1
                is_sink = (k_sc_m & (kv_rank < wpat.sink_size))[:, None, :]
            else:
                pk_1d = pos_k_src if wpat.coord_mode == "source" else pos_k_slot
                is_sink = (pk_1d < wpat.sink_size)[:, None, :]
            rule_ok = in_win | is_sink
        else:
            rule_ok = in_win

        if q_sc_m is None and k_sc_m is None:
            allow = allow & rule_ok
            in_scope_cur: torch.Tensor | None = None
        else:
            in_scope = torch.ones((bsz, q_t, kv_total), dtype=torch.bool, device=dev)
            if q_sc_m is not None:
                in_scope = in_scope & q_sc_m[:, qs:qe, None]
            if k_sc_m is not None:
                in_scope = in_scope & k_sc_m[:, None, :]
            allow = allow & ((~in_scope) | rule_ok)
            in_scope_cur = in_scope

        if wpat.log_mass_bias and kv_log_mass is not None:
            lm_4d = kv_log_mass[:, None, None, :kv_total].to(device=dev, dtype=torch.float32)
            if in_scope_cur is not None:
                lm_term = torch.where(in_scope_cur.unsqueeze(1), lm_4d, torch.zeros((), dtype=torch.float32, device=dev))
            else:
                lm_term = lm_4d
            add_bias = lm_term if add_bias is None else (add_bias + lm_term)

    for q_sc_m, k_sc_m, allow_fn, bias_fn in custom_rules:
        in_scope = torch.ones((bsz, q_t, kv_total), dtype=torch.bool, device=dev)
        if q_sc_m is not None:
            in_scope = in_scope & q_sc_m[:, qs:qe, None]
        if k_sc_m is not None:
            in_scope = in_scope & k_sc_m[:, None, :kv_total]
        if allow_fn is not None:
            rule_ok = allow_fn(qs, qe, kv_total).to(device=dev, dtype=torch.bool)
            if rule_ok.ndim != 3 or rule_ok.shape[0] not in (1, bsz) or rule_ok.shape[1:] != (q_t, kv_total):
                raise ValueError("Custom allow_fn must return [B|1, Q, K].")
            allow = allow & (~in_scope | rule_ok)
        if bias_fn is not None:
            bias = bias_fn(qs, qe, kv_total)
            if bias is not None:
                bias = bias.to(device=dev, dtype=torch.float32)
                if bias.ndim == 3:
                    bias = bias.unsqueeze(1)
                if bias.ndim != 4 or bias.shape[0] not in (1, bsz) or bias.shape[-2:] != (q_t, kv_total):
                    raise ValueError("Custom bias_fn must return [B|1, H|1, Q, K].")
                if bias.shape[1] != 1 and grp_heads:
                    if bias.shape[1] == len(grp_heads):
                        pass
                    elif num_heads and bias.shape[1] == num_heads:
                        bias = bias.index_select(1, _tuple_to_dev_i64(grp_heads, dev))
                    else:
                        raise ValueError(
                            f"Custom bias_fn head dimension {bias.shape[1]} must be 1, len(grp_heads)={len(grp_heads)}, or num_heads={num_heads}."
                        )
                bias = torch.where(in_scope.unsqueeze(1), bias, 0)
                add_bias = bias if add_bias is None else add_bias + bias

    # `Skip` takes strict priority over `Window` and `Sink-Window` inside the same Softmax:
    if cut_mask is not None:
        c_chunk = cut_mask[:, qs:qe, :] if cut_mask.ndim == 3 else cut_mask[None, qs:qe, :]
        allow = allow & (~c_chunk)

    return allow.unsqueeze(1), add_bias


def _joint_softmax_chunk(
    q_chunk: torch.Tensor,
    k_grp_t: torch.Tensor,
    v_grp: torch.Tensor,
    *,
    scaling: float,
    allow_4d: torch.Tensor,
    add_bias: torch.Tensor | None,
    dropout_p: float,
    training: bool,
) -> tuple[torch.Tensor, torch.Tensor]:
    scores = torch.matmul(q_chunk.to(torch.float32), k_grp_t) * scaling
    if add_bias is not None:
        scores = scores + add_bias
    neg_inf = torch.full((), float("-inf"), dtype=torch.float32, device=scores.device)
    scores = torch.where(allow_4d, scores, neg_inf)
    has_key = allow_4d.any(dim=-1, keepdim=True)
    safe_scores = torch.where(has_key, scores, torch.zeros_like(scores))
    probs = torch.softmax(safe_scores, dim=-1)
    probs = torch.where(has_key, probs, torch.zeros_like(probs))
    probs_cast = probs.to(v_grp.dtype)
    if training and dropout_p > 0.0:
        probs_cast = F.dropout(probs_cast, p=dropout_p, training=True)
    return torch.matmul(probs_cast, v_grp), probs_cast


def _attn_pattern_ref(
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
    pattern_groups: Sequence[AttnHeadPatternGroup],
    pos_q_slot: torch.Tensor,
    pos_k_slot: torch.Tensor,
    pos_q_src: torch.Tensor,
    pos_k_src: torch.Tensor,
    needed_kv_heads: tuple[int, ...] | None = None,
    coords_2d_q: torch.Tensor | None = None,
    coords_2d_k: torch.Tensor | None = None,
    media_id_q: torch.Tensor | None = None,
    media_id_k: torch.Tensor | None = None,
    has_padding: bool = False,
    dropout_p: float = 0.0,
    training: bool = False,
    need_weights: bool = False,
    tile_q: int = 256,
    attn_output_gate: str = "none",
    q_norm_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    k_norm_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    kv_log_mass: torch.Tensor | None = None,
    capture_o_in_cb: Callable[[torch.Tensor], None] | None = None,
    capture_qk_cb: Callable[[torch.Tensor, torch.Tensor], None] | None = None,
) -> tuple[tuple[torch.Tensor, torch.Tensor | None], int, int, int | None]:
    """Full-matrix single-Softmax FP32 reference (`prefer_ref=True`) across all heads."""
    del has_padding, tile_q, need_weights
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
            k_new, v_new = k_new * k_mask, v_new * k_mask
        q_full, k_new = apply_rope_fn(q_full, k_new, None, kv_rows)
        k_all, v_all = _update_cache_generic(past_key_values, k_new, v_new, layer_idx) if (use_cache and past_key_values is not None) else (k_new, v_new)
    else:
        q_full, _ = apply_rope_fn(q_full, q_full[:, :num_kv_heads, :0, :], None, kv_rows)
        if use_cache and past_key_values is not None and (kv_mode == "keep" or getattr(past_key_values, "layer_length", lambda _: 0)(layer_idx) > 0):
            empty_kv = hidden.new_empty((bsz, num_kv_heads, 0, head_dim))
            k_all, v_all = _update_cache_generic(past_key_values, empty_kv, empty_kv, layer_idx)
        else:
            k_all = v_all = hidden.new_empty((bsz, num_kv_heads, 0, head_dim))

    if use_cache and past_key_values is not None and getattr(past_key_values, "mode", None) == "static":
        u_ref = int(past_key_values.layer_length(layer_idx))
        k_all, v_all = k_all[:, :, :u_ref], v_all[:, :, :u_ref]
        if base_causal_mask is not None and int(base_causal_mask.shape[-1]) > u_ref:
            base_causal_mask = base_causal_mask[..., :u_ref]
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
    query_has_key = torch.zeros((bsz, q_len), dtype=torch.bool, device=dev)

    if kv_total > 0 and q_len > 0:
        for grp in pattern_groups:
            if not grp.heads:
                continue
            act_head_cnt += len(grp.heads)
            h_dev = _tuple_to_dev_i64(grp.heads, dev)
            allow_4d, add_bias = _eval_group_allow_chunk(
                bsz=bsz, qs=0, qe=q_len, kv_total=kv_total, dev=dev,
                eff_mask_chunk=eff_mask, cut_mask=grp.cut_mask, window_rules=grp.window_rules, custom_rules=grp.custom_rules,
                grp_heads=grp.heads, num_heads=num_heads,
                pos_q_slot=pos_q_slot, pos_k_slot=pos_k_slot, pos_q_src=pos_q_src, pos_k_src=pos_k_src,
                coords_2d_q=coords_2d_q, coords_2d_k=coords_2d_k, media_id_q=media_id_q, media_id_k=media_id_k,
                kv_log_mass=kv_log_mass,
            )
            query_has_key = query_has_key | allow_4d.any(dim=-1).squeeze(1)
            k_grp_t = k_rep.index_select(1, h_dev).to(torch.float32).transpose(-1, -2)
            c_grp, p_grp = _joint_softmax_chunk(
                q_full.index_select(1, h_dev), k_grp_t, v_rep.index_select(1, h_dev),
                scaling=scaling, allow_4d=allow_4d, add_bias=add_bias, dropout_p=dropout_p, training=training,
            )
            ctx_full = ctx_full.index_copy(1, h_dev, c_grp.to(ctx_full.dtype))
            probs_full = probs_full.index_copy(1, h_dev, p_grp.to(probs_full.dtype))

    ctx_bshd = _apply_attn_gate(ctx_full.transpose(1, 2), gate_full, attn_output_gate)
    o_in_3d = ctx_bshd.contiguous().view(bsz, q_len, num_heads * head_dim)
    if capture_o_in_cb is not None:
        capture_o_in_cb(o_in_3d)
    out_full = torch.where(query_has_key[..., None], _call_proj(o_proj, o_in_3d), 0)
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


def _run_aten_fa2_window(
    q_grp: torch.Tensor,
    k_grp: torch.Tensor,
    v_grp: torch.Tensor,
    *,
    scaling: float,
    wpat: WindowPattern,
) -> torch.Tensor:
    """Zero-sync `torch.ops.aten._flash_attention_forward` native `window_size` fast path."""
    bsz, h_q, q_len, head_dim = q_grp.shape
    h_kv = int(k_grp.shape[1])
    kv_len = int(k_grp.shape[2])
    dev = q_grp.device
    q_3d = q_grp.transpose(1, 2).reshape(bsz * q_len, h_q, head_dim).contiguous()
    k_3d = k_grp.transpose(1, 2).reshape(bsz * kv_len, h_kv, head_dim).contiguous()
    v_3d = v_grp.transpose(1, 2).reshape(bsz * kv_len, h_kv, head_dim).contiguous()
    cu_q = (torch.arange(bsz + 1, device=dev, dtype=torch.int32) * q_len)
    cu_k = (torch.arange(bsz + 1, device=dev, dtype=torch.int32) * kv_len)
    out_3d = torch.ops.aten._flash_attention_forward(
        q_3d,
        k_3d,
        v_3d,
        cu_q,
        cu_k,
        q_len,
        kv_len,
        0.0,
        True,
        False,
        scale=float(scaling),
        window_size_left=max(0, wpat.window_size - 1),
        window_size_right=wpat.window_right,
    )[0]
    return out_3d.view(bsz, q_len, h_q, head_dim).transpose(1, 2)


def _attn_pattern_accel(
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
    pattern_groups: Sequence[AttnHeadPatternGroup],
    pos_q_slot: torch.Tensor,
    pos_k_slot: torch.Tensor,
    pos_q_src: torch.Tensor,
    pos_k_src: torch.Tensor,
    needed_kv_heads: tuple[int, ...] | None = None,
    coords_2d_q: torch.Tensor | None = None,
    coords_2d_k: torch.Tensor | None = None,
    media_id_q: torch.Tensor | None = None,
    media_id_k: torch.Tensor | None = None,
    has_padding: bool = False,
    dropout_p: float = 0.0,
    training: bool = False,
    need_weights: bool = False,
    tile_q: int = 256,
    attn_output_gate: str = "none",
    q_norm_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    k_norm_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    kv_log_mass: torch.Tensor | None = None,
    capture_o_in_cb: Callable[[torch.Tensor], None] | None = None,
    capture_qk_cb: Callable[[torch.Tensor, torch.Tensor], None] | None = None,
) -> tuple[tuple[torch.Tensor, torch.Tensor | None], int, int, int | None]:
    """Head-subset + FA2 `window_size` fast path + tiled `tile_q=256` zero-OOM joint Softmax."""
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
            kv_col_sel = _tuple_to_dev_i64([g * head_dim + d for g in eff_kv_heads for d in range(head_dim)], dev)
            k_sub_r = _call_proj(k_proj, h_kv, out_sel=kv_col_sel).view(bsz, kv_in_len, len(eff_kv_heads), head_dim)
            if k_norm_fn is not None:
                k_sub_r = k_norm_fn(k_sub_r)
            k_sub = k_sub_r.transpose(1, 2)
            v_sub = _call_proj(v_proj, h_kv, out_sel=kv_col_sel).view(bsz, kv_in_len, len(eff_kv_heads), head_dim).transpose(1, 2)
            kv_h_dev = _tuple_to_dev_i64(eff_kv_heads, dev)
            k_new = hidden.new_zeros((bsz, num_kv_heads, kv_in_len, head_dim)).index_copy(1, kv_h_dev, k_sub)
            v_new = hidden.new_zeros((bsz, num_kv_heads, kv_in_len, head_dim)).index_copy(1, kv_h_dev, v_sub)
    else:
        k_new = v_new = hidden.new_empty((bsz, num_kv_heads, 0, head_dim))

    active_heads: list[int] = []
    head_to_local: dict[int, int] = {}
    for grp in pattern_groups:
        for h in grp.heads:
            head_to_local[h] = len(active_heads)
            active_heads.append(h)
    num_act_heads = len(active_heads)

    if q_act_len == 0 or num_act_heads == 0:
        if k_new.shape[2] > 0:
            _, k_new = apply_rope_fn(k_new[:, :0, :0, :], k_new, r_idx, kv_rows)
            if use_cache and past_key_values is not None:
                _update_cache_generic(past_key_values, k_new, v_new, layer_idx)
        elif use_cache and past_key_values is not None and kv_mode == "keep":
            empty_kv = hidden.new_empty((bsz, num_kv_heads, 0, head_dim))
            _update_cache_generic(past_key_values, empty_kv, empty_kv, layer_idx)
        if capture_o_in_cb is not None:
            capture_o_in_cb(hidden.new_zeros((bsz, q_len, num_heads * head_dim)))
        return (_proj_zero_like(o_proj, hidden) * 0, None), q_len * bsz, q_len * bsz, 0

    h_q = hidden if r_idx is None else hidden.index_select(1, r_idx)
    is_gated_q = attn_output_gate != "none"
    q_unit = (2 * head_dim) if is_gated_q else head_dim
    if num_act_heads == num_heads and active_heads == list(range(num_heads)):
        o_col_sel: torch.Tensor | None = None
        q_proj_out = _call_proj(q_proj, h_q)
    else:
        o_col_sel = _tuple_to_dev_i64([h * head_dim + d for h in active_heads for d in range(head_dim)], dev)
        q_proj_sel = (
            _tuple_to_dev_i64([h * q_unit + d for h in active_heads for d in range(q_unit)], dev)
            if is_gated_q
            else o_col_sel
        )
        q_proj_out = _call_proj(q_proj, h_q, out_sel=q_proj_sel)
    if is_gated_q:
        q_raw_act, gate_act = q_proj_out.view(bsz, q_act_len, num_act_heads, 2 * head_dim).chunk(2, dim=-1)
    else:
        q_raw_act = q_proj_out.view(bsz, q_act_len, num_act_heads, head_dim)
        gate_act = None
    if q_norm_fn is not None:
        q_raw_act = q_norm_fn(q_raw_act)
    q_act = q_raw_act.transpose(1, 2)
    q_act, k_new = apply_rope_fn(q_act, k_new, r_idx, kv_rows)

    if use_cache and past_key_values is not None:
        k_all, v_all = _update_cache_generic(past_key_values, k_new, v_new, layer_idx)
        if getattr(past_key_values, "mode", None) == "static":
            u_acc = int(past_key_values.layer_length(layer_idx))
            k_all, v_all = k_all[:, :, :u_acc], v_all[:, :, :u_acc]
            if base_causal_mask is not None and int(base_causal_mask.shape[-1]) > u_acc:
                base_causal_mask = base_causal_mask[..., :u_acc]
    else:
        k_all, v_all = k_new, v_new
    if capture_qk_cb is not None:
        q_cb = q_act if (num_act_heads == num_heads and o_col_sel is None) else hidden.new_zeros((bsz, num_heads, q_act_len, head_dim)).index_copy(1, _tuple_to_dev_i64(active_heads, dev), q_act)
        q_cb = q_cb if r_idx is None else hidden.new_zeros((bsz, num_heads, q_len, head_dim)).index_copy(2, r_idx, q_cb)
        capture_qk_cb(q_cb, k_all)

    kv_total = int(k_all.shape[2])
    if kv_total == 0:
        if capture_o_in_cb is not None:
            capture_o_in_cb(hidden.new_zeros((bsz, q_len, num_heads * head_dim)))
        return (_proj_zero_like(o_proj, hidden) * 0, None), q_len * bsz, q_len * bsz, 0

    eff_mask = _slice_attn_mask_cols(base_causal_mask, kv_total - kv_in_len, q_len, kv_rows, kv_total, dev)
    if eff_mask is not None and r_idx is not None and eff_mask.shape[-2] == q_len:
        eff_mask = eff_mask.index_select(-2, r_idx)

    pq_slot = pos_q_slot.index_select(1, r_idx) if r_idx is not None else pos_q_slot
    pq_src = pos_q_src.index_select(1, r_idx) if r_idx is not None else pos_q_src
    c2d_q = coords_2d_q.index_select(1, r_idx) if (coords_2d_q is not None and r_idx is not None) else coords_2d_q
    mid_q = media_id_q.index_select(1, r_idx) if (media_id_q is not None and r_idx is not None) else media_id_q

    kv_groups = num_heads // num_kv_heads
    ctx_act = torch.zeros((bsz, num_act_heads, q_act_len, head_dim), dtype=hidden.dtype, device=dev)
    probs_out = (
        torch.zeros((bsz, num_heads, q_len, kv_total), dtype=hidden.dtype, device=dev) if need_weights else None
    )

    query_has_key = torch.zeros((bsz, q_act_len), dtype=torch.bool, device=dev)
    can_dispatch_fa2 = (
        hidden.is_cuda
        and hidden.dtype in (torch.float16, torch.bfloat16)
        and not has_padding
        and not need_weights
        and not training
        and not torch.is_grad_enabled()
        and r_idx is None
        and hasattr(torch.ops.aten, "_flash_attention_forward")
    )

    for grp in pattern_groups:
        if not grp.heads:
            continue
        loc_idx = _tuple_to_dev_i64([head_to_local[h] for h in grp.heads], dev)
        q_grp = q_act.index_select(1, loc_idx)

        if can_dispatch_fa2 and not grp.custom_rules and grp.can_use_fa2_window and len(grp.window_rules) == 1:
            wpat = grp.window_rules[0][2]
            if len(grp.heads) == num_heads and grp.heads == tuple(range(num_heads)):
                k_fa, v_fa = k_all, v_all
            else:
                kv_h_idx = _tuple_to_dev_i64([h // kv_groups for h in grp.heads], dev)
                k_fa = k_all.index_select(1, kv_h_idx)
                v_fa = v_all.index_select(1, kv_h_idx)
            c_grp = _run_aten_fa2_window(q_grp, k_fa, v_fa, scaling=scaling, wpat=wpat)
            ctx_act = ctx_act.index_copy(1, loc_idx, c_grp.to(ctx_act.dtype))
            query_has_key = torch.ones_like(query_has_key)
            continue

        kv_h_idx = _tuple_to_dev_i64([h // kv_groups for h in grp.heads], dev)
        k_grp_t = k_all.index_select(1, kv_h_idx).to(torch.float32).transpose(-1, -2)
        v_grp = v_all.index_select(1, kv_h_idx)

        eff_cut = grp.cut_mask
        if eff_cut is not None and r_idx is not None:
            eff_cut = eff_cut.index_select(-2, r_idx)
        eff_wrules = (
            tuple(
                (qm.index_select(1, r_idx) if qm is not None else None, km, wp)
                for qm, km, wp in grp.window_rules
            )
            if r_idx is not None
            else grp.window_rules
        )

        custom_rules = grp.custom_rules
        if r_idx is not None and custom_rules:
            # Callbacks describe original query coordinates; evaluate once per head-group and slice on device.
            def select_callback(fn):
                if fn is None:
                    return None
                cached: dict[int, torch.Tensor | None] = {}
                def selected(qs, qe, total):
                    if total not in cached:
                        raw_res = fn(0, q_len, total)
                        cached[total] = None if raw_res is None else raw_res.to(device=r_idx.device)
                    res = cached[total]
                    return None if res is None else res.index_select(-2, r_idx[qs:qe])
                return selected
            custom_rules = tuple(
                (qm.index_select(1, r_idx) if qm is not None else None, km,
                 select_callback(af), select_callback(bf)) for qm, km, af, bf in custom_rules
            )
        group_has_key = []
        grp_chunks: list[torch.Tensor] = []
        prob_chunks: list[torch.Tensor] = []
        for qs in range(0, q_act_len, tile_q):
            qe = min(q_act_len, qs + tile_q)
            m_chunk = (
                eff_mask[:, :, qs:qe, :]
                if (eff_mask is not None and eff_mask.shape[-2] == q_act_len)
                else eff_mask
            )
            allow_4d, add_bias = _eval_group_allow_chunk(
                bsz=bsz, qs=qs, qe=qe, kv_total=kv_total, dev=dev,
                eff_mask_chunk=m_chunk, cut_mask=eff_cut, window_rules=eff_wrules, custom_rules=custom_rules,
                grp_heads=grp.heads, num_heads=num_heads,
                pos_q_slot=pq_slot, pos_k_slot=pos_k_slot, pos_q_src=pq_src, pos_k_src=pos_k_src,
                coords_2d_q=c2d_q, coords_2d_k=coords_2d_k, media_id_q=mid_q, media_id_k=media_id_k,
                kv_log_mass=kv_log_mass,
            )
            group_has_key.append(allow_4d.any(dim=-1).squeeze(1))
            c_tile, p_tile = _joint_softmax_chunk(
                q_grp[:, :, qs:qe, :], k_grp_t, v_grp,
                scaling=scaling, allow_4d=allow_4d, add_bias=add_bias, dropout_p=dropout_p, training=training,
            )
            grp_chunks.append(c_tile.to(ctx_act.dtype))
            if probs_out is not None:
                prob_chunks.append(p_tile.to(probs_out.dtype))

        query_has_key = query_has_key | torch.cat(group_has_key, dim=1)
        c_merged = grp_chunks[0] if len(grp_chunks) == 1 else torch.cat(grp_chunks, dim=2)
        ctx_act = ctx_act.index_copy(1, loc_idx, c_merged)
        if probs_out is not None:
            p_merged = prob_chunks[0] if len(prob_chunks) == 1 else torch.cat(prob_chunks, dim=2)
            orig_h_dev = _tuple_to_dev_i64(grp.heads, dev)
            if r_idx is None:
                probs_out = probs_out.index_copy(1, orig_h_dev, p_merged)
            else:
                tmp = probs_out.index_select(1, orig_h_dev).index_copy(2, r_idx, p_merged)
                probs_out = probs_out.index_copy(1, orig_h_dev, tmp)

    ctx_bshd_act = _apply_attn_gate(ctx_act.transpose(1, 2), gate_act, attn_output_gate)
    flat_ctx = ctx_bshd_act.contiguous().view(bsz, q_act_len, num_act_heads * head_dim)
    if capture_o_in_cb is not None:
        c_h = hidden.new_zeros((bsz, q_act_len, num_heads * head_dim)).index_copy(2, o_col_sel, flat_ctx) if o_col_sel is not None else flat_ctx
        c_f = hidden.new_zeros((bsz, q_len, num_heads * head_dim)).index_copy(1, r_idx, c_h) if r_idx is not None else c_h
        capture_o_in_cb(c_f)
    out_act = _call_proj(o_proj, flat_ctx, in_sel=o_col_sel, x_is_compact=(o_col_sel is not None))
    out_act = torch.where(query_has_key[..., None], out_act, 0)
    out_full = out_act if r_idx is None else torch.zeros_like(hidden).index_copy(1, r_idx, out_act.to(hidden.dtype))
    act_equiv = (q_act_len * bsz * num_act_heads + max(1, num_heads) - 1) // max(1, num_heads)
    return (out_full, probs_out), q_len * bsz, q_len * bsz, act_equiv


def _proj_zero_like(proj: Any, like: torch.Tensor) -> torch.Tensor:
    base = getattr(proj, "module", proj)
    b = getattr(base, "bias", None)
    if not isinstance(b, torch.Tensor):
        return torch.zeros_like(like)
    return b.to(device=like.device, dtype=like.dtype).view(*([1] * (like.ndim - 1)), -1).expand_as(like).clone()


ATTN_PATTERN_OP = OpImpl(name="attn_pattern_replace", ref_fn=_attn_pattern_ref, accel_fn=_attn_pattern_accel)

__all__ = [
    "ATTN_PATTERN_OP",
    "AttnHeadPatternGroup",
    "CustomAttnPatternHook",
]
