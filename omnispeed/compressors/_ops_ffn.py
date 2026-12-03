# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Physical subset FFN operator (`FFN_SUBSET_OP`) supporting both SwiGLU and 2-layer non-gated MLPs.

Layer L3 (`omnispeed.compressors`): depends ONLY on `omnispeed.core`, `torch`, and stdlib.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from typing import Any, Callable

import torch
from torch.nn import functional as F

from omnispeed.core.types import OpExecutionCount

Sequence_FFN_Partitions = (
    list[tuple[torch.Tensor | None, torch.Tensor]] | tuple[tuple[torch.Tensor | None, torch.Tensor], ...]
)


def _call_ffn_proj(
    proj: Any,
    x: torch.Tensor,
    in_sel: torch.Tensor | None = None,
    out_sel: torch.Tensor | None = None,
    *,
    x_is_compact: bool = False,
) -> torch.Tensor:
    if hasattr(proj, "project"):
        return proj.project(x, in_sel=in_sel, out_sel=out_sel, x_is_compact=x_is_compact)
    if in_sel is None and out_sel is None:
        return proj(x)
    w_sub = proj.weight
    b_sub = getattr(proj, "bias", None)
    x_sub = x
    if out_sel is not None:
        o_idx = out_sel.to(device=w_sub.device, dtype=torch.int64)
        w_sub = w_sub.index_select(0, o_idx)
        if isinstance(b_sub, torch.Tensor):
            b_sub = b_sub.index_select(0, o_idx)
    if in_sel is not None:
        i_idx = in_sel.to(device=w_sub.device, dtype=torch.int64)
        w_sub = w_sub.index_select(1, i_idx)
        if not x_is_compact:
            x_sub = x_sub.index_select(-1, i_idx.to(device=x.device))
    return F.linear(x_sub, w_sub, b_sub)


def _proj_bias_rows(proj: Any, like: torch.Tensor) -> torch.Tensor:
    base = getattr(proj, "module", proj)
    b = getattr(base, "bias", None)
    if not isinstance(b, torch.Tensor):
        return torch.zeros_like(like)
    view_shape = [1] * (like.ndim - 1) + [-1]
    return b.to(device=like.device, dtype=like.dtype).view(*view_shape).expand_as(like)


def _eval_ffn_mid(
    h_in: torch.Tensor,
    gate_proj: Any | None,
    up_proj: Any,
    act_fn: Callable[[torch.Tensor], torch.Tensor],
    out_sel: torch.Tensor | None = None,
) -> torch.Tensor:
    u_val = _call_ffn_proj(up_proj, h_in, out_sel=out_sel)
    if gate_proj is None:
        return act_fn(u_val)
    g_val = _call_ffn_proj(gate_proj, h_in, out_sel=out_sel)
    return act_fn(g_val) * u_val


def _ffn_subset_ref(
    hidden: torch.Tensor,
    gate_proj: Any | None,
    up_proj: Any,
    down_proj: Any,
    act_fn: Callable[[torch.Tensor], torch.Tensor],
    inter_size: int,
    partitions: Sequence_FFN_Partitions,
    *,
    seq_dim: int = 1,
) -> tuple[torch.Tensor, int, int, int | None]:
    """Dense SwiGLU / 2-layer MLP reference masking intermediate channels per token partition before `down_proj`."""
    dim = seq_dim if seq_dim >= 0 else hidden.ndim + seq_dim
    in_len = int(hidden.shape[dim])
    b_mult = int(hidden.shape[0]) if (hidden.ndim == 3 and dim == 1) else 1
    mid = _eval_ffn_mid(hidden, gate_proj, up_proj, act_fn)

    mask = torch.zeros_like(mid)
    eff_work = 0
    for row_idx, ret_ch in partitions:
        ch = ret_ch.to(device=hidden.device, dtype=torch.int64)
        ch_cnt = int(ch.shape[0])
        if row_idx is None:
            if ch_cnt > 0:
                ch_mask = torch.zeros(inter_size, dtype=mid.dtype, device=mid.device)
                ch_mask.index_fill_(0, ch, 1.0)
                mask = mask + ch_mask
                eff_work += in_len * b_mult * ch_cnt
        else:
            r_idx = row_idx.to(device=hidden.device, dtype=torch.int64)
            r_cnt = int(r_idx.shape[0])
            if r_cnt > 0 and ch_cnt > 0:
                ch_mask = torch.zeros(inter_size, dtype=mid.dtype, device=mid.device)
                ch_mask.index_fill_(0, ch, 1.0)
                part_shape = [1] * mid.ndim
                part_shape[-1] = inter_size
                row_shape = list(mid.shape)
                row_shape[dim] = r_cnt
                part_vals = ch_mask.view(*part_shape).expand(*row_shape)
                mask = mask.index_copy(dim, r_idx, part_vals)
                eff_work += r_cnt * b_mult * ch_cnt

    out = _call_ffn_proj(down_proj, mid * mask)
    act_equiv = (eff_work + max(1, inter_size) - 1) // max(1, inter_size) if eff_work > 0 else 0
    return out, in_len * b_mult, in_len * b_mult, act_equiv


def _ffn_subset_accel(
    hidden: torch.Tensor,
    gate_proj: Any | None,
    up_proj: Any,
    down_proj: Any,
    act_fn: Callable[[torch.Tensor], torch.Tensor],
    inter_size: int,
    partitions: Sequence_FFN_Partitions,
    *,
    seq_dim: int = 1,
) -> tuple[torch.Tensor, int, int, int | None]:
    """Physical subset SwiGLU / 2-layer MLP evaluating ONLY retained channels on each non-empty partition."""
    dim = seq_dim if seq_dim >= 0 else hidden.ndim + seq_dim
    in_len = int(hidden.shape[dim])
    b_mult = int(hidden.shape[0]) if (hidden.ndim == 3 and dim == 1) else 1

    if len(partitions) == 1 and partitions[0][0] is None:
        ch = partitions[0][1].to(device=hidden.device, dtype=torch.int64)
        ch_cnt = int(ch.shape[0])
        if ch_cnt == 0:
            return _proj_bias_rows(down_proj, hidden).clone(), in_len * b_mult, in_len * b_mult, 0
        if ch_cnt == inter_size:
            out = _call_ffn_proj(down_proj, _eval_ffn_mid(hidden, gate_proj, up_proj, act_fn))
            return out, in_len * b_mult, in_len * b_mult, in_len * b_mult
        mid_sub = _eval_ffn_mid(hidden, gate_proj, up_proj, act_fn, out_sel=ch)
        out = _call_ffn_proj(down_proj, mid_sub, in_sel=ch, x_is_compact=True)
        act_equiv = (in_len * b_mult * ch_cnt + inter_size - 1) // inter_size
        return out, in_len * b_mult, in_len * b_mult, act_equiv

    out = torch.zeros_like(hidden)
    eff_work = 0
    for row_idx, ret_ch in partitions:
        ch = ret_ch.to(device=hidden.device, dtype=torch.int64)
        ch_cnt = int(ch.shape[0])
        if row_idx is None:
            r_cnt = in_len
            h_part = hidden
        else:
            r_idx = row_idx.to(device=hidden.device, dtype=torch.int64)
            r_cnt = int(r_idx.shape[0])
            if r_cnt == 0:
                continue
            h_part = hidden.index_select(dim, r_idx)
        if ch_cnt == 0:
            part_out = _proj_bias_rows(down_proj, h_part)
        elif ch_cnt == inter_size:
            part_out = _call_ffn_proj(down_proj, _eval_ffn_mid(h_part, gate_proj, up_proj, act_fn))
            eff_work += r_cnt * b_mult * ch_cnt
        else:
            mid_sub = _eval_ffn_mid(h_part, gate_proj, up_proj, act_fn, out_sel=ch)
            part_out = _call_ffn_proj(down_proj, mid_sub, in_sel=ch, x_is_compact=True)
            eff_work += r_cnt * b_mult * ch_cnt
        out = part_out.clone() if row_idx is None else out.index_copy(dim, r_idx, part_out.to(out.dtype))

    act_equiv = (eff_work + max(1, inter_size) - 1) // max(1, inter_size) if eff_work > 0 else 0
    return out, in_len * b_mult, in_len * b_mult, act_equiv


__all__ = [
    "OpExecutionCount",
    "Sequence_FFN_Partitions",
    "_ffn_subset_accel",
    "_ffn_subset_ref",
    "_proj_bias_rows",
]
