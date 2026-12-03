# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Physical operator realizations (`OpImpl`) pairing independent `ref_fn` and `accel_fn`.

Layer L3 (`omnispeed.compressors`): depends ONLY on `omnispeed.core`, `torch`, and stdlib.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import torch
from torch.nn import functional as F

from omnispeed.compressors._ops_ffn import (
    Sequence_FFN_Partitions,
    _ffn_subset_accel,
    _ffn_subset_ref,
    _proj_bias_rows,
)
from omnispeed.compressors.ops_attn import (
    Sequence_Attn_HeadGroups,
    _apply_attn_gate,
    _attn_subset_accel,
    _attn_subset_ref,
    _call_proj,
    _slice_attn_mask_cols,
    _subset_linear_accel,
    _tuple_to_dev_i64,
    _update_cache_generic,
)
from omnispeed.core.types import ConfigValidationError, OpExecutionCount


def _default_supports(*args: Any, **kwargs: Any) -> bool:
    del args, kwargs
    return True


@dataclass(frozen=True)
class OpImpl:
    """Encapsulates `(ref_fn, accel_fn, supports)` for one mathematical operation."""

    name: str
    ref_fn: Callable[..., tuple[Any, ...]]
    accel_fn: Callable[..., tuple[Any, ...]]
    supports: Callable[..., bool] = _default_supports

    def __call__(self, *args: Any, prefer_ref: bool = False, **kwargs: Any) -> tuple[Any, OpExecutionCount]:
        use_accel = (not prefer_ref) and self.supports(*args, **kwargs)
        fn = self.accel_fn if use_accel else self.ref_fn
        backend = "accel" if use_accel else "ref"
        res = fn(*args, **kwargs)
        if len(res) == 5:
            out, in_tok, out_tok, active_tok, extra = res
        else:
            out, in_tok, out_tok, active_tok = res
            extra = ()
        return out, OpExecutionCount(
            op_name=self.name,
            backend=backend,
            input_tokens=in_tok,
            output_tokens=out_tok,
            active_tokens=active_tok,
            extra=extra,
        )


def _select_ref(
    hidden: torch.Tensor,
    keep_indices: torch.Tensor,
    *,
    seq_dim: int = -2,
    dst_slots: torch.Tensor | None = None,
    out_seq_len: int | None = None,
) -> tuple[torch.Tensor, int, int, int | None]:
    dim = seq_dim if seq_dim >= 0 else hidden.ndim + seq_dim
    idx = keep_indices.to(device=hidden.device, dtype=torch.int64)
    in_len = int(hidden.shape[dim])
    out_len = int(idx.shape[0])
    if dst_slots is not None and out_seq_len is not None and hidden.ndim == 3 and dim == 1:
        bsz, _, width = hidden.shape
        flat = hidden.reshape(bsz * in_len, width)
        sel = torch.gather(flat, 0, idx[:, None].expand(out_len, width)) if out_len > 0 else flat[:0]
        out_flat = torch.zeros((bsz * out_seq_len, width), dtype=hidden.dtype, device=hidden.device)
        if out_len > 0:
            out_flat = out_flat.index_copy(0, dst_slots.to(device=hidden.device, dtype=torch.int64), sel)
        return out_flat.view(bsz, out_seq_len, width), in_len * bsz, out_len, out_len
    view_shape = [1] * hidden.ndim
    view_shape[dim] = out_len
    expand_shape = list(hidden.shape)
    expand_shape[dim] = out_len
    gather_idx = idx.view(*view_shape).expand(*expand_shape)
    out = torch.gather(hidden, dim, gather_idx)
    b_mult = int(hidden.shape[0]) if (hidden.ndim == 3 and dim == 1) else 1
    return out, in_len * b_mult, out_len * b_mult, out_len * b_mult


def _select_accel(
    hidden: torch.Tensor,
    keep_indices: torch.Tensor,
    *,
    seq_dim: int = -2,
    dst_slots: torch.Tensor | None = None,
    out_seq_len: int | None = None,
) -> tuple[torch.Tensor, int, int, int | None]:
    dim = seq_dim if seq_dim >= 0 else hidden.ndim + seq_dim
    idx = keep_indices.to(device=hidden.device, dtype=torch.int64)
    in_len = int(hidden.shape[dim])
    out_len = int(idx.shape[0])
    if dst_slots is not None and out_seq_len is not None and hidden.ndim == 3 and dim == 1:
        bsz, _, width = hidden.shape
        flat = hidden.reshape(bsz * in_len, width)
        sel = flat.index_select(0, idx) if out_len > 0 else flat[:0]
        if out_len == bsz * out_seq_len:
            return sel.view(bsz, out_seq_len, width), in_len * bsz, out_len, out_len
        out_flat = torch.zeros((bsz * out_seq_len, width), dtype=hidden.dtype, device=hidden.device)
        if out_len > 0:
            out_flat = out_flat.index_copy(0, dst_slots.to(device=hidden.device, dtype=torch.int64), sel)
        return out_flat.view(bsz, out_seq_len, width), in_len * bsz, out_len, out_len
    out = hidden.index_select(dim, idx)
    b_mult = int(hidden.shape[0]) if (hidden.ndim == 3 and dim == 1) else 1
    return out, in_len * b_mult, out_len * b_mult, out_len * b_mult


def _compute_normalized_merge_weights(
    src_to_dst: torch.Tensor,
    weights: torch.Tensor | None,
    num_out: int,
    *,
    normalize_weights: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    valid = src_to_dst >= 0
    safe_dst = torch.where(valid, src_to_dst, torch.full_like(src_to_dst, num_out))
    use_det = 0 < num_out <= 1024 and (num_out + 1) * int(src_to_dst.shape[0]) <= 262_144
    if weights is None:
        v_f = valid.to(torch.float32)
        if not normalize_weights:
            return valid, safe_dst, v_f
        if use_det:
            rows = torch.arange(num_out + 1, device=src_to_dst.device, dtype=safe_dst.dtype)[:, None]
            cnt_buf = (safe_dst[None, :] == rows).to(torch.float32) @ v_f
        else:
            cnt_buf = torch.zeros(num_out + 1, dtype=torch.float32, device=src_to_dst.device)
            cnt_buf.scatter_add_(0, safe_dst, v_f)
        denom = cnt_buf.gather(0, safe_dst).clamp(min=1.0)
        eff_w = torch.where(valid, 1.0 / denom, torch.zeros_like(denom))
    else:
        w_raw = torch.where(valid, weights.to(device=src_to_dst.device, dtype=torch.float32), 0.0)
        if not normalize_weights:
            return valid, safe_dst, w_raw
        if use_det:
            rows = torch.arange(num_out + 1, device=src_to_dst.device, dtype=safe_dst.dtype)[:, None]
            w_sum = (safe_dst[None, :] == rows).to(torch.float32) @ w_raw
        else:
            w_sum = torch.zeros(num_out + 1, dtype=torch.float32, device=src_to_dst.device)
            w_sum.scatter_add_(0, safe_dst, w_raw)
        denom = w_sum.gather(0, safe_dst).clamp(min=1e-12)
        eff_w = torch.where(valid, w_raw / denom, torch.zeros_like(w_raw))
    return valid, safe_dst, eff_w


def _linear_merge_ref(
    hidden: torch.Tensor,
    src_to_dst: torch.Tensor,
    weights: torch.Tensor | None,
    *,
    num_out: int,
    normalize_weights: bool = True,
    seq_dim: int = -2,
    dst_slots: torch.Tensor | None = None,
    out_seq_len: int | None = None,
) -> tuple[torch.Tensor, int, int, int | None]:
    """Independent dense projection-matrix reference (`[num_out, num_in] @ hidden`)."""
    dim = seq_dim if seq_dim >= 0 else hidden.ndim + seq_dim
    in_len = int(hidden.shape[dim])
    dst_i64 = src_to_dst.to(device=hidden.device, dtype=torch.int64)
    _, _, eff_w = _compute_normalized_merge_weights(dst_i64, weights, num_out, normalize_weights=normalize_weights)

    if dst_slots is not None and out_seq_len is not None and hidden.ndim == 3 and dim == 1:
        bsz, _, width = hidden.shape
        flat_x = hidden.reshape(bsz * in_len, width).to(torch.float32)
        out_flat = torch.zeros((bsz * out_seq_len, width), dtype=hidden.dtype, device=hidden.device)
        if num_out > 0:
            rows = torch.arange(num_out, device=hidden.device, dtype=torch.int64)[:, None]
            mat = (dst_i64[None, :] == rows).to(torch.float32) * eff_w[None, :]
            merged = (mat @ flat_x).to(hidden.dtype)
            out_flat = out_flat.index_copy(0, dst_slots.to(device=hidden.device, dtype=torch.int64), merged)
        return out_flat.view(bsz, out_seq_len, width), in_len * bsz, num_out, in_len * bsz

    if num_out == 0:
        empty_shape = list(hidden.shape)
        empty_shape[dim] = 0
        b_mult = int(hidden.shape[0]) if (hidden.ndim == 3 and dim == 1) else 1
        return hidden.new_empty(empty_shape), in_len * b_mult, 0, 0

    rows = torch.arange(num_out, device=hidden.device, dtype=torch.int64)[:, None]
    mat = (dst_i64[None, :] == rows).to(torch.float32) * eff_w[None, :]
    x_f32 = hidden.to(torch.float32)
    if hidden.ndim == 2 and dim == 0:
        out = (mat @ x_f32).to(hidden.dtype)
        b_mult = 1
    elif hidden.ndim == 3 and dim == 1:
        out = torch.matmul(mat.unsqueeze(0), x_f32).to(hidden.dtype)
        b_mult = int(hidden.shape[0])
    else:
        raise ConfigValidationError(f"Unsupported hidden shape {tuple(hidden.shape)} with seq_dim={seq_dim}.")
    return out, in_len * b_mult, num_out * b_mult, in_len * b_mult


def _linear_merge_accel(
    hidden: torch.Tensor,
    src_to_dst: torch.Tensor,
    weights: torch.Tensor | None,
    *,
    num_out: int,
    normalize_weights: bool = True,
    seq_dim: int = -2,
    dst_slots: torch.Tensor | None = None,
    out_seq_len: int | None = None,
) -> tuple[torch.Tensor, int, int, int | None]:
    """O(N * D) sentinel-padded `fp32` out-of-place `index_add` merge (zero sync, safe on `-1` and `0`)."""
    dim = seq_dim if seq_dim >= 0 else hidden.ndim + seq_dim
    in_len = int(hidden.shape[dim])
    dst_i64 = src_to_dst.to(device=hidden.device, dtype=torch.int64)
    if 0 < num_out <= 1024 and num_out * int(dst_i64.shape[0]) <= 262_144 and hidden.ndim in (2, 3):
        return _linear_merge_ref(
            hidden, dst_i64, weights, num_out=num_out, normalize_weights=normalize_weights, seq_dim=seq_dim, dst_slots=dst_slots, out_seq_len=out_seq_len
        )
    _, safe_dst, eff_w = _compute_normalized_merge_weights(dst_i64, weights, num_out, normalize_weights=normalize_weights)

    if dst_slots is not None and out_seq_len is not None and hidden.ndim == 3 and dim == 1:
        bsz, _, width = hidden.shape
        flat_x = hidden.reshape(bsz * in_len, width).to(torch.float32)
        out_buf = torch.zeros((num_out + 1, width), dtype=torch.float32, device=hidden.device)
        out_buf = out_buf.index_add(0, safe_dst, flat_x * eff_w[:, None])
        merged = out_buf[:num_out].to(hidden.dtype)
        if num_out == bsz * out_seq_len:
            return merged.view(bsz, out_seq_len, width), in_len * bsz, num_out, in_len * bsz
        out_flat = torch.zeros((bsz * out_seq_len, width), dtype=hidden.dtype, device=hidden.device)
        if num_out > 0:
            out_flat = out_flat.index_copy(0, dst_slots.to(device=hidden.device, dtype=torch.int64), merged)
        return out_flat.view(bsz, out_seq_len, width), in_len * bsz, num_out, in_len * bsz

    buf_shape = list(hidden.shape)
    buf_shape[dim] = num_out + 1
    out_buf = torch.zeros(buf_shape, dtype=torch.float32, device=hidden.device)

    w_shape = [1] * hidden.ndim
    w_shape[dim] = in_len
    weighted = hidden.to(torch.float32) * eff_w.view(*w_shape)
    out_buf = out_buf.index_add(dim, safe_dst, weighted)

    slices = [slice(None)] * hidden.ndim
    slices[dim] = slice(0, num_out)
    out = out_buf[tuple(slices)].to(hidden.dtype)
    b_mult = int(hidden.shape[0]) if (hidden.ndim == 3 and dim == 1) else 1
    return out, in_len * b_mult, num_out * b_mult, in_len * b_mult


def _restore_ref(
    hidden: torch.Tensor,
    new_to_old: torch.Tensor,
    *,
    seq_dim: int = -2,
    valid_mask: torch.Tensor | None = None,
    out_seq_len: int | None = None,
    values: torch.Tensor | None = None,
) -> tuple[torch.Tensor, int, int, int | None]:
    """Indicator-matrix reference `[N_out, N_in] @ hidden` for one-to-many `Restore`."""
    dim = seq_dim if seq_dim >= 0 else hidden.ndim + seq_dim
    in_len = int(hidden.shape[dim])
    idx = new_to_old.to(device=hidden.device, dtype=torch.int64)
    n_out = int(idx.shape[0])
    if values is not None:
        v = values.to(device=hidden.device, dtype=hidden.dtype)
        if hidden.ndim == 3 and dim == 1 and out_seq_len is not None and n_out == int(hidden.shape[0]) * out_seq_len:
            bsz, _, width = hidden.shape
            v_flat = v.reshape(n_out, width)
            if valid_mask is not None:
                v_flat = torch.where(valid_mask.to(hidden.device)[:, None], v_flat, torch.zeros_like(v_flat))
            return v_flat.view(bsz, out_seq_len, width), bsz * in_len, n_out, n_out
        b_mult = int(hidden.shape[0]) if (hidden.ndim == 3 and dim == 1) else 1
        t_shape = list(hidden.shape)
        t_shape[dim] = n_out
        v_out = v.reshape(*t_shape)
        if valid_mask is not None:
            m_shape = [1] * hidden.ndim
            m_shape[dim] = n_out
            v_out = torch.where(valid_mask.to(hidden.device).view(*m_shape), v_out, torch.zeros_like(v_out))
        return v_out, in_len * b_mult, n_out * b_mult, n_out * b_mult
    if valid_mask is not None:
        idx = torch.where(valid_mask.to(hidden.device), idx, torch.full_like(idx, -1))
    if hidden.ndim == 3 and dim == 1 and out_seq_len is not None and n_out == int(hidden.shape[0]) * out_seq_len:
        bsz, _, width = hidden.shape
        flat_in = hidden.reshape(bsz * in_len, width).to(torch.float32)
        cols = torch.arange(bsz * in_len, device=hidden.device, dtype=torch.int64)[None, :]
        mat = (idx[:, None] == cols).to(torch.float32)
        out = (mat @ flat_in).to(hidden.dtype).view(bsz, out_seq_len, width)
        return out, bsz * in_len, n_out, n_out
    cols = torch.arange(in_len, device=hidden.device, dtype=torch.int64)[None, :]
    mat = (idx[:, None] == cols).to(torch.float32)
    if hidden.ndim == 2 and dim == 0:
        return (mat @ hidden.to(torch.float32)).to(hidden.dtype), in_len, n_out, n_out
    if hidden.ndim == 3 and dim == 1:
        b_mult = int(hidden.shape[0])
        return torch.matmul(mat.unsqueeze(0), hidden.to(torch.float32)).to(hidden.dtype), in_len * b_mult, n_out * b_mult, n_out * b_mult
    raise ConfigValidationError(f"Unsupported hidden shape {tuple(hidden.shape)} in RESTORE_TOKENS_OP.")


def _restore_accel(
    hidden: torch.Tensor,
    new_to_old: torch.Tensor,
    *,
    seq_dim: int = -2,
    valid_mask: torch.Tensor | None = None,
    out_seq_len: int | None = None,
    values: torch.Tensor | None = None,
) -> tuple[torch.Tensor, int, int, int | None]:
    """Zero-sync `index_select` one-to-many broadcast for `TokenPrune(kind='restore')`."""
    dim = seq_dim if seq_dim >= 0 else hidden.ndim + seq_dim
    in_len = int(hidden.shape[dim])
    idx = new_to_old.to(device=hidden.device, dtype=torch.int64)
    n_out = int(idx.shape[0])
    if values is not None:
        v = values.to(device=hidden.device, dtype=hidden.dtype)
        if hidden.ndim == 3 and dim == 1 and out_seq_len is not None and n_out == int(hidden.shape[0]) * out_seq_len:
            bsz, _, width = hidden.shape
            v_flat = v.reshape(n_out, width)
            if valid_mask is not None:
                v_flat = torch.where(valid_mask.to(hidden.device)[:, None], v_flat, torch.zeros_like(v_flat))
            return v_flat.view(bsz, out_seq_len, width), bsz * in_len, n_out, n_out
        b_mult = int(hidden.shape[0]) if (hidden.ndim == 3 and dim == 1) else 1
        t_shape = list(hidden.shape)
        t_shape[dim] = n_out
        v_out = v.reshape(*t_shape)
        if valid_mask is not None:
            m_shape = [1] * hidden.ndim
            m_shape[dim] = n_out
            v_out = torch.where(valid_mask.to(hidden.device).view(*m_shape), v_out, torch.zeros_like(v_out))
        return v_out, in_len * b_mult, n_out * b_mult, n_out * b_mult
    safe_idx = idx.clamp(min=0)
    mask_valid = idx >= 0
    if valid_mask is not None:
        mask_valid = mask_valid & valid_mask.to(hidden.device)
    if hidden.ndim == 3 and dim == 1 and out_seq_len is not None and n_out == int(hidden.shape[0]) * out_seq_len:
        bsz, _, width = hidden.shape
        flat_in = hidden.reshape(bsz * in_len, width)
        sel = flat_in.index_select(0, safe_idx) if (bsz * in_len > 0 and n_out > 0) else flat_in.new_zeros((n_out, width))
        sel = torch.where(mask_valid[:, None], sel, torch.zeros_like(sel))
        return sel.view(bsz, out_seq_len, width), bsz * in_len, n_out, n_out
    b_mult = int(hidden.shape[0]) if (hidden.ndim == 3 and dim == 1) else 1
    if in_len == 0 or n_out == 0:
        empty_s = list(hidden.shape)
        empty_s[dim] = n_out
        return hidden.new_zeros(empty_s), in_len * b_mult, n_out * b_mult, 0
    out = hidden.index_select(dim, safe_idx)
    m_shape = [1] * hidden.ndim
    m_shape[dim] = n_out
    out = torch.where(mask_valid.view(*m_shape), out, torch.zeros_like(out))
    return out, in_len * b_mult, n_out * b_mult, n_out * b_mult


def _compact_scatter_ref(
    residual_full: torch.Tensor,
    active_out: torch.Tensor,
    active_indices: torch.Tensor,
    *,
    seq_dim: int = -2,
) -> tuple[torch.Tensor, int, int, int | None]:
    dim = seq_dim if seq_dim >= 0 else residual_full.ndim + seq_dim
    full_len = int(residual_full.shape[dim])
    act_len = int(active_indices.shape[0])
    idx = active_indices.to(device=residual_full.device, dtype=torch.int64)
    if act_len == 0:
        b_mult = int(residual_full.shape[0]) if (residual_full.ndim == 3 and dim == 1) else 1
        return residual_full, full_len * b_mult, full_len * b_mult, 0
    eye_sel = (torch.arange(full_len, device=residual_full.device, dtype=torch.int64)[None, :] == idx[:, None]).to(
        torch.float32
    )
    active_mask = eye_sel.sum(dim=0).clamp(max=1.0)
    mask_shape = [1] * residual_full.ndim
    mask_shape[dim] = full_len
    base = residual_full.to(torch.float32) * (1.0 - active_mask.view(*mask_shape))
    if residual_full.ndim == 3 and dim == 1:
        scattered = torch.matmul(eye_sel.transpose(0, 1).unsqueeze(0), active_out.to(torch.float32))
        b_mult = int(residual_full.shape[0])
    elif residual_full.ndim == 2 and dim == 0:
        scattered = eye_sel.transpose(0, 1) @ active_out.to(torch.float32)
        b_mult = 1
    else:
        raise ConfigValidationError(f"Unsupported shape {tuple(residual_full.shape)}.")
    return (base + scattered).to(residual_full.dtype), full_len * b_mult, full_len * b_mult, act_len * b_mult


def _compact_scatter_accel(
    residual_full: torch.Tensor,
    active_out: torch.Tensor,
    active_indices: torch.Tensor,
    *,
    seq_dim: int = -2,
) -> tuple[torch.Tensor, int, int, int | None]:
    """Differentiable out-of-place `index_copy` preserving identity on skipped positions."""
    dim = seq_dim if seq_dim >= 0 else residual_full.ndim + seq_dim
    full_len = int(residual_full.shape[dim])
    act_len = int(active_indices.shape[0])
    b_mult = int(residual_full.shape[0]) if (residual_full.ndim == 3 and dim == 1) else 1
    if act_len == 0:
        return residual_full, full_len * b_mult, full_len * b_mult, 0
    idx = active_indices.to(device=residual_full.device, dtype=torch.int64)
    out = residual_full.index_copy(dim, idx, active_out.to(dtype=residual_full.dtype))
    return out, full_len * b_mult, full_len * b_mult, act_len * b_mult


def _subset_linear_ref(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    in_sel: torch.Tensor | None = None,
    out_sel: torch.Tensor | None = None,
) -> tuple[torch.Tensor, int, int, int | None]:
    """Dense GEMM reference masking unselected input cols and slicing selected output rows."""
    x_eff = x
    if in_sel is not None:
        in_idx = in_sel.to(device=x.device, dtype=torch.int64)
        mask = torch.zeros(weight.shape[1], dtype=x.dtype, device=x.device)
        mask.index_fill_(0, in_idx, 1.0)
        x_eff = x * mask
    full_out = F.linear(x_eff, weight, bias)
    if out_sel is not None:
        out_idx = out_sel.to(device=x.device, dtype=torch.int64)
        full_out = full_out.index_select(-1, out_idx)
    n_tok = int(x.numel() // x.shape[-1])
    return full_out, n_tok, n_tok, n_tok


def _token_mix_impl(
    hidden: torch.Tensor,
    row_idx: torch.Tensor,
    col_idx: torch.Tensor,
    weights: torch.Tensor | None,
    *,
    num_out: int,
    normalize_weights: bool = False,
    custom_values: torch.Tensor | None = None,
    values: torch.Tensor | None = None,
    seq_dim: int = -2,
    dst_slots: torch.Tensor | None = None,
    out_seq_len: int | None = None,
    dense_ref: bool = False,
) -> tuple[torch.Tensor, int, int, int | None]:
    """COO sparse overlapping lineage mix `Y[row_idx[e]] += w[e] * X[col_idx[e]]` or `custom_values` replacement."""
    dim = seq_dim if seq_dim >= 0 else hidden.ndim + seq_dim
    in_len = int(hidden.shape[dim])
    dev = hidden.device
    b_mult = int(hidden.shape[0]) if (hidden.ndim == 3 and dim == 1) else 1
    eff_cv = values if values is not None else custom_values
    if eff_cv is not None:
        cv = eff_cv.to(device=dev, dtype=hidden.dtype)
        if dst_slots is not None and out_seq_len is not None and hidden.ndim == 3 and dim == 1:
            bsz, _, width = hidden.shape
            cv_2d = cv.reshape(num_out, width)
            if num_out == bsz * out_seq_len:
                return cv_2d.view(bsz, out_seq_len, width), in_len * bsz, num_out, in_len * bsz
            out_f = hidden.new_zeros((bsz * out_seq_len, width))
            if num_out > 0:
                out_f = out_f.index_copy(0, dst_slots.to(device=dev, dtype=torch.int64), cv_2d)
            return out_f.view(bsz, out_seq_len, width), in_len * bsz, num_out, in_len * bsz
        if hidden.ndim == 3 and dim == 1 and cv.ndim == 2 and int(hidden.shape[0]) == 1:
            cv = cv.unsqueeze(0)
        return cv, in_len * b_mult, num_out * b_mult, in_len * b_mult

    r_i64 = row_idx.to(device=dev, dtype=torch.int64)
    c_i64 = col_idx.to(device=dev, dtype=torch.int64)
    flat_in = hidden.reshape(-1, int(hidden.shape[-1])).to(torch.float32) if (dst_slots is not None and out_seq_len is not None and hidden.ndim == 3 and dim == 1) else None
    n_src = int(flat_in.shape[0]) if flat_in is not None else in_len
    valid = (r_i64 >= 0) & (r_i64 < num_out) & (c_i64 >= 0) & (c_i64 < n_src)
    safe_r = torch.where(valid, r_i64, torch.full_like(r_i64, num_out))
    safe_c = c_i64.clamp(0, max(0, n_src - 1))
    w_raw = valid.to(torch.float32) if weights is None else torch.where(valid, weights.to(device=dev, dtype=torch.float32), 0.0)
    if normalize_weights:
        w_sum = torch.zeros(num_out + 1, dtype=torch.float32, device=dev).scatter_add_(0, safe_r, w_raw)
        eff_w = torch.where(valid, w_raw / w_sum.gather(0, safe_r).clamp(min=1e-12), 0.0)
    else:
        eff_w = w_raw

    use_mat = dense_ref or (0 < num_out <= 1024 and num_out * max(1, n_src) <= 262_144)
    if flat_in is not None and dst_slots is not None and out_seq_len is not None:
        bsz, _, width = hidden.shape
        if num_out == 0 or n_src == 0:
            merged = hidden.new_zeros((num_out, width))
        elif use_mat:
            mat = torch.zeros((num_out + 1, n_src), dtype=torch.float32, device=dev)
            mat.index_put_((safe_r, safe_c), eff_w, accumulate=True)
            merged = (mat[:num_out] @ flat_in).to(hidden.dtype)
        else:
            src_v = flat_in.index_select(0, safe_c) * eff_w[:, None]
            buf = torch.zeros((num_out + 1, width), dtype=torch.float32, device=dev).index_add(0, safe_r, src_v)
            merged = buf[:num_out].to(hidden.dtype)
        if num_out == bsz * out_seq_len:
            return merged.view(bsz, out_seq_len, width), in_len * bsz, num_out, in_len * bsz
        out_f = hidden.new_zeros((bsz * out_seq_len, width))
        if num_out > 0:
            out_f = out_f.index_copy(0, dst_slots.to(device=dev, dtype=torch.int64), merged)
        return out_f.view(bsz, out_seq_len, width), in_len * bsz, num_out, in_len * bsz

    if num_out == 0 or n_src == 0:
        es = list(hidden.shape)
        es[dim] = num_out
        return hidden.new_zeros(es), in_len * b_mult, num_out * b_mult, 0
    if use_mat and hidden.ndim in (2, 3):
        mat = torch.zeros((num_out + 1, n_src), dtype=torch.float32, device=dev)
        mat.index_put_((safe_r, safe_c), eff_w, accumulate=True)
        m_sub = mat[:num_out]
        out = (m_sub @ hidden.to(torch.float32) if hidden.ndim == 2 else torch.matmul(m_sub.unsqueeze(0), hidden.to(torch.float32))).to(hidden.dtype)
        return out, in_len * b_mult, num_out * b_mult, in_len * b_mult
    src_h = hidden.index_select(dim, safe_c).to(torch.float32)
    ws = [1] * hidden.ndim
    ws[dim] = int(eff_w.shape[0])
    buf_s = list(hidden.shape)
    buf_s[dim] = num_out + 1
    buf = torch.zeros(buf_s, dtype=torch.float32, device=dev).index_add(dim, safe_r, src_h * eff_w.view(*ws))
    slc = [slice(None)] * hidden.ndim
    slc[dim] = slice(0, num_out)
    return buf[tuple(slc)].to(hidden.dtype), in_len * b_mult, num_out * b_mult, in_len * b_mult


def _token_mix_ref(hidden: torch.Tensor, row_idx: torch.Tensor, col_idx: torch.Tensor, weights: torch.Tensor | None = None, **kwargs: Any) -> tuple[torch.Tensor, int, int, int | None]:
    return _token_mix_impl(hidden, row_idx, col_idx, weights, dense_ref=True, **kwargs)


def _token_mix_accel(hidden: torch.Tensor, row_idx: torch.Tensor, col_idx: torch.Tensor, weights: torch.Tensor | None = None, **kwargs: Any) -> tuple[torch.Tensor, int, int, int | None]:
    return _token_mix_impl(hidden, row_idx, col_idx, weights, dense_ref=False, **kwargs)


SELECT_TOKENS_OP = OpImpl(name="token_select", ref_fn=_select_ref, accel_fn=_select_accel)
LINEAR_MERGE_OP = OpImpl(name="token_merge", ref_fn=_linear_merge_ref, accel_fn=_linear_merge_accel)
TOKEN_MIX_OP = OpImpl(name="token_mix", ref_fn=_token_mix_ref, accel_fn=_token_mix_accel)
RESTORE_TOKENS_OP = OpImpl(name="token_restore", ref_fn=_restore_ref, accel_fn=_restore_accel)
COMPACT_SCATTER_OP = OpImpl(
    name="compact_bypass_scatter", ref_fn=_compact_scatter_ref, accel_fn=_compact_scatter_accel
)
SUBSET_LINEAR_OP = OpImpl(name="subset_linear", ref_fn=_subset_linear_ref, accel_fn=_subset_linear_accel)
FFN_SUBSET_OP = OpImpl(name="ffn_subset", ref_fn=_ffn_subset_ref, accel_fn=_ffn_subset_accel)
ATTN_SUBSET_OP = OpImpl(name="attn_subset", ref_fn=_attn_subset_ref, accel_fn=_attn_subset_accel)
ATTN_ROUTE_SKIP_OP = OpImpl(name="attn_route_skip", ref_fn=_attn_subset_ref, accel_fn=_attn_subset_accel)
ATTN_KEEP_KV_SKIP_OP = OpImpl(name="attn_keep_kv_skip", ref_fn=_attn_subset_ref, accel_fn=_attn_subset_accel)

__all__ = [
    "ATTN_KEEP_KV_SKIP_OP",
    "ATTN_ROUTE_SKIP_OP",
    "ATTN_SUBSET_OP",
    "COMPACT_SCATTER_OP",
    "FFN_SUBSET_OP",
    "LINEAR_MERGE_OP",
    "OpImpl",
    "RESTORE_TOKENS_OP",
    "SELECT_TOKENS_OP",
    "SUBSET_LINEAR_OP",
    "Sequence_FFN_Partitions",
    "Sequence_Attn_HeadGroups",
    "TOKEN_MIX_OP",
    "_proj_bias_rows",
]
