# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Canonical symmetric `W4G128` packing, nibble-order conversion, fusion concat, and FP8 emulation.

Layer L1 (`omnispeed.core`): depends ONLY on L0 (`omnispeed._kernels`), stdlib, and `torch`.
Pure format & validation layer (zero global `torch.compile` caches or CUDA warmup side-effects).
Strictly aligned with the collaborator Humming `WINT4 + AFP8` specification (§3.1 & §3.3)
and A800 (`SM80`) `torch._convert_weight_to_int4pack` bit-exact layout.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import torch

from omnispeed._kernels.int4 import (
    convert_to_aten_int4pack,
    dequant_int4_ref,
    emulate_per_token_fp8_e4m3_ref,
    pack_symmetric_int4_ref,
)
from omnispeed.core.types import BackendCapabilityError, ConfigValidationError


@dataclass(frozen=True, eq=False)
class CanonicalInt4Weight:
    """Canonical Humming-compatible symmetric INT4 grouped weight representation.

    - `qweight`: `torch.int32[N, K // 8]`, packing 8 unsigned codes `c = q_sym + 8` (`q_sym in [-7, 7]`,
      zero maps to `8`) from low bits (`0..3`) to high bits (`28..31`).
    - `scales`: `torch.bfloat16[N, K // group_size]`.
    - `bias`: optional floating-point `[N]` tensor.
    """

    qweight: torch.Tensor
    scales: torch.Tensor
    bias: torch.Tensor | None
    out_features: int
    in_features: int
    group_size: int = 128


def quantize_symmetric_int4_g128(
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    group_size: int = 128,
    col_scale: torch.Tensor | None = None,
) -> CanonicalInt4Weight:
    """Encode 2D `[N, K]` floating-point weight into Humming-compatible `CanonicalInt4Weight`."""
    if weight.ndim != 2 or not weight.is_floating_point():
        raise ConfigValidationError(f"Expected 2D floating-point weight, got shape={tuple(weight.shape)}, dtype={weight.dtype}.")
    out_f, in_f = int(weight.shape[0]), int(weight.shape[1])
    if group_size <= 0 or group_size % 8 != 0 or in_f % group_size != 0:
        raise ConfigValidationError(
            f"Symmetric INT4 requires in_features={in_f} divisible by group_size={group_size} (multiple of 8)."
        )
    qweight, scales = pack_symmetric_int4_ref(weight, group_size=group_size, col_scale=col_scale)
    b_clean = bias.detach().clone() if isinstance(bias, torch.Tensor) else None
    return CanonicalInt4Weight(
        qweight=qweight,
        scales=scales,
        bias=b_clean,
        out_features=out_f,
        in_features=in_f,
        group_size=group_size,
    )


def dequantize_canonical_int4(
    canon: CanonicalInt4Weight,
    *,
    dtype: torch.dtype = torch.bfloat16,
    out_buf: torch.Tensor | None = None,
) -> torch.Tensor:
    """Bitwise unpack `CanonicalInt4Weight` into `[N, K]` via pure L0 `dequant_int4_ref`."""
    return dequant_int4_ref(
        canon.qweight,
        canon.scales,
        group_size=canon.group_size,
        dtype=dtype,
        out_buf=out_buf,
    )


def concat_canonical_int4(
    parts: Sequence[CanonicalInt4Weight],
    *,
    interleave_block: int = 0,
) -> CanonicalInt4Weight:
    """Concatenate `Q/K/V` or `gate/up` canonical INT4 weights along output dim `N` BEFORE device transform."""
    if not parts:
        raise ConfigValidationError("concat_canonical_int4 requires at least one part.")
    k_in = parts[0].in_features
    grp = parts[0].group_size
    for p in parts[1:]:
        if p.in_features != k_in or p.group_size != grp:
            raise ConfigValidationError("All fused projections must share identical in_features and group_size.")

    if interleave_block > 0:
        if len(parts) != 2 or parts[0].out_features != parts[1].out_features or parts[0].out_features % interleave_block != 0:
            raise ConfigValidationError("Block-interleaved fusion requires 2 equal-width projections divisible by interleave_block.")
        n_blk = parts[0].out_features // interleave_block
        qw = torch.stack(
            [parts[0].qweight.view(n_blk, interleave_block, -1), parts[1].qweight.view(n_blk, interleave_block, -1)],
            dim=1,
        ).reshape(2 * parts[0].out_features, -1).contiguous()
        sc = torch.stack(
            [parts[0].scales.view(n_blk, interleave_block, -1), parts[1].scales.view(n_blk, interleave_block, -1)],
            dim=1,
        ).reshape(2 * parts[0].out_features, -1).contiguous()
        has_any_bias = any(p.bias is not None for p in parts)
        if has_any_bias:
            b0 = parts[0].bias if parts[0].bias is not None else torch.zeros(parts[0].out_features, dtype=torch.bfloat16, device=qw.device)
            b1 = parts[1].bias if parts[1].bias is not None else torch.zeros(parts[1].out_features, dtype=b0.dtype, device=qw.device)
            b_cat: torch.Tensor | None = torch.stack([b0.view(n_blk, interleave_block), b1.view(n_blk, interleave_block)], dim=1).reshape(-1).contiguous()
        else:
            b_cat = None
        return CanonicalInt4Weight(qw, sc, b_cat, 2 * parts[0].out_features, k_in, grp)

    qw = torch.cat([p.qweight for p in parts], dim=0).contiguous()
    sc = torch.cat([p.scales for p in parts], dim=0).contiguous()
    if any(p.bias is not None for p in parts):
        ref_b = next(p.bias for p in parts if p.bias is not None)
        assert ref_b is not None
        b_list = [
            p.bias.to(device=qw.device, dtype=ref_b.dtype)
            if p.bias is not None
            else torch.zeros(p.out_features, device=qw.device, dtype=ref_b.dtype)
            for p in parts
        ]
        b_cat = torch.cat(b_list, dim=0).contiguous()
    else:
        b_cat = None
    return CanonicalInt4Weight(qw, sc, b_cat, sum(p.out_features for p in parts), k_in, grp)


def slice_canonical_int4(
    canon: CanonicalInt4Weight,
    *,
    row_sel: torch.Tensor | None = None,
    group_sel: torch.Tensor | None = None,
) -> CanonicalInt4Weight:
    """Slice canonical INT4 weight along output rows (`dim 0`) and/or complete `group_size` K-blocks (`dim 1`)."""
    qw, sc, bias = canon.qweight, canon.scales, canon.bias
    dev = qw.device
    n_out, k_in, grp = canon.out_features, canon.in_features, canon.group_size
    if row_sel is not None:
        r_idx = row_sel.to(device=dev, dtype=torch.int64)
        qw = qw.index_select(0, r_idx).contiguous()
        sc = sc.index_select(0, r_idx).contiguous()
        if bias is not None:
            bias = bias.index_select(0, r_idx.to(bias.device)).contiguous()
        n_out = int(r_idx.shape[0])
    if group_sel is not None:
        g_idx = group_sel.to(device=dev, dtype=torch.int64)
        words_per_grp = grp // 8
        sc = sc.index_select(1, g_idx).contiguous()
        qw = qw.view(n_out, k_in // grp, words_per_grp).index_select(1, g_idx).reshape(n_out, -1).contiguous()
        k_in = int(g_idx.shape[0]) * grp
    return CanonicalInt4Weight(qw, sc, bias, n_out, k_in, grp)


def convert_canonical_to_aten_int4pack(
    canon: CanonicalInt4Weight,
    *,
    inner_k_tiles: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Convert `CanonicalInt4Weight` to `torch._weight_int4pack_mm` format (`(w_int4pack, scale_and_zeros, padded_n)`)."""
    if not hasattr(torch, "_convert_weight_to_int4pack"):
        raise BackendCapabilityError("PyTorch build does not provide `torch._convert_weight_to_int4pack`.")
    if canon.group_size not in (32, 64, 128, 256):
        raise BackendCapabilityError(f"aten int4pack requires group_size in (32,64,128,256), got {canon.group_size}.")
    k_align = inner_k_tiles * 16
    if canon.in_features % k_align != 0:
        if canon.in_features % 32 == 0:
            inner_k_tiles = 2
        else:
            raise BackendCapabilityError(
                f"aten int4pack requires in_features={canon.in_features} divisible by 32."
            )
    return convert_to_aten_int4pack(
        canon.qweight,
        canon.scales,
        out_features=canon.out_features,
        in_features=canon.in_features,
        group_size=canon.group_size,
        inner_k_tiles=inner_k_tiles,
    )


def emulate_per_token_fp8_e4m3(x: torch.Tensor) -> torch.Tensor:
    """Dynamic per-token `FP8 E4M3FN` quantize-dequantize simulation (runs on SM80+ for Humming parity checks)."""
    return emulate_per_token_fp8_e4m3_ref(x)


__all__ = [
    "CanonicalInt4Weight",
    "concat_canonical_int4",
    "convert_canonical_to_aten_int4pack",
    "dequantize_canonical_int4",
    "emulate_per_token_fp8_e4m3",
    "quantize_symmetric_int4_g128",
    "slice_canonical_int4",
]
