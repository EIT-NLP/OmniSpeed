# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""L0 symmetric `W4G128` weight packing, bitwise unpack, `int4pack` conversion, & matmul kernels.

Layer L0 (`omnispeed._kernels`): STRICTLY ZERO `omnispeed.*` imports!
Depends ONLY on Python standard library and `torch`.
Exposes paired `*_ref` and `*_accel` kernels (`dequant_int4_ref` / `dequant_int4_accel`,
`int4_mm_ref` / `int4_mm_accel`) for independent Kernel-RSI parity and throughput evaluation.

Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from typing import Any

import torch
from torch.nn import functional as F

_COMPILED_DEQUANT_BY_GRP: dict[int, Any] = {}
_COMPILED_DEQUANT_WARMED: set[tuple[int, torch.device, torch.dtype]] = set()


def pack_symmetric_int4_ref(
    weight: torch.Tensor,
    *,
    group_size: int = 128,
    col_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode 2D `[N, K]` float weight into `(qweight: int32[N, K // 8], scales: bf16[N, K // G])`."""
    out_f, in_f = int(weight.shape[0]), int(weight.shape[1])
    dev = weight.device
    w_f32 = weight.detach().to(torch.float32)
    if col_scale is not None:
        w_f32 = w_f32 * col_scale.to(device=dev, dtype=torch.float32).view(1, in_f)
    w_grp = w_f32.view(out_f, in_f // group_size, group_size)
    scales = (w_grp.abs().amax(dim=-1) / 7.0).clamp(min=1e-8).to(torch.bfloat16)
    q_sym = torch.round(w_grp / scales.to(torch.float32).unsqueeze(-1)).clamp(-7, 7).to(torch.int32)
    u4 = (q_sym + 8).view(out_f, in_f // 8, 8)
    shifts = (torch.arange(8, device=dev, dtype=torch.int32) * 4).view(1, 1, 8)
    qweight = ((u4 & 0xF) << shifts).sum(dim=-1, dtype=torch.int32)
    return qweight.contiguous(), scales.contiguous()


def _dequant_u8_impl(u8: torch.Tensor, scales_dt: torch.Tensor, half_g: int) -> torch.Tensor:
    u_g = u8.view(u8.shape[0], scales_dt.shape[1], half_g)
    s_g = scales_dt.unsqueeze(-1)
    lo = ((u_g & 0x0F).to(scales_dt.dtype) - 8.0) * s_g
    hi = ((u_g >> 4).to(scales_dt.dtype) - 8.0) * s_g
    return torch.stack((lo, hi), dim=-1).flatten(1)


def _get_compiled_dequant_u8(grp: int) -> Any:
    fn = _COMPILED_DEQUANT_BY_GRP.get(grp)
    if fn is None:
        half_g = grp // 2

        def _specialized(u8: torch.Tensor, scales_dt: torch.Tensor) -> torch.Tensor:
            return _dequant_u8_impl(u8, scales_dt, half_g)

        try:
            fn = torch.compile(_specialized, dynamic=True)
        except Exception:
            fn = _specialized
        _COMPILED_DEQUANT_BY_GRP[grp] = fn
    return fn


def warmup_int4_dequant_cuda(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    *,
    group_size: int = 128,
    dtype: torch.dtype = torch.bfloat16,
) -> None:
    """Warm up the dynamic Inductor INT4 unpack kernel during preparation (outside `sync_debug_mode`)."""
    dev = qweight.device
    wkey = (group_size, dev, dtype)
    if wkey in _COMPILED_DEQUANT_WARMED or not qweight.is_cuda:
        return
    try:
        fn = _get_compiled_dequant_u8(group_size)
        r = min(4, int(qweight.shape[0]))
        u8_s = qweight[:r].contiguous().view(torch.uint8)
        sc_s = scales[:r].to(dtype)
        _ = fn(u8_s, sc_s)
        with torch.inference_mode():
            _ = fn(u8_s.clone(), sc_s.clone())
        _COMPILED_DEQUANT_WARMED.add(wkey)
    except Exception:
        pass


def dequant_int4_ref(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    *,
    group_size: int = 128,
    dtype: torch.dtype = torch.bfloat16,
    out_buf: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pure-PyTorch bitwise unpack of canonical `int32[N, K // 8]` + `scales[N, K // G]` into `[N, K]`."""
    dev = qweight.device
    n_out = int(qweight.shape[0])
    k_in = int(qweight.shape[1]) * 8
    u8 = qweight.contiguous().view(torch.uint8)
    sc_dt = scales if scales.dtype == dtype else scales.to(dtype)
    if out_buf is not None and tuple(out_buf.shape) == (n_out, k_in) and out_buf.device == dev and out_buf.dtype == dtype:
        pair = out_buf.view(n_out, k_in // 2, 2)
        pair[..., 0] = (u8 & 0x0F).view(torch.int8)
        pair[..., 1] = (u8 >> 4).view(torch.int8)
        out_buf.sub_(8.0)
        out_buf.view(n_out, k_in // group_size, group_size).mul_(sc_dt.unsqueeze(-1))
        return out_buf
    return _dequant_u8_impl(u8, sc_dt, group_size // 2)


def dequant_int4_accel(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    *,
    group_size: int = 128,
    dtype: torch.dtype = torch.bfloat16,
    out_buf: torch.Tensor | None = None,
) -> torch.Tensor:
    """Accelerated INT4 unpack (Inductor-fused on CUDA non-capturing streams, pure-PyTorch fallback elsewhere)."""
    if (
        out_buf is None
        and qweight.is_cuda
        and not torch.cuda.is_current_stream_capturing()
        and not torch.compiler.is_compiling()
    ):
        u8 = qweight.contiguous().view(torch.uint8)
        sc_dt = scales if scales.dtype == dtype else scales.to(dtype)
        fn = _get_compiled_dequant_u8(group_size)
        return fn(u8, sc_dt)
    return dequant_int4_ref(qweight, scales, group_size=group_size, dtype=dtype, out_buf=out_buf)


def convert_to_aten_int4pack(
    qweight: torch.Tensor,
    scales: torch.Tensor,
    *,
    out_features: int,
    in_features: int,
    group_size: int = 128,
    inner_k_tiles: int = 8,
) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Convert canonical `(qweight, scales)` into `torch._weight_int4pack_mm` format `(w_pack, scale_and_zeros, n_orig)`."""
    dev = qweight.device
    n_pad = ((out_features + 7) // 8) * 8

    b_shifts = (torch.arange(4, device=dev, dtype=torch.int32) * 8).view(1, 1, 4)
    raw_u8 = ((qweight.unsqueeze(-1) >> b_shifts) & 0xFF).to(torch.uint8).view(out_features, in_features // 2)
    u8_swapped = ((raw_u8 & 0x0F) << 4) | ((raw_u8 >> 4) & 0x0F)

    sc_bf16 = scales.to(device=dev, dtype=torch.bfloat16)
    if n_pad > out_features:
        pad_rows = n_pad - out_features
        u8_swapped = torch.cat(
            [u8_swapped, torch.full((pad_rows, in_features // 2), 0x88, dtype=torch.uint8, device=dev)], dim=0
        )
        sc_bf16 = torch.cat(
            [sc_bf16, torch.zeros((pad_rows, in_features // group_size), dtype=torch.bfloat16, device=dev)], dim=0
        )

    w_packed = torch._convert_weight_to_int4pack(u8_swapped.contiguous(), inner_k_tiles)
    sz = torch.zeros((in_features // group_size, n_pad, 2), dtype=torch.bfloat16, device=dev)
    sz[:, :, 0] = sc_bf16.transpose(0, 1)
    return w_packed, sz.contiguous(), out_features


def int4_mm_ref(
    x_2d: torch.Tensor,
    qweight: torch.Tensor,
    scales: torch.Tensor,
    *,
    group_size: int = 128,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Reference INT4 linear matmul via pure-PyTorch bitwise unpack + `F.linear`."""
    w_deq = dequant_int4_ref(qweight, scales, group_size=group_size, dtype=x_2d.dtype)
    b_cast = bias.to(device=x_2d.device, dtype=x_2d.dtype) if bias is not None else None
    return F.linear(x_2d, w_deq, b_cast)


def int4_mm_accel(
    x_2d: torch.Tensor,
    w_int4pack: torch.Tensor,
    scale_and_zeros: torch.Tensor,
    *,
    group_size: int = 128,
    n_orig: int | None = None,
    bias: torch.Tensor | None = None,
) -> torch.Tensor:
    """Hardware-accelerated small-M INT4 matmul via `torch._weight_int4pack_mm`."""
    y_2d = torch._weight_int4pack_mm(x_2d, w_int4pack, group_size, scale_and_zeros)
    if n_orig is not None and int(y_2d.shape[1]) > n_orig:
        y_2d = y_2d[:, :n_orig]
    if bias is not None:
        y_2d = y_2d + bias.to(device=y_2d.device, dtype=y_2d.dtype)
    return y_2d


def emulate_per_token_fp8_e4m3_ref(x: torch.Tensor) -> torch.Tensor:
    """Dynamic per-token `FP8 E4M3FN` quantize-dequantize simulation."""
    orig_dtype = x.dtype
    x_f32 = x.to(torch.float32)
    fp8_max = float(torch.finfo(torch.float8_e4m3fn).max)
    token_scale = (x_f32.abs().amax(dim=-1, keepdim=True) / fp8_max).clamp(min=1e-12)
    q_fp8 = (x_f32 / token_scale).clamp(-fp8_max, fp8_max).to(torch.float8_e4m3fn)
    return (q_fp8.to(torch.float32) * token_scale).to(orig_dtype)


__all__ = [
    "convert_to_aten_int4pack",
    "dequant_int4_accel",
    "dequant_int4_ref",
    "emulate_per_token_fp8_e4m3_ref",
    "int4_mm_accel",
    "int4_mm_ref",
    "pack_symmetric_int4_ref",
    "warmup_int4_dequant_cuda",
]
