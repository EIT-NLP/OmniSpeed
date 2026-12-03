# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""`W4G128` linear backend (`M<=8` `int4pack_mm` + `M>8` shared-scratch GEMM + FP8 emulation).

Layer L3 (`omnispeed.compressors`): depends ONLY on `omnispeed._kernels`, `omnispeed.core`,
`omnispeed.compressors.ops`, `torch`, and stdlib (zero third-party imports).
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

import threading
from typing import Any

import torch
from torch.nn import functional as F

from omnispeed._kernels.int4 import (
    dequant_int4_accel,
    int4_mm_accel,
    warmup_int4_dequant_cuda,
)
from omnispeed.compressors.ops import OpImpl
from omnispeed.core.backend_registry import has_linear_backend, register_linear_backend
from omnispeed.core.quant_format import (
    CanonicalInt4Weight,
    convert_canonical_to_aten_int4pack,
    dequantize_canonical_int4,
    emulate_per_token_fp8_e4m3,
    slice_canonical_int4,
)
from omnispeed.core.regions import get_contiguous_span
from omnispeed.core.types import ConfigValidationError

_SHARED_DEQUANT_SCRATCH: dict[tuple[torch.device, torch.dtype, int], torch.Tensor] = {}
_SCRATCH_LOCK = threading.Lock()


def _acquire_scratch(device: torch.device, dtype: torch.dtype, rows: int, cols: int) -> torch.Tensor | None:
    """Acquire stream/thread-isolated scratch `[rows, cols]` (`None` during CUDA Graph capture!)."""
    if device.type == "cuda" and torch.cuda.is_current_stream_capturing():
        return None
    owner_id = int(torch.cuda.current_stream(device).cuda_stream) if device.type == "cuda" else threading.get_ident()
    key = (device, dtype, owner_id)
    needed = rows * cols
    with _SCRATCH_LOCK:
        cur = _SHARED_DEQUANT_SCRATCH.get(key)
        if cur is None or cur.numel() < needed:
            cur = torch.empty(needed, dtype=dtype, device=device)
            _SHARED_DEQUANT_SCRATCH[key] = cur
        return cur[:needed].view(rows, cols)


def _contig_span_bounds(sel: torch.Tensor) -> tuple[int, int] | None:
    """Zero-sync contiguous `[start, end)` bounds via CPU values or registered weakref span."""
    return get_contiguous_span(sel)


class W4G128LinearBackend:
    """Symmetric `W4G128` backend dispatching `M <= 8` to `_weight_int4pack_mm` and `M > 8` to cuBLAS."""

    def __init__(
        self,
        canon: CanonicalInt4Weight,
        *,
        scheme: str = "rtn_int4_g128",
        input_scale_inv: torch.Tensor | None = None,
        emulate_fp8: bool = False,
        int4pack_m_threshold: int = 8,
    ) -> None:
        self.canon = canon
        self._scheme = scheme
        self._input_scale_inv = input_scale_inv
        self._emulate_fp8 = bool(emulate_fp8)
        self._m_thresh = int(int4pack_m_threshold)
        self._w_packed: torch.Tensor | None = None
        self._sz: torch.Tensor | None = None
        self._n_orig: int = canon.out_features
        self._n_pad: int = canon.out_features

        if (
            canon.qweight.is_cuda
            and hasattr(torch, "_convert_weight_to_int4pack")
            and hasattr(torch, "_weight_int4pack_mm")
            and canon.group_size in (32, 64, 128, 256)
            and canon.in_features % 32 == 0
        ):
            w_p, sz_p, n_o = convert_canonical_to_aten_int4pack(canon)
            self._w_packed = w_p
            self._sz = sz_p
            self._n_orig = n_o
            self._n_pad = int(sz_p.shape[1])
        if canon.qweight.is_cuda:
            warmup_int4_dequant_cuda(canon.qweight, canon.scales, group_size=canon.group_size)

    @property
    def scheme(self) -> str:
        return self._scheme

    @property
    def in_features(self) -> int:
        return self.canon.in_features

    @property
    def out_features(self) -> int:
        return self.canon.out_features

    @property
    def group_size(self) -> int:
        return self.canon.group_size

    @property
    def supports_row_slice(self) -> bool:
        return True

    @property
    def supports_group_col_slice(self) -> bool:
        return True

    def _apply_input_scale(
        self, x: torch.Tensor, in_sel: torch.Tensor | None, x_is_compact: bool
    ) -> torch.Tensor:
        out = x
        if self._input_scale_inv is not None:
            sc = self._input_scale_inv.to(device=x.device, dtype=x.dtype)
            if in_sel is not None and x_is_compact:
                sc = sc.index_select(0, in_sel.to(device=x.device, dtype=torch.int64))
            out = out * sc
        return out

    def _maybe_fp8(self, x: torch.Tensor) -> torch.Tensor:
        return emulate_per_token_fp8_e4m3(x) if self._emulate_fp8 else x

    def _bias_sub(self, out_sel: torch.Tensor | None, dev: torch.device, dtype: torch.dtype) -> torch.Tensor | None:
        b = self.canon.bias
        if b is None:
            return None
        b_cast = b.to(device=dev, dtype=dtype)
        return b_cast.index_select(0, out_sel.to(device=dev, dtype=torch.int64)) if out_sel is not None else b_cast

    def __call__(
        self,
        x: torch.Tensor,
        *,
        in_sel: torch.Tensor | None = None,
        out_sel: torch.Tensor | None = None,
        x_is_compact: bool = False,
        prefer_ref: bool = False,
    ) -> torch.Tensor:
        dev, dt = x.device, x.dtype
        if out_sel is not None and int(out_sel.shape[0]) == 0:
            return x.new_zeros((*x.shape[:-1], 0))
        if in_sel is not None and int(in_sel.shape[0]) == 0:
            n_out = self.out_features if out_sel is None else int(out_sel.shape[0])
            b_sub = self._bias_sub(out_sel, dev, dt)
            if b_sub is None:
                return x.new_zeros((*x.shape[:-1], n_out))
            return b_sub.view(*([1] * (x.ndim - 1)), n_out).expand(*x.shape[:-1], n_out).clone()

        x_eff = self._apply_input_scale(x, in_sel, x_is_compact)
        m_rows = int(x_eff.numel() // max(1, x_eff.shape[-1]))

        # Independent `ref` path: full dequantization + explicit mask/slice `F.linear`:
        if prefer_ref:
            w_full = dequantize_canonical_int4(self.canon, dtype=dt)
            b_full = self._bias_sub(None, dev, dt)
            if in_sel is not None:
                i_idx = in_sel.to(device=dev, dtype=torch.int64)
                if x_is_compact:
                    w_full = w_full.index_select(1, i_idx)
                    x_in = self._maybe_fp8(x_eff)
                else:
                    col_m = torch.zeros(self.in_features, dtype=dt, device=dev)
                    col_m.index_fill_(0, i_idx, 1.0)
                    x_in = self._maybe_fp8(x_eff * col_m)
            else:
                x_in = self._maybe_fp8(x_eff)
            y = F.linear(x_in, w_full, b_full)
            return y.index_select(-1, out_sel.to(device=dev, dtype=torch.int64)) if out_sel is not None else y

        # Fast path 1: Small-M (`0 < M <= m_thresh`) hardware `_weight_int4pack_mm` (supports full & row/col subsets!):
        if (
            self._w_packed is not None
            and self._sz is not None
            and x_eff.is_cuda
            and dt == torch.bfloat16
            and 0 < m_rows <= self._m_thresh
            and not torch.is_grad_enabled()
        ):
            if in_sel is None:
                x_2d = self._maybe_fp8(x_eff).reshape(m_rows, self.in_features).contiguous()
            else:
                i_idx = in_sel.to(device=dev, dtype=torch.int64)
                if x_is_compact:
                    x_2d = x_eff.new_zeros((m_rows, self.in_features))
                    x_2d.index_copy_(1, i_idx, self._maybe_fp8(x_eff).reshape(m_rows, -1))
                else:
                    col_m = x_eff.new_zeros(self.in_features)
                    col_m.index_fill_(0, i_idx, 1.0)
                    x_2d = self._maybe_fp8(x_eff.reshape(m_rows, self.in_features) * col_m).contiguous()
            y_2d = int4_mm_accel(
                x_2d, self._w_packed, self._sz, group_size=self.group_size, n_orig=self._n_orig
            )
            if out_sel is not None:
                o_idx = out_sel.to(device=dev, dtype=torch.int64)
                y_2d = y_2d.index_select(1, o_idx)
            b_sub_m = self._bias_sub(out_sel, dev, dt)
            if b_sub_m is not None:
                y_2d = y_2d + b_sub_m
            n_final = self.out_features if out_sel is None else int(y_2d.shape[1])
            return y_2d.view(*x_eff.shape[:-1], n_final)

        # Fast path 1b: Full projection (`M > m_thresh` Prefill) via fused Inductor dequant + cuBLAS:
        is_cap = x_eff.is_cuda and torch.cuda.is_current_stream_capturing()
        use_compiled_cuda = x_eff.is_cuda and not is_cap
        if in_sel is None and out_sel is None:
            buf = None if (torch.is_grad_enabled() or use_compiled_cuda or is_cap) else _acquire_scratch(dev, dt, self.out_features, self.in_features)
            w_deq = dequant_int4_accel(
                self.canon.qweight, self.canon.scales, group_size=self.canon.group_size, dtype=dt, out_buf=buf
            )
            return F.linear(self._maybe_fp8(x_eff), w_deq, self._bias_sub(None, dev, dt))

        # Fast path 2: Row-sliced and/or column-sliced `CanonicalInt4Weight` (`M > m_thresh` Prefill):
        canon_sub = slice_canonical_int4(self.canon, row_sel=out_sel) if out_sel is not None else self.canon
        b_sub = self._bias_sub(out_sel, dev, dt)
        if in_sel is None:
            buf = None if (torch.is_grad_enabled() or use_compiled_cuda or is_cap) else _acquire_scratch(dev, dt, canon_sub.out_features, canon_sub.in_features)
            w_sub = dequant_int4_accel(
                canon_sub.qweight, canon_sub.scales, group_size=canon_sub.group_size, dtype=dt, out_buf=buf
            )
            return F.linear(self._maybe_fp8(x_eff), w_sub, b_sub)

        # Column subset: slice ONLY enclosing `group_size` blocks before bitwise unpack!
        i_idx = in_sel.to(device=dev, dtype=torch.int64)
        x_sub = self._maybe_fp8(x_eff if x_is_compact else x_eff.index_select(-1, i_idx))
        grp = canon_sub.group_size
        span = _contig_span_bounds(in_sel)
        if span is not None:
            c0, c1 = span
            g0 = c0 // grp
            g1 = (c1 + grp - 1) // grp
            grp_idx = torch.arange(g0, g1, device=dev, dtype=torch.int64)
            canon_grp = slice_canonical_int4(canon_sub, group_sel=grp_idx)
            buf = None if (torch.is_grad_enabled() or use_compiled_cuda or is_cap) else _acquire_scratch(dev, dt, canon_grp.out_features, canon_grp.in_features)
            w_grp = dequant_int4_accel(
                canon_grp.qweight, canon_grp.scales, group_size=canon_grp.group_size, dtype=dt, out_buf=buf
            )
            pad_l = c0 - g0 * grp
            w_exact = w_grp[:, pad_l : pad_l + (c1 - c0)]
            return F.linear(x_sub, w_exact, b_sub)

        buf = None if (torch.is_grad_enabled() or use_compiled_cuda or is_cap) else _acquire_scratch(dev, dt, canon_sub.out_features, canon_sub.in_features)
        w_rows = dequant_int4_accel(
            canon_sub.qweight, canon_sub.scales, group_size=canon_sub.group_size, dtype=dt, out_buf=buf
        )
        return F.linear(x_sub, w_rows.index_select(1, i_idx), b_sub)


def _w4_linear_ref(
    x: torch.Tensor,
    backend: W4G128LinearBackend,
    *,
    in_sel: torch.Tensor | None = None,
    out_sel: torch.Tensor | None = None,
    x_is_compact: bool = False,
) -> tuple[torch.Tensor, int, int, int | None]:
    n_tok = int(x.numel() // max(1, x.shape[-1]))
    out = backend(x, in_sel=in_sel, out_sel=out_sel, x_is_compact=x_is_compact, prefer_ref=True)
    return out, n_tok, n_tok, n_tok


def _w4_linear_accel(
    x: torch.Tensor,
    backend: W4G128LinearBackend,
    *,
    in_sel: torch.Tensor | None = None,
    out_sel: torch.Tensor | None = None,
    x_is_compact: bool = False,
) -> tuple[torch.Tensor, int, int, int | None]:
    n_tok = int(x.numel() // max(1, x.shape[-1]))
    out = backend(x, in_sel=in_sel, out_sel=out_sel, x_is_compact=x_is_compact, prefer_ref=False)
    return out, n_tok, n_tok, n_tok


W4G128_LINEAR_OP = OpImpl(name="w4g128_linear", ref_fn=_w4_linear_ref, accel_fn=_w4_linear_accel)


def _make_w4g128_backend(
    canon: CanonicalInt4Weight,
    *,
    scheme: str = "rtn_int4_g128",
    input_scale_inv: torch.Tensor | None = None,
    emulate_fp8: bool = False,
    **kwargs: Any,
) -> W4G128LinearBackend:
    if canon.group_size <= 0:
        raise ConfigValidationError(f"Invalid group_size={canon.group_size}.")
    return W4G128LinearBackend(
        canon,
        scheme=scheme,
        input_scale_inv=input_scale_inv,
        emulate_fp8=emulate_fp8,
        int4pack_m_threshold=int(kwargs.get("int4pack_m_threshold", 8)),
    )


def _register_builtin_w4_scheme(scheme_alias: str) -> None:
    def _factory(canon: CanonicalInt4Weight, **kw: Any) -> W4G128LinearBackend:
        popped_em = bool(kw.pop("emulate_fp8", False))
        em = (scheme_alias == "emulate_humming_afp8") or popped_em
        return _make_w4g128_backend(canon, scheme=scheme_alias, emulate_fp8=em, **kw)

    register_linear_backend(scheme_alias, _factory)


_BUILTIN_W4_SCHEMES: tuple[str, ...] = (
    "rtn_int4_g128",
    "rtn",
    "awq_lite",
    "awq_int4_g128",
    "emulate_humming_afp8",
)


def ensure_builtin_w4_backends() -> None:
    """Idempotently register built-in W4G128 linear backends into `core.backend_registry`."""
    for scheme_alias in _BUILTIN_W4_SCHEMES:
        if not has_linear_backend(scheme_alias):
            _register_builtin_w4_scheme(scheme_alias)


__all__ = [
    "W4G128LinearBackend",
    "W4G128_LINEAR_OP",
    "ensure_builtin_w4_backends",
]
