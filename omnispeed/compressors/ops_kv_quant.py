# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Unified-Boundary KIVI KV-4bit Decode Attention `OpImpl` (`ref_fn` + L0 Triton `accel_fn` dispatch).

Layer L3 (`omnispeed.compressors`): depends ONLY on L0 (`omnispeed._kernels`), L1 (`omnispeed.core`),
`torch`, and stdlib. Strictly zero `triton` imports and zero `._private` attribute accesses.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

import torch

from omnispeed._kernels.kv4 import (
    is_triton_kv4_available,
    kv4_decode_attn_accel,
    kv4_decode_attn_ref as _kv4_decode_attn_ref_tensor,
)
from omnispeed.compressors.ops import OpImpl
from omnispeed.core._kv_quant_cache import KV4LayerBuffer


def kv4_decode_attn_ref(
    q_bhsd: torch.Tensor,
    buf: KV4LayerBuffer,
    *,
    scaling: float,
    max_len: int,
) -> tuple[torch.Tensor, int, int, int]:
    """Exact pure-PyTorch FP32-accumulated reference Decode attention over `KV4LayerBuffer` (`[B, H_q, 1, D]`)."""
    bsz, _, q_len, _ = q_bhsd.shape
    out = _kv4_decode_attn_ref_tensor(q_bhsd, buf, scaling=scaling, max_len=max_len)
    return out, bsz * max_len, bsz * q_len, bsz * max_len


def _kv4_supports(
    q_bhsd: torch.Tensor,
    buf: KV4LayerBuffer,
    *,
    scaling: float,
    max_len: int,
) -> bool:
    del scaling, max_len
    if not q_bhsd.is_cuda or q_bhsd.ndim != 4:
        return False
    _, h_q, q_len, head_dim = q_bhsd.shape
    h_kv = buf.num_kv_heads
    if q_len != 1 or head_dim < 32 or (head_dim & (head_dim - 1)) != 0 or (h_q % h_kv) != 0:
        return False
    return is_triton_kv4_available()


def kv4_decode_attn_accel_dispatch(
    q_bhsd: torch.Tensor,
    buf: KV4LayerBuffer,
    *,
    scaling: float,
    max_len: int,
) -> tuple[torch.Tensor, int, int, int]:
    """Dispatch to L0 Triton `kv4_decode_attn_accel` on CUDA, else pure-PyTorch `ref`."""
    bsz, _, q_len, _ = q_bhsd.shape
    if q_bhsd.is_cuda:
        out = kv4_decode_attn_accel(q_bhsd, buf, scaling=scaling)
        if out is not None:
            return out, bsz * max_len, bsz * q_len, bsz * max_len
    return kv4_decode_attn_ref(q_bhsd, buf, scaling=scaling, max_len=max_len)


KV4_DECODE_ATTN_OP = OpImpl(
    name="kv4_decode_attn",
    ref_fn=kv4_decode_attn_ref,
    accel_fn=kv4_decode_attn_accel_dispatch,
    supports=_kv4_supports,
)

__all__ = [
    "KV4_DECODE_ATTN_OP",
    "kv4_decode_attn_accel_dispatch",
    "kv4_decode_attn_ref",
]
