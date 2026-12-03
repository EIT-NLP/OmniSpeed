# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Zero-sync FP32 cross-modal token compression primitives for Omni-Modal LLMs.

Layer L3 (`omnispeed.compressors`): framework-free `torch` + Python stdlib only.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from typing import Literal

import torch
from torch import Tensor
from torch.nn import functional as F

__all__ = ["cross_modal_cosine", "temporal_linear_cka"]


def cross_modal_cosine(
    x_primary: Tensor,
    x_guide: Tensor,
    *,
    reduce: Literal["max", "mean", "top_k"] = "max",
    top_k: int = 4,
    valid_primary: Tensor | None = None,
    valid_guide: Tensor | None = None,
    chunk_size: int = 1024,
) -> Tensor:
    """Compute chunked FP32 cosine affinity of `x_primary [N_p, D]` against `x_guide [N_g, D]`.

    Zero-sync and NaN-safe: invalid slots are zeroed prior to L2 normalization,
    chunking avoids materializing an `O(N_p * N_g)` similarity matrix, and empty
    or all-invalid guide streams return finite zeros of shape `[N_p]`.
    """
    if x_primary.ndim != 2 or x_guide.ndim != 2:
        raise ValueError(
            f"cross_modal_cosine expects 2D tensors [N_p, D] and [N_g, D], "
            f"got {tuple(x_primary.shape)} and {tuple(x_guide.shape)}."
        )
    if x_primary.shape[-1] != x_guide.shape[-1]:
        raise ValueError(
            f"cross_modal_cosine feature dimension mismatch: {x_primary.shape[-1]} != {x_guide.shape[-1]}."
        )
    if reduce not in ("max", "mean", "top_k"):
        raise ValueError(f"Unsupported cross_modal_cosine reduce={reduce!r}; expected 'max', 'mean', or 'top_k'.")
    if top_k < 1 or chunk_size < 1:
        raise ValueError(f"top_k and chunk_size must be >= 1, got top_k={top_k}, chunk_size={chunk_size}.")

    dev = x_primary.device
    n_p, n_g = int(x_primary.shape[0]), int(x_guide.shape[0])
    if n_p == 0:
        return torch.empty((0,), dtype=torch.float32, device=dev)
    if n_g == 0 or int(x_primary.shape[-1]) == 0:
        return torch.zeros((n_p,), dtype=torch.float32, device=dev)

    vp = (
        torch.ones(n_p, dtype=torch.bool, device=dev)
        if valid_primary is None
        else valid_primary.to(device=dev, dtype=torch.bool).reshape(n_p)
    )
    vg = (
        torch.ones(n_g, dtype=torch.bool, device=dev)
        if valid_guide is None
        else valid_guide.to(device=dev, dtype=torch.bool).reshape(n_g)
    )

    fp = F.normalize(torch.where(vp[:, None], x_primary.float(), 0.0), dim=-1)
    fg = F.normalize(torch.where(vg[:, None], x_guide.to(device=dev).float(), 0.0), dim=-1)
    has_guide = vg.any()
    g_cnt = vg.float().sum().clamp_min(1.0)
    k_eff = min(int(top_k), n_g)

    parts: list[Tensor] = []
    for start in range(0, n_p, chunk_size):
        end = min(start + chunk_size, n_p)
        sim = fp[start:end] @ fg.t()
        active_p = vp[start:end] & has_guide
        if reduce == "max":
            val = sim.masked_fill(~vg[None, :], -torch.inf).amax(dim=-1)
        elif reduce == "mean":
            val = torch.where(vg[None, :], sim, 0.0).sum(dim=-1) / g_cnt
        else:
            masked_sim = sim.masked_fill(~vg[None, :], -torch.inf)
            top_vals = torch.topk(masked_sim, k=k_eff, dim=-1, largest=True, sorted=False).values
            top_ok = torch.isfinite(top_vals)
            k_cnt = top_ok.float().sum(dim=-1).clamp_min(1.0)
            val = torch.where(top_ok, top_vals, 0.0).sum(dim=-1) / k_cnt
        parts.append(torch.where(active_p, val, 0.0))
    return torch.cat(parts, dim=0)


def _pool_temporal_bins(
    x: Tensor,
    num_bins: int,
    valid: Tensor | None,
) -> tuple[Tensor, Tensor]:
    """Deterministically mean-pool `[N, D]` into `[num_bins, D]` uniform temporal bins (zero-sync)."""
    dev = x.device
    n, d = int(x.shape[0]), int(x.shape[1])
    t = int(num_bins)
    if n == 0 or d == 0:
        return torch.zeros((t, d), dtype=torch.float32, device=dev), torch.zeros((), dtype=torch.bool, device=dev)

    if valid is None:
        v = torch.ones(n, dtype=torch.bool, device=dev)
        rank = torch.arange(n, dtype=torch.int64, device=dev)
        n_valid = torch.full((), n, dtype=torch.int64, device=dev)
    else:
        v = valid.to(device=dev, dtype=torch.bool).reshape(n)
        rank = (v.long().cumsum(0) - 1).clamp_min(0)
        n_valid = v.long().sum().clamp_min(1)

    has_any = v.any()
    x_clean = torch.where(v[:, None], x.float(), 0.0)
    bin_id = (rank * t // n_valid).clamp(0, t - 1)
    safe_bin = torch.where(v, bin_id, torch.zeros_like(bin_id))

    counts = torch.zeros(t, dtype=torch.float32, device=dev)
    counts.scatter_add_(0, safe_bin, v.float())
    sums = torch.zeros((t, d), dtype=torch.float32, device=dev)
    sums.index_add_(0, safe_bin, x_clean)
    pooled = sums / counts.clamp_min(1.0)[:, None]

    # When n_valid < num_bins, forward-fill empty bins from the nearest prior occupied bin so
    # constant streams keep exact zero variance across all bins instead of zero-hole artifacts.
    bin_pos = torch.arange(t, dtype=torch.int64, device=dev)
    occ = counts > 0.0
    last_occ = torch.where(occ, bin_pos, torch.zeros_like(bin_pos)).cummax(0).values
    pooled = torch.where(occ[:, None], pooled, pooled[last_occ])
    return pooled, has_any


def temporal_linear_cka(
    x_a: Tensor,
    x_b: Tensor,
    *,
    num_bins: int = 8,
    valid_a: Tensor | None = None,
    valid_b: Tensor | None = None,
    eps: float = 1e-8,
) -> Tensor:
    """Compute aligned-bin Linear CKA between variable-length streams `[N_a, D_a]` and `[N_b, D_b]`.

    Supports `D_a != D_b` via the exact dual `T x T` Gram formulation
    `||A^T B||_F^2 / (sqrt(||A^T A||_F^2 * ||B^T B||_F^2) + eps)` with scale-invariant
    zero-variance guards. Always returns a finite scalar FP32 tensor in `[0.0, 1.0]`.
    """
    if x_a.ndim != 2 or x_b.ndim != 2:
        raise ValueError(
            f"temporal_linear_cka expects 2D tensors [N_a, D_a] and [N_b, D_b], "
            f"got {tuple(x_a.shape)} and {tuple(x_b.shape)}."
        )
    if num_bins < 1 or eps <= 0.0:
        raise ValueError(f"num_bins must be >= 1 and eps > 0, got num_bins={num_bins}, eps={eps}.")

    dev = x_a.device
    zero = torch.zeros((), dtype=torch.float32, device=dev)
    if num_bins < 2 or x_a.shape[0] == 0 or x_b.shape[0] == 0 or x_a.shape[1] == 0 or x_b.shape[1] == 0:
        return zero

    xb_dev = x_b.to(device=dev)
    mat_a, has_a = _pool_temporal_bins(x_a, num_bins, valid_a)
    mat_b, has_b = _pool_temporal_bins(xb_dev, num_bins, valid_b)

    a_c = mat_a - mat_a.mean(dim=0, keepdim=True)
    b_c = mat_b - mat_b.mean(dim=0, keepdim=True)

    norm_a = torch.linalg.vector_norm(a_c)
    norm_b = torch.linalg.vector_norm(b_c)
    scale_a = torch.linalg.vector_norm(mat_a)
    scale_b = torch.linalg.vector_norm(mat_b)

    has_var_a = (norm_a > eps) & (norm_a > (1e-6 * scale_a))
    has_var_b = (norm_b > eps) & (norm_b > (1e-6 * scale_b))

    a_n = a_c / norm_a.clamp_min(eps)
    b_n = b_c / norm_b.clamp_min(eps)
    gram_a = a_n @ a_n.t()
    gram_b = b_n @ b_n.t()

    hsic_ab = (gram_a * gram_b).sum().clamp_min(0.0)
    hsic_aa = (gram_a * gram_a).sum().clamp_min(0.0)
    hsic_bb = (gram_b * gram_b).sum().clamp_min(0.0)
    denom = torch.sqrt(hsic_aa * hsic_bb) + eps
    raw = (hsic_ab / denom).clamp(0.0, 1.0)

    valid_cka = has_a & has_b & has_var_a & has_var_b & (hsic_aa > eps) & (hsic_bb > eps) & torch.isfinite(raw)
    return torch.where(valid_cka, raw, zero)
