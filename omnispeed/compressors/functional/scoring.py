# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""FP32 scores on flat or padded token streams, with explicit bucket isolation."""

from typing import Literal

import torch
from torch import Tensor
from torch.nn import functional as F

__all__ = ["attn_importance", "feature_salience", "cosine_redundancy"]


def attn_importance(
    attn: Tensor, *, query_mask: Tensor | None = None, key_mask: Tensor | None = None,
    head_weights: Tensor | None = None, reduce: Literal["mean", "max", "sum"] = "mean",
) -> Tensor:
    """Reduce raw [B,H,Q,K]/[B,Q,K] attention; preserve aggregated [K]/[B,K].

    A squeezed [H,K] is distinguished from [B,K] by explicit head_weights.
    Query masks describe Q (or B,Q), head weights H (or B,H). Mean divides
    only by participating queries/heads; empty reductions yield zero.
    """
    if reduce not in ("mean", "max", "sum") or not 1 <= attn.ndim <= 4:
        raise ValueError("expected 1D to 4D attention and mean/max/sum reduction")
    a = attn.to(torch.float32)
    squeezed_heads = a.ndim == 2 and head_weights is not None
    if squeezed_heads:
        a = a[None, :, None, :]
    if a.ndim >= 3:
        if a.ndim == 3:
            a = a[:, None, :, :]
        b, h, q, k = a.shape
        if h == 0 or q == 0:
            out = a.new_zeros((b, k))
        else:
            qm = (
                torch.ones((b, q), device=a.device, dtype=torch.bool)
                if query_mask is None
                else query_mask.to(torch.bool).reshape(-1, q).expand(b, q)
            )
            hw = (
                torch.ones((b, h), device=a.device, dtype=torch.float32)
                if head_weights is None
                else head_weights.to(torch.float32).reshape(-1, h).expand(b, h)
            )
            active = qm[:, None, :, None] & (hw[:, :, None, None] != 0)
            weighted = a * hw[:, :, None, None]
            if reduce == "max":
                out = weighted.masked_fill(~active, -torch.inf).amax(dim=(1, 2))
                out = torch.where(active.any(dim=(1, 2)), out, 0.0)
            else:
                out = torch.where(active, weighted, 0.0).sum(dim=(1, 2))
                if reduce == "mean":
                    hw_sum = hw.sum(dim=1)
                    denom = hw_sum * qm.to(torch.float32).sum(dim=1)
                    valid_denom = (hw_sum != 0) & (denom != 0)
                    safe_denom = torch.where(valid_denom, denom, torch.ones_like(denom))
                    out = torch.where(valid_denom[:, None], out / safe_denom[:, None], 0.0)
        if squeezed_heads:
            out = out[0]
    else:
        out = a
    return out if key_mask is None else out.masked_fill(~key_mask.to(torch.bool), -torch.inf)


def _flat_inputs(x: Tensor, bucket_ids: Tensor | None, valid_mask: Tensor | None):
    if x.ndim not in (2, 3):
        raise ValueError("features must have shape [N,D] or [B,L,D]")
    n = x.numel() // x.shape[-1] if x.shape[-1] > 0 else (x.shape[0] if x.ndim == 2 else x.shape[0] * x.shape[1])
    if bucket_ids is None:
        buckets = torch.zeros((n, 1), dtype=torch.int64, device=x.device)
    elif bucket_ids.ndim == 1 or (x.ndim == 3 and bucket_ids.ndim == 2 and bucket_ids.shape == x.shape[:2]):
        buckets = bucket_ids.reshape(n, 1)
    else:
        buckets = bucket_ids.reshape(n, bucket_ids.shape[-1])
    if x.ndim == 3:
        sample = torch.arange(x.shape[0], device=x.device)[:, None].expand(x.shape[:2]).reshape(n, 1)
        buckets = torch.cat((sample, buckets), dim=1)
    valid = torch.ones(n, dtype=torch.bool, device=x.device) if valid_mask is None else valid_mask.to(torch.bool).reshape(n)
    return x.reshape(n, x.shape[-1]).float(), buckets, valid


def feature_salience(
    x: Tensor, *, mode: Literal["l2", "l1", "entropy", "cls_sim", "mean_dev"] = "l2",
    ref: Tensor | None = None, bucket_ids: Tensor | None = None, valid_mask: Tensor | None = None,
    entropy_norm: Literal["abs", "softmax"] = "abs",
) -> Tensor:
    """Feature magnitude, entropy, cosine to ref, or L2 deviation from bucket mean.

    Invalid tokens score -inf and do not contribute to bucket means. Padded
    batches implicitly add sample identity to bucket keys. cls_sim accepts a
    common [D] reference, a [B,D] / [B,1,D] reference, or token-aligned references.
    """
    f, buckets, valid = _flat_inputs(x, bucket_ids, valid_mask)
    f = torch.where(valid[:, None], f, 0.0)
    n = f.shape[0]
    if mode == "l2":
        scores = f.norm(dim=-1)
    elif mode == "l1":
        scores = f.abs().sum(dim=-1)
    elif mode == "entropy":
        if entropy_norm not in ("abs", "softmax"):
            raise ValueError("entropy_norm must be abs or softmax")
        p = f.softmax(dim=-1) if entropy_norm == "softmax" else f.abs() / f.abs().sum(dim=-1, keepdim=True).clamp_min(1e-12)
        scores = -(p * p.clamp_min(1e-12).log()).sum(dim=-1)
    elif mode == "cls_sim":
        if ref is None:
            raise ValueError("cls_sim requires ref")
        r = ref.float()
        if x.ndim == 3 and r.ndim == 2 and r.shape[0] == x.shape[0]:
            r = r[:, None, :].expand_as(x).reshape_as(f)
        elif x.ndim == 3 and r.ndim == 3 and r.shape[0] == x.shape[0] and r.shape[1] == 1:
            r = r.expand_as(x).reshape_as(f)
        scores = F.cosine_similarity(f, r.reshape(-1, f.shape[-1]), dim=-1)
    elif mode == "mean_dev":
        order = torch.arange(n, device=x.device)
        for col in range(buckets.shape[1] - 1, -1, -1):
            order = order[torch.argsort(buckets[order, col], stable=True)]
        keys = buckets[order]
        starts = torch.cat((torch.ones(min(n, 1), dtype=torch.bool, device=x.device), (keys[1:] != keys[:-1]).any(dim=-1)))
        groups = (starts.long().cumsum(0) - 1).clamp_min(0)
        group = torch.zeros(n, dtype=torch.int64, device=x.device).scatter(0, order, groups)
        count = f.new_zeros(n).scatter_add(0, group, valid.float())
        sums = f.new_zeros(f.shape).index_add(0, group, f)
        mean = sums / count.clamp_min(1)[:, None]
        scores = (f - mean[group]).norm(dim=-1)
    else:
        raise ValueError(f"unknown salience mode {mode!r}")
    return scores.masked_fill(~valid, -torch.inf).reshape(x.shape[:-1])


def cosine_redundancy(
    x: Tensor, *, mode: Literal["adjacent", "prev_frame", "global_max", "global_mean"] = "adjacent",
    bucket_ids: Tensor | None = None, frame_ids: Tensor | None = None,
    window: int | None = None, valid_mask: Tensor | None = None, chunk_size: int = 1024,
) -> Tensor:
    """Cosine to eligible neighbors; absent neighbors score -1.

    adjacent uses immediate physical neighbors in O(N*D); prev_frame uses
    frame_id-1. window bounds physical index distance in all modes. Global
    comparisons allocate at most chunk_size * N similarities, never an N * N matrix.
    """
    if mode not in ("adjacent", "prev_frame", "global_max", "global_mean"):
        raise ValueError(f"unknown redundancy mode {mode!r}")
    if chunk_size < 1 or (window is not None and window < 1):
        raise ValueError("chunk_size and window must be positive")
    if mode == "prev_frame" and frame_ids is None:
        raise ValueError("prev_frame requires frame_ids")
    f, buckets, valid = _flat_inputs(x, bucket_ids, valid_mask)
    f = F.normalize(torch.where(valid[:, None], f, 0.0), dim=-1)
    n = f.shape[0]
    if n == 0:
        return f.new_empty(0).reshape(x.shape[:-1])
    if mode == "adjacent":
        out = torch.full((n,), -torch.inf, device=x.device, dtype=torch.float32)
        has_nb = torch.zeros(n, device=x.device, dtype=torch.bool)
        if n > 1:
            same = valid[:-1] & valid[1:] & (buckets[:-1] == buckets[1:]).all(dim=-1)
            pair_sim = (f[:-1] * f[1:]).sum(dim=-1)
            left_sim = torch.where(same, pair_sim, -torch.inf)
            out[1:] = torch.maximum(out[1:], left_sim)
            out[:-1] = torch.maximum(out[:-1], left_sim)
            has_nb[1:] |= same
            has_nb[:-1] |= same
        return torch.where(has_nb, out, -1.0).reshape(x.shape[:-1])
    idx = torch.arange(n, device=x.device)
    frames = None if frame_ids is None else frame_ids.reshape(n)
    parts = []
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        dist = (idx[start:end, None] - idx[None, :]).abs()
        eligible = valid[start:end, None] & valid[None, :] & (dist != 0)
        for col in range(buckets.shape[1]):
            eligible = eligible & (buckets[start:end, col, None] == buckets[None, :, col])
        if mode == "prev_frame":
            eligible = eligible & (frames[start:end, None] == frames[None, :] + 1)
        if window is not None:
            eligible = eligible & (dist <= window)
        sim = f[start:end] @ f.t()
        if mode == "global_mean":
            out = torch.where(eligible, sim, 0.0).sum(-1) / eligible.float().sum(-1).clamp_min(1)
        else:
            out = sim.masked_fill(~eligible, -torch.inf).amax(-1)
        parts.append(torch.where(eligible.any(-1), out, -1.0))
    return torch.cat(parts).reshape(x.shape[:-1])
