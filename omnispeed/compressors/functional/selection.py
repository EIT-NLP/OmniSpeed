# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Selection with host-known output sizes and no data-dependent GPU shapes."""

import torch
from torch import Tensor
from torch.nn import functional as F

__all__ = ["topk_preserve_order", "batch_indices_to_flat", "maxmin_diversity_select",
           "submodular_coverage_select", "segmentwise_select_by_ids"]


def topk_preserve_order(
    scores: Tensor, k: int, *, valid_mask: Tensor | None = None,
    protected_mask: Tensor | None = None, descending: bool = True,
) -> Tensor:
    """Select then sort original positions, independently for each batch row.

    k is clamped to the physical width. Callers must ensure protected_count
    <= k <= valid_count; invalid physical padding can otherwise fill slots.
    Protection has the same priority for ascending and descending scores.
    """
    if scores.ndim not in (1, 2) or k < 0:
        raise ValueError("expected 1D/2D scores and nonnegative k")
    eff = scores.float() if descending else -scores.float()
    if protected_mask is not None or valid_mask is not None:
        eff = torch.nan_to_num(eff, nan=-3.4e38, posinf=3.4e38, neginf=-3.4e38)
    if protected_mask is not None:
        eff = eff.masked_fill(protected_mask.to(torch.bool), torch.inf)
    if valid_mask is not None:
        eff = eff.masked_fill(~valid_mask.to(torch.bool), -torch.inf)
    return torch.topk(eff, min(k, scores.shape[-1]), dim=-1, sorted=False).indices.sort(dim=-1).values


def batch_indices_to_flat(idx_2d: Tensor, seq_len: int) -> Tensor:
    """Convert [B,k] local columns to [B*k] physical padded-stream slots."""
    if idx_2d.ndim != 2 or seq_len < 0:
        raise ValueError("expected [B,k] indices and nonnegative seq_len")
    offsets = torch.arange(idx_2d.shape[0], device=idx_2d.device, dtype=torch.int64) * seq_len
    return (idx_2d.to(torch.int64) + offsets[:, None]).reshape(-1)


def maxmin_diversity_select(
    x: Tensor, k: int, *, init_scores: Tensor | None = None, bucket_ids: Tensor | None = None,
    valid_mask: Tensor | None = None, protected_mask: Tensor | None = None,
) -> Tensor:
    """Farthest-first cosine selection; protected points initialize coverage.

    Distances are compared only within buckets. A not-yet-covered bucket has
    infinite distance and wins over a covered one. The first point without
    protection maximizes init_scores (default L2 norm), ties by lowest index.
    Caller supplies a feasible k; result is in original sequence order.
    """
    if x.ndim != 2 or k < 0:
        raise ValueError("expected [N,D] features and nonnegative k")
    n = x.shape[0]
    k = min(k, n)
    if k == 0:
        return torch.empty(0, dtype=torch.int64, device=x.device)
    valid = torch.ones(n, dtype=torch.bool, device=x.device) if valid_mask is None else valid_mask.to(torch.bool)
    x_safe = torch.where(valid[:, None], x.float(), 0.0)
    f = F.normalize(x_safe, dim=-1)
    selected = torch.zeros_like(valid) if protected_mask is None else protected_mask.to(torch.bool) & valid
    protected_count = selected.long().sum()
    buckets = None if bucket_ids is None else (bucket_ids.reshape(n, 1) if bucket_ids.ndim == 1 else bucket_ids.reshape(n, bucket_ids.shape[-1]))
    min_dist = f.new_full((n,), torch.inf)
    # Chunking avoids materializing a full NxN protected-distance matrix.
    if protected_mask is not None:
        for start in range(0, n, 1024):
            stop = min(n, start + 1024)
            allowed = selected[None, :].expand(stop - start, n)
            if buckets is not None:
                for col in range(buckets.shape[1]):
                    allowed = allowed & (buckets[start:stop, col, None] == buckets[None, :, col])
            dist = (1 - f[start:stop] @ f.t()).masked_fill(~allowed, torch.inf).amin(-1)
            min_dist = min_dist.index_copy(0, torch.arange(start, stop, device=x.device), dist)
    initial = x.float().norm(dim=-1) if init_scores is None else init_scores.float()
    for step in range(k):
        score = torch.where(selected.any(), min_dist, initial)
        best = score.masked_fill(~valid | selected, -torch.inf).argmax().reshape(1)
        active = (step >= protected_count) & valid[best] & ~selected[best]
        chosen = torch.zeros_like(selected).scatter(0, best, active)
        selected = selected | chosen
        dist = 1 - (f @ f[best].t()).reshape(n)
        same = torch.ones_like(valid) if buckets is None else (buckets == buckets[best]).all(-1)
        min_dist = torch.minimum(min_dist, torch.where(same & active, dist, torch.inf))
    return torch.argsort((~selected).to(torch.uint8), stable=True)[:k].sort().values


def submodular_coverage_select(
    x: Tensor, k: int, *, seeds: Tensor | None = None, blocked_mask: Tensor | None = None,
    salience: Tensor | None = None, query_scores: Tensor | None = None,
    lam: float = 0.0, valid_mask: Tensor | None = None,
) -> Tensor:
    """Facility-location greedy selection in greedy order (excluding seeds).

    Salience weights covered columns after maximum normalization. Query
    scores add lam * query_scores to each candidate's marginal gain. Seeds
    initialize coverage and are excluded from the k additional selections.
    This preserves Bifocal's FP32 reduction order and first-index tie break.
    """
    if x.ndim != 2 or k < 0:
        raise ValueError("expected [N,D] features and nonnegative k")
    n = x.shape[0]
    k = min(k, n)
    if k == 0:
        return torch.empty(0, dtype=torch.int64, device=x.device)
    valid = torch.ones(n, dtype=torch.bool, device=x.device) if valid_mask is None else valid_mask.to(torch.bool)
    x_safe = torch.where(valid[:, None], x.float(), 0.0)
    f = F.normalize(x_safe, dim=-1)
    c_mat = f @ f.t()
    s = torch.ones(n, device=x.device, dtype=torch.float32) if salience is None else salience.float()
    s = torch.where(valid, s, 0.0)
    s = s / s.amax().clamp_min(1e-8)
    seeds_l = None if seeds is None else seeds.long()
    cov = c_mat.index_select(0, seeds_l).amax(dim=0).clamp_min(0.0) if seeds_l is not None and seeds_l.numel() > 0 else torch.zeros_like(s)
    free = valid if blocked_mask is None else valid & ~blocked_mask.to(torch.bool)
    if seeds_l is not None:
        free = free.scatter(0, seeds_l, False)
    picked = []
    for _ in range(k):
        gain = (torch.relu(c_mat - cov.unsqueeze(0)) * s.unsqueeze(0)).sum(dim=1)
        if query_scores is not None:
            gain = gain + lam * query_scores.float()
        best = torch.argmax(gain.masked_fill(~free, -torch.inf), dim=0, keepdim=True)
        picked.append(best)
        free = free.scatter(0, best, False)
        cov = torch.maximum(cov, c_mat.index_select(0, best).squeeze(0))
    return torch.cat(picked, dim=0)


def segmentwise_select_by_ids(
    scores: Tensor, segment_ids: Tensor, segment_budgets: Tensor, total_k: int, *,
    valid_mask: Tensor | None = None, protected_mask: Tensor | None = None,
) -> Tensor:
    """Select exactly total_k slots by GPU segment budgets, then restore order.

    Host contract: budgets sum to total_k and are feasible per segment, with
    each segment's protected count <= its budget. Invalid segment IDs never
    index budgets. Empty segments need no special host-side extraction.
    """
    if scores.ndim != 1 or segment_ids.shape != scores.shape or segment_budgets.ndim != 1 or not 0 <= total_k <= scores.numel():
        raise ValueError("expected aligned 1D scores/IDs, 1D budgets, and 0 <= total_k <= N")
    n, s = scores.numel(), segment_budgets.numel()
    if total_k == 0:
        return torch.empty(0, dtype=torch.int64, device=scores.device)
    if s == 0:
        raise ValueError("nonzero total_k requires segments")
    valid = (segment_ids >= 0) & (segment_ids < s)
    if valid_mask is not None:
        valid = valid & valid_mask.to(torch.bool)
    eff = torch.nan_to_num(scores.float(), nan=-3.4e38, posinf=3.4e38, neginf=-3.4e38)
    if protected_mask is not None:
        eff = eff.masked_fill(protected_mask.to(torch.bool), torch.inf)
    eff = eff.masked_fill(~valid, -torch.inf)
    ids = torch.where(valid, segment_ids, s).long()
    order = torch.argsort(eff, descending=True, stable=True)
    order = order[torch.argsort(ids[order], stable=True)]
    sorted_ids = ids[order]
    pos = torch.arange(n, device=scores.device)
    start = torch.cat((torch.ones(1, device=scores.device, dtype=torch.bool), sorted_ids[1:] != sorted_ids[:-1]))
    rank = pos - torch.where(start, pos, 0).cummax(0).values
    budget = torch.cat((segment_budgets, segment_budgets.new_zeros(1)))[sorted_ids]
    keep_sorted = valid[order] & (rank < budget)
    keep = torch.zeros_like(valid).scatter(0, order, keep_sorted)
    return torch.argsort((~keep).to(torch.uint8), stable=True)[:total_k].sort().values
