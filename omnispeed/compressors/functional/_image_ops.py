# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Image selection and spatial reduction with host-sized, FP32 decisions.

Selection budgets are physical flat-stream budgets. As with the base selection
primitives, callers supply feasible valid/protected counts. Buckets form a
block-diagonal similarity kernel; they never exchange feature contributions.
"""

import math

import torch
from torch import Tensor
from torch.nn import functional as F

from omnispeed.compressors.functional.merging import MergePlan, anchor_recycle_merge, _materialize
from omnispeed.compressors.functional.scoring import _flat_inputs
from omnispeed.compressors.functional.selection import topk_preserve_order

__all__ = ["dpp_select", "mad_adaptive_select", "cluster_merge", "multiscale_pool_or_quadtree", "sads_select"]


def dpp_select(
    x: Tensor, k: int, *, quality: Tensor | None = None,
    bucket_ids: Tensor | None = None, valid_mask: Tensor | None = None,
    protected_mask: Tensor | None = None, jitter: float = 1e-5,
) -> Tensor:
    """Greedy conditional MAP for a block-diagonal cosine L ensemble.

    Protected points are conditioned first, in source order. A rank-one
    Cholesky update costs O(k*N) memory and O(k*N*(D+k)) work; it does not
    construct an N by N kernel. Singular residuals are clamped for stability.
    For padded [B,L,D] inputs the returned indices address the flat B*L stream.
    """
    if k < 0 or not math.isfinite(jitter) or jitter <= 0:
        raise ValueError("k must be nonnegative and jitter finite and positive")
    f, buckets, valid = _flat_inputs(x, bucket_ids, valid_mask)
    n = f.shape[0]
    k = min(k, n)
    f = F.normalize(torch.where(valid[:, None], torch.nan_to_num(f, nan=0.0, posinf=0.0, neginf=0.0), 0.0), dim=-1)
    q = f.new_ones(n) if quality is None else quality.reshape(n).float()
    q = torch.where(valid, torch.nan_to_num(q, nan=0.0, posinf=1e6, neginf=0.0), 0.0).clamp_min(0)
    if n > 0:
        q_max = q.amax()
        q = torch.where(q_max > 1e6, q / q_max.clamp_min(1.0), q)
    f = f * q[:, None]
    residual = (f * f).sum(-1) + jitter
    chosen = torch.zeros_like(valid)
    protected = torch.zeros_like(valid) if protected_mask is None else protected_mask.reshape(n).bool() & valid
    coeff = f.new_zeros((k, n))
    indices = torch.arange(n, device=x.device)
    picked = []
    for step in range(k):
        pending = protected & ~chosen
        priority = torch.where(pending, n - indices, 0).float()
        base = torch.where(pending.any(), priority, residual)
        score = torch.where(valid, base, -1e30).masked_fill(chosen, -torch.inf)
        best = score.argmax().reshape(1)
        picked.append(best)
        same = (buckets == buckets[best]).all(-1)
        raw_kernel = (f @ f[best].t()).reshape(n)
        kernel = torch.where(same, raw_kernel, torch.zeros_like(raw_kernel))
        kernel = kernel + (indices == best).float() * jitter
        raw_proj = (coeff[:step, best] * coeff[:step]).sum(0)
        projection = torch.where(same, raw_proj, torch.zeros_like(raw_proj))
        update = torch.where(same, (kernel - projection) / residual[best].clamp_min(jitter).sqrt(), 0.0)
        coeff[step] = update
        residual = (residual - update.square()).clamp_min(0)
        chosen = chosen.scatter(0, best, True)
    return torch.cat(picked).sort().values if picked else indices[:0]


def mad_adaptive_select(
    scores: Tensor, *, k_fixed: int | None = None, alpha: float = 1.0,
    valid_mask: Tensor | None = None, protected_mask: Tensor | None = None,
    allow_sync: bool = False,
) -> Tensor:
    """Prioritize upper MAD outliers, with exact fixed output size by default.

    The optional variable-size branch is deliberately a cold/offline API.
    Empty valid pools produce an empty selection; otherwise at least one
    valid token survives. Median uses the lower middle observation.
    """
    if scores.ndim != 1 or not math.isfinite(alpha) or alpha < 0:
        raise ValueError("expected vector scores and finite nonnegative alpha")
    if k_fixed is None and not allow_sync:
        raise ValueError("zero-sync MAD requires k_fixed")
    if k_fixed is not None and k_fixed < 0:
        raise ValueError("k_fixed must be nonnegative")
    valid = torch.ones_like(scores, dtype=torch.bool) if valid_mask is None else valid_mask.bool()
    if scores.numel() == 0:
        return torch.empty(0, dtype=torch.int64, device=scores.device)
    s = torch.where(valid, scores.float(), 0.0)
    count = valid.long().sum()
    middle = ((count - 1).clamp_min(0) // 2).reshape(1)
    median = s.masked_fill(~valid, torch.inf).sort().values.gather(0, middle)
    mad = (s - median).abs().masked_fill(~valid, torch.inf).sort().values.gather(0, middle)
    outlier = valid & (s > median + alpha * mad)
    finite = torch.nan_to_num(s, nan=0.0, posinf=3e30, neginf=-3e30)
    ord_asc = torch.argsort(finite, stable=True)
    ranks = torch.empty(scores.numel(), dtype=torch.float32, device=scores.device).scatter_(
        0, ord_asc, torch.arange(scores.numel(), dtype=torch.float32, device=scores.device) / max(1, scores.numel())
    )
    priority = ranks + outlier.float() * 2.0
    if k_fixed is None:
        chosen = outlier if protected_mask is None else outlier | (protected_mask.bool() & valid)
        k_fixed = max(min(1, int(count.item())), int(chosen.sum().item()))  # check_public: allow-cold-sync
    return topk_preserve_order(priority, k_fixed, valid_mask=valid, protected_mask=protected_mask)


def cluster_merge(
    x: Tensor, num_clusters: int, *, metric: Tensor | None = None,
    bucket_ids: Tensor | None = None, valid_mask: Tensor | None = None,
    protected_mask: Tensor | None = None, mass: Tensor | None = None,
    density_k: int = 5, apply_merge: bool = False,
) -> MergePlan:
    """DPC-kNN centers with deterministic density ties and cosine recycling.

    Density is exp(-mean cosine distance to the nearest density_k neighbors).
    Delta is distance to the nearest higher-density point in the same bucket;
    a bucket's highest-density point uses its maximum in-bucket distance.
    Budgets smaller than the number of buckets may leave buckets unrepresented;
    their tokens are dropped, never merged across bucket boundaries.
    """
    if num_clusters < 0 or density_k < 1:
        raise ValueError("nonnegative cluster budget and positive density_k required")
    f, buckets, valid = _flat_inputs(x if metric is None else metric, bucket_ids, valid_mask)
    n = f.shape[0]
    flat = x.reshape(n, x.shape[-1])
    if n == 0 or num_clusters == 0:
        return anchor_recycle_merge(flat, torch.empty(0, dtype=torch.int64, device=x.device),
                                    valid_mask=valid, mass=mass, apply_merge=apply_merge)
    f = F.normalize(torch.where(valid[:, None], f, 0.0), dim=-1)
    same = (buckets[:, None, :] == buckets[None, :, :]).all(-1) & valid[:, None] & valid[None, :]
    distance = (1 - f @ f.t()).clamp_min(0)
    pos = torch.arange(n, device=x.device)
    neighbors = same & (pos[:, None] != pos[None, :])
    nearest = distance.masked_fill(~neighbors, torch.inf).topk(min(density_k, n), largest=False).values
    finite = torch.isfinite(nearest)
    mean = torch.where(finite, nearest, 0.0).sum(-1) / finite.sum(-1).clamp_min(1)
    rho = (-mean).exp()
    higher = (rho[None, :] > rho[:, None]) | ((rho[None, :] == rho[:, None]) & (pos[None, :] < pos[:, None]))
    eligible = same & higher
    delta = distance.masked_fill(~eligible, torch.inf).amin(-1)
    maximum = distance.masked_fill(~same, 0.0).amax(-1)
    delta = torch.where(eligible.any(-1), delta, maximum + 1e-6)
    score = (rho * delta).masked_fill(~valid, -torch.inf)
    if protected_mask is not None:
        score = score.masked_fill(protected_mask.reshape(n).bool() & valid, torch.inf)
    centers = score.argsort(descending=True, stable=True)[:min(num_clusters, n)].sort().values
    # Protected representatives have singleton buckets, so their values remain intact.
    recycle_buckets = buckets
    if protected_mask is not None:
        singleton = torch.where(protected_mask.reshape(n).bool(), pos + 1, 0)
        recycle_buckets = torch.cat((buckets, singleton[:, None]), dim=1)
    safe_x = torch.where(valid[:, None], flat, 0.0)
    return anchor_recycle_merge(safe_x, centers, metric=f, bucket_ids=recycle_buckets,
                                valid_mask=valid, mass=None if mass is None else mass.reshape(n),
                                apply_merge=apply_merge)


def multiscale_pool_or_quadtree(
    x: Tensor, grid_hw: tuple[int, int], *, target_tokens: int,
    salience: Tensor | None = None, valid_mask: Tensor | None = None,
    mass: Tensor | None = None, apply_merge: bool = False,
) -> MergePlan:
    """Coarse spatial cells plus salient fine points, at an exact feasible budget.

    A [B,H*W,D] input uses target_tokens per sample and returns flat lineage.
    Each coarse cell retains one anchor, then highest-salience cells release
    individual fine points. Partial refinement fills budgets between full
    quadtree levels. Empty padded cells consume no anchors. The caller must
    supply at least target_tokens valid points in each sample.
    """
    h, w = grid_hw
    if h < 1 or w < 1 or x.ndim not in (2, 3) or x.shape[-2] != h * w:
        raise ValueError("grid_hw must match the token axis")
    if not 1 <= target_tokens <= h * w:
        raise ValueError("target_tokens must lie in [1,H*W]")
    b = 1 if x.ndim == 2 else x.shape[0]
    length = h * w
    block = 2
    while math.ceil(h / block) * math.ceil(w / block) > target_tokens:
        block += 1
    p = torch.arange(length, device=x.device)
    cells = (p // w // block) * math.ceil(w / block) + p % w // block
    nc = math.ceil(h / block) * math.ceil(w / block)
    flat = x.reshape(b * length, x.shape[-1])
    valid = torch.ones(b * length, dtype=torch.bool, device=x.device) if valid_mask is None else valid_mask.reshape(-1).bool()
    safe = torch.where(valid[:, None], flat.float(), 0.0)
    sal = safe.norm(dim=-1) if salience is None else salience.reshape(-1).float()
    mappings, representatives = [], []
    for sample in range(b):
        offset = sample * length
        v, s = valid[offset:offset + length], sal[offset:offset + length]
        membership = cells[None, :] == torch.arange(nc, device=x.device)[:, None]
        cell_score = torch.where(membership & v[None, :], s[None, :], 0.0).sum(-1)
        cell_score = cell_score / (membership & v[None, :]).sum(-1).clamp_min(1)
        seed = s[None, :].expand(nc, length).masked_fill(~(membership & v[None, :]), -torch.inf).argmax(-1)
        populated = (membership & v[None, :]).any(-1)
        seed_mask = torch.zeros(length, dtype=torch.int64, device=x.device).scatter_add(0, seed, populated.long()) > 0
        score = cell_score[cells]
        order = score.argsort(descending=True, stable=True)
        order = order[torch.argsort((~seed_mask[order]).to(torch.uint8), stable=True)]
        order = order[torch.argsort((~v[order]).to(torch.uint8), stable=True)]
        reps = order[:target_tokens].sort().values
        own = torch.full_like(p, -1).scatter(0, reps, torch.arange(target_tokens, device=x.device))
        # Fine points retain singleton values; all other points pool only into
        # their coarse seed, rather than leaking into nearby fine points.
        coarse = own[seed[cells]]
        dst = torch.where(own >= 0, own, coarse)
        mappings.append(torch.where(v, dst + sample * target_tokens, -1))
        representatives.append(reps + offset)
    weights = valid.float() if mass is None else torch.where(valid, mass.reshape(-1).float(), 0.0)
    plan = MergePlan("merge", b * length, b * target_tokens, torch.cat(representatives),
                     src_to_dst=torch.cat(mappings), weights=weights)
    return _materialize(plan, torch.where(valid[:, None], flat, 0.0),
                        None if mass is None else mass.reshape(-1)) if apply_merge else plan


def sads_select(
    x: Tensor,
    k: int,
    sensitivity: Tensor,
    *,
    bucket_ids: Tensor | None = None,
    valid_mask: Tensor | None = None,
    protected_mask: Tensor | None = None,
) -> Tensor:
    """Zero-sync Sensitivity-Aware Diverse Selection (ZOO-Prune SADS) in source order.

    Within each independent bucket, sensitivity is min-max normalized into [0, 1] and
    multiplied by ``(1 - max_cos_sim)`` against previously selected tokens in that bucket.
    Protected valid tokens are selected first (in source order) and condition diversity
    for remaining picks.
    """
    if k < 0:
        raise ValueError("k must be nonnegative")
    f, buckets, valid = _flat_inputs(x, bucket_ids, valid_mask)
    n = f.shape[0]
    k = min(k, n)
    if k == 0 or n == 0:
        return torch.empty(0, dtype=torch.int64, device=x.device)
    f = F.normalize(
        torch.where(valid[:, None], torch.nan_to_num(f, nan=0.0, posinf=0.0, neginf=0.0), 0.0),
        dim=-1,
        eps=1e-8,
    )
    work = sensitivity.reshape(n).float()
    work = torch.where(valid, torch.nan_to_num(work, nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    if bucket_ids is None and x.ndim == 2:
        has_any = valid.any()
        lo = torch.where(has_any, work.masked_fill(~valid, torch.inf).amin(), 0.0)
        hi = torch.where(has_any, work.masked_fill(~valid, -torch.inf).amax(), 0.0)
    else:
        same_all = (buckets[:, None, :] == buckets[None, :, :]).all(-1) & valid[None, :]
        has_any = same_all.any(dim=-1)
        lo = torch.where(has_any, work[None, :].masked_fill(~same_all, torch.inf).amin(dim=-1), 0.0)
        hi = torch.where(has_any, work[None, :].masked_fill(~same_all, -torch.inf).amax(dim=-1), 0.0)
    norm_sens = torch.where(valid, (work - lo) / (hi - lo + 1e-8), 0.0)
    chosen = torch.zeros_like(valid)
    protected = torch.zeros_like(valid) if protected_mask is None else protected_mask.reshape(n).bool() & valid
    has_anchor = torch.zeros_like(valid)
    max_sim = f.new_zeros(n)
    indices = torch.arange(n, device=x.device)
    picked = []
    for _ in range(k):
        pending = protected & ~chosen
        priority = torch.where(pending, n - indices, 0).float()
        diversity = torch.where(has_anchor, 1.0 - max_sim, 1.0)
        base = torch.where(pending.any(), priority, norm_sens * diversity)
        score = torch.where(valid, base, -1e30).masked_fill(chosen, -torch.inf)
        best = score.argmax().reshape(1)
        picked.append(best)
        chosen = chosen.scatter(0, best, True)
        sim = (f @ f[best].t()).reshape(n)
        same = (buckets == buckets[best]).all(-1)
        max_sim = torch.where(same, torch.where(has_anchor, torch.maximum(max_sim, sim), sim), max_sim)
        has_anchor = has_anchor | same
    return torch.cat(picked).sort().values
