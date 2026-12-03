# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Deferred merge/mix plans with flat lineage and explicit physical sizes."""

from dataclasses import dataclass, replace
from typing import Any, Literal, Mapping

import torch
from torch import Tensor
from torch.nn import functional as F

from omnispeed.core.types import TokenPrune

__all__ = ["MergePlan", "bipartite_soft_match_merge", "anchor_recycle_merge"]


@dataclass(frozen=True, eq=False)
class MergePlan:
    """Pure merge decision; materialized tensors are optional offline references.

    merge weights affect feature averaging, while mass is summed independently.
    mix weights are coefficients (never pre-multiplied by input mass), matching
    ModalityMap.apply_mix. Invalid inputs have no lineage contribution.
    """

    kind: Literal["merge", "mix"]
    num_in: int
    num_out: int
    rep_indices: Tensor
    src_to_dst: Tensor | None = None
    row_idx: Tensor | None = None
    col_idx: Tensor | None = None
    weights: Tensor | None = None
    position_policy: Literal["anchor", "first_source", "last_source", "weighted_mean"] = "anchor"
    can_merge: Tensor | None = None
    merged_x: Tensor | None = None
    merged_mass: Tensor | None = None

    def to_token_prune(
        self, *, normalize_weights: bool = True, sample_counts: tuple[int, ...] | None = None,
        media_counts: tuple[int, ...] | None = None, chunk_counts: tuple[int, ...] | None = None,
        modality_counts: Mapping[Any, int] | None = None,
    ) -> TokenPrune:
        """Bridge lineage only; never inject materialized values into runtime."""
        kwargs = dict(num_out=self.num_out, position_policy=self.position_policy,
                      rep_indices=self.rep_indices, normalize_weights=normalize_weights,
                      sample_counts=sample_counts, media_counts=media_counts,
                      chunk_counts=chunk_counts, modality_counts=modality_counts)
        if self.kind == "merge":
            return TokenPrune.merge(self.src_to_dst, self.weights, **kwargs)
        if self.kind == "mix":
            return TokenPrune.mix(self.row_idx, self.col_idx, self.weights, **kwargs)
        raise ValueError(f"unknown merge plan kind {self.kind!r}")


def _materialize(plan: MergePlan, x: Tensor, mass: Tensor | None) -> MergePlan:
    """FP32 reference reduction using a trailing sentinel for dropped inputs."""
    n, k = plan.num_in, plan.num_out
    m = torch.ones(n, device=x.device, dtype=torch.float32) if mass is None else mass.float()
    if plan.kind == "merge":
        rows = plan.src_to_dst
        cols = torch.arange(n, device=x.device)
    else:
        rows, cols = plan.row_idx, plan.col_idx
    valid = (rows >= 0) & (rows < k) & (cols >= 0) & (cols < n)
    safe_r = torch.where(valid, rows, k)
    safe_c = torch.where(valid, cols, n)
    w = valid.float() if plan.weights is None else torch.where(valid, plan.weights.float(), 0.0)
    f = torch.cat((x.float(), x.new_zeros((1, x.shape[-1]), dtype=torch.float32)))
    src_m = torch.cat((m, m.new_zeros(1)))[safe_c]
    numerator = f.new_zeros((k + 1, x.shape[-1])).index_add(0, safe_r, f[safe_c] * w[:, None])
    denom = f.new_zeros(k + 1).index_add(0, safe_r, w)
    mass_w = w if plan.kind == "mix" else valid.float()
    merged_mass = f.new_zeros(k + 1).index_add(0, safe_r, src_m * mass_w)[:k]
    return replace(plan, merged_x=(numerator[:k] / denom[:k, None].clamp_min(1e-12)).to(x.dtype),
                   merged_mass=merged_mass)


def _bipartite_pairs(
    metric: Tensor, candidate_idx: Tensor, candidate_mask: Tensor, buckets: Tensor,
    r: int, n_a: int, n_b: int, window: int | None = None,
) -> tuple[Tensor, Tensor, Tensor]:
    """Shared ToMe kernel; candidates are contiguous by bucket, in local order.

    Explicit host sizes preserve the legacy pruner's topk tie behavior. The
    general primitive uses padded N-sized A/B lists; all padding is masked.
    """
    n = candidate_idx.numel()
    keys = buckets[candidate_idx]
    boundary = torch.cat((torch.ones(min(1, n), device=metric.device, dtype=torch.bool),
                          (keys[1:] != keys[:-1]).any(-1)))
    pos = torch.arange(n, device=metric.device)
    local_rank = pos - torch.where(boundary, pos, 0).cummax(0).values
    c_valid = candidate_mask[candidate_idx]
    is_a = c_valid & ((local_rank % 2) == 1)
    is_b = c_valid & ~is_a
    a_ord = torch.argsort((~is_a).to(torch.uint8), stable=True)[:n_a]
    b_ord = torch.argsort((~is_b).to(torch.uint8), stable=True)[:n_b]
    src_a, dst_b = candidate_idx[a_ord], candidate_idx[b_ord]
    f = F.normalize(metric.detach().float(), dim=-1)
    sim = f[src_a] @ f[dst_b].t()
    same = is_a[a_ord, None] & is_b[None, b_ord]
    for col in range(buckets.shape[1]):
        same = same & (buckets[src_a, col, None] == buckets[None, dst_b, col])
    if window is not None:
        same = same & ((src_a[:, None] - dst_b[None, :]).abs() <= window)
    best_sim, best_b = sim.masked_fill(~same, -torch.inf).max(-1)
    top_a = torch.topk(best_sim, k=r, largest=True, sorted=False).indices
    return src_a[top_a], dst_b[best_b[top_a]], torch.isfinite(best_sim[top_a])


def _as_2d_buckets(bucket_ids: Tensor | None, n: int, device: torch.device) -> Tensor:
    if bucket_ids is None:
        return torch.zeros((n, 1), device=device, dtype=torch.int64)
    if bucket_ids.ndim == 1:
        return bucket_ids.reshape(n, 1)
    return bucket_ids.reshape(n, bucket_ids.shape[-1])


def bipartite_soft_match_merge(
    x: Tensor, r: int, *, bucket_ids: Tensor | None = None, window: int | None = None,
    metric: Tensor | None = None, mass: Tensor | None = None, valid_mask: Tensor | None = None,
    protected_mask: Tensor | None = None, weight_by_mass: bool = True, apply_merge: bool = False,
    host_valid_count: int | None = None,
) -> MergePlan:
    """Merge r odd-rank sources into even-rank destinations within each bucket.

    When host_valid_count is provided, output width is compact host_valid_count - r
    (excluding invalid padding slots, directly compatible with TokenPrune.merge
    sample_counts); otherwise output width is physical N - r. Invalid or out-of-range
    slots map to -1 so can_merge=False never causes out-of-bounds GPU scatters before
    defer_check. Protected tokens are untouched; bucket_ids may be [N] or [N, C].
    """
    if x.ndim != 2 or not 0 <= r <= x.shape[0]:
        raise ValueError("expected [N,D] and 0 <= r <= N")
    if window is not None and window < 1:
        raise ValueError("window must be positive")
    n = x.shape[0]
    eff_valid_n = n if host_valid_count is None else int(host_valid_count)
    if not 0 <= r <= eff_valid_n <= n:
        raise ValueError("expected 0 <= r <= host_valid_count <= N")
    num_out = eff_valid_n - r
    idx = torch.arange(n, device=x.device)
    valid = torch.ones(n, device=x.device, dtype=torch.bool) if valid_mask is None else valid_mask.to(torch.bool)
    candidates = valid if protected_mask is None else valid & ~protected_mask.to(torch.bool)
    buckets = _as_2d_buckets(bucket_ids, n, x.device)
    weights = mass.float() if weight_by_mass and mass is not None else torch.ones(n, device=x.device, dtype=torch.float32)
    if r == 0:
        survive = valid if host_valid_count is not None else torch.ones(n, device=x.device, dtype=torch.bool)
        slots = survive.long().cumsum(0) - 1
        reps = torch.argsort((~survive).to(torch.uint8), stable=True)[:num_out]
        in_range = valid & (slots >= 0) & (slots < num_out)
        plan = MergePlan("merge", n, num_out, reps, src_to_dst=torch.where(in_range, slots, -1), weights=weights,
                         can_merge=torch.ones((), dtype=torch.bool, device=x.device))
    else:
        order = idx
        # Invalid/protected candidates follow eligible ones within each bucket.
        order = order[torch.argsort((~candidates).to(torch.uint8), stable=True)]
        for col in range(buckets.shape[1] - 1, -1, -1):
            order = order[torch.argsort(buckets[order, col], stable=True)]
        n_a = max(r, n // 2)
        n_b = max(1, n - n_a) if n > 0 else 0
        m_src = x if metric is None else metric
        m_safe = torch.where(valid[:, None], m_src.float(), 0.0)
        src, dst, can = _bipartite_pairs(m_safe, order, candidates, buckets, r, n_a, n_b, window)
        removed = torch.zeros_like(valid).scatter(0, src, can)
        survive = (valid & ~removed) if host_valid_count is not None else ~removed
        slots = survive.long().cumsum(0) - 1
        mapping = slots.scatter(0, src, torch.where(can, slots[dst], slots[src]))
        reps = torch.argsort((~survive).to(torch.uint8), stable=True)[:num_out]
        in_range = valid & (mapping >= 0) & (mapping < num_out)
        plan = MergePlan("merge", n, num_out, reps, src_to_dst=torch.where(in_range, mapping, -1),
                         weights=weights, can_merge=can.all())
    return _materialize(plan, x, mass) if apply_merge else plan


def anchor_recycle_merge(
    x: Tensor, keep_idx: Tensor, *, metric: Tensor | None = None, bucket_ids: Tensor | None = None,
    valid_mask: Tensor | None = None, mode: Literal["nearest_cosine", "top1_mean", "softmax_attn"] = "nearest_cosine",
    temperature: float = 1.0, keep_weight: float = 1.0, mass: Tensor | None = None,
    apply_merge: bool = False, top_m: int | None = None,
) -> MergePlan:
    """Recycle into sorted anchors, preserving each kept token's own anchor.

    nearest_cosine weights sources by input mass (if given); top1_mean uses uniform
    source weights (1.0). softmax_attn distributes each non-anchor across eligible
    anchors (optionally capped to top_m highest-similarity anchors per token to avoid
    O(N*K) edge blowup); kept tokens contribute only a keep_weight self edge.
    """
    if x.ndim != 2 or keep_idx.ndim != 1 or mode not in ("nearest_cosine", "top1_mean", "softmax_attn"):
        raise ValueError("expected [N,D], 1D anchors and a supported recycle mode")
    if temperature <= 0 or keep_weight < 0:
        raise ValueError("temperature must be positive and keep_weight nonnegative")
    if top_m is not None and top_m < 1:
        raise ValueError("top_m must be positive")
    n, k = x.shape[0], keep_idx.numel()
    reps = keep_idx.long().sort().values
    valid = torch.ones(n, device=x.device, dtype=torch.bool) if valid_mask is None else valid_mask.to(torch.bool)
    ids = torch.arange(n, device=x.device)
    slots = torch.arange(k, device=x.device)
    own = torch.full((n,), -1, device=x.device, dtype=torch.int64).scatter(0, reps, slots)
    is_keep = own >= 0
    if k == 0:
        if mode == "softmax_attn":
            empty_i = torch.empty(0, dtype=torch.int64, device=x.device)
            plan = MergePlan("mix", n, 0, reps, row_idx=empty_i, col_idx=empty_i, weights=x.new_empty(0, dtype=torch.float32))
        else:
            plan = MergePlan("merge", n, 0, reps, src_to_dst=torch.full_like(ids, -1), weights=x.new_zeros(n, dtype=torch.float32))
        return _materialize(plan, x, mass) if apply_merge else plan
    m_src = x if metric is None else metric
    f = F.normalize(torch.where(valid[:, None], m_src.float(), 0.0), dim=-1)
    sim = f @ f[reps].t()
    allowed = valid[:, None] & valid[reps][None, :]
    if bucket_ids is not None:
        buckets = _as_2d_buckets(bucket_ids, n, x.device)
        for col in range(buckets.shape[1]):
            allowed = allowed & (buckets[:, col, None] == buckets[None, reps, col])
    eligible = allowed.any(-1)
    if mode != "softmax_attn":
        dst = sim.masked_fill(~allowed, -torch.inf).argmax(-1)
        dst = torch.where(eligible, torch.where(is_keep, own, dst), -1)
        w = torch.ones(n, device=x.device, dtype=torch.float32) if (mode == "top1_mean" or mass is None) else mass.float()
        w = w * torch.where(is_keep, keep_weight, 1.0)
        plan = MergePlan("merge", n, k, reps, src_to_dst=dst, weights=w)
    else:
        if top_m is not None and top_m < k:
            masked_sim = sim.masked_fill(~allowed, -torch.inf)
            top_vals, top_slots = torch.topk(masked_sim, k=top_m, dim=-1, largest=True, sorted=False)
            top_ok = torch.isfinite(top_vals)
            logits = (top_vals / temperature).masked_fill(~top_ok, -torch.inf)
            safe = torch.where(top_ok.any(-1, keepdim=True), logits, 0.0)
            drop_w = safe.softmax(-1).masked_fill(~top_ok, 0.0)
            drop_edges = top_ok & (~is_keep[:, None]) & (drop_w != 0)
            drop_row = torch.where(drop_edges, top_slots, -1).reshape(-1)
            drop_col = torch.where(drop_edges, ids[:, None].expand(-1, top_m), -1).reshape(-1)
            keep_valid = valid[reps] & (keep_weight != 0)
            keep_row = torch.where(keep_valid, slots, -1)
            keep_col = torch.where(keep_valid, reps, -1)
            keep_w = torch.where(keep_valid, torch.full((k,), float(keep_weight), device=x.device, dtype=torch.float32), 0.0)
            row = torch.cat((keep_row, drop_row), dim=0)
            col = torch.cat((keep_col, drop_col), dim=0)
            w_out = torch.cat((keep_w, drop_w.reshape(-1)), dim=0)
            plan = MergePlan("mix", n, k, reps, row_idx=row, col_idx=col, weights=w_out)
        else:
            logits = (sim / temperature).masked_fill(~allowed, -torch.inf)
            safe = torch.where(eligible[:, None], logits, 0.0)
            coeff = safe.softmax(-1).masked_fill(~allowed, 0.0)
            self_edge = own[:, None] == slots[None, :]
            coeff = torch.where(is_keep[:, None], self_edge.float() * keep_weight, coeff)
            edges = allowed & (~is_keep[:, None] | self_edge) & (coeff != 0)
            row = torch.where(edges, slots[None, :], -1).reshape(-1)
            col = torch.where(edges, ids[:, None], -1).reshape(-1)
            plan = MergePlan("mix", n, k, reps, row_idx=row, col_idx=col, weights=coeff.reshape(-1))
    return _materialize(plan, x, mass) if apply_merge else plan
