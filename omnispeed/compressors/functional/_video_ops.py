# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Zero-sync FP32 video token compression primitives with bucket isolation.

Layer L3 (`omnispeed.compressors`): framework-free `torch` + functional primitives only.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from typing import Literal

import torch
from torch import Tensor
from torch.nn import functional as F

from omnispeed.compressors.functional.merging import MergePlan, anchor_recycle_merge
from omnispeed.compressors.functional.scoring import cosine_redundancy
from omnispeed.compressors.functional.selection import topk_preserve_order

__all__ = ["temporal_change", "adjacent_similarity_merge", "dynamic_semantic_chunk"]


def _flat_video_inputs(
    x: Tensor, bucket_ids: Tensor | None, valid_mask: Tensor | None
) -> tuple[Tensor, Tensor, Tensor]:
    if x.ndim not in (2, 3):
        raise ValueError("features must have shape [N, D] or [B, L, D]")
    n = x.shape[0] if x.ndim == 2 else x.shape[0] * x.shape[1]
    if bucket_ids is None:
        buckets = torch.zeros((n, 1), dtype=torch.int64, device=x.device)
    elif bucket_ids.ndim == 1 or (x.ndim == 3 and bucket_ids.ndim == 2 and bucket_ids.shape == x.shape[:2]):
        buckets = bucket_ids.reshape(n, 1).to(dtype=torch.int64, device=x.device)
    else:
        buckets = bucket_ids.reshape(n, bucket_ids.shape[-1]).to(dtype=torch.int64, device=x.device)
    if x.ndim == 3:
        sample = torch.arange(x.shape[0], device=x.device, dtype=torch.int64)[:, None].expand(x.shape[:2]).reshape(n, 1)
        buckets = torch.cat((sample, buckets), dim=1)
    valid = (
        torch.ones(n, dtype=torch.bool, device=x.device)
        if valid_mask is None
        else valid_mask.to(device=x.device, dtype=torch.bool).reshape(n)
    )
    return torch.where(valid[:, None], x.reshape(n, x.shape[-1]).float(), 0.0), buckets, valid


def _stable_lex_sort(keys: Tensor) -> Tensor:
    order = torch.arange(keys.shape[0], device=keys.device, dtype=torch.int64)
    for col in range(keys.shape[1] - 1, -1, -1):
        order = order[torch.argsort(keys[order, col], stable=True)]
    return order


def _group_ids_from_sorted(keys_sorted: Tensor) -> tuple[Tensor, Tensor]:
    n = keys_sorted.shape[0]
    if n == 0:
        return torch.empty(0, dtype=torch.bool, device=keys_sorted.device), torch.empty(0, dtype=torch.int64, device=keys_sorted.device)
    starts = torch.cat((torch.ones(1, dtype=torch.bool, device=keys_sorted.device), (keys_sorted[1:] != keys_sorted[:-1]).any(dim=-1)))
    return starts, (starts.long().cumsum(0) - 1).clamp_min(0)


def _scatter_bucket_max(values: Tensor, buckets: Tensor, valid: Tensor) -> Tensor:
    n = values.shape[0]
    if n == 0:
        return values.clone()
    order = _stable_lex_sort(buckets)
    _, groups = _group_ids_from_sorted(buckets[order])
    bkt_id = torch.zeros(n, dtype=torch.int64, device=values.device).scatter(0, order, groups)
    safe_v = torch.where(valid, values, torch.full((n,), -torch.inf, dtype=torch.float32, device=values.device))
    max_buf = torch.full((n,), -torch.inf, dtype=torch.float32, device=values.device)
    max_buf.scatter_reduce_(0, bkt_id, safe_v, reduce="amax", include_self=True)
    return max_buf[bkt_id]


def temporal_change(
    x: Tensor,
    frame_ids: Tensor,
    *,
    bucket_ids: Tensor | None = None,
    mode: Literal["cosine_diff", "l2_diff"] = "cosine_diff",
    valid_mask: Tensor | None = None,
    aligned: bool = True,
    chunk_size: int = 1024,
) -> Tensor:
    """Per-token temporal novelty vs. `frame_id - 1` within each bucket (zero-sync, FP32).

    First-frame tokens receive max novelty (`1.0` for `cosine_diff`; bucket max or `1.0`
    for `l2_diff`). Invalid tokens score `0.0` without NaN pollution.
    """
    if mode not in ("cosine_diff", "l2_diff"):
        raise ValueError(f"unknown temporal_change mode {mode!r}")
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    f, buckets, valid = _flat_video_inputs(x, bucket_ids, valid_mask)
    n = f.shape[0]
    if n == 0:
        return f.new_empty(0).reshape(x.shape[:-1])
    frames = frame_ids.reshape(n).to(device=x.device, dtype=torch.int64)
    fn = F.normalize(f, dim=-1)

    if not aligned:
        idx = torch.arange(n, device=x.device)
        if mode == "cosine_diff":
            sim = cosine_redundancy(f, mode="prev_frame", bucket_ids=buckets, frame_ids=frames, valid_mask=valid, chunk_size=chunk_size)
            has_parts: list[Tensor] = []
            for s in range(0, n, chunk_size):
                e = min(s + chunk_size, n)
                elig = valid[s:e, None] & valid[None, :] & (idx[s:e, None] != idx[None, :]) & (frames[s:e, None] == frames[None, :] + 1)
                for col in range(buckets.shape[1]):
                    elig = elig & (buckets[s:e, col, None] == buckets[None, :, col])
                has_parts.append(elig.any(dim=-1))
            has_prev = torch.cat(has_parts, dim=0)
            nov = (0.5 * (1.0 - sim)).clamp(0.0, 1.0)
            return torch.where(valid, torch.where(has_prev, nov, torch.ones_like(nov)), 0.0).reshape(x.shape[:-1])
        dist_parts, prev_parts = [], []
        for s in range(0, n, chunk_size):
            e = min(s + chunk_size, n)
            elig = valid[s:e, None] & valid[None, :] & (idx[s:e, None] != idx[None, :]) & (frames[s:e, None] == frames[None, :] + 1)
            for col in range(buckets.shape[1]):
                elig = elig & (buckets[s:e, col, None] == buckets[None, :, col])
            has_p = elig.any(dim=-1)
            dmin = torch.cdist(f[s:e], f, p=2.0).masked_fill(~elig, torch.inf).amin(dim=-1)
            dist_parts.append(torch.where(has_p, dmin, 0.0))
            prev_parts.append(has_p)
        raw_d, has_prev = torch.cat(dist_parts, dim=0), torch.cat(prev_parts, dim=0)
        bmax = _scatter_bucket_max(raw_d, buckets, valid & has_prev)
        first_fill = torch.where(torch.isfinite(bmax) & (bmax > 0.0), bmax, torch.ones_like(bmax))
        return torch.where(valid, torch.where(has_prev, raw_d, first_fill), 0.0).reshape(x.shape[:-1])

    inv_flag = (~valid).long().unsqueeze(1)
    bf_keys = torch.cat((inv_flag, buckets, frames.unsqueeze(1)), dim=1)
    bf_ord = _stable_lex_sort(bf_keys)
    bf_starts, bf_groups = _group_ids_from_sorted(bf_keys[bf_ord])
    pos = torch.arange(n, device=x.device, dtype=torch.int64)
    local_rank = torch.zeros(n, dtype=torch.int64, device=x.device).scatter(
        0, bf_ord, pos - torch.where(bf_starts, pos, 0).cummax(0).values
    )
    bf_gid = torch.zeros(n, dtype=torch.int64, device=x.device).scatter(0, bf_ord, bf_groups)
    bf_cnt = f.new_zeros(n).scatter_add(0, bf_gid, valid.float())
    bf_mean = f.new_zeros(f.shape).index_add(0, bf_gid, f) / bf_cnt.clamp_min(1.0)[:, None]
    g_bkt = torch.zeros_like(buckets).index_copy(0, bf_groups, buckets[bf_ord])
    g_frame = torch.zeros(n, dtype=torch.int64, device=x.device).index_copy(0, bf_groups, frames[bf_ord])
    g_has_prev = torch.zeros(n, dtype=torch.bool, device=x.device)
    if n > 1:
        g_val = bf_cnt > 0
        g_has_prev[1:] = g_val[1:] & g_val[:-1] & (g_bkt[1:] == g_bkt[:-1]).all(dim=-1) & (g_frame[1:] == g_frame[:-1] + 1)
    token_has_prev = valid & g_has_prev[bf_gid]
    prev_mean = bf_mean[(bf_gid - 1).clamp_min(0)]

    p_ord = _stable_lex_sort(torch.cat((inv_flag, buckets, local_rank.unsqueeze(1), frames.unsqueeze(1)), dim=1))
    aligned_s = torch.zeros(n, dtype=torch.bool, device=x.device)
    prev_s = p_ord.clone()
    if n > 1:
        same_br = (
            valid[p_ord[1:]] & valid[p_ord[:-1]]
            & (buckets[p_ord[1:]] == buckets[p_ord[:-1]]).all(dim=-1)
            & (local_rank[p_ord[1:]] == local_rank[p_ord[:-1]])
            & (frames[p_ord[1:]] == frames[p_ord[:-1]] + 1)
        )
        aligned_s[1:] = same_br
        prev_s[1:] = torch.where(same_br, p_ord[:-1], p_ord[1:])
    has_aligned = torch.zeros(n, dtype=torch.bool, device=x.device).scatter(0, p_ord, aligned_s)
    prev_tok = torch.arange(n, dtype=torch.int64, device=x.device).scatter(0, p_ord, prev_s)
    ref_feat = torch.where(has_aligned[:, None], f[prev_tok], prev_mean)

    if mode == "cosine_diff":
        nov = (0.5 * (1.0 - (fn * F.normalize(ref_feat, dim=-1)).sum(dim=-1))).clamp(0.0, 1.0)
        return torch.where(valid, torch.where(token_has_prev, nov, torch.ones_like(nov)), 0.0).reshape(x.shape[:-1])
    raw_l2 = (f - ref_feat).norm(dim=-1)
    bmax = _scatter_bucket_max(raw_l2, buckets, valid & token_has_prev)
    first_fill = torch.where(torch.isfinite(bmax) & (bmax > 0.0), bmax, torch.ones_like(bmax))
    return torch.where(valid, torch.where(token_has_prev, raw_l2, first_fill), 0.0).reshape(x.shape[:-1])


def _left_neighbor_novelty(f: Tensor, buckets: Tensor, valid: Tensor) -> Tensor:
    n = f.shape[0]
    if n == 0:
        return f.new_empty(0)
    fn = F.normalize(f, dim=-1)
    order = _stable_lex_sort(torch.cat(((~valid).long().unsqueeze(1), buckets), dim=1))
    nov_s = torch.ones(n, dtype=torch.float32, device=f.device)
    if n > 1:
        same = valid[order[1:]] & valid[order[:-1]] & (buckets[order[1:]] == buckets[order[:-1]]).all(dim=-1)
        cos = (fn[order[1:]] * fn[order[:-1]]).sum(dim=-1)
        nov_s[1:] = torch.where(same, (0.5 * (1.0 - cos)).clamp(0.0, 1.0), 1.0)
    return torch.where(valid, torch.zeros(n, dtype=torch.float32, device=f.device).scatter(0, order, nov_s), 0.0)


def adjacent_similarity_merge(
    x: Tensor,
    num_out: int,
    *,
    bucket_ids: Tensor | None = None,
    frame_ids: Tensor | None = None,
    valid_mask: Tensor | None = None,
    protected_mask: Tensor | None = None,
    mass: Tensor | None = None,
    apply_merge: bool = False,
    host_valid_count: int | None = None,
) -> MergePlan:
    """Zero-sync adjacent similarity merging into `num_out` anchors within each bucket."""
    if x.ndim != 2 or num_out < 0:
        raise ValueError("expected [N, D] features and nonnegative num_out")
    n = x.shape[0]
    eff_valid_n = n if host_valid_count is None else int(host_valid_count)
    if not 0 <= eff_valid_n <= n:
        raise ValueError("expected 0 <= host_valid_count <= N")
    k = min(int(num_out), eff_valid_n)
    f, buckets, valid = _flat_video_inputs(x, bucket_ids, valid_mask)
    prot = None if protected_mask is None else protected_mask.to(device=x.device, dtype=torch.bool).reshape(n)
    if k == 0:
        return anchor_recycle_merge(x, torch.empty(0, dtype=torch.int64, device=x.device), bucket_ids=buckets, valid_mask=valid, mass=mass, apply_merge=apply_merge)
    left_nov = _left_neighbor_novelty(f, buckets, valid)
    scores = left_nov if frame_ids is None else temporal_change(f, frame_ids, bucket_ids=buckets, mode="cosine_diff", valid_mask=valid, aligned=True) + 1e-3 * left_nov
    keep_idx = topk_preserve_order(scores, k, valid_mask=valid, protected_mask=prot, descending=True)
    merge_buckets = buckets
    if prot is not None:
        prot_col = torch.where(prot, torch.arange(1, n + 1, device=x.device, dtype=torch.int64), torch.zeros(n, device=x.device, dtype=torch.int64))
        merge_buckets = torch.cat((buckets, prot_col.unsqueeze(1)), dim=1)
    return anchor_recycle_merge(x, keep_idx, bucket_ids=merge_buckets, valid_mask=valid, mode="nearest_cosine", mass=mass, apply_merge=apply_merge)


def dynamic_semantic_chunk(
    x: Tensor,
    frame_ids: Tensor,
    num_chunks: int,
    *,
    bucket_ids: Tensor | None = None,
    valid_mask: Tensor | None = None,
) -> Tensor:
    """Zero-sync semantic event segmentation via adjacent-frame cosine discontinuities."""
    if num_chunks < 1:
        raise ValueError(f"num_chunks must be >= 1, got {num_chunks}")
    f, buckets, valid = _flat_video_inputs(x, bucket_ids, valid_mask)
    n = f.shape[0]
    if n == 0:
        return torch.empty(x.shape[:-1], dtype=torch.int64, device=x.device)
    if num_chunks == 1:
        return torch.zeros(x.shape[:-1], dtype=torch.int64, device=x.device)

    frames = frame_ids.reshape(n).to(device=x.device, dtype=torch.int64)
    bf_keys = torch.cat(((~valid).long().unsqueeze(1), buckets, frames.unsqueeze(1)), dim=1)
    bf_ord = _stable_lex_sort(bf_keys)
    _, bf_groups = _group_ids_from_sorted(bf_keys[bf_ord])
    bf_gid = torch.zeros(n, dtype=torch.int64, device=x.device).scatter(0, bf_ord, bf_groups)
    bf_cnt = f.new_zeros(n).scatter_add(0, bf_gid, valid.float())
    g_valid = bf_cnt > 0
    g_mean = F.normalize(f.new_zeros(f.shape).index_add(0, bf_gid, f) / bf_cnt.clamp_min(1.0)[:, None], dim=-1)
    g_bkt = torch.zeros_like(buckets).index_copy(0, bf_groups, buckets[bf_ord])

    bkt_start = torch.ones(n, dtype=torch.bool, device=x.device)
    disc = torch.full((n,), -torch.inf, dtype=torch.float32, device=x.device)
    if n > 1:
        same_bkt = g_valid[1:] & g_valid[:-1] & (g_bkt[1:] == g_bkt[:-1]).all(dim=-1)
        bkt_start[1:] = ~same_bkt
        disc[1:] = torch.where(same_bkt, (0.5 * (1.0 - (g_mean[1:] * g_mean[:-1]).sum(dim=-1))).clamp(0.0, 1.0), -torch.inf)
    g_bkt_id = (bkt_start.long().cumsum(0) - 1).clamp_min(0)

    d_ord = torch.argsort(disc, descending=True, stable=True)
    d_ord = d_ord[torch.argsort(g_bkt_id[d_ord], stable=True)]
    s_bkt = g_bkt_id[d_ord]
    pos = torch.arange(n, device=x.device, dtype=torch.int64)
    s_start = torch.cat((torch.ones(1, dtype=torch.bool, device=x.device), s_bkt[1:] != s_bkt[:-1]))
    s_rank = pos - torch.where(s_start, pos, 0).cummax(0).values
    is_cut = torch.zeros(n, dtype=torch.bool, device=x.device).scatter(0, d_ord, torch.isfinite(disc[d_ord]) & (s_rank < num_chunks - 1))
    cut_cs = is_cut.long().cumsum(0)
    g_chunk = (cut_cs - torch.where(bkt_start, cut_cs, 0).cummax(0).values).clamp(0, num_chunks - 1)
    return torch.where(valid, g_chunk[bf_gid], torch.zeros_like(frames)).reshape(x.shape[:-1])
