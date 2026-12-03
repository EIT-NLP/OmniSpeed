# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Differentiable within-bucket update sharing and stateless patch reuse."""

import torch
from torch.nn import functional as F

__all__ = ["carrier_update_share", "patch_recompute_or_reuse"]


def carrier_update_share(x, carrier_idx, delta_carriers, *, bucket_ids=None,
                         valid_mask=None, similarity_temp=1.0, top_m=None, chunk_size=2048):
    """Share cosine-weighted carrier updates in bounded tiles, preserving carriers exactly."""
    if similarity_temp <= 0 or chunk_size <= 0:
        raise ValueError("similarity_temp and chunk_size must be positive")
    if top_m is not None and int(top_m) <= 0:
        raise ValueError("top_m must be positive when specified")
    if x.ndim not in (2, 3):
        raise ValueError("x must be [N, D] or [B, L, D]")
    if delta_carriers.ndim != x.ndim:
        raise ValueError("delta_carriers must have the same rank as x")
    squeeze = x.ndim == 2
    xb = x.unsqueeze(0) if squeeze else x
    idx = carrier_idx.unsqueeze(0) if squeeze else carrier_idx
    delta = delta_carriers.unsqueeze(0) if squeeze else delta_carriers
    bsz, length, width = xb.shape
    if idx.ndim != 2 or idx.shape[0] != bsz or delta.shape[:2] != idx.shape:
        raise ValueError("Carrier indices and deltas must match the batch and carrier dimensions")
    idx = idx.to(device=x.device, dtype=torch.int64)
    valid = torch.ones((bsz, length), dtype=torch.bool, device=x.device) if valid_mask is None else valid_mask.to(x.device, torch.bool).reshape(bsz, length)
    buckets = torch.zeros((bsz, length), dtype=torch.int64, device=x.device) if bucket_ids is None else bucket_ids.to(x.device).reshape(bsz, length)
    if idx.shape[1] == 0 or length == 0:
        out = torch.zeros((*xb.shape[:2], delta.shape[-1]), device=x.device, dtype=delta.dtype)
        out = out + (xb[:, :0].sum() + delta[:, :0].sum()).to(delta.dtype)
        return out[0] if squeeze else out
    safe = idx.clamp(0, max(0, length - 1))
    carrier_valid = (idx >= 0) & (idx < length) & valid.gather(1, safe)
    carriers = xb.gather(1, safe[..., None].expand(-1, -1, width))
    cn = F.normalize(carriers.float(), dim=-1)
    cb = buckets.gather(1, safe)
    delta_safe = torch.where(carrier_valid[..., None], delta.float(), 0.0)
    chunks = []
    for start in range(0, length, chunk_size):
        stop = min(length, start + chunk_size)
        sim = F.normalize(xb[:, start:stop].float(), dim=-1) @ cn.transpose(1, 2)
        allow = (buckets[:, start:stop, None] == cb[:, None, :]) & carrier_valid[:, None, :] & valid[:, start:stop, None]
        logits = (sim / similarity_temp).masked_fill(~allow, float("-inf"))
        if top_m is not None and 0 < int(top_m) < idx.shape[1]:
            chosen = logits.topk(int(top_m), dim=-1).indices
            top_mask = torch.zeros_like(allow).scatter_(-1, chosen, True)
            allow = allow & top_mask
            logits = logits.masked_fill(~allow, float("-inf"))
        has_carrier = allow.any(-1, keepdim=True)
        weights = torch.softmax(torch.where(has_carrier, logits, 0), dim=-1)
        weights = weights * has_carrier.to(weights.dtype)
        chunks.append((weights @ delta_safe).to(delta.dtype))
    out = torch.cat(chunks, dim=1)
    # Use an extra slot so invalid carriers never overwrite token zero.
    dst = torch.where(carrier_valid, idx, length)
    out = torch.cat((out, out.new_zeros((bsz, 1, delta.shape[-1]))), dim=1)
    out = out.scatter(1, dst[..., None].expand_as(delta), delta)[:, :length]
    return out[0] if squeeze else out


def patch_recompute_or_reuse(x_cur, x_prev, prev_out, *, keep_count,
                             recompute_fn, bucket_ids=None, valid_mask=None):
    """Recompute the most changed patches; indices address flattened token order.

    Bucket identifiers are validated; selection uses a global change budget.
    The callback receives [K, D] for partial computation and the original input
    for full computation, along with ascending flat token indices in both cases.
    """
    from omnispeed.compressors.functional._routing_ops import dynamic_token_route_mask

    flat = x_cur.reshape(-1, x_cur.shape[-1])
    n = flat.shape[0]
    if (x_prev is None or prev_out is None or x_cur.shape != x_prev.shape
            or prev_out.shape[:-1] != x_cur.shape[:-1] or keep_count >= n):
        idx = torch.arange(n, dtype=torch.int64, device=x_cur.device)
        return recompute_fn(x_cur, idx), idx
    if keep_count <= 0:
        return prev_out, torch.empty(0, dtype=torch.int64, device=x_cur.device)
    score = torch.nan_to_num((flat.float() - x_prev.reshape_as(flat).float()).square().mean(-1))
    if bucket_ids is not None:
        buckets = bucket_ids.to(x_cur.device).reshape(-1)
        # Bucket identity is deliberately not used as a tensor-sized host loop.
        # Equal scores retain the original order, including across buckets.
        if buckets.shape != score.shape:
            raise ValueError("bucket_ids must match the token shape")
    _, idx = dynamic_token_route_mask(score, keep_count, valid_mask=None if valid_mask is None else valid_mask.reshape(-1))
    updates = recompute_fn(flat.index_select(0, idx), idx)
    out = prev_out.reshape(n, -1).index_copy(0, idx, updates.reshape(idx.shape[0], -1).to(dtype=prev_out.dtype))
    return out.reshape_as(prev_out), idx
