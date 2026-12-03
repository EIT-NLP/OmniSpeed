# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Device-side routing primitives with host-known output cardinalities."""

from functools import lru_cache

import torch

__all__ = ["dynamic_token_route_mask", "hilbert_order_2d", "core_neuron_select"]


def dynamic_token_route_mask(scores, keep_count, *, valid_mask=None, protected_mask=None):
    """Return ascending skip/keep indices per row; protected-count is a caller invariant."""
    if scores.ndim not in (1, 2):
        raise ValueError("scores must be [N] or [B, L]")
    width = scores.shape[-1]
    keep = min(width, max(0, int(keep_count)))
    values = torch.nan_to_num(scores.float(), nan=float("-inf"), posinf=float("inf"), neginf=float("-inf"))
    if valid_mask is None:
        valid = torch.ones_like(scores, dtype=torch.bool)
    else:
        valid = valid_mask.to(scores.device, torch.bool)
        if valid.shape != scores.shape:
            raise ValueError(f"valid_mask shape {tuple(valid.shape)} must match scores shape {tuple(scores.shape)}")
    if protected_mask is None:
        protected = torch.zeros_like(valid)
    else:
        protected = protected_mask.to(scores.device, torch.bool)
        if protected.shape != scores.shape:
            raise ValueError(f"protected_mask shape {tuple(protected.shape)} must match scores shape {tuple(scores.shape)}")
    priority = valid.to(torch.int8) + (protected & valid).to(torch.int8)
    order = values.argsort(dim=-1, descending=True, stable=True)
    by_priority = priority.gather(-1, order).argsort(dim=-1, descending=True, stable=True)
    order = order.gather(-1, by_priority)
    return order[..., keep:].sort(dim=-1).values, order[..., :keep].sort(dim=-1).values


@lru_cache(maxsize=128)
def _hilbert_cpu(height, width):
    side = 1 << (max(height, width, 1) - 1).bit_length()
    def distance(x, y):
        d, scale = 0, side // 2
        while scale:
            rx, ry = int(bool(x & scale)), int(bool(y & scale))
            d += scale * scale * ((3 * rx) ^ ry)
            if ry == 0:
                if rx:
                    x, y = scale - 1 - x, scale - 1 - y
                x, y = y, x
            scale //= 2
        return d
    return tuple(sorted(range(height * width), key=lambda i: distance(i % width, i // width)))


def hilbert_order_2d(height, width, device=None, *, return_rank=False):
    """Clip a power-of-two Hilbert traversal to any nonnegative rectangular grid."""
    h_i, w_i = int(height), int(width)
    if h_i < 0 or w_i < 0:
        raise ValueError("height and width must be nonnegative")
    order = torch.tensor(_hilbert_cpu(h_i, w_i), dtype=torch.int64).to(device=device, non_blocking=True)
    if not return_rank:
        return order
    rank = torch.empty_like(order).scatter_(0, order, torch.arange(order.numel(), device=device))
    return order, rank


def core_neuron_select(activations, keep_channels, *, valid_mask=None, norm="l2"):
    """Aggregate channel salience over valid tokens and return sorted complements."""
    if activations.ndim not in (2, 3) or norm not in ("l1", "l2"):
        raise ValueError("Expected [N, D] or [B, L, D] activations and l1/l2 norm")
    values = torch.nan_to_num(activations.float(), nan=0.0, posinf=0.0, neginf=0.0)
    valid = (
        torch.ones_like(values[..., 0], dtype=torch.bool)
        if valid_mask is None
        else valid_mask.to(values.device, torch.bool).reshape(values.shape[:-1])
    )
    values = torch.where(valid[..., None], values, 0)
    score = (values.abs() if norm == "l1" else values.square()).reshape(-1, values.shape[-1]).sum(0)
    score = score / valid.sum().clamp_min(1)
    return dynamic_token_route_mask(score, keep_channels)
