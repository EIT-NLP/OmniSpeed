# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""`OpImpl` wrapper for Sparse-MoE `Region.experts` routing (`Skip(experts)` + `Replace(moe_topk)`).

Layer L3 (`omnispeed.compressors`): depends ONLY on `omnispeed.core`, `torch`, and stdlib.
Zero `triton` import and zero private attribute access.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from typing import Any, Sequence

import torch
from torch import nn

from omnispeed.compressors.ops import OpImpl
from omnispeed.compressors._moe_math import (
    build_moe_routing_constraints,
    compute_moe_routing,
    dispatch_moe_experts,
)
from omnispeed.core.types import Replace, Skip


def _moe_route_core(
    hidden_states: torch.Tensor,
    moe_block: nn.Module,
    mod_1d: torch.Tensor,
    skips: Sequence[Skip],
    replaces: Sequence[Replace],
    *,
    num_experts: int,
    k_full: int,
    norm_topk_prob: bool,
    prefer_ref_dispatch: bool,
) -> tuple[tuple[torch.Tensor, torch.Tensor, torch.Tensor], int, int, int | None]:
    orig_shape = hidden_states.shape
    flat_x = hidden_states.reshape(-1, int(orig_shape[-1]))
    n_rows = int(flat_x.shape[0])
    dev = flat_x.device
    raw_logits = moe_block.gate(flat_x)
    if n_rows == 0:
        empty_valid = torch.zeros((0, min(k_full, num_experts)), dtype=torch.bool, device=dev)
        return (flat_x.view(orig_shape), raw_logits, empty_valid), 0, 0, 0
    allow_mask, eff_k, active_static = build_moe_routing_constraints(
        mod_1d, skips, replaces, num_experts=num_experts, k_full=k_full, device=dev
    )
    routing_w, idx_eff, slot_valid = compute_moe_routing(
        raw_logits, allow_mask, eff_k, k_full=k_full, num_experts=num_experts, norm_topk_prob=norm_topk_prob
    )
    out_flat = dispatch_moe_experts(
        flat_x,
        moe_block,
        routing_w,
        idx_eff,
        num_experts=num_experts,
        active_experts_static=active_static,
        prefer_ref=prefer_ref_dispatch,
    )
    return (out_flat.view(orig_shape), raw_logits, slot_valid), n_rows, n_rows, n_rows


def _moe_route_ref(*args: Any, **kwargs: Any) -> tuple[Any, int, int, int | None]:
    return _moe_route_core(*args, prefer_ref_dispatch=True, **kwargs)


def _moe_route_accel(*args: Any, **kwargs: Any) -> tuple[Any, int, int, int | None]:
    return _moe_route_core(*args, prefer_ref_dispatch=False, **kwargs)


MOE_ROUTE_OP = OpImpl(name="moe_route", ref_fn=_moe_route_ref, accel_fn=_moe_route_accel)

__all__ = ["MOE_ROUTE_OP"]
