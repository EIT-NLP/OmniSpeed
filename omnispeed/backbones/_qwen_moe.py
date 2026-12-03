# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Shared Sparse-MoE helpers for `Qwen3-VL-MoE` and `Qwen3-Omni-MoE` backbones.

Layer L2 (`omnispeed.backbones`): depends ONLY on `omnispeed.core`, `omnispeed.backbones.*`,
`torch`, and stdlib at top-level.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from typing import Any, Callable, Mapping

import torch
from torch.nn import functional as F

from omnispeed.core.state import RequestState
from omnispeed.core.types import LayerFFNSchema


def build_qwen_moe_ffn_schemas(text_cfg: Mapping[str, Any]) -> tuple[LayerFFNSchema, ...]:
    """Build per-layer `LayerFFNSchema` descriptors for Qwen3 MoE causal decoders."""
    num_layers = int(text_cfg["num_hidden_layers"])
    dense_inter = int(text_cfg.get("intermediate_size", 0) or 0)
    num_experts = int(text_cfg.get("num_experts", 0) or 0)
    top_k = int(text_cfg.get("num_experts_per_tok", 8) or 8)
    moe_inter = int(text_cfg.get("moe_intermediate_size", dense_inter) or dense_inter)
    sparse_step = max(1, int(text_cfg.get("decoder_sparse_step", 1) or 1))
    mlp_only = {int(x) for x in (text_cfg.get("mlp_only_layers") or ())}
    shared_inter = int(text_cfg.get("shared_expert_intermediate_size", 0) or 0)
    has_shared = shared_inter > 0
    return tuple(
        LayerFFNSchema(
            layer_idx=i,
            is_moe=True,
            num_experts=num_experts,
            num_experts_per_tok=top_k,
            moe_inter_size=moe_inter,
            dense_inter_size=dense_inter,
            has_shared_expert=has_shared,
            shared_expert_inter_size=shared_inter,
        )
        if (num_experts > 0 and (i not in mlp_only) and ((i + 1) % sparse_step == 0))
        else LayerFFNSchema(layer_idx=i, is_moe=False, dense_inter_size=dense_inter)
        for i in range(num_layers)
    )


def finalize_qwen_moe_router_and_aux_loss(
    *,
    req_state: RequestState,
    text_cfg_obj: Any,
    want_router_logits: bool,
    load_balancing_loss_fn: Callable[..., Any] | None,
    labels: torch.Tensor | None,
    loss: torch.Tensor | None,
) -> tuple[tuple[torch.Tensor, ...] | None, torch.Tensor | None, torch.Tensor | None]:
    """Collect MoE `router_logits` across active layers and compute sync-free `aux_loss`."""
    if not want_router_logits:
        return None, None, loss

    by_layer: dict[Any, tuple[torch.Tensor, torch.Tensor | None]] = req_state.step_cache.get("_moe_router_by_layer", {})
    if by_layer:
        ordered_items = [by_layer[k] for k in sorted(by_layer.keys(), key=lambda x: (str(x[0]), int(x[1])) if isinstance(x, tuple) else ("", int(x)))]
    else:
        raw_list = req_state.step_cache.get("_moe_router_logits_list", [])
        ordered_items = [(r, None) for r in raw_list if isinstance(r, torch.Tensor)]

    router_tup = tuple(r for r, _ in ordered_items if isinstance(r, torch.Tensor))
    if not router_tup:
        return router_tup, None, loss

    num_experts = int(getattr(text_cfg_obj, "num_experts", 0) or 0)
    top_k = int(getattr(text_cfg_obj, "num_experts_per_tok", 2) or 2)
    coef = float(getattr(text_cfg_obj, "router_aux_loss_coef", 0.001) or 0.0)
    aux_loss: torch.Tensor | None = None

    if num_experts > 0:
        dev = router_tup[0].device
        eff_k = min(top_k, num_experts)
        sum_f = torch.zeros((eff_k, num_experts), dtype=torch.float32, device=dev)
        sum_p = torch.zeros((num_experts,), dtype=torch.float32, device=dev)
        tot_tok = torch.zeros((), dtype=torch.float32, device=dev)
        for r_l, v_mask_l in ordered_items:
            if not isinstance(r_l, torch.Tensor) or r_l.numel() == 0:
                continue
            probs = torch.softmax(r_l.to(device=dev, dtype=torch.float32), dim=-1)
            _, sel = torch.topk(probs, k=eff_k, dim=-1)
            mask_k = F.one_hot(sel, num_classes=num_experts).to(torch.float32)
            if v_mask_l is not None and v_mask_l.numel() == int(r_l.shape[0]):
                vm = v_mask_l.to(device=dev, dtype=torch.float32).reshape(-1, 1)
                sum_f = sum_f + (mask_k * vm.unsqueeze(1)).sum(dim=0)
                sum_p = sum_p + (probs * vm).sum(dim=0)
                tot_tok = tot_tok + vm.sum()
            else:
                sum_f = sum_f + mask_k.sum(dim=0)
                sum_p = sum_p + probs.sum(dim=0)
                tot_tok = tot_tok + float(int(r_l.shape[0]))
        denom = tot_tok.clamp(min=1.0)
        bar_f = sum_f / denom
        bar_p = sum_p / denom
        aux_loss = ((bar_f * bar_p.unsqueeze(0)).sum() * float(num_experts)).to(router_tup[0].dtype)

    if labels is not None and loss is not None and aux_loss is not None and coef != 0.0:
        loss = loss + coef * aux_loss.to(loss.device)
    return router_tup, aux_loss, loss


__all__ = [
    "build_qwen_moe_ffn_schemas",
    "finalize_qwen_moe_router_and_aux_loss",
]
