# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Shared Sparse-MoE routing math and dual-layout expert dispatch.

Layer L3 (`omnispeed.compressors`): depends ONLY on `omnispeed.core`, `torch`, and stdlib.
Consumed by L3 (`compressors/ops_moe.py`) and L4 (`_runtime/ffn.py`) without violating one-way layer isolation.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from typing import Any, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from omnispeed.core.layout import Modality
from omnispeed.core.modality import canonical_scope, media_modalities, scope_modality_codes
from omnispeed.core.regions import modality_mask
from omnispeed.core.types import ConfigValidationError, Replace, ScopeSpec, Skip


def resolve_moe_scope_mask(
    mod_1d: torch.Tensor,
    scope: ScopeSpec | None,
    *,
    device: torch.device,
) -> torch.Tensor:
    """Return `[N]` boolean mask matching `scope` on `mod_1d` with zero GPU->CPU sync."""
    eff = "all" if scope is None else scope
    if isinstance(eff, torch.Tensor):
        if eff.dtype == torch.bool:
            return eff.to(device=device).reshape(-1)
        out = torch.zeros(int(mod_1d.shape[0]), dtype=torch.bool, device=device)
        out.index_fill_(0, eff.to(device=device, dtype=torch.int64).reshape(-1), True)
        return out
    sc = canonical_scope(eff)
    if sc == "all":
        return torch.ones(int(mod_1d.shape[0]), dtype=torch.bool, device=device)
    if sc == "text":
        return (mod_1d == int(Modality.TEXT)) | (mod_1d == int(Modality.SYSTEM))
    if sc == "media":
        return modality_mask(mod_1d, media_modalities(), include_custom_media=True)
    codes = scope_modality_codes(sc)
    if codes is None:
        raise ConfigValidationError(f"Unsupported MoE Region.token_scope={scope!r}.")
    return modality_mask(mod_1d, codes)


def build_moe_routing_constraints(
    mod_1d: torch.Tensor,
    skips: Sequence[Skip],
    replaces: Sequence[Replace],
    *,
    num_experts: int,
    k_full: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, tuple[int, ...] | None]:
    """Compile `[N, E]` allow mask, `[N]` effective top-k, and statically active expert indices (zero-sync)."""
    n_rows = int(mod_1d.shape[0])
    allow = torch.ones((n_rows, num_experts), dtype=torch.bool, device=device)
    eff_k = torch.full((n_rows,), int(k_full), dtype=torch.int64, device=device)
    global_disabled: set[int] = set()

    for sk in skips:
        exp_spec = sk.region.experts
        if exp_spec is None:
            continue
        if isinstance(exp_spec, torch.Tensor):
            raise ConfigValidationError("1D Tensor Region.experts is unsupported in OmniSpeed v1.0; use tuple[int, ...] or 'all'.")
        dis_tuple = tuple(range(num_experts)) if exp_spec == "all" else tuple(int(e) for e in exp_spec if 0 <= int(e) < num_experts)
        if not dis_tuple:
            continue
        row_m = resolve_moe_scope_mask(mod_1d, sk.region.token_scope, device=device)
        if sk.region.token_scope in (None, "all"):
            global_disabled.update(dis_tuple)
        dis_idx = torch.tensor(dis_tuple, dtype=torch.int64).to(device=device, non_blocking=True)
        col_m = torch.zeros(num_experts, dtype=torch.bool, device=device)
        col_m.index_fill_(0, dis_idx, True)
        allow = allow & (~(row_m[:, None] & col_m[None, :]))

    for rep in replaces:
        p_dict = dict(rep.params)
        if "top_k" not in p_dict:
            raise ConfigValidationError(f"Replace(variant='moe_topk') requires params['top_k'], got {p_dict!r}.")
        static_k = max(1, min(int(k_full), int(p_dict["top_k"])))
        row_m = resolve_moe_scope_mask(mod_1d, rep.region.token_scope, device=device)
        pt_k = p_dict.get("per_token_top_k")
        if isinstance(pt_k, torch.Tensor):
            k_vec = pt_k.to(device=device, dtype=torch.int64).reshape(-1).clamp(min=1, max=static_k)
            if int(k_vec.shape[0]) != n_rows:
                raise ConfigValidationError(f"per_token_top_k length {int(k_vec.shape[0])} != MoE row count {n_rows}.")
            eff_k = torch.where(row_m, torch.minimum(eff_k, k_vec), eff_k)
        else:
            eff_k = torch.where(row_m, torch.minimum(eff_k, torch.full_like(eff_k, static_k)), eff_k)

    active_static: tuple[int, ...] | None = None
    if global_disabled:
        active_static = tuple(e for e in range(num_experts) if e not in global_disabled)
    return allow, eff_k, active_static


def compute_moe_routing(
    raw_logits: torch.Tensor,
    allow_mask: torch.Tensor,
    eff_k_rows: torch.Tensor,
    *,
    k_full: int,
    num_experts: int,
    norm_topk_prob: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Zero-sync sentinel-class MoE routing: mask -> logits topk -> safe softmax/renorm -> sentinel class `E`."""
    k_sel = min(int(k_full), int(num_experts))
    masked = raw_logits.to(torch.float32).masked_fill(~allow_mask, float("-inf"))
    # Select top-k in logits domain so underflowed probs (0.0) never tie with `-inf` masked experts:
    top_logits, top_idx = torch.topk(masked, k=k_sel, dim=-1)
    slot_arange = torch.arange(k_sel, device=raw_logits.device, dtype=torch.int64)[None, :]
    slot_valid = (slot_arange < eff_k_rows[:, None]) & torch.isfinite(top_logits)
    row_has_valid = slot_valid.any(dim=-1, keepdim=True)
    if norm_topk_prob:
        safe_top = torch.where(slot_valid, top_logits, torch.full_like(top_logits, float("-inf")))
        safe_top = torch.where(row_has_valid, safe_top, torch.zeros_like(safe_top))
        w_kept = torch.where(slot_valid, torch.softmax(safe_top, dim=-1), torch.zeros_like(top_logits))
    else:
        any_allowed = allow_mask.any(dim=-1, keepdim=True)
        safe_masked = torch.where(any_allowed, masked, torch.zeros_like(masked))
        probs = torch.where(any_allowed, torch.softmax(safe_masked, dim=-1), torch.zeros_like(masked))
        top_w = probs.gather(-1, top_idx)
        w_kept = torch.where(slot_valid, top_w, torch.zeros_like(top_w))
    idx_eff = torch.where(slot_valid, top_idx, torch.full_like(top_idx, int(num_experts)))
    return w_kept.to(raw_logits.dtype), idx_eff, slot_valid


def _add_shared_expert(flat_x: torch.Tensor, moe_block: nn.Module, out: torch.Tensor) -> torch.Tensor:
    sh = getattr(moe_block, "shared_expert", None)
    if sh is None:
        return out
    sh_out = sh(flat_x)
    sh_gate = getattr(moe_block, "shared_expert_gate", None)
    if sh_gate is not None:
        sh_out = torch.sigmoid(sh_gate(flat_x)) * sh_out
    return out + sh_out.to(out.dtype)


def dispatch_moe_experts(
    flat_x: torch.Tensor,
    moe_block: nn.Module,
    routing_weights: torch.Tensor,
    idx_eff: torch.Tensor,
    *,
    num_experts: int,
    active_experts_static: tuple[int, ...] | None = None,
    prefer_ref: bool = False,
) -> torch.Tensor:
    """Execute MoE experts for both `fused_3d` (`Qwen3-VL-MoE`) and `module_list` (`Qwen3-Omni-MoE`/`TinyMoEMLP`)."""
    n_rows, hidden_dim = int(flat_x.shape[0]), int(flat_x.shape[-1])
    if n_rows == 0:
        return flat_x.new_zeros((0, hidden_dim))
    dev = flat_x.device
    experts = moe_block.experts

    # Layout A: fused 3D parameter bank (`gate_up_proj: [E, H, 2I]`, `down_proj: [E, I, H]`):
    if hasattr(experts, "gate_up_proj") and hasattr(experts, "down_proj"):
        act_fn = getattr(experts, "act_fn", F.silu)
        if active_experts_static is not None and not active_experts_static:
            return _add_shared_expert(flat_x, moe_block, torch.zeros_like(flat_x))
        # True sparse hit-expert dispatch for large `E > 16` (0-GEMM on dropped/unrouted slots & avoids [E, N, 2I] OOM):
        if not prefer_ref and num_experts > 16:
            expert_mask = F.one_hot(idx_eff, num_classes=num_experts + 1).permute(2, 1, 0)[:num_experts]
            out_fp32 = torch.zeros((n_rows, hidden_dim), dtype=torch.float32, device=dev)
            hit_list = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero().squeeze(-1).tolist()  # check_public: allow-cold-sync
            active_set = set(active_experts_static) if active_experts_static is not None else None
            for e_i in hit_list:
                if active_set is not None and e_i not in active_set:
                    continue
                slot_pos, tok_pos = torch.where(expert_mask[e_i])
                cur_x = flat_x.index_select(0, tok_pos)
                gu = torch.matmul(cur_x, experts.gate_up_proj[e_i])
                g_part, u_part = gu.chunk(2, dim=-1)
                cur_y = torch.matmul(u_part * act_fn(g_part), experts.down_proj[e_i]).to(torch.float32)
                cur_y = cur_y * routing_weights[tok_pos, slot_pos, None].to(torch.float32)
                out_fp32.index_add_(0, tok_pos, cur_y)
            return _add_shared_expert(flat_x, moe_block, out_fp32.to(flat_x.dtype))

        w_ext = torch.zeros((n_rows, num_experts + 1), dtype=torch.float32, device=dev)
        w_ext.scatter_add_(1, idx_eff, routing_weights.to(torch.float32))
        w_dense = w_ext[:, :num_experts]
        if active_experts_static is not None:
            e_idx_t = torch.tensor(active_experts_static, dtype=torch.int64).to(device=dev, non_blocking=True)
            gu_w = experts.gate_up_proj.index_select(0, e_idx_t)
            dn_w = experts.down_proj.index_select(0, e_idx_t)
            w_sub = w_dense.index_select(1, e_idx_t)
            n_act = len(active_experts_static)
        else:
            gu_w = experts.gate_up_proj
            dn_w = experts.down_proj
            w_sub = w_dense
            n_act = num_experts
        x_exp = flat_x.unsqueeze(0).expand(n_act, n_rows, hidden_dim)
        gate_up = torch.bmm(x_exp, gu_w)
        g_part, u_part = gate_up.chunk(2, dim=-1)
        exp_out = torch.bmm(u_part * act_fn(g_part), dn_w).to(torch.float32)
        out = (exp_out * w_sub.transpose(0, 1).unsqueeze(-1)).sum(dim=0).to(flat_x.dtype)
        return _add_shared_expert(flat_x, moe_block, out)

    # Layout B: `nn.ModuleList` independent expert MLPs (`Qwen3-Omni-MoE` / `TinyMoEMLP`):
    if isinstance(experts, nn.ModuleList):
        # Zero-sync dense path for small expert counts (`TinyMoEMLP`) or explicit `prefer_ref`:
        if prefer_ref or num_experts <= 16:
            w_ext = torch.zeros((n_rows, num_experts + 1), dtype=torch.float32, device=dev)
            w_ext.scatter_add_(1, idx_eff, routing_weights.to(torch.float32))
            w_dense = w_ext[:, :num_experts]
            iter_ids = active_experts_static if active_experts_static is not None else range(num_experts)
            out_fp32 = torch.zeros((n_rows, hidden_dim), dtype=torch.float32, device=dev)
            for e_i in iter_ids:
                out_fp32 = out_fp32 + experts[e_i](flat_x).to(torch.float32) * w_dense[:, e_i : e_i + 1]
            return _add_shared_expert(flat_x, moe_block, out_fp32.to(flat_x.dtype))

        # Sparse expert-hit dispatch (drops sentinel class `E` & unhit experts; mirrors upstream HF `ModuleList` exemption):
        expert_mask = F.one_hot(idx_eff, num_classes=num_experts + 1).permute(2, 1, 0)[:num_experts]
        out_fp32 = torch.zeros((n_rows, hidden_dim), dtype=torch.float32, device=dev)
        hit_list = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero().squeeze(-1).tolist()  # check_public: allow-cold-sync
        active_set = set(active_experts_static) if active_experts_static is not None else None
        for e_i in hit_list:
            if active_set is not None and e_i not in active_set:
                continue
            slot_pos, tok_pos = torch.where(expert_mask[e_i])
            cur_x = flat_x.index_select(0, tok_pos)
            cur_y = experts[e_i](cur_x).to(torch.float32) * routing_weights[tok_pos, slot_pos, None].to(torch.float32)
            out_fp32.index_add_(0, tok_pos, cur_y)
        return _add_shared_expert(flat_x, moe_block, out_fp32.to(flat_x.dtype))

    raise ConfigValidationError(f"Unsupported Sparse-MoE experts container type: {type(experts).__name__}.")


def slice_moe_replaces_for_rows(replaces: Sequence[Replace], row_idx: torch.Tensor, device: torch.device) -> list[Replace]:
    """Slice any 1D `per_token_top_k` tensor in MoE `Replace` actions without mutating user Actions."""
    from dataclasses import replace as _dc_replace

    sliced: list[Replace] = []
    for rep in replaces:
        p_d = dict(rep.params)
        pt_k = p_d.get("per_token_top_k")
        if isinstance(pt_k, torch.Tensor):
            p_d["per_token_top_k"] = pt_k.to(device=device).reshape(-1).index_select(0, row_idx)
            sliced.append(_dc_replace(rep, params=tuple(p_d.items())))
        else:
            sliced.append(rep)
    return sliced


def compute_union_skip_active_count(
    mmap: Any,
    skips: Sequence[Skip],
    n_flat: int,
) -> tuple[bool, int | None]:
    """Return `(skip_all, exact_host_active_count_or_None)` deduplicating overlaps & PAD (zero-sync)."""
    skip_mod_codes: set[int] = set()
    for sk in skips:
        t_sc = sk.region.token_scope or "all"
        if isinstance(t_sc, torch.Tensor):
            return False, None
        c_sc = canonical_scope(t_sc)
        if c_sc == "all":
            return True, 0
        if c_sc == "text":
            skip_mod_codes.update((int(Modality.TEXT), int(Modality.SYSTEM)))
        elif c_sc == "media":
            skip_mod_codes.update(int(m) for m in media_modalities())
            if mmap.host_modality_counts is not None:
                skip_mod_codes.update(int(mc) for mc in mmap.host_modality_counts if int(mc) >= 16)
        else:
            codes = scope_modality_codes(c_sc)
            if codes is None:
                return False, None
            skip_mod_codes.update(int(m) for m in codes)
    if mmap.host_modality_counts is None:
        return False, None
    pad_cnt = n_flat - int(mmap.host_valid_count) if mmap.has_padding else 0
    sk_valid = sum(int(mmap.count(mc)) for mc in skip_mod_codes)
    return False, max(0, n_flat - pad_cnt - sk_valid)


__all__ = [
    "build_moe_routing_constraints",
    "compute_moe_routing",
    "compute_union_skip_active_count",
    "dispatch_moe_experts",
    "resolve_moe_scope_mask",
    "slice_moe_replaces_for_rows",
]
