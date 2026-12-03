# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Host layer schedules and fixed-shape device segment budget allocation."""

import math
from typing import Literal, Sequence

import torch
from torch import Tensor

from omnispeed.core.compressor import allocate_modality_budget
from omnispeed.core.types import ConfigValidationError, ModelSpecProtocol

__all__ = ["allocate_modality_budget", "stage_layer_schedule", "resolve_eligible_layers",
           "resolve_projector_sites", "allocate_segment_budget"]


def stage_layer_schedule(
    num_layers: int, stages: Sequence[int], ratios: Sequence[float] | None = None, *,
    shape: Literal["explicit", "linear", "concave", "pyramid", "step"] = "explicit",
    final_ratio: float = 0.25, relative_to: Literal["initial", "current"] = "initial",
) -> dict[int, float]:
    """Generate stage keep fractions from absolute initial-stream targets.

    Stages are unique ascending zero-based layer numbers. Generated curves use
    stage progress i/len(stages): linear, sqrt-concave, geometric pyramid, or
    a final-stage step. explicit ratios are absolute targets as well. current
    returns consecutive target ratios, whose product is the final target.
    """
    stages = tuple(stages)
    if num_layers < 0 or any(not isinstance(i, int) or i < 0 or i >= num_layers for i in stages):
        raise ValueError("stages must be valid layer indices")
    if tuple(sorted(set(stages))) != stages:
        raise ValueError("stages must be unique and ascending")
    if relative_to not in ("initial", "current") or shape not in ("explicit", "linear", "concave", "pyramid", "step"):
        raise ValueError("unsupported relative_to or schedule shape")
    if not 0 < final_ratio <= 1:
        raise ValueError("final_ratio must be in (0,1]")
    if shape == "explicit":
        if ratios is None or len(ratios) != len(stages):
            raise ValueError("explicit schedule requires one ratio per stage")
        targets = tuple(float(r) for r in ratios)
    else:
        if ratios is not None:
            raise ValueError("ratios are only accepted for explicit schedules")
        targets = []
        for i in range(1, len(stages) + 1):
            p = i / len(stages)
            if shape == "linear":
                value = 1 - (1 - final_ratio) * p
            elif shape == "concave":
                value = 1 - (1 - final_ratio) * math.sqrt(p)
            elif shape == "pyramid":
                value = final_ratio ** p
            else:
                value = final_ratio if i == len(stages) else 1.0
            targets.append(value)
    previous = 1.0
    result = {}
    for layer, target in zip(stages, targets):
        if not 0 < target <= previous:
            raise ValueError("absolute keep ratios must be positive and nonincreasing")
        result[layer] = target if relative_to == "initial" else target / previous
        previous = target
    return result


def resolve_eligible_layers(
    spec: ModelSpecProtocol,
    layers: Sequence[int] | Literal["first_full_attn", "all_full_attn", "all"], *,
    require_full_attn: bool = False, after_layer: int = 0, auto_snap: bool = False,
) -> tuple[tuple[int, ...], tuple[str, ...]]:
    """Resolve decoder layers using state metadata, with explicit fail-fast.

    after_layer is inclusive, matching ModelSpec.first_layer_with_state.
    Automatic full-attention policies filter state-ineligible layers; explicit
    indices are never silently moved unless auto_snap=True. Notes describe
    filtering or snapping without changing the caller's configuration.
    """
    states = spec.layer_state_types
    known = tuple(range(len(states))) if states else tuple(sorted({
        s.layer_idx for s in spec.sites.values()
        if s.component == "llm" and s.layer_idx is not None
    }))

    def full(layer):
        site = spec.sites.get(f"llm.layer.{layer}.attn")
        if site is not None:
            return site.state_kind == "token_kv_cache"
        return (states[layer] if 0 <= layer < len(states) else None) == "token_kv_cache"

    notes = []
    if isinstance(layers, str):
        if layers == "first_full_attn":
            first = spec.first_layer_with_state("token_kv_cache", after=after_layer, component="llm")
            if first is None:
                raise ConfigValidationError("No full-attention layer at or after requested layer.")
            return (first,), (() if first == after_layer else (f"auto_snap: {after_layer} -> {first}",))
        if layers not in ("all", "all_full_attn"):
            raise ConfigValidationError(f"Unknown layer policy {layers!r}.")
        candidates = tuple(i for i in known if i >= after_layer)
        resolved = tuple(i for i in candidates if full(i)) if require_full_attn or layers == "all_full_attn" else candidates
        if resolved != candidates:
            notes.append(f"auto_filter: {len(candidates)} -> {len(resolved)} token_kv_cache layers")
        return resolved, tuple(notes)
    resolved = []
    for layer in layers:
        if layer not in known or layer < after_layer:
            raise ConfigValidationError(f"Layer {layer} is outside the eligible decoder range.")
        target = layer
        if require_full_attn and not full(layer):
            if not auto_snap:
                raise ConfigValidationError(f"Layer {layer} requires token_kv_cache (full attention).")
            site = spec.resolve_layer_site("attn", layer_idx=layer, require_state="token_kv_cache", component="llm")
            target = spec.sites[site].layer_idx
            notes.append(f"auto_snap: {layer} -> {target}")
        if target not in resolved:
            resolved.append(target)
    return tuple(resolved), tuple(notes)


def resolve_projector_sites(
    spec: ModelSpecProtocol,
    modalities: Sequence[str],
    *,
    exclude_modalities: Sequence[str] = (),
) -> tuple[tuple[str, str], ...]:
    """Resolve `(tower_name, projector_site)` pairs by modality from `spec.towers` / `spec.sites`."""
    want = set(modalities)
    excl = set(exclude_modalities)
    results: list[tuple[str, str]] = []
    seen_sites: set[str] = set()
    for tower in getattr(spec, "towers", ()):
        t_mods = set(getattr(tower, "modalities", ()))
        if not (t_mods & want) or (excl and (t_mods & excl) and not (t_mods - excl)):
            continue
        proj_comp = getattr(tower, "projector_component", None)
        if not proj_comp:
            continue
        matched = [
            s_name for s_name, s_spec in spec.sites.items()
            if s_spec.component == proj_comp and s_spec.kind == "projector"
        ]
        if not matched and proj_comp in spec.sites:
            matched = [proj_comp]
        t_name = str(getattr(tower, "name", proj_comp))
        for s_name in matched:
            if s_name not in seen_sites:
                seen_sites.add(s_name)
                results.append((t_name, s_name))
    if not results:
        for s_name, s_spec in spec.sites.items():
            if s_spec.kind != "projector" or s_name in seen_sites:
                continue
            comp = spec.components.get(s_spec.component)
            s_group = str(getattr(comp, "stream_group", "") or "")
            is_audio = ("audio" in s_group) or ("audio" in s_spec.tags) or ("audio" in s_spec.component)
            if "audio" in want and not (want - {"audio"}):
                if not is_audio:
                    continue
            elif excl and "audio" in excl:
                if is_audio:
                    continue
            seen_sites.add(s_name)
            results.append((s_spec.component, s_name))
    return tuple(results)


def allocate_segment_budget(
    total_budget: int, seg_scores: Tensor, *, seg_capacities: Tensor,
    seg_floors: Tensor | None = None, temperature: float = 1.0,
) -> Tensor:
    """Capacity-limited softmax apportionment with floors and stable remainders.

    Caller guarantees sum(clamped floors) <= total_budget <= sum(capacities),
    using host metadata; checking those device values would synchronize. Each
    of S fixed rounds redistributes saturated shares, floors integer quotas,
    then awards remainder units by descending fraction (lowest ID on ties).
    A round either satisfies the budget or saturates at least one segment,
    so S rounds suffice. All tensor allocations have host-known sizes.
    """
    if total_budget < 0 or temperature <= 0 or not math.isfinite(temperature):
        raise ValueError("nonnegative total_budget and finite positive temperature required")
    if seg_scores.ndim != 1 or seg_capacities.shape != seg_scores.shape:
        raise ValueError("scores and capacities must be aligned 1D tensors")
    if seg_floors is not None and seg_floors.shape != seg_scores.shape:
        raise ValueError("floors must match segment scores")
    s = seg_scores.numel()
    if s == 0:
        if total_budget:
            raise ValueError("nonzero budget requires segments")
        return seg_capacities.to(torch.int64)
    cap = seg_capacities.long().clamp_min(0)
    alloc = torch.zeros_like(cap) if seg_floors is None else torch.minimum(seg_floors.long().clamp_min(0), cap)
    scores = torch.nan_to_num(seg_scores.float() / temperature, nan=0.0, posinf=1e30, neginf=-1e30)
    for _ in range(s):
        room = cap - alloc
        free = room > 0
        logits = scores.masked_fill(~free, -torch.inf)
        # All saturated: neutral logits avoid softmax(-inf,...,-inf) NaNs.
        logits = torch.where(free.any(), logits, 0.0)
        weights = logits.softmax(0) * free.float()
        remaining = (total_budget - alloc.sum()).clamp_min(0)
        quota = weights * remaining.float()
        clipped = ((quota > room.float()) & free).any()
        base = torch.minimum(quota.floor().long(), room)
        # Guard against FP32 rounding overshooting exact int64 remaining budget.
        prefix_before = base.cumsum(0) - base
        base = torch.minimum(base, (remaining - prefix_before).clamp_min(0))
        alloc = alloc + base
        remaining = (total_budget - alloc.sum()).clamp_min(0)
        room = cap - alloc
        fraction = (quota - base.float()).masked_fill(room <= 0, -torch.inf)
        order = torch.argsort(fraction, descending=True, stable=True)
        rank = torch.empty_like(order).scatter(0, order, torch.arange(s, device=order.device))
        alloc = alloc + ((~clipped) & (rank < remaining) & (room > 0)).long()
    return alloc
