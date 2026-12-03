# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Private, immutable prepared-operator invocation contexts (runtime layer)."""

from __future__ import annotations

from dataclasses import dataclass, field, fields, is_dataclass
from types import MappingProxyType
from typing import Any, Callable, Hashable, Mapping

import torch

from omnispeed.core.layout import ModalityMap
from omnispeed.core.types import ConfigValidationError, OpExecutionCount, Replace


def actions_equal(a: Any, b: Any) -> bool:
    """Compare action payloads without Tensor truth conversion or CUDA synchronization.

    CUDA tensors must share identity: value equality would require a device-to-host
    synchronization. CPU payloads can additionally be compared by value.
    """
    if a is b:
        return True
    if type(a) is not type(b):
        return False
    if isinstance(a, torch.Tensor):
        return False if a.device.type != "cpu" or b.device.type != "cpu" else torch.equal(a, b)
    if is_dataclass(a) and not isinstance(a, type):
        return all(actions_equal(getattr(a, f.name), getattr(b, f.name)) for f in fields(a))
    if isinstance(a, (tuple, list)):
        return len(a) == len(b) and all(actions_equal(x, y) for x, y in zip(a, b))
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(actions_equal(a[k], b[k]) for k in a)
    return a == b


def default_scope(scope: Any) -> Any:
    return "all" if scope is None else scope


def is_all(scope: Any) -> bool:
    return isinstance(scope, str) and scope == "all"


def trace_scope_str(scope: Any) -> str:
    """Format scope for trace logs without triggering GPU->CPU tensor sync."""
    if isinstance(scope, torch.Tensor):
        return f"Tensor(shape={tuple(scope.shape)},dtype={scope.dtype},dev={scope.device.type})"
    return repr(scope)


def operator_module(rt: Any, site: str, compressor_idx: int) -> Any:
    reg = rt._prepared_state.get_operator(site, compressor_idx=compressor_idx)
    if reg is None or not callable(getattr(reg.op_module, "forward_site", None)):
        raise ConfigValidationError(f"operator_replace at {site!r} requires a registered forward_site operator.")
    return reg.op_module


def context_common(rt: Any, req_state: Any, *, site: str, layer_idx: int,
                   mmap: ModalityMap, action: Replace, seq_dim: int,
                   is_replay: bool, need_grad: bool, call_key: Hashable) -> dict[str, Any]:
    store_key = ("_site_op_scratch", call_key, site)
    snap_key = ("_site_op_scratch_pre", call_key, site)
    scratch = req_state.step_cache.setdefault(store_key, {})
    if not is_replay:
        req_state.step_cache[snap_key] = dict(scratch)
        eff_scratch = scratch
    else:
        eff_scratch = dict(req_state.step_cache.get(snap_key, scratch))
    return dict(site=site, layer_idx=layer_idx, mmap=mmap, action=action,
                seq_dim=seq_dim, is_replay=is_replay, need_grad=need_grad,
                prefer_ref=rt.prefer_ref, call_key=call_key,
                scratch=eff_scratch,
                report_op_count=(lambda count: None) if is_replay else req_state.op_counts.append)


@dataclass(frozen=True, eq=False)
class _SiteOpContext:
    site: str
    layer_idx: int
    mmap: ModalityMap
    action: Replace
    seq_dim: int
    is_replay: bool
    need_grad: bool
    prefer_ref: bool
    call_key: Hashable
    scratch: dict[Hashable, Any]
    report_op_count: Callable[[OpExecutionCount], None]


@dataclass(frozen=True, eq=False)
class AttnSiteOpContext(_SiteOpContext):
    run_native: Callable[..., tuple[torch.Tensor, torch.Tensor | None]]
    q_proj: Any
    k_proj: Any
    v_proj: Any
    o_proj: Any
    num_heads: int
    num_kv_heads: int
    head_dim: int
    scaling: float
    apply_rope_fn: Any
    past_key_values: Any
    use_cache: bool
    base_causal_mask: Any
    output_attentions: bool
    q_norm: Any = None
    k_norm: Any = None
    capture_o_in_cb: Callable[[torch.Tensor], None] | None = None
    capture_qk_cb: Callable[[torch.Tensor, torch.Tensor], None] | None = None
    extra: Mapping[str, Any] = field(default_factory=lambda: MappingProxyType({}))


@dataclass(frozen=True, eq=False)
class FFNSiteOpContext(_SiteOpContext):
    run_native: Callable[[torch.Tensor], torch.Tensor]
    gate_proj: Any
    up_proj: Any
    down_proj: Any
    act_fn: Any
    inter_size: int
    want_down_in: bool = False
    capture_down_in_cb: Callable[[torch.Tensor], None] | None = None


@dataclass(frozen=True, eq=False)
class BlockSiteOpContext(_SiteOpContext):
    run_native: Callable[[torch.Tensor, torch.Tensor | None], Any]
    run_native_subset: Callable[[torch.Tensor, torch.Tensor], Any]
    output_attentions: bool
    returns_tuple: bool


def extract_round_idx(plan: Any, site: str, call_key: Hashable) -> int | None:
    """Extract dynamic `Loop` round index from `call_key = (..., layer_idx, round_idx)` when `max_rounds > 1`."""
    s_spec = plan.spec.sites.get(site)
    if s_spec is None:
        return None
    c_spec = plan.spec.components.get(s_spec.component)
    if c_spec is not None and c_spec.max_rounds > 1 and isinstance(call_key, tuple) and len(call_key) >= 3:
        last = call_key[-1]
        if isinstance(last, int) and not isinstance(last, bool):
            return int(last)
    return None


def tensor_scope_mask(scope: torch.Tensor, bsz: int, width: int, device: Any) -> torch.Tensor:
    """Normalize a 1D/2D boolean or index tensor scope into `[bsz, width]` bool mask (zero-sync)."""
    from omnispeed.core.types import ConfigValidationError

    scope = scope.to(device=device)
    if scope.dtype == torch.bool:
        if tuple(scope.shape) == (bsz, width) or (scope.ndim == 1 and scope.numel() == bsz * width):
            return scope.reshape(bsz, width)
        raise ConfigValidationError("Boolean scope must be [B, L] or flat [B * L].")
    if scope.dtype not in (torch.int32, torch.int64) or scope.ndim not in (1, 2):
        raise ConfigValidationError("Index scope must be int32/int64 [K] or [B, K].")
    if scope.ndim == 2:
        if scope.shape[0] != bsz:
            raise ConfigValidationError("Index scope batch size does not match its target.")
        safe = torch.where((scope >= 0) & (scope < width), scope.long(), width)
        return torch.zeros((bsz, width + 1), dtype=torch.bool, device=device).scatter_(1, safe, True)[:, :width]
    total = bsz * width
    safe = torch.where((scope >= 0) & (scope < total), scope.long(), total)
    return torch.zeros(total + 1, dtype=torch.bool, device=device).scatter_(0, safe, True)[:total].view(bsz, width)
