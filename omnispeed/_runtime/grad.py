# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Single-fire autograd site observers (`_GradObserve`) and `finish_backward()` lifecycle.

Layer L4 (`omnispeed._runtime.grad`): internal companion to `omnispeed.runtime`.
Guarantees `Compressor.on_site_grad(ctx, grad)` fires at most once per `(call_key, site, timing, comp_id)`
per backward pass across both eager training and reentrant/non-reentrant `gradient_checkpointing`.

Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from typing import Any, Callable, Hashable, Literal

import torch

from omnispeed.core.layout import ModalityMap
from omnispeed.core.state import RequestContext, RequestState, SiteContext


class _GradObserve(torch.autograd.Function):
    """Identity forward pass with exact single-invocation backward observer callback."""

    @staticmethod
    def forward(ctx: Any, tensor: torch.Tensor, callback: Callable[[torch.Tensor], None]) -> torch.Tensor:
        ctx._omni_grad_cb = callback
        return tensor.view_as(tensor)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[torch.Tensor, None]:
        cb = getattr(ctx, "_omni_grad_cb", None)
        if cb is not None and grad_output is not None:
            with torch.no_grad():
                cb(grad_output.detach())
        return grad_output, None


def attach_site_grad_observer(
    *,
    rt: Any,
    comp: Any,
    req_state: RequestState,
    site: str,
    timing: Literal["pre", "post"],
    call_key: Hashable,
    hidden: torch.Tensor,
    modality_map: ModalityMap,
) -> torch.Tensor:
    """Attach `_GradObserve` onto `hidden` when `autograd == 'observe'` and grad is enabled."""
    if not torch.is_grad_enabled() or not hidden.requires_grad:
        return hidden

    if not any(r is req_state for r in rt._pending_grad_requests):
        rt._pending_grad_requests.append(req_state)
    req_state.step_cache["_has_grad_hooks"] = True

    saved_h = hidden.detach()
    saved_map = modality_map
    comp_id = id(comp)
    fired_set: set[Any] = req_state.step_cache.setdefault("_grad_fired", set())
    fire_key = (call_key, site, timing, comp_id)

    def _on_grad(grad: torch.Tensor) -> None:
        if fire_key in fired_set:
            return
        fired_set.add(fire_key)
        ctx = SiteContext(
            site=site,
            timing=timing,
            phase=req_state.phase,
            call_key=call_key,
            hidden=saved_h,
            modality_map=saved_map,
            request_state=req_state,
            compressor_id=comp_id,
        )
        comp.on_site_grad(ctx, grad)

    return _GradObserve.apply(hidden, _on_grad)


def _hook_grad(t: torch.Tensor) -> None:
    if t.requires_grad:
        t.retain_grad()


def retain_site_and_signal_grads(
    *,
    rt: Any,
    req_state: RequestState,
    site: str,
    call_key: Hashable,
    hidden: torch.Tensor,
) -> None:
    """Retain `.grad` on `hidden` and any tensor signals subscribed at `(call_key, site)` for `autograd='retain'`."""
    if not torch.is_grad_enabled():
        return
    if not any(r is req_state for r in rt._pending_grad_requests):
        rt._pending_grad_requests.append(req_state)
    req_state.step_cache["_has_grad_hooks"] = True
    _hook_grad(hidden)
    for (ck, s_name, _sig), val in list(req_state.signals.items()):
        if ck != call_key or s_name != site:
            continue
        if isinstance(val, torch.Tensor):
            _hook_grad(val)
        elif isinstance(val, tuple):
            for item in val:
                if isinstance(item, torch.Tensor):
                    _hook_grad(item)


def finish_backward_impl(rt: Any) -> None:
    """Finalize deferred gradient-probe requests (`on_request_end` + result harvesting + zero-leak cleanup)."""
    from omnispeed._runtime.lifecycle import _detach_nested

    pending = list(rt._pending_grad_requests)
    rt._pending_grad_requests.clear()
    for req_state in pending:
        if req_state.step_cache.pop("_defer_request_end", False):
            rt._finalize_request_hooks(req_state)
        if req_state.custom_results:
            rt._results.update(_detach_nested(req_state.custom_results))
        req_state.signals.clear()
        req_state.replay_cache.clear()
        req_state.step_cache.clear()
        req_state.coindexed_streams.clear()
        req_state.trainable_outputs.clear()
        if req_state.cache is None:
            req_state.compressor_states.clear()
    rt._trainable_outputs.clear()
    rt._last_aux_losses.clear()


__all__ = [
    "_GradObserve",
    "attach_site_grad_observer",
    "finish_backward_impl",
    "retain_site_and_signal_grads",
]
