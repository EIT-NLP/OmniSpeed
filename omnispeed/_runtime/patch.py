# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Transactional instance-local patch application and LIFO rollback for `Runtime`.

Layer L4 (`omnispeed._runtime.patch`): internal companion to `omnispeed.runtime`.
Preserves `__signature__`, guards against `deepcopy`, clears `_compiled_call` / `_compiled_call_impl`,
and restores exact `owner.__dict__` & `owner._modules` entries on `rt.remove()`.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from torch import nn

from omnispeed.core.types import PatchConflictError, PatchSpec, _PatchedCall

_MISSING = object()


@dataclass
class _AppliedPatch:
    owner: Any
    attr: str
    kind: Literal["method", "attr", "submodule", "freeze_params"]
    had_in_dict: bool
    orig_dict_val: Any
    replacement: Any = None
    had_compiled_call: bool = False
    orig_compiled_call: Any = None
    had_compiled_impl: bool = False
    orig_compiled_impl: Any = None
    grad_snapshot: list[tuple[nn.Parameter, bool]] | None = None
    had_in_modules: bool = False
    orig_module_val: Any = None


def apply_patch_impl(runtime_id: int, applied_patches: list[_AppliedPatch], spec: PatchSpec) -> None:
    owner, attr = spec.owner, spec.attr
    if spec.kind == "method":
        assert spec.make_fn is not None
        target_attr = "_old_forward" if (attr == "forward" and "_old_forward" in owner.__dict__) else attr
        orig_bound = getattr(owner, target_attr)
        patched_call = _PatchedCall(owner, spec.make_fn(orig_bound), orig_bound, runtime_id)
        had_c1 = "_compiled_call" in owner.__dict__
        orig_c1 = owner.__dict__.pop("_compiled_call", None)
        had_c2 = "_compiled_call_impl" in owner.__dict__
        orig_c2 = owner.__dict__.pop("_compiled_call_impl", None)
        had_in_dict = target_attr in owner.__dict__
        orig_dict_val = owner.__dict__.get(target_attr, _MISSING)
        owner.__dict__[target_attr] = patched_call
        applied_patches.append(
            _AppliedPatch(
                owner, target_attr, "method", had_in_dict, orig_dict_val, patched_call, had_c1, orig_c1, had_c2, orig_c2
            )
        )
        return

    had_c1 = "_compiled_call" in owner.__dict__
    orig_c1 = owner.__dict__.pop("_compiled_call", None)
    had_c2 = "_compiled_call_impl" in owner.__dict__
    orig_c2 = owner.__dict__.pop("_compiled_call_impl", None)
    if spec.kind == "freeze_params":
        snap = [(p, p.requires_grad) for p in owner.parameters()]
        for p, _ in snap:
            p.requires_grad_(False)
        applied_patches.append(
            _AppliedPatch(owner, "", "freeze_params", False, None, None, had_c1, orig_c1, had_c2, orig_c2, snap)
        )
        return

    if spec.kind == "submodule":
        had_in_mods = hasattr(owner, "_modules") and attr in owner._modules
        orig_mod_val = owner._modules.get(attr, _MISSING) if hasattr(owner, "_modules") else _MISSING
        had_in_dict = attr in owner.__dict__
        orig_dict_val = owner.__dict__.get(attr, _MISSING)
        setattr(owner, attr, spec.attr_value)
        applied_patches.append(
            _AppliedPatch(
                owner, attr, "submodule", had_in_dict, orig_dict_val, spec.attr_value,
                had_c1, orig_c1, had_c2, orig_c2, None, had_in_mods, orig_mod_val,
            )
        )
        return

    had_in_dict = attr in owner.__dict__
    orig_dict_val = owner.__dict__.get(attr, _MISSING)
    owner.__dict__[attr] = spec.attr_value
    applied_patches.append(
        _AppliedPatch(owner, attr, "attr", had_in_dict, orig_dict_val, spec.attr_value, had_c1, orig_c1, had_c2, orig_c2)
    )


def rollback_patches_impl(applied_patches: list[_AppliedPatch]) -> PatchConflictError | None:
    conflict_err: PatchConflictError | None = None
    while applied_patches:
        rec = applied_patches.pop()
        owner = rec.owner
        owner.__dict__.pop("_compiled_call", None)
        owner.__dict__.pop("_compiled_call_impl", None)

        if rec.kind == "freeze_params":
            for p, req_grad in rec.grad_snapshot or ():
                p.requires_grad_(req_grad)
        elif rec.kind == "method":
            if owner.__dict__.get(rec.attr, _MISSING) is not rec.replacement:
                conflict_err = PatchConflictError(
                    f"Cannot cleanly remove patch on {type(owner).__name__}.{rec.attr}: externally overwritten."
                )
            elif rec.had_in_dict:
                owner.__dict__[rec.attr] = rec.orig_dict_val
            else:
                owner.__dict__.pop(rec.attr, None)
        elif rec.kind == "submodule":
            if hasattr(owner, "_modules"):
                if rec.had_in_modules:
                    owner._modules[rec.attr] = rec.orig_module_val
                else:
                    owner._modules.pop(rec.attr, None)
            if rec.had_in_dict:
                owner.__dict__[rec.attr] = rec.orig_dict_val
            else:
                owner.__dict__.pop(rec.attr, None)
        elif rec.kind == "attr":
            if rec.had_in_dict:
                owner.__dict__[rec.attr] = rec.orig_dict_val
            else:
                owner.__dict__.pop(rec.attr, None)

        if rec.had_compiled_call:
            owner.__dict__["_compiled_call"] = rec.orig_compiled_call
        if rec.had_compiled_impl:
            owner.__dict__["_compiled_call_impl"] = rec.orig_compiled_impl

    return conflict_err


__all__ = [
    "_AppliedPatch",
    "apply_patch_impl",
    "rollback_patches_impl",
]
