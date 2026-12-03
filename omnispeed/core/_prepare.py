# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Preparation-phase state and public extension context (`PreparedState`, `PrepareContext`).

Layer L1 (`omnispeed.core`): depends ONLY on Python standard library and `torch`.
Zero public `.runtime` attribute — third-party / M5 compressors interact purely through
managed public methods (`get_module`, `replace_submodule`, `attach_submodule`,
`register_operator`, `register_factor_projection`, `aux_model`, `set_artifact`).
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Hashable, Literal, Mapping

from torch import nn

from omnispeed.core.types import (
    BackendCapabilityError,
    ConfigValidationError,
    ManagedProjectionProtocol,
    ModelSpecProtocol,
    ProjectionAxisSpec,
)


@dataclass
class OperatorRegistration:
    """Managed operator replacement descriptor recorded during `on_prepare` (`Stage 10`)."""

    site: str
    role: str
    module: nn.Module
    full_replace: bool = True
    orig_module: nn.Module | None = None
    owner: nn.Module | None = None
    attr: str | None = None
    residency: str | None = None

    @property
    def op_module(self) -> nn.Module:
        return self.module

    @property
    def is_full_replace(self) -> bool:
        return self.full_replace

    @property
    def attr_name(self) -> str | None:
        return self.attr


@dataclass
class PreparedState:
    """Model-level state shared across requests (projections, operators, calibrated/static artifacts)."""

    projections: dict[str, ManagedProjectionProtocol] = field(default_factory=dict)
    artifacts: dict[Hashable, Any] = field(default_factory=dict)
    residency: dict[str, str] = field(default_factory=dict)
    operators: dict[str, OperatorRegistration] = field(default_factory=dict)
    operators_by_comp: dict[tuple[str, int], OperatorRegistration] = field(default_factory=dict)
    aux_models: dict[str, Any] = field(default_factory=dict)
    backbone_scratch: dict[str, Any] = field(default_factory=dict)

    def get_operator(self, site: str, *, compressor_idx: int | None = None) -> OperatorRegistration | None:
        if compressor_idx is not None and (site, compressor_idx) in self.operators_by_comp:
            return self.operators_by_comp[(site, compressor_idx)]
        return self.operators.get(site)

    def has_weight_inequivalent_mutations(self) -> bool:
        """Return True iff mounted weights are no longer mathematically equivalent to the dense original weights.

        Covers in-place quantization (`_canon_w4` / attached linear backends), operator replacement
        (`operators` / `1x_replaced`), and channel permutation (`_ffn_perm_fwd` / `_ffn_perm_inv`).
        Lossless dense projection fusion (`fuse_projections=True` alone) returns False.
        """
        if "1x_replaced" in self.residency.values():
            return True
        if self.operators or self.operators_by_comp:
            return True
        for key in self.artifacts:
            if isinstance(key, tuple) and key and key[0] in ("_canon_w4", "_ffn_perm_inv", "_ffn_perm_fwd"):
                return True
        for proj in self.projections.values():
            if getattr(proj, "backend", None) is not None:
                return True
        return False


@dataclass(frozen=True)
class PrepareContext:
    """Public preparation/calibration/teardown context passed to `Compressor` lifecycle hooks."""

    spec: ModelSpecProtocol
    prepared_state: PreparedState
    layer_scope: tuple[str, int] | None = None
    compressor_idx: int | None = None
    _runtime: Any = field(default=None, repr=False, compare=False)

    @property
    def workload(self) -> Literal["infer", "train", "rl"]:
        rt = self._runtime
        if rt is None:
            return "infer"
        return getattr(getattr(rt, "plan", None), "workload", getattr(rt, "workload", "infer"))

    @property
    def fuse_projections(self) -> bool:
        rt = self._runtime
        return bool(getattr(rt, "fuse_projections", False)) if rt is not None else False

    def has_stage(self, stage: int) -> bool:
        rt = self._runtime
        if rt is None:
            return False
        return any(int(getattr(c, "prepare_stage", 50)) == int(stage) for c in getattr(rt, "_compressors", ()))

    def plan_entries_at(
        self,
        site: str,
        *,
        timing: Literal["pre", "post"] | None = None,
    ) -> tuple[Any, ...]:
        rt = self._runtime
        if rt is None or getattr(rt, "plan", None) is None:
            return ()
        return tuple(
            e
            for e in rt.plan.entries
            if e.binding.site == site and (timing is None or e.binding.timing == timing)
        )

    def get_projection(self, name: str) -> ManagedProjectionProtocol:
        if name not in self.prepared_state.projections:
            raise ConfigValidationError(f"Unknown managed projection {name!r}.")
        return self.prepared_state.projections[name]

    def has_projection(self, name: str) -> bool:
        return name in self.prepared_state.projections

    def get_module(
        self,
        site: str,
        role: Literal["site", "block", "attn", "ffn"] = "site",
    ) -> nn.Module:
        rt = self._runtime
        if rt is None:
            raise BackendCapabilityError("PrepareContext.get_module requires an active Runtime.")
        return rt.locate_site_module(site, role=role)

    def replace_submodule(self, owner: nn.Module, attr: str, module: nn.Module) -> None:
        rt = self._runtime
        if rt is None:
            raise BackendCapabilityError("PrepareContext.replace_submodule requires an active Runtime.")
        rt.apply_managed_submodule_patch(owner, attr, module, attach_only=False)

    def attach_submodule(self, owner: nn.Module, attr: str, module: nn.Module) -> str:
        rt = self._runtime
        if rt is None:
            raise BackendCapabilityError("PrepareContext.attach_submodule requires an active Runtime.")
        rt.apply_managed_submodule_patch(owner, attr, module, attach_only=True)
        return attr

    def register_operator(
        self,
        site: str,
        module: nn.Module,
        *,
        full_replace: bool = True,
        orig_module: nn.Module | None = None,
        owner: nn.Module | None = None,
        attr: str | None = None,
        residency: str | None = None,
        role: str = "ffn",
    ) -> OperatorRegistration:
        reg = OperatorRegistration(
            site=site,
            role=role,
            module=module,
            full_replace=bool(full_replace),
            orig_module=orig_module,
            owner=owner,
            attr=attr,
            residency=residency,
        )
        if full_replace or site not in self.prepared_state.operators:
            self.prepared_state.operators[site] = reg
        if self.compressor_idx is not None:
            self.prepared_state.operators_by_comp[(site, self.compressor_idx)] = reg
        if residency is not None:
            self.prepared_state.residency[site] = residency
        return reg

    def get_operator(self, site: str) -> OperatorRegistration | None:
        return self.prepared_state.get_operator(site, compressor_idx=self.compressor_idx)

    def unregister_operator(self, site: str) -> OperatorRegistration | None:
        popped: OperatorRegistration | None = None
        if self.compressor_idx is not None:
            popped = self.prepared_state.operators_by_comp.pop((site, self.compressor_idx), None)
        remaining = [reg for (s, _), reg in self.prepared_state.operators_by_comp.items() if s == site]
        if not remaining:
            self.prepared_state.residency.pop(site, None)
            cur = self.prepared_state.operators.pop(site, None)
            return popped if popped is not None else cur
        if self.prepared_state.operators.get(site) is popped:
            self.prepared_state.operators[site] = remaining[-1]
            if remaining[-1].residency is not None:
                self.prepared_state.residency[site] = remaining[-1].residency
            else:
                self.prepared_state.residency.pop(site, None)
        return popped

    def register_factor_projection(
        self,
        name: str,
        module: nn.Module,
        axes: Mapping[str, ProjectionAxisSpec],
    ) -> ManagedProjectionProtocol:
        rt = self._runtime
        if rt is None:
            raise BackendCapabilityError("PrepareContext.register_factor_projection requires an active Runtime.")
        return rt.register_managed_projection(name, module, axes)

    def unregister_projection(self, name: str) -> None:
        self.prepared_state.projections.pop(name, None)

    def aux_model(self, name: str) -> Any:
        if name in self.prepared_state.aux_models:
            return self.prepared_state.aux_models[name]
        rt = self._runtime
        if rt is not None and hasattr(rt, "resolve_aux_model"):
            return rt.resolve_aux_model(name)
        raise ConfigValidationError(
            f"Auxiliary model {name!r} is not registered; declare it in Compressor.aux_models()."
        )

    def set_artifact(self, key: Hashable, value: Any) -> None:
        self.prepared_state.artifacts[key] = value

    def get_artifact(self, key: Hashable, default: Any = None) -> Any:
        return self.prepared_state.artifacts.get(key, default)

    def pop_artifact(self, key: Hashable, default: Any = None) -> Any:
        return self.prepared_state.artifacts.pop(key, default)

    def set_residency(self, site: str, residency: str) -> None:
        self.prepared_state.residency[site] = residency


__all__ = ["OperatorRegistration", "PrepareContext", "PreparedState"]
