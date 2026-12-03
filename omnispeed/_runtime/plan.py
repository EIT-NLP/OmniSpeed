# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""`< 0.1s` declarative `bind() -> ExecutionPlan` planner and M3 conflict validator.

Layer L4 (`omnispeed._runtime.plan`): internal companion to `omnispeed.runtime` (re-exported there).
Zero model-name branches: all preflight rules derive strictly from `ComponentSpec`, `SiteSpec`,
`LayerStateKind`, `RecurrentStateSpec`, `SidePathSpec`, and `LoopSpec`.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from os import PathLike
from typing import Any, Literal, Mapping, Sequence

from omnispeed._runtime.plan_rules import (
    _stream_order_key,
    infer_static_effect,
    validate_effect_against_site,
    validate_plan_entries,
)
from omnispeed.backbones import ModelSpec, get_model_spec
from omnispeed.core.compressor import Compressor, SiteBinding
from omnispeed.core.types import (
    ConfigValidationError,
    LayerStateKind,
    Phase,
    Quant,
    Replace,
    Skip,
)
from omnispeed.recipe import dump_recipe, parse_recipe


@dataclass(frozen=True)
class BoundSiteEntry:
    """Single validated binding entry inside an `ExecutionPlan`."""

    compressor_idx: int
    binding: SiteBinding


@dataclass(frozen=True)
class ExecutionPlan:
    """Immutable, serializable binding table returned by `bind()`."""

    spec: ModelSpec
    workload: Literal["infer", "train", "rl"]
    entries: tuple[BoundSiteEntry, ...]
    effective_layer_state_types: tuple[LayerStateKind, ...]
    recipe_dump: tuple[Mapping[str, Any], ...]
    is_noop: bool
    effective_layer_state_types_by_phase: Mapping[str, tuple[LayerStateKind, ...]] = field(default_factory=dict)
    binding_notes: tuple[tuple[str, str], ...] = ()

    def tower_execution_order(self) -> tuple[str, ...]:
        """Stable Kahn topological sort over `ModelSpec.towers[*].depends_on` union `SiteBinding.depends_on_towers`."""
        towers = self.spec.towers
        if not towers:
            return ()
        names = [t.name for t in towers]
        name_set = set(names)
        order_idx = {n: i for i, n in enumerate(names)}
        comp_to_tower: dict[str, str] = {}
        for t in towers:
            comp_to_tower[t.encoder_component] = t.name
            if t.projector_component is not None:
                comp_to_tower[t.projector_component] = t.name

        edges: dict[str, set[str]] = {n: set() for n in names}
        indeg: dict[str, int] = {n: 0 for n in names}

        def _add_dep(consumer: str, producer: str) -> None:
            if producer not in name_set:
                raise ConfigValidationError(
                    f"Tower dependency references unknown tower {producer!r}; available towers: {names}."
                )
            if producer == consumer:
                from omnispeed.core.types import PlanConflictError

                raise PlanConflictError(f"Cyclic self-dependency on tower {consumer!r}.")
            if consumer not in edges[producer]:
                edges[producer].add(consumer)
                indeg[consumer] += 1

        for t in towers:
            for dep in t.depends_on:
                _add_dep(t.name, dep)
        for e in self.entries:
            deps = getattr(e.binding, "depends_on_towers", ())
            if not deps:
                continue
            for dep in deps:
                if dep not in name_set:
                    raise ConfigValidationError(
                        f"SiteBinding.depends_on_towers at {e.binding.site!r} references unknown tower {dep!r}; available towers: {names}."
                    )
            s_comp = self.spec.sites[e.binding.site].component
            consumer_t = comp_to_tower.get(s_comp)
            if consumer_t is None:
                from omnispeed.core.types import PlanConflictError

                raise PlanConflictError(
                    f"SiteBinding.depends_on_towers at non-tower site {e.binding.site!r} (component={s_comp!r}) is invalid."
                )
            for dep in deps:
                _add_dep(consumer_t, dep)

        ready = sorted((n for n, d in indeg.items() if d == 0), key=lambda n: order_idx[n])
        result: list[str] = []
        while ready:
            cur = ready.pop(0)
            result.append(cur)
            for nxt in sorted(edges[cur], key=lambda n: order_idx[n]):
                indeg[nxt] -= 1
                if indeg[nxt] == 0:
                    ready.append(nxt)
                    ready.sort(key=lambda n: order_idx[n])
        if len(result) != len(names):
            from omnispeed.core.types import PlanConflictError

            cyc = sorted(n for n, d in indeg.items() if d > 0)
            raise PlanConflictError(f"Cyclic TowerSpec / SiteBinding cross-tower dependency involving {cyc}.")
        return tuple(result)

    def effective_layer_state_types_for(self, phase: str) -> tuple[LayerStateKind, ...]:
        return self.effective_layer_state_types_by_phase.get(phase, self.effective_layer_state_types)

    def effective_state_for_layer(self, layer_idx: int, phase: str) -> LayerStateKind:
        st_tup = self.effective_layer_state_types_for(phase)
        return st_tup[layer_idx] if 0 <= layer_idx < len(st_tup) else "stateless"

    def bindings_at(
        self,
        site: str,
        timing: Literal["pre", "post"],
        phase: Phase,
        round_idx: int | None = None,
    ) -> tuple[BoundSiteEntry, ...]:
        return tuple(
            e
            for e in self.entries
            if e.binding.site == site
            and e.binding.timing == timing
            and phase in e.binding.phases
            and e.binding.matches_round(round_idx)
        )

    def has_any_binding_at(self, site: str, timing: Literal["pre", "post"] | None = None) -> bool:
        return any(e.binding.site == site and (timing is None or e.binding.timing == timing) for e in self.entries)

    def signals_for_site(
        self, site: str, phase: Phase | None = None, round_idx: int | None = None
    ) -> tuple[Any, ...]:
        out: list[Any] = []
        for e in self.entries:
            if (
                e.binding.site == site
                and (phase is None or phase in e.binding.phases)
                and e.binding.matches_round(round_idx)
            ):
                for sig in e.binding.signals:
                    if sig not in out:
                        out.append(sig)
        return tuple(out)

    def layer_signal_subscriptions(
        self, component: str, layer_idx: int, phase: Phase | None = None, round_idx: int | None = None
    ) -> tuple[tuple[str, tuple[Any, ...]], ...]:
        subs: list[tuple[str, tuple[Any, ...]]] = []
        for kind in ("attn", "post_attn", "block", "ffn"):
            s_name = f"{component}.layer.{layer_idx}.{kind}"
            if s_name in self.spec.sites:
                sigs = self.signals_for_site(s_name, phase, round_idx)
                if sigs:
                    subs.append((s_name, sigs))
        return tuple(subs)

    def site_needs_autograd(
        self, site: str, phase: Phase | None = None, round_idx: int | None = None
    ) -> bool:
        return any(
            e.binding.site == site
            and e.binding.autograd != "none"
            and (phase is None or phase in e.binding.phases)
            and e.binding.matches_round(round_idx)
            for e in self.entries
        )

    def layer_needs_autograd(
        self, component: str, layer_idx: int, phase: Phase | None = None, round_idx: int | None = None
    ) -> bool:
        for kind in ("attn", "post_attn", "block", "ffn"):
            s_name = f"{component}.layer.{layer_idx}.{kind}"
            if s_name in self.spec.sites and self.site_needs_autograd(s_name, phase, round_idx):
                return True
        return False

    def layers_needing_kv_tags(self, component: str = "llm") -> frozenset[int]:
        out: set[int] = set()
        for e in self.entries:
            s_spec = self.spec.sites[e.binding.site]
            if s_spec.component != component or s_spec.layer_idx is None:
                continue
            if s_spec.state_kind == "recurrent_conv_state":
                continue
            for eff in (*e.binding.declared_effects, *(infer_static_effect(a) for a in e.binding.static_actions)):
                if eff.uses_kv_scope:
                    out.add(s_spec.layer_idx)
            if "decode" in e.binding.phases and any(
                getattr(sig, "query_mode", None) is not None for sig in e.binding.signals
            ):
                out.add(s_spec.layer_idx)
        return frozenset(out)

    def needs_decode_kv_tags(self, component: str = "llm") -> bool:
        return bool(self.layers_needing_kv_tags(component))

    def layers_needing_kv_positions(self, component: str = "llm") -> frozenset[int]:
        out: set[int] = set()
        for e in self.entries:
            s_spec = self.spec.sites[e.binding.site]
            if s_spec.component != component or s_spec.layer_idx is None or s_spec.state_kind == "recurrent_conv_state":
                continue
            for eff in (*e.binding.declared_effects, *(infer_static_effect(a) for a in e.binding.static_actions)):
                if eff.uses_kv_positions:
                    out.add(s_spec.layer_idx)
        return frozenset(out)

    def layers_needing_kv_mass(self, component: str = "llm") -> frozenset[int]:
        out: set[int] = set()
        for e in self.entries:
            s_spec = self.spec.sites[e.binding.site]
            if s_spec.component != component or s_spec.layer_idx is None or s_spec.state_kind == "recurrent_conv_state":
                continue
            for act in e.binding.static_actions:
                if isinstance(act, Replace) and bool(dict(act.params).get("log_mass_bias", False)):
                    out.add(s_spec.layer_idx)
            for eff in e.binding.declared_effects:
                if eff.action_kind == "replace" and eff.replace_kind in ("pattern_replace", "operator_replace"):
                    out.add(s_spec.layer_idx)
        return frozenset(out)

    def has_p_neq_d(self) -> bool:
        by_site: dict[str, tuple[list[Any], list[Any]]] = {}
        for e in self.entries:
            if e.binding.mode == "read_only":
                continue
            p_list, d_list = by_site.setdefault(e.binding.site, ([], []))
            sig = (e.compressor_idx, e.binding.timing, e.binding.static_actions, e.binding.rounds)
            if "prefill" in e.binding.phases:
                p_list.append(sig)
            if "decode" in e.binding.phases:
                d_list.append(sig)
        return any(p_l != d_l for p_l, d_l in by_site.values())

    def touched_sites(self, component: str | None = None) -> tuple[str, ...]:
        seen: list[str] = []
        for e in self.entries:
            s_name = e.binding.site
            if (component is None or self.spec.sites[s_name].component == component) and s_name not in seen:
                seen.append(s_name)
        return tuple(seen)

    def touched_layers(self, component: str) -> tuple[int, ...]:
        return tuple(
            sorted(
                {
                    self.spec.sites[s].layer_idx
                    for s in self.touched_sites(component)
                    if self.spec.sites[s].layer_idx is not None
                }
            )
        )

    def static_whole_block_skips(self, component: str) -> dict[int, frozenset[str]]:
        """Return `{layer_idx: active_phases}` for pure static whole-block `Skip` sites."""
        candidates: dict[int, set[str]] = {}
        co_bound_layers: set[int] = set()
        for e in self.entries:
            s_spec = self.spec.sites[e.binding.site]
            if s_spec.component != component or s_spec.layer_idx is None:
                continue
            l_idx = s_spec.layer_idx
            acts = e.binding.static_actions
            ok_kv_mode = (
                ("drop",)
                if s_spec.state_kind == "token_kv_cache"
                else (("drop", None) if s_spec.state_kind == "stateless" else (None,))
            )
            if (
                s_spec.kind == "block"
                and e.binding.timing == "pre"
                and e.binding.rounds == "all"
                and len(acts) == 1
                and isinstance(acts[0], Skip)
                and acts[0].region.target == "block"
                and acts[0].region.token_scope == "all"
                and acts[0].kv_mode in ok_kv_mode
            ):
                candidates.setdefault(l_idx, set()).update(e.binding.phases)
            elif (
                acts
                and all(isinstance(a, Quant) for a in acts)
                and not e.binding.signals
                and all(eff.action_kind == "quant" for eff in e.binding.declared_effects)
            ):
                continue
            else:
                co_bound_layers.add(l_idx)
        return {l_idx: frozenset(phs) for l_idx, phs in candidates.items() if l_idx not in co_bound_layers}

    def has_continuous_positions(self) -> bool:
        return any(eff.continuous_positions for e in self.entries for eff in e.binding.declared_effects)

    def restore_anchor_sites(self) -> frozenset[str]:
        return frozenset(
            eff.restore_from_site
            for e in self.entries
            for eff in (*e.binding.declared_effects, *(infer_static_effect(a) for a in e.binding.static_actions))
            if eff.is_restore and eff.restore_from_site is not None
        )

    def kv_quant_specs(self) -> dict[int, Any]:
        """Return `{layer_idx: KV4LayerSpec}` for all layers statically bound with `Quant(target_kind='kv_cache')`."""
        from omnispeed.core._kv_quant_cache import KV4LayerSpec

        out: dict[int, KV4LayerSpec] = {}
        for entry in self.entries:
            s_sp = self.spec.sites[entry.binding.site]
            if s_sp.component != "llm" or s_sp.kind != "attn" or s_sp.layer_idx is None:
                continue
            for act in entry.binding.static_actions:
                if isinstance(act, Quant) and act.target_kind == "kv_cache":
                    p_map = dict(act.params)
                    out[int(s_sp.layer_idx)] = KV4LayerSpec(
                        bits=int(act.bits),
                        group_size=int(act.group_size or 32),
                        residual_length=int(p_map.get("residual_length", 128)),
                        scheme=str(act.scheme),
                        symmetric=bool(act.symmetric),
                    )
        return out

    def kv_quant_layers(self) -> frozenset[int]:
        return frozenset(self.kv_quant_specs().keys())

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_type": self.spec.model_type,
            "workload": self.workload,
            "is_noop": self.is_noop,
            "touched_sites": list(self.touched_sites()),
            "effective_layer_state_types": list(self.effective_layer_state_types),
            "effective_layer_state_types_by_phase": {
                k: list(v) for k, v in self.effective_layer_state_types_by_phase.items()
            },
            "tower_execution_order": list(self.tower_execution_order()),
            "binding_notes": [list(item) for item in self.binding_notes],
            "recipe": [dict(item) for item in self.recipe_dump],
        }


def bind(
    model_or_spec: Any,
    recipe: str | PathLike[str] | Compressor | Mapping[str, Any] | Sequence[Compressor | Mapping[str, Any]] | None,
    *,
    workload: Literal["infer", "train", "rl"] = "infer",
) -> ExecutionPlan:
    """Validate `recipe` against `ModelSpec` in <0.1s (supports weight-free `config.json`)."""
    if workload not in ("infer", "train", "rl"):
        raise ConfigValidationError(f"workload must be 'infer', 'train', or 'rl', got {workload!r}.")
    spec = get_model_spec(model_or_spec)
    compressors = parse_recipe(recipe)
    dumped = tuple(dump_recipe(compressors))
    base_by_ph = {ph: spec.layer_state_types for ph in ("prefill", "decode", "train", "calibrate")}
    if not compressors:
        return ExecutionPlan(spec, workload, (), spec.layer_state_types, dumped, is_noop=True, effective_layer_state_types_by_phase=base_by_ph)

    eff_by_ph: dict[str, list[LayerStateKind]] = {
        ph: list(spec.layer_state_types) for ph in ("prefill", "decode", "train", "calibrate")
    }
    eff_default = list(spec.layer_state_types)
    raw_entries: list[BoundSiteEntry] = []
    binding_notes: list[tuple[str, str]] = []

    for c_idx, comp in enumerate(compressors):
        if hasattr(comp, "_binding_notes"):
            comp._binding_notes = []
        for b in comp.bindings(spec):
            for s_name in spec.expand_sites(b.site):
                norm_b = (
                    b
                    if s_name == b.site
                    else SiteBinding(
                        site=s_name,
                        timing=b.timing,
                        phases=b.phases,
                        mode=b.mode,
                        signals=b.signals,
                        static_actions=b.static_actions,
                        declared_effects=b.declared_effects,
                        rounds=b.rounds,
                        autograd=b.autograd,
                        depends_on_towers=b.depends_on_towers,
                    )
                )
                raw_entries.append(BoundSiteEntry(compressor_idx=c_idx, binding=norm_b))
                s_spec = spec.sites[s_name]
                for eff in (*norm_b.declared_effects, *(infer_static_effect(a) for a in norm_b.static_actions)):
                    if (
                        eff.action_kind == "replace"
                        and eff.replace_kind == "operator_replace"
                        and eff.effective_state is not None
                        and s_spec.component == "llm"
                        and s_spec.kind in ("attn", "block")
                        and s_spec.layer_idx is not None
                    ):
                        eff_default[s_spec.layer_idx] = eff.effective_state
                        for ph in norm_b.phases:
                            eff_by_ph[ph][s_spec.layer_idx] = eff.effective_state
        for note in getattr(comp, "_binding_notes", ()):
            binding_notes.append((str(note[0]), str(note[1])))

    frozen_by_ph = {ph: tuple(lst) for ph, lst in eff_by_ph.items()}
    validate_plan_entries(raw_entries, spec, frozen_by_ph, workload)
    plan = ExecutionPlan(
        spec,
        workload,
        tuple(raw_entries),
        tuple(eff_default),
        dumped,
        is_noop=False,
        effective_layer_state_types_by_phase=frozen_by_ph,
        binding_notes=tuple(binding_notes),
    )
    _ = plan.tower_execution_order()
    return plan


__all__ = [
    "BoundSiteEntry",
    "ExecutionPlan",
    "bind",
    "infer_static_effect",
    "validate_effect_against_site",
    "validate_plan_entries",
]
