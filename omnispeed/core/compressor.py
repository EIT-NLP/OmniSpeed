# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""`Compressor` single base class, `SiteBinding`, and 1-level `SingleSitePruner`.

Layer L1 (`omnispeed.core`): depends ONLY on Python standard library and `torch`.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from dataclasses import dataclass, fields, is_dataclass
from typing import Any, Literal, Mapping, Sequence

import torch

from omnispeed.core._selection import allocate_modality_budget, select_single_site_indices
from omnispeed.core.modality import (
    ModalityCode,
    NamedScope,
    canonical_target_modality,
    get_modality,
    modality_name,
    resolve_target_modalities,
)
from omnispeed.core.state import (
    LossContext,
    PrepareContext,
    RequestContext,
    SiteContext,
    TrainContext,
)
from omnispeed.core.types import (
    Action,
    ActionEffectSpec,
    AttnScoreQuery,
    AuxModelSpec,
    ConfigValidationError,
    KVPrune,
    ModelSpecProtocol,
    PREFILL_AND_TRAIN,
    Phase,
    Quant,
    Replace,
    SignalKey,
    Skip,
    TokenPrune,
    VALID_PHASES,
)

_NON_KNOB_FIELDS: frozenset[str] = frozenset(
    {
        "site",
        "sites",
        "phases",
        "timing",
        "signals",
        "rounds",
        "merge_site",
        "restore_site",
        "prune_layer",
        "layer",
        "layers",
        "auto_snap_full_attn",
        "bits",
        "group_size",
        "residual_length",
        "scheme",
        "symmetric",
        "target_kind",
    }
)


@dataclass(frozen=True)
class SiteBinding:
    """Parameterized hook attachment declared by `Compressor.bindings(spec)`."""

    site: str
    phases: tuple[Phase, ...]
    timing: Literal["pre", "post"] = "post"
    mode: Literal["read_only", "composable", "exclusive"] = "composable"
    signals: tuple[SignalKey[Any] | AttnScoreQuery, ...] = ()
    static_actions: tuple[Action, ...] = ()
    declared_effects: tuple[ActionEffectSpec, ...] = ()
    rounds: tuple[int, ...] | Literal["all"] = "all"
    autograd: Literal["none", "observe", "retain"] = "none"
    depends_on_towers: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not isinstance(self.site, str) or not self.site.strip():
            raise ConfigValidationError("SiteBinding.site must be a non-empty string.")
        if self.timing not in ("pre", "post"):
            raise ConfigValidationError(f"Invalid SiteBinding.timing={self.timing!r}.")
        if self.mode not in ("read_only", "composable", "exclusive"):
            raise ConfigValidationError(f"Invalid SiteBinding.mode={self.mode!r}.")
        if self.autograd not in ("none", "observe", "retain"):
            raise ConfigValidationError(f"Invalid SiteBinding.autograd={self.autograd!r}; expected 'none', 'observe', or 'retain'.")
        if isinstance(self.phases, str):
            phases_tuple = (self.phases,)
        else:
            phases_tuple = tuple(self.phases)
        if not phases_tuple or any(p not in VALID_PHASES for p in phases_tuple):
            raise ConfigValidationError(
                f"SiteBinding.phases must be a non-empty tuple of {sorted(VALID_PHASES)}, got {self.phases!r}."
            )
        object.__setattr__(self, "phases", phases_tuple)
        object.__setattr__(self, "signals", tuple(self.signals))
        object.__setattr__(self, "static_actions", tuple(self.static_actions))
        object.__setattr__(self, "declared_effects", tuple(self.declared_effects))
        dep_t = (self.depends_on_towers,) if isinstance(self.depends_on_towers, str) else tuple(str(x) for x in self.depends_on_towers)
        object.__setattr__(self, "depends_on_towers", dep_t)
        if self.rounds != "all":
            if isinstance(self.rounds, int) and not isinstance(self.rounds, bool):
                r_tup = (int(self.rounds),)
            elif isinstance(self.rounds, Sequence) and not isinstance(self.rounds, (str, bytes)):
                r_tup = tuple(int(r) for r in self.rounds)
            else:
                raise ConfigValidationError(f"Invalid SiteBinding.rounds={self.rounds!r}; expected 'all' or tuple of ints.")
            if not r_tup or any(r < 0 for r in r_tup):
                raise ConfigValidationError(f"SiteBinding.rounds must be non-negative round indices, got {self.rounds!r}.")
            object.__setattr__(self, "rounds", r_tup)
        if self.mode == "read_only" and (self.static_actions or self.declared_effects):
            raise ConfigValidationError("mode='read_only' bindings cannot declare mutating actions.")

    def matches_round(self, round_idx: int | None) -> bool:
        if round_idx is None or self.rounds == "all":
            return True
        return int(round_idx) in self.rounds

    def declares_action(self, action_kind: str) -> bool:
        """Return whether this binding declares `action_kind` (`token_prune|kv_prune|skip|replace|quant`)."""
        if any(eff.action_kind == action_kind for eff in self.declared_effects):
            return True
        cls_map: dict[str, type[Action]] = {
            "token_prune": TokenPrune,
            "kv_prune": KVPrune,
            "skip": Skip,
            "replace": Replace,
            "quant": Quant,
        }
        tgt_cls = cls_map.get(action_kind)
        return tgt_cls is not None and any(isinstance(act, tgt_cls) for act in self.static_actions)


class Compressor:
    """Single flat base class for all compression algorithms and read-only probes.

    Outer-loop lifecycle hooks and inner-loop `on_pre_site / on_post_site` hooks all
    default to no-op implementations so subclasses override only what they need.
    """

    # Deterministic `on_prepare()` stage order:
    # 10 = operator_replace, 20 = static_permute_subset, 30 = canonical_quant, 50 = default
    prepare_stage: int = 50

    def bindings(self, spec: ModelSpecProtocol) -> Sequence[SiteBinding]:
        raise NotImplementedError(f"{type(self).__name__} must implement bindings(spec).")

    # --- Outer-loop session lifecycle ---
    def on_prepare(self, ctx: PrepareContext) -> None:
        pass

    def on_teardown(self, ctx: PrepareContext) -> None:
        pass

    # --- Outer-loop calibration lifecycle ---
    def on_calibrate_start(self, ctx: PrepareContext) -> None:
        pass

    def on_calibrate_end(self, ctx: PrepareContext) -> None:
        pass

    # --- Outer-loop 4-beat training lifecycle ---
    def on_train_step_start(self, ctx: TrainContext) -> None:
        pass

    def on_loss(self, ctx: LossContext, loss: torch.Tensor) -> torch.Tensor | None:
        return None

    def on_before_optimizer_step(self, ctx: TrainContext) -> None:
        pass

    def on_after_optimizer_step(self, ctx: TrainContext) -> None:
        pass

    # --- Outer-loop request lifecycle ---
    def on_request_start(self, ctx: RequestContext) -> None:
        pass

    def on_request_end(self, ctx: RequestContext) -> None:
        pass

    # --- Inner-loop hot-path site hooks ---
    def on_pre_site(self, ctx: SiteContext) -> Action | Sequence[Action] | None:
        return None

    def on_post_site(self, ctx: SiteContext) -> Action | Sequence[Action] | None:
        return None

    def on_site_grad(self, ctx: SiteContext, grad: torch.Tensor) -> None:
        """Invoked once per backward pass when `SiteBinding.autograd == 'observe'`."""
        del ctx, grad

    def aux_models(self) -> Sequence[AuxModelSpec]:
        """Declare external models to be lazily loaded by `Runtime` (`0` third-party imports in `compressors/`)."""
        return ()

    def knobs(self) -> Mapping[str, Any]:
        """Return runtime-tunable scalar/discrete hyperparameters (`RSI` hot knob updates)."""
        if is_dataclass(self):
            return {
                f.name: getattr(self, f.name)
                for f in fields(self)
                if not f.name.startswith("_") and f.name not in _NON_KNOB_FIELDS
            }
        return {
            k: v
            for k, v in vars(self).items()
            if not k.startswith("_") and k not in _NON_KNOB_FIELDS
        }

    def set_knobs(self, **updates: Any) -> None:
        """Atomically update tunable hyperparameters with validation rollback on failure."""
        if not updates:
            return
        allowed = set(self.knobs().keys())
        unknown = sorted(set(updates) - allowed)
        if unknown:
            raise ConfigValidationError(
                f"{type(self).__name__}.set_knobs received non-tunable or unknown fields {unknown}; allowed: {sorted(allowed)}."
            )
        prev = {k: getattr(self, k) for k in updates}
        try:
            for k, v in updates.items():
                object.__setattr__(self, k, v)
            post_init = getattr(self, "__post_init__", None)
            if callable(post_init):
                post_init()
        except Exception:
            for k, v in prev.items():
                object.__setattr__(self, k, v)
            raise


class SingleSitePruner(Compressor):
    """1-level convenience subclass for single-site score-based `TokenPrune(select)`.

    Subclasses implement `score(ctx) -> Tensor[N]` (1D canonical score, higher = keep).
    Automatically handles:
    - masking `PAD` to `-inf` and `protected` slots to `+inf`;
    - modality-agnostic host-known proportional/weighted budget calculation (zero GPU->CPU sync);
    - `merge_unit > 1` group-level pooling and contiguous patch expansion;
    - strictly ascending source-order `keep_indices`.
    """

    site: str = ""
    keep_ratio: float | None = None
    keep_tokens: int | None = None
    target_modality: NamedScope = "all"
    modality_weights: tuple[tuple[str, float], ...] | Mapping[str, float] = ()
    budget_mode: Literal["proportional"] = "proportional"
    timing: Literal["pre", "post"] = "post"
    phases: tuple[Phase, ...] = PREFILL_AND_TRAIN
    rounds: tuple[int, ...] | Literal["all"] = "all"
    signals: tuple[SignalKey[Any] | AttnScoreQuery, ...] = ()
    min_keep: int = 1

    def _resolved_modality_weights(self) -> dict[ModalityCode, float] | None:
        raw = self.modality_weights
        if not raw:
            return None
        pairs = raw.items() if isinstance(raw, Mapping) else raw
        out: dict[ModalityCode, float] = {}
        for k, v in pairs:
            m = get_modality(k) if isinstance(k, str) else k
            if m is None or not isinstance(m, int):
                raise ConfigValidationError(f"Unknown modality {k!r} in modality_weights.")
            wf = float(v)
            if wf <= 0.0:
                raise ConfigValidationError(f"modality_weights[{k!r}] must be > 0, got {wf}.")
            out[m] = wf
        return out

    def bindings(self, spec: ModelSpecProtocol) -> Sequence[SiteBinding]:
        if self.budget_mode != "proportional":
            raise ConfigValidationError(
                f"Unsupported budget_mode={self.budget_mode!r}; M4.5 enforces zero-sync host-known 'proportional' quotas "
                f"(use `modality_weights` for relative modality weighting)."
            )
        canon_tm = canonical_target_modality(self.target_modality)
        if canon_tm != self.target_modality:
            object.__setattr__(self, "target_modality", canon_tm)
        if isinstance(self.modality_weights, Mapping):
            norm_w = tuple(
                sorted(
                    (
                        (modality_name(int(k)) or str(k)).strip().lower()
                        if isinstance(k, int) and not isinstance(k, bool)
                        else str(k).strip().lower(),
                        float(v),
                    )
                    for k, v in self.modality_weights.items()
                )
            )
            object.__setattr__(self, "modality_weights", norm_w)
        self._resolved_modality_weights()
        resolve_target_modalities(self.target_modality)
        expanded = spec.expand_sites(self.site)
        if len(expanded) != 1:
            raise ConfigValidationError(
                f"SingleSitePruner expects pattern expanding to 1 site, got {expanded} from {self.site!r}."
            )
        return (
            SiteBinding(
                site=expanded[0],
                timing=self.timing,
                phases=tuple(self.phases),
                rounds=self.rounds,
                mode="composable",
                signals=tuple(self.signals),
                declared_effects=(ActionEffectSpec(action_kind="token_prune"),),
            ),
        )

    def score(self, ctx: SiteContext) -> torch.Tensor:
        raise NotImplementedError(f"{type(self).__name__} must implement score(ctx) -> 1D Tensor.")

    def _target_modalities(self) -> tuple[ModalityCode, ...] | None:
        return resolve_target_modalities(self.target_modality)

    def _keep_units_from_pool(self, total_valid: int, pool_tokens: int, unit: int) -> int:
        pool_units = pool_tokens // unit
        if pool_units <= 0:
            return total_valid // unit
        if self.keep_tokens is not None:
            if self.keep_tokens < 0:
                raise ConfigValidationError(f"keep_tokens must be >= 0, got {self.keep_tokens}.")
            requested = int(self.keep_tokens) // unit
        elif self.keep_ratio is not None:
            if not 0.0 < self.keep_ratio <= 1.0:
                raise ConfigValidationError(f"keep_ratio must be in (0, 1], got {self.keep_ratio}.")
            requested = int(round(pool_units * self.keep_ratio))
        else:
            raise ConfigValidationError(f"{type(self).__name__} requires either keep_ratio or keep_tokens.")
        target_units = min(pool_units, max(self.min_keep, requested))
        non_pool_units = (total_valid - pool_tokens) // unit
        return non_pool_units + target_units

    def _compute_host_keep_count(self, ctx: SiteContext, unit: int) -> int:
        if self.min_keep < 0:
            raise ConfigValidationError(f"min_keep must be >= 0, got {self.min_keep}.")
        mmap = ctx.modality_map
        tgt_mods = self._target_modalities()
        if tgt_mods is None:
            pool_tokens = mmap.host_valid_count - mmap.host_protected_count
        else:
            cnt = mmap.count(tgt_mods, unprotected=True)
            if cnt is None:
                raise ConfigValidationError(
                    f"Unprotected modality counts unavailable for target_modality={self.target_modality!r}."
                )
            pool_tokens = cnt
        return self._keep_units_from_pool(mmap.host_valid_count, pool_tokens, unit)

    def _compute_per_sample_keep_counts(self, ctx: SiteContext, unit: int) -> tuple[int, ...]:
        if self.min_keep < 0:
            raise ConfigValidationError(f"min_keep must be >= 0, got {self.min_keep}.")
        mmap = ctx.modality_map
        if mmap.host_sample_valid_counts is None:
            raise ConfigValidationError("ModalityMap.host_sample_valid_counts is required for B > 1 SingleSitePruner.")
        tgt_mods = self._target_modalities()
        counts: list[int] = []
        for b, sv in enumerate(mmap.host_sample_valid_counts):
            if tgt_mods is None:
                if mmap.host_sample_protected_counts is None:
                    raise ConfigValidationError("host_sample_protected_counts is required for B > 1 target_modality='all'.")
                pool_b = max(0, sv - mmap.host_sample_protected_counts[b])
            else:
                cnt_b = mmap.count(tgt_mods, unprotected=True, sample=b)
                if cnt_b is None:
                    raise ConfigValidationError("host_sample_unprotected_modality_counts is required for B > 1 pruning.")
                pool_b = cnt_b
            counts.append(self._keep_units_from_pool(sv, pool_b, unit) * unit)
        return tuple(counts)

    def _split_multi_mod_keeps(
        self,
        active_u: list[tuple[ModalityCode, int]],
        unit: int,
        target_keep_tokens: int | None = None,
    ) -> dict[ModalityCode, int]:
        total_u = sum(c for _, c in active_u) // unit
        total_tgt_tokens = (
            max(0, int(target_keep_tokens))
            if target_keep_tokens is not None
            else self._keep_units_from_pool(total_u * unit, total_u * unit, unit) * unit
        )
        return allocate_modality_budget(
            active_u,
            total_tgt_tokens,
            unit=unit,
            weights=self._resolved_modality_weights(),
            min_per_modality=1,
        )

    @torch.no_grad()
    def _select_indices(self, ctx: SiteContext) -> TokenPrune:
        return select_single_site_indices(self, ctx)

    def on_pre_site(self, ctx: SiteContext) -> Action | None:
        if self.timing == "pre":
            return self._select_indices(ctx)
        return None

    def on_post_site(self, ctx: SiteContext) -> Action | None:
        if self.timing == "post":
            return self._select_indices(ctx)
        return None


__all__ = [
    "Compressor",
    "SingleSitePruner",
    "SiteBinding",
    "allocate_modality_budget",
]
