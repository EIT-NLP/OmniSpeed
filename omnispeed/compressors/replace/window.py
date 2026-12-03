# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Orthogonal `WindowAttentionReplace` (`pattern_replace`) compressor with `Sink-Window` & `source/slot/native_2d`.

Layer L3 (`omnispeed.compressors`): depends ONLY on `omnispeed.core`, `torch`, and stdlib.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from omnispeed.core.compressor import Compressor, SiteBinding
from omnispeed.core.regions import CoordMode, SinkReferential, parse_window_pattern
from omnispeed.core.types import (
    ALL_ACTIVE,
    ActionEffectSpec,
    ConfigValidationError,
    ModelSpecProtocol,
    Phase,
    Region,
    Replace,
    SubunitSpec,
)


@dataclass
class WindowAttentionReplace(Compressor):
    """Sliding / Sink-Window attention pattern replacement (`Replace(replace_kind='pattern_replace')`).

    - Defaults to `coord_mode='source'` (1D pre-prune causal sequence coordinate; automatically
      dispatches to FA2 native `window_size` on dense history layers without token drops).
    - Supports `coord_mode='slot'` (physical KV slot distance) and `'native_2d'` (stateless vision spatial patch grid without KV cache).
    - Composes cleanly with non-overlapping edge rules and co-bound `MWOP` `Skip` inside a single Softmax.
    """

    site: str | Sequence[str] = "llm.layer[*].attn"
    window_size: int = 128
    window_right: int = 0
    sink_size: int = 0
    sink_referential: SinkReferential = "global"
    coord_mode: CoordMode = "source"
    heads: SubunitSpec = "all"
    query_scope: str = "all"
    kv_scope: str = "all"
    log_mass_bias: bool = False
    layers: Sequence[int] | None = None
    component: str = "llm"
    phases: tuple[Phase, ...] = ALL_ACTIVE

    def __post_init__(self) -> None:
        from omnispeed.core.modality import normalize_scope_name

        self.phases = (self.phases,) if isinstance(self.phases, str) else tuple(self.phases)
        if isinstance(self.query_scope, str):
            self.query_scope = normalize_scope_name(self.query_scope)
        if isinstance(self.kv_scope, str):
            self.kv_scope = normalize_scope_name(self.kv_scope)
        if isinstance(self.heads, Sequence) and not isinstance(self.heads, str):
            self.heads = tuple(int(h) for h in self.heads)
        if self.layers is not None:
            self.layers = tuple(int(l) for l in self.layers)
        # Validate region and window parameters eagerly on construction:
        _ = parse_window_pattern(self._make_action())

    def _make_action(self) -> Replace:
        reg = Region(
            target="attn",
            query_scope=self.query_scope,
            kv_scope=self.kv_scope,
            heads=self.heads,
        )
        variant = "sink_window" if self.sink_size > 0 else "window"
        return Replace(
            region=reg,
            replace_kind="pattern_replace",
            variant=variant,
            params=(
                ("coord_mode", self.coord_mode),
                ("log_mass_bias", bool(self.log_mass_bias)),
                ("sink_referential", self.sink_referential),
                ("sink_size", int(self.sink_size)),
                ("window_right", int(self.window_right)),
                ("window_size", int(self.window_size)),
            ),
        )

    def _resolve_sites(self, spec: ModelSpecProtocol) -> tuple[str, ...]:
        if self.layers is not None:
            out: list[str] = []
            for l_idx in self.layers:
                s_name = f"{self.component}.layer.{int(l_idx)}.attn"
                if s_name not in spec.sites:
                    raise ConfigValidationError(f"Unknown attention site {s_name!r} for model {spec.model_type!r}.")
                if s_name not in out:
                    out.append(s_name)
            return tuple(out)
        patterns = (self.site,) if isinstance(self.site, str) else tuple(self.site)
        seen: list[str] = []
        for pat in patterns:
            for s_name in spec.expand_sites(pat):
                if s_name not in seen:
                    seen.append(s_name)
        return tuple(seen)

    def bindings(self, spec: ModelSpecProtocol) -> Sequence[SiteBinding]:
        expanded = self._resolve_sites(spec)
        act = self._make_action()
        wpat = parse_window_pattern(act)
        eff = ActionEffectSpec(
            action_kind="replace",
            target="attn",
            replace_kind="pattern_replace",
            uses_kv_scope=(self.kv_scope != "all" or (wpat.sink_size > 0 and wpat.sink_referential == "kv_scope")),
            uses_kv_positions=(wpat.coord_mode == "source"),
        )
        return tuple(
            SiteBinding(
                site=s_name,
                timing="pre",
                phases=self.phases,
                mode="composable",
                static_actions=(act,),
                declared_effects=(eff,),
            )
            for s_name in expanded
        )


__all__ = ["WindowAttentionReplace"]
