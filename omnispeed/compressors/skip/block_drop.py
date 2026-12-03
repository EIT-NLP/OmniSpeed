# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Foundational `Skip(target='block', kv_mode='drop')` compressor for Slice 1a.

Layer L3 (`omnispeed.compressors`): depends ONLY on `omnispeed.core`, `torch`, and stdlib.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

from omnispeed.core.compressor import Compressor, SiteBinding
from omnispeed.core.state import SiteContext
from omnispeed.core.types import (
    Action,
    ActionEffectSpec,
    INFER_ALL,
    ModelSpecProtocol,
    Phase,
    Region,
    Skip,
)


@dataclass
class BlockDropSkip(Compressor):
    """Block-level bypass (`kv_mode='drop'`).

    - When `token_scope == 'all'`, exposes `static_actions` on `SiteBinding` so `Runtime`
      solidifies the block into a zero-Python-callback identity pass during `on_prepare`.
    - When `token_scope != 'all'` (e.g. `'vision'`), executes compact `gather -> native block -> scatter`
      on non-skipped tokens without writing skipped tokens' KV into `LayeredCache`.
    """

    site: str
    token_scope: str = "vision"
    kv_mode: Literal["drop", "keep"] = "drop"
    phases: tuple[Phase, ...] = INFER_ALL

    def __post_init__(self) -> None:
        from omnispeed.core.modality import normalize_scope_name

        self.phases = (self.phases,) if isinstance(self.phases, str) else tuple(self.phases)
        if isinstance(self.token_scope, str):
            self.token_scope = normalize_scope_name(self.token_scope)
        _ = Skip(region=Region(target="block", token_scope=self.token_scope), kv_mode=self.kv_mode)

    def _make_action(self) -> Skip:
        return Skip(
            region=Region(target="block", token_scope=self.token_scope),
            kv_mode=self.kv_mode,
        )

    def bindings(self, spec: ModelSpecProtocol) -> Sequence[SiteBinding]:
        expanded = spec.expand_sites(self.site)
        action = self._make_action()
        is_whole_block_static = self.token_scope == "all" and self.kv_mode == "drop"
        effect = ActionEffectSpec(
            action_kind="skip",
            target="block",
            token_scope_is_all=(self.token_scope == "all"),
            kv_mode=self.kv_mode,
        )
        return tuple(
            SiteBinding(
                site=s,
                timing="pre",
                phases=self.phases,
                mode="composable",
                static_actions=(action,) if is_whole_block_static else (),
                declared_effects=(effect,),
            )
            for s in expanded
        )

    def on_pre_site(self, ctx: SiteContext) -> Action | None:
        if self.token_scope == "all" and self.kv_mode == "drop":
            # Handled via `static_actions` zero-callback solidification; fallback if co-bound.
            return self._make_action()
        return self._make_action()


__all__ = ["BlockDropSkip"]
