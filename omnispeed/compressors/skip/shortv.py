# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""`ShortV` and `OpSkip` (`Skip(..., kv_mode='keep')` & sublayer `attn/ffn` skip) compressors.

Layer L3 (`omnispeed.compressors`): depends ONLY on `omnispeed.core`, `torch`, and stdlib.
Provenance: Clean-slate reimplementation of ShortV (ICCV 2025) and OpSkip for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

from omnispeed.compressors.functional.routing import calibrate_op_skip_plan
from omnispeed.core.compressor import Compressor, SiteBinding
from omnispeed.core.state import SiteContext
from omnispeed.core.types import (
    Action,
    ActionEffectSpec,
    ConfigValidationError,
    ModelSpecProtocol,
    PREFILL_ONLY,
    Phase,
    Region,
    Skip,
)


@dataclass
class ShortVSkip(Compressor):
    """`ShortV` / `OpSkip` operator-level skip preserving full read-only K/V (`kv_mode='keep'`).

    - `target='block', kv_mode='keep'` (`ShortV` / `OpSkip FROZEN`): freezes skipped residual rows
      (e.g. `token_scope='vision'`), evaluates full K/V for downstream/Decode visibility, and runs
      Q, Attention, O, and SwiGLU FFN strictly on non-skipped rows.
    - `target='ffn'` (`OpSkip FFN-ONLY`): runs full Attention and skips FFN on `token_scope`.
    - `target='attn'`: runs sublayer Attention skip (`kv_mode='keep' | 'drop'`) and full FFN.
    """

    site: str = ""
    replaced_layers: tuple[int, ...] | None = None
    target: Literal["block", "attn", "ffn"] = "block"
    token_scope: str | tuple[str, ...] = "vision"
    kv_mode: Literal["keep", "drop"] | None = "keep"
    phases: tuple[Phase, ...] = PREFILL_ONLY

    @classmethod
    def from_layer_importance(
        cls, layer_importance, *, target_skip_count, target="block", token_scope="vision",
        kv_mode="keep", protected_layers=(0,), phases=PREFILL_ONLY,
    ):
        """Construct a static skip recipe from host-side calibration scores."""
        scores = {(key, target) if isinstance(key, int) else key: value for key, value in layer_importance.items()}
        if any(op != target for _, op in scores):
            raise ConfigValidationError("ShortVSkip calibration keys must match its single target.")
        plan = calibrate_op_skip_plan(scores, target_skip_count=target_skip_count, protected_layers=protected_layers)
        return cls(replaced_layers=tuple(plan), target=target, token_scope=token_scope, kv_mode=kv_mode, phases=phases)

    def __post_init__(self) -> None:
        from omnispeed.core.modality import canonical_scope

        self.phases = (self.phases,) if isinstance(self.phases, str) else tuple(self.phases)
        self.token_scope = canonical_scope(self.token_scope)
        if self.target == "ffn":
            self.kv_mode = None
        elif self.kv_mode is None:
            self.kv_mode = "keep"
        if self.replaced_layers is not None:
            layers = tuple(int(i) for i in self.replaced_layers)
            if not layers or len(set(layers)) != len(layers) or min(layers) < 0:
                raise ConfigValidationError("replaced_layers must be non-empty, unique, and non-negative.")
            self.replaced_layers = layers
        if not self.site and not self.replaced_layers:
            raise ConfigValidationError("ShortVSkip requires either `site` pattern or `replaced_layers`.")
        _ = self._make_action()

    def _make_action(self) -> Skip:
        return Skip(
            region=Region(target=self.target, token_scope=self.token_scope),
            kv_mode=self.kv_mode,
        )

    def bindings(self, spec: ModelSpecProtocol) -> Sequence[SiteBinding]:
        if self.site:
            sites = spec.expand_sites(self.site)
        else:
            assert self.replaced_layers is not None
            expr = ",".join(str(i) for i in self.replaced_layers)
            sites = spec.expand_sites(f"llm.layer[{expr}].{self.target}")

        act = self._make_action()
        eff = ActionEffectSpec(
            action_kind="skip",
            target=self.target,
            token_scope_is_all=(self.token_scope == "all"),
            kv_mode=self.kv_mode,
        )
        return tuple(
            SiteBinding(
                site=s,
                timing="pre",
                phases=self.phases,
                mode="composable",
                static_actions=(act,),
                declared_effects=(eff,),
            )
            for s in sites
        )

    def on_pre_site(self, ctx: SiteContext) -> Action | None:
        del ctx
        return self._make_action()


__all__ = ["ShortVSkip"]
