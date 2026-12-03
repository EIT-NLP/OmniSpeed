# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Unified-Boundary KIVI KV-4bit Cache Quantization Compressor (`KVCacheQuantCompressor`).

Layer L3 (`omnispeed.compressors`): depends ONLY on `omnispeed.core`, `torch`, and stdlib.
Emits static `Quant(target_kind='kv_cache', bits=4, scheme='kivi_int4', symmetric=False)` bindings
on eligible full-attention `token_kv_cache` layers (auto-filtering linear-attention & sliding-window
layers when `layers='all'`, while strictly validating explicit layer lists at `bind()` time).

Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0); KIVI grouping inspired by
KIVI (ICML 2024, Liu et al., arXiv:2402.02750).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Sequence

from omnispeed.core._kv_quant_cache import KV4LayerSpec
from omnispeed.core.compressor import Compressor, SiteBinding
from omnispeed.core.types import (
    ActionEffectSpec,
    ConfigValidationError,
    INFER_ALL,
    ModelSpecProtocol,
    Phase,
    Quant,
)


@dataclass
class KVCacheQuantCompressor(Compressor):
    """Unified-Boundary KIVI 4-bit asymmetric KV cache compressor (`G=32, R=128` default)."""

    layers: Literal["all"] | Sequence[int] = "all"
    bits: int = 4
    group_size: int = 32
    residual_length: int = 128
    scheme: str = "kivi_int4"
    symmetric: bool = False
    phases: tuple[Phase, ...] = INFER_ALL
    _binding_notes: list[tuple[str, str]] = field(init=False, default_factory=list, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.phases = (self.phases,) if isinstance(self.phases, str) else tuple(self.phases)
        if self.layers != "all":
            self.layers = tuple(int(x) for x in self.layers)
        # Validate golden single-path KV-4bit parameters eagerly:
        _ = KV4LayerSpec(
            bits=int(self.bits),
            group_size=int(self.group_size),
            residual_length=int(self.residual_length),
            scheme=str(self.scheme),
            symmetric=bool(self.symmetric),
        )

    def bindings(self, spec: ModelSpecProtocol) -> Sequence[SiteBinding]:
        self._binding_notes = []
        if "llm" not in spec.components:
            raise ConfigValidationError("KVCacheQuantCompressor requires an 'llm' component in ModelSpec.")
        num_layers = int(spec.components["llm"].num_layers)
        if self.layers == "all":
            target_layers: list[int] = []
            skipped = 0
            for i in range(num_layers):
                s_name = f"llm.layer.{i}.attn"
                s_sp = spec.sites.get(s_name)
                if s_sp is None or s_sp.state_kind != "token_kv_cache" or "sliding_window" in s_sp.tags:
                    skipped += 1
                    continue
                target_layers.append(i)
            if skipped > 0:
                self._binding_notes.append(
                    ("auto_filter", f"KVCacheQuantCompressor: bound {len(target_layers)}/{num_layers} full-attention KV layers")
                )
        else:
            target_layers = list(self.layers)
            for i in target_layers:
                if not (0 <= i < num_layers):
                    raise ConfigValidationError(f"KVCacheQuantCompressor layer index {i} out of range [0, {num_layers}).")

        q_act = Quant(
            target_kind="kv_cache",
            bits=int(self.bits),
            group_size=int(self.group_size),
            symmetric=bool(self.symmetric),
            scheme=str(self.scheme),
            params=(("residual_length", int(self.residual_length)),),
        )
        eff = ActionEffectSpec(action_kind="quant", target="attn")
        return tuple(
            SiteBinding(
                site=f"llm.layer.{i}.attn",
                timing="pre",
                phases=self.phases,
                mode="composable",
                static_actions=(q_act,),
                declared_effects=(eff,),
            )
            for i in target_layers
        )


__all__ = ["KVCacheQuantCompressor"]
