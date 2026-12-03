# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Request-local FFN core selection with a fixed physical channel budget."""

from dataclasses import dataclass, field
import weakref

import torch

from omnispeed.compressors.functional import core_neuron_select
from omnispeed.compressors.functional.budget import resolve_eligible_layers
from omnispeed.compressors.skip.static_schedule import scope_mask
from omnispeed.core.compressor import Compressor, SiteBinding
from omnispeed.core.modality import canonical_scope, resolve_target_modalities
from omnispeed.core.types import ActionEffectSpec, ConfigValidationError, LLM_FFN_DOWN_IN, Region, Skip

__all__ = ["CoreMatchingCompressor"]


@dataclass
class CoreMatchingCompressor(Compressor):
    """Rank intermediate neurons by request energy, then emit disabled indices.

    By default a single RMS-pooled input projection estimates activation
    energy without computing the full FFN. Optional calibration-only signal
    capture can seed later decisions within the same request; inference does
    not subscribe to DOWN_IN, preserving native-linear physical reduction.
    No request activations or selected channel tensors live on this object.
    """

    layers: tuple[int, ...] | str = "all"
    keep_channels: int = 8
    token_scope: str | tuple[str, ...] = "vision"
    norm: str = "l2"
    capture_activations: bool = False
    phases: tuple[str, ...] = ("prefill", "decode", "train", "calibrate")
    _projections: dict = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self):
        if not isinstance(self.layers, str):
            self.layers = tuple(self.layers)
        self.token_scope = canonical_scope(self.token_scope)
        self.phases = tuple(self.phases) if not isinstance(self.phases, str) else (self.phases,)
        if type(self.keep_channels) is not int or self.keep_channels < 1 or self.norm not in ("l1", "l2"):
            raise ConfigValidationError("positive keep_channels and norm=l1 or l2 required")

    def _eligible_dense_layers(self, spec):
        layers, _ = resolve_eligible_layers(spec, self.layers)
        ffn_schemas = getattr(spec, "ffn_schemas", ())
        explicit = not isinstance(self.layers, str)
        out = []
        for layer in layers:
            site = f"llm.layer.{layer}.ffn"
            is_moe = layer < len(ffn_schemas) and bool(ffn_schemas[layer].is_moe)
            has_up = f"{site}.up_proj" in spec.projections
            if is_moe or not has_up:
                if explicit:
                    raise ConfigValidationError(f"CoreMatching requires dense FFN with up_proj at {site!r}")
                continue
            out.append(layer)
        return tuple(out)

    def bindings(self, spec):
        out = []
        for layer in self._eligible_dense_layers(spec):
            site = f"llm.layer.{layer}.ffn"
            out.append(SiteBinding(site, self.phases, timing="pre",
                                   declared_effects=(ActionEffectSpec("skip", target="ffn"),)))
            if self.capture_activations and "calibrate" in self.phases:
                out.append(SiteBinding(site, ("calibrate",), timing="post", mode="read_only",
                                       signals=(LLM_FFN_DOWN_IN,)))
        return tuple(out)

    def on_prepare(self, ctx):
        for layer in self._eligible_dense_layers(ctx.spec):
            if ctx.layer_scope is not None and ctx.layer_scope != ("llm", layer):
                continue
            site = f"llm.layer.{layer}.ffn"
            projection = ctx.get_projection(f"{site}.up_proj").module
            self._projections[site] = weakref.ref(projection)

    def on_pre_site(self, ctx):
        tgt_mods = resolve_target_modalities(self.token_scope)
        if ctx.phase == "decode" and tgt_mods is not None:
            n_tgt = ctx.modality_map.count(tgt_mods)
            if n_tgt is not None and int(n_tgt) == 0:
                return None
        key = (ctx.site, "core_activations")
        captured = ctx.state.get(key)
        if captured is not None:
            act, valid = captured
        else:
            ref = self._projections.get(ctx.site)
            projection = ref() if ref is not None else None
            if projection is None:
                raise ConfigValidationError("CoreMatching requires prepared FFN projections")
            with torch.no_grad():
                x = torch.nan_to_num(ctx.hidden.detach().reshape(-1, ctx.hidden.shape[-1]).float())
                valid_tokens = scope_mask(ctx.modality_map, self.token_scope).float()
                rms = ((x.square() * valid_tokens[:, None]).sum(0) / valid_tokens.sum().clamp_min(1)).sqrt()
                p = getattr(projection, "weight", None)
                if p is None:
                    p = next(projection.parameters(), None)
                dt = p.dtype if p is not None else ctx.hidden.dtype
                dev = p.device if p is not None else ctx.hidden.device
                # Calling the module under no_grad preserves LoRA without allocating a dead autograd graph.
                act = projection(rms.to(device=dev, dtype=dt)[None])
            valid = None
        if self.keep_channels > act.shape[-1]:
            raise ConfigValidationError("keep_channels exceeds FFN intermediate width")
        disabled, _ = core_neuron_select(act, self.keep_channels, valid_mask=valid, norm=self.norm)
        ctx.state[(ctx.site, "disabled_channels")] = disabled.detach()
        return Skip(Region("ffn", token_scope=self.token_scope, channels=disabled, channel_axis="intermediate"))

    def on_post_site(self, ctx):
        if ctx.has_signal(LLM_FFN_DOWN_IN):
            act = ctx.get_signal(LLM_FFN_DOWN_IN).detach()
            valid = scope_mask(ctx.modality_map, self.token_scope).reshape(act.shape[:-1])
            ctx.state[(ctx.site, "core_activations")] = (act, valid)

    def on_teardown(self, ctx):
        self._projections.clear()
