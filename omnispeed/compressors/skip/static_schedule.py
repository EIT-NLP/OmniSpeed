# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Host-calibrated operation schedules, with scoped visual token selection."""

from dataclasses import dataclass, field

import torch
from torch.nn import functional as F

from omnispeed.compressors.functional.budget import resolve_eligible_layers, stage_layer_schedule
from omnispeed.compressors.functional.routing import calibrate_op_skip_plan
from omnispeed.compressors.prune.image_encoder import image_action
from omnispeed.compressors.replace.window import WindowAttentionReplace
from omnispeed.core.compressor import Compressor, SiteBinding
from omnispeed.core.modality import canonical_scope, resolve_target_modalities
from omnispeed.core.types import ActionEffectSpec, ConfigValidationError, PREFILL_AND_TRAIN, Region, Skip

__all__ = ["StaticLayerScheduleSkip", "OpSkipCompressor", "DOPCompressor", "HalfVCompressor",
           "HiDropCompressor", "ViCACompressor", "YOPOCompressor"]


def scope_mask(mmap, token_scope):
    """Named modality scope on the current stream, without device scalar reads."""
    codes = resolve_target_modalities(token_scope)
    result = mmap.valid_mask.clone() if codes is None else torch.zeros_like(mmap.valid_mask)
    if codes is not None:
        for code in codes:
            result = result | (mmap.modality == int(code))
    return result & mmap.valid_mask


def layer_index(site):
    return int(site.split(".")[2])


def select_visual(ctx, ratio, token_scope, *, diversity=False):
    x = torch.nan_to_num(ctx.hidden.reshape(-1, ctx.hidden.shape[-1]).float())
    scores = x.square().mean(-1)
    if diversity:
        mask = scope_mask(ctx.modality_map, token_scope).float()
        mmap = ctx.modality_map
        ids = mmap.sample_id.long()
        centers = x.new_zeros((mmap.batch_size, x.shape[-1])).index_add(0, ids, x * mask[:, None])
        counts = x.new_zeros(mmap.batch_size).index_add(0, ids, mask).clamp_min(1)
        centers = (centers / counts[:, None]).index_select(0, ids)
        text = (mmap.valid_mask & ~scope_mask(mmap, token_scope)).float()
        queries = x.new_zeros((mmap.batch_size, x.shape[-1])).index_add(0, ids, x * text[:, None])
        text_counts = x.new_zeros(mmap.batch_size).index_add(0, ids, text).clamp_min(1)
        queries = (queries / text_counts[:, None]).index_select(0, ids)
        # Feature diversity plus query relevance remains available without an
        # attention-signal subscription or a device-derived exit decision.
        scores = (1 - F.cosine_similarity(x, centers, dim=-1)) + F.cosine_similarity(x, queries, dim=-1)
    return image_action(ctx, lambda x, k, s, b: s.topk(k).indices.sort().values,
                        keep_ratio=ratio, token_scope=token_scope, scores=scores)


def skip_binding(site, action, phases):
    return SiteBinding(site, phases, timing="pre", static_actions=(action,))


@dataclass
class StaticLayerScheduleSkip(Compressor):
    """Independent block/attention/FFN schedules serialized as integer tuples.

    Subclasses describe a schedule; this base owns site validation, KV policy,
    phase handling and calibration. Block skips supersede sublayer skips.
    """

    attn_layers: tuple[int, ...] = ()
    ffn_layers: tuple[int, ...] = ()
    block_layers: tuple[int, ...] = ()
    token_scope: str | tuple[str, ...] = "vision"
    kv_mode: str = "keep"
    phases: tuple[str, ...] = PREFILL_AND_TRAIN
    _prune_ratios: dict = field(default_factory=dict, init=False, repr=False)
    _prune_skip_layers: frozenset[int] = field(default_factory=frozenset, init=False, repr=False)

    def __post_init__(self):
        self.token_scope = canonical_scope(self.token_scope)
        self.phases = (self.phases,) if isinstance(self.phases, str) else tuple(self.phases)
        if self.kv_mode not in ("keep", "drop"):
            raise ConfigValidationError("kv_mode must be keep or drop")
        for name in ("attn_layers", "ffn_layers", "block_layers"):
            values = tuple(getattr(self, name))
            if any(type(v) is not int or v < 0 for v in values) or len(set(values)) != len(values):
                raise ConfigValidationError(f"{name} must contain unique nonnegative layer indices")
            setattr(self, name, values)

    @classmethod
    def from_layer_scores(cls, scores, *, target_skip_count=None, threshold=None,
                          protected_layers=(0,), **kwargs):
        plan = calibrate_op_skip_plan(scores, target_skip_count=target_skip_count,
                                      threshold=threshold, protected_layers=protected_layers)
        schedule = {f"{target}_layers": tuple(i for i, ops in plan.items() if target in ops)
                    for target in ("block", "attn", "ffn")}
        return cls(**schedule, **kwargs)

    def schedule(self, layers):
        return {"block": self.block_layers, "attn": self.attn_layers, "ffn": self.ffn_layers}

    def prune_schedule(self, layers):
        return {}

    def bindings(self, spec):
        layers, _ = resolve_eligible_layers(spec, "all")
        full_attn, _ = resolve_eligible_layers(spec, "all_full_attn", require_full_attn=True)
        full_attn_set = set(full_attn)
        schedule = self.schedule(layers)
        if any(layer not in full_attn_set for layer in self.attn_layers):
            raise ConfigValidationError("attn_layers must only target full-attention decoder layers")
        prune_ratios = self.prune_schedule(layers)
        block_set = set(schedule.get("block", ()))
        out = []
        for layer, ratio in prune_ratios.items():
            if layer not in layers or not 0 < ratio <= 1:
                raise ConfigValidationError("invalid pruning layer or keep ratio")
            effects = [ActionEffectSpec("token_prune")]
            if layer in block_set:
                effects.append(ActionEffectSpec("skip", target="block", kv_mode=self.kv_mode))
            out.append(SiteBinding(f"llm.layer.{layer}.block", self.phases, timing="pre",
                                   declared_effects=tuple(effects)))
        for target, chosen in schedule.items():
            for layer in chosen:
                if layer not in layers:
                    raise ConfigValidationError(f"unknown decoder layer {layer}")
                if target == "attn" and (layer not in full_attn_set or f"llm.layer.{layer}.attn" not in spec.sites):
                    continue
                if target == "block" and layer in prune_ratios:
                    continue
                if target != "block" and layer in block_set:
                    continue
                action = Skip(Region(target, token_scope=self.token_scope),
                              kv_mode=None if target == "ffn" else self.kv_mode)
                out.append(skip_binding(f"llm.layer.{layer}.{target}", action, self.phases))
        self._prune_ratios = prune_ratios
        self._prune_skip_layers = frozenset(layer for layer in prune_ratios if layer in block_set)
        return tuple(out)

    def on_pre_site(self, ctx):
        layer = layer_index(ctx.site)
        ratio = self._prune_ratios.get(layer)
        if ratio is None:
            return None
        prune_act = select_visual(ctx, ratio, self.token_scope)
        if layer in self._prune_skip_layers:
            return (prune_act, Skip(Region("block", token_scope=self.token_scope), kv_mode=self.kv_mode))
        return prune_act


@dataclass
class OpSkipCompressor(StaticLayerScheduleSkip):
    """Independent calibrated visual operation skips, preserving readable KV."""

    @classmethod
    def from_op_scores(cls, scores, **kwargs):
        return cls.from_layer_scores(scores, **kwargs)


@dataclass
class DOPCompressor(StaticLayerScheduleSkip):
    """Independent cutoffs; drop follows the runtime's B=1 attention contract.

    Batched attention drop is deliberately rejected by the runtime. The
    default keep policy supports batching and retains full visual KV.
    """

    attn_cutoff_layer: int | None = None
    ffn_cutoff_layer: int | None = None

    def schedule(self, layers):
        for value in (self.attn_cutoff_layer, self.ffn_cutoff_layer):
            if value is not None and (type(value) is not int or value < 0):
                raise ConfigValidationError("cutoff layers must be nonnegative integers")
        return {"block": self.block_layers,
                "attn": tuple(i for i in layers if i in self.attn_layers or
                              (self.attn_cutoff_layer is not None and i >= self.attn_cutoff_layer)),
                "ffn": tuple(i for i in layers if i in self.ffn_layers or
                             (self.ffn_cutoff_layer is not None and i >= self.ffn_cutoff_layer))}


@dataclass
class HalfVCompressor(StaticLayerScheduleSkip):
    saturation_layer: int = 1
    tail_keep_ratio: float = 1.0

    def schedule(self, layers):
        if self.saturation_layer not in layers or self.kv_mode != "keep":
            raise ConfigValidationError("HalfV requires a valid saturation layer and kv_mode=keep")
        return {"block": tuple(i for i in layers if i >= self.saturation_layer)}

    def prune_schedule(self, layers):
        if not 0 < self.tail_keep_ratio <= 1:
            raise ConfigValidationError("tail_keep_ratio must be in (0, 1]")
        return {self.saturation_layer: self.tail_keep_ratio} if self.tail_keep_ratio < 1 else {}


@dataclass
class HiDropCompressor(StaticLayerScheduleSkip):
    kv_mode: str = "drop"
    inject_layer: int = 1
    exit_layer: int | None = None
    prune_layers: tuple[int, ...] = ()
    final_keep_ratio: float = 0.5

    def __post_init__(self):
        super().__post_init__()
        self.prune_layers = tuple(self.prune_layers)
        if type(self.inject_layer) is not int or self.inject_layer < 0:
            raise ConfigValidationError("HiDrop inject_layer must be a nonnegative integer")
        if self.exit_layer is not None and (type(self.exit_layer) is not int or self.exit_layer < 0):
            raise ConfigValidationError("HiDrop exit_layer must be a nonnegative integer")
        if any(type(v) is not int or v < 0 for v in self.prune_layers) or len(set(self.prune_layers)) != len(self.prune_layers):
            raise ConfigValidationError("HiDrop prune_layers must contain unique nonnegative integers")
        if not 0 < float(self.final_keep_ratio) <= 1:
            raise ConfigValidationError("HiDrop final_keep_ratio must be in (0, 1]")

    def schedule(self, layers):
        end = max(layers, default=-1) + 1 if self.exit_layer is None else self.exit_layer
        if not 0 <= self.inject_layer <= end <= len(layers) or self.kv_mode != "drop":
            raise ConfigValidationError("HiDrop requires 0 <= inject <= exit <= depth and kv_mode=drop")
        if any(i < self.inject_layer or i >= end for i in self.prune_layers):
            raise ConfigValidationError("HiDrop prune layers must lie between injection and exit")
        return {"block": tuple(i for i in layers if i < self.inject_layer or i >= end)}

    def prune_schedule(self, layers):
        return stage_layer_schedule(len(layers), self.prune_layers, shape="concave",
                                    final_ratio=self.final_keep_ratio, relative_to="current")


@dataclass
class ViCACompressor(StaticLayerScheduleSkip):
    refresh_layers: tuple[int, ...] = ()
    attn_only: bool = False
    query_scope: str | tuple[str, ...] | None = None
    kv_scope: str | tuple[str, ...] = "vision"

    def __post_init__(self):
        super().__post_init__()
        self.refresh_layers = tuple(self.refresh_layers)
        if any(type(v) is not int or v < 0 for v in self.refresh_layers) or len(set(self.refresh_layers)) != len(self.refresh_layers):
            raise ConfigValidationError("ViCA refresh_layers must contain unique nonnegative integers")
        if self.attn_layers or self.ffn_layers or self.block_layers:
            raise ConfigValidationError("ViCA does not accept explicit attn_layers/ffn_layers/block_layers; use refresh_layers")
        self.kv_scope = canonical_scope(self.kv_scope)
        if self.query_scope is not None:
            self.query_scope = canonical_scope(self.query_scope)
            if not self.attn_only:
                raise ConfigValidationError("ViCA query_scope requires attn_only=True")

    def bindings(self, spec):
        layers, _ = resolve_eligible_layers(spec, "all_full_attn", require_full_attn=True)
        if any(i not in layers for i in self.refresh_layers) or self.kv_mode != "keep":
            raise ConfigValidationError("ViCA refresh layers must be full attention and kv_mode=keep")
        target = "attn" if self.attn_only else "block"
        region = (Region(target, query_scope=self.token_scope if self.query_scope is None else self.query_scope,
                         kv_scope=self.kv_scope) if self.attn_only else Region(target, token_scope=self.token_scope))
        return tuple(skip_binding(f"llm.layer.{i}.{target}", Skip(region, kv_mode="keep"), self.phases)
                     for i in layers if i not in self.refresh_layers)


@dataclass
class YOPOCompressor(StaticLayerScheduleSkip):
    """Self-calibrated local attention, subunit skips, and deep visual freeze.

    Head/channel tuples are ordinary recipe data; no external mask is loaded.
    Calibration ranks host scores using the same operation-plan primitive for
    layers and each independent subunit axis.
    """

    local_layers: tuple[int, ...] = ()
    subunit_layers: tuple[int, ...] = ()
    attn_heads: tuple[int, ...] = ()
    ffn_channels: tuple[int, ...] = ()
    freeze_layer: int | None = None
    window_size: int = 32

    def __post_init__(self):
        super().__post_init__()
        for name in ("local_layers", "subunit_layers", "attn_heads", "ffn_channels"):
            values = tuple(getattr(self, name))
            if any(type(v) is not int or v < 0 for v in values) or len(set(values)) != len(values):
                raise ConfigValidationError(f"invalid {name}")
            setattr(self, name, values)
        if self.window_size < 1 or (self.freeze_layer is not None and self.freeze_layer < 0):
            raise ConfigValidationError("positive window size and nonnegative freeze layer required")

    @classmethod
    def from_calibration_scores(cls, scores, *, target_skip_count=0, head_scores=None,
                                channel_scores=None, skip_heads=0, skip_channels=0,
                                protected_layers=(0,), **kwargs):
        def subunits(values, count):
            if values is None:
                if count:
                    raise ConfigValidationError("subunit scores required for nonzero budget")
                return ()
            plan = calibrate_op_skip_plan(values, target_skip_count=count, protected_layers=())
            return tuple(k for k, v in plan.items() if v)
        return cls.from_layer_scores(scores, target_skip_count=target_skip_count,
                                     protected_layers=protected_layers,
                                     attn_heads=subunits(head_scores, skip_heads),
                                     ffn_channels=subunits(channel_scores, skip_channels), **kwargs)

    def schedule(self, layers):
        result = super().schedule(layers)
        result["block"] = tuple(i for i in layers if i in self.block_layers or
                                (self.freeze_layer is not None and i >= self.freeze_layer))
        return result

    def bindings(self, spec):
        out = list(super().bindings(spec))
        layers, _ = resolve_eligible_layers(spec, "all")
        full_attn, _ = resolve_eligible_layers(spec, "all_full_attn", require_full_attn=True)
        full_attn_set = set(full_attn)
        sched = self.schedule(layers)
        frozen = set(sched["block"])
        skipped_attn = set(sched["attn"])
        skipped_ffn = set(sched["ffn"])
        local = tuple(i for i in self.local_layers if i not in frozen and i not in skipped_attn and i in full_attn_set)
        if local:
            out.extend(WindowAttentionReplace(layers=local, window_size=self.window_size,
                                               query_scope=self.token_scope, kv_scope=self.token_scope,
                                               phases=self.phases).bindings(spec))
        for layer in self.subunit_layers:
            if layer not in layers:
                raise ConfigValidationError(f"unknown subunit layer {layer}")
            if layer in frozen:
                continue
            for target, units in (("attn", self.attn_heads), ("ffn", self.ffn_channels)):
                if not units:
                    continue
                if target == "attn" and (layer in skipped_attn or layer not in full_attn_set):
                    continue
                if target == "ffn" and layer in skipped_ffn:
                    continue
                region = Region(target, token_scope=self.token_scope,
                                **({"heads": units} if target == "attn" else {"channels": units}))
                out.append(skip_binding(f"llm.layer.{layer}.{target}",
                                        Skip(region, kv_mode="keep" if target == "attn" else None), self.phases))
        return tuple(out)
