# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Image token compression in full-attention and hybrid decoder stacks."""

from dataclasses import dataclass, field
import math

import torch

from omnispeed.compressors.functional._image_ops import cluster_merge
from omnispeed.compressors.functional.budget import resolve_eligible_layers, stage_layer_schedule
from omnispeed.compressors.functional.merging import anchor_recycle_merge, bipartite_soft_match_merge
from omnispeed.compressors.functional.selection import topk_preserve_order
from omnispeed.compressors.prune.image_encoder import ImageTokenCompressor, image_action, visual_scores, expand_image_sites
from omnispeed.core.compressor import SiteBinding
from omnispeed.core.types import ActionEffectSpec, AttnScoreQuery, ConfigValidationError, TokenPrune

__all__ = ["PyramidDropPruner", "SparseVLMPruner", "VTWPruner", "FitPrunePruner",
           "FEATHERPruner", "MustDropPruner", "QCalPruner"]


def _attention(ctx, mode="last_text_token"):
    raw = ctx.get_signal(AttnScoreQuery(query_mode=mode, reduce_heads="mean"))
    mmap = ctx.modality_map
    if raw.ndim == 2 and mmap.layout == "padded_3d":
        return raw[:, -int(mmap.seq_len):].reshape(-1).float()
    return raw.reshape(-1)[-mmap.num_tokens:].float()


@dataclass
class DecoderImageCompressor(ImageTokenCompressor):
    """Resolve explicit layer requests and construct current-stream schedules.

    Explicit sites do not silently snap by default. Automatic stage selection
    uses the decoder's full-attention metadata and filters hybrid recurrent
    layers. The resolved schedule is runtime state, not serialized recipe data.
    """

    site: str = ""
    stages: tuple[int, ...] = ()
    auto_snap_full_attn: bool = True
    query_mode: str = "last_text_token"
    _ratios: dict = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self):
        super().__post_init__()
        self.stages = tuple(self.stages)
        if self.timing != "post":
            raise ConfigValidationError("attention-guided decoder pruning requires post timing")
        if self.keep_ratio <= 0:
            raise ConfigValidationError("decoder retention must be positive")
        AttnScoreQuery(query_mode=self.query_mode)

    def requested_layers(self, spec):
        if self.site:
            sites = spec.expand_sites(self.site)
            if any(spec.sites[s].component != "llm" or spec.sites[s].kind != "block" for s in sites):
                raise ConfigValidationError("decoder pruning requires llm block sites")
            layers = tuple(spec.sites[s].layer_idx for s in sites)
            if "*" in self.site:
                eligible, _ = resolve_eligible_layers(spec, "all_full_attn", require_full_attn=True)
                return tuple(i for i in layers if i in eligible)
            return resolve_eligible_layers(spec, layers, require_full_attn=True,
                                            auto_snap=self.auto_snap_full_attn)[0]
        policy = self.stages if self.stages else "all_full_attn"
        return resolve_eligible_layers(spec, policy, require_full_attn=True,
                                        auto_snap=self.auto_snap_full_attn)[0]

    def schedule(self, spec, layers):
        return stage_layer_schedule(max(layers, default=-1) + 1, layers, shape="pyramid",
                                     final_ratio=self.keep_ratio, relative_to="current")

    def bindings(self, spec):
        layers = tuple(sorted(self.requested_layers(spec)))
        if not layers:
            raise ConfigValidationError("no eligible full-attention pruning layers")
        schedule = self.schedule(spec, layers)
        ratios = {f"llm.layer.{i}.block": ratio for i, ratio in schedule.items()}
        query = AttnScoreQuery(query_mode=self.query_mode, reduce_heads="mean")
        out = tuple(SiteBinding(site, self.phases, timing="post", signals=(query,),
                                declared_effects=(ActionEffectSpec("token_prune"),)) for site in ratios)
        self._ratios = ratios
        self._active_sites = tuple(ratios)
        self._restore_pairs = {}
        return out

    def score(self, ctx):
        return _attention(ctx, self.query_mode)

    def on_post_site(self, ctx):
        if ctx.site in self._ratios:
            return self.compress(ctx, ratio=self._ratios[ctx.site])
        return None


@dataclass
class PyramidDropPruner(DecoderImageCompressor):
    """Geometric visual retention over selected full-attention decoder stages."""


@dataclass
class SparseVLMPruner(DecoderImageCompressor):
    """Text-only attention anchors with bucket-local recycling at each stage."""

    query_mode: str = "text_only"

    def pick(self, x, k, scores, buckets):
        return anchor_recycle_merge(x, topk_preserve_order(scores, k), bucket_ids=buckets)


@dataclass
class VTWPruner(ImageTokenCompressor):
    """Withdraw all unprotected in-scope tokens, except min_keep per sample.

    This static method does not consume attention and is also valid on a
    recurrent hybrid block. Protected tokens and other modalities survive.
    """

    site: str = ""
    withdraw_layer: int = 1
    keep_ratio: float = 0.0
    min_keep: int = 0

    def bindings(self, spec):
        if self.withdraw_layer < 0:
            raise ConfigValidationError("withdraw_layer must be nonnegative")
        requested = self.site or f"llm.layer.{self.withdraw_layer}.block"
        sites = spec.expand_sites(requested)
        out = tuple(SiteBinding(s, self.phases, timing="post",
                                declared_effects=(ActionEffectSpec("token_prune"),)) for s in sites)
        self._active_sites = tuple(sites)
        self._restore_pairs = {}
        return out

    def score(self, ctx):
        return torch.zeros(ctx.modality_map.num_tokens, device=ctx.hidden.device)

    def on_post_site(self, ctx):
        if ctx.site in self._active_sites:
            return self.compress(ctx, ratio=0.0)
        return None


@dataclass
class FitPrunePruner(DecoderImageCompressor):
    """Calibrate entropy/mass divergence, then retain more at sensitive layers.

    Calibration observations are detached device scalars accumulated during
    forward. Only on_calibrate_end transfers the compact per-layer statistics
    to the host. from_layer_scores accepts offline host statistics directly.
    Scores are serialized as pairs; no tensor becomes a recipe parameter.
    """

    layer_scores: tuple[tuple[int, float], ...] = ()
    phases: tuple[str, ...] = ("prefill", "train", "calibrate")
    _observations: dict = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self):
        super().__post_init__()
        self.layer_scores = tuple((int(i), float(s)) for i, s in self.layer_scores)
        if any(i < 0 or not math.isfinite(s) or s < 0 for i, s in self.layer_scores):
            raise ConfigValidationError("layer scores must have nonnegative layers and finite nonnegative scores")

    @classmethod
    def from_layer_scores(cls, layer_scores, **kwargs):
        pairs = tuple(layer_scores.items()) if isinstance(layer_scores, dict) else tuple(enumerate(layer_scores))
        return cls(layer_scores=pairs, stages=tuple(i for i, _ in pairs), **kwargs)

    def schedule(self, spec, layers):
        if not self.layer_scores:
            return super().schedule(spec, layers)
        sensitivity = dict(self.layer_scores)
        inverse = [1 / (1 + sensitivity.get(i, 0.0)) for i in layers]
        total = sum(inverse)
        cumulative, absolute = 0.0, []
        for weight in inverse:
            cumulative += weight / total
            absolute.append(self.keep_ratio ** cumulative)
        return stage_layer_schedule(max(layers) + 1, layers, absolute, relative_to="current")

    def on_calibrate_start(self, ctx):
        self._observations = {}

    def on_post_site(self, ctx):
        if ctx.site not in self._ratios:
            return None
        if ctx.phase == "calibrate":
            mmap = ctx.modality_map
            score = self.score(ctx).clamp_min(0)
            valid = mmap.valid_mask.to(device=score.device)
            batch = int(mmap.batch_size)
            if batch <= 0 or score.numel() == 0:
                value = score.new_zeros(())
            elif mmap.layout == "padded_3d" and mmap.seq_len is not None and score.numel() == batch * int(mmap.seq_len):
                s_len = int(mmap.seq_len)
                valid_2d = valid.view(batch, s_len)
                score_2d = torch.where(valid_2d, score.view(batch, s_len), 0.0)
                p = score_2d / score_2d.sum(dim=-1, keepdim=True).clamp_min(1e-12)
                entropy = -(p * p.clamp_min(1e-12).log()).sum(dim=-1)
                valid_f = valid_2d.to(score.dtype)
                uniform = valid_f / valid_f.sum(dim=-1, keepdim=True).clamp_min(1.0)
                divergence = (p - uniform).abs().sum(dim=-1)
                has_valid = valid_2d.any(dim=-1)
                per_sample = torch.where(has_valid, entropy + divergence, 0.0)
                value = (per_sample.sum() / has_valid.to(score.dtype).sum().clamp_min(1.0)).detach()
            else:
                sid = mmap.sample_id.to(device=score.device, dtype=torch.int64).clamp(0, batch - 1)
                score_v = torch.where(valid, score, 0.0)
                valid_f = valid.to(score.dtype)
                score_sum = score.new_zeros(batch).index_add(0, sid, score_v)
                valid_cnt = score.new_zeros(batch).index_add(0, sid, valid_f)
                p = score_v / score_sum.index_select(0, sid).clamp_min(1e-12)
                uniform = valid_f / valid_cnt.index_select(0, sid).clamp_min(1.0)
                tok_metric = -(p * p.clamp_min(1e-12).log()) + (p - uniform).abs()
                per_sample = score.new_zeros(batch).index_add(0, sid, tok_metric)
                has_valid = valid_cnt > 0
                value = (torch.where(has_valid, per_sample, 0.0).sum() / has_valid.to(score.dtype).sum().clamp_min(1.0)).detach()
            layer = int(ctx.site.split(".")[2])
            previous, count = self._observations.get(layer, (torch.zeros_like(value), 0))
            self._observations[layer] = (previous + value, count + 1)
            return None
        return self.compress(ctx, ratio=self._ratios[ctx.site])

    def on_calibrate_end(self, ctx):
        if not self._observations:
            raise ConfigValidationError(
                "FitPrunePruner calibration collected zero observations; "
                "ensure calibration executes bound decoder sites in phase='calibrate'."
            )
        self.layer_scores = tuple((layer, float((value / count).item()))  # check_public: allow-cold-sync
                                  for layer, (value, count) in sorted(self._observations.items()))
        self._observations = {}
        # Refresh ratios on the already-bound sites; subscriptions stay valid.
        layers = tuple(int(site.split(".")[2]) for site in self._ratios)
        if layers and self.layer_scores:
            self._ratios = {f"llm.layer.{i}.block": ratio for i, ratio in self.schedule(None, layers).items()}


@dataclass
class FEATHERPruner(DecoderImageCompressor):
    """Early uniform spatial stride followed by deeper attention selection."""

    early_layer: int = 0
    prune_layer: int = 2
    early_ratio: float = 0.75
    _early_site: str = field(default="", init=False, repr=False, compare=False)

    def __post_init__(self):
        super().__post_init__()
        if self.early_layer < 0 or self.prune_layer <= self.early_layer or not 0 < self.early_ratio <= 1:
            raise ConfigValidationError("FEATHER needs early_layer < prune_layer and early_ratio in (0,1]")

    def requested_layers(self, spec):
        snapped = resolve_eligible_layers(spec, (self.prune_layer,), require_full_attn=True,
                                          auto_snap=self.auto_snap_full_attn)[0]
        if snapped and snapped[0] > self.early_layer:
            return snapped
        all_full = resolve_eligible_layers(spec, "all_full_attn")[0]
        deeper = [l for l in all_full if l > self.early_layer]
        if not deeper:
            raise ConfigValidationError(
                f"FEATHER requires a full-attention layer strictly after early_layer={self.early_layer}."
            )
        return (min(deeper, key=lambda l: (abs(l - self.prune_layer), l)),)

    def bindings(self, spec):
        early_site = spec.expand_sites(f"llm.layer.{self.early_layer}.block")[0]
        deeper = super().bindings(spec)
        self._early_site = early_site
        early = SiteBinding(early_site, self.phases, timing="post",
                            declared_effects=(ActionEffectSpec("token_prune"),))
        return (early,) + deeper

    def on_post_site(self, ctx):
        if ctx.site == self._early_site:
            def uniform(x, k, scores, buckets):
                # Midpoint sampling gives equal-width spatial bins, avoiding
                # the left-edge bias of simply retaining an initial prefix.
                return ((torch.arange(k, device=x.device) + 0.5) * x.shape[0] / max(1, k)).long()
            return image_action(ctx, uniform, keep_ratio=self.early_ratio,
                                token_scope=self.token_scope, min_keep=self.min_keep)
        return super().on_post_site(ctx)


@dataclass
class MustDropPruner(DecoderImageCompressor):
    """Optional safe vision merge, projector DPC, and decoder attention drop.

    Decode-stage KV eviction is intentionally outside this token-only class.
    The vision phase uses its own temporary bubble ending at projector pre.
    """

    vision_site: str | None = None
    projector_site: str | None = "projector*"
    vision_ratio: float = 0.75
    projector_ratio: float = 0.75
    _vision_resolved: str = field(default="", init=False, repr=False, compare=False)
    _projectors: tuple = field(default=(), init=False, repr=False, compare=False)

    def __post_init__(self):
        super().__post_init__()
        if not 0 < self.vision_ratio <= 1 or not 0 < self.projector_ratio <= 1:
            raise ConfigValidationError("MustDrop vision/projector ratios must be in (0,1]")

    def bindings(self, spec):
        projectors = expand_image_sites(spec, self.projector_site) if self.projector_site else ()
        vision_resolved = ""
        restore_pairs = {}
        extra = []
        if self.vision_site:
            vision = spec.expand_sites(self.vision_site)
            if len(vision) != 1:
                raise ConfigValidationError("MustDrop vision stage requires one vision and projector site")
            grid_locked = spec.sites[vision[0]].grid_locked or spec.components["vision"].grid_locked
            restore = spec.expand_sites("vision.layer[-1].block" if grid_locked else "projector")
            if len(restore) != 1:
                raise ConfigValidationError("MustDrop vision stage requires one vision and projector site")
            vision_resolved = vision[0]
            restore_pairs = {restore[0]: vision[0]}
            extra.extend((SiteBinding(vision[0], self.phases, timing="post",
                                      declared_effects=(ActionEffectSpec("token_prune", is_temporary_merge=True),)),
                          SiteBinding(restore[0], self.phases, timing="pre",
                                      declared_effects=(ActionEffectSpec("token_prune", is_restore=True, restore_from_site=vision[0]),))))
        extra.extend(SiteBinding(s, self.phases, timing="post", declared_effects=(ActionEffectSpec("token_prune"),))
                     for s in projectors)
        out = list(super().bindings(spec)) + extra
        self._vision_resolved = vision_resolved
        self._projectors = projectors
        self._restore_pairs = restore_pairs
        return tuple(out)

    def on_post_site(self, ctx):
        if ctx.site == self._vision_resolved:
            def merge(x, k, scores, buckets):
                return bipartite_soft_match_merge(x, min(x.shape[0] - k, x.shape[0] // 2),
                                                  bucket_ids=buckets, host_valid_count=x.shape[0])
            return image_action(ctx, merge, keep_ratio=self.vision_ratio,
                                token_scope=self.token_scope, min_keep=self.min_keep)
        if ctx.site in self._projectors:
            def cluster(x, k, scores, buckets):
                return cluster_merge(x, k, bucket_ids=buckets)
            return image_action(ctx, cluster, keep_ratio=self.projector_ratio,
                                token_scope=self.token_scope, min_keep=self.min_keep)
        return super().on_post_site(ctx)


@dataclass
class QCalPruner(DecoderImageCompressor):
    """Record an early visual prior and align it to later query attention."""

    prior_layer: int = 0
    prune_layer: int = 2
    alpha: float = 0.5
    _prior_site: str = field(default="", init=False, repr=False, compare=False)

    def __post_init__(self):
        super().__post_init__()
        if not 0 <= self.alpha <= 1 or self.prior_layer < 0 or self.prune_layer <= self.prior_layer:
            raise ConfigValidationError("Q-Cal requires prior_layer < prune_layer and alpha in [0,1]")

    def requested_layers(self, spec):
        snapped = resolve_eligible_layers(spec, (self.prune_layer,), require_full_attn=True,
                                          auto_snap=self.auto_snap_full_attn)[0]
        if snapped and snapped[0] > self.prior_layer:
            return snapped
        all_full = resolve_eligible_layers(spec, "all_full_attn")[0]
        deeper = [l for l in all_full if l > self.prior_layer]
        if not deeper:
            raise ConfigValidationError(
                f"Q-Cal requires a full-attention layer strictly after prior_layer={self.prior_layer}."
            )
        return (min(deeper, key=lambda l: (abs(l - self.prune_layer), l)),)

    def bindings(self, spec):
        prior_site = spec.expand_sites(f"llm.layer.{self.prior_layer}.block")[0]
        out = super().bindings(spec)
        self._prior_site = prior_site
        return (SiteBinding(prior_site, self.phases, timing="post", mode="read_only"),) + out

    def on_post_site(self, ctx):
        if ctx.site == self._prior_site:
            mmap = ctx.modality_map
            prior = torch.where(mmap.valid_mask, visual_scores(ctx).detach(), 0.0)
            ctx.state["prior"] = (prior, mmap.domain, mmap.version)
            return None
        return super().on_post_site(ctx)

    def score(self, ctx):
        query = _attention(ctx, self.query_mode)
        saved = ctx.state.get("prior")
        if saved is None:
            return query
        prior, domain, version = saved
        mmap = ctx.modality_map
        if domain != mmap.domain or version != mmap.version:
            delta = ctx.compose_path(domain, version, mmap.domain, mmap.version)
            mapping = delta.old_to_new.to(query.device)
            valid = (mapping >= 0) & (mapping < query.numel())
            dst = torch.where(valid, mapping, query.numel())
            values = torch.where(valid, prior.to(query.device), 0.0)
            sums = query.new_zeros(query.numel() + 1).index_add(0, dst, values)
            count = query.new_zeros(query.numel() + 1).index_add(0, dst, valid.float())
            prior = sums[:-1] / count[:-1].clamp_min(1)
        if prior.numel() != query.numel():
            raise ConfigValidationError("Q-Cal prior requires a valid layout lineage path")
        prior = torch.nan_to_num(prior.float(), nan=0.0, posinf=0.0, neginf=0.0)
        query = torch.nan_to_num(query.float(), nan=0.0, posinf=0.0, neginf=0.0)
        combined = torch.zeros_like(query)
        for sample in range(mmap.batch_size):
            active = mmap.valid_mask & (mmap.sample_id == sample)
            p = torch.where(active, prior, 0.0)
            q = torch.where(active, query, 0.0)
            combined = combined + (1 - self.alpha) * p / p.abs().amax().clamp_min(1e-8)
            combined = combined + self.alpha * q / q.abs().amax().clamp_min(1e-8)
        return combined
