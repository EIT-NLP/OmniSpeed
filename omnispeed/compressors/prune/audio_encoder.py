# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Clean-room acoustic token reductions with fixed host budgets.

The shared layout adapter treats protected and non-audio tokens as singleton
edges. Multi-clip inputs supply host bucket counts in lexicographic
(sample_id, media_id, chunk_id) order; media_id is the layout's media-instance
identifier. A missing partition is rejected rather than pooling across clips.
"""

from dataclasses import dataclass, field
import math

import torch
from torch.nn import functional as F

from omnispeed.compressors.functional.budget import allocate_segment_budget, resolve_projector_sites
from omnispeed.compressors.functional.merging import MergePlan, anchor_recycle_merge, bipartite_soft_match_merge
from omnispeed.compressors.functional.selection import segmentwise_select_by_ids, topk_preserve_order
from omnispeed.compressors.prune.image_encoder import image_action
from omnispeed.core.compressor import Compressor, SiteBinding
from omnispeed.core.modality import NamedScope
from omnispeed.core.types import ActionEffectSpec, ConfigValidationError, PREFILL_AND_TRAIN, TokenPrune

__all__ = ["AToMePruner", "UnSegPruner", "LTBMPruner", "SegmentwiseTopKPruner",
           "TimePrunePruner", "AudioTokenCompressor", "segment_select"]


def _integer_knob(name, value, minimum=1):
    """Fail at recipe construction, before a malformed budget reaches topk.

    YAML booleans are Python integers and fractional segment sizes otherwise
    survive positivity checks, only failing later inside a tensor allocation.
    Neither is a meaningful fixed-shape scheduling parameter.
    """
    if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
        raise ConfigValidationError(f"{name} must be an integer >= {minimum}")


def segment_select(x, k, scores, *, segment_len=8, num_segments=None, floor=1):
    """Uniform temporal segments with feasible floor quotas and exact total K.

    When the requested budget cannot cover every original segment, adjacent
    segments are coarsened. This preserves one representative per effective
    segment without silently increasing the caller's retention budget.
    """
    n = x.shape[0]
    if not n or not k:
        return torch.arange(n, device=x.device)[:0]
    desired = num_segments if num_segments is not None else math.ceil(n / segment_len)
    max_by_floor = (k // floor) if floor > 0 else n
    count = min(n, desired, max(1, max_by_floor))
    ids = torch.arange(n, device=x.device) * count // n
    caps = torch.zeros(count, dtype=torch.int64, device=x.device).scatter_add(0, ids, torch.ones_like(ids))
    sums = torch.zeros(count, device=x.device).scatter_add(0, ids, scores.float())
    floors = torch.minimum(caps, torch.full_like(caps, min(floor, k // count)))
    budget = allocate_segment_budget(k, sums / caps.clamp_min(1), seg_capacities=caps, seg_floors=floors)
    return segmentwise_select_by_ids(scores, ids, budget, k)


@dataclass
class AudioTokenCompressor(Compressor):
    """Shared configuration and audio-only projector dispatch.

    Subclasses receive a compact, unprotected, single-clip audio pool. The
    adapter restores physical source indices and exact per-sample counts.
    No tensor or request state is stored in a serializable recipe field.
    """

    keep_ratio: float = 0.5
    token_scope: NamedScope = "audio"
    min_keep: int = 1
    phases: tuple[str, ...] = PREFILL_AND_TRAIN
    _proj_site: str = field(default="", init=False, repr=False, compare=False)

    def __post_init__(self):
        self.phases = (self.phases,) if isinstance(self.phases, str) else tuple(self.phases)
        _integer_knob("min_keep", self.min_keep)
        if not 0 < self.keep_ratio <= 1 or self.min_keep < 1:
            raise ConfigValidationError("audio retention requires 0 < keep_ratio <= 1 and min_keep >= 1")
        if self.token_scope != "audio":
            raise ConfigValidationError("audio compressors require token_scope='audio'")

    def bindings(self, spec):
        aud_sites = resolve_projector_sites(spec, ("audio",))
        if not aud_sites:
            raise ConfigValidationError(f"No audio projector site in ModelSpec({spec.model_type!r}).")
        proj_site = aud_sites[0][1]
        spec.expand_sites(proj_site)
        self._proj_site = proj_site
        return (SiteBinding(proj_site, self.phases, timing="post",
                            declared_effects=(ActionEffectSpec("token_prune"),)),)

    def score(self, ctx):
        x = ctx.hidden.reshape(ctx.modality_map.num_tokens, ctx.hidden.shape[-1])
        return torch.where(ctx.modality_map.valid_mask[:, None], x.float(), 0.0).norm(dim=-1)

    def compress(self, ctx, *, ratio=None):
        def pick(x, k, scores, buckets):
            ctx.defer_check((buckets == buckets[:1]).all(),
                            "audio compression requires host bucket counts for multiple media/chunks")
            return self.pick(x, k, scores, buckets)

        return image_action(ctx, pick, keep_ratio=self.keep_ratio if ratio is None else ratio,
                            token_scope=self.token_scope, min_keep=self.min_keep, scores=self.score(ctx))

    def on_post_site(self, ctx):
        if not self._proj_site or ctx.modality_map.domain != self._proj_site:
            return None
        if ctx.site == self._proj_site:
            return self.compress(ctx)
        return None


@dataclass
class AToMePruner(AudioTokenCompressor):
    """Adjacent-frame cosine matching with explicit tower restoration.

    A single matching pass removes at most floor(N/2) frames. An odd final
    frame is always a surviving destination. Tower placement restores the
    complete original sequence before the stride-2 projector boundary.
    """

    merge_site: str = "auto"
    restore_site: str | None = "auto"
    restore_timing: str = "pre"
    _merge_site: str = field(default="", init=False, repr=False, compare=False)
    _temporary: bool = field(default=False, init=False, repr=False, compare=False)
    _enc_domain: str = field(default="", init=False, repr=False, compare=False)

    def bindings(self, spec):
        aud_sites = resolve_projector_sites(spec, ("audio",))
        if not aud_sites:
            raise ConfigValidationError(f"No audio projector site in ModelSpec({spec.model_type!r}).")
        proj_site = aud_sites[0][1]
        aud_enc_comps = frozenset(
            t.encoder_component for t in getattr(spec, "towers", ())
            if "audio" in getattr(t, "modalities", ())
        ) or frozenset({"audio"})
        target_merge = proj_site if self.merge_site == "auto" else self.merge_site
        sites = spec.expand_sites(target_merge)
        if len(sites) != 1:
            raise ConfigValidationError("A-ToMe requires one merge site")
        site = sites[0]
        s_spec = spec.sites[site]
        tower = s_spec.kind == "block" and s_spec.component in aud_enc_comps
        if site != proj_site and not tower:
            raise ConfigValidationError(f"A-ToMe requires an audio block or {proj_site}")
        unit = s_spec.merge_unit
        resolved_restore = proj_site if self.restore_site == "auto" else self.restore_site
        if tower and (resolved_restore != proj_site or self.restore_timing != "pre"):
            raise ConfigValidationError(f"audio merge_unit={unit} requires paired {proj_site}:pre restore")
        out = [SiteBinding(site, self.phases, timing="post",
                           declared_effects=(ActionEffectSpec("token_prune", is_temporary_merge=tower),))]
        if tower:
            spec.expand_sites(proj_site)
            out.append(SiteBinding(proj_site, self.phases, timing="pre",
                       declared_effects=(ActionEffectSpec("token_prune", is_restore=True, restore_from_site=site),)))
        self._proj_site = proj_site
        self._merge_site = site
        self._temporary = tower
        self._enc_domain = s_spec.component if tower else proj_site
        return tuple(out)

    def pick(self, x, k, scores, buckets):
        return bipartite_soft_match_merge(x, min(x.shape[0] - k, x.shape[0] // 2),
                                          window=1, bucket_ids=buckets)

    def on_pre_site(self, ctx):
        if not (self._temporary and self._proj_site and ctx.site == self._proj_site):
            return None
        if ctx.modality_map.domain not in (self._enc_domain, self._proj_site):
            return None
        if not ctx.state.pop("atome_merged", False):
            return None
        return TokenPrune.restore(self._merge_site)

    def on_post_site(self, ctx):
        expected = self._enc_domain if self._temporary else self._proj_site
        if not expected or ctx.modality_map.domain != expected:
            return None
        if ctx.site == self._merge_site:
            act = self.compress(ctx)
            if self._temporary:
                ctx.state["atome_merged"] = act is not None
            return act
        return None


@dataclass
class UnSegPruner(AudioTokenCompressor):
    """Exact acoustic segmentation by strongest adjacent cosine boundaries.

    Segment representatives are the first frames; every source contributes
    to exactly one contiguous segment. Original token mass is included by
    the shared adapter, so repeated compression preserves weighted means.
    """

    target_segments: int | None = None

    def __post_init__(self):
        super().__post_init__()
        if self.target_segments is not None:
            _integer_knob("target_segments", self.target_segments)

    def pick(self, x, k, scores, buckets):
        n = x.shape[0]
        k = min(n, self.target_segments) if self.target_segments is not None else k
        if not k:
            return anchor_recycle_merge(x, torch.arange(n, device=x.device)[:0], bucket_ids=buckets)
        f = F.normalize(x.float(), dim=-1)
        novelty = 1 - (f[1:] * f[:-1]).sum(-1)
        cuts = topk_preserve_order(novelty, k - 1) + 1
        reps = torch.cat((torch.zeros(1, dtype=torch.int64, device=x.device), cuts))
        starts = torch.zeros(n, dtype=torch.int64, device=x.device).scatter(0, reps, 1)
        return MergePlan("merge", n, k, reps, src_to_dst=starts.cumsum(0) - 1,
                         weights=torch.ones(n, device=x.device))


@dataclass
class LTBMPruner(AudioTokenCompressor):
    """Local temporal matching with composable multi-pass lineage.

    Each pass respects its floor(N/2) matching capacity. Later similarities
    are computed on FP32 pooled features, with aggregate mass retained, and
    the returned mapping addresses the original input rather than the last
    intermediate stream. num_iters is an upper bound on matching passes.
    """

    window_size: int = 4
    num_iters: int = 2

    def __post_init__(self):
        super().__post_init__()
        _integer_knob("window_size", self.window_size)
        _integer_knob("num_iters", self.num_iters)

    def pick(self, x, k, scores, buckets):
        n = x.shape[0]
        mapping = torch.arange(n, device=x.device)
        reps = mapping
        current, mass = x.float(), torch.ones(n, device=x.device)
        for _ in range(self.num_iters):
            count = current.shape[0]
            r = min(count - k, count // 2)
            if r <= 0:
                break
            plan = bipartite_soft_match_merge(current, r, window=self.window_size,
                                              bucket_ids=buckets[reps], mass=mass, apply_merge=True)
            mapping = plan.src_to_dst[mapping]
            reps = reps[plan.rep_indices]
            current, mass = plan.merged_x, plan.merged_mass
        return MergePlan("merge", n, reps.numel(), reps, src_to_dst=mapping,
                         weights=torch.ones(n, device=x.device))


@dataclass
class SegmentwiseTopKPruner(AudioTokenCompressor):
    """Salience selection with floor-protected uniform temporal segments.

    segment_len determines the desired number of segments unless an explicit
    num_segments overrides it. Each feasible segment receives seg_floor
    slots before remaining budget is distributed according to salience.
    Budgets are allocated separately for every sample/media/chunk pool.
    """

    segment_len: int = 8
    num_segments: int | None = None
    seg_floor: int = 1

    def __post_init__(self):
        super().__post_init__()
        _integer_knob("segment_len", self.segment_len)
        _integer_knob("seg_floor", self.seg_floor, minimum=0)
        if self.num_segments is not None:
            _integer_knob("num_segments", self.num_segments)

    def pick(self, x, k, scores, buckets):
        return segment_select(x, k, scores, segment_len=self.segment_len,
                              num_segments=self.num_segments, floor=self.seg_floor)


@dataclass
class TimePrunePruner(AudioTokenCompressor):
    """Keep trajectory deviations and optional cosine-recycled micro-frames.

    Endpoint interpolation repeats the boundary frame. No synthetic frame
    is read from the neighboring clip, even when clips share a batch row.
    """

    novelty_weight: float = 1.0
    recycle: bool = False

    def __post_init__(self):
        super().__post_init__()
        if not math.isfinite(self.novelty_weight) or self.novelty_weight < 0:
            raise ConfigValidationError("novelty_weight must be finite and nonnegative")

    def pick(self, x, k, scores, buckets):
        f = x.float()
        left = torch.cat((f[:1], f[:-1]))
        right = torch.cat((f[1:], f[-1:]))
        deviation = (f - 0.5 * (left + right)).norm(dim=-1)
        novelty = 1 - F.cosine_similarity(f, left, dim=-1)
        keep = topk_preserve_order(deviation + self.novelty_weight * novelty, k)
        return anchor_recycle_merge(x, keep, bucket_ids=buckets) if self.recycle else keep
