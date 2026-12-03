# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Clean-room image encoder reductions and their shared host-budget adapter."""

from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from typing import Callable

import torch
from torch import Tensor

from omnispeed.compressors.functional._image_ops import cluster_merge
from omnispeed.compressors.functional.budget import resolve_projector_sites
from omnispeed.compressors.functional.merging import MergePlan, anchor_recycle_merge, bipartite_soft_match_merge
from omnispeed.compressors.functional.scoring import feature_salience
from omnispeed.compressors.functional.selection import topk_preserve_order
from omnispeed.core.compressor import Compressor, SiteBinding, allocate_modality_budget
from omnispeed.core.modality import NamedScope, resolve_target_modalities
from omnispeed.core.state import SiteContext
from omnispeed.core.types import (
    ActionEffectSpec, ConfigValidationError, ENC_ATTN_MASS, ENC_ATTN_NODIAG,
    PREFILL_AND_TRAIN, TokenPrune, VIT_ATTN_MASS,
)

__all__ = ["ILLaVAPruner", "FiCoCoVPruner", "FlowCutPruner", "VisionZipPruner",
           "ImageTokenCompressor", "image_action", "visual_scores"]


def expand_image_sites(spec, pattern):
    """Projector prefix wildcards complement ModelSpec's layer-index grammar (excluding audio-only projectors)."""
    if pattern.startswith("projector") and "*" in pattern:
        audio_sites = {s for _, s in resolve_projector_sites(spec, ("audio",), exclude_modalities=("vision", "video"))}
        audio_comps = {spec.sites[s].component for s in audio_sites if s in spec.sites}
        allow_audio = any(pattern.startswith(c) for c in audio_comps)
        sites = tuple(
            s for s in spec.sites
            if fnmatchcase(s, pattern)
            and (allow_audio or (s not in audio_sites and spec.sites[s].component not in audio_comps))
        )
        if not sites:
            raise ConfigValidationError(f"No projector sites match {pattern!r}")
        return sites
    return spec.expand_sites(pattern)


def visual_scores(ctx: SiteContext, mode: str = "l2") -> Tensor:
    """Use an available encoder signal, otherwise a CLS-free feature score."""
    n = ctx.modality_map.num_tokens
    if n == 0:
        return ctx.hidden.new_empty(0, dtype=torch.float32)
    for key in (ENC_ATTN_MASS, ENC_ATTN_NODIAG, VIT_ATTN_MASS):
        if ctx.has_signal(key):
            raw = ctx.get_signal(key)
            if raw.numel() == n:
                return raw.float().reshape(n)
    mmap = ctx.modality_map
    buckets = torch.stack((mmap.sample_id, mmap.media_id, mmap.chunk_id), -1)
    return feature_salience(ctx.hidden.reshape(n, ctx.hidden.shape[-1]), mode=mode,
                            bucket_ids=buckets, valid_mask=mmap.valid_mask)


def _bucket_pick(ctx, picker, x, k, scores, buckets, counts):
    """Use host bucket sizes to reserve quotas even for odd-sized media pools."""
    if not counts or len(counts) == 1 or sum(counts) != x.shape[0]:
        result = picker(x, k, scores, buckets)
        size = result.num_out if isinstance(result, MergePlan) else result.numel()
        return result, ((size,) if counts and len(counts) == 1 and sum(counts) == x.shape[0] else None)
    total = sum(counts)
    floors = [min(c, 1) if k >= sum(c > 0 for c in counts) else 0 for c in counts]
    remaining = k - sum(floors)
    capacity = [c - floor for c, floor in zip(counts, floors)]
    room = sum(capacity)
    exact = [remaining * c / max(1, room) for c in capacity]
    quotas = [floor + int(value) for floor, value in zip(floors, exact)]
    residual = k - sum(quotas)
    for i in sorted(range(len(counts)), key=lambda i: (-(exact[i] - int(exact[i])), i)):
        if residual and quotas[i] < counts[i]:
            quotas[i] += 1
            residual -= 1
    order = torch.arange(total, device=x.device)
    for col in range(buckets.shape[1] - 1, -1, -1):
        order = order[torch.argsort(buckets[order, col], stable=True)]
    all_reps, all_dest, all_weights, out_counts = [], [], [], []
    start, offset, merged = 0, 0, False
    for amount, quota in zip(counts, quotas):
        idx = order[start:start + amount]
        start += amount
        if not amount:
            out_counts.append(0)
            continue
        ctx.defer_check((buckets[idx] == buckets[idx[:1]]).all(), "host bucket counts do not match token bucket boundaries")
        result = picker(x[idx], quota, scores[idx], buckets[idx])
        if isinstance(result, MergePlan):
            reps, dst = idx[result.rep_indices], result.src_to_dst
            weight = torch.ones(amount, device=x.device) if result.weights is None else result.weights
            merged = True
        else:
            reps = idx[result]
            dst = torch.full((amount,), -1, device=x.device, dtype=torch.int64).scatter(
                0, result, torch.arange(result.numel(), device=x.device))
            weight = torch.ones(amount, device=x.device)
        all_reps.append(reps)
        out_counts.append(reps.numel())
        all_dest.append(torch.where(dst >= 0, dst + offset, -1))
        all_weights.append(weight)
        offset += reps.numel()
    reps = torch.cat(all_reps)
    if not merged:
        return reps.sort().values, tuple(out_counts)
    sorted_reps, permutation = reps.sort()
    inverse = torch.empty_like(permutation).scatter(0, permutation, torch.arange(offset, device=x.device))
    dest = torch.cat(all_dest)
    remapped = torch.where(dest >= 0, inverse[dest.clamp_min(0)], -1) if offset else dest
    mapping = torch.full((total,), -1, device=x.device, dtype=torch.int64).scatter(0, order, remapped)
    weights = torch.zeros(total, device=x.device).scatter(0, order, torch.cat(all_weights))
    return MergePlan("merge", total, offset, sorted_reps, src_to_dst=mapping, weights=weights), tuple(out_counts)


def image_action(
    ctx: SiteContext, picker: Callable, *, keep_ratio: float, token_scope: NamedScope,
    min_keep: int = 1, scores: Tensor | None = None,
) -> TokenPrune:
    """Adapt a compact-pool selector/merge plan to physical runtime lineage.

    All Python sizes come from ModalityMap's host metadata. Protected and
    out-of-scope tokens take singleton identity edges. Padded sample quotas
    are apportioned by modality; pure packed image streams additionally
    split by host-known chunk/media boundaries before choosing anchors.
    """
    mmap = ctx.modality_map
    n, dev = mmap.num_tokens, ctx.hidden.device
    if n == 0:
        return None
    x = ctx.hidden.reshape(n, ctx.hidden.shape[-1])
    scores = visual_scores(ctx) if scores is None else scores.reshape(n, -1).squeeze(-1).float()
    mods = resolve_target_modalities(token_scope)
    known_mods = tuple(mmap.host_modality_counts or ())
    if mods is None:
        mods = known_mods
    if not known_mods:
        raise ConfigValidationError("image compression requires host modality counts")
    counts = mmap.host_sample_valid_counts
    if counts is None:
        if mmap.batch_size != 1:
            raise ConfigValidationError("batched image compression requires host sample counts")
        counts = (mmap.host_valid_count,)
    buckets = torch.stack((mmap.sample_id, mmap.media_id, mmap.chunk_id, mmap.modality), -1)
    # Segment descriptors: physical offset/width, valid count, sample, and
    # optional pure-modality protected count. No device-derived loop bounds.
    segments = []
    packed_segments = None
    segment_protected = None
    segment_kind = None
    if mmap.layout == "packed_1d" and len(known_mods) == 1:
        for kind, candidate, protected in (
            ("chunk", mmap.host_chunk_counts, mmap.host_chunk_protected_counts),
            ("media", mmap.host_media_counts, mmap.host_media_protected_counts),
        ):
            if candidate and sum(candidate) == n and (mmap.host_protected_count == 0 or protected is not None):
                # Only split when segment boundaries also partition samples.
                boundaries = set()
                running = 0
                for c in candidate:
                    running += c
                    boundaries.add(running)
                running = 0
                aligned = True
                for c in counts:
                    running += c
                    aligned = aligned and running in boundaries
                if aligned:
                    packed_segments, segment_protected, segment_kind = candidate, protected, kind
                    break
    offset = 0
    if packed_segments is not None:
        sample, sample_end = 0, counts[0]
        for j, size in enumerate(packed_segments):
            while offset >= sample_end and sample + 1 < len(counts):
                sample += 1
                sample_end += counts[sample]
            segments.append((offset, size, size, sample, 0 if segment_protected is None else segment_protected[j]))
            offset += size
    else:
        for sample, valid_count in enumerate(counts):
            width = int(mmap.seq_len) if mmap.layout == "padded_3d" else valid_count
            segments.append((offset, width, valid_count, sample, None))
            offset += width
    representative_parts, destination_parts, source_parts, weight_parts = [], [], [], []
    sample_out = [0] * len(counts)
    sample_mods = [dict(row) for row in mmap.host_sample_modality_counts] if mmap.host_sample_modality_counts else [dict(mmap.host_modality_counts)]
    if mmap.host_sample_modality_counts is None and len(known_mods) == 1:
        sample_mods = [{known_mods[0]: count} for count in counts]
    if len(sample_mods) != len(counts):
        raise ConfigValidationError("batched image compression requires per-sample modality counts")
    segment_out, merged = [], False
    bucket_inputs, bucket_outputs = [], []
    for start, width, valid_count, sample, protected_count in segments:
        sl = slice(start, start + width)
        valid = mmap.valid_mask[sl]
        pool_mask = valid & ~mmap.protected[sl]
        pool = []
        for mod in mods:
            if protected_count is not None:
                amount = valid_count - protected_count if mod == known_mods[0] else 0
            else:
                amount = mmap.count(mod, unprotected=True, sample=sample)
                if amount is None and len(counts) == 1:
                    amount = mmap.count(mod, unprotected=True)
                if amount is None and len(known_mods) == 1:
                    protected_sample = (mmap.host_sample_protected_counts[sample]
                                        if mmap.host_sample_protected_counts is not None else
                                        (0 if mmap.host_protected_count == 0 else None))
                    if protected_sample is not None:
                        amount = valid_count - protected_sample if mod == known_mods[0] else 0
                if amount is None:
                    raise ConfigValidationError("image compression requires host unprotected modality counts")
            if amount:
                pool.append((mod, amount))
        total = sum(c for _, c in pool)
        keep = min(total, max(min_keep, round(total * keep_ratio)))
        quotas = allocate_modality_budget(pool, keep, min_per_modality=min_keep)
        target = torch.zeros(width, dtype=torch.bool, device=dev)
        out_count = valid_count - total
        for mod, amount in pool:
            eligible = pool_mask & (mmap.modality[sl] == int(mod))
            target = target | eligible
            idx = torch.argsort((~eligible).to(torch.uint8), stable=True)[:amount] + start
            k = quotas.get(mod, 0)
            bucket_counts = None
            if protected_count is None and len(pool) == 1:
                if mmap.host_sample_bucket_counts is not None:
                    bucket_counts = mmap.host_sample_bucket_counts[sample]
                elif len(counts) == 1:
                    bucket_counts = mmap.host_bucket_counts
                    if bucket_counts is None and mmap.host_media_counts is not None:
                        protected_media = mmap.host_media_protected_counts or (0,) * len(mmap.host_media_counts)
                        bucket_counts = tuple(c - p for c, p in zip(mmap.host_media_counts, protected_media))
            result, bucket_out = _bucket_pick(ctx, picker, x[idx], k, scores[idx], buckets[idx], bucket_counts)
            if bucket_out is not None:
                bucket_inputs.extend(bucket_counts)
                bucket_outputs.extend(bucket_out)
            if isinstance(result, MergePlan):
                if result.can_merge is not None:
                    ctx.defer_check(result.can_merge.all(), "Image merge budget exceeds intra-bucket matching capacity")
                if result.kind != "merge":
                    raise ConfigValidationError("image pool picker must return merge lineage")
                reps = idx[result.rep_indices]
                mapping = result.src_to_dst
                if result.num_out:
                    dest = reps[mapping.clamp_min(0)]
                    dest = torch.where(mapping >= 0, dest, -1)
                else:
                    dest = torch.full_like(idx, -1)
                weights = mmap.mass[idx].float() * (1.0 if result.weights is None else result.weights)
                merged = True
            else:
                reps = idx[result]
                dest = torch.full_like(idx, -1).scatter(0, result, reps)
                weights = torch.ones(amount, device=dev)
            representative_parts.append(reps)
            source_parts.append(idx)
            destination_parts.append(dest)
            weight_parts.append(weights)
            out_count += reps.numel()
            sample_mods[sample][mod] -= amount - reps.numel()
        forever = valid & ~target
        idx = torch.argsort((~forever).to(torch.uint8), stable=True)[:valid_count - total] + start
        representative_parts.append(idx)
        source_parts.append(idx)
        destination_parts.append(idx)
        weight_parts.append(mmap.mass[idx].float())
        sample_out[sample] += out_count
        segment_out.append(out_count)
    reps = torch.cat(representative_parts).sort().values
    mod_counts = {m: sum(row.get(m, 0) for row in sample_mods) for m in known_mods}
    metadata = dict(sample_counts=tuple(sample_out), modality_counts=mod_counts,
                    sample_modality_counts=tuple(sample_mods))
    if mmap.host_media_counts is not None and len(bucket_inputs) == len(mmap.host_media_counts):
        media_protected = mmap.host_media_protected_counts or (0,) * len(bucket_inputs)
        expected = tuple(c - p for c, p in zip(mmap.host_media_counts, media_protected))
        if tuple(bucket_inputs) == expected:
            metadata["media_counts"] = tuple(c + p for c, p in zip(bucket_outputs, media_protected))
    if segment_kind == "media":
        metadata["media_counts"] = tuple(segment_out)
    if segment_kind == "chunk":
        metadata["chunk_counts"] = tuple(segment_out)
        if mmap.host_chunk_media_ids is not None and mmap.host_media_counts is not None:
            media_out = [0] * len(mmap.host_media_counts)
            for media, count in zip(mmap.host_chunk_media_ids, segment_out):
                media_out[media] += count
            metadata["media_counts"] = tuple(media_out)
    if not merged:
        return TokenPrune.select(reps, **metadata)
    source, destination = torch.cat(source_parts), torch.cat(destination_parts)
    slots = torch.full((n,), -1, device=dev, dtype=torch.int64).scatter(0, reps, torch.arange(reps.numel(), device=dev))
    mapped = torch.where(destination >= 0, slots[destination.clamp_min(0)], -1)
    mapping = torch.full_like(slots, -1).scatter(0, source, mapped)
    weights = torch.zeros(n, device=dev).scatter(0, source, torch.cat(weight_parts))
    return TokenPrune.merge(mapping, weights, num_out=reps.numel(), rep_indices=reps,
                            position_policy="anchor", **metadata)


@dataclass
class ImageTokenCompressor(Compressor):
    """Shared configuration and dispatch; subclasses supply compact-pool math."""

    site: str = "projector*"
    keep_ratio: float = 0.5
    token_scope: NamedScope = "vision"
    min_keep: int = 1
    timing: str = "post"
    phases: tuple[str, ...] = PREFILL_AND_TRAIN
    restore_site: str | None = None
    _restore_pairs: dict = field(default_factory=dict, init=False, repr=False, compare=False)
    _active_sites: tuple[str, ...] = field(default=(), init=False, repr=False, compare=False)

    def __post_init__(self):
        if not 0 <= self.keep_ratio <= 1 or self.min_keep < 0:
            raise ConfigValidationError("keep_ratio must be in [0,1] and min_keep nonnegative")
        if self.timing not in ("pre", "post"):
            raise ConfigValidationError("timing must be pre or post")
        resolve_target_modalities(self.token_scope)
        self.phases = (self.phases,) if isinstance(self.phases, str) else tuple(self.phases)

    def bindings(self, spec):
        sites = expand_image_sites(spec, self.site)
        restore_pairs = {}
        out = []
        for site in sites:
            restore = self.restore_site if site.startswith("vision.") else None
            component = spec.components[spec.sites[site].component]
            grid_locked = spec.sites[site].grid_locked or component.grid_locked
            if grid_locked and restore == "projector":
                # Grid-locked towers must restore before their selected output
                # leaves the tower; the final active block is that boundary.
                restore = "vision.layer[-1].block"
            if spec.sites[site].merge_unit > 1 or grid_locked:
                if restore is None:
                    raise ConfigValidationError("grid-locked encoder reduction requires restore_site='projector'")
            signals = ()
            if site.startswith("vision."):
                signals = (ENC_ATTN_MASS,)
            out.append(SiteBinding(site, self.phases, timing=self.timing, signals=signals,
                                   declared_effects=(ActionEffectSpec("token_prune", is_temporary_merge=restore is not None),)))
            if restore:
                resolved = spec.expand_sites(restore)
                if len(sites) != 1 or len(resolved) != 1:
                    raise ConfigValidationError("temporary encoder reduction needs one merge and one restore site")
                r_site = resolved[0]
                m_spec, r_spec = spec.sites[site], spec.sites[r_site]
                if (
                    m_spec.component == r_spec.component
                    and m_spec.layer_idx is not None
                    and r_spec.layer_idx is not None
                    and r_spec.layer_idx <= m_spec.layer_idx
                ):
                    raise ConfigValidationError(
                        f"restore_site {r_site!r} (layer {r_spec.layer_idx}) must come strictly after merge site {site!r} (layer {m_spec.layer_idx})"
                    )
                restore_pairs[r_site] = site
                out.append(SiteBinding(r_site, self.phases, timing="pre",
                                       declared_effects=(ActionEffectSpec("token_prune", is_restore=True, restore_from_site=site),)))
        self._active_sites, self._restore_pairs = tuple(sites), restore_pairs
        return tuple(out)

    def pick(self, x, k, scores, buckets):
        return topk_preserve_order(scores, k)

    def score(self, ctx):
        return visual_scores(ctx)

    def compress(self, ctx, *, ratio=None):
        mods = resolve_target_modalities(self.token_scope)
        known = ctx.modality_map.host_modality_counts
        if mods is not None and known is not None and not any(known.get(m, 0) > 0 for m in mods):
            return None
        return image_action(ctx, self.pick, keep_ratio=self.keep_ratio if ratio is None else ratio,
                            token_scope=self.token_scope, min_keep=self.min_keep, scores=self.score(ctx))

    def on_pre_site(self, ctx):
        if ctx.site in self._restore_pairs:
            return TokenPrune.restore(self._restore_pairs[ctx.site])
        if self.timing == "pre" and (not self._active_sites or ctx.site in self._active_sites):
            return self.compress(ctx)
        return None

    def on_post_site(self, ctx):
        if self.timing == "post" and (not self._active_sites or ctx.site in self._active_sites):
            return self.compress(ctx)
        return None


@dataclass
class ILLaVAPruner(ImageTokenCompressor):
    """Layer-local bipartite merging; temporary restoration protects PatchMerger."""

    site: str = "vision.layer[-2].block"
    restore_site: str | None = "projector"
    llm_layer: int | None = None
    llm_keep_ratio: float = 0.5
    _llm_site: str = field(default="", init=False, repr=False)

    def __post_init__(self):
        super().__post_init__()
        if (self.llm_layer is not None and self.llm_layer < 0) or not 0 < self.llm_keep_ratio <= 1:
            raise ConfigValidationError("optional iLLaVA LLM layer/retention is invalid")

    def bindings(self, spec):
        llm_site = spec.expand_sites(f"llm.layer.{self.llm_layer}.block")[0] if self.llm_layer is not None else ""
        out = super().bindings(spec)
        if llm_site:
            out += (SiteBinding(llm_site, self.phases, timing="post",
                                declared_effects=(ActionEffectSpec("token_prune"),)),)
        self._llm_site = llm_site
        return out

    def on_post_site(self, ctx):
        if ctx.site == self._llm_site:
            def select(x, k, scores, buckets):
                return topk_preserve_order(scores, k)
            return image_action(ctx, select, keep_ratio=self.llm_keep_ratio,
                                token_scope=self.token_scope, min_keep=self.min_keep)
        return super().on_post_site(ctx)

    def pick(self, x, k, scores, buckets):
        # Similarity matching preserves the local bipartite constraint, so one
        # invocation removes at most half the pool, as in ToMe/iLLaVA.
        return bipartite_soft_match_merge(x, min(x.shape[0] - k, x.shape[0] // 2),
                                          bucket_ids=buckets, host_valid_count=x.shape[0])


@dataclass
class FiCoCoVPruner(ImageTokenCompressor):
    """Filter by encoder salience, correlate by cosine, compress into anchors."""

    site: str = "vision.layer[-2].block"
    restore_site: str | None = "projector"

    def pick(self, x, k, scores, buckets):
        anchors = topk_preserve_order(scores, k)
        return anchor_recycle_merge(x, anchors, bucket_ids=buckets)


@dataclass
class FlowCutPruner(ImageTokenCompressor):
    """Combine received information flow with deviation from the bucket mean."""

    site: str = "vision.layer[-2].block"
    restore_site: str | None = "projector"
    flow_weight: float = 0.5

    def __post_init__(self):
        super().__post_init__()
        if not 0 <= self.flow_weight <= 1:
            raise ConfigValidationError("flow_weight must be in [0,1]")

    def score(self, ctx):
        mmap = ctx.modality_map
        buckets = torch.stack((mmap.sample_id, mmap.media_id, mmap.chunk_id), -1)
        dev = feature_salience(ctx.hidden.reshape(mmap.num_tokens, -1), mode="mean_dev",
                               bucket_ids=buckets, valid_mask=mmap.valid_mask)
        flow = visual_scores(ctx)
        return self.flow_weight * torch.nan_to_num(flow) + (1 - self.flow_weight) * torch.nan_to_num(dev)

    def pick(self, x, k, scores, buckets):
        return anchor_recycle_merge(x, topk_preserve_order(scores, k), bucket_ids=buckets)


@dataclass
class VisionZipPruner(ImageTokenCompressor):
    """Dominant singleton tokens plus DPC context representatives."""

    dominant_ratio: float = 0.8
    contextual_tokens: int = 8

    def __post_init__(self):
        super().__post_init__()
        if not 0 <= self.dominant_ratio <= 1 or self.contextual_tokens < 0:
            raise ConfigValidationError("dominant_ratio must be in [0,1] and contextual_tokens nonnegative")

    def pick(self, x, k, scores, buckets):
        n = x.shape[0]
        context = min(k, self.contextual_tokens, max(0, k - round(k * self.dominant_ratio)))
        dominant = topk_preserve_order(scores, k - context)
        remaining = torch.ones(n, dtype=torch.bool, device=x.device).scatter(0, dominant, False)
        rest = torch.argsort((~remaining).to(torch.uint8), stable=True)[:n - dominant.numel()]
        plan = cluster_merge(x[rest], context, bucket_ids=buckets[rest])
        reps = torch.cat((dominant, rest[plan.rep_indices])).sort().values
        # Dominant tokens are immutable singleton anchors; context tokens only
        # recycle into the contextual representatives of their own bucket.
        singleton = torch.zeros(n, dtype=torch.int64, device=x.device).scatter(0, dominant, dominant + 1)
        return anchor_recycle_merge(x, reps, bucket_ids=torch.cat((buckets, singleton[:, None]), -1))
