# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Clean-room speech token compression inside multimodal decoder stacks.

Attention subscribers explicitly resolve full-attention blocks in hybrid
models. Every decision is restricted to unprotected audio pools; text,
image, video and protected speech tokens keep singleton identity lineage.
"""

from dataclasses import dataclass, field, replace
import math

import torch
from torch.nn import functional as F

from omnispeed.compressors.functional._video_ops import adjacent_similarity_merge
from omnispeed.compressors.functional.budget import resolve_eligible_layers
from omnispeed.compressors.functional.merging import anchor_recycle_merge
from omnispeed.compressors.functional.scoring import attn_importance
from omnispeed.compressors.functional.selection import topk_preserve_order
from omnispeed.compressors.prune.audio_encoder import AudioTokenCompressor, _integer_knob, segment_select
from omnispeed.core.compressor import SiteBinding
from omnispeed.core.modality import Modality
from omnispeed.core.types import ActionEffectSpec, AttnScoreQuery, ConfigValidationError

__all__ = ["FastAdaSPPruner", "SpeechPrunePruner", "HeadRouterPruner",
           "AudioTETRISPruner", "AffinityPoolingPruner"]


def _query(heads="mean"):
    return AttnScoreQuery(query_mode="text_only", reduce_heads=heads)


def _current_attention(ctx, heads="mean"):
    """Trim cached-prefix keys without conflating batch and head axes."""
    raw = ctx.get_signal(_query(heads)).float()
    mmap = ctx.modality_map
    width = mmap.seq_len if mmap.layout == "padded_3d" else mmap.num_tokens
    if raw.shape[-1] < width:
        raise ConfigValidationError("attention key width is smaller than current token layout")
    raw = raw[..., -width:]
    if heads == "mean":
        if raw.numel() != mmap.num_tokens:
            raise ConfigValidationError("expected aggregated attention [B,K] or [K]")
        return raw.reshape(-1)
    if raw.ndim == 2:
        raw = raw.unsqueeze(0)
    expected_batch = mmap.batch_size if mmap.layout == "padded_3d" else 1
    if raw.ndim != 3 or raw.shape[0] != expected_batch:
        raise ConfigValidationError("HeadRouter requires per-head attention [B,H,K] or [H,K]")
    return raw


@dataclass
class DecoderAudioCompressor(AudioTokenCompressor):
    """Shared single-layer resolution; attention-free methods allow any block."""

    prune_layer: int = 1
    auto_snap_full_attn: bool = True
    _site: str = field(default="", init=False, repr=False, compare=False)

    def __post_init__(self):
        super().__post_init__()
        _integer_knob("prune_layer", self.prune_layer, minimum=0)

    def signals(self):
        return ()

    def bindings(self, spec):
        signals = self.signals()
        layers, _ = resolve_eligible_layers(spec, (self.prune_layer,),
                    require_full_attn=bool(signals), auto_snap=self.auto_snap_full_attn)
        self._site = f"llm.layer.{layers[0]}.block"
        spec.expand_sites(self._site)
        return (SiteBinding(self._site, self.phases, timing="post", signals=signals,
                            declared_effects=(ActionEffectSpec("token_prune"),)),)

    def on_post_site(self, ctx):
        if ctx.modality_map.domain == "llm" and ctx.site == self._site:
            return self.compress(ctx)
        return None


@dataclass
class FastAdaSPPruner(DecoderAudioCompressor):
    """Adjacent acoustic novelty anchors with within-clip cosine recycling.

    Adjacent novelty is computed on the current decoder representation;
    each discarded speech frame is absorbed by a retained speech anchor.
    Sample counts and untouched text tokens are supplied by the adapter.
    """

    def pick(self, x, k, scores, buckets):
        return adjacent_similarity_merge(x, k, bucket_ids=buckets)


@dataclass
class SpeechPrunePruner(DecoderAudioCompressor):
    """Text-query attention plus acoustic context similarity, with quotas.

    The text-only attention subscription provides query-aware relevance.
    A compact-pool cosine-to-context proxy smooths sparse attention within
    each clip before allocating fixed per-segment budgets on the device.
    """

    segment_len: int = 8
    seg_floor: int = 1
    cosine_weight: float = 0.25

    def __post_init__(self):
        super().__post_init__()
        _integer_knob("segment_len", self.segment_len)
        _integer_knob("seg_floor", self.seg_floor, minimum=0)
        if not math.isfinite(self.cosine_weight) or self.cosine_weight < 0:
            raise ConfigValidationError("cosine_weight must be finite and nonnegative")

    def signals(self):
        return (_query(),)

    def score(self, ctx):
        return _current_attention(ctx)

    def pick(self, x, k, scores, buckets):
        if x.shape[0] == 0 or k <= 0:
            return torch.arange(x.shape[0], device=x.device)[:0]
        weights = scores.float().clamp_min(0)
        context = (x.float() * weights[:, None]).sum(0) / weights.sum().clamp_min(1e-12)
        proxy = F.cosine_similarity(x.float(), context[None, :], dim=-1)
        relevance = weights / weights.amax().clamp_min(1e-12) + self.cosine_weight * proxy
        return segment_select(x, k, relevance, segment_len=self.segment_len, floor=self.seg_floor)


@dataclass
class HeadRouterPruner(DecoderAudioCompressor):
    """Route per-head importance by audio focus and conditional entropy.

    A head receives weight proportional to its audio attention fraction and
    inverse perplexity over audio keys. All reductions use FP32. Uniform
    or empty audio focus is well-defined and never requires a host read.
    Raw [B,H,K] is expanded to [B,H,1,K] for attn_importance, whose three
    dimensional input otherwise denotes [B,Q,K].
    """

    entropy_weight: float = 1.0

    def __post_init__(self):
        super().__post_init__()
        if not math.isfinite(self.entropy_weight) or self.entropy_weight < 0:
            raise ConfigValidationError("entropy_weight must be finite and nonnegative")

    def signals(self):
        return (_query("none"),)

    def score(self, ctx):
        raw = _current_attention(ctx, "none").clamp_min(0)
        mmap = ctx.modality_map
        if mmap.layout == "packed_1d" and mmap.batch_size > 1:
            r = raw[0]  # [H, N]
            valid = mmap.valid_mask.to(device=r.device)
            audio = (mmap.modality.to(device=r.device) == int(Modality.AUDIO)) & valid
            r = torch.where(valid[None, :], r, 0.0)
            acoustic = torch.where(audio[None, :], r, 0.0)
            sample = mmap.sample_id.to(device=r.device, dtype=torch.int64).clamp_min(0)
            bsz, heads = int(mmap.batch_size), int(r.shape[0])
            idx = sample[None, :].expand(heads, -1)
            tot_s = r.new_zeros((heads, bsz)).scatter_add(1, idx, r)
            aud_s = r.new_zeros((heads, bsz)).scatter_add(1, idx, acoustic)
            focus = aud_s / tot_s.clamp_min(1e-12)
            prob = acoustic / aud_s.gather(1, idx).clamp_min(1e-12)
            ent_tok = -(prob * prob.clamp_min(1e-12).log())
            entropy = r.new_zeros((heads, bsz)).scatter_add(1, idx, ent_tok)
            route = focus * (-self.entropy_weight * entropy).exp()
            route = torch.where(route.sum(0, keepdim=True) > 0, route, torch.ones_like(route))
            route = route / route.sum(0, keepdim=True).clamp_min(1e-12)
            return (r * route.gather(1, idx)).sum(0)
        valid = mmap.valid_mask.to(device=raw.device).reshape(raw.shape[0], raw.shape[-1])
        audio = ((mmap.modality.to(device=raw.device) == int(Modality.AUDIO)) & mmap.valid_mask.to(device=raw.device)).reshape_as(valid)
        raw = torch.where(valid[:, None, :], raw, 0.0)
        acoustic = torch.where(audio[:, None, :], raw, 0.0)
        focus = acoustic.sum(-1) / raw.sum(-1).clamp_min(1e-12)
        probability = acoustic / acoustic.sum(-1, keepdim=True).clamp_min(1e-12)
        entropy = -(probability * probability.clamp_min(1e-12).log()).sum(-1)
        route = focus * (-self.entropy_weight * entropy).exp()
        route = torch.where(route.sum(-1, keepdim=True) > 0, route, torch.ones_like(route))
        return attn_importance(raw.unsqueeze(2), head_weights=route, reduce="mean").reshape(-1)

    def pick(self, x, k, scores, buckets):
        return topk_preserve_order(scores, k)


@dataclass
class AudioTETRISPruner(DecoderAudioCompressor):
    """Fuse raw-tower acoustic flux with text-to-audio decoder attention.

    Flux and its originating layout version live only in request state.
    LayoutGraph composition accounts for pooling, packing and prior token
    edits; multiple source frames are mean-reduced at their destination.
    If no tower observation exists, current hidden norms provide a proxy.
    A recorded observation with missing lineage is an error, not an excuse
    to silently use scores from an unrelated clip or layout version.
    """

    flux_weight: float = 0.5

    def __post_init__(self):
        super().__post_init__()
        if not 0 <= self.flux_weight <= 1:
            raise ConfigValidationError("flux_weight must lie in [0,1]")

    def signals(self):
        return (_query(),)

    def bindings(self, spec):
        decoder = super().bindings(spec)
        # TinyLLM and text-only execution use the documented norm fallback.
        if "audio.layer.0.block" not in spec.sites:
            return decoder
        capture = SiteBinding("audio.layer.0.block", self.phases, timing="pre", mode="read_only")
        return (capture, *decoder)

    def on_pre_site(self, ctx):
        if ctx.site != "audio.layer.0.block" or ctx.modality_map.domain != "audio":
            return None
        mmap = ctx.modality_map
        x = ctx.hidden.reshape(mmap.num_tokens, ctx.hidden.shape[-1]).float()
        x = torch.where(mmap.valid_mask[:, None], x, 0.0)
        buckets = torch.stack((mmap.sample_id, mmap.media_id, mmap.chunk_id), -1)
        same = (buckets[1:] == buckets[:-1]).all(-1) & mmap.valid_mask[1:] & mmap.valid_mask[:-1]
        flux = torch.cat((x.new_zeros(min(1, x.shape[0])),
                          torch.where(same, (x[1:] - x[:-1]).norm(dim=-1), 0.0)))
        ctx.state["acoustic_flux"] = (flux.detach(), mmap.version)
        return None

    def projected_flux(self, ctx):
        record = ctx.state.get("acoustic_flux")
        if record is None:
            return super().score(ctx)
        flux, aud_ver = record
        mmap = ctx.modality_map
        delta = ctx.compose_path("audio", aud_ver, "llm", mmap.version)
        if delta.num_in != flux.numel() or delta.num_out != mmap.num_tokens:
            raise ConfigValidationError("acoustic flux lineage does not match current layouts")
        flux = flux.to(device=mmap.device, dtype=torch.float32)
        dst = delta.old_to_new.to(device=mmap.device, dtype=torch.int64)
        valid = (dst >= 0) & (dst < delta.num_out)
        safe = torch.where(valid, dst, delta.num_out)
        sums = flux.new_zeros(delta.num_out + 1).scatter_add(0, safe, torch.where(valid, flux, 0.0))
        counts = flux.new_zeros(delta.num_out + 1).scatter_add(0, safe, valid.float())
        return sums[:-1] / counts[:-1].clamp_min(1)

    def score(self, ctx):
        flux = self.projected_flux(ctx)
        attention = _current_attention(ctx)
        # Normalize independently per sample, never letting a loud clip in
        # one batch item suppress the acoustic term in another item.
        mmap = ctx.modality_map
        mask = mmap.valid_mask & (mmap.modality == int(Modality.AUDIO))
        sample = mmap.sample_id.clamp_min(0).long()
        def normalize(values):
            values = torch.where(mask, values.float().clamp_min(0), 0.0)
            scale = values.new_zeros(mmap.batch_size).scatter_reduce(0, sample, values, reduce="amax")
            return values / scale[sample].clamp_min(1e-12)
        return self.flux_weight * normalize(flux) + (1 - self.flux_weight) * normalize(attention)

    def pick(self, x, k, scores, buckets):
        return topk_preserve_order(scores, k)


@dataclass
class AffinityPoolingPruner(AudioTokenCompressor):
    """Local affinity pooling, optionally repeated at one decoder layer.

    K contiguous temporal cells each retain one salience anchor. Recycling
    is restricted to that cell and weighted by positive cosine affinity.
    This supplies bounded local pooling without crossing media boundaries.
    """

    llm_layer: int | None = None
    llm_keep_ratio: float = 0.5
    _llm_site: str = field(default="", init=False, repr=False, compare=False)

    def __post_init__(self):
        super().__post_init__()
        if self.llm_layer is not None:
            _integer_knob("llm_layer", self.llm_layer, minimum=0)
        if not 0 < self.llm_keep_ratio <= 1:
            raise ConfigValidationError("llm_keep_ratio must lie in (0,1]")

    def bindings(self, spec):
        out = super().bindings(spec)
        self._llm_site = ""
        if self.llm_layer is not None:
            self._llm_site = f"llm.layer.{self.llm_layer}.block"
            spec.expand_sites(self._llm_site)
            out += (SiteBinding(self._llm_site, self.phases, timing="post",
                                declared_effects=(ActionEffectSpec("token_prune"),)),)
        return out

    def pick(self, x, k, scores, buckets):
        n = x.shape[0]
        if not k:
            return anchor_recycle_merge(x, torch.arange(n, device=x.device)[:0], bucket_ids=buckets)
        cells = torch.arange(n, device=x.device) * k // n
        # One anchor per cell means every discarded frame has a local target.
        anchors = segment_select(x, k, scores, num_segments=k)
        local = torch.cat((buckets, cells[:, None]), -1)
        plan = anchor_recycle_merge(x, anchors, bucket_ids=local)
        affinity = F.cosine_similarity(x.float(), x[plan.rep_indices[plan.src_to_dst]].float(), dim=-1)
        return replace(plan, weights=(0.5 * (affinity + 1)).clamp_min(1e-6))

    def on_post_site(self, ctx):
        if ctx.modality_map.domain == "llm" and self._llm_site and ctx.site == self._llm_site:
            return self.compress(ctx, ratio=self.llm_keep_ratio)
        if not self._proj_site or ctx.modality_map.domain != self._proj_site:
            return None
        return super().on_post_site(ctx)
