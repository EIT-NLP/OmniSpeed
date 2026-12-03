# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Offline video token compression methods (9 Tier-1 compressors, zero-sync, B>=1).

Layer L3 (`omnispeed.compressors`): depends ONLY on `omnispeed.core`,
`omnispeed.compressors.*`, `torch`, and Python stdlib.
Provenance: Clean-room implementations for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Callable, Literal, Sequence

import torch
from torch import Tensor
from torch.nn import functional as F

from omnispeed.compressors.functional._video_ops import (
    adjacent_similarity_merge,
    dynamic_semantic_chunk,
    temporal_change,
)
from omnispeed.compressors.functional.budget import allocate_segment_budget, resolve_eligible_layers, resolve_projector_sites
from omnispeed.compressors.functional.merging import MergePlan, anchor_recycle_merge
from omnispeed.compressors.functional.scoring import cosine_redundancy, feature_salience
from omnispeed.compressors.functional.selection import segmentwise_select_by_ids, topk_preserve_order
from omnispeed.core.compressor import Compressor, SiteBinding
from omnispeed.core.layout import Modality, ModalityMap
from omnispeed.core.modality import ModalityCode, NamedScope, canonical_target_modality, resolve_target_modalities
from omnispeed.core.state import SiteContext
from omnispeed.core.types import (
    Action, ActionEffectSpec, AttnScoreQuery, ConfigValidationError,
    ModelSpecProtocol, PREFILL_AND_TRAIN, Phase, TokenPrune,
)

QueryMode = Literal["last_token", "last_text_token", "text_only"]
_PRUNE_EFF = (ActionEffectSpec(action_kind="token_prune"),)


def resolve_video_projector_sites(spec: ModelSpecProtocol, site: str = "", *, optional: bool = False) -> tuple[str, ...]:
    """Resolve video/vision projector site(s), strictly excluding audio-only projectors."""
    if site and site.strip():
        return spec.expand_sites(site)
    sites = [s for _, s in resolve_projector_sites(spec, ("video", "vision"), exclude_modalities=("audio",))]
    out = tuple(dict.fromkeys(sites))
    if not out and not optional:
        raise ConfigValidationError(f"No video/vision projector site in ModelSpec({spec.model_type!r}).")
    return out


def resolve_llm_full_attn_layer(spec: ModelSpecProtocol, layer: int, auto_snap: bool, owner: str) -> tuple[str, list[tuple[str, str]]]:
    resolved, raw = resolve_eligible_layers(spec, (int(layer),), require_full_attn=True, auto_snap=auto_snap)
    return f"llm.layer.{resolved[0]}.block", [("auto_snap" if n.startswith("auto_snap") else "auto_filter", f"{owner}: {n}") for n in raw]


def _uniform_frames(length: int, n_frames: int, dev: torch.device) -> Tensor:
    return (torch.arange(length, device=dev) * n_frames // max(1, length)).clamp(0, n_frames - 1)


def derive_frame_ids(ctx: SiteContext, num_frames: int | None = None, *, allow_hint: bool = True) -> Tensor:
    """Derive 1D per-token frame IDs zero-sync from `chunk_id`, `MediaGeometry`, or host hint."""
    mmap = ctx.modality_map
    n, dev = mmap.num_tokens, mmap.device
    if n == 0:
        return torch.empty(0, dtype=torch.int64, device=dev)
    chunk_ids = mmap.chunk_id.to(device=dev, dtype=torch.int64)
    val = mmap.valid_mask.to(device=dev, dtype=torch.bool)
    c_min = torch.where(val, chunk_ids, torch.full_like(chunk_ids, 1_000_000_000)).amin()
    c_max = torch.where(val, chunk_ids, torch.full_like(chunk_ids, -1_000_000_000)).amax()
    chunk_varies = val.any() & (c_max > c_min)
    derived: Tensor | None = None
    geom = ctx.media_geometry
    if geom is not None:
        if geom.video_frame_token_counts and sum(c for v in geom.video_frame_token_counts for c in v) == n:
            derived = torch.cat([torch.full((c,), i, dtype=torch.int64, device=dev) for v in geom.video_frame_token_counts for i, c in enumerate(v)])
        elif geom.frame_token_counts and sum(geom.frame_token_counts) == n:
            derived = torch.cat([torch.full((c,), i, dtype=torch.int64, device=dev) for i, c in enumerate(geom.frame_token_counts)])
        elif geom.video_grid_thw and any(t > 1 for t, _, _ in geom.video_grid_thw):
            mc = mmap.host_media_counts
            if mc is not None and len(mc) == len(geom.video_grid_thw) and sum(mc) == n:
                derived = torch.cat([_uniform_frames(c, max(1, int(t)), dev) for (t, _, _), c in zip(geom.video_grid_thw, mc)])
            else:
                derived = _uniform_frames(n, max(1, sum(max(1, int(t)) for t, _, _ in geom.video_grid_thw)), dev)
    if derived is None and allow_hint and num_frames is not None and num_frames > 1:
        t_eff = int(num_frames)
        if mmap.layout == "padded_3d" and mmap.seq_len:
            derived = _uniform_frames(mmap.seq_len, t_eff, dev).repeat(mmap.batch_size)
        elif mmap.host_sample_valid_counts is not None and sum(mmap.host_sample_valid_counts) == n:
            derived = torch.cat([_uniform_frames(sv, t_eff, dev) for sv in mmap.host_sample_valid_counts])
        else:
            derived = _uniform_frames(n, t_eff, dev)
    return chunk_ids if derived is None else torch.where(chunk_varies, chunk_ids, derived)


def build_target_masks(mmap: ModalityMap, token_scope: NamedScope) -> tuple[Tensor, Tensor, tuple[ModalityCode, ...] | None]:
    tgt_mods = resolve_target_modalities(token_scope)
    dev, n = mmap.device, mmap.num_tokens
    if tgt_mods is None or (mmap.domain == "projector_video" and tgt_mods == (Modality.VIDEO,) and not mmap.any_present((Modality.VIDEO,))):
        is_tgt, tgt_mods = torch.ones(n, dtype=torch.bool, device=dev), None
    else:
        is_tgt = torch.zeros(n, dtype=torch.bool, device=dev)
        for m in tgt_mods:
            is_tgt = is_tgt | (mmap.modality == int(m))
    return is_tgt, mmap.valid_mask & (mmap.protected | (~is_tgt)), tgt_mods


def iter_host_slices(mmap: ModalityMap, tgt_mods: tuple[ModalityCode, ...] | None) -> tuple[list[tuple[int, int, int, int]], bool, bool]:
    n = mmap.num_tokens
    if mmap.layout == "padded_3d":
        assert mmap.seq_len is not None
        seq_l = int(mmap.seq_len)
        if mmap.host_sample_valid_counts is not None:
            svs = mmap.host_sample_valid_counts
        elif mmap.batch_size == 1:
            svs = (mmap.host_valid_count,)
        else:
            svs = (seq_l,) * mmap.batch_size
        if mmap.host_sample_protected_counts is not None:
            prots = mmap.host_sample_protected_counts
        elif mmap.batch_size == 1:
            prots = (mmap.host_protected_count,)
        elif mmap.host_protected_count == 0:
            prots = (0,) * mmap.batch_size
        else:
            raise ConfigValidationError("batched padded_3d video compression requires host_sample_protected_counts")
        out = []
        for b, sv in enumerate(svs):
            if tgt_mods is None:
                pool = max(0, sv - prots[b])
            else:
                cnt = mmap.count(tgt_mods, unprotected=True, sample=b)
                if cnt is None:
                    if mmap.batch_size == 1:
                        cnt = mmap.count(tgt_mods, unprotected=True) or 0
                    else:
                        raise ConfigValidationError("batched video compression requires host_sample_modality_counts")
                pool = cnt
            out.append((b * seq_l, (b + 1) * seq_l, sv, pool))
        return out, True, False
    if mmap.batch_size > 1 and mmap.host_sample_valid_counts is not None and sum(mmap.host_sample_valid_counts) == n:
        if mmap.host_sample_protected_counts is not None:
            prots = mmap.host_sample_protected_counts
        elif mmap.host_protected_count == 0:
            prots = (0,) * mmap.batch_size
        else:
            raise ConfigValidationError("batched packed video compression requires host_sample_protected_counts")
        out, off = [], 0
        for b, sv in enumerate(mmap.host_sample_valid_counts):
            if tgt_mods is None:
                pool = max(0, sv - prots[b])
            else:
                cnt = mmap.count(tgt_mods, unprotected=True, sample=b)
                if cnt is None:
                    raise ConfigValidationError("batched video compression requires host_sample_modality_counts")
                pool = cnt
            out.append((off, off + sv, sv, pool))
            off += sv
        return out, True, False
    all_target = tgt_mods is None or (mmap.count(tgt_mods) == mmap.host_valid_count)
    if (
        mmap.batch_size == 1 and mmap.host_media_counts is not None and len(mmap.host_media_counts) > 1
        and sum(mmap.host_media_counts) == n
        and (mmap.host_protected_count == 0 or mmap.host_media_protected_counts is not None)
        and all_target
    ):
        m_prots = mmap.host_media_protected_counts or ((0,) * len(mmap.host_media_counts))
        out, off = [], 0
        for mc, mp in zip(mmap.host_media_counts, m_prots):
            out.append((off, off + mc, mc, max(0, mc - mp)))
            off += mc
        return out, False, True
    pool = max(0, mmap.host_valid_count - mmap.host_protected_count) if tgt_mods is None else (mmap.count(tgt_mods, unprotected=True) or 0)
    return [(0, n, mmap.host_valid_count, pool)], (mmap.batch_size == 1), False


def compute_keep_target(pool: int, keep_ratio: float, min_keep: int) -> int:
    return 0 if pool <= 0 else min(pool, max(min(pool, int(min_keep)), int(round(pool * float(keep_ratio)))))


def updated_modality_counts_for_drops(
    mmap: ModalityMap, tgt_mods: tuple[ModalityCode, ...] | None, drops: list[int], *, is_sample_sliced: bool
) -> tuple[dict[Any, int] | None, tuple[dict[Any, int], ...] | None]:
    if mmap.host_modality_counts is None:
        return None, None
    all_mods = tuple(mmap.host_modality_counts.keys())
    active = [m for m in (all_mods if tgt_mods is None else tgt_mods) if (mmap.count(m, unprotected=True) or 0) > 0]
    if len(active) != 1:
        return None, None
    m0 = active[0]
    if is_sample_sliced and mmap.host_sample_modality_counts is not None and len(drops) == mmap.batch_size:
        s_out = [{m: (max(0, c - d_b) if m == m0 else c) for m in all_mods if (c := mmap.count(m, sample=b)) is not None} for b, d_b in enumerate(drops)]
        return {m: sum(r[m] for r in s_out if m in r) for m in all_mods}, tuple(s_out)
    tot_drop = sum(drops)
    mod_tot = {m: (max(0, c - tot_drop) if m == m0 else c) for m in all_mods if (c := mmap.count(m)) is not None}
    return mod_tot, ((mod_tot,) if mmap.batch_size == 1 else None)


def segment_mean_scores(values: Tensor, seg_ids: Tensor, num_segments: int, mask: Tensor) -> tuple[Tensor, Tensor]:
    safe_s = seg_ids.clamp(0, max(0, num_segments - 1)).long()
    caps = torch.zeros(num_segments, dtype=torch.int64, device=values.device).scatter_add_(0, safe_s, mask.long())
    sums = torch.zeros(num_segments, dtype=torch.float32, device=values.device).scatter_add_(0, safe_s, torch.where(mask, values.float(), 0.0))
    return sums / caps.float().clamp_min(1.0), caps


def extract_attn_scores(ctx: SiteContext, query: AttnScoreQuery) -> Tensor:
    raw = ctx.get_signal(query).to(dtype=torch.float32)
    mmap = ctx.modality_map
    if raw.ndim == 2 and mmap.layout == "padded_3d" and mmap.seq_len is not None:
        return (raw[:, -int(mmap.seq_len) :] if int(raw.shape[1]) > int(mmap.seq_len) else raw).reshape(-1)
    flat = raw.reshape(-1)
    return flat[-mmap.num_tokens :] if int(flat.shape[0]) > mmap.num_tokens else flat


def norm_01(scores: Tensor, mask: Tensor) -> Tensor:
    s = torch.where(mask, torch.nan_to_num(scores.float(), nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    hi, lo, has = torch.where(mask, s, -torch.inf).amax(), torch.where(mask, s, torch.inf).amin(), mask.any()
    return torch.where(mask, (s - torch.where(has, lo, 0.0)) / torch.where(has, (hi - lo).clamp_min(1e-6), torch.ones_like(hi)), 0.0)


def combine_keep_with_forever(sel_pool: Tensor, keep_forever: Tensor, non_pool: int) -> Tensor:
    if non_pool <= 0:
        return sel_pool.sort().values
    return torch.cat((torch.argsort((~keep_forever).to(torch.uint8), stable=True)[:non_pool], sel_pool), dim=0).sort().values


def apply_batched_select(
    ctx: SiteContext, token_scope: NamedScope, keep_ratio: float, min_keep: int,
    select_fn: Callable[[slice, Tensor, Tensor, Tensor, Tensor, Tensor, int, int, int], Tensor],
    *, frame_ids: Tensor | None = None,
    on_slice_observe: Callable[[int, slice, Tensor, Tensor, Tensor, Tensor], None] | None = None,
) -> Action | None:
    mmap, h = ctx.modality_map, ctx.hidden.reshape(-1, ctx.hidden.shape[-1])
    frames = mmap.chunk_id.to(h.device) if frame_ids is None else frame_ids.to(h.device)
    _, keep_forever, tgt_mods = build_target_masks(mmap, token_scope)
    slices, track_s, track_m = iter_host_slices(mmap, tgt_mods)
    keep_parts, out_cnts, drops, any_dropped = [], [], [], False
    for slice_idx, (start, end, sv, pool) in enumerate(slices):
        kp = compute_keep_target(pool, keep_ratio, min_keep)
        non_pool, kb = max(0, sv - pool), max(0, sv - pool) + kp
        drops.append(max(0, pool - kp))
        out_cnts.append(kb)
        sl = slice(start, end)
        v_b = mmap.valid_mask[sl]
        kf_b = keep_forever[sl]
        if on_slice_observe is not None:
            on_slice_observe(slice_idx, sl, h[sl], frames[sl], v_b, v_b & (~kf_b))
        if kp >= pool:
            loc = torch.argsort((~v_b).to(torch.uint8), stable=True)[:sv].sort().values
        else:
            any_dropped = True
            sel = select_fn(sl, h[sl], frames[sl], v_b, v_b & (~kf_b), kf_b, pool, kp, kb)
            loc = sel.sort().values if sel.numel() == kb else combine_keep_with_forever(sel, kf_b, non_pool)
        keep_parts.append(loc + start)
    if not any_dropped:
        return None
    mod_tot, s_mod = updated_modality_counts_for_drops(mmap, tgt_mods, drops, is_sample_sliced=track_s)
    return TokenPrune.select(
        torch.cat(keep_parts, dim=0) if keep_parts else torch.empty(0, dtype=torch.int64, device=h.device),
        sample_counts=tuple(out_cnts) if track_s else None, media_counts=tuple(out_cnts) if track_m else None,
        modality_counts=mod_tot, sample_modality_counts=s_mod,
    )


def apply_batched_merge(
    ctx: SiteContext, token_scope: NamedScope, keep_ratio: float, min_keep: int,
    merge_fn: Callable[[slice, Tensor, Tensor, Tensor, Tensor, Tensor, Tensor, int, int, int], MergePlan],
    *, frame_ids: Tensor | None = None,
    on_slice_observe: Callable[[int, slice, Tensor, Tensor, Tensor, Tensor], None] | None = None,
) -> Action | None:
    mmap, h = ctx.modality_map, ctx.hidden.reshape(-1, ctx.hidden.shape[-1])
    frames = mmap.chunk_id.to(h.device) if frame_ids is None else frame_ids.to(h.device)
    _, keep_forever, tgt_mods = build_target_masks(mmap, token_scope)
    slices, track_s, track_m = iter_host_slices(mmap, tgt_mods)
    dst_parts, w_parts, rep_parts, out_cnts, drops, out_off, any_merged = [], [], [], [], [], 0, False
    for slice_idx, (start, end, sv, pool) in enumerate(slices):
        kp = compute_keep_target(pool, keep_ratio, min_keep)
        kb = max(0, sv - pool) + kp
        drops.append(max(0, pool - kp))
        out_cnts.append(kb)
        sl = slice(start, end)
        v_b, m_b = mmap.valid_mask[sl], mmap.mass[sl].to(dtype=torch.float32)
        kf_b = keep_forever[sl]
        if on_slice_observe is not None:
            on_slice_observe(slice_idx, sl, h[sl], frames[sl], v_b, v_b & (~kf_b))
        if kp >= pool:
            dst_b = torch.where(v_b, v_b.long().cumsum(0) - 1 + out_off, -1)
            rep_b = torch.argsort((~v_b).to(torch.uint8), stable=True)[:sv].sort().values + start
            w_b = m_b
        else:
            any_merged = True
            plan = merge_fn(sl, h[sl], frames[sl], v_b, v_b & (~kf_b), kf_b, m_b, pool, kp, kb)
            assert plan.src_to_dst is not None
            dst_b = torch.where(plan.src_to_dst >= 0, plan.src_to_dst + out_off, -1)
            rep_b = plan.rep_indices + start
            w_b = m_b if plan.weights is None else plan.weights.to(dtype=torch.float32)
        dst_parts.append(dst_b)
        w_parts.append(w_b)
        rep_parts.append(rep_b)
        out_off += kb
    if not any_merged:
        return None
    mod_tot, s_mod = updated_modality_counts_for_drops(mmap, tgt_mods, drops, is_sample_sliced=track_s)
    return TokenPrune.merge(
        torch.cat(dst_parts, dim=0), torch.cat(w_parts, dim=0), num_out=out_off, position_policy="anchor",
        rep_indices=torch.cat(rep_parts, dim=0), sample_counts=tuple(out_cnts) if track_s else None,
        media_counts=tuple(out_cnts) if track_m else None, modality_counts=mod_tot, sample_modality_counts=s_mod,
    )


def _validate_ratio(name: str, val: float) -> None:
    if isinstance(val, bool) or not math.isfinite(float(val)) or not (0.0 < float(val) <= 1.0):
        raise ConfigValidationError(f"{name} must be finite and in (0, 1], got {val}.")


def _media_buckets(mmap: ModalityMap, sl: slice, *extra: Tensor) -> Tensor:
    cols = [mmap.sample_id[sl].long(), mmap.media_id[sl].long(), *(t.long() for t in extra)]
    return torch.stack(cols, dim=-1)


def _attn_select_llm(ctx: SiteContext, query: AttnScoreQuery, scope: NamedScope, ratio: float, min_keep: int) -> Action | None:
    attn_sc = extract_attn_scores(ctx, query)
    return apply_batched_select(ctx, scope, ratio, min_keep, lambda sl, h, fr, val, cand, kf, pool, kp, kb: topk_preserve_order(attn_sc[sl], kp, valid_mask=cand))


def _is_blocked_projector(ctx: SiteContext) -> bool:
    return ctx.site.startswith("projector") and ctx.modality_map.domain not in ("projector", "projector_video")


@dataclass
class _ProjVideoBase(Compressor):
    keep_ratio: float = 0.5
    token_scope: NamedScope = "video"
    num_frames: int | None = None
    site: str = ""
    min_keep: int = 1
    phases: tuple[Phase, ...] = PREFILL_AND_TRAIN

    def _init_common(self) -> None:
        self.phases = (self.phases,) if isinstance(self.phases, str) else tuple(self.phases)
        _validate_ratio(f"{type(self).__name__} keep_ratio", self.keep_ratio)
        if self.min_keep < 0:
            raise ConfigValidationError(f"{type(self).__name__} min_keep must be >= 0.")
        self.token_scope = canonical_target_modality(self.token_scope)

    def bindings(self, spec: ModelSpecProtocol) -> Sequence[SiteBinding]:
        return tuple(SiteBinding(site=s, timing="post", phases=self.phases, declared_effects=_PRUNE_EFF) for s in resolve_video_projector_sites(spec, self.site))


@dataclass
class _TwoStageVideoBase(Compressor):
    prune_layer: int = 2
    query_mode: QueryMode = "last_text_token"
    auto_snap_full_attn: bool = True
    token_scope: NamedScope = "video"
    num_frames: int | None = None
    projector_site: str = ""
    min_keep: int = 1
    phases: tuple[Phase, ...] = PREFILL_AND_TRAIN
    _query: AttnScoreQuery = field(init=False, repr=False, compare=False)
    _llm_site: str = field(default="", init=False, repr=False, compare=False)
    _binding_notes: list[tuple[str, str]] = field(default_factory=list, init=False, repr=False, compare=False)

    def _init_two_stage(self) -> None:
        self.phases = (self.phases,) if isinstance(self.phases, str) else tuple(self.phases)
        if self.prune_layer < 0 or self.min_keep < 0:
            raise ConfigValidationError(f"{type(self).__name__} prune_layer and min_keep must be >= 0.")
        self.token_scope = canonical_target_modality(self.token_scope)
        self._query = AttnScoreQuery(query_mode=self.query_mode, reduce_heads="mean")

    def _bind_stages(self, spec: ModelSpecProtocol, *, bind_llm: bool) -> Sequence[SiteBinding]:
        self._binding_notes, self._llm_site = [], ""
        out = [SiteBinding(site=s, timing="post", phases=self.phases, declared_effects=_PRUNE_EFF) for s in resolve_video_projector_sites(spec, self.projector_site)]
        if bind_llm:
            self._llm_site, notes = resolve_llm_full_attn_layer(spec, self.prune_layer, self.auto_snap_full_attn, type(self).__name__)
            self._binding_notes.extend(notes)
            out.append(SiteBinding(site=self._llm_site, timing="post", phases=self.phases, signals=(self._query,), declared_effects=_PRUNE_EFF))
        return tuple(out)


@dataclass
class FastVIDPruner(_ProjVideoBase):
    """`FastVID`: dynamic semantic temporal segmentation + density-guided anchor recycling."""
    num_segments: int = 4
    density_weight: float = 0.5
    recycle_mode: Literal["nearest_cosine", "top1_mean"] = "nearest_cosine"
    budget_temperature: float = 1.0

    def __post_init__(self) -> None:
        self._init_common()
        if (
            self.num_segments < 1
            or not math.isfinite(float(self.budget_temperature))
            or self.budget_temperature <= 0
            or not math.isfinite(float(self.density_weight))
            or not (0.0 <= float(self.density_weight) <= 1.0)
        ):
            raise ConfigValidationError("FastVID requires num_segments>=1, finite budget_temperature>0, and density_weight in [0,1].")

    @torch.no_grad()
    def on_post_site(self, ctx: SiteContext) -> Action | None:
        if _is_blocked_projector(ctx):
            return None
        w_d = float(self.density_weight)
        mmap = ctx.modality_map

        def _merge(sl, h, fr, val, cand, kf, mass, pool, kp, kb):
            del pool
            vid_bkt = _media_buckets(mmap, sl)
            segs = dynamic_semantic_chunk(h, fr, self.num_segments, bucket_ids=vid_bkt, valid_mask=cand)
            seg_bkt = _media_buckets(mmap, sl, kf, segs)
            uniq = 0.5 * (1.0 - cosine_redundancy(h, mode="global_mean", bucket_ids=seg_bkt, valid_mask=cand))
            sal = feature_salience(h, mode="mean_dev", bucket_ids=seg_bkt, valid_mask=cand)
            nov = temporal_change(h, fr, bucket_ids=vid_bkt, mode="cosine_diff", valid_mask=cand)
            tok_sc = w_d * norm_01(uniq, cand) + (1.0 - w_d) * norm_01(sal, cand)
            seg_sc, caps = segment_mean_scores(nov + tok_sc, segs, self.num_segments, cand)
            sel = segmentwise_select_by_ids(tok_sc, segs, allocate_segment_budget(kp, seg_sc, seg_capacities=caps, temperature=self.budget_temperature), kp, valid_mask=cand)
            return anchor_recycle_merge(h, combine_keep_with_forever(sel, kf, kb - kp), bucket_ids=seg_bkt, valid_mask=val, mode=self.recycle_mode, mass=mass)

        return apply_batched_merge(ctx, self.token_scope, self.keep_ratio, self.min_keep, _merge, frame_ids=derive_frame_ids(ctx, self.num_frames))


@dataclass
class DyCokePruner(_TwoStageVideoBase):
    """`DyCoke`: pre-LLM spatiotemporal token merging + shallow LLM attention pruning."""
    stage1_keep_ratio: float = 0.5
    stage2_keep_ratio: float = 0.5

    def __post_init__(self) -> None:
        self._init_two_stage()
        _validate_ratio("DyCoke stage1_keep_ratio", self.stage1_keep_ratio)
        _validate_ratio("DyCoke stage2_keep_ratio", self.stage2_keep_ratio)

    def bindings(self, spec: ModelSpecProtocol) -> Sequence[SiteBinding]:
        return self._bind_stages(spec, bind_llm=True)

    @torch.no_grad()
    def on_post_site(self, ctx: SiteContext) -> Action | None:
        if ctx.site == self._llm_site or ctx.modality_map.domain == "llm":
            return _attn_select_llm(ctx, self._query, self.token_scope, self.stage2_keep_ratio, self.min_keep)
        if ctx.modality_map.domain not in ("projector", "projector_video"):
            return None
        mmap = ctx.modality_map
        return apply_batched_merge(
            ctx, self.token_scope, self.stage1_keep_ratio, self.min_keep,
            lambda sl, h, fr, val, cand, kf, mass, pool, kp, kb: adjacent_similarity_merge(
                h, kb, bucket_ids=_media_buckets(mmap, sl, kf), frame_ids=fr, valid_mask=val, protected_mask=kf, mass=mass
            ),
            frame_ids=derive_frame_ids(ctx, self.num_frames),
        )


@dataclass
class PruneVidPruner(_TwoStageVideoBase):
    """`PruneVid`: static/dynamic temporal classification + spatiotemporal merge + optional LLM pruning."""
    keep_ratio: float = 0.5
    llm_keep_ratio: float | None = None
    static_weight: float = 0.3

    def __post_init__(self) -> None:
        self._init_two_stage()
        _validate_ratio("PruneVid keep_ratio", self.keep_ratio)
        if self.llm_keep_ratio is not None:
            _validate_ratio("PruneVid llm_keep_ratio", self.llm_keep_ratio)
        if not math.isfinite(float(self.static_weight)) or not (0.0 <= self.static_weight <= 1.0):
            raise ConfigValidationError("PruneVid static_weight must be finite and in [0, 1].")

    def bindings(self, spec: ModelSpecProtocol) -> Sequence[SiteBinding]:
        return self._bind_stages(spec, bind_llm=self.llm_keep_ratio is not None)

    @torch.no_grad()
    def on_post_site(self, ctx: SiteContext) -> Action | None:
        if self._llm_site and ctx.site == self._llm_site:
            assert self.llm_keep_ratio is not None
            return _attn_select_llm(ctx, self._query, self.token_scope, self.llm_keep_ratio, self.min_keep)
        if _is_blocked_projector(ctx):
            return None
        sw = float(self.static_weight)
        mmap = ctx.modality_map

        def _merge(sl, h, fr, val, cand, kf, mass, pool, kp, kb):
            del pool
            vid_bkt = _media_buckets(mmap, sl)
            sc = (1.0 - sw) * norm_01(temporal_change(h, fr, bucket_ids=vid_bkt, mode="cosine_diff", valid_mask=cand), cand) + sw * norm_01(feature_salience(h, mode="l2", valid_mask=cand), cand)
            return anchor_recycle_merge(
                h, combine_keep_with_forever(topk_preserve_order(sc, kp, valid_mask=cand), kf, kb - kp),
                bucket_ids=_media_buckets(mmap, sl, kf), valid_mask=val, mass=mass,
            )

        return apply_batched_merge(ctx, self.token_scope, self.keep_ratio, self.min_keep, _merge, frame_ids=derive_frame_ids(ctx, self.num_frames))


@dataclass
class LongVUPruner(_TwoStageVideoBase):
    """`LongVU`: inter-frame temporal deduplication + cross-modal query-guided LLM budget reduction."""
    temporal_keep_ratio: float = 0.5
    llm_keep_ratio: float = 0.5
    num_segments: int = 4
    external_feature_key: str = "dinov2_features"

    def __post_init__(self) -> None:
        self._init_two_stage()
        _validate_ratio("LongVU temporal_keep_ratio", self.temporal_keep_ratio)
        _validate_ratio("LongVU llm_keep_ratio", self.llm_keep_ratio)
        if self.num_segments < 1:
            raise ConfigValidationError("LongVU num_segments must be >= 1.")

    def bindings(self, spec: ModelSpecProtocol) -> Sequence[SiteBinding]:
        return self._bind_stages(spec, bind_llm=True)

    @torch.no_grad()
    def on_post_site(self, ctx: SiteContext) -> Action | None:
        frames = derive_frame_ids(ctx, self.num_frames)
        if ctx.site == self._llm_site or ctx.modality_map.domain == "llm":
            attn_sc = extract_attn_scores(ctx, self._query)

            def _sel_llm(sl, h, fr, val, cand, kf, pool, kp, kb):
                del h, val, kf, pool, kb
                segs = (fr % self.num_segments).clamp(0, self.num_segments - 1)
                seg_sc, caps = segment_mean_scores(attn_sc[sl], segs, self.num_segments, cand)
                return segmentwise_select_by_ids(attn_sc[sl], segs, allocate_segment_budget(kp, seg_sc, seg_capacities=caps), kp, valid_mask=cand)

            return apply_batched_select(ctx, self.token_scope, self.llm_keep_ratio, self.min_keep, _sel_llm, frame_ids=frames)
        if ctx.modality_map.domain not in ("projector", "projector_video"):
            return None
        ext = ctx.state.get(self.external_feature_key)
        ext_t = ext if (isinstance(ext, Tensor) and ext.ndim == 2 and ext.shape[0] == ctx.modality_map.num_tokens) else None

        mmap = ctx.modality_map

        def _sel_proj(sl, h, fr, val, cand, kf, pool, kp, kb):
            del val, kf, pool, kb
            feat = ext_t[sl].to(device=h.device) if ext_t is not None else h
            nov = temporal_change(feat, fr, bucket_ids=_media_buckets(mmap, sl), mode="cosine_diff", valid_mask=cand)
            return topk_preserve_order(nov + 1e-3 * norm_01(feature_salience(feat, mode="l2", valid_mask=cand), cand), kp, valid_mask=cand)

        return apply_batched_select(ctx, self.token_scope, self.temporal_keep_ratio, self.min_keep, _sel_proj, frame_ids=frames)


@dataclass
class FrameFusionPruner(_TwoStageVideoBase):
    """`FrameFusion`: early LLM adjacent-frame merging + deeper LLM importance pruning."""
    merge_layers: tuple[int, ...] = (0, 1)
    merge_keep_ratio: float = 0.75
    prune_keep_ratio: float = 0.5
    _merge_sites: tuple[str, ...] = field(default=(), init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self._init_two_stage()
        self.merge_layers = tuple(int(l) for l in self.merge_layers)
        _validate_ratio("FrameFusion merge_keep_ratio", self.merge_keep_ratio)
        _validate_ratio("FrameFusion prune_keep_ratio", self.prune_keep_ratio)
        if any(l < 0 for l in self.merge_layers):
            raise ConfigValidationError("FrameFusion merge_layers must be >= 0.")

    def bindings(self, spec: ModelSpecProtocol) -> Sequence[SiteBinding]:
        self._binding_notes = []
        p_site, notes = resolve_llm_full_attn_layer(spec, self.prune_layer, self.auto_snap_full_attn, "FrameFusionPruner")
        self._llm_site = p_site
        self._binding_notes.extend(notes)
        self._merge_sites = tuple(dict.fromkeys(f"llm.layer.{l}.block" for l in self.merge_layers if f"llm.layer.{l}.block" in spec.sites and f"llm.layer.{l}.block" != p_site))
        return (*[SiteBinding(site=s, timing="post", phases=self.phases, declared_effects=_PRUNE_EFF) for s in self._merge_sites],
                SiteBinding(site=p_site, timing="post", phases=self.phases, signals=(self._query,), declared_effects=_PRUNE_EFF))

    @torch.no_grad()
    def on_post_site(self, ctx: SiteContext) -> Action | None:
        if ctx.site == self._llm_site:
            return _attn_select_llm(ctx, self._query, self.token_scope, self.prune_keep_ratio, self.min_keep)
        if ctx.site in self._merge_sites:
            mmap = ctx.modality_map
            return apply_batched_merge(
                ctx, self.token_scope, self.merge_keep_ratio, self.min_keep,
                lambda sl, h, fr, val, cand, kf, mass, pool, kp, kb: adjacent_similarity_merge(
                    h, kb, bucket_ids=_media_buckets(mmap, sl, kf), frame_ids=fr, valid_mask=val, protected_mask=kf, mass=mass
                ),
                frame_ids=derive_frame_ids(ctx, self.num_frames),
            )
        return None


@dataclass
class SlowFastPruner(_ProjVideoBase):
    """`SlowFast-LLaVA-1.5`: slow keyframes keep high spatial detail, fast frames pool compactly."""
    slow_stride: int = 2
    slow_weight: float = 3.0
    pool_fast: bool = True

    def __post_init__(self) -> None:
        self._init_common()
        if self.slow_stride < 1 or not math.isfinite(float(self.slow_weight)) or self.slow_weight <= 0:
            raise ConfigValidationError("SlowFast requires slow_stride>=1 and finite slow_weight>0.")

    @torch.no_grad()
    def on_post_site(self, ctx: SiteContext) -> Action | None:
        if _is_blocked_projector(ctx):
            return None
        frames, log_sw = derive_frame_ids(ctx, self.num_frames), math.log(float(self.slow_weight))
        mmap = ctx.modality_map

        def _pick(h: Tensor, fr: Tensor, cand: Tensor, kp: int) -> Tensor:
            is_slow = (fr % self.slow_stride == 0).long()
            sal = feature_salience(h, mode="l2", valid_mask=cand)
            _, caps = segment_mean_scores(sal, is_slow, 2, cand)
            return segmentwise_select_by_ids(sal, is_slow, allocate_segment_budget(kp, torch.cat((sal.new_zeros(1), sal.new_full((1,), log_sw))), seg_capacities=caps), kp, valid_mask=cand)

        if self.pool_fast:
            return apply_batched_merge(
                ctx, self.token_scope, self.keep_ratio, self.min_keep,
                lambda sl, h, fr, val, cand, kf, mass, pool, kp, kb: anchor_recycle_merge(
                    h, combine_keep_with_forever(_pick(h, fr, cand, kp), kf, kb - kp), bucket_ids=_media_buckets(mmap, sl, kf, fr), valid_mask=val, mass=mass
                ),
                frame_ids=frames,
            )
        return apply_batched_select(ctx, self.token_scope, self.keep_ratio, self.min_keep, lambda sl, h, fr, val, cand, kf, pool, kp, kb: _pick(h, fr, cand, kp), frame_ids=frames)


@dataclass
class HoliTomPruner(_TwoStageVideoBase):
    """`HoliTom`: holistic dynamic temporal segmentation + intra-segment anchor merging."""
    keep_ratio: float = 0.5
    num_segments: int = 4
    llm_keep_ratio: float | None = None

    def __post_init__(self) -> None:
        self._init_two_stage()
        _validate_ratio("HoliTom keep_ratio", self.keep_ratio)
        if self.llm_keep_ratio is not None:
            _validate_ratio("HoliTom llm_keep_ratio", self.llm_keep_ratio)
        if self.num_segments < 1:
            raise ConfigValidationError("HoliTom num_segments must be >= 1.")

    def bindings(self, spec: ModelSpecProtocol) -> Sequence[SiteBinding]:
        return self._bind_stages(spec, bind_llm=self.llm_keep_ratio is not None)

    @torch.no_grad()
    def on_post_site(self, ctx: SiteContext) -> Action | None:
        if self._llm_site and ctx.site == self._llm_site:
            assert self.llm_keep_ratio is not None
            return _attn_select_llm(ctx, self._query, self.token_scope, self.llm_keep_ratio, self.min_keep)
        if _is_blocked_projector(ctx):
            return None
        mmap = ctx.modality_map

        def _merge(sl, h, fr, val, cand, kf, mass, pool, kp, kb):
            del pool
            vid_bkt = _media_buckets(mmap, sl)
            segs = dynamic_semantic_chunk(h, fr, self.num_segments, bucket_ids=vid_bkt, valid_mask=cand)
            seg_bkt = _media_buckets(mmap, sl, kf, segs)
            sal = feature_salience(h, mode="mean_dev", bucket_ids=seg_bkt, valid_mask=cand)
            seg_sc, caps = segment_mean_scores(sal, segs, self.num_segments, cand)
            sel = segmentwise_select_by_ids(sal, segs, allocate_segment_budget(kp, seg_sc, seg_capacities=caps), kp, valid_mask=cand)
            return anchor_recycle_merge(h, combine_keep_with_forever(sel, kf, kb - kp), bucket_ids=seg_bkt, valid_mask=val, mass=mass)

        return apply_batched_merge(ctx, self.token_scope, self.keep_ratio, self.min_keep, _merge, frame_ids=derive_frame_ids(ctx, self.num_frames))


@dataclass
class DynVidPruner(_ProjVideoBase):
    """`DynVid`: temporal dynamics complexity estimation + dynamic per-segment token selection."""
    num_segments: int = 4
    temperature: float = 1.0

    def __post_init__(self) -> None:
        self._init_common()
        if self.num_segments < 1 or not math.isfinite(float(self.temperature)) or self.temperature <= 0:
            raise ConfigValidationError("DynVid requires num_segments>=1 and finite temperature>0.")

    @torch.no_grad()
    def on_post_site(self, ctx: SiteContext) -> Action | None:
        if _is_blocked_projector(ctx):
            return None
        mmap = ctx.modality_map

        def _sel(sl, h, fr, val, cand, kf, pool, kp, kb):
            del val, kf, pool, kb
            vid_bkt = _media_buckets(mmap, sl)
            dyn = temporal_change(h, fr, bucket_ids=vid_bkt, mode="cosine_diff", valid_mask=cand)
            segs = dynamic_semantic_chunk(h, fr, self.num_segments, bucket_ids=vid_bkt, valid_mask=cand)
            seg_sc, caps = segment_mean_scores(dyn, segs, self.num_segments, cand)
            return segmentwise_select_by_ids(dyn, segs, allocate_segment_budget(kp, seg_sc, seg_capacities=caps, temperature=self.temperature), kp, valid_mask=cand)

        return apply_batched_select(ctx, self.token_scope, self.keep_ratio, self.min_keep, _sel, frame_ids=derive_frame_ids(ctx, self.num_frames))


@dataclass
class FlashGazePruner(_ProjVideoBase):
    """`FlashGaze`: salience-guided multi-scale 2D spatial coarse-fine merging per video frame."""
    coarse_block: int = 2
    fine_fraction: float = 0.5

    def __post_init__(self) -> None:
        self._init_common()
        if self.coarse_block < 2 or not math.isfinite(float(self.fine_fraction)) or not (0.0 <= self.fine_fraction <= 1.0):
            raise ConfigValidationError("FlashGaze requires coarse_block>=2 and finite fine_fraction in [0,1].")

    @torch.no_grad()
    def on_post_site(self, ctx: SiteContext) -> Action | None:
        if _is_blocked_projector(ctx):
            return None
        blk = int(self.coarse_block)
        mmap = ctx.modality_map

        def _merge(sl, h, fr, val, cand, kf, mass, pool, kp, kb):
            del pool
            n_s, dev = h.shape[0], h.device
            vid_bkt = _media_buckets(mmap, sl)
            f_ord = torch.argsort(fr, stable=True)
            f_start = torch.cat((torch.ones(1, dtype=torch.bool, device=dev), fr[f_ord[1:]] != fr[f_ord[:-1]]))
            pos = torch.arange(n_s, device=dev, dtype=torch.int64)
            loc_pos = torch.zeros(n_s, dtype=torch.int64, device=dev).scatter(0, f_ord, pos - torch.where(f_start, pos, 0).cummax(0).values)
            tok_fgid = torch.zeros(n_s, dtype=torch.int64, device=dev).scatter(0, f_ord, (f_start.long().cumsum(0) - 1).clamp_min(0))
            width = torch.zeros(n_s, dtype=torch.int64, device=dev).scatter_add_(0, tok_fgid, val.long())[tok_fgid].float().sqrt().floor().long().clamp_min(1)
            row_id, col_id = loc_pos // width, loc_pos % width
            quad_id = (row_id // blk) * ((width + blk - 1) // blk) + (col_id // blk)
            sal = norm_01(feature_salience(h, mode="l2", valid_mask=cand), cand) + norm_01(temporal_change(h, fr, bucket_ids=vid_bkt, mode="cosine_diff", valid_mask=cand), cand)
            n_fine = min(kp, int(round(kp * self.fine_fraction)))
            fine_idx = topk_preserve_order(sal, n_fine, valid_mask=cand)
            rem = cand.clone().scatter(0, fine_idx, False) if n_fine > 0 else cand
            if kp - n_fine > 0:
                q_keys = fr * (n_s + 1) + quad_id
                q_ord = torch.argsort(sal.masked_fill(~rem, -torch.inf), descending=True, stable=True)
                q_ord = q_ord[torch.argsort(q_keys[q_ord], stable=True)]
                q_first = torch.cat((torch.ones(1, dtype=torch.bool, device=dev), q_keys[q_ord[1:]] != q_keys[q_ord[:-1]]))
                is_qrep = torch.zeros(n_s, dtype=torch.bool, device=dev).scatter(0, q_ord, q_first & rem[q_ord])
                sel = torch.cat((fine_idx, topk_preserve_order(sal + torch.where(is_qrep, 10.0, 0.0), kp - n_fine, valid_mask=rem)), dim=0)
            else:
                sel = fine_idx
            xy = torch.stack((row_id.float() / width.float(), col_id.float() / width.float()), dim=-1)
            metric = torch.cat((F.normalize(torch.where(val[:, None], h.float(), 0.0), dim=-1), 0.25 * xy), dim=-1)
            return anchor_recycle_merge(
                h, combine_keep_with_forever(sel, kf, kb - kp), metric=metric,
                bucket_ids=_media_buckets(mmap, sl, kf, fr), valid_mask=val, mass=mass,
            )

        return apply_batched_merge(ctx, self.token_scope, self.keep_ratio, self.min_keep, _merge, frame_ids=derive_frame_ids(ctx, self.num_frames))


__all__ = [
    "FastVIDPruner", "DyCokePruner", "PruneVidPruner", "LongVUPruner", "FrameFusionPruner",
    "SlowFastPruner", "HoliTomPruner", "DynVidPruner", "FlashGazePruner",
]
