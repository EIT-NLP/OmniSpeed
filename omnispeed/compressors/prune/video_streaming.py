# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Dual-mode streaming video token compression methods (5 Tier-1 compressors, zero-sync, B>=1).

Every compressor supports both:
1. Offline single-forward causal mode along `ModalityMap.chunk_id` (strictly causal:
   frame `t` compares only against `<= t-1` and per-frame selection prevents future leakage).
2. Online cross-chunk `streaming_session` mode (persisting `.detach()`-ed, fixed-cap
   history in `ctx.state` across chunks).

Layer L3 (`omnispeed.compressors`): depends ONLY on `omnispeed.core`,
`omnispeed.compressors.*`, `torch`, and Python stdlib.
Provenance: Clean-room implementations + original `ViCoStream` by the OmniSpeed authors (Apache-2.0).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import math
from typing import Any, Literal, Sequence

import torch
from torch import Tensor
from torch.nn import functional as F

from omnispeed.compressors.functional._video_ops import temporal_change
from omnispeed.compressors.functional.budget import resolve_eligible_layers
from omnispeed.compressors.functional.merging import anchor_recycle_merge
from omnispeed.compressors.functional.scoring import feature_salience
from omnispeed.compressors.functional.selection import topk_preserve_order
from omnispeed.compressors.prune.video_offline import (
    apply_batched_merge,
    apply_batched_select,
    build_target_masks,
    combine_keep_with_forever,
    derive_frame_ids,
    iter_host_slices,
    resolve_video_projector_sites,
    updated_modality_counts_for_drops,
)
from omnispeed.core.compressor import Compressor, SiteBinding
from omnispeed.core.modality import NamedScope, canonical_target_modality
from omnispeed.core.regions import CoordMode, parse_window_pattern
from omnispeed.core.state import SiteContext
from omnispeed.core.types import (
    ALL_ACTIVE,
    Action,
    ActionEffectSpec,
    ConfigValidationError,
    ModelSpecProtocol,
    PREFILL_AND_TRAIN,
    Phase,
    Region,
    Replace,
    TokenPrune,
)

_PRUNE_EFF = (ActionEffectSpec(action_kind="token_prune"),)


def _is_blocked_projector(ctx: SiteContext) -> bool:
    return ctx.site.startswith("projector") and ctx.modality_map.domain not in ("projector", "projector_video")


def _cap_history_tensor(t: Tensor, max_tokens: int) -> Tensor:
    """Return a strictly detached, bounded-row `[<= max_tokens, D]` history tensor."""
    cap = max(1, int(max_tokens))
    out = t.detach()
    if out.shape[0] > cap:
        out = out[-cap:].contiguous()
    return out


def _update_ring_buffer(prev: Tensor | None, cur: Tensor, max_tokens: int) -> Tensor:
    cap = max(1, int(max_tokens))
    cur_d = cur.detach().to(dtype=torch.float32)
    if cur_d.shape[0] == 0:
        return prev.detach() if prev is not None else cur_d
    if prev is None or prev.shape[-1] != cur_d.shape[-1]:
        return _cap_history_tensor(cur_d, cap)
    merged = torch.cat((prev.detach().to(device=cur_d.device, dtype=torch.float32), cur_d), dim=0)
    return _cap_history_tensor(merged, cap)


def _extract_last_frame_feats(h: Tensor, fr: Tensor, cand: Tensor, max_tokens: int) -> Tensor:
    """Extract bounded `.detach()` features strictly from the latest valid frame in ascending order."""
    n = h.shape[0]
    if n == 0:
        return h.new_empty((0, h.shape[-1]), dtype=torch.float32).detach()
    cap = min(n, max(1, int(max_tokens)))
    max_fr = torch.where(cand, fr, torch.full_like(fr, -1_000_000_000)).amax()
    is_last = cand & (fr == max_fr)
    # Place latest-frame tokens at the tail in ascending source order so ring-buffer `[-cap:]` keeps newest tokens.
    order = torch.argsort(is_last.to(torch.uint8), stable=True)[-cap:]
    sel_h = h.index_select(0, order).detach().to(dtype=torch.float32)
    sel_ok = is_last.index_select(0, order)
    return torch.where(sel_ok[:, None], sel_h, 0.0).detach()


def _cross_chunk_novelty(h: Tensor, cand: Tensor, ref_bank: Tensor | None, *, aligned: bool = False) -> Tensor:
    """Compare slice tokens against a prior-chunk reference bank `[M, D]` (1.0 when bank absent)."""
    n = h.shape[0]
    if ref_bank is None or ref_bank.numel() == 0 or ref_bank.shape[-1] != h.shape[-1]:
        return torch.where(cand, torch.ones(n, dtype=torch.float32, device=h.device), 0.0)
    fn = F.normalize(torch.where(cand[:, None], h.float(), 0.0), dim=-1)
    rn = F.normalize(ref_bank.detach().to(device=h.device, dtype=torch.float32), dim=-1)
    ref_nonzero = ref_bank.detach().to(device=h.device, dtype=torch.float32).abs().sum(dim=-1) > 0
    if aligned and rn.shape[0] == n:
        cos = (fn * rn).sum(dim=-1)
        nov = torch.where(ref_nonzero, (0.5 * (1.0 - cos)).clamp(0.0, 1.0), 1.0)
    else:
        sim = (fn @ rn.t()).masked_fill(~ref_nonzero[None, :], -torch.inf)
        has_ref = ref_nonzero.any()
        max_sim = torch.where(has_ref, sim.amax(dim=-1), -torch.ones(n, dtype=torch.float32, device=h.device))
        nov = torch.where(has_ref, (0.5 * (1.0 - max_sim)).clamp(0.0, 1.0), 1.0)
    return torch.where(cand, nov, 0.0)


def _has_local_prev_frame(fr: Tensor, cand: Tensor) -> Tensor:
    """Zero-sync mask indicating whether each token has a valid `frame_id - 1` token in this slice."""
    n = fr.shape[0]
    if n <= 1:
        return torch.zeros(n, dtype=torch.bool, device=fr.device)
    inv = (~cand).long()
    ord_f = torch.argsort(fr, stable=True)
    ord_f = ord_f[torch.argsort(inv[ord_f], stable=True)]
    f_s, c_s = fr[ord_f], cand[ord_f]
    starts = torch.cat((torch.ones(1, dtype=torch.bool, device=fr.device), (f_s[1:] != f_s[:-1]) | (c_s[1:] != c_s[:-1])))
    g_ids = (starts.long().cumsum(0) - 1).clamp_min(0)
    tok_g = torch.zeros(n, dtype=torch.int64, device=fr.device).scatter(0, ord_f, g_ids)
    g_frame = torch.zeros(n, dtype=torch.int64, device=fr.device).index_copy(0, g_ids, f_s)
    g_valid = torch.zeros(n, dtype=torch.bool, device=fr.device).scatter(0, g_ids, c_s)
    g_has_prev = torch.zeros(n, dtype=torch.bool, device=fr.device)
    g_has_prev[1:] = g_valid[1:] & g_valid[:-1] & (g_frame[1:] == g_frame[:-1] + 1)
    return cand & g_has_prev[tok_g]


def _causal_diff_scores(
    h: Tensor, fr: Tensor, cand: Tensor, prev_bank: Tensor | None, *, aligned: bool = True,
    bucket_ids: Tensor | None = None,
) -> Tensor:
    """Strictly causal temporal novelty combining in-slice `t-1` and cross-chunk `prev_bank`."""
    local_nov = temporal_change(h, fr, bucket_ids=bucket_ids, mode="cosine_diff", valid_mask=cand, aligned=aligned)
    if prev_bank is None or prev_bank.numel() == 0:
        return local_nov
    has_prev = _has_local_prev_frame(fr, cand)
    cross_nov = _cross_chunk_novelty(h, cand, prev_bank, aligned=aligned)
    return torch.where(cand, torch.where(has_prev, local_nov, cross_nov), 0.0)


def _causal_ema_history_novelty(h: Tensor, fr: Tensor, cand: Tensor, prev_ema: Tensor | None, decay: float) -> tuple[Tensor, Tensor]:
    """Strictly causal novelty vs. running EMA of frames `< t` + updated `.detach()` EMA vector."""
    n, d = h.shape
    dev = h.device
    if n == 0:
        empty_ema = prev_ema.detach() if prev_ema is not None else torch.zeros((1, d), dtype=torch.float32, device=dev)
        return h.new_empty(0, dtype=torch.float32), empty_ema
    f = torch.where(cand[:, None], h.float(), 0.0)
    fn = F.normalize(f, dim=-1)

    # Group valid tokens by ascending frame_id without sync.
    inv = (~cand).long()
    ord_f = torch.argsort(fr, stable=True)
    ord_f = ord_f[torch.argsort(inv[ord_f], stable=True)]
    f_s, c_s = fr[ord_f], cand[ord_f]
    starts = torch.cat((torch.ones(1, dtype=torch.bool, device=dev), (f_s[1:] != f_s[:-1]) | (c_s[1:] != c_s[:-1])))
    g_ids = (starts.long().cumsum(0) - 1).clamp_min(0)
    tok_g = torch.zeros(n, dtype=torch.int64, device=dev).scatter(0, ord_f, g_ids)
    g_cnt = f.new_zeros(n).scatter_add(0, tok_g, cand.float())
    g_valid = g_cnt > 0
    g_mean = f.new_zeros((n, d)).index_add(0, tok_g, f) / g_cnt.clamp_min(1.0)[:, None]

    # Causal prefix mean over strictly earlier frame groups (0..g-1), seeded by `prev_ema`.
    has_seed = prev_ema is not None and prev_ema.numel() > 0 and prev_ema.shape[-1] == d
    seed_vec = prev_ema.detach().to(device=dev, dtype=torch.float32).mean(dim=0, keepdim=True) if has_seed else f.new_zeros((1, d))
    # Weighted causal prefix over strictly earlier frame groups.
    alpha = max(0.05, min(0.95, float(decay)))
    g_w = torch.where(g_valid, torch.full((n,), 1.0 - alpha, device=dev), 0.0)
    prefix_sum = torch.cat((seed_vec * (alpha if has_seed else 0.0), g_mean * g_w[:, None]), dim=0).cumsum(dim=0)[:-1]
    prefix_w = torch.cat((f.new_full((1,), alpha if has_seed else 0.0), g_w), dim=0).cumsum(dim=0)[:-1]
    has_hist = prefix_w > 0
    hist_mean = F.normalize(prefix_sum / prefix_w.clamp_min(1e-6)[:, None], dim=-1)
    tok_hist = hist_mean[tok_g]
    tok_has_hist = has_hist[tok_g]
    nov = torch.where(tok_has_hist, (0.5 * (1.0 - (fn * tok_hist).sum(dim=-1))).clamp(0.0, 1.0), 1.0)

    # Updated single-row EMA summary across all valid frames in this chunk (strictly bounded `[1, D]`).
    chunk_mean = f.sum(dim=0, keepdim=True) / cand.float().sum().clamp_min(1.0)
    new_ema = (alpha * seed_vec + (1.0 - alpha) * chunk_mean) if has_seed else chunk_mean
    return torch.where(cand, nov, 0.0), new_ema.detach()


def _causal_per_frame_select(scores: Tensor, fr: Tensor, cand: Tensor, kp: int) -> Tensor:
    """Zero-sync strictly causal per-frame selection (`rel_pos = (rank + 0.5) / frame_count`).

    Perturbing any future frame `t' > t` only permutes within-frame ranks of frame `t'`
    and NEVER alters selected indices in frames `<= t`.
    """
    n = scores.shape[0]
    if kp <= 0 or n == 0:
        return torch.empty(0, dtype=torch.int64, device=scores.device)
    dev = scores.device
    eff = torch.where(cand, torch.nan_to_num(scores.float(), nan=-1e9, posinf=1e9, neginf=-1e9), -torch.inf)
    # Sort descending by score within each (invalid, frame_id) group.
    ord_s = torch.argsort(eff, descending=True, stable=True)
    ord_s = ord_s[torch.argsort(fr[ord_s], stable=True)]
    ord_s = ord_s[torch.argsort((~cand[ord_s]).to(torch.uint8), stable=True)]
    f_s, c_s = fr[ord_s], cand[ord_s]
    starts = torch.cat((torch.ones(1, dtype=torch.bool, device=dev), (f_s[1:] != f_s[:-1]) | (c_s[1:] != c_s[:-1])))
    pos = torch.arange(n, device=dev, dtype=torch.int64)
    rank_s = pos - torch.where(starts, pos, 0).cummax(0).values
    g_ids = (starts.long().cumsum(0) - 1).clamp_min(0)
    rank = torch.zeros(n, dtype=torch.int64, device=dev).scatter(0, ord_s, rank_s)
    tok_g = torch.zeros(n, dtype=torch.int64, device=dev).scatter(0, ord_s, g_ids)
    f_cnt = torch.zeros(n, dtype=torch.int64, device=dev).scatter_add_(0, tok_g, cand.long())[tok_g].clamp_min(1)
    rel_pos = (rank.float() + 0.5) / f_cnt.float()
    # Smaller rel_pos (and earlier frame_id on exact ties) has higher priority.
    f_min = torch.where(cand, fr, torch.full_like(fr, 1_000_000_000)).amin()
    f_off = (fr - f_min).clamp_min(0).float()
    priority = -(rel_pos + f_off * 1e-6)
    return topk_preserve_order(priority, kp, valid_mask=cand, descending=True)


def _intra_frame_norm01(scores: Tensor, fr: Tensor, cand: Tensor) -> Tensor:
    """Strictly intra-frame [0, 1] normalization so future frames never leak into earlier scales."""
    n, dev = scores.shape[0], scores.device
    if n == 0:
        return scores.clone()
    s = torch.where(cand, torch.nan_to_num(scores.float(), nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    ord_f = torch.argsort(fr, stable=True)
    ord_f = ord_f[torch.argsort((~cand[ord_f]).to(torch.uint8), stable=True)]
    f_s, c_s = fr[ord_f], cand[ord_f]
    starts = torch.cat((torch.ones(1, dtype=torch.bool, device=dev), (f_s[1:] != f_s[:-1]) | (c_s[1:] != c_s[:-1])))
    g_ids = (starts.long().cumsum(0) - 1).clamp_min(0)
    tok_g = torch.zeros(n, dtype=torch.int64, device=dev).scatter(0, ord_f, g_ids)
    hi_buf = torch.full((n,), -torch.inf, dtype=torch.float32, device=dev)
    lo_buf = torch.full((n,), torch.inf, dtype=torch.float32, device=dev)
    hi_buf.scatter_reduce_(0, tok_g, torch.where(cand, s, -torch.inf), reduce="amax", include_self=True)
    lo_buf.scatter_reduce_(0, tok_g, torch.where(cand, s, torch.inf), reduce="amin", include_self=True)
    hi, lo = hi_buf[tok_g], lo_buf[tok_g]
    span = (hi - lo).clamp_min(1e-6)
    return torch.where(cand & torch.isfinite(lo), (s - lo) / span, 0.0)


@dataclass
class _StreamingVideoBase(Compressor):
    keep_ratio: float = 0.5
    max_history_tokens: int = 64
    token_scope: NamedScope = "video"
    num_frames: int | None = None
    site: str = ""
    min_keep: int = 1
    phases: tuple[Phase, ...] = PREFILL_AND_TRAIN

    def _init_stream(self) -> None:
        self.phases = (self.phases,) if isinstance(self.phases, str) else tuple(self.phases)
        if not (0.0 < float(self.keep_ratio) <= 1.0):
            raise ConfigValidationError(f"{type(self).__name__} keep_ratio must be in (0, 1], got {self.keep_ratio}.")
        if self.max_history_tokens < 1 or self.min_keep < 0:
            raise ConfigValidationError(f"{type(self).__name__} requires max_history_tokens>=1 and min_keep>=0.")
        self.token_scope = canonical_target_modality(self.token_scope)

    def bindings(self, spec: ModelSpecProtocol) -> Sequence[SiteBinding]:
        return tuple(
            SiteBinding(site=s, timing="post", phases=self.phases, declared_effects=_PRUNE_EFF)
            for s in resolve_video_projector_sites(spec, self.site)
        )


@dataclass
class StreamingTOMPruner(_StreamingVideoBase):
    """`StreamingTOM`: causal temporal redundancy + intra-frame salience with bounded ring buffer."""

    salience_weight: float = 0.3
    merge_dropped: bool = False

    def __post_init__(self) -> None:
        self._init_stream()
        if not (0.0 <= self.salience_weight <= 1.0):
            raise ConfigValidationError("StreamingTOM salience_weight must be in [0, 1].")

    @torch.no_grad()
    def on_post_site(self, ctx: SiteContext) -> Action | None:
        if _is_blocked_projector(ctx):
            return None
        mmap = ctx.modality_map
        frames = derive_frame_ids(ctx, self.num_frames, allow_hint=(ctx.stream_chunk_idx == 0))
        ring_by_slice: dict[int, Tensor] = ctx.state.setdefault("ring_by_slice", {})
        sw = float(self.salience_weight)
        scores_by_sl: dict[tuple[int, int], Tensor] = {}

        def _observe(slice_idx: int, sl: slice, h: Tensor, fr: Tensor, val: Tensor, cand: Tensor) -> None:
            del val
            prev = ring_by_slice.get(slice_idx)
            vid_bkt = torch.stack((mmap.sample_id[sl].long(), mmap.media_id[sl].long()), dim=-1)
            nov = _causal_diff_scores(h, fr, cand, prev, aligned=False, bucket_ids=vid_bkt)
            sal = _intra_frame_norm01(feature_salience(h, mode="mean_dev", bucket_ids=torch.cat((vid_bkt, fr.unsqueeze(-1)), dim=-1), valid_mask=cand), fr, cand)
            last_f = _extract_last_frame_feats(h, fr, cand, self.max_history_tokens)
            ring_by_slice[slice_idx] = _update_ring_buffer(prev, last_f, self.max_history_tokens)
            scores_by_sl[(sl.start, sl.stop)] = (1.0 - sw) * nov + sw * sal

        ctx.state["chunks_seen"] = int(ctx.state.get("chunks_seen", 0)) + 1
        if self.merge_dropped:
            return apply_batched_merge(
                ctx, self.token_scope, self.keep_ratio, self.min_keep,
                lambda sl, h, fr, val, cand, kf, mass, pool, kp, kb: anchor_recycle_merge(
                    h, combine_keep_with_forever(_causal_per_frame_select(scores_by_sl[(sl.start, sl.stop)], fr, cand, kp), kf, kb - kp),
                    bucket_ids=torch.stack((mmap.sample_id[sl].long(), mmap.media_id[sl].long(), kf.long(), fr), dim=-1), valid_mask=val, mass=mass,
                ),
                frame_ids=frames, on_slice_observe=_observe,
            )
        return apply_batched_select(
            ctx, self.token_scope, self.keep_ratio, self.min_keep,
            lambda sl, h, fr, val, cand, kf, pool, kp, kb: _causal_per_frame_select(scores_by_sl[(sl.start, sl.stop)], fr, cand, kp),
            frame_ids=frames, on_slice_observe=_observe,
        )


@dataclass
class TimeChatDTDPruner(_StreamingVideoBase):
    """`TimeChat-Online` DTD: causal position-wise adjacent-frame Differential Token Drop."""

    diff_threshold: float = 0.15
    allow_sync: bool = False

    def __post_init__(self) -> None:
        self._init_stream()
        if not (0.0 <= self.diff_threshold <= 1.0):
            raise ConfigValidationError("TimeChatDTD diff_threshold must be in [0, 1].")

    @torch.no_grad()
    def on_post_site(self, ctx: SiteContext) -> Action | None:
        if _is_blocked_projector(ctx):
            return None
        frames = derive_frame_ids(ctx, self.num_frames, allow_hint=(ctx.stream_chunk_idx == 0))
        prev_by_slice: dict[int, Tensor] = ctx.state.setdefault("prev_frame_by_slice", {})
        ctx.state["chunks_seen"] = int(ctx.state.get("chunks_seen", 0)) + 1

        if self.allow_sync:
            # Explicit cold-sync threshold mode: keeps tokens above diff_threshold (plus min_keep per slice).
            mmap = ctx.modality_map
            h_all = ctx.hidden.reshape(-1, ctx.hidden.shape[-1])
            _, keep_forever, tgt_mods = build_target_masks(mmap, self.token_scope)
            slices, track_s, track_m = iter_host_slices(mmap, tgt_mods)
            keep_parts, out_cnts, drops, any_dropped = [], [], [], False
            for idx, (start, end, sv, pool) in enumerate(slices):
                sl = slice(start, end)
                h_b, fr_b, v_b, kf_b = h_all[sl], frames[sl], mmap.valid_mask[sl], keep_forever[sl]
                cand_b = v_b & (~kf_b)
                diff = _causal_diff_scores(h_b, fr_b, cand_b, prev_by_slice.get(idx), aligned=True)
                prev_by_slice[idx] = _extract_last_frame_feats(h_b, fr_b, cand_b, self.max_history_tokens)
                keep_m = kf_b | (cand_b & (diff >= self.diff_threshold))
                kept_b = int(keep_m.long().sum().item())  # check_public: allow-cold-sync
                min_tot = max(0, sv - pool) + min(pool, self.min_keep)
                if kept_b < min_tot:
                    loc = combine_keep_with_forever(_causal_per_frame_select(diff, fr_b, cand_b, min(pool, self.min_keep)), kf_b, max(0, sv - pool))
                    kept_b = int(loc.numel())
                else:
                    loc = keep_m.nonzero(as_tuple=False).reshape(-1)  # check_public: allow-cold-sync
                if kept_b < sv:
                    any_dropped = True
                drops.append(max(0, sv - kept_b))
                out_cnts.append(kept_b)
                keep_parts.append(loc + start)
            if not any_dropped:
                return None
            mod_tot, s_mod = updated_modality_counts_for_drops(mmap, tgt_mods, drops, is_sample_sliced=track_s)
            return TokenPrune.select(
                torch.cat(keep_parts, dim=0),
                sample_counts=tuple(out_cnts) if track_s else None,
                media_counts=tuple(out_cnts) if track_m else None,
                modality_counts=mod_tot, sample_modality_counts=s_mod,
            )

        mmap = ctx.modality_map
        diff_by_sl: dict[tuple[int, int], Tensor] = {}

        def _observe(slice_idx: int, sl: slice, h: Tensor, fr: Tensor, val: Tensor, cand: Tensor) -> None:
            del val
            vid_bkt = torch.stack((mmap.sample_id[sl].long(), mmap.media_id[sl].long()), dim=-1)
            diff_by_sl[(sl.start, sl.stop)] = _causal_diff_scores(h, fr, cand, prev_by_slice.get(slice_idx), aligned=True, bucket_ids=vid_bkt)
            prev_by_slice[slice_idx] = _extract_last_frame_feats(h, fr, cand, self.max_history_tokens)

        return apply_batched_select(
            ctx, self.token_scope, self.keep_ratio, self.min_keep,
            lambda sl, h, fr, val, cand, kf, pool, kp, kb: _causal_per_frame_select(diff_by_sl[(sl.start, sl.stop)], fr, cand, kp),
            frame_ids=frames, on_slice_observe=_observe,
        )


@dataclass
class StreamPrunePruner(_StreamingVideoBase):
    """`StreamPrune`: causal query-free differential pruning with exponential moving history decay."""

    ema_decay: float = 0.7

    def __post_init__(self) -> None:
        self._init_stream()
        if not (0.0 < self.ema_decay < 1.0):
            raise ConfigValidationError("StreamPrune ema_decay must be in (0, 1).")

    @torch.no_grad()
    def on_post_site(self, ctx: SiteContext) -> Action | None:
        if _is_blocked_projector(ctx):
            return None
        mmap = ctx.modality_map
        frames = derive_frame_ids(ctx, self.num_frames, allow_hint=(ctx.stream_chunk_idx == 0))
        prev_by_slice: dict[int, Tensor] = ctx.state.setdefault("prev_frame_by_slice", {})
        ema_by_slice: dict[int, Tensor] = ctx.state.setdefault("ema_bank_by_slice", {})
        ctx.state["chunks_seen"] = int(ctx.state.get("chunks_seen", 0)) + 1
        scores_by_sl: dict[tuple[int, int], Tensor] = {}

        def _observe(slice_idx: int, sl: slice, h: Tensor, fr: Tensor, val: Tensor, cand: Tensor) -> None:
            del val
            vid_bkt = torch.stack((mmap.sample_id[sl].long(), mmap.media_id[sl].long()), dim=-1)
            diff = _causal_diff_scores(h, fr, cand, prev_by_slice.get(slice_idx), aligned=True, bucket_ids=vid_bkt)
            ema_nov, new_ema = _causal_ema_history_novelty(h, fr, cand, ema_by_slice.get(slice_idx), self.ema_decay)
            prev_by_slice[slice_idx] = _extract_last_frame_feats(h, fr, cand, self.max_history_tokens)
            ema_by_slice[slice_idx] = _cap_history_tensor(new_ema, self.max_history_tokens)
            scores_by_sl[(sl.start, sl.stop)] = 0.5 * diff + 0.5 * ema_nov

        return apply_batched_select(
            ctx, self.token_scope, self.keep_ratio, self.min_keep,
            lambda sl, h, fr, val, cand, kf, pool, kp, kb: _causal_per_frame_select(scores_by_sl[(sl.start, sl.stop)], fr, cand, kp),
            frame_ids=frames, on_slice_observe=_observe,
        )


@dataclass
class BGStreamPruner(_StreamingVideoBase):
    """`BGStream`: online bilateral grid aggregation (spatial + feature + causal novelty) per frame."""

    spatial_weight: float = 0.3
    temporal_weight: float = 0.4

    def __post_init__(self) -> None:
        self._init_stream()
        if (
            not math.isfinite(float(self.spatial_weight))
            or self.spatial_weight < 0.0
            or not math.isfinite(float(self.temporal_weight))
            or not (0.0 <= self.temporal_weight <= 1.0)
        ):
            raise ConfigValidationError("BGStream requires finite spatial_weight>=0 and temporal_weight in [0, 1].")

    @torch.no_grad()
    def on_post_site(self, ctx: SiteContext) -> Action | None:
        if _is_blocked_projector(ctx):
            return None
        mmap = ctx.modality_map
        frames = derive_frame_ids(ctx, self.num_frames, allow_hint=(ctx.stream_chunk_idx == 0))
        bilat_by_slice: dict[int, Tensor] = ctx.state.setdefault("bilateral_summary_by_slice", {})
        ctx.state["chunks_seen"] = int(ctx.state.get("chunks_seen", 0)) + 1
        tw, sw = float(self.temporal_weight), float(self.spatial_weight)
        nov_by_sl: dict[tuple[int, int], Tensor] = {}

        def _observe(slice_idx: int, sl: slice, h: Tensor, fr: Tensor, val: Tensor, cand: Tensor) -> None:
            del val
            vid_bkt = torch.stack((mmap.sample_id[sl].long(), mmap.media_id[sl].long()), dim=-1)
            nov_by_sl[(sl.start, sl.stop)] = _causal_diff_scores(h, fr, cand, bilat_by_slice.get(slice_idx), aligned=False, bucket_ids=vid_bkt)
            bilat_by_slice[slice_idx] = _extract_last_frame_feats(h, fr, cand, self.max_history_tokens)

        def _merge(sl, h, fr, val, cand, kf, mass, pool, kp, kb):
            del pool
            n_s, dev = h.shape[0], h.device
            nov = nov_by_sl[(sl.start, sl.stop)]
            sal = _intra_frame_norm01(feature_salience(h, mode="l2", valid_mask=cand), fr, cand)
            sel = _causal_per_frame_select(tw * nov + (1.0 - tw) * sal, fr, cand, kp)
            keep_idx = combine_keep_with_forever(sel, kf, kb - kp)

            # Build strictly intra-frame normalized 2D spatial grid coords for bilateral affinity.
            f_ord = torch.argsort(fr, stable=True)
            f_ord = f_ord[torch.argsort((~val[f_ord]).to(torch.uint8), stable=True)]
            f_start = torch.cat((torch.ones(1, dtype=torch.bool, device=dev), (fr[f_ord[1:]] != fr[f_ord[:-1]]) | (val[f_ord[1:]] != val[f_ord[:-1]])))
            pos = torch.arange(n_s, device=dev, dtype=torch.int64)
            loc_pos = torch.zeros(n_s, dtype=torch.int64, device=dev).scatter(0, f_ord, pos - torch.where(f_start, pos, 0).cummax(0).values)
            tok_fgid = torch.zeros(n_s, dtype=torch.int64, device=dev).scatter(0, f_ord, (f_start.long().cumsum(0) - 1).clamp_min(0))
            width = torch.zeros(n_s, dtype=torch.int64, device=dev).scatter_add_(0, tok_fgid, val.long())[tok_fgid].float().sqrt().floor().long().clamp_min(1)
            xy = torch.stack(((loc_pos // width).float() / width.float(), (loc_pos % width).float() / width.float()), dim=-1)
            fn = F.normalize(torch.where(val[:, None], h.float(), 0.0), dim=-1)
            metric = torch.cat((fn, sw * xy), dim=-1)

            return anchor_recycle_merge(
                h, keep_idx, metric=metric,
                bucket_ids=torch.stack((mmap.sample_id[sl].long(), mmap.media_id[sl].long(), kf.long(), fr), dim=-1),
                valid_mask=val, mass=mass,
            )

        return apply_batched_merge(ctx, self.token_scope, self.keep_ratio, self.min_keep, _merge, frame_ids=frames, on_slice_observe=_observe)


@dataclass
class ViCoStreamCompressor(Compressor):
    """`ViCoStream`: stage-wise coordinated streaming projector budgeting + sink-window LLM attention."""

    keep_ratio: float = 0.5
    sink_tokens: int = 4
    window_size: int = 128
    coord_mode: CoordMode = "source"
    max_history_tokens: int = 64
    auto_snap_full_attn: bool = True
    token_scope: NamedScope = "video"
    num_frames: int | None = None
    projector_site: str = ""
    min_keep: int = 1
    phases: tuple[Phase, ...] = ALL_ACTIVE
    _binding_notes: list[tuple[str, str]] = field(default_factory=list, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.phases = (self.phases,) if isinstance(self.phases, str) else tuple(self.phases)
        if not (0.0 < float(self.keep_ratio) <= 1.0):
            raise ConfigValidationError(f"ViCoStream keep_ratio must be in (0, 1], got {self.keep_ratio}.")
        if self.max_history_tokens < 1 or self.min_keep < 0:
            raise ConfigValidationError("ViCoStream requires max_history_tokens>=1 and min_keep>=0.")
        self.token_scope = canonical_target_modality(self.token_scope)
        _ = parse_window_pattern(self._make_attn_replace())

    def _make_attn_replace(self) -> Replace:
        variant = "sink_window" if self.sink_tokens > 0 else "window"
        return Replace(
            region=Region(target="attn", query_scope="all", kv_scope="all"),
            replace_kind="pattern_replace",
            variant=variant,
            params=(
                ("coord_mode", self.coord_mode),
                ("log_mass_bias", False),
                ("sink_referential", "global"),
                ("sink_tokens", int(self.sink_tokens)),
                ("window_right", 0),
                ("window_size", int(self.window_size)),
            ),
        )

    def bindings(self, spec: ModelSpecProtocol) -> Sequence[SiteBinding]:
        self._binding_notes = []
        out: list[SiteBinding] = []
        proj_phases = tuple(p for p in self.phases if p != "decode")
        if proj_phases:
            for p_site in resolve_video_projector_sites(spec, self.projector_site, optional=True):
                out.append(SiteBinding(site=p_site, timing="post", phases=proj_phases, declared_effects=_PRUNE_EFF))

        rep_act = self._make_attn_replace()
        wpat = parse_window_pattern(rep_act)
        rep_eff = ActionEffectSpec(
            action_kind="replace",
            target="attn",
            replace_kind="pattern_replace",
            uses_kv_scope=False,
            uses_kv_positions=(wpat.coord_mode == "source"),
        )
        policy = "all_full_attn" if self.auto_snap_full_attn else "all"
        eligible, notes = resolve_eligible_layers(spec, policy, require_full_attn=True, auto_snap=self.auto_snap_full_attn)
        self._binding_notes.extend(("auto_filter", f"ViCoStreamCompressor: {n}") for n in notes)
        for l_idx in eligible:
            s_name = f"llm.layer.{l_idx}.attn"
            if s_name in spec.sites:
                out.append(
                    SiteBinding(
                        site=s_name, timing="pre", phases=self.phases, mode="composable",
                        static_actions=(rep_act,), declared_effects=(rep_eff,),
                    )
                )
        return tuple(out)

    @torch.no_grad()
    def on_post_site(self, ctx: SiteContext) -> Action | None:
        if _is_blocked_projector(ctx) or ctx.modality_map.domain not in ("projector", "projector_video"):
            return None
        mmap = ctx.modality_map
        frames = derive_frame_ids(ctx, self.num_frames, allow_hint=(ctx.stream_chunk_idx == 0))
        hist_by_slice: dict[int, Tensor] = ctx.state.setdefault("vico_hist_by_slice", {})
        ctx.state["chunks_seen"] = int(ctx.state.get("chunks_seen", 0)) + 1
        scores_by_sl: dict[tuple[int, int], Tensor] = {}

        def _observe(slice_idx: int, sl: slice, h: Tensor, fr: Tensor, val: Tensor, cand: Tensor) -> None:
            del val
            vid_bkt = torch.stack((mmap.sample_id[sl].long(), mmap.media_id[sl].long()), dim=-1)
            nov = _causal_diff_scores(h, fr, cand, hist_by_slice.get(slice_idx), aligned=False, bucket_ids=vid_bkt)
            sal = _intra_frame_norm01(feature_salience(h, mode="l2", valid_mask=cand), fr, cand)
            last_f = _extract_last_frame_feats(h, fr, cand, self.max_history_tokens)
            hist_by_slice[slice_idx] = _update_ring_buffer(hist_by_slice.get(slice_idx), last_f, self.max_history_tokens)
            scores_by_sl[(sl.start, sl.stop)] = 0.7 * nov + 0.3 * sal

        return apply_batched_select(
            ctx, self.token_scope, self.keep_ratio, self.min_keep,
            lambda sl, h, fr, val, cand, kf, pool, kp, kb: _causal_per_frame_select(scores_by_sl[(sl.start, sl.stop)], fr, cand, kp),
            frame_ids=frames, on_slice_observe=_observe,
        )


__all__ = [
    "StreamingTOMPruner", "TimeChatDTDPruner", "StreamPrunePruner",
    "BGStreamPruner", "ViCoStreamCompressor",
]
