# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Frontend, cross-tower, and `llm.layer.0:pre` omni-modal token compressors (5 methods).

Layer L3 (`omnispeed.compressors`): depends ONLY on `omnispeed.core`,
`omnispeed.compressors.*`, `torch`, and Python stdlib.
Provenance: Clean-room implementations for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Literal, Mapping, Sequence

import torch
from torch import Tensor

from omnispeed.compressors.functional._omni_ops import cross_modal_cosine, temporal_linear_cka
from omnispeed.compressors.functional._video_ops import dynamic_semantic_chunk
from omnispeed.compressors.functional.budget import (
    allocate_modality_budget,
    allocate_segment_budget,
    resolve_eligible_layers,
    resolve_projector_sites,
)
from omnispeed.compressors.functional.merging import anchor_recycle_merge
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


def validate_ratio(name: str, val: float, *, allow_zero: bool = False) -> None:
    fval = float(val)
    ok = (0.0 <= fval <= 1.0) if allow_zero else (0.0 < fval <= 1.0)
    if not ok:
        raise ConfigValidationError(f"{name} must be in {'[0, 1]' if allow_zero else '(0, 1]'}, got {val}.")


def resolve_omni_towers(spec: ModelSpecProtocol, *, require_both: bool = True) -> tuple[str | None, str | None, str, str]:
    """Resolve `(vis_proj_site, aud_proj_site, vis_tower, aud_tower)` from `ModelSpec`."""
    vis_matches = resolve_projector_sites(spec, ("vision", "video"), exclude_modalities=("audio",))
    aud_matches = resolve_projector_sites(spec, ("audio",), exclude_modalities=("vision", "video"))
    vis_tower, vis_site = vis_matches[0] if vis_matches else ("vision", None)
    aud_tower, aud_site = aud_matches[0] if aud_matches else ("audio", None)
    if require_both and (vis_site is None or aud_site is None):
        raise ConfigValidationError(
            f"Omni cross-tower compressor requires visual & audio projectors in ModelSpec({spec.model_type!r}); "
            f"found vis={vis_site!r}, aud={aud_site!r}."
        )
    return vis_site, aud_site, vis_tower, aud_tower


def host_sample_slices(mmap: ModalityMap) -> tuple[list[tuple[int, int, int]], bool]:
    n = mmap.num_tokens
    if mmap.layout == "padded_3d":
        assert mmap.seq_len is not None
        seq_l = int(mmap.seq_len)
        svs = mmap.host_sample_valid_counts or ((seq_l,) * mmap.batch_size)
        return [(b * seq_l, (b + 1) * seq_l, int(sv)) for b, sv in enumerate(svs)], True
    if mmap.batch_size > 1 and mmap.host_sample_valid_counts is not None and sum(mmap.host_sample_valid_counts) == n:
        out, off = [], 0
        for sv in mmap.host_sample_valid_counts:
            out.append((off, off + int(sv), int(sv)))
            off += int(sv)
        return out, True
    return [(0, n, int(mmap.host_valid_count))], (mmap.batch_size == 1)


def compute_keep_count(pool: int, keep_ratio: float, min_keep: int) -> int:
    return 0 if pool <= 0 else min(pool, max(min(pool, int(min_keep)), int(round(pool * float(keep_ratio)))))


def norm_01(scores: Tensor, mask: Tensor) -> Tensor:
    if scores.numel() == 0:
        return torch.zeros_like(scores, dtype=torch.float32)
    s = torch.where(mask, torch.nan_to_num(scores.float(), nan=0.0, posinf=0.0, neginf=0.0), 0.0)
    has = mask.any()
    hi, lo = torch.where(mask, s, -torch.inf).amax(), torch.where(mask, s, torch.inf).amin()
    denom = torch.where(has, (hi - lo).clamp_min(1e-6), torch.ones_like(hi))
    return torch.where(mask, (s - torch.where(has, lo, 0.0)) / denom, 0.0)


def uniform_bin_ids(mask: Tensor, num_bins: int) -> Tensor:
    n, t = int(mask.shape[0]), max(1, int(num_bins))
    if n == 0:
        return torch.empty(0, dtype=torch.int64, device=mask.device)
    rank = (mask.long().cumsum(0) - 1).clamp_min(0)
    bins = (rank * t // mask.long().sum().clamp_min(1)).clamp(0, t - 1)
    return torch.where(mask, bins, torch.zeros_like(bins))


def bin_pool(x: Tensor, mask: Tensor, num_bins: int) -> Tensor:
    """Mean-pool 1D `[N]` or 2D `[N, D]` tensor into `num_bins` uniform bins with empty-bin forward fill."""
    t, dev = max(1, int(num_bins)), x.device
    bins = uniform_bin_ids(mask, t)
    cnt = torch.zeros(t, dtype=torch.float32, device=dev).scatter_add_(0, bins, mask.float())
    pos = torch.arange(t, dtype=torch.int64, device=dev)
    occ = cnt > 0.0
    last_occ = torch.where(occ, pos, torch.zeros_like(pos)).cummax(0).values
    if x.ndim == 1:
        sums = torch.zeros(t, dtype=torch.float32, device=dev).scatter_add_(0, bins, torch.where(mask, x.float(), 0.0))
        pooled = sums / cnt.clamp_min(1.0)
        return torch.where(occ, pooled, pooled[last_occ])
    sums = torch.zeros((t, int(x.shape[-1])), dtype=torch.float32, device=dev).index_add_(
        0, bins, torch.where(mask[:, None], x.float(), 0.0)
    )
    pooled = sums / cnt.clamp_min(1.0)[:, None]
    return torch.where(occ[:, None], pooled, pooled[last_occ])


def segment_mean_and_caps(values: Tensor, seg_ids: Tensor, num_segments: int, mask: Tensor) -> tuple[Tensor, Tensor]:
    t = max(1, int(num_segments))
    safe_s = seg_ids.clamp(0, t - 1).long()
    caps = torch.zeros(t, dtype=torch.int64, device=values.device).scatter_add_(0, safe_s, mask.long())
    sums = torch.zeros(t, dtype=torch.float32, device=values.device).scatter_add_(0, safe_s, torch.where(mask, values.float(), 0.0))
    return sums / caps.float().clamp_min(1.0), caps


def project_chunks_by_rank(src_mask: Tensor, src_chunks: Tensor, dst_mask: Tensor, fallback_chunks: Tensor) -> Tensor:
    n = int(src_mask.shape[0])
    if n == 0:
        return torch.empty(0, dtype=torch.int64, device=src_mask.device)
    src_ord = torch.argsort((~src_mask).to(torch.uint8), stable=True)
    dst_rank = (dst_mask.long().cumsum(0) - 1).clamp_min(0)
    mapped_pos = (dst_rank * src_mask.long().sum() // dst_mask.long().sum().clamp_min(1)).clamp(0, max(0, n - 1))
    projected = src_chunks[src_ord[mapped_pos]]
    return torch.where(dst_mask, torch.where(src_mask.any(), projected, fallback_chunks), torch.zeros_like(projected))


def extract_attn_scores(ctx: SiteContext, query: AttnScoreQuery) -> Tensor:
    raw = ctx.get_signal(query).to(dtype=torch.float32)
    mmap = ctx.modality_map
    if raw.ndim == 2 and mmap.layout == "padded_3d" and mmap.seq_len is not None:
        seq_l = int(mmap.seq_len)
        return (raw[:, -seq_l:] if int(raw.shape[1]) > seq_l else raw).reshape(-1)
    flat = raw.reshape(-1)
    return flat[-mmap.num_tokens :] if int(flat.shape[0]) > mmap.num_tokens else flat


def _select_by_modality_scores(scores: Tensor, cand_b: Tensor, mod_b: Tensor, keep_m: dict[ModalityCode, int], keep_tot: int) -> Tensor:
    if not keep_m:
        return topk_preserve_order(scores, keep_tot, valid_mask=cand_b)
    picks = [topk_preserve_order(scores, km, valid_mask=cand_b & (mod_b == int(m))) for m, km in keep_m.items() if km > 0]
    return torch.cat(picks, dim=0).sort().values if picks else torch.empty(0, dtype=torch.int64, device=scores.device)


def _select_by_segments(
    tok_sc: Tensor, seg_ids: Tensor, seg_sc: Tensor, num_segs: int,
    cand_b: Tensor, mod_b: Tensor, keep_m: dict[ModalityCode, int], keep_tot: int, temperature: float,
) -> Tensor:
    if not keep_m:
        _, caps = segment_mean_and_caps(tok_sc, seg_ids, num_segs, cand_b)
        budgets = allocate_segment_budget(keep_tot, seg_sc, seg_capacities=caps, temperature=temperature)
        return segmentwise_select_by_ids(tok_sc, seg_ids, budgets, keep_tot, valid_mask=cand_b)
    picks: list[Tensor] = []
    for m, km in keep_m.items():
        if km <= 0:
            continue
        m_mask = cand_b & (mod_b == int(m))
        _, m_caps = segment_mean_and_caps(tok_sc, seg_ids, num_segs, m_mask)
        budgets = allocate_segment_budget(km, seg_sc, seg_capacities=m_caps, temperature=temperature)
        picks.append(segmentwise_select_by_ids(tok_sc, seg_ids, budgets, km, valid_mask=m_mask))
    return torch.cat(picks, dim=0).sort().values if picks else torch.empty(0, dtype=torch.int64, device=tok_sc.device)


def _audio_share_weights(audio_share: float | None) -> dict[ModalityCode, float] | None:
    if audio_share is None:
        return None
    s = float(audio_share)
    return {Modality.AUDIO: s, Modality.VISION: 1.0 - s, Modality.VIDEO: 1.0 - s}


def _plan_sample_modality_keeps(
    mmap: ModalityMap, sample_idx: int, sv: int, tgt_mods: tuple[ModalityCode, ...] | None,
    keep_ratio: float, min_keep: int, weights: Mapping[ModalityCode, float] | None,
    *, track_sample: bool = True, num_slices: int = 1,
) -> tuple[dict[ModalityCode, int], dict[ModalityCode, int], int, int]:
    if num_slices > 1 and mmap.host_modality_counts is not None and mmap.host_sample_unprotected_modality_counts is None:
        raise ConfigValidationError(
            "Batched B>1 omni token compression requires ModalityMap.host_sample_unprotected_modality_counts."
        )
    if num_slices > 1 and tgt_mods is None and mmap.host_protected_count > 0 and mmap.host_sample_protected_counts is None:
        raise ConfigValidationError(
            "Batched B>1 omni token compression with protected tokens requires ModalityMap.host_sample_protected_counts."
        )
    b_arg = sample_idx if (track_sample and mmap.host_sample_unprotected_modality_counts is not None) else None
    all_mods = tuple(mmap.host_modality_counts.keys()) if mmap.host_modality_counts is not None else ()
    active = [(m, int(c)) for m in (all_mods if tgt_mods is None else tgt_mods) if (c := mmap.count(m, unprotected=True, sample=b_arg)) and c > 0]
    if not active and tgt_mods is None and mmap.host_modality_counts is None:
        sp = (
            mmap.host_sample_protected_counts[sample_idx]
            if (track_sample and mmap.host_sample_protected_counts is not None)
            else mmap.host_protected_count
        )
        pool = max(0, sv - int(sp))
        return {}, {}, pool, compute_keep_count(pool, keep_ratio, min_keep)
    pool_by_mod = {m: c for m, c in active}
    pool_total = sum(pool_by_mod.values())
    if not active:
        return {}, {}, 0, 0
    budget = compute_keep_count(pool_total, keep_ratio, min_keep)
    min_per_mod = 1 if (int(min_keep) > 0 and budget >= len(active)) else 0
    keep_by_mod = allocate_modality_budget(
        active, budget,
        unit=1, weights=weights, min_per_modality=min_per_mod,
    )
    return keep_by_mod, pool_by_mod, pool_total, sum(keep_by_mod.values())


def _derive_updated_modality_counts(
    mmap: ModalityMap, sample_keeps: list[dict[ModalityCode, int]], sample_pools: list[dict[ModalityCode, int]], track_sample: bool,
) -> tuple[dict[Any, int] | None, tuple[dict[Any, int], ...] | None]:
    if mmap.host_modality_counts is None:
        return None, None
    all_mods = tuple(mmap.host_modality_counts.keys())
    if track_sample and mmap.host_sample_modality_counts is not None and len(sample_keeps) == mmap.batch_size:
        s_out = [
            {m: max(0, int(orig) - max(0, sample_pools[b].get(m, 0) - sample_keeps[b].get(m, 0)))
             for m in all_mods if (orig := mmap.count(m, sample=b)) is not None}
            for b in range(mmap.batch_size)
        ]
        return {m: sum(r[m] for r in s_out if m in r) for m in all_mods}, tuple(s_out)
    tot = {
        m: max(0, int(orig) - sum(max(0, pb.get(m, 0) - kb.get(m, 0)) for kb, pb in zip(sample_keeps, sample_pools)))
        for m in all_mods if (orig := mmap.count(m)) is not None
    }
    return tot, None


def execute_omni_token_action(
    ctx: SiteContext, token_scope: NamedScope, keep_ratio: float, min_keep: int,
    pick_fn: Callable[[int, slice, Tensor, Tensor, Tensor, Tensor, Tensor, dict[ModalityCode, int], int], Tensor],
    *, weights: Mapping[ModalityCode, float] | None = None, merge_dropped: bool = False,
    merge_bucket_fn: Callable[[int, slice, Tensor, Tensor], Tensor] | None = None,
) -> Action | None:
    """Shared zero-sync B>=1 multi-modality `TokenPrune(select|merge)` executor."""
    mmap, h_flat = ctx.modality_map, ctx.hidden.reshape(-1, ctx.hidden.shape[-1])
    tgt_mods = resolve_target_modalities(token_scope)
    if tgt_mods is None:
        is_tgt = torch.ones(mmap.num_tokens, dtype=torch.bool, device=mmap.device)
    else:
        is_tgt = torch.zeros(mmap.num_tokens, dtype=torch.bool, device=mmap.device)
        for m in tgt_mods:
            is_tgt = is_tgt | (mmap.modality == int(m))
    keep_forever = mmap.valid_mask & (mmap.protected | (~is_tgt))
    slices, track_sample = host_sample_slices(mmap)

    keep_parts, dst_parts, w_parts, rep_parts = [], [], [], []
    out_counts, sample_keeps, sample_pools, out_off, any_dropped = [], [], [], 0, False

    for b, (start, end, sv) in enumerate(slices):
        sl = slice(start, end)
        keep_m, pool_m, pool_tot, keep_tot = _plan_sample_modality_keeps(
            mmap, b, sv, tgt_mods, keep_ratio, min_keep, weights, track_sample=track_sample, num_slices=len(slices)
        )
        sample_keeps.append(keep_m)
        sample_pools.append(pool_m)
        non_pool, kb = max(0, sv - pool_tot), max(0, sv - pool_tot) + keep_tot
        out_counts.append(kb)
        v_b, kf_b, mod_b, m_b = mmap.valid_mask[sl], keep_forever[sl], mmap.modality[sl], mmap.mass[sl].to(dtype=torch.float32)

        if keep_tot >= pool_tot:
            loc_keep = torch.argsort((~v_b).to(torch.uint8), stable=True)[:sv].sort().values
            if merge_dropped:
                dst_parts.append(torch.where(v_b, v_b.long().cumsum(0) - 1 + out_off, -1))
                w_parts.append(m_b)
                rep_parts.append(loc_keep + start)
            else:
                keep_parts.append(loc_keep + start)
        else:
            any_dropped = True
            sel_pool = pick_fn(b, sl, h_flat[sl], v_b, v_b & (~kf_b), kf_b, mod_b, keep_m, keep_tot)
            if non_pool > 0:
                kf_idx = torch.argsort((~kf_b).to(torch.uint8), stable=True)[:non_pool]
                loc_keep = torch.cat((kf_idx, sel_pool), dim=0).sort().values
            else:
                loc_keep = sel_pool.sort().values
            if merge_dropped:
                base_bkt = torch.stack((mmap.sample_id[sl].long(), mmap.media_id[sl].long(), mmap.chunk_id[sl].long(), kf_b.long(), mod_b.long()), dim=-1)
                if merge_bucket_fn is not None:
                    extra_bkt = merge_bucket_fn(b, sl, kf_b, mod_b)
                    buckets = torch.cat((base_bkt, extra_bkt if extra_bkt.ndim == 2 else extra_bkt.unsqueeze(-1)), dim=-1)
                else:
                    buckets = base_bkt
                plan = anchor_recycle_merge(h_flat[sl], loc_keep, bucket_ids=buckets, valid_mask=v_b, mode="nearest_cosine", mass=m_b)
                assert plan.src_to_dst is not None
                dst_parts.append(torch.where(plan.src_to_dst >= 0, plan.src_to_dst + out_off, -1))
                w_parts.append(m_b if plan.weights is None else plan.weights.to(dtype=torch.float32))
                rep_parts.append(plan.rep_indices + start)
            else:
                keep_parts.append(loc_keep + start)
        out_off += kb

    if not any_dropped:
        return None
    mod_tot, s_mod = _derive_updated_modality_counts(mmap, sample_keeps, sample_pools, track_sample)
    sc_out = tuple(out_counts) if track_sample else None
    media_out = (
        (sum(out_counts),)
        if (
            mmap.domain != "llm"
            and mmap.layout == "packed_1d"
            and mmap.host_media_counts is not None
            and len(mmap.host_media_counts) == 1
            and sum(mmap.host_media_counts) == mmap.host_valid_count
        )
        else None
    )
    if merge_dropped:
        return TokenPrune.merge(
            torch.cat(dst_parts, dim=0), torch.cat(w_parts, dim=0), num_out=out_off, position_policy="anchor",
            rep_indices=torch.cat(rep_parts, dim=0), sample_counts=sc_out, media_counts=media_out,
            modality_counts=mod_tot, sample_modality_counts=s_mod,
        )
    return TokenPrune.select(
        torch.cat(keep_parts, dim=0) if keep_parts else torch.empty(0, dtype=torch.int64, device=h_flat.device),
        sample_counts=sc_out, media_counts=media_out, modality_counts=mod_tot, sample_modality_counts=s_mod,
    )


@dataclass
class OmniZipPruner(Compressor):
    """`OmniZip`: audio-guided dynamic visual token compression (audio projector -> visual projector)."""

    keep_ratio: float = 0.5
    token_scope: NamedScope = ("vision", "video")
    num_bins: int = 8
    audio_weight: float = 0.6
    temperature: float = 1.0
    merge_dropped: bool = True
    min_keep: int = 1
    phases: tuple[Phase, ...] = PREFILL_AND_TRAIN
    _vis_site: str = field(default="", init=False, repr=False, compare=False)
    _aud_site: str = field(default="", init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.phases = (self.phases,) if isinstance(self.phases, str) else tuple(self.phases)
        validate_ratio("OmniZipPruner keep_ratio", self.keep_ratio)
        if self.num_bins < 1 or self.min_keep < 0 or self.temperature <= 0.0 or not (0.0 <= float(self.audio_weight) <= 1.0):
            raise ConfigValidationError("OmniZipPruner requires num_bins>=1, min_keep>=0, temperature>0, audio_weight in [0,1].")
        self.token_scope = canonical_target_modality(self.token_scope)

    def bindings(self, spec: ModelSpecProtocol) -> Sequence[SiteBinding]:
        vis_s, aud_s, _, aud_tower = resolve_omni_towers(spec, require_both=True)
        assert vis_s is not None and aud_s is not None
        self._vis_site, self._aud_site = vis_s, aud_s
        return (
            SiteBinding(site=aud_s, phases=self.phases, timing="post", mode="read_only"),
            SiteBinding(site=vis_s, phases=self.phases, timing="post", mode="composable", declared_effects=_PRUNE_EFF, depends_on_towers=(aud_tower,)),
        )

    @torch.no_grad()
    def on_post_site(self, ctx: SiteContext) -> Action | None:
        mmap = ctx.modality_map
        is_audio_stream = bool(self._aud_site and ctx.site == self._aud_site) or (
            not self._aud_site and bool(mmap.host_modality_counts) and set(mmap.host_modality_counts) == {Modality.AUDIO}
        )
        if is_audio_stream:
            h_flat = ctx.hidden.detach().reshape(-1, ctx.hidden.shape[-1])
            slices, _ = host_sample_slices(mmap)
            acts, bins_list = [], []
            for start, end, _ in slices:
                h_s, v_s = h_flat[start:end], mmap.valid_mask[start:end]
                sal = norm_01(feature_salience(h_s, mode="mean_dev", valid_mask=v_s), v_s) + 0.5 * norm_01(feature_salience(h_s, mode="l2", valid_mask=v_s), v_s)
                acts.append(bin_pool(sal, v_s, self.num_bins).detach())
                bins_list.append(bin_pool(h_s, v_s, self.num_bins).detach())
            ctx.state["omnizip_audio_act"] = acts
            ctx.state["omnizip_audio_bins"] = bins_list
            return None

        if ctx.site != self._vis_site and mmap.domain not in ("projector", "projector_video"):
            return None
        cached_acts: list[Tensor] = ctx.state.get("omnizip_audio_act", [])
        cached_bins: list[Tensor] = ctx.state.get("omnizip_audio_bins", [])
        vis_slices, _ = host_sample_slices(mmap)
        acts_aligned = len(cached_acts) == len(vis_slices)
        bins_aligned = len(cached_bins) == len(vis_slices)

        def _pick(b, sl, h_s, v_b, cand_b, kf_b, mod_b, keep_m, keep_tot):
            del sl, v_b, kf_b
            bins = uniform_bin_ids(cand_b, self.num_bins)
            tok_sal = norm_01(feature_salience(h_s, mode="mean_dev", valid_mask=cand_b), cand_b) + 0.5 * norm_01(1.0 - cosine_redundancy(h_s, mode="adjacent", valid_mask=cand_b), cand_b)
            if bins_aligned and b < len(cached_bins) and int(cached_bins[b].shape[-1]) == int(h_s.shape[-1]):
                tok_sal = tok_sal + 0.5 * norm_01(cross_modal_cosine(h_s, cached_bins[b].to(device=h_s.device), reduce="max", valid_primary=cand_b), cand_b)
            vis_bin_sc, _ = segment_mean_and_caps(tok_sal, bins, self.num_bins, cand_b)
            bin_sc = (float(self.audio_weight) * cached_acts[b].to(device=h_s.device) + (1.0 - float(self.audio_weight)) * vis_bin_sc) if (acts_aligned and b < len(cached_acts)) else vis_bin_sc
            return _select_by_segments(tok_sal, bins, bin_sc, self.num_bins, cand_b, mod_b, keep_m, keep_tot, self.temperature)

        return execute_omni_token_action(ctx, self.token_scope, self.keep_ratio, self.min_keep, _pick, merge_dropped=self.merge_dropped)


@dataclass
class DASHPruner(Compressor):
    """`DASH`: joint audio-driven semantic event chunking at `llm.layer.0.block:pre`."""

    keep_ratio: float = 0.5
    token_scope: NamedScope = "media"
    num_chunks: int = 4
    audio_share: float | None = None
    temperature: float = 1.0
    merge_dropped: bool = True
    min_keep: int = 1
    phases: tuple[Phase, ...] = PREFILL_AND_TRAIN

    def __post_init__(self) -> None:
        self.phases = (self.phases,) if isinstance(self.phases, str) else tuple(self.phases)
        validate_ratio("DASHPruner keep_ratio", self.keep_ratio)
        if self.num_chunks < 1 or self.min_keep < 0 or self.temperature <= 0.0:
            raise ConfigValidationError("DASHPruner requires num_chunks>=1, min_keep>=0, temperature>0.")
        if self.audio_share is not None and not (0.0 < float(self.audio_share) < 1.0):
            raise ConfigValidationError(f"DASHPruner audio_share must be in (0, 1), got {self.audio_share}.")
        self.token_scope = canonical_target_modality(self.token_scope)

    def bindings(self, spec: ModelSpecProtocol) -> Sequence[SiteBinding]:
        return (SiteBinding(site=spec.expand_sites("llm.layer.0.block")[0], phases=self.phases, timing="pre", mode="composable", declared_effects=_PRUNE_EFF),)

    @torch.no_grad()
    def on_pre_site(self, ctx: SiteContext) -> Action | None:
        c_num, chunk_cache = int(self.num_chunks), {}

        def _pick(b, sl, h_s, v_b, cand_b, kf_b, mod_b, keep_m, keep_tot):
            del sl, v_b, kf_b
            aud_m = cand_b & (mod_b == int(Modality.AUDIO))
            vis_m = cand_b & ((mod_b == int(Modality.VISION)) | (mod_b == int(Modality.VIDEO)))
            fine_bins = max(c_num * 2, 4)
            aud_chunks = dynamic_semantic_chunk(h_s, uniform_bin_ids(aud_m, fine_bins), c_num, valid_mask=aud_m)
            vis_fallback = dynamic_semantic_chunk(h_s, uniform_bin_ids(vis_m, fine_bins), c_num, valid_mask=vis_m)
            vis_chunks = project_chunks_by_rank(aud_m, aud_chunks, vis_m, vis_fallback)
            all_chunks = torch.where(aud_m, aud_chunks, torch.where(vis_m, vis_chunks, uniform_bin_ids(cand_b, c_num)))
            chunk_cache[b] = all_chunks

            sal = norm_01(feature_salience(h_s, mode="mean_dev", bucket_ids=mod_b, valid_mask=cand_b), cand_b)
            cm_v = cross_modal_cosine(h_s, h_s, reduce="max", valid_primary=vis_m, valid_guide=aud_m)
            cm_a = cross_modal_cosine(h_s, h_s, reduce="max", valid_primary=aud_m, valid_guide=vis_m)
            tok_sc = sal + 0.5 * norm_01(torch.where(vis_m, cm_v, cm_a), cand_b)
            chunk_sc, _ = segment_mean_and_caps(tok_sc, all_chunks, c_num, cand_b)
            return _select_by_segments(tok_sc, all_chunks, chunk_sc, c_num, cand_b, mod_b, keep_m, keep_tot, self.temperature)

        return execute_omni_token_action(
            ctx, self.token_scope, self.keep_ratio, self.min_keep, _pick,
            weights=_audio_share_weights(self.audio_share), merge_dropped=self.merge_dropped,
            merge_bucket_fn=lambda b, sl, kf_b, mod_b: torch.stack((kf_b.long(), mod_b.long(), chunk_cache.get(b, torch.zeros_like(mod_b, dtype=torch.int64)).long()), dim=-1),
        )


@dataclass
class APACKPruner(Compressor):
    """`A-PACK`: CKA-guided video pruning (audio projector -> visual projector) + deferred LLM audio pruning."""

    video_keep_ratio: float = 0.5
    audio_keep_ratio: float = 0.5
    audio_prune_layer: int = 2
    token_scope: NamedScope = "media"
    num_bins: int = 6
    cka_weight: float = 0.5
    temperature: float = 1.0
    query_mode: QueryMode = "last_text_token"
    auto_snap_full_attn: bool = True
    min_keep: int = 1
    phases: tuple[Phase, ...] = PREFILL_AND_TRAIN
    _vis_site: str = field(default="", init=False, repr=False, compare=False)
    _aud_site: str = field(default="", init=False, repr=False, compare=False)
    _llm_site: str = field(default="", init=False, repr=False, compare=False)
    _attn_q: AttnScoreQuery = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.phases = (self.phases,) if isinstance(self.phases, str) else tuple(self.phases)
        validate_ratio("APACKPruner video_keep_ratio", self.video_keep_ratio)
        validate_ratio("APACKPruner audio_keep_ratio", self.audio_keep_ratio)
        if self.audio_prune_layer < 0 or self.num_bins < 2 or self.min_keep < 0 or self.temperature <= 0.0:
            raise ConfigValidationError("APACKPruner requires audio_prune_layer>=0, num_bins>=2, min_keep>=0, temperature>0.")
        cw = float(self.cka_weight)
        if cw != cw or cw == float("inf") or cw < 0.0:
            raise ConfigValidationError(f"APACKPruner requires finite cka_weight>=0, got {self.cka_weight}.")
        self.token_scope = canonical_target_modality(self.token_scope)
        self._attn_q = AttnScoreQuery(query_mode=self.query_mode, reduce_heads="mean")

    def bindings(self, spec: ModelSpecProtocol) -> Sequence[SiteBinding]:
        vis_s, aud_s, _, aud_tower = resolve_omni_towers(spec, require_both=True)
        assert vis_s is not None and aud_s is not None
        self._vis_site, self._aud_site = vis_s, aud_s
        resolved, _ = resolve_eligible_layers(spec, (int(self.audio_prune_layer),), require_full_attn=True, auto_snap=self.auto_snap_full_attn)
        self._llm_site = f"llm.layer.{resolved[0]}.block"
        return (
            SiteBinding(site=aud_s, phases=self.phases, timing="post", mode="read_only"),
            SiteBinding(site=vis_s, phases=self.phases, timing="post", mode="composable", declared_effects=_PRUNE_EFF, depends_on_towers=(aud_tower,)),
            SiteBinding(site=self._llm_site, phases=self.phases, timing="post", mode="composable", signals=(self._attn_q,), declared_effects=_PRUNE_EFF),
        )

    @torch.no_grad()
    def on_post_site(self, ctx: SiteContext) -> Action | None:
        mmap = ctx.modality_map
        is_audio_stream = bool(self._aud_site and ctx.site == self._aud_site) or (
            not self._aud_site and bool(mmap.host_modality_counts) and set(mmap.host_modality_counts) == {Modality.AUDIO}
        )
        if is_audio_stream:
            h_flat = ctx.hidden.detach().reshape(-1, ctx.hidden.shape[-1])
            slices, _ = host_sample_slices(mmap)
            ctx.state["apack_audio_feats"] = [(h_flat[s:e].detach(), mmap.valid_mask[s:e].detach()) for s, e, _ in slices]
            return None

        if ctx.site == self._vis_site or mmap.domain in ("projector", "projector_video"):
            tgt_set = resolve_target_modalities(self.token_scope)
            if tgt_set is not None and not (set(tgt_set) & {Modality.VISION, Modality.VIDEO}):
                return None
            cached_aud: list[tuple[Tensor, Tensor]] = ctx.state.get("apack_audio_feats", [])
            vis_slices, _ = host_sample_slices(mmap)
            n_bins = max(3, int(self.num_bins))
            sub_bins = max(3, min(4, n_bins))

            def _pick_vis(b, sl, h_s, v_b, cand_b, kf_b, mod_b, keep_m, keep_tot):
                del sl, v_b, kf_b
                bins = uniform_bin_ids(cand_b, n_bins)
                tok_dyn = norm_01(feature_salience(h_s, mode="mean_dev", valid_mask=cand_b), cand_b) + 0.5 * norm_01(1.0 - cosine_redundancy(h_s, mode="adjacent", valid_mask=cand_b), cand_b)
                bin_sc, _ = segment_mean_and_caps(tok_dyn, bins, n_bins, cand_b)
                if len(cached_aud) == len(vis_slices) and b < len(cached_aud):
                    h_a_dev, v_a_dev = cached_aud[b][0].to(device=h_s.device), cached_aud[b][1].to(device=h_s.device)
                    g_cka = temporal_linear_cka(h_s, h_a_dev, num_bins=n_bins, valid_a=cand_b, valid_b=v_a_dev)
                    aud_bins = uniform_bin_ids(v_a_dev, n_bins)
                    local_ckas = torch.stack([
                        temporal_linear_cka(h_s, h_a_dev, num_bins=sub_bins, valid_a=cand_b & (bins == j), valid_b=v_a_dev & (aud_bins == j))
                        for j in range(n_bins)
                    ], dim=0)
                    bin_sc = bin_sc + float(self.cka_weight) * (0.5 * local_ckas + 0.5 * g_cka)
                return _select_by_segments(tok_dyn, bins, bin_sc, n_bins, cand_b, mod_b, keep_m, keep_tot, self.temperature)

            vis_scope: NamedScope = ("vision", "video") if self.token_scope == "media" else self.token_scope
            return execute_omni_token_action(ctx, vis_scope, self.video_keep_ratio, self.min_keep, _pick_vis)

        if ctx.site == self._llm_site:
            tgt_set = resolve_target_modalities(self.token_scope)
            if tgt_set is not None and Modality.AUDIO not in tgt_set:
                return None
            attn_sc = extract_attn_scores(ctx, self._attn_q)
            return execute_omni_token_action(
                ctx, "audio", self.audio_keep_ratio, self.min_keep,
                lambda b, sl, h_s, v_b, cand_b, kf_b, mod_b, keep_m, keep_tot: _select_by_modality_scores(attn_sc[sl], cand_b, mod_b, keep_m, keep_tot),
            )
        return None


@dataclass
class OmniFocusPruner(Compressor):
    """`OmniFocus`: text-query-guided modality-balanced pruning at `llm.layer.0.block:pre`."""

    keep_ratio: float = 0.5
    token_scope: NamedScope = "media"
    audio_share: float = 0.4
    num_blocks: int = 4
    query_reduce: Literal["max", "mean", "top_k"] = "max"
    top_k: int = 4
    min_keep: int = 1
    phases: tuple[Phase, ...] = PREFILL_AND_TRAIN

    def __post_init__(self) -> None:
        self.phases = (self.phases,) if isinstance(self.phases, str) else tuple(self.phases)
        validate_ratio("OmniFocusPruner keep_ratio", self.keep_ratio)
        if not (0.0 < float(self.audio_share) < 1.0) or self.num_blocks < 1 or self.top_k < 1 or self.min_keep < 0:
            raise ConfigValidationError("OmniFocusPruner requires audio_share in (0,1), num_blocks>=1, top_k>=1, min_keep>=0.")
        if self.query_reduce not in ("max", "mean", "top_k"):
            raise ConfigValidationError(f"Unsupported query_reduce={self.query_reduce!r}.")
        self.token_scope = canonical_target_modality(self.token_scope)

    def bindings(self, spec: ModelSpecProtocol) -> Sequence[SiteBinding]:
        return (SiteBinding(site=spec.expand_sites("llm.layer.0.block")[0], phases=self.phases, timing="pre", mode="composable", declared_effects=_PRUNE_EFF),)

    @torch.no_grad()
    def on_pre_site(self, ctx: SiteContext) -> Action | None:
        n_blk = int(self.num_blocks)

        def _pick(b, sl, h_s, v_b, cand_b, kf_b, mod_b, keep_m, keep_tot):
            del b, sl, kf_b
            txt_m = v_b & (mod_b == int(Modality.TEXT))
            q_sim = cross_modal_cosine(h_s, h_s, reduce=self.query_reduce, top_k=self.top_k, valid_primary=cand_b, valid_guide=txt_m)
            sal = norm_01(feature_salience(h_s, mode="mean_dev", bucket_ids=mod_b, valid_mask=cand_b), cand_b)
            base_sc = torch.where(txt_m.any(), norm_01(q_sim, cand_b) + 0.2 * sal, sal)
            blk_ids = uniform_bin_ids(cand_b, n_blk)
            blk_sc, _ = segment_mean_and_caps(base_sc, blk_ids, n_blk, cand_b)
            return _select_by_modality_scores(0.7 * base_sc + 0.3 * blk_sc[blk_ids], cand_b, mod_b, keep_m, keep_tot)

        return execute_omni_token_action(ctx, self.token_scope, self.keep_ratio, self.min_keep, _pick, weights=_audio_share_weights(self.audio_share))


@dataclass
class OmniTrimPruner(Compressor):
    """`OmniTrim`: activity-balanced audio-visual salience + diversity pruning at `llm.layer.0.block:pre`."""

    keep_ratio: float = 0.5
    token_scope: NamedScope = "media"
    audio_weight: float = 1.0
    vision_weight: float = 1.0
    redundancy_weight: float = 0.5
    merge_dropped: bool = True
    min_keep: int = 1
    phases: tuple[Phase, ...] = PREFILL_AND_TRAIN

    def __post_init__(self) -> None:
        self.phases = (self.phases,) if isinstance(self.phases, str) else tuple(self.phases)
        validate_ratio("OmniTrimPruner keep_ratio", self.keep_ratio)
        if float(self.audio_weight) <= 0.0 or float(self.vision_weight) <= 0.0 or float(self.redundancy_weight) < 0.0 or self.min_keep < 0:
            raise ConfigValidationError("OmniTrimPruner requires audio_weight>0, vision_weight>0, redundancy_weight>=0, min_keep>=0.")
        self.token_scope = canonical_target_modality(self.token_scope)

    def bindings(self, spec: ModelSpecProtocol) -> Sequence[SiteBinding]:
        return (SiteBinding(site=spec.expand_sites("llm.layer.0.block")[0], phases=self.phases, timing="pre", mode="composable", declared_effects=_PRUNE_EFF),)

    @torch.no_grad()
    def on_pre_site(self, ctx: SiteContext) -> Action | None:
        weights: dict[ModalityCode, float] = {Modality.AUDIO: float(self.audio_weight), Modality.VISION: float(self.vision_weight), Modality.VIDEO: float(self.vision_weight)}

        def _pick(b, sl, h_s, v_b, cand_b, kf_b, mod_b, keep_m, keep_tot):
            del b, sl, v_b, kf_b
            act = norm_01(feature_salience(h_s, mode="mean_dev", bucket_ids=mod_b, valid_mask=cand_b), cand_b)
            non_red = norm_01(1.0 - cosine_redundancy(h_s, mode="adjacent", bucket_ids=mod_b, valid_mask=cand_b), cand_b)
            return _select_by_modality_scores(act + float(self.redundancy_weight) * non_red, cand_b, mod_b, keep_m, keep_tot)

        return execute_omni_token_action(ctx, self.token_scope, self.keep_ratio, self.min_keep, _pick, weights=weights, merge_dropped=self.merge_dropped)


__all__ = ["APACKPruner", "DASHPruner", "OmniFocusPruner", "OmniTrimPruner", "OmniZipPruner"]
