# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Zero-sync modality budget allocation & `SingleSitePruner` index selection helpers.

Layer L1 (`omnispeed.core`): depends ONLY on Python standard library, `torch`, and `omnispeed.core.*`.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

import math
from typing import Any, Mapping, Sequence

import torch

from omnispeed.core.layout import Modality
from omnispeed.core.modality import ModalityCode, modality_name
from omnispeed.core.state import SiteContext
from omnispeed.core.types import ConfigValidationError, TokenPrune


def allocate_modality_budget(
    pool: Sequence[tuple[ModalityCode, int]],
    total_keep: int,
    *,
    unit: int = 1,
    weights: Mapping[ModalityCode, float] | None = None,
    min_per_modality: int = 1,
) -> dict[ModalityCode, int]:
    """Host-side zero-sync proportional/weighted quota allocator across modalities (returns multiples of `unit`).

    Guarantees:
    - every entry satisfies `0 <= keep_m <= (pool_m // unit) * unit`;
    - `sum(out.values()) == min(total_pool_units, total_keep // unit) * unit`;
    - deterministic tie-breaking by canonical modality name (independent of dynamic `int8` registration IDs).
    """
    if unit < 1:
        raise ConfigValidationError(f"allocate_modality_budget unit must be >= 1, got {unit}.")
    if min_per_modality < 0:
        raise ConfigValidationError(f"min_per_modality must be >= 0, got {min_per_modality}.")
    items: list[tuple[ModalityCode, int, str, float]] = []
    for m, raw_cnt in pool:
        u_m = max(0, int(raw_cnt) // unit)
        if u_m <= 0:
            continue
        m_key = modality_name(int(m)) or str(int(m))
        w_m = 1.0 if weights is None else float(weights.get(m, 1.0))
        if not math.isfinite(w_m) or w_m <= 0.0:
            raise ConfigValidationError(f"Modality weight for {m_key!r} must be finite and > 0, got {w_m}.")
        items.append((m, u_m, m_key, w_m))
    if not items:
        return {}
    total_u = sum(u_m for _, u_m, _, _ in items)
    total_tgt = min(total_u, max(0, int(total_keep) // unit))
    if total_tgt >= total_u:
        return {m: u_m * unit for m, u_m, _, _ in items}

    eff_min = min_per_modality if total_tgt >= len(items) * min_per_modality else (1 if total_tgt >= len(items) else 0)
    caps: dict[ModalityCode, int] = {m: u_m for m, u_m, _, _ in items}
    mins: dict[ModalityCode, int] = {m: min(u_m, eff_min) for m, u_m, _, _ in items}

    # Exact monotone piecewise-linear box-constrained water-filling:
    # Solve `sum_m clamp(lam * (u_m * w_m), mins[m], caps[m]) == total_tgt` over the <= 2M breakpoints.
    slopes: dict[ModalityCode, float] = {m: float(u_m) * w_m for m, u_m, _, w_m in items}
    bpts = sorted({0.0, *(mins[m] / slopes[m] for m in slopes), *(caps[m] / slopes[m] for m in slopes)})

    def _eval_at(lam: float) -> float:
        return sum(min(float(caps[m]), max(float(mins[m]), lam * slopes[m])) for m in slopes)

    lam_star = bpts[-1]
    prev_lam = bpts[0]
    prev_val = _eval_at(prev_lam)
    if prev_val >= float(total_tgt):
        lam_star = prev_lam
    else:
        for cur_lam in bpts[1:]:
            cur_val = _eval_at(cur_lam)
            if cur_val >= float(total_tgt):
                if cur_val > prev_val:
                    lam_star = prev_lam + (float(total_tgt) - prev_val) * (cur_lam - prev_lam) / (cur_val - prev_val)
                else:
                    lam_star = cur_lam
                break
            prev_lam, prev_val = cur_lam, cur_val

    alloc: dict[ModalityCode, int] = {}
    fracs: list[tuple[float, str, ModalityCode]] = []
    for m, _, m_key, _ in items:
        rv = min(float(caps[m]), max(float(mins[m]), lam_star * slopes[m]))
        fl = min(caps[m], max(mins[m], int(rv)))
        alloc[m] = fl
        fracs.append((rv - fl, m_key, m))

    rem = total_tgt - sum(alloc.values())
    if rem > 0:
        for _, _, m in sorted(fracs, key=lambda x: (-x[0], x[1])):
            if rem <= 0:
                break
            if alloc[m] < caps[m]:
                alloc[m] += 1
                rem -= 1
    elif rem < 0:
        for _, _, m in sorted(fracs, key=lambda x: (x[0], x[1])):
            if rem >= 0:
                break
            if alloc[m] > mins[m]:
                alloc[m] -= 1
                rem += 1
    if rem != 0:
        for _, _, m in sorted(fracs, key=lambda x: x[1]):
            if rem > 0 and alloc[m] < caps[m]:
                delta = min(rem, caps[m] - alloc[m])
                alloc[m] += delta
                rem -= delta
            elif rem < 0 and alloc[m] > mins[m]:
                delta = min(-rem, alloc[m] - mins[m])
                alloc[m] -= delta
                rem += delta
    if sum(alloc.values()) != total_tgt:
        raise ConfigValidationError(
            f"allocate_modality_budget violated conservation: {sum(alloc.values())} != {total_tgt}"
        )
    return {m: alloc[m] * unit for m, _, _, _ in items}


def _derive_sample_counts_from_segments(
    in_segs: tuple[int, ...],
    out_segs: tuple[int, ...],
    sample_valid_counts: tuple[int, ...] | None,
) -> tuple[int, ...] | None:
    """Derive exact per-sample kept counts from contiguous per-media/per-chunk segment counts (zero-sync)."""
    if sample_valid_counts is None:
        return None
    s_out: list[int] = []
    seg_i = 0
    n_seg = len(in_segs)
    for sv in sample_valid_counts:
        acc_in = 0
        acc_out = 0
        while seg_i < n_seg and acc_in < sv:
            acc_in += in_segs[seg_i]
            acc_out += out_segs[seg_i]
            seg_i += 1
        if acc_in != sv:
            return None
        s_out.append(acc_out)
    return tuple(s_out) if seg_i == n_seg else None


@torch.no_grad()
def select_single_site_indices(pruner: Any, ctx: SiteContext) -> TokenPrune:
    """Execute zero-sync `SingleSitePruner` score masking, budget allocation, and ascending index selection."""
    mmap = ctx.modality_map
    raw_scores = pruner.score(ctx).reshape(-1).to(dtype=torch.float32)
    if raw_scores.shape[0] != mmap.num_tokens:
        raise ConfigValidationError(
            f"{type(pruner).__name__}.score() returned length {raw_scores.shape[0]}, expected {mmap.num_tokens}."
        )

    unit = mmap.merge_unit
    keep_forever = mmap.protected & mmap.valid_mask
    tgt_mods = pruner._target_modalities()
    if tgt_mods is not None:
        is_tgt = torch.zeros_like(keep_forever)
        for m_enum in tgt_mods:
            is_tgt = is_tgt | (mmap.modality == int(m_enum))
        keep_forever = (keep_forever | (~is_tgt)) & mmap.valid_mask

    neg_inf = torch.full((), float("-inf"), dtype=torch.float32, device=raw_scores.device)
    pos_inf = torch.full((), float("inf"), dtype=torch.float32, device=raw_scores.device)
    masked = torch.where(keep_forever, pos_inf, raw_scores)
    masked = torch.where(~mmap.valid_mask, neg_inf, masked)

    has_multi_mod = (
        mmap.host_modality_counts is not None
        and sum(1 for c in mmap.host_modality_counts.values() if c > 0) > 1
    )
    has_multi_unprot = (
        mmap.layout == "padded_3d"
        and mmap.host_unprotected_modality_counts is not None
        and sum(1 for c in mmap.host_unprotected_modality_counts.values() if c > 0) > 1
    )
    if mmap.layout == "padded_3d" and (
        mmap.batch_size > 1 or mmap.has_padding or has_multi_unprot or (has_multi_mod and unit == 1)
    ):
        if unit != 1:
            raise ConfigValidationError("padded_3d per-sample pruning requires merge_unit == 1.")
        assert mmap.seq_len is not None
        seq_len = mmap.seq_len
        sample_counts = pruner._compute_per_sample_keep_counts(ctx, unit)
        masked_2d = masked.view(mmap.batch_size, seq_len)

        s_mod_out: list[dict[Modality, int]] | None = [] if mmap.host_sample_modality_counts is not None else None
        need_per_mod_topk = False
        per_b_mod_keeps: list[dict[Modality, int] | None] = [None] * mmap.batch_size
        if mmap.host_sample_unprotected_modality_counts is not None and mmap.host_sample_valid_counts is not None:
            for b, sv in enumerate(mmap.host_sample_valid_counts):
                u_b = mmap.host_sample_unprotected_modality_counts[b]
                cand_m = list(u_b.keys()) if tgt_mods is None else [m for m in tgt_mods if m in u_b]
                act_u = [(m, u_b[m]) for m in cand_m if u_b.get(m, 0) > 0]
                drop_b = sv - sample_counts[b]
                if len(act_u) > 1 and drop_b > 0:
                    need_per_mod_topk = True
                    mk = pruner._split_multi_mod_keeps(act_u, unit)
                    per_b_mod_keeps[b] = mk
                    if s_mod_out is not None and mmap.host_sample_modality_counts is not None:
                        nm = dict(mmap.host_sample_modality_counts[b])
                        for m, keep_m in mk.items():
                            nm[m] = max(0, nm.get(m, 0) - (u_b[m] - keep_m))
                        s_mod_out.append(nm)
                elif s_mod_out is not None and mmap.host_sample_modality_counts is not None:
                    nm = dict(mmap.host_sample_modality_counts[b])
                    if len(act_u) == 1 and drop_b > 0:
                        m0 = act_u[0][0]
                        nm[m0] = max(0, nm.get(m0, 0) - drop_b)
                    s_mod_out.append(nm)

        if not need_per_mod_topk and len(set(sample_counts)) == 1:
            k_uni = sample_counts[0]
            if k_uni == 0:
                keep_idx = torch.empty(0, dtype=torch.int64, device=raw_scores.device)
            else:
                _, top_2d = torch.topk(masked_2d, k=k_uni, dim=1, largest=True, sorted=False)
                sorted_2d, _ = torch.sort(top_2d, dim=1)
                row_off = (torch.arange(mmap.batch_size, device=raw_scores.device, dtype=torch.int64) * seq_len)[:, None]
                keep_idx = (sorted_2d + row_off).reshape(-1)
        else:
            parts: list[torch.Tensor] = []
            for b, k_b in enumerate(sample_counts):
                if k_b <= 0:
                    continue
                mk_b = per_b_mod_keeps[b]
                if mk_b is None:
                    _, top_b = torch.topk(masked_2d[b], k=k_b, largest=True, sorted=False)
                    sorted_b, _ = torch.sort(top_b)
                else:
                    sl = slice(b * seq_len, (b + 1) * seq_len)
                    kf_b = keep_forever[sl]
                    n_kf = k_b - sum(mk_b.values())
                    row_picks = [torch.argsort((~kf_b).to(torch.uint8), stable=True)[:n_kf]] if n_kf > 0 else []
                    mod_b = mmap.modality[sl]
                    unp_b = mmap.valid_mask[sl] & (~mmap.protected[sl])
                    for m_enum, keep_m in mk_b.items():
                        if keep_m <= 0:
                            continue
                        m_scores = torch.where(unp_b & (mod_b == int(m_enum)), raw_scores[sl], neg_inf)
                        row_picks.append(torch.topk(m_scores, k=keep_m, largest=True, sorted=False).indices)
                    sorted_b, _ = torch.sort(torch.cat(row_picks, dim=0))
                parts.append(sorted_b + b * seq_len)
            keep_idx = torch.cat(parts, dim=0) if parts else torch.empty(0, dtype=torch.int64, device=raw_scores.device)

        mod_tot_out: dict[Modality, int] | None = None
        if s_mod_out is not None and len(s_mod_out) == mmap.batch_size:
            all_keys = {m for d in s_mod_out for m in d}
            mod_tot_out = {m: sum(d.get(m, 0) for d in s_mod_out) for m in all_keys}
        return TokenPrune.select(
            keep_idx,
            sample_counts=sample_counts,
            modality_counts=mod_tot_out,
            sample_modality_counts=tuple(s_mod_out) if s_mod_out is not None and len(s_mod_out) == mmap.batch_size else None,
        )

    dom_hit = tgt_mods is None or mmap.any_present(tgt_mods)
    all_active_mods_targeted = (
        tgt_mods is None
        or (
            mmap.host_modality_counts is not None
            and all(m in tgt_mods for m, c in mmap.host_modality_counts.items() if c > 0)
        )
    )
    active_mods_m = (
        [m for m, c in mmap.host_modality_counts.items() if c > 0]
        if mmap.host_modality_counts is not None
        else []
    )
    can_split_chunks = (
        mmap.layout == "packed_1d"
        and mmap.host_chunk_counts is not None
        and sum(mmap.host_chunk_counts) == mmap.num_tokens
        and (mmap.host_protected_count == 0 or mmap.host_chunk_protected_counts is not None)
        and (all_active_mods_targeted or not dom_hit)
        and (
            mmap.batch_size <= 1
            or mmap.host_sample_valid_counts is None
            or _derive_sample_counts_from_segments(mmap.host_chunk_counts, mmap.host_chunk_counts, mmap.host_sample_valid_counts) is not None
        )
    )
    can_split_media = (
        mmap.layout == "packed_1d"
        and mmap.host_media_counts is not None
        and len(mmap.host_media_counts) > 1
        and sum(mmap.host_media_counts) == mmap.num_tokens
        and (mmap.host_protected_count == 0 or mmap.host_media_protected_counts is not None)
        and ((all_active_mods_targeted and len(active_mods_m) <= 1) or not dom_hit)
        and (
            mmap.batch_size <= 1
            or mmap.host_sample_valid_counts is None
            or _derive_sample_counts_from_segments(mmap.host_media_counts, mmap.host_media_counts, mmap.host_sample_valid_counts) is not None
        )
    )

    if (
        mmap.layout == "packed_1d"
        and (mmap.batch_size > 1 or has_multi_mod)
        and unit == 1
        and not (can_split_chunks or can_split_media)
        and mmap.host_sample_valid_counts is not None
        and sum(mmap.host_sample_valid_counts) == mmap.num_tokens
    ):
        sample_counts = pruner._compute_per_sample_keep_counts(ctx, unit)
        parts_pk: list[torch.Tensor] = []
        s_mod_pk: list[dict[Modality, int]] | None = [] if mmap.host_sample_modality_counts is not None else None
        off_b = 0
        neg_inf = torch.full((), float("-inf"), dtype=raw_scores.dtype, device=raw_scores.device)
        for b, (sv_b, k_b) in enumerate(zip(mmap.host_sample_valid_counts, sample_counts)):
            sl_b = slice(off_b, off_b + sv_b)
            drop_b = max(0, sv_b - k_b)
            mk_pk: dict[Modality, int] | None = None
            act_u_pk: list[tuple[Modality, int]] = []
            if mmap.host_sample_unprotected_modality_counts is not None:
                u_b = mmap.host_sample_unprotected_modality_counts[b]
                cand_m = list(u_b.keys()) if tgt_mods is None else [m for m in tgt_mods if m in u_b]
                act_u_pk = [(m, u_b[m]) for m in cand_m if u_b.get(m, 0) > 0]
                if len(act_u_pk) > 1 and drop_b > 0:
                    mk_pk = pruner._split_multi_mod_keeps(
                        act_u_pk,
                        unit,
                        target_keep_tokens=sum(c for _, c in act_u_pk) - drop_b,
                    )
            if k_b > 0:
                if mk_pk is None:
                    _, top_b = torch.topk(masked[sl_b], k=k_b, largest=True, sorted=False)
                    sort_b, _ = torch.sort(top_b)
                else:
                    kf_b = keep_forever[sl_b]
                    n_kf = k_b - sum(mk_pk.values())
                    picks_b = [torch.argsort((~kf_b).to(torch.uint8), stable=True)[:n_kf]] if n_kf > 0 else []
                    mod_b = mmap.modality[sl_b]
                    unp_b = mmap.valid_mask[sl_b] & (~mmap.protected[sl_b])
                    for m_enum, keep_m in mk_pk.items():
                        if keep_m <= 0:
                            continue
                        m_sc = torch.where(unp_b & (mod_b == int(m_enum)), raw_scores[sl_b], neg_inf)
                        picks_b.append(torch.topk(m_sc, k=keep_m, largest=True, sorted=False).indices)
                    sort_b, _ = torch.sort(torch.cat(picks_b, dim=0))
                parts_pk.append(off_b + sort_b)
            if s_mod_pk is not None and mmap.host_sample_modality_counts is not None:
                nm = dict(mmap.host_sample_modality_counts[b])
                if mk_pk is not None and mmap.host_sample_unprotected_modality_counts is not None:
                    u_b2 = mmap.host_sample_unprotected_modality_counts[b]
                    for m, keep_m in mk_pk.items():
                        nm[m] = max(0, nm.get(m, 0) - (u_b2[m] - keep_m))
                elif len(act_u_pk) == 1 and drop_b > 0:
                    m0 = act_u_pk[0][0]
                    nm[m0] = max(0, nm.get(m0, 0) - drop_b)
                s_mod_pk.append(nm)
            off_b += sv_b
        keep_pk = torch.cat(parts_pk, dim=0) if parts_pk else torch.empty(0, dtype=torch.int64, device=raw_scores.device)
        mod_tot_pk: dict[Modality, int] | None = None
        if s_mod_pk is not None and len(s_mod_pk) == mmap.batch_size:
            all_k = {m for d in s_mod_pk for m in d}
            mod_tot_pk = {m: sum(d.get(m, 0) for d in s_mod_pk) for m in all_k}
        return TokenPrune.select(
            keep_pk,
            sample_counts=sample_counts,
            modality_counts=mod_tot_pk,
            sample_modality_counts=tuple(s_mod_pk) if s_mod_pk is not None and len(s_mod_pk) == mmap.batch_size else None,
        )

    if can_split_chunks and mmap.host_chunk_counts is not None:
        if not dom_hit:
            keep_all = torch.arange(mmap.num_tokens, device=raw_scores.device, dtype=torch.int64)
            return TokenPrune.select(
                keep_all,
                sample_counts=mmap.host_sample_valid_counts,
                media_counts=mmap.host_media_counts,
                chunk_counts=mmap.host_chunk_counts,
                modality_counts=mmap.host_modality_counts,
                sample_modality_counts=mmap.host_sample_modality_counts,
            )
        parts_c: list[torch.Tensor] = []
        chunk_out: list[int] = []
        offset_c = 0
        offsets_u = torch.arange(unit, device=raw_scores.device, dtype=torch.int64)
        for c_idx, c_cnt in enumerate(mmap.host_chunk_counts):
            pairable_cnt = (c_cnt // unit) * unit
            c_prot = mmap.host_chunk_protected_counts[c_idx] if mmap.host_chunk_protected_counts is not None else 0
            keep_u = pruner._keep_units_from_pool(pairable_cnt, max(0, pairable_cnt - c_prot), unit) if pairable_cnt > 0 else 0
            chunk_out.append(keep_u * unit)
            if keep_u > 0:
                seg_scores = masked[offset_c : offset_c + pairable_cnt]
                if unit > 1:
                    g_sc = seg_scores.view(-1, unit).mean(dim=-1)
                    _, top_g = torch.topk(g_sc, k=keep_u, largest=True, sorted=False)
                    sort_g, _ = torch.sort(top_g)
                    seg_keep = offset_c + (sort_g[:, None] * unit + offsets_u[None, :]).reshape(-1)
                else:
                    _, top_t = torch.topk(seg_scores, k=keep_u, largest=True, sorted=False)
                    sort_t, _ = torch.sort(top_t)
                    seg_keep = offset_c + sort_t
                parts_c.append(seg_keep)
            offset_c += c_cnt
        keep_all = torch.cat(parts_c, dim=0) if parts_c else torch.empty(0, dtype=torch.int64, device=raw_scores.device)
        chunk_tup = tuple(chunk_out)
        med_out_c: tuple[int, ...] | None = None
        if mmap.host_chunk_media_ids is not None and len(mmap.host_chunk_media_ids) == len(chunk_tup) and mmap.host_media_counts is not None:
            m_acc = [0] * len(mmap.host_media_counts)
            for mid_c, cnt_c in zip(mmap.host_chunk_media_ids, chunk_tup):
                if 0 <= mid_c < len(m_acc):
                    m_acc[mid_c] += cnt_c
            med_out_c = tuple(m_acc)
        elif mmap.host_media_counts is not None and len(mmap.host_media_counts) == 1:
            med_out_c = (sum(chunk_tup),)
        sc_c = _derive_sample_counts_from_segments(mmap.host_chunk_counts, chunk_tup, mmap.host_sample_valid_counts)
        mod_out_c = ({active_mods_m[0]: sum(chunk_tup)} if len(active_mods_m) == 1 else None)
        s_mod_c = (tuple({active_mods_m[0]: c} for c in sc_c) if (sc_c is not None and len(active_mods_m) == 1) else None)
        return TokenPrune.select(
            keep_all, sample_counts=sc_c, media_counts=med_out_c, chunk_counts=chunk_tup,
            modality_counts=mod_out_c, sample_modality_counts=s_mod_c,
        )

    if can_split_media and mmap.host_media_counts is not None:
        if not dom_hit:
            keep_all = torch.arange(mmap.num_tokens, device=raw_scores.device, dtype=torch.int64)
            return TokenPrune.select(
                keep_all,
                sample_counts=mmap.host_sample_valid_counts,
                media_counts=mmap.host_media_counts,
                modality_counts=mmap.host_modality_counts,
                sample_modality_counts=mmap.host_sample_modality_counts,
            )
        parts_m: list[torch.Tensor] = []
        media_out: list[int] = []
        offset_m = 0
        offsets_u = torch.arange(unit, device=raw_scores.device, dtype=torch.int64)
        for m_idx, m_cnt in enumerate(mmap.host_media_counts):
            if unit > 1 and m_cnt % unit != 0:
                raise ConfigValidationError(f"Media length {m_cnt} is not divisible by merge_unit={unit}.")
            m_prot = mmap.host_media_protected_counts[m_idx] if mmap.host_media_protected_counts is not None else 0
            keep_u = pruner._keep_units_from_pool(m_cnt, max(0, m_cnt - m_prot), unit)
            media_out.append(keep_u * unit)
            seg_scores = masked[offset_m : offset_m + m_cnt]
            if unit > 1:
                g_sc = seg_scores.view(-1, unit).mean(dim=-1)
                _, top_g = torch.topk(g_sc, k=keep_u, largest=True, sorted=False)
                sort_g, _ = torch.sort(top_g)
                seg_keep = offset_m + (sort_g[:, None] * unit + offsets_u[None, :]).reshape(-1)
            else:
                _, top_t = torch.topk(seg_scores, k=keep_u, largest=True, sorted=False)
                sort_t, _ = torch.sort(top_t)
                seg_keep = offset_m + sort_t
            parts_m.append(seg_keep)
            offset_m += m_cnt
        keep_all = torch.cat(parts_m, dim=0) if parts_m else torch.empty(0, dtype=torch.int64, device=raw_scores.device)
        med_tup = tuple(media_out)
        sc_m = _derive_sample_counts_from_segments(mmap.host_media_counts, med_tup, mmap.host_sample_valid_counts)
        mod_m_out = ({active_mods_m[0]: sum(med_tup)} if len(active_mods_m) == 1 else None)
        s_mod_m = (tuple({active_mods_m[0]: c} for c in sc_m) if (sc_m is not None and len(active_mods_m) == 1) else None)
        return TokenPrune.select(
            keep_all, sample_counts=sc_m, media_counts=med_tup,
            modality_counts=mod_m_out, sample_modality_counts=s_mod_m,
        )

    total_keep_units = pruner._compute_host_keep_count(ctx, unit)
    u_fb = (
        mmap.host_unprotected_modality_counts
        if mmap.host_unprotected_modality_counts is not None
        else (mmap.host_modality_counts if (mmap.host_modality_counts is not None and mmap.host_protected_count == 0) else None)
    )
    act_fb: list[tuple[ModalityCode, int]] = []
    if u_fb is not None:
        cand_fb = list(u_fb.keys()) if tgt_mods is None else [m for m in tgt_mods if m in u_fb]
        act_fb = [(m, int(u_fb[m])) for m in cand_fb if int(u_fb[m]) > 0]
    drop_fb = max(0, mmap.host_valid_count - total_keep_units * unit)

    mod_fb_out: dict[ModalityCode, int] | None = None
    if len(act_fb) > 1 and drop_fb > 0:
        pool_fb = sum(c for _, c in act_fb)
        mk_fb = pruner._split_multi_mod_keeps(act_fb, unit, target_keep_tokens=pool_fb - drop_fb)
        n_kf_u = total_keep_units - sum(mk_fb.values()) // unit
        picks_fb: list[torch.Tensor] = []
        if unit > 1:
            if mmap.num_tokens % unit != 0:
                raise ConfigValidationError(
                    f"Domain length {mmap.num_tokens} is not divisible by merge_unit={unit}."
                )
            n_grps = mmap.num_tokens // unit
            offsets = torch.arange(unit, device=raw_scores.device, dtype=torch.int64)
            kf_g = keep_forever.view(n_grps, unit).any(dim=1)
            if n_kf_u > 0:
                kf_idx = torch.argsort((~kf_g).to(torch.uint8), stable=True)[:n_kf_u]
                picks_fb.append((kf_idx[:, None] * unit + offsets[None, :]).reshape(-1))
            g_scores = raw_scores.view(n_grps, unit).mean(dim=-1)
            g_mod = mmap.modality.view(n_grps, unit)[:, 0]
            g_unp = mmap.valid_mask.view(n_grps, unit).all(dim=1) & (~mmap.protected.view(n_grps, unit).any(dim=1))
            for m_enum, keep_m in mk_fb.items():
                k_u = keep_m // unit
                if k_u <= 0:
                    continue
                m_sc = torch.where(g_unp & (g_mod == int(m_enum)), g_scores, neg_inf)
                top_g = torch.topk(m_sc, k=k_u, largest=True, sorted=False).indices
                picks_fb.append((top_g[:, None] * unit + offsets[None, :]).reshape(-1))
        else:
            if n_kf_u > 0:
                picks_fb.append(torch.argsort((~keep_forever).to(torch.uint8), stable=True)[:n_kf_u])
            unp_all = mmap.valid_mask & (~mmap.protected)
            for m_enum, keep_m in mk_fb.items():
                if keep_m <= 0:
                    continue
                m_sc = torch.where(unp_all & (mmap.modality == int(m_enum)), raw_scores, neg_inf)
                picks_fb.append(torch.topk(m_sc, k=keep_m, largest=True, sorted=False).indices)
        keep_idx, _ = torch.sort(torch.cat(picks_fb, dim=0)) if picks_fb else (
            torch.empty(0, dtype=torch.int64, device=raw_scores.device),
            None,
        )
        if mmap.host_modality_counts is not None and u_fb is not None:
            mod_fb_out = dict(mmap.host_modality_counts)
            for m_enum, keep_m in mk_fb.items():
                mod_fb_out[m_enum] = max(0, int(mod_fb_out.get(m_enum, 0)) - (int(u_fb[m_enum]) - keep_m))
    else:
        if unit > 1:
            if mmap.num_tokens % unit != 0:
                raise ConfigValidationError(
                    f"Domain length {mmap.num_tokens} is not divisible by merge_unit={unit}."
                )
            group_scores = masked.view(-1, unit).mean(dim=-1)
            _, top_groups = torch.topk(group_scores, k=total_keep_units, largest=True, sorted=False)
            sorted_groups, _ = torch.sort(top_groups)
            offsets = torch.arange(unit, device=raw_scores.device, dtype=torch.int64)
            keep_idx = (sorted_groups[:, None] * unit + offsets[None, :]).reshape(-1)
        else:
            _, top_idx = torch.topk(masked, k=total_keep_units, largest=True, sorted=False)
            keep_idx, _ = torch.sort(top_idx)
        if mmap.host_modality_counts is not None:
            if drop_fb == 0:
                mod_fb_out = dict(mmap.host_modality_counts)
            elif len(act_fb) == 1:
                m0 = act_fb[0][0]
                mod_fb_out = dict(mmap.host_modality_counts)
                mod_fb_out[m0] = max(0, int(mod_fb_out.get(m0, 0)) - drop_fb)

    single_media_out = (
        (int(keep_idx.shape[0]),)
        if (mmap.layout == "packed_1d" and mmap.host_media_counts is not None and len(mmap.host_media_counts) == 1)
        else None
    )
    return TokenPrune.select(keep_idx, media_counts=single_media_out, modality_counts=mod_fb_out)


__all__ = [
    "_derive_sample_counts_from_segments",
    "allocate_modality_budget",
    "select_single_site_indices",
]
