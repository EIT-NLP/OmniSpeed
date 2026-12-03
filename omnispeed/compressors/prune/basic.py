# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Foundational `TokenPrune` (`Select` & `Merge`) compressors for Slice 1a.

Layer L3 (`omnispeed.compressors`): depends ONLY on `omnispeed.core`, `torch`, and stdlib.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Mapping, Sequence

import torch

from omnispeed.compressors.ops import _tuple_to_dev_i64
from omnispeed.core.compressor import Compressor, SingleSitePruner, SiteBinding
from omnispeed.core.layout import Modality, ModalityMap
from omnispeed.core.modality import ModalityCode, NamedScope, canonical_target_modality, resolve_target_modalities
from omnispeed.core.state import SiteContext
from omnispeed.core.types import (
    Action,
    ActionEffectSpec,
    ConfigValidationError,
    ModelSpecProtocol,
    PREFILL_AND_TRAIN,
    Phase,
    TokenPrune,
)


@dataclass
class TokenSelectPruner(SingleSitePruner):
    """Norm- or explicit-index single-site `TokenPrune(select)` compressor."""

    site: str = ""
    keep_ratio: float | None = None
    keep_tokens: int | None = None
    keep_indices: tuple[int, ...] | None = None
    score_mode: Literal["l2_norm", "first_k", "last_k"] = "l2_norm"
    target_modality: NamedScope = "all"
    modality_weights: tuple[tuple[str, float], ...] | Mapping[str, float] = ()
    budget_mode: Literal["proportional"] = "proportional"
    timing: Literal["pre", "post"] = "post"
    phases: tuple[Phase, ...] = PREFILL_AND_TRAIN
    rounds: tuple[int, ...] | Literal["all"] = "all"
    min_keep: int = 1
    _keep_idx_cpu: torch.Tensor | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.phases = (self.phases,) if isinstance(self.phases, str) else tuple(self.phases)
        if self.min_keep < 0:
            raise ConfigValidationError(f"min_keep must be >= 0, got {self.min_keep}.")
        if self.keep_tokens is not None and self.keep_tokens < 0:
            raise ConfigValidationError(f"keep_tokens must be >= 0, got {self.keep_tokens}.")
        if self.keep_ratio is not None and not (0.0 < self.keep_ratio <= 1.0):
            raise ConfigValidationError(f"keep_ratio must be in (0, 1], got {self.keep_ratio}.")
        if self.keep_indices is not None:
            idx_tup = tuple(int(i) for i in self.keep_indices)
            if any(i < 0 for i in idx_tup) or any(idx_tup[j] >= idx_tup[j + 1] for j in range(len(idx_tup) - 1)):
                raise ConfigValidationError("keep_indices must be non-negative, unique, and strictly ascending.")
            self.keep_indices = idx_tup
            self._keep_idx_cpu = torch.tensor(idx_tup, dtype=torch.int64)
        if self.keep_indices is None and self.keep_ratio is None and self.keep_tokens is None:
            raise ConfigValidationError(
                "TokenSelectPruner requires one of keep_ratio, keep_tokens, or keep_indices."
            )

    def bindings(self, spec: ModelSpecProtocol) -> Sequence[SiteBinding]:
        bound = super().bindings(spec)
        unit = spec.sites[bound[0].site].merge_unit
        if unit > 1 and self.keep_indices is not None:
            idx = self.keep_indices
            expected = tuple(
                g * unit + offset
                for g in sorted({i // unit for i in idx})
                for offset in range(unit)
            )
            if idx != expected:
                raise ConfigValidationError(
                    f"Encoder site {bound[0].site!r} (merge_unit={unit}) requires keep_indices to preserve complete "
                    f"{unit}-patch groups, got {idx}."
                )
        return bound

    def score(self, ctx: SiteContext) -> torch.Tensor:
        h = ctx.hidden.reshape(-1, ctx.hidden.shape[-1])
        n = h.shape[0]
        if self.score_mode == "l2_norm":
            return torch.linalg.vector_norm(h.to(torch.float32), ord=2, dim=-1)
        if self.score_mode == "first_k":
            return torch.arange(n, 0, -1, device=h.device, dtype=torch.float32)
        if self.score_mode == "last_k":
            return torch.arange(0, n, 1, device=h.device, dtype=torch.float32)
        raise ConfigValidationError(f"Unsupported score_mode={self.score_mode!r}.")

    def _select_indices(self, ctx: SiteContext) -> TokenPrune:
        if self.keep_indices is not None:
            cached = ctx.state.get("_keep_idx_dev")
            if cached is None or cached.device != ctx.hidden.device:
                cached = _tuple_to_dev_i64(self.keep_indices, ctx.hidden.device)
                ctx.state["_keep_idx_dev"] = cached
            return TokenPrune.select(cached)
        return super()._select_indices(ctx)


@dataclass
class TokenMergePruner(Compressor):
    """Adjacent group-merging `TokenPrune(merge)` compressor with explicit `position_policy`."""

    site: str
    position_policy: str
    merge_factor: int = 2
    target_modality: NamedScope = "all"
    weight_by_mass: bool = True
    normalize_weights: bool = True
    timing: Literal["pre", "post"] = "post"
    phases: tuple[Phase, ...] = PREFILL_AND_TRAIN

    def __post_init__(self) -> None:
        self.phases = (self.phases,) if isinstance(self.phases, str) else tuple(self.phases)
        if self.merge_factor < 1:
            raise ConfigValidationError(f"merge_factor must be >= 1, got {self.merge_factor}.")
        self.target_modality = canonical_target_modality(self.target_modality)
        resolve_target_modalities(self.target_modality)
        _ = TokenPrune.merge(
            torch.zeros(1, dtype=torch.int64),
            num_out=1,
            position_policy=self.position_policy,
            rep_indices=torch.zeros(1, dtype=torch.int64) if self.position_policy == "anchor" else None,
        )

    def bindings(self, spec: ModelSpecProtocol) -> Sequence[SiteBinding]:
        expanded = spec.expand_sites(self.site)
        if len(expanded) != 1:
            raise ConfigValidationError(
                f"TokenMergePruner expects 1 expanded site, got {expanded} from {self.site!r}."
            )
        if spec.sites[expanded[0]].merge_unit > 1:
            raise ConfigValidationError(
                f"Site {expanded[0]!r} has merge_unit={spec.sites[expanded[0]].merge_unit}; "
                "Slice 1a Encoder sites only support group-preserving Select (bind Merge to 'projector' or 'llm.*')."
            )
        is_cont = self.position_policy == "weighted_mean"
        return (
            SiteBinding(
                site=expanded[0],
                timing=self.timing,
                phases=self.phases,
                mode="composable",
                declared_effects=(
                    ActionEffectSpec(action_kind="token_prune", continuous_positions=is_cont),
                ),
            ),
        )

    def _target_mods(self) -> tuple[ModalityCode, ...] | None:
        return resolve_target_modalities(self.target_modality)

    def _build_single_segment_merge(self, mmap: ModalityMap, dev: torch.device) -> tuple[torch.Tensor, int]:
        n = mmap.num_tokens
        if self.merge_factor == 1 or n == 0:
            valid = mmap.valid_mask
            dst = torch.where(valid, valid.to(torch.int64).cumsum(dim=0) - 1, torch.full((n,), -1, dtype=torch.int64, device=dev))
            return dst, mmap.host_valid_count

        tgt_mods = self._target_mods()
        if tgt_mods is None:
            pool_len = mmap.host_valid_count - mmap.host_protected_count
            is_pool = (~mmap.protected) & mmap.valid_mask
        else:
            pool_len_opt = mmap.count(tgt_mods, unprotected=True)
            if pool_len_opt is None:
                raise ConfigValidationError("Unprotected modality counts required for targeted zero-sync merge.")
            pool_len = pool_len_opt
            is_tgt = torch.zeros(n, dtype=torch.bool, device=dev)
            for m_enum in tgt_mods:
                is_tgt = is_tgt | (mmap.modality == int(m_enum))
            is_pool = (~mmap.protected) & mmap.valid_mask & is_tgt

        if pool_len <= 0:
            valid = mmap.valid_mask
            dst = torch.where(valid, valid.to(torch.int64).cumsum(dim=0) - 1, torch.full((n,), -1, dtype=torch.int64, device=dev))
            return dst, mmap.host_valid_count

        m = self.merge_factor
        has_exact_media_segs = (
            bool(mmap.host_media_counts)
            and mmap.host_protected_count == (mmap.host_valid_count - pool_len)
            and sum(mmap.host_media_counts) == pool_len
        )
        if has_exact_media_segs and mmap.host_media_counts is not None:
            merged_pool_out = sum((c + m - 1) // m for c in mmap.host_media_counts)
            num_out = (mmap.host_valid_count - pool_len) + merged_pool_out
            prev_pool = torch.cat([torch.zeros(1, dtype=torch.bool, device=dev), is_pool[:-1]])
            prev_sample = torch.cat([torch.full((1,), -2, dtype=torch.int64, device=dev), mmap.sample_id[:-1]])
            prev_media = torch.cat([torch.full((1,), -2, dtype=torch.int64, device=dev), mmap.media_id[:-1]])
            prev_mod = torch.cat([torch.full((1,), -1, dtype=mmap.modality.dtype, device=dev), mmap.modality[:-1]])
            seg_start = is_pool & (
                (~prev_pool)
                | (mmap.sample_id != prev_sample)
                | (mmap.media_id != prev_media)
                | (mmap.modality != prev_mod)
            )
            idx_all = torch.arange(n, device=dev, dtype=torch.int64)
            seg_anchor_running, _ = torch.cummax(torch.where(seg_start, idx_all, torch.zeros_like(idx_all)), dim=0)
            local_pool_rank = idx_all - seg_anchor_running
            new_group = mmap.valid_mask & ((~is_pool) | (local_pool_rank % m == 0))
            src_to_dst = new_group.to(torch.int64).cumsum(dim=0) - 1
            return torch.where(mmap.valid_mask, src_to_dst, torch.full_like(src_to_dst, -1)), num_out

        merged_pool_out = (pool_len + m - 1) // m
        num_out = (mmap.host_valid_count - pool_len) + merged_pool_out
        pool_rank = is_pool.to(torch.int64).cumsum(dim=0) - 1
        is_pool_head = is_pool & (pool_rank % m == 0)
        is_rep = (mmap.valid_mask & (~is_pool)) | is_pool_head
        rep_slot = is_rep.to(torch.int64).cumsum(dim=0) - 1
        grp_id = torch.where(is_pool, pool_rank // m, torch.full((n,), merged_pool_out, dtype=torch.int64, device=dev))
        grp_dst = torch.zeros(merged_pool_out + 1, dtype=torch.int64, device=dev)
        head_grp = torch.where(is_pool_head, pool_rank // m, torch.full((n,), merged_pool_out, dtype=torch.int64, device=dev))
        grp_dst.scatter_(0, head_grp, rep_slot)
        src_to_dst = torch.where(is_pool, grp_dst.gather(0, grp_id), rep_slot)
        return torch.where(mmap.valid_mask, src_to_dst, torch.full_like(src_to_dst, -1)), num_out

    @torch.no_grad()
    def _build_merge(self, ctx: SiteContext) -> TokenPrune:
        mmap = ctx.modality_map
        dev = ctx.hidden.device
        n = mmap.num_tokens
        tgt_mods = self._target_mods()
        m_cnts_out: tuple[int, ...] | None = None
        mod_tot_out: dict[Modality, int] | None = None
        s_mod_tuple: tuple[dict[Modality, int], ...] | None = None

        has_multi_mod = mmap.host_modality_counts is not None and len(mmap.host_modality_counts) > 1
        has_multi_unprot = (
            mmap.layout == "padded_3d"
            and mmap.host_unprotected_modality_counts is not None
            and sum(1 for c in mmap.host_unprotected_modality_counts.values() if c > 0) > 1
        )
        can_per_sample_pk = (
            mmap.layout == "packed_1d"
            and mmap.host_sample_valid_counts is not None
            and sum(mmap.host_sample_valid_counts) == n
            and (mmap.batch_size > 1 or has_multi_mod)
        )
        dom_hit = tgt_mods is None or mmap.any_present(tgt_mods)
        all_active_mods_targeted = (
            tgt_mods is None
            or (
                mmap.host_modality_counts is not None
                and all(m in tgt_mods for m, c in mmap.host_modality_counts.items() if c > 0)
            )
        )
        if (
            mmap.layout == "padded_3d"
            and (mmap.batch_size > 1 or mmap.has_padding or has_multi_unprot or has_multi_mod)
        ) or can_per_sample_pk:
            assert mmap.host_sample_valid_counts is not None
            is_pad_3d = mmap.layout == "padded_3d"
            sample_counts: list[int] = []
            dst_parts: list[torch.Tensor] = []
            s_mod_list: list[dict[Modality, int]] | None = [] if mmap.host_sample_modality_counts is not None else None
            running_out = 0
            in_off_b = 0
            for b, sv in enumerate(mmap.host_sample_valid_counts):
                seg_l = int(mmap.seq_len) if is_pad_3d and mmap.seq_len is not None else sv
                s_prot = mmap.host_sample_protected_counts[b] if mmap.host_sample_protected_counts is not None else 0
                s_unprot = mmap.host_sample_unprotected_modality_counts[b] if mmap.host_sample_unprotected_modality_counts is not None else None
                s_mod_b = mmap.host_sample_modality_counts[b] if mmap.host_sample_modality_counts is not None else None
                sl = slice(in_off_b, in_off_b + seg_l)
                in_off_b += seg_l
                cand_m = list(s_unprot.keys()) if (tgt_mods is None and s_unprot is not None) else [m for m in (tgt_mods or ()) if s_unprot is not None and m in s_unprot]
                act_u = [(m, s_unprot[m]) for m in cand_m if s_unprot is not None and s_unprot.get(m, 0) > 0]
                if len(act_u) > 1 and self.merge_factor > 1:
                    # Merge per active target modality inside sample `b` so cross-modality tokens never blend and counts stay exact.
                    valid_b = mmap.valid_mask[sl]
                    mod_b = mmap.modality[sl]
                    unp_b = valid_b & (~mmap.protected[sl])
                    is_tgt_b = torch.zeros(seg_l, dtype=torch.bool, device=dev)
                    new_grp_b = valid_b.clone()
                    nm_b = dict(s_mod_b) if s_mod_b is not None else None
                    out_b = sv
                    for m_enum, u_cnt in act_u:
                        is_m = unp_b & (mod_b == int(m_enum))
                        is_tgt_b = is_tgt_b | is_m
                        m_rank = is_m.to(torch.int64).cumsum(dim=0) - 1
                        new_grp_b = new_grp_b & ((~is_m) | (m_rank % self.merge_factor == 0))
                        out_u = (u_cnt + self.merge_factor - 1) // self.merge_factor
                        out_b -= (u_cnt - out_u)
                        if nm_b is not None:
                            nm_b[m_enum] = max(0, nm_b.get(m_enum, 0) - (u_cnt - out_u))
                    rep_slot_b = new_grp_b.to(torch.int64).cumsum(dim=0) - 1
                    # Map each non-head token in `is_m` to its group head's `rep_slot_b`.
                    dst_b = rep_slot_b.clone()
                    for m_enum, u_cnt in act_u:
                        is_m = unp_b & (mod_b == int(m_enum))
                        m_out_u = (u_cnt + self.merge_factor - 1) // self.merge_factor
                        m_rank = is_m.to(torch.int64).cumsum(dim=0) - 1
                        is_m_head = is_m & (m_rank % self.merge_factor == 0)
                        grp_dst = torch.zeros(m_out_u + 1, dtype=torch.int64, device=dev)
                        grp_dst.scatter_(0, torch.where(is_m_head, m_rank // self.merge_factor, torch.full((seg_l,), m_out_u, dtype=torch.int64, device=dev)), rep_slot_b)
                        dst_b = torch.where(is_m, grp_dst.gather(0, torch.where(is_m, m_rank // self.merge_factor, torch.full((seg_l,), m_out_u, dtype=torch.int64, device=dev))), dst_b)
                    dst_b = torch.where(valid_b, dst_b, torch.full_like(dst_b, -1))
                    if s_mod_list is not None and nm_b is not None:
                        s_mod_list.append(nm_b)
                else:
                    sub_map = ModalityMap(
                        domain=mmap.domain, version=mmap.version, layout="packed_1d", batch_size=1, seq_len=None,
                        sample_id=mmap.sample_id[sl], media_id=mmap.media_id[sl], chunk_id=mmap.chunk_id[sl],
                        modality=mmap.modality[sl], valid_mask=mmap.valid_mask[sl], protected=mmap.protected[sl],
                        native_coords=mmap.native_coords[:, sl], mass=mmap.mass[sl],
                        host_valid_count=sv, host_protected_count=s_prot,
                        host_modality_counts=s_mod_b, host_unprotected_modality_counts=s_unprot,
                        host_media_counts=mmap.host_media_counts if mmap.batch_size == 1 else None,
                    )
                    dst_b, out_b = self._build_single_segment_merge(sub_map, dev)
                    if s_mod_list is not None and s_mod_b is not None:
                        nm_b = dict(s_mod_b)
                        if len(act_u) == 1 and sv > out_b:
                            nm_b[act_u[0][0]] = max(0, nm_b.get(act_u[0][0], 0) - (sv - out_b))
                        s_mod_list.append(nm_b)
                dst_parts.append(torch.where(dst_b >= 0, dst_b + running_out, dst_b))
                sample_counts.append(out_b)
                running_out += out_b
            src_to_dst = torch.cat(dst_parts, dim=0)
            num_out = running_out
            sc_tuple: tuple[int, ...] | None = tuple(sample_counts)
            if s_mod_list is not None and len(s_mod_list) == mmap.batch_size:
                s_mod_tuple = tuple(s_mod_list)
                mod_tot_out = {m: sum(d.get(m, 0) for d in s_mod_list) for m in {k for d in s_mod_list for k in d}}
        elif (
            mmap.layout == "packed_1d"
            and mmap.host_media_counts is not None
            and len(mmap.host_media_counts) > 1
            and sum(mmap.host_media_counts) == n
            and (mmap.host_protected_count == 0 or mmap.host_media_protected_counts is not None)
            and (
                not dom_hit
                or (
                    all_active_mods_targeted
                    and mmap.host_modality_counts is not None
                    and len([m for m, c in mmap.host_modality_counts.items() if c > 0]) == 1
                )
            )
        ):
            if not dom_hit:
                src_to_dst = torch.arange(n, device=dev, dtype=torch.int64)
                num_out = n
                m_cnts_out = mmap.host_media_counts
                mod_tot_out = dict(mmap.host_modality_counts) if mmap.host_modality_counts is not None else None
            else:
                dst_m_parts: list[torch.Tensor] = []
                m_out_list: list[int] = []
                in_off, out_off = 0, 0
                active_mods_m = [m for m, c in (mmap.host_modality_counts or {}).items() if c > 0]
                only_mod = active_mods_m[0] if active_mods_m else Modality.VISION
                for m_idx, m_cnt in enumerate(mmap.host_media_counts):
                    m_prot = mmap.host_media_protected_counts[m_idx] if mmap.host_media_protected_counts is not None else 0
                    sl = slice(in_off, in_off + m_cnt)
                    sub_m = ModalityMap(
                        domain=mmap.domain, version=mmap.version, layout="packed_1d", batch_size=1, seq_len=None,
                        sample_id=mmap.sample_id[sl], media_id=mmap.media_id[sl], chunk_id=mmap.chunk_id[sl],
                        modality=mmap.modality[sl], valid_mask=mmap.valid_mask[sl], protected=mmap.protected[sl],
                        native_coords=mmap.native_coords[:, sl], mass=mmap.mass[sl],
                        host_valid_count=m_cnt, host_protected_count=m_prot,
                        host_modality_counts={only_mod: m_cnt}, host_unprotected_modality_counts={only_mod: max(0, m_cnt - m_prot)},
                    )
                    d_m, o_m = self._build_single_segment_merge(sub_m, dev)
                    dst_m_parts.append(torch.where(d_m >= 0, d_m + out_off, d_m))
                    m_out_list.append(o_m)
                    in_off += m_cnt
                    out_off += o_m
                src_to_dst = torch.cat(dst_m_parts, dim=0)
                num_out = out_off
                m_cnts_out = tuple(m_out_list)
                mod_tot_out = {only_mod: out_off}
            sc_tuple = None
        else:
            src_to_dst, num_out = self._build_single_segment_merge(mmap, dev)
            sc_tuple = None
            if has_multi_mod and mmap.host_modality_counts is not None:
                u_fb = mmap.host_unprotected_modality_counts if mmap.host_unprotected_modality_counts is not None else (mmap.host_modality_counts if mmap.host_protected_count == 0 else None)
                if u_fb is not None:
                    cand_fb = list(u_fb.keys()) if tgt_mods is None else [m for m in tgt_mods if m in u_fb]
                    act_fb = [m for m in cand_fb if u_fb.get(m, 0) > 0]
                    drop_fb = max(0, mmap.host_valid_count - num_out)
                    if drop_fb == 0:
                        mod_tot_out = dict(mmap.host_modality_counts)
                    elif len(act_fb) == 1:
                        mod_tot_out = dict(mmap.host_modality_counts)
                        mod_tot_out[act_fb[0]] = max(0, mod_tot_out.get(act_fb[0], 0) - drop_fb)

        valid = src_to_dst >= 0
        safe_dst = torch.where(valid, src_to_dst, torch.full_like(src_to_dst, num_out))
        raw_w = mmap.mass if self.weight_by_mass else torch.ones_like(mmap.mass)
        raw_w = torch.where(valid, raw_w.to(torch.float32), torch.zeros_like(raw_w, dtype=torch.float32))
        if self.normalize_weights:
            w_sum = torch.zeros(num_out + 1, dtype=torch.float32, device=dev)
            w_sum.scatter_add_(0, safe_dst, raw_w)
            eff_w = torch.where(valid, raw_w / w_sum.gather(0, safe_dst).clamp(min=1e-12), torch.zeros_like(raw_w))
        else:
            eff_w = raw_w

        reps = None
        if self.position_policy == "anchor":
            src_pos = torch.arange(n, device=dev, dtype=torch.int64)
            rep_buf = torch.full((num_out + 1,), n, dtype=torch.int64, device=dev)
            rep_buf.scatter_reduce_(
                0,
                safe_dst,
                torch.where(valid, src_pos, torch.full_like(src_pos, n)),
                reduce="amin",
                include_self=True,
            )
            reps = rep_buf[:num_out].clamp(max=max(0, n - 1))

        return TokenPrune.merge(
            src_to_dst,
            eff_w,
            num_out=num_out,
            position_policy=self.position_policy,
            rep_indices=reps,
            normalize_weights=self.normalize_weights,
            sample_counts=sc_tuple,
            media_counts=m_cnts_out,
            modality_counts=mod_tot_out,
            sample_modality_counts=s_mod_tuple,
        )

    def on_pre_site(self, ctx: SiteContext) -> Action | None:
        if self.timing == "pre":
            return self._build_merge(ctx)
        return None

    def on_post_site(self, ctx: SiteContext) -> Action | None:
        if self.timing == "post":
            return self._build_merge(ctx)
        return None


__all__ = [
    "TokenMergePruner",
    "TokenSelectPruner",
]
