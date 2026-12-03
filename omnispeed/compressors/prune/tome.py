# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Zero-sync Bipartite Soft Matching (`ToMe`) compressor with paired `Restore`.

Layer L3 (`omnispeed.compressors`): depends ONLY on `omnispeed.core`, `torch`, and stdlib.
Provenance: Clean-slate zero-sync reimplementation of Token Merging (Bolya et al., ICLR 2023)
with OmniSpeed temporary-bubble `Restore` pairing (Apache-2.0).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Sequence

import torch

from omnispeed.compressors.functional.merging import _bipartite_pairs
from omnispeed.core.compressor import Compressor, SiteBinding
from omnispeed.core.layout import Modality, ModalityMap
from omnispeed.core.modality import NamedScope, canonical_target_modality, resolve_target_modalities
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
class ToMePruner(Compressor):
    """Bipartite cosine-similarity `TokenPrune(merge)` optionally paired with `TokenPrune(restore)`."""

    merge_site: str
    restore_site: str | None = "projector"
    r: int | None = None
    keep_ratio: float | None = 0.5
    target_modality: NamedScope = "multimodal"
    position_policy: str = "anchor"
    weight_by_mass: bool = True
    merge_timing: Literal["pre", "post"] = "post"
    restore_timing: Literal["pre", "post"] = "pre"
    phases: tuple[Phase, ...] = PREFILL_AND_TRAIN
    _resolved_merge_site: str = field(default="", init=False, repr=False, compare=False)
    _resolved_restore_site: str | None = field(default=None, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.phases = (self.phases,) if isinstance(self.phases, str) else tuple(self.phases)
        if self.r is not None and self.r < 0:
            raise ConfigValidationError(f"ToMe r must be >= 0, got {self.r}.")
        if self.r is None and (self.keep_ratio is None or not 0.0 < self.keep_ratio <= 1.0):
            raise ConfigValidationError(f"ToMe keep_ratio must be in (0, 1], got {self.keep_ratio}.")
        self.target_modality = canonical_target_modality(self.target_modality)
        resolve_target_modalities(self.target_modality)
        _ = TokenPrune.merge(
            torch.zeros(1, dtype=torch.int64),
            num_out=1,
            position_policy=self.position_policy,
            rep_indices=torch.zeros(1, dtype=torch.int64) if self.position_policy == "anchor" else None,
        )
        self._resolved_merge_site = self.merge_site
        self._resolved_restore_site = self.restore_site if (self.restore_site and self.restore_site.strip()) else None

    def bindings(self, spec: ModelSpecProtocol) -> Sequence[SiteBinding]:
        m_sites = spec.expand_sites(self.merge_site)
        if len(m_sites) != 1:
            raise ConfigValidationError(f"ToMePruner.merge_site must expand to 1 site, got {m_sites}.")
        m_site = m_sites[0]

        has_restore = self.restore_site is not None and bool(self.restore_site.strip())
        if spec.sites[m_site].merge_unit > 1 and not has_restore:
            raise ConfigValidationError(
                f"ToMe on {m_site!r} (merge_unit={spec.sites[m_site].merge_unit}) requires a paired `restore_site` "
                "(e.g. restore_site='projector', restore_timing='pre') so spatial PatchMerger receives an intact grid."
            )

        out = [
            SiteBinding(
                site=m_site,
                timing=self.merge_timing,
                phases=self.phases,
                mode="composable",
                declared_effects=(
                    ActionEffectSpec(
                        action_kind="token_prune",
                        continuous_positions=(self.position_policy == "weighted_mean"),
                        is_temporary_merge=has_restore,
                    ),
                ),
            )
        ]
        resolved_restore: str | None = None
        if has_restore:
            assert self.restore_site is not None
            r_sites = spec.expand_sites(self.restore_site)
            if len(r_sites) != 1:
                raise ConfigValidationError(f"ToMePruner.restore_site must expand to 1 site, got {r_sites}.")
            resolved_restore = r_sites[0]
            out.append(
                SiteBinding(
                    site=resolved_restore,
                    timing=self.restore_timing,
                    phases=self.phases,
                    mode="composable",
                    declared_effects=(
                        ActionEffectSpec(action_kind="token_prune", is_restore=True, restore_from_site=m_site),
                    ),
                )
            )
        self._resolved_merge_site = m_site
        self._resolved_restore_site = resolved_restore
        return tuple(out)

    def _pool_count_for(self, total_valid: int, prot_cnt: int, unprot_mods: dict[Modality, int] | None) -> int:
        mods = resolve_target_modalities(self.target_modality)
        if mods is None:
            return max(0, total_valid - prot_cnt)
        if unprot_mods is None:
            raise ConfigValidationError("ModalityMap unprotected modality counts required for ToMe.")
        return sum(unprot_mods.get(m, 0) for m in mods)

    def _max_merges_from_buckets(self, pool_len: int, bucket_counts: tuple[int, ...] | None) -> int:
        if pool_len < 2:
            return 0
        if bucket_counts is not None and sum(bucket_counts) == pool_len:
            return sum(c // 2 for c in bucket_counts)
        return pool_len // 2

    def _drop_count_for_pool(self, pool_len: int, bucket_counts: tuple[int, ...] | None = None) -> int:
        max_merges = self._max_merges_from_buckets(pool_len, bucket_counts)
        if max_merges <= 0:
            return 0
        if self.r is not None:
            return min(max_merges, int(self.r))
        assert self.keep_ratio is not None
        target_keep = max(1, int(round(pool_len * self.keep_ratio)))
        return min(max_merges, max(0, pool_len - target_keep))

    def _select_bipartite_pairs(
        self,
        h_flat: torch.Tensor,
        mmap: ModalityMap,
        seg_mask: torch.Tensor,
        pool_len: int,
        r_drop: int,
        n_a_host: int | None = None,
        req_state: object | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        cand_idx = torch.argsort((~seg_mask).to(torch.uint8), stable=True)[:pool_len]
        buckets = torch.stack((mmap.sample_id, mmap.media_id, mmap.chunk_id, mmap.modality), dim=-1)
        n_a = max(r_drop, n_a_host if n_a_host is not None else pool_len // 2)
        merged_a_global, target_b_global, can_merge = _bipartite_pairs(
            h_flat, cand_idx, seg_mask, buckets, r_drop, n_a, max(1, pool_len - n_a)
        )
        ok_all = can_merge.all()
        if req_state is not None and hasattr(req_state, "defer_check"):
            req_state.defer_check(
                ok_all,
                "ToMePruner requested more merges than intra-bucket pairs (populate host_bucket_counts / host_media_counts).",
            )
        elif torch.compiler.is_compiling():
            torch._assert_async(ok_all)
        elif not ok_all.is_cuda and not bool(ok_all):  # check_public: allow-cold-sync
            raise ConfigValidationError(
                "ToMePruner requested more merges than available intra-bucket pairs; pass host_bucket_counts / host_media_counts."
            )
        return merged_a_global, target_b_global, can_merge

    def _compact_merged_pairs(
        self,
        n: int,
        mmap: ModalityMap,
        merged_a_global: torch.Tensor,
        target_b_global: torch.Tensor,
        can_merge: torch.Tensor,
        r_drop: int,
        dev: torch.device,
    ) -> tuple[torch.Tensor, int, torch.Tensor]:
        out_cnt = mmap.host_valid_count - max(0, r_drop)
        is_merged_away = torch.zeros(n, dtype=torch.bool, device=dev)
        is_merged_away.scatter_(0, merged_a_global, can_merge)
        is_surv = mmap.valid_mask & (~is_merged_away)
        # No `.clamp(max=out_cnt - 1)`: surviving tokens get unique ascending slots `0..out_cnt-1` (sentinel `out_cnt` guards invalid CUDA input).
        surv_slot = (is_surv.to(torch.int64).cumsum(dim=0) - 1).clamp(min=0, max=out_cnt)
        partner_slot = surv_slot.index_select(0, target_b_global)
        src_to_dst = torch.where(mmap.valid_mask, surv_slot, torch.full((n,), -1, dtype=torch.int64, device=dev))
        eff_dst = torch.where(can_merge, partner_slot, surv_slot.index_select(0, merged_a_global))
        src_to_dst.scatter_(0, merged_a_global, eff_dst)
        surv_proto = torch.argsort((~is_surv).to(torch.uint8), stable=True)[:out_cnt]
        return src_to_dst, out_cnt, surv_proto

    def _bipartite_segment_merge(
        self,
        h_flat: torch.Tensor,
        mmap: ModalityMap,
        seg_mask: torch.Tensor,
        pool_len: int,
        r_drop: int,
        n_a_host: int | None = None,
        req_state: object | None = None,
    ) -> tuple[torch.Tensor, int, torch.Tensor]:
        """Compute `(src_to_dst, num_out, surv_proto)` using within-bucket local-parity bipartite matching."""
        dev = h_flat.device
        n = int(h_flat.shape[0])
        if r_drop <= 0 or pool_len < 2:
            valid = mmap.valid_mask
            dst = torch.where(valid, valid.to(torch.int64).cumsum(dim=0) - 1, torch.full((n,), -1, dtype=torch.int64, device=dev))
            proto = torch.argsort((~valid).to(torch.uint8), stable=True)[: mmap.host_valid_count]
            return dst, int(mmap.host_valid_count), proto
        merged_a, target_b, can_merge = self._select_bipartite_pairs(
            h_flat, mmap, seg_mask, pool_len, r_drop, n_a_host, req_state
        )
        return self._compact_merged_pairs(n, mmap, merged_a, target_b, can_merge, r_drop, dev)

    def _infer_buckets(self, mmap: ModalityMap, pool_len: int, sample_idx: int | None = None) -> tuple[int, ...] | None:
        if sample_idx is not None and mmap.host_sample_bucket_counts is not None:
            sb = mmap.host_sample_bucket_counts[sample_idx]
            if sum(sb) == pool_len:
                return sb
        if sample_idx is None and mmap.host_bucket_counts is not None and sum(mmap.host_bucket_counts) == pool_len:
            return mmap.host_bucket_counts
        if (sample_idx is None or mmap.batch_size == 1) and mmap.host_media_counts is not None:
            if mmap.host_media_protected_counts is not None and len(mmap.host_media_protected_counts) == len(mmap.host_media_counts):
                adj = tuple(max(0, c - p) for c, p in zip(mmap.host_media_counts, mmap.host_media_protected_counts))
                if sum(adj) == pool_len:
                    return adj
            if sum(mmap.host_media_counts) == pool_len:
                return mmap.host_media_counts
        return None

    @torch.no_grad()
    def _build_merge_action(self, ctx: SiteContext) -> Action | None:
        mmap = ctx.modality_map
        h_flat = ctx.hidden.reshape(-1, ctx.hidden.shape[-1])
        dev = h_flat.device
        n = mmap.num_tokens
        req_st = ctx

        tgt_mods = resolve_target_modalities(self.target_modality)
        if tgt_mods is None:
            is_tgt = torch.ones(n, dtype=torch.bool, device=dev)
        else:
            is_tgt = torch.zeros(n, dtype=torch.bool, device=dev)
            for m_enum in tgt_mods:
                is_tgt = is_tgt | (mmap.modality == int(m_enum))
        seg_mask = mmap.valid_mask & (~mmap.protected) & is_tgt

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

        if (
            mmap.layout == "padded_3d"
            and (mmap.batch_size > 1 or mmap.has_padding or has_multi_unprot or has_multi_mod)
        ) or can_per_sample_pk:
            assert mmap.host_sample_valid_counts is not None
            is_pad_3d = mmap.layout == "padded_3d"
            sample_counts: list[int] = []
            dst_parts: list[torch.Tensor] = []
            proto_parts: list[torch.Tensor] = []
            s_mod_list: list[dict[Modality, int]] | None = [] if mmap.host_sample_modality_counts is not None else None
            running_out = 0
            in_off_b = 0
            for b, sv in enumerate(mmap.host_sample_valid_counts):
                seg_l = int(mmap.seq_len) if is_pad_3d and mmap.seq_len is not None else sv
                s_prot = mmap.host_sample_protected_counts[b] if mmap.host_sample_protected_counts is not None else 0
                s_unprot = dict(mmap.host_sample_unprotected_modality_counts[b]) if mmap.host_sample_unprotected_modality_counts is not None else None
                s_mod_b = dict(mmap.host_sample_modality_counts[b]) if mmap.host_sample_modality_counts is not None else None
                pool_b = self._pool_count_for(sv, s_prot, s_unprot)
                bkts_b = self._infer_buckets(mmap, pool_b, sample_idx=b)
                r_b = self._drop_count_for_pool(pool_b, bkts_b)
                n_a_b = self._max_merges_from_buckets(pool_b, bkts_b)
                sl = slice(in_off_b, in_off_b + seg_l)
                sub_map = ModalityMap(
                    domain=mmap.domain, version=mmap.version, layout="packed_1d", batch_size=1, seq_len=None,
                    sample_id=mmap.sample_id[sl], media_id=mmap.media_id[sl], chunk_id=mmap.chunk_id[sl],
                    modality=mmap.modality[sl], valid_mask=mmap.valid_mask[sl], protected=mmap.protected[sl],
                    native_coords=mmap.native_coords[:, sl], mass=mmap.mass[sl],
                    host_valid_count=sv, host_protected_count=s_prot,
                )
                cand_m = list(s_unprot.keys()) if (tgt_mods is None and s_unprot is not None) else [m for m in (tgt_mods or ()) if s_unprot is not None and m in s_unprot]
                act_u = [(m, s_unprot[m]) for m in cand_m if s_unprot is not None and s_unprot.get(m, 0) > 0]
                if len(act_u) > 1 and r_b > 0:
                    caps = [u_c // 2 for _, u_c in act_u]
                    tot_cap = sum(caps)
                    eff_r_tot = min(r_b, tot_cap)
                    quotas = [0] * len(act_u)
                    if eff_r_tot > 0 and tot_cap > 0:
                        rems: list[tuple[float, int]] = []
                        assigned = 0
                        for idx_u, cap_u in enumerate(caps):
                            exact = eff_r_tot * (cap_u / tot_cap)
                            q_u = min(cap_u, int(exact))
                            quotas[idx_u] = q_u
                            assigned += q_u
                            rems.append((exact - q_u, idx_u))
                        for _, idx_u in sorted(rems, reverse=True):
                            if assigned >= eff_r_tot:
                                break
                            if quotas[idx_u] < caps[idx_u]:
                                quotas[idx_u] += 1
                                assigned += 1
                    ma_parts: list[torch.Tensor] = []
                    tb_parts: list[torch.Tensor] = []
                    cm_parts: list[torch.Tensor] = []
                    tot_dropped = 0
                    for (m_e, u_c), q_u in zip(act_u, quotas):
                        if q_u <= 0:
                            continue
                        seg_m = seg_mask[sl] & (sub_map.modality == int(m_e))
                        ma_m, tb_m, cm_m = self._select_bipartite_pairs(
                            h_flat[sl], sub_map, seg_m, u_c, q_u, u_c // 2, req_st
                        )
                        ma_parts.append(ma_m)
                        tb_parts.append(tb_m)
                        cm_parts.append(cm_m)
                        tot_dropped += q_u
                        if s_mod_b is not None:
                            s_mod_b[m_e] = max(0, s_mod_b.get(m_e, 0) - q_u)
                    if ma_parts:
                        dst_b, out_b, pr_b = self._compact_merged_pairs(
                            seg_l, sub_map, torch.cat(ma_parts, dim=0), torch.cat(tb_parts, dim=0), torch.cat(cm_parts, dim=0), tot_dropped, dev
                        )
                    else:
                        dst_b, out_b, pr_b = self._bipartite_segment_merge(h_flat[sl], sub_map, seg_mask[sl], pool_b, 0, 0, req_st)
                else:
                    if len(act_u) == 1 and s_mod_b is not None and r_b > 0:
                        s_mod_b[act_u[0][0]] = max(0, s_mod_b.get(act_u[0][0], 0) - r_b)
                    dst_b, out_b, pr_b = self._bipartite_segment_merge(h_flat[sl], sub_map, seg_mask[sl], pool_b, r_b, n_a_b, req_st)
                if s_mod_list is not None and s_mod_b is not None:
                    s_mod_list.append(s_mod_b)
                dst_parts.append(torch.where(dst_b >= 0, dst_b + running_out, dst_b))
                proto_parts.append(pr_b + in_off_b)
                in_off_b += seg_l
                sample_counts.append(out_b)
                running_out += out_b
            src_to_dst = torch.cat(dst_parts, dim=0)
            surv_proto = torch.cat(proto_parts, dim=0)
            num_out = running_out
            sc_tuple: tuple[int, ...] | None = tuple(sample_counts)
            if s_mod_list is not None and len(s_mod_list) == mmap.batch_size:
                s_mod_tuple = tuple(s_mod_list)
                mod_tot_out = {m: sum(d.get(m, 0) for d in s_mod_list) for m in {k for d in s_mod_list for k in d}}
        else:
            unprot_d = dict(mmap.host_unprotected_modality_counts) if mmap.host_unprotected_modality_counts is not None else None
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
            if (
                mmap.layout == "packed_1d"
                and mmap.host_media_counts is not None
                and len(mmap.host_media_counts) > 1
                and sum(mmap.host_media_counts) == mmap.num_tokens
                and (mmap.host_protected_count == 0 or mmap.host_media_protected_counts is not None)
                and ((all_active_mods_targeted and len(active_mods_m) <= 1) or not dom_hit)
            ):
                if not dom_hit:
                    src_to_dst = torch.arange(n, device=dev, dtype=torch.int64)
                    surv_proto = src_to_dst
                    num_out = n
                    m_cnts_out = mmap.host_media_counts
                    mod_tot_out = dict(mmap.host_modality_counts) if mmap.host_modality_counts is not None else None
                else:
                    dst_m_parts: list[torch.Tensor] = []
                    pr_m_parts: list[torch.Tensor] = []
                    m_out_list: list[int] = []
                    in_off, out_off = 0, 0
                    for m_idx, m_cnt in enumerate(mmap.host_media_counts):
                        m_prot = mmap.host_media_protected_counts[m_idx] if mmap.host_media_protected_counts is not None else 0
                        pool_m = max(0, m_cnt - m_prot)
                        sl = slice(in_off, in_off + m_cnt)
                        sub_m = ModalityMap(
                            domain=mmap.domain, version=mmap.version, layout="packed_1d", batch_size=1, seq_len=None,
                            sample_id=mmap.sample_id[sl], media_id=mmap.media_id[sl], chunk_id=mmap.chunk_id[sl],
                            modality=mmap.modality[sl], valid_mask=mmap.valid_mask[sl], protected=mmap.protected[sl],
                            native_coords=mmap.native_coords[:, sl], mass=mmap.mass[sl],
                            host_valid_count=m_cnt, host_protected_count=m_prot,
                        )
                        bkts_m = mmap.host_sample_bucket_counts[m_idx] if (mmap.host_sample_bucket_counts is not None and len(mmap.host_sample_bucket_counts) == len(mmap.host_media_counts) and sum(mmap.host_sample_bucket_counts[m_idx]) == pool_m) else (pool_m,)
                        r_m = self._drop_count_for_pool(pool_m, bkts_m)
                        n_a_m = self._max_merges_from_buckets(pool_m, bkts_m)
                        d_m, o_m, p_m = self._bipartite_segment_merge(h_flat[sl], sub_m, seg_mask[sl], pool_m, r_m, n_a_m, req_st)
                        dst_m_parts.append(torch.where(d_m >= 0, d_m + out_off, d_m))
                        pr_m_parts.append(p_m + in_off)
                        m_out_list.append(o_m)
                        in_off += m_cnt
                        out_off += o_m
                    src_to_dst = torch.cat(dst_m_parts, dim=0)
                    surv_proto = torch.cat(pr_m_parts, dim=0)
                    num_out = out_off
                    m_cnts_out = tuple(m_out_list)
                    if len(active_mods_m) == 1:
                        mod_tot_out = {active_mods_m[0]: out_off}
            else:
                pool_len = self._pool_count_for(mmap.host_valid_count, mmap.host_protected_count, unprot_d)
                bkts = self._infer_buckets(mmap, pool_len)
                r_drop = self._drop_count_for_pool(pool_len, bkts)
                n_a = self._max_merges_from_buckets(pool_len, bkts)
                src_to_dst, num_out, surv_proto = self._bipartite_segment_merge(h_flat, mmap, seg_mask, pool_len, r_drop, n_a, req_st)
                if has_multi_mod and mmap.host_modality_counts is not None:
                    u_fb = unprot_d if unprot_d is not None else (mmap.host_modality_counts if mmap.host_protected_count == 0 else None)
                    if u_fb is not None:
                        cand_fb = list(u_fb.keys()) if tgt_mods is None else [m for m in tgt_mods if m in u_fb]
                        act_fb = [m for m in cand_fb if u_fb.get(m, 0) > 0]
                        drop_fb = max(0, mmap.host_valid_count - num_out)
                        if drop_fb == 0:
                            mod_tot_out = dict(mmap.host_modality_counts)
                        elif len(act_fb) == 1:
                            mod_tot_out = dict(mmap.host_modality_counts)
                            mod_tot_out[act_fb[0]] = max(0, mod_tot_out.get(act_fb[0], 0) - drop_fb)
            sc_tuple = None

        weights = mmap.mass.to(torch.float32) if self.weight_by_mass else torch.ones(n, dtype=torch.float32, device=dev)
        reps = surv_proto if self.position_policy == "anchor" else None

        return TokenPrune.merge(
            src_to_dst, weights, num_out=num_out, position_policy=self.position_policy,
            rep_indices=reps, sample_counts=sc_tuple, media_counts=m_cnts_out if sc_tuple is None else None,
            modality_counts=mod_tot_out, sample_modality_counts=s_mod_tuple,
        )

    def _dispatch(self, ctx: SiteContext, timing: str) -> Action | None:
        if ctx.site == self._resolved_restore_site and timing == self.restore_timing:
            return TokenPrune.restore(self._resolved_merge_site)
        if ctx.site == self._resolved_merge_site and timing == self.merge_timing:
            return self._build_merge_action(ctx)
        return None

    def on_pre_site(self, ctx: SiteContext) -> Action | None:
        return self._dispatch(ctx, "pre")

    def on_post_site(self, ctx: SiteContext) -> Action | None:
        return self._dispatch(ctx, "post")


__all__ = ["ToMePruner"]
