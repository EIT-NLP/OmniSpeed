# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Zero-sync vectorized `Bifocal` cross-stage visual token compressor.

Layer L3 (`omnispeed.compressors`): depends ONLY on `omnispeed.core`, `torch`, and stdlib.
Provenance: Original research implementation by the OmniSpeed authors (Apache-2.0).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Literal, Sequence

import torch
from torch.nn import functional as F

from omnispeed.compressors.functional.selection import submodular_coverage_select
from omnispeed.core.compressor import Compressor, SiteBinding
from omnispeed.core.state import RequestContext, SiteContext
from omnispeed.core.types import (
    Action,
    ActionEffectSpec,
    ConfigValidationError,
    ModelSpecProtocol,
    PREFILL_AND_TRAIN,
    Phase,
    SignalKey,
    TokenPrune,
    VIT_ATTN_MASS,
    VIT_ATTN_NODIAG,
    VIT_ATTN_VMASS,
)

_METRIC_TO_SIGNAL: dict[str, SignalKey[torch.Tensor]] = {
    "mass": VIT_ATTN_MASS,
    "vmass": VIT_ATTN_VMASS,
    "nodiag": VIT_ATTN_NODIAG,
}


def _block_of(flat_idx: torch.Tensor, width: int, block: int) -> torch.Tensor:
    wb = (width + block - 1) // block
    return (flat_idx // width // block) * wb + (flat_idx % width // block)


def _det_bin_sum(bin_idx: torch.Tensor, values: torch.Tensor, num_bins: int) -> torch.Tensor:
    """Deterministic zero-sync bin reduction avoiding CUDA `atomicAdd` rounding jitter on small grids."""
    if num_bins <= 1024 and num_bins * int(values.shape[0]) <= 262_144:
        bins = torch.arange(num_bins, device=values.device, dtype=bin_idx.dtype).unsqueeze(1)
        return (bin_idx.unsqueeze(0) == bins).to(values.dtype) @ values
    return torch.zeros(num_bins, dtype=values.dtype, device=values.device).index_add_(0, bin_idx, values)


def _smooth_2d(maps: torch.Tensor, height: int, width: int) -> torch.Tensor:
    n = int(maps.shape[0])
    return F.avg_pool2d(maps.view(n, 1, height, width), 3, stride=1, padding=1, count_include_pad=True).view(
        n, height * width
    )


def _ols_resid(y: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    xc = x - x.mean(dim=1, keepdim=True)
    yc = y - y.mean(dim=1, keepdim=True)
    denom = xc.pow(2).sum(dim=1, keepdim=True)
    beta = torch.where(denom > 1e-12, (xc * yc).sum(dim=1, keepdim=True) / denom, torch.zeros_like(denom))
    return yc - beta * xc


@dataclass
class BifocalPruner(Compressor):
    """Cross-stage `Bifocal` Stage-1 visual token compressor (`on_request_start` + ViT `read_only` + `Projector`)."""

    s1_frac: float = 0.25
    block: int | str = "auto"
    coarse_frac: float = 0.29
    k_frac: float = 0.75
    clsr: str = "1"
    no_query: bool = False
    respool: bool = True
    respool_pos: bool = False
    metric: Literal["vit_attn", "norm", "uniform"] = "vit_attn"
    metric_agg: Literal["mass", "vmass", "nodiag"] = "mass"
    vit_block: int = -1
    rank_map: str = ""
    rank_mix: float = 0.0
    nrm_sign: int = 1
    sink_clamp: float = 0.0
    s1_merge: str = ""
    s1_mu: float = 1.0
    phases: tuple[Phase, ...] = PREFILL_AND_TRAIN

    def __post_init__(self) -> None:
        self.phases = (self.phases,) if isinstance(self.phases, str) else tuple(self.phases)
        if not 0.0 < self.s1_frac < 1.0:
            raise ConfigValidationError(f"Bifocal s1_frac={self.s1_frac} must be in (0, 1).")
        if not 0.0 < self.coarse_frac < 1.0:
            raise ConfigValidationError(f"Bifocal coarse_frac={self.coarse_frac} must be in (0, 1).")
        if not 0.0 <= self.k_frac < 1.0:
            raise ConfigValidationError(f"Bifocal k_frac={self.k_frac} must be in [0, 1).")
        if self.metric not in ("vit_attn", "norm", "uniform"):
            raise ConfigValidationError(f"Unsupported Bifocal metric={self.metric!r}.")
        if self.metric_agg not in ("mass", "vmass", "nodiag"):
            raise ConfigValidationError(f"Unsupported Bifocal metric_agg={self.metric_agg!r}.")
        if self.rank_map not in ("", "norm", "mass", "vmass", "nodiag"):
            raise ConfigValidationError(f"Unsupported Bifocal rank_map={self.rank_map!r}.")
        if not 0.0 <= self.sink_clamp < 1.0:
            raise ConfigValidationError(f"Bifocal sink_clamp={self.sink_clamp} must be in [0, 1).")
        if self.clsr not in ("0", "1", "nrm", "ols"):
            raise ConfigValidationError(f"Unsupported Bifocal clsr={self.clsr!r}.")
        if self.s1_merge not in ("", "near"):
            raise ConfigValidationError(f"Unsupported Bifocal s1_merge={self.s1_merge!r}.")
        if isinstance(self.block, str) and self.block != "auto":
            self.block = int(self.block)
        if isinstance(self.block, int) and self.block < 2:
            raise ConfigValidationError(f"Bifocal block={self.block} must be >= 2 or 'auto'.")

    def _block_for(self, height: int, width: int, nt: int) -> int:
        if self.block != "auto":
            return int(self.block)
        return min(
            range(2, max(2, max(height, width)) + 1),
            key=lambda b: (abs(math.ceil(height / b) * math.ceil(width / b) / nt - self.coarse_frac), b),
        )

    def _budget(self, num_tokens: int, height: int, width: int) -> tuple[int, int, int, int] | None:
        nt = int(round(num_tokens * self.s1_frac))
        if nt < 1:
            return None
        blk = self._block_for(height, width, nt)
        coarse_cnt = math.ceil(height / blk) * math.ceil(width / blk)
        n_fine = nt - coarse_cnt
        if n_fine < 2 or nt >= num_tokens:
            return None
        k = min(int(round(n_fine * self.k_frac)), n_fine - 1)
        return nt, coarse_cnt, n_fine, k

    def bindings(self, spec: ModelSpecProtocol) -> Sequence[SiteBinding]:
        out: list[SiteBinding] = []
        need_vit = self.metric == "vit_attn" or self.rank_map in _METRIC_TO_SIGNAL
        if "vision" in spec.components and need_vit:
            vit_site = spec.expand_sites(f"vision.layer[{self.vit_block}].block")[0]
            sigs: list[SignalKey[torch.Tensor]] = []
            if self.metric == "vit_attn":
                sigs.append(_METRIC_TO_SIGNAL[self.metric_agg])
            if self.rank_map in _METRIC_TO_SIGNAL and _METRIC_TO_SIGNAL[self.rank_map] not in sigs:
                sigs.append(_METRIC_TO_SIGNAL[self.rank_map])
            out.append(
                SiteBinding(
                    site=vit_site,
                    timing="post",
                    phases=self.phases,
                    mode="read_only",
                    signals=tuple(sigs),
                )
            )
        out.append(
            SiteBinding(
                site="projector",
                timing="post",
                phases=self.phases,
                mode="composable",
                declared_effects=(ActionEffectSpec(action_kind="token_prune"),),
            )
        )
        return tuple(out)

    def on_request_start(self, ctx: RequestContext) -> None:
        st = ctx.state_for(self)
        st.clear()
        if ctx.phase not in self.phases:
            return
        thw = ctx.raw_inputs.get("image_grid_thw")
        if isinstance(thw, torch.Tensor) and thw.numel() >= 3:
            rows = [(int(r[0]), int(r[1]), int(r[2])) for r in thw.detach().cpu().tolist()]  # check_public: allow-cold-sync
            st["raw_thw_list"] = rows
            st["raw_thw"] = rows[0]

        if not self.no_query and ctx.embed_tokens_fn is not None:
            input_ids = ctx.raw_inputs.get("input_ids")
            if isinstance(input_ids, torch.Tensor) and input_ids.ndim == 2 and input_ids.shape[1] > 0:
                rows_cpu = [[int(v) for v in r] for r in input_ids.detach().cpu().tolist()]  # check_public: allow-cold-sync
                attn_mask = ctx.raw_inputs.get("attention_mask")
                mask_cpu = (
                    [[int(v) for v in r] for r in attn_mask[:, -input_ids.shape[1] :].detach().cpu().tolist()]  # check_public: allow-cold-sync
                    if isinstance(attn_mask, torch.Tensor) and attn_mask.ndim == 2 and attn_mask.shape[0] == input_ids.shape[0]
                    else None
                )
                img_tok_id = ctx.raw_inputs.get("image_token_id")
                stop_ids_raw = ctx.raw_inputs.get("stop_token_ids") or ()
                stop_ids = {int(x) for x in stop_ids_raw}
                min_special = ctx.raw_inputs.get("min_special_token_id")
                merge_unit = int(ctx.raw_inputs.get("merge_unit", 4))
                thw_rows = st.get("raw_thw_list") or []
                media_grp_cnts = [(t * h * w) // max(1, merge_unit) for t, h, w in thw_rows]

                sample_embs: list[torch.Tensor | None] = []
                sample_img_toks: list[int] = []
                for b_idx, ids_row in enumerate(rows_cpu):
                    valid_ids = [t for j, t in enumerate(ids_row) if mask_cpu is None or mask_cpu[b_idx][j] != 0]
                    if img_tok_id is not None:
                        img_positions = [idx for idx, t in enumerate(valid_ids) if t == int(img_tok_id)]
                        sample_img_toks.append(len(img_positions))
                        start_pos = (img_positions[-1] + 1) if img_positions else 0
                    else:
                        sample_img_toks.append(0)
                        best_len, best_end, cur_len = 0, 0, 0
                        for idx_pos, tok_val in enumerate(valid_ids):
                            cur_len = (cur_len + 1) if (idx_pos > 0 and tok_val == valid_ids[idx_pos - 1]) else 1
                            if cur_len >= 2 and cur_len >= best_len:
                                best_len, best_end = cur_len, idx_pos + 1
                        start_pos = best_end
                    cand_q: list[int] = []
                    for tok in valid_ids[start_pos:]:
                        if tok in stop_ids:
                            if cand_q:
                                break
                            continue
                        if min_special is not None and tok >= int(min_special):
                            continue
                        cand_q.append(tok)
                    if cand_q:
                        with torch.no_grad():
                            q_tensor = torch.tensor(cand_q, dtype=torch.int64, device=input_ids.device)  # check_public: allow-cold-sync
                            sample_embs.append(ctx.embed_tokens_fn(q_tensor.unsqueeze(0))[0].detach())
                    else:
                        sample_embs.append(None)

                if media_grp_cnts and img_tok_id is not None and sum(sample_img_toks) == sum(media_grp_cnts):
                    by_media: list[torch.Tensor | None] = []
                    b_cur, rem_cur = 0, (sample_img_toks[0] if sample_img_toks else 0)
                    for g_cnt in media_grp_cnts:
                        while b_cur < len(sample_img_toks) and rem_cur == 0:
                            b_cur += 1
                            rem_cur = sample_img_toks[b_cur] if b_cur < len(sample_img_toks) else 0
                        by_media.append(sample_embs[b_cur] if b_cur < len(sample_embs) else None)
                        rem_cur = max(0, rem_cur - g_cnt)
                    st["word_embs_by_media"] = by_media
                    st["word_embs"] = by_media[0] if by_media else None
                elif sample_embs:
                    st["word_embs"] = sample_embs[0]

    def _merge_single_grid(
        self,
        embeds: torch.Tensor,
        m_full: torch.Tensor,
        m_rank_full: torch.Tensor,
        raw_thw: tuple[int, int, int] | None,
        word_embs: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int] | None:
        n_tok = int(embeds.shape[0])
        dev = embeds.device
        if n_tok < 4:
            return None
        if raw_thw is not None and raw_thw[0] == 1:
            scale = max(1, int(round(math.sqrt((raw_thw[1] * raw_thw[2]) / max(1, n_tok)))))
            height, width = raw_thw[1] // scale, raw_thw[2] // scale
            if height * width != n_tok or (raw_thw[1] % scale != 0) or (raw_thw[2] % scale != 0):
                raise ConfigValidationError(
                    f"Bifocal requires an intact 2D projector grid matching raw_thw={raw_thw}, got n_tok={n_tok} "
                    "(do not combine upstream irregular ViT TokenPrune before Bifocal)."
                )
        else:
            height = max(1, int(math.isqrt(n_tok)))
            width = n_tok // height
            if height * width != n_tok:
                return None

        bud = self._budget(n_tok, height, width)
        if bud is None:
            return None
        nt, c_cnt, n_fine, k = bud
        blk = self._block_for(height, width, nt)
        m = m_full
        m_rank = m_rank_full
        if self.sink_clamp > 0.0:
            cap = torch.quantile(m, 1.0 - self.sink_clamp)
            m = torch.minimum(m, cap)
            if not self.rank_map:
                m_rank = m
        if self.rank_mix > 0.0:
            def _minmax(t: torch.Tensor) -> torch.Tensor:
                lo, hi = t.amin(), t.amax()
                return (t - lo) / (hi - lo).clamp_min(1e-8)

            m_rank = (1.0 - self.rank_mix) * _minmax(m_rank) + self.rank_mix * _minmax(
                embeds.to(torch.float32).norm(dim=-1)
            )

        pos = torch.arange(n_tok, device=dev, dtype=torch.int64)
        cell_blk = _block_of(pos, width, blk)
        w_pos = m.clamp_min(1e-8)
        w_blk_sum = _det_bin_sum(cell_blk, w_pos, c_cnt)
        wn_init = w_pos / w_blk_sum.gather(0, cell_blk).clamp_min(1e-8)

        r_coord, c_coord = (pos // width).to(torch.float32), (pos % width).to(torch.float32)
        rr = torch.floor(_det_bin_sum(cell_blk, wn_init * r_coord, c_cnt) + 0.5).to(torch.int64).clamp(0, height - 1)
        cc = torch.floor(_det_bin_sum(cell_blk, wn_init * c_coord, c_cnt) + 0.5).to(torch.int64).clamp(0, width - 1)
        raw_coarse = rr * width + cc
        c_order = torch.argsort(raw_coarse)
        coarse_idx = raw_coarse.index_select(0, c_order)

        rel, used_query = self._compute_relevance(embeds, m_rank, word_embs, height, width)
        k_eff = k if used_query else 0

        prio = rel.clone()
        prio.index_fill_(0, coarse_idx, float("-inf"))
        if k_eff <= 0:
            fine_idx = torch.topk(prio, n_fine).indices
        else:
            n_text = n_fine - k_eff
            top_txt = torch.topk(prio, n_text).indices if n_text > 0 else torch.empty(0, dtype=torch.int64, device=dev)
            seeds = torch.cat([coarse_idx, top_txt], dim=0)
            blocked = torch.zeros(n_tok, dtype=torch.bool, device=dev)
            blocked.index_fill_(0, seeds, True)
            attn_idx = submodular_coverage_select(embeds, k_eff, salience=m_rank, blocked_mask=blocked, seeds=seeds)
            prio.index_fill_(0, attn_idx, float("-inf"))
            rem_txt = torch.topk(prio, n_text).indices if n_text > 0 else torch.empty(0, dtype=torch.int64, device=dev)
            fine_idx = torch.cat([attn_idx, rem_txt], dim=0)

        is_fine = torch.zeros(n_tok, dtype=torch.bool, device=dev)
        is_fine.index_fill_(0, fine_idx, True)
        is_coarse_seed = torch.zeros(n_tok, dtype=torch.bool, device=dev)
        is_coarse_seed.index_fill_(0, coarse_idx, True)

        near_mask = torch.zeros(n_tok, dtype=torch.bool, device=dev)
        near_owner = torch.zeros(n_tok, dtype=torch.int64, device=dev)
        near_w = torch.zeros(n_tok, dtype=torch.float32, device=dev)
        if self.s1_merge == "near" and n_fine > 0:
            cand = ~(is_fine | is_coarse_seed)
            rc = torch.stack([r_coord, c_coord], dim=1)
            dist = torch.cdist(rc, rc.index_select(0, fine_idx), p=1)
            dmin, own = dist.min(dim=1)
            xn = F.normalize(embeds.to(torch.float32), dim=-1)
            cos_sim = (xn * xn.index_select(0, fine_idx).index_select(0, own)).sum(dim=-1)
            near_mask = cand & (dmin <= float(blk)) & (cos_sim > 0.0)
            near_owner = own
            near_w = (w_pos / w_pos.amax().clamp_min(1e-8)) * cos_sim.clamp_min(0.0) * (1.0 - dmin / (blk + 1.0)) * self.s1_mu

        is_res = ~(is_fine | near_mask)
        w_res = torch.where(is_res, w_pos, torch.zeros_like(w_pos))
        w_res_sum = _det_bin_sum(cell_blk, w_res, c_cnt)
        wn_res = torch.where(is_res, w_res / w_res_sum.gather(0, cell_blk).clamp_min(1e-8), torch.zeros_like(w_res))

        coarse_idx_final = coarse_idx
        bid = _block_of(coarse_idx_final, width, blk)
        if self.respool and self.respool_pos:
            rr_res = _det_bin_sum(cell_blk, wn_res * r_coord, c_cnt)
            cc_res = _det_bin_sum(cell_blk, wn_res * c_coord, c_cnt)
            d2 = torch.where(
                is_res,
                (r_coord - rr_res.gather(0, cell_blk)).pow(2) + (c_coord - cc_res.gather(0, cell_blk)).pow(2),
                torch.full_like(r_coord, 1e8),
            )
            ord_res = torch.argsort(cell_blk.to(torch.float64) * 1e9 + d2.to(torch.float64), stable=True)
            bs = cell_blk.index_select(0, ord_res)
            first = torch.cat([torch.ones(1, dtype=torch.bool, device=dev), bs[1:] != bs[:-1]])
            first_pos = torch.argsort((~first).to(torch.uint8), stable=True)[:c_cnt]
            winner = ord_res.index_select(0, first_pos)
            coarse_idx_final = winner.gather(0, bid)

        idx_all = torch.cat([coarse_idx_final, fine_idx], dim=0)
        idx_sorted, sort_ord = torch.sort(idx_all)
        inv_ord = torch.argsort(sort_ord)
        coarse_dst = inv_ord[:c_cnt]
        fine_dst = inv_ord[c_cnt:]

        blk_to_dst = torch.zeros(c_cnt, dtype=torch.int64, device=dev)
        blk_to_dst.scatter_(0, bid, coarse_dst)

        src_to_dst = blk_to_dst.gather(0, cell_blk)
        weights = wn_res if self.respool else wn_init

        if self.s1_merge == "near" and n_fine > 0:
            src_to_dst = torch.where(near_mask, fine_dst.gather(0, near_owner), src_to_dst)
            weights = torch.where(near_mask, near_w, weights)

        src_to_dst.scatter_(0, fine_idx, fine_dst)
        weights.scatter_(0, fine_idx, torch.ones_like(fine_idx, dtype=torch.float32))
        return src_to_dst, weights, idx_sorted, nt

    def on_post_site(self, ctx: SiteContext) -> Action | None:
        if ctx.site.startswith("vision."):
            vit_maps: dict[str, torch.Tensor] = {}
            for name, key in _METRIC_TO_SIGNAL.items():
                if ctx.has_signal(key):
                    vit_maps[name] = ctx.get_signal(key)
            domain = ctx.modality_map.domain
            if domain.startswith("vision"):
                vit_by_domain = ctx.state.setdefault("vit_by_domain", {})
                vit_by_domain[domain] = (vit_maps, ctx.modality_map.version)
            if domain == "vision_image":
                ctx.state["vit_maps"] = vit_maps
                ctx.state["vit_ver"] = ctx.modality_map.version
            return None

        proj_domain = ctx.modality_map.domain
        if proj_domain not in ("projector", "projector_video"):
            return None
        embeds = ctx.hidden
        n_tok = int(embeds.shape[0])
        dev = embeds.device
        if n_tok < 4 or ctx.modality_map.host_protected_count > 0:
            return None

        src_domain = "vision_video" if proj_domain == "projector_video" else "vision_image"
        vit_by_domain = ctx.state.get("vit_by_domain") or {}
        if src_domain in vit_by_domain:
            dom_vit_maps, dom_vit_ver = vit_by_domain[src_domain]
        elif src_domain == "vision_image":
            dom_vit_maps = ctx.state.get("vit_maps") or {}
            dom_vit_ver = int(ctx.state.get("vit_ver", 1))
        else:
            dom_vit_maps, dom_vit_ver = {}, 1

        with torch.no_grad():
            if self.metric == "uniform":
                m_all = torch.ones(n_tok, dtype=torch.float32, device=dev)
            elif self.metric == "norm":
                m_all = embeds.to(torch.float32).norm(dim=-1)
            else:
                vit_sig = dom_vit_maps.get(self.metric_agg)
                if vit_sig is None:
                    raise ConfigValidationError(
                        f"Bifocal missing ViT map {self.metric_agg!r} for domain {src_domain!r} in state."
                    )
                m_all = self._project_vit_map_to_projector(
                    ctx, vit_sig, int(dom_vit_ver), n_tok, dev, src_domain=src_domain
                )

            if not self.rank_map:
                mr_all = m_all
            elif self.rank_map == "norm":
                mr_all = embeds.to(torch.float32).norm(dim=-1)
            else:
                rank_sig = dom_vit_maps.get(self.rank_map)
                if rank_sig is None:
                    raise ConfigValidationError(
                        f"Bifocal missing ViT rank_map {self.rank_map!r} for domain {src_domain!r} in state."
                    )
                mr_all = self._project_vit_map_to_projector(
                    ctx, rank_sig, int(dom_vit_ver), n_tok, dev, src_domain=src_domain
                )

            word_embs = ctx.state.get("word_embs")
            by_media = ctx.state.get("word_embs_by_media")
            media_cnts = ctx.modality_map.host_media_counts
            live_geom = ctx.media_geometry
            live_thw = (
                (live_geom.video_grid_thw or live_geom.grid_thw)
                if (live_geom is not None and proj_domain == "projector_video")
                else (live_geom.grid_thw if live_geom is not None else None)
            )
            thw_list = (
                list(live_thw)
                if live_thw
                else (ctx.state.get("raw_thw_list") if proj_domain == "projector" else None)
            )
            if media_cnts is not None and len(media_cnts) > 1 and sum(media_cnts) == n_tok:
                dst_parts: list[torch.Tensor] = []
                w_parts: list[torch.Tensor] = []
                rep_parts: list[torch.Tensor] = []
                m_out_cnts: list[int] = []
                in_off, out_off = 0, 0
                any_merged = False
                for m_idx, m_cnt in enumerate(media_cnts):
                    sub_thw = thw_list[m_idx] if (isinstance(thw_list, list) and m_idx < len(thw_list)) else None
                    w_m = by_media[m_idx] if (isinstance(by_media, list) and m_idx < len(by_media)) else word_embs
                    sl = slice(in_off, in_off + m_cnt)
                    res_m = self._merge_single_grid(embeds[sl], m_all[sl], mr_all[sl], sub_thw, w_m)
                    if res_m is None:
                        dst_parts.append(torch.arange(out_off, out_off + m_cnt, device=dev, dtype=torch.int64))
                        w_parts.append(torch.ones(m_cnt, device=dev, dtype=torch.float32))
                        rep_parts.append(torch.arange(in_off, in_off + m_cnt, device=dev, dtype=torch.int64))
                        m_out_cnts.append(m_cnt)
                        out_off += m_cnt
                    else:
                        s_dst, s_w, s_rep, s_nt = res_m
                        dst_parts.append(s_dst + out_off)
                        w_parts.append(s_w)
                        rep_parts.append(s_rep + in_off)
                        m_out_cnts.append(s_nt)
                        out_off += s_nt
                        any_merged = True
                    in_off += m_cnt
                if not any_merged:
                    return None
                return TokenPrune.merge(
                    torch.cat(dst_parts, dim=0),
                    torch.cat(w_parts, dim=0),
                    num_out=out_off,
                    position_policy="anchor",
                    rep_indices=torch.cat(rep_parts, dim=0),
                    media_counts=tuple(m_out_cnts),
                )

            single_thw = (
                thw_list[0]
                if (isinstance(thw_list, list) and thw_list)
                else (ctx.state.get("raw_thw") if proj_domain == "projector" else None)
            )
            res_single = self._merge_single_grid(embeds, m_all, mr_all, single_thw, word_embs)
            if res_single is None:
                return None
            src_to_dst, weights, idx_sorted, nt = res_single

        return TokenPrune.merge(
            src_to_dst,
            weights,
            num_out=nt,
            position_policy="anchor",
            rep_indices=idx_sorted,
        )

    def _project_vit_map_to_projector(
        self,
        ctx: SiteContext,
        vit_sig: torch.Tensor,
        vit_ver: int,
        n_proj: int,
        dev: torch.device,
        *,
        src_domain: str = "vision_image",
    ) -> torch.Tensor:
        try:
            delta = ctx.compose_path(
                src_domain, vit_ver, ctx.modality_map.domain, ctx.modality_map.version
            )
        except ConfigValidationError:
            # Signal was captured inside a temporary merge bubble (e.g. ToMe before Restore):
            # project with strict mass conservation (A_c / m_c across Restore, then sum into 2x2 projector bins).
            projected = ctx.project_mass(
                src_domain,
                vit_ver,
                vit_sig.to(device=dev, dtype=torch.float32),
                ctx.modality_map.domain,
                ctx.modality_map.version,
            )
            return projected[:n_proj]
        valid = delta.old_to_new.to(dev) >= 0
        safe_dst = torch.where(valid, delta.old_to_new.to(dev), torch.full_like(delta.old_to_new.to(dev), n_proj))
        vals = torch.where(valid, vit_sig.to(device=dev, dtype=torch.float32), 0.0)
        return _det_bin_sum(safe_dst, vals, n_proj + 1)[:n_proj]

    def _compute_relevance(
        self,
        embeds: torch.Tensor,
        m_rank: torch.Tensor,
        word_embs: torch.Tensor | None,
        height: int,
        width: int,
    ) -> tuple[torch.Tensor, bool]:
        if self.no_query or word_embs is None or word_embs.shape[0] < 1 or word_embs.shape[-1] != embeds.shape[-1]:
            return m_rank.clone(), False
        pf = embeds.to(torch.float32)
        nrm = _smooth_2d(pf.norm(dim=-1).view(1, -1), height, width)
        sal_s = _smooth_2d(m_rank.view(1, -1), height, width)
        if self.clsr == "nrm":
            clsr = (self.nrm_sign or 1) * nrm
        elif self.clsr == "0":
            clsr = sal_s
        else:
            clsr = _ols_resid(sal_s, nrm)
        pn = F.normalize(pf, dim=-1)
        wn = F.normalize(word_embs.to(device=embeds.device, dtype=torch.float32), dim=-1)
        sims = _smooth_2d(wn @ pn.t(), height, width)
        lo = sims.amin(dim=1, keepdim=True)
        hi = sims.amax(dim=1, keepdim=True)
        ac = clsr - clsr.mean(dim=1, keepdim=True)
        sc = sims - sims.mean(dim=1, keepdim=True)
        r_corr = (sc * ac).sum(dim=1) / (sc.norm(dim=1) * ac.norm(dim=1) + 1e-12)
        wgt = r_corr.clamp_min(0.0) + 1e-6
        wgt = wgt / wgt.sum()
        sn = (sims - lo) / (hi - lo + 1e-8)
        rel = torch.exp((wgt.view(-1, 1) * torch.log(sn.clamp_min(0.0) + 1e-6)).sum(dim=0)).view(1, -1)
        parts = [rel] + ([clsr] if self.clsr == "1" else [])
        if self.nrm_sign:
            parts.append(self.nrm_sign * nrm)
        stacked = torch.cat(parts, dim=0)
        s_lo = stacked.amin(dim=1, keepdim=True)
        s_hi = stacked.amax(dim=1, keepdim=True)
        s_norm = (stacked - s_lo) / (s_hi - s_lo + 1e-8)
        out = torch.exp(torch.log(s_norm.clamp_min(0.0) + 1e-6).mean(dim=0))
        return out.reshape(-1), True


__all__ = ["BifocalPruner"]
