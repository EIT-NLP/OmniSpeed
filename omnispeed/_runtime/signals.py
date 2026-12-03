# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Streaming tiled (`tile_q=256`) ViT and LLM attention observation signals.

Layer L4 (`omnispeed._runtime.signals`): internal companion to `omnispeed._runtime.ops` & `omnispeed.runtime`.
Extracted from `omnispeed._runtime.ops` to keep module line counts lean.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from typing import Any, Hashable, Sequence

import torch

from omnispeed.core.layout import Modality, ModalityMap
from omnispeed.core.state import RequestState
from omnispeed.core.types import (
    AttnScoreQuery,
    ENC_ATTN_KEYS,
    ENC_ATTN_MASS,
    ENC_ATTN_NODIAG,
    ENC_ATTN_VMASS,
    VIT_ATTN_MASS,
    VIT_ATTN_NODIAG,
    VIT_ATTN_VMASS,
)


def set_signal_preserving_retained(signals: dict[Any, Any], key: Any, val: Any) -> None:
    """Write `signals[key] = val` unless `signals[key]` already holds a Pass-1 `retains_grad` tensor."""
    prev = signals.get(key)
    if prev is not None:
        if isinstance(prev, torch.Tensor) and getattr(prev, "retains_grad", False):
            return
        if isinstance(prev, tuple) and any(isinstance(x, torch.Tensor) and getattr(x, "retains_grad", False) for x in prev):
            return
    signals[key] = val


def populate_encoder_signals(
    req_state: RequestState,
    *,
    call_key: Hashable,
    sites_and_signals: Sequence[tuple[str, Sequence[Any]]],
    q_rot: torch.Tensor,
    k_rot: torch.Tensor,
    v: torch.Tensor,
    seg_id: torch.Tensor,
    scaling: float,
    tile_q: int = 256,
    enable_grad: bool = False,
) -> None:
    """Streaming tiled (`[H, tile_q, P]`) modality-agnostic frontend encoder attention mass & key signals (FA2-safe, zero sync)."""
    wanted = {sig for _, sigs in sites_and_signals for sig in sigs}
    if not wanted:
        return
    use_grad = bool(enable_grad and torch.is_grad_enabled())
    computed: dict[Any, torch.Tensor] = {}
    if ENC_ATTN_KEYS in wanted:
        computed[ENC_ATTN_KEYS] = k_rot if use_grad else k_rot.detach()

    need_attn_scores = any(
        sig in (ENC_ATTN_MASS, ENC_ATTN_VMASS, ENC_ATTN_NODIAG) or isinstance(sig, AttnScoreQuery)
        for sig in wanted
    )
    if need_attn_scores:
        with torch.set_grad_enabled(use_grad):
            p_len = int(q_rot.shape[0])
            dev = q_rot.device
            q_h = q_rot.permute(1, 0, 2).to(torch.float32) * scaling
            k_h = k_rot.permute(1, 0, 2).to(torch.float32)
            v_h = v.permute(1, 0, 2).to(torch.float32)
            if int(k_h.shape[0]) != int(q_h.shape[0]) and int(q_h.shape[0]) % max(1, int(k_h.shape[0])) == 0:
                rep = int(q_h.shape[0]) // int(k_h.shape[0])
                k_h = k_h.repeat_interleave(rep, dim=0)
                v_h = v_h.repeat_interleave(rep, dim=0)
            k_h_t = k_h.transpose(1, 2)
            need_vmass = ENC_ATTN_VMASS in wanted
            need_nodiag = ENC_ATTN_NODIAG in wanted
            v_norm = v_h.norm(dim=-1) if need_vmass else None

            acc_mass = torch.zeros(p_len, dtype=torch.float32, device=dev)
            acc_vmass = torch.zeros(p_len, dtype=torch.float32, device=dev) if need_vmass else None
            acc_nodiag = torch.zeros(p_len, dtype=torch.float32, device=dev) if need_nodiag else None
            all_idx = torch.arange(p_len, device=dev, dtype=torch.int64)
            neg_inf = torch.full((), float("-inf"), dtype=torch.float32, device=dev)

            for qs in range(0, p_len, tile_q):
                qe = min(p_len, qs + tile_q)
                scores = torch.matmul(q_h[:, qs:qe, :], k_h_t)
                same_seg = seg_id[qs:qe, None] == seg_id[None, :]
                scores = torch.where(same_seg.unsqueeze(0), scores, neg_inf)
                probs = torch.softmax(scores, dim=-1)
                mean_h = probs.mean(dim=0)
                acc_mass = acc_mass + mean_h.sum(dim=0)
                if acc_vmass is not None and v_norm is not None:
                    acc_vmass = acc_vmass + (probs * v_norm[:, None, :]).mean(dim=0).sum(dim=0)
                if acc_nodiag is not None:
                    diag_mask = all_idx[qs:qe, None] == all_idx[None, :]
                    acc_nodiag = acc_nodiag + torch.where(diag_mask, torch.zeros_like(mean_h), mean_h).sum(dim=0)

            computed[ENC_ATTN_MASS] = acc_mass
            if acc_vmass is not None:
                computed[ENC_ATTN_VMASS] = acc_vmass
            if acc_nodiag is not None:
                computed[ENC_ATTN_NODIAG] = acc_nodiag
            for sig in wanted:
                if isinstance(sig, AttnScoreQuery):
                    computed[sig] = acc_mass

    for site_name, sigs in sites_and_signals:
        for sig in sigs:
            if sig in computed:
                set_signal_preserving_retained(req_state.signals, (call_key, site_name, sig), computed[sig])


populate_vit_signals = populate_encoder_signals


def populate_llm_signals(
    req_state: RequestState,
    *,
    call_key: Hashable,
    sites_and_signals: Sequence[tuple[str, Sequence[Any]]],
    q_pre_rope: torch.Tensor,
    q_post_rope: torch.Tensor,
    k_all_post_rope: torch.Tensor,
    k_all_pre_rope: torch.Tensor | None,
    mmap: ModalityMap,
    scaling: float,
    sliding_window: int | None = None,
    kv_valid_mask: torch.Tensor | None = None,
    tile_q: int = 256,
    enable_grad: bool = False,
) -> None:
    """Streaming tiled (`tile_q=256`) `AttnScoreQuery` signals (`last_token`, `last_k`, `text_only`, `all`, `weighted`)."""
    from omnispeed._runtime.ops import modality_partition_indices

    wanted = [sig for _, sigs in sites_and_signals for sig in sigs if isinstance(sig, AttnScoreQuery)]
    if not wanted:
        return
    use_grad = bool(enable_grad and torch.is_grad_enabled())
    with torch.set_grad_enabled(use_grad):
        _populate_llm_signals_body(
            req_state=req_state, call_key=call_key, sites_and_signals=sites_and_signals,
            wanted=wanted, q_pre_rope=q_pre_rope, q_post_rope=q_post_rope,
            k_all_post_rope=k_all_post_rope, k_all_pre_rope=k_all_pre_rope,
            mmap=mmap, scaling=scaling, sliding_window=sliding_window,
            kv_valid_mask=kv_valid_mask, tile_q=tile_q, modality_partition_indices=modality_partition_indices,
        )


def _populate_llm_signals_body(
    *,
    req_state: RequestState,
    call_key: Hashable,
    sites_and_signals: Sequence[tuple[str, Sequence[Any]]],
    wanted: list[AttnScoreQuery],
    q_pre_rope: torch.Tensor,
    q_post_rope: torch.Tensor,
    k_all_post_rope: torch.Tensor,
    k_all_pre_rope: torch.Tensor | None,
    mmap: ModalityMap,
    scaling: float,
    sliding_window: int | None,
    kv_valid_mask: torch.Tensor | None,
    tile_q: int,
    modality_partition_indices: Any,
) -> None:
    bsz, num_heads, q_len, _ = q_post_rope.shape
    num_kv_heads = int(k_all_post_rope.shape[1])
    kv_len = int(k_all_post_rope.shape[2])
    dev = q_post_rope.device
    past_len = max(0, kv_len - q_len)
    kv_groups = num_heads // num_kv_heads
    k_pos = torch.arange(kv_len, device=dev, dtype=torch.int64)[None, :]
    neg_inf = torch.full((), float("-inf"), dtype=torch.float32, device=dev)
    q_val_2d = (
        mmap.valid_mask.to(dev).view(bsz, q_len)
        if mmap.num_tokens == bsz * q_len
        else torch.ones((bsz, q_len), dtype=torch.bool, device=dev)
    )
    k_val_2d = (
        kv_valid_mask.to(dev)
        if kv_valid_mask is not None
        else (q_val_2d if past_len == 0 else torch.ones((bsz, kv_len), dtype=torch.bool, device=dev))
    )

    computed: dict[AttnScoreQuery, torch.Tensor] = {}
    for sig in set(wanted):
        q_src = q_pre_rope if sig.pre_rope else q_post_rope
        k_src = k_all_pre_rope if (sig.pre_rope and k_all_pre_rope is not None) else k_all_post_rope
        k_rep_t = (k_src.repeat_interleave(kv_groups, dim=1) if kv_groups > 1 else k_src).to(torch.float32).transpose(-1, -2)

        if sig.query_mode == "weighted":
            raw_w = req_state.query_weights.get(sig.weight_key or "")
            if raw_w is None:
                w_2d = q_val_2d.to(torch.float32)
            else:
                w_flat = raw_w.to(device=dev, dtype=torch.float32).reshape(-1)
                if int(w_flat.shape[0]) < bsz * q_len:
                    w_flat = torch.nn.functional.pad(w_flat, (0, bsz * q_len - int(w_flat.shape[0])), value=0.0)
                w_2d = torch.where(q_val_2d, w_flat[: bsz * q_len].view(bsz, q_len).clamp(min=0.0), 0.0)
            if (
                bsz == 1
                and mmap.layout == "packed_1d"
                and mmap.batch_size > 1
                and mmap.host_sample_valid_counts is not None
                and kv_len == q_len
            ):
                seg_aggs_w: list[torch.Tensor] = []
                off_s = 0
                for sv_b in mmap.host_sample_valid_counts:
                    if sv_b <= 0:
                        continue
                    q_seg = q_src[:, :, off_s : off_s + sv_b, :]
                    kt_seg = k_rep_t[:, :, :, off_s : off_s + sv_b]
                    w_seg = w_2d[0, off_s : off_s + sv_b]
                    sum_seg = torch.zeros((1, num_heads, sv_b), dtype=torch.float32, device=dev)
                    kp_seg = torch.arange(sv_b, device=dev, dtype=torch.int64)[None, :]
                    for ts in range(0, sv_b, tile_q):
                        qc = torch.arange(ts, min(sv_b, ts + tile_q), dtype=torch.int64, device=dev)
                        wc = w_seg.index_select(0, qc)
                        sc_m = torch.matmul(q_seg.index_select(2, qc).to(torch.float32) * scaling, kt_seg)
                        al_m = (kp_seg <= qc[:, None])[None, None, :, :]
                        if sliding_window is not None and sliding_window > 0:
                            al_m = al_m & (kp_seg > (qc[:, None] - sliding_window))[None, None, :, :]
                        sc_m = torch.where(al_m, sc_m, neg_inf)
                        hk = torch.isfinite(sc_m).any(dim=-1, keepdim=True)
                        pr = torch.where(hk, torch.softmax(torch.where(hk, sc_m, 0.0), dim=-1), 0.0)
                        sum_seg = sum_seg + (pr * wc[None, None, :, None]).sum(dim=2)
                    seg_aggs_w.append(sum_seg / w_seg.sum().clamp(min=1e-12))
                    off_s += sv_b
                agg_q = torch.cat(seg_aggs_w, dim=2) if seg_aggs_w else torch.zeros((1, num_heads, 0), dtype=torch.float32, device=dev)
            else:
                sum_q = torch.zeros((bsz, num_heads, kv_len), dtype=torch.float32, device=dev)
                for ts in range(0, q_len, tile_q):
                    q_chunk = torch.arange(ts, min(q_len, ts + tile_q), dtype=torch.int64, device=dev)
                    w_chunk = w_2d.index_select(1, q_chunk)
                    q_sel = q_src.index_select(2, q_chunk).to(torch.float32) * scaling
                    scores = torch.matmul(q_sel, k_rep_t)
                    abs_q_pos = (past_len + q_chunk)[:, None]
                    allow = (k_pos <= abs_q_pos)[None, None, :, :] & k_val_2d[:, None, None, :]
                    if sliding_window is not None and sliding_window > 0:
                        allow = allow & (k_pos > (abs_q_pos - sliding_window))[None, None, :, :]
                    scores = torch.where(allow, scores, neg_inf)
                    has_k = torch.isfinite(scores).any(dim=-1, keepdim=True) & (w_chunk[:, None, :, None] > 0)
                    probs = torch.where(has_k, torch.softmax(torch.where(has_k, scores, 0.0), dim=-1), 0.0)
                    sum_q = sum_q + (probs * w_chunk[:, None, :, None]).sum(dim=2)
                agg_q = sum_q / w_2d.sum(dim=1).clamp(min=1e-12).view(bsz, 1, 1)
        elif (
            bsz == 1
            and mmap.layout == "packed_1d"
            and mmap.batch_size > 1
            and mmap.host_sample_valid_counts is not None
            and kv_len == q_len
        ):
            seg_aggs: list[torch.Tensor] = []
            off_s = 0
            mod_1d = mmap.modality.to(dev)
            for b_idx, sv_b in enumerate(mmap.host_sample_valid_counts):
                if sv_b <= 0:
                    continue
                q_seg = q_src[:, :, off_s : off_s + sv_b, :]
                kt_seg = k_rep_t[:, :, :, off_s : off_s + sv_b]
                if sig.query_mode == "last_token":
                    q_loc = torch.full((1,), sv_b - 1, dtype=torch.int64, device=dev)
                elif sig.query_mode == "last_text_token":
                    seg_mod = mod_1d[off_s : off_s + sv_b]
                    seg_col = torch.arange(sv_b, dtype=torch.int64, device=dev)
                    neg1 = torch.full_like(seg_col, -1)
                    idx_t = torch.where(seg_mod == int(Modality.TEXT), seg_col, neg1).amax()
                    idx_s = torch.where(seg_mod == int(Modality.SYSTEM), seg_col, neg1).amax()
                    idx_v = torch.full((), sv_b - 1, dtype=torch.int64, device=dev)
                    q_loc = torch.where(idx_t >= 0, idx_t, torch.where(idx_s >= 0, idx_s, idx_v)).view(1)
                elif sig.query_mode == "last_k":
                    w = min(sv_b, max(1, int(sig.last_k)))
                    q_loc = torch.arange(sv_b - w, sv_b, dtype=torch.int64, device=dev)
                elif sig.query_mode == "text_only":
                    seg_mod = mod_1d[off_s : off_s + sv_b]
                    is_t = seg_mod == int(Modality.TEXT)
                    t_cnt_opt = mmap.count(Modality.TEXT, sample=b_idx)
                    t_cnt = int(t_cnt_opt) if t_cnt_opt is not None else sv_b
                    q_loc = (
                        torch.argsort((~is_t).to(torch.uint8), stable=True)[:t_cnt]
                        if t_cnt > 0
                        else torch.full((1,), sv_b - 1, dtype=torch.int64, device=dev)
                    )
                else:
                    q_loc = torch.arange(sv_b, dtype=torch.int64, device=dev)
                sum_seg = torch.zeros((1, num_heads, sv_b), dtype=torch.float32, device=dev)
                kp_seg = torch.arange(sv_b, device=dev, dtype=torch.int64)[None, :]
                for ts in range(0, int(q_loc.shape[0]), tile_q):
                    qc = q_loc[ts : ts + tile_q]
                    sc_m = torch.matmul(q_seg.index_select(2, qc).to(torch.float32) * scaling, kt_seg)
                    al_m = (kp_seg <= qc[:, None])[None, None, :, :]
                    if sliding_window is not None and sliding_window > 0:
                        al_m = al_m & (kp_seg > (qc[:, None] - sliding_window))[None, None, :, :]
                    sc_m = torch.where(al_m, sc_m, neg_inf)
                    hk = torch.isfinite(sc_m).any(dim=-1, keepdim=True)
                    pr = torch.where(hk, torch.softmax(torch.where(hk, sc_m, 0.0), dim=-1), 0.0)
                    sum_seg.add_(pr.sum(dim=2))
                seg_aggs.append(sum_seg / float(max(1, int(q_loc.shape[0]))))
                off_s += sv_b
            agg_q = torch.cat(seg_aggs, dim=2) if seg_aggs else torch.zeros((1, num_heads, 0), dtype=torch.float32, device=dev)
        elif bsz == 1 and not mmap.has_padding:
            if sig.query_mode == "last_token":
                q_idx = torch.full((1,), max(0, q_len - 1), dtype=torch.int64, device=dev)
            elif sig.query_mode == "last_text_token":
                mod_1 = mmap.modality.to(dev)
                q_col_1 = torch.arange(q_len, dtype=torch.int64, device=dev)
                neg1_1 = torch.full_like(q_col_1, -1)
                idx_t = torch.where(mod_1 == int(Modality.TEXT), q_col_1, neg1_1).amax()
                idx_s = torch.where(mod_1 == int(Modality.SYSTEM), q_col_1, neg1_1).amax()
                idx_v = torch.full((), max(0, q_len - 1), dtype=torch.int64, device=dev)
                q_idx = torch.where(idx_t >= 0, idx_t, torch.where(idx_s >= 0, idx_s, idx_v)).view(1)
            elif sig.query_mode == "last_k":
                w = min(q_len, max(1, int(sig.last_k)))
                q_idx = torch.arange(q_len - w, q_len, dtype=torch.int64, device=dev)
            elif sig.query_mode == "text_only":
                txt_cnt_opt = mmap.count(Modality.TEXT)
                txt_cnt = txt_cnt_opt if txt_cnt_opt is not None else q_len
                if txt_cnt > 0:
                    _, q_idx = modality_partition_indices(req_state, mmap, Modality.TEXT, q_len, dev)
                else:
                    q_idx = torch.full((1,), max(0, q_len - 1), dtype=torch.int64, device=dev)
            else:
                q_idx = torch.arange(q_len, dtype=torch.int64, device=dev)

            qs_total = max(1, int(q_idx.shape[0]))
            sum_q = torch.zeros((1, num_heads, kv_len), dtype=torch.float32, device=dev)
            for ts in range(0, int(q_idx.shape[0]), tile_q):
                q_chunk = q_idx[ts : ts + tile_q]
                q_sel = q_src.index_select(2, q_chunk).to(torch.float32) * scaling
                scores = torch.matmul(q_sel, k_rep_t)
                abs_q_pos = (past_len + q_chunk)[:, None]
                allow = (k_pos <= abs_q_pos)[None, None, :, :] & k_val_2d[:, None, None, :]
                if sliding_window is not None and sliding_window > 0:
                    allow = allow & (k_pos > (abs_q_pos - sliding_window))[None, None, :, :]
                scores = torch.where(allow, scores, neg_inf)
                has_k = torch.isfinite(scores).any(dim=-1, keepdim=True)
                probs = torch.where(has_k, torch.softmax(torch.where(has_k, scores, 0.0), dim=-1), 0.0)
                sum_q.add_(probs.sum(dim=2))
            agg_q = sum_q / float(qs_total)
        else:
            q_col = torch.arange(q_len, device=dev, dtype=torch.int64)[None, :].expand(bsz, -1)
            neg1 = torch.full_like(q_col, -1)
            last_valid_1d = torch.where(q_val_2d, q_col, neg1).amax(dim=1)
            if sig.query_mode in ("last_token", "last_text_token"):
                if sig.query_mode == "last_text_token":
                    mod_2d = mmap.modality.to(dev).view(bsz, q_len)
                    idx_t = torch.where(q_val_2d & (mod_2d == int(Modality.TEXT)), q_col, neg1).amax(dim=1)
                    idx_s = torch.where(q_val_2d & (mod_2d == int(Modality.SYSTEM)), q_col, neg1).amax(dim=1)
                    tgt_raw = torch.where(idx_t >= 0, idx_t, torch.where(idx_s >= 0, idx_s, last_valid_1d))
                else:
                    tgt_raw = last_valid_1d
                row_has_q = tgt_raw >= 0
                safe_tgt = tgt_raw.clamp(min=0)
                q_one = (
                    torch.gather(
                        q_src, 2, safe_tgt[:, None, None, None].expand(bsz, num_heads, 1, int(q_src.shape[-1]))
                    ).to(torch.float32)
                    * scaling
                )
                scores = torch.matmul(q_one, k_rep_t)
                abs_q_pos = (past_len + safe_tgt)[:, None, None, None]
                allow = (k_pos[None, None, :, :] <= abs_q_pos) & k_val_2d[:, None, None, :]
                if sliding_window is not None and sliding_window > 0:
                    allow = allow & (k_pos[None, None, :, :] > (abs_q_pos - sliding_window))
                scores = torch.where(allow, scores, neg_inf)
                has_k = torch.isfinite(scores).any(dim=-1, keepdim=True) & row_has_q[:, None, None, None]
                probs = torch.where(has_k, torch.softmax(torch.where(has_k, scores, 0.0), dim=-1), 0.0)
                agg_q = probs.squeeze(2)
            else:
                last_valid = last_valid_1d.clamp(min=0).unsqueeze(1)
                if sig.query_mode == "last_k":
                    w = max(1, int(sig.last_k))
                    val_rank_rev = torch.flip(torch.flip(q_val_2d.to(torch.int64), dims=[1]).cumsum(dim=1), dims=[1])
                    q_use_2d = q_val_2d & (val_rank_rev <= w)
                elif sig.query_mode == "text_only":
                    mod_2d = mmap.modality.to(dev).view(bsz, q_len)
                    txt_2d = q_val_2d & (mod_2d == int(Modality.TEXT))
                    has_txt = txt_2d.any(dim=1, keepdim=True)
                    q_use_2d = torch.where(has_txt, txt_2d, q_col == last_valid)
                else:
                    q_use_2d = q_val_2d

                sum_q = torch.zeros((bsz, num_heads, kv_len), dtype=torch.float32, device=dev)
                for ts in range(0, q_len, tile_q):
                    q_chunk = torch.arange(ts, min(q_len, ts + tile_q), dtype=torch.int64, device=dev)
                    u_chunk = q_use_2d.index_select(1, q_chunk)
                    q_sel = q_src.index_select(2, q_chunk).to(torch.float32) * scaling
                    scores = torch.matmul(q_sel, k_rep_t)
                    abs_q_pos = (past_len + q_chunk)[:, None]
                    allow = (k_pos <= abs_q_pos)[None, None, :, :] & k_val_2d[:, None, None, :]
                    if sliding_window is not None and sliding_window > 0:
                        allow = allow & (k_pos > (abs_q_pos - sliding_window))[None, None, :, :]
                    scores = torch.where(allow, scores, neg_inf)
                    has_k = torch.isfinite(scores).any(dim=-1, keepdim=True) & u_chunk[:, None, :, None]
                    probs = torch.where(has_k, torch.softmax(torch.where(has_k, scores, 0.0), dim=-1), 0.0)
                    sum_q.add_(probs.sum(dim=2))
                denom = q_use_2d.to(torch.float32).sum(dim=1).clamp(min=1.0).view(bsz, 1, 1)
                agg_q = sum_q / denom

        if sig.reduce_heads == "mean":
            res = agg_q.mean(dim=1)
        elif sig.reduce_heads == "max":
            res = agg_q.amax(dim=1)
        else:
            res = agg_q
        computed[sig] = res.squeeze(0) if bsz == 1 else res

    for site_name, sigs in sites_and_signals:
        for sig in sigs:
            if sig in computed:
                set_signal_preserving_retained(req_state.signals, (call_key, site_name, sig), computed[sig])


__all__ = [
    "populate_encoder_signals",
    "populate_llm_signals",
    "populate_vit_signals",
    "set_signal_preserving_retained",
]
