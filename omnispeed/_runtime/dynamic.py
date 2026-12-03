# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Tensor scope normalization and dynamic FFN execution, without host cardinality reads."""

from __future__ import annotations

from typing import Any, Callable, Sequence

import torch

from omnispeed._runtime.op_ctx import default_scope, is_all, tensor_scope_mask
from omnispeed._runtime.ops import (
    _cached_ffn_channel_map,
    _scope_bucket_indices,
    scope_mask_2d,
)
from omnispeed.compressors.ops import (
    COMPACT_SCATTER_OP,
    FFN_SUBSET_OP,
    SELECT_TOKENS_OP,
    _call_proj,
    _tuple_to_dev_i64,
)
from omnispeed.core.layout import ModalityMap
from omnispeed.core.modality import ffn_bucket_scopes
from omnispeed.core.state import RequestState
from omnispeed.core.types import ConfigValidationError, OpExecutionCount, PlanConflictError, Skip


def _can_exact_ffn_bucket(scope: Any) -> bool:
    """Return True only when `scope` maps cleanly to disjoint `ffn_bucket_scopes()`."""
    from omnispeed.core.modality import canonical_scope, ffn_bucket_scopes

    sc = canonical_scope(scope)
    if sc in ("all", "media", "text"):
        return True
    valid_buckets = set(ffn_bucket_scopes())
    if isinstance(sc, str):
        return sc in valid_buckets
    if isinstance(sc, tuple):
        return all(isinstance(item, str) and item in valid_buckets for item in sc)
    return False


def execute_dynamic_ffn(rt: Any, *, req_state: Any, site: str, hidden: torch.Tensor,
                        mmap: Any, skips: Any, gate_proj: Any, up_proj: Any,
                        down_proj: Any, act_fn: Any, inter_size: int,
                        run_native_ffn: Any, is_replay: bool, want_down_in: bool,
                        low_rank_branch: Any) -> torch.Tensor:
    from omnispeed._runtime.ops import scope_mask_2d

    if low_rank_branch is not None:
        raise PlanConflictError("Dynamic FFN scopes/channels cannot be combined with LowRankFFNReplace.")
    for sk in skips:
        if sk.region.channel_axis not in (None, "intermediate", "ffn_channel"):
            raise ConfigValidationError("Dynamic FFN channels require the intermediate axis.")
    bsz, length = hidden.shape[:2] if hidden.ndim == 3 else (1, hidden.shape[0])
    dev = hidden.device
    if all(is_all(s.region.channels) for s in skips):
        skip = torch.zeros((bsz, length), dtype=torch.bool, device=dev)
        for sk in skips:
            skip = skip | scope_mask_2d(req_state, mmap, default_scope(sk.region.token_scope), bsz, length, dev)
        out = run_native_ffn(hidden)
        if not is_replay:
            n = bsz * length
            req_state.op_counts.append(OpExecutionCount(f"ffn_dynamic_mask:{site}", "ref", n, n, n))
        return torch.where(skip.reshape(*hidden.shape[:-1], 1), 0, out)

    # A fixed, unique integer channel list has a host-known complement width.
    sk = skips[0]
    channels, scope = sk.region.channels, default_scope(sk.region.token_scope)
    native = all(type(getattr(p, "raw_module", p)) is torch.nn.Linear and getattr(p, "backend", None) is None
                 for p in (gate_proj, up_proj, down_proj))
    can_bucket = (is_all(scope) and not mmap.has_padding) or (
        not isinstance(scope, torch.Tensor) and mmap.host_modality_counts is not None and _can_exact_ffn_bucket(scope)
    )
    if (len(skips) == 1 and isinstance(channels, torch.Tensor)
            and channels.dtype in (torch.int32, torch.int64) and channels.ndim == 1
            and can_bucket and native and not want_down_in):
        count = channels.shape[0]
        if count == 0:
            return run_native_ffn(hidden)
        if count >= inter_size:
            if is_all(scope):
                if not is_replay:
                    req_state.op_counts.append(OpExecutionCount(f"ffn_skip:{site}", "accel", bsz * length, bsz * length, 0))
                return hidden * 0
            token_mask = scope_mask_2d(req_state, mmap, scope, bsz, length, dev)
            if not is_replay:
                n = bsz * length
                req_state.op_counts.append(OpExecutionCount(f"ffn_dynamic_mask:{site}", "ref", n, n, n))
            return torch.where(token_mask.reshape(*hidden.shape[:-1], 1), 0, run_native_ffn(hidden))
        dis = tensor_scope_mask(channels, 1, inter_size, dev)[0]
        keep = torch.argsort(dis.to(torch.uint8), stable=True)[:max(0, inter_size - count)]
        flat = hidden.reshape(-1, hidden.shape[-1])
        if is_all(scope) and not mmap.has_padding:
            parts = [(None, keep)]
        else:
            from omnispeed._runtime.ops import _scope_bucket_indices
            from omnispeed.core.modality import expand_scope_to_ffn_buckets, ffn_bucket_scopes

            affected = expand_scope_to_ffn_buckets(scope)
            parts = []
            for bucket in ffn_bucket_scopes():
                n, idx = _scope_bucket_indices(req_state, mmap, bucket, dev)
                if n:
                    parts.append((idx, keep if bucket in affected else torch.arange(inter_size, device=dev)))
        out, count_op = FFN_SUBSET_OP(flat, gate_proj, up_proj, down_proj, act_fn,
                                     inter_size, parts, seq_dim=0, prefer_ref=rt.prefer_ref)
        if not is_replay:
            req_state.op_counts.append(count_op)
        return out.view_as(hidden)

    # Exact activation gating keeps wrapper/LoRA calls and overlapping rules intact.
    all_scope_only = all(is_all(default_scope(sk.region.token_scope)) for sk in skips)
    up = _call_proj(up_proj, hidden)
    acts = act_fn(_call_proj(gate_proj, hidden)) * up if gate_proj is not None else act_fn(up)
    if all_scope_only:
        any_2d_ch = any(isinstance(sk.region.channels, torch.Tensor) and sk.region.channels.ndim == 2 for sk in skips)
        dis_ch = torch.zeros((bsz if any_2d_ch else 1, inter_size), dtype=torch.bool, device=dev)
        whole_all = False
        for sk in skips:
            ch = sk.region.channels
            if is_all(ch):
                whole_all = True
                break
            ch_t = ch if isinstance(ch, torch.Tensor) else _tuple_to_dev_i64(ch, dev)
            ch_mask = tensor_scope_mask(ch_t, bsz if ch_t.ndim == 2 else 1, inter_size, dev)
            dis_ch = dis_ch | ch_mask
        if whole_all:
            out = hidden * 0
        else:
            keep_mask = (~dis_ch).to(acts.dtype)
            keep_mask = keep_mask[:, None, :] if acts.ndim == 3 else keep_mask.reshape(1, inter_size)
            out = _call_proj(down_proj, acts * keep_mask)
            all_dis = dis_ch.all(dim=-1)
            all_dis = all_dis[:, None, None] if out.ndim == 3 else all_dis.reshape(1, 1)
            out = torch.where(all_dis, torch.zeros_like(out), out)
    else:
        dis = torch.zeros((bsz, length, inter_size), dtype=torch.bool, device=dev)
        whole = torch.zeros((bsz, length), dtype=torch.bool, device=dev)
        for sk in skips:
            token_mask = scope_mask_2d(req_state, mmap, default_scope(sk.region.token_scope), bsz, length, dev)
            ch = sk.region.channels
            if is_all(ch):
                whole = whole | token_mask
                ch_mask = torch.ones((1, inter_size), dtype=torch.bool, device=dev)
            else:
                ch = ch if isinstance(ch, torch.Tensor) else _tuple_to_dev_i64(ch, dev)
                ch_mask = tensor_scope_mask(ch, bsz if ch.ndim == 2 else 1, inter_size, dev)
            dis = dis | (token_mask[:, :, None] & ch_mask[:, None, :])
        out = _call_proj(down_proj, acts * (~dis).reshape_as(acts).to(acts.dtype))
        whole = whole | dis.all(dim=-1)
        out = torch.where(whole.reshape(*hidden.shape[:-1], 1), 0, out)
    if not is_replay:
        n = bsz * length
        req_state.op_counts.append(OpExecutionCount(f"ffn_dynamic_mask:{site}", "ref", n, n, n))
    return out


def execute_ffn_skips(
    rt: Any,
    *,
    req_state: RequestState,
    site: str,
    hidden: torch.Tensor,
    domain: str,
    skips: Sequence[Skip],
    run_native_ffn: Callable[[torch.Tensor], torch.Tensor],
    gate_proj: Any,
    up_proj: Any,
    down_proj: Any,
    act_fn: Callable[[torch.Tensor], torch.Tensor],
    inter_size: int,
    seq_dim: int = 1,
    in_map: ModalityMap | None = None,
    is_replay: bool = False,
    low_rank_branch: Any = None,
    want_down_in: bool = False,
) -> torch.Tensor:
    """Execute `*.ffn` `Skip` actions (`OpSkip`, `MWOP` `ffn_channel`, and `LowRankFFN` `rank` axis)."""
    dev = hidden.device
    dim = seq_dim if seq_dim >= 0 else hidden.ndim + seq_dim
    seq_len = int(hidden.shape[dim])
    mmap = (in_map if in_map is not None else req_state.current_map(domain)).to_device(dev)

    if any(isinstance(v, torch.Tensor) for sk in skips for v in (sk.region.channels, sk.region.token_scope)):
        return execute_dynamic_ffn(
            rt, req_state=req_state, site=site, hidden=hidden, mmap=mmap, skips=skips,
            gate_proj=gate_proj, up_proj=up_proj, down_proj=down_proj, act_fn=act_fn,
            inter_size=inter_size, run_native_ffn=run_native_ffn, is_replay=is_replay,
            want_down_in=want_down_in, low_rank_branch=low_rank_branch,
        )

    if all(is_all(s.region.channels) and s.region.experts is None for s in skips):
        if len(skips) == 1:
            if hidden.ndim == 3 and dim == 1 and (hidden.shape[0] > 1 or mmap.has_padding):
                bsz, s_len, width = hidden.shape
                flat_h = hidden.reshape(bsz * s_len, width)
                act_cnt, active_idx, _ = rt._resolve_block_skip_active_indices(mmap, skips[0], bsz * s_len, dev)
                if act_cnt == 0:
                    if not is_replay:
                        req_state.op_counts.append(OpExecutionCount(f"ffn_skip:{site}", "accel", bsz * s_len, bsz * s_len, 0))
                    return torch.zeros_like(hidden)
                if active_idx is None or act_cnt == bsz * s_len:
                    return run_native_ffn(hidden)
                h_sub, _ = SELECT_TOKENS_OP(flat_h, active_idx, seq_dim=0, prefer_ref=rt.prefer_ref)
                sub_out = run_native_ffn(h_sub.unsqueeze(0)).squeeze(0)
                merged, op_cnt = COMPACT_SCATTER_OP(torch.zeros_like(flat_h), sub_out, active_idx, seq_dim=0, prefer_ref=rt.prefer_ref)
                if not is_replay:
                    req_state.op_counts.append(op_cnt)
                return merged.view(bsz, s_len, width)

            act_cnt, active_idx, _ = rt._resolve_block_skip_active_indices(mmap, skips[0], seq_len, dev)
            if act_cnt == 0:
                if not is_replay:
                    n_tok = int(hidden.numel() // hidden.shape[-1])
                    req_state.op_counts.append(OpExecutionCount(f"ffn_skip:{site}", "accel", n_tok, n_tok, 0))
                return torch.zeros_like(hidden)
            if active_idx is None or act_cnt == seq_len:
                return run_native_ffn(hidden)
            h_sub, _ = SELECT_TOKENS_OP(hidden, active_idx, seq_dim=dim, prefer_ref=rt.prefer_ref)
            sub_out = run_native_ffn(h_sub)
            merged, op_cnt = COMPACT_SCATTER_OP(
                torch.zeros_like(hidden), sub_out, active_idx, seq_dim=dim, prefer_ref=rt.prefer_ref
            )
            if not is_replay:
                req_state.op_counts.append(op_cnt)
            return merged
        bsz_u = int(hidden.shape[0]) if (hidden.ndim == 3 and dim == 1) else 1
        s_len_u = int(hidden.shape[dim])
        skip_u = torch.zeros((bsz_u, s_len_u), dtype=torch.bool, device=dev)
        for sk_i in skips:
            skip_u = skip_u | scope_mask_2d(req_state, mmap, default_scope(sk_i.region.token_scope), bsz_u, s_len_u, dev)
        keep_u = ~skip_u
        full_out_u = run_native_ffn(hidden)
        keep_exp = keep_u.unsqueeze(-1) if (hidden.ndim == 3 and dim == 1) else keep_u.reshape(-1, 1)
        return torch.where(keep_exp, full_out_u, torch.zeros_like(full_out_u))

    has_rank_skip = any(s.region.channel_axis == "rank" for s in skips)
    if has_rank_skip and low_rank_branch is None:
        raise ConfigValidationError(f"Skip(channel_axis='rank') at {site!r} requires an active LowRankFFNReplace.")

    b_scopes = ffn_bucket_scopes()
    ch_map = _cached_ffn_channel_map(
        rt, site=site, phase=req_state.phase, skips=skips, width=inter_size, axis_name="ffn_channel", bucket_scopes=b_scopes
    )
    all_same_ch = len({ch_map[k] for k in b_scopes}) == 1
    first_ch = ch_map[b_scopes[0]]

    if low_rank_branch is not None:
        r_w = int(low_rank_branch.rank)
        r_map = (
            _cached_ffn_channel_map(
                rt, site=site, phase=req_state.phase, skips=skips, width=r_w, axis_name="rank", bucket_scopes=b_scopes, apply_inv=False
            )
            if has_rank_skip
            else {k: tuple(range(r_w)) for k in b_scopes}
        )
        all_same_r = len({r_map[k] for k in b_scopes}) == 1
        first_r = r_map[b_scopes[0]]
        if all_same_ch and all_same_r and not mmap.has_padding:
            n_tok = int(hidden.numel() // hidden.shape[-1])
            c_sel = None if len(first_ch) == inter_size else _tuple_to_dev_i64(first_ch, dev)
            r_sel = None if len(first_r) == r_w else _tuple_to_dev_i64(first_r, dev)
            out = low_rank_branch.forward_subset(hidden, ch_sel=c_sel, rank_sel=r_sel, prefer_ref=rt.prefer_ref)
            if not is_replay:
                req_state.op_counts.append(OpExecutionCount("low_rank_ffn_subset", "ref" if rt.prefer_ref else "accel", n_tok, n_tok, n_tok))
            return out
        if mmap.host_modality_counts is None:
            raise ConfigValidationError(
                f"ModalityMap.host_modality_counts is required for modality-partitioned LowRankFFN Skip at {site!r}."
            )
        flat_h = hidden.reshape(-1, hidden.shape[-1]) if (hidden.ndim == 3 and dim == 1) else hidden
        out_flat = torch.zeros_like(flat_h)
        for b_sc in b_scopes:
            cnt_b, idx_b = _scope_bucket_indices(req_state, mmap, b_sc, dev)
            if cnt_b <= 0 or not ch_map[b_sc] or not r_map[b_sc]:
                continue
            c_sel = None if len(ch_map[b_sc]) == inter_size else _tuple_to_dev_i64(ch_map[b_sc], dev)
            r_sel = None if len(r_map[b_sc]) == r_w else _tuple_to_dev_i64(r_map[b_sc], dev)
            b_out = low_rank_branch.forward_subset(flat_h.index_select(0, idx_b), ch_sel=c_sel, rank_sel=r_sel, prefer_ref=rt.prefer_ref)
            out_flat = out_flat.index_copy(0, idx_b, b_out.to(out_flat.dtype))
        if not is_replay:
            req_state.op_counts.append(
                OpExecutionCount("low_rank_ffn_subset", "ref" if rt.prefer_ref else "accel", mmap.num_tokens, mmap.num_tokens, mmap.host_valid_count)
            )
        return out_flat.view_as(hidden) if (hidden.ndim == 3 and dim == 1) else out_flat

    if all_same_ch and not mmap.has_padding:
        parts_uni = [(None, _tuple_to_dev_i64(first_ch, dev))]
        out, op_cnt = FFN_SUBSET_OP(hidden, gate_proj, up_proj, down_proj, act_fn, inter_size, parts_uni, seq_dim=dim, prefer_ref=rt.prefer_ref)
        if not is_replay:
            req_state.op_counts.append(op_cnt)
        return out

    if mmap.host_modality_counts is None:
        raise ConfigValidationError(
            f"ModalityMap.host_modality_counts is required for modality-partitioned FFN Skip at {site!r} "
            "(populate modality_counts on upstream TokenPrune)."
        )
    parts_mm: list[tuple[torch.Tensor | None, torch.Tensor]] = []
    single_full_ch: tuple[int, ...] | None = None
    active_buckets = 0
    for b_sc in b_scopes:
        cnt_b, idx_b = _scope_bucket_indices(req_state, mmap, b_sc, dev)
        if cnt_b > 0:
            active_buckets += 1
            if not ch_map[b_sc]:
                continue
            if cnt_b == mmap.num_tokens and not mmap.has_padding:
                single_full_ch = ch_map[b_sc]
            parts_mm.append((idx_b, _tuple_to_dev_i64(ch_map[b_sc], dev)))
    if not parts_mm:
        if not is_replay:
            req_state.op_counts.append(OpExecutionCount(f"ffn_skip:{site}", "accel", mmap.num_tokens, mmap.num_tokens, 0))
        return torch.zeros_like(hidden)
    if active_buckets == 1 and single_full_ch is not None:
        out, op_cnt = FFN_SUBSET_OP(
            hidden, gate_proj, up_proj, down_proj, act_fn, inter_size, [(None, _tuple_to_dev_i64(single_full_ch, dev))],
            seq_dim=dim, prefer_ref=rt.prefer_ref,
        )
    elif hidden.ndim == 3 and dim == 1 and (hidden.shape[0] > 1 or mmap.has_padding):
        bsz_h, s_h, w_h = hidden.shape
        out_2d, op_cnt = FFN_SUBSET_OP(
            hidden.reshape(bsz_h * s_h, w_h), gate_proj, up_proj, down_proj, act_fn, inter_size, parts_mm, seq_dim=0, prefer_ref=rt.prefer_ref
        )
        out = out_2d.view(bsz_h, s_h, w_h)
    else:
        out, op_cnt = FFN_SUBSET_OP(
            hidden, gate_proj, up_proj, down_proj, act_fn, inter_size, parts_mm, seq_dim=dim, prefer_ref=rt.prefer_ref
        )
    if not is_replay:
        req_state.op_counts.append(op_cnt)
    return out
