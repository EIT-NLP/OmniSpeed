# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Sequence-changing stream (`Select / Merge / Restore`), replay, and `B>=1` block-skip helpers.

Layer L4 (`omnispeed._runtime.stream`): internal companion to `omnispeed.runtime`.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from typing import Any, Callable, Hashable, Literal

import torch

from omnispeed._runtime.op_ctx import actions_equal, default_scope, extract_round_idx, is_all, trace_scope_str
from omnispeed.compressors.ops import (
    COMPACT_SCATTER_OP,
    LINEAR_MERGE_OP,
    RESTORE_TOKENS_OP,
    SELECT_TOKENS_OP,
    TOKEN_MIX_OP,
)
from omnispeed.core._alignment import normalize_logits_to_keep_cold
from omnispeed.core.layout import DeltaStatus, Modality, ModalityMap, compute_padded_slot_indices
from omnispeed.core.modality import ModalityCode, scope_modality_codes
from omnispeed.core.state import ReplayRecord, RequestState, SiteContext
from omnispeed.core.types import (
    Action,
    ConfigValidationError,
    PlanConflictError,
    Skip,
    Replace,
    TokenPrune,
)


def align_shift_labels_impl(
    *,
    req_state: RequestState,
    src_domain: str,
    src_version: int,
    dst_domain: str,
    orig_shift_labels: torch.Tensor,
    logits_to_keep: int | torch.Tensor = 0,
) -> torch.Tensor:
    """Align pre-shifted `labels[:, 1:]` to surviving sequence across `B>=1` and verify dropped `== -100`."""
    lbl_dev = orig_shift_labels.device
    delta = req_state.layout_graph.compose_path(src_domain, src_version, dst_domain)
    flat_orig = orig_shift_labels.reshape(-1)
    d_old_to_new = delta.old_to_new.to(lbl_dev)
    intact = delta.status.to(lbl_dev) == int(DeltaStatus.INTACT)
    ok = ((flat_orig == -100) | intact).all()

    if torch.compiler.is_compiling():
        torch._assert_async(ok)
    elif ok.is_cuda:
        req_state.metadata.setdefault("_pending_cuda_checks", []).append(
            (ok, "TokenPrune dropped or merged a position carrying a supervised target (shift_labels != -100).")
        )
    elif not bool(ok):  # check_public: allow-cold-sync
        raise ConfigValidationError(
            "TokenPrune dropped or merged a position carrying a supervised target (shift_labels != -100)."
        )

    bsz = int(orig_shift_labels.shape[0])
    orig_len = int(orig_shift_labels.shape[1])
    pre_norm = req_state.metadata.get("_norm_logits_to_keep")
    if pre_norm is not None:
        pos_2d, val_2d, _ = pre_norm
        p_dev = pos_2d.to(device=lbl_dev, dtype=torch.int64).clamp(0, max(0, orig_len - 1))
        return orig_shift_labels.gather(1, p_dev).masked_fill(~val_2d.to(lbl_dev), -100)

    if isinstance(logits_to_keep, torch.Tensor):
        norm_lk = normalize_logits_to_keep_cold(logits_to_keep, bsz=bsz, orig_seq_len=orig_len, device=lbl_dev)
        assert norm_lk is not None
        pos_2d, val_2d = norm_lk
        b_off = (torch.arange(bsz, device=lbl_dev, dtype=torch.int64) * orig_len)[:, None]
        flat_pos = (b_off + pos_2d).clamp(0, max(0, int(d_old_to_new.shape[0]) - 1))
        ok_lk = ((~val_2d) | (d_old_to_new.gather(0, flat_pos.reshape(-1)).view_as(pos_2d) >= 0)).all()
        if torch.compiler.is_compiling():
            torch._assert_async(ok_lk)
        elif ok_lk.is_cuda:
            req_state.metadata.setdefault("_pending_cuda_checks", []).append(
                (ok_lk, "Tensor logits_to_keep references a pruned position.")
            )
        elif not bool(ok_lk):  # check_public: allow-cold-sync
            raise ConfigValidationError("Tensor logits_to_keep references a pruned position.")
        return orig_shift_labels.gather(1, pos_2d).masked_fill(~val_2d, -100)

    if isinstance(logits_to_keep, int) and logits_to_keep > 0 and (req_state.phase == "train" or req_state.metadata.get("_output_origin_align", False)):
        k_orig = min(int(logits_to_keep), orig_len)
        return orig_shift_labels[:, orig_len - k_orig :]

    if delta.num_out == 0:
        return orig_shift_labels.new_empty((bsz, 0))
    dst = torch.where(intact & (d_old_to_new >= 0), d_old_to_new, torch.full_like(d_old_to_new, delta.num_out))
    lbl_buf = torch.full((delta.num_out + 1,), -100, dtype=orig_shift_labels.dtype, device=lbl_dev)
    lbl_buf.scatter_reduce_(
        0, dst, torch.where(intact, flat_orig, torch.full_like(flat_orig, -100)), reduce="amax", include_self=True
    )
    compact = lbl_buf[: delta.num_out].view(bsz, delta.num_out // bsz)
    return compact[:, -logits_to_keep:] if (isinstance(logits_to_keep, int) and logits_to_keep > 0) else compact


def build_replay_record(
    in_map: ModalityMap,
    actions: tuple[Action, ...],
    out_map: ModalityMap | None = None,
    *,
    force_recompute_weights: bool = False,
) -> ReplayRecord:
    has_grad_w = any(
        isinstance(a, TokenPrune)
        and (
            (a.weights is not None and a.weights.requires_grad)
            or (a.values is not None and a.values.requires_grad)
            or (a.restore_values is not None and a.restore_values.requires_grad)
            or (
                force_recompute_weights
                and (a.kind in ("merge", "mix") or (a.kind == "restore" and a.restore_mode == "value"))
            )
        )
        for a in actions
    )
    detached: list[Action] = []
    for a in actions:
        if isinstance(a, TokenPrune) and a.kind == "merge" and a.src_to_dst is not None and a.num_out is not None and a.position_policy is not None:
            detached.append(
                TokenPrune.merge(
                    a.src_to_dst.detach(),
                    a.weights.detach() if a.weights is not None else None,
                    num_out=a.num_out,
                    position_policy=a.position_policy,
                    rep_indices=a.rep_indices.detach() if a.rep_indices is not None else None,
                    normalize_weights=a.normalize_weights,
                    sample_counts=a.sample_counts,
                    media_counts=a.media_counts,
                    chunk_counts=a.chunk_counts,
                    modality_counts=a.modality_counts,
                    sample_modality_counts=a.sample_modality_counts,
                )
            )
        elif isinstance(a, TokenPrune) and a.kind == "mix" and a.row_idx is not None and a.col_idx is not None and a.weights is not None and a.num_out is not None:
            detached.append(
                TokenPrune.mix(
                    a.row_idx.detach(),
                    a.col_idx.detach(),
                    a.weights.detach(),
                    num_out=a.num_out,
                    values=a.values.detach() if a.values is not None else None,
                    position_policy=a.position_policy or "weighted_mean",
                    rep_indices=a.rep_indices.detach() if a.rep_indices is not None else None,
                    normalize_weights=a.normalize_weights,
                    sample_counts=a.sample_counts,
                    media_counts=a.media_counts,
                    chunk_counts=a.chunk_counts,
                    modality_counts=a.modality_counts,
                    sample_modality_counts=a.sample_modality_counts,
                )
            )
        elif isinstance(a, TokenPrune) and a.kind == "select" and a.keep_indices is not None:
            detached.append(
                TokenPrune.select(
                    a.keep_indices.detach(),
                    position_policy=a.position_policy or "keep_native",
                    repack_merger_unit=a.repack_merger_unit,
                    sample_counts=a.sample_counts,
                    media_counts=a.media_counts,
                    chunk_counts=a.chunk_counts,
                    modality_counts=a.modality_counts,
                    sample_modality_counts=a.sample_modality_counts,
                )
            )
        else:
            detached.append(a)
    return ReplayRecord(in_map.version, in_map, tuple(detached), has_grad_w, output_map=out_map)


def commit_token_prune_impl(
    rt: Any,
    req_state: RequestState,
    domain: str,
    hidden: torch.Tensor,
    action: TokenPrune,
    *,
    site: str,
    call_key: Hashable,
    seq_dim: int,
    is_replay: bool,
    in_map: ModalityMap | None = None,
    compressor_idx: int = -1,
    timing: str = "pre",
) -> tuple[torch.Tensor, ModalityMap]:
    base_map = in_map if (is_replay and in_map is not None) else (in_map if in_map is not None else req_state.current_map(domain))
    mmap = base_map.to_device(hidden.device)
    unit = mmap.merge_unit
    dim = seq_dim if seq_dim >= 0 else hidden.ndim + seq_dim

    if action.kind == "select":
        if not is_replay:
            req_state.step_cache.setdefault(("_restore_anchor", domain, site), mmap)
        assert action.keep_indices is not None
        keep = action.keep_indices.detach()
        if unit > 1 and not action.repack_merger_unit:
            if int(keep.shape[0]) % unit != 0:
                raise ConfigValidationError(f"Select keep_indices length {int(keep.shape[0])} violates merge_unit={unit}.")
            if rt._debug_checks and not keep.is_cuda and int(keep.shape[0]) > 0:
                grp = keep.view(-1, unit)
                off = torch.arange(unit, device=keep.device, dtype=keep.dtype)[None, :]
                if not bool(((grp - grp[:, :1]) == off).all()):  # check_public: allow-cold-sync
                    raise ConfigValidationError(f"Select keep_indices broke {unit}-patch group contiguity.")
        with torch.no_grad():
            new_map, delta = mmap.apply_select(
                keep,
                repack_merger_unit=action.repack_merger_unit,
                updated_modality_counts=action.modality_counts,
                updated_media_counts=action.media_counts,
                updated_chunk_counts=action.chunk_counts,
                sample_counts=action.sample_counts,
                updated_sample_modality_counts=action.sample_modality_counts,
            )
            dst_slots: torch.Tensor | None = None
            out_seq: int | None = None
            if new_map.layout == "padded_3d" and (new_map.batch_size > 1 or new_map.has_padding) and new_map.host_sample_valid_counts is not None:
                out_seq = new_map.seq_len or 0
                dst_slots = compute_padded_slot_indices(new_map.batch_size, out_seq, new_map.host_sample_valid_counts, new_map.pad_side, hidden.device)
        out_h, op_cnt = SELECT_TOKENS_OP(
            hidden, keep, seq_dim=dim, dst_slots=dst_slots, out_seq_len=out_seq, prefer_ref=rt.prefer_ref
        )
        if not is_replay:
            req_state.layout_graph.add_edge(delta, new_map)
            req_state.op_counts.append(op_cnt)
            if rt._trace_enabled and rt._trace_recorder is not None and not rt._trace_suspended and 0 <= compressor_idx < len(rt._compressors):
                rt._trace_recorder.record_action(
                    phase=req_state.phase, domain=domain, site=site, timing=timing,
                    compressor_idx=compressor_idx, compressor=rt._compressors[compressor_idx],
                    action=action, in_map=mmap, out_map=new_map, backend=op_cnt.backend, detail=action.kind,
                )
            req_state.transform_coindexed_streams(
                domain, kind="select", in_map=mmap, new_map=new_map, delta=delta, site=site,
                keep_indices=keep, dst_slots=dst_slots, out_seq_len=out_seq,
                record_restore_anchor=(site in rt.plan.restore_anchor_sites()),
            )
            if ("_replay_map", domain) in req_state.step_cache:
                req_state.step_cache[("_replay_map", domain)] = new_map
        else:
            req_state.step_cache[("_replay_map", domain)] = new_map
        return out_h, new_map

    if action.kind == "merge":
        is_anc = site in rt.plan.restore_anchor_sites()
        if is_anc and not is_replay:
            anc_key = ("_restore_anchor", domain, site)
            if anc_key not in req_state.step_cache:
                req_state.step_cache[anc_key] = mmap
        assert action.src_to_dst is not None and action.num_out is not None and action.position_policy is not None
        with torch.no_grad():
            new_map, delta, _ = mmap.apply_merge(
                action.src_to_dst.detach(),
                action.weights.detach() if action.weights is not None else None,
                num_out=action.num_out,
                position_policy=action.position_policy,
                rep_indices=action.rep_indices.detach() if action.rep_indices is not None else None,
                updated_modality_counts=action.modality_counts,
                updated_media_counts=action.media_counts,
                updated_chunk_counts=action.chunk_counts,
                sample_counts=action.sample_counts,
                updated_sample_modality_counts=action.sample_modality_counts,
            )
            dst_slots = None
            out_seq = None
            if new_map.layout == "padded_3d" and (new_map.batch_size > 1 or new_map.has_padding) and new_map.host_sample_valid_counts is not None:
                out_seq = new_map.seq_len or 0
                dst_slots = compute_padded_slot_indices(new_map.batch_size, out_seq, new_map.host_sample_valid_counts, new_map.pad_side, hidden.device)
        out_h, op_cnt = LINEAR_MERGE_OP(
            hidden,
            action.src_to_dst,
            action.weights,
            num_out=action.num_out,
            seq_dim=dim,
            dst_slots=dst_slots,
            out_seq_len=out_seq,
            normalize_weights=action.normalize_weights,
            prefer_ref=rt.prefer_ref,
        )
        if not is_replay:
            req_state.layout_graph.add_edge(delta, new_map)
            req_state.op_counts.append(op_cnt)
            if rt._trace_enabled and rt._trace_recorder is not None and not rt._trace_suspended and 0 <= compressor_idx < len(rt._compressors):
                rt._trace_recorder.record_action(
                    phase=req_state.phase, domain=domain, site=site, timing=timing,
                    compressor_idx=compressor_idx, compressor=rt._compressors[compressor_idx],
                    action=action, in_map=mmap, out_map=new_map, backend=op_cnt.backend, detail=action.kind,
                )
            if action.rep_indices is not None:
                req_state.step_cache[("_merge_reps", domain, new_map.version)] = action.rep_indices.detach()
            wb_m = [action.weights]
            req_state.step_cache[("_coidx_w", call_key, site, "merge")] = wb_m
            req_state.transform_coindexed_streams(
                domain, kind="merge", in_map=mmap, new_map=new_map, delta=delta, site=site,
                src_to_dst=action.src_to_dst, weights=wb_m, num_out=action.num_out,
                normalize_weights=action.normalize_weights,
                dst_slots=dst_slots, out_seq_len=out_seq, record_restore_anchor=is_anc,
            )
            if ("_replay_map", domain) in req_state.step_cache:
                req_state.step_cache[("_replay_map", domain)] = new_map
        else:
            wb_prev = req_state.step_cache.get(("_coidx_w", call_key, site, "merge"))
            if isinstance(wb_prev, list):
                wb_prev[0] = action.weights
            req_state.step_cache[("_replay_map", domain)] = new_map
        return out_h, new_map

    if action.kind == "mix":
        if not is_replay:
            req_state.step_cache.setdefault(("_restore_anchor", domain, site), mmap)
        assert action.row_idx is not None and action.col_idx is not None and action.weights is not None and action.num_out is not None
        with torch.no_grad():
            new_map, delta, _ = mmap.apply_mix(
                action.row_idx.detach(),
                action.col_idx.detach(),
                action.weights.detach(),
                num_out=action.num_out,
                position_policy=action.position_policy or "weighted_mean",
                rep_indices=action.rep_indices.detach() if action.rep_indices is not None else None,
                updated_modality_counts=action.modality_counts,
                updated_media_counts=action.media_counts,
                updated_chunk_counts=action.chunk_counts,
                sample_counts=action.sample_counts,
                updated_sample_modality_counts=action.sample_modality_counts,
            )
            dst_slots = None
            out_seq = None
            if new_map.layout == "padded_3d" and (new_map.batch_size > 1 or new_map.has_padding) and new_map.host_sample_valid_counts is not None:
                out_seq = new_map.seq_len or 0
                dst_slots = compute_padded_slot_indices(new_map.batch_size, out_seq, new_map.host_sample_valid_counts, new_map.pad_side, hidden.device)
        out_h, op_cnt = TOKEN_MIX_OP(
            hidden,
            action.row_idx,
            action.col_idx,
            action.weights,
            num_out=action.num_out,
            normalize_weights=action.normalize_weights,
            seq_dim=dim,
            values=action.values,
            dst_slots=dst_slots,
            out_seq_len=out_seq,
            prefer_ref=rt.prefer_ref,
        )
        if not is_replay:
            req_state.layout_graph.add_edge(delta, new_map)
            req_state.op_counts.append(op_cnt)
            if rt._trace_enabled and rt._trace_recorder is not None and not rt._trace_suspended and 0 <= compressor_idx < len(rt._compressors):
                rt._trace_recorder.record_action(
                    phase=req_state.phase, domain=domain, site=site, timing=timing,
                    compressor_idx=compressor_idx, compressor=rt._compressors[compressor_idx],
                    action=action, in_map=mmap, out_map=new_map, backend=op_cnt.backend, detail=action.kind,
                )
            wb_x = [action.weights]
            req_state.step_cache[("_coidx_w", call_key, site, "mix")] = wb_x
            req_state.transform_coindexed_streams(
                domain, kind="mix", in_map=mmap, new_map=new_map, delta=delta, site=site,
                row_idx=action.row_idx, col_idx=action.col_idx, weights=wb_x,
                num_out=action.num_out, normalize_weights=action.normalize_weights,
                custom_transform=(action.values is not None),
                dst_slots=dst_slots, out_seq_len=out_seq,
                record_restore_anchor=(site in rt.plan.restore_anchor_sites()),
            )
            if ("_replay_map", domain) in req_state.step_cache:
                req_state.step_cache[("_replay_map", domain)] = new_map
        else:
            wb_prev_x = req_state.step_cache.get(("_coidx_w", call_key, site, "mix"))
            if isinstance(wb_prev_x, list):
                wb_prev_x[0] = action.weights
            req_state.step_cache[("_replay_map", domain)] = new_map
        return out_h, new_map

    if action.kind == "restore":
        assert action.restore_from_site is not None
        src_site = action.restore_from_site
        snap_key = ("_restore_snap", call_key, site, src_site)
        if is_replay and snap_key in req_state.step_cache:
            new_to_old, anchor_map, new_map = req_state.step_cache[snap_key]
            delta_res = None
        else:
            with torch.no_grad():
                anc_key = ("_restore_anchor", domain, src_site)
                anchor_map = req_state.step_cache.get(anc_key)
                if not isinstance(anchor_map, ModalityMap):
                    raise ConfigValidationError(
                        f"TokenPrune.restore({src_site!r}) at {site!r} found no upstream temporary merge anchor in domain {domain!r}."
                    )
                bubble_delta = req_state.layout_graph.compose_path(domain, anchor_map.version, domain, mmap.version)
                new_map, delta_res, new_to_old = mmap.apply_restore(
                    anchor_map=anchor_map,
                    bubble_delta=bubble_delta,
                    allow_missing=(action.restore_mode == "value"),
                    pending_checks=req_state.metadata.setdefault("_pending_cuda_checks", []),
                )
                req_state.layout_graph.add_edge(delta_res, new_map)
                req_state.step_cache[("_restore_info", domain, new_map.version)] = anchor_map.version
            if torch.is_grad_enabled() or req_state.phase == "train":
                req_state.step_cache[snap_key] = (new_to_old.detach(), anchor_map, new_map)
        out_h, op_cnt = RESTORE_TOKENS_OP(
            hidden,
            new_to_old,
            seq_dim=dim,
            valid_mask=anchor_map.valid_mask,
            out_seq_len=anchor_map.seq_len,
            values=action.restore_values if action.restore_mode == "value" else None,
            prefer_ref=rt.prefer_ref,
        )
        if not is_replay:
            req_state.op_counts.append(op_cnt)
            if rt._trace_enabled and rt._trace_recorder is not None and not rt._trace_suspended and 0 <= compressor_idx < len(rt._compressors):
                rt._trace_recorder.record_action(
                    phase=req_state.phase, domain=domain, site=site, timing=timing,
                    compressor_idx=compressor_idx, compressor=rt._compressors[compressor_idx],
                    action=action, in_map=mmap, out_map=new_map, backend=op_cnt.backend, detail=action.kind,
                )
            if delta_res is not None:
                req_state.transform_coindexed_streams(
                    domain, kind="restore", in_map=mmap, new_map=new_map, delta=delta_res, site=site,
                    new_to_old=new_to_old, out_seq_len=anchor_map.seq_len, restore_from_site=src_site,
                )
            if ("_replay_map", domain) in req_state.step_cache:
                req_state.step_cache[("_replay_map", domain)] = new_map
        else:
            req_state.step_cache[("_replay_map", domain)] = new_map
        return out_h, new_map

    raise ConfigValidationError(f"Unsupported TokenPrune.kind={action.kind!r}.")


def _run_batched_block_drop(
    rt: Any,
    *,
    req_state: RequestState,
    mmap: ModalityMap,
    block_skip: Skip,
    cur_h: torch.Tensor,
    run_native: Callable[[torch.Tensor, torch.Tensor | None], Any],
    returns_tuple: bool,
    output_attentions: bool,
    any_pre_replay: bool,
) -> Any:
    """Execute `B > 1` `Skip(target='block', kv_mode='drop')` with per-sample repacking and scatter."""
    dev = cur_h.device
    bsz, seq_len, width = cur_h.shape
    scope = block_skip.region.token_scope
    from omnispeed.core.modality import canonical_scope, media_modalities, scope_modality_codes
    from omnispeed.core.regions import modality_mask
    from omnispeed._runtime.ops import scope_mask_2d

    dynamic = isinstance(scope, torch.Tensor)
    if dynamic and (scope.dtype == torch.bool or mmap.has_padding):
        if block_skip.kv_mode == "drop":
            raise ConfigValidationError(
                "Dynamic Tensor block skip with kv_mode='drop' is unsupported for bool masks or padded batches; use kv_mode='keep' or None."
            )
        raw = run_native(cur_h, None)
        native_h = raw[0] if returns_tuple else raw
        raw_w = raw[1] if (returns_tuple and len(raw) > 1) else None
        skip = scope_mask_2d(req_state, mmap, scope, bsz, seq_len, dev)
        out = torch.where(skip[:, :, None], cur_h, native_h)
        return ((out, raw_w) if output_attentions else (out,)) if returns_tuple else out
    if dynamic:
        if scope.dtype not in (torch.int32, torch.int64):
            raise ConfigValidationError("Batched block drop requires fixed [B, K] integer indices.")
        if bsz == 1 and scope.ndim == 1:
            scope = scope.unsqueeze(0)
        if scope.ndim != 2 or scope.shape[0] != bsz:
            raise ConfigValidationError("Batched block drop requires fixed [B, K] integer indices.")
        if mmap.host_sample_valid_counts is None:
            raise ConfigValidationError("Batched block drop requires host per-sample valid counts.")
        drop_mods = ()
        sc_norm = None
        act_sample_counts = tuple(max(0, sv - scope.shape[1]) for sv in mmap.host_sample_valid_counts)
    else:
        sc_norm = canonical_scope(default_scope(scope))
        if sc_norm == "all":
            raise ConfigValidationError("B > 1 partial BlockDropSkip requires a partial scope.")
        if sc_norm == "text":
            drop_mods = (Modality.TEXT, Modality.SYSTEM)
        elif sc_norm == "media":
            drop_mods = media_modalities()
        else:
            codes = scope_modality_codes(sc_norm)
            if codes is None:
                raise ConfigValidationError(f"Unsupported B > 1 Skip(token_scope={scope!r}).")
            drop_mods = codes
        if mmap.host_sample_valid_counts is None or mmap.host_sample_modality_counts is None:
            raise ConfigValidationError(f"Host per-sample modality counts required for B > 1 Skip(token_scope={scope!r}).")
        act_sample_counts = tuple(
            max(0, sv - (mmap.count(drop_mods, sample=b) or 0))
            for b, sv in enumerate(mmap.host_sample_valid_counts)
        )
    total_act = sum(act_sample_counts)
    s_act = max(act_sample_counts) if act_sample_counts else 0
    if total_act == 0 or s_act == 0:
        return (cur_h, None) if (returns_tuple and output_attentions) else ((cur_h,) if returns_tuple else cur_h)

    mod_d = mmap.modality.to(dev)
    if dynamic:
        is_dropped = scope_mask_2d(req_state, mmap, scope, bsz, seq_len, dev).reshape(-1)
    elif sc_norm == "media":
        is_dropped = (mod_d != int(Modality.PAD)) & (mod_d != int(Modality.TEXT)) & (mod_d != int(Modality.SYSTEM))
    else:
        is_dropped = modality_mask(mod_d, [int(m) for m in drop_mods])
    is_active = mmap.valid_mask.to(dev) & (~is_dropped)
    src_flat_idx = torch.argsort((~is_active).to(torch.uint8), stable=True)[:total_act]

    with torch.no_grad():
        sub_mod_cnts = {m: (0 if m in drop_mods else c) for m, c in mmap.host_modality_counts.items()} if mmap.host_modality_counts is not None and not dynamic else None
        sub_unp_cnts = {m: (0 if m in drop_mods else c) for m, c in mmap.host_unprotected_modality_counts.items()} if mmap.host_unprotected_modality_counts is not None and not dynamic else None
        sub_s_mod = tuple({m: (0 if m in drop_mods else c) for m, c in d.items()} for d in mmap.host_sample_modality_counts) if not dynamic else None
        sub_s_prot = (
            tuple(
                max(0, act_sample_counts[b] - sum(0 if m in drop_mods else c for m, c in mmap.host_sample_unprotected_modality_counts[b].items()))
                for b in range(bsz)
            )
            if mmap.host_sample_unprotected_modality_counts is not None and not dynamic
            else None
        )
        sub_prot_tot = sum(sub_s_prot) if sub_s_prot is not None else None
        sub_map, dst_slots, _ = mmap.to_device(dev)._scatter_compact_to_padded(
            next_ver=mmap.version,
            sample_counts=act_sample_counts,
            compact_media=mmap.media_id.to(dev).index_select(0, src_flat_idx),
            compact_chunk=mmap.chunk_id.to(dev).index_select(0, src_flat_idx),
            compact_mod=mmap.modality.to(dev).index_select(0, src_flat_idx),
            compact_prot=mmap.protected.to(dev).index_select(0, src_flat_idx),
            compact_coords=mmap.native_coords.to(dev).index_select(1, src_flat_idx),
            compact_mass=mmap.mass.to(dev).index_select(0, src_flat_idx),
            mod_counts=sub_mod_cnts,
            unprot_counts=sub_unp_cnts,
            media_counts=None,
            new_merge_unit=1,
            updated_sample_mod=sub_s_mod,
            protected_count_override=sub_prot_tot,
            sample_prot_override=sub_s_prot,
        )

    flat_in = cur_h.reshape(bsz * seq_len, width)
    compact_in = flat_in.index_select(0, src_flat_idx)
    sub_flat = torch.zeros((bsz * s_act, width), dtype=cur_h.dtype, device=dev).index_copy(0, dst_slots, compact_in)
    h_sub = sub_flat.view(bsz, s_act, width)

    prev_sub = req_state.step_cache.get(("_sub_block_map", mmap.domain))
    req_state.step_cache[("_sub_block_map", mmap.domain)] = (sub_map, src_flat_idx, dst_slots)
    try:
        sub_out = run_native(h_sub, None)
    finally:
        if prev_sub is None:
            req_state.step_cache.pop(("_sub_block_map", mmap.domain), None)
        else:
            req_state.step_cache[("_sub_block_map", mmap.domain)] = prev_sub

    sub_h = (sub_out[0] if returns_tuple else sub_out).reshape(bsz * s_act, width).index_select(0, dst_slots)
    merged_flat, op_cnt = COMPACT_SCATTER_OP(flat_in, sub_h, src_flat_idx, seq_dim=0, prefer_ref=rt.prefer_ref)
    merged_h = merged_flat.view(bsz, seq_len, width)
    if not any_pre_replay:
        req_state.op_counts.append(op_cnt)
    return ((merged_h, None) if output_attentions else (merged_h,)) if returns_tuple else merged_h


def execute_block_site_impl(
    rt: Any,
    *,
    req_state: RequestState,
    site: str,
    call_key: Hashable,
    hidden_states: torch.Tensor,
    domain: str,
    run_native: Callable[[torch.Tensor, torch.Tensor | None], Any],
    run_keep_kv: Callable[[torch.Tensor, torch.Tensor | None], Any] | None = None,
    output_attentions: bool = False,
    seq_dim: int = 1,
    returns_tuple: bool = True,
    in_map_override: ModalityMap | None = None,
    pre_post_hook_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> Any:
    """Execute block `pre` (`TokenPrune` / `Skip(block, drop|keep)`), native block, and block `post`."""
    cur_h = hidden_states
    prev_rep_map = req_state.step_cache.pop(("_replay_map", domain), None)
    try:
        r_idx = extract_round_idx(rt.plan, site, call_key)
        pre_entries = rt.plan.bindings_at(site, "pre", req_state.phase, round_idx=r_idx)
        block_skip: Skip | None = None
        block_op_replaces: list[tuple[int, Replace]] = []
        skip_map: ModalityMap | None = None
        any_pre_replay, cur_h = rt._run_read_only_hooks(
            pre_entries, site=site, timing="pre", call_key=call_key, cur_h=cur_h, domain=domain, req_state=req_state, in_map_override=in_map_override
        )

        cur_override = in_map_override
        for entry in pre_entries:
            if entry.binding.mode == "read_only":
                continue
            actions, is_replay, in_map = rt._eval_or_replay_actions(
                entry=entry, site=site, timing="pre", call_key=call_key, cur_h=cur_h, domain=domain, req_state=req_state, in_map_override=cur_override
            )
            any_pre_replay = any_pre_replay or is_replay
            step_in_map = in_map
            for act in actions:
                if isinstance(act, TokenPrune):
                    if block_op_replaces:
                        raise PlanConflictError("TokenPrune cannot follow block operator_replace in pre.")
                    cur_h, cur_override = commit_token_prune_impl(
                        rt, req_state, domain, cur_h, act, site=site, call_key=call_key, seq_dim=seq_dim, is_replay=is_replay, in_map=step_in_map,
                        compressor_idx=entry.compressor_idx, timing="pre",
                    )
                    step_in_map = cur_override
                    skip_map = None
                elif isinstance(act, Skip):
                    if act.region.target != "block" or act.kv_mode not in ("drop", "keep", None):
                        raise ConfigValidationError(f"Block Skip requires target='block', got {act!r}.")
                    if block_skip is not None and not actions_equal(block_skip, act):
                        raise PlanConflictError(f"Conflicting block Skip actions at {site!r}: {block_skip!r} vs {act!r}.")
                    block_skip = act
                    skip_map = in_map if is_replay else (cur_override or req_state.current_map(domain)).to_device(cur_h.device)
                    if rt._trace_enabled and rt._trace_recorder is not None and not is_replay and not rt._trace_suspended:
                        rt._trace_recorder.record_action(
                            phase=req_state.phase, domain=domain, site=site, timing="pre",
                            compressor_idx=entry.compressor_idx, compressor=rt._compressors[entry.compressor_idx],
                            action=act, in_map=skip_map, out_map=skip_map, backend="accel",
                            detail=f"scope={trace_scope_str(act.region.token_scope)},kv_mode={act.kv_mode}",
                        )
                elif isinstance(act, Replace) and act.replace_kind == "operator_replace" and act.region.target == "block":
                    block_op_replaces.append((entry.compressor_idx, act))
                    if rt._trace_enabled and rt._trace_recorder is not None and not is_replay and not rt._trace_suspended:
                        rep_map = in_map if is_replay else (cur_override or req_state.current_map(domain)).to_device(cur_h.device)
                        rt._trace_recorder.record_action(
                            phase=req_state.phase, domain=domain, site=site, timing="pre",
                            compressor_idx=entry.compressor_idx, compressor=rt._compressors[entry.compressor_idx],
                            action=act, in_map=rep_map, out_map=rep_map, backend="accel", detail=act.variant,
                        )
                else:
                    raise ConfigValidationError(f"Unsupported block pre-action {type(act).__name__}.")

        if len(block_op_replaces) > 1 or (block_op_replaces and block_skip is not None):
            raise PlanConflictError(f"Conflicting block operator_replace at {site!r}.")
        eff_body_map = (cur_override if cur_override is not None else req_state.current_map(domain)).to_device(cur_h.device)
        req_state.step_cache[("_replay_map", domain)] = eff_body_map
        seq_len = int(cur_h.shape[seq_dim])
        try:
            with rt.bind_active_request(req_state):
                if block_op_replaces:
                    from omnispeed._runtime.site_dispatch import run_block_operator
                    raw_out = run_block_operator(
                        rt, req_state=req_state, site=site, call_key=call_key, hidden=cur_h,
                        mmap=eff_body_map, producer=block_op_replaces[0], is_replay=any_pre_replay,
                        run_native=run_native, output_attentions=output_attentions,
                        returns_tuple=returns_tuple, seq_dim=seq_dim,
                    )
                elif block_skip is not None:
                    mmap = skip_map if skip_map is not None else eff_body_map
                    if mmap.layout == "padded_3d" and (mmap.batch_size > 1 or mmap.has_padding) and not is_all(block_skip.region.token_scope):
                        if block_skip.kv_mode == "keep":
                            if run_keep_kv is None:
                                raise ConfigValidationError(f"Site {site!r} does not support Skip(..., kv_mode='keep').")
                            req_state.step_cache[("_blk_replay", site)] = (any_pre_replay, mmap, block_skip)
                            raw_out = run_keep_kv(cur_h, None)
                        else:
                            raw_out = _run_batched_block_drop(
                                rt, req_state=req_state, mmap=mmap, block_skip=block_skip, cur_h=cur_h,
                                run_native=run_native, returns_tuple=returns_tuple, output_attentions=output_attentions, any_pre_replay=any_pre_replay,
                            )
                    else:
                        act_cnt, active_idx, mask_fallback = rt._resolve_block_skip_active_indices(mmap, block_skip, seq_len, cur_h.device)
                        if block_skip.kv_mode == "keep":
                            if run_keep_kv is None:
                                raise ConfigValidationError(f"Site {site!r} does not support Skip(..., kv_mode='keep').")
                            req_state.step_cache[("_blk_replay", site)] = (any_pre_replay, mmap, block_skip if mask_fallback else None)
                            eff_rows = torch.empty(0, dtype=torch.int64, device=cur_h.device) if act_cnt == 0 else active_idx
                            raw_out = run_keep_kv(cur_h, eff_rows)
                        elif mask_fallback:
                            if block_skip.kv_mode == "drop":
                                raise ConfigValidationError("Boolean block skip cannot physically drop KV.")
                            from omnispeed._runtime.ops import scope_mask_2d
                            native_out = run_native(cur_h, None)
                            native_h = native_out[0] if returns_tuple else native_out
                            native_w = native_out[1] if (returns_tuple and len(native_out) > 1) else None
                            bsz_eff = int(cur_h.shape[0]) if cur_h.ndim == 3 else 1
                            skip_mask = scope_mask_2d(req_state, mmap, block_skip.region.token_scope,
                                                      bsz_eff, seq_len, cur_h.device)
                            frozen_h = torch.where(skip_mask.reshape(*cur_h.shape[:-1], 1), cur_h, native_h)
                            raw_out = ((frozen_h, native_w) if output_attentions else (frozen_h,)) if returns_tuple else frozen_h
                        elif act_cnt == 0:
                            if not any_pre_replay:
                                rt.record_static_skip(req_state, site, cur_h)
                            raw_out = (cur_h, None) if (returns_tuple and output_attentions) else ((cur_h,) if returns_tuple else cur_h)
                        elif active_idx is None or act_cnt == seq_len:
                            raw_out = run_native(cur_h, None)
                        else:
                            h_sub, _ = SELECT_TOKENS_OP(cur_h, active_idx, seq_dim=seq_dim, prefer_ref=rt.prefer_ref)
                            sub_mod_1: dict[ModalityCode, int] | None = None
                            if mmap.host_modality_counts is not None and not isinstance(block_skip.region.token_scope, torch.Tensor):
                                sc_b1 = default_scope(block_skip.region.token_scope)
                                if sc_b1 == "text":
                                    sub_mod_1 = {m: c for m, c in mmap.host_modality_counts.items() if m not in (Modality.TEXT, Modality.SYSTEM) and c > 0}
                                else:
                                    sk_codes = scope_modality_codes(sc_b1)
                                    if sk_codes is not None:
                                        sub_mod_1 = {m: c for m, c in mmap.host_modality_counts.items() if m not in sk_codes and c > 0}
                            with torch.no_grad():
                                sub_map_1, _ = mmap.to_device(cur_h.device).apply_select(
                                    active_idx.detach(),
                                    updated_modality_counts=sub_mod_1,
                                    updated_sample_modality_counts=(sub_mod_1,) if sub_mod_1 is not None else None,
                                )
                            prev_sub_1 = req_state.step_cache.get(("_sub_block_map", domain))
                            req_state.step_cache[("_sub_block_map", domain)] = (sub_map_1, active_idx, None)
                            try:
                                sub_out = run_native(h_sub, active_idx)
                            finally:
                                if prev_sub_1 is None:
                                    req_state.step_cache.pop(("_sub_block_map", domain), None)
                                else:
                                    req_state.step_cache[("_sub_block_map", domain)] = prev_sub_1
                            sub_h = sub_out[0] if returns_tuple else sub_out
                            merged_h, op_cnt = COMPACT_SCATTER_OP(
                                cur_h, sub_h, active_idx, seq_dim=seq_dim, prefer_ref=rt.prefer_ref
                            )
                            if not any_pre_replay:
                                req_state.op_counts.append(op_cnt)
                            raw_out = ((merged_h, None) if output_attentions else (merged_h,)) if returns_tuple else merged_h
                else:
                    raw_out = run_native(cur_h, None)
        finally:
            rep_after = req_state.step_cache.pop(("_replay_map", domain), None)

        out_h = raw_out[0] if returns_tuple else raw_out
        if isinstance(rep_after, ModalityMap) and rep_after is not eff_body_map:
            post_in_map = rep_after.to_device(out_h.device)
        elif not any_pre_replay and req_state.current_map(domain).version != eff_body_map.version:
            post_in_map = req_state.current_map(domain).to_device(out_h.device)
        else:
            post_in_map = eff_body_map
        if pre_post_hook_fn is not None:
            out_h = pre_post_hook_fn(out_h)
        post_h = rt.execute_stream_site(
            req_state=req_state, site=site, timing="post", call_key=call_key,
            hidden=out_h, domain=domain, seq_dim=seq_dim, in_map_override=post_in_map,
        )
    finally:
        if prev_rep_map is None:
            req_state.step_cache.pop(("_replay_map", domain), None)
        else:
            req_state.step_cache[("_replay_map", domain)] = prev_rep_map
    if returns_tuple:
        if output_attentions:
            attn_w = raw_out[1] if (len(raw_out) > 1 and post_h.shape == out_h.shape) else None
            return (post_h, attn_w)
        return (post_h,)
    return post_h


def eval_or_replay_actions_impl(
    rt: Any,
    *,
    entry: Any,
    site: str,
    timing: Literal["pre", "post"],
    call_key: Hashable,
    cur_h: torch.Tensor,
    domain: str,
    req_state: RequestState,
    in_map_override: ModalityMap | None = None,
) -> tuple[tuple[Action, ...], bool, ModalityMap]:
    """Evaluate `Compressor` site actions or replay cached GC topology with fresh differentiable weights."""
    if rt._aux_read_only_depth > 0:
        in_m = (in_map_override if in_map_override is not None else req_state.current_map(domain)).to_device(cur_h.device)
        return (), False, in_m
    comp = rt._compressors[entry.compressor_idx]
    replay_key = (call_key, site, timing, entry.compressor_idx)
    if replay_key in req_state.replay_cache:
        rec = req_state.replay_cache[replay_key]
        in_map = rec.input_map.to_device(cur_h.device)
        if not rec.has_grad_weights:
            return rec.actions, True, in_map
        ctx = SiteContext(
            site=site, timing=timing, phase=req_state.phase, call_key=call_key,
            hidden=cur_h, modality_map=in_map, request_state=req_state, compressor_id=id(comp),
        )
        fresh_acts = rt._normalize_actions((comp.on_pre_site if timing == "pre" else comp.on_post_site)(ctx))
        replayed_list: list[Action] = []
        for saved, fresh in zip(rec.actions, fresh_acts):
            if (
                isinstance(saved, TokenPrune) and saved.kind == "merge"
                and saved.src_to_dst is not None and saved.num_out is not None and saved.position_policy is not None
                and isinstance(fresh, TokenPrune) and fresh.kind == "merge"
            ):
                replayed_list.append(
                    TokenPrune.merge(
                        saved.src_to_dst, fresh.weights, num_out=saved.num_out,
                        position_policy=saved.position_policy, rep_indices=saved.rep_indices,
                        normalize_weights=saved.normalize_weights,
                        sample_counts=saved.sample_counts, media_counts=saved.media_counts,
                        chunk_counts=saved.chunk_counts, modality_counts=saved.modality_counts,
                        sample_modality_counts=saved.sample_modality_counts,
                    )
                )
            elif (
                isinstance(saved, TokenPrune) and saved.kind == "mix"
                and saved.row_idx is not None and saved.col_idx is not None and saved.num_out is not None
                and isinstance(fresh, TokenPrune) and fresh.kind == "mix" and fresh.weights is not None
            ):
                replayed_list.append(
                    TokenPrune.mix(
                        saved.row_idx, saved.col_idx, fresh.weights, num_out=saved.num_out,
                        values=fresh.values, position_policy=saved.position_policy or "weighted_mean",
                        rep_indices=saved.rep_indices, normalize_weights=saved.normalize_weights,
                        sample_counts=saved.sample_counts,
                        media_counts=saved.media_counts, chunk_counts=saved.chunk_counts,
                        modality_counts=saved.modality_counts, sample_modality_counts=saved.sample_modality_counts,
                    )
                )
            elif (
                isinstance(saved, TokenPrune) and saved.kind == "restore" and saved.restore_mode == "value"
                and saved.restore_from_site is not None and isinstance(fresh, TokenPrune) and fresh.kind == "restore"
            ):
                replayed_list.append(TokenPrune.restore(saved.restore_from_site, mode="value", values=fresh.restore_values))
            else:
                replayed_list.append(saved)
        return tuple(replayed_list), True, in_map

    in_map = (in_map_override if in_map_override is not None else req_state.current_map(domain)).to_device(cur_h.device)
    if entry.binding.static_actions:
        actions = entry.binding.static_actions
    else:
        ver_before = cur_h._version if (rt._debug_checks and not torch.is_inference_mode_enabled()) else None
        ctx = SiteContext(
            site=site, timing=timing, phase=req_state.phase, call_key=call_key,
            hidden=cur_h, modality_map=in_map, request_state=req_state, compressor_id=id(comp),
        )
        actions = rt._normalize_actions((comp.on_pre_site if timing == "pre" else comp.on_post_site)(ctx))
        if ver_before is not None and cur_h._version != ver_before:
            raise ConfigValidationError(
                f"{type(comp).__name__} mutated ctx.hidden in-place at {site!r}; return an Action instead."
            )
    if (torch.is_grad_enabled() or req_state.phase == "train") and actions:
        force_recomp = (not entry.binding.static_actions) and (not torch.is_grad_enabled())
        req_state.replay_cache[replay_key] = build_replay_record(
            in_map, actions, force_recompute_weights=force_recomp
        )
    return actions, False, in_map
