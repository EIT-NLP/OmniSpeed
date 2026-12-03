# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Physical `KVPrune` (`evict` / `merge`) cache storage transformations for `LayeredCache`.

Layer L1 (`omnispeed.core`): depends ONLY on Python standard library and `torch`.
Extracted from `omnispeed.core.state` to keep `state.py` well under the 950-line budget.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from typing import Any

import torch

from omnispeed.core.types import BackendCapabilityError, ConfigValidationError, KVPrune, OpExecutionCount


def apply_kv_prune_impl(cache: Any, layer_idx: int, action: KVPrune) -> OpExecutionCount:
    """Fast-lane non-sequence-changing KV eviction/merge on `layer_idx` (`logical_clock` unchanged)."""
    if getattr(cache, "_loop_cache", None) is not None and action.call_key is not None:
        return cache._loop_cache.apply_kv_prune(layer_idx, action)
    if cache._layer_state_types[layer_idx] != "token_kv_cache":
        raise ConfigValidationError(f"KVPrune requires 'token_kv_cache' at layer {layer_idx}.")
    if action.heads != "all":
        raise BackendCapabilityError("Per-head ragged KV lengths are not supported in Slice 1b; use heads='all'.")
    used = cache._layer_lengths[layer_idx]
    k_cur, v_cur = cache._k_store[layer_idx], cache._v_store[layer_idx]
    if k_cur is None or v_cur is None or used == 0:
        bsz_empty = int(k_cur.shape[0]) if k_cur is not None else 1
        return OpExecutionCount("kv_prune", "accel", used * bsz_empty, used * bsz_empty, used * bsz_empty)

    dev = k_cur.device
    bsz = int(k_cur.shape[0])
    h_kv = int(k_cur.shape[1]) if cache._mode == "dynamic" else int(k_cur.shape[2])
    tags_2d = cache.get_kv_scope_tags_2d(layer_idx)
    vmask = cache._kv_valid_mask[layer_idx]

    if action.kind == "evict":
        assert action.keep_indices is not None
        keep = action.keep_indices.to(device=dev, dtype=torch.int64)
        new_len = int(keep.shape[-1])
        if new_len > used:
            raise ConfigValidationError(f"KVPrune keep_indices length {new_len} exceeds cached length {used}.")
        is_batch_2d = keep.ndim == 2 and action.batch_aligned
        if is_batch_2d and int(keep.shape[0]) != bsz:
            raise ConfigValidationError(
                f"Batch-aligned KVPrune keep_indices shape[0]={int(keep.shape[0])} != batch_size={bsz}."
            )
        if keep.ndim == 2 and not is_batch_2d:
            if vmask is not None:
                raise ConfigValidationError("Per-head 2D KVPrune eviction is not supported on padded LayeredCache.")
            if int(keep.shape[0]) != h_kv:
                raise ConfigValidationError(
                    f"2D KVPrune keep_indices shape[0]={int(keep.shape[0])} != num_kv_heads={h_kv}."
                )
        if vmask is not None and action.sample_counts is None:
            raise ConfigValidationError("KVPrune eviction on padded LayeredCache requires exact sample_counts.")
        if action.sample_counts is not None and len(action.sample_counts) != bsz:
            raise ConfigValidationError(
                f"KVPrune.sample_counts length {len(action.sample_counts)} != batch_size={bsz}."
            )
        if cache._mode == "dynamic":
            if keep.ndim == 1:
                cache._k_store[layer_idx] = k_cur.index_select(2, keep)
                cache._v_store[layer_idx] = v_cur.index_select(2, keep)
            elif is_batch_2d:
                idx_4d = keep.view(bsz, 1, new_len, 1).expand(bsz, h_kv, new_len, k_cur.shape[3])
                cache._k_store[layer_idx] = torch.gather(k_cur, 2, idx_4d)
                cache._v_store[layer_idx] = torch.gather(v_cur, 2, idx_4d)
            else:
                idx_4d = keep.view(1, h_kv, new_len, 1).expand(bsz, h_kv, new_len, k_cur.shape[3])
                cache._k_store[layer_idx] = torch.gather(k_cur, 2, idx_4d)
                cache._v_store[layer_idx] = torch.gather(v_cur, 2, idx_4d)
        else:
            if keep.ndim == 1:
                sel_k = k_cur[:, :used].index_select(1, keep)
                sel_v = k_cur.new_empty(0) if new_len == 0 else v_cur[:, :used].index_select(1, keep)
            elif is_batch_2d:
                idx_4d = keep.view(bsz, new_len, 1, 1).expand(bsz, new_len, h_kv, k_cur.shape[3])
                sel_k = torch.gather(k_cur[:, :used], 1, idx_4d)
                sel_v = torch.gather(v_cur[:, :used], 1, idx_4d)
            else:
                idx_4d = keep.transpose(0, 1).view(1, new_len, h_kv, 1).expand(bsz, new_len, h_kv, k_cur.shape[3])
                sel_k = torch.gather(k_cur[:, :used], 1, idx_4d)
                sel_v = torch.gather(v_cur[:, :used], 1, idx_4d)
            if new_len > 0:
                k_cur[:, :new_len].copy_(sel_k)
                v_cur[:, :new_len].copy_(sel_v)
            if new_len < used:
                k_cur[:, new_len:used].zero_()
                v_cur[:, new_len:used].zero_()
        cap_meta = cache._max_cache_len_val or 0
        if tags_2d is not None and (
            tags_2d.shape[1] == used or (cache._static_tags_allocated[layer_idx] and tags_2d.shape[1] >= used)
        ):
            t_pre = tags_2d[:, :used].to(dev)
            if keep.ndim == 1:
                t_new = t_pre.index_select(1, keep).expand(bsz, -1)
                cache._set_static_or_dyn_tags(layer_idx, t_new, cap_meta)
            elif is_batch_2d:
                t_new = torch.gather(t_pre.expand(bsz, -1), 1, keep)
                cache._set_static_or_dyn_tags(layer_idx, t_new, cap_meta)
            elif cache._static_tags_allocated[layer_idx]:
                tags_2d.zero_()
            else:
                cache._kv_scope_tags[layer_idx] = None
        pos_2d = cache.get_kv_src_pos_2d(layer_idx)
        if pos_2d is not None and (
            pos_2d.shape[1] == used or (cache._static_pos_allocated[layer_idx] and pos_2d.shape[1] >= used)
        ):
            p_pre = pos_2d[:, :used].to(dev)
            if keep.ndim == 1:
                p_new = p_pre.index_select(1, keep).expand(bsz, -1)
                cache._set_static_or_dyn_src_pos(layer_idx, p_new, cap_meta)
            elif is_batch_2d:
                p_new = torch.gather(p_pre.expand(bsz, -1), 1, keep)
                cache._set_static_or_dyn_src_pos(layer_idx, p_new, cap_meta)
            elif cache._static_pos_allocated[layer_idx]:
                pos_2d.zero_()
            else:
                cache._kv_src_pos[layer_idx] = None
        if vmask is not None and vmask.shape[-1] == used:
            if keep.ndim == 1:
                cache._kv_valid_mask[layer_idx] = vmask.index_select(-1, keep.to(vmask.device))
            elif is_batch_2d:
                cache._kv_valid_mask[layer_idx] = torch.gather(vmask, 1, keep.to(vmask.device))
        m_prev = cache._kv_mass[layer_idx] if hasattr(cache, "_kv_mass") else None
        if m_prev is not None and int(m_prev.shape[-1]) >= used:
            m_sl = m_prev[:, :used].to(dev)
            if keep.ndim == 1:
                cache._kv_mass[layer_idx] = m_sl.index_select(1, keep)
            elif is_batch_2d:
                cache._kv_mass[layer_idx] = torch.gather(m_sl.expand(bsz, -1), 1, keep)
            else:
                cache._kv_mass[layer_idx] = None
        if action.sample_counts is not None:
            cache._sample_kv_lengths[layer_idx] = action.sample_counts
        elif keep.ndim == 2 and not is_batch_2d:
            cache._sample_kv_lengths[layer_idx] = None
        elif cache._sample_kv_lengths[layer_idx] is not None:
            cache._sample_kv_lengths[layer_idx] = (new_len,) * bsz
    else:
        if vmask is not None:
            raise ConfigValidationError("KVPrune(kind='merge') is not supported on padded LayeredCache.")
        assert action.src_to_dst is not None and action.num_out is not None
        dst = action.src_to_dst.to(device=dev, dtype=torch.int64)
        new_len = int(action.num_out)
        if int(dst.shape[-1]) != used:
            raise ConfigValidationError(f"KVPrune merge src_to_dst length {int(dst.shape[-1])} != cached length {used}.")
        if dst.ndim == 2 and int(dst.shape[0]) != h_kv:
            raise ConfigValidationError(f"2D KVPrune src_to_dst shape[0]={int(dst.shape[0])} != num_kv_heads={h_kv}.")
        if cache._mode == "static" and new_len > cache._max_cache_len_val:
            raise ConfigValidationError(
                f"KVPrune merge num_out={new_len} exceeds static max_cache_len={cache._max_cache_len_val}."
            )
        dst_2d = dst.unsqueeze(0).expand(h_kv, used) if dst.ndim == 1 else dst
        valid = (dst_2d >= 0) & (dst_2d < new_len)
        safe_dst = torch.where(valid, dst_2d, torch.full_like(dst_2d, new_len))
        if action.weights is None:
            cnt = torch.zeros((h_kv, new_len + 1), dtype=torch.float32, device=dev)
            cnt.scatter_add_(1, safe_dst, valid.to(torch.float32))
            eff_w = torch.where(valid, 1.0 / cnt.gather(1, safe_dst).clamp(min=1.0), 0.0)
        else:
            w_in = action.weights.to(device=dev, dtype=torch.float32)
            w_2d = w_in.unsqueeze(0).expand(h_kv, used) if w_in.ndim == 1 else w_in
            w_raw = torch.where(valid, w_2d, 0.0)
            w_sum = torch.zeros((h_kv, new_len + 1), dtype=torch.float32, device=dev)
            w_sum.scatter_add_(1, safe_dst, w_raw)
            eff_w = torch.where(valid, w_raw / w_sum.gather(1, safe_dst).clamp(min=1e-12), 0.0)
        if cache._mode == "dynamic":
            kb = torch.zeros((bsz, h_kv, new_len + 1, k_cur.shape[3]), dtype=torch.float32, device=dev)
            vb = torch.zeros_like(kb)
            idx_4d = safe_dst.view(1, h_kv, used, 1).expand(bsz, h_kv, used, k_cur.shape[3])
            w_view = eff_w.view(1, h_kv, used, 1)
            kb.scatter_add_(2, idx_4d, k_cur.to(torch.float32) * w_view)
            vb.scatter_add_(2, idx_4d, v_cur.to(torch.float32) * w_view)
            cache._k_store[layer_idx] = kb[:, :, :new_len].to(k_cur.dtype)
            cache._v_store[layer_idx] = vb[:, :, :new_len].to(v_cur.dtype)
        else:
            kb = torch.zeros((bsz, new_len + 1, h_kv, k_cur.shape[3]), dtype=torch.float32, device=dev)
            vb = torch.zeros_like(kb)
            idx_4d = safe_dst.transpose(0, 1).view(1, used, h_kv, 1).expand(bsz, used, h_kv, k_cur.shape[3])
            w_view = eff_w.transpose(0, 1).view(1, used, h_kv, 1)
            kb.scatter_add_(1, idx_4d, k_cur[:, :used].to(torch.float32) * w_view)
            vb.scatter_add_(1, idx_4d, v_cur[:, :used].to(torch.float32) * w_view)
            if new_len > 0:
                k_cur[:, :new_len].copy_(kb[:, :new_len].to(k_cur.dtype))
                v_cur[:, :new_len].copy_(vb[:, :new_len].to(v_cur.dtype))
            if new_len < used:
                k_cur[:, new_len:used].zero_()
                v_cur[:, new_len:used].zero_()
        cap_meta = cache._max_cache_len_val or 0
        reps: torch.Tensor | None = None
        if dst.ndim == 1:
            rep_buf = torch.full((new_len + 1,), used, dtype=torch.int64, device=dev)
            src_pos_idx = torch.arange(used, dtype=torch.int64, device=dev)
            v1 = (dst >= 0) & (dst < new_len)
            s1 = torch.where(v1, dst, torch.full_like(dst, new_len))
            rep_buf.scatter_reduce_(
                0, s1, torch.where(v1, src_pos_idx, torch.full_like(src_pos_idx, used)), reduce="amin", include_self=True
            )
            reps = rep_buf[:new_len].clamp(max=max(0, used - 1))
        if tags_2d is not None and (
            tags_2d.shape[1] == used or (cache._static_tags_allocated[layer_idx] and tags_2d.shape[1] >= used)
        ):
            if reps is not None:
                cache._set_static_or_dyn_tags(layer_idx, tags_2d[:, :used].to(dev).index_select(1, reps).expand(bsz, -1), cap_meta)
            elif cache._static_tags_allocated[layer_idx]:
                tags_2d.zero_()
            else:
                cache._kv_scope_tags[layer_idx] = None
        pos_2d_m = cache.get_kv_src_pos_2d(layer_idx)
        if pos_2d_m is not None and (
            pos_2d_m.shape[1] == used or (cache._static_pos_allocated[layer_idx] and pos_2d_m.shape[1] >= used)
        ):
            if reps is not None:
                cache._set_static_or_dyn_src_pos(layer_idx, pos_2d_m[:, :used].to(dev).index_select(1, reps).expand(bsz, -1), cap_meta)
            elif cache._static_pos_allocated[layer_idx]:
                pos_2d_m.zero_()
            else:
                cache._kv_src_pos[layer_idx] = None
        m_prev_m = cache._kv_mass[layer_idx] if hasattr(cache, "_kv_mass") else None
        if m_prev_m is not None and int(m_prev_m.shape[-1]) >= used:
            if dst.ndim == 1:
                m_src = m_prev_m[:, :used].to(device=dev, dtype=torch.float32)
                m_acc = torch.zeros((bsz, new_len + 1), dtype=torch.float32, device=dev)
                v_m = (dst >= 0) & (dst < new_len)
                sd_1d = torch.where(v_m, dst, torch.full_like(dst, new_len))
                m_acc.scatter_add_(1, sd_1d[None, :].expand(bsz, -1), torch.where(v_m[None, :], m_src, 0.0))
                cache._kv_mass[layer_idx] = m_acc[:, :new_len]
            else:
                cache._kv_mass[layer_idx] = None
        cache._kv_valid_mask[layer_idx] = None
        cache._sample_kv_lengths[layer_idx] = None

    cache._layer_lengths[layer_idx] = new_len
    if cache._seqused_k_gpu[layer_idx] is not None:
        if action.sample_counts is not None and len(action.sample_counts) == bsz:
            for b_i, sc_b in enumerate(action.sample_counts):
                cache._seqused_k_gpu[layer_idx][b_i].fill_(int(sc_b))
        else:
            cache._seqused_k_gpu[layer_idx].fill_(new_len)
    return OpExecutionCount("kv_prune", "accel", used * bsz, new_len * bsz, new_len * bsz)


__all__ = ["apply_kv_prune_impl"]
