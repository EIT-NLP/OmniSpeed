# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Static fixed-address BSHD KV pool helpers for `LayeredCache`.

Layer L1 (`omnispeed.core`): depends ONLY on Python standard library and `torch`.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from typing import Any

import torch

from omnispeed.core._recurrent_cache import RecurrentLayerState
from omnispeed.core.types import ConfigValidationError


def adopt_dynamic_prefix_impl(dst: Any, src: Any) -> Any:
    """Copy variable-length Prefill KV from `src` into `dst`'s fixed-address static buffers and zero unused tails.

    For `B > 1` padded prefixes (or post-`KVPrune` masks), left-aligns each sample's valid KV entries into
    `[0 .. valid_b)` and sets per-sample `seqused_k[b] = valid_b` while preserving existing buffer addresses.
    For `recurrent_conv_state` layers, copies `(conv_state, recurrent_state)` in-place into fixed-address pools.
    """
    if dst._mode != "static" or dst._max_cache_len_val is None:
        raise ConfigValidationError("adopt_dynamic_prefix target cache must be in 'static' mode.")
    if len(src._layer_state_types) != len(dst._layer_state_types):
        raise ConfigValidationError("Source and target LayeredCache layer counts do not match.")
    cap = dst._max_cache_len_val
    ref_k = next((t for t in src._k_store if t is not None), None)
    ref_v = next((t for t in src._v_store if t is not None), None)

    for i, st_kind in enumerate(dst._layer_state_types):
        if st_kind != "token_kv_cache":
            src_rec = src._recurrent_states[i]
            dst_rec = dst._recurrent_states[i]
            if isinstance(dst_rec, RecurrentLayerState) and dst_rec.static_allocated:
                if isinstance(src_rec, RecurrentLayerState):
                    if (
                        tuple(src_rec.conv_state.shape) == tuple(dst_rec.conv_state.shape)
                        and tuple(src_rec.recurrent_state.shape) == tuple(dst_rec.recurrent_state.shape)
                    ):
                        if src_rec.initialized:
                            dst_rec.copy_from(src_rec.conv_state, src_rec.recurrent_state, initialized=True)
                        else:
                            dst_rec.zero_in_place()
                    else:
                        dst._recurrent_states[i] = RecurrentLayerState(
                            conv_state=src_rec.conv_state.clone(),
                            recurrent_state=src_rec.recurrent_state.clone(),
                            static_allocated=True,
                            initialized=src_rec.initialized,
                        )
                else:
                    dst_rec.zero_in_place()
            elif isinstance(src_rec, RecurrentLayerState):
                dst._recurrent_states[i] = RecurrentLayerState(
                    conv_state=src_rec.conv_state.clone(),
                    recurrent_state=src_rec.recurrent_state.clone(),
                    static_allocated=True,
                    initialized=src_rec.initialized,
                )
            else:
                dst._recurrent_states[i] = src_rec
            continue
        if dst.is_kv_quant_layer(i):
            src_qb = src._kv4_buffers[i] if i < len(src._kv4_buffers) else None
            dst_qb = dst._kv4_buffers[i]
            used_q = src._layer_lengths[i]
            if used_q > cap:
                raise ConfigValidationError(
                    f"Dynamic KV-4bit prefix length {used_q} at layer {i} exceeds static max_cache_len={cap}."
                )
            if src_qb is not None:
                if dst_qb is None or not dst_qb.static_allocated or dst_qb.batch_size != src_qb.batch_size:
                    dst_qb = dst.ensure_kv4_buffer(
                        i,
                        batch_size=src_qb.batch_size,
                        num_kv_heads=src_qb.num_kv_heads,
                        head_dim=src_qb.head_dim,
                        min_tokens=cap,
                        dtype=src_qb.dtype,
                        device=src_qb.device,
                    )
                dst_qb.copy_from_in_place(src_qb)
                dst._layer_lengths[i] = used_q
                dst._sample_kv_lengths[i] = src._sample_kv_lengths[i]
                dst._kv_valid_mask[i] = None
            else:
                if dst_qb is not None:
                    dst_qb.zero_in_place()
                dst._layer_lengths[i] = 0
                dst._sample_kv_lengths[i] = None
                dst._kv_valid_mask[i] = None
            continue
        used = src._layer_lengths[i]
        if used > cap:
            raise ConfigValidationError(
                f"Dynamic prefix length {used} at layer {i} exceeds static max_cache_len={cap}."
            )
        sk, sv = src._k_store[i], src._v_store[i]
        src_k_bshd = sk.transpose(1, 2) if (sk is not None and src._mode == "dynamic") else sk
        src_v_bshd = sv.transpose(1, 2) if (sv is not None and src._mode == "dynamic") else sv

        k_buf, v_buf = dst._k_store[i], dst._v_store[i]
        if k_buf is None or v_buf is None:
            tmpl_k = src_k_bshd if src_k_bshd is not None else (
                ref_k.transpose(1, 2) if (ref_k is not None and src._mode == "dynamic") else ref_k
            )
            tmpl_v = src_v_bshd if src_v_bshd is not None else (
                ref_v.transpose(1, 2) if (ref_v is not None and src._mode == "dynamic") else ref_v
            )
            if tmpl_k is None or tmpl_v is None:
                dst._layer_lengths[i] = 0
                if dst._seqused_k_gpu[i] is not None:
                    dst._seqused_k_gpu[i].zero_()
                continue
            bsz, _, n_kv, h_dim = tmpl_k.shape
            k_buf = torch.zeros((bsz, cap, n_kv, h_dim), dtype=tmpl_k.dtype, device=tmpl_k.device)
            v_buf = torch.zeros((bsz, cap, n_kv, h_dim), dtype=tmpl_v.dtype, device=tmpl_v.device)
            dst._k_store[i], dst._v_store[i] = k_buf, v_buf
        elif int(k_buf.shape[0]) != int(
            (src_k_bshd if src_k_bshd is not None else (ref_k if ref_k is not None else k_buf)).shape[0]
        ):
            bsz = int((src_k_bshd if src_k_bshd is not None else ref_k).shape[0])  # type: ignore[union-attr]
            _, _, n_kv, h_dim = k_buf.shape
            k_buf = torch.zeros((bsz, cap, n_kv, h_dim), dtype=k_buf.dtype, device=k_buf.device)
            v_buf = torch.zeros((bsz, cap, n_kv, h_dim), dtype=v_buf.dtype, device=v_buf.device)
            dst._k_store[i], dst._v_store[i] = k_buf, v_buf

        bsz = int(k_buf.shape[0])
        dev = k_buf.device
        src_vm = src._kv_valid_mask[i]
        src_sc = src._sample_kv_lengths[i]
        src_tg = src.get_kv_scope_tags_2d(i)
        src_pos = getattr(src, "_kv_src_pos", [None] * len(dst._layer_state_types))[i]
        src_mass = getattr(src, "_kv_mass", [None] * len(dst._layer_state_types))[i]

        k_buf.zero_()
        v_buf.zero_()
        seq_cur = dst.get_seqused_k(i, dev, bsz)

        def _clear_meta_slot(layer_i: int) -> None:
            if dst._static_tags_allocated[layer_i] and dst._kv_scope_tags[layer_i] is not None:
                dst._kv_scope_tags[layer_i].zero_()
            else:
                dst._kv_scope_tags[layer_i] = None
            if dst._static_pos_allocated[layer_i] and dst._kv_src_pos[layer_i] is not None:
                dst._kv_src_pos[layer_i].zero_()
            else:
                dst._kv_src_pos[layer_i] = None
            dst._kv_mass[layer_i] = None

        if used > 0 and src_k_bshd is not None and src_v_bshd is not None:
            k_in = src_k_bshd[:, :used].to(device=dev, dtype=k_buf.dtype)
            v_in = src_v_bshd[:, :used].to(device=dev, dtype=v_buf.dtype)
            if src_vm is not None and (src_sc is None or any(c != used for c in src_sc)):
                vm = src_vm[:, :used].to(device=dev, dtype=torch.bool)
                order = torch.argsort((~vm).to(torch.uint8), dim=1, stable=True)
                idx_4d = order[:, :, None, None].expand_as(k_in)
                k_buf[:, :used].copy_(torch.gather(k_in, 1, idx_4d))
                v_buf[:, :used].copy_(torch.gather(v_in, 1, idx_4d))
                col = torch.arange(used, device=dev, dtype=torch.int64)[None, :]
                cnt_t = vm.to(torch.int32).sum(dim=1)
                tail_mask = col >= cnt_t.to(torch.int64)[:, None]
                k_buf[:, :used].masked_fill_(tail_mask[:, :, None, None], 0)
                v_buf[:, :used].masked_fill_(tail_mask[:, :, None, None], 0)
                seq_cur.copy_(cnt_t)
                if src_sc is None:
                    raise ConfigValidationError(
                        f"Host sample_kv_lengths is required alongside kv_valid_mask on layer {i} for zero-sync static compaction."
                    )
                eff_sc = tuple(int(c) for c in src_sc)
                dst._layer_lengths[i] = max(eff_sc) if eff_sc else 0
                dst._sample_kv_lengths[i] = eff_sc
                dst._kv_valid_mask[i] = None
                if src_tg is not None and int(src_tg.shape[1]) >= used:
                    tg_comp = torch.gather(src_tg[:, :used].to(dev).expand(bsz, -1), 1, order).masked_fill(tail_mask, 0)
                    dst._set_static_or_dyn_tags(i, tg_comp, cap)
                elif dst._static_tags_allocated[i] and dst._kv_scope_tags[i] is not None:
                    dst._kv_scope_tags[i].zero_()
                else:
                    dst._kv_scope_tags[i] = None
                if src_pos is not None and int(src_pos.shape[-1]) >= used:
                    p2 = src_pos.unsqueeze(0) if src_pos.ndim == 1 else src_pos
                    p_comp = torch.gather(p2[:, :used].to(dev).expand(bsz, -1), 1, order).masked_fill(tail_mask, 0)
                    dst._set_static_or_dyn_src_pos(i, p_comp, cap)
                elif dst._static_pos_allocated[i] and dst._kv_src_pos[i] is not None:
                    dst._kv_src_pos[i].zero_()
                else:
                    dst._kv_src_pos[i] = None
                if src_mass is not None and int(src_mass.shape[-1]) >= used:
                    m2 = src_mass.unsqueeze(0) if src_mass.ndim == 1 else src_mass
                    dst._kv_mass[i] = torch.gather(m2[:, :used].to(dev).expand(bsz, -1), 1, order).masked_fill(tail_mask, 1.0)
                else:
                    dst._kv_mass[i] = None
            else:
                k_buf[:, :used].copy_(k_in)
                v_buf[:, :used].copy_(v_in)
                if src_sc is not None and len(src_sc) == bsz and any(c != used for c in src_sc):
                    seq_cur.copy_(torch.tensor(src_sc, dtype=torch.int32, device=dev))  # check_public: allow-cold-sync
                    dst._layer_lengths[i] = max(src_sc) if src_sc else 0
                else:
                    seq_cur.fill_(used)
                    dst._layer_lengths[i] = used
                dst._kv_valid_mask[i] = None
                dst._sample_kv_lengths[i] = src_sc
                if src_tg is not None and int(src_tg.shape[1]) >= used:
                    dst._set_static_or_dyn_tags(i, src_tg[:, :used].to(dev).expand(bsz, -1).clone(), cap)
                elif dst._static_tags_allocated[i] and dst._kv_scope_tags[i] is not None:
                    dst._kv_scope_tags[i].zero_()
                else:
                    dst._kv_scope_tags[i] = None
                if src_pos is not None and int(src_pos.shape[-1]) >= used:
                    p2 = src_pos.unsqueeze(0) if src_pos.ndim == 1 else src_pos
                    dst._set_static_or_dyn_src_pos(i, p2[:, :used].to(dev).expand(bsz, -1).clone(), cap)
                elif dst._static_pos_allocated[i] and dst._kv_src_pos[i] is not None:
                    dst._kv_src_pos[i].zero_()
                else:
                    dst._kv_src_pos[i] = None
                if src_mass is not None and int(src_mass.shape[-1]) >= used:
                    m2 = src_mass.unsqueeze(0) if src_mass.ndim == 1 else src_mass
                    dst._kv_mass[i] = m2[:, :used].to(dev).expand(bsz, -1).clone()
                else:
                    dst._kv_mass[i] = None
        else:
            seq_cur.zero_()
            dst._layer_lengths[i] = 0
            dst._kv_valid_mask[i] = None
            dst._sample_kv_lengths[i] = None
            _clear_meta_slot(i)

    dst._logical_clock = src._logical_clock
    if dst._logical_clock_buf is not None:
        dst._logical_clock_buf.fill_(src._logical_clock)
    dst.rope_deltas = src.rope_deltas.clone() if src.rope_deltas is not None else None
    dst._had_vis_sample = src._had_vis_sample.clone() if src._had_vis_sample is not None else None
    src_med = getattr(src, "_had_media_sample", None)
    dst._had_media_sample = src_med.clone() if isinstance(src_med, torch.Tensor) else None
    dst._src_clk_samples = getattr(src, "_src_clk_samples", None)
    dst.corrupted = src.corrupted
    return dst


def build_static_additive_mask_impl(
    cache: Any,
    layer_idx: int,
    q_len: int,
    *,
    batch_size: int,
    dtype: torch.dtype,
    device: torch.device,
    q_valid_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Build zero-sync `[B, 1, q_len, max_cache_len]` additive float mask BEFORE `update()`.

    Note: Passing a 4D additive float mask to PyTorch SDPA switches execution from FlashAttention
    to Memory-Efficient Attention (~3.8% full-model drift on Qwen2.5-VL-7B). Use ONLY for CPU
    unit tests or non-Flash fallback; production Decode Graphs use `aten._flash_attention_forward`
    varlen `seqused_k`.
    """
    if cache._mode != "static" or cache._max_cache_len_val is None:
        raise ConfigValidationError("build_static_additive_mask requires static cache mode.")
    cap = cache._max_cache_len_val
    l_past = cache.layer_length_tensor(layer_idx, device, batch_size)[:, None, None, None]
    q_idx = torch.arange(q_len, device=device, dtype=torch.int64)[None, None, :, None]
    slot_idx = torch.arange(cap, device=device, dtype=torch.int64)[None, None, None, :]
    causal = slot_idx <= (l_past + q_idx)
    kv_valid = cache._kv_valid_mask[layer_idx]
    if kv_valid is None and q_valid_mask is None:
        allow = causal
    else:
        past_phys = cache._layer_lengths[layer_idx]
        eff_q = (
            q_valid_mask.to(device=device, dtype=torch.bool)
            if q_valid_mask is not None
            else torch.ones((batch_size, q_len), dtype=torch.bool, device=device)
        )
        p_val = (
            kv_valid[:, :past_phys].to(device=device, dtype=torch.bool)
            if (kv_valid is not None and past_phys > 0)
            else torch.ones((batch_size, past_phys), dtype=torch.bool, device=device)
        )
        used_val = torch.cat([p_val, eff_q], dim=1) if past_phys > 0 else eff_q
        pad_tail = max(0, cap - int(used_val.shape[1]))
        full_kv_val = torch.cat(
            [used_val[:, :cap], torch.zeros((batch_size, pad_tail), dtype=torch.bool, device=device)], dim=1
        )
        allow = (eff_q[:, None, :, None] & full_kv_val[:, None, None, :] & causal) | (
            (~eff_q[:, None, :, None]) & (slot_idx == (l_past + q_idx))
        )
    zero = torch.zeros((), dtype=dtype, device=device)
    neg_inf = torch.full((), torch.finfo(dtype).min, dtype=dtype, device=device)
    return torch.where(allow, zero, neg_inf)


def update_static_kv_impl(
    cache: Any,
    key_states: torch.Tensor,
    value_states: torch.Tensor,
    layer_idx: int,
    *,
    advance_host: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Append `[B, H_kv, q_len, D]` states into fixed-address BSHD static buffers."""
    assert cache._max_cache_len_val is not None
    bsz, num_kv_heads, q_len, head_dim = key_states.shape
    dev = key_states.device
    if advance_host and cache._layer_lengths[layer_idx] + q_len > cache._max_cache_len_val:
        raise ConfigValidationError(
            f"Static LayeredCache overflow at layer {layer_idx}: "
            f"{cache._layer_lengths[layer_idx]} + {q_len} > max_cache_len={cache._max_cache_len_val}."
        )

    k_buf = cache._k_store[layer_idx]
    v_buf = cache._v_store[layer_idx]
    if k_buf is None or v_buf is None:
        k_buf = torch.zeros((bsz, cache._max_cache_len_val, num_kv_heads, head_dim), dtype=key_states.dtype, device=dev)
        v_buf = torch.zeros((bsz, cache._max_cache_len_val, num_kv_heads, head_dim), dtype=value_states.dtype, device=dev)
        cache._k_store[layer_idx] = k_buf
        cache._v_store[layer_idx] = v_buf
    elif k_buf.device != dev:
        k_buf = k_buf.to(dev)
        v_buf = v_buf.to(dev)
        cache._k_store[layer_idx] = k_buf
        cache._v_store[layer_idx] = v_buf

    cursor = cache.get_seqused_k(layer_idx, dev, bsz)
    if q_len > 0:
        k_bshd = key_states.transpose(1, 2)
        v_bshd = value_states.transpose(1, 2)
        offsets = torch.arange(q_len, device=dev, dtype=torch.int64)[None, :]
        write_pos = (cursor.to(torch.int64)[:, None] + offsets)[:, :, None, None].expand_as(k_bshd)
        k_buf.scatter_(1, write_pos, k_bshd)
        v_buf.scatter_(1, write_pos, v_bshd)
        cursor.add_(q_len)
        if advance_host:
            cache._layer_lengths[layer_idx] += q_len
            if cache._sample_kv_lengths[layer_idx] is not None and cache._kv_valid_mask[layer_idx] is None:
                cache._sample_kv_lengths[layer_idx] = tuple(c + q_len for c in cache._sample_kv_lengths[layer_idx])

    return k_buf.transpose(1, 2), v_buf.transpose(1, 2)


__all__ = [
    "adopt_dynamic_prefix_impl",
    "build_static_additive_mask_impl",
    "update_static_kv_impl",
]
