# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""`Packed 1D Varlen` LLM execution (`llm_layout='packed_1d'`) for `B > 1` skewed Prefill / Train.

Layer L2 (`omnispeed.backbones`): depends ONLY on `omnispeed.core`, `torch`, and stdlib.
Packs `[B, S_pad, D]` once at `language_model` entry into `[1, Total_T, D] + cu_seqlens`,
executes all linear/MLP/RoPE/FA2 layers with `0` `PAD` waste (including across skewed mid-layer
`TokenPrune`), writes left-aligned per-sample KV into `LayeredCache` when `use_cache=True`,
and unpacks once at `language_model` exit back to `[B, S_out, D]`.

Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from typing import Any, Callable

import torch
from torch import nn

from omnispeed.core.layout import LayoutDelta, ModalityMap, compute_padded_slot_indices
from omnispeed.core.state import LayeredCache, RequestState
from omnispeed.core.types import Quant, Skip


def can_use_packed_1d_llm(plan: Any, component: str = "llm") -> tuple[bool, str]:
    """Validate whether `plan` is safe for `[1, Total_T, D]` `packed_1d` multi-sample execution."""
    if component == "llm":
        for ph_chk in ("prefill", "train"):
            eff_ph = (
                plan.effective_layer_state_types_for(ph_chk)
                if hasattr(plan, "effective_layer_state_types_for")
                else plan.effective_layer_state_types
            )
            if any(st == "recurrent_conv_state" for st in eff_ph):
                return False, "llm_layout='packed_1d' is not enabled on recurrent_conv_state hybrid layers; use llm_layout='padded_3d'."
    for entry in plan.entries:
        b = entry.binding
        if not any(ph in b.phases for ph in ("prefill", "train")):
            continue
        s_spec = plan.spec.sites[b.site]
        if s_spec.component != component or b.mode == "read_only":
            continue
        for eff in (*b.declared_effects,):
            if eff.is_temporary_merge or eff.is_restore or eff.action_kind in ("merge", "restore", "kv_prune"):
                return False, f"llm_layout='packed_1d' does not support temporary merge/restore/kv_prune at {b.site!r}; use llm_layout='padded_3d'."
        for st_act in b.static_actions:
            if getattr(st_act, "kind", None) in ("merge", "restore", "evict"):
                return False, f"llm_layout='packed_1d' does not support static {type(st_act).__name__}({st_act.kind!r}) at {b.site!r}."
        if s_spec.kind == "attn":
            for act in b.static_actions:
                if not (isinstance(act, Quant) and act.target_kind == "weight"):
                    return False, f"llm_layout='packed_1d' does not support attention {type(act).__name__}({getattr(act, 'target_kind', '')}) at {b.site!r}; use llm_layout='padded_3d'."
            if not b.static_actions:
                return False, f"llm_layout='packed_1d' does not support dynamic attention actions at {b.site!r}; use llm_layout='padded_3d'."
        elif s_spec.kind == "block":
            if any(eff.action_kind == "skip" and not eff.token_scope_is_all for eff in b.declared_effects):
                return False, f"llm_layout='packed_1d' does not support partial block Skip at {b.site!r}; use llm_layout='padded_3d'."
            for act in b.static_actions:
                if isinstance(act, Skip) and (act.region.token_scope or "all") != "all":
                    return False, f"llm_layout='packed_1d' does not support partial block Skip at {b.site!r}; use llm_layout='padded_3d'."
    return True, ""


def _cu_from_counts(counts: tuple[int, ...], device: torch.device, req: RequestState | None = None) -> torch.Tensor:
    if req is not None:
        key = ("_pk1d_cu", counts, device)
        cached = req.step_cache.get(key)
        if isinstance(cached, torch.Tensor):
            return cached
    acc = [0]
    cur = 0
    for c in counts:
        cur += int(c)
        acc.append(cur)
    out = torch.tensor(acc, dtype=torch.int32).to(device=device, non_blocking=True)
    if req is not None:
        req.step_cache[("_pk1d_cu", counts, device)] = out
    return out


def build_packed_1d_eager_mask(
    sample_counts: tuple[int, ...],
    total_tokens: int,
    dtype: torch.dtype,
    device: torch.device,
    sliding_window: int | None = None,
) -> torch.Tensor:
    """Build `[1, 1, Total_T, Total_T]` block-diagonal causal additive mask for CPU / eager fallback."""
    if total_tokens == 0:
        return torch.zeros((1, 1, 0, 0), dtype=dtype, device=device)
    spans_sid: list[torch.Tensor] = []
    spans_pos: list[torch.Tensor] = []
    for b_i, cnt in enumerate(sample_counts):
        if cnt <= 0:
            continue
        spans_sid.append(torch.full((cnt,), b_i, dtype=torch.int32, device=device))
        spans_pos.append(torch.arange(cnt, dtype=torch.int32, device=device))
    sid = torch.cat(spans_sid, dim=0)
    loc = torch.cat(spans_pos, dim=0)
    allow = (sid[:, None] == sid[None, :]) & (loc[None, :] <= loc[:, None])
    if sliding_window is not None and sliding_window > 0:
        allow = allow & ((loc[:, None] - loc[None, :]) < int(sliding_window))
    neg_inf = torch.full((), torch.finfo(dtype).min, dtype=dtype, device=device)
    return torch.where(allow[None, None, :, :], torch.zeros((), dtype=dtype, device=device), neg_inf)


def pack_padded_llm_entry(
    *,
    hidden_states: torch.Tensor,
    position_ids_norm: torch.Tensor,
    cur_map: ModalityMap,
    req_state: RequestState,
    rope_seq_dim: int,
) -> tuple[torch.Tensor, torch.Tensor, ModalityMap, str]:
    """Pack `[B, S_pad, D]` -> `[1, Total_T, D]` once at `language_model` entry and record `LayoutDelta`."""
    bsz, s_pad, width = hidden_states.shape
    dev = hidden_states.device
    orig_pad_side = cur_map.pad_side
    sample_counts = cur_map.host_sample_valid_counts or ((s_pad,) * bsz)
    total_t = sum(sample_counts)

    v_flat = cur_map.valid_mask.to(dev)
    keep_flat = torch.argsort((~v_flat).to(torch.uint8), stable=True)[:total_t] if total_t > 0 else torch.empty(0, dtype=torch.int64, device=dev)
    h_packed = hidden_states.reshape(bsz * s_pad, width).index_select(0, keep_flat).unsqueeze(0)

    if position_ids_norm.ndim == 3:
        # 3D M-RoPE `[3, B, S_pad]` -> `[3, 1, Total_T]` (works for both `rope_seq_dim == 2` and interleaved `rope_seq_dim == 1`)
        p_flat = position_ids_norm.reshape(int(position_ids_norm.shape[0]), bsz * s_pad)
        pos_packed = p_flat.index_select(1, keep_flat).unsqueeze(1)
    else:
        # 1D RoPE `[B, S_pad]` -> `[1, Total_T]`
        pos_packed = position_ids_norm.reshape(bsz * s_pad).index_select(0, keep_flat).unsqueeze(0)

    o2n = torch.full((bsz * s_pad,), -1, dtype=torch.int64, device=dev)
    if total_t > 0:
        o2n.scatter_(0, keep_flat, torch.arange(total_t, dtype=torch.int64, device=dev))
    next_ver = cur_map.version + 1
    packed_map = ModalityMap(
        domain=cur_map.domain,
        version=next_ver,
        layout="packed_1d",
        batch_size=bsz,
        seq_len=None,
        sample_id=cur_map.sample_id.to(dev).index_select(0, keep_flat),
        media_id=cur_map.media_id.to(dev).index_select(0, keep_flat),
        chunk_id=cur_map.chunk_id.to(dev).index_select(0, keep_flat),
        modality=cur_map.modality.to(dev).index_select(0, keep_flat),
        valid_mask=torch.ones(total_t, dtype=torch.bool, device=dev),
        protected=cur_map.protected.to(dev).index_select(0, keep_flat),
        native_coords=cur_map.native_coords.to(dev).index_select(1, keep_flat),
        mass=cur_map.mass.to(dev).index_select(0, keep_flat),
        host_valid_count=total_t,
        host_protected_count=cur_map.host_protected_count,
        host_modality_counts=cur_map.host_modality_counts,
        host_unprotected_modality_counts=cur_map.host_unprotected_modality_counts,
        host_media_counts=cur_map.host_media_counts,
        pad_side=orig_pad_side,
        merge_unit=cur_map.merge_unit,
        merge_group_id=cur_map.merge_group_id.to(dev).index_select(0, keep_flat) if cur_map.merge_group_id is not None else None,
        host_sample_valid_counts=sample_counts,
        host_sample_protected_counts=cur_map.host_sample_protected_counts,
        host_sample_unprotected_modality_counts=cur_map.host_sample_unprotected_modality_counts,
        host_sample_modality_counts=cur_map.host_sample_modality_counts,
        host_media_protected_counts=cur_map.host_media_protected_counts,
        host_bucket_counts=cur_map.host_bucket_counts,
        host_sample_bucket_counts=cur_map.host_sample_bucket_counts,
        host_chunk_counts=cur_map.host_chunk_counts,
        host_chunk_media_ids=cur_map.host_chunk_media_ids,
        host_chunk_protected_counts=cur_map.host_chunk_protected_counts,
    )
    delta = LayoutDelta.from_old_to_new(
        src_domain=cur_map.domain,
        src_version=cur_map.version,
        dst_domain=packed_map.domain,
        dst_version=next_ver,
        num_in=bsz * s_pad,
        num_out=total_t,
        old_to_new=o2n,
    )
    req_state.layout_graph.add_edge(delta, packed_map)
    req_state.transform_coindexed_streams(
        cur_map.domain,
        kind="select",
        in_map=cur_map,
        new_map=packed_map,
        delta=delta,
        site="llm.pack_entry",
        keep_indices=keep_flat,
    )
    return h_packed, pos_packed, packed_map, orig_pad_side


def unpack_packed_llm_exit(
    *,
    hidden_packed: torch.Tensor,
    cur_map: ModalityMap,
    req_state: RequestState,
    pad_side: str,
) -> torch.Tensor:
    """Scatter `[1, Total_T_out, D]` back to `[B, max_sample_len, D]` at `language_model` exit."""
    bsz = cur_map.batch_size
    width = int(hidden_packed.shape[-1])
    dev = hidden_packed.device
    s_counts = cur_map.host_sample_valid_counts or ((int(hidden_packed.shape[1]),) if bsz == 1 else (0,) * bsz)
    s_out = max(s_counts, default=0)
    total_t = sum(s_counts)
    if s_out == 0 or total_t == 0:
        return hidden_packed.new_zeros((bsz, 0, width))

    dst_slots = compute_padded_slot_indices(bsz, s_out, s_counts, pad_side, dev)
    out_flat = hidden_packed.new_zeros((bsz * s_out, width))
    out_flat = out_flat.index_copy(0, dst_slots, hidden_packed.squeeze(0))

    next_ver = cur_map.version + 1
    padded_map, dst_slots_m, grid_out = cur_map._scatter_compact_to_padded(
        next_ver=next_ver,
        sample_counts=s_counts,
        compact_media=cur_map.media_id.to(dev),
        compact_chunk=cur_map.chunk_id.to(dev),
        compact_mod=cur_map.modality.to(dev),
        compact_prot=cur_map.protected.to(dev),
        compact_coords=cur_map.native_coords.to(dev),
        compact_mass=cur_map.mass.to(dev),
        mod_counts=cur_map.host_modality_counts,
        unprot_counts=cur_map.host_unprotected_modality_counts,
        media_counts=cur_map.host_media_counts,
        new_merge_unit=cur_map.merge_unit,
        updated_sample_mod=cur_map.host_sample_modality_counts,
        protected_count_override=cur_map.host_protected_count,
        sample_prot_override=cur_map.host_sample_protected_counts,
        updated_chunk_counts=cur_map.host_chunk_counts,
    )
    grid_rep = torch.full((grid_out,), -1, dtype=torch.int64, device=dev)
    if total_t > 0:
        grid_rep.scatter_(0, dst_slots_m, torch.arange(total_t, dtype=torch.int64, device=dev))
    delta = LayoutDelta.from_old_to_new(
        src_domain=cur_map.domain,
        src_version=cur_map.version,
        dst_domain=padded_map.domain,
        dst_version=next_ver,
        num_in=total_t,
        num_out=grid_out,
        old_to_new=dst_slots_m,
        rep_old=grid_rep,
    )
    req_state.layout_graph.add_edge(delta, padded_map)
    req_state.transform_coindexed_streams(
        cur_map.domain,
        kind="select",
        in_map=cur_map,
        new_map=padded_map,
        delta=delta,
        site="llm.unpack_exit",
        keep_indices=torch.arange(total_t, dtype=torch.int64, device=dev),
        dst_slots=dst_slots_m,
        out_seq_len=s_out,
    )
    return out_flat.view(bsz, s_out, width)


def write_packed_kv_to_cache(
    past_key_values: LayeredCache,
    layer_idx: int,
    k_packed_1htd: torch.Tensor,
    v_packed_1htd: torch.Tensor,
    sample_counts: tuple[int, ...],
    pad_side: str,
) -> None:
    """Scatter `[1, H_kv, Total_T, D_head]` packed KV into `[B, H_kv, max_s, D_head]` `LayeredCache`."""
    bsz = len(sample_counts)
    _, h_kv, total_t, d_head = k_packed_1htd.shape
    dev = k_packed_1htd.device
    max_s = max(sample_counts, default=0)
    if max_s == 0:
        return
    # Right-pad (`pad_side='right'`) inside cache so each sample's valid KV prefix starts at `0`!
    dst_slots = compute_padded_slot_indices(bsz, max_s, sample_counts, "right" if past_key_values.mode == "static" else pad_side, dev)
    k_flat = k_packed_1htd.squeeze(0).transpose(0, 1).contiguous()  # [Total_T, H_kv, D]
    v_flat = v_packed_1htd.squeeze(0).transpose(0, 1).contiguous()
    k_buf = k_flat.new_zeros((bsz * max_s, h_kv, d_head)).index_copy(0, dst_slots, k_flat).view(bsz, max_s, h_kv, d_head).transpose(1, 2)
    v_buf = v_flat.new_zeros((bsz * max_s, h_kv, d_head)).index_copy(0, dst_slots, v_flat).view(bsz, max_s, h_kv, d_head).transpose(1, 2)

    valid_flat = torch.zeros((bsz * max_s,), dtype=torch.bool, device=dev)
    if total_t > 0:
        valid_flat.index_fill_(0, dst_slots, True)
    valid_2d = valid_flat.view(bsz, max_s)
    prev = past_key_values.set_step_valid_hint(valid_2d, sample_counts)
    try:
        past_key_values.update(k_buf.contiguous(), v_buf.contiguous(), layer_idx)
    finally:
        past_key_values.restore_step_valid_hint(prev)


def run_packed_1d_varlen_attn(
    *,
    a_mod: nn.Module,
    layer_idx: int,
    hidden_packed: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    rotate_single_fn: Callable[[nn.Module, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    q_proj_fn: Callable[[torch.Tensor], torch.Tensor],
    k_proj_fn: Callable[[torch.Tensor], torch.Tensor],
    v_proj_fn: Callable[[torch.Tensor], torch.Tensor],
    o_proj_fn: Callable[[torch.Tensor], torch.Tensor],
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    sample_counts: tuple[int, ...],
    pad_side: str,
    past_key_values: Any,
    use_cache: bool,
    req_state: RequestState,
    fa2_varlen_fn: Callable[..., torch.Tensor] | None = None,
    q_norm_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    k_norm_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    attn_output_gate: str = "none",
) -> tuple[torch.Tensor, None]:
    """Zero-pad `[1, Total_T, D]` FlashAttention-2 / `aten._flash_attention_forward` varlen execution."""
    total_t = int(hidden_packed.shape[1])
    dev = hidden_packed.device
    if total_t <= 0:
        return o_proj_fn(hidden_packed.new_zeros((1, 0, num_heads * head_dim))), None

    cos, sin = position_embeddings
    if attn_output_gate != "none":
        q_raw, gate_3d = q_proj_fn(hidden_packed).view(1, total_t, num_heads, 2 * head_dim).chunk(2, dim=-1)
    else:
        q_raw = q_proj_fn(hidden_packed).view(1, total_t, num_heads, head_dim)
        gate_3d = None
    k_raw = k_proj_fn(hidden_packed).view(1, total_t, num_kv_heads, head_dim)
    if q_norm_fn is not None:
        q_raw = q_norm_fn(q_raw)
    if k_norm_fn is not None:
        k_raw = k_norm_fn(k_raw)
    q = q_raw.transpose(1, 2)
    k = k_raw.transpose(1, 2)
    v = v_proj_fn(hidden_packed).view(1, total_t, num_kv_heads, head_dim).transpose(1, 2)
    q = rotate_single_fn(a_mod, q, cos, sin)
    k = rotate_single_fn(a_mod, k, cos, sin)

    if use_cache and isinstance(past_key_values, LayeredCache):
        write_packed_kv_to_cache(past_key_values, layer_idx, k, v, sample_counts, pad_side)

    q_3d = q.squeeze(0).transpose(0, 1).contiguous()
    k_3d = k.squeeze(0).transpose(0, 1).contiguous()
    v_3d = v.squeeze(0).transpose(0, 1).contiguous()
    cu_seq = _cu_from_counts(sample_counts, dev, req_state)
    max_s = max(sample_counts)
    sw = getattr(a_mod, "sliding_window", None)
    drop_p = float(getattr(a_mod, "attention_dropout", 0.0)) if a_mod.training else 0.0

    if fa2_varlen_fn is not None and hidden_packed.is_cuda and hidden_packed.dtype in (torch.float16, torch.bfloat16):
        win_sz = (max(0, int(sw) - 1), 0) if sw else (-1, -1)
        out_3d = fa2_varlen_fn(
            q_3d, k_3d, v_3d,
            cu_seqlens_q=cu_seq, cu_seqlens_k=cu_seq,
            max_seqlen_q=max_s, max_seqlen_k=max_s,
            dropout_p=drop_p, softmax_scale=float(a_mod.scaling),
            causal=True, window_size=win_sz,
        )
    elif (
        hasattr(torch.ops.aten, "_flash_attention_forward")
        and hidden_packed.is_cuda
        and hidden_packed.dtype in (torch.float16, torch.bfloat16)
        and not a_mod.training
        and not torch.is_grad_enabled()
    ):
        w_l = max(0, int(sw) - 1) if sw else -1
        out_3d = torch.ops.aten._flash_attention_forward(
            q_3d, k_3d, v_3d, cu_seq, cu_seq, max_s, max_s, drop_p, True, False,
            scale=float(a_mod.scaling), window_size_left=w_l, window_size_right=(0 if sw else -1),
        )[0]
    else:
        # CPU / FP32 / non-FA2 autograd fallback via block-diagonal causal mask:
        kv_groups = num_heads // num_kv_heads
        k_rep = k.repeat_interleave(kv_groups, dim=1) if kv_groups > 1 else k
        v_rep = v.repeat_interleave(kv_groups, dim=1) if kv_groups > 1 else v
        mask_4d = build_packed_1d_eager_mask(sample_counts, total_t, torch.float32, dev, sliding_window=sw)
        scores = torch.matmul(q.to(torch.float32), k_rep.to(torch.float32).transpose(-1, -2)) * float(a_mod.scaling) + mask_4d
        probs = torch.softmax(scores, dim=-1).to(v_rep.dtype)
        out_3d = torch.matmul(probs, v_rep).squeeze(0).transpose(0, 1).contiguous()

    if gate_3d is not None:
        g_flat = gate_3d.squeeze(0)
        out_3d = out_3d * (torch.sigmoid(g_flat) if attn_output_gate == "sigmoid" else torch.nn.functional.silu(g_flat))
    return o_proj_fn(out_3d.reshape(1, total_t, num_heads * head_dim)), None


__all__ = [
    "build_packed_1d_eager_mask",
    "can_use_packed_1d_llm",
    "pack_padded_llm_entry",
    "run_packed_1d_varlen_attn",
    "unpack_packed_llm_exit",
    "write_packed_kv_to_cache",
]
