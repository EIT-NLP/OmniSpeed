# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Four-state Unified-Boundary KIVI KV-4bit attention execution (Cold Prefill, Warm Prefill, Eager Decode, Delayed KVPrune).

Layer L4 (`omnispeed._runtime.kv4_attn`): internal companion to `omnispeed._runtime.attn`.
Uses L0 Triton kernels (`omnispeed._kernels.kv4`) lazily on first CUDA use,
never touches floating-point `_k_store / _v_store` on KV4 layers, and avoids double quantization when paired
with Prefill-only 1D `KVPrune(evict)`.

Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from dataclasses import replace as dc_replace
from typing import Any, Callable, Hashable, Literal, Sequence

import torch
from torch.nn import functional as F

from omnispeed.compressors.ops_kv_quant import KV4_DECODE_ATTN_OP
from omnispeed.core.layout import ModalityMap
from omnispeed.core.logging import get_logger
from omnispeed.core.state import LayeredCache, RequestState
from omnispeed.core.types import (
    ConfigValidationError,
    KVPrune,
    LLM_ATTN_IN,
    LLM_ATTN_O_IN,
    LLM_ATTN_OUT,
    LLM_ATTN_QK,
    OpExecutionCount,
    PlanConflictError,
    Skip,
)

def _call_proj_kv4(proj: Any, x: torch.Tensor) -> torch.Tensor:
    return proj.project(x) if hasattr(proj, "project") else proj(x)


def _apply_1d_kv_evict_to_dense(
    k_full: torch.Tensor,
    v_full: torch.Tensor,
    act: KVPrune,
    prev_val_2d: torch.Tensor | None,
    base_counts: tuple[int, ...] | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, tuple[int, ...] | None, OpExecutionCount]:
    """Apply Prefill 1D `KVPrune(evict)` directly to dense BF16 `(k_full, v_full)` BEFORE packing into KV-4bit."""
    if act.kind != "evict" or act.heads != "all" or act.keep_indices is None:
        raise PlanConflictError(
            f"KV-4bit layers only support 1D Prefill KVPrune(kind='evict', heads='all'), got {act!r}."
        )
    bsz, h_kv, in_len, head_dim = k_full.shape
    dev = k_full.device
    keep = act.keep_indices.to(device=dev, dtype=torch.int64)
    if keep.ndim == 1:
        out_len = int(keep.shape[0])
        k_kept = k_full.index_select(2, keep)
        v_kept = v_full.index_select(2, keep)
        sc = act.sample_counts if act.sample_counts is not None else ((out_len,) * bsz)
        val_m = prev_val_2d.index_select(1, keep) if prev_val_2d is not None else None
    elif keep.ndim == 2:
        if not act.batch_aligned or int(keep.shape[0]) != bsz:
            raise PlanConflictError(
                f"KV-4bit layers forbid 2D per-head KVPrune (batch_aligned={act.batch_aligned}, shape={tuple(keep.shape)} vs B={bsz})."
            )
        out_len = int(keep.shape[1])
        idx4 = keep[:, None, :, None].expand(bsz, h_kv, out_len, head_dim)
        k_kept = torch.gather(k_full, 2, idx4)
        v_kept = torch.gather(v_full, 2, idx4)
        sc = act.sample_counts if act.sample_counts is not None else ((out_len,) * bsz)
        if prev_val_2d is not None:
            val_m = torch.gather(prev_val_2d, 1, keep)
        elif any(c < out_len for c in sc):
            lens_t = torch.tensor(sc, dtype=torch.int64).to(device=dev, non_blocking=True)
            val_m = torch.arange(out_len, device=dev, dtype=torch.int64)[None, :] < lens_t[:, None]
        else:
            val_m = None
    else:
        raise ConfigValidationError(f"Unsupported KVPrune keep_indices ndim={keep.ndim} on KV-4bit layer.")
    del base_counts
    cnt = OpExecutionCount("kv_evict_prepack", "accel", bsz * in_len, bsz * out_len, bsz * out_len)
    return k_kept, v_kept, val_m, sc, cnt


def _apply_kv4_attn_skips(
    ctx_bhsd: torch.Tensor,
    skips: Sequence[Skip],
    *,
    req_state: RequestState,
    mmap: ModalityMap,
    is_eager_decode: bool,
    layer_idx: int,
) -> torch.Tensor:
    """Apply validated `Skip(target='attn', kv_mode='keep')` respecting `token_scope` and `heads` (zero-sync)."""
    if not skips:
        return ctx_bhsd
    from omnispeed._runtime.ops import scope_mask_2d
    from omnispeed.core.modality import is_non_decode_scope

    bsz, num_heads, q_len, _ = ctx_bhsd.shape
    dev = ctx_bhsd.device
    keep_mask: torch.Tensor | None = None
    for sk in skips:
        reg = sk.region
        if reg.query_scope is not None or reg.kv_scope != "all" or sk.kv_mode == "drop":
            raise PlanConflictError(
                f"KV-4bit layer {layer_idx} forbids dynamic attention Skip with routing/kv_mode='drop': {sk!r}."
            )
        t_sc = reg.token_scope or "all"
        if is_eager_decode and is_non_decode_scope(t_sc):
            continue
        if reg.heads == "all":
            h_dis = torch.ones((1, num_heads, 1, 1), dtype=torch.bool, device=dev)
        else:
            h_flags = [False] * num_heads
            for h in reg.heads:
                hi = int(h)
                if 0 <= hi < num_heads:
                    h_flags[hi] = True
            if not any(h_flags):
                continue
            h_dis = torch.tensor(h_flags, dtype=torch.bool).to(device=dev, non_blocking=True).view(1, num_heads, 1, 1)
        if t_sc == "all":
            tok_dis = torch.ones((bsz, 1, q_len, 1), dtype=torch.bool, device=dev)
        else:
            tok_dis = scope_mask_2d(req_state, mmap, t_sc, bsz, q_len, dev).view(bsz, 1, q_len, 1)
        dis_4d = h_dis & tok_dis
        keep_mask = (~dis_4d) if keep_mask is None else (keep_mask & (~dis_4d))
    if keep_mask is None:
        return ctx_bhsd
    return ctx_bhsd * keep_mask.to(dtype=ctx_bhsd.dtype)


def run_kv4_attn_site_impl(
    rt: Any,
    *,
    req_state: RequestState,
    site: str,
    layer_idx: int,
    call_key: Hashable,
    hidden_states: torch.Tensor,
    domain: str,
    skips: Sequence[Skip],
    replaces: Sequence[Any] = (),
    eff_map: ModalityMap,
    any_rep: bool,
    r_idx: int | None,
    populate_signals_fn: Callable[[], None] | None,
    subs_by_site: dict[str, Any],
    need_grad: bool,
    output_attentions: bool,
    q_proj: Any,
    k_proj: Any,
    v_proj: Any,
    o_proj: Any,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    scaling: float,
    apply_rope_fn: Callable[..., tuple[torch.Tensor, torch.Tensor]],
    past_key_values: LayeredCache,
    attn_output_gate: Literal["none", "sigmoid", "silu"] = "none",
    q_norm_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    k_norm_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    **extra_kw: Any,
) -> tuple[torch.Tensor, Any]:
    """Execute Cold Prefill, Warm-Cache Prefill, or Eager Decode on a KV-4bit layer."""
    del extra_kw
    if replaces:
        raise PlanConflictError(
            f"KV-4bit layer {layer_idx} does not support same-layer attention Replace ({replaces[0]!r})."
        )

    bsz, q_len, _ = hidden_states.shape
    dev = hidden_states.device
    past_phys = past_key_values.layer_length(layer_idx)
    mmap = eff_map.to_device(dev)

    # 1. Project Q / K / V + optional q_norm / k_norm + RoPE:
    q_raw = _call_proj_kv4(q_proj, hidden_states)
    gate_4d: torch.Tensor | None = None
    if attn_output_gate != "none":
        q_4d, gate_4d = q_raw.view(bsz, q_len, num_heads, 2 * head_dim).chunk(2, dim=-1)
    else:
        q_4d = q_raw.view(bsz, q_len, num_heads, head_dim)
    k_4d = _call_proj_kv4(k_proj, hidden_states).view(bsz, q_len, num_kv_heads, head_dim)
    v_bhsd = _call_proj_kv4(v_proj, hidden_states).view(bsz, q_len, num_kv_heads, head_dim).transpose(1, 2)
    if q_norm_fn is not None:
        q_4d = q_norm_fn(q_4d)
    if k_norm_fn is not None:
        k_4d = k_norm_fn(k_4d)
    q_bhsd, k_bhsd = apply_rope_fn(q_4d.transpose(1, 2), k_4d.transpose(1, 2), None, None)

    # 2. Route State 3 (Eager Decode: `q_len == 1 and past_phys > 0`) vs States 1 & 2 (Cold / Warm Prefill):
    is_eager_decode = (q_len == 1) and (past_phys > 0) and (not output_attentions)
    attn_w: Any = None
    k_for_sig: torch.Tensor | None = None
    v_for_pack: torch.Tensor | None = None
    val_for_pack: torch.Tensor | None = None
    sc_for_pack: tuple[int, ...] | None = None
    warm_q_val_2d: torch.Tensor | None = None
    warm_q_sc: tuple[int, ...] | None = None

    if is_eager_decode:
        buf = past_key_values.commit_kv4_decode_step(layer_idx, k_bhsd, v_bhsd, prefer_ref=rt.prefer_ref)
        max_len_now = past_key_values.layer_length(layer_idx)
        ctx_bhsd, op_cnt = KV4_DECODE_ATTN_OP(
            q_bhsd, buf, scaling=scaling, max_len=max_len_now, prefer_ref=rt.prefer_ref
        )
        if not any_rep:
            req_state.op_counts.append(op_cnt)
        ctx_bhsd = _apply_kv4_attn_skips(
            ctx_bhsd, skips, req_state=req_state, mmap=mmap, is_eager_decode=True, layer_idx=layer_idx
        )
        ctx_4d = ctx_bhsd.transpose(1, 2)
    else:
        # Cold Prefill (`past_phys == 0`) or Warm-Cache Prefill (`past_phys > 0, q_len > 1`):
        q_val_2d = mmap.valid_mask.to(dev).view(bsz, q_len) if mmap.has_padding else None
        q_sc = mmap.host_sample_valid_counts if mmap.has_padding else ((q_len,) * bsz)
        warm_q_val_2d = q_val_2d
        warm_q_sc = q_sc
        if past_phys > 0:
            deq = past_key_values.dequant_kv4_prefix(layer_idx, out_dtype=k_bhsd.dtype)
            if deq is not None:
                k_past, v_past, past_val_2d = deq
                rt._stats["warm_prefill_dequant"] = int(rt._stats.get("warm_prefill_dequant", 0)) + 1
                if rt._stats["warm_prefill_dequant"] == 1:
                    get_logger("runtime").info(
                        "KV-4bit warm-cache prefill transient dequantization triggered at %s (past_len=%d).",
                        site, past_phys,
                    )
                k_full = torch.cat([k_past, k_bhsd], dim=2)
                v_full = torch.cat([v_past, v_bhsd], dim=2)
                cur_val = q_val_2d if q_val_2d is not None else torch.ones((bsz, q_len), dtype=torch.bool, device=dev)
                full_val_2d = torch.cat([past_val_2d, cur_val], dim=1)
                prev_sc = past_key_values.get_sample_kv_lengths(layer_idx) or ((past_phys,) * bsz)
                eff_sc = tuple(a + b for a, b in zip(prev_sc, q_sc or ((q_len,) * bsz)))
                need_val_mask = any(c < int(k_full.shape[2]) for c in eff_sc)
            else:
                k_full, v_full = k_bhsd, v_bhsd
                full_val_2d = q_val_2d
                eff_sc = q_sc
                need_val_mask = q_val_2d is not None
        else:
            k_full, v_full = k_bhsd, v_bhsd
            full_val_2d = q_val_2d
            eff_sc = q_sc
            need_val_mask = q_val_2d is not None

        # Native BF16 SDPA on dense `(q_bhsd, k_full, v_full)` (with exact causal + padding mask when needed):
        kv_tot = int(k_full.shape[2])
        k_sdpa = k_full.repeat_interleave(num_heads // num_kv_heads, dim=1) if num_heads != num_kv_heads else k_full
        v_sdpa = v_full.repeat_interleave(num_heads // num_kv_heads, dim=1) if num_heads != num_kv_heads else v_full
        if not need_val_mask and past_phys == 0 and not output_attentions:
            ctx_bhsd = F.scaled_dot_product_attention(q_bhsd, k_sdpa, v_sdpa, is_causal=True, scale=scaling)
        else:
            q_pos = (past_phys + torch.arange(q_len, device=dev, dtype=torch.int64))[None, None, :, None]
            k_pos = torch.arange(kv_tot, device=dev, dtype=torch.int64)[None, None, None, :]
            allow = k_pos <= q_pos
            if full_val_2d is not None:
                allow = allow & full_val_2d[:, None, None, :]
            if q_val_2d is not None:
                allow = (allow & q_val_2d[:, None, :, None]) | ((~q_val_2d[:, None, :, None]) & (k_pos == q_pos))
            if output_attentions:
                sc_mat = torch.matmul(q_bhsd.to(torch.float32), k_sdpa.to(torch.float32).transpose(-2, -1)) * float(scaling)
                sc_mat = sc_mat.masked_fill(~allow, float("-inf"))
                attn_w = torch.softmax(sc_mat, dim=-1).to(q_bhsd.dtype)
                ctx_bhsd = torch.matmul(attn_w, v_sdpa)
            else:
                add_m = torch.where(
                    allow, torch.zeros((), dtype=q_bhsd.dtype, device=dev), torch.full((), torch.finfo(q_bhsd.dtype).min, dtype=q_bhsd.dtype, device=dev)
                )
                ctx_bhsd = F.scaled_dot_product_attention(q_bhsd, k_sdpa, v_sdpa, attn_mask=add_m, scale=scaling)

        ctx_bhsd = _apply_kv4_attn_skips(
            ctx_bhsd, skips, req_state=req_state, mmap=mmap, is_eager_decode=False, layer_idx=layer_idx
        )
        ctx_4d = ctx_bhsd.transpose(1, 2)
        k_for_sig = k_full
        v_for_pack = v_full
        val_for_pack = full_val_2d if need_val_mask else None
        sc_for_pack = eff_sc

    if gate_4d is not None:
        ctx_4d = ctx_4d * (torch.sigmoid(gate_4d) if attn_output_gate == "sigmoid" else F.silu(gate_4d))
    o_in_flat = ctx_4d.contiguous().view(bsz, q_len, num_heads * head_dim)
    attn_out = _call_proj_kv4(o_proj, o_in_flat)

    # 3. Signals (`_pop_sigs` & `SiteContext` read dense pending KV without ever touching float `_k_store`):
    if k_for_sig is not None:
        req_state.kv4_step_k[layer_idx] = k_for_sig
        req_state.kv4_step_len[layer_idx] = int(k_for_sig.shape[2])
        if val_for_pack is not None:
            req_state.kv4_step_val[layer_idx] = val_for_pack
        if sc_for_pack is not None:
            req_state.kv4_step_sc[layer_idx] = sc_for_pack
    try:
        if not any_rep or need_grad:
            from omnispeed._runtime.signals import set_signal_preserving_retained

            for s_tgt, ss in subs_by_site.items():
                if LLM_ATTN_IN in ss:
                    set_signal_preserving_retained(req_state.signals, (call_key, s_tgt, LLM_ATTN_IN), hidden_states.detach())
                if LLM_ATTN_OUT in ss:
                    set_signal_preserving_retained(req_state.signals, (call_key, s_tgt, LLM_ATTN_OUT), attn_out.detach())
                if LLM_ATTN_O_IN in ss:
                    set_signal_preserving_retained(req_state.signals, (call_key, s_tgt, LLM_ATTN_O_IN), o_in_flat.detach())
                if LLM_ATTN_QK in ss and k_for_sig is not None:
                    set_signal_preserving_retained(req_state.signals, (call_key, s_tgt, LLM_ATTN_QK), (q_bhsd.detach(), k_for_sig.detach()))
        if populate_signals_fn is not None and (not any_rep or need_grad):
            populate_signals_fn()

        # 4. Post-attention hooks + delayed single-shot KV-4bit packing (zero double quantization with SnapKV!):
        post_entries = rt.plan.bindings_at(site, "post", req_state.phase, round_idx=r_idx)
        kv_evicted = False
        if post_entries:
            any_post_rep, attn_out = rt._run_read_only_hooks(
                post_entries, site=site, timing="post", call_key=call_key, cur_h=attn_out, domain=domain, req_state=req_state, in_map_override=eff_map
            )
            for entry in post_entries:
                if entry.binding.mode == "read_only":
                    continue
                acts, is_rep, _ = rt._eval_or_replay_actions(
                    entry=entry, site=site, timing="post", call_key=call_key, cur_h=attn_out, domain=domain, req_state=req_state, in_map_override=eff_map
                )
                for act in acts:
                    if not isinstance(act, KVPrune):
                        raise ConfigValidationError(f"Only KVPrune is valid at ({site!r}, 'post'), got {type(act).__name__}.")
                    if is_eager_decode:
                        raise PlanConflictError(f"Decode KVPrune is forbidden on KV-4bit layer {layer_idx}.")
                    if not is_rep and not any_post_rep and k_for_sig is not None and v_for_pack is not None:
                        eff_act = dc_replace(act, call_key=call_key) if (r_idx is not None and act.call_key is None) else act
                        k_for_sig, v_for_pack, val_for_pack, sc_for_pack, kv_cnt = _apply_1d_kv_evict_to_dense(
                            k_for_sig, v_for_pack, eff_act, val_for_pack, sc_for_pack
                        )
                        kv_evicted = True
                        req_state.op_counts.append(kv_cnt)
                        if rt._trace_enabled and rt._trace_recorder is not None and not rt._trace_suspended:
                            rt._trace_recorder.record_action(
                                phase=req_state.phase, domain=domain, site=site, timing="post",
                                compressor_idx=entry.compressor_idx, compressor=rt._compressors[entry.compressor_idx],
                                action=eff_act, in_map=eff_map, out_map=eff_map, backend=kv_cnt.backend,
                                in_tokens_override=kv_cnt.input_tokens, out_tokens_override=kv_cnt.output_tokens,
                            )

        if not is_eager_decode and not any_rep and k_for_sig is not None and v_for_pack is not None:
            if past_phys > 0 and not kv_evicted:
                past_key_values.commit_kv4_prefill_chunk(
                    layer_idx, k_bhsd, v_bhsd, valid_mask_2d=warm_q_val_2d, new_counts=warm_q_sc
                )
            else:
                past_key_values.commit_kv4_prefill(
                    layer_idx, k_for_sig, v_for_pack, valid_mask_2d=val_for_pack, sample_counts=sc_for_pack
                )
    finally:
        req_state.kv4_step_k.pop(layer_idx, None)
        req_state.kv4_step_len.pop(layer_idx, None)
        req_state.kv4_step_val.pop(layer_idx, None)
        req_state.kv4_step_sc.pop(layer_idx, None)

    return attn_out, attn_w


__all__ = ["run_kv4_attn_site_impl"]
