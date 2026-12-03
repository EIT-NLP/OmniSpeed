# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""`Skip(target='block', kv_mode='keep')` decoder runner & 1D source position helper.

Layer L4 (`omnispeed._runtime.attn_keep_kv`): internal companion to `omnispeed._runtime.attn`.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from typing import Any, Callable, Literal

import torch

from omnispeed._runtime.op_ctx import actions_equal, default_scope, is_all

from omnispeed.compressors.ops import (
    ATTN_KEEP_KV_SKIP_OP,
    COMPACT_SCATTER_OP,
    SELECT_TOKENS_OP,
    _tuple_to_dev_i64,
)
from omnispeed.core.layout import ModalityMap
from omnispeed.core.state import LayeredCache, RequestState
from omnispeed.core.types import Skip


def build_step_src_pos_2d(
    req_state: RequestState,
    mmap: ModalityMap,
    seq_len: int,
    device: torch.device,
    past_key_values: Any = None,
    kv_rows: torch.Tensor | None = None,
) -> tuple[torch.Tensor, tuple[int, ...], int]:
    """Compute zero-sync `[B, L]` `int32` pre-prune 1D source positions + `(base_counts, root_seq_len)`."""
    bsz = mmap.batch_size
    root_dom = "input_ids" if ("input_ids", 0) in req_state.layout_graph._maps else mmap.domain
    root_map = req_state.layout_graph.get_map(root_dom, 0)
    r_len = root_map.seq_len if root_map.seq_len is not None else max(1, root_map.num_tokens // max(1, bsz))
    r_counts = root_map.host_sample_valid_counts or ((r_len,) * bsz)

    step_clock_key = ("_src_clk_step", id(root_map))
    if step_clock_key in req_state.step_cache:
        base_counts = req_state.step_cache[step_clock_key]
    else:
        if isinstance(past_key_values, LayeredCache) and past_key_values.logical_clock > 0:
            prev_clk = past_key_values._src_clk_samples or req_state.metadata.get("_src_clk_samples")
            if isinstance(prev_clk, tuple) and len(prev_clk) == bsz:
                base_counts = prev_clk
            else:
                base_counts = past_key_values.get_sample_kv_lengths(0) or ((past_key_values.logical_clock,) * bsz)
        else:
            base_counts = (0,) * bsz
        req_state.step_cache[step_clock_key] = base_counts
        if isinstance(past_key_values, LayeredCache):
            next_clk = tuple(a + b for a, b in zip(base_counts, r_counts))
            req_state.metadata["_src_clk_samples"] = next_clk
            past_key_values._src_clk_samples = next_clk
            req_state.step_cache["_src_clk_updated_in_step"] = True

    ckey = ("_src_pos2d", mmap.domain, mmap.version, device)
    cached = req_state.step_cache.get(ckey)
    if isinstance(cached, torch.Tensor) and tuple(cached.shape) == (bsz, seq_len):
        out = cached
    else:
        r_val = root_map.valid_mask.to(device).view(bsz, r_len)
        r_off = (r_val.to(torch.int32).cumsum(dim=1) - 1).clamp(min=0).to(torch.int32)
        if any(c > 0 for c in base_counts):
            base_t = _tuple_to_dev_i64(base_counts, device).to(torch.int32)[:, None]
            r_src_2d = r_off + base_t
        else:
            r_src_2d = r_off

        if (root_dom, 0) == (mmap.domain, mmap.version):
            out = r_src_2d
        else:
            delta = req_state.layout_graph.compose_path(root_dom, 0, mmap.domain, mmap.version)
            r_flat = r_src_2d.reshape(-1)
            if delta.rep_old is not None:
                rep_idx = delta.rep_old.to(device=device, dtype=torch.int64)
                valid_r = rep_idx >= 0
                safe_r = rep_idx.clamp(min=0, max=max(0, int(r_flat.shape[0]) - 1))
                gathered = r_flat.gather(0, safe_r) if r_flat.numel() > 0 else torch.zeros_like(rep_idx, dtype=torch.int32)
                out = torch.where(valid_r, gathered, torch.zeros_like(gathered)).view(bsz, seq_len)
            else:
                o2n = delta.old_to_new.to(device=device, dtype=torch.int64)
                valid_e = o2n >= 0
                safe_dst = torch.where(valid_e, o2n, torch.full_like(o2n, delta.num_out))
                buf = torch.zeros(delta.num_out + 1, dtype=torch.int32, device=device)
                buf.scatter_reduce_(
                    0, safe_dst, torch.where(valid_e, r_flat, torch.zeros_like(r_flat)), reduce="amax", include_self=False
                )
                out = buf[: delta.num_out].view(bsz, seq_len)
        req_state.step_cache[ckey] = out

    if kv_rows is not None:
        out = out.index_select(1, kv_rows.to(device=device, dtype=torch.int64))
    return out, base_counts, r_len


def run_keep_kv_decoder_block(
    rt: Any,
    *,
    req_state: RequestState,
    layer_idx: int,
    hidden_states: torch.Tensor,
    active_idx: torch.Tensor | None,
    input_layernorm: Any,
    post_attention_layernorm: Any,
    mlp_fn: Callable[[torch.Tensor], torch.Tensor],
    q_proj: Any,
    k_proj: Any,
    v_proj: Any,
    o_proj: Any,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    scaling: float,
    apply_rope_fn: Callable[..., tuple[torch.Tensor, torch.Tensor]],
    past_key_values: Any,
    use_cache: bool,
    base_causal_mask: torch.Tensor | None,
    dropout_p: float = 0.0,
    training: bool = False,
    output_attentions: bool = False,
    in_map: ModalityMap | None = None,
    is_replay: bool = False,
    attn_output_gate: Literal["none", "sigmoid", "silu"] = "none",
    q_norm_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    k_norm_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> tuple[torch.Tensor, ...]:
    """Shared `Skip(target='block', kv_mode='keep')` (`ShortV / OpSkip FROZEN`) block runner."""
    from omnispeed._runtime.ops import build_step_kv_tags, scope_mask_2d

    blk_rep = req_state.step_cache.get(("_blk_replay", f"llm.layer.{layer_idx}.block"))
    batched_skip: Skip | None = None
    if blk_rep is None:
        pass
    else:
        is_replay, in_map, batched_skip = blk_rep
    mmap = (in_map if in_map is not None else req_state.current_map("llm")).to_device(hidden_states.device)
    normed = input_layernorm(hidden_states)
    if layer_idx in rt.plan.layers_needing_kv_tags("llm") and use_cache and isinstance(past_key_values, LayeredCache) and not is_replay:
        past_key_values.append_kv_scope_tags(
            layer_idx, build_step_kv_tags(req_state, mmap, int(hidden_states.shape[1]), hidden_states.device)
        )
    if hasattr(rt.plan, "layers_needing_kv_positions") and layer_idx in rt.plan.layers_needing_kv_positions("llm") and use_cache and isinstance(past_key_values, LayeredCache) and not is_replay:
        step_pos, _, _ = build_step_src_pos_2d(req_state, mmap, int(hidden_states.shape[1]), hidden_states.device, past_key_values)
        past_key_values.append_kv_src_pos(layer_idx, step_pos)
    if hasattr(rt.plan, "layers_needing_kv_mass") and layer_idx in rt.plan.layers_needing_kv_mass("llm") and use_cache and isinstance(past_key_values, LayeredCache) and not is_replay:
        past_key_values.append_kv_mass(
            layer_idx, mmap.mass.to(device=hidden_states.device, dtype=torch.float32).view(int(hidden_states.shape[0]), int(hidden_states.shape[1]))
        )
    (attn_delta, attn_probs), op_cnt = ATTN_KEEP_KV_SKIP_OP(
        normed,
        q_proj=q_proj, k_proj=k_proj, v_proj=v_proj, o_proj=o_proj,
        num_heads=num_heads, num_kv_heads=num_kv_heads, head_dim=head_dim, scaling=scaling,
        apply_rope_fn=apply_rope_fn, past_key_values=past_key_values, layer_idx=layer_idx,
        use_cache=use_cache, base_causal_mask=base_causal_mask, active_q_rows=active_idx,
        kv_mode="keep", head_groups=[(tuple(range(num_heads)), None)],
        dropout_p=dropout_p, training=training, attn_output_gate=attn_output_gate,
        q_norm_fn=q_norm_fn, k_norm_fn=k_norm_fn, prefer_ref=rt.prefer_ref,
    )
    if not is_replay:
        req_state.op_counts.append(op_cnt)
    def _call_sub_mlp(h_in_sub: torch.Tensor, idx_flat: torch.Tensor) -> Any:
        n_s = int(idx_flat.shape[0])
        with torch.no_grad():
            idx_d = idx_flat.detach()
            sub_m = ModalityMap(
                domain=mmap.domain, version=mmap.version, layout="padded_3d", batch_size=1, seq_len=n_s,
                sample_id=mmap.sample_id.index_select(0, idx_d), media_id=mmap.media_id.index_select(0, idx_d),
                chunk_id=mmap.chunk_id.index_select(0, idx_d), modality=mmap.modality.index_select(0, idx_d),
                valid_mask=mmap.valid_mask.index_select(0, idx_d), protected=mmap.protected.index_select(0, idx_d),
                native_coords=mmap.native_coords.index_select(1, idx_d), mass=mmap.mass.index_select(0, idx_d),
                host_valid_count=n_s, host_protected_count=0,
            )
        prev_s = req_state.step_cache.get(("_sub_block_map", mmap.domain))
        req_state.step_cache[("_sub_block_map", mmap.domain)] = (sub_m, idx_d, None)
        try:
            return mlp_fn(post_attention_layernorm(h_in_sub))
        finally:
            if prev_s is None:
                req_state.step_cache.pop(("_sub_block_map", mmap.domain), None)
            else:
                req_state.step_cache[("_sub_block_map", mmap.domain)] = prev_s

    if batched_skip is not None:
        bsz, s_len, width = hidden_states.shape
        skip_2d = scope_mask_2d(req_state, mmap, default_scope(batched_skip.region.token_scope), bsz, s_len, hidden_states.device)
        attn_delta = torch.where(skip_2d[:, :, None], torch.zeros_like(attn_delta), attn_delta)
        h_mid = hidden_states + attn_delta
        act_cnt_flat, act_flat_idx, mask_fallback = rt._resolve_block_skip_active_indices(mmap, batched_skip, bsz * s_len, hidden_states.device)
        if act_cnt_flat == 0:
            h_out = h_mid
        elif act_flat_idx is None or act_cnt_flat == bsz * s_len:
            mlp_res = mlp_fn(post_attention_layernorm(h_mid))
            mlp_delta = mlp_res[0] if isinstance(mlp_res, tuple) else mlp_res
            h_out = h_mid + torch.where(skip_2d[:, :, None], 0, mlp_delta)
        else:
            flat_mid = h_mid.reshape(bsz * s_len, width)
            h_sub, _ = SELECT_TOKENS_OP(flat_mid, act_flat_idx, seq_dim=0, prefer_ref=rt.prefer_ref)
            mlp_raw = _call_sub_mlp(h_sub.unsqueeze(0), act_flat_idx)
            mlp_sub = (mlp_raw[0] if isinstance(mlp_raw, tuple) else mlp_raw).squeeze(0)
            out_flat, sc_cnt = COMPACT_SCATTER_OP(flat_mid, h_sub + mlp_sub, act_flat_idx, seq_dim=0, prefer_ref=rt.prefer_ref)
            h_out = out_flat.view(bsz, s_len, width)
            if not is_replay:
                req_state.op_counts.append(sc_cnt)
        return (h_out, attn_probs) if output_attentions else (h_out,)

    h_mid = hidden_states + attn_delta
    if active_idx is None:
        mlp_res = mlp_fn(post_attention_layernorm(h_mid))
        h_out = h_mid + (mlp_res[0] if isinstance(mlp_res, tuple) else mlp_res)
    elif int(active_idx.shape[0]) == 0:
        h_out = h_mid
    else:
        h_sub, _ = SELECT_TOKENS_OP(h_mid, active_idx, seq_dim=1, prefer_ref=rt.prefer_ref)
        mlp_raw = _call_sub_mlp(h_sub, active_idx)
        mlp_sub = mlp_raw[0] if isinstance(mlp_raw, tuple) else mlp_raw
        h_out, sc_cnt = COMPACT_SCATTER_OP(
            h_mid, h_sub + mlp_sub, active_idx, seq_dim=1, prefer_ref=rt.prefer_ref
        )
        if not is_replay:
            req_state.op_counts.append(sc_cnt)
    return (h_out, attn_probs) if output_attentions else (h_out,)


__all__ = ["build_step_src_pos_2d", "run_keep_kv_decoder_block"]
