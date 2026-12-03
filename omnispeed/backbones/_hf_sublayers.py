# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Shared HuggingFace packed-ViT and zero-sync static/varlen FA2 sublayer patches.

Layer L2 (`omnispeed.backbones`): depends ONLY on `omnispeed.core`, `omnispeed.backbones.*`,
`torch`, and stdlib at module top-level. Reusable across `Qwen2.5-VL`, `Qwen3-VL`, `Qwen2.5-Omni`, and `LLaVA-OV`.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from typing import Any, Callable

import torch
from torch import nn

from omnispeed.backbones.spec import make_static_block_skip_patches
from omnispeed.core.layout import ModalityMap
from omnispeed.core.state import LayeredCache, RequestState
from omnispeed.core.types import BackendCapabilityError, ConfigValidationError, PatchSpec


def _cu_seqlens_i32(counts: tuple[int, ...], device: torch.device, req: RequestState | None = None) -> torch.Tensor:
    """Build `[B + 1]` `torch.int32` cumulative sequence lengths on `device` with step-level caching."""
    if req is not None:
        ckey = ("_cu_i32", counts, device)
        cached = req.step_cache.get(ckey)
        if isinstance(cached, torch.Tensor):
            return cached
    acc = [0]
    running = 0
    for c in counts:
        running += int(c)
        acc.append(running)
    out = torch.tensor(acc, dtype=torch.int32).to(device=device, non_blocking=True)
    if req is not None:
        req.step_cache[("_cu_i32", counts, device)] = out
    return out


def _resolve_layer_map(req: RequestState, component: str, layer_idx: int, bsz: int, q_len: int) -> ModalityMap:
    sub = req.step_cache.get(("_sub_block_map", component))
    if sub is not None:
        return sub[0]
    rep = req.step_cache.get(("_replay_map", component))
    if isinstance(rep, ModalityMap) and rep.num_tokens == bsz * q_len:
        return rep
    tbl = req.metadata.get("_llm_layer_in_map")
    if isinstance(tbl, dict) and layer_idx in tbl and tbl[layer_idx].num_tokens == bsz * q_len:
        return tbl[layer_idx]
    return req.current_map(component)


def _resolve_pad_info(
    req: RequestState | None,
    component: str,
    layer_idx: int,
    bsz: int,
    q_len: int,
    past_key_values: Any,
    use_cache: bool,
    dev: torch.device,
) -> tuple[bool, torch.Tensor | None, tuple[int, ...]]:
    q_val_2d: torch.Tensor | None = None
    q_counts: tuple[int, ...] = (q_len,) * bsz
    if req is not None:
        mmap = _resolve_layer_map(req, component, layer_idx, bsz, q_len)
        if mmap.num_tokens == bsz * q_len and mmap.has_padding and mmap.host_sample_valid_counts is not None:
            q_val_2d = mmap.valid_mask.to(device=dev, dtype=torch.bool).view(bsz, q_len)
            q_counts = mmap.host_sample_valid_counts
    past_has_pad = (
        use_cache and isinstance(past_key_values, LayeredCache) and past_key_values.get_kv_valid_mask(layer_idx) is not None
    )
    return (q_val_2d is not None or past_has_pad), q_val_2d, q_counts


def _run_fa2_padded_varlen(
    *,
    a_mod: nn.Module,
    layer_idx: int,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    rotate_single_fn: Callable[[nn.Module, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    q_proj_fn: Callable[[torch.Tensor], torch.Tensor],
    k_proj_fn: Callable[[torch.Tensor], torch.Tensor],
    v_proj_fn: Callable[[torch.Tensor], torch.Tensor],
    o_proj_fn: Callable[[torch.Tensor], torch.Tensor],
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    past_key_values: Any,
    use_cache: bool,
    q_val_2d: torch.Tensor | None,
    q_counts: tuple[int, ...],
    fa2_varlen_fn: Callable[..., torch.Tensor],
    req: RequestState | None = None,
    q_norm_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    k_norm_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    attn_output_gate: str = "none",
) -> tuple[torch.Tensor, None]:
    """Execute `flash_attn_varlen_func` on padded `B >= 1` batches with zero GPU->CPU sync (bypasses HF `_upad_input`)."""
    bsz, q_len, _ = hidden_states.shape
    dev = hidden_states.device
    cos, sin = position_embeddings
    if attn_output_gate != "none":
        q_raw, gate_4d = q_proj_fn(hidden_states).view(bsz, q_len, num_heads, 2 * head_dim).chunk(2, dim=-1)
    else:
        q_raw = q_proj_fn(hidden_states).view(bsz, q_len, num_heads, head_dim)
        gate_4d = None
    k_raw = k_proj_fn(hidden_states).view(bsz, q_len, num_kv_heads, head_dim)
    if q_norm_fn is not None:
        q_raw = q_norm_fn(q_raw)
    if k_norm_fn is not None:
        k_raw = k_norm_fn(k_raw)
    q = q_raw.transpose(1, 2)
    k = k_raw.transpose(1, 2)
    v = v_proj_fn(hidden_states).view(bsz, q_len, num_kv_heads, head_dim).transpose(1, 2)
    q = rotate_single_fn(a_mod, q, cos, sin)
    k = rotate_single_fn(a_mod, k, cos, sin)

    if use_cache and isinstance(past_key_values, LayeredCache):
        need_local_hint = q_val_2d is not None and past_key_values._step_valid_hint is None
        prev_h = past_key_values.set_step_valid_hint(q_val_2d, q_counts) if need_local_hint else None
        try:
            k_full, v_full = past_key_values.update(k, v, layer_idx)
        finally:
            if need_local_hint:
                past_key_values.restore_step_valid_hint(prev_h)
        used = past_key_values.layer_length(layer_idx)
        if past_key_values.mode == "dynamic":
            k_bshd, v_bshd = k_full.transpose(1, 2), v_full.transpose(1, 2)
        else:
            kb, vb = past_key_values.get_static_bshd_buffers(layer_idx)
            k_bshd, v_bshd = kb[:, :used], vb[:, :used]
        kv_val_2d = past_key_values.get_kv_valid_mask(layer_idx)
        k_counts = past_key_values.get_sample_kv_lengths(layer_idx) or ((used,) * bsz)
    else:
        used = q_len
        k_bshd, v_bshd = k.transpose(1, 2), v.transpose(1, 2)
        kv_val_2d = q_val_2d
        k_counts = q_counts

    total_q = sum(q_counts)
    total_k = sum(k_counts)
    if total_q <= 0 or total_k <= 0:
        return o_proj_fn(hidden_states.new_zeros((bsz, q_len, num_heads * head_dim))), None

    q_flat = q.transpose(1, 2).reshape(bsz * q_len, num_heads, head_dim)
    if q_val_2d is not None and total_q < bsz * q_len:
        qk_key = ("_fa2_q_keep", q_val_2d.data_ptr(), bsz, q_len, q_counts, dev)
        cached_q = req.step_cache.get(qk_key) if req is not None else None
        if isinstance(cached_q, tuple) and len(cached_q) == 2:
            q_keep = cached_q[1]
        else:
            q_keep = torch.argsort((~q_val_2d.reshape(-1)).to(torch.uint8), stable=True)[:total_q]
            if req is not None:
                req.step_cache[qk_key] = (q_val_2d, q_keep)
        q_unpad = q_flat.index_select(0, q_keep)
    else:
        q_keep = None
        q_unpad = q_flat

    k_flat = k_bshd.reshape(bsz * used, num_kv_heads, head_dim)
    v_flat = v_bshd.reshape(bsz * used, num_kv_heads, head_dim)
    if kv_val_2d is not None and total_k < bsz * used:
        kk_key = ("_fa2_k_keep", kv_val_2d.data_ptr(), used, k_counts, dev)
        cached_k = req.step_cache.get(kk_key) if req is not None else None
        if isinstance(cached_k, tuple) and len(cached_k) == 2:
            k_keep = cached_k[1]
        else:
            k_keep = torch.argsort((~kv_val_2d[:, :used].reshape(-1)).to(torch.uint8), stable=True)[:total_k]
            if req is not None:
                req.step_cache[kk_key] = (kv_val_2d, k_keep)
        k_unpad = k_flat.index_select(0, k_keep)
        v_unpad = v_flat.index_select(0, k_keep)
    else:
        k_unpad, v_unpad = k_flat, v_flat

    cu_q = _cu_seqlens_i32(q_counts, dev, req)
    cu_k = _cu_seqlens_i32(k_counts, dev, req)
    sw = getattr(a_mod, "sliding_window", None)
    win_sz = (max(0, int(sw) - 1), 0) if sw else (-1, -1)
    drop_p = float(getattr(a_mod, "attention_dropout", 0.0)) if a_mod.training else 0.0
    out_unpad = fa2_varlen_fn(
        q_unpad, k_unpad, v_unpad,
        cu_seqlens_q=cu_q, cu_seqlens_k=cu_k,
        max_seqlen_q=max(q_counts), max_seqlen_k=max(k_counts),
        dropout_p=drop_p, softmax_scale=float(a_mod.scaling),
        causal=True, window_size=win_sz,
    )
    out_full = (
        out_unpad.new_zeros((bsz * q_len, num_heads, head_dim)).index_copy(0, q_keep, out_unpad)
        if q_keep is not None
        else out_unpad
    ).view(bsz, q_len, num_heads, head_dim)
    if gate_4d is not None:
        out_full = out_full * (torch.sigmoid(gate_4d) if attn_output_gate == "sigmoid" else torch.nn.functional.silu(gate_4d))
    return o_proj_fn(out_full.reshape(bsz, q_len, num_heads * head_dim)), None


def _project_vis_qkv(a_mod: nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    seq_len = int(x.shape[0])
    if hasattr(a_mod, "qkv"):
        return a_mod.qkv(x).reshape(seq_len, 3, a_mod.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
    return (
        a_mod.q(x).reshape(seq_len, a_mod.num_heads, -1),
        a_mod.k(x).reshape(seq_len, a_mod.num_heads, -1),
        a_mod.v(x).reshape(seq_len, a_mod.num_heads, -1),
    )


def make_packed_vis_fa2_attn_patches(
    visual: nn.Module,
    *,
    runtime: Any,
    fa2_vis_fn: Callable[..., Any],
    apply_vis_rope: Callable[..., tuple[torch.Tensor, torch.Tensor]],
) -> list[PatchSpec]:
    """Patch packed ViT `blk.attn.forward` on FA2 so host `int` `_omni_max_seqlen` skips `.max()` D2H sync."""
    patches: list[PatchSpec] = []
    for blk in visual.blocks:
        attn_mod = blk.attn

        def _make_vis_attn(orig_attn_fn: Callable[..., Any], a_mod: nn.Module = attn_mod) -> Callable[..., Any]:
            def _patched_vis_attn(
                hidden_states: torch.Tensor,
                cu_seqlens: torch.Tensor,
                rotary_pos_emb: torch.Tensor | None = None,
                position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
                _omni_max_seqlen: int | None = None,
                **kwargs: Any,
            ) -> torch.Tensor:
                kwargs.pop("_omni_req", None)
                kwargs.pop("_omni_vis_domain", None)
                kwargs.pop("_omni_frame_id", None)
                if runtime.is_disabled or _omni_max_seqlen is None or position_embeddings is None:
                    return orig_attn_fn(
                        hidden_states, cu_seqlens=cu_seqlens, rotary_pos_emb=rotary_pos_emb,
                        position_embeddings=position_embeddings, **kwargs,
                    )
                seq_len = int(hidden_states.shape[0])
                if seq_len == 0:
                    return hidden_states.new_zeros((0, int(a_mod.proj.out_features)))
                q, k, v = _project_vis_qkv(a_mod, hidden_states)
                q, k = apply_vis_rope(q, k, *position_embeddings)
                attn_out, _ = fa2_vis_fn(
                    a_mod, q.transpose(0, 1).unsqueeze(0), k.transpose(0, 1).unsqueeze(0), v.transpose(0, 1).unsqueeze(0),
                    attention_mask=None, scaling=a_mod.scaling,
                    dropout=0.0 if not a_mod.training else a_mod.attention_dropout,
                    cu_seq_lens_q=cu_seqlens, cu_seq_lens_k=cu_seqlens,
                    max_length_q=max(1, _omni_max_seqlen), max_length_k=max(1, _omni_max_seqlen), is_causal=False, **kwargs,
                )
                return a_mod.proj(attn_out.reshape(seq_len, -1).contiguous())

            return _patched_vis_attn

        patches.append(PatchSpec(owner=attn_mod, attr="forward", make_fn=_make_vis_attn))
    return patches


def mount_packed_vis_blocks(
    visual: nn.Module,
    *,
    touched_vis_layers: set[int],
    static_vis_skips: dict[int, frozenset[str]],
    vis_fullatt_set: set[int],
    plan: Any,
    runtime: Any,
    apply_vis_rope: Callable[..., tuple[torch.Tensor, torch.Tensor]],
    sync_vis_state_fn: Callable[[RequestState, str, int, int, torch.device, bool], tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], torch.Tensor | None] | None],
) -> list[PatchSpec]:
    """Mount touched packed ViT blocks across `vision_image` & `vision_video` (with GC recompute snapshots)."""
    patches: list[PatchSpec] = []
    for v_idx in sorted(touched_vis_layers):
        v_blk = visual.blocks[v_idx]
        v_site = f"vision.layer.{v_idx}.block"
        if v_idx in static_vis_skips:
            patches.extend(
                make_static_block_skip_patches(
                    v_blk, site_name=v_site, active_phases=static_vis_skips[v_idx],
                    plan=plan, runtime=runtime, returns_tuple=False, pop_vis_kwarg=True,
                )
            )
            continue
        is_vis_full = v_idx in vis_fullatt_set
        pa_site = f"vision.layer.{v_idx}.post_attn"
        has_pa = pa_site in plan.spec.sites and plan.has_any_binding_at(pa_site)

        def _make_vis_blk(
            orig_fn: Callable[..., Any],
            idx: int = v_idx,
            site_name: str = v_site,
            pa_s: str = pa_site,
            do_pa: bool = has_pa,
            full_blk: bool = is_vis_full,
            blk_ref: nn.Module = v_blk,
        ) -> Callable[..., Any]:
            def _patched_vis_blk(
                hidden_states: torch.Tensor,
                cu_seqlens: torch.Tensor,
                rotary_pos_emb: torch.Tensor | None = None,
                position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
                _omni_req: RequestState | None = None,
                _omni_vis_domain: str | None = None,
                **kwargs: Any,
            ) -> torch.Tensor:
                if runtime.is_disabled or _omni_req is None:
                    kwargs.pop("_omni_max_seqlen", None)
                    kwargs.pop("_omni_frame_lengths", None)
                    kwargs.pop("_omni_frame_id", None)
                    return orig_fn(
                        hidden_states, cu_seqlens=cu_seqlens, rotary_pos_emb=rotary_pos_emb,
                        position_embeddings=position_embeddings, **kwargs,
                    )

                vis_domain = _omni_vis_domain or str(_omni_req.metadata.get("_active_vis_domain", "vision_image"))
                vis_ckey = ("vision", idx) if vis_domain == "vision_image" else (vis_domain, idx)
                vstate = _omni_req.metadata.get(("_vis_state", vis_domain))
                in_map_ov = vstate.layer_in_maps.get(idx) if vstate is not None and hasattr(vstate, "layer_in_maps") else None

                def _run_native_vis(h_sub: torch.Tensor, active_idx: torch.Tensor | None) -> torch.Tensor:
                    if active_idx is not None:
                        raise ConfigValidationError("Partial Skip on vision block is not supported in Slice 1c.")
                    synced = sync_vis_state_fn(_omni_req, vis_domain, idx, int(h_sub.shape[0]), h_sub.device, full_blk)
                    call_kw = dict(kwargs)
                    if synced is not None:
                        cu_eff, pos_sub, seg_id = synced
                        if "_omni_frame_id" in call_kw and seg_id is not None:
                            call_kw["_omni_frame_id"] = seg_id
                        subs = plan.layer_signal_subscriptions("vision", idx, _omni_req.phase)
                        sig_done_key = ("_vis_sig_done", vis_ckey)
                        need_grad = hasattr(plan, "layer_needs_autograd") and plan.layer_needs_autograd("vision", idx, _omni_req.phase)
                        if subs and seg_id is not None and (sig_done_key not in _omni_req.step_cache or need_grad):
                            with torch.set_grad_enabled(bool(need_grad and torch.is_grad_enabled())):
                                qv, kv, vv = _project_vis_qkv(blk_ref.attn, blk_ref.norm1(h_sub))
                                qv, kv = apply_vis_rope(qv, kv, *pos_sub)
                                runtime.populate_vit_signals(
                                    _omni_req, call_key=vis_ckey, sites_and_signals=subs,
                                    q_rot=qv, k_rot=kv, v=vv, seg_id=seg_id, scaling=float(blk_ref.attn.scaling),
                                    retain_grad=bool(need_grad),
                                )
                                _omni_req.step_cache[sig_done_key] = True
                    else:
                        cu_eff, pos_sub = cu_seqlens, position_embeddings
                    if do_pa:
                        a_out = blk_ref.attn(
                            blk_ref.norm1(h_sub), cu_seqlens=cu_eff, rotary_pos_emb=rotary_pos_emb,
                            position_embeddings=pos_sub, **call_kw,
                        )
                        h_mid = h_sub + a_out
                        h_mid = runtime.execute_stream_site(
                            req_state=_omni_req, site=pa_s, timing="post", call_key=vis_ckey,
                            hidden=h_mid, domain=vis_domain, seq_dim=0,
                        )
                        return h_mid + blk_ref.mlp(blk_ref.norm2(h_mid))
                    return orig_fn(
                        h_sub, cu_seqlens=cu_eff, rotary_pos_emb=rotary_pos_emb, position_embeddings=pos_sub, **call_kw
                    )

                return runtime.execute_block_site(
                    req_state=_omni_req, site=site_name, call_key=vis_ckey, hidden_states=hidden_states,
                    domain=vis_domain, run_native=_run_native_vis, seq_dim=0, returns_tuple=False,
                    in_map_override=in_map_ov,
                )

            return _patched_vis_blk

        patches.append(PatchSpec(owner=v_blk, attr="forward", make_fn=_make_vis_blk))
    return patches


def make_hf_static_fa2_attn_patches(
    language_model: nn.Module,
    *,
    runtime: Any,
    rotate_qk_fn: Callable[[nn.Module, torch.Tensor, torch.Tensor, tuple[torch.Tensor, torch.Tensor]], tuple[torch.Tensor, torch.Tensor]],
    untouched_only: set[int] | None = None,
) -> list[PatchSpec]:
    """Mount `flash_attn_with_kvcache` on static-cache FA2 decoder layers (`int32 seqused_k`, unpadded fast-path)."""
    if (
        (runtime.cache_mode != "static" and not getattr(runtime, "decode_graph", False))
        or getattr(language_model.config, "_attn_implementation", None) != "flash_attention_2"
    ):
        return []
    try:
        from flash_attn import flash_attn_with_kvcache
    except Exception as exc:
        raise BackendCapabilityError(
            "Static LayeredCache with flash_attention_2 requires `flash_attn.flash_attn_with_kvcache`."
        ) from exc

    fa2_kv_fn = flash_attn_with_kvcache
    kv4_layers = (
        runtime.plan.kv_quant_layers()
        if (runtime is not None and hasattr(getattr(runtime, "plan", None), "kv_quant_layers"))
        else frozenset()
    )
    patches: list[PatchSpec] = []
    for l_idx, dec_layer in enumerate(language_model.layers):
        if l_idx in kv4_layers:
            continue
        if untouched_only is not None and l_idx not in untouched_only:
            continue
        s_attn = getattr(dec_layer, "self_attn", None)
        if s_attn is None:
            continue
        q_norm = getattr(s_attn, "q_norm", None)
        k_norm = getattr(s_attn, "k_norm", None)
        gate_kind = "sigmoid" if bool(getattr(s_attn, "attn_output_gate", False)) else "none"
        l_schemas = getattr(getattr(runtime, "plan", None), "spec", None)
        if l_schemas is not None and l_idx < len(getattr(l_schemas, "layer_schemas", ())):
            gate_kind = l_schemas.layer_schemas[l_idx].attn_output_gate

        def _make_static_fa2(
            orig_attn: Callable[..., Any],
            a_mod: nn.Module = s_attn,
            idx: int = l_idx,
            qn_fn: Any = q_norm,
            kn_fn: Any = k_norm,
            g_kind: str = gate_kind,
        ) -> Callable[..., Any]:
            def _patched_fa2(
                hidden_states: torch.Tensor,
                attention_mask: torch.Tensor | None = None,
                position_ids: torch.Tensor | None = None,
                past_key_values: Any = None,
                output_attentions: bool = False,
                use_cache: bool = False,
                cache_position: torch.Tensor | None = None,
                position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
                **kwargs: Any,
            ) -> tuple[torch.Tensor, torch.Tensor | None]:
                req = kwargs.pop("_omni_req", None) or runtime.active_request
                if (
                    runtime.is_disabled or not use_cache or output_attentions
                    or not isinstance(past_key_values, LayeredCache) or past_key_values.mode != "static"
                    or past_key_values.get_kv_valid_mask(a_mod.layer_idx) is not None
                    or (req is not None and req.current_map("llm").has_padding)
                ):
                    return orig_attn(
                        hidden_states=hidden_states, attention_mask=attention_mask, position_ids=position_ids,
                        past_key_values=past_key_values, output_attentions=output_attentions, use_cache=use_cache,
                        cache_position=cache_position, position_embeddings=position_embeddings, **kwargs,
                    )
                bsz, q_len, _ = hidden_states.size()
                q_p = runtime.get_projection_or_module(f"llm.layer.{idx}.attn.q_proj", getattr(a_mod, "q_proj", None))
                k_p = runtime.get_projection_or_module(f"llm.layer.{idx}.attn.k_proj", getattr(a_mod, "k_proj", None))
                v_p = runtime.get_projection_or_module(f"llm.layer.{idx}.attn.v_proj", getattr(a_mod, "v_proj", None))
                o_p = runtime.get_projection_or_module(f"llm.layer.{idx}.attn.o_proj", getattr(a_mod, "o_proj", None))
                q_out_raw = q_p.project(hidden_states) if hasattr(q_p, "project") else q_p(hidden_states)
                if g_kind != "none":
                    q_r, gate_4d = q_out_raw.view(bsz, q_len, -1, 2 * a_mod.head_dim).chunk(2, dim=-1)
                else:
                    q_r = q_out_raw.view(bsz, q_len, -1, a_mod.head_dim)
                    gate_4d = None
                k_r = (k_p.project(hidden_states) if hasattr(k_p, "project") else k_p(hidden_states)).view(bsz, q_len, -1, a_mod.head_dim)
                if qn_fn is not None:
                    q_r = qn_fn(q_r)
                if kn_fn is not None:
                    k_r = kn_fn(k_r)
                q = q_r.transpose(1, 2)
                k = k_r.transpose(1, 2)
                v = (v_p.project(hidden_states) if hasattr(v_p, "project") else v_p(hidden_states)).view(bsz, q_len, -1, a_mod.head_dim).transpose(1, 2)
                assert position_embeddings is not None
                q, k = rotate_qk_fn(a_mod, q, k, position_embeddings)
                past_key_values.update(k, v, a_mod.layer_idx)
                k_bshd, v_bshd = past_key_values.get_static_bshd_buffers(a_mod.layer_idx)
                seqlens_i32 = past_key_values.get_seqused_k(a_mod.layer_idx, hidden_states.device, bsz)
                sw = getattr(a_mod, "sliding_window", None)
                attn_out = fa2_kv_fn(
                    q.transpose(1, 2), k_bshd, v_bshd, k=None, v=None, cache_seqlens=seqlens_i32,
                    softmax_scale=a_mod.scaling, causal=True,
                    window_size=(max(0, int(sw) - 1), 0) if sw else (-1, -1),
                )
                if gate_4d is not None:
                    attn_out = attn_out * (torch.sigmoid(gate_4d) if g_kind == "sigmoid" else torch.nn.functional.silu(gate_4d))
                out_flat = attn_out.reshape(bsz, q_len, -1).contiguous()
                return (o_p.project(out_flat) if hasattr(o_p, "project") else o_p(out_flat)), None

            return _patched_fa2

        patches.append(PatchSpec(owner=s_attn, attr="forward", make_fn=_make_static_fa2))
    return patches



__all__ = [
    "make_hf_static_fa2_attn_patches",
    "make_packed_vis_fa2_attn_patches",
    "mount_packed_vis_blocks",
]
