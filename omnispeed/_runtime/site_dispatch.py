# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Prepared attention and block operators, with runtime-owned metadata and callbacks."""

from types import MappingProxyType

import torch

from omnispeed._runtime.op_ctx import AttnSiteOpContext, BlockSiteOpContext, context_common, operator_module
from omnispeed.core.state import LayeredCache
from omnispeed.core.types import ConfigValidationError


def run_attn_operator(rt, *, req_state, site, layer_idx, call_key, hidden, mmap,
                      producer, is_replay, need_grad, run_native, output_attentions,
                      want_o_in, want_qk, cap_o, cap_qk, captured_o, captured_qk,
                      do_tags, do_pos, component, attn_kw):
    from omnispeed._runtime.ops import build_step_kv_tags, mark_request_vision_presence
    from omnispeed._runtime.attn_keep_kv import build_step_src_pos_2d

    ci, action = producer
    op = operator_module(rt, site, ci)
    mmap = mmap.to_device(hidden.device)
    pkv, use_cache = attn_kw["past_key_values"], attn_kw["use_cache"]
    extra = dict(attn_kw.get("extra") or {})
    for key in ("position_embeddings", "attn_gate", "sliding_window", "sinks", "attn_output_gate"):
        if key in attn_kw:
            extra[key] = attn_kw[key]
    module = extra.get("module", attn_kw.get("module"))
    q_norm = next((v for v in (extra.get("q_norm"), attn_kw.get("q_norm_fn"), getattr(module, "q_norm", None)) if v is not None), None)
    k_norm = next((v for v in (extra.get("k_norm"), attn_kw.get("k_norm_fn"), getattr(module, "k_norm", None)) if v is not None), None)
    mask = attn_kw.get("base_causal_mask")
    if mask is None and attn_kw.get("base_causal_mask_fn") is not None:
        mask = attn_kw["base_causal_mask_fn"]()
    fields = {key: attn_kw[key] for key in ("q_proj", "k_proj", "v_proj", "o_proj", "num_heads", "num_kv_heads", "head_dim", "scaling", "apply_rope_fn")}
    explicit_o: list[torch.Tensor] = []
    hook_o: list[torch.Tensor] = []
    ctx = AttnSiteOpContext(
        **context_common(rt, req_state, site=site, layer_idx=layer_idx, mmap=mmap,
                         action=action, seq_dim=1, is_replay=is_replay,
                         need_grad=need_grad, call_key=call_key),
        **fields, run_native=run_native, past_key_values=pkv, use_cache=use_cache,
        base_causal_mask=mask, output_attentions=output_attentions,
        q_norm=q_norm, k_norm=k_norm, extra=MappingProxyType(extra),
        capture_o_in_cb=(lambda t: explicit_o.append(t if need_grad else t.detach())) if want_o_in else None,
        capture_qk_cb=cap_qk if want_qk else None,
    )
    cache_write = use_cache and isinstance(pkv, LayeredCache) and not is_replay
    before = pkv.layer_length(layer_idx) if cache_write else 0
    tags_before = pkv.get_kv_scope_tags_2d(layer_idx) if cache_write else None
    pos_before = pkv.get_kv_src_pos_2d(layer_idx) if cache_write else None
    mass_before = pkv._kv_mass[layer_idx] if cache_write else None
    need_mass = cache_write and (layer_idx in rt.plan.layers_needing_kv_mass(component))
    # Source positions must be computed before the native/operator cache append.
    step_pos = build_step_src_pos_2d(req_state, mmap, hidden.shape[1], hidden.device, pkv)[0] if cache_write and do_pos else None
    proj = attn_kw.get("o_proj")
    raw = getattr(proj, "module", getattr(proj, "raw_module", proj))
    hook = (
        raw.register_forward_pre_hook(lambda _, args: hook_o.append(args[0] if need_grad else args[0].detach()))
        if want_o_in and isinstance(raw, torch.nn.Module)
        else None
    )
    try:
        result = op.forward_site(hidden, ctx)
    finally:
        if hook is not None:
            hook.remove()
    out, weights = (result[0], result[1] if len(result) > 1 else None) if isinstance(result, tuple) else (result, None)
    if want_o_in:
        chosen_o = explicit_o[-1] if explicit_o else (hook_o[-1] if hook_o else None)
        if chosen_o is not None:
            cap_o(chosen_o)
    if (want_o_in and not captured_o) or (want_qk and not captured_qk):
        raise ConfigValidationError(f"Operator at {site!r} did not capture subscribed attention signals.")
    if want_o_in and captured_o[-1].shape[:-1] != hidden.shape[:-1]:
        raise ConfigValidationError(f"Operator at {site!r} must capture full-token attention output input.")
    if not is_replay:
        mark_request_vision_presence(req_state, mmap)
    if cache_write:
        after = pkv.layer_length(layer_idx)
        tags = pkv.get_kv_scope_tags_2d(layer_idx)
        positions = pkv.get_kv_src_pos_2d(layer_idx)
        mass_cur = pkv._kv_mass[layer_idx]
        normal_append = after - before == hidden.shape[1]
        if not normal_append:
            if do_tags and (tags is None or (not pkv._static_tags_allocated[layer_idx] and int(tags.shape[1]) != after)):
                raise ConfigValidationError("Attention operator changed KV length without submitting matching KV scope tags.")
            if do_pos and (positions is None or (not pkv._static_pos_allocated[layer_idx] and int(positions.shape[1]) != after)):
                raise ConfigValidationError("Attention operator changed KV length without submitting matching KV source positions.")
            if need_mass and (mass_cur is None or int(mass_cur.shape[1]) != after):
                raise ConfigValidationError("Attention operator changed KV length without submitting matching KV mass.")
        if normal_append:
            def append_metadata(new, previous, kind):
                current = getattr(pkv, kind)[layer_idx]
                if kind == "_kv_scope_tags" and pkv._static_tags_allocated[layer_idx]:
                    pkv.append_kv_scope_tags(layer_idx, new, advance_static=True)
                    return
                if kind == "_kv_src_pos" and pkv._static_pos_allocated[layer_idx]:
                    pkv.append_kv_src_pos(layer_idx, new, advance_static=True)
                    return
                if current is not None and int(current.shape[1]) == after:
                    return  # The operator already committed matching-length metadata.
                if previous is None and before:
                    previous = (torch.arange(before, device=new.device, dtype=new.dtype)[None].expand(new.shape[0], -1)
                                if kind == "_kv_src_pos" else new.new_ones((new.shape[0], before)))
                prefix = previous[:, :before].to(new.device) if previous is not None else new[:, :0]
                getattr(pkv, kind)[layer_idx] = torch.cat((prefix, new), dim=1)
            if do_tags:
                append_metadata(build_step_kv_tags(req_state, mmap, hidden.shape[1], hidden.device), tags_before, "_kv_scope_tags")
            if do_pos:
                append_metadata(step_pos, pos_before, "_kv_src_pos")
            if need_mass:
                append_metadata(mmap.mass.to(device=hidden.device, dtype=torch.float32).view(hidden.shape[:2]), mass_before, "_kv_mass")
    return out, weights


def run_block_operator(rt, *, req_state, site, call_key, hidden, mmap, producer,
                       is_replay, run_native, output_attentions, returns_tuple, seq_dim):
    ci, action = producer
    op = operator_module(rt, site, ci)
    spec = rt.plan.spec.sites[site]
    from omnispeed._runtime.op_ctx import extract_round_idx
    need_grad = rt.plan.layer_needs_autograd(spec.component, spec.layer_idx, req_state.phase,
                                           round_idx=extract_round_idx(rt.plan, site, call_key))

    def run_subset(h_sub, active_idx):
        if active_idx.ndim != 1 or active_idx.dtype not in (torch.int32, torch.int64):
            raise ConfigValidationError("run_native_subset requires ascending flat integer indices.")
        if active_idx.numel() == 0:
            return ((h_sub, None) if output_attentions else (h_sub,)) if returns_tuple else h_sub
        active_idx = active_idx.to(device=h_sub.device, dtype=torch.int64)
        sample_counts = None
        batched_3d = mmap.layout == "padded_3d" and mmap.batch_size > 1
        if batched_3d:
            if h_sub.ndim != 3 or h_sub.shape[0] != mmap.batch_size or active_idx.numel() != h_sub.shape[0] * h_sub.shape[1]:
                raise ConfigValidationError("Batched run_native_subset requires a fixed count of valid rows per sample.")
            sample_counts = (h_sub.shape[1],) * mmap.batch_size
        elif int(h_sub.shape[seq_dim]) != int(active_idx.numel()):
            raise ConfigValidationError("run_native_subset h_sub sequence length must match active_idx.numel().")
        with torch.no_grad():
            sub_map, _ = mmap.apply_select(active_idx.detach(), sample_counts=sample_counts)
        key = ("_sub_block_map", mmap.domain)
        previous = req_state.step_cache.get(key)
        req_state.step_cache[key] = (sub_map, active_idx, None)
        try:
            # For B>1 padded_3d, sub_map carries per-sample coords; pass None so backbone does not slice dim-1 with flat [0, B*L) indices.
            return run_native(h_sub, None if batched_3d else active_idx)
        finally:
            if previous is None:
                req_state.step_cache.pop(key, None)
            else:
                req_state.step_cache[key] = previous

    ctx = BlockSiteOpContext(
        **context_common(rt, req_state, site=site, layer_idx=spec.layer_idx, mmap=mmap,
                         action=action, seq_dim=seq_dim, is_replay=is_replay,
                         need_grad=need_grad, call_key=call_key),
        run_native=run_native, run_native_subset=run_subset,
        output_attentions=output_attentions, returns_tuple=returns_tuple,
    )
    result = op.forward_site(hidden, ctx)
    h = result[0] if isinstance(result, tuple) else result
    weights = result[1] if isinstance(result, tuple) and len(result) > 1 else None
    return ((h, weights) if output_attentions else (h,)) if returns_tuple else h
