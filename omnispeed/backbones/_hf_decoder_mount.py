# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Shared HuggingFace causal-decoder sublayer (`self_attn` / `mlp` / `keep_kv`) mounting.

Layer L2 (`omnispeed.backbones`): depends ONLY on `omnispeed.core`, `omnispeed.backbones.*`,
`torch`, and stdlib at module top-level.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from typing import Any, Callable

import torch
from torch import nn

from omnispeed.backbones._hf_sublayers import (
    _resolve_layer_map,
    _resolve_pad_info,
    _run_fa2_padded_varlen,
    make_hf_static_fa2_attn_patches,
)
from omnispeed.backbones._packed_varlen import run_packed_1d_varlen_attn
from omnispeed.backbones.projection import clear_ephemeral_on_proj
from omnispeed.backbones.spec import build_causal_mask
from omnispeed.core.state import LayeredCache, RequestState
from omnispeed.core.types import (
    AttnScoreQuery,
    BackendCapabilityError,
    LLM_ATTN_QK,
    LLM_FFN_DOWN_IN,
    LLM_FFN_IN,
    LLM_FFN_OUT,
    LLM_MOE_ROUTER_LOGITS,
    LLM_ROPE_COS_SIN,
    PatchSpec,
)


def mount_hf_decoder_sublayers(
    language_model: nn.Module,
    *,
    plan: Any,
    runtime: Any,
    rope_seq_dim: int,
    rotate_single_fn: Callable[[nn.Module, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    component: str = "llm",
    moe_returns_tuple: bool = False,
) -> list[PatchSpec]:
    """Mount touched `self_attn` (Skip + Signals + KVPrune), `mlp` (FFN Skip), and zero-sync padded FA2."""
    cfg = language_model.config
    num_heads = int(cfg.num_attention_heads)
    num_kv_heads = int(getattr(cfg, "num_key_value_heads", num_heads))
    head_dim = int(getattr(cfg, "head_dim", None) or (int(cfg.hidden_size) // num_heads))
    inter_size = int(getattr(cfg, "intermediate_size", None) or getattr(cfg, "moe_intermediate_size", None) or 0)
    tag_layers = plan.layers_needing_kv_tags(component)
    pos_layers = plan.layers_needing_kv_positions(component) if hasattr(plan, "layers_needing_kv_positions") else frozenset()
    mass_layers = plan.layers_needing_kv_mass(component) if hasattr(plan, "layers_needing_kv_mass") else frozenset()
    is_fa2 = getattr(cfg, "_attn_implementation", None) == "flash_attention_2"
    fa2_varlen_fn: Callable[..., torch.Tensor] | None = None
    if is_fa2:
        try:
            from flash_attn import flash_attn_varlen_func

            fa2_varlen_fn = flash_attn_varlen_func
        except Exception:
            fa2_varlen_fn = None

    patches: list[PatchSpec] = []
    attn_patched_layers: set[int] = set()

    for l_idx, dec_layer in enumerate(language_model.layers):
        attn_site = f"{component}.layer.{l_idx}.attn"
        ffn_site = f"{component}.layer.{l_idx}.ffn"
        has_attn_bind = plan.has_any_binding_at(attn_site)
        has_sig = bool(plan.layer_signal_subscriptions(component, l_idx))
        need_tag = l_idx in tag_layers
        need_pos = l_idx in pos_layers
        s_attn = getattr(dec_layer, "self_attn", None)
        if s_attn is None:
            attn_patched_layers.add(l_idx)
        elif has_attn_bind or has_sig or need_tag or need_pos or (l_idx in mass_layers):
            attn_patched_layers.add(l_idx)
            q_norm_m = getattr(s_attn, "q_norm", None)
            k_norm_m = getattr(s_attn, "k_norm", None)
            l_gate_kind = (
                plan.spec.layer_schemas[l_idx].attn_output_gate
                if l_idx < len(plan.spec.layer_schemas)
                else ("sigmoid" if bool(getattr(s_attn, "attn_output_gate", False)) else "none")
            )

            def _make_attn_patch(
                orig_attn: Callable[..., Any],
                idx: int = l_idx,
                site: str = attn_site,
                a_mod: nn.Module = s_attn,
                d_layer: nn.Module = dec_layer,
                track_this_layer: bool = need_tag,
                track_pos_layer: bool = need_pos,
                qn_fn: Any = q_norm_m,
                kn_fn: Any = k_norm_m,
                g_kind: str = l_gate_kind,
            ) -> Callable[..., Any]:
                def _patched_attn(
                    hidden_states: torch.Tensor,
                    attention_mask: torch.Tensor | None = None,
                    position_ids: torch.Tensor | None = None,
                    past_key_values: Any = None,
                    output_attentions: bool = False,
                    use_cache: bool | None = None,
                    cache_position: torch.Tensor | None = None,
                    position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
                    **kwargs: Any,
                ) -> tuple[torch.Tensor, Any]:
                    eff_use_cache = (past_key_values is not None) if use_cache is None else bool(use_cache)
                    req = kwargs.pop("_omni_req", None) or runtime.active_request
                    if runtime.is_disabled or req is None or position_embeddings is None:
                        return orig_attn(
                            hidden_states=hidden_states, attention_mask=attention_mask, position_ids=position_ids,
                            past_key_values=past_key_values, output_attentions=output_attentions, use_cache=eff_use_cache,
                            cache_position=cache_position, position_embeddings=position_embeddings, **kwargs,
                        )
                    bsz, q_len, _ = hidden_states.shape
                    dev = hidden_states.device
                    cos, sin = position_embeddings
                    attn_type = getattr(d_layer, "attention_type", "full_attention")
                    slide_win = getattr(cfg, "sliding_window", None) if attn_type == "sliding_attention" else None
                    has_pad, q_val_2d, q_counts = _resolve_pad_info(
                        req, component, idx, bsz, q_len, past_key_values, eff_use_cache, dev
                    )

                    def _lazy_base_mask() -> torch.Tensor | None:
                        if attention_mask is not None:
                            return attention_mask
                        return build_causal_mask(
                            past_key_values=past_key_values, layer_idx=idx, q_len=q_len, batch_size=bsz,
                            dtype=hidden_states.dtype, device=dev, attn_impl="eager", sliding_window=slide_win,
                            q_valid_mask=q_val_2d,
                        )

                    q_p = runtime.get_projection_or_module(f"{component}.layer.{idx}.attn.q_proj", getattr(a_mod, "q_proj", None))
                    k_p = runtime.get_projection_or_module(f"{component}.layer.{idx}.attn.k_proj", getattr(a_mod, "k_proj", None))
                    v_p = runtime.get_projection_or_module(f"{component}.layer.{idx}.attn.v_proj", getattr(a_mod, "v_proj", None))
                    o_p = runtime.get_projection_or_module(f"{component}.layer.{idx}.attn.o_proj", getattr(a_mod, "o_proj", None))

                    def _apply_rope_sub(
                        q_t: torch.Tensor, k_t: torch.Tensor, q_rows: torch.Tensor | None, kv_rows: torch.Tensor | None
                    ) -> tuple[torch.Tensor, torch.Tensor]:
                        if q_t.shape[2] > 0:
                            cq = cos.index_select(rope_seq_dim, q_rows) if q_rows is not None else cos
                            sq = sin.index_select(rope_seq_dim, q_rows) if q_rows is not None else sin
                            q_t = rotate_single_fn(a_mod, q_t, cq, sq)
                        if k_t.shape[2] > 0:
                            ck = cos.index_select(rope_seq_dim, kv_rows) if kv_rows is not None else cos
                            sk = sin.index_select(rope_seq_dim, kv_rows) if kv_rows is not None else sin
                            k_t = rotate_single_fn(a_mod, k_t, ck, sk)
                        return q_t, k_t

                    def _run_native() -> tuple[torch.Tensor, Any]:
                        cur_m = _resolve_layer_map(req, component, idx, bsz, q_len)
                        if cur_m.layout == "packed_1d" and cur_m.batch_size > 1 and not output_attentions:
                            return run_packed_1d_varlen_attn(
                                a_mod=a_mod, layer_idx=idx, hidden_packed=hidden_states,
                                position_embeddings=position_embeddings, rotate_single_fn=rotate_single_fn,
                                q_proj_fn=q_p.project, k_proj_fn=k_p.project, v_proj_fn=v_p.project, o_proj_fn=o_p.project,
                                num_heads=num_heads, num_kv_heads=num_kv_heads, head_dim=head_dim,
                                sample_counts=cur_m.host_sample_valid_counts or (q_len,),
                                pad_side=cur_m.pad_side, past_key_values=past_key_values,
                                use_cache=eff_use_cache, req_state=req, fa2_varlen_fn=fa2_varlen_fn,
                                q_norm_fn=qn_fn, k_norm_fn=kn_fn, attn_output_gate=g_kind,
                            )
                        if is_fa2 and fa2_varlen_fn is not None and has_pad and not output_attentions:
                            return _run_fa2_padded_varlen(
                                a_mod=a_mod, layer_idx=idx, hidden_states=hidden_states,
                                position_embeddings=position_embeddings, rotate_single_fn=rotate_single_fn,
                                q_proj_fn=q_p.project, k_proj_fn=k_p.project, v_proj_fn=v_p.project, o_proj_fn=o_p.project,
                                num_heads=num_heads, num_kv_heads=num_kv_heads, head_dim=head_dim,
                                past_key_values=past_key_values, use_cache=eff_use_cache,
                                q_val_2d=q_val_2d, q_counts=q_counts, fa2_varlen_fn=fa2_varlen_fn, req=req,
                                q_norm_fn=qn_fn, k_norm_fn=kn_fn, attn_output_gate=g_kind,
                            )
                        return orig_attn(
                            hidden_states=hidden_states, attention_mask=attention_mask, position_ids=position_ids,
                            past_key_values=past_key_values, output_attentions=output_attentions, use_cache=eff_use_cache,
                            cache_position=cache_position, position_embeddings=position_embeddings, **kwargs,
                        )

                    r_idx = req.step_cache.get("_cur_loop_round_idx")
                    ckey_a = (component, idx) if r_idx is None else (component, idx, r_idx)
                    subs = plan.layer_signal_subscriptions(component, idx, req.phase, round_idx=r_idx)

                    def _proj_qk_pre(h_in: torch.Tensor, is_k: bool = False) -> torch.Tensor:
                        if not is_k:
                            raw = q_p.project(h_in)
                            q_4d = raw.view(bsz, q_len, num_heads, 2 * head_dim).chunk(2, dim=-1)[0] if g_kind != "none" else raw.view(bsz, q_len, num_heads, head_dim)
                            return (qn_fn(q_4d) if qn_fn is not None else q_4d).transpose(1, 2)
                        k_4d = k_p.project(h_in).view(bsz, q_len, num_kv_heads, head_dim)
                        return (kn_fn(k_4d) if kn_fn is not None else k_4d).transpose(1, 2)

                    def _pop_sigs() -> None:
                        sig_done = ("_llm_sig_done", component, idx, r_idx)
                        need_grad = hasattr(plan, "layer_needs_autograd") and plan.layer_needs_autograd(component, idx, req.phase, round_idx=r_idx)
                        if not subs or (sig_done in req.step_cache and not need_grad):
                            return
                        wanted_set = {s for _, ss in subs for s in ss}
                        has_score_q = any(isinstance(s, AttnScoreQuery) for s in wanted_set)
                        need_qk_sigs = (LLM_ATTN_QK in wanted_set and not need_grad) or has_score_q
                        for s_name, ss in subs:
                            if LLM_ROPE_COS_SIN in ss:
                                req.signals[(ckey_a, s_name, LLM_ROPE_COS_SIN)] = (cos.detach(), sin.detach())
                        if not need_qk_sigs:
                            if torch.is_grad_enabled() or req.phase == "train":
                                req.step_cache[sig_done] = True
                            return
                        try:
                            with torch.set_grad_enabled(bool(need_grad and torch.is_grad_enabled())):
                                q_pre = _proj_qk_pre(hidden_states, is_k=False)
                                q_post = rotate_single_fn(a_mod, q_pre, cos, sin)
                                need_pre = any(getattr(s, "pre_rope", False) for s in wanted_set)
                                kv_val_m: torch.Tensor | None = None
                                eff_mmap = _resolve_layer_map(req, component, idx, bsz, q_len).to_device(dev)
                                if idx in req.kv4_step_k:
                                    k_post = req.kv4_step_k[idx]
                                    kv_val_m = req.kv4_step_val.get(idx)
                                    k_pre = _proj_qk_pre(hidden_states, is_k=True) if need_pre else None
                                elif eff_mmap.layout == "packed_1d" and eff_mmap.batch_size > 1:
                                    k_pre = _proj_qk_pre(hidden_states, is_k=True)
                                    k_post = rotate_single_fn(a_mod, k_pre, cos, sin)
                                    if not need_pre:
                                        k_pre = None
                                elif eff_use_cache and isinstance(past_key_values, LayeredCache):
                                    used = past_key_values.layer_length(idx)
                                    kv_val_m = past_key_values.get_kv_valid_mask(idx)
                                    k_post = (
                                        past_key_values._k_store[idx]
                                        if past_key_values.mode == "dynamic"
                                        else past_key_values.get_static_bshd_buffers(idx)[0][:, :used].transpose(1, 2)
                                    )
                                    if need_pre:
                                        if used > q_len:
                                            raise BackendCapabilityError(
                                                "AttnScoreQuery(pre_rope=True) is only supported on initial prefill without cached history."
                                            )
                                        k_pre = _proj_qk_pre(hidden_states, is_k=True)
                                    else:
                                        k_pre = None
                                else:
                                    k_pre = _proj_qk_pre(hidden_states, is_k=True)
                                    k_post = rotate_single_fn(a_mod, k_pre, cos, sin)
                                    kv_val_m = q_val_2d
                                if k_post is not None:
                                    for s_name, ss in subs:
                                        if LLM_ATTN_QK in ss and not need_grad:
                                            req.signals[(ckey_a, s_name, LLM_ATTN_QK)] = (q_post.detach(), k_post.detach())
                                    runtime.populate_llm_signals(
                                        req, call_key=ckey_a, sites_and_signals=subs,
                                        q_pre_rope=q_pre, q_post_rope=q_post, k_all_post_rope=k_post,
                                        k_all_pre_rope=k_pre, mmap=eff_mmap, scaling=float(a_mod.scaling),
                                        sliding_window=slide_win, kv_valid_mask=kv_val_m,
                                    )
                                    if torch.is_grad_enabled() or req.phase == "train":
                                        req.step_cache[sig_done] = True
                        finally:
                            clear_ephemeral_on_proj(q_p, k_p)

                    return runtime.execute_attn_site(
                        req_state=req, site=site, layer_idx=idx, call_key=ckey_a,
                        hidden_states=hidden_states, domain=component, run_native_attn=_run_native,
                        q_proj=q_p, k_proj=k_p, v_proj=v_p, o_proj=o_p, num_heads=num_heads,
                        num_kv_heads=num_kv_heads, head_dim=head_dim, scaling=float(a_mod.scaling),
                        apply_rope_fn=_apply_rope_sub, past_key_values=past_key_values, use_cache=eff_use_cache,
                        base_causal_mask_fn=_lazy_base_mask, track_kv_tags=track_this_layer,
                        track_kv_pos=track_pos_layer, output_attentions=output_attentions,
                        dropout_p=float(getattr(a_mod, "attention_dropout", 0.0)),
                        training=a_mod.training, populate_signals_fn=_pop_sigs if subs else None,
                        attn_output_gate=g_kind, q_norm_fn=qn_fn, k_norm_fn=kn_fn,
                    )

                return _patched_attn

            patches.extend(
                make_hf_static_fa2_attn_patches(
                    language_model,
                    runtime=runtime,
                    rotate_qk_fn=lambda mod, q_t, k_t, pe: (
                        rotate_single_fn(mod, q_t, pe[0], pe[1]),
                        rotate_single_fn(mod, k_t, pe[0], pe[1]),
                    ),
                    untouched_only={l_idx},
                )
            )
            patches.append(PatchSpec(owner=s_attn, attr="forward", make_fn=_make_attn_patch))

        has_ffn_sig = any(
            sig in (LLM_FFN_IN, LLM_FFN_DOWN_IN, LLM_FFN_OUT, LLM_MOE_ROUTER_LOGITS)
            for _, sigs in plan.layer_signal_subscriptions(component, l_idx)
            for sig in sigs
        )
        is_moe_layer = l_idx < len(plan.spec.ffn_schemas) and plan.spec.ffn_schemas[l_idx].is_moe
        if plan.has_any_binding_at(ffn_site) or has_ffn_sig or is_moe_layer:
            mlp_mod = dec_layer.mlp

            def _make_mlp_patch(
                orig_mlp: Callable[[torch.Tensor], Any],
                idx: int = l_idx,
                site: str = ffn_site,
                m_mod: nn.Module = mlp_mod,
                moe_flag: bool = is_moe_layer,
            ) -> Callable[[torch.Tensor], Any]:
                def _patched_mlp(x: torch.Tensor) -> Any:
                    req = runtime.active_request
                    if runtime.is_disabled or req is None:
                        return orig_mlp(x)
                    last_router: list[Any] = [None, False, False]  # [r_logits, orig_returned_tuple, orig_called]
                    r_idx_m = req.step_cache.get("_cur_loop_round_idx")
                    ckey_m = (component, idx) if r_idx_m is None else (component, idx, r_idx_m)
                    subs_now = plan.layer_signal_subscriptions(component, idx, req.phase, round_idx=r_idx_m) if moe_flag else ()
                    want_router = any(LLM_MOE_ROUTER_LOGITS in ss for _, ss in subs_now)
                    need_grad = bool(moe_flag and hasattr(plan, "layer_needs_autograd") and plan.layer_needs_autograd(component, idx, req.phase, round_idx=r_idx_m))

                    def _publish_router(r_val: torch.Tensor | None) -> None:
                        if want_router and r_val is not None:
                            val_r = r_val if need_grad else r_val.detach()
                            for s_name, ss in subs_now:
                                if LLM_MOE_ROUTER_LOGITS in ss:
                                    req.signals[(ckey_m, s_name, LLM_MOE_ROUTER_LOGITS)] = val_r

                    def _run_ffn_tensor(x_in: torch.Tensor) -> torch.Tensor:
                        last_router[2] = True
                        raw = orig_mlp(x_in)
                        if isinstance(raw, tuple):
                            r_t = raw[1] if len(raw) > 1 else None
                            last_router[0] = r_t
                            last_router[1] = True
                            out_raw = raw[0]
                        else:
                            r_t = None
                            out_raw = raw
                        if moe_flag:
                            if (want_router or req.metadata.get("_collect_router_logits", False)) and r_t is None and hasattr(m_mod, "gate"):
                                r_t = m_mod.gate(x_in.reshape(-1, int(x_in.shape[-1])))
                                last_router[0] = r_t
                            if r_t is not None:
                                full_toks = int(x.numel() // max(1, int(x.shape[-1])))
                                in_toks = int(x_in.numel() // max(1, int(x_in.shape[-1])))
                                if in_toks == full_toks and x.ndim == 3:
                                    cur_m = _resolve_layer_map(req, component, idx, int(x.shape[0]), int(x.shape[1]))
                                    r_val_1d = cur_m.valid_mask if (cur_m.has_padding and cur_m.num_tokens == full_toks) else None
                                else:
                                    r_val_1d = None
                                if req.metadata.get("_collect_router_logits", False):
                                    req.step_cache.setdefault("_moe_router_by_layer", {})[(component, idx)] = (r_t, r_val_1d)
                            _publish_router(r_t)
                        return out_raw

                    def _record_custom_router(r_t: torch.Tensor) -> None:
                        last_router[0] = r_t
                        last_router[1] = moe_returns_tuple
                        last_router[2] = True
                        if moe_flag:
                            full_toks = int(x.numel() // max(1, int(x.shape[-1])))
                            in_toks = int(r_t.shape[0])
                            if in_toks == full_toks and x.ndim == 3:
                                cur_m = _resolve_layer_map(req, component, idx, int(x.shape[0]), int(x.shape[1]))
                                r_val_1d = cur_m.valid_mask if (cur_m.has_padding and cur_m.num_tokens == full_toks) else None
                            else:
                                r_val_1d = None
                            if req.metadata.get("_collect_router_logits", False):
                                req.step_cache.setdefault("_moe_router_by_layer", {})[(component, idx)] = (r_t, r_val_1d)
                            _publish_router(r_t)

                    g_p = runtime.get_projection_or_module(f"{component}.layer.{idx}.ffn.gate_proj", getattr(m_mod, "gate_proj", None))
                    u_p = runtime.get_projection_or_module(
                        f"{component}.layer.{idx}.ffn.up_proj",
                        getattr(m_mod, "up_proj", getattr(m_mod, "fc1", getattr(m_mod, "linear_fc1", None))),
                    )
                    d_p = runtime.get_projection_or_module(
                        f"{component}.layer.{idx}.ffn.down_proj",
                        getattr(m_mod, "down_proj", getattr(m_mod, "fc2", getattr(m_mod, "linear_fc2", None))),
                    )
                    act_fn = getattr(m_mod, "act_fn", getattr(m_mod, "activation_fn", torch.nn.functional.silu))
                    out_t = runtime.execute_ffn_site(
                        req_state=req, site=site, call_key=ckey_m, hidden_states=x, domain=component,
                        run_native_ffn=_run_ffn_tensor, gate_proj=g_p, up_proj=u_p, down_proj=d_p,
                        act_fn=act_fn, inter_size=inter_size, seq_dim=1,
                        moe_module=m_mod if moe_flag else None,
                        record_router_fn=_record_custom_router if moe_flag else None,
                    )
                    if moe_flag:
                        r_logits = last_router[0]
                        orig_called = bool(last_router[2])
                        if not orig_called:
                            req.step_cache.get("_moe_router_by_layer", {}).pop((component, idx), None)
                        eff_ret_tup = bool(last_router[1]) if orig_called else moe_returns_tuple
                        if eff_ret_tup:
                            return out_t, r_logits
                    return out_t

                return _patched_mlp

            patches.append(PatchSpec(owner=mlp_mod, attr="forward", make_fn=_make_mlp_patch))

    remaining = {
        i for i in (set(range(len(language_model.layers))) - attn_patched_layers)
        if getattr(language_model.layers[i], "self_attn", None) is not None
    }
    if remaining:
        patches.extend(
            make_hf_static_fa2_attn_patches(
                language_model,
                runtime=runtime,
                rotate_qk_fn=lambda mod, q_t, k_t, pe: (
                    rotate_single_fn(mod, q_t, pe[0], pe[1]),
                    rotate_single_fn(mod, k_t, pe[0], pe[1]),
                ),
                untouched_only=remaining,
            )
        )
        if (is_fa2 and fa2_varlen_fn is not None) or runtime.llm_layout == "packed_1d":
            for l_idx in sorted(remaining):
                s_attn = language_model.layers[l_idx].self_attn
                u_qn = getattr(s_attn, "q_norm", None)
                u_kn = getattr(s_attn, "k_norm", None)
                u_gate = (
                    plan.spec.layer_schemas[l_idx].attn_output_gate
                    if l_idx < len(plan.spec.layer_schemas)
                    else ("sigmoid" if bool(getattr(s_attn, "attn_output_gate", False)) else "none")
                )

                def _make_untouched_pad_fa2(
                    orig_a: Callable[..., Any],
                    idx: int = l_idx,
                    a_mod: nn.Module = s_attn,
                    qn_fn: Any = u_qn,
                    kn_fn: Any = u_kn,
                    g_kind: str = u_gate,
                ) -> Callable[..., Any]:
                    def _patched_u_fa2(
                        hidden_states: torch.Tensor,
                        attention_mask: torch.Tensor | None = None,
                        position_ids: torch.Tensor | None = None,
                        past_key_values: Any = None,
                        output_attentions: bool = False,
                        use_cache: bool = False,
                        cache_position: torch.Tensor | None = None,
                        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
                        **kwargs: Any,
                    ) -> tuple[torch.Tensor, Any]:
                        req = kwargs.pop("_omni_req", None) or runtime.active_request
                        if runtime.is_disabled or req is None or position_embeddings is None or output_attentions:
                            return orig_a(
                                hidden_states=hidden_states, attention_mask=attention_mask, position_ids=position_ids,
                                past_key_values=past_key_values, output_attentions=output_attentions, use_cache=use_cache,
                                cache_position=cache_position, position_embeddings=position_embeddings, **kwargs,
                            )
                        bsz, q_len, _ = hidden_states.shape
                        cur_m = _resolve_layer_map(req, component, idx, bsz, q_len)
                        q_u = runtime.get_projection_or_module(f"{component}.layer.{idx}.attn.q_proj", getattr(a_mod, "q_proj", None))
                        k_u = runtime.get_projection_or_module(f"{component}.layer.{idx}.attn.k_proj", getattr(a_mod, "k_proj", None))
                        v_u = runtime.get_projection_or_module(f"{component}.layer.{idx}.attn.v_proj", getattr(a_mod, "v_proj", None))
                        o_u = runtime.get_projection_or_module(f"{component}.layer.{idx}.attn.o_proj", getattr(a_mod, "o_proj", None))
                        qf = q_u.project if hasattr(q_u, "project") else q_u
                        kf = k_u.project if hasattr(k_u, "project") else k_u
                        vf = v_u.project if hasattr(v_u, "project") else v_u
                        of = o_u.project if hasattr(o_u, "project") else o_u
                        if cur_m.layout == "packed_1d" and cur_m.batch_size > 1:
                            return run_packed_1d_varlen_attn(
                                a_mod=a_mod, layer_idx=idx, hidden_packed=hidden_states,
                                position_embeddings=position_embeddings, rotate_single_fn=rotate_single_fn,
                                q_proj_fn=qf, k_proj_fn=kf, v_proj_fn=vf, o_proj_fn=of,
                                num_heads=num_heads, num_kv_heads=num_kv_heads, head_dim=head_dim,
                                sample_counts=cur_m.host_sample_valid_counts or (q_len,),
                                pad_side=cur_m.pad_side, past_key_values=past_key_values,
                                use_cache=use_cache, req_state=req, fa2_varlen_fn=fa2_varlen_fn,
                                q_norm_fn=qn_fn, k_norm_fn=kn_fn, attn_output_gate=g_kind,
                            )
                        has_pad, q_val_2d, q_counts = _resolve_pad_info(
                            req, component, idx, bsz, q_len, past_key_values, use_cache, hidden_states.device
                        )
                        if not has_pad or not is_fa2 or fa2_varlen_fn is None:
                            return orig_a(
                                hidden_states=hidden_states, attention_mask=attention_mask, position_ids=position_ids,
                                past_key_values=past_key_values, output_attentions=output_attentions, use_cache=use_cache,
                                cache_position=cache_position, position_embeddings=position_embeddings, **kwargs,
                            )
                        return _run_fa2_padded_varlen(
                            a_mod=a_mod, layer_idx=idx, hidden_states=hidden_states,
                            position_embeddings=position_embeddings, rotate_single_fn=rotate_single_fn,
                            q_proj_fn=qf, k_proj_fn=kf, v_proj_fn=vf, o_proj_fn=of,
                            num_heads=num_heads, num_kv_heads=num_kv_heads, head_dim=head_dim,
                            past_key_values=past_key_values, use_cache=use_cache,
                            q_val_2d=q_val_2d, q_counts=q_counts, fa2_varlen_fn=fa2_varlen_fn, req=req,
                            q_norm_fn=qn_fn, k_norm_fn=kn_fn, attn_output_gate=g_kind,
                        )

                    return _patched_u_fa2

                patches.append(PatchSpec(owner=s_attn, attr="forward", make_fn=_make_untouched_pad_fa2))
    return patches


def make_hf_keep_kv_block_runner(
    dec_layer: nn.Module,
    *,
    layer_idx: int,
    language_model: nn.Module,
    runtime: Any,
    rope_seq_dim: int,
    rotate_single_fn: Callable[[nn.Module, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor],
    component: str = "llm",
    returns_tuple: bool = True,
) -> Callable[..., Any]:
    """Build `run_keep_kv` callback for HF decoder layers (`ShortV / OpSkip FROZEN`)."""
    cfg = language_model.config
    num_heads = int(cfg.num_attention_heads)
    num_kv_heads = int(getattr(cfg, "num_key_value_heads", num_heads))
    head_dim = int(getattr(cfg, "head_dim", None) or (int(cfg.hidden_size) // num_heads))
    a_mod = dec_layer.self_attn
    qn_fn = getattr(a_mod, "q_norm", None)
    kn_fn = getattr(a_mod, "k_norm", None)
    g_kind = (
        runtime.plan.spec.layer_schemas[layer_idx].attn_output_gate
        if layer_idx < len(runtime.plan.spec.layer_schemas)
        else ("sigmoid" if bool(getattr(a_mod, "attn_output_gate", False)) else "none")
    )
    attn_type = getattr(dec_layer, "attention_type", "full_attention")
    slide_win = getattr(cfg, "sliding_window", None) if attn_type == "sliding_attention" else None

    def _run_keep_kv(
        cur_h: torch.Tensor,
        active_idx: torch.Tensor | None,
        *,
        req_state: RequestState,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        past_key_values: Any,
        use_cache: bool,
        output_attentions: bool,
        q_valid_mask: torch.Tensor | None = None,
    ) -> Any:
        cos, sin = position_embeddings
        bsz, q_len, _ = cur_h.shape
        base_mask = build_causal_mask(
            past_key_values=past_key_values, layer_idx=layer_idx, q_len=q_len, batch_size=bsz,
            dtype=cur_h.dtype, device=cur_h.device, attn_impl="eager", sliding_window=slide_win,
            q_valid_mask=q_valid_mask,
        )

        def _apply_rope_sub(
            q_t: torch.Tensor, k_t: torch.Tensor, q_rows: torch.Tensor | None, kv_rows: torch.Tensor | None
        ) -> tuple[torch.Tensor, torch.Tensor]:
            if q_t.shape[2] > 0:
                cq = cos.index_select(rope_seq_dim, q_rows) if q_rows is not None else cos
                sq = sin.index_select(rope_seq_dim, q_rows) if q_rows is not None else sin
                q_t = rotate_single_fn(a_mod, q_t, cq, sq)
            if k_t.shape[2] > 0:
                ck = cos.index_select(rope_seq_dim, kv_rows) if kv_rows is not None else cos
                sk = sin.index_select(rope_seq_dim, kv_rows) if kv_rows is not None else sin
                k_t = rotate_single_fn(a_mod, k_t, ck, sk)
            return q_t, k_t

        q_p = runtime.get_projection_or_module(f"{component}.layer.{layer_idx}.attn.q_proj", a_mod.q_proj)
        k_p = runtime.get_projection_or_module(f"{component}.layer.{layer_idx}.attn.k_proj", a_mod.k_proj)
        v_p = runtime.get_projection_or_module(f"{component}.layer.{layer_idx}.attn.v_proj", a_mod.v_proj)
        o_p = runtime.get_projection_or_module(f"{component}.layer.{layer_idx}.attn.o_proj", a_mod.o_proj)

        out_tup = runtime.run_keep_kv_decoder_block(
            req_state=req_state, layer_idx=layer_idx, hidden_states=cur_h, active_idx=active_idx,
            input_layernorm=dec_layer.input_layernorm, post_attention_layernorm=dec_layer.post_attention_layernorm,
            mlp_fn=dec_layer.mlp, q_proj=q_p, k_proj=k_p, v_proj=v_p, o_proj=o_p,
            num_heads=num_heads, num_kv_heads=num_kv_heads, head_dim=head_dim, scaling=float(a_mod.scaling),
            apply_rope_fn=_apply_rope_sub, past_key_values=past_key_values, use_cache=use_cache,
            base_causal_mask=base_mask, dropout_p=float(getattr(a_mod, "attention_dropout", 0.0)),
            training=a_mod.training, output_attentions=output_attentions,
            attn_output_gate=g_kind, q_norm_fn=qn_fn, k_norm_fn=kn_fn,
        )
        return out_tup if returns_tuple else out_tup[0]

    return _run_keep_kv


__all__ = ["make_hf_keep_kv_block_runner", "mount_hf_decoder_sublayers"]
