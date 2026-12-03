# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Shared HuggingFace `language_model.forward` and `GenerationMixin.generate` wrappers.

Layer L2 (`omnispeed.backbones`): depends ONLY on `omnispeed.core`, `torch`, and stdlib
(`transformers` imported lazily inside functions).
Extracted from `omnispeed.backbones.spec` and re-exported there for 100% compatibility.
Supports:
- Standard GQA + hybrid `recurrent_conv_state` (`GatedDeltaNet` 2D mask vs 4D causal mask);
- Both tuple-returning (`Qwen2.5`) and bare-`Tensor`-returning (`Qwen3-VL`, `Qwen3.5`) decoder layers;
- Post-layer side-stream injection hooks (`post_layer_hook_fn` for `Qwen3-VL DeepStack`);
- `inputs_embeds` & multimodal pre-expansion static cache capacity estimation in `generate`.

Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from typing import Any, Callable, Mapping

import torch
from torch import nn

from omnispeed.backbones._mask import build_causal_mask
from omnispeed.core.layout import ModalityMap
from omnispeed.core.state import LayeredCache, RequestState
from omnispeed.core.types import PatchSpec, UnsupportedGenerationModeError


def make_hf_text_model_forward_patch(
    language_model: nn.Module,
    *,
    runtime: Any,
    touched_llm_layers: set[int],
    static_llm_skips: Mapping[int, frozenset[str]],
    recompute_rope_fn: Callable[[torch.Tensor, Any], tuple[torch.Tensor, torch.Tensor]],
    normalize_pos_ids_fn: Callable[[torch.Tensor | None, torch.Tensor, int], torch.Tensor],
    post_layer_hook_fn: Callable[[int, torch.Tensor, RequestState], torch.Tensor] | None = None,
    rotate_single_fn: Callable[[nn.Module, torch.Tensor, torch.Tensor, torch.Tensor], torch.Tensor] | None = None,
    loop_owner_model: nn.Module | None = None,
) -> PatchSpec:
    """Shared HF `language_model.forward` wrapper maintaining RoPE and per-layer hybrid/KV masks."""
    from transformers.modeling_outputs import BaseModelOutputWithPast

    def _make_tm_forward(orig_tm_forward: Callable[..., Any]) -> Callable[..., Any]:
        def _patched_tm_forward(
            input_ids: torch.Tensor | None = None,
            attention_mask: Any = None,
            position_ids: torch.Tensor | None = None,
            past_key_values: Any = None,
            inputs_embeds: torch.Tensor | None = None,
            use_cache: bool | None = None,
            output_attentions: bool | None = None,
            output_hidden_states: bool | None = None,
            return_dict: bool | None = None,
            cache_position: torch.Tensor | None = None,
            _omni_req: RequestState | None = None,
            **kwargs: Any,
        ) -> Any:
            if runtime.is_disabled or _omni_req is None:
                return orig_tm_forward(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    past_key_values=past_key_values,
                    inputs_embeds=inputs_embeds,
                    use_cache=use_cache,
                    output_attentions=output_attentions,
                    output_hidden_states=output_hidden_states,
                    return_dict=return_dict,
                    cache_position=cache_position,
                    **kwargs,
                )

            cfg = language_model.config
            out_attns = cfg.output_attentions if output_attentions is None else output_attentions
            out_hstates = cfg.output_hidden_states if output_hidden_states is None else output_hidden_states
            do_cache = False if (getattr(language_model, "gradient_checkpointing", False) and language_model.training) else (
                cfg.use_cache if use_cache is None else use_cache
            )
            ret_dict = cfg.use_return_dict if return_dict is None else return_dict
            if inputs_embeds is None:
                inputs_embeds = language_model.embed_tokens(input_ids)

            dg_runner = runtime.decode_graph_runner
            if dg_runner is not None and dg_runner.can_run_step(
                req_state=_omni_req,
                inputs_embeds=inputs_embeds,
                past_key_values=past_key_values,
                use_cache=do_cache,
                output_attentions=out_attns,
                output_hidden_states=out_hstates,
            ):
                dg_out = dg_runner.step(
                    req_state=_omni_req,
                    inputs_embeds=inputs_embeds,
                    past_key_values=past_key_values,
                )
                if not ret_dict:
                    return (dg_out, past_key_values)
                return BaseModelOutputWithPast(
                    last_hidden_state=dg_out,
                    past_key_values=past_key_values,
                    hidden_states=None,
                    attentions=None,
                )

            bsz, dev = int(inputs_embeds.shape[0]), inputs_embeds.device
            if cache_position is None:
                past_seen = past_key_values.get_seq_length() if past_key_values is not None else 0
                cache_position = torch.arange(past_seen, past_seen + inputs_embeds.shape[1], device=dev)

            cur_map = _omni_req.current_map("llm")
            packed_1d_pad_side: str | None = None
            if (
                runtime.llm_layout == "packed_1d"
                and _omni_req.phase in ("prefill", "train")
                and not out_attns
                and not out_hstates
                and cur_map.layout == "padded_3d"
                and (bsz > 1 or cur_map.has_padding)
                and (not isinstance(past_key_values, LayeredCache) or past_key_values.logical_clock == 0)
            ):
                from omnispeed.backbones._packed_varlen import pack_padded_llm_entry

                hidden_states, norm_pos, cur_map, packed_1d_pad_side = pack_padded_llm_entry(
                    hidden_states=inputs_embeds,
                    position_ids_norm=normalize_pos_ids_fn(position_ids, cache_position, bsz),
                    cur_map=cur_map,
                    req_state=_omni_req,
                    rope_seq_dim=runtime.plan.spec.components["llm"].rope_seq_dim,
                )
                position_embeddings = language_model.rotary_emb(hidden_states, norm_pos)
                cache_position = torch.arange(int(hidden_states.shape[1]), device=dev, dtype=torch.int64)
                bsz = 1
            else:
                hidden_states = inputs_embeds
                position_embeddings = language_model.rotary_emb(
                    hidden_states, normalize_pos_ids_fn(position_ids, cache_position, bsz)
                )
            cur_llm_ver = cur_map.version
            attn_impl = getattr(cfg, "_attn_implementation", "eager")
            all_hidden_states = () if out_hstates else None
            all_self_attns = () if out_attns else None
            mask_cache: dict[tuple[int, int, str, torch.device, torch.dtype, int], torch.Tensor | None] = {}
            layer_in_maps: dict[int, ModalityMap] = {}
            _omni_req.metadata["_llm_layer_in_map"] = layer_in_maps
            use_gc = bool(getattr(language_model, "gradient_checkpointing", False) and language_model.training)
            plan = runtime.plan
            has_eff_for_phase = hasattr(plan, "effective_state_for_layer")

            # Pop caller DeepStack kwargs if managed via `post_layer_hook_fn`:
            if post_layer_hook_fn is not None:
                kwargs.pop("visual_pos_masks", None)
                kwargs.pop("deepstack_visual_embeds", None)

            loop_spec = plan.spec.loop_spec
            loop_body_set = frozenset(loop_spec.body_layers) if loop_spec is not None else frozenset()
            loop_body_start = loop_spec.body_layers[0] if (loop_spec is not None and loop_spec.body_layers) else -1
            loop_cfg_parsed = None
            if loop_spec is not None and loop_body_set:
                from omnispeed.backbones._loop_runner import parse_loop_config

                owner_m = loop_owner_model if loop_owner_model is not None else language_model
                raw_lcfg = getattr(getattr(owner_m, "config", None), "omnispeed_loop", None)
                if raw_lcfg is None:
                    raw_lcfg = getattr(cfg, "omnispeed_loop", None)
                loop_cfg_parsed = parse_loop_config(raw_lcfg, len(language_model.layers))

            with runtime.bind_active_request(_omni_req):
                for l_idx, decoder_layer in enumerate(language_model.layers):
                    if l_idx in loop_body_set and loop_cfg_parsed is not None and rotate_single_fn is not None:
                        if l_idx != loop_body_start:
                            continue
                        from omnispeed.backbones._loop_runner import run_hf_loop_body

                        owner_m = loop_owner_model if loop_owner_model is not None else language_model
                        exit_fn = getattr(owner_m, "_omnispeed_loop_exit_fn", None)
                        hidden_states, position_embeddings, cache_position, cur_map = run_hf_loop_body(
                            language_model=language_model,
                            body_layers=loop_cfg_parsed.body_layers,
                            loop_cfg=loop_cfg_parsed,
                            hidden_states=hidden_states,
                            position_embeddings=position_embeddings,
                            cache_position=cache_position,
                            past_key_values=past_key_values,
                            use_cache=do_cache,
                            cur_map=cur_map,
                            req_state=_omni_req,
                            runtime=runtime,
                            recompute_rope_fn=recompute_rope_fn,
                            rotate_single_fn=rotate_single_fn,
                            exit_depths_fn=exit_fn,
                        )
                        cur_llm_ver = cur_map.version
                        continue
                    layer_in_maps[l_idx] = cur_map
                    if out_hstates:
                        all_hidden_states += (hidden_states,)
                    layer_dev = hidden_states.device
                    if position_embeddings[0].device != layer_dev:
                        position_embeddings = (position_embeddings[0].to(layer_dev), position_embeddings[1].to(layer_dev))
                        cache_position = cache_position.to(layer_dev)

                    q_now = int(hidden_states.shape[1])
                    q_val_now = cur_map.valid_mask.to(layer_dev).view(bsz, q_now) if cur_map.has_padding else None
                    l_state_kind = (
                        plan.effective_state_for_layer(l_idx, _omni_req.phase)
                        if has_eff_for_phase
                        else (plan.effective_layer_state_types[l_idx] if l_idx < len(plan.effective_layer_state_types) else "token_kv_cache")
                    )
                    is_recurrent = l_state_kind == "recurrent_conv_state"
                    attn_type = getattr(decoder_layer, "attention_type", getattr(decoder_layer, "layer_type", "full_attention"))
                    slide_win = getattr(cfg, "sliding_window", None) if attn_type == "sliding_attention" else None
                    past_has_pad = (
                        (not is_recurrent)
                        and isinstance(past_key_values, LayeredCache)
                        and past_key_values.get_kv_valid_mask(l_idx) is not None
                    )

                    if l_idx in static_llm_skips and _omni_req.phase in static_llm_skips[l_idx]:
                        layer_mask = None
                    elif is_recurrent:
                        # Linear-attention (`GatedDeltaNet`) expects `None` (unpadded/decode) or 2D `[B, S]` valid mask!
                        layer_mask = q_val_now if (q_val_now is not None and q_now > 1) else None
                    elif packed_1d_pad_side is not None and cur_map.layout == "packed_1d" and cur_map.batch_size > 1:
                        if attn_impl == "flash_attention_2":
                            layer_mask = None
                        else:
                            from omnispeed.backbones._packed_varlen import build_packed_1d_eager_mask

                            layer_mask = build_packed_1d_eager_mask(
                                cur_map.host_sample_valid_counts or (q_now,),
                                q_now,
                                hidden_states.dtype,
                                layer_dev,
                                sliding_window=slide_win,
                            )
                    elif (isinstance(past_key_values, LayeredCache) and past_key_values.mode == "static") or q_val_now is not None or past_has_pad:
                        layer_mask = build_causal_mask(
                            past_key_values=past_key_values, layer_idx=l_idx, q_len=q_now, batch_size=bsz,
                            dtype=hidden_states.dtype, device=layer_dev, attn_impl=attn_impl,
                            sliding_window=slide_win, q_valid_mask=q_val_now,
                        )
                    else:
                        past_phys = past_key_values.layer_length(l_idx) if isinstance(past_key_values, LayeredCache) else 0
                        m_key = (q_now, past_phys + q_now, attn_type, layer_dev, hidden_states.dtype, cur_map.version)
                        if m_key not in mask_cache:
                            mask_cache[m_key] = build_causal_mask(
                                past_key_values=past_key_values, layer_idx=l_idx, q_len=q_now, batch_size=bsz,
                                dtype=hidden_states.dtype, device=layer_dev, attn_impl=attn_impl, sliding_window=slide_win,
                            )
                        layer_mask = mask_cache[m_key]

                    prev_hint = (
                        past_key_values.set_step_valid_hint(q_val_now, cur_map.host_sample_valid_counts)
                        if (do_cache and (not is_recurrent) and isinstance(past_key_values, LayeredCache) and q_val_now is not None)
                        else None
                    )
                    extra_kw = (
                        {"_omni_req": _omni_req, **kwargs}
                        if (l_idx in touched_llm_layers or is_recurrent or attn_impl == "flash_attention_2" or packed_1d_pad_side is not None)
                        else kwargs
                    )
                    _omni_req.step_cache["_cur_llm_layer_idx"] = l_idx
                    try:
                        if use_gc and not getattr(decoder_layer, "gradient_checkpointing", False):
                            gc_anchor = hidden_states.new_zeros((), requires_grad=True) if (torch.is_grad_enabled() and not hidden_states.requires_grad) else None

                            def _gc_run(
                                *a: Any,
                                _i: int = l_idx,
                                _dl: nn.Module = decoder_layer,
                                _kw: dict[str, Any] = extra_kw,
                                _anc: torch.Tensor | None = gc_anchor,
                            ) -> Any:
                                fwd_a = a[:-1] if _anc is not None else a
                                with runtime.bind_active_request(_omni_req):
                                    _omni_req.step_cache["_cur_llm_layer_idx"] = _i
                                    dl_out = _dl(*fwd_a, **_kw)
                                    r_ent = _omni_req.step_cache.get("_moe_router_by_layer", {}).get(("llm", _i))
                                    if r_ent is not None and isinstance(r_ent[0], torch.Tensor):
                                        return ("__omni_gc_moe_t__", r_ent[0], *dl_out) if isinstance(dl_out, tuple) else ("__omni_gc_moe_s__", r_ent[0], dl_out)
                                    return dl_out

                            gc_args = (hidden_states, layer_mask, None, past_key_values, out_attns, do_cache, cache_position, position_embeddings)
                            if gc_anchor is not None:
                                gc_args = (*gc_args, gc_anchor)
                            layer_outputs = language_model._gradient_checkpointing_func(_gc_run, *gc_args)
                            if isinstance(layer_outputs, tuple) and len(layer_outputs) >= 3 and layer_outputs[0] in ("__omni_gc_moe_t__", "__omni_gc_moe_s__"):
                                gc_r = layer_outputs[1]
                                layer_outputs = layer_outputs[2:] if layer_outputs[0] == "__omni_gc_moe_t__" else layer_outputs[2]
                                prev_e = _omni_req.step_cache["_moe_router_by_layer"][("llm", l_idx)]
                                _omni_req.step_cache["_moe_router_by_layer"][("llm", l_idx)] = (gc_r, prev_e[1])
                        else:
                            layer_outputs = decoder_layer(
                                hidden_states, attention_mask=layer_mask, position_ids=None, past_key_values=past_key_values,
                                output_attentions=out_attns, use_cache=do_cache, cache_position=cache_position,
                                position_embeddings=position_embeddings, **extra_kw,
                            )
                    finally:
                        if q_val_now is not None and do_cache and (not is_recurrent) and isinstance(past_key_values, LayeredCache):
                            past_key_values.restore_step_valid_hint(prev_hint)

                    if isinstance(layer_outputs, tuple):
                        hidden_states = layer_outputs[0]
                        if out_attns:
                            all_self_attns += (layer_outputs[1] if len(layer_outputs) > 1 else None,)
                    else:
                        hidden_states = layer_outputs
                        if out_attns:
                            all_self_attns += (None,)

                    if post_layer_hook_fn is not None:
                        hidden_states = post_layer_hook_fn(l_idx, hidden_states, _omni_req)

                    latest_llm_map = _omni_req.current_map("llm")
                    if latest_llm_map.version != cur_llm_ver:
                        new_len = int(hidden_states.shape[1])
                        position_embeddings = recompute_rope_fn(hidden_states, latest_llm_map)
                        cache_position = (
                            cache_position[:1].to(hidden_states.device)
                            + torch.arange(new_len, device=hidden_states.device, dtype=cache_position.dtype)
                            if (cache_position is not None and cache_position.numel() > 0)
                            else torch.arange(new_len, device=hidden_states.device, dtype=torch.int64)
                        )
                        cur_map = latest_llm_map
                        cur_llm_ver = latest_llm_map.version

            hidden_states = language_model.norm(hidden_states)
            if packed_1d_pad_side is not None:
                from omnispeed.backbones._packed_varlen import unpack_packed_llm_exit

                hidden_states = unpack_packed_llm_exit(
                    hidden_packed=hidden_states,
                    cur_map=_omni_req.current_map("llm"),
                    req_state=_omni_req,
                    pad_side=packed_1d_pad_side,
                )
            if out_hstates:
                all_hidden_states += (hidden_states,)
            if not ret_dict:
                return tuple(v for v in (hidden_states, past_key_values, all_hidden_states, all_self_attns) if v is not None)
            return BaseModelOutputWithPast(
                last_hidden_state=hidden_states, past_key_values=past_key_values,
                hidden_states=all_hidden_states, attentions=all_self_attns,
            )

        return _patched_tm_forward

    return PatchSpec(owner=language_model, attr="forward", make_fn=_make_tm_forward)


def _estimate_prompt_tokens(args: tuple[Any, ...], kwargs: Mapping[str, Any]) -> int:
    input_ids = kwargs.get("input_ids") if "input_ids" in kwargs else (args[0] if (args and isinstance(args[0], torch.Tensor)) else None)
    inputs_embeds = kwargs.get("inputs_embeds")
    if isinstance(inputs_embeds, torch.Tensor) and inputs_embeds.ndim >= 2:
        base = int(inputs_embeds.shape[1])
    elif isinstance(input_ids, torch.Tensor) and input_ids.ndim >= 2:
        base = int(input_ids.shape[1])
    else:
        base = 256
    # Account for dynamic 1-to-N multimodal expansion (e.g. LLaVA-OneVision `-200` `anyres` images/videos):
    if kwargs.get("images") is not None or kwargs.get("modalities") is not None:
        imgs = kwargs.get("images")
        n_media = len(imgs) if isinstance(imgs, (list, tuple)) else 1
        base += max(2048, n_media * 7500)
    return base


def make_hf_generate_patch(
    model: nn.Module,
    *,
    plan: Any,
    runtime: Any,
    on_before_generate: Callable[[Any], None] | None = None,
    extra_validator_fn: Callable[[tuple[Any, ...], dict[str, Any]], None] | None = None,
) -> PatchSpec:
    """Shared HF `GenerationMixin.generate` wrapper managing `_HFLayeredCache` & phase session."""
    from omnispeed.backbones._hf_cache import _HFLayeredCache

    def _make_generate(orig_generate: Callable[..., Any]) -> Callable[..., Any]:
        def _patched_generate(*args: Any, **kwargs: Any) -> Any:
            if runtime.is_disabled:
                return orig_generate(*args, **kwargs)
            if extra_validator_fn is not None:
                extra_validator_fn(args, kwargs)
            gen_cfg = kwargs.get("generation_config") or model.generation_config
            if kwargs.get("num_beams", getattr(gen_cfg, "num_beams", 1)) != 1 or kwargs.get(
                "num_return_sequences", getattr(gen_cfg, "num_return_sequences", 1)
            ) != 1:
                raise UnsupportedGenerationModeError("OmniSpeed v1.0 supports num_beams == 1 and num_return_sequences == 1.")
            if kwargs.get("prefill_chunk_size", getattr(gen_cfg, "prefill_chunk_size", None)) is not None:
                raise UnsupportedGenerationModeError("prefill_chunk_size is not supported with heterogeneous KV compression.")
            if not kwargs.get("use_cache", getattr(gen_cfg, "use_cache", True)):
                raise UnsupportedGenerationModeError("generate(use_cache=False) is not supported on compressed runtime.")
            if kwargs.get("cache_implementation", getattr(gen_cfg, "cache_implementation", None)) is not None:
                raise UnsupportedGenerationModeError("Use omnispeed.apply(..., cache_mode='static') instead of cache_implementation.")
            if kwargs.get("assistant_model") is not None or kwargs.get("prompt_lookup_num_tokens") is not None:
                raise UnsupportedGenerationModeError("Assisted / speculative decoding is not supported.")

            raw_len = _estimate_prompt_tokens(args, kwargs)
            pkv = kwargs.get("past_key_values")
            prior_clock = pkv.logical_clock if isinstance(pkv, _HFLayeredCache) else 0
            max_new = int(kwargs.get("max_new_tokens") or getattr(gen_cfg, "max_new_tokens", None) or 64)
            max_len_kw = int(kwargs.get("max_length") or getattr(gen_cfg, "max_length", None) or 0)
            est_cap = max(128, prior_clock + raw_len + max_new + 16, max_len_kw + 16)
            if pkv is None:
                pkv = _HFLayeredCache(
                    layer_state_types=plan.effective_layer_state_types,
                    mode=runtime.cache_mode,
                    max_cache_len=runtime.max_cache_len if runtime.max_cache_len is not None else (est_cap if runtime.cache_mode == "static" else None),
                    kv_quant_specs=plan.kv_quant_specs() if hasattr(plan, "kv_quant_specs") else None,
                )
                kwargs["past_key_values"] = pkv
            elif not isinstance(pkv, _HFLayeredCache):
                raise UnsupportedGenerationModeError(f"past_key_values must be _HFLayeredCache, got {type(pkv).__name__}.")

            if on_before_generate is not None:
                on_before_generate(pkv)
            runtime.begin_generation_session()
            try:
                return orig_generate(*args, **kwargs)
            finally:
                runtime.end_generation_session(pkv)

        return _patched_generate

    return PatchSpec(owner=model, attr="generate", make_fn=_make_generate)


__all__ = [
    "make_hf_generate_patch",
    "make_hf_text_model_forward_patch",
]
