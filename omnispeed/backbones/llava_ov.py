# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""`LLaVA-OneVision` (`LlavaQwenForCausalLM`) duck-typed backbone adapter (zero LLaVA library dependency).

Layer L2 (`omnispeed.backbones`): depends ONLY on `omnispeed.core`, `omnispeed.backbones.*`,
`torch`, and stdlib at module top-level (`transformers` imported lazily; `llava` NEVER imported here).
Supports 26-layer `grid_locked=True` `SigLip` (`Skip / Replace / Quant / ToMe(Merge -> Restore)`),
`-200` `projector` seam, expanded `llm(v0)` `logical_clock` alignment, and 128-bucket `DecodeGraphRunner`.

Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from typing import Any, Callable, Mapping

import torch
from torch import nn

from omnispeed.backbones.projection import build_decoder_fusion_groups
from omnispeed.backbones.spec import (
    ManagedProjection,
    ModelSpec,
    add_decoder_layer_specs,
    add_encoder_layer_specs,
    bind_layer_projections,
    build_readout_spec,
    locate_backbone_module,
    make_hf_text_model_forward_patch,
    mount_decoder_layers,
    parse_padded_attention_mask,
)
from omnispeed.core.layout import ModalityMap
from omnispeed.core.state import LayeredCache, RequestState
from omnispeed.core.types import (
    ComponentSpec,
    ConfigValidationError,
    PatchSpec,
    ProjectionAxisSpec,
    SiteSpec,
    TowerSpec,
    UnsupportedGenerationModeError,
)

SUPPORTED_TRANSFORMERS = ">=4.57,<4.58"


def build_spec(config: Mapping[str, Any]) -> ModelSpec:
    """Construct `LlavaQwenForCausalLM` `ModelSpec` purely from `config.json` (<1ms)."""
    model_type = str(config.get("model_type", "llava"))
    raw_archs = config.get("architectures")
    archs = tuple(str(a) for a in raw_archs if a) if isinstance(raw_archs, (list, tuple)) else ("LlavaQwenForCausalLM",)

    vis_cfg = config.get("vision_config") or {}
    raw_vis_depth = int(vis_cfg.get("num_hidden_layers", 27))
    sel_layer = int(config.get("mm_vision_select_layer", -2))
    vis_depth = (raw_vis_depth + sel_layer + 1) if sel_layer < 0 else min(raw_vis_depth, sel_layer + 1)
    vis_hidden = int(config.get("mm_hidden_size", vis_cfg.get("hidden_size", 1152)))
    vis_heads = int(vis_cfg.get("num_attention_heads", 16))
    vis_head_dim = vis_hidden // vis_heads
    vis_inter = int(vis_cfg.get("intermediate_size", 4304))

    sites: dict[str, SiteSpec] = {}
    projections: dict[str, ProjectionAxisSpec] = {}

    add_encoder_layer_specs(
        sites, projections, component="vision", depth=vis_depth, merge_unit=1,
        num_heads=vis_heads, head_dim=vis_head_dim, inter_size=vis_inter,
        qkv_names=("q_proj", "k_proj", "v_proj"), out_proj_name="out_proj", ffn_kind="mlp2",
        grid_locked=True,
    )

    llm_hidden = int(config["hidden_size"])
    sites["projector"] = SiteSpec("projector", "projector", None, "projector", "stateless", 1, ("pre", "post"))
    projections["projector.fc1"] = ProjectionAxisSpec("channel", 0, llm_hidden, 1)
    projections["projector.fc2"] = ProjectionAxisSpec("channel", 1, llm_hidden, 1)

    num_llm_layers = int(config["num_hidden_layers"])
    llm_heads = int(config["num_attention_heads"])
    llm_kv_heads = int(config.get("num_key_value_heads", llm_heads))
    llm_head_dim = int(config.get("head_dim", llm_hidden // llm_heads))
    llm_inter = int(config["intermediate_size"])
    add_decoder_layer_specs(
        sites, projections, num_layers=num_llm_layers, num_heads=llm_heads,
        num_kv_heads=llm_kv_heads, head_dim=llm_head_dim, inter_size=llm_inter,
    )
    fusion_groups = build_decoder_fusion_groups(
        num_llm_layers, layer_prefix="model.layers", num_heads=llm_heads,
        num_kv_heads=llm_kv_heads, head_dim=llm_head_dim, inter_size=llm_inter,
    )
    return ModelSpec(
        model_type=model_type,
        components={
            "vision": ComponentSpec(
                "vision", vis_depth, 0, (("grid_size", 729), ("hidden_size", vis_hidden), ("num_heads", vis_heads), ("head_dim", vis_head_dim), ("inter_size", vis_inter)),
                grid_locked=True, is_frontend=True, stream_group="vision_pipe", stream_order=0, ffn_is_gated=False,
            ),
            "projector": ComponentSpec("projector", 1, 0, (("in_dim", vis_hidden), ("out_dim", llm_hidden)), is_frontend=True, stream_group="vision_pipe", stream_order=1),
            "llm": ComponentSpec("llm", num_llm_layers, rope_seq_dim=1, metadata=(("vocab_size", int(config.get("vocab_size") or 0)),), position_id_dims=1, decoder_returns_tuple=False),
        },
        sites=sites,
        projections=projections,
        layer_state_types=("token_kv_cache",) * num_llm_layers,
        fusion_groups=fusion_groups,
        supported_transformers=SUPPORTED_TRANSFORMERS,
        architectures=archs,
        towers=(TowerSpec("vision", "vision", "projector", ("vision", "video")),),
    )


_VIS_EXTRACTORS = (("attn.q_proj", "self_attn.q_proj"), ("attn.k_proj", "self_attn.k_proj"), ("attn.v_proj", "self_attn.v_proj"), ("attn.out_proj", "self_attn.out_proj"), ("ffn.up_proj", "mlp.fc1"), ("ffn.down_proj", "mlp.fc2"))
_LLM_EXTRACTORS = (("attn.q_proj", "self_attn.q_proj"), ("attn.k_proj", "self_attn.k_proj"), ("attn.v_proj", "self_attn.v_proj"), ("attn.o_proj", "self_attn.o_proj"), ("ffn.gate_proj", "mlp.gate_proj"), ("ffn.up_proj", "mlp.up_proj"), ("ffn.down_proj", "mlp.down_proj"))


def _resolve_siglip_encoder(model: nn.Module) -> nn.Module | None:
    vt_fn = getattr(model, "get_vision_tower", None)
    vt_wrap = vt_fn() if callable(vt_fn) else getattr(getattr(model, "model", None), "vision_tower", None)
    if vt_wrap is None:
        return None
    sig_outer = getattr(vt_wrap, "vision_tower", vt_wrap)
    sig_vm = getattr(sig_outer, "vision_model", sig_outer)
    return getattr(sig_vm, "encoder", None)


def register_projections(model: nn.Module, spec: ModelSpec) -> dict[str, ManagedProjection]:
    projs: dict[str, ManagedProjection] = {}
    sig_enc = _resolve_siglip_encoder(model)
    bind_layer_projections(spec, "vision", getattr(sig_enc, "layers", None) or (), _VIS_EXTRACTORS, out=projs)
    mm_proj = getattr(getattr(model, "model", model), "mm_projector", None)
    if isinstance(mm_proj, nn.Sequential) and len(mm_proj) >= 3:
        if isinstance(mm_proj[0], nn.Linear) and "projector.fc1" in spec.projections:
            projs["projector.fc1"] = ManagedProjection("projector.fc1", mm_proj[0], {"channel": spec.projections["projector.fc1"]})
        if isinstance(mm_proj[2], nn.Linear) and "projector.fc2" in spec.projections:
            projs["projector.fc2"] = ManagedProjection("projector.fc2", mm_proj[2], {"channel": spec.projections["projector.fc2"]})
    return bind_layer_projections(spec, "llm", getattr(getattr(model, "model", model), "layers", None) or (), _LLM_EXTRACTORS, out=projs)


def locate_module(model: nn.Module, spec: ModelSpec, site: str, role: str = "site") -> nn.Module:
    sig_enc = _resolve_siglip_encoder(model)
    lm = getattr(model, "model", model)
    return locate_backbone_module(
        spec, site, role,
        layer_lists={"llm": getattr(lm, "layers", None), "vision": getattr(sig_enc, "layers", None)},
        heads={"projector": getattr(lm, "mm_projector", None)},
    )


def get_readout(model: nn.Module, spec: ModelSpec) -> Any:
    del spec
    return build_readout_spec(model.model.norm, model.lm_head, model.config.vocab_size)


def install(model: nn.Module, plan: Any, runtime: Any) -> list[PatchSpec]:
    """Mount transactional `PatchSpec` list on `LlavaQwenForCausalLM` (zero `import llava`)."""
    from transformers.modeling_outputs import CausalLMOutputWithPast
    from transformers.models.qwen2 import modeling_qwen2 as qwen2_mod

    from omnispeed.backbones._hf_decoder_mount import make_hf_keep_kv_block_runner, mount_hf_decoder_sublayers
    from omnispeed.backbones._llava_mm import (
        expand_and_register_llava_multimodal,
        mount_siglip_vision_patches,
        register_1d_text_llm_v0,
        resolve_llava_step_domain_and_labels,
    )
    from omnispeed.backbones._qwen_mm_common import finalize_qwen_causal_lm_step

    language_model = model.model
    sig_enc = _resolve_siglip_encoder(model)
    touched_vis_layers = set(plan.touched_layers("vision"))
    touched_llm_layers = set(plan.touched_layers("llm"))
    has_projector_hooks = plan.has_any_binding_at("projector")
    static_vis_skips = plan.static_whole_block_skips("vision")
    static_llm_skips = plan.static_whole_block_skips("llm")

    last_grad_sig_ctx: list[Any] = [None, 0]
    patches: list[PatchSpec] = mount_siglip_vision_patches(
        sig_enc,
        touched_vis_layers=touched_vis_layers,
        static_vis_skips=static_vis_skips,
        plan=plan,
        runtime=runtime,
        last_grad_sig_ctx=last_grad_sig_ctx,
    )

    apply_1d_rope = qwen2_mod.apply_rotary_pos_emb

    def _rotate_1d_single(a_mod: nn.Module, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        del a_mod
        return apply_1d_rope(x, x, cos, sin)[0]

    def _recompute_1d_rope(h_sub: torch.Tensor, cur_map: ModalityMap) -> tuple[torch.Tensor, torch.Tensor]:
        bsz_now = int(h_sub.shape[0])
        return language_model.rotary_emb(h_sub, cur_map.native_coords.to(h_sub.device).view(bsz_now, cur_map.num_tokens // bsz_now))

    def _norm_1d_pos(position_ids: torch.Tensor | None, cache_position: torch.Tensor, bsz: int) -> torch.Tensor:
        if position_ids is None:
            return cache_position.view(1, -1).expand(bsz, -1)
        return position_ids[0] if position_ids.ndim == 3 else position_ids

    patches.extend(mount_hf_decoder_sublayers(language_model, plan=plan, runtime=runtime, rope_seq_dim=1, rotate_single_fn=_rotate_1d_single))
    patches.extend(mount_decoder_layers(
        language_model.layers, touched_layers=touched_llm_layers, static_skips=static_llm_skips,
        plan=plan, runtime=runtime, rope_seq_dim=1, recompute_rope_fn=_recompute_1d_rope,
        attn_impl_getter=lambda: getattr(language_model.config, "_attn_implementation", "eager"),
        sliding_window_fn=lambda dec: getattr(language_model.config, "sliding_window", None) if getattr(dec, "attention_type", "full_attention") == "sliding_attention" else None,
        keep_kv_runner_fn=lambda idx, dec: make_hf_keep_kv_block_runner(
            dec, layer_idx=idx, language_model=language_model, runtime=runtime,
            rope_seq_dim=1, rotate_single_fn=_rotate_1d_single, returns_tuple=False,
        ),
        returns_tuple=False,
    ))
    patches.append(make_hf_text_model_forward_patch(
        language_model, runtime=runtime, touched_llm_layers=touched_llm_layers,
        static_llm_skips=static_llm_skips, recompute_rope_fn=_recompute_1d_rope, normalize_pos_ids_fn=_norm_1d_pos,
    ))

    b_scratch = runtime.prepared_state.backbone_scratch
    b_scratch["llava_pending_req"] = None

    def _pop_pending(embeds: torch.Tensor | None) -> RequestState | None:
        pair = b_scratch.get("llava_pending_req")
        b_scratch["llava_pending_req"] = None
        if pair is None:
            return None
        req_p, exp_shape = pair
        if embeds is not None and (int(embeds.shape[0]), int(embeds.shape[1])) != exp_shape:
            runtime.abort_forward(req_p)
            return None
        return req_p

    def _make_prep_mm(orig_prep: Callable[..., Any]) -> Callable[..., Any]:
        def _patched_prep(
            input_ids: torch.Tensor, position_ids: torch.Tensor | None, attention_mask: torch.Tensor | None,
            past_key_values: Any, labels: torch.Tensor | None, images: Any, modalities: Any = ("image",), image_sizes: Any = None,
        ) -> Any:
            if runtime.is_disabled or images is None or input_ids is None or int(input_ids.shape[1]) == 1:
                return orig_prep(input_ids, position_ids, attention_mask, past_key_values, labels, images, modalities, image_sizes)
            stale = _pop_pending(None)
            if stale is not None:
                runtime.abort_forward(stale)
            req = runtime.active_request
            opened_here = False
            if req is None:
                eos_raw = getattr(model.config, "eos_token_id", None)
                stop_ids = tuple(int(x) for x in eos_raw) if isinstance(eos_raw, (list, tuple)) else ((int(eos_raw),) if eos_raw is not None else ())
                req = runtime.enter_forward(
                    phase="train" if model.training else "prefill",
                    cache=past_key_values if isinstance(past_key_values, LayeredCache) else None,
                    raw_inputs={"input_ids": input_ids, "images": images, "stop_token_ids": stop_ids},
                    embed_tokens_fn=model.get_model().embed_tokens,
                )
                opened_here = True
            try:
                res = expand_and_register_llava_multimodal(
                    model=model, orig_prepare_fn=orig_prep, req_state=req, runtime=runtime,
                    has_projector_hooks=has_projector_hooks, input_ids=input_ids, position_ids=position_ids,
                    attention_mask=attention_mask, past_key_values=past_key_values, labels=labels,
                    images=images, modalities=modalities, image_sizes=image_sizes,
                )
                if opened_here and res[4] is not None:
                    b_scratch["llava_pending_req"] = (req, (int(res[4].shape[0]), int(res[4].shape[1])))
                elif opened_here:
                    runtime.finish_forward(req, is_grad_enabled=torch.is_grad_enabled())
                return res
            except Exception:
                if opened_here:
                    b_scratch["llava_pending_req"] = None
                    runtime.abort_forward(req)
                raise

        return _patched_prep

    def _make_llava_fwd(orig_fwd: Callable[..., Any]) -> Callable[..., Any]:
        def _patched_llava_fwd(
            input_ids: torch.Tensor | None = None, attention_mask: torch.Tensor | None = None,
            position_ids: torch.Tensor | None = None, past_key_values: Any = None,
            inputs_embeds: torch.Tensor | None = None, labels: torch.Tensor | None = None,
            use_cache: bool | None = None, output_attentions: bool | None = None,
            output_hidden_states: bool | None = None, images: Any = None, image_sizes: Any = None,
            return_dict: bool | None = None, modalities: Any = ("image",), dpo_forward: bool | None = False,
            cache_position: torch.Tensor | None = None, logits_to_keep: int | torch.Tensor = 0, **kwargs: Any,
        ) -> Any:
            if runtime.is_disabled:
                return orig_fwd(
                    input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                    past_key_values=past_key_values, inputs_embeds=inputs_embeds, labels=labels,
                    use_cache=use_cache, output_attentions=output_attentions, output_hidden_states=output_hidden_states,
                    images=images, image_sizes=image_sizes, return_dict=return_dict, modalities=modalities,
                    dpo_forward=dpo_forward, cache_position=cache_position, **kwargs,
                )

            req_state = _pop_pending(inputs_embeds)
            had_preexpanded_mm = req_state is not None
            try:
                if inputs_embeds is None and images is not None and input_ids is not None and int(input_ids.shape[1]) > 1:
                    b_scratch["llava_fwd_lk"] = logits_to_keep
                    try:
                        input_ids, position_ids, attention_mask, past_key_values, inputs_embeds, labels = model.prepare_inputs_labels_for_multimodal(
                            input_ids, position_ids, attention_mask, past_key_values, labels, images, modalities, image_sizes
                        )
                    finally:
                        b_scratch.pop("llava_fwd_lk", None)
                    req_state = _pop_pending(inputs_embeds)
                    had_preexpanded_mm = req_state is not None

                step_tensor = inputs_embeds if inputs_embeds is not None else input_ids
                if step_tensor is None:
                    raise ConfigValidationError("LlavaQwenForCausalLM.forward requires `input_ids` or `inputs_embeds`.")
                bsz, step_q_len = int(step_tensor.shape[0]), int(step_tensor.shape[1])
                dev = step_tensor.device

                do_cache = False if (getattr(language_model, "gradient_checkpointing", False) and model.training) else (
                    model.config.use_cache if use_cache is None else use_cache
                )
                if do_cache:
                    if past_key_values is None:
                        past_key_values = runtime.create_cache(raw_q_len=step_q_len, hf_compatible=True)
                    elif not isinstance(past_key_values, LayeredCache):
                        raise UnsupportedGenerationModeError(f"Expected LayeredCache, got {type(past_key_values).__name__}.")

                lc_ref = past_key_values if isinstance(past_key_values, LayeredCache) else None
                if req_state is None:
                    phase = runtime.resolve_forward_phase(training=model.training, cache=lc_ref)
                    eos_raw = getattr(model.config, "eos_token_id", None)
                    stop_ids = tuple(int(x) for x in eos_raw) if isinstance(eos_raw, (list, tuple)) else ((int(eos_raw),) if eos_raw is not None else ())
                    req_state = runtime.enter_forward(
                        phase=phase, cache=lc_ref,
                        raw_inputs={"input_ids": input_ids, "attention_mask": attention_mask, "stop_token_ids": stop_ids},
                        embed_tokens_fn=model.get_model().embed_tokens,
                    )
                else:
                    phase = req_state.phase
                    req_state.cache = lc_ref
                    if lc_ref is not None:
                        lc_ref.request_state = req_state
                    if runtime.in_generation and phase == "prefill":
                        runtime.mark_prefill_step_done()

                past_seen = past_key_values.get_seq_length() if isinstance(past_key_values, LayeredCache) else 0
                if cache_position is None:
                    if isinstance(past_key_values, LayeredCache) and past_key_values.mode == "static" and phase == "decode":
                        cache_position = past_key_values.get_logical_clock_tensor(dev) + torch.arange(step_q_len, device=dev, dtype=torch.int64)
                    else:
                        cache_position = torch.arange(past_seen, past_seen + step_q_len, device=dev, dtype=torch.int64)

                parsed_pad = parse_padded_attention_mask(attention_mask, batch_size=bsz, raw_q_len=step_q_len, device=dev, phase=phase)
                q_valid_2d, pad_side, sample_valid_cnts, _ = parsed_pad
                eff_src_dom, orig_shift_labels, sup_pred_mask = resolve_llava_step_domain_and_labels(
                    req_state, had_preexpanded_mm=had_preexpanded_mm, labels=labels, logits_to_keep=logits_to_keep,
                    q_valid_2d=q_valid_2d, bsz=bsz, step_q_len=step_q_len, dev=dev,
                )

                if inputs_embeds is None:
                    inputs_embeds = model.get_model().embed_tokens(input_ids)

                if position_ids is None:
                    if q_valid_2d is not None and phase != "decode":
                        eff_pos_2d = (q_valid_2d.to(torch.int64).cumsum(dim=-1) - 1).clamp(min=0) + past_seen
                        if past_seen == 0 and lc_ref is not None and lc_ref.rope_deltas is None:
                            lc_ref.rope_deltas = (eff_pos_2d.amax(dim=-1, keepdim=True) + 1) - step_q_len
                    elif phase == "decode" and lc_ref is not None and lc_ref.rope_deltas is not None:
                        eff_pos_2d = (cache_position.view(1, -1).expand(bsz, -1) + lc_ref.rope_deltas.to(dev)).clamp(min=0)
                    elif q_valid_2d is not None and phase == "decode" and attention_mask is not None and int(attention_mask.shape[1]) > step_q_len:
                        pad_off = (int(attention_mask.shape[1]) - attention_mask.to(torch.int64).sum(dim=-1)).unsqueeze(1)
                        eff_pos_2d = (cache_position.view(1, -1).expand(bsz, -1) - pad_off).clamp(min=0)
                    else:
                        eff_pos_2d = cache_position.view(1, -1).expand(bsz, -1)
                        if past_seen == 0 and lc_ref is not None and lc_ref.rope_deltas is None:
                            lc_ref.rope_deltas = torch.zeros((bsz, 1), dtype=torch.int64, device=dev)
                else:
                    eff_pos_2d = position_ids[0] if position_ids.ndim == 3 else position_ids
                    if past_seen == 0 and lc_ref is not None and lc_ref.rope_deltas is None and eff_pos_2d.numel() > 0:
                        lc_ref.rope_deltas = (eff_pos_2d.amax(dim=-1, keepdim=True) + 1) - step_q_len

                if not had_preexpanded_mm:
                    register_1d_text_llm_v0(
                        req_state, bsz=bsz, l0=step_q_len, dev=dev, q_valid_2d=q_valid_2d,
                        pad_side=pad_side, sample_valid_cnts=sample_valid_cnts, pos_2d=eff_pos_2d, sup_pred_mask=sup_pred_mask,
                    )

                runtime.notify_hot_path_enter()

                tm_outputs = language_model(
                    input_ids=None, position_ids=eff_pos_2d, attention_mask=None, past_key_values=past_key_values,
                    inputs_embeds=inputs_embeds, use_cache=do_cache, output_attentions=output_attentions,
                    output_hidden_states=output_hidden_states, return_dict=True, cache_position=cache_position, _omni_req=req_state,
                )
                if dpo_forward:
                    from omnispeed.backbones.spec import slice_hidden_for_logits

                    dpo_logits = model.lm_head(slice_hidden_for_logits(tm_outputs.last_hidden_state, logits_to_keep, req_state, eff_src_dom))
                    if not torch.is_grad_enabled():
                        last_grad_sig_ctx[0] = None
                    runtime.finish_forward(req_state, is_grad_enabled=torch.is_grad_enabled())
                    return dpo_logits, labels

                # `raw_q_len=step_q_len` advances `logical_clock` by EXPANDED `llm(v0)` length (never raw `-200` `input_ids` length!):
                logits, loss = finalize_qwen_causal_lm_step(
                    hidden_states=tm_outputs.last_hidden_state, lm_head=model.lm_head, loss_fn=model.loss_function,
                    vocab_size=model.config.vocab_size, logits_to_keep=logits_to_keep, req_state=req_state, runtime=runtime,
                    src_domain=eff_src_dom, phase=phase, bsz=bsz, raw_q_len=step_q_len, labels=labels,
                    orig_shift_labels=orig_shift_labels, do_cache=do_cache, past_key_values=past_key_values,
                )
                if not torch.is_grad_enabled():
                    last_grad_sig_ctx[0] = None
                runtime.finish_forward(req_state, is_grad_enabled=torch.is_grad_enabled())
                if not (model.config.use_return_dict if return_dict is None else return_dict):
                    raw_tuple = tuple(v for v in (logits, tm_outputs.past_key_values, tm_outputs.hidden_states, tm_outputs.attentions) if v is not None)
                    return ((loss,) + raw_tuple) if loss is not None else raw_tuple
                return CausalLMOutputWithPast(
                    loss=loss, logits=logits, past_key_values=tm_outputs.past_key_values,
                    hidden_states=tm_outputs.hidden_states, attentions=tm_outputs.attentions,
                )
            except Exception:
                last_grad_sig_ctx[0] = None
                if isinstance(past_key_values, LayeredCache):
                    past_key_values.corrupted = True
                if req_state is not None:
                    runtime.abort_forward(req_state)
                raise

        return _patched_llava_fwd

    def _make_llava_gen(orig_gen: Callable[..., Any]) -> Callable[..., Any]:
        from transformers.generation import GenerationMixin

        def _patched_llava_gen(
            inputs: torch.Tensor | None = None, images: Any = None, image_sizes: Any = None,
            modalities: Any = ("image",), **kwargs: Any,
        ) -> Any:
            if runtime.is_disabled:
                return orig_gen(inputs=inputs, images=images, image_sizes=image_sizes, modalities=modalities, **kwargs)
            if inputs is None:
                inputs = kwargs.pop("input_ids", None)
            if "inputs_embeds" in kwargs:
                raise UnsupportedGenerationModeError("LlavaQwenForCausalLM.generate does not accept `inputs_embeds` directly.")
            if int(kwargs.get("num_beams", getattr(model.generation_config, "num_beams", 1)) or 1) > 1:
                raise UnsupportedGenerationModeError("Beam search (num_beams > 1) is unsupported in OmniSpeed v1.0.")

            position_ids = kwargs.pop("position_ids", None)
            attention_mask = kwargs.pop("attention_mask", None)
            pkv: LayeredCache | None = kwargs.get("past_key_values")
            runtime.begin_generation_session()
            try:
                if images is not None:
                    _, position_ids, attention_mask, _, inputs_embeds, _ = model.prepare_inputs_labels_for_multimodal(
                        inputs, position_ids, attention_mask, None, None, images, modalities, image_sizes=image_sizes
                    )
                else:
                    if inputs is None:
                        raise ConfigValidationError("LlavaQwenForCausalLM.generate requires `inputs` (`input_ids`).")
                    inputs_embeds = model.get_model().embed_tokens(inputs)

                exp_len = int(inputs_embeds.shape[1])
                max_new = kwargs.get("max_new_tokens")
                est_new = int(max_new) if isinstance(max_new, int) and max_new > 0 else 128
                if pkv is None and kwargs.get("use_cache", True) is not False:
                    pkv = runtime.create_cache(raw_q_len=exp_len, max_new_tokens=est_new, hf_compatible=True)
                    kwargs["past_key_values"] = pkv
                return GenerationMixin.generate(
                    model, position_ids=position_ids, attention_mask=attention_mask, inputs_embeds=inputs_embeds, **kwargs
                )
            finally:
                stale_req = _pop_pending(None)
                if stale_req is not None:
                    runtime.abort_forward(stale_req)
                runtime.end_generation_session(pkv)

        return _patched_llava_gen

    patches.append(PatchSpec(owner=model, attr="prepare_inputs_labels_for_multimodal", make_fn=_make_prep_mm))
    patches.append(PatchSpec(owner=model, attr="forward", make_fn=_make_llava_fwd))
    patches.append(PatchSpec(owner=model, attr="generate", make_fn=_make_llava_gen))
    return patches


def install_decode_graph(model: nn.Module, plan: Any, runtime: Any) -> list[PatchSpec]:
    """Stage-60 hook mounting persistent 128-token bucketed `DecodeGraphRunner` onto `runtime`."""
    from transformers.models.qwen2 import modeling_qwen2 as qwen2_mod
    from omnispeed.backbones._decode_graph import DecodeGraphRunner

    apply_1d_rope = qwen2_mod.apply_rotary_pos_emb

    def _rotate_1d_single(a_mod: nn.Module, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        del a_mod
        return apply_1d_rope(x, x, cos, sin)[0]

    cand = DecodeGraphRunner(language_model=model.model, plan=plan, runtime=runtime, rotate_single_fn=_rotate_1d_single)
    if cand.enabled:
        runtime.register_decode_graph_runner(cand, "llm")
    return []


__all__ = ["SUPPORTED_TRANSFORMERS", "build_spec", "get_readout", "install", "install_decode_graph", "locate_module", "register_projections"]
