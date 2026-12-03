# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""`Qwen3-VL` backbone specification and instance-local runtime mounting (`DeepStack` `co_indexed_linear`).

Layer L2 (`omnispeed.backbones`): depends ONLY on `omnispeed.core`, `omnispeed.backbones.*`,
`torch`, and stdlib at module top-level (`transformers` imported lazily inside `install()`).
Supports four-position `DeepStack` (`deepstack_visual_indexes`) `co_indexed_linear` synchronization,
out-of-place zero-sync integer-slot `index_add` across `Padded 3D` & `Packed 1D`, `q_norm / k_norm`,
interleaved 3D `M-RoPE` (`rope_seq_dim=1`), and 128-bucket `DecodeGraphRunner`.

Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from typing import Any, Callable, Mapping

import torch
from torch import nn

from omnispeed.backbones.projection import add_2layer_mlp_specs, bind_projector_mlp, build_decoder_fusion_groups
from omnispeed.backbones.spec import (
    ManagedProjection,
    ModelSpec,
    add_decoder_layer_specs,
    add_encoder_layer_specs,
    bind_layer_projections,
    build_readout_spec,
    locate_backbone_module,
    make_hf_generate_patch,
    make_hf_text_model_forward_patch,
    mount_decoder_layers,
    parse_padded_attention_mask,
)
from omnispeed.core.layout import Modality, ModalityMap
from omnispeed.core.state import LayeredCache, RequestState
from omnispeed.core.types import (
    ComponentSpec,
    ConfigValidationError,
    LayerAttnSchema,
    PatchSpec,
    ProjectionAxisSpec,
    SidePathSpec,
    SiteSpec,
    TowerSpec,
    UnsupportedGenerationModeError,
)

SUPPORTED_TRANSFORMERS = ">=4.57,<4.58"


def build_spec(config: Mapping[str, Any]) -> ModelSpec:
    """Construct `Qwen3-VL` `ModelSpec` purely from `config.json` dictionary (<1ms)."""
    model_type = str(config.get("model_type", "qwen3_vl"))
    has_vision = "vision_config" in config and config["vision_config"] is not None
    text_cfg = config.get("text_config") or config
    vis_cfg = config.get("vision_config") or {}
    raw_archs = config.get("architectures")
    archs = tuple(str(a) for a in raw_archs if a) if isinstance(raw_archs, (list, tuple)) else ()

    sites: dict[str, SiteSpec] = {}
    projections: dict[str, ProjectionAxisSpec] = {}
    components: dict[str, ComponentSpec] = {}
    ds_indexes: tuple[int, ...] = ()
    vis_depth = 0

    if has_vision:
        vis_depth = int(vis_cfg.get("depth", 24))
        vis_hidden = int(vis_cfg.get("hidden_size", 1024))
        vis_inter = int(vis_cfg.get("intermediate_size", 4096))
        vis_heads = int(vis_cfg.get("num_heads", 16))
        vis_head_dim = vis_hidden // vis_heads
        merge_unit = int(vis_cfg.get("spatial_merge_size", 2)) ** 2
        ds_indexes = tuple(int(x) for x in vis_cfg.get("deepstack_visual_indexes", (5, 11, 17)))
        add_encoder_layer_specs(
            sites, projections, component="vision", depth=vis_depth, merge_unit=merge_unit,
            num_heads=vis_heads, head_dim=vis_head_dim, inter_size=vis_inter,
            qkv_fused_name="qkv", out_proj_name="proj", ffn_kind="mlp2",
        )
        sites["projector"] = SiteSpec("projector", "projector", None, "projector", "stateless", 1, ("pre", "post"))
        add_2layer_mlp_specs(projections, "projector", vis_hidden * merge_unit, up_name="fc1", down_name="fc2")
        for ds_k in range(len(ds_indexes)):
            add_2layer_mlp_specs(projections, f"projector.deepstack.{ds_k}", vis_hidden * merge_unit, up_name="fc1", down_name="fc2")
        components["vision"] = ComponentSpec(
            "vision", vis_depth, 0,
            (("merge_unit", merge_unit), ("deepstack_visual_indexes", ds_indexes), ("hidden_size", vis_hidden), ("num_heads", vis_heads), ("head_dim", vis_head_dim), ("inter_size", vis_inter)),
            is_frontend=True, stream_group="vision_pipe", stream_order=0, ffn_is_gated=False,
        )
        components["projector"] = ComponentSpec("projector", 1, 0, (("in_dim", vis_hidden * merge_unit), ("out_dim", int(text_cfg["hidden_size"]))), is_frontend=True, stream_group="vision_pipe", stream_order=1)

    num_llm_layers = int(text_cfg["num_hidden_layers"])
    llm_heads = int(text_cfg["num_attention_heads"])
    llm_kv_heads = int(text_cfg.get("num_key_value_heads", llm_heads))
    llm_head_dim = int(text_cfg.get("head_dim", int(text_cfg["hidden_size"]) // llm_heads))
    llm_inter = int(text_cfg["intermediate_size"])
    add_decoder_layer_specs(
        sites, projections, num_layers=num_llm_layers, num_heads=llm_heads,
        num_kv_heads=llm_kv_heads, head_dim=llm_head_dim, inter_size=llm_inter,
    )
    layer_schemas = tuple(
        LayerAttnSchema(
            layer_idx=i, state_kind="token_kv_cache", head_dim=llm_head_dim, num_heads=llm_heads,
            num_kv_heads=llm_kv_heads, head_v_dim=llm_head_dim, rotary_dim=llm_head_dim,
            has_qk_norm=True, rms_norm_zero_centered=False,
        )
        for i in range(num_llm_layers)
    )
    components["llm"] = ComponentSpec(
        "llm", num_llm_layers, rope_seq_dim=1, metadata=(("vocab_size", int(text_cfg.get("vocab_size") or config.get("vocab_size") or 0)),), position_id_dims=(3 if has_vision else 1), decoder_returns_tuple=False
    )
    fusion_groups = build_decoder_fusion_groups(
        num_llm_layers, layer_prefix="model.language_model.layers" if has_vision else "model.layers",
        num_heads=llm_heads, num_kv_heads=llm_kv_heads, head_dim=llm_head_dim, inter_size=llm_inter,
    )
    side_paths = (
        (
            SidePathSpec(
                name="deepstack", kind="co_indexed_linear", source_domain="vision",
                export_sites=tuple(f"vision.layer.{idx}.block" for idx in ds_indexes if 0 <= idx < vis_depth),
                inject_sites=tuple(f"llm.layer.{k}.block" for k in range(min(len(ds_indexes), num_llm_layers))),
                active_by_default=True, allow_linear_merge=True, allow_custom_transform=False,
            ),
        )
        if (has_vision and len(ds_indexes) > 0) else ()
    )
    return ModelSpec(
        model_type=model_type, components=components, sites=sites, projections=projections,
        layer_state_types=("token_kv_cache",) * num_llm_layers, fusion_groups=fusion_groups,
        supported_transformers=SUPPORTED_TRANSFORMERS, layer_schemas=layer_schemas,
        side_paths=side_paths, architectures=archs,
        towers=((TowerSpec("vision", "vision", "projector", ("vision", "video")),) if has_vision else ()),
    )


_VIS_EXTRACTORS = (("attn.qkv", "attn.qkv"), ("attn.proj", "attn.proj"), ("ffn.up_proj", "mlp.linear_fc1"), ("ffn.down_proj", "mlp.linear_fc2"))
_LLM_EXTRACTORS = (("attn.q_proj", "self_attn.q_proj"), ("attn.k_proj", "self_attn.k_proj"), ("attn.v_proj", "self_attn.v_proj"), ("attn.o_proj", "self_attn.o_proj"), ("ffn.gate_proj", "mlp.gate_proj"), ("ffn.up_proj", "mlp.up_proj"), ("ffn.down_proj", "mlp.down_proj"))


def register_projections(model: nn.Module, spec: ModelSpec) -> dict[str, ManagedProjection]:
    projs: dict[str, ManagedProjection] = {}
    inner = getattr(model, "model", model)
    if "vision" in spec.components:
        vis = getattr(inner, "visual", None)
        bind_layer_projections(spec, "vision", getattr(vis, "blocks", None) or (), _VIS_EXTRACTORS, out=projs)
        bind_projector_mlp(spec, projs, "projector", getattr(vis, "merger", None))
        for ds_k, dsm in enumerate(getattr(vis, "deepstack_merger_list", None) or ()):
            bind_projector_mlp(spec, projs, f"projector.deepstack.{ds_k}", dsm)
    lm = getattr(inner, "language_model", inner)
    return bind_layer_projections(spec, "llm", getattr(lm, "layers", None) or (), _LLM_EXTRACTORS, out=projs)


def locate_module(model: nn.Module, spec: ModelSpec, site: str, role: str = "site") -> nn.Module:
    inner = getattr(model, "model", model)
    vis = getattr(inner, "visual", None)
    lm = getattr(inner, "language_model", inner)
    return locate_backbone_module(
        spec, site, role,
        layer_lists={"llm": getattr(lm, "layers", None), "vision": getattr(vis, "blocks", None)},
        heads={"projector": getattr(vis, "merger", None)},
    )


def get_readout(model: nn.Module, spec: ModelSpec) -> Any:
    del spec
    inner = getattr(model, "model", model)
    lm = getattr(inner, "language_model", inner)
    t_cfg = getattr(model.config, "text_config", model.config)
    return build_readout_spec(lm.norm, model.lm_head, t_cfg.vocab_size)


def prepare_lm_inputs(**kwargs: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from omnispeed.backbones._qwen_mm_common import prepare_qwen3_vl_family_lm_inputs

    kwargs.pop("attention_mask", None)
    return prepare_qwen3_vl_family_lm_inputs(enable_deepstack=True, **kwargs)


def install(model: nn.Module, plan: Any, runtime: Any) -> list[PatchSpec]:
    """Build transactional instance-level `PatchSpec` list for `Qwen3VLForConditionalGeneration`."""
    import transformers
    from transformers.models.qwen3_vl import modeling_qwen3_vl as q3vl_mod

    from omnispeed.backbones._hf_decoder_mount import make_hf_keep_kv_block_runner, mount_hf_decoder_sublayers
    from omnispeed.backbones._hf_sublayers import mount_packed_vis_blocks
    from omnispeed.backbones._qwen_mm_common import (
        finalize_qwen_causal_lm_step,
        inject_coindexed_slots,
        prepare_qwen3_vl_family_lm_inputs,
        prepare_qwen_shift_labels,
    )
    from omnispeed.backbones._qwen_vision import (
        encode_qwen3_vision_tower,
        make_qwen3_vis_attn_patches,
        prepare_qwen3_vision_meta,
        sync_qwen3_vis_block,
    )

    ver_parts = tuple(int(p) for p in transformers.__version__.split(".")[:2] if p.isdigit())
    if ver_parts < (4, 57) or ver_parts >= (4, 58):
        raise ConfigValidationError(f"Qwen3-VL adapter requires transformers {SUPPORTED_TRANSFORMERS}, got {transformers.__version__}.")

    inner = getattr(model, "model", model)
    has_vision = "vision" in plan.spec.components and hasattr(inner, "visual")
    visual = inner.visual if has_vision else None
    language_model = inner.language_model if hasattr(inner, "language_model") else inner

    patches: list[PatchSpec] = []
    if hasattr(inner, "rope_deltas"):
        patches.append(PatchSpec(owner=inner, attr="rope_deltas", attr_value=getattr(inner, "rope_deltas", None), kind="attr"))

    touched_vis_layers = set(plan.touched_layers("vision")) if has_vision else set()
    touched_llm_layers = set(plan.touched_layers("llm"))
    has_projector_hooks = plan.has_any_binding_at("projector") if has_vision else False
    static_vis_skips = plan.static_whole_block_skips("vision") if has_vision else {}
    static_llm_skips = plan.static_whole_block_skips("llm")

    if visual is not None:
        apply_vis_rope = q3vl_mod.apply_rotary_pos_emb_vision
        patches.extend(make_qwen3_vis_attn_patches(
            visual, runtime=runtime, apply_vis_rope=apply_vis_rope,
            fa2_vis_fn=q3vl_mod.ALL_ATTENTION_FUNCTIONS.get("flash_attention_2"), eager_vis_fn=q3vl_mod.eager_attention_forward,
        ))
        patches.extend(mount_packed_vis_blocks(
            visual, touched_vis_layers=touched_vis_layers, static_vis_skips=static_vis_skips,
            vis_fullatt_set=set(range(len(visual.blocks))), plan=plan, runtime=runtime,
            apply_vis_rope=apply_vis_rope, sync_vis_state_fn=sync_qwen3_vis_block,
        ))

    apply_text_rope = q3vl_mod.apply_rotary_pos_emb

    def _rotate_interleaved_single(a_mod: nn.Module, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        del a_mod
        return apply_text_rope(x, x, cos, sin)[0]

    def _recompute_3d_mrope(h_sub: torch.Tensor, cur_map: ModalityMap) -> tuple[torch.Tensor, torch.Tensor]:
        bsz_now = int(h_sub.shape[0])
        return language_model.rotary_emb(h_sub, cur_map.native_coords.to(h_sub.device).view(3, bsz_now, cur_map.num_tokens // bsz_now))

    def _norm_mrope_pos(position_ids: torch.Tensor | None, cache_position: torch.Tensor, bsz: int) -> torch.Tensor:
        if position_ids is None:
            return cache_position.view(1, 1, -1).expand(3, bsz, -1)
        if position_ids.ndim == 2:
            return position_ids[None, ...].expand(3, bsz, -1)
        return position_ids[1:] if (position_ids.ndim == 3 and position_ids.shape[0] == 4) else position_ids

    ds_layer_limit = len(getattr(visual, "deepstack_visual_indexes", ())) if visual is not None else 0
    patched_ds_layers = touched_llm_layers - set(static_llm_skips.keys())

    def _inject_deepstack_after_layer(l_idx: int, hidden_states: torch.Tensor, req: RequestState) -> torch.Tensor:
        if l_idx >= ds_layer_limit:
            return hidden_states
        for pfx in ("deepstack_img", "deepstack_vid"):
            st = req.consume_coindexed("llm", f"{pfx}_{l_idx}")
            if st is not None and st.slot_positions is not None:
                hidden_states = inject_coindexed_slots(hidden_states, st.slot_positions, st.tensor)
        return hidden_states

    patches.extend(mount_hf_decoder_sublayers(language_model, plan=plan, runtime=runtime, rope_seq_dim=1, rotate_single_fn=_rotate_interleaved_single))
    patches.extend(mount_decoder_layers(
        language_model.layers, touched_layers=touched_llm_layers, static_skips=static_llm_skips,
        plan=plan, runtime=runtime, rope_seq_dim=1, recompute_rope_fn=_recompute_3d_mrope,
        attn_impl_getter=lambda: getattr(language_model.config, "_attn_implementation", "eager"),
        keep_kv_runner_fn=lambda idx, dec: make_hf_keep_kv_block_runner(
            dec, layer_idx=idx, language_model=language_model, runtime=runtime,
            rope_seq_dim=1, rotate_single_fn=_rotate_interleaved_single, returns_tuple=False,
        ),
        returns_tuple=False,
        pre_post_hook_fn=_inject_deepstack_after_layer if ds_layer_limit > 0 else None,
    ))
    patches.append(make_hf_text_model_forward_patch(
        language_model, runtime=runtime, touched_llm_layers=touched_llm_layers,
        static_llm_skips=static_llm_skips, recompute_rope_fn=_recompute_3d_mrope,
        normalize_pos_ids_fn=_norm_mrope_pos,
        post_layer_hook_fn=(
            (lambda idx, h, req: _inject_deepstack_after_layer(idx, h, req) if idx not in patched_ds_layers else h)
            if ds_layer_limit > 0 else None
        ),
    ))

    def _make_cg_forward(orig_cg_forward: Callable[..., Any]) -> Callable[..., Any]:
        def _patched_cg_forward(
            input_ids: torch.Tensor | None = None, attention_mask: torch.Tensor | None = None,
            position_ids: torch.Tensor | None = None, past_key_values: Any = None,
            inputs_embeds: torch.Tensor | None = None, labels: torch.Tensor | None = None,
            use_cache: bool | None = None, output_attentions: bool | None = None,
            output_hidden_states: bool | None = None, return_dict: bool | None = None,
            pixel_values: torch.Tensor | None = None, pixel_values_videos: torch.Tensor | None = None,
            image_grid_thw: torch.Tensor | None = None, video_grid_thw: torch.Tensor | None = None,
            rope_deltas: torch.Tensor | None = None, cache_position: torch.Tensor | None = None,
            logits_to_keep: int | torch.Tensor = 0, **kwargs: Any,
        ) -> Any:
            if runtime.is_disabled:
                return orig_cg_forward(
                    input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                    past_key_values=past_key_values, inputs_embeds=inputs_embeds, labels=labels, use_cache=use_cache,
                    output_attentions=output_attentions, output_hidden_states=output_hidden_states, return_dict=return_dict,
                    pixel_values=pixel_values, pixel_values_videos=pixel_values_videos, image_grid_thw=image_grid_thw,
                    video_grid_thw=video_grid_thw, rope_deltas=rope_deltas, cache_position=cache_position,
                    logits_to_keep=logits_to_keep, **kwargs,
                )
            cu_q_kw = kwargs.get("cu_seq_lens_q")
            if isinstance(cu_q_kw, torch.Tensor) and int(cu_q_kw.numel()) > 2:
                raise UnsupportedGenerationModeError("External padding-free cu_seq_lens_q (numel > 2) is unsupported; use llm_layout='packed_1d'.")
            for stale_k in ("cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k", "text_position_ids", "mm_token_type_ids"):
                kwargs.pop(stale_k, None)

            if input_ids is None:
                raise ConfigValidationError("Mounted Qwen3-VL requires `input_ids` (disable template pre-encoding).")
            bsz, raw_q_len = input_ids.shape
            dev = input_ids.device

            do_cache = False if (getattr(language_model, "gradient_checkpointing", False) and model.training) else (
                language_model.config.use_cache if use_cache is None else use_cache
            )
            if do_cache:
                if past_key_values is None:
                    past_key_values = runtime.create_cache(raw_q_len=raw_q_len, hf_compatible=True)
                elif not isinstance(past_key_values, LayeredCache):
                    raise UnsupportedGenerationModeError(f"Expected LayeredCache, got {type(past_key_values).__name__}.")

            lc_ref = past_key_values if isinstance(past_key_values, LayeredCache) else None
            phase = runtime.resolve_forward_phase(training=model.training, cache=lc_ref)
            parsed_pad = parse_padded_attention_mask(attention_mask, batch_size=bsz, raw_q_len=raw_q_len, device=dev, phase=phase)
            q_valid_2d, _, _, has_pad = parsed_pad

            text_cfg_obj = getattr(model.config, "text_config", model.config)
            eos_raw = getattr(text_cfg_obj, "eos_token_id", None)
            stop_ids = tuple(int(x) for x in eos_raw) if isinstance(eos_raw, (list, tuple)) else ((int(eos_raw),) if eos_raw is not None else ())
            req_state = runtime.enter_forward(
                phase=phase, cache=lc_ref,
                raw_inputs={
                    "input_ids": input_ids, "attention_mask": attention_mask, "pixel_values": pixel_values,
                    "pixel_values_videos": pixel_values_videos, "image_grid_thw": image_grid_thw,
                    "video_grid_thw": video_grid_thw,
                    "image_token_id": getattr(model.config, "image_token_id", None),
                    "video_token_id": getattr(model.config, "video_token_id", None),
                    "merge_unit": (int(getattr(visual, "spatial_merge_unit", 4)) if visual is not None else 1),
                    "stop_token_ids": stop_ids,
                },
                embed_tokens_fn=inner.get_input_embeddings(),
            )
            try:
                past_seen = past_key_values.get_seq_length() if isinstance(past_key_values, LayeredCache) else 0
                if cache_position is None:
                    if isinstance(past_key_values, LayeredCache) and past_key_values.mode == "static" and phase == "decode":
                        cache_position = past_key_values.get_logical_clock_tensor(dev) + torch.arange(raw_q_len, device=dev, dtype=torch.int64)
                    else:
                        cache_position = torch.arange(past_seen, past_seen + raw_q_len, device=dev, dtype=torch.int64)

                has_any_media = has_vision and ((pixel_values is not None and image_grid_thw is not None) or (pixel_values_videos is not None and video_grid_thw is not None))
                eff_pos_ids = position_ids
                if phase == "prefill" and past_seen > 0 and (has_any_media or has_pad):
                    eff_pos_ids = None
                elif eff_pos_ids is None and phase == "decode" and not has_any_media and isinstance(past_key_values, LayeredCache) and past_key_values.logical_clock > 0:
                    r_deltas = past_key_values.rope_deltas if past_key_values.rope_deltas is not None else getattr(inner, "rope_deltas", None)
                    if r_deltas is None:
                        raise ConfigValidationError("Missing rope_deltas on Decode step.")
                    base_pos = torch.arange(raw_q_len, device=dev, dtype=torch.int64).view(1, 1, -1).expand(3, bsz, -1)
                    eff_pos_ids = base_pos + (cache_position[0] + r_deltas.to(dev)).to(dev).view(1, bsz, 1)

                orig_shift_labels, sup_pred_mask = prepare_qwen_shift_labels(
                    labels, q_valid_2d, req_state=req_state, logits_to_keep=logits_to_keep, bsz=bsz, raw_q_len=raw_q_len, dev=dev
                )
                if inputs_embeds is None:
                    inputs_embeds = inner.get_input_embeddings()(input_ids)

                lm_embeds, lm_mrope, lm_cpos = prepare_qwen3_vl_family_lm_inputs(
                    model=model, input_ids=input_ids, inputs_embeds=inputs_embeds, position_ids=eff_pos_ids,
                    cache_position=cache_position, pixel_values=pixel_values, image_grid_thw=image_grid_thw,
                    pixel_values_videos=pixel_values_videos, video_grid_thw=video_grid_thw,
                    req_state=req_state, runtime=runtime, touched_vis_layers=touched_vis_layers,
                    has_projector_hooks=has_projector_hooks, supervised_pred_mask=sup_pred_mask,
                    parsed_pad=parsed_pad, rope_deltas_override=rope_deltas, enable_deepstack=True,
                )
                tm_outputs = language_model(
                    input_ids=None, position_ids=lm_mrope, attention_mask=None, past_key_values=past_key_values,
                    inputs_embeds=lm_embeds, use_cache=do_cache, output_attentions=output_attentions,
                    output_hidden_states=output_hidden_states, return_dict=True, cache_position=lm_cpos,
                    _omni_req=req_state, **kwargs,
                )
                logits, loss = finalize_qwen_causal_lm_step(
                    hidden_states=tm_outputs.last_hidden_state, lm_head=model.lm_head, loss_fn=model.loss_function,
                    vocab_size=text_cfg_obj.vocab_size, logits_to_keep=logits_to_keep, req_state=req_state, runtime=runtime,
                    src_domain="input_ids" if has_any_media else "llm", phase=phase, bsz=bsz, raw_q_len=raw_q_len,
                    labels=labels, orig_shift_labels=orig_shift_labels, do_cache=do_cache,
                    past_key_values=past_key_values, rope_deltas_owner=inner, loss_kwargs=kwargs,
                )
                runtime.finish_forward(req_state, is_grad_enabled=torch.is_grad_enabled())
                r_out = getattr(inner, "rope_deltas", None)
                if not (language_model.config.use_return_dict if return_dict is None else return_dict):
                    raw_tuple = tuple(v for v in (logits, tm_outputs.past_key_values, tm_outputs.hidden_states, tm_outputs.attentions, r_out) if v is not None)
                    return ((loss,) + raw_tuple) if loss is not None else raw_tuple
                return q3vl_mod.Qwen3VLCausalLMOutputWithPast(
                    loss=loss, logits=logits, past_key_values=tm_outputs.past_key_values,
                    hidden_states=tm_outputs.hidden_states, attentions=tm_outputs.attentions, rope_deltas=r_out,
                )
            except Exception:
                if isinstance(past_key_values, LayeredCache):
                    past_key_values.corrupted = True
                runtime.abort_forward(req_state)
                raise

        return _patched_cg_forward

    def _sync_rope_deltas(pkv: Any) -> None:
        if hasattr(inner, "rope_deltas"):
            if pkv.rope_deltas is not None:
                inner.rope_deltas = pkv.rope_deltas
            elif pkv.logical_clock == 0:
                inner.rope_deltas = None

    if visual is not None:
        def _make_media_feat_patch(vis_dom: str, proj_dom: str, mod_enum: Modality, pv_key: str, thw_key: str, ds_pfx: str) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
            def _builder(orig_fn: Callable[..., Any]) -> Callable[..., Any]:
                def _patched_feat(pv: torch.Tensor, grid_thw: torch.Tensor | None = None) -> tuple[tuple[torch.Tensor, ...], list[torch.Tensor]]:
                    if runtime.is_disabled or grid_thw is None:
                        return orig_fn(pv, grid_thw)
                    dev = pv.device
                    meta = prepare_qwen3_vision_meta(visual, grid_thw, dev)
                    req = runtime.enter_forward(phase="prefill", cache=None, raw_inputs={pv_key: pv, thw_key: grid_thw})
                    try:
                        proj_h, proj_map = encode_qwen3_vision_tower(
                            visual=visual, pixel_values=pv, meta=meta,
                            vis_mrope_groups=torch.zeros((3, meta.total_groups), dtype=torch.int64, device=dev),
                            req_state=req, runtime=runtime, touched_vis_layers=touched_vis_layers,
                            has_projector_hooks=has_projector_hooks, vis_domain=vis_dom, proj_domain=proj_dom,
                            mod_enum=mod_enum, batch_size=1, register_deepstack=(ds_layer_limit > 0), deepstack_prefix=ds_pfx,
                        )
                        ds_list = [st.tensor for k in range(ds_layer_limit) if (st := req.consume_coindexed(proj_dom, f"{ds_pfx}_{k}")) is not None]
                        runtime.finish_forward(req, is_grad_enabled=torch.is_grad_enabled())
                        splits = torch.split(proj_h, list(proj_map.host_media_counts), dim=0) if proj_map.host_media_counts is not None else (proj_h,)
                        return splits, ds_list
                    except Exception:
                        runtime.abort_forward(req)
                        raise

                return _patched_feat

            return _builder

        for owner_mod in ({inner, model} if hasattr(model, "get_image_features") else {inner}):
            if hasattr(owner_mod, "get_image_features"):
                patches.append(PatchSpec(owner=owner_mod, attr="get_image_features", make_fn=_make_media_feat_patch("vision_image", "projector", Modality.VISION, "pixel_values", "image_grid_thw", "deepstack_img")))
            if hasattr(owner_mod, "get_video_features"):
                patches.append(PatchSpec(owner=owner_mod, attr="get_video_features", make_fn=_make_media_feat_patch("vision_video", "projector_video", Modality.VIDEO, "pixel_values_videos", "video_grid_thw", "deepstack_vid")))

    patches.append(PatchSpec(owner=model, attr="forward", make_fn=_make_cg_forward))
    patches.append(make_hf_generate_patch(model, plan=plan, runtime=runtime, on_before_generate=_sync_rope_deltas))
    return patches


def install_decode_graph(model: nn.Module, plan: Any, runtime: Any) -> list[PatchSpec]:
    """Stage-60 hook mounting persistent 128-token bucketed `DecodeGraphRunner` onto `runtime`."""
    from transformers.models.qwen3_vl import modeling_qwen3_vl as q3vl_mod
    from omnispeed.backbones._decode_graph import DecodeGraphRunner

    apply_text_rope = q3vl_mod.apply_rotary_pos_emb
    inner = getattr(model, "model", model)
    language_model = inner.language_model if hasattr(inner, "language_model") else inner

    def _rotate_interleaved_single(a_mod: nn.Module, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        del a_mod
        return apply_text_rope(x, x, cos, sin)[0]

    cand = DecodeGraphRunner(
        language_model=language_model, plan=plan, runtime=runtime, rotate_single_fn=_rotate_interleaved_single,
    )
    if cand.enabled:
        runtime.register_decode_graph_runner(cand, "llm")
    return []


__all__ = ["SUPPORTED_TRANSFORMERS", "build_spec", "get_readout", "install", "install_decode_graph", "locate_module", "prepare_lm_inputs", "register_projections"]
