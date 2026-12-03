# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""`Qwen2.5-VL` backbone specification and instance-local runtime mounting.

Layer L2 (`omnispeed.backbones`): depends ONLY on `omnispeed.core`, `omnispeed.backbones.spec`,
`omnispeed.backbones._qwen25_vl_batch`, `torch`, and stdlib at module top-level (`transformers` imported lazily).
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from typing import Any, Callable, Mapping

import torch
from torch import nn
from torch.nn import functional as F

from omnispeed.backbones._qwen25_vl_batch import (
    encode_qwen25_media_tower,
    prepare_qwen25_lm_inputs as prepare_lm_inputs,
    prepare_vision_entry_meta,
    sync_qwen25_vis_block,
)
from omnispeed.backbones._qwen_mm_common import finalize_qwen_causal_lm_step, prepare_qwen_shift_labels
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
from omnispeed.core.state import LayeredCache
from omnispeed.core.types import (
    ComponentSpec,
    ConfigValidationError,
    PatchSpec,
    ProjectionAxisSpec,
    SidePathSpec,
    SiteSpec,
    TowerSpec,
    UnsupportedGenerationModeError,
)

SUPPORTED_TRANSFORMERS = ">=4.57,<4.58"


def build_spec(config: Mapping[str, Any]) -> ModelSpec:
    """Construct `Qwen2.5-VL` `ModelSpec` purely from `config.json` dictionary (<1ms)."""
    text_cfg = config.get("text_config") or config
    vis_cfg = config.get("vision_config") or {}

    num_llm_layers = int(text_cfg["num_hidden_layers"])
    llm_heads = int(text_cfg["num_attention_heads"])
    vis_depth = int(vis_cfg.get("depth", 32))
    vis_hidden = int(vis_cfg.get("hidden_size", 1280))
    vis_inter = int(vis_cfg.get("intermediate_size", 3420))
    vis_heads = int(vis_cfg.get("num_heads", 16))
    vis_head_dim = vis_hidden // vis_heads
    merge_unit = int(vis_cfg.get("spatial_merge_size", 2)) ** 2
    fullatt_indexes = tuple(int(x) for x in vis_cfg.get("fullatt_block_indexes", (7, 15, 23, 31)))
    fullatt_set = frozenset(fullatt_indexes)

    sites: dict[str, SiteSpec] = {}
    projections: dict[str, ProjectionAxisSpec] = {}

    add_encoder_layer_specs(
        sites, projections, component="vision", depth=vis_depth, merge_unit=merge_unit,
        num_heads=vis_heads, head_dim=vis_head_dim, inter_size=vis_inter,
        qkv_fused_name="qkv", out_proj_name="proj", ffn_kind="swiglu",
        tag_fn=lambda i: frozenset({"full_attn"} if i in fullatt_set else {"window_attn"}),
    )

    llm_kv_heads = int(text_cfg.get("num_key_value_heads", llm_heads))
    llm_head_dim = int(text_cfg["hidden_size"]) // llm_heads
    llm_inter = int(text_cfg["intermediate_size"])
    sites["projector"] = SiteSpec("projector", "projector", None, "projector", "stateless", 1, ("pre", "post"))
    add_2layer_mlp_specs(projections, "projector", vis_hidden * merge_unit, up_name="fc1", down_name="fc2")
    add_decoder_layer_specs(
        sites,
        projections,
        num_layers=num_llm_layers,
        num_heads=llm_heads,
        num_kv_heads=llm_kv_heads,
        head_dim=llm_head_dim,
        inter_size=llm_inter,
    )
    fusion_groups = build_decoder_fusion_groups(
        num_llm_layers,
        layer_prefix="model.language_model.layers",
        num_heads=llm_heads,
        num_kv_heads=llm_kv_heads,
        head_dim=llm_head_dim,
        inter_size=llm_inter,
    )

    from omnispeed.backbones._loop_runner import build_loop_spec_from_config

    loop_spec = build_loop_spec_from_config(config.get("omnispeed_loop"), num_llm_layers)
    llm_max_rounds = loop_spec.max_rounds if loop_spec is not None else 1
    side_paths: tuple[SidePathSpec, ...] = ()
    if loop_spec is not None and loop_spec.inject_h0_residual:
        side_paths = (
            SidePathSpec(
                name="loop_h0",
                kind="co_indexed_linear",
                source_domain="llm",
                export_sites=(),
                inject_sites=tuple(f"llm.layer.{i}.block" for i in loop_spec.body_layers),
                active_by_default=True,
            ),
        )

    return ModelSpec(
        model_type="qwen2_5_vl",
        components={
            "vision": ComponentSpec(
                "vision", vis_depth, 0,
                (("fullatt_block_indexes", fullatt_indexes), ("merge_unit", merge_unit), ("hidden_size", vis_hidden), ("num_heads", vis_heads), ("head_dim", vis_head_dim), ("inter_size", vis_inter), ("attn_window_tokens", 64)),
                is_frontend=True, stream_group="vision_pipe", stream_order=0, ffn_is_gated=True,
            ),
            "projector": ComponentSpec("projector", 1, 0, (("in_dim", vis_hidden * merge_unit), ("out_dim", int(text_cfg["hidden_size"]))), is_frontend=True, stream_group="vision_pipe", stream_order=1),
            "llm": ComponentSpec("llm", num_llm_layers, 2, (("vocab_size", int(text_cfg.get("vocab_size") or config.get("vocab_size") or 0)),), max_rounds=llm_max_rounds),
        },
        sites=sites,
        projections=projections,
        layer_state_types=("token_kv_cache",) * num_llm_layers,
        side_paths=side_paths,
        loop_spec=loop_spec,
        fusion_groups=fusion_groups,
        supported_transformers=SUPPORTED_TRANSFORMERS,
        towers=(TowerSpec("vision", "vision", "projector", ("vision", "video")),),
    )


_VIS_EXTRACTORS: tuple[tuple[str, str], ...] = (
    ("attn.qkv", "attn.qkv"),
    ("attn.proj", "attn.proj"),
    ("ffn.gate_proj", "mlp.gate_proj"),
    ("ffn.up_proj", "mlp.up_proj"),
    ("ffn.down_proj", "mlp.down_proj"),
)
_LLM_EXTRACTORS: tuple[tuple[str, str], ...] = (
    ("attn.q_proj", "self_attn.q_proj"),
    ("attn.k_proj", "self_attn.k_proj"),
    ("attn.v_proj", "self_attn.v_proj"),
    ("attn.o_proj", "self_attn.o_proj"),
    ("ffn.gate_proj", "mlp.gate_proj"),
    ("ffn.up_proj", "mlp.up_proj"),
    ("ffn.down_proj", "mlp.down_proj"),
)


def register_projections(model: nn.Module, spec: ModelSpec) -> dict[str, ManagedProjection]:
    vis = getattr(model.model, "visual", None)
    vis_blocks = getattr(vis, "blocks", None) or ()
    llm_layers = getattr(getattr(model.model, "language_model", None), "layers", None) or ()
    projs = bind_layer_projections(spec, "vision", vis_blocks, _VIS_EXTRACTORS)
    bind_projector_mlp(spec, projs, "projector", getattr(vis, "merger", None))
    return bind_layer_projections(spec, "llm", llm_layers, _LLM_EXTRACTORS, out=projs)


def locate_module(model: nn.Module, spec: ModelSpec, site: str, role: str = "site") -> nn.Module:
    vis = getattr(model.model, "visual", None)
    lm = getattr(model.model, "language_model", None)
    return locate_backbone_module(
        spec, site, role,
        layer_lists={"llm": getattr(lm, "layers", None), "vision": getattr(vis, "blocks", None)},
        heads={"projector": getattr(vis, "merger", None)},
    )


def get_readout(model: nn.Module, spec: ModelSpec) -> Any:
    del spec
    return build_readout_spec(model.model.language_model.norm, model.lm_head, model.config.text_config.vocab_size)


def install(model: nn.Module, plan: Any, runtime: Any) -> list[PatchSpec]:
    """Build transactional instance-level `PatchSpec` list for `Qwen2_5_VLForConditionalGeneration`."""
    import transformers
    from transformers.models.qwen2_5_vl import modeling_qwen2_5_vl as qwen_mod

    from omnispeed.backbones._hf_decoder_mount import make_hf_keep_kv_block_runner, mount_hf_decoder_sublayers
    from omnispeed.backbones._hf_sublayers import make_packed_vis_fa2_attn_patches, mount_packed_vis_blocks

    ver_parts = tuple(int(p) for p in transformers.__version__.split(".")[:2] if p.isdigit())
    if ver_parts < (4, 57) or ver_parts >= (4, 58):
        raise ConfigValidationError(
            f"Qwen2.5-VL adapter requires transformers {SUPPORTED_TRANSFORMERS}, got {transformers.__version__}."
        )

    visual, language_model = model.model.visual, model.model.language_model
    patches: list[PatchSpec] = [
        PatchSpec(owner=model.model, attr="rope_deltas", attr_value=getattr(model.model, "rope_deltas", None), kind="attr")
    ]

    touched_vis_layers = set(plan.touched_layers("vision"))
    touched_llm_layers = set(plan.touched_layers("llm"))
    has_projector_hooks = plan.has_any_binding_at("projector")
    static_vis_skips = plan.static_whole_block_skips("vision")
    static_llm_skips = plan.static_whole_block_skips("llm")
    apply_vis_rope = qwen_mod.apply_rotary_pos_emb_vision

    if getattr(visual.config, "_attn_implementation", None) == "flash_attention_2":
        patches.extend(
            make_packed_vis_fa2_attn_patches(
                visual, runtime=runtime, fa2_vis_fn=qwen_mod.ALL_ATTENTION_FUNCTIONS["flash_attention_2"], apply_vis_rope=apply_vis_rope
            )
        )

    patches.extend(
        mount_packed_vis_blocks(
            visual,
            touched_vis_layers=touched_vis_layers,
            static_vis_skips=static_vis_skips,
            vis_fullatt_set=set(int(x) for x in visual.fullatt_block_indexes),
            plan=plan,
            runtime=runtime,
            apply_vis_rope=apply_vis_rope,
            sync_vis_state_fn=sync_qwen25_vis_block,
        )
    )

    apply_mrope = qwen_mod.apply_multimodal_rotary_pos_emb

    def _rotate_3d_mrope_single(a_mod: nn.Module, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        return apply_mrope(x, x, cos, sin, a_mod.rope_scaling["mrope_section"])[0]

    patches.extend(
        mount_hf_decoder_sublayers(
            language_model, plan=plan, runtime=runtime, rope_seq_dim=2, rotate_single_fn=_rotate_3d_mrope_single
        )
    )

    def _recompute_3d_mrope(h_sub: torch.Tensor, cur_map: ModalityMap) -> tuple[torch.Tensor, torch.Tensor]:
        bsz_now = int(h_sub.shape[0])
        coords_3d = cur_map.native_coords.to(h_sub.device).view(3, bsz_now, cur_map.num_tokens // bsz_now)
        return language_model.rotary_emb(h_sub, coords_3d)

    def _norm_mrope_pos(position_ids: torch.Tensor | None, cache_position: torch.Tensor, bsz: int) -> torch.Tensor:
        if position_ids is None:
            return cache_position.view(1, 1, -1).expand(3, bsz, -1)
        if position_ids.ndim == 2:
            return position_ids[None, ...].expand(3, bsz, -1)
        return position_ids[1:] if (position_ids.ndim == 3 and position_ids.shape[0] == 4) else position_ids

    patches.extend(
        mount_decoder_layers(
            language_model.layers,
            touched_layers=touched_llm_layers,
            static_skips=static_llm_skips,
            plan=plan,
            runtime=runtime,
            rope_seq_dim=2,
            recompute_rope_fn=_recompute_3d_mrope,
            attn_impl_getter=lambda: getattr(language_model.config, "_attn_implementation", "eager"),
            sliding_window_fn=lambda dec: (
                getattr(language_model.config, "sliding_window", None)
                if getattr(dec, "attention_type", "full_attention") == "sliding_attention"
                else None
            ),
            keep_kv_runner_fn=lambda idx, dec: make_hf_keep_kv_block_runner(
                dec, layer_idx=idx, language_model=language_model, runtime=runtime,
                rope_seq_dim=2, rotate_single_fn=_rotate_3d_mrope_single,
            ),
        )
    )
    patches.append(
        make_hf_text_model_forward_patch(
            language_model,
            runtime=runtime,
            touched_llm_layers=touched_llm_layers,
            static_llm_skips=static_llm_skips,
            recompute_rope_fn=_recompute_3d_mrope,
            normalize_pos_ids_fn=_norm_mrope_pos,
            rotate_single_fn=_rotate_3d_mrope_single,
            loop_owner_model=model,
        )
    )

    def _make_cg_forward(orig_cg_forward: Callable[..., Any]) -> Callable[..., Any]:
        def _patched_cg_forward(
            input_ids: torch.Tensor | None = None,
            attention_mask: torch.Tensor | None = None,
            position_ids: torch.Tensor | None = None,
            past_key_values: Any = None,
            inputs_embeds: torch.Tensor | None = None,
            labels: torch.Tensor | None = None,
            use_cache: bool | None = None,
            output_attentions: bool | None = None,
            output_hidden_states: bool | None = None,
            return_dict: bool | None = None,
            pixel_values: torch.Tensor | None = None,
            pixel_values_videos: torch.Tensor | None = None,
            image_grid_thw: torch.Tensor | None = None,
            video_grid_thw: torch.Tensor | None = None,
            rope_deltas: torch.Tensor | None = None,
            cache_position: torch.Tensor | None = None,
            second_per_grid_ts: torch.Tensor | None = None,
            logits_to_keep: int | torch.Tensor = 0,
            **kwargs: Any,
        ) -> Any:
            if runtime.is_disabled:
                return orig_cg_forward(
                    input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                    past_key_values=past_key_values, inputs_embeds=inputs_embeds, labels=labels, use_cache=use_cache,
                    output_attentions=output_attentions, output_hidden_states=output_hidden_states, return_dict=return_dict,
                    pixel_values=pixel_values, pixel_values_videos=pixel_values_videos, image_grid_thw=image_grid_thw,
                    video_grid_thw=video_grid_thw, rope_deltas=rope_deltas, cache_position=cache_position,
                    second_per_grid_ts=second_per_grid_ts, logits_to_keep=logits_to_keep, **kwargs,
                )

            loop_exit_depths = kwargs.pop("token_exit_depths", None)
            cu_q_kw = kwargs.get("cu_seq_lens_q")
            if isinstance(cu_q_kw, torch.Tensor) and int(cu_q_kw.numel()) > 2:
                raise UnsupportedGenerationModeError(
                    "Packed/padding-free multi-sequence cu_seq_lens_q (numel > 2) is not supported in Slice 1c."
                )
            for stale_k in ("cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k", "text_position_ids", "mm_token_type_ids"):
                kwargs.pop(stale_k, None)

            if input_ids is None:
                raise ConfigValidationError("Mounted Qwen2.5-VL requires `input_ids` (disable template pre-encoding).")
            bsz, raw_q_len = input_ids.shape
            dev = input_ids.device

            do_cache = False if (language_model.gradient_checkpointing and model.training) else (
                model.config.use_cache if use_cache is None else use_cache
            )
            if do_cache:
                if past_key_values is None:
                    past_key_values = runtime.create_cache(raw_q_len=raw_q_len, hf_compatible=True)
                elif not isinstance(past_key_values, LayeredCache):
                    raise UnsupportedGenerationModeError(f"Expected LayeredCache, got {type(past_key_values).__name__}.")

            lc_ref = past_key_values if isinstance(past_key_values, LayeredCache) else None
            phase = runtime.resolve_forward_phase(training=model.training, cache=lc_ref)
            parsed_pad = parse_padded_attention_mask(
                attention_mask, batch_size=bsz, raw_q_len=raw_q_len, device=dev, phase=phase
            )
            q_valid_2d, _, _, has_pad = parsed_pad

            img_tok_id = int(model.config.image_token_id)
            vid_tok_id = int(model.config.video_token_id)
            eos_raw = getattr(model.config.text_config, "eos_token_id", None)
            stop_ids = tuple(int(x) for x in eos_raw) if isinstance(eos_raw, (list, tuple)) else ((int(eos_raw),) if eos_raw is not None else ())
            req_state = runtime.enter_forward(
                phase=phase, cache=lc_ref,
                raw_inputs={
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "pixel_values": pixel_values,
                    "pixel_values_videos": pixel_values_videos,
                    "image_grid_thw": image_grid_thw,
                    "video_grid_thw": video_grid_thw,
                    "image_token_id": img_tok_id,
                    "video_token_id": vid_tok_id,
                    "merge_unit": int(visual.spatial_merge_unit),
                    "stop_token_ids": stop_ids,
                },
                embed_tokens_fn=model.model.get_input_embeddings(),
            )

            if loop_exit_depths is not None:
                req_state.step_cache["_loop_token_exit_depths"] = loop_exit_depths

            try:
                past_seen = past_key_values.get_seq_length() if isinstance(past_key_values, LayeredCache) else 0
                if cache_position is None:
                    if isinstance(past_key_values, LayeredCache) and past_key_values.mode == "static" and phase == "decode":
                        cache_position = past_key_values.get_logical_clock_tensor(dev) + torch.arange(raw_q_len, device=dev, dtype=torch.int64)
                    else:
                        cache_position = torch.arange(past_seen, past_seen + raw_q_len, device=dev, dtype=torch.int64)

                has_any_media = (pixel_values is not None and image_grid_thw is not None) or (
                    pixel_values_videos is not None and video_grid_thw is not None
                )
                eff_pos_ids = position_ids
                if phase == "prefill" and past_seen > 0 and (has_any_media or has_pad):
                    eff_pos_ids = None
                elif (
                    eff_pos_ids is None and phase == "decode" and not has_any_media
                    and isinstance(past_key_values, LayeredCache) and past_key_values.logical_clock > 0
                ):
                    r_deltas = past_key_values.rope_deltas if past_key_values.rope_deltas is not None else model.model.rope_deltas
                    if r_deltas is None:
                        raise ConfigValidationError("Missing rope_deltas on Decode step.")
                    base_pos = torch.arange(raw_q_len, device=dev, dtype=torch.int64).view(1, 1, -1).expand(3, bsz, -1)
                    eff_pos_ids = base_pos + (cache_position[0] + r_deltas.to(dev)).to(dev).view(1, bsz, 1)

                orig_shift_labels, sup_pred_mask = prepare_qwen_shift_labels(
                    labels, q_valid_2d, req_state=req_state, logits_to_keep=logits_to_keep, bsz=bsz, raw_q_len=raw_q_len, dev=dev
                )

                if inputs_embeds is None:
                    inputs_embeds = model.model.get_input_embeddings()(input_ids)

                lm_embeds, lm_mrope, lm_cpos = prepare_lm_inputs(
                    model=model, input_ids=input_ids, inputs_embeds=inputs_embeds, attention_mask=attention_mask,
                    position_ids=eff_pos_ids, cache_position=cache_position, pixel_values=pixel_values,
                    image_grid_thw=image_grid_thw, second_per_grid_ts=second_per_grid_ts, req_state=req_state,
                    runtime=runtime, touched_vis_layers=touched_vis_layers, has_projector_hooks=has_projector_hooks,
                    pixel_values_videos=pixel_values_videos, video_grid_thw=video_grid_thw,
                    supervised_pred_mask=sup_pred_mask, rope_deltas_override=rope_deltas, parsed_pad=parsed_pad,
                )
                if not has_any_media:
                    runtime.notify_hot_path_enter()

                tm_outputs = language_model(
                    input_ids=None, position_ids=lm_mrope, attention_mask=None, past_key_values=past_key_values,
                    inputs_embeds=lm_embeds, use_cache=do_cache, output_attentions=output_attentions,
                    output_hidden_states=output_hidden_states, return_dict=True, cache_position=lm_cpos,
                    _omni_req=req_state, **kwargs,
                )

                logits, loss = finalize_qwen_causal_lm_step(
                    hidden_states=tm_outputs.last_hidden_state, lm_head=model.lm_head, loss_fn=model.loss_function,
                    vocab_size=model.config.text_config.vocab_size, logits_to_keep=logits_to_keep,
                    req_state=req_state, runtime=runtime, src_domain="input_ids" if has_any_media else "llm",
                    phase=phase, bsz=bsz, raw_q_len=raw_q_len, labels=labels, orig_shift_labels=orig_shift_labels,
                    do_cache=do_cache, past_key_values=past_key_values, rope_deltas_owner=model.model, loss_kwargs=kwargs,
                )

                runtime.finish_forward(req_state, is_grad_enabled=torch.is_grad_enabled())
                if not (model.config.use_return_dict if return_dict is None else return_dict):
                    raw_tuple = tuple(
                        v for v in (logits, tm_outputs.past_key_values, tm_outputs.hidden_states, tm_outputs.attentions, model.model.rope_deltas)
                        if v is not None
                    )
                    return ((loss,) + raw_tuple) if loss is not None else raw_tuple
                return qwen_mod.Qwen2_5_VLCausalLMOutputWithPast(
                    loss=loss, logits=logits, past_key_values=tm_outputs.past_key_values,
                    hidden_states=tm_outputs.hidden_states, attentions=tm_outputs.attentions, rope_deltas=model.model.rope_deltas,
                )
            except Exception:
                if isinstance(past_key_values, LayeredCache):
                    past_key_values.corrupted = True
                runtime.abort_forward(req_state)
                raise

        return _patched_cg_forward

    def _sync_rope_deltas(pkv: Any) -> None:
        if pkv.rope_deltas is not None:
            model.model.rope_deltas = pkv.rope_deltas
        elif pkv.logical_clock == 0:
            model.model.rope_deltas = None

    def _make_media_feature_patch(
        vis_dom: str, proj_dom: str, mod_enum: Modality, pv_key: str, thw_key: str
    ) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def _builder(orig_fn: Callable[..., Any]) -> Callable[..., Any]:
            def _patched_feat(pv: torch.Tensor, grid_thw: torch.Tensor | None = None) -> tuple[torch.Tensor, ...]:
                if runtime.is_disabled or grid_thw is None:
                    return orig_fn(pv, grid_thw)
                dev = pv.device
                meta = prepare_vision_entry_meta(visual, grid_thw, dev)
                rot_raw = visual.rot_pos_emb(grid_thw)
                req = runtime.enter_forward(phase="prefill", cache=None, raw_inputs={pv_key: pv, thw_key: grid_thw})
                try:
                    proj_h, proj_map = encode_qwen25_media_tower(
                        visual=visual, pixel_values=pv, rotary_pos_emb_raw=rot_raw, meta=meta,
                        vis_mrope_groups=torch.zeros((3, meta.total_groups), dtype=torch.int64, device=dev),
                        req_state=req, runtime=runtime, touched_vis_layers=touched_vis_layers,
                        has_projector_hooks=has_projector_hooks, vis_domain=vis_dom, proj_domain=proj_dom, mod_enum=mod_enum,
                    )
                    runtime.finish_forward(req, is_grad_enabled=torch.is_grad_enabled())
                    return torch.split(proj_h, list(proj_map.host_media_counts), dim=0) if proj_map.host_media_counts is not None else (proj_h,)
                except Exception:
                    runtime.abort_forward(req)
                    raise

            return _patched_feat

        return _builder

    patches.append(
        PatchSpec(owner=model, attr="get_image_features", make_fn=_make_media_feature_patch("vision_image", "projector", Modality.VISION, "pixel_values", "image_grid_thw"))
    )
    if hasattr(model, "get_video_features"):
        patches.append(
            PatchSpec(owner=model, attr="get_video_features", make_fn=_make_media_feature_patch("vision_video", "projector_video", Modality.VIDEO, "pixel_values_videos", "video_grid_thw"))
        )
    patches.append(PatchSpec(owner=model, attr="forward", make_fn=_make_cg_forward))
    patches.append(make_hf_generate_patch(model, plan=plan, runtime=runtime, on_before_generate=_sync_rope_deltas))
    return patches


def install_decode_graph(model: nn.Module, plan: Any, runtime: Any) -> list[PatchSpec]:
    """Stage-60 hook mounting persistent 128-token bucketed `DecodeGraphRunner` onto `runtime`."""
    if getattr(plan.spec, "loop_spec", None) is not None:
        if runtime.decode_graph is True:
            from omnispeed.core.types import BackendCapabilityError

            raise BackendCapabilityError("Cannot enable decode_graph=True: Multi-round Loop backbones use eager round execution.")
        return []
    from transformers.models.qwen2_5_vl import modeling_qwen2_5_vl as qwen_mod

    from omnispeed.backbones._decode_graph import DecodeGraphRunner

    apply_mrope = qwen_mod.apply_multimodal_rotary_pos_emb

    def _rotate_3d_mrope_single(a_mod: nn.Module, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        return apply_mrope(x, x, cos, sin, a_mod.rope_scaling["mrope_section"])[0]

    cand = DecodeGraphRunner(
        language_model=model.model.language_model,
        plan=plan,
        runtime=runtime,
        rotate_single_fn=_rotate_3d_mrope_single,
    )
    if cand.enabled:
        runtime.register_decode_graph_runner(cand, "llm")
    return []


__all__ = [
    "SUPPORTED_TRANSFORMERS",
    "build_spec",
    "get_readout",
    "install",
    "install_decode_graph",
    "locate_module",
    "prepare_lm_inputs",
    "register_projections",
]
