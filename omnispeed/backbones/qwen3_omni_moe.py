# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""`Qwen3-Omni-MoE` (`qwen3_omni_moe` / `qwen3_omni_moe_thinker`, Thinker-only) Sparse-MoE backbone adapter.

Layer L2 (`omnispeed.backbones`): depends ONLY on `omnispeed.core`, `omnispeed.backbones.*`,
`torch`, and stdlib at module top-level (`transformers` imported lazily inside `install()`).
Supports outer `Qwen3OmniMoeForConditionalGeneration` + inner `Thinker`, `< 0.1s` `talker/code2wav/token2wav`
deferral, 3D float `TMRoPE` (`rope_seq_dim=1`), `DeepStack` pre-`block:post`, 3xCNN `AudioEncoder` (`merge_unit=1`),
Sparse-MoE `LayerFFNSchema`, `LLM_MOE_ROUTER_LOGITS`, and sync-free `aux_loss`.

Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from typing import Any, Callable, Mapping

import torch
from torch import nn

from omnispeed.backbones._qwen_moe import (
    build_qwen_moe_ffn_schemas,
    finalize_qwen_moe_router_and_aux_loss,
)
from omnispeed.backbones.projection import (
    add_2layer_mlp_specs,
    bind_projector_mlp,
    build_decoder_fusion_groups,
)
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

_VIS_EXTRACTORS = (
    ("attn.qkv", "attn.qkv"),
    ("attn.proj", "attn.proj"),
    ("ffn.up_proj", "mlp.linear_fc1"),
    ("ffn.down_proj", "mlp.linear_fc2"),
)
_AUD_EXTRACTORS = (
    ("attn.q_proj", "self_attn.q_proj"),
    ("attn.k_proj", "self_attn.k_proj"),
    ("attn.v_proj", "self_attn.v_proj"),
    ("attn.out_proj", "self_attn.out_proj"),
    ("ffn.up_proj", "fc1"),
    ("ffn.down_proj", "fc2"),
)
_LLM_EXTRACTORS = (
    ("attn.q_proj", "self_attn.q_proj"),
    ("attn.k_proj", "self_attn.k_proj"),
    ("attn.v_proj", "self_attn.v_proj"),
    ("attn.o_proj", "self_attn.o_proj"),
    ("ffn.gate", "mlp.gate"),
    ("ffn.gate_proj", "mlp.gate_proj"),
    ("ffn.up_proj", "mlp.up_proj"),
    ("ffn.down_proj", "mlp.down_proj"),
)


def _unwrap_thinker(model: nn.Module) -> tuple[nn.Module, bool]:
    thinker = getattr(model, "thinker", None)
    return (thinker, True) if isinstance(thinker, nn.Module) else (model, False)


def unwrap_calibration_target(model: nn.Module) -> nn.Module:
    return _unwrap_thinker(model)[0]


def build_spec(config: Mapping[str, Any]) -> ModelSpec:
    """Construct `Qwen3-Omni-MoE` (`Thinker`) `ModelSpec` purely from `config.json` (<1ms)."""
    model_type = str(config.get("model_type", "qwen3_omni_moe"))
    is_outer_cfg = "thinker_config" in config and config["thinker_config"] is not None
    thinker_cfg = config["thinker_config"] if is_outer_cfg else config
    text_cfg = thinker_cfg.get("text_config") or thinker_cfg
    vis_cfg = thinker_cfg.get("vision_config") or {}
    aud_cfg = thinker_cfg.get("audio_config") or {}
    raw_archs = config.get("architectures")
    archs = tuple(str(a) for a in raw_archs if a) if isinstance(raw_archs, (list, tuple)) else ()

    sites: dict[str, SiteSpec] = {}
    projections: dict[str, ProjectionAxisSpec] = {}

    vis_depth = int(vis_cfg.get("depth", 27))
    vis_hidden = int(vis_cfg.get("hidden_size", 1152))
    vis_inter = int(vis_cfg.get("intermediate_size", 4304))
    vis_heads = int(vis_cfg.get("num_heads", 16))
    vis_head_dim = vis_hidden // vis_heads
    vis_merge_unit = int(vis_cfg.get("spatial_merge_size", 2)) ** 2
    ds_indexes = tuple(int(x) for x in vis_cfg.get("deepstack_visual_indexes", (8, 16, 24)))
    add_encoder_layer_specs(
        sites, projections, component="vision", depth=vis_depth, merge_unit=vis_merge_unit,
        num_heads=vis_heads, head_dim=vis_head_dim, inter_size=vis_inter,
        qkv_fused_name="qkv", out_proj_name="proj", ffn_kind="mlp2",
    )
    sites["projector"] = SiteSpec("projector", "projector", None, "projector", "stateless", 1, ("pre", "post"))
    add_2layer_mlp_specs(projections, "projector", vis_hidden * vis_merge_unit, up_name="fc1", down_name="fc2")
    for ds_k in range(len(ds_indexes)):
        add_2layer_mlp_specs(projections, f"projector.deepstack.{ds_k}", vis_hidden * vis_merge_unit, up_name="fc1", down_name="fc2")

    aud_depth = int(aud_cfg.get("encoder_layers", aud_cfg.get("num_hidden_layers", 32)))
    aud_hidden = int(aud_cfg.get("d_model", 1280))
    aud_heads = int(aud_cfg.get("encoder_attention_heads", 20))
    aud_head_dim = aud_hidden // aud_heads
    aud_inter = int(aud_cfg.get("encoder_ffn_dim", 5120))
    aud_merge_unit = 1
    add_encoder_layer_specs(
        sites, projections, component="audio", depth=aud_depth, merge_unit=aud_merge_unit,
        num_heads=aud_heads, head_dim=aud_head_dim, inter_size=aud_inter,
        qkv_names=("q_proj", "k_proj", "v_proj"), out_proj_name="out_proj", ffn_kind="mlp2",
    )
    sites["projector_audio"] = SiteSpec("projector_audio", "projector_audio", None, "projector", "stateless", 1, ("pre", "post"))
    add_2layer_mlp_specs(projections, "projector_audio", aud_hidden, up_name="fc1", down_name="fc2")

    num_llm_layers = int(text_cfg["num_hidden_layers"])
    llm_heads = int(text_cfg["num_attention_heads"])
    llm_kv_heads = int(text_cfg.get("num_key_value_heads", llm_heads))
    llm_head_dim = int(text_cfg.get("head_dim", int(text_cfg["hidden_size"]) // llm_heads))
    llm_inter = int(text_cfg.get("intermediate_size", 0) or text_cfg.get("moe_intermediate_size", 0))
    ffn_schemas = build_qwen_moe_ffn_schemas(text_cfg)
    add_decoder_layer_specs(
        sites, projections, num_layers=num_llm_layers, num_heads=llm_heads,
        num_kv_heads=llm_kv_heads, head_dim=llm_head_dim, inter_size=llm_inter, ffn_schemas=ffn_schemas,
    )
    layer_schemas = tuple(
        LayerAttnSchema(
            layer_idx=i, state_kind="token_kv_cache", head_dim=llm_head_dim, num_heads=llm_heads,
            num_kv_heads=llm_kv_heads, head_v_dim=llm_head_dim, rotary_dim=llm_head_dim,
            has_qk_norm=True, rms_norm_zero_centered=False,
        )
        for i in range(num_llm_layers)
    )
    fusion_groups = build_decoder_fusion_groups(
        num_llm_layers, layer_prefix="thinker.model.layers" if is_outer_cfg else "model.layers",
        num_heads=llm_heads, num_kv_heads=llm_kv_heads, head_dim=llm_head_dim,
        inter_size=llm_inter, ffn_schemas=ffn_schemas,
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
        if len(ds_indexes) > 0 else ()
    )
    return ModelSpec(
        model_type=model_type,
        components={
            "vision": ComponentSpec("vision", vis_depth, 0, (("merge_unit", vis_merge_unit), ("deepstack_visual_indexes", ds_indexes), ("hidden_size", vis_hidden), ("num_heads", vis_heads), ("head_dim", vis_head_dim), ("inter_size", vis_inter)), is_frontend=True, stream_group="vision_pipe", stream_order=0, ffn_is_gated=False),
            "projector": ComponentSpec("projector", 1, 0, (("in_dim", vis_hidden * vis_merge_unit), ("out_dim", int(text_cfg["hidden_size"]))), is_frontend=True, stream_group="vision_pipe", stream_order=1),
            "audio": ComponentSpec("audio", aud_depth, 0, (("merge_unit", aud_merge_unit), ("hidden_size", aud_hidden), ("num_heads", aud_heads), ("head_dim", aud_head_dim), ("inter_size", aud_inter)), is_frontend=True, stream_group="audio_pipe", stream_order=0, ffn_is_gated=False),
            "projector_audio": ComponentSpec("projector_audio", 1, 0, (("in_dim", aud_hidden), ("out_dim", int(text_cfg["hidden_size"]))), is_frontend=True, stream_group="audio_pipe", stream_order=1),
            "llm": ComponentSpec("llm", num_llm_layers, rope_seq_dim=1, metadata=(("vocab_size", int(text_cfg.get("vocab_size") or config.get("vocab_size") or 0)),), position_id_dims=3, decoder_returns_tuple=False),
        },
        sites=sites, projections=projections, layer_state_types=("token_kv_cache",) * num_llm_layers,
        fusion_groups=fusion_groups, supported_transformers=SUPPORTED_TRANSFORMERS,
        layer_schemas=layer_schemas, ffn_schemas=ffn_schemas, side_paths=side_paths,
        deferred_components=frozenset({"talker", "code2wav", "token2wav"}), architectures=archs,
        towers=(
            TowerSpec("vision", "vision", "projector", ("vision", "video"), align_group="av_2s"),
            TowerSpec("audio", "audio", "projector_audio", ("audio",), align_group="av_2s"),
        ),
    )


def register_projections(model: nn.Module, spec: ModelSpec) -> dict[str, ManagedProjection]:
    thinker, _ = _unwrap_thinker(model)
    projs: dict[str, ManagedProjection] = {}
    vis = getattr(thinker, "visual", None)
    aud = getattr(thinker, "audio_tower", None)
    bind_layer_projections(spec, "vision", getattr(vis, "blocks", None) or (), _VIS_EXTRACTORS, out=projs)
    bind_projector_mlp(spec, projs, "projector", getattr(vis, "merger", None))
    ds_list = getattr(vis, "deepstack_merger_list", None) or getattr(vis, "merger_list", None) or ()
    for ds_k, dsm in enumerate(ds_list):
        bind_projector_mlp(spec, projs, f"projector.deepstack.{ds_k}", dsm)
    bind_layer_projections(spec, "audio", getattr(aud, "layers", None) or (), _AUD_EXTRACTORS, out=projs)
    bind_projector_mlp(spec, projs, "projector_audio", aud)
    return bind_layer_projections(spec, "llm", getattr(getattr(thinker, "model", None), "layers", None) or (), _LLM_EXTRACTORS, out=projs)


def locate_module(model: nn.Module, spec: ModelSpec, site: str, role: str = "site") -> nn.Module:
    thinker, _ = _unwrap_thinker(model)
    vis, aud, lm = getattr(thinker, "visual", None), getattr(thinker, "audio_tower", None), getattr(thinker, "model", None)
    return locate_backbone_module(
        spec, site, role,
        layer_lists={"llm": getattr(lm, "layers", None), "vision": getattr(vis, "blocks", None), "audio": getattr(aud, "layers", None)},
        heads={"projector": getattr(vis, "merger", None), "projector_audio": aud},
    )


def get_readout(model: nn.Module, spec: ModelSpec) -> Any:
    del spec
    thinker, _ = _unwrap_thinker(model)
    return build_readout_spec(thinker.model.norm, thinker.lm_head, thinker.config.get_text_config().vocab_size)


def prepare_lm_inputs(**kwargs: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from omnispeed.backbones._omni_audio_qwen3 import prepare_qwen3_omni_lm_inputs

    return prepare_qwen3_omni_lm_inputs(**kwargs)


def install(model: nn.Module, plan: Any, runtime: Any) -> list[PatchSpec]:
    """Mount transactional `PatchSpec` list on `Qwen3OmniMoeForConditionalGeneration` or `Thinker`."""
    import transformers
    from transformers.models.qwen3_omni_moe import modeling_qwen3_omni_moe as omni3_mod

    from omnispeed.backbones._hf_decoder_mount import make_hf_keep_kv_block_runner, mount_hf_decoder_sublayers
    from omnispeed.backbones._hf_sublayers import mount_packed_vis_blocks
    from omnispeed.backbones._omni_audio import (
        make_omni_audio_attn_patches,
        mount_omni_audio_layers,
    )
    from omnispeed.backbones._omni_audio_qwen3 import (
        build_qwen3_omni_feature_and_outer_patches,
        prepare_qwen3_omni_lm_inputs,
    )
    from omnispeed.backbones._qwen_mm_common import (
        finalize_qwen_causal_lm_step,
        inject_coindexed_slots,
        prepare_qwen_shift_labels,
    )
    from omnispeed.backbones._qwen_vision import (
        make_qwen3_vis_attn_patches,
        sync_qwen3_vis_block,
    )

    ver_parts = tuple(int(p) for p in transformers.__version__.split(".")[:2] if p.isdigit())
    if ver_parts < (4, 57) or ver_parts >= (4, 58):
        raise ConfigValidationError(f"Qwen3-Omni-MoE adapter requires transformers {SUPPORTED_TRANSFORMERS}, got {transformers.__version__}.")

    thinker, is_outer = _unwrap_thinker(model)
    visual, audio_tower, language_model = thinker.visual, thinker.audio_tower, thinker.model
    text_cfg_obj = thinker.config.get_text_config()
    patches: list[PatchSpec] = [PatchSpec(owner=thinker, attr="rope_deltas", attr_value=getattr(thinker, "rope_deltas", None), kind="attr")]

    touched_vis_layers = set(plan.touched_layers("vision"))
    touched_aud_layers = set(plan.touched_layers("audio"))
    touched_llm_layers = set(plan.touched_layers("llm"))
    has_projector_hooks = plan.has_any_binding_at("projector")
    has_projector_aud_hooks = plan.has_any_binding_at("projector_audio")
    static_vis_skips = plan.static_whole_block_skips("vision")
    static_aud_skips = plan.static_whole_block_skips("audio")
    static_llm_skips = plan.static_whole_block_skips("llm")
    has_aud_token_prune = any(
        plan.spec.sites[e.binding.site].component == "audio"
        and (any(ef.action_kind == "token_prune" for ef in e.binding.declared_effects) or any(getattr(sa, "kind", None) in ("select", "merge", "mix", "restore") for sa in e.binding.static_actions))
        for e in plan.entries
    )

    apply_vis_rope = omni3_mod.apply_rotary_pos_emb_vision
    patches.extend(make_qwen3_vis_attn_patches(
        visual, runtime=runtime, apply_vis_rope=apply_vis_rope,
        fa2_vis_fn=omni3_mod.ALL_ATTENTION_FUNCTIONS.get("flash_attention_2"), eager_vis_fn=omni3_mod.eager_attention_forward,
    ))
    patches.extend(mount_packed_vis_blocks(
        visual, touched_vis_layers=touched_vis_layers, static_vis_skips=static_vis_skips,
        vis_fullatt_set=set(range(len(visual.blocks))), plan=plan, runtime=runtime,
        apply_vis_rope=apply_vis_rope, sync_vis_state_fn=sync_qwen3_vis_block,
    ))
    patches.extend(make_omni_audio_attn_patches(audio_tower, runtime=runtime, eager_attn_fn=omni3_mod.eager_attention_forward, all_attn_fns=omni3_mod.ALL_ATTENTION_FUNCTIONS))
    patches.extend(mount_omni_audio_layers(audio_tower, touched_audio_layers=touched_aud_layers, static_audio_skips=static_aud_skips, plan=plan, runtime=runtime))

    apply_text_rope = omni3_mod.apply_rotary_pos_emb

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

    ds_layer_limit = len(getattr(visual, "deepstack_visual_indexes", ()))
    patched_ds_layers = touched_llm_layers - set(static_llm_skips.keys())

    def _inject_deepstack_after_layer(l_idx: int, hidden_states: torch.Tensor, req: RequestState) -> torch.Tensor:
        if l_idx >= ds_layer_limit:
            return hidden_states
        for pfx in ("deepstack_img", "deepstack_vid"):
            st = req.consume_coindexed("llm", f"{pfx}_{l_idx}")
            if st is not None and st.slot_positions is not None:
                hidden_states = inject_coindexed_slots(hidden_states, st.slot_positions, st.tensor)
        return hidden_states

    patches.extend(mount_hf_decoder_sublayers(
        language_model, plan=plan, runtime=runtime, rope_seq_dim=1,
        rotate_single_fn=_rotate_interleaved_single, moe_returns_tuple=True,
    ))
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

    def _make_thinker_forward(orig_t_fwd: Callable[..., Any]) -> Callable[..., Any]:
        def _patched_thinker_forward(
            input_ids: torch.Tensor | None = None, input_features: torch.Tensor | None = None,
            pixel_values: torch.Tensor | None = None, pixel_values_videos: torch.Tensor | None = None,
            image_grid_thw: torch.Tensor | None = None, video_grid_thw: torch.Tensor | None = None,
            attention_mask: torch.Tensor | None = None, feature_attention_mask: torch.Tensor | None = None,
            audio_feature_lengths: torch.Tensor | None = None, position_ids: torch.Tensor | None = None,
            past_key_values: Any = None, inputs_embeds: torch.Tensor | None = None,
            rope_deltas: torch.Tensor | None = None, labels: torch.Tensor | None = None,
            use_cache: bool | None = None, output_router_logits: bool | None = None,
            output_attentions: bool | None = None, output_hidden_states: bool | None = None,
            return_dict: bool | None = None, use_audio_in_video: bool | None = None,
            cache_position: torch.Tensor | None = None, video_second_per_grid: torch.Tensor | None = None,
            logits_to_keep: int | torch.Tensor = 0, **kwargs: Any,
        ) -> Any:
            if runtime.is_disabled:
                return orig_t_fwd(
                    input_ids=input_ids, input_features=input_features, pixel_values=pixel_values,
                    pixel_values_videos=pixel_values_videos, image_grid_thw=image_grid_thw, video_grid_thw=video_grid_thw,
                    attention_mask=attention_mask, feature_attention_mask=feature_attention_mask,
                    audio_feature_lengths=audio_feature_lengths, position_ids=position_ids, past_key_values=past_key_values,
                    inputs_embeds=inputs_embeds, rope_deltas=rope_deltas, labels=labels, use_cache=use_cache,
                    output_router_logits=output_router_logits, output_attentions=output_attentions,
                    output_hidden_states=output_hidden_states, return_dict=return_dict,
                    use_audio_in_video=use_audio_in_video, cache_position=cache_position,
                    video_second_per_grid=video_second_per_grid, logits_to_keep=logits_to_keep, **kwargs,
                )
            for stale_k in ("cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k", "text_position_ids"):
                kwargs.pop(stale_k, None)
            if input_ids is None:
                raise ConfigValidationError("Mounted Qwen3-Omni-MoE Thinker requires `input_ids`.")
            bsz, raw_q_len = input_ids.shape
            dev = input_ids.device
            want_router = bool(getattr(text_cfg_obj, "output_router_logits", False) if output_router_logits is None else output_router_logits)

            do_cache = False if (getattr(language_model, "gradient_checkpointing", False) and thinker.training) else (
                language_model.config.use_cache if use_cache is None else use_cache
            )
            if do_cache:
                if past_key_values is None:
                    past_key_values = runtime.create_cache(raw_q_len=raw_q_len, hf_compatible=True)
                elif not isinstance(past_key_values, LayeredCache):
                    raise UnsupportedGenerationModeError(f"Expected LayeredCache, got {type(past_key_values).__name__}.")

            lc_ref = past_key_values if isinstance(past_key_values, LayeredCache) else None
            phase = runtime.resolve_forward_phase(training=thinker.training, cache=lc_ref)
            parsed_pad = parse_padded_attention_mask(attention_mask, batch_size=bsz, raw_q_len=raw_q_len, device=dev, phase=phase)
            q_valid_2d, _, _, has_pad = parsed_pad

            eos_raw = getattr(text_cfg_obj, "eos_token_id", getattr(thinker.config, "eos_token_id", None))
            stop_ids = tuple(int(x) for x in eos_raw) if isinstance(eos_raw, (list, tuple)) else ((int(eos_raw),) if eos_raw is not None else ())
            req_state = runtime.enter_forward(
                phase=phase, cache=lc_ref,
                raw_inputs={
                    "input_ids": input_ids, "attention_mask": attention_mask, "pixel_values": pixel_values,
                    "pixel_values_videos": pixel_values_videos, "image_grid_thw": image_grid_thw, "video_grid_thw": video_grid_thw,
                    "input_features": input_features, "feature_attention_mask": feature_attention_mask,
                    "audio_feature_lengths": audio_feature_lengths,
                    "image_token_id": getattr(thinker.config, "image_token_id", None),
                    "video_token_id": getattr(thinker.config, "video_token_id", None),
                    "audio_token_id": getattr(thinker.config, "audio_token_id", None),
                    "merge_unit": int(getattr(visual, "spatial_merge_unit", 4)),
                    "stop_token_ids": stop_ids,
                },
                embed_tokens_fn=thinker.get_input_embeddings(),
            )
            try:
                if want_router:
                    req_state.metadata["_collect_router_logits"] = True
                past_seen = past_key_values.get_seq_length() if isinstance(past_key_values, LayeredCache) else 0
                if cache_position is None:
                    if isinstance(past_key_values, LayeredCache) and past_key_values.mode == "static" and phase == "decode":
                        cache_position = past_key_values.get_logical_clock_tensor(dev) + torch.arange(raw_q_len, device=dev, dtype=torch.int64)
                    else:
                        cache_position = torch.arange(past_seen, past_seen + raw_q_len, device=dev, dtype=torch.int64)

                has_any_media = (
                    (pixel_values is not None and image_grid_thw is not None)
                    or (pixel_values_videos is not None and video_grid_thw is not None)
                    or (input_features is not None and (feature_attention_mask is not None or audio_feature_lengths is not None))
                )
                eff_pos_ids = position_ids
                if phase == "prefill" and past_seen > 0 and (has_any_media or has_pad):
                    eff_pos_ids = None
                elif eff_pos_ids is None and phase == "decode" and not has_any_media and isinstance(past_key_values, LayeredCache) and past_key_values.logical_clock > 0:
                    r_deltas = past_key_values.rope_deltas if past_key_values.rope_deltas is not None else thinker.rope_deltas
                    if r_deltas is None:
                        raise ConfigValidationError("Missing rope_deltas on Decode step.")
                    base_pos = torch.arange(raw_q_len, device=dev, dtype=r_deltas.dtype).view(1, 1, -1).expand(3, bsz, -1)
                    eff_pos_ids = base_pos + (cache_position[0].to(r_deltas.dtype) + r_deltas.to(dev)).view(1, bsz, 1)

                orig_shift_labels, sup_pred_mask = prepare_qwen_shift_labels(
                    labels, q_valid_2d, req_state=req_state, logits_to_keep=logits_to_keep, bsz=bsz, raw_q_len=raw_q_len, dev=dev
                )
                if inputs_embeds is None:
                    inputs_embeds = thinker.get_input_embeddings()(input_ids)

                lm_embeds, lm_mrope, lm_cpos = prepare_qwen3_omni_lm_inputs(
                    thinker=thinker, input_ids=input_ids, inputs_embeds=inputs_embeds, position_ids=eff_pos_ids,
                    cache_position=cache_position, pixel_values=pixel_values, image_grid_thw=image_grid_thw,
                    pixel_values_videos=pixel_values_videos, video_grid_thw=video_grid_thw,
                    input_features=input_features, feature_attention_mask=feature_attention_mask,
                    audio_feature_lengths=audio_feature_lengths, use_audio_in_video=bool(use_audio_in_video),
                    video_second_per_grid=video_second_per_grid, req_state=req_state, runtime=runtime,
                    touched_vis_layers=touched_vis_layers, touched_aud_layers=touched_aud_layers,
                    has_aud_token_prune=has_aud_token_prune, has_projector_hooks=has_projector_hooks,
                    has_projector_aud_hooks=has_projector_aud_hooks, supervised_pred_mask=sup_pred_mask,
                    parsed_pad=parsed_pad, rope_deltas_override=rope_deltas,
                )
                tm_outputs = language_model(
                    input_ids=None, position_ids=lm_mrope, attention_mask=None, past_key_values=past_key_values,
                    inputs_embeds=lm_embeds, use_cache=do_cache, output_attentions=output_attentions,
                    output_hidden_states=output_hidden_states, return_dict=True, cache_position=lm_cpos,
                    _omni_req=req_state, **kwargs,
                )
                logits, loss = finalize_qwen_causal_lm_step(
                    hidden_states=tm_outputs.last_hidden_state, lm_head=thinker.lm_head, loss_fn=thinker.loss_function,
                    vocab_size=text_cfg_obj.vocab_size, logits_to_keep=logits_to_keep,
                    req_state=req_state, runtime=runtime, src_domain="input_ids" if has_any_media else "llm",
                    phase=phase, bsz=bsz, raw_q_len=raw_q_len, labels=labels, orig_shift_labels=orig_shift_labels,
                    do_cache=do_cache, past_key_values=past_key_values, rope_deltas_owner=thinker, loss_kwargs=kwargs,
                )
                _, aux_loss, loss = finalize_qwen_moe_router_and_aux_loss(
                    req_state=req_state, text_cfg_obj=text_cfg_obj, want_router_logits=want_router,
                    load_balancing_loss_fn=getattr(omni3_mod, "load_balancing_loss_func", None),
                    labels=labels, loss=loss,
                )
                runtime.finish_forward(req_state, is_grad_enabled=torch.is_grad_enabled())
                if not (thinker.config.use_return_dict if return_dict is None else return_dict):
                    raw_tuple = tuple(v for v in (logits, tm_outputs.past_key_values, tm_outputs.hidden_states, tm_outputs.attentions) if v is not None)
                    return ((loss,) + raw_tuple) if loss is not None else raw_tuple
                return omni3_mod.Qwen3OmniMoeThinkerCausalLMOutputWithPast(
                    loss=loss, logits=logits, aux_loss=aux_loss, past_key_values=tm_outputs.past_key_values,
                    hidden_states=tm_outputs.hidden_states, attentions=tm_outputs.attentions, rope_deltas=thinker.rope_deltas,
                )
            except Exception:
                if isinstance(past_key_values, LayeredCache):
                    past_key_values.corrupted = True
                runtime.abort_forward(req_state)
                raise

        return _patched_thinker_forward

    def _sync_rope_deltas(pkv: Any) -> None:
        if pkv.rope_deltas is not None:
            thinker.rope_deltas = pkv.rope_deltas
        elif pkv.logical_clock == 0:
            thinker.rope_deltas = None

    patches.extend(
        build_qwen3_omni_feature_and_outer_patches(
            model=model, thinker=thinker, is_outer=is_outer, visual=visual, audio_tower=audio_tower,
            runtime=runtime, touched_vis_layers=touched_vis_layers, touched_aud_layers=touched_aud_layers,
            has_projector_hooks=has_projector_hooks, has_projector_aud_hooks=has_projector_aud_hooks,
            has_aud_token_prune=has_aud_token_prune, ds_layer_limit=ds_layer_limit,
        )
    )
    patches.append(PatchSpec(owner=thinker, attr="forward", make_fn=_make_thinker_forward))
    patches.append(make_hf_generate_patch(thinker, plan=plan, runtime=runtime, on_before_generate=_sync_rope_deltas))
    return patches


def install_decode_graph(model: nn.Module, plan: Any, runtime: Any) -> list[PatchSpec]:
    from transformers.models.qwen3_omni_moe import modeling_qwen3_omni_moe as omni3_mod
    from omnispeed.backbones._decode_graph import DecodeGraphRunner

    thinker, _ = _unwrap_thinker(model)
    apply_text_rope = omni3_mod.apply_rotary_pos_emb

    def _rotate_interleaved_single(a_mod: nn.Module, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        del a_mod
        return apply_text_rope(x, x, cos, sin)[0]

    cand = DecodeGraphRunner(language_model=thinker.model, plan=plan, runtime=runtime, rotate_single_fn=_rotate_interleaved_single)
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
    "unwrap_calibration_target",
]
