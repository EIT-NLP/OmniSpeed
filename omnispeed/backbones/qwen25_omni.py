# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""`Qwen2.5-Omni` (`Thinker` only) dual-entry backbone specification and runtime mounting.

Layer L2 (`omnispeed.backbones`): depends ONLY on `omnispeed.core`, `omnispeed.backbones.*`,
`torch`, and stdlib at module top-level (`transformers` imported lazily inside `install()`).
Supports outer `Qwen2_5OmniForConditionalGeneration` + inner `Thinker`, `< 0.1s` `talker/token2wav` deferral,
single pre-encoder 3D `TMRoPE`, 2s `[V_0, A_0, V_1, A_1]` span contraction, and `AudioEncoder` (`merge_unit=2`).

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
    add_swiglu_ffn_specs,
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
    SiteSpec,
    TowerSpec,
    UnsupportedGenerationModeError,
)

SUPPORTED_TRANSFORMERS = ">=4.57,<4.58"


def build_spec(config: Mapping[str, Any]) -> ModelSpec:
    """Construct `Qwen2.5-Omni` (`Thinker`) `ModelSpec` purely from `config.json` (<1ms)."""
    model_type = str(config.get("model_type", "qwen2_5_omni"))
    is_outer_cfg = "thinker_config" in config and config["thinker_config"] is not None
    thinker_cfg = config["thinker_config"] if is_outer_cfg else config
    text_cfg = thinker_cfg.get("text_config") or thinker_cfg
    vis_cfg = thinker_cfg.get("vision_config") or {}
    aud_cfg = thinker_cfg.get("audio_config") or {}
    raw_archs = config.get("architectures")
    archs = tuple(str(a) for a in raw_archs if a) if isinstance(raw_archs, (list, tuple)) else ()

    sites: dict[str, SiteSpec] = {}
    projections: dict[str, ProjectionAxisSpec] = {}

    vis_depth = int(vis_cfg.get("depth", 32))
    vis_hidden = int(vis_cfg.get("hidden_size", 1280))
    vis_inter = int(vis_cfg.get("intermediate_size", 3420))
    vis_heads = int(vis_cfg.get("num_heads", 16))
    vis_head_dim = vis_hidden // vis_heads
    vis_merge_unit = int(vis_cfg.get("spatial_merge_size", 2)) ** 2
    fullatt_indexes = tuple(int(x) for x in vis_cfg.get("fullatt_block_indexes", (7, 15, 23, 31)))
    fullatt_set = frozenset(fullatt_indexes)
    add_encoder_layer_specs(
        sites, projections, component="vision", depth=vis_depth, merge_unit=vis_merge_unit,
        num_heads=vis_heads, head_dim=vis_head_dim, inter_size=vis_inter,
        qkv_names=("q", "k", "v"), out_proj_name="proj", ffn_kind="swiglu",
        tag_fn=lambda i: frozenset({"full_attn"} if i in fullatt_set else {"window_attn"}),
    )
    sites["projector"] = SiteSpec("projector", "projector", None, "projector", "stateless", 1, ("pre", "post"))
    add_2layer_mlp_specs(projections, "projector", vis_hidden * vis_merge_unit, up_name="fc1", down_name="fc2")

    aud_depth = int(aud_cfg.get("encoder_layers", aud_cfg.get("num_hidden_layers", 32)))
    aud_hidden = int(aud_cfg.get("d_model", 1280))
    aud_heads = int(aud_cfg.get("encoder_attention_heads", 20))
    aud_head_dim = aud_hidden // aud_heads
    aud_inter = int(aud_cfg.get("encoder_ffn_dim", 5120))
    aud_out_dim = int(aud_cfg.get("output_dim", text_cfg["hidden_size"]))
    aud_merge_unit = 2
    add_encoder_layer_specs(
        sites, projections, component="audio", depth=aud_depth, merge_unit=aud_merge_unit,
        num_heads=aud_heads, head_dim=aud_head_dim, inter_size=aud_inter,
        qkv_names=("q_proj", "k_proj", "v_proj"), out_proj_name="out_proj", ffn_kind="mlp2",
    )
    sites["projector_audio"] = SiteSpec("projector_audio", "projector_audio", None, "projector", "stateless", 1, ("pre", "post"))
    projections["projector_audio.proj"] = ProjectionAxisSpec("channel", 0, aud_out_dim, 1)

    num_llm_layers = int(text_cfg["num_hidden_layers"])
    llm_heads = int(text_cfg["num_attention_heads"])
    llm_kv_heads = int(text_cfg.get("num_key_value_heads", llm_heads))
    llm_head_dim = int(text_cfg.get("head_dim", int(text_cfg["hidden_size"]) // llm_heads))
    llm_inter = int(text_cfg["intermediate_size"])
    add_decoder_layer_specs(
        sites, projections, num_layers=num_llm_layers, num_heads=llm_heads,
        num_kv_heads=llm_kv_heads, head_dim=llm_head_dim, inter_size=llm_inter,
    )
    fusion_groups = build_decoder_fusion_groups(
        num_llm_layers, layer_prefix="thinker.model.layers" if is_outer_cfg else "model.layers",
        num_heads=llm_heads, num_kv_heads=llm_kv_heads, head_dim=llm_head_dim, inter_size=llm_inter,
    )
    return ModelSpec(
        model_type=model_type,
        components={
            "vision": ComponentSpec("vision", vis_depth, 0, (("fullatt_block_indexes", fullatt_indexes), ("merge_unit", vis_merge_unit), ("hidden_size", vis_hidden), ("num_heads", vis_heads), ("head_dim", vis_head_dim), ("inter_size", vis_inter), ("attn_window_tokens", 64)), is_frontend=True, stream_group="vision_pipe", stream_order=0, ffn_is_gated=True),
            "projector": ComponentSpec("projector", 1, 0, (("in_dim", vis_hidden * vis_merge_unit), ("out_dim", int(text_cfg["hidden_size"]))), is_frontend=True, stream_group="vision_pipe", stream_order=1),
            "audio": ComponentSpec("audio", aud_depth, 0, (("merge_unit", aud_merge_unit), ("hidden_size", aud_hidden), ("num_heads", aud_heads), ("head_dim", aud_head_dim), ("inter_size", aud_inter)), is_frontend=True, stream_group="audio_pipe", stream_order=0, ffn_is_gated=False),
            "projector_audio": ComponentSpec("projector_audio", 1, 0, (("in_dim", aud_hidden), ("out_dim", aud_out_dim)), is_frontend=True, stream_group="audio_pipe", stream_order=1),
            "llm": ComponentSpec("llm", num_llm_layers, rope_seq_dim=2, metadata=(("vocab_size", int(text_cfg.get("vocab_size") or config.get("vocab_size") or 0)),), position_id_dims=3, decoder_returns_tuple=True),
        },
        sites=sites, projections=projections, layer_state_types=("token_kv_cache",) * num_llm_layers,
        fusion_groups=fusion_groups, supported_transformers=SUPPORTED_TRANSFORMERS,
        deferred_components=frozenset({"talker", "token2wav"}), architectures=archs,
        towers=(
            TowerSpec("vision", "vision", "projector", ("vision", "video"), align_group="av_2s"),
            TowerSpec("audio", "audio", "projector_audio", ("audio",), align_group="av_2s"),
        ),
    )


_VIS_EXTRACTORS = (("attn.q", "attn.q"), ("attn.k", "attn.k"), ("attn.v", "attn.v"), ("attn.proj", "attn.proj"), ("ffn.gate_proj", "mlp.gate_proj"), ("ffn.up_proj", "mlp.up_proj"), ("ffn.down_proj", "mlp.down_proj"))
_AUD_EXTRACTORS = (("attn.q_proj", "self_attn.q_proj"), ("attn.k_proj", "self_attn.k_proj"), ("attn.v_proj", "self_attn.v_proj"), ("attn.out_proj", "self_attn.out_proj"), ("ffn.up_proj", "fc1"), ("ffn.down_proj", "fc2"))
_LLM_EXTRACTORS = (("attn.q_proj", "self_attn.q_proj"), ("attn.k_proj", "self_attn.k_proj"), ("attn.v_proj", "self_attn.v_proj"), ("attn.o_proj", "self_attn.o_proj"), ("ffn.gate_proj", "mlp.gate_proj"), ("ffn.up_proj", "mlp.up_proj"), ("ffn.down_proj", "mlp.down_proj"))


def _unwrap_thinker(model: nn.Module) -> tuple[nn.Module, bool]:
    thinker = getattr(model, "thinker", None)
    return (thinker, True) if isinstance(thinker, nn.Module) else (model, False)


def unwrap_calibration_target(model: nn.Module) -> nn.Module:
    return _unwrap_thinker(model)[0]


def register_projections(model: nn.Module, spec: ModelSpec) -> dict[str, ManagedProjection]:
    thinker, _ = _unwrap_thinker(model)
    projs: dict[str, ManagedProjection] = {}
    vis = getattr(thinker, "visual", None)
    aud = getattr(thinker, "audio_tower", None)
    bind_layer_projections(spec, "vision", getattr(vis, "blocks", None) or (), _VIS_EXTRACTORS, out=projs)
    bind_projector_mlp(spec, projs, "projector", getattr(vis, "merger", None))
    bind_layer_projections(spec, "audio", getattr(aud, "layers", None) or (), _AUD_EXTRACTORS, out=projs)
    aud_proj = getattr(aud, "proj", None)
    if isinstance(aud_proj, nn.Module) and "projector_audio.proj" in spec.projections:
        projs["projector_audio.proj"] = ManagedProjection("projector_audio.proj", aud_proj, {"channel": spec.projections["projector_audio.proj"]})
    return bind_layer_projections(spec, "llm", getattr(getattr(thinker, "model", None), "layers", None) or (), _LLM_EXTRACTORS, out=projs)


def locate_module(model: nn.Module, spec: ModelSpec, site: str, role: str = "site") -> nn.Module:
    thinker, _ = _unwrap_thinker(model)
    vis, aud, lm = getattr(thinker, "visual", None), getattr(thinker, "audio_tower", None), getattr(thinker, "model", None)
    return locate_backbone_module(
        spec, site, role,
        layer_lists={"llm": getattr(lm, "layers", None), "vision": getattr(vis, "blocks", None), "audio": getattr(aud, "layers", None)},
        heads={"projector": getattr(vis, "merger", None), "projector_audio": getattr(aud, "proj", None)},
    )


def get_readout(model: nn.Module, spec: ModelSpec) -> Any:
    del spec
    thinker, _ = _unwrap_thinker(model)
    return build_readout_spec(thinker.model.norm, thinker.lm_head, thinker.config.get_text_config().vocab_size)


def prepare_lm_inputs(**kwargs: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from omnispeed.backbones._omni_mm import prepare_omni_lm_inputs

    return prepare_omni_lm_inputs(**kwargs)


def install(model: nn.Module, plan: Any, runtime: Any) -> list[PatchSpec]:
    """Mount transactional `PatchSpec` list on `Qwen2_5OmniForConditionalGeneration` or `Thinker`."""
    import transformers
    from transformers.models.qwen2_5_omni import modeling_qwen2_5_omni as omni_mod

    from omnispeed.backbones._hf_decoder_mount import make_hf_keep_kv_block_runner, mount_hf_decoder_sublayers
    from omnispeed.backbones._hf_sublayers import make_packed_vis_fa2_attn_patches, mount_packed_vis_blocks
    from omnispeed.backbones._omni_audio import (
        encode_omni_audio_tower,
        extract_host_audio_feature_lengths,
        make_omni_audio_attn_patches,
        mount_omni_audio_layers,
        prepare_omni_audio_meta,
    )
    from omnispeed.backbones._omni_mm import prepare_omni_lm_inputs
    from omnispeed.backbones._qwen25_vl_batch import encode_qwen25_media_tower, prepare_vision_entry_meta, sync_qwen25_vis_block
    from omnispeed.backbones._qwen_mm_common import finalize_qwen_causal_lm_step, prepare_qwen_shift_labels

    ver_parts = tuple(int(p) for p in transformers.__version__.split(".")[:2] if p.isdigit())
    if ver_parts < (4, 57) or ver_parts >= (4, 58):
        raise ConfigValidationError(f"Qwen2.5-Omni adapter requires transformers {SUPPORTED_TRANSFORMERS}, got {transformers.__version__}.")

    thinker, is_outer = _unwrap_thinker(model)
    visual, audio_tower, language_model = thinker.visual, thinker.audio_tower, thinker.model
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

    rotate_half_vis = omni_mod.rotate_half

    def apply_vis_rope(
        q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        c, s = cos.unsqueeze(-2).float(), sin.unsqueeze(-2).float()
        qf, kf = q.float(), k.float()
        return (qf * c + rotate_half_vis(qf) * s).to(q.dtype), (kf * c + rotate_half_vis(kf) * s).to(k.dtype)

    if getattr(visual.config, "_attn_implementation", None) == "flash_attention_2":
        patches.extend(make_packed_vis_fa2_attn_patches(visual, runtime=runtime, fa2_vis_fn=omni_mod.ALL_ATTENTION_FUNCTIONS["flash_attention_2"], apply_vis_rope=apply_vis_rope))
    patches.extend(mount_packed_vis_blocks(
        visual, touched_vis_layers=touched_vis_layers, static_vis_skips=static_vis_skips,
        vis_fullatt_set=set(int(x) for x in visual.fullatt_block_indexes), plan=plan, runtime=runtime,
        apply_vis_rope=apply_vis_rope, sync_vis_state_fn=sync_qwen25_vis_block,
    ))
    patches.extend(make_omni_audio_attn_patches(audio_tower, runtime=runtime, eager_attn_fn=omni_mod.eager_attention_forward, all_attn_fns=omni_mod.ALL_ATTENTION_FUNCTIONS))
    patches.extend(mount_omni_audio_layers(audio_tower, touched_audio_layers=touched_aud_layers, static_audio_skips=static_aud_skips, plan=plan, runtime=runtime))

    apply_mrope = omni_mod.apply_multimodal_rotary_pos_emb

    def _rotate_3d_mrope_single(a_mod: nn.Module, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        return apply_mrope(x, x, cos, sin, a_mod.rope_scaling["mrope_section"])[0]

    def _recompute_3d_mrope(h_sub: torch.Tensor, cur_map: ModalityMap) -> tuple[torch.Tensor, torch.Tensor]:
        bsz_now = int(h_sub.shape[0])
        return language_model.rotary_emb(h_sub, cur_map.native_coords.to(h_sub.device).view(3, bsz_now, cur_map.num_tokens // bsz_now))

    def _norm_mrope_pos(position_ids: torch.Tensor | None, cache_position: torch.Tensor, bsz: int) -> torch.Tensor:
        if position_ids is None:
            return cache_position.view(1, 1, -1).expand(3, bsz, -1)
        if position_ids.ndim == 2:
            return position_ids[None, ...].expand(3, bsz, -1)
        return position_ids[1:] if (position_ids.ndim == 3 and position_ids.shape[0] == 4) else position_ids

    patches.extend(mount_hf_decoder_sublayers(language_model, plan=plan, runtime=runtime, rope_seq_dim=2, rotate_single_fn=_rotate_3d_mrope_single))
    patches.extend(mount_decoder_layers(
        language_model.layers, touched_layers=touched_llm_layers, static_skips=static_llm_skips,
        plan=plan, runtime=runtime, rope_seq_dim=2, recompute_rope_fn=_recompute_3d_mrope,
        attn_impl_getter=lambda: getattr(language_model.config, "_attn_implementation", "eager"),
        sliding_window_fn=lambda dec: getattr(language_model.config, "sliding_window", None) if getattr(dec, "attention_type", "full_attention") == "sliding_attention" else None,
        keep_kv_runner_fn=lambda idx, dec: make_hf_keep_kv_block_runner(
            dec, layer_idx=idx, language_model=language_model, runtime=runtime, rope_seq_dim=2, rotate_single_fn=_rotate_3d_mrope_single,
        ),
    ))
    patches.append(make_hf_text_model_forward_patch(
        language_model, runtime=runtime, touched_llm_layers=touched_llm_layers,
        static_llm_skips=static_llm_skips, recompute_rope_fn=_recompute_3d_mrope, normalize_pos_ids_fn=_norm_mrope_pos,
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
            use_cache: bool | None = None, output_attentions: bool | None = None,
            output_hidden_states: bool | None = None, return_dict: bool | None = None,
            use_audio_in_video: bool | None = None, cache_position: torch.Tensor | None = None,
            video_second_per_grid: torch.Tensor | None = None, logits_to_keep: int | torch.Tensor = 0, **kwargs: Any,
        ) -> Any:
            if runtime.is_disabled:
                return orig_t_fwd(
                    input_ids=input_ids, input_features=input_features, pixel_values=pixel_values,
                    pixel_values_videos=pixel_values_videos, image_grid_thw=image_grid_thw, video_grid_thw=video_grid_thw,
                    attention_mask=attention_mask, feature_attention_mask=feature_attention_mask,
                    audio_feature_lengths=audio_feature_lengths, position_ids=position_ids, past_key_values=past_key_values,
                    inputs_embeds=inputs_embeds, rope_deltas=rope_deltas, labels=labels, use_cache=use_cache,
                    output_attentions=output_attentions, output_hidden_states=output_hidden_states, return_dict=return_dict,
                    use_audio_in_video=use_audio_in_video, cache_position=cache_position, video_second_per_grid=video_second_per_grid, **kwargs,
                )
            for stale_k in ("cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k", "text_position_ids"):
                kwargs.pop(stale_k, None)
            if input_ids is None:
                raise ConfigValidationError("Mounted Qwen2.5-Omni Thinker requires `input_ids`.")
            bsz, raw_q_len = input_ids.shape
            dev = input_ids.device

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

            eos_raw = getattr(thinker.config, "eos_token_id", None)
            stop_ids = tuple(int(x) for x in eos_raw) if isinstance(eos_raw, (list, tuple)) else ((int(eos_raw),) if eos_raw is not None else ())
            req_state = runtime.enter_forward(
                phase=phase, cache=lc_ref,
                raw_inputs={
                    "input_ids": input_ids, "attention_mask": attention_mask, "pixel_values": pixel_values,
                    "pixel_values_videos": pixel_values_videos, "image_grid_thw": image_grid_thw, "video_grid_thw": video_grid_thw,
                    "input_features": input_features, "feature_attention_mask": feature_attention_mask,
                    "audio_feature_lengths": audio_feature_lengths,
                    "image_token_id": getattr(thinker.config, "image_token_index", getattr(thinker.config, "image_token_id", None)),
                    "video_token_id": getattr(thinker.config, "video_token_index", getattr(thinker.config, "video_token_id", None)),
                    "audio_token_id": getattr(thinker.config, "audio_token_index", getattr(thinker.config, "audio_token_id", None)),
                    "merge_unit": int(getattr(visual, "spatial_merge_unit", 4)),
                    "stop_token_ids": stop_ids,
                },
                embed_tokens_fn=thinker.get_input_embeddings(),
            )
            try:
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
                    base_pos = torch.arange(raw_q_len, device=dev, dtype=torch.int64).view(1, 1, -1).expand(3, bsz, -1)
                    eff_pos_ids = base_pos + (cache_position[0] + r_deltas.to(dev)).to(dev).view(1, bsz, 1)

                orig_shift_labels, sup_pred_mask = prepare_qwen_shift_labels(
                    labels, q_valid_2d, req_state=req_state, logits_to_keep=logits_to_keep, bsz=bsz, raw_q_len=raw_q_len, dev=dev
                )
                if inputs_embeds is None:
                    inputs_embeds = thinker.get_input_embeddings()(input_ids)

                lm_embeds, lm_mrope, lm_cpos = prepare_omni_lm_inputs(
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
                    vocab_size=thinker.config.get_text_config().vocab_size, logits_to_keep=logits_to_keep,
                    req_state=req_state, runtime=runtime, src_domain="input_ids" if has_any_media else "llm",
                    phase=phase, bsz=bsz, raw_q_len=raw_q_len, labels=labels, orig_shift_labels=orig_shift_labels,
                    do_cache=do_cache, past_key_values=past_key_values, rope_deltas_owner=thinker, loss_kwargs=kwargs,
                )
                runtime.finish_forward(req_state, is_grad_enabled=torch.is_grad_enabled())
                if not (thinker.config.use_return_dict if return_dict is None else return_dict):
                    raw_tuple = tuple(v for v in (logits, tm_outputs.past_key_values, tm_outputs.hidden_states, tm_outputs.attentions) if v is not None)
                    return ((loss,) + raw_tuple) if loss is not None else raw_tuple
                return omni_mod.Qwen2_5OmniThinkerCausalLMOutputWithPast(
                    loss=loss, logits=logits, past_key_values=tm_outputs.past_key_values,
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

    def _make_vis_feat_patch(vis_dom: str, proj_dom: str, mod_enum: Modality) -> Callable[[Callable[..., Any]], Callable[..., Any]]:
        def _builder(orig_fn: Callable[..., Any]) -> Callable[..., Any]:
            def _patched_vis_feat(pv: torch.Tensor, grid_thw: torch.Tensor | None = None) -> torch.Tensor:
                if runtime.is_disabled or grid_thw is None:
                    return orig_fn(pv, grid_thw)
                dev = pv.device
                meta = prepare_vision_entry_meta(visual, grid_thw, dev)
                req = runtime.enter_forward(phase="prefill", cache=None, raw_inputs={"pixel_values": pv, "grid_thw": grid_thw})
                try:
                    proj_h, _ = encode_qwen25_media_tower(
                        visual=visual, pixel_values=pv, rotary_pos_emb_raw=visual.rot_pos_emb(grid_thw), meta=meta,
                        vis_mrope_groups=torch.zeros((3, meta.total_groups), dtype=torch.int64, device=dev),
                        req_state=req, runtime=runtime, touched_vis_layers=touched_vis_layers,
                        has_projector_hooks=has_projector_hooks, vis_domain=vis_dom, proj_domain=proj_dom, mod_enum=mod_enum,
                    )
                    runtime.finish_forward(req, is_grad_enabled=torch.is_grad_enabled())
                    return proj_h
                except Exception:
                    runtime.abort_forward(req)
                    raise

            return _patched_vis_feat

        return _builder

    def _make_aud_feat_patch(orig_fn: Callable[..., Any]) -> Callable[..., Any]:
        def _patched_aud_feat(
            input_features: torch.Tensor, feature_attention_mask: torch.Tensor | None = None, audio_feature_lengths: torch.Tensor | None = None
        ) -> torch.Tensor:
            if runtime.is_disabled or (feature_attention_mask is None and audio_feature_lengths is None):
                return orig_fn(input_features, feature_attention_mask=feature_attention_mask, audio_feature_lengths=audio_feature_lengths)
            dev = input_features.device
            fl_host = extract_host_audio_feature_lengths(feature_attention_mask, audio_feature_lengths)
            tok_pc = int(getattr(thinker.config, "position_id_per_seconds", 25)) * int(getattr(thinker.config, "seconds_per_chunk", 2))
            meta = prepare_omni_audio_meta(audio_tower, fl_host, dev, tokens_per_chunk=tok_pc, drop_odd_tail_in_tower=has_aud_token_prune)
            req = runtime.enter_forward(phase="prefill", cache=None, raw_inputs={"input_features": input_features})
            try:
                proj_h, _ = encode_omni_audio_tower(
                    audio_tower=audio_tower, input_features=input_features, meta=meta,
                    aud_mrope_groups=torch.zeros((3, meta.total_groups), dtype=torch.int64, device=dev),
                    req_state=req, runtime=runtime, touched_audio_layers=touched_aud_layers,
                    has_audio_token_prune=has_aud_token_prune, has_projector_audio_hooks=has_projector_aud_hooks, batch_size=1,
                )
                runtime.finish_forward(req, is_grad_enabled=torch.is_grad_enabled())
                return proj_h
            except Exception:
                runtime.abort_forward(req)
                raise

        return _patched_aud_feat

    patches.append(PatchSpec(owner=thinker, attr="get_image_features", make_fn=_make_vis_feat_patch("vision_image", "projector", Modality.VISION)))
    if hasattr(thinker, "get_video_features"):
        patches.append(PatchSpec(owner=thinker, attr="get_video_features", make_fn=_make_vis_feat_patch("vision_video", "projector_video", Modality.VIDEO)))
    patches.append(PatchSpec(owner=thinker, attr="get_audio_features", make_fn=_make_aud_feat_patch))
    patches.append(PatchSpec(owner=thinker, attr="forward", make_fn=_make_thinker_forward))
    patches.append(make_hf_generate_patch(thinker, plan=plan, runtime=runtime, on_before_generate=_sync_rope_deltas))

    if is_outer:
        def _make_outer_fwd(orig_outer_fwd: Callable[..., Any]) -> Callable[..., Any]:
            def _outer_forward(*args: Any, **kwargs: Any) -> Any:
                return orig_outer_fwd(*args, **kwargs) if runtime.is_disabled else thinker(*args, **kwargs)

            return _outer_forward

        def _make_outer_gen(orig_outer_gen: Callable[..., Any]) -> Callable[..., Any]:
            def _outer_generate(*args: Any, return_audio: bool | None = None, **kwargs: Any) -> Any:
                if runtime.is_disabled:
                    return orig_outer_gen(*args, return_audio=return_audio, **kwargs)
                if return_audio is True:
                    raise UnsupportedGenerationModeError(
                        "Qwen2.5-Omni talker / token2wav audio generation (return_audio=True) is deferred in OmniSpeed v1.0 "
                        "in OmniSpeed v1.0; pass return_audio=False for Thinker text generation."
                    )
                return thinker.generate(*args, **kwargs) if not getattr(model, "speaker_map", None) else orig_outer_gen(*args, return_audio=False, **kwargs)

            return _outer_generate

        patches.append(PatchSpec(owner=model, attr="forward", make_fn=_make_outer_fwd))
        patches.append(PatchSpec(owner=model, attr="generate", make_fn=_make_outer_gen))

    return patches


def install_decode_graph(model: nn.Module, plan: Any, runtime: Any) -> list[PatchSpec]:
    """Stage-60 hook mounting persistent 128-token bucketed `DecodeGraphRunner` onto `runtime`."""
    from transformers.models.qwen2_5_omni import modeling_qwen2_5_omni as omni_mod
    from omnispeed.backbones._decode_graph import DecodeGraphRunner

    thinker, _ = _unwrap_thinker(model)
    apply_mrope = omni_mod.apply_multimodal_rotary_pos_emb

    def _rotate_3d_mrope_single(a_mod: nn.Module, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        return apply_mrope(x, x, cos, sin, a_mod.rope_scaling["mrope_section"])[0]

    cand = DecodeGraphRunner(language_model=thinker.model, plan=plan, runtime=runtime, rotate_single_fn=_rotate_3d_mrope_single)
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
