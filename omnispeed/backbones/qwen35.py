# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""`Qwen3.5 / Qwen3.8` (`3:1 GatedDeltaNet` VL) and `Qwen3-Next` hybrid backbone adapter.

Layer L2 (`omnispeed.backbones`): depends ONLY on `omnispeed.core`, `omnispeed.backbones.*`,
`torch`, and stdlib at top-level (`transformers` imported lazily inside `install()`).
Supports:
- `1:G` (`G in {1, 2, 3}`) `state_group` modal-bucket zero-flush `Skip` on `GatedDeltaNet` layers;
- Gated full-attention (`q_proj -> [query, gate]`, `q_norm / k_norm` `(1+w)` `RMSNorm`, `partial_rotary_factor=0.25`);
- Interleaved 3D `M-RoPE` (`position_id_dims=3`, `rope_seq_dim=1`) and bare `Tensor` decoder-layer returns;
- `W4G128` quantization (auto-covering `in_proj_qkv / in_proj_z / out_proj`, exempting `in_proj_a / in_proj_b`);
- Hybrid `128-bucket` `DecodeGraphRunner` (75% KV VRAM savings + `(conv_pool, rec_pool)` snapshot-restore);
- `mtp.*` `SidePathSpec(kind='co_indexed_linear')` (`active_by_default=False` unless `enable_mtp=True`).

Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from typing import Any, Callable, Mapping

import torch
from torch import nn
from torch.nn import functional as F

from omnispeed.backbones._qwen_mm_common import prepare_qwen_shift_labels
from omnispeed.backbones.projection import FusionGroupSpec, add_2layer_mlp_specs, bind_projector_mlp
from omnispeed.backbones.spec import (
    ManagedProjection,
    ModelSpec,
    add_encoder_layer_specs,
    add_swiglu_ffn_specs,
    bind_layer_projections,
    build_readout_spec,
    locate_backbone_module,
    make_hf_generate_patch,
    make_hf_text_model_forward_patch,
    mount_decoder_layers,
    parse_padded_attention_mask,
    slice_hidden_for_logits,
)
from omnispeed.core.layout import Modality, ModalityMap
from omnispeed.core.state import LayeredCache, RequestState
from omnispeed.core.types import (
    AxisSegment,
    ComponentSpec,
    ConfigValidationError,
    LayerAttnSchema,
    LayerStateKind,
    PatchSpec,
    ProjectionAxisSpec,
    RecurrentStateSpec,
    SidePathSpec,
    SiteSpec,
    TowerSpec,
    UnsupportedGenerationModeError,
)

SUPPORTED_TRANSFORMERS = ">=4.57"


def build_spec(config: Mapping[str, Any]) -> ModelSpec:
    """Construct `Qwen3.5 / Qwen3.8 / Qwen3-Next` `ModelSpec` purely from `config.json` (<1ms)."""
    model_type = str(config.get("model_type", "qwen3_5"))
    is_two_matrix_next = model_type == "qwen3_next"
    has_vision = "vision_config" in config and config["vision_config"] is not None
    text_cfg = config.get("text_config") or config
    vis_cfg = config.get("vision_config") or {}
    raw_archs = config.get("architectures")
    archs = tuple(str(a) for a in raw_archs if a) if isinstance(raw_archs, (list, tuple)) else ()

    sites: dict[str, SiteSpec] = {}
    projections: dict[str, ProjectionAxisSpec] = {}
    components: dict[str, ComponentSpec] = {}

    if has_vision:
        vis_depth = int(vis_cfg.get("depth", 12))
        vis_hidden = int(vis_cfg.get("hidden_size", 768))
        vis_inter = int(vis_cfg.get("intermediate_size", 3072))
        vis_heads = int(vis_cfg.get("num_heads", 12))
        vis_head_dim = vis_hidden // vis_heads
        merge_unit = int(vis_cfg.get("spatial_merge_size", 2)) ** 2
        add_encoder_layer_specs(
            sites, projections, component="vision", depth=vis_depth, merge_unit=merge_unit,
            num_heads=vis_heads, head_dim=vis_head_dim, inter_size=vis_inter,
            qkv_fused_name="qkv", out_proj_name="proj", ffn_kind="mlp2",
        )
        sites["projector"] = SiteSpec("projector", "projector", None, "projector", "stateless", 1, ("pre", "post"))
        add_2layer_mlp_specs(projections, "projector", vis_hidden * merge_unit, up_name="fc1", down_name="fc2")
        components["vision"] = ComponentSpec("vision", vis_depth, 0, (("merge_unit", merge_unit), ("hidden_size", vis_hidden), ("num_heads", vis_heads), ("head_dim", vis_head_dim), ("inter_size", vis_inter)), is_frontend=True, stream_group="vision_pipe", stream_order=0, ffn_is_gated=False)
        components["projector"] = ComponentSpec("projector", 1, 0, (("in_dim", vis_hidden * merge_unit), ("out_dim", int(text_cfg["hidden_size"]))), is_frontend=True, stream_group="vision_pipe", stream_order=1)

    num_llm_layers = int(text_cfg["num_hidden_layers"])
    llm_heads = int(text_cfg["num_attention_heads"])
    llm_kv_heads = int(text_cfg.get("num_key_value_heads", llm_heads))
    llm_head_dim = int(text_cfg.get("head_dim", int(text_cfg["hidden_size"]) // llm_heads))
    llm_inter = int(text_cfg["intermediate_size"])
    r_params = text_cfg.get("rope_parameters") or text_cfg.get("rope_scaling") or {}
    prf = float(text_cfg.get("partial_rotary_factor", r_params.get("partial_rotary_factor", 0.25)))
    rot_dim = int(round(llm_head_dim * prf))

    interval = int(text_cfg.get("full_attention_interval", 4))
    raw_ltypes = text_cfg.get("layer_types")
    layer_types = (
        [str(x) for x in raw_ltypes]
        if isinstance(raw_ltypes, (list, tuple)) and len(raw_ltypes) == num_llm_layers
        else ["full_attention" if (i + 1) % interval == 0 else "linear_attention" for i in range(num_llm_layers)]
    )

    num_sg = int(text_cfg.get("linear_num_key_heads", 16))
    num_v = int(text_cfg.get("linear_num_value_heads", num_sg))
    g_ratio = num_v // num_sg
    dk = int(text_cfg.get("linear_key_head_dim", 128))
    dv = int(text_cfg.get("linear_value_head_dim", 128))
    conv_k = int(text_cfg.get("linear_conv_kernel_dim", 4))
    conv_dim = 2 * num_sg * dk + num_v * dv

    state_types: list[LayerStateKind] = []
    layer_schemas: list[LayerAttnSchema] = []
    rec_specs: dict[int, RecurrentStateSpec] = {}
    fusion_groups: list[FusionGroupSpec] = []
    layer_pfx = "model.language_model.layers" if has_vision else "model.layers"

    qkv_segs = (
        AxisSegment("q", 0, dk, dk),
        AxisSegment("k", num_sg * dk, dk, dk),
        AxisSegment("v", 2 * num_sg * dk, g_ratio * dv, g_ratio * dv),
    )
    gated_q_segs = (
        AxisSegment("q", 0, 2 * llm_head_dim, llm_head_dim),
        AxisSegment("gate", llm_head_dim, 2 * llm_head_dim, llm_head_dim),
    )

    for i, lt in enumerate(layer_types):
        p = f"llm.layer.{i}"
        l_attr = f"{layer_pfx}.{i}"
        if lt == "linear_attention":
            st: LayerStateKind = "recurrent_conv_state"
            state_types.append(st)
            rec_specs[i] = RecurrentStateSpec(
                conv_dim=conv_dim, conv_kernel=conv_k,
                num_state_groups=num_sg, heads_per_group=g_ratio,
                k_head_dim=dk, v_head_dim=dv,
            )
            layer_schemas.append(
                LayerAttnSchema(
                    layer_idx=i, state_kind="recurrent_conv_state", head_dim=dk,
                    num_heads=num_v, num_kv_heads=num_sg, head_v_dim=dv, rotary_dim=0,
                    rms_norm_zero_centered=True, conv_kernel_size=conv_k,
                    linear_proj_layout=("fused_2" if is_two_matrix_next else "split_4"),
                )
            )
            sites[f"{p}.block"] = SiteSpec(f"{p}.block", "llm", i, "block", st, 1, ("pre", "post"), frozenset({"linear_attn"}))
            sites[f"{p}.post_attn"] = SiteSpec(f"{p}.post_attn", "llm", i, "post_attn", "stateless", 1, ("post",), frozenset({"linear_attn"}))
            sites[f"{p}.attn"] = SiteSpec(f"{p}.attn", "llm", i, "attn", st, 1, (), frozenset({"linear_attn"}))
            sites[f"{p}.ffn"] = SiteSpec(f"{p}.ffn", "llm", i, "ffn", "stateless", 1, ())
            if is_two_matrix_next:
                projections[f"{p}.attn.in_proj_qkvz"] = ProjectionAxisSpec(
                    "state_group", 0, num_sg, 2 * dk + 2 * g_ratio * dv, quantizable=True
                )
                projections[f"{p}.attn.in_proj_ba"] = ProjectionAxisSpec(
                    "state_group", 0, num_sg, 2 * g_ratio, quantizable=False, role="gate"
                )
                projections[f"{p}.attn.conv1d"] = ProjectionAxisSpec(
                    "state_group", 0, num_sg, 2 * dk + g_ratio * dv, segments=qkv_segs, quantizable=False, role="conv"
                )
            else:
                projections[f"{p}.attn.in_proj_qkv"] = ProjectionAxisSpec(
                    "state_group", 0, num_sg, 2 * dk + g_ratio * dv, segments=qkv_segs, quantizable=True
                )
                projections[f"{p}.attn.conv1d"] = ProjectionAxisSpec(
                    "state_group", 0, num_sg, 2 * dk + g_ratio * dv, segments=qkv_segs, quantizable=False, role="conv"
                )
                projections[f"{p}.attn.in_proj_z"] = ProjectionAxisSpec(
                    "state_group", 0, num_sg, g_ratio * dv, quantizable=True
                )
                projections[f"{p}.attn.in_proj_a"] = ProjectionAxisSpec(
                    "state_group", 0, num_sg, g_ratio, quantizable=False, role="gate"
                )
                projections[f"{p}.attn.in_proj_b"] = ProjectionAxisSpec(
                    "state_group", 0, num_sg, g_ratio, quantizable=False, role="gate"
                )
                fusion_groups.append(
                    FusionGroupSpec(
                        group_name=f"{p}.attn.qkvz",
                        parent_attr_path=f"{l_attr}.linear_attn",
                        fused_attr_name="qkvz_proj",
                        member_Projection_keys=(f"{p}.attn.in_proj_qkv", f"{p}.attn.in_proj_z"),
                        member_attrs=("in_proj_qkv", "in_proj_z"),
                        split_sizes=(conv_dim, num_v * dv),
                    )
                )
            projections[f"{p}.attn.out_proj"] = ProjectionAxisSpec(
                "state_group", 1, num_sg, g_ratio * dv, quantizable=True
            )
        else:
            st = "token_kv_cache"
            state_types.append(st)
            layer_schemas.append(
                LayerAttnSchema(
                    layer_idx=i, state_kind="token_kv_cache", head_dim=llm_head_dim,
                    num_heads=llm_heads, num_kv_heads=llm_kv_heads, head_v_dim=llm_head_dim, rotary_dim=rot_dim,
                    has_qk_norm=True, attn_output_gate="sigmoid", rms_norm_zero_centered=True,
                )
            )
            sites[f"{p}.block"] = SiteSpec(f"{p}.block", "llm", i, "block", st, 1, ("pre", "post"), frozenset({"full_attn"}))
            sites[f"{p}.post_attn"] = SiteSpec(f"{p}.post_attn", "llm", i, "post_attn", "stateless", 1, ("post",), frozenset({"full_attn"}))
            sites[f"{p}.attn"] = SiteSpec(f"{p}.attn", "llm", i, "attn", st, 1, (), frozenset({"full_attn"}))
            sites[f"{p}.ffn"] = SiteSpec(f"{p}.ffn", "llm", i, "ffn", "stateless", 1, ())
            projections[f"{p}.attn.q_proj"] = ProjectionAxisSpec(
                "head", 0, llm_heads, 2 * llm_head_dim, interleaved_fields=("q", "gate"), segments=gated_q_segs, quantizable=True
            )
            projections[f"{p}.attn.k_proj"] = ProjectionAxisSpec("kv_head", 0, llm_kv_heads, llm_head_dim, quantizable=True)
            projections[f"{p}.attn.v_proj"] = ProjectionAxisSpec("kv_head", 0, llm_kv_heads, llm_head_dim, quantizable=True)
            projections[f"{p}.attn.o_proj"] = ProjectionAxisSpec("head", 1, llm_heads, llm_head_dim, quantizable=True)
            fusion_groups.append(
                FusionGroupSpec(
                    group_name=f"{p}.attn.qkv",
                    parent_attr_path=f"{l_attr}.self_attn",
                    fused_attr_name="qkv_proj",
                    member_Projection_keys=(f"{p}.attn.q_proj", f"{p}.attn.k_proj", f"{p}.attn.v_proj"),
                    member_attrs=("q_proj", "k_proj", "v_proj"),
                    split_sizes=(2 * llm_heads * llm_head_dim, llm_kv_heads * llm_head_dim, llm_kv_heads * llm_head_dim),
                )
            )

        add_swiglu_ffn_specs(projections, f"{p}.ffn", llm_inter)
        fusion_groups.append(
            FusionGroupSpec(
                group_name=f"{p}.ffn.gate_up",
                parent_attr_path=f"{l_attr}.mlp",
                fused_attr_name="gate_up_proj",
                member_Projection_keys=(f"{p}.ffn.gate_proj", f"{p}.ffn.up_proj"),
                member_attrs=("gate_proj", "up_proj"),
                split_sizes=(llm_inter, llm_inter),
            )
        )

    pos_dims = 3 if has_vision else 1
    components["llm"] = ComponentSpec("llm", num_llm_layers, rope_seq_dim=1, metadata=(("vocab_size", int(text_cfg.get("vocab_size") or config.get("vocab_size") or 0)),), position_id_dims=pos_dims, decoder_returns_tuple=False)

    mtp_layers = int(text_cfg.get("mtp_num_hidden_layers", 0))
    side_paths = (
        (
            SidePathSpec(
                name="mtp",
                kind="co_indexed_linear",
                export_sites=(),
                inject_sites=(f"llm.layer.{num_llm_layers - 1}.block",),
                active_by_default=bool(config.get("enable_mtp", False)),
            ),
        )
        if mtp_layers > 0
        else ()
    )

    return ModelSpec(
        model_type=model_type,
        components=components,
        sites=sites,
        projections=projections,
        layer_state_types=tuple(state_types),
        fusion_groups=tuple(fusion_groups),
        supported_transformers=SUPPORTED_TRANSFORMERS,
        layer_schemas=tuple(layer_schemas),
        recurrent_state_specs=rec_specs,
        side_paths=side_paths,
        architectures=archs,
        towers=((TowerSpec("vision", "vision", "projector", ("vision", "video")),) if has_vision else ()),
    )


_VIS_EXTRACTORS: tuple[tuple[str, str], ...] = (
    ("attn.qkv", "attn.qkv"),
    ("attn.proj", "attn.proj"),
    ("ffn.up_proj", "mlp.linear_fc1"),
    ("ffn.down_proj", "mlp.linear_fc2"),
)
_LLM_EXTRACTORS: tuple[tuple[str, str], ...] = (
    ("attn.q_proj", "self_attn.q_proj"),
    ("attn.k_proj", "self_attn.k_proj"),
    ("attn.v_proj", "self_attn.v_proj"),
    ("attn.o_proj", "self_attn.o_proj"),
    ("attn.in_proj_qkv", "linear_attn.in_proj_qkv"),
    ("attn.in_proj_z", "linear_attn.in_proj_z"),
    ("attn.in_proj_a", "linear_attn.in_proj_a"),
    ("attn.in_proj_b", "linear_attn.in_proj_b"),
    ("attn.in_proj_qkvz", "linear_attn.in_proj_qkvz"),
    ("attn.in_proj_ba", "linear_attn.in_proj_ba"),
    ("attn.conv1d", "linear_attn.conv1d"),
    ("attn.out_proj", "linear_attn.out_proj"),
    ("ffn.gate_proj", "mlp.gate_proj"),
    ("ffn.up_proj", "mlp.up_proj"),
    ("ffn.down_proj", "mlp.down_proj"),
)


def register_projections(model: nn.Module, spec: ModelSpec) -> dict[str, ManagedProjection]:
    projs: dict[str, ManagedProjection] = {}
    inner = getattr(model, "model", model)
    if "vision" in spec.components:
        vis = getattr(inner, "visual", None)
        vis_blocks = getattr(vis, "blocks", None) or ()
        bind_layer_projections(spec, "vision", vis_blocks, _VIS_EXTRACTORS, out=projs)
        bind_projector_mlp(spec, projs, "projector", getattr(vis, "merger", None))
    lm = getattr(inner, "language_model", inner)
    llm_layers = getattr(lm, "layers", None) or ()
    return bind_layer_projections(spec, "llm", llm_layers, _LLM_EXTRACTORS, out=projs)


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


def _prepare_qwen35_lm_inputs(**kwargs: Any) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    from omnispeed.backbones._qwen_mm_common import prepare_qwen3_vl_family_lm_inputs

    kwargs.pop("attention_mask", None)
    return prepare_qwen3_vl_family_lm_inputs(enable_deepstack=False, **kwargs)


def install(model: nn.Module, plan: Any, runtime: Any) -> list[PatchSpec]:
    """Build transactional instance-level `PatchSpec` list for `Qwen3_5ForConditionalGeneration` / `Qwen3Next`."""
    from omnispeed.backbones._qwen_vision import make_qwen3_vis_attn_patches, sync_qwen3_vis_block
    from omnispeed.backbones._hf_decoder_mount import make_hf_keep_kv_block_runner, mount_hf_decoder_sublayers
    from omnispeed.backbones._hf_sublayers import mount_packed_vis_blocks
    from omnispeed.backbones._qwen35_compat import get_qwen35_classes
    from omnispeed.backbones.projection import clear_ephemeral_on_proj

    q35 = get_qwen35_classes()
    apply_partial_rope = q35["apply_rotary_pos_emb"]
    apply_vis_rope = q35["apply_rotary_pos_emb_vision"]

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
        fa2_vis = q35["ALL_ATTENTION_FUNCTIONS"].get("flash_attention_2")
        patches.extend(
            make_qwen3_vis_attn_patches(
                visual, runtime=runtime, apply_vis_rope=apply_vis_rope,
                fa2_vis_fn=fa2_vis, eager_vis_fn=q35["eager_attention_forward"],
            )
        )
        patches.extend(
            mount_packed_vis_blocks(
                visual,
                touched_vis_layers=touched_vis_layers,
                static_vis_skips=static_vis_skips,
                vis_fullatt_set=set(range(len(visual.blocks))),
                plan=plan,
                runtime=runtime,
                apply_vis_rope=apply_vis_rope,
                sync_vis_state_fn=sync_qwen3_vis_block,
            )
        )

    def _rotate_partial_single(a_mod: nn.Module, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        del a_mod
        return apply_partial_rope(x, x, cos, sin)[0]

    patches.extend(
        mount_hf_decoder_sublayers(
            language_model, plan=plan, runtime=runtime, rope_seq_dim=1, rotate_single_fn=_rotate_partial_single
        )
    )

    # Mount ALL `linear_attn` (`GatedDeltaNet`) sublayers so `ModalityMap` padding, Warm-Cache state continuation,
    # Triton acceleration, and `state_group` modal buckets run 100% zero-sync!
    all_workload_phases = (
        {"train"}
        if plan.workload == "train"
        else ({"prefill", "decode", "train"} if plan.workload == "rl" else {"prefill", "decode"})
    )
    for l_idx, dec_layer in enumerate(language_model.layers):
        if all_workload_phases.issubset(static_llm_skips.get(l_idx, frozenset())) or l_idx not in plan.spec.recurrent_state_specs:
            continue
        la_mod = getattr(dec_layer, "linear_attn", None)
        if la_mod is None:
            continue
        rspec = plan.spec.recurrent_state_specs[l_idx]
        a_site = f"llm.layer.{l_idx}.attn"

        def _make_la_patch(
            orig_la: Callable[..., torch.Tensor],
            idx: int = l_idx,
            site: str = a_site,
            mod_ref: nn.Module = la_mod,
            rs: RecurrentStateSpec = rspec,
        ) -> Callable[..., torch.Tensor]:
            def _patched_la(
                hidden_states: torch.Tensor,
                cache_params: Any = None,
                cache_position: torch.Tensor | None = None,
                attention_mask: torch.Tensor | None = None,
                **kw: Any,
            ) -> torch.Tensor:
                req = runtime.active_request
                if runtime.is_disabled or req is None:
                    return orig_la(
                        hidden_states=hidden_states, cache_params=cache_params,
                        cache_position=cache_position, attention_mask=attention_mask, **kw,
                    )
                in_qkv = runtime.get_projection_or_module(f"{site}.in_proj_qkv", getattr(mod_ref, "in_proj_qkv", None))
                in_z = runtime.get_projection_or_module(f"{site}.in_proj_z", getattr(mod_ref, "in_proj_z", None))
                in_a = runtime.get_projection_or_module(f"{site}.in_proj_a", getattr(mod_ref, "in_proj_a", None))
                in_b = runtime.get_projection_or_module(f"{site}.in_proj_b", getattr(mod_ref, "in_proj_b", None))
                in_qkvz = runtime.get_projection_or_module(f"{site}.in_proj_qkvz", getattr(mod_ref, "in_proj_qkvz", None))
                in_ba = runtime.get_projection_or_module(f"{site}.in_proj_ba", getattr(mod_ref, "in_proj_ba", None))
                out_p = runtime.get_projection_or_module(f"{site}.out_proj", getattr(mod_ref, "out_proj", None))
                norm_eps = float(getattr(mod_ref.norm, "eps", getattr(mod_ref.norm, "variance_epsilon", 1e-6)))
                try:
                    return runtime.execute_linear_attn_site(
                        req_state=req, site=site, layer_idx=idx, call_key=("llm", idx),
                        hidden_states=hidden_states, domain="llm",
                        run_native_linear_attn=None,
                        past_key_values=cache_params, use_cache=(cache_params is not None),
                        num_k_heads=rs.num_state_groups,
                        num_v_heads=rs.num_state_groups * rs.v_heads_per_group,
                        head_k_dim=rs.k_head_dim, head_v_dim=rs.v_head_dim,
                        conv_weight=mod_ref.conv1d.weight, conv_bias=mod_ref.conv1d.bias,
                        a_log=mod_ref.A_log, dt_bias=mod_ref.dt_bias,
                        norm_weight=mod_ref.norm.weight, norm_eps=norm_eps,
                        out_proj=out_p, in_proj_qkv=in_qkv, in_proj_z=in_z,
                        in_proj_a=in_a, in_proj_b=in_b, in_proj_qkvz=in_qkvz, in_proj_ba=in_ba,
                    )
                finally:
                    clear_ephemeral_on_proj(*(p for p in (in_qkv, in_z, in_qkvz, out_p) if p is not None))

            return _patched_la

        patches.append(PatchSpec(owner=la_mod, attr="forward", make_fn=_make_la_patch))

    pos_dims = plan.spec.components["llm"].position_id_dims

    def _recompute_rope(h_sub: torch.Tensor, cur_map: ModalityMap) -> tuple[torch.Tensor, torch.Tensor]:
        bsz_now = int(h_sub.shape[0])
        if pos_dims == 3:
            coords = cur_map.native_coords.to(h_sub.device).view(3, bsz_now, cur_map.num_tokens // bsz_now)
        else:
            coords = cur_map.native_coords.to(h_sub.device).view(bsz_now, cur_map.num_tokens // bsz_now)
        return language_model.rotary_emb(h_sub, coords)

    def _norm_pos(position_ids: torch.Tensor | None, cache_position: torch.Tensor, bsz: int) -> torch.Tensor:
        if pos_dims == 1:
            return cache_position.view(1, -1).expand(bsz, -1) if position_ids is None else position_ids
        if position_ids is None:
            return cache_position.view(1, 1, -1).expand(3, bsz, -1)
        if position_ids.ndim == 2:
            return position_ids.unsqueeze(0).expand(3, bsz, -1)
        return position_ids[1:] if (position_ids.ndim == 3 and position_ids.shape[0] == 4) else position_ids

    patches.extend(
        mount_decoder_layers(
            language_model.layers,
            touched_layers=touched_llm_layers,
            static_skips=static_llm_skips,
            plan=plan,
            runtime=runtime,
            rope_seq_dim=1,
            recompute_rope_fn=_recompute_rope,
            attn_impl_getter=lambda: getattr(language_model.config, "_attn_implementation", "eager"),
            sliding_window_fn=lambda dec: (
                getattr(language_model.config, "sliding_window", None)
                if getattr(dec, "attention_type", "full_attention") == "sliding_attention"
                else None
            ),
            keep_kv_runner_fn=lambda idx, dec: (
                make_hf_keep_kv_block_runner(
                    dec, layer_idx=idx, language_model=language_model, runtime=runtime,
                    rope_seq_dim=1, rotate_single_fn=_rotate_partial_single, returns_tuple=False,
                )
                if getattr(dec, "self_attn", None) is not None
                else None
            ),
            returns_tuple=False,
        )
    )

    patches.append(
        make_hf_text_model_forward_patch(
            language_model,
            runtime=runtime,
            touched_llm_layers=touched_llm_layers,
            static_llm_skips=static_llm_skips,
            recompute_rope_fn=_recompute_rope,
            normalize_pos_ids_fn=_norm_pos,
        )
    )

    t_cfg = getattr(model.config, "text_config", model.config)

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
            cache_position: torch.Tensor | None = None,
            logits_to_keep: int | torch.Tensor = 0,
            **kwargs: Any,
        ) -> Any:
            if runtime.is_disabled:
                if has_vision:
                    return orig_cg_forward(
                        input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                        past_key_values=past_key_values, inputs_embeds=inputs_embeds, labels=labels,
                        use_cache=use_cache, output_attentions=output_attentions,
                        output_hidden_states=output_hidden_states, return_dict=return_dict,
                        pixel_values=pixel_values, pixel_values_videos=pixel_values_videos,
                        image_grid_thw=image_grid_thw, video_grid_thw=video_grid_thw,
                        cache_position=cache_position, logits_to_keep=logits_to_keep, **kwargs,
                    )
                return orig_cg_forward(
                    input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids,
                    past_key_values=past_key_values, inputs_embeds=inputs_embeds, labels=labels,
                    use_cache=use_cache, output_attentions=output_attentions,
                    output_hidden_states=output_hidden_states, return_dict=return_dict,
                    cache_position=cache_position, logits_to_keep=logits_to_keep, **kwargs,
                )

            for stale_k in ("cu_seq_lens_q", "cu_seq_lens_k", "max_length_q", "max_length_k", "mm_token_type_ids"):
                kwargs.pop(stale_k, None)
            if input_ids is None:
                raise ConfigValidationError("Mounted Qwen3.5 / Qwen3Next requires `input_ids` (disable template pre-encoding).")

            bsz, raw_q_len = input_ids.shape
            dev = input_ids.device
            do_cache = False if (language_model.gradient_checkpointing and model.training) else (
                t_cfg.use_cache if use_cache is None else bool(use_cache)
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
            q_valid_2d, pad_side, sample_valid_cnts, has_pad = parsed_pad

            eos_raw = getattr(t_cfg, "eos_token_id", None)
            stop_ids = tuple(int(x) for x in eos_raw) if isinstance(eos_raw, (list, tuple)) else ((int(eos_raw),) if eos_raw is not None else ())
            raw_in_dict: dict[str, Any] = {"input_ids": input_ids, "attention_mask": attention_mask, "stop_token_ids": stop_ids}
            if has_vision and visual is not None:
                raw_in_dict.update({
                    "pixel_values": pixel_values, "pixel_values_videos": pixel_values_videos,
                    "image_grid_thw": image_grid_thw, "video_grid_thw": video_grid_thw,
                    "image_token_id": int(model.config.image_token_id),
                    "video_token_id": int(model.config.video_token_id),
                    "merge_unit": int(visual.spatial_merge_unit),
                })
            req_state = runtime.enter_forward(
                phase=phase, cache=lc_ref, raw_inputs=raw_in_dict, embed_tokens_fn=inner.get_input_embeddings(),
            )
            try:
                past_seen = past_key_values.get_seq_length() if isinstance(past_key_values, LayeredCache) else 0
                if cache_position is None:
                    if isinstance(past_key_values, LayeredCache) and past_key_values.mode == "static" and phase == "decode":
                        cache_position = past_key_values.get_logical_clock_tensor(dev) + torch.arange(raw_q_len, device=dev, dtype=torch.int64)
                    else:
                        cache_position = torch.arange(past_seen, past_seen + raw_q_len, device=dev, dtype=torch.int64)

                has_any_media = has_vision and (
                    (pixel_values is not None and image_grid_thw is not None)
                    or (pixel_values_videos is not None and video_grid_thw is not None)
                )
                eff_pos_ids = position_ids
                if phase == "prefill" and past_seen > 0 and (has_any_media or has_pad):
                    eff_pos_ids = None
                elif (
                    eff_pos_ids is None and phase == "decode" and not has_any_media
                    and isinstance(past_key_values, LayeredCache) and past_key_values.logical_clock > 0
                ):
                    r_deltas = past_key_values.rope_deltas if past_key_values.rope_deltas is not None else getattr(inner, "rope_deltas", None)
                    if pos_dims == 3:
                        if r_deltas is None:
                            raise ConfigValidationError("Missing rope_deltas on Decode step.")
                        base_pos = torch.arange(raw_q_len, device=dev, dtype=torch.int64).view(1, 1, -1).expand(3, bsz, -1)
                        eff_pos_ids = base_pos + (cache_position[0] + r_deltas.to(dev)).to(dev).view(1, bsz, 1)
                    elif r_deltas is not None:
                        base_1d = torch.arange(raw_q_len, device=dev, dtype=torch.int64).view(1, -1).expand(bsz, -1)
                        eff_pos_ids = base_1d + (cache_position[0] + r_deltas.to(dev)).to(dev).view(bsz, 1)

                orig_shift_labels, sup_mask = prepare_qwen_shift_labels(
                    labels, q_valid_2d, req_state=req_state, logits_to_keep=logits_to_keep, bsz=bsz, raw_q_len=raw_q_len, dev=dev
                )

                if inputs_embeds is None:
                    inputs_embeds = inner.get_input_embeddings()(input_ids)

                if has_vision:
                    lm_embeds, lm_pos_ids, lm_cpos = _prepare_qwen35_lm_inputs(
                        model=model, input_ids=input_ids, inputs_embeds=inputs_embeds,
                        attention_mask=attention_mask, position_ids=eff_pos_ids, cache_position=cache_position,
                        pixel_values=pixel_values, image_grid_thw=image_grid_thw,
                        pixel_values_videos=pixel_values_videos, video_grid_thw=video_grid_thw,
                        req_state=req_state, runtime=runtime,
                        touched_vis_layers=touched_vis_layers, has_projector_hooks=has_projector_hooks,
                        supervised_pred_mask=sup_mask, parsed_pad=parsed_pad,
                    )
                else:
                    if eff_pos_ids is None:
                        if q_valid_2d is not None:
                            pos_2d = (q_valid_2d.to(torch.int64).cumsum(dim=-1) - 1).clamp(min=0) + past_seen
                            if past_seen == 0 and isinstance(past_key_values, LayeredCache) and past_key_values.rope_deltas is None:
                                past_key_values.rope_deltas = (pos_2d.amax(dim=-1, keepdim=True) + 1) - raw_q_len
                        else:
                            pos_2d = cache_position.view(1, -1).expand(bsz, -1)
                            if past_seen == 0 and isinstance(past_key_values, LayeredCache) and past_key_values.rope_deltas is None:
                                past_key_values.rope_deltas = torch.zeros((bsz, 1), dtype=torch.int64, device=dev)
                        lm_pos_ids = pos_2d if pos_dims == 1 else pos_2d.unsqueeze(0).expand(3, bsz, -1)
                    else:
                        lm_pos_ids = eff_pos_ids
                    sup_cnt = int(sup_mask.to(torch.int64).sum().item()) if sup_mask is not None else None  # check_public: allow-cold-sync
                    sample_sup_cnts = (
                        tuple(int(x) for x in sup_mask.to(torch.int64).sum(dim=1).detach().cpu().tolist())  # check_public: allow-cold-sync
                        if sup_mask is not None
                        else None
                    )
                    runtime.notify_hot_path_enter()
                    req_state.register_domain(
                        ModalityMap.for_text_only(
                            domain="llm", version=0, batch_size=bsz, seq_len=raw_q_len, device=dev,
                            protected_mask=sup_mask, host_protected_count=sup_cnt, position_ids=lm_pos_ids,
                            valid_mask=q_valid_2d if has_pad else None, pad_side=pad_side,
                            host_sample_valid_counts=sample_valid_cnts if has_pad else None,
                            host_sample_protected_counts=sample_sup_cnts,
                        )
                    )
                    lm_embeds, lm_cpos = inputs_embeds, cache_position

                lm_v0 = req_state.current_map("llm")
                lm_attn_mask = lm_v0.valid_mask.to(dev).view(bsz, lm_v0.seq_len or 0) if lm_v0.has_padding else None

                lm_out = language_model(
                    input_ids=None, position_ids=lm_pos_ids, attention_mask=lm_attn_mask,
                    past_key_values=past_key_values if do_cache else None, inputs_embeds=lm_embeds,
                    use_cache=do_cache, output_attentions=output_attentions,
                    output_hidden_states=output_hidden_states, return_dict=True,
                    cache_position=lm_cpos, _omni_req=req_state, **kwargs,
                )
                last_h = lm_out.last_hidden_state
                src_dom = "input_ids" if has_any_media else "llm"
                logits = model.lm_head(slice_hidden_for_logits(last_h, logits_to_keep, req_state, src_dom))
                if isinstance(logits_to_keep, int) and logits_to_keep == 0 and runtime.in_generation and phase == "prefill":
                    fin_m = req_state.current_map("llm")
                    if fin_m.has_padding and fin_m.pad_side == "right" and fin_m.num_tokens == bsz * int(logits.shape[1]):
                        v2 = fin_m.valid_mask.to(logits.device).view(bsz, int(logits.shape[1]))
                        cols = torch.arange(int(logits.shape[1]), device=logits.device, dtype=torch.int64)[None, :].expand_as(v2)
                        last_c = torch.where(v2, cols, torch.zeros_like(cols)).amax(dim=1, keepdim=True)
                        last_lg = logits.gather(1, last_c[:, :, None].expand(bsz, 1, int(logits.shape[2])))
                        logits = torch.cat([logits[:, :-1, :], last_lg], dim=1) if int(logits.shape[1]) > 1 else last_lg

                loss: torch.Tensor | None = None
                if labels is not None and orig_shift_labels is not None:
                    aligned_shift = runtime.align_shift_labels(
                        req_state=req_state, src_domain=src_dom, src_version=0, dst_domain="llm",
                        orig_shift_labels=orig_shift_labels, logits_to_keep=logits_to_keep,
                    )
                    vocab_sz = int(t_cfg.vocab_size)
                    loss = (
                        F.cross_entropy(logits.float().view(-1, vocab_sz), aligned_shift.to(logits.device).view(-1), ignore_index=-100)
                        if aligned_shift.numel() > 0
                        else logits.sum() * 0.0
                    )
                    loss = runtime.apply_loss_hooks(req_state, loss, {"logits": logits})

                if do_cache and isinstance(past_key_values, LayeredCache):
                    if not req_state.step_cache.get("_decode_graph_advanced_clock", False):
                        past_key_values.advance_logical_clock(raw_q_len)
                    if past_key_values.rope_deltas is not None and hasattr(inner, "rope_deltas"):
                        inner.rope_deltas = past_key_values.rope_deltas

                if has_vision:
                    from transformers.models.qwen3_vl.modeling_qwen3_vl import Qwen3VLCausalLMOutputWithPast

                    out_obj: Any = Qwen3VLCausalLMOutputWithPast(
                        loss=loss, logits=logits, past_key_values=lm_out.past_key_values,
                        hidden_states=lm_out.hidden_states, attentions=lm_out.attentions,
                        rope_deltas=past_key_values.rope_deltas if isinstance(past_key_values, LayeredCache) else getattr(inner, "rope_deltas", None),
                    )
                else:
                    from transformers.modeling_outputs import CausalLMOutputWithPast

                    out_obj = CausalLMOutputWithPast(
                        loss=loss, logits=logits, past_key_values=lm_out.past_key_values,
                        hidden_states=lm_out.hidden_states, attentions=lm_out.attentions,
                    )
                runtime.finish_forward(req_state, is_grad_enabled=torch.is_grad_enabled())
                if not (model.config.use_return_dict if return_dict is None else return_dict):
                    raw_t = tuple(v for v in (logits, lm_out.past_key_values, lm_out.hidden_states, lm_out.attentions) if v is not None)
                    return ((loss,) + raw_t) if loss is not None else raw_t
                return out_obj
            except Exception:
                if isinstance(past_key_values, LayeredCache):
                    past_key_values.corrupted = True
                runtime.abort_forward(req_state)
                raise

        return _patched_cg_forward

    def _sync_rope_deltas(pkv: Any) -> None:
        if not hasattr(inner, "rope_deltas"):
            return
        if pkv.rope_deltas is not None:
            inner.rope_deltas = pkv.rope_deltas
        elif pkv.logical_clock == 0:
            inner.rope_deltas = None

    patches.append(PatchSpec(owner=model, attr="forward", make_fn=_make_cg_forward))
    patches.append(make_hf_generate_patch(model, plan=plan, runtime=runtime, on_before_generate=_sync_rope_deltas))
    return patches


def install_decode_graph(model: nn.Module, plan: Any, runtime: Any) -> list[PatchSpec]:
    """Stage-60 hook mounting persistent 128-token bucketed hybrid `DecodeGraphRunner` onto `runtime`."""
    from omnispeed.backbones._decode_graph import DecodeGraphRunner
    from omnispeed.backbones._qwen35_compat import get_qwen35_classes

    apply_partial_rope = get_qwen35_classes()["apply_rotary_pos_emb"]

    def _rotate_partial_single(a_mod: nn.Module, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        del a_mod
        return apply_partial_rope(x, x, cos, sin)[0]

    inner = getattr(model, "model", model)
    language_model = inner.language_model if hasattr(inner, "language_model") else inner
    cand = DecodeGraphRunner(
        language_model=language_model,
        plan=plan,
        runtime=runtime,
        rotate_single_fn=_rotate_partial_single,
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
    "register_projections",
]
