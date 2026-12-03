# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""`ModelSpec`, `ManagedProjection`, and shared decoder-layer/mask mounting helpers.

Layer L2 (`omnispeed.backbones`): depends ONLY on `omnispeed.core`, `torch`, and stdlib.
Zero top-level `transformers` import so `bind()` runs in milliseconds from `config.json`.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import re
from typing import Any, Callable, Iterable, Mapping

import torch
from torch import nn

from omnispeed.backbones._hf_text_model import make_hf_generate_patch, make_hf_text_model_forward_patch
from omnispeed.backbones._mask import (
    build_causal_mask,
    parse_padded_attention_mask,
    validate_unpadded_2d_mask,
)
from omnispeed.backbones.projection import (
    FusionGroupSpec,
    ManagedProjection,
    add_2layer_mlp_specs,
    add_swiglu_ffn_specs,
    bind_layer_projections,
)
from omnispeed.core._alignment import (
    OutputAlignment,
    gather_origin_columns,
    normalize_logits_to_keep_cold,
)
from omnispeed.core.layout import ModalityMap
from omnispeed.core.modality import ModalityCode
from omnispeed.core.state import LayeredCache, RequestState
from omnispeed.core.types import (
    BackendCapabilityError,
    ComponentSpec,
    ConfigValidationError,
    LLM_ROPE_COS_SIN,
    LayerAttnSchema,
    LayerFFNSchema,
    LayerStateKind,
    LoopSpec,
    PatchSpec,
    ProjectionAxisSpec,
    ReadoutSpec,
    RecurrentStateSpec,
    SidePathSpec,
    SiteSpec,
    TowerSpec,
)

_BRACKET_RE = re.compile(r"^(?P<prefix>[a-zA-Z0-9_.]+?)\.?(?:\[(?P<expr>[^\]]+)\])\.(?P<suffix>[a-zA-Z0-9_.]+)$")


def _expand_index_expr(expr: str, num_layers: int) -> list[int]:
    expr = expr.strip()
    if expr == "*":
        return list(range(num_layers))
    try:
        if ":" in expr and "," not in expr:
            parts = expr.split(":")
            if len(parts) not in (2, 3):
                raise ConfigValidationError(f"Invalid slice expression [{expr}].")
            start = int(parts[0]) if parts[0].strip() else None
            stop = int(parts[1]) if parts[1].strip() else None
            step = int(parts[2]) if (len(parts) == 3 and parts[2].strip()) else None
            return list(range(num_layers))[slice(start, stop, step)]
        indices: list[int] = []
        for item in expr.split(","):
            tok = item.strip()
            if not tok:
                continue
            idx = int(tok)
            if idx < 0:
                idx += num_layers
            if not 0 <= idx < num_layers:
                raise ConfigValidationError(f"Layer index {tok} out of range [0, {num_layers}).")
            if idx not in indices:
                indices.append(idx)
        return indices
    except ValueError as exc:
        raise ConfigValidationError(f"Invalid layer index expression [{expr}]: {exc}") from exc


@dataclass(frozen=True)
class ModelSpec:
    """Static backbone topology, semantic sites, state schemas, and projection axes."""

    model_type: str
    components: Mapping[str, ComponentSpec]
    sites: Mapping[str, SiteSpec]
    projections: Mapping[str, ProjectionAxisSpec] = field(default_factory=dict)
    layer_state_types: tuple[LayerStateKind, ...] = ()
    fusion_groups: tuple[FusionGroupSpec, ...] = ()
    supported_transformers: str | None = None
    layer_schemas: tuple[LayerAttnSchema, ...] = ()
    ffn_schemas: tuple[LayerFFNSchema, ...] = ()
    recurrent_state_specs: Mapping[int, RecurrentStateSpec] = field(default_factory=dict)
    side_paths: tuple[SidePathSpec, ...] = ()
    loop_spec: LoopSpec | None = None
    deferred_components: frozenset[str] = field(default_factory=frozenset)
    architectures: tuple[str, ...] = ()
    towers: tuple[TowerSpec, ...] = ()

    def __post_init__(self) -> None:
        from omnispeed.core._spec_types import validate_towers_spec

        validate_towers_spec(self.towers, self.components, self.model_type)

    def expand_sites(self, pattern: str) -> tuple[str, ...]:
        pat = pattern.strip()
        head_comp = pat.split(".")[0].split("[")[0]
        if head_comp in self.deferred_components:
            raise ConfigValidationError(
                f"Component {head_comp!r} in site pattern {pattern!r} is deferred in OmniSpeed v1.0; "
                f"active components for {self.model_type!r}: {sorted(self.components)}."
            )
        if pat in self.sites:
            return (pat,)
        m = _BRACKET_RE.match(pat)
        if m is not None:
            prefix, expr, suffix = m.group("prefix"), m.group("expr"), m.group("suffix")
            comp_name = prefix.split(".")[0]
            if comp_name in self.deferred_components:
                raise ConfigValidationError(
                    f"Component {comp_name!r} in site pattern {pattern!r} is deferred in OmniSpeed v1.0."
                )
            if comp_name not in self.components:
                raise ConfigValidationError(
                    f"Unknown component {comp_name!r} in site pattern {pattern!r}; available: {sorted(self.components)}."
                )
            num_layers = self.components[comp_name].num_layers
            expanded: list[str] = []
            for idx in _expand_index_expr(expr, num_layers):
                cand = f"{prefix}.{idx}.{suffix}"
                if cand not in self.sites:
                    raise ConfigValidationError(
                        f"Expanded site {cand!r} (from {pattern!r}) does not exist in ModelSpec({self.model_type!r})."
                    )
                expanded.append(cand)
            if not expanded:
                raise ConfigValidationError(f"Site pattern {pattern!r} matched 0 sites.")
            return tuple(expanded)
        raise ConfigValidationError(f"Unknown site or pattern {pattern!r} for model_type={self.model_type!r}.")

    def query_sites(
        self,
        *,
        component: str | None = None,
        kind: str | None = None,
        tag: str | None = None,
        state_kind: LayerStateKind | None = None,
    ) -> tuple[str, ...]:
        return tuple(
            name
            for name, s in self.sites.items()
            if (component is None or s.component == component)
            and (kind is None or s.kind == kind)
            and (tag is None or tag in s.tags)
            and (state_kind is None or s.state_kind == state_kind)
        )

    def first_layer_with_state(
        self,
        state_kind: LayerStateKind,
        *,
        after: int = 0,
        component: str = "llm",
    ) -> int | None:
        start = max(0, int(after))
        if component == "llm" and self.layer_state_types:
            for i in range(start, len(self.layer_state_types)):
                if self.layer_state_types[i] == state_kind:
                    return i
            return None
        matches = sorted(
            s.layer_idx
            for s in self.sites.values()
            if s.component == component and s.layer_idx is not None and s.layer_idx >= start and s.state_kind == state_kind
        )
        return matches[0] if matches else None

    def resolve_layer_site(
        self,
        kind: str,
        *,
        layer_idx: int,
        require_state: LayerStateKind | None = None,
        component: str = "llm",
    ) -> str:
        idx = int(layer_idx)
        cand = f"{component}.layer.{idx}.{kind}"
        if cand in self.sites and (require_state is None or self.sites[cand].state_kind == require_state):
            return cand
        if require_state is not None:
            resolved = self.first_layer_with_state(require_state, after=idx, component=component)
            if resolved is not None:
                alt = f"{component}.layer.{resolved}.{kind}"
                if alt in self.sites:
                    return alt
        raise ConfigValidationError(
            f"Cannot resolve site {cand!r} with require_state={require_state!r} on model_type={self.model_type!r}."
        )

    def to_dict(self) -> dict[str, Any]:
        """Export a pure JSON-serializable read-only capability catalog for this backbone."""
        from omnispeed.backbones._spec_serialize import serialize_model_spec

        return serialize_model_spec(self)


def add_decoder_layer_specs(
    sites: dict[str, SiteSpec],
    projections: dict[str, ProjectionAxisSpec],
    *,
    num_layers: int,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    inter_size: int,
    component: str = "llm",
    tags: frozenset[str] = frozenset({"full_attn"}),
    ffn_schemas: tuple[LayerFFNSchema, ...] = (),
) -> None:
    """Populate standard causal decoder `block / post_attn / attn / ffn` sites and GQA + SwiGLU/MoE projections."""
    for i in range(num_layers):
        p = f"{component}.layer.{i}"
        sites[f"{p}.block"] = SiteSpec(
            f"{p}.block", component, i, "block", "token_kv_cache", 1, ("pre", "post"), tags
        )
        sites[f"{p}.post_attn"] = SiteSpec(
            f"{p}.post_attn", component, i, "post_attn", "stateless", 1, ("post",), tags
        )
        sites[f"{p}.attn"] = SiteSpec(f"{p}.attn", component, i, "attn", "token_kv_cache", 1, (), tags)
        sites[f"{p}.ffn"] = SiteSpec(f"{p}.ffn", component, i, "ffn", "stateless", 1, ())
        projections[f"{p}.attn.q_proj"] = ProjectionAxisSpec("head", 0, num_heads, head_dim)
        projections[f"{p}.attn.k_proj"] = ProjectionAxisSpec("kv_head", 0, num_kv_heads, head_dim)
        projections[f"{p}.attn.v_proj"] = ProjectionAxisSpec("kv_head", 0, num_kv_heads, head_dim)
        projections[f"{p}.attn.o_proj"] = ProjectionAxisSpec("head", 1, num_heads, head_dim)
        if i < len(ffn_schemas) and ffn_schemas[i].is_moe:
            projections[f"{p}.ffn.gate"] = ProjectionAxisSpec(
                "expert", 0, ffn_schemas[i].num_experts, 1, quantizable=False, role="router"
            )
        else:
            eff_inter = ffn_schemas[i].dense_inter_size if (i < len(ffn_schemas) and ffn_schemas[i].dense_inter_size > 0) else inter_size
            add_swiglu_ffn_specs(projections, f"{p}.ffn", eff_inter)


def add_encoder_layer_specs(
    sites: dict[str, SiteSpec],
    projections: dict[str, ProjectionAxisSpec],
    *,
    component: str,
    depth: int,
    merge_unit: int,
    num_heads: int,
    head_dim: int,
    inter_size: int,
    qkv_names: tuple[str, ...] = ("q_proj", "k_proj", "v_proj"),
    out_proj_name: str = "out_proj",
    qkv_fused_name: str | None = None,
    ffn_kind: str = "mlp2",
    tag_fn: Callable[[int], frozenset[str]] | None = None,
    grid_locked: bool = False,
) -> None:
    """Populate standard frontend encoder `block / post_attn / attn / ffn` sites and projection axis specs."""
    for i in range(depth):
        p = f"{component}.layer.{i}"
        blk_tag = tag_fn(i) if tag_fn is not None else frozenset({"full_attn"})
        sites[f"{p}.block"] = SiteSpec(f"{p}.block", component, i, "block", "stateless", merge_unit, ("pre", "post"), blk_tag, grid_locked=grid_locked)
        sites[f"{p}.post_attn"] = SiteSpec(f"{p}.post_attn", component, i, "post_attn", "stateless", merge_unit, ("post",), blk_tag, grid_locked=grid_locked)
        sites[f"{p}.attn"] = SiteSpec(f"{p}.attn", component, i, "attn", "stateless", merge_unit, (), blk_tag, grid_locked=grid_locked)
        sites[f"{p}.ffn"] = SiteSpec(f"{p}.ffn", component, i, "ffn", "stateless", merge_unit, (), grid_locked=grid_locked)
        if qkv_fused_name is not None:
            projections[f"{p}.attn.{qkv_fused_name}"] = ProjectionAxisSpec(
                "head", 0, num_heads, head_dim * 3, interleaved_fields=("q", "k", "v")
            )
        else:
            for qn in qkv_names:
                projections[f"{p}.attn.{qn}"] = ProjectionAxisSpec("head", 0, num_heads, head_dim)
        projections[f"{p}.attn.{out_proj_name}"] = ProjectionAxisSpec("head", 1, num_heads, head_dim)
        if ffn_kind == "swiglu":
            add_swiglu_ffn_specs(projections, f"{p}.ffn", inter_size)
        else:
            add_2layer_mlp_specs(projections, f"{p}.ffn", inter_size)


_ATTN_ATTR_CANDS: tuple[str, ...] = ("self_attn", "attn", "linear_attn")
_FFN_ATTR_CANDS: tuple[str, ...] = ("mlp",)
_PROJ_ROLE_CANDS: dict[str, tuple[str, ...]] = {
    "fc1": ("fc1", "linear_fc1", "proj1"),
    "fc2": ("fc2", "linear_fc2", "proj2"),
}


def locate_backbone_module(
    spec: ModelSpec,
    site: str,
    role: str = "site",
    *,
    layer_lists: Mapping[str, Any] | None = None,
    heads: Mapping[str, nn.Module | None] | None = None,
    llm_layers: Any = None,
    vis_blocks: Any = None,
    aud_layers: Any = None,
    projector_mod: nn.Module | None = None,
    projector_aud_mod: nn.Module | None = None,
) -> nn.Module:
    """Resolve any semantic `site` + `role` (`'site' | 'block' | 'attn' | 'ffn' | 'fc1' | 'fc2'`) via component maps."""
    if site not in spec.sites:
        raise ConfigValidationError(f"Unknown site {site!r} in ModelSpec({spec.model_type!r}).")
    s_spec = spec.sites[site]
    eff_role = s_spec.kind if role == "site" else role
    if eff_role == "post_attn":
        eff_role = "block"
    comp = s_spec.component
    idx = s_spec.layer_idx

    eff_heads: dict[str, nn.Module | None] = {
        "projector": projector_mod,
        "projector_video": projector_mod,
        "projector_audio": projector_aud_mod,
    }
    if heads is not None:
        eff_heads.update(heads)
        if "projector" in heads and "projector_video" not in heads:
            eff_heads["projector_video"] = heads["projector"]

    if s_spec.kind == "projector" or comp in eff_heads and idx is None:
        p_mod = eff_heads.get(comp)
        if p_mod is None:
            raise BackendCapabilityError(f"Projector module is unavailable for site {site!r}.")
        if eff_role in ("projector", "site"):
            return p_mod
        for c_attr in _PROJ_ROLE_CANDS.get(eff_role, (eff_role,)):
            sub = getattr(p_mod, c_attr, None)
            if isinstance(sub, nn.Module):
                return sub
        mlp_seq = getattr(p_mod, "mlp", p_mod)
        if isinstance(mlp_seq, (nn.ModuleList, nn.Sequential)) and len(mlp_seq) >= 3:
            if eff_role == "fc1":
                return mlp_seq[0]
            if eff_role == "fc2":
                return mlp_seq[2]
        raise ConfigValidationError(f"Unsupported projector role={role!r} at site={site!r}.")

    if idx is None:
        raise ConfigValidationError(f"Site {site!r} has no layer_idx for role={role!r}.")

    eff_layers: dict[str, Any] = {"llm": llm_layers, "vision": vis_blocks, "audio": aud_layers}
    if layer_lists is not None:
        eff_layers.update(layer_lists)
    seq = eff_layers.get(comp)
    if seq is None or idx >= len(seq):
        raise BackendCapabilityError(f"Component {comp!r} layer {idx} is unavailable for site {site!r}.")
    blk = seq[idx]
    if eff_role == "block":
        return blk
    if eff_role == "attn":
        for attr in _ATTN_ATTR_CANDS:
            m = getattr(blk, attr, None)
            if isinstance(m, nn.Module):
                return m
        raise BackendCapabilityError(f"Attention module missing on {comp!r} layer {idx}.")
    if eff_role == "ffn":
        for attr in _FFN_ATTR_CANDS:
            m = getattr(blk, attr, None)
            if isinstance(m, nn.Module):
                return m
        # Flat encoder layers (e.g. Whisper / AudioEncoder) host fc1/fc2 directly on the block:
        if hasattr(blk, "fc1") and hasattr(blk, "fc2"):
            return blk
        raise BackendCapabilityError(f"FFN module missing on {comp!r} layer {idx}.")
    raise ConfigValidationError(f"Unsupported locate_module(site={site!r}, role={role!r}).")


def build_readout_spec(norm: Any, lm_head: Any, vocab_size: int) -> ReadoutSpec:
    return ReadoutSpec(norm=norm, lm_head=lm_head, vocab_size=int(vocab_size))


def make_static_block_skip_patches(
    owner: nn.Module,
    *,
    site_name: str,
    active_phases: frozenset[str],
    plan: Any,
    runtime: Any,
    returns_tuple: bool = True,
    pop_vis_kwarg: bool = False,
) -> list[PatchSpec]:
    """Create phase-gated zero-callback static whole-block `Skip` patch (+ DDP param freeze in train)."""

    def _make_skip(orig_fn: Callable[..., Any]) -> Callable[..., Any]:
        def _skip_forward(
            hidden_states: torch.Tensor,
            *args: Any,
            output_attentions: bool = False,
            _omni_req: RequestState | None = None,
            **kwargs: Any,
        ) -> Any:
            if runtime.is_disabled or _omni_req is None or _omni_req.phase not in active_phases:
                if pop_vis_kwarg:
                    kwargs.pop("_omni_max_seqlen", None)
                    kwargs.pop("_omni_vis_domain", None)
                    return orig_fn(hidden_states, *args, **kwargs)
                return orig_fn(hidden_states, *args, output_attentions=output_attentions, **kwargs)
            runtime.record_static_skip(_omni_req, site_name, hidden_states)
            if not returns_tuple:
                return hidden_states
            return (hidden_states, None) if output_attentions else (hidden_states,)

        return _skip_forward

    out = [PatchSpec(owner=owner, attr="forward", make_fn=_make_skip)]
    if plan.workload in ("train", "rl") and "train" in active_phases:
        out.append(PatchSpec(owner=owner, attr="", kind="freeze_params"))
    return out


def make_decoder_layer_patch(
    layer_mod: nn.Module,
    *,
    layer_idx: int,
    site_name: str,
    call_key: Any,
    runtime: Any,
    rope_seq_dim: int,
    recompute_rope_fn: Callable[[torch.Tensor, Any], tuple[torch.Tensor, torch.Tensor]],
    attn_impl_getter: Callable[[], str],
    sliding_window: int | None = None,
    has_hf_signature: bool = True,
    keep_kv_runner: Callable[..., Any] | None = None,
    returns_tuple: bool = True,
    is_recurrent: bool = False,
    has_post_attn: bool = False,
    component: str = "llm",
    pre_post_hook_fn: Callable[[int, torch.Tensor, RequestState], torch.Tensor] | None = None,
) -> PatchSpec:
    """Shared instance-level wrapper for causal decoder blocks (`TinyLLM` & HF `DecoderLayer`)."""
    post_attn_site = f"{component}.layer.{layer_idx}.post_attn"

    def _make_fn(orig_fn: Callable[..., Any]) -> Callable[..., Any]:
        def _patched_dec(
            hidden_states: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            position_ids: torch.Tensor | None = None,
            past_key_values: Any = None,
            output_attentions: bool = False,
            use_cache: bool = False,
            cache_position: torch.Tensor | None = None,
            position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
            _omni_req: RequestState | None = None,
            **kwargs: Any,
        ) -> Any:
            if runtime.is_disabled or _omni_req is None:
                if has_hf_signature:
                    return orig_fn(
                        hidden_states,
                        attention_mask=attention_mask,
                        position_ids=position_ids,
                        past_key_values=past_key_values,
                        output_attentions=output_attentions,
                        use_cache=use_cache,
                        cache_position=cache_position,
                        position_embeddings=position_embeddings,
                        **kwargs,
                    )
                assert position_embeddings is not None
                return orig_fn(
                    hidden_states,
                    position_embeddings=position_embeddings,
                    attention_mask=attention_mask,
                    past_key_values=past_key_values,
                    use_cache=use_cache,
                    output_attentions=output_attentions,
                )

            l_map_table = _omni_req.metadata.get("_llm_layer_in_map")
            layer_in_map = l_map_table.get(layer_idx) if isinstance(l_map_table, dict) else None
            base_enter_map = layer_in_map if layer_in_map is not None else _omni_req.current_map("llm")
            enter_ver = base_enter_map.version

            if position_embeddings is not None:
                for s_cand in (site_name, post_attn_site, f"{component}.layer.{layer_idx}.attn"):
                    if s_cand in runtime.plan.spec.sites and LLM_ROPE_COS_SIN in runtime.plan.signals_for_site(s_cand, _omni_req.phase):
                        _omni_req.signals[(call_key, s_cand, LLM_ROPE_COS_SIN)] = (
                            position_embeddings[0].detach(),
                            position_embeddings[1].detach(),
                        )

            def _resolve_pos_emb(h_cur: torch.Tensor) -> tuple[tuple[torch.Tensor, torch.Tensor], bool, ModalityMap]:
                sub_entry = _omni_req.step_cache.get(("_sub_block_map", "llm"))
                rep_map = _omni_req.step_cache.get(("_replay_map", "llm"))
                if sub_entry is not None:
                    cur_map = sub_entry[0]
                    changed = True
                elif rep_map is not None:
                    cur_map = rep_map
                    changed = (cur_map.version != enter_ver) or (
                        position_embeddings is not None and int(h_cur.shape[1]) != int(position_embeddings[0].shape[rope_seq_dim])
                    )
                else:
                    cur_map = base_enter_map if base_enter_map.num_tokens == int(h_cur.shape[0]) * int(h_cur.shape[1]) else _omni_req.current_map("llm")
                    changed = (cur_map.version != enter_ver) or (
                        position_embeddings is not None and int(h_cur.shape[1]) != int(position_embeddings[0].shape[rope_seq_dim])
                    )
                pos = recompute_rope_fn(h_cur, cur_map) if changed else position_embeddings
                assert pos is not None
                return pos, changed, cur_map

            def _run_native(h_sub: torch.Tensor, active_idx: torch.Tensor | None) -> Any:
                pos_sub, pre_changed, eff_m = _resolve_pos_emb(h_sub)
                bsz_now, q_sub_len = int(h_sub.shape[0]), int(h_sub.shape[1])
                cpos_sub = cache_position
                if pre_changed and cpos_sub is not None and cpos_sub.numel() > 0:
                    cpos_sub = cpos_sub[:1].to(h_sub.device) + torch.arange(
                        q_sub_len, device=h_sub.device, dtype=cpos_sub.dtype
                    )

                if active_idx is not None:
                    if int(pos_sub[0].shape[rope_seq_dim]) > q_sub_len:
                        pos_sub = (
                            pos_sub[0].index_select(rope_seq_dim, active_idx),
                            pos_sub[1].index_select(rope_seq_dim, active_idx),
                        )
                    if cpos_sub is not None and cpos_sub.shape[0] > int(active_idx.shape[0]):
                        cpos_sub = cpos_sub.index_select(0, active_idx)

                if pre_changed or active_idx is not None:
                    for s_cand in (site_name, post_attn_site, f"{component}.layer.{layer_idx}.attn"):
                        if s_cand in runtime.plan.spec.sites and LLM_ROPE_COS_SIN in runtime.plan.signals_for_site(s_cand, _omni_req.phase):
                            _omni_req.signals[(call_key, s_cand, LLM_ROPE_COS_SIN)] = (pos_sub[0].detach(), pos_sub[1].detach())

                q_val_sub = (
                    eff_m.valid_mask.to(h_sub.device).view(bsz_now, q_sub_len)
                    if (eff_m.has_padding and active_idx is None and eff_m.num_tokens == bsz_now * q_sub_len)
                    else None
                )
                prev_hint = None
                has_hint = (not is_recurrent) and isinstance(past_key_values, LayeredCache) and use_cache and (
                    pre_changed or active_idx is not None or q_val_sub is not None or eff_m.has_padding or past_key_values._step_valid_hint is not None
                )
                if has_hint:
                    prev_hint = past_key_values.set_step_valid_hint(q_val_sub, eff_m.host_sample_valid_counts)

                mask_sub = attention_mask
                if is_recurrent:
                    mask_sub = q_val_sub if (q_val_sub is not None and q_sub_len > 1) else None
                elif pre_changed or active_idx is not None or q_val_sub is not None:
                    if eff_m.layout == "packed_1d" and eff_m.batch_size > 1 and active_idx is None:
                        if attn_impl_getter() == "flash_attention_2":
                            mask_sub = None
                        else:
                            from omnispeed.backbones._packed_varlen import build_packed_1d_eager_mask

                            mask_sub = build_packed_1d_eager_mask(
                                eff_m.host_sample_valid_counts or (q_sub_len,),
                                q_sub_len,
                                h_sub.dtype,
                                h_sub.device,
                                sliding_window=sliding_window,
                            )
                    else:
                        mask_sub = build_causal_mask(
                            past_key_values=past_key_values,
                            layer_idx=layer_idx,
                            q_len=q_sub_len,
                            batch_size=bsz_now,
                            dtype=h_sub.dtype,
                            device=h_sub.device,
                            attn_impl=attn_impl_getter(),
                            sliding_window=sliding_window,
                            dynamic_eager_when_past_zero=has_hf_signature,
                            q_valid_mask=q_val_sub,
                        )

                try:
                    if has_post_attn and active_idx is None:
                        norm1_h = layer_mod.input_layernorm(h_sub)
                        if is_recurrent:
                            attn_out = layer_mod.linear_attn(
                                hidden_states=norm1_h, cache_params=past_key_values,
                                cache_position=cpos_sub, attention_mask=mask_sub,
                            )
                            attn_w = None
                        elif has_hf_signature:
                            sa_kw = dict(kwargs)
                            raw_sa_fwd = getattr(layer_mod.self_attn, "__dict__", {}).get("forward")
                            sa_code = getattr(getattr(raw_sa_fwd, "_fn", raw_sa_fwd or layer_mod.self_attn.forward), "__code__", None)
                            if hasattr(raw_sa_fwd, "_fn") or (
                                sa_code is not None and ("_omni_req" in sa_code.co_varnames or bool(sa_code.co_flags & 0x08))
                            ):
                                sa_kw["_omni_req"] = _omni_req
                            attn_out, attn_w = layer_mod.self_attn(
                                hidden_states=norm1_h, attention_mask=mask_sub, position_ids=None,
                                past_key_values=past_key_values, output_attentions=output_attentions,
                                use_cache=use_cache, cache_position=cpos_sub, position_embeddings=pos_sub,
                                **sa_kw,
                            )
                        else:
                            attn_out, attn_w = layer_mod.self_attn(
                                norm1_h, position_embeddings=pos_sub, attention_mask=mask_sub,
                                past_key_values=past_key_values, use_cache=use_cache, output_attentions=output_attentions,
                            )
                        h_mid = h_sub + attn_out
                        h_mid = runtime.execute_stream_site(
                            req_state=_omni_req, site=post_attn_site, timing="post",
                            call_key=call_key, hidden=h_mid, domain="llm", seq_dim=1,
                        )
                        mlp_res = layer_mod.mlp(layer_mod.post_attention_layernorm(h_mid))
                        if isinstance(mlp_res, tuple):
                            mlp_h = mlp_res[0]
                            if len(mlp_res) > 1 and mlp_res[1] is not None and _omni_req.metadata.get("_collect_router_logits", False):
                                r_dict = _omni_req.step_cache.setdefault("_moe_router_by_layer", {})
                                if (component, layer_idx) not in r_dict:
                                    pa_m = _omni_req.current_map("llm")
                                    pa_v = pa_m.valid_mask if (pa_m.has_padding and pa_m.num_tokens == int(mlp_res[1].shape[0])) else None
                                    r_dict[(component, layer_idx)] = (mlp_res[1], pa_v)
                        else:
                            mlp_h = mlp_res
                        h_out = h_mid + mlp_h
                        if not returns_tuple:
                            return h_out
                        return (h_out, attn_w if int(h_out.shape[1]) == q_sub_len else None) if output_attentions else (h_out,)
                    if has_hf_signature:
                        return orig_fn(
                            h_sub,
                            attention_mask=mask_sub,
                            position_ids=None,
                            past_key_values=past_key_values,
                            output_attentions=output_attentions,
                            use_cache=use_cache,
                            cache_position=cpos_sub,
                            position_embeddings=pos_sub,
                            _omni_req=_omni_req,
                            **kwargs,
                        )
                    return orig_fn(
                        h_sub,
                        position_embeddings=position_embeddings if not pre_changed and active_idx is None else pos_sub,
                        attention_mask=mask_sub,
                        past_key_values=past_key_values,
                        use_cache=use_cache,
                        output_attentions=output_attentions,
                    )
                finally:
                    if has_hint and isinstance(past_key_values, LayeredCache):
                        past_key_values.restore_step_valid_hint(prev_hint)

            def _run_keep_kv_wrap(h_cur: torch.Tensor, active_idx: torch.Tensor | None) -> tuple[torch.Tensor, ...]:
                assert keep_kv_runner is not None
                pos_cur, pre_chg, eff_m = _resolve_pos_emb(h_cur)
                bsz_now, q_now = int(h_cur.shape[0]), int(h_cur.shape[1])
                q_val = eff_m.valid_mask.to(h_cur.device).view(bsz_now, q_now) if eff_m.has_padding else None
                has_h = isinstance(past_key_values, LayeredCache) and use_cache and (
                    pre_chg or q_val is not None or past_key_values._step_valid_hint is not None
                )
                prev_hint = past_key_values.set_step_valid_hint(q_val, eff_m.host_sample_valid_counts) if has_h else None
                try:
                    return keep_kv_runner(
                        h_cur,
                        active_idx,
                        req_state=_omni_req,
                        position_embeddings=pos_cur,
                        past_key_values=past_key_values,
                        use_cache=use_cache,
                        output_attentions=output_attentions,
                        q_valid_mask=q_val,
                    )
                finally:
                    if has_h and isinstance(past_key_values, LayeredCache):
                        past_key_values.restore_step_valid_hint(prev_hint)

            with runtime.bind_active_request(_omni_req):
                _omni_req.step_cache["_cur_llm_layer_idx"] = layer_idx
                return runtime.execute_block_site(
                    req_state=_omni_req,
                    site=site_name,
                    call_key=call_key,
                    hidden_states=hidden_states,
                    domain="llm",
                    run_native=_run_native,
                    run_keep_kv=_run_keep_kv_wrap if keep_kv_runner is not None else None,
                    output_attentions=output_attentions,
                    seq_dim=1,
                    returns_tuple=returns_tuple,
                    in_map_override=layer_in_map,
                    pre_post_hook_fn=(lambda h_val: pre_post_hook_fn(layer_idx, h_val, _omni_req)) if pre_post_hook_fn is not None else None,
                )

        return _patched_dec

    return PatchSpec(owner=layer_mod, attr="forward", make_fn=_make_fn)


def mount_decoder_layers(
    layers: Any,
    *,
    touched_layers: Iterable[int],
    static_skips: Mapping[int, frozenset[str]],
    plan: Any,
    runtime: Any,
    rope_seq_dim: int,
    recompute_rope_fn: Callable[[torch.Tensor, Any], tuple[torch.Tensor, torch.Tensor]],
    attn_impl_getter: Callable[[], str],
    component: str = "llm",
    call_key_fn: Callable[[int], Any] = lambda idx: ("llm", idx),
    sliding_window_fn: Callable[[nn.Module], int | None] = lambda _: None,
    has_hf_signature: bool = True,
    keep_kv_runner_fn: Callable[[int, nn.Module], Callable[..., Any] | None] | None = None,
    returns_tuple: bool | None = None,
    pre_post_hook_fn: Callable[[int, torch.Tensor, RequestState], torch.Tensor] | None = None,
) -> list[PatchSpec]:
    """Mount touched decoder layers with either zero-callback static skip or dynamic block wrapper."""
    eff_returns_tuple = (
        plan.spec.components[component].decoder_returns_tuple
        if (returns_tuple is None and component in plan.spec.components)
        else (True if returns_tuple is None else returns_tuple)
    )
    patches: list[PatchSpec] = []
    for l_idx in sorted(touched_layers):
        dec_layer = layers[l_idx]
        l_site = f"{component}.layer.{l_idx}.block"
        pa_site = f"{component}.layer.{l_idx}.post_attn"
        is_rec = plan.spec.sites[l_site].state_kind == "recurrent_conv_state"
        has_pa = pa_site in plan.spec.sites and plan.has_any_binding_at(pa_site)
        if l_idx in static_skips:
            patches.extend(
                make_static_block_skip_patches(
                    dec_layer,
                    site_name=l_site,
                    active_phases=static_skips[l_idx],
                    plan=plan,
                    runtime=runtime,
                    returns_tuple=eff_returns_tuple,
                )
            )
        else:
            patches.append(
                make_decoder_layer_patch(
                    dec_layer,
                    layer_idx=l_idx,
                    site_name=l_site,
                    call_key=call_key_fn(l_idx),
                    runtime=runtime,
                    rope_seq_dim=rope_seq_dim,
                    recompute_rope_fn=recompute_rope_fn,
                    attn_impl_getter=attn_impl_getter,
                    sliding_window=sliding_window_fn(dec_layer),
                    has_hf_signature=has_hf_signature,
                    keep_kv_runner=(
                        keep_kv_runner_fn(l_idx, dec_layer)
                        if (keep_kv_runner_fn is not None and not is_rec)
                        else None
                    ),
                    returns_tuple=eff_returns_tuple,
                    is_recurrent=is_rec,
                    has_post_attn=has_pa,
                    component=component,
                    pre_post_hook_fn=pre_post_hook_fn,
                )
            )
    return patches


def slice_hidden_for_logits(
    hidden_states: torch.Tensor,
    logits_to_keep: int | torch.Tensor,
    req_state: RequestState,
    src_domain: str = "llm",
) -> torch.Tensor:
    """Slice final decoder hidden states for `lm_head` across integer/tensor `logits_to_keep` and right-padded batches."""
    dev = hidden_states.device
    bsz, s_len, width = hidden_states.shape
    eff_src = src_domain
    pre_norm = req_state.metadata.get("_norm_logits_to_keep")

    if pre_norm is not None:
        pos_2d, val_2d, req_intact = pre_norm
        aligned: OutputAlignment = gather_origin_columns(
            hidden_states,
            req_state.layout_graph,
            src_domain=eff_src,
            dst_domain="llm",
            origin_positions=pos_2d,
            request_valid_mask=val_2d,
            require_intact=bool(req_intact),
            pending_checks=req_state.metadata.setdefault("_pending_cuda_checks", []),
        )
        req_state.metadata["_last_output_alignment"] = aligned
        return aligned.tensor

    if isinstance(logits_to_keep, torch.Tensor):
        src_map = req_state.layout_graph.get_map(eff_src, 0)
        orig_len = src_map.seq_len if src_map.seq_len is not None else (src_map.num_tokens // max(1, bsz))
        norm = normalize_logits_to_keep_cold(logits_to_keep, bsz=bsz, orig_seq_len=orig_len, device=dev)
        assert norm is not None
        pos_2d, val_2d = norm
        aligned = gather_origin_columns(
            hidden_states,
            req_state.layout_graph,
            src_domain=eff_src,
            dst_domain="llm",
            origin_positions=pos_2d,
            request_valid_mask=val_2d,
            require_intact=True,
            pending_checks=req_state.metadata.setdefault("_pending_cuda_checks", []),
        )
        req_state.metadata["_last_output_alignment"] = aligned
        return aligned.tensor

    if logits_to_keep > 0:
        if req_state.phase == "train" or req_state.metadata.get("_output_origin_align", False):
            src_map = req_state.layout_graph.get_map(eff_src, 0)
            orig_len = src_map.seq_len if src_map.seq_len is not None else (src_map.num_tokens // max(1, bsz))
            k_orig = min(int(logits_to_keep), orig_len)
            pos_2d = torch.arange(orig_len - k_orig, orig_len, device=dev, dtype=torch.int64)[None, :].expand(bsz, -1)
            aligned = gather_origin_columns(
                hidden_states,
                req_state.layout_graph,
                src_domain=eff_src,
                dst_domain="llm",
                origin_positions=pos_2d,
                require_intact=bool(req_state.metadata.get("_output_require_intact", False)),
                pending_checks=req_state.metadata.setdefault("_pending_cuda_checks", []),
            )
            req_state.metadata["_last_output_alignment"] = aligned
            return aligned.tensor

        cur_m = req_state.current_map("llm")
        if req_state.phase == "prefill" and cur_m.has_padding and cur_m.pad_side == "right" and cur_m.num_tokens == bsz * s_len:
            v2 = cur_m.valid_mask.to(dev).view(bsz, s_len)
            cols = torch.arange(s_len, device=dev, dtype=torch.int64)[None, :].expand(bsz, -1)
            last_col = torch.where(v2, cols, torch.zeros_like(cols)).amax(dim=1, keepdim=True)
            first_col = torch.where(v2, cols, torch.full_like(cols, s_len)).amin(dim=1, keepdim=True)
            k_eff = min(logits_to_keep, s_len)
            raw_gather = last_col - torch.arange(k_eff - 1, -1, -1, device=dev, dtype=torch.int64)[None, :]
            in_bounds = v2.any(dim=1, keepdim=True) & (raw_gather >= first_col) & (raw_gather <= last_col)
            gathered = hidden_states.gather(1, raw_gather.clamp(0, max(0, s_len - 1))[:, :, None].expand(bsz, k_eff, width))
            return torch.where(in_bounds[:, :, None], gathered, torch.zeros_like(gathered))
        return hidden_states[:, -logits_to_keep:, :]
    return hidden_states


def make_b1_modality_map(
    *,
    domain: str,
    version: int,
    layout: str,
    num_tokens: int,
    device: torch.device,
    media_id: torch.Tensor,
    modality: torch.Tensor,
    protected: torch.Tensor,
    native_coords: torch.Tensor,
    host_protected_count: int,
    host_modality_counts: Mapping[ModalityCode, int],
    host_unprotected_modality_counts: Mapping[ModalityCode, int],
    host_media_counts: tuple[int, ...] | None,
    mass: torch.Tensor | None = None,
    merge_unit: int = 1,
    merge_group_id: torch.Tensor | None = None,
    chunk_id: torch.Tensor | None = None,
    host_chunk_counts: tuple[int, ...] | None = None,
    host_chunk_media_ids: tuple[int, ...] | None = None,
) -> ModalityMap:
    """Shared `B == 1` unpadded `ModalityMap` constructor across multimodal backbones."""
    return ModalityMap(
        domain=domain,
        version=version,
        layout=layout,
        batch_size=1,
        seq_len=num_tokens if layout == "padded_3d" else None,
        sample_id=torch.zeros(num_tokens, dtype=torch.int64, device=device),
        media_id=media_id,
        chunk_id=torch.zeros(num_tokens, dtype=torch.int64, device=device) if chunk_id is None else chunk_id,
        modality=modality,
        valid_mask=torch.ones(num_tokens, dtype=torch.bool, device=device),
        protected=protected,
        native_coords=native_coords,
        mass=torch.ones(num_tokens, dtype=torch.float32, device=device) if mass is None else mass,
        host_valid_count=num_tokens,
        host_protected_count=host_protected_count,
        host_modality_counts=host_modality_counts,
        host_unprotected_modality_counts=host_unprotected_modality_counts,
        host_media_counts=host_media_counts,
        merge_unit=merge_unit,
        merge_group_id=merge_group_id,
        host_sample_valid_counts=(num_tokens,),
        host_sample_protected_counts=(host_protected_count,),
        host_sample_unprotected_modality_counts=(host_unprotected_modality_counts,),
        host_sample_modality_counts=(host_modality_counts,),
        host_chunk_counts=host_chunk_counts,
        host_chunk_media_ids=host_chunk_media_ids,
    )


__all__ = [
    "ManagedProjection",
    "ModelSpec",
    "add_2layer_mlp_specs",
    "add_decoder_layer_specs",
    "add_encoder_layer_specs",
    "add_swiglu_ffn_specs",
    "bind_layer_projections",
    "build_causal_mask",
    "build_readout_spec",
    "locate_backbone_module",
    "make_b1_modality_map",
    "make_decoder_layer_patch",
    "make_hf_generate_patch",
    "make_hf_text_model_forward_patch",
    "make_static_block_skip_patches",
    "mount_decoder_layers",
    "parse_padded_attention_mask",
    "slice_hidden_for_logits",
    "validate_unpadded_2d_mask",
]
