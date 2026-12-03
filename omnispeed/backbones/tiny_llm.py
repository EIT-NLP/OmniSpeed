# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Pure-text minimal causal decoder (`TinyLLM`) adapter for sub-second CPU smoke tests.

Layer L2 (`omnispeed.backbones`): depends ONLY on `omnispeed.core`, `omnispeed.backbones.*`,
`torch`, and stdlib. Supports `B >= 1` left/right padding, Warm-Cache Prefill, and `gradient_checkpointing`.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from typing import Any, Callable, Mapping

import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.checkpoint import checkpoint as _torch_checkpoint

from omnispeed.backbones._packed_varlen import (
    build_packed_1d_eager_mask,
    pack_padded_llm_entry,
    run_packed_1d_varlen_attn,
    unpack_packed_llm_exit,
)
from omnispeed.backbones._qwen_mm_common import prepare_qwen_shift_labels
from omnispeed.backbones._tiny_modules import (
    TinyAttention,
    TinyCausalLMOutput,
    TinyDecoderLayer,
    TinyLLM,
    TinyLLMConfig,
    TinyMLP,
    TinyMoEMLP,
    TinyRotaryEmbedding,
    _apply_1d_rope,
    _rotate_1d_single,
    compute_tiny_moe_aux_loss,
)
from omnispeed.backbones.projection import build_decoder_fusion_groups, clear_ephemeral_on_proj
from omnispeed.backbones.spec import (
    ManagedProjection,
    ModelSpec,
    add_decoder_layer_specs,
    bind_layer_projections,
    build_causal_mask,
    build_readout_spec,
    locate_backbone_module,
    mount_decoder_layers,
    parse_padded_attention_mask,
    slice_hidden_for_logits,
)
from omnispeed.core.layout import ModalityMap
from omnispeed.core.state import LayeredCache, RequestState
from omnispeed.core.types import (
    AttnScoreQuery,
    ComponentSpec,
    LLM_ATTN_QK,
    LLM_FFN_DOWN_IN,
    LLM_FFN_IN,
    LLM_FFN_OUT,
    LLM_MOE_ROUTER_LOGITS,
    LLM_ROPE_COS_SIN,
    LayerFFNSchema,
    PatchSpec,
    ProjectionAxisSpec,
    ReadoutSpec,
    SiteSpec,
    UnsupportedGenerationModeError,
)


def build_spec(config: Mapping[str, Any] | TinyLLMConfig) -> ModelSpec:
    """Build pure-data `ModelSpec` for `TinyLLM` without instantiating weights."""
    cfg = config.to_dict() if isinstance(config, TinyLLMConfig) else dict(config)
    num_layers = int(cfg["num_hidden_layers"])
    num_heads = int(cfg["num_attention_heads"])
    num_kv_heads = int(cfg["num_key_value_heads"])
    head_dim = int(cfg["hidden_size"]) // num_heads
    inter_size = int(cfg["intermediate_size"])
    num_experts = int(cfg.get("num_experts", 0) or 0)
    ffn_schemas: tuple[LayerFFNSchema, ...] = ()
    if num_experts > 0:
        mlp_only = {int(x) for x in cfg.get("mlp_only_layers", ()) or ()}
        sparse_step = max(1, int(cfg.get("decoder_sparse_step", 1) or 1))
        top_k = int(cfg.get("num_experts_per_tok", 2) or 2)
        moe_inter = int(cfg.get("moe_intermediate_size", inter_size) or inter_size)
        sh_inter = int(cfg.get("shared_expert_intermediate_size", 0) or 0)
        ffn_schemas = tuple(
            LayerFFNSchema(
                layer_idx=i,
                is_moe=True,
                num_experts=num_experts,
                num_experts_per_tok=top_k,
                has_shared_expert=sh_inter > 0,
                moe_inter_size=moe_inter,
                shared_expert_inter_size=sh_inter,
            )
            if (i not in mlp_only and (i + 1) % sparse_step == 0)
            else LayerFFNSchema(layer_idx=i, is_moe=False, dense_inter_size=inter_size)
            for i in range(num_layers)
        )
    sites: dict[str, SiteSpec] = {}
    projections: dict[str, ProjectionAxisSpec] = {}
    add_decoder_layer_specs(
        sites,
        projections,
        num_layers=num_layers,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        inter_size=inter_size,
        ffn_schemas=ffn_schemas,
    )
    fusion_groups = build_decoder_fusion_groups(
        num_layers,
        layer_prefix="layers",
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        inter_size=inter_size,
        ffn_schemas=ffn_schemas,
    )
    return ModelSpec(
        model_type="tiny_llm",
        components={"llm": ComponentSpec(name="llm", num_layers=num_layers, rope_seq_dim=1, metadata=(("vocab_size", int(config["vocab_size"])),))},
        sites=sites,
        projections=projections,
        layer_state_types=("token_kv_cache",) * num_layers,
        fusion_groups=fusion_groups,
        ffn_schemas=ffn_schemas,
    )


_TINY_EXTRACTORS: tuple[tuple[str, str], ...] = (
    ("attn.q_proj", "self_attn.q_proj"),
    ("attn.k_proj", "self_attn.k_proj"),
    ("attn.v_proj", "self_attn.v_proj"),
    ("attn.o_proj", "self_attn.o_proj"),
    ("ffn.gate", "mlp.gate"),
    ("ffn.gate_proj", "mlp.gate_proj"),
    ("ffn.up_proj", "mlp.up_proj"),
    ("ffn.down_proj", "mlp.down_proj"),
)


def register_projections(model: TinyLLM, spec: ModelSpec) -> dict[str, ManagedProjection]:
    return bind_layer_projections(spec, "llm", model.layers, _TINY_EXTRACTORS)


def locate_module(model: TinyLLM, spec: ModelSpec, site: str, role: str = "site") -> nn.Module:
    return locate_backbone_module(spec, site, role, llm_layers=model.layers)


def get_readout(model: TinyLLM, spec: ModelSpec) -> ReadoutSpec:
    del spec
    return build_readout_spec(model.norm, model.lm_head, model.config.vocab_size)


def _resolve_tiny_map(req: RequestState, idx: int, bsz: int, q_len: int) -> ModalityMap:
    sub = req.step_cache.get(("_sub_block_map", "llm"))
    if sub is not None:
        return sub[0]
    rep = req.step_cache.get(("_replay_map", "llm"))
    if isinstance(rep, ModalityMap) and rep.num_tokens == bsz * q_len:
        return rep
    tbl = req.metadata.get("_llm_layer_in_map")
    if isinstance(tbl, dict) and idx in tbl and tbl[idx].num_tokens == bsz * q_len:
        return tbl[idx]
    return req.current_map("llm")


def install(model: TinyLLM, plan: Any, runtime: Any) -> list[PatchSpec]:
    """Build transactional instance-level `PatchSpec` list for `TinyLLM`."""
    patches: list[PatchSpec] = []
    touched_layers = set(plan.touched_layers("llm"))
    static_skip_all = plan.static_whole_block_skips("llm")

    def _recompute_1d_rope(h_sub: torch.Tensor, cur_map: ModalityMap) -> tuple[torch.Tensor, torch.Tensor]:
        coords_2d = cur_map.native_coords[0].to(h_sub.device).view(int(h_sub.shape[0]), -1)
        return model.rotary_emb(h_sub, coords_2d)

    cfg = model.config
    num_heads, num_kv_heads = cfg.num_attention_heads, cfg.num_key_value_heads
    head_dim = cfg.hidden_size // num_heads
    tag_layers = plan.layers_needing_kv_tags("llm")
    pos_layers = plan.layers_needing_kv_positions("llm") if hasattr(plan, "layers_needing_kv_positions") else frozenset()
    mass_layers = plan.layers_needing_kv_mass("llm") if hasattr(plan, "layers_needing_kv_mass") else frozenset()

    def _make_tiny_keep_kv(l_idx: int, dec_layer: nn.Module) -> Callable[..., tuple[torch.Tensor, ...]]:
        a_mod = dec_layer.self_attn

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
        ) -> tuple[torch.Tensor, ...]:
            cos, sin = position_embeddings
            bsz, q_len, _ = cur_h.shape
            base_mask = build_causal_mask(
                past_key_values=past_key_values, layer_idx=l_idx, q_len=q_len, batch_size=bsz,
                dtype=cur_h.dtype, device=cur_h.device, attn_impl="eager", q_valid_mask=q_valid_mask,
            )

            def _rope_sub(q_t: torch.Tensor, k_t: torch.Tensor, qr: torch.Tensor | None, kr: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
                if q_t.shape[2] > 0:
                    q_t = _rotate_1d_single(q_t, cos.index_select(1, qr) if qr is not None else cos, sin.index_select(1, qr) if qr is not None else sin)
                if k_t.shape[2] > 0:
                    k_t = _rotate_1d_single(k_t, cos.index_select(1, kr) if kr is not None else cos, sin.index_select(1, kr) if kr is not None else sin)
                return q_t, k_t

            return runtime.run_keep_kv_decoder_block(
                req_state=req_state, layer_idx=l_idx, hidden_states=cur_h, active_idx=active_idx,
                input_layernorm=dec_layer.input_layernorm, post_attention_layernorm=dec_layer.post_attention_layernorm,
                mlp_fn=dec_layer.mlp,
                q_proj=runtime.get_projection_or_module(f"llm.layer.{l_idx}.attn.q_proj", a_mod.q_proj),
                k_proj=runtime.get_projection_or_module(f"llm.layer.{l_idx}.attn.k_proj", a_mod.k_proj),
                v_proj=runtime.get_projection_or_module(f"llm.layer.{l_idx}.attn.v_proj", a_mod.v_proj),
                o_proj=runtime.get_projection_or_module(f"llm.layer.{l_idx}.attn.o_proj", a_mod.o_proj),
                num_heads=num_heads, num_kv_heads=num_kv_heads, head_dim=head_dim, scaling=a_mod.scaling,
                apply_rope_fn=_rope_sub, past_key_values=past_key_values, use_cache=use_cache,
                base_causal_mask=base_mask, training=a_mod.training, output_attentions=output_attentions,
            )

        return _run_keep_kv

    for l_idx, dec_layer in enumerate(model.layers):
        attn_site = f"llm.layer.{l_idx}.attn"
        ffn_site = f"llm.layer.{l_idx}.ffn"
        need_tag = l_idx in tag_layers
        need_pos = l_idx in pos_layers
        if plan.has_any_binding_at(attn_site) or plan.layer_signal_subscriptions("llm", l_idx) or need_tag or need_pos or (l_idx in mass_layers) or runtime.llm_layout == "packed_1d":
            a_mod = dec_layer.self_attn

            def _make_tiny_attn(
                orig_attn: Callable[..., Any],
                idx: int = l_idx,
                site: str = attn_site,
                am: nn.Module = a_mod,
                track_this_layer: bool = need_tag,
                track_pos_layer: bool = need_pos,
            ) -> Callable[..., Any]:
                def _patched_attn(
                    hidden_states: torch.Tensor,
                    *,
                    position_embeddings: tuple[torch.Tensor, torch.Tensor],
                    attention_mask: torch.Tensor | None = None,
                    past_key_values: Any = None,
                    use_cache: bool = False,
                    output_attentions: bool = False,
                ) -> tuple[torch.Tensor, torch.Tensor | None]:
                    req = runtime.active_request
                    if runtime.is_disabled or req is None:
                        return orig_attn(
                            hidden_states, position_embeddings=position_embeddings, attention_mask=attention_mask,
                            past_key_values=past_key_values, use_cache=use_cache, output_attentions=output_attentions,
                        )
                    cos, sin = position_embeddings
                    bsz, q_len, _ = hidden_states.shape
                    dev = hidden_states.device
                    eff_m = _resolve_tiny_map(req, idx, bsz, q_len)
                    q_val = eff_m.valid_mask.to(dev).view(bsz, q_len) if (eff_m.has_padding and eff_m.num_tokens == bsz * q_len) else None

                    def _lazy_mask() -> torch.Tensor | None:
                        if attention_mask is not None:
                            return attention_mask
                        return build_causal_mask(
                            past_key_values=past_key_values, layer_idx=idx, q_len=q_len, batch_size=bsz,
                            dtype=hidden_states.dtype, device=dev, attn_impl="eager", q_valid_mask=q_val,
                        )

                    q_p = runtime.get_projection_or_module(f"llm.layer.{idx}.attn.q_proj", am.q_proj)
                    k_p = runtime.get_projection_or_module(f"llm.layer.{idx}.attn.k_proj", am.k_proj)
                    v_p = runtime.get_projection_or_module(f"llm.layer.{idx}.attn.v_proj", am.v_proj)
                    o_p = runtime.get_projection_or_module(f"llm.layer.{idx}.attn.o_proj", am.o_proj)

                    def _rope_sub(q_t: torch.Tensor, k_t: torch.Tensor, qr: torch.Tensor | None, kr: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
                        if q_t.shape[2] > 0:
                            q_t = _rotate_1d_single(q_t, cos.index_select(1, qr) if qr is not None else cos, sin.index_select(1, qr) if qr is not None else sin)
                        if k_t.shape[2] > 0:
                            k_t = _rotate_1d_single(k_t, cos.index_select(1, kr) if kr is not None else cos, sin.index_select(1, kr) if kr is not None else sin)
                        return q_t, k_t

                    subs = plan.layer_signal_subscriptions("llm", idx, req.phase)

                    def _pop_sigs() -> None:
                        sig_done = ("_tiny_sig_done", idx)
                        need_grad = hasattr(plan, "layer_needs_autograd") and plan.layer_needs_autograd("llm", idx, req.phase)
                        if not subs or (sig_done in req.step_cache and not need_grad):
                            return
                        wanted_set = {s for _, ss in subs for s in ss}
                        for s_name, ss in subs:
                            if LLM_ROPE_COS_SIN in ss:
                                req.signals[(idx, s_name, LLM_ROPE_COS_SIN)] = (cos.detach(), sin.detach())
                        has_score_q = any(isinstance(s, AttnScoreQuery) for s in wanted_set)
                        need_qk_here = (LLM_ATTN_QK in wanted_set and not need_grad) or has_score_q
                        if not need_qk_here:
                            if torch.is_grad_enabled() or req.phase == "train":
                                req.step_cache[sig_done] = True
                            return
                        try:
                            with torch.set_grad_enabled(bool(need_grad and torch.is_grad_enabled())):
                                q_pre = q_p.project(hidden_states).view(bsz, q_len, num_heads, head_dim).transpose(1, 2)
                                q_post = _rotate_1d_single(q_pre, cos, sin)
                                need_pre = any(getattr(s, "pre_rope", False) for s in wanted_set)
                                kv_val_m: torch.Tensor | None = None
                                if idx in req.kv4_step_k:
                                    k_post = req.kv4_step_k[idx]
                                    kv_val_m = req.kv4_step_val.get(idx)
                                    k_pre = (
                                        k_p.project(hidden_states).view(bsz, q_len, num_kv_heads, head_dim).transpose(1, 2)
                                        if need_pre
                                        else None
                                    )
                                elif eff_m.layout == "packed_1d" and eff_m.batch_size > 1:
                                    k_pre = k_p.project(hidden_states).view(bsz, q_len, num_kv_heads, head_dim).transpose(1, 2)
                                    k_post = _rotate_1d_single(k_pre, cos, sin)
                                    if not need_pre:
                                        k_pre = None
                                elif use_cache and isinstance(past_key_values, LayeredCache):
                                    kv_val_m = past_key_values.get_kv_valid_mask(idx)
                                    k_post = (
                                        past_key_values._k_store[idx]
                                        if past_key_values.mode == "dynamic"
                                        else past_key_values.get_static_bshd_buffers(idx)[0][:, : past_key_values.layer_length(idx)].transpose(1, 2)
                                    )
                                    k_pre = (
                                        k_p.project(hidden_states).view(bsz, q_len, num_kv_heads, head_dim).transpose(1, 2)
                                        if (need_pre and past_key_values.layer_length(idx) <= q_len)
                                        else None
                                    )
                                else:
                                    k_pre = k_p.project(hidden_states).view(bsz, q_len, num_kv_heads, head_dim).transpose(1, 2)
                                    k_post = _rotate_1d_single(k_pre, cos, sin)
                                    kv_val_m = q_val
                                if k_post is not None:
                                    for s_name, ss in subs:
                                        if LLM_ATTN_QK in ss and not need_grad:
                                            req.signals[(idx, s_name, LLM_ATTN_QK)] = (q_post.detach(), k_post.detach())
                                    runtime.populate_llm_signals(
                                        req, call_key=idx, sites_and_signals=subs, q_pre_rope=q_pre, q_post_rope=q_post,
                                        k_all_post_rope=k_post, k_all_pre_rope=k_pre, mmap=eff_m.to_device(dev),
                                        scaling=am.scaling, kv_valid_mask=kv_val_m,
                                    )
                                    if torch.is_grad_enabled() or req.phase == "train":
                                        req.step_cache[sig_done] = True
                        finally:
                            clear_ephemeral_on_proj(q_p, k_p)

                    def _run_tiny_native() -> tuple[torch.Tensor, Any]:
                        if eff_m.layout == "packed_1d" and eff_m.batch_size > 1 and use_cache and isinstance(past_key_values, LayeredCache):
                            return run_packed_1d_varlen_attn(
                                a_mod=am, layer_idx=idx, hidden_packed=hidden_states, position_embeddings=position_embeddings,
                                rotate_single_fn=lambda _m, t, c, s: _rotate_1d_single(t, c, s),
                                q_proj_fn=q_p.project, k_proj_fn=k_p.project, v_proj_fn=v_p.project, o_proj_fn=o_p.project,
                                num_heads=num_heads, num_kv_heads=num_kv_heads, head_dim=head_dim,
                                sample_counts=eff_m.host_sample_valid_counts or (q_len,),
                                pad_side=eff_m.pad_side, past_key_values=past_key_values, use_cache=True, req_state=req,
                            )
                        return orig_attn(
                            hidden_states, position_embeddings=position_embeddings, attention_mask=attention_mask,
                            past_key_values=past_key_values, use_cache=use_cache, output_attentions=output_attentions,
                        )

                    return runtime.execute_attn_site(
                        req_state=req, site=site, layer_idx=idx, call_key=idx, hidden_states=hidden_states, domain="llm",
                        run_native_attn=_run_tiny_native,
                        q_proj=q_p, k_proj=k_p, v_proj=v_p, o_proj=o_p, num_heads=num_heads, num_kv_heads=num_kv_heads,
                        head_dim=head_dim, scaling=am.scaling, apply_rope_fn=_rope_sub, past_key_values=past_key_values,
                        use_cache=use_cache, base_causal_mask_fn=_lazy_mask, track_kv_tags=track_this_layer,
                        track_kv_pos=track_pos_layer, output_attentions=output_attentions,
                        training=am.training, populate_signals_fn=_pop_sigs if subs else None,
                    )

                return _patched_attn

            patches.append(PatchSpec(owner=a_mod, attr="forward", make_fn=_make_tiny_attn))

        has_ffn_sig = any(
            sig in (LLM_FFN_IN, LLM_FFN_DOWN_IN, LLM_FFN_OUT, LLM_MOE_ROUTER_LOGITS)
            for _, sigs in plan.layer_signal_subscriptions("llm", l_idx)
            for sig in sigs
        )
        is_moe_layer = l_idx < len(plan.spec.ffn_schemas) and plan.spec.ffn_schemas[l_idx].is_moe
        if plan.has_any_binding_at(ffn_site) or has_ffn_sig or is_moe_layer:
            m_mod = dec_layer.mlp

            def _make_tiny_mlp(
                orig_mlp: Callable[[torch.Tensor], Any],
                idx: int = l_idx,
                site: str = ffn_site,
                mm: nn.Module = m_mod,
                moe_flag: bool = is_moe_layer,
            ) -> Callable[[torch.Tensor], Any]:
                def _patched_mlp(x: torch.Tensor) -> Any:
                    req = runtime.active_request
                    if runtime.is_disabled or req is None:
                        return orig_mlp(x)
                    subs_now = plan.layer_signal_subscriptions("llm", idx, req.phase) if moe_flag else ()
                    want_router = any(LLM_MOE_ROUTER_LOGITS in ss for _, ss in subs_now)
                    need_grad = bool(moe_flag and hasattr(plan, "layer_needs_autograd") and plan.layer_needs_autograd("llm", idx, req.phase))

                    last_router: list[Any] = [None, False, False]

                    def _publish_router(r_val: torch.Tensor | None) -> None:
                        if want_router and r_val is not None:
                            val_r = r_val if need_grad else r_val.detach()
                            for s_name, ss in subs_now:
                                if LLM_MOE_ROUTER_LOGITS in ss:
                                    req.signals[(idx, s_name, LLM_MOE_ROUTER_LOGITS)] = val_r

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
                            if (want_router or req.metadata.get("_collect_router_logits", False)) and r_t is None and hasattr(mm, "gate"):
                                r_t = mm.gate(x_in.reshape(-1, int(x_in.shape[-1])))
                                last_router[0] = r_t
                            if r_t is not None and req.metadata.get("_collect_router_logits", False):
                                full_toks = int(x.numel() // max(1, int(x.shape[-1])))
                                in_toks = int(x_in.numel() // max(1, int(x_in.shape[-1])))
                                if in_toks == full_toks and x.ndim == 3:
                                    in_m_map = req.metadata.get("_llm_layer_in_map", {}).get(idx) or req.current_map("llm")
                                    r_v1 = in_m_map.valid_mask if (in_m_map.has_padding and in_m_map.num_tokens == full_toks) else None
                                else:
                                    r_v1 = None
                                req.step_cache.setdefault("_moe_router_by_layer", {})[("llm", idx)] = (r_t, r_v1)
                            _publish_router(r_t)
                        return out_raw

                    def _record_tiny_router(r_t: torch.Tensor) -> None:
                        last_router[0] = r_t
                        last_router[1] = True
                        last_router[2] = True
                        if moe_flag:
                            if req.metadata.get("_collect_router_logits", False):
                                full_toks = int(x.numel() // max(1, int(x.shape[-1])))
                                in_toks = int(r_t.shape[0])
                                if in_toks == full_toks and x.ndim == 3:
                                    in_m_map = req.metadata.get("_llm_layer_in_map", {}).get(idx) or req.current_map("llm")
                                    r_v1 = in_m_map.valid_mask if (in_m_map.has_padding and in_m_map.num_tokens == full_toks) else None
                                else:
                                    r_v1 = None
                                req.step_cache.setdefault("_moe_router_by_layer", {})[("llm", idx)] = (r_t, r_v1)
                            _publish_router(r_t)

                    out_t = runtime.execute_ffn_site(
                        req_state=req, site=site, call_key=idx, hidden_states=x, domain="llm", run_native_ffn=_run_ffn_tensor,
                        gate_proj=runtime.get_projection_or_module(f"llm.layer.{idx}.ffn.gate_proj", getattr(mm, "gate_proj", None)),
                        up_proj=runtime.get_projection_or_module(f"llm.layer.{idx}.ffn.up_proj", getattr(mm, "up_proj", None)),
                        down_proj=runtime.get_projection_or_module(f"llm.layer.{idx}.ffn.down_proj", getattr(mm, "down_proj", None)),
                        act_fn=F.silu, inter_size=cfg.intermediate_size, seq_dim=1,
                        moe_module=mm if moe_flag else None,
                        record_router_fn=_record_tiny_router if moe_flag else None,
                    )
                    if moe_flag:
                        r_logits = last_router[0]
                        if not bool(last_router[2]):
                            req.step_cache.get("_moe_router_by_layer", {}).pop(("llm", idx), None)
                        if last_router[1] or hasattr(mm, "experts"):
                            return out_t, r_logits
                    return out_t

                return _patched_mlp

            patches.append(PatchSpec(owner=m_mod, attr="forward", make_fn=_make_tiny_mlp))

    patches.extend(
        mount_decoder_layers(
            model.layers,
            touched_layers=touched_layers,
            static_skips=static_skip_all,
            plan=plan,
            runtime=runtime,
            rope_seq_dim=1,
            recompute_rope_fn=_recompute_1d_rope,
            attn_impl_getter=lambda: "eager",
            call_key_fn=lambda idx: idx,
            has_hf_signature=False,
            keep_kv_runner_fn=_make_tiny_keep_kv,
        )
    )

    def _make_model_forward(orig_forward: Callable[..., Any]) -> Callable[..., Any]:
        def _patched_forward(
            input_ids: torch.Tensor,
            attention_mask: torch.Tensor | None = None,
            position_ids: torch.Tensor | None = None,
            past_key_values: Any = None,
            labels: torch.Tensor | None = None,
            use_cache: bool | None = None,
            output_attentions: bool = False,
            output_hidden_states: bool = False,
            logits_to_keep: int | torch.Tensor = 0,
            output_router_logits: bool | None = None,
        ) -> TinyCausalLMOutput:
            if runtime.is_disabled:
                return orig_forward(
                    input_ids, attention_mask, position_ids, past_key_values,
                    labels, use_cache, output_attentions, output_hidden_states, logits_to_keep,
                    output_router_logits=output_router_logits,
                )
            bsz, raw_q_len = input_ids.shape
            dev = input_ids.device
            want_router = model.config.output_router_logits if output_router_logits is None else bool(output_router_logits)
            do_cache = False if (model.gradient_checkpointing and model.training) else (
                model.config.use_cache if use_cache is None else use_cache
            )
            if do_cache:
                if past_key_values is None:
                    past_key_values = runtime.create_cache(raw_q_len=raw_q_len)
                elif not isinstance(past_key_values, LayeredCache):
                    raise UnsupportedGenerationModeError("Mounted TinyLLM requires LayeredCache for past_key_values.")

            lc_ref = past_key_values if isinstance(past_key_values, LayeredCache) else None
            phase = runtime.resolve_forward_phase(training=model.training, cache=lc_ref)
            q_valid_2d, pad_side, sample_valid_cnts, has_pad = parse_padded_attention_mask(
                attention_mask, batch_size=bsz, raw_q_len=raw_q_len, device=dev, phase=phase
            )
            req_state = runtime.enter_forward(
                phase=phase,
                cache=lc_ref,
                raw_inputs={"input_ids": input_ids, "attention_mask": attention_mask, "labels": labels},
                embed_tokens_fn=model.embed_tokens,
            )

            try:
                if want_router and getattr(model.config, "num_experts", 0) > 0:
                    req_state.metadata["_collect_router_logits"] = True
                past_seen = past_key_values.get_seq_length() if isinstance(past_key_values, LayeredCache) else 0
                prev_deltas = past_key_values.rope_deltas if isinstance(past_key_values, LayeredCache) else None
                if position_ids is None:
                    local_deltas = torch.tensor(
                        [[c - raw_q_len] for c in sample_valid_cnts], dtype=torch.int64
                    ).to(device=dev, non_blocking=True)
                    if phase == "decode" and isinstance(past_key_values, LayeredCache):
                        clk = (
                            past_key_values.get_logical_clock_tensor(dev).view(1, 1)
                            if past_key_values.mode == "static"
                            else torch.full((1, 1), past_seen, dtype=torch.int64, device=dev)
                        )
                        d_eff = prev_deltas.to(dev) if prev_deltas is not None else torch.zeros((bsz, 1), dtype=torch.int64, device=dev)
                        position_ids = clk + d_eff + torch.arange(raw_q_len, device=dev, dtype=torch.int64)[None, :]
                    else:
                        local_pos = (
                            (q_valid_2d.to(torch.int64).cumsum(dim=1) - 1).clamp(min=0)
                            if q_valid_2d is not None
                            else torch.arange(raw_q_len, device=dev, dtype=torch.int64)[None, :].expand(bsz, -1)
                        )
                        if past_seen > 0:
                            base_d = prev_deltas.to(dev) if prev_deltas is not None else torch.zeros((bsz, 1), dtype=torch.int64, device=dev)
                            position_ids = local_pos + (past_seen + base_d)
                            if isinstance(past_key_values, LayeredCache):
                                past_key_values.rope_deltas = base_d + local_deltas
                        else:
                            position_ids = local_pos
                            if isinstance(past_key_values, LayeredCache):
                                past_key_values.rope_deltas = local_deltas

                eff_val = q_valid_2d if q_valid_2d is not None else torch.ones((bsz, raw_q_len), dtype=torch.bool, device=dev)
                cols = torch.arange(raw_q_len, device=dev, dtype=torch.int64)[None, :].expand(bsz, -1)
                last_valid = torch.where(eff_val, cols, torch.zeros_like(cols)).amax(dim=1, keepdim=True)
                prot_mask = eff_val & (cols == last_valid)
                sample_prot_cnts: tuple[int, ...] = (1,) * bsz
                host_prot_cnt = bsz

                orig_shift_labels, sup_pred = prepare_qwen_shift_labels(
                    labels, q_valid_2d if has_pad else None, req_state=req_state,
                    logits_to_keep=logits_to_keep, bsz=bsz, raw_q_len=raw_q_len, dev=dev,
                )
                if sup_pred is not None:
                    prot_mask = prot_mask | (eff_val & sup_pred)
                    sample_prot_cnts = tuple(int(v) for v in prot_mask.sum(dim=1).detach().cpu().tolist())  # check_public: allow-cold-sync
                    host_prot_cnt = sum(sample_prot_cnts)

                req_state.register_domain(
                    ModalityMap.for_text_only(
                        domain="llm", version=0, batch_size=bsz, seq_len=raw_q_len, device=dev,
                        protected_mask=prot_mask, host_protected_count=host_prot_cnt, position_ids=position_ids,
                        valid_mask=q_valid_2d, pad_side=pad_side, host_sample_valid_counts=sample_valid_cnts,
                        host_sample_protected_counts=sample_prot_cnts,
                    )
                )
                runtime.notify_hot_path_enter()

                hidden = model.embed_tokens(input_ids)
                cur_map = req_state.current_map("llm")
                packed_1d_pad_side: str | None = None
                if (
                    runtime.llm_layout == "packed_1d"
                    and phase in ("prefill", "train")
                    and not output_attentions
                    and not output_hidden_states
                    and cur_map.layout == "padded_3d"
                    and (bsz > 1 or cur_map.has_padding)
                    and (not isinstance(past_key_values, LayeredCache) or past_key_values.logical_clock == 0)
                ):
                    hidden, norm_pos, cur_map, packed_1d_pad_side = pack_padded_llm_entry(
                        hidden_states=hidden, position_ids_norm=position_ids,
                        cur_map=cur_map, req_state=req_state, rope_seq_dim=1,
                    )
                    pos_emb = model.rotary_emb(hidden, norm_pos)
                    loop_bsz = 1
                else:
                    pos_emb = model.rotary_emb(hidden, position_ids)
                    loop_bsz = bsz
                cur_map_ver = cur_map.version
                all_hidden: list[torch.Tensor] | None = [] if output_hidden_states else None
                all_attns: list[torch.Tensor | None] | None = [] if output_attentions else None
                layer_in_maps: dict[int, ModalityMap] = {}
                req_state.metadata["_llm_layer_in_map"] = layer_in_maps
                use_gc = bool(model.gradient_checkpointing and model.training)

                with runtime.bind_active_request(req_state):
                    for i, layer in enumerate(model.layers):
                        layer_in_maps[i] = cur_map
                        if all_hidden is not None:
                            all_hidden.append(hidden)
                        q_now = int(hidden.shape[1])
                        q_val_now = cur_map.valid_mask.to(dev).view(loop_bsz, q_now) if cur_map.has_padding else None
                        past_has_pad = isinstance(past_key_values, LayeredCache) and past_key_values.get_kv_valid_mask(i) is not None
                        layer_mask = None
                        if i not in static_skip_all or phase not in static_skip_all[i]:
                            if packed_1d_pad_side is not None and cur_map.layout == "packed_1d" and cur_map.batch_size > 1:
                                layer_mask = build_packed_1d_eager_mask(
                                    cur_map.host_sample_valid_counts or (q_now,), q_now, hidden.dtype, dev
                                )
                            elif (isinstance(past_key_values, LayeredCache) and past_key_values.mode == "static") or q_val_now is not None or past_has_pad:
                                layer_mask = build_causal_mask(
                                    past_key_values=past_key_values, layer_idx=i, q_len=q_now, batch_size=loop_bsz,
                                    dtype=hidden.dtype, device=dev, attn_impl="eager",
                                    dynamic_eager_when_past_zero=False, q_valid_mask=q_val_now,
                                )

                        prev_hint = (
                            past_key_values.set_step_valid_hint(q_val_now, cur_map.host_sample_valid_counts)
                            if (do_cache and isinstance(past_key_values, LayeredCache) and q_val_now is not None)
                            else None
                        )
                        extra_kw = {"_omni_req": req_state} if i in touched_layers else {}
                        try:
                            if use_gc:
                                gc_anch = hidden.new_zeros((), requires_grad=True) if (torch.is_grad_enabled() and not hidden.requires_grad) else None

                                def _gc_tiny(*gc_a: Any, _i: int = i, _lyr: nn.Module = layer, _pe: Any = pos_emb, _m: Any = layer_mask, _kw: dict[str, Any] = extra_kw) -> Any:
                                    h_in = gc_a[0]
                                    with runtime.bind_active_request(req_state):
                                        req_state.step_cache["_cur_llm_layer_idx"] = _i
                                        out_l = _lyr(
                                            h_in, position_embeddings=_pe, attention_mask=_m, past_key_values=None,
                                            use_cache=False, output_attentions=output_attentions, **_kw,
                                        )
                                        r_ent = req_state.step_cache.get("_moe_router_by_layer", {}).get(("llm", _i))
                                        if r_ent is not None and isinstance(r_ent[0], torch.Tensor):
                                            return ("__omni_gc_moe_t__", r_ent[0], *out_l) if isinstance(out_l, tuple) else ("__omni_gc_moe_s__", r_ent[0], out_l)
                                        return out_l

                                gc_in = (hidden, gc_anch) if gc_anch is not None else (hidden,)
                                out = _torch_checkpoint(
                                    _gc_tiny, *gc_in, use_reentrant=bool(getattr(model, "_gc_use_reentrant", False))
                                )
                                if isinstance(out, tuple) and len(out) >= 3 and out[0] in ("__omni_gc_moe_t__", "__omni_gc_moe_s__"):
                                    gc_r = out[1]
                                    out = out[2:] if out[0] == "__omni_gc_moe_t__" else out[2]
                                    prev_e = req_state.step_cache["_moe_router_by_layer"][("llm", i)]
                                    req_state.step_cache["_moe_router_by_layer"][("llm", i)] = (gc_r, prev_e[1])
                            else:
                                out = layer(
                                    hidden, position_embeddings=pos_emb, attention_mask=layer_mask,
                                    past_key_values=past_key_values, use_cache=do_cache, output_attentions=output_attentions, **extra_kw
                                )
                        finally:
                            if q_val_now is not None and do_cache and isinstance(past_key_values, LayeredCache):
                                past_key_values.restore_step_valid_hint(prev_hint)

                        hidden = out[0]
                        if all_attns is not None:
                            all_attns.append(out[1] if len(out) > 1 else None)
                        latest_map = req_state.current_map("llm")
                        if latest_map.version != cur_map_ver:
                            cur_map = latest_map
                            cur_map_ver = latest_map.version
                            pos_emb = _recompute_1d_rope(hidden, latest_map)

                hidden = model.norm(hidden)
                if packed_1d_pad_side is not None:
                    hidden = unpack_packed_llm_exit(
                        hidden_packed=hidden, cur_map=req_state.current_map("llm"),
                        req_state=req_state, pad_side=packed_1d_pad_side,
                    )
                if all_hidden is not None:
                    all_hidden.append(hidden)
                logits = model.lm_head(slice_hidden_for_logits(hidden, logits_to_keep, req_state))

                router_tup: tuple[torch.Tensor, ...] | None = None
                aux_loss: torch.Tensor | None = None
                if want_router:
                    by_l = req_state.step_cache.get("_moe_router_by_layer", {})
                    if by_l:
                        ord_items = [by_l[k] for k in sorted(by_l.keys(), key=lambda x: int(x[1]) if isinstance(x, tuple) else int(x))]
                        router_tup = tuple(r for r, _ in ord_items if isinstance(r, torch.Tensor))
                        aux_loss = compute_tiny_moe_aux_loss(
                            ord_items, num_experts=model.config.num_experts,
                            top_k=model.config.num_experts_per_tok,
                        )
                    else:
                        r_list = req_state.step_cache.get("_moe_router_logits_list", [])
                        router_tup = tuple(r_list)
                        if router_tup:
                            fin_m = req_state.current_map("llm")
                            fin_val = fin_m.valid_mask.to(dev) if fin_m.has_padding else None
                            aux_loss = compute_tiny_moe_aux_loss(
                                router_tup, num_experts=model.config.num_experts,
                                top_k=model.config.num_experts_per_tok, valid_mask_2d=fin_val,
                            )

                loss = None
                if labels is not None and orig_shift_labels is not None:
                    compact_shift = runtime.align_shift_labels(
                        req_state=req_state, src_domain="llm", src_version=0, dst_domain="llm",
                        orig_shift_labels=orig_shift_labels, logits_to_keep=logits_to_keep,
                    )
                    loss = F.cross_entropy(logits.reshape(-1, model.config.vocab_size), compact_shift.reshape(-1), ignore_index=-100)
                    if aux_loss is not None:
                        loss = loss + model.config.router_aux_loss_coef * aux_loss
                    loss = runtime.apply_loss_hooks(req_state, loss, {"logits": logits})

                if do_cache and isinstance(past_key_values, LayeredCache):
                    past_key_values.advance_logical_clock(raw_q_len)
                runtime.finish_forward(req_state, is_grad_enabled=torch.is_grad_enabled())
                return TinyCausalLMOutput(
                    loss=loss,
                    logits=logits,
                    past_key_values=past_key_values if do_cache else None,
                    hidden_states=tuple(all_hidden) if all_hidden is not None else None,
                    attentions=tuple(all_attns) if all_attns is not None else None,
                    router_logits=router_tup,
                    aux_loss=aux_loss,
                )
            except Exception:
                if isinstance(past_key_values, LayeredCache):
                    past_key_values.corrupted = True
                runtime.abort_forward(req_state)
                raise

        return _patched_forward

    def _make_model_generate(orig_generate: Callable[..., Any]) -> Callable[..., Any]:
        @torch.no_grad()
        def _patched_generate(
            input_ids: torch.Tensor,
            *,
            attention_mask: torch.Tensor | None = None,
            max_new_tokens: int = 4,
            past_key_values: Any = None,
            use_cache: bool = True,
        ) -> torch.Tensor:
            if runtime.is_disabled:
                return orig_generate(
                    input_ids, attention_mask=attention_mask, max_new_tokens=max_new_tokens,
                    past_key_values=past_key_values, use_cache=use_cache,
                )
            if not use_cache:
                raise UnsupportedGenerationModeError("Mounted TinyLLM.generate requires use_cache=True.")
            cache = runtime.create_cache(raw_q_len=int(input_ids.shape[1]), max_new_tokens=max_new_tokens) if past_key_values is None else past_key_values
            if not isinstance(cache, LayeredCache):
                raise UnsupportedGenerationModeError("past_key_values must be a LayeredCache.")
            runtime.begin_generation_session()
            try:
                generated, cur_input, cur_mask = input_ids, input_ids, attention_mask
                for step_idx in range(max_new_tokens):
                    runtime.begin_prefill() if step_idx == 0 else runtime.begin_decode()
                    out = model(cur_input, attention_mask=cur_mask, past_key_values=cache, use_cache=True)
                    if step_idx == 0 and cache.request_state is not None:
                        f_map = cache.request_state.current_map("llm")
                        if f_map.has_padding and f_map.pad_side == "right" and f_map.seq_len is not None:
                            v2 = f_map.valid_mask.to(out.logits.device).view(input_ids.shape[0], f_map.seq_len)
                            cols = torch.arange(f_map.seq_len, device=out.logits.device, dtype=torch.int64)[None, :].expand_as(v2)
                            last_col = torch.where(v2, cols, torch.zeros_like(cols)).amax(dim=1, keepdim=True)
                            cur_input = out.logits.gather(1, last_col[:, :, None].expand(-1, 1, out.logits.shape[-1])).argmax(dim=-1)
                        else:
                            cur_input = out.logits[:, -1:, :].argmax(dim=-1)
                    else:
                        cur_input = out.logits[:, -1:, :].argmax(dim=-1)
                    generated = torch.cat([generated, cur_input], dim=1)
                    if cur_mask is not None:
                        cur_mask = torch.cat([cur_mask, torch.ones((input_ids.shape[0], 1), dtype=cur_mask.dtype, device=cur_mask.device)], dim=1)
                return generated
            finally:
                runtime.end_generation_session(cache)

        return _patched_generate

    patches.append(PatchSpec(owner=model, attr="forward", make_fn=_make_model_forward))
    patches.append(PatchSpec(owner=model, attr="generate", make_fn=_make_model_generate))
    return patches


__all__ = [
    "TinyAttention",
    "TinyCausalLMOutput",
    "TinyDecoderLayer",
    "TinyLLM",
    "TinyLLMConfig",
    "TinyMLP",
    "TinyMoEMLP",
    "TinyRotaryEmbedding",
    "build_spec",
    "get_readout",
    "install",
    "locate_module",
    "register_projections",
]
