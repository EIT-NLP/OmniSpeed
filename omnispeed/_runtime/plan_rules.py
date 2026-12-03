# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Static effect inference and cross-site compatibility validation rules for `bind()`.

Layer L4 (`omnispeed._runtime.plan_rules`): internal companion to `omnispeed._runtime.plan`.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

from omnispeed._runtime.op_ctx import is_all as _is_all
from omnispeed._runtime.resources import validate_replace_and_quant_conflicts
from omnispeed.backbones import ModelSpec
from omnispeed.core.compressor import SiteBinding
from omnispeed.core.regions import parse_window_pattern, region_overlap_2d, scope_atoms, scopes_overlap
from omnispeed.core.types import (
    Action,
    ActionEffectSpec,
    AttnScoreQuery,
    BackendCapabilityError,
    ConfigValidationError,
    KVPrune,
    LLM_ATTN_QK,
    LLM_MOE_ROUTER_LOGITS,
    LLM_ROPE_COS_SIN,
    LayerStateKind,
    PROJ_IN,
    PlanConflictError,
    Quant,
    Replace,
    Skip,
    TokenPrune,
)


def infer_static_effect(action: Action) -> ActionEffectSpec:
    if isinstance(action, TokenPrune):
        return ActionEffectSpec(
            action_kind="token_prune",
            repack_merger_unit=action.repack_merger_unit,
            continuous_positions=(action.position_policy == "weighted_mean"),
            is_restore=(action.kind == "restore"),
            restore_from_site=action.restore_from_site,
        )
    if isinstance(action, KVPrune):
        return ActionEffectSpec(action_kind="kv_prune")
    if isinstance(action, Skip):
        reg = action.region
        is_all = (
            _is_all(reg.token_scope)
            and reg.query_scope is None
            and _is_all(reg.heads)
            and _is_all(reg.channels)
            and (reg.state_groups is None or _is_all(reg.state_groups))
            and (reg.experts is None or _is_all(reg.experts))
        )
        return ActionEffectSpec(
            action_kind="skip",
            target=reg.target,
            token_scope_is_all=is_all,
            token_scope_all_tokens=(_is_all(reg.token_scope) and reg.query_scope is None),
            kv_mode=action.kv_mode,
            uses_kv_scope=(not _is_all(reg.kv_scope)),
            channel_axis=(reg.channel_axis if not _is_all(reg.channels) else None),
            uses_query_scope=(reg.query_scope is not None),
            uses_partial_heads=(not _is_all(reg.heads)),
            uses_partial_state_groups=(reg.state_groups is not None and not _is_all(reg.state_groups)),
            uses_experts=(reg.experts is not None),
        )
    if isinstance(action, Replace):
        reg = action.region
        uses_pos = False
        uses_kv_sc = not _is_all(reg.kv_scope)
        if action.replace_kind == "pattern_replace" and action.variant != "custom_pattern":
            wpat = parse_window_pattern(action)
            uses_pos = wpat.coord_mode == "source"
            uses_kv_sc = uses_kv_sc or (wpat.sink_size > 0 and wpat.sink_referential == "kv_scope")
        p_dict = dict(action.params)
        return ActionEffectSpec(
            action_kind="replace",
            target=reg.target,
            replace_kind=action.replace_kind,
            replace_variant=action.variant,
            effective_state=action.effective_state,
            uses_kv_scope=uses_kv_sc,
            uses_kv_positions=uses_pos,
            channel_axis=reg.channel_axis,
            uses_query_scope=(reg.query_scope is not None),
            uses_partial_heads=(not _is_all(reg.heads)),
            uses_partial_state_groups=(reg.state_groups is not None and not _is_all(reg.state_groups)),
            has_state_converter=bool(p_dict.get("has_state_converter", False)),
            uses_experts=(reg.experts is not None and not _is_all(reg.experts)) or (action.variant == "moe_topk"),
        )
    if isinstance(action, Quant):
        return ActionEffectSpec(action_kind="quant", target=action.target_kind)
    return ActionEffectSpec(action_kind="quant")


def _stream_order_key(site_spec: Any, spec: ModelSpec, timing: str) -> tuple[str, int]:
    comp_name = site_spec.component
    comp_spec = spec.components.get(comp_name)
    s_grp = comp_spec.stream_group if (comp_spec is not None and comp_spec.stream_group is not None) else comp_name
    s_ord = comp_spec.stream_order if comp_spec is not None else 100
    sub_off = 0 if timing == "pre" else (2 if site_spec.kind == "post_attn" else 3)
    if site_spec.kind == "projector" and timing == "post":
        return (f"{comp_name}_post", 0)
    return (s_grp, s_ord * 10_000 + int(site_spec.layer_idx or 0) * 4 + sub_off)


def validate_effect_against_site(
    eff: ActionEffectSpec,
    binding: SiteBinding,
    site_spec: Any,
    spec: ModelSpec,
    effective_state: LayerStateKind,
    workload: str,
) -> None:
    comp_spec = spec.components.get(site_spec.component)
    is_frontend = bool(comp_spec.is_frontend) if comp_spec is not None else False

    if eff.action_kind == "token_prune":
        if binding.timing not in site_spec.allow_token_prune_timings:
            raise PlanConflictError(
                f"TokenPrune at ({binding.site!r}, timing={binding.timing!r}) is forbidden; "
                f"allowed timings: {site_spec.allow_token_prune_timings}."
            )
    elif eff.action_kind == "skip":
        if binding.timing != "pre":
            raise PlanConflictError(f"Skip at {binding.site!r} requires timing='pre', got {binding.timing!r}.")
        if eff.target in ("block", "attn", "ffn") and site_spec.kind != eff.target:
            raise PlanConflictError(
                f"Skip(target={eff.target!r}) cannot bind to site {binding.site!r} (kind={site_spec.kind!r})."
            )
        if is_frontend and site_spec.kind == "block" and not eff.token_scope_is_all:
            raise PlanConflictError(
                f"Frontend tower site {binding.site!r} only supports whole-block Skip(token_scope='all')."
            )
        if effective_state == "recurrent_conv_state":
            if eff.kv_mode is not None or eff.uses_kv_scope or eff.uses_query_scope or eff.uses_partial_heads:
                raise PlanConflictError(
                    f"recurrent_conv_state site {binding.site!r} forbids kv_mode, kv_scope != 'all', query_scope, and heads != 'all' "
                    "(use state_groups + token_scope instead)."
                )
            if (
                eff.token_scope_is_all
                and eff.target in ("block", "attn")
                and workload in ("infer", "rl")
                and "prefill" in binding.phases
                and "decode" not in binding.phases
            ):
                raise PlanConflictError(
                    f"Prefill-only whole-{eff.target} Skip on recurrent_conv_state site {binding.site!r} leaves uninitialized "
                    "recurrent/conv state for Decode; include 'decode' in phases."
                )
        elif site_spec.kind == "ffn" and eff.kv_mode is not None:
            raise PlanConflictError(f"FFN site {binding.site!r} is stateless and forbids kv_mode={eff.kv_mode!r}.")
        elif effective_state == "token_kv_cache" and eff.target in ("block", "attn") and not eff.uses_kv_scope:
            if eff.uses_partial_state_groups:
                raise PlanConflictError(
                    f"token_kv_cache site {binding.site!r} does not have linear-attention state_groups; use heads=... instead."
                )
            if not eff.token_scope_is_all and eff.kv_mode not in ("drop", "keep"):
                raise PlanConflictError(
                    f"Partial {eff.target!r} Skip on token_kv_cache site {binding.site!r} must specify kv_mode='drop' or 'keep'."
                )
            if (
                eff.token_scope_is_all
                and eff.kv_mode == "drop"
                and workload in ("infer", "rl")
                and "prefill" in binding.phases
                and "decode" not in binding.phases
            ):
                raise PlanConflictError(
                    f"Whole-{eff.target} Skip(kv_mode='drop') at {binding.site!r} leaves 0 KV entries after prefill; include 'decode' in phases."
                )
    elif eff.action_kind == "replace":
        if binding.timing != "pre":
            raise PlanConflictError(f"Replace at {binding.site!r} requires timing='pre', got {binding.timing!r}.")
        if eff.target in ("block", "attn", "ffn") and site_spec.kind != eff.target:
            raise PlanConflictError(
                f"Replace(target={eff.target!r}) cannot bind to site {binding.site!r} (kind={site_spec.kind!r})."
            )
        if eff.replace_kind == "pattern_replace" and effective_state != "token_kv_cache" and not is_frontend:
            raise PlanConflictError(f"pattern_replace at {binding.site!r} requires 'token_kv_cache', got {effective_state!r}.")
        if effective_state == "recurrent_conv_state" and (eff.uses_query_scope or eff.uses_partial_heads):
            raise PlanConflictError(
                f"Replace on recurrent_conv_state site {binding.site!r} forbids query_scope and heads != 'all'."
            )
    elif eff.action_kind == "kv_prune":
        if effective_state != "token_kv_cache":
            raise PlanConflictError(f"KVPrune at {binding.site!r} requires 'token_kv_cache', got {effective_state!r}.")
        if binding.timing != "post":
            raise PlanConflictError(f"KVPrune at {binding.site!r} requires timing='post', got {binding.timing!r}.")
        if workload == "train" or "train" in binding.phases:
            raise PlanConflictError(f"KVPrune at {binding.site!r} is an inference cache operation and cannot run in 'train'.")
    elif eff.action_kind == "quant" and eff.target == "kv_cache":
        if effective_state == "recurrent_conv_state":
            raise PlanConflictError(f"Quant(target_kind='kv_cache') is invalid on recurrent_conv_state site {binding.site!r}.")

    is_moe_layer = (
        site_spec.component == "llm"
        and site_spec.layer_idx is not None
        and site_spec.layer_idx < len(spec.ffn_schemas)
        and spec.ffn_schemas[site_spec.layer_idx].is_moe
    )
    is_moe_topk = eff.action_kind == "replace" and eff.replace_variant == "moe_topk"
    if eff.uses_experts or is_moe_topk:
        if not is_moe_layer or site_spec.kind != "ffn":
            raise BackendCapabilityError(f"Region.experts / moe_topk at {binding.site!r} requires a Sparse-MoE FFN site.")
        if workload in ("train", "rl") or "train" in binding.phases:
            raise BackendCapabilityError(
                f"MoE Region.experts / moe_topk at {binding.site!r} is inference-only in OmniSpeed v1.0 (rejected under workload={workload!r})."
            )
    if is_moe_layer and site_spec.kind == "ffn":
        if eff.action_kind == "replace" and not is_moe_topk:
            raise BackendCapabilityError(
                f"Dense SwiGLU FFN Replace is unsupported on Sparse-MoE layer {binding.site!r}."
            )
        if eff.action_kind == "quant":
            raise BackendCapabilityError(
                f"Expert FFN WeightQuant is unsupported on Sparse-MoE layer {binding.site!r} (quantize attn.*_proj instead)."
            )
        if eff.action_kind == "skip" and eff.channel_axis in ("ffn_channel", "rank"):
            raise BackendCapabilityError(
                f"Dense SwiGLU channel Skip ({eff.channel_axis!r}) is unsupported on Sparse-MoE layer {binding.site!r}."
            )

    if (
        spec.loop_spec is not None
        and spec.model_type != "tiny_loop_llm"
        and site_spec.component == "llm"
        and site_spec.layer_idx is not None
        and site_spec.layer_idx in spec.loop_spec.body_layers
    ):
        if site_spec.kind == "attn":
            if eff.action_kind == "replace":
                raise BackendCapabilityError(
                    f"HF Loop body layer {binding.site!r} does not yet support attention Replace ({eff.replace_kind!r})."
                )
            all_toks = eff.token_scope_is_all if eff.token_scope_all_tokens is None else eff.token_scope_all_tokens
            if eff.action_kind == "skip" and (eff.uses_query_scope or eff.uses_kv_scope or not all_toks):
                raise BackendCapabilityError(
                    f"HF Loop body layer {binding.site!r} only supports global head Skip (token_scope='all', query_scope=None, kv_scope='all')."
                )
        if site_spec.kind == "block" and eff.action_kind == "skip" and (not eff.token_scope_is_all or binding.rounds != "all"):
            raise BackendCapabilityError(
                f"HF Loop body layer {binding.site!r} only supports whole-block BlockDropSkip across rounds='all'."
            )


def validate_plan_entries(
    raw_entries: Sequence[Any],
    spec: ModelSpec,
    eff_states_by_phase: Mapping[str, tuple[LayerStateKind, ...]],
    workload: str,
) -> None:
    """Validate individual site effects plus cross-site layer, recurrent, side-path, grid_locked, and Restore rules."""
    slot_writers: dict[tuple[str, str, str, Any], list[Any]] = {}
    blk_skip_phases: dict[tuple[str, int], set[str]] = {}
    sub_or_sig_phases: dict[tuple[str, int], set[str]] = {}
    temp_merge_slots: dict[str, list[tuple[str, set[str]]]] = {}
    perm_prune_slots: list[tuple[str, str, set[str]]] = []
    restore_reqs: list[tuple[str, str, str, tuple[str, ...]]] = []
    rec_skip_by_slot: dict[tuple[str, str], list[Skip]] = {}
    rec_op_by_slot: dict[tuple[str, str], list[Replace]] = {}

    if workload in ("infer", "rl") and "prefill" in eff_states_by_phase and "decode" in eff_states_by_phase:
        p_st_list = eff_states_by_phase["prefill"]
        d_st_list = eff_states_by_phase["decode"]
        converted_layers: set[int] = set()
        for e in raw_entries:
            s_sp = spec.sites[e.binding.site]
            if s_sp.component == "llm" and s_sp.layer_idx is not None:
                for ef in (*e.binding.declared_effects, *(infer_static_effect(a) for a in e.binding.static_actions)):
                    if ef.has_state_converter:
                        converted_layers.add(s_sp.layer_idx)
        for l_i, (ps, ds) in enumerate(zip(p_st_list, d_st_list)):
            if ps != ds and l_i not in converted_layers:
                raise PlanConflictError(
                    f"Layer llm.layer.{l_i} switches state_kind between prefill ({ps!r}) and decode ({ds!r}) "
                    "without an explicit state converter (`has_state_converter=True`)."
                )

    for entry in raw_entries:
        b = entry.binding
        s_spec = spec.sites[b.site]
        comp_spec = spec.components.get(s_spec.component)
        is_frontend = bool(comp_spec.is_frontend) if comp_spec is not None else False

        if b.rounds != "all":
            max_r = comp_spec.max_rounds if comp_spec is not None else 1
            if max_r <= 1 or any(r >= max_r for r in b.rounds):
                raise ConfigValidationError(
                    f"SiteBinding.rounds={b.rounds!r} at {b.site!r} exceeds component {s_spec.component!r} max_rounds={max_r}."
                )

        if is_frontend and s_spec.kind in ("attn", "ffn") and not any(
            isinstance(a, Quant) for a in b.static_actions
        ):
            raise PlanConflictError(
                f"Frontend sublayer site {b.site!r} is not mounted as a dynamic hook; bind to '{s_spec.component}.layer[i].block' instead."
            )
        if b.signals and b.timing == "pre":
            bad_pre_sigs = [sig for sig in b.signals if sig not in (LLM_ROPE_COS_SIN, PROJ_IN)]
            if bad_pre_sigs:
                raise PlanConflictError(
                    f"Signal subscription {bad_pre_sigs!r} at ({b.site!r}, timing='pre') is invalid; intra-layer signals require timing='post'."
                )
        if is_frontend:
            for sig in b.signals:
                if isinstance(sig, AttnScoreQuery) and (
                    sig.query_mode != "all" or sig.reduce_heads != "mean" or sig.pre_rope
                ):
                    raise BackendCapabilityError(
                        f"Frontend encoder site {b.site!r} does not support {sig!r}; use ENC_ATTN_MASS / "
                        "ENC_ATTN_VMASS / ENC_ATTN_NODIAG or AttnScoreQuery(query_mode='all', reduce_heads='mean')."
                    )
        if LLM_MOE_ROUTER_LOGITS in b.signals:
            if not (
                s_spec.component == "llm"
                and s_spec.layer_idx is not None
                and s_spec.layer_idx < len(spec.ffn_schemas)
                and spec.ffn_schemas[s_spec.layer_idx].is_moe
            ):
                raise BackendCapabilityError(
                    f"Signal LLM_MOE_ROUTER_LOGITS at {b.site!r} requires a Sparse-MoE layer."
                )

        for ph in b.phases:
            ph_states = eff_states_by_phase.get(ph, spec.layer_state_types)
            eff_state = (
                ph_states[s_spec.layer_idx]
                if (s_spec.component == "llm" and s_spec.layer_idx is not None and s_spec.layer_idx < len(ph_states))
                else s_spec.state_kind
            )
            if eff_state == "recurrent_conv_state" and any(isinstance(sig, AttnScoreQuery) for sig in b.signals):
                raise PlanConflictError(
                    f"AttnScoreQuery signal subscription is unsupported on recurrent_conv_state site {b.site!r}."
                )

            all_effs = (*b.declared_effects, *(infer_static_effect(a) for a in b.static_actions))
            for eff in all_effs:
                validate_effect_against_site(eff, b, s_spec, spec, eff_state, workload)
            if (
                spec.loop_spec is not None
                and spec.model_type != "tiny_loop_llm"
                and s_spec.component == "llm"
                and s_spec.layer_idx is not None
                and s_spec.layer_idx in spec.loop_spec.body_layers
                and b.signals
                and any(isinstance(sg, AttnScoreQuery) or getattr(sg, "name", "").startswith("llm_attn_") for sg in b.signals)
            ):
                raise BackendCapabilityError(
                    f"HF Loop body layer {b.site!r} does not yet publish attention signals ({b.signals!r})."
                )

        for st_act in b.static_actions:
            if (
                isinstance(st_act, Skip)
                and st_act.region.query_scope is None
                and isinstance(st_act.region.token_scope, str)
                and st_act.region.token_scope in ("post_vision_text", "post_media_text")
            ):
                raise PlanConflictError(
                    f"Row/channel/state_group Skip at {b.site!r} does not support token_scope={st_act.region.token_scope!r} "
                    "(use 'text' or full-attention route query_scope)."
                )
            if (
                isinstance(st_act, Skip)
                and st_act.region.target == "ffn"
                and not _is_all(st_act.region.channels)
                and isinstance(st_act.region.token_scope, str) and st_act.region.token_scope == "system"
            ):
                raise PlanConflictError(
                    f"FFN channel/rank Skip at {b.site!r} does not support token_scope='system' "
                    "(system tokens are routed with the 'text' FFN bucket; use token_scope='text')."
                )
            is_rec_attn = (
                s_spec.component == "llm"
                and s_spec.kind == "attn"
                and s_spec.layer_idx is not None
                and s_spec.layer_idx in spec.recurrent_state_specs
            )
            if isinstance(st_act, (Skip, Replace)) and (st_act.region.state_groups is not None or is_rec_attn):
                if st_act.region.state_groups is not None and (
                    s_spec.layer_idx is None or s_spec.layer_idx not in spec.recurrent_state_specs
                ):
                    raise PlanConflictError(
                        f"Region.state_groups is only valid on recurrent_conv_state layers, got {b.site!r}."
                    )
                if s_spec.layer_idx is not None and s_spec.layer_idx in spec.recurrent_state_specs:
                    n_sg = spec.recurrent_state_specs[s_spec.layer_idx].num_state_groups
                    if isinstance(st_act.region.state_groups, tuple) and any(
                        g < 0 or g >= n_sg for g in st_act.region.state_groups
                    ):
                        raise ConfigValidationError(
                            f"Region.state_groups={st_act.region.state_groups!r} out of range [0, {n_sg}) at {b.site!r}."
                        )
                    for ph in b.phases:
                        if isinstance(st_act, Skip):
                            rec_skip_by_slot.setdefault((b.site, ph), []).append(st_act)
                        elif st_act.replace_kind == "operator_replace":
                            rec_op_by_slot.setdefault((b.site, ph), []).append(st_act)

        all_effs_once = (*b.declared_effects, *(infer_static_effect(a) for a in b.static_actions))
        for eff in all_effs_once:
            if eff.action_kind == "token_prune":
                if eff.is_restore:
                    if not eff.restore_from_site or eff.restore_from_site not in spec.sites:
                        raise PlanConflictError(
                            f"Restore at {b.site!r} references unknown restore_from_site={eff.restore_from_site!r}."
                        )
                    restore_reqs.append((b.site, b.timing, eff.restore_from_site, b.phases))
                elif eff.is_temporary_merge or any(
                    isinstance(sa, TokenPrune) and sa.kind == "merge" for sa in b.static_actions
                ):
                    temp_merge_slots.setdefault(b.site, []).append((b.timing, set(b.phases)))
                else:
                    perm_prune_slots.append((b.site, b.timing, set(b.phases)))

                for sp in spec.side_paths:
                    if not sp.active_by_default:
                        continue
                    sp_src_comp = spec.components.get(sp.source_domain)
                    same_pipe = (
                        comp_spec is not None
                        and comp_spec.stream_group is not None
                        and sp_src_comp is not None
                        and sp_src_comp.stream_group == comp_spec.stream_group
                    )
                    touches_sp = (
                        s_spec.component == sp.source_domain
                        or b.site in sp.export_sites
                        or b.site in sp.inject_sites
                        or same_pipe
                    )
                    if touches_sp:
                        if eff.custom_transform and not sp.allow_custom_transform:
                            raise PlanConflictError(
                                f"CustomTransform TokenPrune at {b.site!r} is incompatible with active co_indexed_linear side-path {sp.name!r}."
                            )
                        if (eff.is_temporary_merge or any(isinstance(sa, TokenPrune) and sa.kind == "merge" for sa in b.static_actions)) and not sp.allow_linear_merge:
                            raise PlanConflictError(
                                f"LinearMerge at {b.site!r} is forbidden by co_indexed_linear side-path {sp.name!r}."
                            )

        if s_spec.layer_idx is not None:
            lk = (s_spec.component, s_spec.layer_idx)
            if s_spec.kind == "block" and any(e.action_kind == "skip" and e.target == "block" for e in all_effs_once):
                blk_skip_phases.setdefault(lk, set()).update(b.phases)
            if (
                (s_spec.kind in ("attn", "ffn", "post_attn") and any(e.action_kind != "quant" for e in all_effs_once))
                or b.signals
            ):
                sub_or_sig_phases.setdefault(lk, set()).update(b.phases)
        if b.mode != "read_only":
            r_keys = (None,) if b.rounds == "all" else b.rounds
            for ph in b.phases:
                for rk in r_keys:
                    slot_writers.setdefault((b.site, b.timing, ph, rk), []).append(entry)

    for (s_name, ph), r_skips in rec_skip_by_slot.items():
        l_idx = spec.sites[s_name].layer_idx
        n_sg = spec.recurrent_state_specs[l_idx].num_state_groups if (l_idx is not None and l_idx in spec.recurrent_state_specs) else 64
        for i in range(len(r_skips)):
            for j in range(i + 1, len(r_skips)):
                if region_overlap_2d(r_skips[i].region, r_skips[j].region, n_sg, is_attn=True):
                    raise PlanConflictError(
                        f"2D overlapping state_groups Skip rules at ({s_name!r}, phase={ph!r}): "
                        f"{r_skips[i].region!r} vs {r_skips[j].region!r}."
                    )
            for rep in rec_op_by_slot.get((s_name, ph), ()):
                if region_overlap_2d(r_skips[i].region, rep.region, n_sg, is_attn=True):
                    raise PlanConflictError(
                        f"2D overlapping state_groups Skip and Replace rules at ({s_name!r}, phase={ph!r}): "
                        f"{r_skips[i].region!r} vs {rep.region!r}."
                    )

    restored_temp_merges: set[tuple[str, str]] = set()
    for r_site, r_timing, src_site, r_phases in restore_reqs:
        cand_srcs = temp_merge_slots.get(src_site, [])
        src_phs = set().union(*(phs for _, phs in cand_srcs)) if cand_srcs else set()
        if not set(r_phases).issubset(src_phs):
            raise PlanConflictError(
                f"Restore at {r_site!r} (phases={r_phases}) requires an upstream temporary merge (`is_temporary_merge=True`) at {src_site!r}."
            )
        r_stream, r_ord = _stream_order_key(spec.sites[r_site], spec, r_timing)
        for src_timing, phs in cand_srcs:
            overlap_phs = set(r_phases) & phs
            if not overlap_phs:
                continue
            src_stream, src_ord = _stream_order_key(spec.sites[src_site], spec, src_timing)
            if r_stream != src_stream:
                raise PlanConflictError(
                    f"Restore at ({r_site!r}, {r_timing!r}) crosses incompatible token stream from ({src_site!r}, {src_timing!r})."
                )
            if r_ord <= src_ord:
                raise PlanConflictError(
                    f"Restore at ({r_site!r}, {r_timing!r}) must execute strictly after ({src_site!r}, {src_timing!r})."
                )
            if spec.sites[r_site].component == spec.sites[src_site].component:
                for ph_ok in overlap_phs:
                    restored_temp_merges.add((src_site, ph_ok))
            for sp in spec.side_paths:
                if not sp.active_by_default:
                    continue
                for exp_site in sp.export_sites:
                    if exp_site not in spec.sites:
                        continue
                    exp_stream, exp_ord = _stream_order_key(spec.sites[exp_site], spec, "post")
                    if exp_stream == src_stream and src_ord <= exp_ord < r_ord:
                        raise PlanConflictError(
                            f"Temporary Merge -> Restore bubble [{src_site!r} -> {r_site!r}] crosses side-path export "
                            f"{exp_site!r} ({sp.name!r}); restore before {exp_site!r} or use permanent group-aligned Select/Merge."
                        )
            for p_site, p_timing, p_phs in perm_prune_slots:
                if not (overlap_phs & p_phs):
                    continue
                p_stream, p_ord = _stream_order_key(spec.sites[p_site], spec, p_timing)
                if p_stream == src_stream and src_ord <= p_ord <= r_ord:
                    raise PlanConflictError(
                        f"Permanent TokenPrune at ({p_site!r}, {p_timing!r}) is forbidden inside temporary Restore bubble [{src_site!r} -> {r_site!r}]."
                    )

    for p_site, _, p_phs in perm_prune_slots:
        s_sp = spec.sites[p_site]
        c_sp = spec.components.get(s_sp.component)
        if s_sp.grid_locked or (c_sp is not None and c_sp.grid_locked):
            raise PlanConflictError(
                f"Site {p_site!r} belongs to grid_locked component {s_sp.component!r}; permanent TokenPrune is forbidden "
                "(use temporary Merge -> Restore inside the tower, or prune at 'projector' / 'llm')."
            )
    for m_site, m_list in temp_merge_slots.items():
        s_sp = spec.sites[m_site]
        c_sp = spec.components.get(s_sp.component)
        if s_sp.grid_locked or (c_sp is not None and c_sp.grid_locked):
            for _, phs in m_list:
                for ph in phs:
                    if (m_site, ph) not in restored_temp_merges:
                        raise PlanConflictError(
                            f"Temporary Merge at {m_site!r} (phase={ph!r}) in grid_locked component {s_sp.component!r} "
                            "must be paired with a downstream Restore before tower exit."
                        )

    for lk, b_phs in blk_skip_phases.items():
        overlap = b_phs & sub_or_sig_phases.get(lk, set())
        if overlap:
            raise PlanConflictError(
                f"Layer {lk[0]}.layer.{lk[1]} combines block-level Skip with sublayer (.attn/.ffn) or signal bindings in phases {sorted(overlap)}."
            )
    for (s_name, timing, ph, _rk), writers in slot_writers.items():
        if len(writers) > 1 and any(w.binding.mode == "exclusive" for w in writers):
            raise PlanConflictError(
                f"Multiple mutating bindings conflict with mode='exclusive' at ({s_name!r}, {timing!r}, phase={ph!r})."
            )
    for (s_name, timing, ph, rk), writers in list(slot_writers.items()):
        if rk is not None:
            all_r_writers = slot_writers.get((s_name, timing, ph, None), [])
            comb = writers + all_r_writers
            if len(comb) > 1 and any(w.binding.mode == "exclusive" for w in comb):
                raise PlanConflictError(
                    f"Exclusive binding conflict across rounds at ({s_name!r}, {timing!r}, phase={ph!r}, round={rk})."
                )

    has_cont = any(
        eff.continuous_positions
        for e in raw_entries
        for eff in (*e.binding.declared_effects, *(infer_static_effect(a) for a in e.binding.static_actions))
    )
    _validate_moe_expert_rules(raw_entries, spec)
    _validate_kv_quant_rules(raw_entries, spec, workload)
    _validate_token_prune_slot_collisions(slot_writers)
    validate_replace_and_quant_conflicts(raw_entries, spec, workload, has_cont)


def _validate_kv_quant_rules(raw_entries: Sequence[Any], spec: ModelSpec, workload: str) -> None:
    """Validate golden single-path KIVI KV-4bit params and strict static orthogonality matrix."""
    from omnispeed.core._kv_quant_cache import KV4LayerSpec
    from omnispeed.core.types import BackendCapabilityError, KVPrune

    kvq_by_layer: dict[int, KV4LayerSpec] = {}
    for entry in raw_entries:
        b = entry.binding
        s_sp = spec.sites[b.site]
        for act in b.static_actions:
            if not (isinstance(act, Quant) and act.target_kind == "kv_cache"):
                continue
            if workload in ("train", "rl"):
                raise BackendCapabilityError(
                    f"Quant(target_kind='kv_cache') at {b.site!r} is inference-only and unsupported under workload={workload!r}."
                )
            if s_sp.component != "llm" or s_sp.kind != "attn" or s_sp.layer_idx is None:
                raise PlanConflictError(f"Quant(target_kind='kv_cache') requires an 'llm.layer.*.attn' site, got {b.site!r}.")
            if s_sp.state_kind != "token_kv_cache":
                raise PlanConflictError(
                    f"Quant(target_kind='kv_cache') at {b.site!r} requires state_kind='token_kv_cache', got {s_sp.state_kind!r}."
                )
            if "sliding_window" in s_sp.tags:
                raise PlanConflictError(
                    f"Quant(target_kind='kv_cache') at {b.site!r} is incompatible with native sliding_window attention."
                )
            if spec.loop_spec is not None and s_sp.layer_idx in spec.loop_spec.body_layers:
                raise BackendCapabilityError(
                    f"Quant(target_kind='kv_cache') at {b.site!r} is incompatible with LoopSpec body layer {s_sp.layer_idx}."
                )
            p_map = dict(act.params)
            k_spec = KV4LayerSpec(
                bits=int(act.bits),
                group_size=int(act.group_size or 32),
                residual_length=int(p_map.get("residual_length", 128)),
                scheme=str(act.scheme),
                symmetric=bool(act.symmetric),
            )
            l_idx = int(s_sp.layer_idx)
            head_dim: int | None = None
            if l_idx < len(spec.layer_schemas) and spec.layer_schemas[l_idx].head_dim > 0:
                head_dim = int(spec.layer_schemas[l_idx].head_dim)
            else:
                qp = spec.projections.get(f"llm.layer.{l_idx}.attn.q_proj")
                if qp is not None and qp.unit_size > 0:
                    head_dim = int(qp.unit_size)
            if head_dim is not None and (head_dim % k_spec.group_size) != 0:
                raise ConfigValidationError(
                    f"KV-4bit group_size={k_spec.group_size} does not divide head_dim={head_dim} at {b.site!r}."
                )
            prev = kvq_by_layer.get(l_idx)
            if prev is not None and prev != k_spec:
                raise PlanConflictError(f"Conflicting KV-4bit Quant specs on layer {l_idx}: {prev!r} vs {k_spec!r}.")
            kvq_by_layer[l_idx] = k_spec

    if not kvq_by_layer:
        return

    if spec.loop_spec is not None:
        raise BackendCapabilityError("Quant(target_kind='kv_cache') is not supported on multi-round LoopSpec backbones.")

    for entry in raw_entries:
        b = entry.binding
        s_sp = spec.sites[b.site]
        if s_sp.component != "llm" or s_sp.layer_idx is None or int(s_sp.layer_idx) not in kvq_by_layer:
            continue
        l_idx = int(s_sp.layer_idx)
        for act in b.static_actions:
            if isinstance(act, Replace) and act.region.target == "attn":
                raise PlanConflictError(
                    f"Quant(target_kind='kv_cache') at layer {l_idx} is incompatible with same-layer attention Replace ({act.variant!r})."
                )
            if isinstance(act, Skip) and act.region.target == "attn":
                if act.region.query_scope is not None or not _is_all(act.region.kv_scope):
                    raise PlanConflictError(
                        f"Quant(target_kind='kv_cache') at layer {l_idx} is incompatible with attention routing Skip ({act.region!r})."
                    )
                if act.kv_mode == "drop":
                    raise PlanConflictError(
                        f"Quant(target_kind='kv_cache') at layer {l_idx} is incompatible with Skip(target='attn', kv_mode='drop')."
                    )
            if isinstance(act, KVPrune):
                if "decode" in b.phases:
                    raise PlanConflictError(f"Quant(target_kind='kv_cache') at layer {l_idx} is incompatible with Decode KVPrune.")
                if act.kind == "merge" or not _is_all(act.heads) or (
                    act.keep_indices is not None and int(act.keep_indices.ndim) == 2 and not act.batch_aligned
                ):
                    raise PlanConflictError(
                        f"Quant(target_kind='kv_cache') at layer {l_idx} only supports 1D or batch_aligned=True Prefill KVPrune(kind='evict', heads='all')."
                    )
        if "decode" in b.phases and any(isinstance(sig, AttnScoreQuery) or sig == LLM_ATTN_QK for sig in b.signals):
            raise PlanConflictError(
                f"Quant(target_kind='kv_cache') at layer {l_idx} does not support Decode AttnScoreQuery / LLM_ATTN_QK subscriptions."
            )
        for eff in b.declared_effects:
            if eff.action_kind == "kv_prune" and "decode" in b.phases:
                raise PlanConflictError(f"Quant(target_kind='kv_cache') at layer {l_idx} is incompatible with Decode KVPrune.")
            if eff.action_kind == "replace" and eff.target == "attn":
                raise PlanConflictError(
                    f"Quant(target_kind='kv_cache') at layer {l_idx} is incompatible with same-layer attention Replace."
                )
            if eff.action_kind == "skip" and eff.target == "attn" and (eff.uses_query_scope or eff.uses_kv_scope):
                raise PlanConflictError(
                    f"Quant(target_kind='kv_cache') at layer {l_idx} is incompatible with attention routing Skip."
                )


def _validate_moe_expert_rules(raw_entries: Sequence[Any], spec: ModelSpec) -> None:
    """Validate atomic-scope MoE expert mask unions, `moe_topk` overlaps, and whole-FFN conflicts."""
    import torch as _torch

    by_slot: dict[tuple[str, str], dict[str, list[Any]]] = {}
    for entry in raw_entries:
        b = entry.binding
        s_sp = spec.sites[b.site]
        if not (
            s_sp.component == "llm"
            and s_sp.kind == "ffn"
            and s_sp.layer_idx is not None
            and s_sp.layer_idx < len(spec.ffn_schemas)
            and spec.ffn_schemas[s_sp.layer_idx].is_moe
        ):
            continue
        for act in b.static_actions:
            for ph in b.phases:
                bucket = by_slot.setdefault((b.site, ph), {"exp_skips": [], "whole_skips": [], "topk_reps": []})
                if isinstance(act, Skip) and act.region.target == "ffn":
                    if act.region.experts is not None:
                        if isinstance(act.region.experts, _torch.Tensor):
                            raise ConfigValidationError(
                                f"1D Tensor Region.experts at {b.site!r} is unsupported in OmniSpeed v1.0; use tuple[int, ...] or 'all'."
                            )
                        bucket["exp_skips"].append(act)
                    elif _is_all(act.region.channels):
                        bucket["whole_skips"].append(act)
                elif isinstance(act, Replace) and act.region.target == "ffn" and act.variant == "moe_topk":
                    if act.region.experts not in (None, "all"):
                        raise ConfigValidationError(
                            f"Replace(variant='moe_topk') at {b.site!r} expects Region.experts=None (or 'all'), got {act.region.experts!r}."
                        )
                    p_d = dict(act.params)
                    if "top_k" not in p_d or int(p_d["top_k"]) < 1:
                        raise ConfigValidationError(
                            f"Replace(variant='moe_topk') at {b.site!r} requires positive int params['top_k'], got {p_d!r}."
                        )
                    bucket["topk_reps"].append(act)

    all_atoms = scope_atoms("all") or frozenset()
    for (s_name, ph), bucket in by_slot.items():
        exp_skips: list[Skip] = bucket["exp_skips"]
        whole_skips: list[Skip] = bucket["whole_skips"]
        topk_reps: list[Replace] = bucket["topk_reps"]
        if not exp_skips and not topk_reps:
            continue
        l_idx = int(spec.sites[s_name].layer_idx)
        schema = spec.ffn_schemas[l_idx]
        n_exp = int(schema.num_experts)
        k_full = min(int(schema.num_experts_per_tok), max(1, n_exp))

        for sk in exp_skips:
            if isinstance(sk.region.experts, tuple) and any(int(e) < 0 or int(e) >= n_exp for e in sk.region.experts):
                raise ConfigValidationError(
                    f"Region.experts={sk.region.experts!r} out of range [0, {n_exp}) at {s_name!r}."
                )
        for rep in topk_reps:
            rk = int(dict(rep.params)["top_k"])
            if rk > k_full:
                raise ConfigValidationError(
                    f"Replace(variant='moe_topk', top_k={rk}) exceeds native num_experts_per_tok={k_full} at {s_name!r}."
                )
        for i in range(len(topk_reps)):
            for j in range(i + 1, len(topk_reps)):
                if scopes_overlap(topk_reps[i].region.token_scope, topk_reps[j].region.token_scope):
                    raise PlanConflictError(
                        f"Overlapping Replace(variant='moe_topk') rules at ({s_name!r}, phase={ph!r}): "
                        f"{topk_reps[i].region!r} vs {topk_reps[j].region!r}."
                    )
        for ws in whole_skips:
            for act in (*exp_skips, *topk_reps):
                if scopes_overlap(ws.region.token_scope, act.region.token_scope):
                    raise PlanConflictError(
                        f"Whole-FFN Skip conflicts with MoE expert routing rule at ({s_name!r}, phase={ph!r}): "
                        f"{ws.region!r} vs {act.region!r}."
                    )

        for atom in all_atoms:
            dis_union: set[int] = set()
            eff_k = k_full
            for sk in exp_skips:
                sk_atoms = scope_atoms(sk.region.token_scope)
                if sk_atoms is None or atom in sk_atoms:
                    if _is_all(sk.region.experts):
                        dis_union.update(range(n_exp))
                    elif isinstance(sk.region.experts, tuple):
                        dis_union.update(int(e) for e in sk.region.experts)
            for rep in topk_reps:
                rep_atoms = scope_atoms(rep.region.token_scope)
                if rep_atoms is None or atom in rep_atoms:
                    eff_k = min(eff_k, int(dict(rep.params)["top_k"]))
            avail = n_exp - len(dis_union)
            if avail < max(1, eff_k):
                raise PlanConflictError(
                    f"MoE expert union leaves only {avail} available experts (< effective top_k={eff_k}) "
                    f"for scope atom {atom!r} at ({s_name!r}, phase={ph!r})."
                )


def _validate_token_prune_slot_collisions(slot_writers: Mapping[tuple[str, str, str, Any], list[Any]]) -> None:
    """Reject >=2 permanent/select TokenPrune writers colliding onto the same `(site, timing, phase, round)`."""
    for (s_name, timing, ph, _rk), writers in slot_writers.items():
        if len(writers) < 2:
            continue
        prune_writers = []
        for w in writers:
            effs = (*w.binding.declared_effects, *(infer_static_effect(a) for a in w.binding.static_actions))
            if any(ef.action_kind == "token_prune" and not ef.is_restore for ef in effs):
                prune_writers.append(w)
        if len(prune_writers) > 1:
            raise PlanConflictError(
                f"Multiple TokenPrune bindings collide at ({s_name!r}, timing={timing!r}, phase={ph!r}); "
                "adjust `prune_layer`/`site` or disable `auto_snap_full_attn`."
            )


__all__ = [
    "_stream_order_key",
    "infer_static_effect",
    "validate_effect_against_site",
    "validate_plan_entries",
]
