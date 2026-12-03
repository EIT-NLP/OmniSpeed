# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Sublayer Attention execution (`Skip` + `WindowAttentionReplace` + `KVPrune` + `kv_src_pos`).

Layer L4 (`omnispeed._runtime.attn`): internal companion to `omnispeed.runtime` & `omnispeed._runtime.ops`.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from dataclasses import replace as dc_replace
from typing import Any, Callable, Hashable, Literal, Sequence

import torch

from omnispeed._runtime.op_ctx import actions_equal, default_scope, extract_round_idx, is_all, trace_scope_str

from omnispeed._runtime.attn_pattern import execute_attn_pattern_and_skips
from omnispeed._runtime.attn_keep_kv import build_step_src_pos_2d
from omnispeed._runtime.ops import (
    _disabled_set_from_subunits,
    _kv_cut_mask_2d,
    _scope_hash_key,
    compute_needed_kv_heads_for_prefill,
)
from omnispeed.compressors.ops import ATTN_KEEP_KV_SKIP_OP, ATTN_ROUTE_SKIP_OP
from omnispeed.core.layout import ModalityMap
from omnispeed.core.regions import IndexSelection
from omnispeed.core.state import LayeredCache, RequestState
from omnispeed.core.types import (
    ConfigValidationError,
    KVPrune,
    LLM_ATTN_IN,
    LLM_ATTN_O_IN,
    LLM_ATTN_OUT,
    LLM_ATTN_QK,
    PlanConflictError,
    Quant,
    Replace,
    ScopeSpec,
    Skip,
)


def _has_tensor_scope(reg: Any) -> bool:
    return any(isinstance(x, (torch.Tensor, IndexSelection)) for x in (reg.token_scope, reg.query_scope, reg.kv_scope))


def execute_attn_skips(
    rt: Any,
    *,
    req_state: RequestState,
    site: str,
    layer_idx: int,
    hidden: torch.Tensor,
    domain: str,
    skips: Sequence[Skip],
    q_proj: Any,
    k_proj: Any,
    v_proj: Any,
    o_proj: Any,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    scaling: float,
    apply_rope_fn: Callable[..., tuple[torch.Tensor, torch.Tensor]],
    past_key_values: Any,
    use_cache: bool,
    base_causal_mask: torch.Tensor | None = None,
    base_causal_mask_fn: Callable[[], torch.Tensor | None] | None = None,
    dropout_p: float = 0.0,
    training: bool = False,
    track_kv_tags: bool = False,
    track_kv_pos: bool = False,
    in_map: ModalityMap | None = None,
    is_replay: bool = False,
    round_idx: int | None = None,
    attn_output_gate: Literal["none", "sigmoid", "silu"] = "none",
    q_norm_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    k_norm_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    capture_o_in_cb: Callable[[torch.Tensor], None] | None = None,
    capture_qk_cb: Callable[[torch.Tensor, torch.Tensor], None] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Execute `*.attn` `Skip` actions (`MWOP` head/route cuts, `IndexSelection` sparse KV, `ShortV / OpSkip`)."""
    from omnispeed._runtime.ops import (
        build_step_kv_tags,
        mark_request_vision_presence,
        scope_mask_2d,
    )

    dev = hidden.device
    seq_len = int(hidden.shape[1])
    mmap = (in_map if in_map is not None else req_state.current_map(domain)).to_device(dev)
    mark_request_vision_presence(req_state, mmap)

    if (
        len(skips) == 1
        and isinstance(skips[0].region.kv_scope, IndexSelection)
        and (skips[0].kv_mode or "keep") == "keep"
        and skips[0].region.heads == "all"
    ):
        if track_kv_tags and use_cache and isinstance(past_key_values, LayeredCache) and not is_replay:
            past_key_values.append_kv_scope_tags(layer_idx, build_step_kv_tags(req_state, mmap, seq_len, dev))
        if track_kv_pos and use_cache and isinstance(past_key_values, LayeredCache) and not is_replay:
            step_pos, _, _ = build_step_src_pos_2d(req_state, mmap, seq_len, dev, past_key_values)
            past_key_values.append_kv_src_pos(layer_idx, step_pos)
        if hasattr(rt.plan, "layers_needing_kv_mass") and layer_idx in rt.plan.layers_needing_kv_mass("llm") and use_cache and isinstance(past_key_values, LayeredCache) and not is_replay:
            past_key_values.append_kv_mass(layer_idx, mmap.mass.to(device=dev, dtype=torch.float32).view(int(hidden.shape[0]), seq_len))
        eff_mask_sp = base_causal_mask if base_causal_mask is not None else (base_causal_mask_fn() if base_causal_mask_fn is not None else None)
        (attn_out, attn_probs), op_cnt = ATTN_KEEP_KV_SKIP_OP(
            hidden, q_proj=q_proj, k_proj=k_proj, v_proj=v_proj, o_proj=o_proj,
            num_heads=num_heads, num_kv_heads=num_kv_heads, head_dim=head_dim, scaling=scaling,
            apply_rope_fn=apply_rope_fn, past_key_values=past_key_values, layer_idx=layer_idx,
            use_cache=use_cache, base_causal_mask=eff_mask_sp, active_q_rows=None, kv_mode="keep",
            head_groups=[(tuple(range(num_heads)), None)], needed_kv_heads=tuple(range(num_kv_heads)),
            dropout_p=dropout_p, training=training, attn_output_gate=attn_output_gate,
            q_norm_fn=q_norm_fn, k_norm_fn=k_norm_fn, sparse_kv_sel=skips[0].region.kv_scope,
            capture_o_in_cb=capture_o_in_cb, capture_qk_cb=capture_qk_cb, prefer_ref=rt.prefer_ref,
        )
        if not is_replay:
            req_state.op_counts.append(op_cnt)
        return attn_out, attn_probs

    row_skip: Skip | None = None
    can_cache = all(
        s.is_static()
        and not _has_tensor_scope(s.region)
        and not isinstance(s.region.kv_scope, IndexSelection)
        and (s.region.query_scope is not None or s.region.heads != "all")
        and (s.region.query_scope is not None or is_all(s.region.token_scope))
        for s in skips
    )
    sig_rules_tup = tuple(
        (
            _scope_hash_key(s.region.token_scope),
            _scope_hash_key(s.region.query_scope),
            _scope_hash_key(s.region.kv_scope),
            s.region.heads,
            s.kv_mode,
        )
        for s in skips
    )
    a_key = (
        ("_attn_grp", site, req_state.phase, sig_rules_tup)
        if round_idx is None
        else ("_attn_grp", site, req_state.phase, round_idx, sig_rules_tup)
    )
    precomp = rt._prepared_state.artifacts.get(a_key) if can_cache else None

    if precomp is not None:
        active_q_set_tup, drops_dead_kv, clustered_items = precomp
        active_q_set = list(active_q_set_tup)
    else:
        disabled_q_heads: set[int] = set()
        drops_dead_kv = False
        route_rules_by_head: dict[int, list[tuple[ScopeSpec, ScopeSpec]]] = {h: [] for h in range(num_heads)}
        for s in skips:
            reg = s.region
            if reg.query_scope is not None or isinstance(reg.kv_scope, IndexSelection):
                eff_q = reg.query_scope if reg.query_scope is not None else (default_scope(reg.token_scope))
                for h in _disabled_set_from_subunits(reg.heads, num_heads):
                    route_rules_by_head[h].append((eff_q, reg.kv_scope))
            elif not is_all(reg.heads) and is_all(reg.token_scope):
                disabled_q_heads |= _disabled_set_from_subunits(reg.heads, num_heads)
                if s.kv_mode == "drop":
                    drops_dead_kv = True
            elif is_all(reg.heads):
                if row_skip is not None and not actions_equal(row_skip, s):
                    raise PlanConflictError(f"Conflicting row-level attention Skip actions at {site!r}.")
                row_skip = s
            else:
                assert reg.token_scope is not None
                for h in _disabled_set_from_subunits(reg.heads, num_heads):
                    route_rules_by_head[h].append((reg.token_scope, "all"))
        active_q_set = [h for h in range(num_heads) if h not in disabled_q_heads]
        clustered_dict: dict[tuple[tuple[Hashable, Hashable], ...], tuple[tuple[tuple[ScopeSpec, ScopeSpec], ...], list[int]]] = {}
        for h in active_q_set:
            rules_tup = tuple(route_rules_by_head[h])
            hkey = tuple((_scope_hash_key(qs), _scope_hash_key(ks)) for qs, ks in rules_tup)
            if hkey not in clustered_dict:
                clustered_dict[hkey] = (rules_tup, [])
            clustered_dict[hkey][1].append(h)
        clustered_items = tuple((rules_tup, tuple(hl)) for rules_tup, hl in clustered_dict.values())
        if can_cache and row_skip is None:
            rt._prepared_state.artifacts[a_key] = (tuple(active_q_set), drops_dead_kv, clustered_items)

    active_q_rows: torch.Tensor | None = None
    post_zero_mask_2d: torch.Tensor | None = None
    eff_kv_mode = "keep"
    bsz = int(hidden.shape[0])
    if row_skip is not None:
        eff_kv_mode = row_skip.kv_mode or "keep"
        if bsz > 1 or mmap.has_padding or (isinstance(row_skip.region.token_scope, torch.Tensor) and row_skip.region.token_scope.dtype == torch.bool):
            if eff_kv_mode != "keep":
                raise ConfigValidationError("B > 1 sublayer attention Skip with kv_mode='drop' requires block-level Skip.")
            post_zero_mask_2d = scope_mask_2d(req_state, mmap, default_scope(row_skip.region.token_scope), bsz, seq_len, dev)
        else:
            act_cnt, act_idx, mask_fallback = rt._resolve_block_skip_active_indices(mmap, row_skip, seq_len, dev)
            active_q_rows = torch.empty(0, dtype=torch.int64, device=dev) if act_cnt == 0 else act_idx

    needed_kv = (
        compute_needed_kv_heads_for_prefill(
            rt.plan, site, num_heads, num_kv_heads, set(active_q_set), drops_dead_kv,
            round_idx=round_idx, phase=req_state.phase,
        )
        if (req_state.phase in ("prefill", "decode") or round_idx is not None) and use_cache
        else (
            tuple(
                g for g in range(num_kv_heads)
                if any((g * (num_heads // num_kv_heads) + off) in active_q_set for off in range(num_heads // num_kv_heads))
            )
            if drops_dead_kv
            else tuple(range(num_kv_heads))
        )
    )

    kv_rows_written = active_q_rows if (eff_kv_mode == "drop" and active_q_rows is not None) else None
    writes_kv = len(needed_kv) > 0 and (kv_rows_written is None or int(kv_rows_written.shape[0]) > 0)
    prev_tags = past_key_values.get_kv_scope_tags_2d(layer_idx) if isinstance(past_key_values, LayeredCache) else None
    if prev_tags is None and isinstance(past_key_values, LayeredCache) and past_key_values.layer_length(layer_idx) > 0:
        prev_tags = torch.ones((bsz, past_key_values.layer_length(layer_idx)), dtype=torch.int8, device=dev)
    if writes_kv:
        step_tags = build_step_kv_tags(req_state, mmap, seq_len, dev, kv_rows_written)
        if prev_tags is not None and isinstance(past_key_values, LayeredCache) and past_key_values.mode == "static":
            used_p = past_key_values.layer_length(layer_idx)
            prev_tags = prev_tags[:, :used_p]
        full_kv_tags = step_tags if prev_tags is None else torch.cat([prev_tags.to(dev).expand(bsz, -1), step_tags], dim=1)
        if track_kv_tags and use_cache and isinstance(past_key_values, LayeredCache) and not is_replay:
            past_key_values.append_kv_scope_tags(layer_idx, step_tags)
        if track_kv_pos and use_cache and isinstance(past_key_values, LayeredCache) and not is_replay:
            step_pos, _, _ = build_step_src_pos_2d(req_state, mmap, seq_len, dev, past_key_values, kv_rows_written)
            past_key_values.append_kv_src_pos(layer_idx, step_pos)
        if (
            hasattr(rt.plan, "layers_needing_kv_mass")
            and layer_idx in rt.plan.layers_needing_kv_mass("llm")
            and use_cache
            and isinstance(past_key_values, LayeredCache)
            and not is_replay
        ):
            sm = mmap.mass.to(device=dev, dtype=torch.float32).view(bsz, seq_len)
            past_key_values.append_kv_mass(layer_idx, sm if kv_rows_written is None else sm.index_select(1, kv_rows_written))
    else:
        if prev_tags is not None and isinstance(past_key_values, LayeredCache) and past_key_values.mode == "static":
            prev_tags = prev_tags[:, : past_key_values.layer_length(layer_idx)]
        full_kv_tags = prev_tags.to(dev).expand(bsz, -1) if prev_tags is not None else torch.empty((bsz, 0), dtype=torch.int8, device=dev)

    kv_total_expected = int(full_kv_tags.shape[1])
    eff_causal_mask = base_causal_mask if base_causal_mask is not None else (base_causal_mask_fn() if base_causal_mask_fn is not None else None)

    head_groups: list[tuple[tuple[int, ...], torch.Tensor | None]] = []
    for sig, h_tup in clustered_items:
        if not sig or kv_total_expected == 0:
            head_groups.append((h_tup, None))
            continue
        cut_3d = torch.zeros((bsz, seq_len, kv_total_expected), dtype=torch.bool, device=dev)
        for q_sc, k_sc in sig:
            q_m = scope_mask_2d(req_state, mmap, q_sc, bsz, seq_len, dev)
            k_m = _kv_cut_mask_2d(full_kv_tags, k_sc, dev)
            cut_3d = cut_3d | (q_m[:, :, None] & k_m[:, None, :])
        head_groups.append((h_tup, cut_3d[0] if bsz == 1 else cut_3d))

    attn_op = ATTN_KEEP_KV_SKIP_OP if eff_kv_mode == "keep" else ATTN_ROUTE_SKIP_OP
    (attn_out, attn_probs), op_cnt = attn_op(
        hidden, q_proj=q_proj, k_proj=k_proj, v_proj=v_proj, o_proj=o_proj, num_heads=num_heads,
        num_kv_heads=num_kv_heads, head_dim=head_dim, scaling=scaling, apply_rope_fn=apply_rope_fn,
        past_key_values=past_key_values, layer_idx=layer_idx, use_cache=use_cache, base_causal_mask=eff_causal_mask,
        active_q_rows=active_q_rows, kv_mode=eff_kv_mode, head_groups=head_groups, needed_kv_heads=needed_kv,
        dropout_p=dropout_p, training=training, attn_output_gate=attn_output_gate,
        q_norm_fn=q_norm_fn, k_norm_fn=k_norm_fn, capture_o_in_cb=capture_o_in_cb,
        capture_qk_cb=capture_qk_cb, prefer_ref=rt.prefer_ref,
    )
    if post_zero_mask_2d is not None:
        attn_out = torch.where(post_zero_mask_2d[:, :, None], torch.zeros_like(attn_out), attn_out)
    if not is_replay:
        req_state.op_counts.append(op_cnt)
    return attn_out, attn_probs



def run_attn_site_impl(
    rt: Any,
    *,
    req_state: RequestState,
    site: str,
    layer_idx: int,
    call_key: Hashable,
    hidden_states: torch.Tensor,
    domain: str,
    run_native_attn: Callable[[], tuple[torch.Tensor, Any]],
    populate_signals_fn: Callable[[], None] | None = None,
    track_kv_tags: bool | None = None,
    track_kv_pos: bool | None = None,
    output_attentions: bool = False,
    **attn_kw: Any,
) -> tuple[torch.Tensor, Any]:
    from omnispeed._runtime.ops import _active_domain_map, build_step_kv_tags

    n_tok = int(hidden_states.numel() // hidden_states.shape[-1])
    r_idx = extract_round_idx(rt.plan, site, call_key)
    base_m = _active_domain_map(req_state, domain, layer_idx, n_tok)
    pre_entries = rt.plan.bindings_at(site, "pre", req_state.phase, round_idx=r_idx)
    _, hidden_states = rt._run_read_only_hooks(
        pre_entries, site=site, timing="pre", call_key=call_key, cur_h=hidden_states, domain=domain, req_state=req_state, in_map_override=base_m
    )
    skips: list[Skip] = []
    replaces: list[tuple[int, Replace]] = []
    eff_map: ModalityMap | None = base_m
    any_rep = False
    for entry in pre_entries:
        if entry.binding.mode == "read_only":
            continue
        acts, is_rep, in_map = rt._eval_or_replay_actions(
            entry=entry, site=site, timing="pre", call_key=call_key, cur_h=hidden_states, domain=domain, req_state=req_state, in_map_override=base_m
        )
        eff_map = in_map
        any_rep = any_rep or is_rep
        for a in acts:
            if isinstance(a, Skip) and a.region.target == "attn":
                skips.append(a)
                if rt._trace_enabled and rt._trace_recorder is not None and not is_rep and not rt._trace_suspended:
                    rt._trace_recorder.record_action(
                        phase=req_state.phase, domain=domain, site=site, timing="pre",
                        compressor_idx=entry.compressor_idx, compressor=rt._compressors[entry.compressor_idx],
                        action=a, in_map=in_map, out_map=in_map, backend="accel", detail=f"scope={trace_scope_str(a.region.token_scope)}",
                    )
            elif isinstance(a, Replace) and a.region.target == "attn":
                replaces.append((entry.compressor_idx, a))
                if rt._trace_enabled and rt._trace_recorder is not None and not is_rep and not rt._trace_suspended:
                    rt._trace_recorder.record_action(
                        phase=req_state.phase, domain=domain, site=site, timing="pre",
                        compressor_idx=entry.compressor_idx, compressor=rt._compressors[entry.compressor_idx],
                        action=a, in_map=in_map, out_map=in_map, backend="accel", detail=a.variant,
                    )
            elif isinstance(a, Quant):
                continue
            else:
                raise ConfigValidationError(f"Invalid attn pre-action {a!r} at {site!r}.")

    comp = rt.plan.spec.sites[site].component
    do_tags = (layer_idx in rt.plan.layers_needing_kv_tags(comp)) if track_kv_tags is None else track_kv_tags
    do_pos = (
        (hasattr(rt.plan, "layers_needing_kv_positions") and layer_idx in rt.plan.layers_needing_kv_positions(comp))
        if track_kv_pos is None
        else track_kv_pos
    )
    pkv = attn_kw["past_key_values"]
    use_cache = attn_kw["use_cache"]
    need_grad = rt.plan.layer_needs_autograd(comp, layer_idx, req_state.phase, round_idx=r_idx)
    cand_sites = tuple(s for s in (site, f"{comp}.layer.{layer_idx}.post_attn", f"{comp}.layer.{layer_idx}.block") if s in rt.plan.spec.sites)
    subs_by_site = {s: rt.plan.signals_for_site(s, req_state.phase, round_idx=r_idx) for s in cand_sites}
    want_o_in = any(LLM_ATTN_O_IN in ss for ss in subs_by_site.values())
    want_qk_any = any(LLM_ATTN_QK in ss for ss in subs_by_site.values())
    want_qk_op = bool(want_qk_any and (need_grad or populate_signals_fn is None))
    captured_o_in: list[torch.Tensor] = []
    captured_qk: list[tuple[torch.Tensor, torch.Tensor]] = []

    def _cap_o_in(t: torch.Tensor) -> None:
        captured_o_in.append(t if need_grad else t.detach())

    def _cap_qk(qt: torch.Tensor, kt: torch.Tensor) -> None:
        captured_qk.append((qt, kt) if need_grad else (qt.detach(), kt.detach()))

    op_replaces = [(ci, a) for ci, a in replaces if a.replace_kind == "operator_replace"]
    pat_replaces = [a for _, a in replaces if a.replace_kind != "operator_replace"]
    if op_replaces and (len(op_replaces) > 1 or pat_replaces or skips
                       or (isinstance(pkv, LayeredCache) and pkv.is_kv_quant_layer(layer_idx))):
        raise PlanConflictError(f"Conflicting attention operator_replace at {site!r}.")

    if use_cache and isinstance(pkv, LayeredCache) and pkv.is_kv_quant_layer(layer_idx):
        if any(r.variant == "custom_pattern" for r in pat_replaces):
            raise PlanConflictError(f"KV4 quantized attention cannot be combined with custom_pattern at {site!r}.")
        from omnispeed._runtime.kv4_attn import run_kv4_attn_site_impl

        return run_kv4_attn_site_impl(
            rt, req_state=req_state, site=site, layer_idx=layer_idx, call_key=call_key,
            hidden_states=hidden_states, domain=domain, skips=skips, replaces=pat_replaces,
            eff_map=eff_map if eff_map is not None else base_m, any_rep=any_rep, r_idx=r_idx,
            populate_signals_fn=populate_signals_fn, subs_by_site=subs_by_site, need_grad=need_grad,
            output_attentions=output_attentions, **attn_kw,
        )

    if op_replaces:
        from omnispeed._runtime.site_dispatch import run_attn_operator
        attn_out, attn_w = run_attn_operator(
            rt, req_state=req_state, site=site, layer_idx=layer_idx, call_key=call_key,
            hidden=hidden_states, mmap=eff_map if eff_map is not None else base_m,
            producer=op_replaces[0], is_replay=any_rep, need_grad=need_grad,
            run_native=run_native_attn, output_attentions=output_attentions,
            want_o_in=want_o_in, want_qk=want_qk_any, cap_o=_cap_o_in, cap_qk=_cap_qk,
            captured_o=captured_o_in, captured_qk=captured_qk,
            do_tags=do_tags, do_pos=do_pos, component=comp, attn_kw=attn_kw,
        )
    elif pat_replaces:
        attn_out, attn_w = execute_attn_pattern_and_skips(
            rt, req_state=req_state, site=site, layer_idx=layer_idx, hidden=hidden_states, domain=domain,
            replaces=pat_replaces, skips=skips, call_key=call_key, track_kv_tags=do_tags, track_kv_pos=do_pos,
            output_attentions=output_attentions, in_map=eff_map, is_replay=any_rep, round_idx=r_idx,
            capture_o_in_cb=_cap_o_in if want_o_in else None,
            capture_qk_cb=_cap_qk if want_qk_any else None, **attn_kw,
        )
    elif skips or want_qk_op:
        attn_out, attn_w = execute_attn_skips(
            rt, req_state=req_state, site=site, layer_idx=layer_idx, hidden=hidden_states, domain=domain,
            skips=skips, track_kv_tags=do_tags, track_kv_pos=do_pos, in_map=eff_map, is_replay=any_rep,
            round_idx=r_idx, capture_o_in_cb=_cap_o_in if want_o_in else None,
            capture_qk_cb=_cap_qk if want_qk_any else None, **attn_kw,
        )
    else:
        if use_cache and isinstance(pkv, LayeredCache) and not any_rep:
            from omnispeed._runtime.ops import mark_request_vision_presence

            mmap = (eff_map if eff_map is not None else base_m).to_device(hidden_states.device)
            mark_request_vision_presence(req_state, mmap)
            if do_tags:
                pkv.append_kv_scope_tags(layer_idx, build_step_kv_tags(req_state, mmap, int(hidden_states.shape[1]), hidden_states.device))
            if do_pos:
                step_pos, _, _ = build_step_src_pos_2d(req_state, mmap, int(hidden_states.shape[1]), hidden_states.device, pkv)
                pkv.append_kv_src_pos(layer_idx, step_pos)
            if hasattr(rt.plan, "layers_needing_kv_mass") and layer_idx in rt.plan.layers_needing_kv_mass(comp):
                pkv.append_kv_mass(
                    layer_idx,
                    mmap.mass.to(device=hidden_states.device, dtype=torch.float32).view(
                        int(hidden_states.shape[0]), int(hidden_states.shape[1])
                    ),
                )
        o_p = attn_kw.get("o_proj")
        o_mod = getattr(o_p, "module", getattr(o_p, "raw_module", o_p))
        hook_h = o_mod.register_forward_pre_hook(lambda _m, args: _cap_o_in(args[0])) if (want_o_in and isinstance(o_mod, torch.nn.Module)) else None
        try:
            attn_out, attn_w = run_native_attn()
        finally:
            if hook_h is not None:
                hook_h.remove()

    if not any_rep or need_grad:
        from omnispeed._runtime.signals import set_signal_preserving_retained

        for s_tgt, ss in subs_by_site.items():
            if LLM_ATTN_IN in ss:
                set_signal_preserving_retained(req_state.signals, (call_key, s_tgt, LLM_ATTN_IN), hidden_states if need_grad else hidden_states.detach())
            if LLM_ATTN_OUT in ss:
                set_signal_preserving_retained(req_state.signals, (call_key, s_tgt, LLM_ATTN_OUT), attn_out if need_grad else attn_out.detach())
            if LLM_ATTN_O_IN in ss and captured_o_in:
                set_signal_preserving_retained(req_state.signals, (call_key, s_tgt, LLM_ATTN_O_IN), captured_o_in[-1])
            if LLM_ATTN_QK in ss and captured_qk:
                set_signal_preserving_retained(req_state.signals, (call_key, s_tgt, LLM_ATTN_QK), captured_qk[-1])
    if populate_signals_fn is not None and (not any_rep or need_grad):
        populate_signals_fn()

    post_entries = rt.plan.bindings_at(site, "post", req_state.phase, round_idx=r_idx)
    if post_entries:
        any_post_rep, attn_out = rt._run_read_only_hooks(
            post_entries, site=site, timing="post", call_key=call_key, cur_h=attn_out, domain=domain, req_state=req_state, in_map_override=eff_map
        )
        for entry in post_entries:
            if entry.binding.mode == "read_only":
                continue
            acts, is_rep, _ = rt._eval_or_replay_actions(
                entry=entry, site=site, timing="post", call_key=call_key, cur_h=attn_out, domain=domain, req_state=req_state, in_map_override=eff_map
            )
            for act in acts:
                if not isinstance(act, KVPrune):
                    raise ConfigValidationError(f"Only KVPrune is valid at ({site!r}, 'post'), got {type(act).__name__}.")
                if req_state.cache is not None and not is_rep and not any_post_rep:
                    eff_act = dc_replace(act, call_key=call_key) if (r_idx is not None and act.call_key is None) else act
                    kv_op_cnt = req_state.cache.apply_kv_prune(layer_idx, eff_act)
                    req_state.op_counts.append(kv_op_cnt)
                    if rt._trace_enabled and rt._trace_recorder is not None and not rt._trace_suspended:
                        rt._trace_recorder.record_action(
                            phase=req_state.phase, domain=domain, site=site, timing="post",
                            compressor_idx=entry.compressor_idx, compressor=rt._compressors[entry.compressor_idx],
                            action=eff_act, in_map=eff_map, out_map=eff_map, backend=kv_op_cnt.backend,
                            in_tokens_override=kv_op_cnt.input_tokens, out_tokens_override=kv_op_cnt.output_tokens,
                        )
    return attn_out, attn_w
