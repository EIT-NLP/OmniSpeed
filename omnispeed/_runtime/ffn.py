# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""FFN site dispatch and capture, including legacy low-rank and MoE execution."""

from __future__ import annotations

from typing import Any, Callable, Hashable, Sequence

import torch

from omnispeed._runtime.dynamic import execute_ffn_skips
from omnispeed._runtime.op_ctx import default_scope, extract_round_idx, is_all, trace_scope_str
from omnispeed.backbones.projection import clear_ephemeral_on_proj
from omnispeed.compressors.ops import COMPACT_SCATTER_OP, FFN_SUBSET_OP, _call_proj, _tuple_to_dev_i64
from omnispeed.core.layout import ModalityMap
from omnispeed.core.modality import canonical_scope, expand_scope_to_ffn_buckets, ffn_bucket_scopes
from omnispeed.core.state import RequestState
from omnispeed.core.types import (
    ConfigValidationError, PlanConflictError, LLM_FFN_DOWN_IN, LLM_FFN_IN,
    LLM_FFN_OUT, OpExecutionCount, Quant, Replace, Skip,
)


def run_ffn_site_impl(
    rt: Any,
    *,
    req_state: RequestState,
    site: str,
    call_key: Hashable,
    hidden_states: torch.Tensor,
    domain: str,
    run_native_ffn: Callable[[torch.Tensor], torch.Tensor],
    gate_proj: Any,
    up_proj: Any,
    down_proj: Any,
    act_fn: Callable[[torch.Tensor], torch.Tensor],
    inter_size: int,
    seq_dim: int = 1,
    moe_module: Any = None,
    record_router_fn: Callable[[torch.Tensor], None] | None = None,
) -> torch.Tensor:
    from omnispeed._runtime.ops import (
        _active_domain_map, _cached_ffn_channel_map, _scope_bucket_indices,
        scope_mask_2d,
    )

    l_idx = rt.plan.spec.sites[site].layer_idx
    r_idx = extract_round_idx(rt.plan, site, call_key)
    n_tok = int(hidden_states.numel() // hidden_states.shape[-1])
    base_m = _active_domain_map(req_state, domain, l_idx, n_tok)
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
            if isinstance(a, Skip) and a.region.target == "ffn":
                skips.append(a)
                if rt._trace_enabled and rt._trace_recorder is not None and not is_rep and not rt._trace_suspended:
                    rt._trace_recorder.record_action(
                        phase=req_state.phase, domain=domain, site=site, timing="pre",
                        compressor_idx=entry.compressor_idx, compressor=rt._compressors[entry.compressor_idx],
                        action=a, in_map=in_map, out_map=in_map, backend="accel",
                        detail=f"scope={trace_scope_str(a.region.token_scope)},experts={a.region.experts is not None}",
                    )
            elif isinstance(a, Replace) and a.region.target == "ffn":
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
                raise ConfigValidationError(f"Invalid FFN pre-action {a!r} at {site!r}.")

    def _resolve_lr_op(c_idx: int | None, rep_act: Replace | None) -> tuple[Any, bool]:
        op_r = rt._prepared_state.get_operator(site, compressor_idx=c_idx)
        if op_r is not None:
            return op_r.op_module, bool(op_r.is_full_replace)
        lr_rec = (
            rt._prepared_state.artifacts.get(("_low_rank_branch_by_id", site, dict(rep_act.params).get("instance_id")))
            if rep_act is not None
            else None
        ) or rt._prepared_state.artifacts.get(("_low_rank_branch", site))
        return (lr_rec[0], bool(lr_rec[1])) if lr_rec is not None else (None, False)

    moe_skips = [s for s in skips if s.region.experts is not None]
    plain_skips = [s for s in skips if s.region.experts is None]
    moe_replaces = [a for _, a in replaces if a.variant == "moe_topk"]
    replaces = [(ci, a) for ci, a in replaces if a.variant != "moe_topk"]
    skips = plain_skips

    generic_ops = []
    for ci, action in replaces:
        if action.replace_kind != "operator_replace":
            continue
        reg = rt._prepared_state.get_operator(site, compressor_idx=ci)
        op_mod = reg.op_module if reg is not None else _resolve_lr_op(ci, action)[0]
        if op_mod is None or not (callable(getattr(op_mod, "forward_site", None))
                                  or callable(getattr(op_mod, "forward_subset", None))):
            raise ConfigValidationError(f"operator_replace at {site!r} requires a registered site or subset operator.")
        if callable(getattr(op_mod, "forward_site", None)):
            generic_ops.append((ci, action, op_mod))
    if generic_ops and (len(replaces) > 1 or skips or moe_skips or moe_replaces):
        raise PlanConflictError(f"Conflicting FFN operator_replace at {site!r}.")
    if replaces and any(
        isinstance(sk.region.channels, torch.Tensor) or isinstance(sk.region.token_scope, torch.Tensor)
        for sk in skips
    ):
        raise PlanConflictError("Dynamic FFN channels/scopes cannot be combined with LowRankFFNReplace.")
    first_c_idx, first_rep = replaces[0] if replaces else (None, None)
    lr_branch, lr_full = (None, False) if generic_ops else _resolve_lr_op(first_c_idx, first_rep)
    mmap = (eff_map if eff_map is not None else base_m).to_device(hidden_states.device)

    comp = rt.plan.spec.sites[site].component
    need_grad = (l_idx is not None) and rt.plan.layer_needs_autograd(comp, l_idx, req_state.phase, round_idx=r_idx)
    cand_sites = tuple(
        s for s in (site, f"{comp}.layer.{l_idx}.block" if l_idx is not None else "") if s and s in rt.plan.spec.sites
    )
    subs_by_site = {s: rt.plan.signals_for_site(s, req_state.phase, round_idx=r_idx) for s in cand_sites}
    all_post_sigs = {sig for ss in subs_by_site.values() for sig in ss}
    want_down_in = LLM_FFN_DOWN_IN in all_post_sigs and (not any_rep or need_grad)
    captured_down_in: list[torch.Tensor] = []

    d_target_proj = lr_branch.down_proj if (lr_branch is not None and (lr_full or (first_rep is not None and is_all(default_scope(first_rep.region.token_scope))))) else down_proj
    d_mod = getattr(d_target_proj, "module", getattr(d_target_proj, "raw_module", d_target_proj))
    d_hook = (
        d_mod.register_forward_pre_hook(
            lambda _m, args: captured_down_in.append(args[0] if need_grad else args[0].detach())
        )
        if (want_down_in and not generic_ops and isinstance(d_mod, torch.nn.Module))
        else None
    )
    try:
        if generic_ops:
            from omnispeed._runtime.op_ctx import FFNSiteOpContext, context_common

            _, action, operator = generic_ops[0]
            ctx = FFNSiteOpContext(
                **context_common(rt, req_state, site=site, layer_idx=l_idx, mmap=mmap,
                                 action=action, seq_dim=seq_dim, is_replay=any_rep,
                                 need_grad=need_grad, call_key=call_key),
                run_native=run_native_ffn, gate_proj=gate_proj, up_proj=up_proj,
                down_proj=down_proj, act_fn=act_fn, inter_size=inter_size,
                want_down_in=want_down_in,
                capture_down_in_cb=(lambda t: captured_down_in.append(t if need_grad else t.detach())) if want_down_in else None,
            )
            out = operator.forward_site(hidden_states, ctx)
            if want_down_in and not captured_down_in:
                raise ConfigValidationError(f"Operator at {site!r} did not capture subscribed FFN down input.")
            if want_down_in and captured_down_in[-1].shape[:-1] != hidden_states.shape[:-1]:
                raise ConfigValidationError(f"Operator at {site!r} must capture full-token FFN down input.")
        elif moe_skips or moe_replaces:
            if moe_module is None or l_idx is None or l_idx >= len(rt.plan.spec.ffn_schemas):
                raise ConfigValidationError(f"MoE Region.experts / moe_topk at {site!r} requires a mounted Sparse-MoE module.")
            from omnispeed.compressors.ops_moe import MOE_ROUTE_OP

            m_schema = rt.plan.spec.ffn_schemas[l_idx]
            n_exp = int(m_schema.num_experts)
            k_full = min(int(m_schema.num_experts_per_tok), max(1, n_exp))
            norm_tp = bool(getattr(moe_module, "norm_topk_prob", True))
            dev = hidden_states.device
            mod_full = mmap.modality.to(device=dev)

            from omnispeed.compressors._moe_math import compute_union_skip_active_count, slice_moe_replaces_for_rows

            def _run_moe_rows(
                x_sub: torch.Tensor,
                mod_sub: torch.Tensor,
                eff_replaces: Sequence[Replace] | None = None,
            ) -> torch.Tensor:
                (m_out, raw_rl, _sv), op_cnt = MOE_ROUTE_OP(
                    x_sub, moe_module, mod_sub, moe_skips,
                    moe_replaces if eff_replaces is None else eff_replaces,
                    num_experts=n_exp, k_full=k_full, norm_topk_prob=norm_tp, prefer_ref=rt.prefer_ref,
                )
                if record_router_fn is not None:
                    record_router_fn(raw_rl)
                if not any_rep:
                    req_state.op_counts.append(op_cnt)
                return m_out

            if skips:
                flat_h = hidden_states.reshape(-1, hidden_states.shape[-1])
                bsz_f = int(hidden_states.shape[0]) if hidden_states.ndim == 3 else 1
                s_len_f = int(hidden_states.shape[1]) if hidden_states.ndim == 3 else int(hidden_states.shape[0])
                n_flat = bsz_f * s_len_f
                if len(skips) == 1:
                    act_cnt, act_idx, mask_fallback = rt._resolve_block_skip_active_indices(mmap, skips[0], n_flat, dev)
                    if act_cnt == 0:
                        out = torch.zeros_like(hidden_states)
                    elif mask_fallback:
                        skip_mask = scope_mask_2d(req_state, mmap, skips[0].region.token_scope, bsz_f, s_len_f, dev)
                        out = torch.where(skip_mask.reshape(*hidden_states.shape[:-1], 1), 0,
                                          _run_moe_rows(hidden_states, mod_full))
                    elif act_idx is None or act_cnt == n_flat:
                        out = _run_moe_rows(hidden_states, mod_full)
                    else:
                        sub_out = _run_moe_rows(
                            flat_h.index_select(0, act_idx), mod_full.index_select(0, act_idx),
                            slice_moe_replaces_for_rows(moe_replaces, act_idx, dev),
                        )
                        merged, _ = COMPACT_SCATTER_OP(torch.zeros_like(flat_h), sub_out, act_idx, seq_dim=0, prefer_ref=rt.prefer_ref)
                        out = merged.view_as(hidden_states) if hidden_states.ndim == 3 else merged
                else:
                    skip_u = torch.zeros((bsz_f, s_len_f), dtype=torch.bool, device=dev)
                    for sk in skips:
                        skip_u = skip_u | scope_mask_2d(req_state, mmap, default_scope(sk.region.token_scope), bsz_f, s_len_f, dev)
                    skip_all, act_cnt_u = compute_union_skip_active_count(mmap, skips, n_flat)
                    if skip_all or act_cnt_u == 0:
                        out = torch.zeros_like(hidden_states)
                    elif act_cnt_u is not None and act_cnt_u == n_flat:
                        out = _run_moe_rows(hidden_states, mod_full)
                    elif act_cnt_u is not None:
                        is_sk = skip_u.reshape(-1) | ((~mmap.valid_mask.to(device=dev).reshape(-1)) if mmap.has_padding else False)
                        act_idx = torch.argsort(is_sk.to(torch.uint8), stable=True)[:act_cnt_u]
                        sub_out = _run_moe_rows(
                            flat_h.index_select(0, act_idx), mod_full.index_select(0, act_idx),
                            slice_moe_replaces_for_rows(moe_replaces, act_idx, dev),
                        )
                        merged, _ = COMPACT_SCATTER_OP(torch.zeros_like(flat_h), sub_out, act_idx, seq_dim=0, prefer_ref=rt.prefer_ref)
                        out = merged.view_as(hidden_states) if hidden_states.ndim == 3 else merged
                    else:
                        full_m = _run_moe_rows(hidden_states, mod_full)
                        keep_m = (~skip_u).unsqueeze(-1) if hidden_states.ndim == 3 else (~skip_u).reshape(-1, 1)
                        out = torch.where(keep_m, full_m, torch.zeros_like(full_m))
            else:
                out = _run_moe_rows(hidden_states, mod_full)
        elif replaces and lr_branch is not None and not lr_full:
            # Scoped (single or multi-modality disjoint branches) or phase-specific (`P != D`) `2x_resident` execution:
            b_scopes = ffn_bucket_scopes()
            branch_by_scope: dict[str, Any] = {}
            all_branch: Any = None
            for c_idx_r, rep_act in replaces:
                lr_b, _ = _resolve_lr_op(c_idx_r, rep_act)
                if lr_b is None:
                    continue
                raw_sc = default_scope(rep_act.region.token_scope)
                if isinstance(raw_sc, torch.Tensor):
                    raise ConfigValidationError(f"Unsupported tensor FFN Replace token_scope={raw_sc!r} at {site!r}.")
                rep_sc = canonical_scope(raw_sc)
                if rep_sc == "all":
                    all_branch = lr_b
                else:
                    for b_tgt in expand_scope_to_ffn_buckets(rep_sc):
                        branch_by_scope[b_tgt] = lr_b

            if all_branch is not None:
                out = (
                    execute_ffn_skips(
                        rt, req_state=req_state, site=site, hidden=hidden_states, domain=domain, skips=skips,
                        run_native_ffn=all_branch, gate_proj=all_branch.gate_proj, up_proj=all_branch.up_proj,
                        down_proj=all_branch.down_proj, act_fn=act_fn, inter_size=inter_size, seq_dim=seq_dim,
                        in_map=mmap, is_replay=any_rep, low_rank_branch=all_branch, want_down_in=want_down_in,
                    )
                    if skips
                    else all_branch(hidden_states)
                )
                if not skips and not any_rep:
                    req_state.op_counts.append(OpExecutionCount(f"low_rank_ffn:{site}", "accel", n_tok, n_tok, n_tok))
            else:
                dev = hidden_states.device
                flat_h = hidden_states.reshape(-1, hidden_states.shape[-1])
                out_flat = torch.zeros_like(flat_h)
                cmap = (
                    _cached_ffn_channel_map(
                        rt, site=site, phase=req_state.phase, skips=skips, width=inter_size, axis_name="ffn_channel", bucket_scopes=b_scopes
                    )
                    if skips
                    else {k: tuple(range(inter_size)) for k in b_scopes}
                )
                rmap_by_rank: dict[int, dict[str, tuple[int, ...]]] = {}
                for rep_sc, lr_b in branch_by_scope.items():
                    tgt_cnt, tgt_idx = _scope_bucket_indices(req_state, mmap, rep_sc, dev)
                    if tgt_cnt <= 0:
                        continue
                    r_w = int(lr_b.rank)
                    rmap = rmap_by_rank.get(r_w)
                    if rmap is None:
                        rmap = (
                            _cached_ffn_channel_map(
                                rt, site=site, phase=req_state.phase, skips=skips, width=r_w, axis_name="rank", bucket_scopes=b_scopes, apply_inv=False
                            )
                            if skips
                            else {k: tuple(range(r_w)) for k in b_scopes}
                        )
                        rmap_by_rank[r_w] = rmap
                    if not cmap[rep_sc] or not rmap[rep_sc]:
                        continue
                    c_sel = None if len(cmap[rep_sc]) == inter_size else _tuple_to_dev_i64(cmap[rep_sc], dev)
                    r_sel = None if len(rmap[rep_sc]) == r_w else _tuple_to_dev_i64(rmap[rep_sc], dev)
                    v_out = lr_b.forward_subset(flat_h.index_select(0, tgt_idx), ch_sel=c_sel, rank_sel=r_sel, prefer_ref=rt.prefer_ref)
                    out_flat = out_flat.index_copy(0, tgt_idx, v_out.to(out_flat.dtype))

                dense_parts: list[tuple[torch.Tensor, torch.Tensor]] = []
                for oth_sc in b_scopes:
                    if oth_sc in branch_by_scope:
                        continue
                    cnt_o, idx_o = _scope_bucket_indices(req_state, mmap, oth_sc, dev)
                    if cnt_o <= 0:
                        continue
                    if skips and not cmap[oth_sc]:
                        continue
                    if skips and len(cmap[oth_sc]) < inter_size:
                        dense_parts.append((idx_o, _tuple_to_dev_i64(cmap[oth_sc], dev)))
                    else:
                        o_in = flat_h.index_select(0, idx_o)
                        o_out = run_native_ffn(o_in.unsqueeze(0)).squeeze(0) if hidden_states.ndim == 3 else run_native_ffn(o_in)
                        out_flat = out_flat.index_copy(0, idx_o, o_out.to(out_flat.dtype))
                if dense_parts:
                    d_full, _ = FFN_SUBSET_OP(flat_h, gate_proj, up_proj, down_proj, act_fn, inter_size, dense_parts, seq_dim=0, prefer_ref=rt.prefer_ref)
                    for p_idx, _ in dense_parts:
                        out_flat = out_flat.index_copy(0, p_idx, d_full.index_select(0, p_idx).to(out_flat.dtype))
                if not any_rep:
                    req_state.op_counts.append(
                        OpExecutionCount(f"low_rank_ffn_scoped:{site}", "ref" if rt.prefer_ref else "accel", n_tok, n_tok, mmap.host_valid_count)
                    )
                out = out_flat.view_as(hidden_states) if hidden_states.ndim == 3 else out_flat
        else:
            eff_branch = lr_branch if lr_full else None
            out = (
                execute_ffn_skips(
                    rt, req_state=req_state, site=site, hidden=hidden_states, domain=domain, skips=skips,
                    run_native_ffn=run_native_ffn, gate_proj=gate_proj, up_proj=up_proj, down_proj=down_proj,
                    act_fn=act_fn, inter_size=inter_size, seq_dim=seq_dim, in_map=mmap, is_replay=any_rep,
                    low_rank_branch=eff_branch, want_down_in=want_down_in,
                )
                if skips
                else run_native_ffn(hidden_states)
            )
    finally:
        if d_hook is not None:
            d_hook.remove()

    if all_post_sigs and (not any_rep or need_grad):
        down_in_val: torch.Tensor | None = captured_down_in[-1] if captured_down_in else None
        if down_in_val is None and want_down_in and up_proj is not None:
            try:
                with torch.set_grad_enabled(bool(need_grad and torch.is_grad_enabled())):
                    u_val = _call_proj(up_proj, hidden_states)
                    down_in_val = (act_fn(_call_proj(gate_proj, hidden_states)) * u_val) if gate_proj is not None else act_fn(u_val)
                    if need_grad and torch.is_grad_enabled() and down_proj is not None and not skips and not replaces:
                        out = _call_proj(down_proj, down_in_val)
                    elif not need_grad:
                        down_in_val = down_in_val.detach()
            finally:
                clear_ephemeral_on_proj(*(p for p in (gate_proj, up_proj) if p is not None))
        from omnispeed._runtime.signals import set_signal_preserving_retained

        for s_tgt, ss in subs_by_site.items():
            if LLM_FFN_IN in ss:
                set_signal_preserving_retained(req_state.signals, (call_key, s_tgt, LLM_FFN_IN), hidden_states if need_grad else hidden_states.detach())
            if LLM_FFN_OUT in ss:
                set_signal_preserving_retained(req_state.signals, (call_key, s_tgt, LLM_FFN_OUT), out if need_grad else out.detach())
            if LLM_FFN_DOWN_IN in ss and down_in_val is not None:
                set_signal_preserving_retained(req_state.signals, (call_key, s_tgt, LLM_FFN_DOWN_IN), down_in_val)

    post_entries = rt.plan.bindings_at(site, "post", req_state.phase, round_idx=r_idx)
    if post_entries:
        _, out = rt._run_read_only_hooks(
            post_entries, site=site, timing="post", call_key=call_key, cur_h=out, domain=domain, req_state=req_state, in_map_override=eff_map
        )
    return out

