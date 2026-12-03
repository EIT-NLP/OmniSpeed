# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Compile window and custom attention rules into request-local head groups."""

from __future__ import annotations

from typing import Any, Callable, Hashable, Literal, Sequence

import torch

from omnispeed._runtime.op_ctx import actions_equal, default_scope, is_all
from omnispeed._runtime.attn_keep_kv import build_step_src_pos_2d
from omnispeed.compressors.ops import _tuple_to_dev_i64
from omnispeed.compressors.ops_attn_pattern import ATTN_PATTERN_OP, AttnHeadPatternGroup
from omnispeed.core.layout import ModalityMap
from omnispeed.core.regions import IndexSelection, WindowPattern, parse_window_pattern
from omnispeed.core.state import LayeredCache, RequestState
from omnispeed.core.types import ConfigValidationError, PlanConflictError, Replace, ScopeSpec, Skip


def execute_attn_pattern_and_skips(
    rt: Any,
    *,
    req_state: RequestState,
    site: str,
    layer_idx: int,
    hidden: torch.Tensor,
    domain: str,
    replaces: Sequence[Replace],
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
    output_attentions: bool = False,
    track_kv_tags: bool = False,
    track_kv_pos: bool = False,
    in_map: ModalityMap | None = None,
    is_replay: bool = False,
    round_idx: int | None = None,
    call_key: Hashable = None,
    attn_output_gate: Literal["none", "sigmoid", "silu"] = "none",
    q_norm_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    k_norm_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    capture_o_in_cb: Callable[[torch.Tensor], None] | None = None,
    capture_qk_cb: Callable[[torch.Tensor, torch.Tensor], None] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Jointly execute `Replace(pattern_replace)` + `Skip` inside a single Softmax (`ATTN_PATTERN_OP`)."""
    from omnispeed._runtime.ops import (
        _disabled_set_from_subunits,
        _index_selection_keep_mask_2d,
        _kv_cut_mask_2d,
        _scope_hash_key,
        build_step_kv_tags,
        compute_needed_kv_heads_for_prefill,
        kv_tags_to_scope_mask_2d,
        mark_request_vision_presence,
        scope_mask_2d,
    )
    from omnispeed.core.regions import region_overlap_3d
    from omnispeed.compressors.ops_attn_pattern import CustomAttnPatternHook

    dev = hidden.device
    bsz, seq_len, _ = hidden.shape
    mmap = (in_map if in_map is not None else req_state.current_map(domain)).to_device(dev)
    mark_request_vision_presence(req_state, mmap)

    # Validate pairwise 3D disjointness for any dynamic/co-evaluated `pattern_replace` actions:
    parsed_reps: list[tuple[Replace, WindowPattern]] = []
    custom_reps = []
    for rep in replaces:
        if rep.variant == "custom_pattern":
            if rep.replace_kind != "pattern_replace":
                raise ConfigValidationError(f"custom_pattern requires replace_kind='pattern_replace', got {rep.replace_kind!r} at {site!r}.")
            key = dict(rep.params).get("artifact_key")
            replay_key = ("_custom_attn_hook", call_key, site, key)
            hook = req_state.step_cache.get(replay_key)
            if hook is None and not is_replay:
                hook = req_state.step_cache.get(key)
                if hook is not None:
                    req_state.step_cache[replay_key] = hook
            if hook is None:
                hook = rt._prepared_state.artifacts.get(key)
                if hook is not None and not is_replay:
                    req_state.step_cache[replay_key] = hook
            if not isinstance(hook, CustomAttnPatternHook):
                raise ConfigValidationError(f"Missing CustomAttnPatternHook artifact {key!r} at {site!r}.")
            custom_reps.append((rep, key, hook))
    replaces = [r for r in replaces if r.variant != "custom_pattern"]
    for idx_r, rep in enumerate(replaces):
        if rep.replace_kind != "pattern_replace":
            raise ConfigValidationError(f"Unsupported attention Replace kind {rep.replace_kind!r} at {site!r}.")
        wpat = parse_window_pattern(rep)
        for prev_rep, _ in parsed_reps[:idx_r]:
            if region_overlap_3d(prev_rep.region, rep.region, num_heads):
                raise PlanConflictError(f"Overlapping 3D WindowAttentionReplace rules at {site!r}.")
        parsed_reps.append((rep, wpat))

    disabled_q_heads: set[int] = set()
    drops_dead_kv = False
    row_skip: Skip | None = None
    route_cuts_by_head: dict[int, list[tuple[ScopeSpec, ScopeSpec]]] = {h: [] for h in range(num_heads)}
    win_rules_by_head: dict[int, list[tuple[ScopeSpec, ScopeSpec, WindowPattern]]] = {h: [] for h in range(num_heads)}

    for s in skips:
        reg = s.region
        if reg.query_scope is not None or isinstance(reg.kv_scope, IndexSelection):
            eff_q = reg.query_scope if reg.query_scope is not None else (default_scope(reg.token_scope))
            for h in _disabled_set_from_subunits(reg.heads, num_heads):
                route_cuts_by_head[h].append((eff_q, reg.kv_scope))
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
                route_cuts_by_head[h].append((reg.token_scope, "all"))

    needs_any_tags = track_kv_tags
    needs_any_src_pos = track_kv_pos
    needs_2d_coords = False
    for rep, wpat in parsed_reps:
        q_sc = rep.region.query_scope if rep.region.query_scope is not None else (default_scope(rep.region.token_scope))
        k_sc = rep.region.kv_scope
        if not is_all(k_sc) or (wpat.sink_size > 0 and wpat.sink_referential == "kv_scope"):
            needs_any_tags = True
        if wpat.coord_mode == "source":
            needs_any_src_pos = True
        elif wpat.coord_mode == "native_2d":
            needs_2d_coords = True
        for h in _disabled_set_from_subunits(rep.region.heads, num_heads):
            win_rules_by_head[h].append((q_sc, k_sc, wpat))

    custom_by_head = {h: [] for h in range(num_heads)}
    for rep, key, hook in custom_reps:
        q_sc = rep.region.query_scope if rep.region.query_scope is not None else default_scope(rep.region.token_scope)
        k_sc = rep.region.kv_scope
        needs_any_tags = needs_any_tags or not is_all(k_sc)
        for h in _disabled_set_from_subunits(rep.region.heads, num_heads):
            custom_by_head[h].append((key, q_sc, k_sc, hook))

    if any(route_cuts_by_head[h] for h in range(num_heads)):
        needs_any_tags = True

    active_q_set = [h for h in range(num_heads) if h not in disabled_q_heads]
    clustered_dict: dict[tuple[Any, ...], tuple[Any, ...]] = {}
    for h in active_q_set:
        c_tup = tuple(route_cuts_by_head[h])
        w_tup = tuple(win_rules_by_head[h])
        custom_tup = tuple(custom_by_head[h])
        sig_key = (
            tuple((key, _scope_hash_key(qs), _scope_hash_key(ks)) for key, qs, ks, _ in custom_tup),
            tuple((_scope_hash_key(qs), _scope_hash_key(ks)) for qs, ks in c_tup),
            tuple((_scope_hash_key(qs), _scope_hash_key(ks), wp) for qs, ks, wp in w_tup),
        )
        if sig_key not in clustered_dict:
            clustered_dict[sig_key] = (c_tup, w_tup, [], custom_tup)
        clustered_dict[sig_key][2].append(h)

    active_q_rows: torch.Tensor | None = None
    post_zero_mask_2d: torch.Tensor | None = None
    eff_kv_mode = "keep"
    if row_skip is not None:
        eff_kv_mode = row_skip.kv_mode or "keep"
        is_bool_row = isinstance(row_skip.region.token_scope, torch.Tensor) and row_skip.region.token_scope.dtype == torch.bool
        if bsz > 1 or mmap.has_padding or is_bool_row or (custom_reps and eff_kv_mode == "drop"):
            if eff_kv_mode != "keep":
                raise ConfigValidationError(
                    "Sublayer attention Skip with kv_mode='drop' is unsupported with B>1, padding, bool scope, or custom_pattern."
                )
            post_zero_mask_2d = scope_mask_2d(req_state, mmap, default_scope(row_skip.region.token_scope), bsz, seq_len, dev)
        else:
            act_cnt, act_idx, mask_fallback = rt._resolve_block_skip_active_indices(mmap, row_skip, seq_len, dev)
            if mask_fallback:
                if eff_kv_mode != "keep":
                    raise ConfigValidationError("Masked fallback attention Skip requires kv_mode='keep'.")
                post_zero_mask_2d = scope_mask_2d(req_state, mmap, default_scope(row_skip.region.token_scope), bsz, seq_len, dev)
            else:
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
    kv_step_len = seq_len if kv_rows_written is None else int(kv_rows_written.shape[0])
    writes_kv = len(needed_kv) > 0 and kv_step_len > 0
    past_phys = past_key_values.layer_length(layer_idx) if (use_cache and isinstance(past_key_values, LayeredCache)) else 0
    kv_total_expected = past_phys + (kv_step_len if writes_kv else 0)

    # 1. KV Scope Tags (only materialized when scoped Skip or scoped Window / Sink-Window needs them):
    full_kv_tags: torch.Tensor | None = None
    if needs_any_tags:
        prev_tags = past_key_values.get_kv_scope_tags_2d(layer_idx) if isinstance(past_key_values, LayeredCache) else None
        if prev_tags is not None and isinstance(past_key_values, LayeredCache) and past_key_values.mode == "static":
            prev_tags = prev_tags[:, :past_phys]
        if prev_tags is None and past_phys > 0:
            prev_tags = torch.ones((bsz, past_phys), dtype=torch.int8, device=dev)
        if writes_kv:
            step_tags = build_step_kv_tags(req_state, mmap, seq_len, dev, kv_rows_written)
            full_kv_tags = step_tags if prev_tags is None else torch.cat([prev_tags.to(dev).expand(bsz, -1), step_tags], dim=1)
            if track_kv_tags and use_cache and isinstance(past_key_values, LayeredCache) and not is_replay:
                past_key_values.append_kv_scope_tags(layer_idx, step_tags)
        else:
            full_kv_tags = prev_tags.to(dev).expand(bsz, -1) if prev_tags is not None else torch.empty((bsz, 0), dtype=torch.int8, device=dev)

    # 2. Physical slot coordinates `[B, Q]` & `[B, K]`:
    kv_val_past = (
        past_key_values.get_kv_valid_mask(layer_idx)
        if (use_cache and isinstance(past_key_values, LayeredCache))
        else None
    )
    if mmap.has_padding or kv_val_past is not None:
        q_val_2d = mmap.valid_mask.to(dev).view(bsz, seq_len)
        q_slot_in_step = (q_val_2d.to(torch.int32).cumsum(dim=1) - 1).clamp(min=0)
        past_s_cnts = (
            past_key_values.get_sample_kv_lengths(layer_idx)
            if (use_cache and isinstance(past_key_values, LayeredCache))
            else None
        )
        past_slot_base = (
            _tuple_to_dev_i64(past_s_cnts, dev).to(torch.int32)[:, None]
            if past_s_cnts is not None
            else torch.full((bsz, 1), past_phys, dtype=torch.int32, device=dev)
        )
        pos_q_slot = past_slot_base + q_slot_in_step
        kv_step_val = q_val_2d if kv_rows_written is None else q_val_2d.index_select(1, kv_rows_written)
        if kv_val_past is not None:
            past_v = kv_val_past[:, :past_phys].to(dev)
            kv_val_all = torch.cat([past_v, kv_step_val], dim=1) if writes_kv else past_v
        elif past_phys > 0:
            past_v = torch.ones((bsz, past_phys), dtype=torch.bool, device=dev)
            kv_val_all = torch.cat([past_v, kv_step_val], dim=1) if writes_kv else past_v
        else:
            kv_val_all = kv_step_val if writes_kv else torch.empty((bsz, 0), dtype=torch.bool, device=dev)
        pos_k_slot = (kv_val_all.to(torch.int32).cumsum(dim=1) - 1).clamp(min=0)
    else:
        pos_q_slot = (past_phys + torch.arange(seq_len, dtype=torch.int32, device=dev))[None, :].expand(bsz, -1)
        pos_k_slot = torch.arange(kv_total_expected, dtype=torch.int32, device=dev)[None, :].expand(bsz, -1)

    # 3. Pre-prune 1D source coordinates `[B, Q]` & `[B, K]` + dense fast-path check:
    is_dense_kv = False
    if needs_any_src_pos:
        pos_q_src, base_src_cnts, root_seq_len = build_step_src_pos_2d(req_state, mmap, seq_len, dev, past_key_values, None)
        step_k_src = pos_q_src if kv_rows_written is None else pos_q_src.index_select(1, kv_rows_written)
        prev_src = past_key_values.get_kv_src_pos_2d(layer_idx) if (use_cache and isinstance(past_key_values, LayeredCache)) else None
        if prev_src is not None and isinstance(past_key_values, LayeredCache) and past_key_values.mode == "static":
            prev_src = prev_src[:, :past_phys]
        if prev_src is None and past_phys > 0:
            prev_src = torch.arange(past_phys, dtype=torch.int32, device=dev)[None, :].expand(bsz, -1)
        if writes_kv:
            pos_k_src = step_k_src if prev_src is None else torch.cat([prev_src.to(dev).expand(bsz, -1), step_k_src], dim=1)
            if track_kv_pos and use_cache and isinstance(past_key_values, LayeredCache) and not is_replay:
                past_key_values.append_kv_src_pos(layer_idx, step_k_src)
        else:
            pos_k_src = prev_src.to(dev).expand(bsz, -1) if prev_src is not None else torch.empty((bsz, 0), dtype=torch.int32, device=dev)
        # Pigeonhole $O(1)$ host check: if unpadded KV total equals total unpruned root tokens, `source == slot`!
        is_dense_kv = (
            bsz == 1
            and not mmap.has_padding
            and kv_val_past is None
            and kv_rows_written is None
            and kv_total_expected == (base_src_cnts[0] + root_seq_len)
        )
    else:
        pos_q_src, pos_k_src = pos_q_slot, pos_k_slot
        is_dense_kv = (bsz == 1 and not mmap.has_padding and kv_val_past is None and kv_rows_written is None)

    coords_2d_q: torch.Tensor | None = None
    coords_2d_k: torch.Tensor | None = None
    media_id_q: torch.Tensor | None = None
    media_id_k: torch.Tensor | None = None
    if needs_2d_coords:
        site_sp = rt.plan.spec.sites.get(site)
        comp_sp = rt.plan.spec.components.get(site_sp.component) if site_sp is not None else None
        is_stateless_front = bool(comp_sp.is_frontend) if comp_sp is not None else domain.startswith("vision")
        if past_phys > 0 or not is_stateless_front:
            raise ConfigValidationError(
                f"WindowAttentionReplace(coord_mode='native_2d') at {site!r} is only supported on stateless frontend patch domains without KV cache."
            )
        nc = mmap.native_coords.to(dev)
        c2 = nc[-2:, :] if nc.shape[0] >= 2 else torch.cat([nc, torch.zeros_like(nc)], dim=0)
        coords_2d_q = c2.transpose(0, 1).view(bsz, seq_len, 2)
        coords_2d_k = coords_2d_q if kv_rows_written is None else coords_2d_q.index_select(1, kv_rows_written)
        media_id_q = mmap.media_id.to(dev).view(bsz, seq_len)
        media_id_k = media_id_q if kv_rows_written is None else media_id_q.index_select(1, kv_rows_written)

    eff_causal_mask = base_causal_mask if base_causal_mask is not None else (base_causal_mask_fn() if base_causal_mask_fn is not None else None)

    pattern_groups: list[AttnHeadPatternGroup] = []
    for cut_sig, win_sig, h_list, custom_sig in clustered_dict.values():
        h_tup = tuple(h_list)
        cut_t: torch.Tensor | None = None
        if cut_sig and kv_total_expected > 0:
            assert full_kv_tags is not None
            c3 = torch.zeros((bsz, seq_len, kv_total_expected), dtype=torch.bool, device=dev)
            for q_sc, k_sc in cut_sig:
                q_m = scope_mask_2d(req_state, mmap, q_sc, bsz, seq_len, dev)
                k_m = _kv_cut_mask_2d(full_kv_tags, k_sc, dev)
                c3 = c3 | (q_m[:, :, None] & k_m[:, None, :])
            cut_t = c3[0] if bsz == 1 else c3

        w_compiled: list[tuple[torch.Tensor | None, torch.Tensor | None, WindowPattern]] = []
        for q_sc, k_sc, wp in win_sig:
            q_m_opt = None if is_all(q_sc) else scope_mask_2d(req_state, mmap, q_sc, bsz, seq_len, dev)
            k_m_opt = (
                None
                if is_all(k_sc)
                else (
                    _index_selection_keep_mask_2d(bsz, kv_total_expected, k_sc, dev)
                    if isinstance(k_sc, IndexSelection)
                    else kv_tags_to_scope_mask_2d(full_kv_tags, k_sc, dev)  # type: ignore[arg-type]
                )
            )
            w_compiled.append((q_m_opt, k_m_opt, wp))

        custom_compiled = []
        for _, q_sc, k_sc, hook in custom_sig:
            qm = None if is_all(q_sc) else scope_mask_2d(req_state, mmap, q_sc, bsz, seq_len, dev)
            km = None if is_all(k_sc) else (
                _index_selection_keep_mask_2d(bsz, kv_total_expected, k_sc, dev)
                if isinstance(k_sc, IndexSelection) else kv_tags_to_scope_mask_2d(full_kv_tags, k_sc, dev)
            )
            custom_compiled.append((qm, km, hook.allow_fn, hook.bias_fn))
        can_fa2 = (
            not custom_compiled and
            cut_t is None
            and active_q_rows is None
            and post_zero_mask_2d is None
            and len(w_compiled) == 1
            and w_compiled[0][0] is None
            and w_compiled[0][1] is None
            and w_compiled[0][2].sink_size == 0
            and w_compiled[0][2].window_right == 0
            and not w_compiled[0][2].log_mass_bias
            and (w_compiled[0][2].coord_mode == "slot" or (w_compiled[0][2].coord_mode == "source" and is_dense_kv))
            and not mmap.has_padding
            and kv_val_past is None
            and eff_causal_mask is None
            and not output_attentions
            and not training
            and not torch.is_grad_enabled()
        )
        pattern_groups.append(
            AttnHeadPatternGroup(heads=h_tup, cut_mask=cut_t, window_rules=tuple(w_compiled), can_use_fa2_window=can_fa2, custom_rules=tuple(custom_compiled))
        )

    kv_log_mass: torch.Tensor | None = None
    if any(wp.log_mass_bias for _, wp in parsed_reps):
        step_mass = mmap.mass.to(device=dev, dtype=torch.float32).view(bsz, seq_len)
        if kv_rows_written is not None:
            step_mass = step_mass.index_select(1, kv_rows_written)
        has_lc_mass = use_cache and isinstance(past_key_values, LayeredCache) and hasattr(past_key_values, "_kv_mass")
        prev_mass = (
            past_key_values._kv_mass[layer_idx]
            if has_lc_mass
            else req_state.metadata.setdefault("_layer_kv_mass", {}).get(layer_idx)
        )
        if past_phys == 0:
            full_mass = step_mass if writes_kv else step_mass[:, :0]
        elif prev_mass is not None and int(prev_mass.shape[-1]) >= past_phys:
            pm = prev_mass[:, :past_phys].to(dev)
            full_mass = torch.cat([pm, step_mass], dim=1) if writes_kv else pm
        else:
            ones_p = torch.ones((bsz, past_phys), dtype=torch.float32, device=dev)
            full_mass = torch.cat([ones_p, step_mass], dim=1) if writes_kv else ones_p
        if use_cache and writes_kv and not is_replay:
            if has_lc_mass:
                past_key_values._kv_mass[layer_idx] = full_mass
            else:
                req_state.metadata.setdefault("_layer_kv_mass", {})[layer_idx] = full_mass
        kv_log_mass = torch.log(full_mass.clamp(min=1e-12))
    elif (
        writes_kv
        and hasattr(rt.plan, "layers_needing_kv_mass")
        and layer_idx in rt.plan.layers_needing_kv_mass("llm")
        and use_cache
        and isinstance(past_key_values, LayeredCache)
        and not is_replay
    ):
        sm = mmap.mass.to(device=dev, dtype=torch.float32).view(bsz, seq_len)
        past_key_values.append_kv_mass(layer_idx, sm if kv_rows_written is None else sm.index_select(1, kv_rows_written))

    (attn_out, attn_probs), op_cnt = ATTN_PATTERN_OP(
        hidden,
        q_proj=q_proj, k_proj=k_proj, v_proj=v_proj, o_proj=o_proj,
        num_heads=num_heads, num_kv_heads=num_kv_heads, head_dim=head_dim, scaling=scaling,
        apply_rope_fn=apply_rope_fn, past_key_values=past_key_values, layer_idx=layer_idx,
        use_cache=use_cache, base_causal_mask=eff_causal_mask, active_q_rows=active_q_rows,
        kv_mode=eff_kv_mode, pattern_groups=pattern_groups,
        pos_q_slot=pos_q_slot, pos_k_slot=pos_k_slot, pos_q_src=pos_q_src, pos_k_src=pos_k_src,
        needed_kv_heads=needed_kv, coords_2d_q=coords_2d_q, coords_2d_k=coords_2d_k,
        media_id_q=media_id_q, media_id_k=media_id_k, has_padding=(mmap.has_padding or kv_val_past is not None),
        dropout_p=dropout_p, training=training, need_weights=output_attentions,
        attn_output_gate=attn_output_gate, q_norm_fn=q_norm_fn, k_norm_fn=k_norm_fn,
        kv_log_mass=kv_log_mass, capture_o_in_cb=capture_o_in_cb, capture_qk_cb=capture_qk_cb, prefer_ref=rt.prefer_ref,
    )
    if post_zero_mask_2d is not None:
        attn_out = torch.where(post_zero_mask_2d[:, :, None], torch.zeros_like(attn_out), attn_out)
    if not is_replay:
        req_state.op_counts.append(op_cnt)
    return attn_out, attn_probs

