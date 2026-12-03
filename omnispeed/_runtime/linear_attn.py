# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Runtime dispatcher for `recurrent_conv_state` (`GatedDeltaNet`) linear-attention sites.

Layer L4 (`omnispeed._runtime.linear_attn`): internal companion to `omnispeed.runtime`.
Compiles `Skip(state_groups=..., token_scope=...)` into disjoint modal buckets on Prefill,
automatically merges text-active buckets into a single fused step on `seq_len=1` Decode,
and maintains unified `(conv_state, recurrent_state)` across Warm-Cache Prefill & Decode.

Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from typing import Any, Callable, Hashable, Sequence

import torch

from omnispeed._runtime.attn import _disabled_set_from_subunits, _has_tensor_scope, _scope_hash_key
from omnispeed._runtime.ops import _active_domain_map, scope_mask_2d
from omnispeed._runtime.stream import extract_round_idx
from omnispeed.compressors.ops_linear_attn import GDNStateGroupBucket, GDN_BUCKET_OP
from omnispeed.core._recurrent_cache import RecurrentLayerState
from omnispeed.core.layout import Modality, ModalityMap
from omnispeed.core.modality import (
    ModalityCode,
    ffn_bucket_scopes,
    is_non_decode_scope,
    normalize_scope_name,
    scope_modality_codes,
)
from omnispeed.core.state import LayeredCache, RequestState
from omnispeed.core.types import ConfigValidationError, LLM_ATTN_IN, LLM_ATTN_OUT, Quant, Replace, ScopeSpec, Skip


def _resolve_bucket_counts_and_mask(
    req_state: RequestState,
    mmap: ModalityMap,
    disabled_scopes: tuple[ScopeSpec, ...],
    bsz: int,
    seq_len: int,
    dev: torch.device,
) -> tuple[torch.Tensor | None, tuple[int, ...], bool]:
    """Compute `(active_mask_2d, host_sample_active_counts, is_full_unpadded)` with zero GPU->CPU syncs."""
    val_cnts = mmap.host_sample_valid_counts or ((seq_len,) * bsz)
    if not disabled_scopes and not mmap.has_padding:
        return None, val_cnts, True

    valid_2d = mmap.valid_mask.to(dev).view(bsz, seq_len)
    if not disabled_scopes:
        return valid_2d, val_cnts, False

    if any(s == "all" for s in disabled_scopes):
        return torch.zeros((bsz, seq_len), dtype=torch.bool, device=dev), (0,) * bsz, False

    skip_2d = torch.zeros((bsz, seq_len), dtype=torch.bool, device=dev)
    for sc in disabled_scopes:
        skip_2d = skip_2d | scope_mask_2d(req_state, mmap, sc, bsz, seq_len, dev)
    active_2d = valid_2d & (~skip_2d)

    # Zero-sync host count derivation from `ModalityMap.host_sample_modality_counts`:
    s_mod_cnts = mmap.host_sample_modality_counts
    if s_mod_cnts is not None and all(
        not isinstance(sc, torch.Tensor)
        and (
            (isinstance(sc, str) and normalize_scope_name(sc) == "text")
            or scope_modality_codes(sc) is not None
        )
        for sc in disabled_scopes
    ):
        dis_mods: set[ModalityCode] = set()
        for sc in disabled_scopes:
            if isinstance(sc, str) and normalize_scope_name(sc) == "text":
                dis_mods.add(Modality.TEXT)
                dis_mods.add(Modality.SYSTEM)
            else:
                codes = scope_modality_codes(sc)
                if codes is not None:
                    dis_mods.update(codes)
        act_cnts = tuple(
            max(0, val_cnts[b] - sum(s_mod_cnts[b].get(m_e, 0) for m_e in dis_mods))
            for b in range(bsz)
        )
        is_full = (not mmap.has_padding) and all(c == seq_len for c in act_cnts)
        return (None if is_full else active_2d), act_cnts, is_full

    if all(isinstance(sc, torch.Tensor) for sc in disabled_scopes) and not mmap.has_padding:
        t_union: set[int] = set()
        for sc in disabled_scopes:
            assert isinstance(sc, torch.Tensor)
            # Only cold/custom 1D tensor scopes reach here if not pre-indexed on host:
            if sc.device.type == "cpu":
                t_union.update(int(x) for x in sc.tolist() if 0 <= int(x) < seq_len)  # check_public: allow-cold-sync
            else:
                raise ConfigValidationError(
                    "CUDA 1D Tensor token_scope on recurrent_conv_state requires CPU index tuple/tensor to stay zero-sync."
                )
        c_one = max(0, seq_len - len(t_union))
        return active_2d, (c_one,) * bsz, (c_one == seq_len)

    raise ConfigValidationError(
        f"ModalityMap.host_sample_modality_counts is required for zero-sync GatedDeltaNet modal bucket Skip {disabled_scopes!r}."
    )


def compile_gdn_buckets(
    rt: Any,
    *,
    req_state: RequestState,
    site: str,
    mmap: ModalityMap,
    skips: Sequence[Skip],
    num_state_groups: int,
    bsz: int,
    seq_len: int,
    dev: torch.device,
) -> tuple[GDNStateGroupBucket, ...]:
    """Cluster `state_groups` into disjoint active-scope buckets (and merge into 1 bucket on pure-text Decode)."""
    can_cache = all(s.is_static() and not _has_tensor_scope(s.region) for s in skips)
    c_key = (
        "_gdn_sg_clusters",
        site,
        req_state.phase,
        tuple((_scope_hash_key(s.region.token_scope), s.region.state_groups) for s in skips),
    )
    cached_clusters = rt._prepared_state.artifacts.get(c_key) if can_cache else None

    if cached_clusters is None:
        dis_by_sg: dict[int, list[ScopeSpec]] = {m: [] for m in range(num_state_groups)}
        for s in skips:
            reg = s.region
            sg_raw = "all" if reg.state_groups is None else reg.state_groups
            sg_set = _disabled_set_from_subunits(sg_raw, num_state_groups)
            sc: ScopeSpec = "all" if reg.token_scope is None else reg.token_scope
            if isinstance(sc, str) and normalize_scope_name(sc) in ("post_vision_text", "post_media_text"):
                raise ConfigValidationError(
                    f"GatedDeltaNet state_group Skip at {site!r} does not support token_scope={sc!r} "
                    f"(use one of {ffn_bucket_scopes()})."
                )
            if req_state.phase == "decode" and is_non_decode_scope(sc):
                continue
            for m in sg_set:
                if isinstance(sc, torch.Tensor):
                    dis_by_sg[m].append(sc)
                elif not any(not isinstance(x, torch.Tensor) and x == sc for x in dis_by_sg[m]):
                    dis_by_sg[m].append(sc)

        grp_dict: dict[tuple[Hashable, ...], tuple[tuple[ScopeSpec, ...], list[int]]] = {}
        for m in range(num_state_groups):
            sc_tup = tuple(dis_by_sg[m])
            if any(isinstance(x, str) and x == "all" for x in sc_tup):
                continue
            h_tup = tuple(_scope_hash_key(x) for x in sc_tup)
            if h_tup not in grp_dict:
                grp_dict[h_tup] = (sc_tup, [])
            grp_dict[h_tup][1].append(m)
        cached_clusters = tuple((sc_tup, tuple(m_list)) for sc_tup, m_list in grp_dict.values())
        if can_cache:
            rt._prepared_state.artifacts[c_key] = cached_clusters

    out_buckets: list[GDNStateGroupBucket] = []
    for sc_tup, sg_tup in cached_clusters:
        act_m, act_cnts, is_full = _resolve_bucket_counts_and_mask(req_state, mmap, sc_tup, bsz, seq_len, dev)
        out_buckets.append(
            GDNStateGroupBucket(
                state_groups=sg_tup,
                active_mask_2d=act_m,
                host_sample_active_counts=act_cnts,
                is_full_unpadded=is_full,
            )
        )
    return tuple(out_buckets)


def run_linear_attn_site_impl(
    rt: Any,
    *,
    req_state: RequestState,
    site: str,
    layer_idx: int,
    call_key: Hashable,
    hidden_states: torch.Tensor,
    domain: str,
    run_native_linear_attn: Callable[[], torch.Tensor] | None = None,
    past_key_values: Any = None,
    use_cache: bool = False,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor | None,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float = 1e-6,
    out_proj: Any,
    in_proj_qkv: Any = None,
    in_proj_z: Any = None,
    in_proj_a: Any = None,
    in_proj_b: Any = None,
    in_proj_qkvz: Any = None,
    in_proj_ba: Any = None,
) -> torch.Tensor:
    """Execute `recurrent_conv_state` (`GatedDeltaNet`) site with modal buckets, state continuation, & signals."""
    bsz, seq_len, _ = hidden_states.shape
    dev = hidden_states.device
    r_idx = extract_round_idx(rt.plan, site, call_key)
    base_m = _active_domain_map(req_state, domain, layer_idx, bsz * seq_len)

    pre_entries = rt.plan.bindings_at(site, "pre", req_state.phase, round_idx=r_idx)
    _, hidden_states = rt._run_read_only_hooks(
        pre_entries, site=site, timing="pre", call_key=call_key, cur_h=hidden_states, domain=domain, req_state=req_state, in_map_override=base_m
    )

    skips: list[Skip] = []
    replaces: list[Replace] = []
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
                        action=a, in_map=in_map, out_map=in_map, backend="accel", detail="gdn_skip",
                    )
            elif isinstance(a, Replace) and a.region.target == "attn":
                replaces.append(a)
            elif isinstance(a, Quant):
                continue
            else:
                raise ConfigValidationError(f"Invalid linear-attn pre-action {a!r} at {site!r}.")

    if replaces:
        raise ConfigValidationError(f"Custom dynamic Replace at linear-attn site {site!r} requires a registered operator module.")

    mmap = (eff_map if eff_map is not None else base_m).to_device(dev)
    pkv = past_key_values if (use_cache and isinstance(past_key_values, LayeredCache)) else None
    rec_entry = pkv.get_recurrent_state(layer_idx) if pkv is not None else None
    init_conv = rec_entry.conv_state if (rec_entry is not None and rec_entry.initialized) else None
    init_rec = rec_entry.recurrent_state if (rec_entry is not None and rec_entry.initialized) else None

    if not skips and run_native_linear_attn is not None and pkv is None and not mmap.has_padding:
        out_h = run_native_linear_attn()
    else:
        buckets = compile_gdn_buckets(
            rt,
            req_state=req_state,
            site=site,
            mmap=mmap,
            skips=skips,
            num_state_groups=num_k_heads,
            bsz=bsz,
            seq_len=seq_len,
            dev=dev,
        )
        is_dec_step = req_state.phase == "decode" and seq_len == 1 and not mmap.has_padding
        need_state = pkv is not None and not any_rep
        (out_h, next_conv, next_rec), op_cnt = GDN_BUCKET_OP(
            hidden_states,
            buckets=buckets,
            num_k_heads=num_k_heads,
            num_v_heads=num_v_heads,
            head_k_dim=head_k_dim,
            head_v_dim=head_v_dim,
            conv_weight=conv_weight,
            conv_bias=conv_bias,
            a_log=a_log,
            dt_bias=dt_bias,
            norm_weight=norm_weight,
            norm_eps=norm_eps,
            out_proj=out_proj,
            in_proj_qkv=in_proj_qkv,
            in_proj_z=in_proj_z,
            in_proj_a=in_proj_a,
            in_proj_b=in_proj_b,
            in_proj_qkvz=in_proj_qkvz,
            in_proj_ba=in_proj_ba,
            init_conv_state=init_conv,
            init_rec_state=init_rec,
            need_final_state=need_state,
            is_single_step_decode=is_dec_step,
            prefer_ref=rt.prefer_ref,
        )
        if not any_rep:
            req_state.op_counts.append(op_cnt)
        if need_state and pkv is not None and next_conv is not None and next_rec is not None:
            pkv.set_recurrent_state(layer_idx, next_conv, next_rec)

    comp = rt.plan.spec.sites[site].component
    need_grad = rt.plan.layer_needs_autograd(comp, layer_idx, req_state.phase, round_idx=r_idx)
    from omnispeed._runtime.signals import set_signal_preserving_retained

    for s_tgt in (site, f"{comp}.layer.{layer_idx}.post_attn", f"{comp}.layer.{layer_idx}.block"):
        if s_tgt not in rt.plan.spec.sites:
            continue
        t_sigs = rt.plan.signals_for_site(s_tgt, req_state.phase, round_idx=r_idx)
        if LLM_ATTN_IN in t_sigs and (not any_rep or need_grad):
            set_signal_preserving_retained(req_state.signals, (call_key, s_tgt, LLM_ATTN_IN), hidden_states if need_grad else hidden_states.detach())
        if LLM_ATTN_OUT in t_sigs and (not any_rep or need_grad):
            set_signal_preserving_retained(req_state.signals, (call_key, s_tgt, LLM_ATTN_OUT), out_h if need_grad else out_h.detach())

    post_entries = rt.plan.bindings_at(site, "post", req_state.phase, round_idx=r_idx)
    if post_entries:
        _, out_h = rt._run_read_only_hooks(
            post_entries, site=site, timing="post", call_key=call_key, cur_h=out_h, domain=domain, req_state=req_state, in_map_override=eff_map
        )
    return out_h


__all__ = [
    "compile_gdn_buckets",
    "run_linear_attn_site_impl",
]
