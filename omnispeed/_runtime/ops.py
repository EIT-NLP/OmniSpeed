# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Shape-preserving fast-lane execution helpers for sublayer `Skip`, `Replace`, `KVPrune`, and signals.

Layer L4 (`omnispeed._runtime.ops`): internal companion to `omnispeed.runtime`.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from typing import Any, Hashable, Literal, Sequence

import torch

from omnispeed._runtime.op_ctx import default_scope, is_all, tensor_scope_mask
from omnispeed.core.layout import Modality, ModalityMap
from omnispeed.core.regions import IndexSelection, kv_tags_to_scope_mask_2d as _l1_kv_tags_to_scope_mask_2d, modality_mask
from omnispeed.core.state import RequestState
from omnispeed.core.types import ConfigValidationError, ScopeSpec, Skip

from omnispeed.core.modality import (
    CUSTOM_MODALITY_START,
    ModalityCode,
    TAG_AUDIO as _TAG_AUDIO,
    TAG_POST_AUDIO_TEXT as _TAG_POST_AUDIO_TEXT,
    TAG_POST_VIS_AND_MEDIA as _TAG_POST_VIS_AND_MEDIA,
    TAG_POST_VIS_TEXT as _TAG_POST_VIS_TEXT,
    TAG_SYSTEM as _TAG_SYSTEM,
    TAG_TEXT as _TAG_TEXT,
    TAG_VIDEO as _TAG_VIDEO,
    TAG_VISION as _TAG_VISION,
    canonical_scope,
    expand_scope_to_ffn_buckets,
    ffn_bucket_scopes,
    get_modality,
    media_modalities,
    modality_registry_epoch,
    scope_modality_codes,
)


def mark_request_vision_presence(req_state: RequestState, mmap: ModalityMap) -> torch.Tensor:
    """Record per-sample `[B]` boolean presence of visual/video and any media tokens across Prefill -> Decode."""
    dev = mmap.device
    bsz = mmap.batch_size
    seq_len = mmap.seq_len if mmap.seq_len is not None else mmap.num_tokens
    if mmap.layout == "packed_1d" or mmap.num_tokens != bsz * seq_len:
        mod_d = mmap.modality.to(dev)
        val_d = mmap.valid_mask.to(dev)
        is_vis_1d = val_d & ((mod_d == int(Modality.VISION)) | (mod_d == int(Modality.VIDEO)))
        is_med_1d = val_d & (mod_d != int(Modality.PAD)) & (mod_d != int(Modality.TEXT)) & (mod_d != int(Modality.SYSTEM))
        sid = mmap.sample_id.to(device=dev, dtype=torch.int64).clamp(min=0, max=max(0, bsz - 1))
        vis_buf = torch.zeros(bsz, dtype=torch.int32, device=dev)
        vis_buf.scatter_add_(0, sid, is_vis_1d.to(torch.int32))
        cur_has_vis = vis_buf > 0
        med_buf = torch.zeros(bsz, dtype=torch.int32, device=dev)
        med_buf.scatter_add_(0, sid, is_med_1d.to(torch.int32))
        cur_has_med = med_buf > 0
    else:
        mod_2d = mmap.modality.to(dev).view(bsz, seq_len)
        val_2d = mmap.valid_mask.to(dev).view(bsz, seq_len)
        is_vis_2d = val_2d & ((mod_2d == int(Modality.VISION)) | (mod_2d == int(Modality.VIDEO)))
        is_med_2d = val_2d & (mod_2d != int(Modality.PAD)) & (mod_2d != int(Modality.TEXT)) & (mod_2d != int(Modality.SYSTEM))
        cur_has_vis = is_vis_2d.any(dim=1)
        cur_has_med = is_med_2d.any(dim=1)
    prev = req_state.metadata.get("_had_vis_sample")
    cache_prev = req_state.cache._had_vis_sample if req_state.cache is not None else None
    combined = cur_has_vis
    if isinstance(prev, torch.Tensor) and int(prev.shape[0]) == bsz:
        combined = combined | prev.to(dev)
    if isinstance(cache_prev, torch.Tensor) and int(cache_prev.shape[0]) == bsz:
        combined = combined | cache_prev.to(dev)
    req_state.metadata["_had_vis_sample"] = combined
    if req_state.cache is not None:
        req_state.cache._had_vis_sample = combined

    prev_m = req_state.metadata.get("_had_media_sample")
    cache_prev_m = getattr(req_state.cache, "_had_media_sample", None) if req_state.cache is not None else None
    comb_m = cur_has_med | combined
    if isinstance(prev_m, torch.Tensor) and int(prev_m.shape[0]) == bsz:
        comb_m = comb_m | prev_m.to(dev)
    if isinstance(cache_prev_m, torch.Tensor) and int(cache_prev_m.shape[0]) == bsz:
        comb_m = comb_m | cache_prev_m.to(dev)
    req_state.metadata["_had_media_sample"] = comb_m
    if req_state.cache is not None:
        setattr(req_state.cache, "_had_media_sample", comb_m)

    vis_cnt = mmap.count((Modality.VISION, Modality.VIDEO))
    if vis_cnt is not None and vis_cnt > 0:
        req_state.metadata["_had_vision_in_req"] = True
    return combined


def scope_mask_2d(
    req_state: RequestState,
    mmap: ModalityMap,
    scope: ScopeSpec,
    bsz: int,
    seq_len: int,
    device: torch.device,
) -> torch.Tensor:
    """Build zero-sync 2D `[B, seq_len]` boolean mask for `scope` on current step tokens."""
    if isinstance(scope, torch.Tensor):
        return tensor_scope_mask(scope, bsz, seq_len, device) & mmap.valid_mask.to(device).view(bsz, seq_len)

    scope_norm = canonical_scope(scope)
    cache_key = ("_scope_mask2d", mmap.domain, mmap.version, scope_norm, device)
    cached = req_state.step_cache.get(cache_key)
    if isinstance(cached, torch.Tensor) and tuple(cached.shape) == (bsz, seq_len):
        return cached

    had_vis_sample = mark_request_vision_presence(req_state, mmap).to(device)
    had_med_sample = req_state.metadata.get("_had_media_sample", had_vis_sample).to(device)
    valid = mmap.valid_mask.to(device).view(bsz, seq_len)
    mod_t = mmap.modality.to(device).view(bsz, seq_len)

    if scope_norm == "all":
        res = valid
    elif scope_norm == "media":
        res = valid & (mod_t != int(Modality.PAD)) & (mod_t != int(Modality.TEXT)) & (mod_t != int(Modality.SYSTEM))
    elif scope_norm == "post_vision_text":
        is_vis = valid & ((mod_t == int(Modality.VISION)) | (mod_t == int(Modality.VIDEO)))
        pos = torch.arange(seq_len, device=device, dtype=torch.int64)[None, :].expand(bsz, -1)
        last_vis = torch.where(is_vis, pos, torch.full_like(pos, -1)).amax(dim=1, keepdim=True)
        in_step_post = valid & (mod_t == int(Modality.TEXT)) & (pos > last_vis) & (last_vis >= 0)
        if req_state.phase == "decode" or (req_state.cache is not None and req_state.cache.logical_clock > 0):
            hist_post = valid & (mod_t == int(Modality.TEXT)) & had_vis_sample[:, None]
            res = in_step_post | hist_post
        else:
            res = in_step_post
    elif scope_norm == "post_media_text":
        is_med = valid & (mod_t != int(Modality.PAD)) & (mod_t != int(Modality.TEXT)) & (mod_t != int(Modality.SYSTEM))
        pos = torch.arange(seq_len, device=device, dtype=torch.int64)[None, :].expand(bsz, -1)
        last_med = torch.where(is_med, pos, torch.full_like(pos, -1)).amax(dim=1, keepdim=True)
        in_step_post = valid & (mod_t == int(Modality.TEXT)) & (pos > last_med) & (last_med >= 0)
        if req_state.phase == "decode" or (req_state.cache is not None and req_state.cache.logical_clock > 0):
            hist_post = valid & (mod_t == int(Modality.TEXT)) & had_med_sample[:, None]
            res = in_step_post | hist_post
        else:
            res = in_step_post
    elif scope_norm == "text":
        res = valid & ((mod_t == int(Modality.TEXT)) | (mod_t == int(Modality.SYSTEM)))
    else:
        codes = scope_modality_codes(scope_norm)
        if codes is None:
            raise ConfigValidationError(f"Unsupported Region scope {scope!r}.")
        res = valid & modality_mask(mod_t, codes)

    req_state.step_cache[cache_key] = res
    return res


def build_step_kv_tags(
    req_state: RequestState,
    mmap: ModalityMap,
    seq_len: int,
    device: torch.device,
    kv_rows: torch.Tensor | None = None,
) -> torch.Tensor:
    """Encode current step token scope tags (`int8[B, L_kv_new]`) for `Decode` / Warm-Cache route matching."""
    bsz = mmap.batch_size
    valid = mmap.valid_mask.to(device).view(bsz, seq_len)
    mod_t = mmap.modality.to(device).view(bsz, seq_len)
    is_vis = valid & (mod_t == int(Modality.VISION))
    is_post_vis_txt = scope_mask_2d(req_state, mmap, "post_vision_text", bsz, seq_len, device)
    is_post_med_txt = scope_mask_2d(req_state, mmap, "post_media_text", bsz, seq_len, device)
    is_txt = valid & (mod_t == int(Modality.TEXT))

    tags = torch.zeros((bsz, seq_len), dtype=torch.int8, device=device)
    tags = torch.where(valid & (mod_t >= CUSTOM_MODALITY_START), mod_t, tags)
    tags = torch.where(valid & (mod_t == int(Modality.SYSTEM)), torch.full_like(tags, _TAG_SYSTEM), tags)
    tags = torch.where(valid & (mod_t == int(Modality.AUDIO)), torch.full_like(tags, _TAG_AUDIO), tags)
    tags = torch.where(valid & (mod_t == int(Modality.VIDEO)), torch.full_like(tags, _TAG_VIDEO), tags)
    tags = torch.where(is_txt, torch.full_like(tags, _TAG_TEXT), tags)
    tags = torch.where(is_post_med_txt & (~is_post_vis_txt), torch.full_like(tags, _TAG_POST_AUDIO_TEXT), tags)
    tags = torch.where(is_post_vis_txt & (~is_post_med_txt), torch.full_like(tags, _TAG_POST_VIS_TEXT), tags)
    tags = torch.where(is_post_vis_txt & is_post_med_txt, torch.full_like(tags, _TAG_POST_VIS_AND_MEDIA), tags)
    tags = torch.where(is_vis, torch.full_like(tags, _TAG_VISION), tags)
    if kv_rows is not None:
        tags = tags.index_select(1, kv_rows.to(device=device, dtype=torch.int64))
    return tags


def kv_tags_to_scope_mask_2d(tags_2d: torch.Tensor, scope: ScopeSpec, device: torch.device) -> torch.Tensor:
    """Convert cached 2D `int8` KV tags `[B, kv_total]` into a `[B, kv_total]` boolean mask."""
    t = tags_2d.to(device)
    if t.ndim == 1:
        t = t.unsqueeze(0)
    if isinstance(scope, torch.Tensor):
        return tensor_scope_mask(scope, t.shape[0], t.shape[1], device)
    return _l1_kv_tags_to_scope_mask_2d(t, scope, strict=True)


def modality_partition_indices(
    req_state: RequestState,
    mmap: ModalityMap,
    modality: ModalityCode,
    seq_len: int,
    device: torch.device,
) -> tuple[int, torch.Tensor]:
    """Return `(host_count, sorted_1d_indices)` for `modality` with zero GPU->CPU sync."""
    del seq_len
    cnt = mmap.count(modality)
    if cnt is None:
        raise ConfigValidationError("ModalityMap.host_modality_counts is required for zero-sync FFN partitioning.")
    if cnt <= 0:
        return 0, torch.empty(0, dtype=torch.int64, device=device)
    key = ("_mod_idx", mmap.domain, mmap.version, int(modality), device)
    cached = req_state.step_cache.get(key)
    if isinstance(cached, torch.Tensor) and int(cached.shape[0]) == cnt:
        return cnt, cached
    not_mod = (mmap.modality.to(device) != int(modality)) | (~mmap.valid_mask.to(device))
    idx = torch.argsort(not_mod.to(torch.uint8), stable=True)[:cnt]
    req_state.step_cache[key] = idx
    return cnt, idx


def _text_like_partition_indices(
    req_state: RequestState,
    mmap: ModalityMap,
    device: torch.device,
) -> tuple[int, torch.Tensor]:
    """Return `(host_count, sorted_1d_indices)` for `'text'` scope (`TEXT | SYSTEM`) with zero GPU->CPU sync."""
    cnt = mmap.count((Modality.TEXT, Modality.SYSTEM))
    if cnt is None:
        raise ConfigValidationError("ModalityMap.host_modality_counts is required for zero-sync FFN partitioning.")
    if cnt <= 0:
        return 0, torch.empty(0, dtype=torch.int64, device=device)
    key = ("_mod_idx_txt_sys", mmap.domain, mmap.version, device)
    cached = req_state.step_cache.get(key)
    if isinstance(cached, torch.Tensor) and int(cached.shape[0]) == cnt:
        return cnt, cached
    mod_d = mmap.modality.to(device)
    not_txt = ((mod_d != int(Modality.TEXT)) & (mod_d != int(Modality.SYSTEM))) | (~mmap.valid_mask.to(device))
    idx = torch.argsort(not_txt.to(torch.uint8), stable=True)[:cnt]
    req_state.step_cache[key] = idx
    return cnt, idx


def _compile_ffn_channel_map(
    skips: Sequence[Skip],
    width: int,
    axis_name: str,
    bucket_scopes: tuple[str, ...] | None = None,
) -> dict[str, tuple[int, ...]]:
    b_scopes = bucket_scopes if bucket_scopes is not None else ffn_bucket_scopes()
    dis: dict[str, set[int]] = {k: set() for k in b_scopes}
    for s in skips:
        if s.region.channel_axis != axis_name:
            continue
        d_set = _disabled_set_from_subunits(s.region.channels, width)
        raw_sc = default_scope(s.region.token_scope)
        if isinstance(raw_sc, torch.Tensor):
            raise ConfigValidationError(f"Unsupported tensor FFN channel Skip token_scope={raw_sc!r}.")
        for tgt_b in expand_scope_to_ffn_buckets(raw_sc):
            if tgt_b in dis:
                dis[tgt_b] |= d_set
    full_ch = range(width)
    return {k: tuple(c for c in full_ch if c not in dis[k]) for k in b_scopes}


def _cached_ffn_channel_map(
    rt: Any,
    *,
    site: str,
    phase: str,
    skips: Sequence[Skip],
    width: int,
    axis_name: str,
    bucket_scopes: tuple[str, ...],
    apply_inv: bool = True,
) -> dict[str, tuple[int, ...]]:
    can_cache = all(s.is_static() for s in skips)
    inv = rt._prepared_state.artifacts.get(("_ffn_perm_inv", site)) if (apply_inv and axis_name == "ffn_channel") else None
    ckey = (
        "_ffn_ch_map",
        site,
        phase,
        axis_name,
        width,
        bucket_scopes,
        modality_registry_epoch(),
        inv is not None,
        tuple((s.region.token_scope, s.region.channels) for s in skips if s.region.channel_axis == axis_name),
    )
    if can_cache:
        cached = rt._prepared_state.artifacts.get(ckey)
        if cached is not None:
            return cached
    raw_map = _compile_ffn_channel_map(skips, width, axis_name, bucket_scopes)
    res = {k: tuple(sorted(inv[c] for c in tup)) for k, tup in raw_map.items()} if inv is not None else raw_map
    if can_cache:
        rt._prepared_state.artifacts[ckey] = res
    return res


def _scope_bucket_indices(
    req_state: RequestState, mmap: ModalityMap, scope_name: str, device: torch.device
) -> tuple[int, torch.Tensor]:
    if scope_name == "text":
        return _text_like_partition_indices(req_state, mmap, device)
    mod_enum = get_modality(scope_name)
    if mod_enum is None:
        raise ConfigValidationError(f"Unsupported FFN bucket scope {scope_name!r}.")
    return modality_partition_indices(req_state, mmap, mod_enum, mmap.num_tokens, device)


def _index_selection_keep_mask_2d(bsz_k: int, kv_tot: int, k_sc: IndexSelection, dev: torch.device) -> torch.Tensor:
    """Resolve `IndexSelection` keep mask `[B, S_kv]` (True = selected/kept, zero-sync, trailing sentinel)."""
    if kv_tot <= 0:
        return torch.zeros((bsz_k, 0), dtype=torch.bool, device=dev)
    idx = k_sc.indices.to(device=dev, dtype=torch.int64)
    if idx.ndim == 1:
        idx = idx[None, :].expand(bsz_k, -1)
    k_len = int(idx.shape[1])
    if k_len <= 0:
        return torch.zeros((bsz_k, kv_tot), dtype=torch.bool, device=dev)
    v_idx = (idx >= 0) & (idx < kv_tot)
    if k_sc.counts is not None:
        c_dev = k_sc.counts.to(device=dev, dtype=torch.int64)[:, None]
        v_idx = v_idx & (torch.arange(k_len, device=dev, dtype=torch.int64)[None, :] < c_dev)
    safe_idx = torch.where(v_idx, idx, kv_tot)
    return torch.zeros((bsz_k, kv_tot + 1), dtype=torch.bool, device=dev).scatter_(1, safe_idx, True)[:, :kv_tot]


def _kv_cut_mask_2d(full_kv_tags: torch.Tensor, k_sc: ScopeSpec, dev: torch.device) -> torch.Tensor:
    """Resolve KV-side cut mask `[B, S_kv]` supporting named scopes, subsets, and `IndexSelection` (zero-sync)."""
    if isinstance(k_sc, IndexSelection):
        return ~_index_selection_keep_mask_2d(int(full_kv_tags.shape[0]), int(full_kv_tags.shape[1]), k_sc, dev)
    return kv_tags_to_scope_mask_2d(full_kv_tags, k_sc, dev)


def _disabled_set_from_subunits(subunits: Any, width: int) -> set[int]:
    if is_all(subunits):
        return set(range(width))
    if isinstance(subunits, tuple):
        return {int(x) for x in subunits if 0 <= int(x) < width}
    raise ConfigValidationError("Dynamic Tensor subunits in Skip/Replace require custom OpImpl; pass tuple or 'all'.")


def _scope_hash_key(sc: ScopeSpec | None) -> Hashable:
    if isinstance(sc, IndexSelection):
        return ("_idx_sel", id(sc.indices))
    return ("_tensor_id", id(sc)) if isinstance(sc, torch.Tensor) else sc


def compute_needed_kv_heads_for_prefill(
    plan: Any,
    site: str,
    num_heads: int,
    num_kv_heads: int,
    prefill_active_q_heads: set[int],
    prefill_drops_dead_kv: bool,
    *,
    round_idx: int | None = None,
    phase: Literal["prefill", "decode", "train", "calibrate"] = "prefill",
) -> tuple[int, ...]:
    """Enforce Cross-Phase & Cross-Round GQA KV Liveness Law."""
    if not prefill_drops_dead_kv or (plan.workload == "train" and round_idx is None):
        return tuple(range(num_kv_heads))
    live_q_union = set(prefill_active_q_heads)
    s_spec = plan.spec.sites.get(site)
    c_spec = plan.spec.components.get(s_spec.component) if s_spec is not None else None
    max_r = c_spec.max_rounds if c_spec is not None else 1

    if round_idx is not None and max_r > 1:
        for r_fut in range(round_idx + 1, max_r):
            fut_drop: set[int] = set()
            for e in plan.bindings_at(site, "pre", phase, round_idx=r_fut):
                for act in e.binding.static_actions:
                    if isinstance(act, Skip) and act.region.query_scope is None and is_all(act.region.token_scope) and act.kv_mode == "drop":
                        fut_drop |= _disabled_set_from_subunits(act.region.heads, num_heads)
            live_q_union |= set(range(num_heads)) - fut_drop

    if plan.workload != "train":
        dec_rounds = tuple(range(max_r)) if (round_idx is not None and max_r > 1) else (None,)
        for r_dec in dec_rounds:
            dec_disabled_drop: set[int] = set()
            for e in plan.bindings_at(site, "pre", "decode", round_idx=r_dec):
                for act in e.binding.static_actions:
                    if isinstance(act, Skip) and act.region.query_scope is None and is_all(act.region.token_scope) and act.kv_mode == "drop":
                        dec_disabled_drop |= _disabled_set_from_subunits(act.region.heads, num_heads)
            live_q_union |= set(range(num_heads)) - dec_disabled_drop

    grp_size = num_heads // num_kv_heads
    return tuple(
        g for g in range(num_kv_heads) if any((g * grp_size + off) in live_q_union for off in range(grp_size))
    )


def _active_domain_map(
    req_state: RequestState, domain: str, layer_idx: int | None = None, expected_tokens: int | None = None
) -> ModalityMap:
    sub = req_state.step_cache.get(("_sub_block_map", domain))
    if sub is not None:
        return sub[0]
    rep = req_state.step_cache.get(("_replay_map", domain))
    if isinstance(rep, ModalityMap) and (expected_tokens is None or rep.num_tokens == expected_tokens):
        return rep
    if layer_idx is not None:
        l_maps = req_state.metadata.get("_llm_layer_in_map")
        if isinstance(l_maps, dict) and layer_idx in l_maps:
            lm = l_maps[layer_idx]
            if expected_tokens is not None and lm.num_tokens == expected_tokens:
                return lm
            if expected_tokens is None and lm.version >= req_state.current_map(domain).version:
                return lm
    return req_state.current_map(domain)



def resolve_block_skip_active_indices(
    mmap: ModalityMap, skip_action: Skip, seq_len: int, device: torch.device
) -> tuple[int, torch.Tensor | None, bool]:
    """Return `(active_count, active_indices_or_None, mask_fallback)` without device reads.

    Integer scopes are trusted unique, valid, fixed-count indices; boolean masks
    carry no host cardinality and therefore require shape-preserving execution.
    """
    scope = default_scope(skip_action.region.token_scope)
    if is_all(scope):
        return 0, None, False
    if isinstance(scope, torch.Tensor):
        if scope.dtype == torch.bool:
            return seq_len, None, True
        if scope.dtype not in (torch.int32, torch.int64) or scope.ndim not in (1, 2):
            raise ConfigValidationError("Block skip indices must be int32/int64 [K] or [B, K].")
        pad_cnt = max(0, mmap.num_tokens - mmap.host_valid_count) if seq_len == mmap.num_tokens else 0
        if pad_cnt > 0:
            # With padding present, host cannot know how many dynamic indices overlap PAD slots
            # without GPU->CPU sync; fall back to exact zero-sync masked execution.
            return seq_len, None, True
        if scope.ndim == 2:
            if mmap.batch_size == 1 and scope.shape[0] == 1:
                is_skipped = tensor_scope_mask(scope.reshape(-1), 1, seq_len, device).reshape(-1)
            elif (mmap.layout != "padded_3d" or mmap.seq_len is None
                    or seq_len != mmap.batch_size * mmap.seq_len or scope.shape[0] != mmap.batch_size):
                raise ConfigValidationError("2D block indices require matching padded_3d [B, L].")
            else:
                is_skipped = tensor_scope_mask(scope, mmap.batch_size, mmap.seq_len, device).reshape(-1)
        else:
            is_skipped = tensor_scope_mask(scope, 1, seq_len, device).reshape(-1)
        act_cnt = max(0, seq_len - scope.numel())
        if act_cnt == seq_len:
            return seq_len, None, False
        if act_cnt == 0:
            return 0, None, False
        return act_cnt, torch.argsort(is_skipped.to(torch.uint8), stable=True)[:act_cnt], False

    sc_norm = canonical_scope(scope)
    if sc_norm == "all":
        return 0, None, False
    mod_d = mmap.modality.to(device=device)
    if sc_norm == "text":
        skip_cnt = mmap.count((Modality.TEXT, Modality.SYSTEM))
        if skip_cnt is None:
            raise ConfigValidationError(f"Host modality counts required for zero-sync Skip(token_scope={scope!r}).")
        is_mod = (mod_d == int(Modality.TEXT)) | (mod_d == int(Modality.SYSTEM))
    elif sc_norm == "media":
        skip_cnt = mmap.count(media_modalities())
        if skip_cnt is None:
            raise ConfigValidationError(f"Host modality counts required for zero-sync Skip(token_scope={scope!r}).")
        is_mod = (mod_d != int(Modality.PAD)) & (mod_d != int(Modality.TEXT)) & (mod_d != int(Modality.SYSTEM))
    else:
        codes = scope_modality_codes(sc_norm)
        if codes is None:
            raise ConfigValidationError(f"Unsupported Skip token_scope={scope!r} (no host-known modality count).")
        skip_cnt = mmap.count(codes)
        if skip_cnt is None:
            raise ConfigValidationError(f"Host modality counts required for zero-sync Skip(token_scope={scope!r}).")
        is_mod = modality_mask(mod_d, codes)
    pad_cnt = max(0, mmap.num_tokens - mmap.host_valid_count) if seq_len == mmap.num_tokens else 0
    act_cnt = seq_len - skip_cnt - pad_cnt
    if skip_cnt == 0 and pad_cnt == 0:
        return seq_len, None, False
    if act_cnt <= 0:
        return 0, None, False
    is_skipped = is_mod | (~mmap.valid_mask.to(device=device))
    return act_cnt, torch.argsort(is_skipped.to(torch.uint8), stable=True)[:act_cnt], False
