# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Shared multimodal assembly helpers across the Qwen family (`Qwen2.5-VL`, `Qwen3.5`, `Qwen3-VL`, `Qwen2.5-Omni`).

Layer L2 (`omnispeed.backbones`): depends ONLY on `omnispeed.core`, `omnispeed.backbones.spec`,
`torch`, and stdlib.
Centralizes:
- Single pre-encoder 3D `M-RoPE / TMRoPE` resolution with Warm-Cache `rope_deltas` shift;
- Text-only `llm(v0)` fast registration;
- Multi-tower (`image`, `video`, `audio`) `input_ids(v0) -> llm(v0)` placeholder contraction
  (both media-level and ordered `(media_id, chunk_id)` span-level for interleaved AV streams);
- Out-of-place integer-slot side-path injection (`DeepStack` `index_add` across Padded 3D & Packed 1D).

Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import torch

from omnispeed.core._alignment import MediaGeometry, normalize_logits_to_keep_cold
from omnispeed.core.layout import (
    DeltaStatus,
    LayoutDelta,
    Modality,
    ModalityMap,
    compute_padded_slot_indices,
)
from omnispeed.core.modality import ModalityCode
from omnispeed.core.state import RequestState
from omnispeed.core.types import ConfigValidationError


@dataclass(frozen=True, eq=False)
class QwenEncodedTowerInput:
    """Descriptor for one encoded multimodal stream (`image`, `video`, `audio`, or custom modality) entering `llm(v0)`."""

    modality: ModalityCode
    token_id: int
    vis_domain: str
    proj_domain: str
    merge_unit: int
    media_id_offset: int
    media_group_counts: tuple[int, ...]
    media_owner_samples: tuple[int, ...]
    sample_orig_counts: tuple[int, ...]
    sample_sup_counts: tuple[int, ...]
    media_prot_counts: tuple[int, ...] | None
    orig_slots: torch.Tensor  # [G_0] flat indices in `input_ids(v0)`
    orig_media_id_global: torch.Tensor  # [G_0]
    orig_chunk_id: torch.Tensor  # [G_0]
    grp_media_id_local: torch.Tensor  # [G_0] in `[0, M)`
    grp_local_offset: torch.Tensor  # [G_0]
    proj_hidden: torch.Tensor  # [K, H_llm]
    proj_map: ModalityMap
    # Optional `(media_id, chunk_id)` span contraction fields (for interleaved AV chunks):
    max_chunks_per_media: int = 0
    grp_span_id: torch.Tensor | None = None  # [G_0] `local_media_id * max_chunks + chunk_id`
    grp_span_offset: torch.Tensor | None = None  # [G_0] offset within `(media_id, chunk_id)` span

    @property
    def encoder_domain(self) -> str:
        return self.vis_domain


EncodedTowerInput = QwenEncodedTowerInput


def inject_coindexed_slots(
    hidden_states: torch.Tensor,
    slot_positions: torch.Tensor,
    rows: torch.Tensor,
) -> torch.Tensor:
    """Out-of-place autograd-safe & zero-sync `index_add` into Padded 3D `[B, L, H]` or Packed 1D `[1, T, H]`."""
    if slot_positions.numel() == 0 or rows.numel() == 0:
        return hidden_states
    h_dim = int(hidden_states.shape[-1])
    flat_h = hidden_states.reshape(-1, h_dim)
    slots = slot_positions.to(device=hidden_states.device, dtype=torch.int64).reshape(-1)
    src = rows.to(device=hidden_states.device, dtype=hidden_states.dtype).reshape(-1, h_dim)
    return flat_h.index_add(0, slots, src).view_as(hidden_states)


def resolve_qwen_3d_mrope(
    *,
    position_ids: torch.Tensor | None,
    bsz: int,
    l0: int,
    dev: torch.device,
    phase: str,
    q_valid_2d: torch.Tensor | None,
    req_state: RequestState,
    compute_rope_fn: Callable[[torch.Tensor | None], tuple[torch.Tensor, torch.Tensor]],
    owner_with_rope_deltas: object | None = None,
    rope_deltas_override: torch.Tensor | None = None,
) -> torch.Tensor:
    """Resolve 3D `mrope_0: [3, B, L_0]` once prior to tower encoding and update `cache.rope_deltas`."""
    past_seen = req_state.cache.get_seq_length() if req_state.cache is not None else 0
    prev_deltas = (
        req_state.cache.rope_deltas
        if (req_state.cache is not None and req_state.cache.rope_deltas is not None)
        else None
    )

    if position_ids is None:
        rope_mask = q_valid_2d.to(dtype=torch.int64) if q_valid_2d is not None else None
        local_mrope, local_deltas = compute_rope_fn(rope_mask)
        if past_seen > 0 and phase == "prefill":
            base_d = (
                prev_deltas.to(device=dev, dtype=local_mrope.dtype)
                if prev_deltas is not None
                else torch.zeros((bsz, 1), dtype=local_mrope.dtype, device=dev)
            )
            shift_3d = (past_seen + base_d).view(1, bsz, 1)
            mrope_0 = (
                torch.where(q_valid_2d.unsqueeze(0), local_mrope + shift_3d, local_mrope)
                if q_valid_2d is not None
                else (local_mrope + shift_3d)
            )
            out_deltas = base_d + local_deltas.to(device=dev, dtype=base_d.dtype)
        else:
            mrope_0 = local_mrope
            out_deltas = local_deltas
        if owner_with_rope_deltas is not None:
            setattr(owner_with_rope_deltas, "rope_deltas", out_deltas)
        if req_state.cache is not None:
            req_state.cache.rope_deltas = out_deltas
    elif position_ids.ndim == 3 and position_ids.shape[0] == 4:
        mrope_0 = position_ids[1:]
    elif position_ids.ndim == 3 and position_ids.shape[0] == 3:
        mrope_0 = position_ids
    elif position_ids.ndim == 2:
        mrope_0 = position_ids.unsqueeze(0).expand(3, bsz, -1)
    else:
        raise ConfigValidationError(f"Unsupported position_ids shape {tuple(position_ids.shape)}.")

    if req_state.cache is not None and req_state.cache.rope_deltas is None:
        owner_d = getattr(owner_with_rope_deltas, "rope_deltas", None) if owner_with_rope_deltas is not None else None
        if rope_deltas_override is not None:
            req_state.cache.rope_deltas = rope_deltas_override
        elif owner_d is not None and position_ids is not None and position_ids.ndim == 3:
            req_state.cache.rope_deltas = owner_d
        elif mrope_0.numel() > 0:
            req_state.cache.rope_deltas = (mrope_0.amax(dim=(0, 2)).view(bsz, 1) + 1) - (past_seen + l0)
    return mrope_0


def register_text_only_llm_v0(
    *,
    req_state: RequestState,
    bsz: int,
    l0: int,
    dev: torch.device,
    flat_valid: torch.Tensor,
    sample_id_flat: torch.Tensor,
    mrope_0: torch.Tensor,
    pad_side: str,
    sample_valid_cnts: tuple[int, ...],
) -> None:
    """Register `llm(v0)` directly when no multimodal inputs are present in the step."""
    n0 = bsz * l0
    total_val = sum(sample_valid_cnts)
    mod_flat = torch.where(
        flat_valid,
        torch.full((n0,), int(Modality.TEXT), dtype=torch.int8, device=dev),
        torch.full((n0,), int(Modality.PAD), dtype=torch.int8, device=dev),
    )
    base_c_off = int(req_state.metadata.get("_stream_chunk_offset", 0))
    if req_state.phase == "prefill" and base_c_off >= 0 and "_stream_chunk_offset" in req_state.metadata:
        req_state.metadata["_step_chunks_added"] = 1
    chunk_flat = (
        torch.where(flat_valid, torch.full((n0,), base_c_off, dtype=torch.int64, device=dev), torch.zeros(n0, dtype=torch.int64, device=dev))
        if base_c_off > 0
        else torch.zeros(n0, dtype=torch.int64, device=dev)
    )
    req_state.register_domain(
        ModalityMap(
            domain="llm",
            version=0,
            layout="padded_3d",
            batch_size=bsz,
            seq_len=l0,
            sample_id=sample_id_flat,
            media_id=torch.full((n0,), -1, dtype=torch.int64, device=dev),
            chunk_id=chunk_flat,
            modality=mod_flat,
            valid_mask=flat_valid,
            protected=flat_valid,
            native_coords=mrope_0.reshape((1 if mrope_0.ndim == 2 else int(mrope_0.shape[0])), n0),
            mass=torch.where(flat_valid, torch.ones(n0, dtype=torch.float32, device=dev), torch.zeros(n0, dtype=torch.float32, device=dev)),
            host_valid_count=total_val,
            host_protected_count=total_val,
            host_modality_counts={Modality.TEXT: total_val},
            host_unprotected_modality_counts={Modality.TEXT: 0},
            host_media_counts=(),
            pad_side=pad_side,
            host_sample_valid_counts=sample_valid_cnts,
            host_sample_protected_counts=sample_valid_cnts,
            host_sample_unprotected_modality_counts=({Modality.TEXT: 0},) * bsz,
            host_sample_modality_counts=tuple({Modality.TEXT: sv} for sv in sample_valid_cnts),
        )
    )


def group_lineage_to_llm(
    req_state: RequestState,
    *,
    vis_domain: str,
    proj_domain: str,
    proj_ver: int,
    merge_unit: int,
    g0: int,
    k2: int,
    llm_slots: torch.Tensor,
    dev: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compose `vis_domain(v0)[::merge_unit] -> proj_domain(proj_ver) -> llm(v0)` lineage."""
    vis_to_proj = req_state.layout_graph.compose_path(vis_domain, 0, proj_domain, proj_ver)
    grp_to_proj = vis_to_proj.old_to_new[: g0 * merge_unit : merge_unit].to(dev)
    grp_valid = grp_to_proj >= 0
    safe_dst = torch.where(grp_valid, grp_to_proj, torch.full_like(grp_to_proj, k2))
    grp_cnts = torch.zeros(k2 + 1, dtype=torch.int32, device=dev).scatter_add_(0, safe_dst, grp_valid.to(torch.int32))
    grp_status = torch.where(
        ~grp_valid,
        torch.full((g0,), int(DeltaStatus.DROPPED), dtype=torch.int8, device=dev),
        torch.where(
            grp_cnts.gather(0, safe_dst) > 1,
            torch.full((g0,), int(DeltaStatus.MERGED), dtype=torch.int8, device=dev),
            torch.zeros((g0,), dtype=torch.int8, device=dev),
        ),
    )
    grp_to_llm = torch.cat([llm_slots, torch.full((1,), -1, dtype=torch.int64, device=dev)], dim=0).gather(0, safe_dst)
    return grp_to_llm, grp_status


def assemble_qwen_multimodal_llm_v0(
    *,
    req_state: RequestState,
    input_ids: torch.Tensor,
    inputs_embeds: torch.Tensor,
    mrope_0: torch.Tensor,
    cache_position: torch.Tensor,
    flat_valid: torch.Tensor,
    is_txt_flat: torch.Tensor,
    sample_id_flat: torch.Tensor,
    pad_side: str,
    sample_valid_cnts: tuple[int, ...],
    towers: tuple[QwenEncodedTowerInput, ...],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Contract multimodal placeholders across `towers`, scatter features/coords, and register `llm(v0)`.

    Returns `(lm_embeds, lm_mrope, shrunk_cache_position, llm_slots_by_proj_domain)` with zero GPU->CPU syncs.
    """
    bsz, l0 = input_ids.shape
    n0 = bsz * l0
    dev = input_ids.device
    coord_dims = int(mrope_0.shape[0]) if mrope_0.ndim == 3 else 1
    mrope_flat = mrope_0.reshape(coord_dims, n0)

    sample_orig_media_sum = [0] * bsz
    sample_surv_by_mod: dict[ModalityCode, list[int]] = {t.modality: [0] * bsz for t in towers}
    sample_sup_by_mod: dict[ModalityCode, list[int]] = {t.modality: [0] * bsz for t in towers}
    keep_flat_mask = is_txt_flat.clone()
    orig_stream_id = torch.full((n0,), -1, dtype=torch.int64, device=dev)

    for s_idx, t in enumerate(towers):
        pmap = t.proj_map
        k_surv = int(t.proj_hidden.shape[0])
        m_cnt = len(t.media_group_counts)
        for b in range(bsz):
            sample_orig_media_sum[b] += t.sample_orig_counts[b]
            sample_sup_by_mod[t.modality][b] += t.sample_sup_counts[b]
        mcnts = pmap.host_media_counts
        if mcnts is None:
            # B2 fix: multi-media (>1 items) requires per-media counts; single-media routes to its true owner sample:
            if m_cnt > 1 and k_surv > 0:
                raise ConfigValidationError(
                    f"Multi-media pruning ({m_cnt} items) on {t.proj_domain!r} requires per-media `media_counts` on TokenPrune."
                )
            if m_cnt == 1 and k_surv > 0:
                sample_surv_by_mod[t.modality][t.media_owner_samples[0]] += k_surv
        else:
            for m_i, cnt_i in enumerate(mcnts):
                sample_surv_by_mod[t.modality][t.media_owner_samples[m_i]] += cnt_i

        g_orig = int(t.orig_slots.shape[0])
        if g_orig > 0 and m_cnt > 0:
            orig_stream_id = orig_stream_id.index_fill(0, t.orig_slots, s_idx)
            if t.grp_span_id is not None and t.grp_span_offset is not None and t.max_chunks_per_media > 0:
                num_spans = max(1, m_cnt * t.max_chunks_per_media)
                surv_per_span = torch.zeros(num_spans, dtype=torch.int64, device=dev)
                if k_surv > 0:
                    loc_m = (pmap.media_id - t.media_id_offset).clamp(min=0, max=max(0, m_cnt - 1))
                    loc_c = pmap.chunk_id.clamp(min=0, max=max(0, t.max_chunks_per_media - 1))
                    proj_span = loc_m * t.max_chunks_per_media + loc_c
                    surv_per_span.scatter_add_(0, proj_span, torch.ones(k_surv, dtype=torch.int64, device=dev))
                t_keep = t.grp_span_offset < surv_per_span.gather(0, t.grp_span_id.clamp(min=0, max=num_spans - 1))
            else:
                surv_per_m = torch.zeros(max(1, m_cnt), dtype=torch.int64, device=dev)
                if k_surv > 0:
                    loc_m = (pmap.media_id - t.media_id_offset).clamp(min=0, max=max(0, m_cnt - 1))
                    surv_per_m.scatter_add_(0, loc_m, torch.ones(k_surv, dtype=torch.int64, device=dev))
                t_keep = t.grp_local_offset < surv_per_m.gather(0, t.grp_media_id_local)
            keep_flat_mask = keep_flat_mask.index_copy(0, t.orig_slots, t_keep)

    l1_sample_cnts = tuple(
        (sample_valid_cnts[b] - sample_orig_media_sum[b])
        + sum(sample_surv_by_mod[m][b] for m in sample_surv_by_mod)
        for b in range(bsz)
    )
    total_l1_valid = sum(l1_sample_cnts)
    l1_max = max(l1_sample_cnts) if l1_sample_cnts else 0
    n1 = bsz * l1_max
    has_llm_pad = total_l1_valid < n1

    keep_flat_pos = torch.argsort((~keep_flat_mask).to(torch.uint8), stable=True)[:total_l1_valid]
    comp_stream = orig_stream_id.index_select(0, keep_flat_pos)
    comp_embeds = inputs_embeds.reshape(n0, -1).index_select(0, keep_flat_pos)
    comp_mrope = mrope_flat.index_select(1, keep_flat_pos)
    comp_sample = sample_id_flat.index_select(0, keep_flat_pos)

    if any(t.proj_map.native_coords.is_floating_point() for t in towers) and not comp_mrope.is_floating_point():
        comp_mrope = comp_mrope.to(dtype=torch.float32)

    is_any_stream = comp_stream >= 0

    comp_mod = torch.full((total_l1_valid,), int(Modality.TEXT), dtype=torch.int8, device=dev)
    comp_media = torch.full((total_l1_valid,), -1, dtype=torch.int64, device=dev)
    comp_chunk = torch.zeros(total_l1_valid, dtype=torch.int64, device=dev)
    comp_prot = (~is_any_stream).clone()
    comp_mass = torch.ones(total_l1_valid, dtype=torch.float32, device=dev)

    # B7 fix: locate surviving stream slots via `comp_stream == s_idx` (immune to shared placeholder `token_id`s):
    comp_pos_by_proj: dict[str, torch.Tensor] = {}
    for s_idx, t in enumerate(towers):
        k_surv = int(t.proj_hidden.shape[0])
        if k_surv > 0:
            c_pos = torch.argsort((~(comp_stream == s_idx)).to(torch.uint8), stable=True)[:k_surv]
            comp_embeds = comp_embeds.index_copy(0, c_pos, t.proj_hidden.to(device=dev, dtype=comp_embeds.dtype))
            t_coords = t.proj_map.native_coords.to(device=dev, dtype=comp_mrope.dtype)
            if int(t_coords.shape[0]) == coord_dims:
                comp_mrope = comp_mrope.index_copy(1, c_pos, t_coords)
            comp_mod = comp_mod.index_copy(0, c_pos, t.proj_map.modality)
            comp_media = comp_media.index_copy(0, c_pos, t.proj_map.media_id)
            comp_chunk = comp_chunk.index_copy(0, c_pos, t.proj_map.chunk_id)
            comp_prot = comp_prot.index_copy(0, c_pos, t.proj_map.protected)
            comp_mass = comp_mass.index_copy(0, c_pos, t.proj_map.mass)
            comp_pos_by_proj[t.proj_domain] = c_pos
        else:
            comp_pos_by_proj[t.proj_domain] = torch.empty(0, dtype=torch.int64, device=dev)

    if not has_llm_pad:
        dst_slots = torch.arange(n1, dtype=torch.int64, device=dev)
        lm_embeds = comp_embeds.view(bsz, l1_max, -1)
        lm_mrope = comp_mrope.view(coord_dims, bsz, l1_max) if mrope_0.ndim == 3 else comp_mrope.view(bsz, l1_max)
        llm_valid = torch.ones(n1, dtype=torch.bool, device=dev)
        llm_sample = comp_sample
        llm_mod, llm_media, llm_chunk = comp_mod, comp_media, comp_chunk
        llm_prot, llm_mass = comp_prot, comp_mass
    else:
        dst_slots = compute_padded_slot_indices(bsz, l1_max, l1_sample_cnts, pad_side, dev)
        lm_embeds = comp_embeds.new_zeros((n1, comp_embeds.shape[-1])).index_copy(0, dst_slots, comp_embeds).view(bsz, l1_max, -1)
        lm_mrope_2d = torch.ones((coord_dims, n1), dtype=comp_mrope.dtype, device=dev).index_copy(1, dst_slots, comp_mrope)
        lm_mrope = lm_mrope_2d.view(coord_dims, bsz, l1_max) if mrope_0.ndim == 3 else lm_mrope_2d.view(bsz, l1_max)
        llm_valid = torch.zeros(n1, dtype=torch.bool, device=dev).index_fill(0, dst_slots, True)
        llm_sample = torch.arange(bsz, dtype=torch.int64, device=dev).repeat_interleave(l1_max)
        llm_mod = torch.full((n1,), int(Modality.PAD), dtype=torch.int8, device=dev).index_copy(0, dst_slots, comp_mod)
        llm_media = torch.full((n1,), -1, dtype=torch.int64, device=dev).index_copy(0, dst_slots, comp_media)
        llm_chunk = torch.zeros(n1, dtype=torch.int64, device=dev).index_copy(0, dst_slots, comp_chunk)
        llm_prot = torch.zeros(n1, dtype=torch.bool, device=dev).index_copy(0, dst_slots, comp_prot)
        llm_mass = torch.zeros(n1, dtype=torch.float32, device=dev).index_copy(0, dst_slots, comp_mass)

    cpos_base = cache_position[:1].to(dev) if cache_position.numel() > 0 else torch.zeros(1, dtype=torch.int64, device=dev)
    shrunk_cpos = cpos_base + torch.arange(l1_max, device=dev, dtype=cache_position.dtype)

    total_txt = sum(sample_valid_cnts[b] - sample_orig_media_sum[b] for b in range(bsz))
    total_prot_media = sum(sum(sample_sup_by_mod[m]) for m in sample_sup_by_mod)
    host_mod_cnts: dict[ModalityCode, int] = {Modality.TEXT: total_txt}
    host_unprot_cnts: dict[ModalityCode, int] = {Modality.TEXT: 0}
    for m in sample_surv_by_mod:
        k_m = sum(sample_surv_by_mod[m])
        p_m = sum(sample_sup_by_mod[m])
        if k_m > 0:
            host_mod_cnts[m] = host_mod_cnts.get(m, 0) + k_m
            host_unprot_cnts[m] = host_unprot_cnts.get(m, 0) + max(0, k_m - p_m)

    llm_sample_prot = tuple(
        (sample_valid_cnts[b] - sample_orig_media_sum[b]) + sum(sample_sup_by_mod[m][b] for m in sample_sup_by_mod)
        for b in range(bsz)
    )
    llm_sample_unprot = tuple(
        {Modality.TEXT: 0}
        | {m: max(0, sample_surv_by_mod[m][b] - sample_sup_by_mod[m][b]) for m in sample_surv_by_mod if sample_surv_by_mod[m][b] > 0}
        for b in range(bsz)
    )
    llm_sample_mod = tuple(
        {Modality.TEXT: sample_valid_cnts[b] - sample_orig_media_sum[b]}
        | {m: sample_surv_by_mod[m][b] for m in sample_surv_by_mod if sample_surv_by_mod[m][b] > 0}
        for b in range(bsz)
    )

    surv_media_cnts: tuple[int, ...] | None = ()
    surv_media_prot: tuple[int, ...] = ()
    for t in towers:
        if surv_media_cnts is not None:
            if t.proj_map.host_media_counts is None:
                surv_media_cnts = None
            else:
                surv_media_cnts = surv_media_cnts + t.proj_map.host_media_counts
        surv_media_prot = surv_media_prot + (t.media_prot_counts or ((0,) * len(t.media_group_counts)))

    base_m_off = int(req_state.metadata.get("_stream_media_offset", 0))
    base_c_off = int(req_state.metadata.get("_stream_chunk_offset", 0))
    if base_m_off > 0:
        llm_media = torch.where(llm_media >= 0, llm_media + base_m_off, llm_media)
    if base_c_off > 0:
        llm_chunk = torch.where(llm_valid, llm_chunk + base_c_off, llm_chunk)
    if "_stream_media_offset" in req_state.metadata:
        req_state.metadata["_step_media_added"] = sum(len(t.media_group_counts) for t in towers)
        req_state.metadata["_step_chunks_added"] = max(1, max((int(t.max_chunks_per_media) for t in towers), default=1))

    req_state.register_domain(
        ModalityMap(
            domain="llm",
            version=0,
            layout="padded_3d",
            batch_size=bsz,
            seq_len=l1_max,
            sample_id=llm_sample,
            media_id=llm_media,
            chunk_id=llm_chunk,
            modality=llm_mod,
            valid_mask=llm_valid,
            protected=llm_prot,
            native_coords=lm_mrope.reshape(coord_dims, n1),
            mass=llm_mass,
            host_valid_count=total_l1_valid,
            host_protected_count=total_txt + total_prot_media,
            host_modality_counts=host_mod_cnts,
            host_unprotected_modality_counts=host_unprot_cnts,
            host_media_counts=surv_media_cnts,
            pad_side=pad_side,
            host_sample_valid_counts=l1_sample_cnts,
            host_sample_protected_counts=llm_sample_prot,
            host_sample_unprotected_modality_counts=llm_sample_unprot,
            host_sample_modality_counts=llm_sample_mod,
            host_media_protected_counts=(
                surv_media_prot if surv_media_cnts is not None and len(surv_media_prot) == len(surv_media_cnts) else None
            ),
        )
    )

    in_to_llm = torch.full((n0,), -1, dtype=torch.int64, device=dev)
    in_to_llm.scatter_(0, keep_flat_pos, dst_slots)
    in_status = torch.where(
        flat_valid,
        torch.zeros((n0,), dtype=torch.int8, device=dev),
        torch.full((n0,), int(DeltaStatus.DROPPED), dtype=torch.int8, device=dev),
    )

    llm_slots_by_proj: dict[str, torch.Tensor] = {}
    for t in towers:
        k_surv = int(t.proj_hidden.shape[0])
        c_pos = comp_pos_by_proj[t.proj_domain]
        t_llm_slots = dst_slots.index_select(0, c_pos) if k_surv > 0 else torch.empty(0, dtype=torch.int64, device=dev)
        llm_slots_by_proj[t.proj_domain] = t_llm_slots
        req_state.layout_graph.add_edge(
            LayoutDelta.from_old_to_new(
                src_domain=t.proj_domain,
                src_version=t.proj_map.version,
                dst_domain="llm",
                dst_version=0,
                num_in=k_surv,
                num_out=n1,
                old_to_new=t_llm_slots,
                forced_status=torch.zeros((k_surv,), dtype=torch.int8, device=dev),
            )
        )
        g_orig = int(t.orig_slots.shape[0])
        if g_orig > 0:
            grp_llm, grp_st = group_lineage_to_llm(
                req_state,
                vis_domain=t.vis_domain,
                proj_domain=t.proj_domain,
                proj_ver=t.proj_map.version,
                merge_unit=t.merge_unit,
                g0=g_orig,
                k2=k_surv,
                llm_slots=t_llm_slots,
                dev=dev,
            )
            in_to_llm = in_to_llm.index_copy(0, t.orig_slots, grp_llm)
            in_status = in_status.index_copy(0, t.orig_slots, grp_st)

    req_state.layout_graph.add_edge(
        LayoutDelta.from_old_to_new(
            src_domain="input_ids",
            src_version=0,
            dst_domain="llm",
            dst_version=0,
            num_in=n0,
            num_out=n1,
            old_to_new=in_to_llm,
            forced_status=in_status,
        )
    )
    return lm_embeds, lm_mrope, shrunk_cpos, llm_slots_by_proj


def prepare_qwen_shift_labels(
    labels: torch.Tensor | None,
    q_valid_2d: torch.Tensor | None,
    *,
    req_state: RequestState | None = None,
    logits_to_keep: int | torch.Tensor = 0,
    bsz: int = 1,
    raw_q_len: int = 0,
    dev: torch.device | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Pre-shift `labels[:, 1:]` on original sequence and derive cold-entry output alignment & protection masks."""
    orig_shift: torch.Tensor | None = None
    sup_pred: torch.Tensor | None = None

    eff_sup_labels = labels
    if eff_sup_labels is None and req_state is not None:
        eff_sup_labels = req_state.metadata.get("_output_scope_labels")

    if eff_sup_labels is not None:
        eff_lbl = eff_sup_labels.masked_fill(~q_valid_2d, -100) if q_valid_2d is not None else eff_sup_labels
        shifted = torch.nn.functional.pad(eff_lbl[:, 1:], (0, 1), value=-100)
        if q_valid_2d is not None:
            shifted = shifted.masked_fill(~q_valid_2d, -100)
        sup_pred = shifted != -100
        if labels is not None:
            orig_shift = shifted

    if req_state is not None and dev is not None and raw_q_len > 0:
        scope_pos = req_state.metadata.get("_output_scope_positions")
        if scope_pos is not None and eff_sup_labels is None:
            norm_pos = normalize_logits_to_keep_cold(scope_pos, bsz=bsz, orig_seq_len=raw_q_len, device=dev)
            if norm_pos is not None:
                p_2d, v_2d = norm_pos
                pos_prot = torch.zeros((bsz, raw_q_len), dtype=torch.bool, device=dev)
                pos_prot.scatter_(1, p_2d.clamp(0, max(0, raw_q_len - 1)), v_2d)
                if q_valid_2d is not None:
                    pos_prot = pos_prot & q_valid_2d
                sup_pred = pos_prot if sup_pred is None else (sup_pred | pos_prot)

        scope_lk = req_state.metadata.get("_output_scope_logits_to_keep")
        eff_lk = scope_lk if (scope_lk is not None and isinstance(logits_to_keep, int) and logits_to_keep == 0) else logits_to_keep
        origin_align = req_state.phase == "train" or bool(req_state.metadata.get("_output_origin_align", False))
        if isinstance(eff_lk, torch.Tensor) or (isinstance(eff_lk, int) and eff_lk > 0 and origin_align):
            norm = normalize_logits_to_keep_cold(eff_lk, bsz=bsz, orig_seq_len=raw_q_len, device=dev)
            if norm is not None:
                pos_2d, val_2d = norm
                req_intact = isinstance(eff_lk, torch.Tensor) or bool(req_state.metadata.get("_output_require_intact", False))
                req_state.metadata["_norm_logits_to_keep"] = (pos_2d, val_2d, req_intact)
                if eff_sup_labels is None:
                    lk_prot = torch.zeros((bsz, raw_q_len), dtype=torch.bool, device=dev)
                    lk_prot.scatter_(1, pos_2d.clamp(0, max(0, raw_q_len - 1)), val_2d)
                    if q_valid_2d is not None:
                        lk_prot = lk_prot & q_valid_2d
                    sup_pred = lk_prot if sup_pred is None else (sup_pred | lk_prot)

    return orig_shift, sup_pred


def finalize_qwen_causal_lm_step(
    *,
    hidden_states: torch.Tensor,
    lm_head: torch.nn.Module,
    loss_fn: Callable[..., torch.Tensor],
    vocab_size: int,
    logits_to_keep: int | torch.Tensor,
    req_state: RequestState,
    runtime: object,
    src_domain: str,
    phase: str,
    bsz: int,
    raw_q_len: int,
    labels: torch.Tensor | None,
    orig_shift_labels: torch.Tensor | None,
    do_cache: bool,
    past_key_values: object,
    rope_deltas_owner: object | None = None,
    loss_kwargs: dict[str, object] | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Shared Qwen CausalLM `lm_head`, right-pad generation gather, `align_shift_labels` loss, and clock advance."""
    from omnispeed.backbones.spec import slice_hidden_for_logits
    from omnispeed.core.state import LayeredCache

    rt: Any = runtime
    logits = lm_head(slice_hidden_for_logits(hidden_states, logits_to_keep, req_state, src_domain))
    if isinstance(logits_to_keep, int) and logits_to_keep == 0 and rt.in_generation and phase == "prefill":
        fin_m = req_state.current_map("llm")
        if fin_m.has_padding and fin_m.pad_side == "right" and fin_m.num_tokens == bsz * int(logits.shape[1]):
            v2 = fin_m.valid_mask.to(logits.device).view(bsz, int(logits.shape[1]))
            cols = torch.arange(int(logits.shape[1]), device=logits.device, dtype=torch.int64)[None, :].expand_as(v2)
            last_c = torch.where(v2, cols, torch.zeros_like(cols)).amax(dim=1, keepdim=True)
            last_lg = logits.gather(1, last_c[:, :, None].expand(bsz, 1, int(logits.shape[2])))
            logits = torch.cat([logits[:, :-1, :], last_lg], dim=1) if int(logits.shape[1]) > 1 else last_lg

    loss = None
    if labels is not None and orig_shift_labels is not None:
        compact_shift = rt.align_shift_labels(
            req_state=req_state, src_domain=src_domain, src_version=0, dst_domain="llm",
            orig_shift_labels=orig_shift_labels, logits_to_keep=logits_to_keep,
        )
        loss = loss_fn(logits=logits, labels=None, shift_labels=compact_shift, vocab_size=vocab_size, **(loss_kwargs or {}))
        loss = rt.apply_loss_hooks(req_state, loss, {"logits": logits})

    if do_cache and isinstance(past_key_values, LayeredCache):
        if not req_state.step_cache.get("_decode_graph_advanced_clock", False):
            past_key_values.advance_logical_clock(raw_q_len)
        if past_key_values.rope_deltas is not None and rope_deltas_owner is not None and hasattr(rope_deltas_owner, "rope_deltas"):
            setattr(rope_deltas_owner, "rope_deltas", past_key_values.rope_deltas)
    return logits, loss


def prepare_qwen3_vl_family_lm_inputs(
    *,
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    inputs_embeds: torch.Tensor,
    position_ids: torch.Tensor | None,
    cache_position: torch.Tensor,
    pixel_values: torch.Tensor | None,
    image_grid_thw: torch.Tensor | None,
    pixel_values_videos: torch.Tensor | None,
    video_grid_thw: torch.Tensor | None,
    req_state: RequestState,
    runtime: object,
    touched_vis_layers: set[int],
    has_projector_hooks: bool,
    supervised_pred_mask: torch.Tensor | None,
    parsed_pad: tuple[torch.Tensor | None, str, tuple[int, ...], bool],
    rope_deltas_override: torch.Tensor | None = None,
    enable_deepstack: bool = False,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Shared `Qwen3-VL` & `Qwen3.5` pre-encoder M-RoPE, full-frame ViT + optional `DeepStack` assembly via `_mm_streams`."""
    from omnispeed.backbones._mm_streams import MediaStream, StreamMeta, prepare_mm_lm_inputs
    from omnispeed.backbones._qwen_vision import encode_qwen3_vision_tower, prepare_qwen3_vision_meta

    rt: Any = runtime
    inner: Any = getattr(model, "model", model)
    bsz, l0 = input_ids.shape
    dev = input_ids.device

    mrope_0 = resolve_qwen_3d_mrope(
        position_ids=position_ids, bsz=bsz, l0=l0, dev=dev, phase=req_state.phase,
        q_valid_2d=parsed_pad[0], req_state=req_state,
        compute_rope_fn=lambda r_mask: inner.get_rope_index(
            input_ids, image_grid_thw=image_grid_thw, video_grid_thw=video_grid_thw, attention_mask=r_mask
        ),
        owner_with_rope_deltas=inner,
        rope_deltas_override=rope_deltas_override,
    )

    has_img = pixel_values is not None and image_grid_thw is not None
    has_vid = pixel_values_videos is not None and video_grid_thw is not None
    visual = inner.visual
    img_tok_id = int(model.config.image_token_id)  # type: ignore[arg-type]
    vid_tok_id = int(model.config.video_token_id)  # type: ignore[arg-type]
    ds_count = len(getattr(visual, "deepstack_visual_indexes", ())) if enable_deepstack else 0

    streams: list[MediaStream] = []
    if has_img and image_grid_thw is not None and pixel_values is not None:
        def _prep_img(sample_cnts: tuple[int, ...], m_off: int, _slots: torch.Tensor) -> StreamMeta:
            meta = prepare_qwen3_vision_meta(visual, image_grid_thw, dev, sample_media_tok_counts=sample_cnts, media_id_offset=m_off)
            return StreamMeta(
                merge_unit=meta.merge_unit, total_groups=meta.total_groups,
                media_group_counts=meta.media_group_counts, media_owner_samples=meta.media_owner_samples,
                grp_media_id_local=meta.grp_media_id_local, grp_local_offset=meta.grp_local_offset,
                group_media_id=meta.patch_media_id_block[:: meta.merge_unit],
                group_chunk_id=meta.patch_chunk_id_block[:: meta.merge_unit],
                raw_meta=meta,
            )

        def _enc_img(sm: StreamMeta, coords: torch.Tensor, g_prot: torch.Tensor | None, p_cnt: int, m_prot: tuple[int, ...] | None) -> tuple[torch.Tensor, ModalityMap]:
            return encode_qwen3_vision_tower(
                visual=visual, pixel_values=pixel_values, meta=sm.raw_meta,
                vis_mrope_groups=coords, req_state=req_state, runtime=rt,
                touched_vis_layers=touched_vis_layers, has_projector_hooks=has_projector_hooks,
                vis_domain="vision_image", proj_domain="projector", mod_enum=Modality.VISION, batch_size=bsz,
                vis_grp_prot=g_prot, host_vis_prot_groups=p_cnt, media_prot_groups=m_prot,
                register_deepstack=(ds_count > 0), deepstack_prefix="deepstack_img",
            )

        streams.append(MediaStream("image", Modality.VISION, img_tok_id, "vision_image", "projector", _prep_img, _enc_img, tower="vision"))

    if has_vid and video_grid_thw is not None and pixel_values_videos is not None:
        v_thw_list = tuple((int(r[0]), int(r[1]), int(r[2])) for r in video_grid_thw.detach().cpu().tolist())  # check_public: allow-cold-sync

        def _prep_vid(sample_cnts: tuple[int, ...], m_off: int, _slots: torch.Tensor) -> StreamMeta:
            meta = prepare_qwen3_vision_meta(visual, video_grid_thw, dev, sample_media_tok_counts=sample_cnts, media_id_offset=m_off)
            return StreamMeta(
                merge_unit=meta.merge_unit, total_groups=meta.total_groups,
                media_group_counts=meta.media_group_counts, media_owner_samples=meta.media_owner_samples,
                grp_media_id_local=meta.grp_media_id_local, grp_local_offset=meta.grp_local_offset,
                group_media_id=meta.patch_media_id_block[:: meta.merge_unit],
                group_chunk_id=meta.patch_chunk_id_block[:: meta.merge_unit],
                max_chunks_per_media=max((int(r[0]) for r in v_thw_list), default=1),
                raw_meta=meta,
            )

        def _enc_vid(sm: StreamMeta, coords: torch.Tensor, g_prot: torch.Tensor | None, p_cnt: int, m_prot: tuple[int, ...] | None) -> tuple[torch.Tensor, ModalityMap]:
            return encode_qwen3_vision_tower(
                visual=visual, pixel_values=pixel_values_videos, meta=sm.raw_meta,
                vis_mrope_groups=coords, req_state=req_state, runtime=rt,
                touched_vis_layers=touched_vis_layers, has_projector_hooks=has_projector_hooks,
                vis_domain="vision_video", proj_domain="projector_video", mod_enum=Modality.VIDEO, batch_size=bsz,
                vis_grp_prot=g_prot, host_vis_prot_groups=p_cnt, media_prot_groups=m_prot,
                register_deepstack=(ds_count > 0), deepstack_prefix="deepstack_vid",
            )

        streams.append(MediaStream("video", Modality.VIDEO, vid_tok_id, "vision_video", "projector_video", _prep_vid, _enc_vid, tower="vision"))
    else:
        v_thw_list = ()

    def _build_geom(meta_by_name: dict[str, StreamMeta], _offsets: dict[str, int]) -> MediaGeometry:
        i_thw = tuple((int(r[0]), int(r[1]), int(r[2])) for r in image_grid_thw.detach().cpu().tolist()) if (has_img and image_grid_thw is not None) else ()  # check_public: allow-cold-sync
        img_m = meta_by_name.get("image")
        vid_m = meta_by_name.get("video")
        frm_toks = tuple(fl // img_m.merge_unit for fl in img_m.raw_meta.frame_lengths) if img_m is not None else ()
        vid_frm_toks = vid_m.raw_meta.media_frame_group_counts if vid_m is not None else ()
        if vid_m is not None:
            frm_toks = frm_toks + tuple(x for sub in vid_frm_toks for x in sub)
        return MediaGeometry(
            grid_thw=i_thw, video_grid_thw=v_thw_list, frame_token_counts=frm_toks,
            video_frame_token_counts=vid_frm_toks,
        )

    lm_embeds, lm_mrope, shrunk_cpos, llm_slots_by_proj = prepare_mm_lm_inputs(
        streams=streams,
        input_ids=input_ids,
        inputs_embeds=inputs_embeds,
        mrope_0=mrope_0,
        cache_position=cache_position,
        req_state=req_state,
        runtime=rt,
        parsed_pad=parsed_pad,
        supervised_pred_mask=supervised_pred_mask,
        build_geometry_fn=_build_geom,
    )

    if ds_count > 0:
        for proj_dom, ds_pfx, mod_target in (
            ("projector", "deepstack_img", Modality.VISION),
            ("projector_video", "deepstack_vid", Modality.VIDEO),
        ):
            slots = llm_slots_by_proj.get(proj_dom)
            if slots is None:
                continue
            for k in range(ds_count):
                ds_name = f"{ds_pfx}_{k}"
                req_state.transfer_coindexed(
                    proj_dom, ds_name, "llm", dst_name=ds_name, unit_ratio=1,
                    slot_positions=slots, slot_modality=mod_target,
                )
    return lm_embeds, lm_mrope, shrunk_cpos


assemble_multimodal_llm_v0 = assemble_qwen_multimodal_llm_v0


__all__ = [
    "EncodedTowerInput",
    "QwenEncodedTowerInput",
    "assemble_multimodal_llm_v0",
    "assemble_qwen_multimodal_llm_v0",
    "finalize_qwen_causal_lm_step",
    "group_lineage_to_llm",
    "inject_coindexed_slots",
    "prepare_qwen3_vl_family_lm_inputs",
    "prepare_qwen_shift_labels",
    "register_text_only_llm_v0",
    "resolve_qwen_3d_mrope",
]
