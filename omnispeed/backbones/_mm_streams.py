# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Modality-agnostic N-tower / N-stream prefill orchestration template for multimodal backbones.

Layer L2 (`omnispeed.backbones`): depends ONLY on `omnispeed.core`, `omnispeed.backbones._qwen_mm_common`,
`torch`, and stdlib (zero `transformers` import).

Decouples cold request-entry parsing from hot zero-sync tower encoding & placeholder contraction:
- Any backbone with `0, 1, 2, ... N` frontend streams (image, video, audio, pointcloud, timeseries, ...)
  declares a list of `MediaStream` entries and delegates to `prepare_mm_lm_inputs(...)`;
- Merges per-stream placeholder & supervision counts into a single batched cold-entry D2H sync;
- Dynamically assigns monotonically non-overlapping global `media_id_offset` prefixes across active streams;
- Populates `MediaGeometry` (legacy fields + open `extras`) and `input_ids(v0)` `ModalityMap` with positive counts only;
- Invokes `runtime.notify_hot_path_enter()` once, encodes every active stream with zero syncs, and hands off
  to `assemble_multimodal_llm_v0(...)`.

Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import torch

from omnispeed.backbones._qwen_mm_common import (
    EncodedTowerInput,
    assemble_multimodal_llm_v0,
    register_text_only_llm_v0,
)
from omnispeed.core._alignment import MediaGeometry
from omnispeed.core.layout import Modality, ModalityMap
from omnispeed.core.modality import ModalityCode
from omnispeed.core.state import RequestState
from omnispeed.core.types import ConfigValidationError


@dataclass(frozen=True, eq=False)
class StreamMeta:
    """Unified cold-entry host & device metadata returned by a `MediaStream.prepare_meta` callback."""

    merge_unit: int
    total_groups: int
    media_group_counts: tuple[int, ...]
    media_owner_samples: tuple[int, ...]
    grp_media_id_local: torch.Tensor
    grp_local_offset: torch.Tensor
    group_media_id: torch.Tensor
    group_chunk_id: torch.Tensor
    max_chunks_per_media: int = 0
    grp_span_id: torch.Tensor | None = None
    grp_span_offset: torch.Tensor | None = None
    raw_meta: Any = None


@dataclass(frozen=True, eq=False)
class MediaStream:
    """Declarative descriptor for one logical frontend stream entering `prepare_mm_lm_inputs`."""

    name: str
    modality: ModalityCode
    token_id: int
    enc_domain: str
    proj_domain: str
    prepare_meta: Callable[[tuple[int, ...], int, torch.Tensor], StreamMeta]
    encode: Callable[[StreamMeta, torch.Tensor, torch.Tensor | None, int, tuple[int, ...] | None], tuple[torch.Tensor, ModalityMap]]
    token_mask_2d: torch.Tensor | None = None
    tower: str = ""


def _split_media_protected_cold(
    sup_flat: torch.Tensor | None,
    orig_slots: torch.Tensor,
    g_tot: int,
    m_cnts: tuple[int, ...],
) -> tuple[int, ...] | None:
    if sup_flat is None or g_tot <= 0 or not m_cnts:
        return None
    s_vec = sup_flat.index_select(0, orig_slots)
    sums = torch.stack([s.to(torch.int64).sum() for s in torch.split(s_vec, list(m_cnts))])
    return tuple(int(x) for x in sums.detach().cpu().tolist())  # check_public: allow-cold-sync


def prepare_mm_lm_inputs(
    *,
    streams: Sequence[MediaStream],
    input_ids: torch.Tensor,
    inputs_embeds: torch.Tensor,
    mrope_0: torch.Tensor,
    cache_position: torch.Tensor,
    req_state: RequestState,
    runtime: Any,
    parsed_pad: tuple[torch.Tensor | None, str, tuple[int, ...], bool],
    supervised_pred_mask: torch.Tensor | None = None,
    build_geometry_fn: Callable[[dict[str, StreamMeta], dict[str, int]], MediaGeometry] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict[str, torch.Tensor]]:
    """Generic N-stream cold-entry parsing + zero-sync encoding + `llm(v0)` placeholder contraction."""
    bsz, l0 = input_ids.shape
    n0, dev = bsz * l0, input_ids.device
    q_valid_2d, pad_side, sample_valid_cnts, _ = parsed_pad
    flat_valid = q_valid_2d.reshape(n0) if q_valid_2d is not None else torch.ones(n0, dtype=torch.bool, device=dev)
    sample_id_flat = torch.arange(bsz, dtype=torch.int64, device=dev).repeat_interleave(l0)

    if not streams:
        runtime.notify_hot_path_enter()
        register_text_only_llm_v0(
            req_state=req_state,
            bsz=bsz,
            l0=l0,
            dev=dev,
            flat_valid=flat_valid,
            sample_id_flat=sample_id_flat,
            mrope_0=mrope_0,
            pad_side=pad_side,
            sample_valid_cnts=sample_valid_cnts,
        )
        return inputs_embeds, mrope_0, cache_position, {}

    valid_2d = flat_valid.view(bsz, l0)
    sup_2d = (valid_2d & supervised_pred_mask) if supervised_pred_mask is not None else None
    sup_flat = sup_2d.reshape(n0) if sup_2d is not None else None

    # Single merged cold-entry D2H sync for all active streams' placeholder & supervision counts:
    masks_2d = [
        (valid_2d & s.token_mask_2d.to(device=dev, dtype=torch.bool)) if s.token_mask_2d is not None else (valid_2d & (input_ids == s.token_id))
        for s in streams
    ]
    if len(masks_2d) > 1:
        tok_seen: set[int] = set()
        for s, m2 in zip(streams, masks_2d):
            if s.token_mask_2d is None:
                if s.token_id in tok_seen:
                    raise ConfigValidationError(
                        f"Multiple MediaStreams share token_id={s.token_id} without explicit disjoint `token_mask_2d`."
                    )
                tok_seen.add(s.token_id)
    cnt_cols = [m.sum(dim=1) for m in masks_2d]
    if sup_2d is not None:
        cnt_cols.extend((sup_2d & m).sum(dim=1) for m in masks_2d)
    raw_mat = torch.stack(cnt_cols, dim=1).detach().cpu().tolist()  # check_public: allow-cold-sync

    n_s = len(streams)
    sample_orig_by_s: list[tuple[int, ...]] = [tuple(int(raw_mat[b][i]) for b in range(bsz)) for i in range(n_s)]
    sample_sup_by_s: list[tuple[int, ...]] = (
        [tuple(int(raw_mat[b][n_s + i]) for b in range(bsz)) for i in range(n_s)]
        if sup_2d is not None
        else [(0,) * bsz for _ in range(n_s)]
    )

    is_any_media_flat = torch.zeros(n0, dtype=torch.bool, device=dev)
    in_mod = torch.full((n0,), int(Modality.PAD), dtype=torch.int8, device=dev)
    in_media = torch.full((n0,), -1, dtype=torch.int64, device=dev)
    in_chunk = torch.zeros(n0, dtype=torch.int64, device=dev)

    metas: list[StreamMeta] = []
    meta_by_name: dict[str, StreamMeta] = {}
    offsets_by_name: dict[str, int] = {}
    orig_slots_by_s: list[torch.Tensor] = []
    media_prot_by_s: list[tuple[int, ...] | None] = []
    media_offset = 0

    for i, s in enumerate(streams):
        m_flat = masks_2d[i].reshape(n0)
        is_any_media_flat = is_any_media_flat | m_flat
        in_mod = torch.where(m_flat, torch.full_like(in_mod, int(s.modality)), in_mod)
        g_i = sum(sample_orig_by_s[i])
        slots_i = (
            torch.argsort((~m_flat).to(torch.uint8), stable=True)[:g_i]
            if g_i > 0
            else torch.empty(0, dtype=torch.int64, device=dev)
        )
        orig_slots_by_s.append(slots_i)
        meta_i = s.prepare_meta(sample_orig_by_s[i], media_offset, slots_i)
        metas.append(meta_i)
        meta_by_name[s.name] = meta_i
        offsets_by_name[s.name] = media_offset
        media_offset += len(meta_i.media_group_counts)
        if meta_i.total_groups > 0:
            in_media = in_media.index_copy(0, slots_i, meta_i.group_media_id)
            in_chunk = in_chunk.index_copy(0, slots_i, meta_i.group_chunk_id)
        media_prot_by_s.append(_split_media_protected_cold(sup_flat, slots_i, meta_i.total_groups, meta_i.media_group_counts))

    is_txt_flat = flat_valid & (~is_any_media_flat)
    in_mod = torch.where(is_txt_flat, torch.full_like(in_mod, int(Modality.TEXT)), in_mod)
    in_prot = (is_txt_flat | sup_flat) if sup_flat is not None else is_txt_flat

    if build_geometry_fn is not None:
        req_state.media_geometry = build_geometry_fn(meta_by_name, offsets_by_name)

    coord_dims = int(mrope_0.shape[0]) if mrope_0.ndim == 3 else 1
    mrope_flat = mrope_0.reshape(coord_dims, n0)

    total_val_0 = sum(sample_valid_cnts)
    total_media_0 = sum(m.total_groups for m in metas)
    total_txt = total_val_0 - total_media_0
    total_media_prot = sum(sum(sp) for sp in sample_sup_by_s)

    host_mod_0: dict[ModalityCode, int] = {Modality.TEXT: total_txt}
    host_unprot_0: dict[ModalityCode, int] = {Modality.TEXT: 0}
    for i, s in enumerate(streams):
        g_i = metas[i].total_groups
        p_i = sum(sample_sup_by_s[i])
        if g_i > 0:
            host_mod_0[s.modality] = host_mod_0.get(s.modality, 0) + g_i
            host_unprot_0[s.modality] = host_unprot_0.get(s.modality, 0) + max(0, g_i - p_i)

    sample_prot_0: list[int] = []
    sample_mod_0: list[dict[ModalityCode, int]] = []
    sample_unprot_0: list[dict[ModalityCode, int]] = []
    for b in range(bsz):
        med_b = sum(sample_orig_by_s[i][b] for i in range(n_s))
        sup_b = sum(sample_sup_by_s[i][b] for i in range(n_s))
        txt_b = sample_valid_cnts[b] - med_b
        sample_prot_0.append(txt_b + sup_b)
        d_m: dict[ModalityCode, int] = {Modality.TEXT: txt_b}
        d_u: dict[ModalityCode, int] = {Modality.TEXT: 0}
        for i, s in enumerate(streams):
            c_bi = sample_orig_by_s[i][b]
            if c_bi > 0:
                d_m[s.modality] = d_m.get(s.modality, 0) + c_bi
                d_u[s.modality] = d_u.get(s.modality, 0) + max(0, c_bi - sample_sup_by_s[i][b])
        sample_mod_0.append(d_m)
        sample_unprot_0.append(d_u)

    all_media_cnts_0: tuple[int, ...] = tuple(c for m in metas for c in m.media_group_counts)
    req_state.register_domain(
        ModalityMap(
            domain="input_ids",
            version=0,
            layout="padded_3d",
            batch_size=bsz,
            seq_len=l0,
            sample_id=sample_id_flat,
            media_id=in_media,
            chunk_id=in_chunk,
            modality=in_mod,
            valid_mask=flat_valid,
            protected=in_prot,
            native_coords=mrope_flat,
            mass=torch.where(flat_valid, torch.ones(n0, dtype=torch.float32, device=dev), torch.zeros(n0, dtype=torch.float32, device=dev)),
            host_valid_count=total_val_0,
            host_protected_count=total_txt + total_media_prot,
            host_modality_counts=host_mod_0,
            host_unprotected_modality_counts=host_unprot_0,
            host_media_counts=all_media_cnts_0,
            pad_side=pad_side,
            host_sample_valid_counts=sample_valid_cnts,
            host_sample_protected_counts=tuple(sample_prot_0),
            host_sample_unprotected_modality_counts=tuple(sample_unprot_0),
            host_sample_modality_counts=tuple(sample_mod_0),
        )
    )

    runtime.notify_hot_path_enter()

    # Pass-2 ONLY: schedule `s.encode(...)` in topological `tower_execution_order()`,
    # while keeping Pass-1 (`media_id_offset` / `MediaGeometry`) and Pass-3 (`encoded_towers` slot order)
    # strictly in canonical declaration order so `media_id` and `host_media_counts` stay bit-identical:
    tower_rank: dict[str, int] = {}
    if hasattr(runtime, "plan") and hasattr(runtime.plan, "tower_execution_order"):
        for r_i, t_name in enumerate(runtime.plan.tower_execution_order()):
            tower_rank[t_name] = r_i
    exec_indices = sorted(
        range(len(streams)),
        key=lambda idx_s: (tower_rank.get(streams[idx_s].tower or streams[idx_s].name, 10_000), idx_s),
    )

    encoded_towers: list[EncodedTowerInput | None] = [None] * len(streams)
    for i in exec_indices:
        s = streams[i]
        meta_i = metas[i]
        slots_i = orig_slots_by_s[i]
        sup_cnt_i = sum(sample_sup_by_s[i])
        grp_prot_i = sup_flat.index_select(0, slots_i) if sup_flat is not None else None
        grp_coords_i = mrope_flat.index_select(1, slots_i)
        proj_h, proj_map = s.encode(meta_i, grp_coords_i, grp_prot_i, sup_cnt_i, media_prot_by_s[i])
        encoded_towers[i] = EncodedTowerInput(
            modality=s.modality,
            token_id=s.token_id,
            vis_domain=s.enc_domain,
            proj_domain=s.proj_domain,
            merge_unit=meta_i.merge_unit,
            media_id_offset=offsets_by_name[s.name],
            media_group_counts=meta_i.media_group_counts,
            media_owner_samples=meta_i.media_owner_samples,
            sample_orig_counts=sample_orig_by_s[i],
            sample_sup_counts=sample_sup_by_s[i],
            media_prot_counts=media_prot_by_s[i],
            orig_slots=slots_i,
            orig_media_id_global=meta_i.group_media_id,
            orig_chunk_id=meta_i.group_chunk_id,
            grp_media_id_local=meta_i.grp_media_id_local,
            grp_local_offset=meta_i.grp_local_offset,
            proj_hidden=proj_h,
            proj_map=proj_map.to_device(dev),
            max_chunks_per_media=meta_i.max_chunks_per_media,
            grp_span_id=meta_i.grp_span_id,
            grp_span_offset=meta_i.grp_span_offset,
        )

    return assemble_multimodal_llm_v0(
        req_state=req_state,
        input_ids=input_ids,
        inputs_embeds=inputs_embeds,
        mrope_0=mrope_0,
        cache_position=cache_position,
        flat_valid=flat_valid,
        is_txt_flat=is_txt_flat,
        sample_id_flat=sample_id_flat,
        pad_side=pad_side,
        sample_valid_cnts=sample_valid_cnts,
        towers=tuple(t for t in encoded_towers if t is not None),
    )


__all__ = [
    "MediaStream",
    "StreamMeta",
    "prepare_mm_lm_inputs",
]
