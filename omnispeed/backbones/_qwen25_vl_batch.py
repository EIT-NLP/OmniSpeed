# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""`Qwen2.5-VL` `B >= 1` padded batch, multi-image, video (`video_grid_thw`), Warm-Cache, & ViT Restore helpers.

Layer L2 (`omnispeed.backbones`): depends ONLY on `omnispeed.core`, `omnispeed.backbones.spec`,
`torch`, and stdlib. Keeps `qwen25_vl.py` lean (`< 900` lines) while upholding zero hot-path syncs.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from omnispeed.backbones._mm_streams import MediaStream, StreamMeta, prepare_mm_lm_inputs
from omnispeed.backbones._qwen_mm_common import resolve_qwen_3d_mrope
from omnispeed.backbones.spec import parse_padded_attention_mask
from omnispeed.core._alignment import MediaGeometry
from omnispeed.core.layout import (
    DeltaStatus,
    LayoutDelta,
    Modality,
    ModalityMap,
)
from omnispeed.core.state import RequestState
from omnispeed.core.types import ConfigValidationError, PROJ_IN


@dataclass(frozen=True, eq=False)
class _VisionEntryMeta:
    """Host-computed visual/video metadata prepared once at cold request entry (outside zero-sync zone)."""

    merge_unit: int
    total_patches: int
    total_groups: int
    media_group_counts: tuple[int, ...]
    media_owner_samples: tuple[int, ...]
    media_frame_group_counts: tuple[tuple[int, ...], ...]
    num_windows: int
    num_frames: int
    max_win_seqlen: int
    max_full_seqlen: int
    window_index: torch.Tensor
    cu_win_init: torch.Tensor
    cu_full_init: torch.Tensor
    patch_win_id_init: torch.Tensor
    patch_frm_id_init: torch.Tensor
    patch_sample_id_raster: torch.Tensor
    patch_media_id_raster: torch.Tensor
    patch_chunk_id_raster: torch.Tensor
    grp_media_id_local: torch.Tensor
    grp_local_offset: torch.Tensor


@dataclass
class _VisLoopState:
    """Mutable per-tower visual state supporting `Select`, `ToMe` (`Merge`), `Restore`, and GC recompute."""

    domain: str
    meta: _VisionEntryMeta
    pos_emb: tuple[torch.Tensor, torch.Tensor]
    cu_win: torch.Tensor
    cu_full: torch.Tensor
    patch_win_id: torch.Tensor
    patch_frm_id: torch.Tensor
    patch_orig_raster: torch.Tensor
    cur_ver: int
    anchor_snaps: dict[int, tuple[tuple[torch.Tensor, torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]] = field(
        default_factory=dict
    )
    layer_in_maps: dict[int, ModalityMap] = field(default_factory=dict)
    layer_native_snaps: dict[tuple[int, int], tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], torch.Tensor]] = field(
        default_factory=dict
    )


def prepare_vision_entry_meta(
    visual: nn.Module,
    grid_thw: torch.Tensor,
    device: torch.device,
    *,
    sample_media_tok_counts: tuple[int, ...] | None = None,
    media_id_offset: int = 0,
) -> _VisionEntryMeta:
    """One-time cold request-entry host calculation of window, frame, chunk, and owner-sample bounds."""
    merge_unit = int(visual.spatial_merge_unit)
    grid_cpu = [
        (int(r[0]), int(r[1]), int(r[2])) for r in grid_thw.detach().cpu().tolist()  # check_public: allow-cold-sync
    ]
    media_group_counts = tuple((t * h * w) // merge_unit for t, h, w in grid_cpu)
    total_groups = sum(media_group_counts)

    if sample_media_tok_counts is not None:
        if sum(sample_media_tok_counts) != total_groups:
            raise ConfigValidationError(
                f"Placeholder token count {sum(sample_media_tok_counts)} in input_ids != grid_thw groups {total_groups}."
            )
        owners: list[int] = []
        b_cur = 0
        rem = sample_media_tok_counts[0] if sample_media_tok_counts else 0
        for g_cnt in media_group_counts:
            while b_cur < len(sample_media_tok_counts) and rem == 0:
                b_cur += 1
                rem = sample_media_tok_counts[b_cur] if b_cur < len(sample_media_tok_counts) else 0
            if g_cnt > rem:
                raise ConfigValidationError("Single media item spans across multiple batch rows in input_ids.")
            owners.append(b_cur)
            rem -= g_cnt
        media_owners = tuple(owners)
    else:
        media_owners = (0,) * len(media_group_counts)

    window_index, cu_win_raw = visual.get_window_index(grid_thw)
    cu_win_dedup: list[int] = [0]
    for val in cu_win_raw:
        if int(val) != cu_win_dedup[-1]:
            cu_win_dedup.append(int(val))
    num_windows = len(cu_win_dedup) - 1
    max_win_seqlen = max(cu_win_dedup[j + 1] - cu_win_dedup[j] for j in range(num_windows))
    patch_win_list = [w for w in range(num_windows) for _ in range(cu_win_dedup[w + 1] - cu_win_dedup[w])]

    cu_full_list: list[int] = [0]
    patch_frm_list: list[int] = []
    patch_sample_list: list[int] = []
    patch_media_list: list[int] = []
    patch_chunk_list: list[int] = []
    grp_media_local: list[int] = []
    grp_off_list: list[int] = []
    media_frm_grps: list[tuple[int, ...]] = []
    frame_cursor, max_full_seqlen = 0, 0
    for m_idx, (t, h, w) in enumerate(grid_cpu):
        frm_patches = h * w
        frm_groups = frm_patches // merge_unit
        media_frm_grps.append((frm_groups,) * t)
        max_full_seqlen = max(max_full_seqlen, frm_patches)
        g_m = media_group_counts[m_idx]
        own_b = media_owners[m_idx]
        patch_sample_list.extend([own_b] * (t * frm_patches))
        patch_media_list.extend([media_id_offset + m_idx] * (t * frm_patches))
        grp_media_local.extend([m_idx] * g_m)
        grp_off_list.extend(range(g_m))
        for f_local in range(t):
            cu_full_list.append(cu_full_list[-1] + frm_patches)
            patch_frm_list.extend([frame_cursor] * frm_patches)
            patch_chunk_list.extend([f_local] * frm_patches)
            frame_cursor += 1

    return _VisionEntryMeta(
        merge_unit=merge_unit,
        total_patches=total_groups * merge_unit,
        total_groups=total_groups,
        media_group_counts=media_group_counts,
        media_owner_samples=media_owners,
        media_frame_group_counts=tuple(media_frm_grps),
        num_windows=num_windows,
        num_frames=frame_cursor,
        max_win_seqlen=max_win_seqlen,
        max_full_seqlen=max_full_seqlen,
        window_index=window_index.to(device=device, dtype=torch.int64),
        cu_win_init=torch.tensor(cu_win_dedup, dtype=torch.int32, device=device),  # check_public: allow-cold-sync
        cu_full_init=torch.tensor(cu_full_list, dtype=torch.int32, device=device),  # check_public: allow-cold-sync
        patch_win_id_init=torch.tensor(patch_win_list, dtype=torch.int64, device=device),  # check_public: allow-cold-sync
        patch_frm_id_init=torch.tensor(patch_frm_list, dtype=torch.int64, device=device),  # check_public: allow-cold-sync
        patch_sample_id_raster=torch.tensor(patch_sample_list, dtype=torch.int64, device=device),  # check_public: allow-cold-sync
        patch_media_id_raster=torch.tensor(patch_media_list, dtype=torch.int64, device=device),  # check_public: allow-cold-sync
        patch_chunk_id_raster=torch.tensor(patch_chunk_list, dtype=torch.int64, device=device),  # check_public: allow-cold-sync
        grp_media_id_local=torch.tensor(grp_media_local, dtype=torch.int64, device=device),  # check_public: allow-cold-sync
        grp_local_offset=torch.tensor(grp_off_list, dtype=torch.int64, device=device),  # check_public: allow-cold-sync
    )


def sync_vis_layout(vstate: _VisLoopState, req_state: RequestState, cur_patches: int, dev: torch.device) -> None:
    """Zero-sync ViT patch layout update supporting `Select`, `Merge` (`ToMe`), and `Restore`."""
    dom = vstate.domain
    latest_map = req_state.current_map(dom)
    if latest_map.version == vstate.cur_ver:
        return
    vstate.anchor_snaps[vstate.cur_ver] = (
        vstate.pos_emb, vstate.patch_win_id, vstate.patch_frm_id, vstate.patch_orig_raster
    )

    restore_anc_ver = req_state.step_cache.get(("_restore_info", dom, latest_map.version))
    if restore_anc_ver is not None and restore_anc_ver in vstate.anchor_snaps:
        anc_pos, anc_win, anc_frm, anc_ras = vstate.anchor_snaps[restore_anc_ver]
        if int(anc_win.shape[0]) == cur_patches:
            vstate.pos_emb = (anc_pos[0].to(dev), anc_pos[1].to(dev))
            vstate.patch_win_id = anc_win.to(dev)
            vstate.patch_frm_id = anc_frm.to(dev)
            vstate.patch_orig_raster = anc_ras.to(dev)
        else:
            sc_delta = req_state.layout_graph.compose_path(dom, restore_anc_ver, dom, latest_map.version)
            o2n = sc_delta.old_to_new.to(dev)
            sel = torch.argsort((o2n < 0).to(torch.uint8), stable=True)[:cur_patches]
            vstate.pos_emb = (anc_pos[0].to(dev).index_select(0, sel), anc_pos[1].to(dev).index_select(0, sel))
            vstate.patch_win_id = anc_win.to(dev).index_select(0, sel)
            vstate.patch_frm_id = anc_frm.to(dev).index_select(0, sel)
            vstate.patch_orig_raster = anc_ras.to(dev).index_select(0, sel)
    else:
        saved_reps = req_state.step_cache.get(("_merge_reps", dom, latest_map.version))
        if isinstance(saved_reps, torch.Tensor) and int(saved_reps.shape[0]) == cur_patches and latest_map.version == vstate.cur_ver + 1:
            rep_src = saved_reps.to(device=dev, dtype=torch.int64)
        else:
            step_delta = req_state.layout_graph.compose_path(dom, vstate.cur_ver, dom, latest_map.version)
            o2n = step_delta.old_to_new.to(dev)
            prev_n = int(o2n.shape[0])
            valid = (o2n >= 0) & (o2n < cur_patches)
            safe_dst = torch.where(valid, o2n, torch.full_like(o2n, cur_patches))
            rep_buf = torch.full((cur_patches + 1,), prev_n, dtype=torch.int64, device=dev)
            src_idx = torch.arange(prev_n, dtype=torch.int64, device=dev)
            rep_buf.scatter_reduce_(
                0, safe_dst, torch.where(valid, src_idx, torch.full_like(src_idx, prev_n)), reduce="amin", include_self=True
            )
            rep_src = rep_buf[:cur_patches].clamp(max=max(0, prev_n - 1))

        vstate.pos_emb = (
            vstate.pos_emb[0].to(dev).index_select(0, rep_src),
            vstate.pos_emb[1].to(dev).index_select(0, rep_src),
        )
        vstate.patch_win_id = vstate.patch_win_id.to(dev).index_select(0, rep_src)
        vstate.patch_frm_id = vstate.patch_frm_id.to(dev).index_select(0, rep_src)
        vstate.patch_orig_raster = vstate.patch_orig_raster.to(dev).index_select(0, rep_src)

    meta = vstate.meta
    ones_i32 = torch.ones_like(vstate.patch_win_id, dtype=torch.int32)
    win_cnt = torch.zeros(meta.num_windows, dtype=torch.int32, device=dev).scatter_add_(0, vstate.patch_win_id, ones_i32)
    vstate.cu_win = F.pad(win_cnt.cumsum(dim=0, dtype=torch.int32), (1, 0), value=0)

    frm_cnt = torch.zeros(meta.num_frames, dtype=torch.int32, device=dev).scatter_add_(0, vstate.patch_frm_id, ones_i32)
    vstate.cu_full = F.pad(frm_cnt.cumsum(dim=0, dtype=torch.int32), (1, 0), value=0)
    vstate.cur_ver = latest_map.version


def sync_qwen25_vis_block(
    req: RequestState, vis_dom: str, v_idx: int, cur_len: int, dev: torch.device, full_blk: bool
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], torch.Tensor | None] | None:
    vstate = req.metadata.get(("_vis_state", vis_dom))
    if not isinstance(vstate, _VisLoopState):
        return None
    snap_key = (v_idx, cur_len)
    if snap_key in vstate.layer_native_snaps:
        cu_s, pos_s, seg_s = vstate.layer_native_snaps[snap_key]
        return cu_s.to(dev), (pos_s[0].to(dev), pos_s[1].to(dev)), seg_s.to(dev)
    need_snap = torch.is_grad_enabled() or req.phase == "train"
    with torch.no_grad():
        sync_vis_layout(vstate, req, cur_len, dev)
        cu_eff = (vstate.cu_full if full_blk else vstate.cu_win).to(dev)
        pos_sub = (vstate.pos_emb[0].to(dev), vstate.pos_emb[1].to(dev))
        seg_id = (vstate.patch_frm_id if full_blk else vstate.patch_win_id).to(dev)
    if need_snap:
        vstate.layer_native_snaps[snap_key] = (cu_eff, pos_sub, seg_id)
    return cu_eff, pos_sub, seg_id


def encode_qwen25_media_tower(
    *,
    visual: nn.Module,
    pixel_values: torch.Tensor,
    rotary_pos_emb_raw: torch.Tensor,
    meta: _VisionEntryMeta,
    vis_mrope_groups: torch.Tensor,
    req_state: RequestState,
    runtime: Any,
    touched_vis_layers: set[int],
    has_projector_hooks: bool,
    vis_domain: str = "vision_image",
    proj_domain: str = "projector",
    mod_enum: Modality = Modality.VISION,
    batch_size: int = 1,
    vis_grp_prot: torch.Tensor | None = None,
    host_vis_prot_groups: int = 0,
    media_prot_groups: tuple[int, ...] | None = None,
) -> tuple[torch.Tensor, ModalityMap]:
    """Zero-sync ViT + PatchMerger execution for `vision_image` or `vision_video` (with `ToMe/Restore` & GC)."""
    dev = pixel_values.device
    unit, g0, p0 = meta.merge_unit, meta.total_groups, meta.total_patches
    p_prot = host_vis_prot_groups * unit

    hidden_states = visual.patch_embed(pixel_values.to(dtype=visual.dtype))
    rotary = rotary_pos_emb_raw.to(device=dev)
    patch_coords_v0 = vis_mrope_groups.repeat_interleave(unit, dim=1)
    patch_prot_v0 = (
        vis_grp_prot.to(device=dev, dtype=torch.bool).repeat_interleave(unit)
        if vis_grp_prot is not None
        else torch.zeros(p0, dtype=torch.bool, device=dev)
    )
    vis_mod = torch.full((p0,), int(mod_enum), dtype=torch.int8, device=dev)
    grp_ids_v0 = torch.arange(g0, dtype=torch.int64, device=dev).repeat_interleave(unit)
    patch_media_cnts = tuple(c * unit for c in meta.media_group_counts)
    patch_media_prot = tuple(c * unit for c in media_prot_groups) if media_prot_groups is not None else ((0,) * len(patch_media_cnts))

    vis_map_v0 = ModalityMap(
        domain=vis_domain, version=0, layout="packed_1d", batch_size=batch_size, seq_len=None,
        sample_id=meta.patch_sample_id_raster, media_id=meta.patch_media_id_raster, chunk_id=meta.patch_chunk_id_raster,
        modality=vis_mod, valid_mask=torch.ones(p0, dtype=torch.bool, device=dev), protected=patch_prot_v0,
        native_coords=patch_coords_v0, mass=torch.ones(p0, dtype=torch.float32, device=dev),
        host_valid_count=p0, host_protected_count=p_prot,
        host_modality_counts={mod_enum: p0}, host_unprotected_modality_counts={mod_enum: max(0, p0 - p_prot)},
        host_media_counts=patch_media_cnts, merge_unit=unit, merge_group_id=grp_ids_v0,
        host_media_protected_counts=patch_media_prot,
    )
    req_state.register_domain(vis_map_v0)

    patch_win_perm = (meta.window_index[:, None] * unit + torch.arange(unit, dtype=torch.int64, device=dev)[None, :]).reshape(-1)
    hidden_states = hidden_states.index_select(0, patch_win_perm)
    rotary = rotary.index_select(0, patch_win_perm)
    emb = torch.cat((rotary, rotary), dim=-1)

    vis_map_v1 = ModalityMap(
        domain=vis_domain, version=1, layout="packed_1d", batch_size=batch_size, seq_len=None,
        sample_id=vis_map_v0.sample_id.index_select(0, patch_win_perm),
        media_id=vis_map_v0.media_id.index_select(0, patch_win_perm),
        chunk_id=vis_map_v0.chunk_id.index_select(0, patch_win_perm),
        modality=vis_mod, valid_mask=vis_map_v0.valid_mask,
        protected=patch_prot_v0.index_select(0, patch_win_perm),
        native_coords=patch_coords_v0.index_select(1, patch_win_perm),
        mass=vis_map_v0.mass, host_valid_count=p0, host_protected_count=p_prot,
        host_modality_counts={mod_enum: p0}, host_unprotected_modality_counts={mod_enum: max(0, p0 - p_prot)},
        host_media_counts=patch_media_cnts, merge_unit=unit, merge_group_id=grp_ids_v0,
        host_media_protected_counts=patch_media_prot,
    )
    req_state.layout_graph.add_edge(
        LayoutDelta.from_old_to_new(
            src_domain=vis_domain, src_version=0, dst_domain=vis_domain, dst_version=1,
            num_in=p0, num_out=p0, old_to_new=torch.argsort(patch_win_perm),
        ),
        vis_map_v1,
    )

    vstate = _VisLoopState(
        domain=vis_domain, meta=meta, pos_emb=(emb.cos(), emb.sin()),
        cu_win=meta.cu_win_init, cu_full=meta.cu_full_init,
        patch_win_id=meta.patch_win_id_init, patch_frm_id=meta.patch_frm_id_init,
        patch_orig_raster=patch_win_perm, cur_ver=1,
    )
    vstate.anchor_snaps[1] = (vstate.pos_emb, vstate.patch_win_id, vstate.patch_frm_id, vstate.patch_orig_raster)
    req_state.metadata[("_vis_state", vis_domain)] = vstate
    prev_dom = req_state.metadata.get("_active_vis_domain")
    req_state.metadata["_active_vis_domain"] = vis_domain
    fullatt_set = set(int(x) for x in visual.fullatt_block_indexes)
    proj_ckey = "projector" if proj_domain == "projector" else proj_domain

    try:
        for layer_idx, blk in enumerate(visual.blocks):
            vstate.layer_in_maps[layer_idx] = req_state.current_map(vis_domain)
            is_full = layer_idx in fullatt_set
            cu_now = vstate.cu_full if is_full else vstate.cu_win
            max_seqlen_now = meta.max_full_seqlen if is_full else meta.max_win_seqlen
            use_manual_gc = (
                getattr(visual, "gradient_checkpointing", False)
                and visual.training
                and not getattr(blk, "gradient_checkpointing", False)
            )
            if layer_idx in touched_vis_layers:
                if use_manual_gc:
                    def _gc_vblk(*a: Any, _b: nn.Module = blk, _ms: int = max_seqlen_now, _vd: str = vis_domain) -> torch.Tensor:
                        with runtime.bind_active_request(req_state):
                            return _b(*a, _omni_max_seqlen=_ms, _omni_req=req_state, _omni_vis_domain=_vd)

                    hidden_states = visual._gradient_checkpointing_func(
                        _gc_vblk, hidden_states, cu_now, None, vstate.pos_emb
                    )
                else:
                    hidden_states = blk(
                        hidden_states, cu_seqlens=cu_now, position_embeddings=vstate.pos_emb,
                        _omni_max_seqlen=max_seqlen_now, _omni_req=req_state, _omni_vis_domain=vis_domain,
                    )
                sync_vis_layout(vstate, req_state, int(hidden_states.shape[0]), hidden_states.device)
            elif use_manual_gc:
                hidden_states = visual._gradient_checkpointing_func(
                    partial(blk.__call__, _omni_max_seqlen=max_seqlen_now), hidden_states, cu_now, None, vstate.pos_emb
                )
            else:
                hidden_states = blk(
                    hidden_states, cu_seqlens=cu_now, position_embeddings=vstate.pos_emb, _omni_max_seqlen=max_seqlen_now
                )

        proj_sigs = runtime.plan.signals_for_site("projector", req_state.phase) if "projector" in runtime.plan.spec.sites else ()
        need_proj_g = (
            PROJ_IN in proj_sigs
            and hasattr(runtime.plan, "site_needs_autograd")
            and runtime.plan.site_needs_autograd("projector", req_state.phase)
        )
        if PROJ_IN in proj_sigs and has_projector_hooks:
            req_state.signals[(proj_ckey, "projector", PROJ_IN)] = hidden_states if need_proj_g else hidden_states.detach()
        if has_projector_hooks:
            hidden_states = runtime.execute_stream_site(
                req_state=req_state, site="projector", timing="pre", call_key=proj_ckey,
                hidden=hidden_states, domain=vis_domain, seq_dim=0,
            )
            sync_vis_layout(vstate, req_state, int(hidden_states.shape[0]), hidden_states.device)

        if int(hidden_states.shape[0]) % unit != 0:
            raise ConfigValidationError(
                f"PatchMerger requires patch count divisible by merge_unit={unit}, got {int(hidden_states.shape[0])}."
            )
        merged_win = visual.merger(hidden_states)
        m_dev, k1 = merged_win.device, int(merged_win.shape[0])
        orig_raster_grp = (vstate.patch_orig_raster[::unit] // unit).to(m_dev)
        inv_perm = torch.argsort(orig_raster_grp)
        proj_hidden = merged_win.index_select(0, inv_perm)
        if PROJ_IN in proj_sigs:
            p_in_raster = hidden_states.view(k1, unit * int(hidden_states.shape[-1])).index_select(0, inv_perm)
            req_state.signals[(proj_ckey, "projector", PROJ_IN)] = p_in_raster if need_proj_g else p_in_raster.detach()
        raster_group_ids = orig_raster_grp.index_select(0, inv_perm)

        vis_last_map = req_state.current_map(vis_domain).to_device(m_dev)
        delta_to_proj = LayoutDelta.from_old_to_new(
            src_domain=vis_domain, src_version=vstate.cur_ver, dst_domain=proj_domain, dst_version=0,
            num_in=vis_last_map.num_tokens, num_out=k1, old_to_new=torch.argsort(inv_perm).repeat_interleave(unit),
            forced_status=torch.full((vis_last_map.num_tokens,), int(DeltaStatus.MERGED), dtype=torch.int8, device=m_dev),
        )
        proj_prot_v0 = (
            vis_grp_prot.to(device=m_dev, dtype=torch.bool).index_select(0, raster_group_ids)
            if vis_grp_prot is not None
            else torch.zeros(k1, dtype=torch.bool, device=m_dev)
        )
        if len(meta.media_group_counts) == 1:
            proj_media_cnts: tuple[int, ...] | None = (k1,)
        elif k1 == g0:
            proj_media_cnts = meta.media_group_counts
        elif vis_last_map.host_media_counts is not None and len(vis_last_map.host_media_counts) == len(meta.media_group_counts):
            proj_media_cnts = tuple(c // unit for c in vis_last_map.host_media_counts)
        else:
            proj_media_cnts = None

        proj_m_prot = media_prot_groups if (media_prot_groups is not None and proj_media_cnts is not None and len(media_prot_groups) == len(proj_media_cnts)) else ((0,) * len(proj_media_cnts) if proj_media_cnts is not None else None)
        proj_frm_bkts = meta.media_frame_group_counts if (k1 == g0 and host_vis_prot_groups == 0) else None
        proj_flat_bkts = tuple(x for sub in proj_frm_bkts for x in sub) if proj_frm_bkts is not None else None
        proj_map_v0 = ModalityMap(
            domain=proj_domain, version=0, layout="packed_1d", batch_size=batch_size, seq_len=None,
            sample_id=meta.patch_sample_id_raster[::unit].to(m_dev).index_select(0, raster_group_ids),
            media_id=meta.patch_media_id_raster[::unit].to(m_dev).index_select(0, raster_group_ids),
            chunk_id=meta.patch_chunk_id_raster[::unit].to(m_dev).index_select(0, raster_group_ids),
            modality=torch.full((k1,), int(mod_enum), dtype=torch.int8, device=m_dev),
            valid_mask=torch.ones(k1, dtype=torch.bool, device=m_dev),
            protected=proj_prot_v0,
            native_coords=vis_mrope_groups.to(m_dev).index_select(1, raster_group_ids),
            mass=vis_last_map.mass.view(k1, unit).sum(dim=-1).index_select(0, inv_perm),
            host_valid_count=k1, host_protected_count=host_vis_prot_groups,
            host_modality_counts={mod_enum: k1},
            host_unprotected_modality_counts={mod_enum: max(0, k1 - host_vis_prot_groups)},
            host_media_counts=proj_media_cnts,
            host_media_protected_counts=proj_m_prot,
            host_bucket_counts=proj_flat_bkts,
            host_sample_bucket_counts=proj_frm_bkts,
        )
        req_state.layout_graph.add_edge(delta_to_proj, proj_map_v0)

        if has_projector_hooks:
            proj_hidden = runtime.execute_stream_site(
                req_state=req_state, site="projector", timing="post", call_key=proj_ckey,
                hidden=proj_hidden, domain=proj_domain, seq_dim=0,
            )
        return proj_hidden, req_state.current_map(proj_domain)
    finally:
        if prev_dom is None:
            req_state.metadata.pop("_active_vis_domain", None)
        else:
            req_state.metadata["_active_vis_domain"] = prev_dom
        if not torch.is_grad_enabled():
            req_state.metadata.pop(("_vis_state", vis_domain), None)


def prepare_qwen25_lm_inputs(
    *,
    model: nn.Module,
    input_ids: torch.Tensor,
    inputs_embeds: torch.Tensor,
    attention_mask: torch.Tensor | None,
    position_ids: torch.Tensor | None,
    cache_position: torch.Tensor,
    pixel_values: torch.Tensor | None,
    image_grid_thw: torch.Tensor | None,
    second_per_grid_ts: torch.Tensor | None,
    req_state: RequestState,
    runtime: Any,
    touched_vis_layers: set[int],
    has_projector_hooks: bool,
    pixel_values_videos: torch.Tensor | None = None,
    video_grid_thw: torch.Tensor | None = None,
    supervised_pred_mask: torch.Tensor | None = None,
    host_extra_protected: int = 0,
    rope_deltas_override: torch.Tensor | None = None,
    parsed_pad: tuple[torch.Tensor | None, str, tuple[int, ...], bool] | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Assemble `(inputs_embeds, 3D mrope_position_ids, cache_position)` across `B>=1`, multi-image, video, & Warm-Cache."""
    del host_extra_protected
    bsz, l0 = input_ids.shape
    dev = input_ids.device
    eff_pad = (
        parsed_pad
        if parsed_pad is not None
        else parse_padded_attention_mask(attention_mask, batch_size=bsz, raw_q_len=l0, device=dev, phase=req_state.phase)
    )
    mrope_0 = resolve_qwen_3d_mrope(
        position_ids=position_ids,
        bsz=bsz,
        l0=l0,
        dev=dev,
        phase=req_state.phase,
        q_valid_2d=eff_pad[0],
        req_state=req_state,
        compute_rope_fn=lambda r_mask: model.model.get_rope_index(
            input_ids,
            image_grid_thw=image_grid_thw,
            video_grid_thw=video_grid_thw,
            second_per_grid_ts=second_per_grid_ts,
            attention_mask=r_mask,
        ),
        owner_with_rope_deltas=model.model,
        rope_deltas_override=rope_deltas_override,
    )

    has_img = pixel_values is not None and image_grid_thw is not None
    has_vid = pixel_values_videos is not None and video_grid_thw is not None
    visual = model.model.visual
    img_tok_id = int(model.config.image_token_id)
    vid_tok_id = int(model.config.video_token_id)
    img_rot_raw = visual.rot_pos_emb(image_grid_thw) if (has_img and image_grid_thw is not None) else None
    vid_rot_raw = visual.rot_pos_emb(video_grid_thw) if (has_vid and video_grid_thw is not None) else None

    streams: list[MediaStream] = []
    if has_img and image_grid_thw is not None and pixel_values is not None and img_rot_raw is not None:
        def _prep_img(sample_cnts: tuple[int, ...], m_off: int, _slots: torch.Tensor) -> StreamMeta:
            meta = prepare_vision_entry_meta(visual, image_grid_thw, dev, sample_media_tok_counts=sample_cnts, media_id_offset=m_off)
            return StreamMeta(
                merge_unit=meta.merge_unit, total_groups=meta.total_groups,
                media_group_counts=meta.media_group_counts, media_owner_samples=meta.media_owner_samples,
                grp_media_id_local=meta.grp_media_id_local, grp_local_offset=meta.grp_local_offset,
                group_media_id=meta.patch_media_id_raster[:: meta.merge_unit],
                group_chunk_id=meta.patch_chunk_id_raster[:: meta.merge_unit],
                raw_meta=meta,
            )

        def _enc_img(sm: StreamMeta, coords: torch.Tensor, g_prot: torch.Tensor | None, p_cnt: int, m_prot: tuple[int, ...] | None) -> tuple[torch.Tensor, ModalityMap]:
            return encode_qwen25_media_tower(
                visual=visual, pixel_values=pixel_values, rotary_pos_emb_raw=img_rot_raw, meta=sm.raw_meta,
                vis_mrope_groups=coords, req_state=req_state, runtime=runtime,
                touched_vis_layers=touched_vis_layers, has_projector_hooks=has_projector_hooks,
                vis_domain="vision_image", proj_domain="projector", mod_enum=Modality.VISION, batch_size=bsz,
                vis_grp_prot=g_prot, host_vis_prot_groups=p_cnt, media_prot_groups=m_prot,
            )

        streams.append(MediaStream("image", Modality.VISION, img_tok_id, "vision_image", "projector", _prep_img, _enc_img, tower="vision"))

    if has_vid and video_grid_thw is not None and pixel_values_videos is not None and vid_rot_raw is not None:
        def _prep_vid(sample_cnts: tuple[int, ...], m_off: int, _slots: torch.Tensor) -> StreamMeta:
            meta = prepare_vision_entry_meta(visual, video_grid_thw, dev, sample_media_tok_counts=sample_cnts, media_id_offset=m_off)
            max_ch = max((len(sub) for sub in meta.media_frame_group_counts), default=1)
            return StreamMeta(
                merge_unit=meta.merge_unit, total_groups=meta.total_groups,
                media_group_counts=meta.media_group_counts, media_owner_samples=meta.media_owner_samples,
                grp_media_id_local=meta.grp_media_id_local, grp_local_offset=meta.grp_local_offset,
                group_media_id=meta.patch_media_id_raster[:: meta.merge_unit],
                group_chunk_id=meta.patch_chunk_id_raster[:: meta.merge_unit],
                max_chunks_per_media=max_ch,
                raw_meta=meta,
            )

        def _enc_vid(sm: StreamMeta, coords: torch.Tensor, g_prot: torch.Tensor | None, p_cnt: int, m_prot: tuple[int, ...] | None) -> tuple[torch.Tensor, ModalityMap]:
            return encode_qwen25_media_tower(
                visual=visual, pixel_values=pixel_values_videos, rotary_pos_emb_raw=vid_rot_raw, meta=sm.raw_meta,
                vis_mrope_groups=coords, req_state=req_state, runtime=runtime,
                touched_vis_layers=touched_vis_layers, has_projector_hooks=has_projector_hooks,
                vis_domain="vision_video", proj_domain="projector_video", mod_enum=Modality.VIDEO, batch_size=bsz,
                vis_grp_prot=g_prot, host_vis_prot_groups=p_cnt, media_prot_groups=m_prot,
            )

        streams.append(MediaStream("video", Modality.VIDEO, vid_tok_id, "vision_video", "projector_video", _prep_vid, _enc_vid, tower="vision"))

    def _build_geom(meta_by_name: dict[str, StreamMeta], _offsets: dict[str, int]) -> MediaGeometry:
        i_thw = tuple((int(r[0]), int(r[1]), int(r[2])) for r in image_grid_thw.detach().cpu().tolist()) if (has_img and image_grid_thw is not None) else ()  # check_public: allow-cold-sync
        v_thw = tuple((int(r[0]), int(r[1]), int(r[2])) for r in video_grid_thw.detach().cpu().tolist()) if (has_vid and video_grid_thw is not None) else ()  # check_public: allow-cold-sync
        img_m = meta_by_name.get("image")
        vid_m = meta_by_name.get("video")
        frm_toks = tuple(x for sub in img_m.raw_meta.media_frame_group_counts for x in sub) if img_m is not None else ()
        vid_frm_toks = vid_m.raw_meta.media_frame_group_counts if vid_m is not None else ()
        if vid_m is not None:
            frm_toks = frm_toks + tuple(x for sub in vid_frm_toks for x in sub)
        return MediaGeometry(
            grid_thw=i_thw, video_grid_thw=v_thw, frame_token_counts=frm_toks,
            video_frame_token_counts=vid_frm_toks,
        )

    lm_embeds, lm_mrope, shrunk_cpos, _ = prepare_mm_lm_inputs(
        streams=streams,
        input_ids=input_ids,
        inputs_embeds=inputs_embeds,
        mrope_0=mrope_0,
        cache_position=cache_position,
        req_state=req_state,
        runtime=runtime,
        parsed_pad=eff_pad,
        supervised_pred_mask=supervised_pred_mask,
        build_geometry_fn=_build_geom,
    )
    return lm_embeds, lm_mrope, shrunk_cpos


__all__ = [
    "encode_qwen25_media_tower",
    "prepare_qwen25_lm_inputs",
    "prepare_vision_entry_meta",
    "sync_qwen25_vis_block",
    "sync_vis_layout",
]
