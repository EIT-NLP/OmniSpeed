# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Shared full-frame ViT execution & `DeepStack` `co_indexed_linear` export (`Qwen3.5` & `Qwen3-VL`).

Layer L2 (`omnispeed.backbones`): depends ONLY on `omnispeed.core`, `omnispeed.backbones.spec`,
`torch`, and stdlib.
Handles:
- Cold-entry `grid_thw` metadata (`merge_unit=4` block order), `fast_pos_embed_interpolate`, and `rot_pos_emb`
  BEFORE entering the zero-sync hot zone;
- Per-layer `Select / Merge / Restore` tracking (`cu_seqlens` + host `_omni_max_seqlen` + ViT signals);
- Optional `DeepStack` intermediate merger export (`deepstack_visual_indexes`) registered via
  `RequestState.register_coindexed` (`unit_ratio=merge_unit` inside ViT, `unit_ratio=1` at `projector`).

Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial
from typing import Any, Callable

import torch
from torch import nn
from torch.nn import functional as F

from omnispeed.core.layout import DeltaStatus, LayoutDelta, Modality, ModalityMap
from omnispeed.core.state import RequestState
from omnispeed.core.types import ConfigValidationError, PROJ_IN, PatchSpec


@dataclass(frozen=True, eq=False)
class Qwen3VisionEntryMeta:
    """Cold-entry host & device metadata for `Qwen3VLVisionModel` (`Qwen3.5` & `Qwen3-VL`)."""

    merge_unit: int
    total_patches: int
    total_groups: int
    media_group_counts: tuple[int, ...]
    media_owner_samples: tuple[int, ...]
    num_frames: int
    max_frame_seqlen: int
    frame_lengths: tuple[int, ...]
    media_frame_group_counts: tuple[tuple[int, ...], ...]
    cu_full_init: torch.Tensor
    patch_frm_id_init: torch.Tensor
    patch_sample_id_block: torch.Tensor
    patch_media_id_block: torch.Tensor
    patch_chunk_id_block: torch.Tensor
    grp_media_id_local: torch.Tensor
    grp_local_offset: torch.Tensor
    pos_embeds: torch.Tensor
    rotary_pos_emb_raw: torch.Tensor


@dataclass
class _Qwen3VisLoopState:
    domain: str
    num_frames: int
    pos_full: tuple[torch.Tensor, torch.Tensor]
    cur_ver: int = 0
    cur_cu: torch.Tensor = field(default=None)  # type: ignore[assignment]
    cur_pos: tuple[torch.Tensor, torch.Tensor] = field(default=None)  # type: ignore[assignment]
    cur_frm_id: torch.Tensor = field(default=None)  # type: ignore[assignment]
    cur_max_seqlen: int = 0
    cur_frame_lengths: tuple[int, ...] = ()
    layer_in_maps: dict[int, ModalityMap] = field(default_factory=dict)
    body_snapshots: dict[tuple[int, int], tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], torch.Tensor]] = field(
        default_factory=dict
    )


def prepare_qwen3_vision_meta(
    visual: nn.Module,
    grid_thw: torch.Tensor,
    dev: torch.device,
    *,
    sample_media_tok_counts: tuple[int, ...] | None = None,
    media_id_offset: int = 0,
) -> Qwen3VisionEntryMeta:
    """Compute host & device metadata + `pos_embeds / rot_pos_emb` at cold entry (outside zero-sync zone)."""
    merge_size = int(visual.spatial_merge_size)
    merge_unit = merge_size * merge_size
    thw_rows = grid_thw.detach().to("cpu").tolist()  # check_public: allow-cold-sync

    media_group_counts: list[int] = []
    media_frame_group_counts: list[tuple[int, ...]] = []
    frame_lens: list[int] = []
    p_media: list[int] = []
    p_chunk: list[int] = []
    p_frm: list[int] = []
    grp_media_local: list[int] = []
    grp_local_off: list[int] = []

    frm_cursor = 0
    for m_local, row in enumerate(thw_rows):
        t_i, h_i, w_i = int(row[0]), int(row[1]), int(row[2])
        m_global = media_id_offset + m_local
        f_patches = h_i * w_i
        m_patches = t_i * f_patches
        m_groups = m_patches // merge_unit
        media_group_counts.append(m_groups)
        media_frame_group_counts.append(tuple([f_patches // merge_unit] * t_i))
        grp_media_local.extend([m_local] * m_groups)
        grp_local_off.extend(range(m_groups))
        p_media.extend([m_global] * m_patches)
        for f_local in range(t_i):
            frame_lens.append(f_patches)
            p_chunk.extend([f_local] * f_patches)
            p_frm.extend([frm_cursor] * f_patches)
            frm_cursor += 1

    m_total = len(media_group_counts)
    owners: list[int] = []
    if sample_media_tok_counts is None or len(sample_media_tok_counts) <= 1:
        owners = [0] * m_total
    else:
        b_cur = 0
        rem = sample_media_tok_counts[0]
        for g_m in media_group_counts:
            while b_cur < len(sample_media_tok_counts) and rem == 0:
                b_cur += 1
                if b_cur < len(sample_media_tok_counts):
                    rem = sample_media_tok_counts[b_cur]
            if b_cur >= len(sample_media_tok_counts) or rem < g_m:
                raise ConfigValidationError(
                    f"Placeholder count mismatch across samples: media group {g_m} exceeds remaining sample budget {rem}."
                )
            owners.append(b_cur)
            rem -= g_m

    p_sample: list[int] = []
    for m_local, g_m in enumerate(media_group_counts):
        p_sample.extend([owners[m_local]] * (g_m * merge_unit))

    total_patches = len(p_media)
    total_groups = sum(media_group_counts)
    cu_list = [0]
    acc = 0
    for fl in frame_lens:
        acc += fl
        cu_list.append(acc)

    pos_embeds = visual.fast_pos_embed_interpolate(grid_thw)
    rot_raw = visual.rot_pos_emb(grid_thw)

    return Qwen3VisionEntryMeta(
        merge_unit=merge_unit,
        total_patches=total_patches,
        total_groups=total_groups,
        media_group_counts=tuple(media_group_counts),
        media_owner_samples=tuple(owners),
        num_frames=len(frame_lens),
        max_frame_seqlen=max(frame_lens, default=0),
        frame_lengths=tuple(frame_lens),
        media_frame_group_counts=tuple(media_frame_group_counts),
        cu_full_init=torch.tensor(cu_list, dtype=torch.int32, device=dev),  # check_public: allow-cold-sync
        patch_frm_id_init=torch.tensor(p_frm, dtype=torch.int64, device=dev),  # check_public: allow-cold-sync
        patch_sample_id_block=torch.tensor(p_sample, dtype=torch.int64, device=dev),  # check_public: allow-cold-sync
        patch_media_id_block=torch.tensor(p_media, dtype=torch.int64, device=dev),  # check_public: allow-cold-sync
        patch_chunk_id_block=torch.tensor(p_chunk, dtype=torch.int64, device=dev),  # check_public: allow-cold-sync
        grp_media_id_local=torch.tensor(grp_media_local, dtype=torch.int64, device=dev),  # check_public: allow-cold-sync
        grp_local_offset=torch.tensor(grp_local_off, dtype=torch.int64, device=dev),  # check_public: allow-cold-sync
        pos_embeds=pos_embeds,
        rotary_pos_emb_raw=rot_raw,
    )


def make_qwen3_vis_attn_patches(
    visual: nn.Module,
    *,
    runtime: Any,
    apply_vis_rope: Callable[..., tuple[torch.Tensor, torch.Tensor]],
    fa2_vis_fn: Callable[..., Any] | None,
    eager_vis_fn: Callable[..., Any],
) -> list[PatchSpec]:
    """Patch `Qwen3VLVisionAttention.forward` to eliminate `.max()` (FA2) and `.tolist()` (eager) D2H syncs."""
    patches: list[PatchSpec] = []
    for blk in visual.blocks:
        attn_mod = blk.attn

        def _make_patch(orig_fn: Callable[..., Any], a_mod: nn.Module = attn_mod) -> Callable[..., Any]:
            def _patched_vis_attn(
                hidden_states: torch.Tensor,
                cu_seqlens: torch.Tensor,
                rotary_pos_emb: torch.Tensor | None = None,
                position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
                _omni_max_seqlen: int | None = None,
                _omni_frame_lengths: tuple[int, ...] | None = None,
                _omni_frame_id: torch.Tensor | None = None,
                **kwargs: Any,
            ) -> torch.Tensor:
                kwargs.pop("_omni_req", None)
                kwargs.pop("_omni_vis_domain", None)
                if runtime.is_disabled or position_embeddings is None or (
                    _omni_max_seqlen is None and _omni_frame_lengths is None and _omni_frame_id is None
                ):
                    return orig_fn(
                        hidden_states, cu_seqlens=cu_seqlens, rotary_pos_emb=rotary_pos_emb,
                        position_embeddings=position_embeddings, **kwargs,
                    )
                seq_len = int(hidden_states.shape[0])
                if seq_len == 0:
                    return hidden_states.new_zeros((0, int(a_mod.proj.out_features)))
                q, k, v = a_mod.qkv(hidden_states).reshape(seq_len, 3, a_mod.num_heads, -1).permute(1, 0, 2, 3).unbind(0)
                q, k = apply_vis_rope(q, k, *position_embeddings)
                q_b = q.transpose(0, 1).unsqueeze(0)
                k_b = k.transpose(0, 1).unsqueeze(0)
                v_b = v.transpose(0, 1).unsqueeze(0)
                impl = getattr(a_mod.config, "_attn_implementation", "eager")
                if impl == "flash_attention_2" and fa2_vis_fn is not None and _omni_max_seqlen is not None:
                    attn_out, _ = fa2_vis_fn(
                        a_mod, q_b, k_b, v_b, attention_mask=None, scaling=a_mod.scaling,
                        dropout=0.0 if not a_mod.training else a_mod.attention_dropout,
                        cu_seq_lens_q=cu_seqlens, cu_seq_lens_k=cu_seqlens,
                        max_length_q=max(1, _omni_max_seqlen), max_length_k=max(1, _omni_max_seqlen), is_causal=False, **kwargs,
                    )
                elif int(cu_seqlens.shape[0]) <= 2:
                    attn_out, _ = eager_vis_fn(
                        a_mod, q_b, k_b, v_b, attention_mask=None, scaling=a_mod.scaling,
                        dropout=0.0 if not a_mod.training else a_mod.attention_dropout, is_causal=False, **kwargs,
                    )
                elif _omni_frame_id is not None and int(_omni_frame_id.shape[0]) == seq_len:
                    same_frm = _omni_frame_id[:, None] == _omni_frame_id[None, :]
                    min_v = torch.finfo(q_b.dtype).min
                    attn_m = torch.where(
                        same_frm,
                        q_b.new_zeros(1),
                        torch.full((1,), min_v, dtype=q_b.dtype, device=q_b.device),
                    )[None, None, :, :]
                    attn_out, _ = eager_vis_fn(
                        a_mod, q_b, k_b, v_b, attention_mask=attn_m, scaling=a_mod.scaling,
                        dropout=0.0 if not a_mod.training else a_mod.attention_dropout, is_causal=False, **kwargs,
                    )
                elif _omni_frame_lengths is not None and sum(_omni_frame_lengths) == seq_len:
                    non_empty = [ln for ln in _omni_frame_lengths if ln > 0]
                    splits = [torch.split(t, non_empty, dim=2) for t in (q_b, k_b, v_b)]
                    outs = [
                        eager_vis_fn(
                            a_mod, qs, ks, vs, attention_mask=None, scaling=a_mod.scaling,
                            dropout=0.0 if not a_mod.training else a_mod.attention_dropout, is_causal=False, **kwargs,
                        )[0]
                        for qs, ks, vs in zip(*splits)
                    ]
                    attn_out = torch.cat(outs, dim=1)
                else:
                    return orig_fn(
                        hidden_states, cu_seqlens=cu_seqlens, rotary_pos_emb=rotary_pos_emb,
                        position_embeddings=position_embeddings, **kwargs,
                    )
                return a_mod.proj(attn_out.reshape(seq_len, -1).contiguous())

            return _patched_vis_attn

        patches.append(PatchSpec(owner=attn_mod, attr="forward", make_fn=_make_patch))
    return patches


def _sync_qwen3_vis_state(
    vstate: _Qwen3VisLoopState,
    req_state: RequestState,
    expected_len: int,
    dev: torch.device,
) -> None:
    cur_map = req_state.current_map(vstate.domain)
    if cur_map.version == vstate.cur_ver and int(vstate.cur_pos[0].shape[0]) == expected_len:
        return
    delta0 = req_state.layout_graph.compose_path(vstate.domain, 0, vstate.domain, cur_map.version)
    n_k = delta0.num_out
    if n_k == 0:
        vstate.cur_cu = torch.zeros(1, dtype=torch.int32, device=dev)
        vstate.cur_pos = (vstate.pos_full[0][:0], vstate.pos_full[1][:0])
        vstate.cur_frm_id = torch.empty(0, dtype=torch.int64, device=dev)
        vstate.cur_frame_lengths = ()
        vstate.cur_max_seqlen = 0
        vstate.cur_ver = cur_map.version
        return
    assert delta0.rep_old is not None
    rep = delta0.rep_old.to(dev)
    frm0 = req_state.metadata[("_q3_vis_frm0", vstate.domain)]
    vstate.cur_pos = (vstate.pos_full[0].index_select(0, rep), vstate.pos_full[1].index_select(0, rep))
    vstate.cur_frm_id = frm0.index_select(0, rep)
    cnts = torch.zeros(vstate.num_frames, dtype=torch.int32, device=dev).scatter_add_(
        0, vstate.cur_frm_id, torch.ones(n_k, dtype=torch.int32, device=dev)
    )
    vstate.cur_cu = F.pad(cnts.cumsum(dim=0, dtype=torch.int32), (1, 0), value=0)
    # Derive host frame lengths if media/chunk counts exist; otherwise single-frame fallback when `num_frames == 1`:
    if vstate.num_frames == 1:
        vstate.cur_frame_lengths = (n_k,)
        vstate.cur_max_seqlen = n_k
    elif cur_map.host_media_counts is not None and len(cur_map.host_media_counts) == vstate.num_frames:
        mu = int(req_state.metadata.get(("_q3_vis_mu", vstate.domain), 1))
        # Note: inside ViT `cur_map` is at patch resolution (`sum == n_k`):
        if sum(cur_map.host_media_counts) == n_k:
            vstate.cur_frame_lengths = cur_map.host_media_counts
        else:
            vstate.cur_frame_lengths = tuple(c * mu for c in cur_map.host_media_counts)
        vstate.cur_max_seqlen = max(vstate.cur_frame_lengths, default=n_k)
    vstate.cur_ver = cur_map.version


def sync_qwen3_vis_block(
    req_state: RequestState,
    vis_domain: str,
    blk_idx: int,
    h_len: int,
    dev: torch.device,
    is_full_blk: bool,
) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor], torch.Tensor | None] | None:
    del is_full_blk
    vstate: _Qwen3VisLoopState | None = req_state.metadata.get(("_vis_state", vis_domain))
    if vstate is None:
        return None
    cur_map = req_state.current_map(vstate.domain)
    if cur_map.num_tokens != h_len and (blk_idx, h_len) in vstate.body_snapshots:
        return vstate.body_snapshots[(blk_idx, h_len)]
    _sync_qwen3_vis_state(vstate, req_state, h_len, dev)
    snap = (vstate.cur_cu, vstate.cur_pos, vstate.cur_frm_id)
    vstate.body_snapshots[(blk_idx, h_len)] = snap
    return snap


def encode_qwen3_vision_tower(
    *,
    visual: nn.Module,
    pixel_values: torch.Tensor,
    meta: Qwen3VisionEntryMeta,
    vis_mrope_groups: torch.Tensor,
    req_state: RequestState,
    runtime: Any,
    touched_vis_layers: set[int],
    has_projector_hooks: bool,
    vis_domain: str,
    proj_domain: str,
    mod_enum: Modality,
    batch_size: int,
    vis_grp_prot: torch.Tensor | None = None,
    host_vis_prot_groups: int = 0,
    media_prot_groups: tuple[int, ...] | None = None,
    register_deepstack: bool = False,
    deepstack_prefix: str = "deepstack",
) -> tuple[torch.Tensor, ModalityMap]:
    """Run `Qwen3VLVisionModel` (`patch_embed -> blocks -> optional DeepStack -> merger -> projector`) with 0 syncs."""
    hidden_states = visual.patch_embed(pixel_values)
    dev = hidden_states.device
    p0 = meta.total_patches
    g0 = meta.total_groups
    mu = meta.merge_unit

    hidden_states = (hidden_states + meta.pos_embeds.to(device=dev, dtype=hidden_states.dtype)).reshape(p0, -1)
    rot = meta.rotary_pos_emb_raw.to(device=dev).reshape(p0, -1)
    emb = torch.cat((rot, rot), dim=-1)
    pos_full = (emb.cos(), emb.sin())

    patch_coords = vis_mrope_groups.repeat_interleave(mu, dim=1)
    patch_prot = vis_grp_prot.repeat_interleave(mu) if vis_grp_prot is not None else torch.zeros(p0, dtype=torch.bool, device=dev)
    host_patch_prot = host_vis_prot_groups * mu
    p_media_cnts = tuple(c * mu for c in meta.media_group_counts)
    p_media_prot = tuple(c * mu for c in media_prot_groups) if media_prot_groups is not None else None
    grp_ids_init = torch.arange(g0, dtype=torch.int64, device=dev).repeat_interleave(mu)

    req_state.register_domain(
        ModalityMap(
            domain=vis_domain, version=0, layout="packed_1d", batch_size=batch_size, seq_len=None,
            sample_id=meta.patch_sample_id_block, media_id=meta.patch_media_id_block,
            chunk_id=meta.patch_chunk_id_block,
            modality=torch.full((p0,), int(mod_enum), dtype=torch.int8, device=dev),
            valid_mask=torch.ones(p0, dtype=torch.bool, device=dev), protected=patch_prot,
            native_coords=patch_coords, mass=torch.ones(p0, dtype=torch.float32, device=dev),
            merge_unit=mu,
            merge_group_id=grp_ids_init,
            host_valid_count=p0, host_protected_count=host_patch_prot,
            host_modality_counts={mod_enum: p0},
            host_unprotected_modality_counts={mod_enum: max(0, p0 - host_patch_prot)},
            host_media_counts=p_media_cnts, host_media_protected_counts=p_media_prot,
        )
    )
    prev_active_vis = req_state.metadata.get("_active_vis_domain")
    req_state.metadata["_active_vis_domain"] = vis_domain
    req_state.metadata[("_q3_vis_frm0", vis_domain)] = meta.patch_frm_id_init
    req_state.metadata[("_q3_vis_mu", vis_domain)] = mu

    ds_indexes: list[int] = [int(x) for x in getattr(visual, "deepstack_visual_indexes", ())]
    ds_mergers = getattr(visual, "deepstack_merger_list", None) or getattr(visual, "merger_list", ())
    exported_ds_names: list[str] = []

    try:
        if not touched_vis_layers:
            for idx, blk in enumerate(visual.blocks):
                if getattr(visual, "gradient_checkpointing", False) and visual.training:
                    hidden_states = visual._gradient_checkpointing_func(
                        partial(
                            blk.__call__,
                            _omni_max_seqlen=meta.max_frame_seqlen,
                            _omni_frame_lengths=meta.frame_lengths,
                            _omni_frame_id=meta.patch_frm_id_init,
                        ),
                        hidden_states,
                        meta.cu_full_init,
                        None,
                        pos_full,
                    )
                else:
                    hidden_states = blk(
                        hidden_states,
                        cu_seqlens=meta.cu_full_init,
                        position_embeddings=pos_full,
                        _omni_max_seqlen=meta.max_frame_seqlen,
                        _omni_frame_lengths=meta.frame_lengths,
                        _omni_frame_id=meta.patch_frm_id_init,
                    )
                if register_deepstack and idx in ds_indexes:
                    ds_k = ds_indexes.index(idx)
                    ds_feat = ds_mergers[ds_k](hidden_states)
                    ds_name = f"{deepstack_prefix}_{ds_k}"
                    req_state.register_coindexed(vis_domain, ds_name, ds_feat, seq_dim=0, unit_ratio=mu)
                    exported_ds_names.append(ds_name)
        else:
            vstate = _Qwen3VisLoopState(
                domain=vis_domain, num_frames=meta.num_frames, pos_full=pos_full,
                cur_ver=0, cur_cu=meta.cu_full_init, cur_pos=pos_full,
                cur_frm_id=meta.patch_frm_id_init, cur_max_seqlen=meta.max_frame_seqlen,
                cur_frame_lengths=meta.frame_lengths,
            )
            req_state.metadata[("_vis_state", vis_domain)] = vstate
            for idx, blk in enumerate(visual.blocks):
                _sync_qwen3_vis_state(vstate, req_state, int(hidden_states.shape[0]), dev)
                vstate.layer_in_maps[idx] = req_state.current_map(vis_domain)
                if getattr(visual, "gradient_checkpointing", False) and visual.training:
                    hidden_states = visual._gradient_checkpointing_func(
                        partial(
                            blk.__call__,
                            _omni_req=req_state,
                            _omni_vis_domain=vis_domain,
                            _omni_max_seqlen=vstate.cur_max_seqlen,
                            _omni_frame_lengths=vstate.cur_frame_lengths,
                            _omni_frame_id=vstate.cur_frm_id,
                        ),
                        hidden_states,
                        vstate.cur_cu,
                        None,
                        vstate.cur_pos,
                    )
                else:
                    hidden_states = blk(
                        hidden_states,
                        cu_seqlens=vstate.cur_cu,
                        position_embeddings=vstate.cur_pos,
                        _omni_req=req_state,
                        _omni_vis_domain=vis_domain,
                        _omni_max_seqlen=vstate.cur_max_seqlen,
                        _omni_frame_lengths=vstate.cur_frame_lengths,
                        _omni_frame_id=vstate.cur_frm_id,
                    )
                _sync_qwen3_vis_state(vstate, req_state, int(hidden_states.shape[0]), dev)
                if register_deepstack and idx in ds_indexes:
                    ds_k = ds_indexes.index(idx)
                    ds_feat = ds_mergers[ds_k](hidden_states)
                    ds_name = f"{deepstack_prefix}_{ds_k}"
                    req_state.register_coindexed(vis_domain, ds_name, ds_feat, seq_dim=0, unit_ratio=mu)
                    exported_ds_names.append(ds_name)

        proj_ckey = ("projector", 0) if proj_domain == "projector" else (proj_domain, 0)
        proj_sigs = runtime.plan.signals_for_site("projector", req_state.phase) if "projector" in runtime.plan.spec.sites else ()
        need_g = (
            PROJ_IN in proj_sigs
            and hasattr(runtime.plan, "site_needs_autograd")
            and runtime.plan.site_needs_autograd("projector", req_state.phase)
        )
        if PROJ_IN in proj_sigs and has_projector_hooks:
            req_state.signals[(proj_ckey, "projector", PROJ_IN)] = hidden_states if need_g else hidden_states.detach()
        if has_projector_hooks:
            hidden_states = runtime.execute_stream_site(
                req_state=req_state, site="projector", timing="pre", call_key=proj_ckey,
                hidden=hidden_states, domain=vis_domain, seq_dim=0,
            )

        vis_end = req_state.current_map(vis_domain)
        p1 = int(hidden_states.shape[0])
        if p1 % mu != 0:
            raise ConfigValidationError(f"Post-ViT patch count {p1} on {vis_domain!r} is not divisible by merge_unit={mu}.")
        if vis_end.host_media_counts is not None and any(c % mu != 0 for c in vis_end.host_media_counts):
            raise ConfigValidationError(
                f"Post-ViT per-media patch counts {vis_end.host_media_counts} on {vis_domain!r} are not divisible by merge_unit={mu}."
            )
        k1 = p1 // mu
        if mu > 1 and k1 > 0 and vis_end.merge_group_id is not None and vis_end.version > 0:
            mg = vis_end.merge_group_id.view(k1, mu)
            grp_ok = (mg == mg[:, :1]).all()
            err_msg = f"Post-ViT / projector:pre tokens on {vis_domain!r} broke intact merge_unit={mu} group boundaries before visual.merger."
            if torch.compiler.is_compiling():
                torch._assert_async(grp_ok)
            elif grp_ok.is_cuda:
                req_state.metadata.setdefault("_pending_cuda_checks", []).append((grp_ok, err_msg))
            elif not bool(grp_ok):  # check_public: allow-cold-sync
                raise ConfigValidationError(err_msg)

        vis_p_prot = vis_end.host_protected_count or 0
        proj_prot_0 = vis_p_prot // mu
        proj_m_cnts = tuple(c // mu for c in vis_end.host_media_counts) if vis_end.host_media_counts is not None else None
        proj_m_prot = tuple(c // mu for c in vis_end.host_media_protected_counts) if vis_end.host_media_protected_counts is not None else None
        proj_frm_bkts = meta.media_frame_group_counts if (k1 == g0 and proj_prot_0 == 0) else None
        proj_flat_bkts = tuple(x for sub in proj_frm_bkts for x in sub) if proj_frm_bkts is not None else None

        req_state.register_domain(
            ModalityMap(
                domain=proj_domain, version=0, layout="packed_1d", batch_size=batch_size, seq_len=None,
                sample_id=vis_end.sample_id[::mu], media_id=vis_end.media_id[::mu], chunk_id=vis_end.chunk_id[::mu],
                modality=vis_end.modality[::mu], valid_mask=vis_end.valid_mask[::mu],
                protected=vis_end.protected.view(k1, mu).any(dim=1) if k1 > 0 else vis_end.protected[:0],
                native_coords=vis_end.native_coords[:, ::mu],
                mass=vis_end.mass.view(k1, mu).sum(dim=1) if k1 > 0 else vis_end.mass[:0],
                host_valid_count=k1, host_protected_count=proj_prot_0,
                host_modality_counts={mod_enum: k1},
                host_unprotected_modality_counts={mod_enum: max(0, k1 - proj_prot_0)},
                host_media_counts=proj_m_cnts, host_media_protected_counts=proj_m_prot,
                host_bucket_counts=proj_flat_bkts, host_sample_bucket_counts=proj_frm_bkts,
            )
        )
        req_state.layout_graph.add_edge(
            LayoutDelta.from_old_to_new(
                src_domain=vis_domain, src_version=vis_end.version, dst_domain=proj_domain, dst_version=0,
                num_in=p1, num_out=k1,
                old_to_new=torch.arange(k1, dtype=torch.int64, device=dev).repeat_interleave(mu),
                forced_status=torch.full((p1,), int(DeltaStatus.MERGED), dtype=torch.int8, device=dev),
                rep_old=torch.arange(0, p1, mu, dtype=torch.int64, device=dev),
            )
        )

        # Promote exported `DeepStack` streams from `vis_domain` (`unit_ratio=mu`) to `proj_domain` (`unit_ratio=1`):
        for ds_name in exported_ds_names:
            req_state.transfer_coindexed(vis_domain, ds_name, proj_domain, dst_name=ds_name, unit_ratio=1)

        if PROJ_IN in proj_sigs:
            pre_v = hidden_states.view(k1, mu * int(visual.config.hidden_size))
            req_state.signals[(proj_ckey, "projector", PROJ_IN)] = pre_v if need_g else pre_v.detach()
        proj_h = visual.merger(hidden_states)
        if has_projector_hooks:
            proj_h = runtime.execute_stream_site(
                req_state=req_state, site="projector", timing="post", call_key=proj_ckey,
                hidden=proj_h, domain=proj_domain, seq_dim=0,
            )
        return proj_h, req_state.current_map(proj_domain)
    finally:
        if prev_active_vis is None:
            req_state.metadata.pop("_active_vis_domain", None)
        else:
            req_state.metadata["_active_vis_domain"] = prev_active_vis
        if not torch.is_grad_enabled():
            req_state.metadata.pop(("_vis_state", vis_domain), None)


__all__ = [
    "Qwen3VisionEntryMeta",
    "encode_qwen3_vision_tower",
    "make_qwen3_vis_attn_patches",
    "prepare_qwen3_vision_meta",
    "sync_qwen3_vis_block",
]
