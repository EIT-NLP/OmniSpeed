# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""`Qwen3-Omni-MoE` 3xCNN `AudioEncoder` (`merge_unit=1`) and `DeepStack` 3-modality assembly helpers.

Layer L2 (`omnispeed.backbones`): internal companion to `omnispeed.backbones.qwen3_omni_moe`.
Reuses `_omni_audio` (`_OmniAudioLoopState`, `_sync_audio_loop_state`, `_build_audio_eager_mask`),
`_qwen_vision` (`Qwen3` full-frame ViT + `DeepStack`), and `_qwen_mm_common` (`assemble_qwen_multimodal_llm_v0`).

Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from functools import partial
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

from omnispeed.backbones._mm_streams import MediaStream, StreamMeta, prepare_mm_lm_inputs
from omnispeed.backbones._omni_audio import (
    _OmniAudioLoopState,
    _build_audio_eager_mask,
    _sync_audio_loop_state,
    build_interleaved_video_spans,
    compute_span_chunk_counts,
    compute_span_chunk_media_ids,
    extract_host_audio_feature_lengths,
)
from omnispeed.backbones._qwen_mm_common import (
    resolve_qwen_3d_mrope,
)
from omnispeed.backbones._qwen_vision import encode_qwen3_vision_tower, prepare_qwen3_vision_meta
from omnispeed.core._alignment import MediaGeometry
from omnispeed.core.layout import DeltaStatus, LayoutDelta, Modality, ModalityMap
from omnispeed.core.state import RequestState
from omnispeed.core.types import ConfigValidationError, PROJ_IN


def _qwen3_cnn_out_len(mel_len: int) -> int:
    leave = mel_len % 100
    feat = (leave - 1) // 2 + 1
    return ((feat - 1) // 2 + 1 - 1) // 2 + 1 + (mel_len // 100) * 13


@dataclass(frozen=True, eq=False)
class Qwen3OmniAudioMeta:
    """Host-derived zero-sync metadata for `Qwen3OmniMoeAudioEncoder` (`merge_unit=1`)."""

    feat_lens_host: tuple[int, ...]
    audio_cnn_counts: tuple[int, ...]
    audio_owner_samples: tuple[int, ...]
    total_frames: int
    chunk_mel_slices: tuple[tuple[int, int, int], ...]
    max_chunk_mel: int
    max_chunk_cnn: int
    unpad_cnn_idx: torch.Tensor
    num_attn_windows: int
    max_attn_win_seqlen: int
    cu_win_init: torch.Tensor
    frame_win_id_init: torch.Tensor
    frame_audio_id_local: torch.Tensor
    frame_sample_id: torch.Tensor
    frame_media_id: torch.Tensor
    frame_chunk_id: torch.Tensor
    grp_local_offset: torch.Tensor
    max_chunks_per_media: int = 0
    grp_span_id: torch.Tensor | None = None
    grp_span_offset: torch.Tensor | None = None
    audio_chunk_counts: tuple[int, ...] = ()
    audio_chunk_media_ids: tuple[int, ...] = ()


def prepare_qwen3_omni_audio_meta(
    audio_tower: nn.Module,
    feat_lens_host: tuple[int, ...],
    dev: torch.device,
    *,
    sample_aud_tok_counts: tuple[int, ...] | None = None,
    media_id_offset: int = 0,
    tokens_per_chunk: int = 50,
) -> Qwen3OmniAudioMeta:
    """Build cold-entry `Qwen3OmniAudioMeta` matching `Qwen3OmniMoeAudioEncoder.forward`."""
    n_window = int(getattr(audio_tower, "n_window", 50))
    n_window_infer = int(getattr(audio_tower, "n_window_infer", 800))
    chunk_mel = n_window * 2
    cnn_counts = tuple(_qwen3_cnn_out_len(fl) for fl in feat_lens_host)
    total_frames = sum(cnn_counts)

    owners: list[int] = []
    if sample_aud_tok_counts is None:
        owners = [0] * len(cnn_counts)
    else:
        cur_b, acc = 0, 0
        for g_cnt in cnn_counts:
            while cur_b < len(sample_aud_tok_counts) and acc >= sample_aud_tok_counts[cur_b]:
                acc = 0
                cur_b += 1
            if cur_b >= len(sample_aud_tok_counts):
                raise ConfigValidationError("Audio placeholder counts do not match `audio_feature_lengths`.")
            owners.append(cur_b)
            acc += g_cnt

    chunk_slices: list[tuple[int, int, int]] = []
    chunk_cnn_lens: list[int] = []
    for a_idx, fl in enumerate(feat_lens_host):
        for st in range(0, fl, chunk_mel):
            ed = min(fl, st + chunk_mel)
            chunk_slices.append((a_idx, st, ed))
            chunk_cnn_lens.append(_qwen3_cnn_out_len(ed - st))

    max_c_mel = max((ed - st for _, st, ed in chunk_slices), default=1)
    max_c_cnn = max(chunk_cnn_lens, default=1)
    unpad_list = [c_i * max_c_cnn + j for c_i, c_len in enumerate(chunk_cnn_lens) for j in range(c_len)]

    win_aftercnn = max(1, max_c_cnn * max(1, n_window_infer // max(1, chunk_mel)))
    attn_win_lens: list[int] = []
    frame_win_ids: list[int] = []
    w_cur = 0
    for cnn_len in cnn_counts:
        for st in range(0, cnn_len, win_aftercnn):
            wl = min(win_aftercnn, cnn_len - st)
            attn_win_lens.append(wl)
            frame_win_ids.extend([w_cur] * wl)
            w_cur += 1

    cu_list = [0]
    for wl in attn_win_lens:
        cu_list.append(cu_list[-1] + wl)

    if total_frames > 0:
        cnt_t = torch.tensor(list(cnn_counts), dtype=torch.int64, device=dev)  # check_public: allow-cold-sync
        own_t = torch.tensor(owners, dtype=torch.int64, device=dev)  # check_public: allow-cold-sync
        aud_local = torch.arange(len(cnn_counts), dtype=torch.int64, device=dev).repeat_interleave(cnt_t)
        f_sid = own_t.repeat_interleave(cnt_t)
        f_mid = (torch.arange(len(cnn_counts), dtype=torch.int64, device=dev) + media_id_offset).repeat_interleave(cnt_t)
        starts = F.pad(cnt_t.cumsum(dim=0), (1, 0), value=0)[:-1].repeat_interleave(cnt_t)
        grp_off = torch.arange(total_frames, dtype=torch.int64, device=dev) - starts
        f_cid = grp_off // max(1, tokens_per_chunk)
    else:
        aud_local = f_sid = f_mid = f_cid = grp_off = torch.empty(0, dtype=torch.int64, device=dev)

    tpc = max(1, tokens_per_chunk)
    aud_chunk_cnts: list[int] = []
    aud_chunk_mids: list[int] = []
    max_chunks_a = 1
    for a_idx, c_a in enumerate(cnn_counts):
        n_c = 0
        for st_c in range(0, c_a, tpc):
            aud_chunk_cnts.append(min(tpc, c_a - st_c))
            aud_chunk_mids.append(a_idx)
            n_c += 1
        max_chunks_a = max(max_chunks_a, max(1, n_c))

    return Qwen3OmniAudioMeta(
        feat_lens_host=feat_lens_host,
        audio_cnn_counts=cnn_counts,
        audio_owner_samples=tuple(owners),
        total_frames=total_frames,
        chunk_mel_slices=tuple(chunk_slices),
        max_chunk_mel=max_c_mel,
        max_chunk_cnn=max_c_cnn,
        unpad_cnn_idx=torch.tensor(unpad_list, dtype=torch.int64, device=dev),  # check_public: allow-cold-sync
        num_attn_windows=len(attn_win_lens),
        max_attn_win_seqlen=max(attn_win_lens, default=0),
        cu_win_init=torch.tensor(cu_list, dtype=torch.int32, device=dev),  # check_public: allow-cold-sync
        frame_win_id_init=torch.tensor(frame_win_ids, dtype=torch.int64, device=dev),  # check_public: allow-cold-sync
        frame_audio_id_local=aud_local,
        frame_sample_id=f_sid,
        frame_media_id=f_mid,
        frame_chunk_id=f_cid,
        grp_local_offset=grp_off,
        max_chunks_per_media=max_chunks_a,
        audio_chunk_counts=tuple(aud_chunk_cnts),
        audio_chunk_media_ids=tuple(aud_chunk_mids),
    )


def encode_qwen3_omni_audio_tower(
    *,
    audio_tower: nn.Module,
    input_features: torch.Tensor,
    meta: Qwen3OmniAudioMeta,
    aud_mrope_groups: torch.Tensor,
    req_state: RequestState,
    runtime: Any,
    touched_audio_layers: set[int],
    has_audio_token_prune: bool,
    has_projector_audio_hooks: bool,
    batch_size: int = 1,
    aud_grp_prot: torch.Tensor | None = None,
    host_aud_prot_groups: int = 0,
    media_prot_groups: tuple[int, ...] | None = None,
) -> tuple[torch.Tensor, ModalityMap]:
    """Run zero-sync `Qwen3OmniMoeAudioEncoder` (`conv2d1..3 -> conv_out -> 32 layers -> ln_post -> proj1 -> act -> proj2`)."""
    dev = input_features.device
    t_dtype = audio_tower.conv2d1.weight.dtype
    out_dim = int(audio_tower.proj2.out_features)
    p0 = meta.total_frames

    if p0 == 0 or not meta.chunk_mel_slices:
        empty_h = torch.empty((0, out_dim), dtype=t_dtype, device=dev)
        empty_m = ModalityMap(
            domain="projector_audio", version=0, layout="packed_1d", batch_size=batch_size, seq_len=None,
            sample_id=meta.frame_sample_id, media_id=meta.frame_media_id, chunk_id=meta.frame_chunk_id,
            modality=torch.empty(0, dtype=torch.int8, device=dev), valid_mask=torch.empty(0, dtype=torch.bool, device=dev),
            protected=torch.empty(0, dtype=torch.bool, device=dev),
            native_coords=torch.empty((3, 0), dtype=aud_mrope_groups.dtype, device=dev),
            mass=torch.empty(0, dtype=torch.float32, device=dev), host_valid_count=0, host_protected_count=0,
            host_modality_counts={Modality.AUDIO: 0}, host_unprotected_modality_counts={Modality.AUDIO: 0},
            host_media_counts=meta.audio_cnn_counts,
        )
        req_state.register_domain(empty_m)
        return empty_h, empty_m

    if input_features.ndim == 3:
        mel_per_aud = [input_features[a, :, :ln] for a, ln in enumerate(meta.feat_lens_host)]
        mel_bins = int(input_features.shape[1])
    else:
        mel_per_aud = list(input_features.split(list(meta.feat_lens_host), dim=-1))
        mel_bins = int(input_features.shape[0])

    num_chunks = len(meta.chunk_mel_slices)
    padded_feat = torch.zeros((num_chunks, 1, mel_bins, meta.max_chunk_mel), dtype=t_dtype, device=dev)
    for c_i, (a_idx, st, ed) in enumerate(meta.chunk_mel_slices):
        padded_feat[c_i, 0, :, : (ed - st)] = mel_per_aud[a_idx][:, st:ed].to(device=dev, dtype=t_dtype)

    conv_cs = max(1, int(getattr(audio_tower, "conv_chunksize", 500)))
    c_outs = []
    for sub in padded_feat.split(conv_cs, dim=0):
        x_c = F.gelu(audio_tower.conv2d1(sub))
        x_c = F.gelu(audio_tower.conv2d2(x_c))
        x_c = F.gelu(audio_tower.conv2d3(x_c))
        c_outs.append(x_c)
    c_cat = torch.cat(c_outs, dim=0)
    b_c, ch_c, f_c, t_c = c_cat.size()
    padded_embed = audio_tower.conv_out(c_cat.permute(0, 3, 1, 2).contiguous().view(b_c, t_c, ch_c * f_c))
    pos_slice = audio_tower.positional_embedding.positional_embedding[: int(padded_embed.shape[1]), :].unsqueeze(0)
    padded_embed = padded_embed + pos_slice.to(device=dev, dtype=padded_embed.dtype)
    hidden_states = padded_embed.reshape(-1, int(padded_embed.shape[-1])).index_select(0, meta.unpad_cnn_idx)

    f_prot = aud_grp_prot if aud_grp_prot is not None else torch.zeros(p0, dtype=torch.bool, device=dev)
    req_state.register_domain(
        ModalityMap(
            domain="audio", version=0, layout="packed_1d", batch_size=batch_size, seq_len=None,
            sample_id=meta.frame_sample_id, media_id=meta.frame_media_id, chunk_id=meta.frame_chunk_id,
            modality=torch.full((p0,), int(Modality.AUDIO), dtype=torch.int8, device=dev),
            valid_mask=torch.ones(p0, dtype=torch.bool, device=dev), protected=f_prot,
            native_coords=aud_mrope_groups, mass=torch.ones(p0, dtype=torch.float32, device=dev),
            merge_unit=1, host_valid_count=p0, host_protected_count=host_aud_prot_groups,
            host_modality_counts={Modality.AUDIO: p0},
            host_unprotected_modality_counts={Modality.AUDIO: max(0, p0 - host_aud_prot_groups)},
            host_media_counts=meta.audio_cnn_counts, host_media_protected_counts=media_prot_groups,
            host_chunk_counts=meta.audio_chunk_counts if sum(meta.audio_chunk_counts) == p0 else None,
            host_chunk_media_ids=(
                meta.audio_chunk_media_ids
                if (sum(meta.audio_chunk_counts) == p0 and len(meta.audio_chunk_media_ids) == len(meta.audio_chunk_counts))
                else None
            ),
        )
    )

    is_fa2 = getattr(audio_tower.config, "_attn_implementation", "eager") == "flash_attention_2"
    init_mask = None if is_fa2 else _build_audio_eager_mask(meta.frame_win_id_init, hidden_states.dtype, dev)
    req_state.metadata["_omni_aud_win0"] = meta.frame_win_id_init

    if not touched_audio_layers:
        for layer in audio_tower.layers:
            if getattr(audio_tower, "gradient_checkpointing", False) and audio_tower.training:
                hidden_states = audio_tower._gradient_checkpointing_func(
                    partial(layer.__call__, _omni_max_seqlen=meta.max_attn_win_seqlen),
                    hidden_states, meta.cu_win_init, init_mask,
                )[0]
            else:
                hidden_states = layer(
                    hidden_states, cu_seqlens=meta.cu_win_init, attention_mask=init_mask,
                    _omni_max_seqlen=meta.max_attn_win_seqlen,
                )[0]
    else:
        astate: _OmniAudioLoopState | None = None
        if has_audio_token_prune:
            astate = _OmniAudioLoopState(
                num_windows=meta.num_attn_windows, num_audios=len(meta.audio_cnn_counts),
                init_max_seqlen=meta.max_attn_win_seqlen, cur_ver=0, cur_cu=meta.cu_win_init,
                cur_win_id=meta.frame_win_id_init, cur_aud_id=meta.frame_audio_id_local,
                cur_max_seqlen=meta.max_attn_win_seqlen, cur_audio_cnn_counts=meta.audio_cnn_counts,
            )
            req_state.metadata["_omni_aud_state"] = astate
            req_state.metadata["_omni_aud_id0"] = meta.frame_audio_id_local
        try:
            for l_i, layer in enumerate(audio_tower.layers):
                if astate is not None:
                    _sync_audio_loop_state(astate, req_state, dev)
                    astate.layer_in_maps[l_i] = req_state.current_map("audio")
                    cu_now, ms_now = astate.cur_cu, astate.cur_max_seqlen
                    m_now = None if is_fa2 else _build_audio_eager_mask(astate.cur_win_id, hidden_states.dtype, dev)
                else:
                    cu_now, ms_now, m_now = meta.cu_win_init, meta.max_attn_win_seqlen, init_mask
                extra = {"_omni_req": req_state, "_omni_max_seqlen": ms_now} if l_i in touched_audio_layers else {"_omni_max_seqlen": ms_now}
                if getattr(audio_tower, "gradient_checkpointing", False) and audio_tower.training:
                    hidden_states = audio_tower._gradient_checkpointing_func(
                        partial(layer.__call__, **extra), hidden_states, cu_now, m_now
                    )[0]
                else:
                    hidden_states = layer(hidden_states, cu_seqlens=cu_now, attention_mask=m_now, **extra)[0]
            if astate is not None:
                _sync_audio_loop_state(astate, req_state, dev)
        finally:
            if not torch.is_grad_enabled():
                req_state.metadata.pop("_omni_aud_state", None)

    aud_end = req_state.current_map("audio")
    k1 = int(aud_end.num_tokens)
    normed = audio_tower.ln_post(hidden_states)
    req_state.register_domain(
        ModalityMap(
            domain="projector_audio", version=0, layout="packed_1d", batch_size=batch_size, seq_len=None,
            sample_id=aud_end.sample_id, media_id=aud_end.media_id, chunk_id=aud_end.chunk_id,
            modality=aud_end.modality, valid_mask=aud_end.valid_mask, protected=aud_end.protected,
            native_coords=aud_end.native_coords, mass=aud_end.mass,
            host_valid_count=k1, host_protected_count=aud_end.host_protected_count,
            host_modality_counts={Modality.AUDIO: k1},
            host_unprotected_modality_counts=aud_end.host_unprotected_modality_counts,
            host_media_counts=aud_end.host_media_counts, host_media_protected_counts=aud_end.host_media_protected_counts,
        )
    )
    req_state.layout_graph.add_edge(
        LayoutDelta.from_old_to_new(
            src_domain="audio", src_version=aud_end.version, dst_domain="projector_audio", dst_version=0,
            num_in=k1, num_out=k1, old_to_new=torch.arange(k1, dtype=torch.int64, device=dev),
            forced_status=torch.full((k1,), int(DeltaStatus.INTACT), dtype=torch.int8, device=dev),
            rep_old=torch.arange(k1, dtype=torch.int64, device=dev),
        )
    )

    proj_aud_sigs = runtime.plan.signals_for_site("projector_audio", req_state.phase) if "projector_audio" in runtime.plan.spec.sites else ()
    if PROJ_IN in proj_aud_sigs:
        need_g = hasattr(runtime.plan, "site_needs_autograd") and runtime.plan.site_needs_autograd("projector_audio", req_state.phase)
        req_state.signals[(("projector_audio", 0), "projector_audio", PROJ_IN)] = normed if need_g else normed.detach()
    if has_projector_audio_hooks:
        normed = runtime.execute_stream_site(
            req_state=req_state, site="projector_audio", timing="pre", call_key=("projector_audio", 0),
            hidden=normed, domain="projector_audio", seq_dim=0,
        )
        proj_h = audio_tower.proj2(audio_tower.act(audio_tower.proj1(normed)))
        proj_h = runtime.execute_stream_site(
            req_state=req_state, site="projector_audio", timing="post", call_key=("projector_audio", 0),
            hidden=proj_h, domain="projector_audio", seq_dim=0,
        )
    else:
        proj_h = audio_tower.proj2(audio_tower.act(audio_tower.proj1(normed)))
    return proj_h, req_state.current_map("projector_audio")


def prepare_qwen3_omni_lm_inputs(
    *,
    thinker: nn.Module,
    input_ids: torch.Tensor,
    inputs_embeds: torch.Tensor,
    position_ids: torch.Tensor | None,
    cache_position: torch.Tensor,
    pixel_values: torch.Tensor | None,
    image_grid_thw: torch.Tensor | None,
    pixel_values_videos: torch.Tensor | None,
    video_grid_thw: torch.Tensor | None,
    input_features: torch.Tensor | None,
    feature_attention_mask: torch.Tensor | None,
    audio_feature_lengths: torch.Tensor | None,
    use_audio_in_video: bool,
    video_second_per_grid: torch.Tensor | None,
    req_state: RequestState,
    runtime: Any,
    touched_vis_layers: set[int],
    touched_aud_layers: set[int],
    has_aud_token_prune: bool,
    has_projector_hooks: bool,
    has_projector_aud_hooks: bool,
    supervised_pred_mask: torch.Tensor | None,
    parsed_pad: tuple[torch.Tensor | None, str, tuple[int, ...], bool],
    rope_deltas_override: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Single-pass pre-encoder 3D `TMRoPE` + N-stream `Qwen3Vision (DeepStack)` + `Qwen3Audio (merge_unit=1)` assembly."""
    bsz, l0 = input_ids.shape
    dev = input_ids.device
    q_valid_2d = parsed_pad[0]

    has_img = pixel_values is not None and image_grid_thw is not None
    has_vid = pixel_values_videos is not None and video_grid_thw is not None
    has_aud = input_features is not None and (feature_attention_mask is not None or audio_feature_lengths is not None)
    feat_lens_host = extract_host_audio_feature_lengths(feature_attention_mask, audio_feature_lengths) if has_aud else ()
    aud_seqlens_dev = torch.tensor(list(feat_lens_host), dtype=torch.int64, device=dev) if has_aud else None  # check_public: allow-cold-sync

    def _compute_tmrope(r_mask: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        eff_m = r_mask if r_mask is not None else torch.ones((bsz, l0), dtype=torch.int64, device=dev)
        pos_3d, raw_d = thinker.get_rope_index(
            input_ids, image_grid_thw=image_grid_thw, video_grid_thw=video_grid_thw, attention_mask=eff_m,
            use_audio_in_video=bool(use_audio_in_video), audio_seqlens=aud_seqlens_dev, second_per_grids=video_second_per_grid,
        )
        return pos_3d, raw_d - (1 - eff_m).sum(dim=-1, keepdim=True)

    mrope_0 = resolve_qwen_3d_mrope(
        position_ids=position_ids, bsz=bsz, l0=l0, dev=dev, phase=req_state.phase, q_valid_2d=q_valid_2d,
        req_state=req_state, compute_rope_fn=_compute_tmrope, owner_with_rope_deltas=thinker,
        rope_deltas_override=rope_deltas_override,
    )

    t_cfg = thinker.config
    visual, audio_tower = thinker.visual, thinker.audio_tower
    sec_per_chunk = int(getattr(t_cfg, "seconds_per_chunk", 2))
    tok_per_chunk = int(getattr(t_cfg, "position_id_per_seconds", 25)) * sec_per_chunk
    img_tok_id = int(getattr(t_cfg, "image_token_id", 151655))
    vid_tok_id = int(getattr(t_cfg, "video_token_id", 151656))
    aud_tok_id = int(getattr(t_cfg, "audio_token_id", 151646))
    ds_count = len(getattr(visual, "deepstack_visual_indexes", ()))

    streams: list[MediaStream] = []

    if has_img and image_grid_thw is not None and pixel_values is not None:
        def _prep_img3(sample_cnts: tuple[int, ...], m_off: int, _slots: torch.Tensor) -> StreamMeta:
            meta = prepare_qwen3_vision_meta(visual, image_grid_thw, dev, sample_media_tok_counts=sample_cnts, media_id_offset=m_off)
            return StreamMeta(
                merge_unit=meta.merge_unit, total_groups=meta.total_groups,
                media_group_counts=meta.media_group_counts, media_owner_samples=meta.media_owner_samples,
                grp_media_id_local=meta.grp_media_id_local, grp_local_offset=meta.grp_local_offset,
                group_media_id=meta.patch_media_id_block[:: meta.merge_unit],
                group_chunk_id=meta.patch_chunk_id_block[:: meta.merge_unit],
                raw_meta=meta,
            )

        def _enc_img3(sm: StreamMeta, coords: torch.Tensor, g_prot: torch.Tensor | None, p_cnt: int, m_prot: tuple[int, ...] | None) -> tuple[torch.Tensor, ModalityMap]:
            return encode_qwen3_vision_tower(
                visual=visual, pixel_values=pixel_values, meta=sm.raw_meta,
                vis_mrope_groups=coords, req_state=req_state, runtime=runtime,
                touched_vis_layers=touched_vis_layers, has_projector_hooks=has_projector_hooks,
                vis_domain="vision_image", proj_domain="projector", mod_enum=Modality.VISION, batch_size=bsz,
                vis_grp_prot=g_prot, host_vis_prot_groups=p_cnt, media_prot_groups=m_prot,
                register_deepstack=(ds_count > 0), deepstack_prefix="deepstack_img",
            )

        streams.append(MediaStream("image", Modality.VISION, img_tok_id, "vision_image", "projector", _prep_img3, _enc_img3, tower="vision"))

    if has_vid and video_grid_thw is not None and pixel_values_videos is not None:
        def _prep_vid3(sample_cnts: tuple[int, ...], m_off: int, slots: torch.Tensor) -> StreamMeta:
            meta = prepare_qwen3_vision_meta(visual, video_grid_thw, dev, sample_media_tok_counts=sample_cnts, media_id_offset=m_off)
            span_id = span_off = None
            max_ch = 0
            if meta.total_groups > 0 and bool(use_audio_in_video):
                p_chunk, span_id, span_off, max_ch = build_interleaved_video_spans(
                    slots, meta.grp_media_id_local, meta.merge_unit, dev
                )
                meta = replace(meta, patch_chunk_id_block=p_chunk)
            return StreamMeta(
                merge_unit=meta.merge_unit, total_groups=meta.total_groups,
                media_group_counts=meta.media_group_counts, media_owner_samples=meta.media_owner_samples,
                grp_media_id_local=meta.grp_media_id_local, grp_local_offset=meta.grp_local_offset,
                group_media_id=meta.patch_media_id_block[:: meta.merge_unit],
                group_chunk_id=meta.patch_chunk_id_block[:: meta.merge_unit],
                max_chunks_per_media=max_ch, grp_span_id=span_id, grp_span_offset=span_off, raw_meta=meta,
            )

        def _enc_vid3(sm: StreamMeta, coords: torch.Tensor, g_prot: torch.Tensor | None, p_cnt: int, m_prot: tuple[int, ...] | None) -> tuple[torch.Tensor, ModalityMap]:
            return encode_qwen3_vision_tower(
                visual=visual, pixel_values=pixel_values_videos, meta=sm.raw_meta,
                vis_mrope_groups=coords, req_state=req_state, runtime=runtime,
                touched_vis_layers=touched_vis_layers, has_projector_hooks=has_projector_hooks,
                vis_domain="vision_video", proj_domain="projector_video", mod_enum=Modality.VIDEO, batch_size=bsz,
                vis_grp_prot=g_prot, host_vis_prot_groups=p_cnt, media_prot_groups=m_prot,
                register_deepstack=(ds_count > 0), deepstack_prefix="deepstack_vid",
            )

        streams.append(MediaStream("video", Modality.VIDEO, vid_tok_id, "vision_video", "projector_video", _prep_vid3, _enc_vid3, tower="vision"))

    if has_aud and input_features is not None:
        def _prep_aud3(sample_cnts: tuple[int, ...], m_off: int, slots: torch.Tensor) -> StreamMeta:
            meta = prepare_qwen3_omni_audio_meta(
                audio_tower, feat_lens_host, dev, sample_aud_tok_counts=sample_cnts,
                media_id_offset=m_off, tokens_per_chunk=tok_per_chunk,
            )
            if meta.total_frames > 0 and bool(use_audio_in_video):
                p_chunk, aud_sid, aud_soff, aud_mc = build_interleaved_video_spans(
                    slots, meta.frame_audio_id_local, 1, dev
                )
                meta = replace(
                    meta, frame_chunk_id=p_chunk, grp_span_id=aud_sid,
                    grp_span_offset=aud_soff, max_chunks_per_media=aud_mc,
                    audio_chunk_counts=compute_span_chunk_counts(aud_sid, 1),
                    audio_chunk_media_ids=compute_span_chunk_media_ids(aud_sid, aud_mc),
                )
            return StreamMeta(
                merge_unit=1, total_groups=meta.total_frames,
                media_group_counts=meta.audio_cnn_counts, media_owner_samples=meta.audio_owner_samples,
                grp_media_id_local=meta.frame_audio_id_local, grp_local_offset=meta.grp_local_offset,
                group_media_id=meta.frame_media_id, group_chunk_id=meta.frame_chunk_id,
                max_chunks_per_media=meta.max_chunks_per_media,
                grp_span_id=meta.grp_span_id if bool(use_audio_in_video) else None,
                grp_span_offset=meta.grp_span_offset if bool(use_audio_in_video) else None,
                raw_meta=meta,
            )

        def _enc_aud3(sm: StreamMeta, coords: torch.Tensor, g_prot: torch.Tensor | None, p_cnt: int, m_prot: tuple[int, ...] | None) -> tuple[torch.Tensor, ModalityMap]:
            return encode_qwen3_omni_audio_tower(
                audio_tower=audio_tower, input_features=input_features, meta=sm.raw_meta,
                aud_mrope_groups=coords, req_state=req_state, runtime=runtime,
                touched_audio_layers=touched_aud_layers, has_audio_token_prune=has_aud_token_prune,
                has_projector_audio_hooks=has_projector_aud_hooks, batch_size=bsz,
                aud_grp_prot=g_prot, host_aud_prot_groups=p_cnt, media_prot_groups=m_prot,
            )

        streams.append(MediaStream("audio", Modality.AUDIO, aud_tok_id, "audio", "projector_audio", _prep_aud3, _enc_aud3, tower="audio"))

    def _build_geom3(meta_by_name: dict[str, StreamMeta], offsets_by_name: dict[str, int]) -> MediaGeometry:
        i_thw = tuple((int(r[0]), int(r[1]), int(r[2])) for r in image_grid_thw.detach().cpu().tolist()) if (has_img and image_grid_thw is not None) else ()  # check_public: allow-cold-sync
        v_thw = tuple((int(r[0]), int(r[1]), int(r[2])) for r in video_grid_thw.detach().cpu().tolist()) if (has_vid and video_grid_thw is not None) else ()  # check_public: allow-cold-sync
        frm_toks: tuple[int, ...] = ()
        vid_frm_toks: tuple[tuple[int, ...], ...] = ()
        if "image" in meta_by_name:
            frm_toks = frm_toks + tuple(fl // meta_by_name["image"].merge_unit for fl in meta_by_name["image"].raw_meta.frame_lengths)
        if "video" in meta_by_name:
            vid_frm_toks = meta_by_name["video"].raw_meta.media_frame_group_counts
            frm_toks = frm_toks + tuple(x for sub in vid_frm_toks for x in sub)
        aud_cnts = meta_by_name["audio"].media_group_counts if "audio" in meta_by_name else ()
        extras: list[tuple[str, tuple[Any, ...]]] = []
        if bool(use_audio_in_video):
            extras.append(("chunk_seconds", (float(sec_per_chunk),)))
            if "video" in meta_by_name and "audio" in meta_by_name:
                v_off, a_off = offsets_by_name["video"], offsets_by_name["audio"]
                n_pairs = min(len(meta_by_name["video"].media_group_counts), len(meta_by_name["audio"].media_group_counts))
                extras.append(("av_pair", tuple((v_off + k, a_off + k) for k in range(n_pairs))))
        return MediaGeometry(
            grid_thw=i_thw, video_grid_thw=v_thw, frame_token_counts=frm_toks,
            video_frame_token_counts=vid_frm_toks, audio_chunk_counts=aud_cnts, extras=tuple(extras),
        )

    lm_embeds, lm_mrope, shrunk_cpos, llm_slots_by_proj = prepare_mm_lm_inputs(
        streams=streams, input_ids=input_ids, inputs_embeds=inputs_embeds, mrope_0=mrope_0,
        cache_position=cache_position, req_state=req_state, runtime=runtime,
        parsed_pad=parsed_pad, supervised_pred_mask=supervised_pred_mask, build_geometry_fn=_build_geom3,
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


def build_qwen3_omni_feature_and_outer_patches(
    *,
    model: nn.Module,
    thinker: nn.Module,
    is_outer: bool,
    visual: nn.Module,
    audio_tower: nn.Module,
    runtime: Any,
    touched_vis_layers: set[int],
    touched_aud_layers: set[int],
    has_projector_hooks: bool,
    has_projector_aud_hooks: bool,
    has_aud_token_prune: bool,
    ds_layer_limit: int,
) -> list[Any]:
    """Build standalone `get_{image,video,audio}_features` and outer `forward / generate` patches."""
    from omnispeed.core.types import PatchSpec, UnsupportedGenerationModeError

    def _make_vis_feat_patch(vis_dom: str, proj_dom: str, mod_enum: Modality, ds_pfx: str) -> Any:
        def _builder(orig_fn: Any) -> Any:
            def _patched_vis_feat(pv: torch.Tensor, grid_thw: torch.Tensor | None = None) -> tuple[torch.Tensor, list[torch.Tensor]]:
                if runtime.is_disabled or grid_thw is None:
                    return orig_fn(pv, grid_thw)
                dev = pv.device
                meta = prepare_qwen3_vision_meta(visual, grid_thw, dev)
                req = runtime.enter_forward(phase="prefill", cache=None, raw_inputs={"pixel_values": pv, "grid_thw": grid_thw})
                try:
                    proj_h, _ = encode_qwen3_vision_tower(
                        visual=visual, pixel_values=pv, meta=meta,
                        vis_mrope_groups=torch.zeros((3, meta.total_groups), dtype=torch.int64, device=dev),
                        req_state=req, runtime=runtime, touched_vis_layers=touched_vis_layers,
                        has_projector_hooks=has_projector_hooks, vis_domain=vis_dom, proj_domain=proj_dom,
                        mod_enum=mod_enum, batch_size=1, register_deepstack=(ds_layer_limit > 0), deepstack_prefix=ds_pfx,
                    )
                    ds_list = [st.tensor for k in range(ds_layer_limit) if (st := req.consume_coindexed(proj_dom, f"{ds_pfx}_{k}")) is not None]
                    runtime.finish_forward(req, is_grad_enabled=torch.is_grad_enabled())
                    return proj_h, ds_list
                except Exception:
                    runtime.abort_forward(req)
                    raise

            return _patched_vis_feat

        return _builder

    def _make_aud_feat_patch(orig_fn: Any) -> Any:
        def _patched_aud_feat(
            input_features: torch.Tensor, feature_attention_mask: torch.Tensor | None = None, audio_feature_lengths: torch.Tensor | None = None
        ) -> torch.Tensor:
            if runtime.is_disabled or (feature_attention_mask is None and audio_feature_lengths is None):
                return orig_fn(input_features, feature_attention_mask=feature_attention_mask, audio_feature_lengths=audio_feature_lengths)
            dev = input_features.device
            fl_host = extract_host_audio_feature_lengths(feature_attention_mask, audio_feature_lengths)
            tok_pc = int(getattr(thinker.config, "position_id_per_seconds", 25)) * int(getattr(thinker.config, "seconds_per_chunk", 2))
            meta = prepare_qwen3_omni_audio_meta(audio_tower, fl_host, dev, tokens_per_chunk=tok_pc)
            req = runtime.enter_forward(phase="prefill", cache=None, raw_inputs={"input_features": input_features})
            try:
                proj_h, _ = encode_qwen3_omni_audio_tower(
                    audio_tower=audio_tower, input_features=input_features, meta=meta,
                    aud_mrope_groups=torch.zeros((3, meta.total_frames), dtype=torch.int64, device=dev),
                    req_state=req, runtime=runtime, touched_audio_layers=touched_aud_layers,
                    has_audio_token_prune=has_aud_token_prune, has_projector_audio_hooks=has_projector_aud_hooks, batch_size=1,
                )
                runtime.finish_forward(req, is_grad_enabled=torch.is_grad_enabled())
                return proj_h
            except Exception:
                runtime.abort_forward(req)
                raise

        return _patched_aud_feat

    out: list[Any] = [PatchSpec(owner=thinker, attr="get_image_features", make_fn=_make_vis_feat_patch("vision_image", "projector", Modality.VISION, "deepstack_img"))]
    if hasattr(thinker, "get_video_features"):
        out.append(PatchSpec(owner=thinker, attr="get_video_features", make_fn=_make_vis_feat_patch("vision_video", "projector_video", Modality.VIDEO, "deepstack_vid")))
    out.append(PatchSpec(owner=thinker, attr="get_audio_features", make_fn=_make_aud_feat_patch))

    if is_outer:
        def _make_outer_fwd(orig_outer_fwd: Any) -> Any:
            raw_fn = getattr(orig_outer_fwd, "__func__", orig_outer_fwd)
            has_own_fwd = raw_fn is not nn.Module.forward

            def _outer_forward(*args: Any, **kwargs: Any) -> Any:
                if runtime.is_disabled and has_own_fwd:
                    return orig_outer_fwd(*args, **kwargs)
                return thinker(*args, **kwargs)

            return _outer_forward

        def _make_outer_gen(orig_outer_gen: Any) -> Any:
            def _outer_generate(*args: Any, return_audio: bool | None = None, **kwargs: Any) -> Any:
                if runtime.is_disabled:
                    return orig_outer_gen(*args, return_audio=return_audio, **kwargs)
                if return_audio is True:
                    raise UnsupportedGenerationModeError(
                        "Qwen3-Omni-MoE talker / code2wav / token2wav audio generation (return_audio=True) is deferred "
                        "in OmniSpeed v1.0; pass return_audio=False for Thinker text generation."
                    )
                if "max_new_tokens" in kwargs and "thinker_max_new_tokens" not in kwargs:
                    kwargs["thinker_max_new_tokens"] = kwargs.pop("max_new_tokens")
                return orig_outer_gen(*args, return_audio=False, **kwargs)

            return _outer_generate

        out.append(PatchSpec(owner=model, attr="forward", make_fn=_make_outer_fwd))
        out.append(PatchSpec(owner=model, attr="generate", make_fn=_make_outer_gen))

    return out


__all__ = [
    "Qwen3OmniAudioMeta",
    "build_qwen3_omni_feature_and_outer_patches",
    "encode_qwen3_omni_audio_tower",
    "prepare_qwen3_omni_audio_meta",
    "prepare_qwen3_omni_lm_inputs",
]
