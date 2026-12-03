# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""`Qwen2.5-Omni` N-stream pre-encoder `TMRoPE` & span contraction helper built on `_mm_streams`.

Layer L2 (`omnispeed.backbones`): internal companion to `omnispeed.backbones.qwen25_omni`.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any

import torch
from torch import nn

from omnispeed.backbones._mm_streams import MediaStream, StreamMeta, prepare_mm_lm_inputs
from omnispeed.backbones._omni_audio import (
    build_interleaved_video_spans,
    compute_span_chunk_counts,
    compute_span_chunk_media_ids,
    encode_omni_audio_tower,
    extract_host_audio_feature_lengths,
    prepare_omni_audio_meta,
)
from omnispeed.backbones._qwen25_vl_batch import encode_qwen25_media_tower, prepare_vision_entry_meta
from omnispeed.backbones._qwen_mm_common import resolve_qwen_3d_mrope
from omnispeed.core._alignment import MediaGeometry
from omnispeed.core.layout import Modality, ModalityMap
from omnispeed.core.state import RequestState


def prepare_omni_lm_inputs(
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
    """Single-pass pre-encoder `TMRoPE` + N-stream (`image`, `video`, `audio`) assembly into `llm(v0)`."""
    bsz, l0 = input_ids.shape
    dev = input_ids.device
    q_valid_2d = parsed_pad[0]

    has_img = pixel_values is not None and image_grid_thw is not None
    has_vid = pixel_values_videos is not None and video_grid_thw is not None
    has_aud = input_features is not None and (feature_attention_mask is not None or audio_feature_lengths is not None)
    feat_lens_host = extract_host_audio_feature_lengths(feature_attention_mask, audio_feature_lengths) if has_aud else ()
    aud_seqlens_dev = torch.tensor(list(feat_lens_host), dtype=torch.int64, device=dev) if has_aud else None  # check_public: allow-cold-sync

    def _compute_omni_tmrope(r_mask: torch.Tensor | None) -> tuple[torch.Tensor, torch.Tensor]:
        eff_m = r_mask if r_mask is not None else torch.ones((bsz, l0), dtype=torch.int64, device=dev)
        pos_3d, raw_d = thinker.get_rope_index(
            input_ids, image_grid_thw=image_grid_thw, video_grid_thw=video_grid_thw, attention_mask=eff_m,
            use_audio_in_video=bool(use_audio_in_video), audio_seqlens=aud_seqlens_dev, second_per_grids=video_second_per_grid,
        )
        return pos_3d, raw_d - (1 - eff_m).sum(dim=-1, keepdim=True)

    mrope_0 = resolve_qwen_3d_mrope(
        position_ids=position_ids, bsz=bsz, l0=l0, dev=dev, phase=req_state.phase, q_valid_2d=q_valid_2d,
        req_state=req_state, compute_rope_fn=_compute_omni_tmrope, owner_with_rope_deltas=thinker,
        rope_deltas_override=rope_deltas_override,
    )

    t_cfg = thinker.config
    visual, audio_tower = thinker.visual, thinker.audio_tower
    sec_per_chunk = int(getattr(t_cfg, "seconds_per_chunk", 2))
    tok_per_chunk = int(getattr(t_cfg, "position_id_per_seconds", 25)) * sec_per_chunk
    img_tok_id = int(getattr(t_cfg, "image_token_index", getattr(t_cfg, "image_token_id", 151655)))
    vid_tok_id = int(getattr(t_cfg, "video_token_index", getattr(t_cfg, "video_token_id", 151656)))
    aud_tok_id = int(getattr(t_cfg, "audio_token_index", getattr(t_cfg, "audio_token_id", 151646)))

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
        def _prep_vid(sample_cnts: tuple[int, ...], m_off: int, slots: torch.Tensor) -> StreamMeta:
            meta = prepare_vision_entry_meta(visual, video_grid_thw, dev, sample_media_tok_counts=sample_cnts, media_id_offset=m_off)
            span_id = span_off = None
            max_ch = 0
            if meta.total_groups > 0 and bool(use_audio_in_video):
                p_chunk, span_id, span_off, max_ch = build_interleaved_video_spans(
                    slots, meta.grp_media_id_local, meta.merge_unit, dev
                )
                meta = replace(meta, patch_chunk_id_raster=p_chunk)
            return StreamMeta(
                merge_unit=meta.merge_unit, total_groups=meta.total_groups,
                media_group_counts=meta.media_group_counts, media_owner_samples=meta.media_owner_samples,
                grp_media_id_local=meta.grp_media_id_local, grp_local_offset=meta.grp_local_offset,
                group_media_id=meta.patch_media_id_raster[:: meta.merge_unit],
                group_chunk_id=meta.patch_chunk_id_raster[:: meta.merge_unit],
                max_chunks_per_media=max_ch, grp_span_id=span_id, grp_span_offset=span_off, raw_meta=meta,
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

    if has_aud and input_features is not None:
        def _prep_aud(sample_cnts: tuple[int, ...], m_off: int, slots: torch.Tensor) -> StreamMeta:
            meta = prepare_omni_audio_meta(
                audio_tower, feat_lens_host, dev, sample_aud_tok_counts=sample_cnts,
                media_id_offset=m_off, tokens_per_chunk=tok_per_chunk, drop_odd_tail_in_tower=has_aud_token_prune,
            )
            # B10 fix: only rebuild interleaved span chunks when `use_audio_in_video=True`;
            # standalone/non-interleaved audio retains its native 2s `tokens_per_chunk` raster `frame_chunk_id`!
            if meta.total_groups > 0 and bool(use_audio_in_video):
                p_chunk, aud_sid, aud_soff, aud_mc = build_interleaved_video_spans(
                    slots, meta.grp_media_id_local, meta.merge_unit, dev
                )
                meta = replace(
                    meta, frame_chunk_id=p_chunk, grp_span_id=aud_sid,
                    grp_span_offset=aud_soff, max_chunks_per_media=aud_mc,
                    audio_chunk_counts=compute_span_chunk_counts(aud_sid, meta.merge_unit),
                    audio_chunk_media_ids=compute_span_chunk_media_ids(aud_sid, aud_mc),
                )
            return StreamMeta(
                merge_unit=meta.merge_unit, total_groups=meta.total_groups,
                media_group_counts=meta.audio_group_counts, media_owner_samples=meta.audio_owner_samples,
                grp_media_id_local=meta.grp_media_id_local, grp_local_offset=meta.grp_local_offset,
                group_media_id=meta.frame_media_id[:: meta.merge_unit],
                group_chunk_id=meta.frame_chunk_id[:: meta.merge_unit],
                max_chunks_per_media=meta.max_chunks_per_media,
                grp_span_id=meta.grp_span_id if bool(use_audio_in_video) else None,
                grp_span_offset=meta.grp_span_offset if bool(use_audio_in_video) else None,
                raw_meta=meta,
            )

        def _enc_aud(sm: StreamMeta, coords: torch.Tensor, g_prot: torch.Tensor | None, p_cnt: int, m_prot: tuple[int, ...] | None) -> tuple[torch.Tensor, ModalityMap]:
            return encode_omni_audio_tower(
                audio_tower=audio_tower, input_features=input_features, meta=sm.raw_meta,
                aud_mrope_groups=coords, req_state=req_state, runtime=runtime,
                touched_audio_layers=touched_aud_layers, has_audio_token_prune=has_aud_token_prune,
                has_projector_audio_hooks=has_projector_aud_hooks, batch_size=bsz,
                aud_grp_prot=g_prot, host_aud_prot_groups=p_cnt, media_prot_groups=m_prot,
            )

        streams.append(MediaStream("audio", Modality.AUDIO, aud_tok_id, "audio", "projector_audio", _prep_aud, _enc_aud, tower="audio"))

    def _build_geom(meta_by_name: dict[str, StreamMeta], offsets_by_name: dict[str, int]) -> MediaGeometry:
        i_thw = tuple((int(r[0]), int(r[1]), int(r[2])) for r in image_grid_thw.detach().cpu().tolist()) if (has_img and image_grid_thw is not None) else ()  # check_public: allow-cold-sync
        v_thw = tuple((int(r[0]), int(r[1]), int(r[2])) for r in video_grid_thw.detach().cpu().tolist()) if (has_vid and video_grid_thw is not None) else ()  # check_public: allow-cold-sync
        frm_toks: tuple[int, ...] = ()
        vid_frm_toks: tuple[tuple[int, ...], ...] = ()
        if "image" in meta_by_name:
            frm_toks = frm_toks + tuple(x for sub in meta_by_name["image"].raw_meta.media_frame_group_counts for x in sub)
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

    lm_embeds, lm_mrope, shrunk_cpos, _ = prepare_mm_lm_inputs(
        streams=streams, input_ids=input_ids, inputs_embeds=inputs_embeds, mrope_0=mrope_0,
        cache_position=cache_position, req_state=req_state, runtime=runtime,
        parsed_pad=parsed_pad, supervised_pred_mask=supervised_pred_mask, build_geometry_fn=_build_geom,
    )
    return lm_embeds, lm_mrope, shrunk_cpos


__all__ = ["prepare_omni_lm_inputs"]
