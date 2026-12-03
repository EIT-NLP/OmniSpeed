# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""`LLaVA-OneVision` `-200` (`IMAGE_TOKEN_INDEX`) multimodal expansion & `ModalityMap` builder.

Layer L2 (`omnispeed.backbones`): internal companion to `omnispeed.backbones.llava_ov` (zero `import llava`).
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from dataclasses import replace
from typing import Any, Callable

import torch
from torch import nn

from omnispeed.backbones.spec import make_static_block_skip_patches
from omnispeed.core._alignment import MediaGeometry, normalize_logits_to_keep_cold
from omnispeed.core.layout import DeltaStatus, LayoutDelta, Modality, ModalityMap, compute_padded_slot_indices
from omnispeed.core.state import RequestState
from omnispeed.core.types import ConfigValidationError, PROJ_IN, PatchSpec

_IMAGE_TOKEN_INDEX = -200
_IGNORE_INDEX = -100


class _BindSigCall(torch.autograd.Function):
    """Restore `(req, call_idx)` in LIFO autograd order right before a `SigLipEncoder` call's GC layers replay."""

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, req_obj: Any, call_idx: int, holder: list[Any]) -> torch.Tensor:
        ctx.req_obj = req_obj
        ctx.call_idx = call_idx
        ctx.holder = holder
        return x.view_as(x)

    @staticmethod
    def backward(ctx: Any, grad_out: torch.Tensor) -> tuple[torch.Tensor, None, None, None]:
        ctx.holder[0], ctx.holder[1] = ctx.req_obj, ctx.call_idx
        return grad_out, None, None, None


def reset_siglip_vision_domain(req: RequestState) -> int:
    """Advance `_sig_call_idx`, clear per-call `vision` step-cache anchors, and reset `vision` in `LayoutGraph`."""
    call_i = int(req.metadata.get("_sig_call_idx", -1)) + 1
    req.metadata["_sig_call_idx"] = call_i
    for k in [
        k for k in req.step_cache
        if isinstance(k, tuple) and len(k) >= 2 and k[0] in ("_restore_anchor", "_replay_map", "_mod_idx") and k[1] == "vision"
    ]:
        req.step_cache.pop(k, None)
    req.layout_graph.reset_domain("vision")
    return call_i


def bind_siglip_gc_output(out: Any, req: RequestState, call_i: int, holder: list[Any]) -> Any:
    """Attach `_BindSigCall` on `SigLipEncoder` output when grad is enabled so multi-image GC replays stay isolated."""
    if not torch.is_grad_enabled():
        return out
    holder[0], holder[1] = req, call_i
    last_h = getattr(out, "last_hidden_state", None)
    if isinstance(last_h, torch.Tensor) and last_h.requires_grad:
        hs_b = _BindSigCall.apply(last_h, req, call_i, holder)
        enc_st = (*out.hidden_states[:-1], hs_b) if getattr(out, "hidden_states", None) else getattr(out, "hidden_states", None)
        return type(out)(last_hidden_state=hs_b, hidden_states=enc_st, attentions=getattr(out, "attentions", None))
    if isinstance(out, tuple) and out and isinstance(out[0], torch.Tensor) and out[0].requires_grad:
        hs_b = _BindSigCall.apply(out[0], req, call_i, holder)
        rest = list(out[1:])
        if rest and isinstance(rest[0], tuple) and rest[0] and rest[0][-1] is out[0]:
            rest[0] = (*rest[0][:-1], hs_b)
        return (hs_b, *rest)
    return out


def mount_siglip_vision_patches(
    sig_enc: nn.Module | None,
    *,
    touched_vis_layers: set[int],
    static_vis_skips: dict[int, frozenset[str]],
    plan: Any,
    runtime: Any,
    last_grad_sig_ctx: list[Any],
) -> list[PatchSpec]:
    """Mount touched `SigLipEncoder` entry and `vision.layer.{i}.block` patches."""
    if sig_enc is None or not touched_vis_layers:
        return []
    patches: list[PatchSpec] = []

    def _make_sig_enc_fwd(orig_enc_fwd: Callable[..., Any]) -> Callable[..., Any]:
        def _patched_sig_enc(inputs_embeds: torch.Tensor, *args: Any, **kwargs: Any) -> Any:
            req = runtime.active_request
            if runtime.is_disabled or req is None:
                return orig_enc_fwd(inputs_embeds=inputs_embeds, *args, **kwargs)
            b_crops, p0, _ = inputs_embeds.shape
            dev = inputs_embeds.device
            n_vis = b_crops * p0
            call_i = reset_siglip_vision_domain(req)
            req.register_domain(
                ModalityMap(
                    domain="vision", version=0, layout="padded_3d", batch_size=b_crops, seq_len=p0,
                    sample_id=torch.arange(b_crops, dtype=torch.int64, device=dev).repeat_interleave(p0),
                    media_id=torch.arange(b_crops, dtype=torch.int64, device=dev).repeat_interleave(p0),
                    chunk_id=torch.zeros(n_vis, dtype=torch.int64, device=dev),
                    modality=torch.full((n_vis,), int(Modality.VISION), dtype=torch.int8, device=dev),
                    valid_mask=torch.ones(n_vis, dtype=torch.bool, device=dev),
                    protected=torch.zeros(n_vis, dtype=torch.bool, device=dev),
                    native_coords=torch.arange(p0, dtype=torch.int64, device=dev).repeat(b_crops).unsqueeze(0),
                    mass=torch.ones(n_vis, dtype=torch.float32, device=dev),
                    host_valid_count=n_vis, host_protected_count=0,
                    host_modality_counts={Modality.VISION: n_vis}, host_unprotected_modality_counts={Modality.VISION: n_vis},
                    host_media_counts=(p0,) * b_crops, host_sample_valid_counts=(p0,) * b_crops,
                    host_sample_protected_counts=(0,) * b_crops,
                    host_sample_unprotected_modality_counts=({Modality.VISION: p0},) * b_crops,
                    host_sample_modality_counts=({Modality.VISION: p0},) * b_crops,
                )
            )
            out = orig_enc_fwd(inputs_embeds=inputs_embeds, *args, **kwargs)
            return bind_siglip_gc_output(out, req, call_i, last_grad_sig_ctx)

        return _patched_sig_enc

    patches.append(PatchSpec(owner=sig_enc, attr="forward", make_fn=_make_sig_enc_fwd))
    for v_idx in sorted(touched_vis_layers):
        v_blk = sig_enc.layers[v_idx]
        v_site = f"vision.layer.{v_idx}.block"
        if v_idx in static_vis_skips:
            patches.extend(
                make_static_block_skip_patches(
                    v_blk, site_name=v_site, active_phases=static_vis_skips[v_idx], plan=plan, runtime=runtime, returns_tuple=True
                )
            )
            continue

        pa_site = f"vision.layer.{v_idx}.post_attn"
        has_pa = pa_site in plan.spec.sites and plan.has_any_binding_at(pa_site)

        def _make_sig_blk(
            orig_blk: Callable[..., Any],
            idx: int = v_idx,
            s_name: str = v_site,
            pa_s: str = pa_site,
            do_pa: bool = has_pa,
            blk_ref: nn.Module = v_blk,
        ) -> Callable[..., Any]:
            def _patched_sig_blk(
                hidden_states: torch.Tensor,
                attention_mask: torch.Tensor | None = None,
                output_attentions: bool | None = False,
                **kw: Any,
            ) -> Any:
                req = runtime.active_request
                is_gc_rep = False
                if req is None and torch.is_grad_enabled() and last_grad_sig_ctx[0] is not None:
                    req, call_i, is_gc_rep = last_grad_sig_ctx[0], int(last_grad_sig_ctx[1]), True
                else:
                    call_i = int(req.metadata.get("_sig_call_idx", 0)) if req is not None else 0
                if runtime.is_disabled or req is None:
                    return orig_blk(hidden_states, attention_mask, output_attentions=output_attentions, **kw)
                sig_maps = req.metadata.setdefault("_sig_in_maps", {})
                if not is_gc_rep:
                    sig_maps[(call_i, idx)] = req.current_map("vision")
                ckey = ("vision", idx) if call_i == 0 else ("vision", call_i, idx)

                def _run_sig_native(h_cur: torch.Tensor, _act: Any = None) -> Any:
                    subs = plan.layer_signal_subscriptions("vision", idx, req.phase)
                    sig_done_key = ("_sig_vis_done", ckey)
                    if subs and sig_done_key not in req.step_cache:
                        need_grad = hasattr(plan, "layer_needs_autograd") and plan.layer_needs_autograd("vision", idx, req.phase)
                        with torch.set_grad_enabled(bool(need_grad and torch.is_grad_enabled())):
                            bc, ps, _ = h_cur.shape
                            norm_h = blk_ref.layer_norm1(h_cur).reshape(bc * ps, -1)
                            sa = blk_ref.self_attn
                            qv = sa.q_proj(norm_h).reshape(bc * ps, sa.num_heads, -1)
                            kv = sa.k_proj(norm_h).reshape(bc * ps, sa.num_heads, -1)
                            vv = sa.v_proj(norm_h).reshape(bc * ps, sa.num_heads, -1)
                            seg_id = torch.arange(bc, dtype=torch.int64, device=h_cur.device).repeat_interleave(ps)
                            runtime.populate_vit_signals(
                                req, call_key=ckey, sites_and_signals=subs,
                                q_rot=qv, k_rot=kv, v=vv, seg_id=seg_id, scaling=float(sa.scale),
                                retain_grad=bool(need_grad),
                            )
                            req.step_cache[sig_done_key] = True
                    if do_pa:
                        a_out, a_w = blk_ref.self_attn(
                            hidden_states=blk_ref.layer_norm1(h_cur), attention_mask=attention_mask,
                            output_attentions=output_attentions, **kw,
                        )
                        h_mid = h_cur + a_out
                        h_mid = runtime.execute_stream_site(
                            req_state=req, site=pa_s, timing="post", call_key=ckey,
                            hidden=h_mid, domain="vision", seq_dim=1,
                        )
                        h_out = h_mid + blk_ref.mlp(blk_ref.layer_norm2(h_mid))
                        return (h_out, a_w) if output_attentions else (h_out,)
                    return orig_blk(h_cur, attention_mask, output_attentions=output_attentions, **kw)

                return runtime.execute_block_site(
                    req_state=req, site=s_name, call_key=ckey, hidden_states=hidden_states, domain="vision",
                    run_native=_run_sig_native,
                    run_keep_kv=None, output_attentions=bool(output_attentions), seq_dim=1, returns_tuple=True,
                    in_map_override=sig_maps.get((call_i, idx)),
                )

            return _patched_sig_blk

        patches.append(PatchSpec(owner=v_blk, attr="forward", make_fn=_make_sig_blk))
    return patches


def register_1d_text_llm_v0(
    req_state: RequestState,
    *,
    bsz: int,
    l0: int,
    dev: torch.device,
    q_valid_2d: torch.Tensor | None,
    pad_side: str,
    sample_valid_cnts: tuple[int, ...],
    pos_2d: torch.Tensor,
    sup_pred_mask: torch.Tensor | None = None,
) -> None:
    """Register `llm(v0)` (`padded_3d`, 1D RoPE) when no multimodal media are present in the step."""
    n0 = bsz * l0
    flat_valid = q_valid_2d.reshape(n0) if q_valid_2d is not None else torch.ones(n0, dtype=torch.bool, device=dev)
    total_val = sum(sample_valid_cnts)
    mod_flat = torch.where(
        flat_valid,
        torch.full((n0,), int(Modality.TEXT), dtype=torch.int8, device=dev),
        torch.full((n0,), int(Modality.PAD), dtype=torch.int8, device=dev),
    )
    prot_flat = (flat_valid | sup_pred_mask.reshape(n0)) if sup_pred_mask is not None else flat_valid
    req_state.register_domain(
        ModalityMap(
            domain="llm", version=0, layout="padded_3d", batch_size=bsz, seq_len=l0,
            sample_id=torch.arange(bsz, dtype=torch.int64, device=dev).repeat_interleave(l0),
            media_id=torch.full((n0,), -1, dtype=torch.int64, device=dev),
            chunk_id=torch.zeros(n0, dtype=torch.int64, device=dev),
            modality=mod_flat, valid_mask=flat_valid, protected=prot_flat,
            native_coords=pos_2d.reshape(1, n0),
            mass=torch.where(flat_valid, torch.ones(n0, dtype=torch.float32, device=dev), torch.zeros(n0, dtype=torch.float32, device=dev)),
            host_valid_count=total_val, host_protected_count=total_val,
            host_modality_counts={Modality.TEXT: total_val}, host_unprotected_modality_counts={Modality.TEXT: 0},
            host_media_counts=(), pad_side=pad_side,
            host_sample_valid_counts=sample_valid_cnts, host_sample_protected_counts=sample_valid_cnts,
            host_sample_unprotected_modality_counts=({Modality.TEXT: 0},) * bsz,
            host_sample_modality_counts=tuple({Modality.TEXT: sv} for sv in sample_valid_cnts),
        )
    )


def expand_and_register_llava_multimodal(
    *,
    model: nn.Module,
    orig_prepare_fn: Callable[..., Any],
    req_state: RequestState,
    runtime: Any,
    has_projector_hooks: bool,
    input_ids: torch.Tensor,
    position_ids: torch.Tensor | None,
    attention_mask: torch.Tensor | None,
    past_key_values: Any,
    labels: torch.Tensor | None,
    images: Any,
    modalities: Any,
    image_sizes: Any,
) -> tuple[None, torch.Tensor | None, torch.Tensor | None, Any, torch.Tensor, torch.Tensor | None]:
    """Run native `SigLip + mm_projector + anyres/unpad/2dPool`, apply `projector` hooks, and splice `-200`."""
    bsz, _ = input_ids.shape
    dev = input_ids.device
    raw_mods = [modalities] if isinstance(modalities, str) else list(modalities or ["image"])
    row_mods = (raw_mods * bsz) if (len(raw_mods) == 1 and bsz > 1) else raw_mods

    orig_attn_bool = torch.ones_like(input_ids, dtype=torch.bool) if attention_mask is None else attention_mask.bool()
    raw_l0_in = int(input_ids.shape[1])
    if labels is not None:
        req_state.metadata["_llava_raw_labels"] = labels
    eff_lbl_prot = labels if labels is not None else req_state.metadata.get("_output_scope_labels")
    ids_cpu = input_ids.detach().to("cpu").tolist()  # check_public: allow-cold-sync
    mask_cpu = orig_attn_bool.detach().to("cpu").tolist()  # check_public: allow-cold-sync
    lbl_cpu = (
        eff_lbl_prot.detach().to("cpu").tolist()  # check_public: allow-cold-sync
        if (isinstance(eff_lbl_prot, torch.Tensor) and int(eff_lbl_prot.shape[1]) == raw_l0_in)
        else None
    )

    raw_prot_2d = torch.zeros((bsz, raw_l0_in), dtype=torch.bool, device=dev)
    if raw_l0_in > 0:
        b_scr = getattr(getattr(runtime, "_prepared_state", None), "backbone_scratch", None) or getattr(runtime, "_backbone_scratch", {})
        for raw_req in (
            req_state.metadata.get("_output_scope_positions"),
            req_state.metadata.get("_output_scope_logits_to_keep"),
            b_scr.get("llava_fwd_lk", 0),
        ):
            if raw_req is None or (isinstance(raw_req, int) and raw_req <= 0):
                continue
            if isinstance(raw_req, int) and not (req_state.phase == "train" or req_state.metadata.get("_output_origin_align", False)):
                continue
            if isinstance(raw_req, torch.Tensor) and raw_req.dtype == torch.bool and int(raw_req.shape[-1]) != raw_l0_in:
                continue
            norm_r = normalize_logits_to_keep_cold(raw_req, bsz=bsz, orig_seq_len=raw_l0_in, device=dev)
            if norm_r is not None:
                p_r, v_r = norm_r
                raw_prot_2d.scatter_(1, p_r.clamp(0, raw_l0_in - 1), v_r)
    raw_prot_cpu = raw_prot_2d.detach().to("cpu").tolist()  # check_public: allow-cold-sync

    row_valid_ids: list[list[int]] = []
    row_valid_lbls: list[list[int]] = []
    row_im_positions: list[list[int]] = []
    media_owner_samples: list[int] = []
    media_mods_str: list[str] = []
    media_sup_last: list[bool] = []

    for b in range(bsz):
        valid_cols_b = [c_i for c_i, mv in enumerate(mask_cpu[b]) if mv]
        v_ids = [int(tok) for tok, m in zip(ids_cpu[b], mask_cpu[b]) if m]
        v_lbls = [int(lb) for lb, m in zip(lbl_cpu[b], mask_cpu[b]) if m] if lbl_cpu is not None else [_IGNORE_INDEX] * len(v_ids)
        im_pos = [idx for idx, tok in enumerate(v_ids) if tok == _IMAGE_TOKEN_INDEX]
        row_valid_ids.append(v_ids)
        row_valid_lbls.append(v_lbls)
        row_im_positions.append(im_pos)
        for p in im_pos:
            media_owner_samples.append(b)
            media_mods_str.append(str(row_mods[b]))
            im_raw_c = valid_cols_b[p]
            media_sup_last.append(
                ((p + 1 < len(v_lbls)) and (v_lbls[p + 1] != _IGNORE_INDEX)) or bool(raw_prot_cpu[b][im_raw_c])
            )

    total_m = len(media_owner_samples)
    raw_img_cnt = len(images) if isinstance(images, list) else int(images.shape[0])
    num_zero_rows = sum(1 for pos in row_im_positions if not pos)
    eff_m = max(total_m, raw_img_cnt)
    if eff_m == 0:
        return orig_prepare_fn(input_ids, position_ids, attention_mask, past_key_values, labels, images, modalities, image_sizes)

    media_raw_indices: list[int] = []
    if total_m == 0:
        dummy_mods = [str(row_mods[min(i, len(row_mods) - 1)]) for i in range(eff_m)]
    elif raw_img_cnt == total_m:
        media_raw_indices = list(range(total_m))
        dummy_mods = list(media_mods_str)
    elif raw_img_cnt == total_m + num_zero_rows:
        dummy_mods = []
        r_cursor = 0
        for b in range(bsz):
            if not row_im_positions[b]:
                dummy_mods.append(str(row_mods[b]))
                r_cursor += 1
            else:
                for _ in row_im_positions[b]:
                    media_raw_indices.append(r_cursor)
                    dummy_mods.append(str(row_mods[b]))
                    r_cursor += 1
    else:
        raise ConfigValidationError(
            f"LLaVA images count ({raw_img_cnt}) does not match <image> placeholders ({total_m}) or padded batch ({total_m + num_zero_rows})."
        )

    # Use length-2 `[IMAGE_TOKEN_INDEX, 0]` so LLaVA's `input_ids.shape[1] == 1` decode fast-exit does not short-circuit!
    dummy_ids = torch.zeros((eff_m, 2), dtype=input_ids.dtype, device=dev)
    for r_idx in media_raw_indices:
        dummy_ids[r_idx, 0] = _IMAGE_TOKEN_INDEX
    dummy_attn = torch.ones((eff_m, 2), dtype=torch.long, device=dev)
    cfg_pad_side = str(getattr(model.config, "tokenizer_padding_side", "right"))

    had_max_tok_attr = hasattr(model.config, "tokenizer_model_max_length")
    saved_max_tok_len = getattr(model.config, "tokenizer_model_max_length", None)
    try:
        if had_max_tok_attr and saved_max_tok_len is not None:
            model.config.tokenizer_model_max_length = None
        with runtime.bind_active_request(req_state):
            _, _, m_attn_2d, _, m_embeds_3d, _ = orig_prepare_fn(
                dummy_ids, None, dummy_attn, None, None, images, dummy_mods, image_sizes
            )
    finally:
        if had_max_tok_attr:
            model.config.tokenizer_model_max_length = saved_max_tok_len
    assert m_attn_2d is not None and m_embeds_3d is not None
    m_lens_all = [int(x) for x in m_attn_2d.sum(dim=1).detach().to("cpu").tolist()]  # check_public: allow-cold-sync

    feat_list = [
        (
            m_embeds_3d[r_i, -m_lens_all[r_i] : -1]
            if cfg_pad_side == "left"
            else m_embeds_3d[r_i, : max(0, m_lens_all[r_i] - 1)]
        )
        for r_i in media_raw_indices
    ]

    if total_m > 0:
        cat_feats = torch.cat(feat_list, dim=0)
        n_proj_0 = int(cat_feats.shape[0])
        nl_param = getattr(getattr(model, "model", model), "image_newline", None)
        is_nl = (
            (cat_feats.detach() == nl_param.detach().to(device=dev, dtype=cat_feats.dtype)[None, :]).all(dim=-1)
            if isinstance(nl_param, torch.Tensor) and n_proj_0 > 0
            else torch.zeros(n_proj_0, dtype=torch.bool, device=dev)
        )
        prot_proj = is_nl.clone()
        cursor = 0
        for m_i, feat_m in enumerate(feat_list):
            ln = int(feat_m.shape[0])
            if media_sup_last[m_i] and ln > 0:
                prot_proj[cursor + ln - 1] = True
            cursor += ln

        m_cnts_0 = tuple(int(f.shape[0]) for f in feat_list)
        prot_splits = torch.split(prot_proj, list(m_cnts_0)) if n_proj_0 > 0 else ()
        m_prot_cnts = (
            tuple(int(x) for x in torch.stack([s.to(torch.int64).sum() for s in prot_splits]).detach().to("cpu").tolist())  # check_public: allow-cold-sync
            if prot_splits else ((0,) * total_m)
        )
        p_sample = torch.tensor([media_owner_samples[m_i] for m_i, c in enumerate(m_cnts_0) for _ in range(c)], dtype=torch.int64, device=dev)  # check_public: allow-cold-sync
        p_media = torch.tensor([m_i for m_i, c in enumerate(m_cnts_0) for _ in range(c)], dtype=torch.int64, device=dev)  # check_public: allow-cold-sync
        p_mod = torch.tensor([int(Modality.VIDEO if media_mods_str[m_i] == "video" else Modality.VISION) for m_i, c in enumerate(m_cnts_0) for _ in range(c)], dtype=torch.int8, device=dev)  # check_public: allow-cold-sync

        is_nl_cpu = is_nl.detach().to("cpu").tolist() if n_proj_0 > 0 else []  # check_public: allow-cold-sync
        chunk_list_0: list[int] = []
        frm_tok_cnts: list[int] = []
        vid_frm_tok_cnts: list[tuple[int, ...]] = []
        crop_tok_cnts: list[int] = []
        c_off = 0
        for m_i, c in enumerate(m_cnts_0):
            raw_m_idx = media_raw_indices[m_i]
            raw_item = images[raw_m_idx] if isinstance(images, (list, tuple)) else images[raw_m_idx]
            if media_mods_str[m_i] == "video" and isinstance(raw_item, torch.Tensor) and raw_item.ndim >= 4 and int(raw_item.shape[0]) > 0:
                n_frm = int(raw_item.shape[0])
                has_trail_nl = c > n_frm and (bool(is_nl_cpu[c_off + c - 1]) or (c - 1) % n_frm == 0)
                eff_c = (c - 1) if has_trail_nl else c
                if eff_c > 0 and eff_c % n_frm == 0:
                    tpf = eff_c // n_frm
                    chunk_list_0.extend([f_i for f_i in range(n_frm) for _ in range(tpf)] + ([n_frm - 1] * (c - eff_c)))
                    per_vid = tuple([tpf] * (n_frm - 1) + [tpf + (c - eff_c)])
                else:
                    f_ids = [(t_i * n_frm) // max(1, c) for t_i in range(c)]
                    chunk_list_0.extend(f_ids)
                    per_vid = tuple(sum(1 for x in f_ids if x == f_i) for f_i in range(n_frm))
                frm_tok_cnts.extend(per_vid)
                vid_frm_tok_cnts.append(per_vid)
            else:
                chunk_list_0.extend([0] * c)
                crop_tok_cnts.append(c)
            c_off += c
        p_chunk = torch.tensor(chunk_list_0, dtype=torch.int64, device=dev)  # check_public: allow-cold-sync
        req_state.media_geometry = MediaGeometry(
            frame_token_counts=tuple(frm_tok_cnts),
            video_frame_token_counts=tuple(vid_frm_tok_cnts),
            crop_token_counts=tuple(crop_tok_cnts),
        )

        vis_tot_0 = sum(m_cnts_0[m_i] for m_i in range(total_m) if media_mods_str[m_i] != "video")
        vid_tot_0 = n_proj_0 - vis_tot_0
        vis_prot_0 = sum(m_prot_cnts[m_i] for m_i in range(total_m) if media_mods_str[m_i] != "video")
        vid_prot_0 = sum(m_prot_cnts) - vis_prot_0
        p_mod_cnts: dict[Modality, int] = {}
        p_unprot_cnts: dict[Modality, int] = {}
        if vis_tot_0 > 0 or vid_tot_0 == 0:
            p_mod_cnts[Modality.VISION] = vis_tot_0
            p_unprot_cnts[Modality.VISION] = max(0, vis_tot_0 - vis_prot_0)
        if vid_tot_0 > 0:
            p_mod_cnts[Modality.VIDEO] = vid_tot_0
            p_unprot_cnts[Modality.VIDEO] = max(0, vid_tot_0 - vid_prot_0)

        req_state.register_domain(
            ModalityMap(
                domain="projector", version=0, layout="packed_1d", batch_size=bsz, seq_len=None,
                sample_id=p_sample, media_id=p_media, chunk_id=p_chunk,
                modality=p_mod, valid_mask=torch.ones(n_proj_0, dtype=torch.bool, device=dev),
                protected=prot_proj, native_coords=torch.arange(n_proj_0, dtype=torch.int64, device=dev).unsqueeze(0),
                mass=torch.ones(n_proj_0, dtype=torch.float32, device=dev),
                host_valid_count=n_proj_0, host_protected_count=sum(m_prot_cnts),
                host_modality_counts=p_mod_cnts, host_unprotected_modality_counts=p_unprot_cnts,
                host_media_counts=m_cnts_0, host_media_protected_counts=m_prot_cnts,
            )
        )
        _rt_plan = getattr(runtime, "plan", None)
        proj_sigs = (
            _rt_plan.signals_for_site("projector", req_state.phase)
            if (_rt_plan is not None and "projector" in _rt_plan.spec.sites)
            else ()
        )
        if PROJ_IN in proj_sigs:
            need_g = _rt_plan is not None and hasattr(_rt_plan, "site_needs_autograd") and _rt_plan.site_needs_autograd("projector", req_state.phase)
            req_state.signals[(("projector", 0), "projector", PROJ_IN)] = cat_feats if need_g else cat_feats.detach()
        if has_projector_hooks:
            with runtime.bind_active_request(req_state):
                cat_feats = runtime.execute_stream_site(
                    req_state=req_state, site="projector", timing="pre", call_key=("projector", 0),
                    hidden=cat_feats, domain="projector", seq_dim=0,
                )
                cat_feats = runtime.execute_stream_site(
                    req_state=req_state, site="projector", timing="post", call_key=("projector", 0),
                    hidden=cat_feats, domain="projector", seq_dim=0,
                )
        proj_end = req_state.current_map("projector")
        if proj_end.host_media_counts is None:
            if total_m == 1:
                surv_m_cnts = (int(cat_feats.shape[0]),)
            else:
                raise ConfigValidationError("Multi-media pruning at LLaVA 'projector' requires per-media `media_counts`.")
        else:
            surv_m_cnts = proj_end.host_media_counts
        comp_feats = list(torch.split(cat_feats, list(surv_m_cnts), dim=0))
        comp_mods = list(torch.split(proj_end.modality.to(dev), list(surv_m_cnts), dim=0))
        comp_meds = list(torch.split(proj_end.media_id.to(dev), list(surv_m_cnts), dim=0))
        comp_chunks = list(torch.split(proj_end.chunk_id.to(dev), list(surv_m_cnts), dim=0))
        comp_prots = list(torch.split(proj_end.protected.to(dev), list(surv_m_cnts), dim=0))
        comp_masses = list(torch.split(proj_end.mass.to(dev), list(surv_m_cnts), dim=0))
        if proj_end.version == 0:
            proj_last_intact_list = [c > 0 for c in m_cnts_0]
        else:
            p_delta = req_state.layout_graph.compose_path("projector", 0, "projector", proj_end.version)
            p_o2n_c = p_delta.old_to_new.detach().to("cpu").tolist()  # check_public: allow-cold-sync
            p_st_c = p_delta.status.detach().to("cpu").tolist()  # check_public: allow-cold-sync
            proj_last_intact_list = []
            c_acc = 0
            for c in m_cnts_0:
                proj_last_intact_list.append(
                    c > 0 and int(p_o2n_c[c_acc + c - 1]) >= 0 and int(p_st_c[c_acc + c - 1]) == int(DeltaStatus.INTACT)
                )
                c_acc += c
    else:
        surv_m_cnts = ()
        comp_feats, comp_mods, comp_meds, comp_chunks, comp_prots, comp_masses = [], [], [], [], [], []
        proj_last_intact_list = []

    embed_fn = model.get_model().embed_tokens
    max_tok_len = getattr(model.config, "tokenizer_model_max_length", None)
    sample_embeds: list[torch.Tensor] = []
    sample_lbls: list[torch.Tensor] = []
    sample_mod_t: list[torch.Tensor] = []
    sample_med_t: list[torch.Tensor] = []
    sample_chk_t: list[torch.Tensor] = []
    sample_prot_t: list[torch.Tensor] = []
    sample_mass_t: list[torch.Tensor] = []
    sample_mod_dicts: list[dict[Modality, int]] = []
    sample_unprot_dicts: list[dict[Modality, int]] = []
    sample_prot_totals: list[int] = []

    raw_l0 = int(input_ids.shape[1])
    raw_n0 = bsz * raw_l0
    raw_to_comp_local: list[list[tuple[int, int, int]]] = []  # per-row list of `(raw_col, local_s_pos, status_int)`

    m_cur = 0
    for b in range(bsz):
        v_ids, v_lbls, im_pos = row_valid_ids[b], row_valid_lbls[b], row_im_positions[b]
        valid_cols = [c_i for c_i, mv in enumerate(mask_cpu[b]) if mv]
        bounds = [-1] + im_pos + [len(v_ids)]
        txt_segs = [v_ids[bounds[i] + 1 : bounds[i + 1]] for i in range(len(bounds) - 1)]
        lbl_segs = [v_lbls[bounds[i] + 1 : bounds[i + 1]] for i in range(len(bounds) - 1)]
        flat_noim = [tok for seg in txt_segs for tok in seg]
        txt_emb_all = embed_fn(torch.tensor(flat_noim, dtype=torch.int64, device=dev)) if flat_noim else m_embeds_3d.new_empty((0, int(m_embeds_3d.shape[-1])))  # check_public: allow-cold-sync
        txt_emb_splits = list(torch.split(txt_emb_all, [len(seg) for seg in txt_segs], dim=0))

        emb_parts: list[torch.Tensor] = []
        lbl_parts: list[torch.Tensor] = []
        mod_parts: list[torch.Tensor] = []
        med_parts: list[torch.Tensor] = []
        chk_parts: list[torch.Tensor] = []
        prot_parts: list[torch.Tensor] = []
        mass_parts: list[torch.Tensor] = []
        row_map_pairs: list[tuple[int, int, int]] = []
        loc_cursor = 0

        for seg_i in range(len(txt_segs)):
            t_len = len(txt_segs[seg_i])
            seg_raw_cols = valid_cols[bounds[seg_i] + 1 : bounds[seg_i + 1]]
            for j_off, r_col in enumerate(seg_raw_cols):
                row_map_pairs.append((r_col, loc_cursor + j_off, int(DeltaStatus.INTACT)))
            loc_cursor += t_len
            emb_parts.append(txt_emb_splits[seg_i])
            lbl_parts.append(torch.tensor(lbl_segs[seg_i], dtype=torch.int64, device=dev))  # check_public: allow-cold-sync
            mod_parts.append(torch.full((t_len,), int(Modality.TEXT), dtype=torch.int8, device=dev))
            med_parts.append(torch.full((t_len,), -1, dtype=torch.int64, device=dev))
            chk_parts.append(torch.zeros(t_len, dtype=torch.int64, device=dev))
            prot_parts.append(torch.ones(t_len, dtype=torch.bool, device=dev))
            mass_parts.append(torch.ones(t_len, dtype=torch.float32, device=dev))
            if seg_i < len(im_pos):
                cf = comp_feats[m_cur].to(device=dev, dtype=txt_emb_all.dtype)
                k_m = int(cf.shape[0])
                im_raw_col = valid_cols[im_pos[seg_i]]
                if k_m > 0:
                    st_code = int(DeltaStatus.INTACT) if proj_last_intact_list[m_cur] else int(DeltaStatus.MERGED)
                    row_map_pairs.append((im_raw_col, loc_cursor + k_m - 1, st_code))
                    if media_sup_last[m_cur]:
                        p_m_cur = comp_prots[m_cur].clone()
                        p_m_cur[-1] = True
                        comp_prots[m_cur] = p_m_cur
                loc_cursor += k_m
                emb_parts.append(cf)
                lbl_parts.append(torch.full((k_m,), _IGNORE_INDEX, dtype=torch.int64, device=dev))
                mod_parts.append(comp_mods[m_cur])
                med_parts.append(comp_meds[m_cur])
                chk_parts.append(comp_chunks[m_cur])
                prot_parts.append(comp_prots[m_cur])
                mass_parts.append(comp_masses[m_cur])
                m_cur += 1

        s_emb, s_lbl = torch.cat(emb_parts, dim=0), torch.cat(lbl_parts, dim=0)
        s_mod, s_med, s_chk = torch.cat(mod_parts, dim=0), torch.cat(med_parts, dim=0), torch.cat(chk_parts, dim=0)
        s_prot, s_mass = torch.cat(prot_parts, dim=0), torch.cat(mass_parts, dim=0)
        if isinstance(max_tok_len, int) and max_tok_len > 0 and int(s_emb.shape[0]) > max_tok_len:
            s_emb, s_lbl = s_emb[:max_tok_len], s_lbl[:max_tok_len]
            s_mod, s_med, s_chk = s_mod[:max_tok_len], s_med[:max_tok_len], s_chk[:max_tok_len]
            s_prot, s_mass = s_prot[:max_tok_len], s_mass[:max_tok_len]
        raw_to_comp_local.append([(rc, lp, sc) for (rc, lp, sc) in row_map_pairs if lp < int(s_emb.shape[0])])

        if labels is not None and int(s_lbl.shape[0]) > 1:
            s_prot = s_prot.clone()
            s_prot[:-1] = s_prot[:-1] | (s_lbl[1:] != _IGNORE_INDEX)

        s_mod_cpu = s_mod.detach().to("cpu").tolist()  # check_public: allow-cold-sync
        s_prot_cpu = s_prot.detach().to("cpu").tolist()  # check_public: allow-cold-sync
        from omnispeed.core.modality import ModalityCode, modality_from_code

        md: dict[ModalityCode, int] = {Modality.TEXT: 0, Modality.VISION: 0, Modality.VIDEO: 0}
        ud: dict[ModalityCode, int] = {Modality.TEXT: 0, Modality.VISION: 0, Modality.VIDEO: 0}
        for mv, pv in zip(s_mod_cpu, s_prot_cpu):
            me = modality_from_code(int(mv))
            md[me] = md.get(me, 0) + 1
            if not pv:
                ud[me] = ud.get(me, 0) + 1
        sample_mod_dicts.append(md)
        sample_unprot_dicts.append(ud)
        sample_prot_totals.append(sum(1 for pv in s_prot_cpu if pv))
        sample_embeds.append(s_emb)
        sample_lbls.append(s_lbl)
        sample_mod_t.append(s_mod)
        sample_med_t.append(s_med)
        sample_chk_t.append(s_chk)
        sample_prot_t.append(s_prot)
        sample_mass_t.append(s_mass)

    s_lens = tuple(int(x.shape[0]) for x in sample_embeds)
    max_len = max(s_lens, default=0)
    n_grid = bsz * max_len
    h_dim = int(sample_embeds[0].shape[-1]) if sample_embeds else int(model.config.hidden_size)
    dst_slots = compute_padded_slot_indices(bsz, max_len, s_lens, cfg_pad_side, dev)

    # Register `input_ids(v0)` and `input_ids(v0) -> llm(v0)` lineage so `gather_origin_columns` / `align_to_output` work uniformly!
    raw_valid_flat = orig_attn_bool.reshape(raw_n0).to(device=dev, dtype=torch.bool)
    raw_sample_cnts = tuple(len(v) for v in row_valid_ids)
    raw_mod_flat = torch.where(
        raw_valid_flat,
        torch.where(
            input_ids.reshape(raw_n0) == _IMAGE_TOKEN_INDEX,
            torch.full((raw_n0,), int(Modality.VISION), dtype=torch.int8, device=dev),
            torch.full((raw_n0,), int(Modality.TEXT), dtype=torch.int8, device=dev),
        ),
        torch.full((raw_n0,), int(Modality.PAD), dtype=torch.int8, device=dev),
    )
    req_state.register_domain(
        ModalityMap(
            domain="input_ids", version=0, layout="padded_3d", batch_size=bsz, seq_len=raw_l0,
            sample_id=torch.arange(bsz, dtype=torch.int64, device=dev).repeat_interleave(raw_l0),
            media_id=torch.full((raw_n0,), -1, dtype=torch.int64, device=dev),
            chunk_id=torch.zeros(raw_n0, dtype=torch.int64, device=dev),
            modality=raw_mod_flat, valid_mask=raw_valid_flat, protected=raw_valid_flat,
            native_coords=torch.arange(raw_l0, dtype=torch.int64, device=dev).repeat(bsz).unsqueeze(0),
            mass=torch.where(raw_valid_flat, torch.ones(raw_n0, dtype=torch.float32, device=dev), torch.zeros(raw_n0, dtype=torch.float32, device=dev)),
            host_valid_count=sum(raw_sample_cnts), host_protected_count=sum(raw_sample_cnts),
            host_media_counts=(1,) * total_m, pad_side=cfg_pad_side,
            host_sample_valid_counts=raw_sample_cnts, host_sample_protected_counts=raw_sample_cnts,
        )
    )

    cat_s_emb = torch.cat(sample_embeds, dim=0)
    padded_embeds = cat_s_emb.new_zeros((n_grid, h_dim)).index_copy(0, dst_slots, cat_s_emb).view(bsz, max_len, h_dim)
    padded_lbls = torch.full((n_grid,), _IGNORE_INDEX, dtype=torch.int64, device=dev).index_copy(0, dst_slots, torch.cat(sample_lbls, dim=0)).view(bsz, max_len)
    valid_flat = torch.zeros(n_grid, dtype=torch.bool, device=dev).index_fill(0, dst_slots, True)
    padded_pos = torch.zeros(n_grid, dtype=torch.int64, device=dev).index_copy(0, dst_slots, torch.cat([torch.arange(ln, dtype=torch.int64, device=dev) for ln in s_lens], dim=0)).view(bsz, max_len)

    llm_mod = torch.full((n_grid,), int(Modality.PAD), dtype=torch.int8, device=dev).index_copy(0, dst_slots, torch.cat(sample_mod_t, dim=0))
    llm_med = torch.full((n_grid,), -1, dtype=torch.int64, device=dev).index_copy(0, dst_slots, torch.cat(sample_med_t, dim=0))
    llm_chk = torch.zeros(n_grid, dtype=torch.int64, device=dev).index_copy(0, dst_slots, torch.cat(sample_chk_t, dim=0))
    llm_prot = torch.zeros(n_grid, dtype=torch.bool, device=dev).index_copy(0, dst_slots, torch.cat(sample_prot_t, dim=0))
    llm_mass = torch.zeros(n_grid, dtype=torch.float32, device=dev).index_copy(0, dst_slots, torch.cat(sample_mass_t, dim=0))

    base_m_off = int(req_state.metadata.get("_stream_media_offset", 0))
    base_c_off = int(req_state.metadata.get("_stream_chunk_offset", 0))
    if base_m_off > 0:
        llm_med = torch.where(llm_med >= 0, llm_med + base_m_off, llm_med)
    if base_c_off > 0:
        llm_chk = torch.where(valid_flat, llm_chk + base_c_off, llm_chk)
    if "_stream_media_offset" in req_state.metadata:
        req_state.metadata["_step_media_added"] = int(total_m)
        v_frm_cnts = getattr(req_state.media_geometry, "video_frame_token_counts", ()) if req_state.media_geometry is not None else ()
        req_state.metadata["_step_chunks_added"] = max(1, max((len(sub) for sub in v_frm_cnts), default=1))

    all_mod_keys = tuple(dict.fromkeys([Modality.TEXT, Modality.VISION, Modality.VIDEO, *(k for d in sample_mod_dicts for k in d)]))
    tot_mod = {m: sum(d.get(m, 0) for d in sample_mod_dicts) for m in all_mod_keys}
    tot_unprot = {m: sum(d.get(m, 0) for d in sample_unprot_dicts) for m in all_mod_keys}
    if isinstance(max_tok_len, int) and max_tok_len > 0 and total_m > 0:
        med_cpu_all = torch.cat(sample_med_t, dim=0).detach().to("cpu").tolist() if sample_med_t else []  # check_public: allow-cold-sync
        eff_media_cnts: tuple[int, ...] = tuple(sum(1 for x in med_cpu_all if int(x) == m_i) for m_i in range(total_m))
    else:
        eff_media_cnts = surv_m_cnts
    req_state.register_domain(
        ModalityMap(
            domain="llm", version=0, layout="padded_3d", batch_size=bsz, seq_len=max_len,
            sample_id=torch.arange(bsz, dtype=torch.int64, device=dev).repeat_interleave(max_len),
            media_id=llm_med, chunk_id=llm_chk,
            modality=llm_mod, valid_mask=valid_flat, protected=llm_prot,
            native_coords=padded_pos.reshape(1, n_grid), mass=llm_mass,
            host_valid_count=sum(s_lens), host_protected_count=sum(sample_prot_totals),
            host_modality_counts=tot_mod, host_unprotected_modality_counts=tot_unprot,
            host_media_counts=eff_media_cnts, pad_side=cfg_pad_side,
            host_sample_valid_counts=s_lens, host_sample_protected_counts=tuple(sample_prot_totals),
            host_sample_unprotected_modality_counts=tuple(sample_unprot_dicts),
            host_sample_modality_counts=tuple(sample_mod_dicts),
        )
    )
    in_src_idx: list[int] = []
    in_comp_idx: list[int] = []
    in_st_vals: list[int] = []
    cat_base = 0
    for b in range(bsz):
        for r_col, loc_p, st_c in raw_to_comp_local[b]:
            in_src_idx.append(b * raw_l0 + r_col)
            in_comp_idx.append(cat_base + loc_p)
            in_st_vals.append(st_c)
        cat_base += s_lens[b]
    in_to_llm = torch.full((raw_n0,), -1, dtype=torch.int64, device=dev)
    in_status = torch.full((raw_n0,), int(DeltaStatus.DROPPED), dtype=torch.int8, device=dev)
    if in_src_idx:
        src_t = torch.tensor(in_src_idx, dtype=torch.int64, device=dev)  # check_public: allow-cold-sync
        cmp_t = torch.tensor(in_comp_idx, dtype=torch.int64, device=dev)  # check_public: allow-cold-sync
        st_t = torch.tensor(in_st_vals, dtype=torch.int8, device=dev)  # check_public: allow-cold-sync
        in_to_llm.scatter_(0, src_t, dst_slots.index_select(0, cmp_t))
        in_status.scatter_(0, src_t, st_t)
    req_state.layout_graph.add_edge(
        LayoutDelta(
            src_domain="input_ids", src_version=0, dst_domain="llm", dst_version=0,
            num_in=raw_n0, num_out=n_grid, old_to_new=in_to_llm, status=in_status,
        )
    )

    has_exp_pad = min(s_lens, default=0) < max_len
    out_lbls = None if labels is None else padded_lbls.to(dtype=labels.dtype)
    out_attn = (
        valid_flat.view(bsz, max_len).to(dtype=attention_mask.dtype if attention_mask is not None else torch.long)
        if (attention_mask is not None or has_exp_pad)
        else None
    )
    out_pos = None if position_ids is None else padded_pos.to(dtype=position_ids.dtype)
    return None, out_pos, out_attn, past_key_values, padded_embeds, out_lbls


def resolve_llava_step_domain_and_labels(
    req_state: RequestState,
    *,
    had_preexpanded_mm: bool,
    labels: torch.Tensor | None,
    logits_to_keep: int | torch.Tensor,
    q_valid_2d: torch.Tensor | None,
    bsz: int,
    step_q_len: int,
    dev: torch.device,
) -> tuple[str, torch.Tensor | None, torch.Tensor | None]:
    """Resolve `src_domain` (`'input_ids'` vs `'llm'`), aligned `orig_shift_labels`, and late protection on `llm(v0)`."""
    from omnispeed.backbones._qwen_mm_common import prepare_qwen_shift_labels

    has_in_dom = had_preexpanded_mm and ("input_ids", 0) in req_state.layout_graph._maps
    if not has_in_dom:
        orig_shift, sup_pred = prepare_qwen_shift_labels(
            labels, q_valid_2d, req_state=req_state, logits_to_keep=logits_to_keep, bsz=bsz, raw_q_len=step_q_len, dev=dev
        )
        return "llm", orig_shift, sup_pred

    in_map = req_state.layout_graph.get_map("input_ids", 0)
    in_len = in_map.seq_len or (in_map.num_tokens // max(1, bsz))
    use_llm_dom = (
        isinstance(logits_to_keep, torch.Tensor)
        and logits_to_keep.dtype == torch.bool
        and int(logits_to_keep.shape[-1]) == step_q_len
        and step_q_len != in_len
    ) or (
        labels is not None
        and "_llava_raw_labels" not in req_state.metadata
        and int(labels.shape[1]) == step_q_len
        and step_q_len != in_len
    )
    def _merge_late_prot_into_llm_v0(add_flat: torch.Tensor) -> None:
        if ("llm", 0) not in req_state.layout_graph._maps:
            return
        llm_v0 = req_state.layout_graph.get_map("llm", 0)
        new_prot = (llm_v0.protected.to(dev) | add_flat[: llm_v0.num_tokens]) & llm_v0.valid_mask.to(dev)
        if bool(torch.equal(new_prot, llm_v0.protected.to(dev))):  # check_public: allow-cold-sync
            return
        mod_c = llm_v0.modality.detach().to("cpu").tolist()  # check_public: allow-cold-sync
        prt_c = new_prot.detach().to("cpu").tolist()  # check_public: allow-cold-sync
        val_c = llm_v0.valid_mask.detach().to("cpu").tolist()  # check_public: allow-cold-sync
        s_len_v0 = llm_v0.seq_len or max(1, llm_v0.num_tokens // max(1, bsz))
        from omnispeed.core.modality import ModalityCode, modality_from_code

        s_unprot: list[dict[ModalityCode, int]] = []
        s_ptot: list[int] = []
        for b_i in range(bsz):
            ud_b: dict[ModalityCode, int] = {Modality.TEXT: 0, Modality.VISION: 0, Modality.VIDEO: 0}
            pt_b = 0
            for col_i in range(s_len_v0):
                idx_f = b_i * s_len_v0 + col_i
                if not val_c[idx_f]:
                    continue
                if prt_c[idx_f]:
                    pt_b += 1
                else:
                    me_b = modality_from_code(int(mod_c[idx_f]))
                    ud_b[me_b] = ud_b.get(me_b, 0) + 1
            s_unprot.append(ud_b)
            s_ptot.append(pt_b)
        u_keys = tuple(dict.fromkeys([Modality.TEXT, Modality.VISION, Modality.VIDEO, *(k for d in s_unprot for k in d)]))
        tot_u = {m: sum(d.get(m, 0) for d in s_unprot) for m in u_keys}
        req_state.layout_graph.register_map(
            replace(
                llm_v0,
                protected=new_prot,
                host_protected_count=sum(s_ptot),
                host_unprotected_modality_counts=tot_u,
                host_sample_protected_counts=tuple(s_ptot),
                host_sample_unprotected_modality_counts=tuple(s_unprot),
            )
        )

    if use_llm_dom:
        orig_shift, sup_pred = prepare_qwen_shift_labels(
            labels, q_valid_2d, req_state=req_state, logits_to_keep=logits_to_keep, bsz=bsz, raw_q_len=step_q_len, dev=dev
        )
        if sup_pred is not None:
            _merge_late_prot_into_llm_v0(sup_pred.reshape(-1).to(dev))
        return "llm", orig_shift, sup_pred

    raw_lbl = req_state.metadata.get("_llava_raw_labels") if labels is not None else None
    in_val_2d = in_map.valid_mask.to(dev).view(bsz, in_len) if in_map.has_padding else None
    orig_shift, sup_pred_in = prepare_qwen_shift_labels(
        raw_lbl, in_val_2d, req_state=req_state, logits_to_keep=logits_to_keep, bsz=bsz, raw_q_len=in_len, dev=dev
    )
    if sup_pred_in is not None and ("llm", 0) in req_state.layout_graph._maps:
        llm_v0 = req_state.layout_graph.get_map("llm", 0)
        d0 = req_state.layout_graph.compose_path("input_ids", 0, "llm", 0)
        sup_flat = sup_pred_in.reshape(-1).to(dev)
        o2n = d0.old_to_new.to(dev)
        hit = sup_flat & (o2n >= 0) & (o2n < llm_v0.num_tokens)
        if bool(hit.any().detach().cpu()):  # check_public: allow-cold-sync
            add_prot = torch.zeros(llm_v0.num_tokens + 1, dtype=torch.bool, device=dev)
            add_prot.scatter_(0, torch.where(hit, o2n, torch.full_like(o2n, llm_v0.num_tokens)), hit)
            _merge_late_prot_into_llm_v0(add_prot[: llm_v0.num_tokens])
    return "input_ids", orig_shift, None


__all__ = [
    "expand_and_register_llava_multimodal",
    "mount_siglip_vision_patches",
    "register_1d_text_llm_v0",
    "resolve_llava_step_domain_and_labels",
]
