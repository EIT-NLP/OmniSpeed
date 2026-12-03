# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""`Qwen2.5-Omni` `AudioEncoder` 2s-chunk (`merge_unit=2`) & zero-sync hot-path execution.

Layer L2 (`omnispeed.backbones`): depends ONLY on `omnispeed.core`, `omnispeed.backbones.spec`,
`torch`, and stdlib.
Eliminates all native `Qwen2_5OmniAudioEncoder` / `Thinker.get_audio_features` GPU->CPU syncs:
- Cold-entry host extraction of mel lengths, 200-mel CNN windows, post-CNN lengths, and 2s `chunk_id`s;
- Integer `index_select` unpadding instead of `padded_embed[padded_mask_after_cnn]` boolean indexing;
- Host `_omni_max_seqlen` in `Qwen2_5OmniAudioAttention` (eliminates 32x per-layer `.max()` D2H syncs);
- Orphan odd tail frame handling for `AvgPool1d(2, 2, ceil_mode=False)` + `merge_unit=2` intra-chunk pairing.

Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from functools import partial
from typing import Any, Callable

import torch
from torch import nn
from torch.nn import functional as F

from omnispeed.backbones.spec import make_static_block_skip_patches
from omnispeed.core.layout import DeltaStatus, LayoutDelta, Modality, ModalityMap
from omnispeed.core.state import RequestState
from omnispeed.core.types import ConfigValidationError, PROJ_IN, PatchSpec


@dataclass(frozen=True, eq=False)
class OmniAudioEntryMeta:
    """Cold-entry host & device metadata for `Qwen2_5OmniAudioEncoder`."""

    merge_unit: int
    total_frames: int
    total_groups: int
    audio_cnn_counts: tuple[int, ...]
    audio_group_counts: tuple[int, ...]
    audio_owner_samples: tuple[int, ...]
    num_windows: int
    max_win_mel: int
    max_cnn_pad: int
    max_win_seqlen: int
    win_mel_slices: tuple[tuple[int, int, int], ...]
    feat_lens_host: tuple[int, ...]
    feat_lens_dev: torch.Tensor
    unpad_cnn_idx: torch.Tensor
    cu_win_init: torch.Tensor
    frame_win_id_init: torch.Tensor
    frame_audio_id_local: torch.Tensor
    frame_sample_id: torch.Tensor
    frame_media_id: torch.Tensor
    frame_chunk_id: torch.Tensor
    grp_media_id_local: torch.Tensor
    grp_local_offset: torch.Tensor
    grp_span_id: torch.Tensor
    grp_span_offset: torch.Tensor
    max_chunks_per_media: int
    audio_chunk_counts: tuple[int, ...] = ()
    audio_chunk_media_ids: tuple[int, ...] = ()
    media_id_offset: int = 0


@dataclass
class _OmniAudioLoopState:
    num_windows: int
    num_audios: int
    init_max_seqlen: int = 100
    cur_ver: int = 0
    cur_cu: torch.Tensor = field(default=None)  # type: ignore[assignment]
    cur_win_id: torch.Tensor = field(default=None)  # type: ignore[assignment]
    cur_aud_id: torch.Tensor = field(default=None)  # type: ignore[assignment]
    cur_max_seqlen: int = 0
    cur_audio_cnn_counts: tuple[int, ...] = ()
    layer_in_maps: dict[int, ModalityMap] = field(default_factory=dict)
    body_snapshots: dict[tuple[int, int, int], tuple[torch.Tensor, torch.Tensor, int]] = field(default_factory=dict)


def extract_host_audio_feature_lengths(
    feature_attention_mask: torch.Tensor | None,
    audio_feature_lengths: torch.Tensor | None,
) -> tuple[int, ...]:
    """Extract per-audio mel lengths once on host at cold request entry."""
    if feature_attention_mask is not None:
        raw = feature_attention_mask.sum(dim=-1).detach().to("cpu").tolist()  # check_public: allow-cold-sync
        return tuple(int(x) for x in raw)
    if audio_feature_lengths is not None:
        raw = audio_feature_lengths.detach().to("cpu").tolist()  # check_public: allow-cold-sync
        return tuple(int(x) for x in raw)
    return ()


def prepare_omni_audio_meta(
    audio_tower: nn.Module,
    feat_lens_host: tuple[int, ...],
    dev: torch.device,
    *,
    sample_aud_tok_counts: tuple[int, ...] | None = None,
    media_id_offset: int = 0,
    tokens_per_chunk: int = 50,
    drop_odd_tail_in_tower: bool = False,
) -> OmniAudioEntryMeta:
    """Precompute 200-mel CNN windows, `AvgPool1d(2, 2)` pairs, and 2s `chunk_id` spans at cold entry."""
    merge_unit = 2
    win_mel_cap = int(getattr(audio_tower, "n_window", 100)) * 2

    audio_group_counts: list[int] = []
    audio_cnn_counts: list[int] = []
    win_mel_slices: list[tuple[int, int, int]] = []
    win_cnn_lens: list[int] = []

    for a_idx, mel_len in enumerate(feat_lens_host):
        if mel_len <= 0:
            audio_group_counts.append(0)
            audio_cnn_counts.append(0)
            continue
        after_cnn_total = (mel_len - 1) // 2 + 1
        g_cnt = after_cnn_total // 2
        audio_group_counts.append(g_cnt)

        cur = 0
        a_win_cnns: list[int] = []
        while cur < mel_len:
            nxt = min(cur + win_mel_cap, mel_len)
            w_len = nxt - cur
            win_mel_slices.append((a_idx, cur, nxt))
            a_win_cnns.append((w_len - 1) // 2 + 1)
            cur = nxt
        if drop_odd_tail_in_tower and (after_cnn_total % 2 == 1) and a_win_cnns:
            a_win_cnns[-1] -= 1
        eff_a_cnn = sum(a_win_cnns)
        audio_cnn_counts.append(eff_a_cnn)
        win_cnn_lens.extend(a_win_cnns)

    m_aud = len(audio_group_counts)
    total_groups = sum(audio_group_counts)
    if sample_aud_tok_counts is not None:
        if sum(sample_aud_tok_counts) != total_groups:
            raise ConfigValidationError(
                f"Audio placeholder count {sum(sample_aud_tok_counts)} in input_ids != audio groups {total_groups}."
            )
        owners: list[int] = []
        b_cur = 0
        rem = sample_aud_tok_counts[0] if sample_aud_tok_counts else 0
        for g_a in audio_group_counts:
            while b_cur < len(sample_aud_tok_counts) and rem == 0:
                b_cur += 1
                rem = sample_aud_tok_counts[b_cur] if b_cur < len(sample_aud_tok_counts) else 0
            if g_a > rem:
                raise ConfigValidationError("Single audio item spans across multiple batch rows in input_ids.")
            owners.append(b_cur)
            rem -= g_a
        aud_owners = tuple(owners)
    else:
        aud_owners = (0,) * m_aud

    max_win_mel = max((ed - st for _, st, ed in win_mel_slices), default=0)
    max_cnn_pad = ((max_win_mel - 1) // 2 + 1) if max_win_mel > 0 else 0

    unpad_idx_list: list[int] = []
    cu_list: list[int] = [0]
    win_id_list: list[int] = []
    for w_i, w_cnn in enumerate(win_cnn_lens):
        base = w_i * max_cnn_pad
        unpad_idx_list.extend(range(base, base + w_cnn))
        cu_list.append(cu_list[-1] + w_cnn)
        win_id_list.extend([w_i] * w_cnn)

    aud_id_local_list: list[int] = []
    for a_idx, c_cnt in enumerate(audio_cnn_counts):
        aud_id_local_list.extend([a_idx] * c_cnt)

    # Paired (`2 * total_groups`) metadata for `ModalityMap('audio', v0, merge_unit=2)` & `projector_audio`:
    f_sample: list[int] = []
    f_media: list[int] = []
    f_chunk: list[int] = []
    grp_m_local: list[int] = []
    grp_off: list[int] = []
    grp_chunks_per_a: list[int] = []
    for a_idx, g_a in enumerate(audio_group_counts):
        own_b = aud_owners[a_idx]
        m_glob = media_id_offset + a_idx
        n_ch = ((g_a + tokens_per_chunk - 1) // tokens_per_chunk) if g_a > 0 else 1
        grp_chunks_per_a.append(n_ch)
        f_sample.extend([own_b] * (g_a * merge_unit))
        f_media.extend([m_glob] * (g_a * merge_unit))
        grp_m_local.extend([a_idx] * g_a)
        grp_off.extend(range(g_a))
        for j in range(g_a):
            c_id = j // tokens_per_chunk
            f_chunk.extend([c_id, c_id])

    max_chunks = max(grp_chunks_per_a, default=1)
    span_id_list: list[int] = []
    span_off_list: list[int] = []
    for a_idx, g_a in enumerate(audio_group_counts):
        for j in range(g_a):
            c_id = j // tokens_per_chunk
            span_id_list.append(a_idx * max_chunks + c_id)
            span_off_list.append(j % tokens_per_chunk)

    aud_chunk_cnts: list[int] = []
    aud_chunk_mids: list[int] = []
    for a_idx, g_a in enumerate(audio_group_counts):
        for st_c in range(0, g_a, max(1, tokens_per_chunk)):
            aud_chunk_cnts.append(min(max(1, tokens_per_chunk), g_a - st_c) * merge_unit)
            aud_chunk_mids.append(a_idx)

    return OmniAudioEntryMeta(
        merge_unit=merge_unit,
        total_frames=len(unpad_idx_list),
        total_groups=total_groups,
        audio_cnn_counts=tuple(audio_cnn_counts),
        audio_group_counts=tuple(audio_group_counts),
        audio_owner_samples=aud_owners,
        num_windows=len(win_cnn_lens),
        max_win_mel=max_win_mel,
        max_cnn_pad=max_cnn_pad,
        max_win_seqlen=max(win_cnn_lens, default=0),
        win_mel_slices=tuple(win_mel_slices),
        feat_lens_host=feat_lens_host,
        feat_lens_dev=torch.tensor(list(feat_lens_host), dtype=torch.int64, device=dev),  # check_public: allow-cold-sync
        unpad_cnn_idx=torch.tensor(unpad_idx_list, dtype=torch.int64, device=dev),  # check_public: allow-cold-sync
        cu_win_init=torch.tensor(cu_list, dtype=torch.int32, device=dev),  # check_public: allow-cold-sync
        frame_win_id_init=torch.tensor(win_id_list, dtype=torch.int64, device=dev),  # check_public: allow-cold-sync
        frame_audio_id_local=torch.tensor(aud_id_local_list, dtype=torch.int64, device=dev),  # check_public: allow-cold-sync
        frame_sample_id=torch.tensor(f_sample, dtype=torch.int64, device=dev),  # check_public: allow-cold-sync
        frame_media_id=torch.tensor(f_media, dtype=torch.int64, device=dev),  # check_public: allow-cold-sync
        frame_chunk_id=torch.tensor(f_chunk, dtype=torch.int64, device=dev),  # check_public: allow-cold-sync
        grp_media_id_local=torch.tensor(grp_m_local, dtype=torch.int64, device=dev),  # check_public: allow-cold-sync
        grp_local_offset=torch.tensor(grp_off, dtype=torch.int64, device=dev),  # check_public: allow-cold-sync
        grp_span_id=torch.tensor(span_id_list, dtype=torch.int64, device=dev),  # check_public: allow-cold-sync
        grp_span_offset=torch.tensor(span_off_list, dtype=torch.int64, device=dev),  # check_public: allow-cold-sync
        max_chunks_per_media=max_chunks,
        audio_chunk_counts=tuple(aud_chunk_cnts),
        audio_chunk_media_ids=tuple(aud_chunk_mids),
        media_id_offset=int(media_id_offset),
    )


def make_omni_audio_attn_patches(
    audio_tower: nn.Module,
    *,
    runtime: Any,
    eager_attn_fn: Callable[..., Any],
    all_attn_fns: Any,
) -> list[PatchSpec]:
    """Patch `Qwen2_5OmniAudioAttention.forward` so host `_omni_max_seqlen` eliminates `.max()` D2H syncs."""
    patches: list[PatchSpec] = []
    for idx, layer in enumerate(audio_tower.layers):
        attn_mod = layer.self_attn

        def _make_patch(orig_fn: Callable[..., Any], l_i: int = idx, a_mod: nn.Module = attn_mod) -> Callable[..., Any]:
            def _patched_aud_attn(
                hidden_states: torch.Tensor,
                cu_seqlens: torch.Tensor | None = None,
                attention_mask: torch.Tensor | None = None,
                _omni_max_seqlen: int | None = None,
                **kwargs: Any,
            ) -> torch.Tensor:
                if runtime.is_disabled or _omni_max_seqlen is None or cu_seqlens is None:
                    return orig_fn(hidden_states, cu_seqlens=cu_seqlens, attention_mask=attention_mask, **kwargs)
                kwargs.pop("_omni_req", None)
                seq_len = int(hidden_states.shape[0])
                if seq_len == 0:
                    return hidden_states
                p_pfx = f"audio.layer.{l_i}.attn"
                q_p = runtime.get_projection_or_module(f"{p_pfx}.q_proj", a_mod.q_proj)
                k_p = runtime.get_projection_or_module(f"{p_pfx}.k_proj", a_mod.k_proj)
                v_p = runtime.get_projection_or_module(f"{p_pfx}.v_proj", a_mod.v_proj)
                o_p = runtime.get_projection_or_module(f"{p_pfx}.out_proj", a_mod.out_proj)
                qf = q_p.project if hasattr(q_p, "project") else q_p
                kf = k_p.project if hasattr(k_p, "project") else k_p
                vf = v_p.project if hasattr(v_p, "project") else v_p
                of = o_p.project if hasattr(o_p, "project") else o_p

                q = qf(hidden_states).reshape(seq_len, a_mod.num_heads, -1).transpose(0, 1).unsqueeze(0)
                k = kf(hidden_states).reshape(seq_len, a_mod.num_heads, -1).transpose(0, 1).unsqueeze(0)
                v = vf(hidden_states).reshape(seq_len, a_mod.num_heads, -1).transpose(0, 1).unsqueeze(0)
                impl = getattr(a_mod.config, "_attn_implementation", "eager")
                attn_fn = eager_attn_fn if impl == "eager" else all_attn_fns[impl]
                attn_out, _ = attn_fn(
                    a_mod, q, k, v,
                    attention_mask=attention_mask,
                    scaling=a_mod.scaling,
                    dropout=0.0 if not a_mod.training else a_mod.dropout,
                    cu_seq_lens_q=cu_seqlens,
                    cu_seq_lens_k=cu_seqlens,
                    max_length_q=_omni_max_seqlen,
                    max_length_k=_omni_max_seqlen,
                    is_causal=False,
                    **kwargs,
                )
                return of(attn_out.reshape(seq_len, -1))

            return _patched_aud_attn

        patches.append(PatchSpec(owner=attn_mod, attr="forward", make_fn=_make_patch))
    return patches


def _build_audio_eager_mask(win_id: torch.Tensor, dtype: torch.dtype, dev: torch.device) -> torch.Tensor:
    n = int(win_id.shape[0])
    if n == 0:
        return torch.zeros((1, 1, 0, 0), dtype=dtype, device=dev)
    allow = win_id[:, None] == win_id[None, :]
    neg_inf = torch.full((), torch.finfo(dtype).min, dtype=dtype, device=dev)
    return torch.where(allow[None, None, :, :], torch.zeros((), dtype=dtype, device=dev), neg_inf)


def _sync_audio_loop_state(astate: _OmniAudioLoopState, req_state: RequestState, dev: torch.device) -> None:
    cur_map = req_state.current_map("audio")
    if cur_map.version == astate.cur_ver:
        return
    delta0 = req_state.layout_graph.compose_path("audio", 0, "audio", cur_map.version)
    n_k = delta0.num_out
    if n_k == 0:
        astate.cur_cu = torch.zeros(1, dtype=torch.int32, device=dev)
        astate.cur_win_id = torch.empty(0, dtype=torch.int64, device=dev)
        astate.cur_aud_id = torch.empty(0, dtype=torch.int64, device=dev)
        astate.cur_audio_cnn_counts = (0,) * astate.num_audios
        astate.cur_max_seqlen = 0
        astate.cur_ver = cur_map.version
        return
    assert delta0.rep_old is not None
    rep = delta0.rep_old.to(dev)
    win0: torch.Tensor = req_state.metadata["_omni_aud_win0"]
    aud0: torch.Tensor = req_state.metadata["_omni_aud_id0"]
    astate.cur_win_id = win0.index_select(0, rep)
    astate.cur_aud_id = aud0.index_select(0, rep)
    w_cnt = torch.zeros(astate.num_windows, dtype=torch.int32, device=dev).scatter_add_(
        0, astate.cur_win_id, torch.ones(n_k, dtype=torch.int32, device=dev)
    )
    astate.cur_cu = F.pad(w_cnt.cumsum(dim=0, dtype=torch.int32), (1, 0), value=0)
    if astate.num_audios == 1:
        astate.cur_audio_cnn_counts = (n_k,)
    elif cur_map.host_media_counts is not None and len(cur_map.host_media_counts) == astate.num_audios:
        astate.cur_audio_cnn_counts = cur_map.host_media_counts
    else:
        raise ConfigValidationError(
            "Multi-audio TokenPrune inside 'audio' requires per-media `media_counts` on TokenPrune."
        )
    astate.cur_max_seqlen = min(astate.init_max_seqlen, n_k)
    astate.cur_ver = cur_map.version


def mount_omni_audio_layers(
    audio_tower: nn.Module,
    *,
    touched_audio_layers: set[int],
    static_audio_skips: dict[int, frozenset[str]],
    plan: Any,
    runtime: Any,
) -> list[PatchSpec]:
    """Mount touched `Qwen2_5OmniAudioEncoderLayer` blocks (`Skip / Select / Merge / Restore`)."""
    patches: list[PatchSpec] = []
    is_fa2 = getattr(audio_tower.config, "_attn_implementation", "eager") == "flash_attention_2"
    for a_idx in sorted(touched_audio_layers):
        layer_mod = audio_tower.layers[a_idx]
        site_name = f"audio.layer.{a_idx}.block"
        if a_idx in static_audio_skips:
            patches.extend(
                make_static_block_skip_patches(
                    layer_mod, site_name=site_name, active_phases=static_audio_skips[a_idx],
                    plan=plan, runtime=runtime, returns_tuple=True, pop_vis_kwarg=True,
                )
            )
            continue

        pa_site = f"audio.layer.{a_idx}.post_attn"
        has_pa = pa_site in plan.spec.sites and plan.has_any_binding_at(pa_site)

        def _make_aud_blk(
            orig_fn: Callable[..., Any],
            idx: int = a_idx,
            s_name: str = site_name,
            pa_s: str = pa_site,
            do_pa: bool = has_pa,
            l_mod: nn.Module = layer_mod,
        ) -> Callable[..., Any]:
            def _patched_aud_blk(
                hidden_states: torch.Tensor,
                cu_seqlens: torch.Tensor,
                attention_mask: torch.Tensor | None = None,
                _omni_req: RequestState | None = None,
                _omni_max_seqlen: int | None = None,
                **kwargs: Any,
            ) -> tuple[torch.Tensor, ...]:
                if runtime.is_disabled or _omni_req is None:
                    return orig_fn(hidden_states, cu_seqlens=cu_seqlens, attention_mask=attention_mask, **kwargs)
                astate: _OmniAudioLoopState | None = _omni_req.metadata.get("_omni_aud_state")
                in_map_ov = astate.layer_in_maps.get(idx) if astate is not None else None

                def _run_native(h_cur: torch.Tensor, _active_idx: torch.Tensor | None = None) -> tuple[torch.Tensor, ...]:
                    in_ver = in_map_ov.version if in_map_ov is not None else _omni_req.current_map("audio").version
                    h_len = int(h_cur.shape[0])
                    if astate is not None:
                        snap_key = (idx, in_ver, h_len)
                        if snap_key in astate.body_snapshots:
                            cu_eff, win_eff, ms_eff = astate.body_snapshots[snap_key]
                        else:
                            _sync_audio_loop_state(astate, _omni_req, h_cur.device)
                            cu_eff, win_eff, ms_eff = astate.cur_cu, astate.cur_win_id, astate.cur_max_seqlen
                            astate.body_snapshots[snap_key] = (cu_eff, win_eff, ms_eff)
                        mask_eff = None if is_fa2 else _build_audio_eager_mask(win_eff, h_cur.dtype, h_cur.device)
                    else:
                        cu_eff, ms_eff, mask_eff = cu_seqlens, _omni_max_seqlen, attention_mask
                        win_eff = _omni_req.metadata.get("_omni_aud_win0")
                    subs = plan.layer_signal_subscriptions("audio", idx, _omni_req.phase)
                    sig_done_key = ("_enc_sig_done", "audio", idx, in_ver, h_len)
                    need_grad = hasattr(plan, "layer_needs_autograd") and plan.layer_needs_autograd("audio", idx, _omni_req.phase)
                    if subs and win_eff is not None and (sig_done_key not in _omni_req.step_cache or need_grad):
                        with torch.set_grad_enabled(bool(need_grad and torch.is_grad_enabled())):
                            norm_a = l_mod.self_attn_layer_norm(h_cur)
                            am = l_mod.self_attn
                            qa = am.q_proj(norm_a).reshape(h_len, am.num_heads, -1)
                            ka = am.k_proj(norm_a).reshape(h_len, am.num_heads, -1)
                            va = am.v_proj(norm_a).reshape(h_len, am.num_heads, -1)
                            runtime.populate_encoder_signals(
                                _omni_req, call_key=("audio", idx), sites_and_signals=subs,
                                q_rot=qa, k_rot=ka, v=va, seg_id=win_eff, scaling=float(am.scaling),
                                retain_grad=bool(need_grad),
                            )
                            _omni_req.step_cache[sig_done_key] = True
                    if do_pa:
                        a_res = l_mod.self_attn(
                            l_mod.self_attn_layer_norm(h_cur),
                            cu_seqlens=cu_eff, attention_mask=mask_eff, _omni_max_seqlen=ms_eff, **kwargs,
                        )
                        a_delta = a_res[0] if isinstance(a_res, tuple) else a_res
                        h_mid = h_cur + a_delta
                        h_mid = runtime.execute_stream_site(
                            req_state=_omni_req, site=pa_s, timing="post", call_key=("audio", idx),
                            hidden=h_mid, domain="audio", seq_dim=0,
                        )
                        ffn_in = l_mod.final_layer_norm(h_mid)
                        ffn_out = l_mod.fc2(l_mod.activation_fn(l_mod.fc1(ffn_in)))
                        return (h_mid + ffn_out,)
                    return orig_fn(
                        h_cur, cu_seqlens=cu_eff, attention_mask=mask_eff, _omni_max_seqlen=ms_eff, **kwargs
                    )

                with runtime.bind_active_request(_omni_req):
                    return runtime.execute_block_site(
                        req_state=_omni_req, site=s_name, call_key=("audio", idx),
                        hidden_states=hidden_states, domain="audio",
                        run_native=_run_native, run_keep_kv=None,
                        output_attentions=False, seq_dim=0, returns_tuple=True,
                        in_map_override=in_map_ov,
                    )

            return _patched_aud_blk

        patches.append(PatchSpec(owner=layer_mod, attr="forward", make_fn=_make_aud_blk))
    return patches


def encode_omni_audio_tower(
    *,
    audio_tower: nn.Module,
    input_features: torch.Tensor,
    meta: OmniAudioEntryMeta,
    aud_mrope_groups: torch.Tensor,
    req_state: RequestState,
    runtime: Any,
    touched_audio_layers: set[int],
    has_audio_token_prune: bool,
    has_projector_audio_hooks: bool,
    batch_size: int,
    aud_grp_prot: torch.Tensor | None = None,
    host_aud_prot_groups: int = 0,
    media_prot_groups: tuple[int, ...] | None = None,
) -> tuple[torch.Tensor, ModalityMap]:
    """Run `Qwen2_5OmniAudioEncoder` (`conv1/2 -> layers -> avg_pooler(2,2) -> ln_post -> proj`) with 0 syncs."""
    dev = input_features.device
    t_dtype = audio_tower.conv1.weight.dtype
    g0 = meta.total_groups
    mu = meta.merge_unit

    if meta.num_windows == 0 or g0 == 0:
        out_dim = int(audio_tower.proj.out_features)
        empty_h = torch.empty((0, out_dim), dtype=t_dtype, device=dev)
        empty_m = ModalityMap(
            domain="projector_audio", version=0, layout="packed_1d", batch_size=batch_size, seq_len=None,
            sample_id=torch.empty(0, dtype=torch.int64, device=dev),
            media_id=torch.empty(0, dtype=torch.int64, device=dev),
            chunk_id=torch.empty(0, dtype=torch.int64, device=dev),
            modality=torch.empty(0, dtype=torch.int8, device=dev),
            valid_mask=torch.empty(0, dtype=torch.bool, device=dev),
            protected=torch.empty(0, dtype=torch.bool, device=dev),
            native_coords=torch.empty((3, 0), dtype=torch.int64, device=dev),
            mass=torch.empty(0, dtype=torch.float32, device=dev),
            host_valid_count=0, host_protected_count=0,
            host_modality_counts={Modality.AUDIO: 0}, host_unprotected_modality_counts={Modality.AUDIO: 0},
            host_media_counts=meta.audio_group_counts,
        )
        req_state.register_domain(empty_m)
        return empty_h, empty_m

    # Normalize `input_features` to per-audio mel slices without boolean indexing:
    if input_features.ndim == 3:
        mel_per_aud = [input_features[a, :, :ln] for a, ln in enumerate(meta.feat_lens_host)]
        mel_bins = int(input_features.shape[1])
    else:
        mel_per_aud = list(input_features.split(list(meta.feat_lens_host), dim=-1))
        mel_bins = int(input_features.shape[0])

    padded_feat = torch.zeros((meta.num_windows, mel_bins, meta.max_win_mel), dtype=t_dtype, device=dev)
    padded_mask = torch.zeros((meta.num_windows, 1, meta.max_win_mel), dtype=t_dtype, device=dev)
    for w_i, (a_idx, st, ed) in enumerate(meta.win_mel_slices):
        w_len = ed - st
        padded_feat[w_i, :, :w_len] = mel_per_aud[a_idx][:, st:ed].to(device=dev, dtype=t_dtype)
        padded_mask[w_i, 0, :w_len] = 1.0

    padded_embed = F.gelu(audio_tower.conv1(padded_feat)) * padded_mask
    padded_embed = F.gelu(audio_tower.conv2(padded_embed)).transpose(1, 2)
    pos_slice = audio_tower.positional_embedding.positional_embedding[: int(padded_embed.shape[1]), :].unsqueeze(0)
    padded_embed = padded_embed + pos_slice.to(device=dev, dtype=padded_embed.dtype)

    hidden_states = padded_embed.reshape(-1, int(padded_embed.shape[-1])).index_select(0, meta.unpad_cnn_idx)

    p0_paired = g0 * mu
    has_odd_tail = (not has_audio_token_prune) and (meta.total_frames > p0_paired)
    if not has_odd_tail:
        f_prot = aud_grp_prot.repeat_interleave(mu) if aud_grp_prot is not None else torch.zeros(p0_paired, dtype=torch.bool, device=dev)
        host_f_prot = host_aud_prot_groups * mu
        f_media_cnts = tuple(c * mu for c in meta.audio_group_counts)
        f_media_prot = tuple(c * mu for c in media_prot_groups) if media_prot_groups is not None else None
        req_state.register_domain(
            ModalityMap(
                domain="audio", version=0, layout="packed_1d", batch_size=batch_size, seq_len=None,
                sample_id=meta.frame_sample_id, media_id=meta.frame_media_id, chunk_id=meta.frame_chunk_id,
                modality=torch.full((p0_paired,), int(Modality.AUDIO), dtype=torch.int8, device=dev),
                valid_mask=torch.ones(p0_paired, dtype=torch.bool, device=dev), protected=f_prot,
                native_coords=aud_mrope_groups.repeat_interleave(mu, dim=1),
                mass=torch.ones(p0_paired, dtype=torch.float32, device=dev),
                merge_unit=mu,
                merge_group_id=torch.arange(g0, dtype=torch.int64, device=dev).repeat_interleave(mu),
                host_valid_count=p0_paired, host_protected_count=host_f_prot,
                host_modality_counts={Modality.AUDIO: p0_paired},
                host_unprotected_modality_counts={Modality.AUDIO: max(0, p0_paired - host_f_prot)},
                host_media_counts=f_media_cnts, host_media_protected_counts=f_media_prot,
                host_chunk_counts=meta.audio_chunk_counts if sum(meta.audio_chunk_counts) == p0_paired else None,
                host_chunk_media_ids=(
                    meta.audio_chunk_media_ids
                    if (sum(meta.audio_chunk_counts) == p0_paired and len(meta.audio_chunk_media_ids) == len(meta.audio_chunk_counts))
                    else None
                ),
            )
        )
    else:
        p0_raw = meta.total_frames
        pair_prot = aud_grp_prot.repeat_interleave(mu) if aud_grp_prot is not None else torch.zeros(p0_paired, dtype=torch.bool, device=dev)
        pair_coords = aud_mrope_groups.repeat_interleave(mu, dim=1)
        raw_sid, raw_mid, raw_cid, raw_prot, raw_coords = [], [], [], [], []
        odd_tails = 0
        p_off = 0
        raw_chunk_cnts: list[int] = []
        raw_chunk_mids: list[int] = []
        raw_chunk_prots: list[int] = []
        chunk_idx_cursor = 0
        for a_i, (c_n, g_n) in enumerate(zip(meta.audio_cnn_counts, meta.audio_group_counts)):
            p_n = g_n * mu
            raw_sid.append(meta.frame_sample_id[p_off : p_off + p_n])
            raw_mid.append(meta.frame_media_id[p_off : p_off + p_n])
            raw_cid.append(meta.frame_chunk_id[p_off : p_off + p_n])
            raw_prot.append(pair_prot[p_off : p_off + p_n])
            raw_coords.append(pair_coords[:, p_off : p_off + p_n])
            a_chunks: list[int] = []
            acc_p = 0
            while chunk_idx_cursor < len(meta.audio_chunk_counts) and acc_p < p_n:
                cc = meta.audio_chunk_counts[chunk_idx_cursor]
                a_chunks.append(cc)
                acc_p += cc
                chunk_idx_cursor += 1
            if c_n > p_n:
                odd_tails += c_n - p_n
                tail_n = c_n - p_n
                raw_sid.append(torch.full((tail_n,), meta.audio_owner_samples[a_i], dtype=torch.int64, device=dev))
                raw_mid.append(meta.frame_media_id[p_off + p_n - 1 : p_off + p_n].expand(tail_n) if p_n > 0 else torch.full((tail_n,), meta.media_id_offset + a_i, dtype=torch.int64, device=dev))
                raw_cid.append(meta.frame_chunk_id[p_off + p_n - 1 : p_off + p_n].expand(tail_n) if p_n > 0 else torch.zeros(tail_n, dtype=torch.int64, device=dev))
                raw_prot.append(torch.ones((tail_n,), dtype=torch.bool, device=dev))
                raw_coords.append(pair_coords[:, p_off + p_n - 1 : p_off + p_n].expand(3, tail_n) if p_n > 0 else torch.zeros((3, tail_n), dtype=torch.int64, device=dev))
                if a_chunks:
                    a_chunks[-1] += tail_n
                    for ci_k, cc in enumerate(a_chunks):
                        raw_chunk_cnts.append(cc)
                        raw_chunk_mids.append(a_i)
                        raw_chunk_prots.append(tail_n if ci_k == len(a_chunks) - 1 else 0)
                else:
                    raw_chunk_cnts.append(tail_n)
                    raw_chunk_mids.append(a_i)
                    raw_chunk_prots.append(tail_n)
            else:
                for cc in a_chunks:
                    raw_chunk_cnts.append(cc)
                    raw_chunk_mids.append(a_i)
                    raw_chunk_prots.append(0)
            p_off += p_n
        host_raw_prot = host_aud_prot_groups * mu + odd_tails
        has_valid_raw_chunks = sum(raw_chunk_cnts) == p0_raw
        req_state.register_domain(
            ModalityMap(
                domain="audio", version=0, layout="packed_1d", batch_size=batch_size, seq_len=None,
                sample_id=torch.cat(raw_sid), media_id=torch.cat(raw_mid), chunk_id=torch.cat(raw_cid),
                modality=torch.full((p0_raw,), int(Modality.AUDIO), dtype=torch.int8, device=dev),
                valid_mask=torch.ones(p0_raw, dtype=torch.bool, device=dev), protected=torch.cat(raw_prot),
                native_coords=torch.cat(raw_coords, dim=1),
                mass=torch.ones(p0_raw, dtype=torch.float32, device=dev),
                merge_unit=1,
                host_valid_count=p0_raw, host_protected_count=host_raw_prot,
                host_modality_counts={Modality.AUDIO: p0_raw},
                host_unprotected_modality_counts={Modality.AUDIO: max(0, p0_raw - host_raw_prot)},
                host_media_counts=meta.audio_cnn_counts,
                host_chunk_counts=tuple(raw_chunk_cnts) if has_valid_raw_chunks else None,
                host_chunk_media_ids=tuple(raw_chunk_mids) if has_valid_raw_chunks else None,
                host_chunk_protected_counts=tuple(raw_chunk_prots) if (has_valid_raw_chunks and host_aud_prot_groups == 0) else None,
            )
        )

    is_fa2 = getattr(audio_tower.config, "_attn_implementation", "eager") == "flash_attention_2"
    init_mask = None if is_fa2 else _build_audio_eager_mask(meta.frame_win_id_init, hidden_states.dtype, dev)
    cur_audio_cnn_counts = meta.audio_cnn_counts

    req_state.metadata["_omni_aud_win0"] = meta.frame_win_id_init
    if not touched_audio_layers:
        for layer in audio_tower.layers:
            if getattr(audio_tower, "gradient_checkpointing", False) and audio_tower.training:
                hidden_states = audio_tower._gradient_checkpointing_func(
                    partial(layer.__call__, _omni_max_seqlen=meta.max_win_seqlen),
                    hidden_states, meta.cu_win_init, init_mask,
                )[0]
            else:
                hidden_states = layer(
                    hidden_states, cu_seqlens=meta.cu_win_init, attention_mask=init_mask,
                    _omni_max_seqlen=meta.max_win_seqlen,
                )[0]
    else:
        astate: _OmniAudioLoopState | None = None
        if has_audio_token_prune:
            astate = _OmniAudioLoopState(
                num_windows=meta.num_windows, num_audios=len(meta.audio_cnn_counts),
                init_max_seqlen=meta.max_win_seqlen,
                cur_ver=0, cur_cu=meta.cu_win_init, cur_win_id=meta.frame_win_id_init,
                cur_aud_id=meta.frame_audio_id_local, cur_max_seqlen=meta.max_win_seqlen,
                cur_audio_cnn_counts=meta.audio_cnn_counts,
            )
            req_state.metadata["_omni_aud_state"] = astate
            req_state.metadata["_omni_aud_win0"] = meta.frame_win_id_init
            req_state.metadata["_omni_aud_id0"] = meta.frame_audio_id_local
        try:
            for l_i, layer in enumerate(audio_tower.layers):
                if astate is not None:
                    _sync_audio_loop_state(astate, req_state, dev)
                    astate.layer_in_maps[l_i] = req_state.current_map("audio")
                    cu_now, ms_now = astate.cur_cu, astate.cur_max_seqlen
                    m_now = None if is_fa2 else _build_audio_eager_mask(astate.cur_win_id, hidden_states.dtype, dev)
                else:
                    cu_now, ms_now, m_now = meta.cu_win_init, meta.max_win_seqlen, init_mask
                extra = {"_omni_req": req_state, "_omni_max_seqlen": ms_now} if l_i in touched_audio_layers else {"_omni_max_seqlen": ms_now}
                if getattr(audio_tower, "gradient_checkpointing", False) and audio_tower.training:
                    hidden_states = audio_tower._gradient_checkpointing_func(
                        partial(layer.__call__, **extra), hidden_states, cu_now, m_now
                    )[0]
                else:
                    hidden_states = layer(hidden_states, cu_seqlens=cu_now, attention_mask=m_now, **extra)[0]
            if astate is not None:
                _sync_audio_loop_state(astate, req_state, dev)
                cur_audio_cnn_counts = astate.cur_audio_cnn_counts
        finally:
            if not torch.is_grad_enabled():
                req_state.metadata.pop("_omni_aud_state", None)

    # Pool each audio item separately via `avg_pooler(2, 2) -> ln_post -> proj` (never cross-pooling across audios!):
    aud_end = req_state.current_map("audio")
    if not has_odd_tail:
        for a_i, c_a in enumerate(cur_audio_cnn_counts):
            if c_a % mu != 0:
                raise ConfigValidationError(
                    f"Post-AudioEncoder audio item {a_i} count {c_a} is not divisible by merge_unit={mu} "
                    f"(per-audio counts={cur_audio_cnn_counts})."
                )
    splits = hidden_states.split(list(cur_audio_cnn_counts), dim=0)
    pooled_list: list[torch.Tensor] = []
    for each_s in splits:
        if int(each_s.shape[0]) >= 2:
            pooled = audio_tower.avg_pooler(each_s.transpose(0, 1)).transpose(0, 1)
            pooled = audio_tower.ln_post(pooled)
            pooled_list.append(pooled)
    pooled_cat = torch.cat(pooled_list, dim=0) if pooled_list else hidden_states.new_zeros((0, int(hidden_states.shape[-1])))

    if not has_odd_tail:
        p1 = int(aud_end.num_tokens)
        if p1 % mu != 0:
            raise ConfigValidationError(f"Post-AudioEncoder paired count {p1} is not divisible by merge_unit={mu}.")
        k1 = p1 // mu
        proj_prot_0 = (aud_end.host_protected_count or 0) // mu
        proj_m_cnts = tuple(c // mu for c in aud_end.host_media_counts) if aud_end.host_media_counts is not None else None
        proj_m_prot = tuple(c // mu for c in aud_end.host_media_protected_counts) if aud_end.host_media_protected_counts is not None else None
        req_state.register_domain(
            ModalityMap(
                domain="projector_audio", version=0, layout="packed_1d", batch_size=batch_size, seq_len=None,
                sample_id=aud_end.sample_id[::mu], media_id=aud_end.media_id[::mu], chunk_id=aud_end.chunk_id[::mu],
                modality=aud_end.modality[::mu], valid_mask=aud_end.valid_mask[::mu],
                protected=aud_end.protected.view(k1, mu).any(dim=1) if k1 > 0 else aud_end.protected[:0],
                native_coords=aud_end.native_coords[:, ::mu],
                mass=aud_end.mass.view(k1, mu).sum(dim=1) if k1 > 0 else aud_end.mass[:0],
                host_valid_count=k1, host_protected_count=proj_prot_0,
                host_modality_counts={Modality.AUDIO: k1},
                host_unprotected_modality_counts={Modality.AUDIO: max(0, k1 - proj_prot_0)},
                host_media_counts=proj_m_cnts, host_media_protected_counts=proj_m_prot,
            )
        )
        req_state.layout_graph.add_edge(
            LayoutDelta.from_old_to_new(
                src_domain="audio", src_version=aud_end.version, dst_domain="projector_audio", dst_version=0,
                num_in=p1, num_out=k1,
                old_to_new=torch.arange(k1, dtype=torch.int64, device=dev).repeat_interleave(mu),
                forced_status=torch.full((p1,), int(DeltaStatus.MERGED), dtype=torch.int8, device=dev),
                rep_old=torch.arange(0, p1, mu, dtype=torch.int64, device=dev),
            )
        )
    else:
        p1 = int(aud_end.num_tokens)
        k1 = g0
        g_prot = aud_grp_prot if aud_grp_prot is not None else torch.zeros(k1, dtype=torch.bool, device=dev)
        req_state.register_domain(
            ModalityMap(
                domain="projector_audio", version=0, layout="packed_1d", batch_size=batch_size, seq_len=None,
                sample_id=meta.frame_sample_id[::mu], media_id=meta.frame_media_id[::mu], chunk_id=meta.frame_chunk_id[::mu],
                modality=torch.full((k1,), int(Modality.AUDIO), dtype=torch.int8, device=dev),
                valid_mask=torch.ones(k1, dtype=torch.bool, device=dev), protected=g_prot,
                native_coords=aud_mrope_groups,
                mass=torch.full((k1,), float(mu), dtype=torch.float32, device=dev),
                host_valid_count=k1, host_protected_count=host_aud_prot_groups,
                host_modality_counts={Modality.AUDIO: k1},
                host_unprotected_modality_counts={Modality.AUDIO: max(0, k1 - host_aud_prot_groups)},
                host_media_counts=meta.audio_group_counts, host_media_protected_counts=media_prot_groups,
            )
        )
        o2n_parts, st_parts, rep_parts = [], [], []
        r_cur, k_cur = 0, 0
        for c_n, g_n in zip(meta.audio_cnn_counts, meta.audio_group_counts):
            p_n = g_n * mu
            o2n_parts.append(torch.arange(k_cur, k_cur + g_n, dtype=torch.int64, device=dev).repeat_interleave(mu))
            st_parts.append(torch.full((p_n,), int(DeltaStatus.MERGED), dtype=torch.int8, device=dev))
            rep_parts.append(torch.arange(r_cur, r_cur + p_n, mu, dtype=torch.int64, device=dev))
            if c_n > p_n:
                o2n_parts.append(torch.full((c_n - p_n,), -1, dtype=torch.int64, device=dev))
                st_parts.append(torch.full((c_n - p_n,), int(DeltaStatus.DROPPED), dtype=torch.int8, device=dev))
            r_cur += c_n
            k_cur += g_n
        req_state.layout_graph.add_edge(
            LayoutDelta.from_old_to_new(
                src_domain="audio", src_version=aud_end.version, dst_domain="projector_audio", dst_version=0,
                num_in=p1, num_out=k1,
                old_to_new=torch.cat(o2n_parts),
                forced_status=torch.cat(st_parts),
                rep_old=torch.cat(rep_parts) if rep_parts else torch.empty(0, dtype=torch.int64, device=dev),
            )
        )

    proj_aud_sigs = runtime.plan.signals_for_site("projector_audio", req_state.phase) if "projector_audio" in runtime.plan.spec.sites else ()
    if PROJ_IN in proj_aud_sigs:
        need_g = hasattr(runtime.plan, "site_needs_autograd") and runtime.plan.site_needs_autograd("projector_audio", req_state.phase)
        req_state.signals[(("projector_audio", 0), "projector_audio", PROJ_IN)] = pooled_cat if need_g else pooled_cat.detach()
    if has_projector_audio_hooks:
        pooled_cat = runtime.execute_stream_site(
            req_state=req_state, site="projector_audio", timing="pre", call_key=("projector_audio", 0),
            hidden=pooled_cat, domain="projector_audio", seq_dim=0,
        )
        proj_h = audio_tower.proj(pooled_cat)
        proj_h = runtime.execute_stream_site(
            req_state=req_state, site="projector_audio", timing="post", call_key=("projector_audio", 0),
            hidden=proj_h, domain="projector_audio", seq_dim=0,
        )
    else:
        proj_h = audio_tower.proj(pooled_cat)

    return proj_h, req_state.current_map("projector_audio")


def build_interleaved_video_spans(
    orig_vid_slots: torch.Tensor,
    grp_media_local: torch.Tensor,
    merge_unit: int,
    dev: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
    """Derive 2s interleaved `(media_id, chunk_id)` spans from contiguous `<|VIDEO|>` runs in `input_ids`."""
    slots_cpu = [int(x) for x in orig_vid_slots.detach().to("cpu").tolist()]  # check_public: allow-cold-sync
    m_cpu = [int(x) for x in grp_media_local.detach().to("cpu").tolist()]  # check_public: allow-cold-sync
    chunk_ids: list[int] = []
    span_offs: list[int] = []
    c_cur, off_cur, max_c = 0, 0, 0
    for idx, (s_pos, m_loc) in enumerate(zip(slots_cpu, m_cpu)):
        if idx == 0 or m_loc != m_cpu[idx - 1]:
            c_cur, off_cur = 0, 0
        elif s_pos != slots_cpu[idx - 1] + 1:
            c_cur += 1
            off_cur = 0
        else:
            off_cur += 1
        chunk_ids.append(c_cur)
        span_offs.append(off_cur)
        if c_cur > max_c:
            max_c = c_cur
    max_chunks = max_c + 1
    span_ids = [m_loc * max_chunks + c_id for m_loc, c_id in zip(m_cpu, chunk_ids)]
    patch_chunk = torch.tensor(chunk_ids, dtype=torch.int64, device=dev).repeat_interleave(merge_unit)  # check_public: allow-cold-sync
    return (
        patch_chunk,
        torch.tensor(span_ids, dtype=torch.int64, device=dev),  # check_public: allow-cold-sync
        torch.tensor(span_offs, dtype=torch.int64, device=dev),  # check_public: allow-cold-sync
        max_chunks,
    )


def compute_span_chunk_counts(span_ids: torch.Tensor, merge_unit: int = 1) -> tuple[int, ...]:
    """Compute host run-length chunk counts from cold-entry `grp_span_id` (0 hot-path syncs)."""
    if int(span_ids.numel()) == 0:
        return ()
    s_cpu = [int(x) for x in span_ids.detach().to("cpu").tolist()]  # check_public: allow-cold-sync
    out: list[int] = []
    cur_v, cur_n = s_cpu[0], 0
    for v in s_cpu:
        if v == cur_v:
            cur_n += 1
        else:
            out.append(cur_n * merge_unit)
            cur_v, cur_n = v, 1
    out.append(cur_n * merge_unit)
    return tuple(out)


def compute_span_chunk_media_ids(span_ids: torch.Tensor, max_chunks: int) -> tuple[int, ...]:
    """Compute host media index per run-length chunk from cold-entry `grp_span_id`."""
    if int(span_ids.numel()) == 0:
        return ()
    mc = max(1, int(max_chunks))
    s_cpu = [int(x) for x in span_ids.detach().to("cpu").tolist()]  # check_public: allow-cold-sync
    out: list[int] = []
    cur_v = s_cpu[0]
    for v in s_cpu:
        if v != cur_v:
            out.append(cur_v // mc)
            cur_v = v
    out.append(cur_v // mc)
    return tuple(out)


__all__ = [
    "OmniAudioEntryMeta",
    "build_interleaved_video_spans",
    "compute_span_chunk_counts",
    "compute_span_chunk_media_ids",
    "encode_omni_audio_tower",
    "extract_host_audio_feature_lengths",
    "make_omni_audio_attn_patches",
    "mount_omni_audio_layers",
    "prepare_omni_audio_meta",
]
