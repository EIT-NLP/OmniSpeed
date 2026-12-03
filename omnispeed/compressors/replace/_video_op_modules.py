# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Prepared-site operator modules and zero-sync math kernels for Slice M5.3b video ops.

Layer L3 (`omnispeed.compressors`): depends ONLY on `omnispeed.core`,
`omnispeed.compressors.*`, `torch`, and Python stdlib.
Provenance: Clean-room implementations for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

import math
from typing import Any, Literal

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from omnispeed.compressors.functional import (
    carrier_update_share,
    core_neuron_select,
    dynamic_token_route_mask,
    patch_recompute_or_reuse,
)
from omnispeed.compressors.ops import _call_proj
from omnispeed.core.layout import ModalityMap
from omnispeed.core.modality import NamedScope, resolve_target_modalities
from omnispeed.core.types import ConfigValidationError, OpExecutionCount


class _StateBox:
    """Opaque handle carrying per-request/session state dict through `Replace.params`."""

    __slots__ = ("data",)

    def __init__(self, data: dict[Any, Any]) -> None:
        self.data = data

    def __repr__(self) -> str:
        return "<_StateBox>"


def _unwrap_block_out(raw: Any) -> Tensor:
    return raw[0] if isinstance(raw, tuple) else raw


def _wrap_block_out(h: Tensor, ctx: Any) -> Any:
    if ctx.returns_tuple:
        return (h, None) if ctx.output_attentions else (h,)
    return h


def _update_kv_cache(
    pkv: Any, k: Tensor, v: Tensor, layer_idx: int, *, is_replay: bool, scratch: dict[Any, Any] | None = None
) -> tuple[Tensor, Tensor]:
    """Update or read KV cache without duplicate writes or broken autograd under replay."""
    if pkv is None:
        return k, v
    q_len = int(k.shape[2])
    pref_key = ("_kv_prefix", layer_idx)
    if is_replay:
        if scratch is not None and pref_key in scratch:
            old_k, old_v = scratch[pref_key]
            return torch.cat((old_k, k), dim=2), torch.cat((old_v, v), dim=2)
        return k, v
    if hasattr(pkv, "update"):
        k_out, v_out = pkv.update(k, v, layer_idx)
        if getattr(pkv, "mode", None) == "static" and hasattr(pkv, "layer_length"):
            used = int(pkv.layer_length(layer_idx))
            k_out, v_out = k_out[:, :, :used, :], v_out[:, :, :used, :]
        if scratch is not None:
            pref_len = max(0, int(k_out.shape[2]) - q_len)
            is_static = getattr(pkv, "mode", None) == "static"
            pk, pv = k_out[:, :, :pref_len, :], v_out[:, :, :pref_len, :]
            scratch[pref_key] = (pk.clone(), pv.clone()) if is_static else (pk, pv)
        return k_out, v_out
    prev = pkv[layer_idx]
    if scratch is not None:
        scratch[pref_key] = (prev[0], prev[1]) if prev is not None else (k[:, :, :0, :], v[:, :, :0, :])
    if prev is not None:
        k = torch.cat((prev[0], k), dim=2)
        v = torch.cat((prev[1], v), dim=2)
    pkv[layer_idx] = (k, v)
    return k, v


def _resolve_kv_valid(ctx: Any, bsz: int, q_len: int, kv_total: int, dev: torch.device) -> Tensor:
    """Return `[B, kv_total]` bool valid mask incorporating historical `LayeredCache` padding."""
    past_len = max(0, kv_total - q_len)
    k_val_cur = ctx.mmap.valid_mask.to(device=dev, dtype=torch.bool).reshape(bsz, q_len)
    if past_len <= 0:
        return k_val_cur[:, :kv_total]
    pkv = ctx.past_key_values
    if pkv is not None and hasattr(pkv, "get_kv_valid_mask"):
        cached = pkv.get_kv_valid_mask(ctx.layer_idx)
        if cached is not None:
            return torch.cat((cached[:, :past_len].to(device=dev, dtype=torch.bool), k_val_cur), dim=1)
    return torch.cat((torch.ones((bsz, past_len), dtype=torch.bool, device=dev), k_val_cur), dim=1)


def _resolve_base_mask_bias(
    base_mask: Tensor | None, allow: Tensor, bsz: int, q_len: int, kv_total: int, active_idx: Tensor | None = None
) -> tuple[Tensor, Tensor | None]:
    """Intersect `[B, 1|H, q_act, kv_total]` `allow` mask with 2D/4D `base_causal_mask` and keep finite float bias."""
    if base_mask is None:
        return allow, None
    bm = base_mask.to(device=allow.device)
    if bm.ndim == 2:
        # 2D masks follow HF 0/1 padding mask semantics (bool / int / float).
        return allow & bm[:, :kv_total].bool()[:, None, None, :], None
    if bm.ndim == 4:
        bm = bm[..., -q_len:, :kv_total]
        if bm.shape[0] == 1 and bsz > 1:
            bm = bm.expand(bsz, -1, -1, -1)
        if active_idx is not None and bm.shape[2] > 1:
            bm = bm.gather(2, active_idx[:, None, :, None].expand(-1, bm.shape[1], -1, bm.shape[-1]))
        if bm.dtype == torch.bool:
            return allow & bm, None
        ok = bm > (torch.finfo(bm.dtype).min * 0.5)
        return allow & ok, torch.where(ok, bm.float(), 0.0)
    raise ConfigValidationError(f"Unsupported base_causal_mask rank={bm.ndim} (expected 2 or 4).")


def _apply_output_gate(ctx_bshd: Tensor, gate_bshd: Tensor | None, gate_kind: str) -> Tensor:
    if gate_bshd is None or gate_kind == "none":
        return ctx_bshd
    if gate_kind == "sigmoid":
        return ctx_bshd * torch.sigmoid(gate_bshd)
    if gate_kind == "silu":
        return ctx_bshd * F.silu(gate_bshd)
    raise ConfigValidationError(f"Unsupported attn_output_gate={gate_kind!r}.")


def _safe_masked_attn(
    q: Tensor, k: Tensor, v: Tensor, *, scaling: float, allow_mask: Tensor,
    add_bias: Tensor | None = None, return_probs: bool = False,
) -> Tensor | tuple[Tensor, Tensor]:
    """Zero-sync FP32 masked attention safe on all-False query rows (exact 0, finite grad)."""
    scores = torch.matmul(q.float(), k.float().transpose(-1, -2)) * scaling
    if add_bias is not None:
        scores = scores + add_bias
    scores = scores.masked_fill(~allow_mask, float("-inf"))
    has_key = allow_mask.any(dim=-1, keepdim=True)
    probs = torch.softmax(torch.where(has_key, scores, 0.0), dim=-1) * has_key.to(torch.float32)
    out = torch.matmul(probs.to(v.dtype), v)
    return (out, probs) if return_probs else out


def _target_mask_2d(
    mmap: ModalityMap, token_scope: NamedScope, bsz: int, seq_len: int, dev: torch.device
) -> tuple[Tensor, Tensor, tuple[Any, ...] | None]:
    """Return `(valid_2d, target_2d, tgt_mods)` for `[B, L]` with zero GPU->CPU sync."""
    valid = mmap.valid_mask.to(device=dev, dtype=torch.bool).reshape(bsz, seq_len)
    tgt_mods = resolve_target_modalities(token_scope)
    if tgt_mods is None:
        return valid, valid, None
    mod = mmap.modality.to(device=dev).reshape(bsz, seq_len)
    is_tgt = torch.zeros_like(valid)
    for m in tgt_mods:
        is_tgt = is_tgt | (mod == int(m))
    return valid, valid & is_tgt, tgt_mods


def _deterministic_signed_proj(x: Tensor, proj_dim: int = 32) -> Tensor:
    """Deterministic zero-parameter Rademacher signed projection `[..., D] -> [..., d_p]` in FP32."""
    d_in = int(x.shape[-1])
    d_p = min(max(1, int(proj_dim)), d_in)
    dev = x.device
    row = torch.arange(1, d_in + 1, device=dev, dtype=torch.int64)[:, None]
    col = torch.arange(1, d_p + 1, device=dev, dtype=torch.int64)[None, :]
    h = (row * 0x9E3779B1) ^ (col * 0x85EBCA77) ^ ((row + col * 31) * 0xC2B2AE35)
    h = (h ^ (h >> 16)) * 0x45D9F3B
    bits = ((h ^ (h >> 16)) >> 7) & 1
    proj = (bits.to(torch.float32) * 2.0 - 1.0) * (1.0 / math.sqrt(float(d_in)))
    return torch.matmul(x.float(), proj)


def _positional_features(pos: Tensor, seq_len: int, dim: int = 8) -> Tensor:
    """Unit-norm Fourier positional features `[..., dim]` for ComputeOnce Eq. 3."""
    half = max(1, dim // 2)
    denom = float(max(1, seq_len))
    freqs = (2.0 ** torch.arange(half, device=pos.device, dtype=torch.float32)) * math.pi
    ang = (pos.float().unsqueeze(-1) / denom) * freqs
    return F.normalize(torch.cat((torch.cos(ang), torch.sin(ang)), dim=-1), dim=-1)


# =============================================================================
# 1. STC Block Operator (`patch_recompute_or_reuse` + `run_native_subset`)
# =============================================================================


class _STCBlockOperator(nn.Module):
    """ViT / Encoder block `PreparedSiteOperator` performing causal patch recompute-or-reuse."""

    def __init__(
        self, *, recompute_ratio: float, min_recompute: int, num_frames: int | None, token_scope: NamedScope = "video"
    ) -> None:
        super().__init__()
        self.recompute_ratio = float(recompute_ratio)
        self.min_recompute = int(min_recompute)
        self.num_frames = int(num_frames) if num_frames is not None else None
        self.token_scope = token_scope

    def _infer_frame_geometry(
        self, mmap: ModalityMap, hidden: Tensor, seq_dim: int, num_frames_hint: int | None
    ) -> tuple[int, int, int]:
        """Return `(batch_count, num_frames_per_sample, patches_per_frame)` without sync."""
        is_3d = hidden.ndim == 3 and seq_dim == 1
        bsz = int(hidden.shape[0]) if is_3d else max(1, int(mmap.batch_size))
        seq_len = int(hidden.shape[seq_dim])
        if not is_3d and seq_len % bsz != 0:
            bsz = 1
        per_sample = seq_len if is_3d else (seq_len // bsz)
        hc = mmap.host_chunk_counts
        if hc is not None and len(hc) >= 2 and sum(hc) == mmap.num_tokens and len(hc) % bsz == 0:
            t_per = len(hc) // bsz
            p0 = int(hc[0])
            if t_per >= 2 and p0 > 0 and all(int(c) == p0 for c in hc) and t_per * p0 == per_sample:
                return bsz, t_per, p0
        if num_frames_hint is not None and num_frames_hint >= 2 and per_sample % int(num_frames_hint) == 0:
            return bsz, int(num_frames_hint), per_sample // int(num_frames_hint)
        return bsz, 1, per_sample

    def _resolve_store(self, ctx: Any) -> tuple[dict[Any, Any], dict[Any, Any]]:
        box = dict(ctx.action.params).get("state_box")
        store = box.data.setdefault("stc_stream_cache", {}) if isinstance(box, _StateBox) else ctx.scratch.setdefault("stc_stream_cache", {})
        # Replay snapshot stays in single-step `ctx.scratch` (zero O(T*L) memory leak).
        return store, ctx.scratch.setdefault("stc_replay_snap", {})

    @staticmethod
    def _media_sig(mmap: ModalityMap, n_frames: int, bsz: int) -> tuple[Any, tuple[int, ...] | str | None]:
        cm = mmap.host_chunk_media_ids
        if cm is not None and len(cm) == bsz * n_frames:
            if n_frames == 1:
                return tuple(int(x) for x in cm), None
            first = tuple(int(cm[t]) for t in range(n_frames))
            same = all(tuple(int(cm[b * n_frames + t]) for t in range(n_frames)) == first for b in range(bsz))
            return tuple(int(x) for x in cm[-bsz:]), (first if same else "hetero")
        hmc = mmap.host_media_counts
        return (tuple(sorted(int(k) for k in hmc.keys())), None) if hmc is not None else (None, None)

    def forward_site(self, hidden_states: Tensor, ctx: Any) -> Any:
        params = dict(ctx.action.params)
        ratio, min_rec, nf_hint = float(params.get("recompute_ratio", self.recompute_ratio)), int(params.get("min_recompute", self.min_recompute)), params.get("num_frames", self.num_frames)
        mmap, seq_dim, dev = ctx.mmap, int(ctx.seq_dim), hidden_states.device
        is_3d, width = (hidden_states.ndim == 3 and seq_dim == 1), int(hidden_states.shape[-1])
        total_tokens = int(hidden_states.numel() // max(1, width))
        if total_tokens == 0:
            return _wrap_block_out(hidden_states, ctx)
        tgt_mods = resolve_target_modalities(self.token_scope)
        if tgt_mods is not None:
            n_tgt = mmap.count(tgt_mods)
            if n_tgt is not None and (int(n_tgt) == 0 or int(n_tgt) < total_tokens):
                return ctx.run_native(hidden_states, None)

        bsz, n_frames, p_size = self._infer_frame_geometry(mmap, hidden_states, seq_dim, nf_hint)
        per_sample = n_frames * p_size
        _, tgt_all, _ = _target_mask_2d(mmap, self.token_scope, bsz, per_sample, dev)
        store, replay_map = self._resolve_store(ctx)
        media_sig, frame_mids = self._media_sig(mmap, n_frames, bsz)
        if frame_mids == "hetero":
            return ctx.run_native(hidden_states, None)
        cache_key, snap_key = (ctx.site, media_sig, bsz, p_size, width), (ctx.call_key, ctx.site)
        prev_pair = replay_map[snap_key] if (ctx.is_replay and snap_key in replay_map) else store.get(cache_key)
        if not ctx.is_replay:
            replay_map[snap_key] = prev_pair

        cur_prev_in = cur_prev_out = None
        if isinstance(prev_pair, tuple) and len(prev_pair) == 2 and all(isinstance(t, Tensor) and t.shape == (bsz, p_size, width) for t in prev_pair):
            cur_prev_in, cur_prev_out = prev_pair[0].to(device=dev, dtype=hidden_states.dtype), prev_pair[1].to(device=dev, dtype=hidden_states.dtype)

        k_keep = 0 if ratio <= 0.0 else min(p_size, max(min(p_size, min_rec), int(round(p_size * ratio))))
        h_b, total_active, frame_outs = hidden_states.reshape(bsz, per_sample, width), 0, []

        def _full_frame(x_t: Tensor, f_start: int, f_end: int) -> Tensor:
            nonlocal total_active
            total_active += bsz * p_size
            if n_frames == 1:
                return _unwrap_block_out(ctx.run_native(hidden_states, None)).reshape(bsz, p_size, width)
            if bsz == 1:
                return _unwrap_block_out(ctx.run_native_subset(x_t if is_3d else x_t[0], torch.arange(f_start, f_end, dtype=torch.int64, device=dev))).reshape(1, p_size, width)
            b_off = torch.arange(bsz, dtype=torch.int64, device=dev)[:, None] * per_sample
            g_idx = (b_off + torch.arange(f_start, f_end, dtype=torch.int64, device=dev)[None, :]).reshape(-1)
            return _unwrap_block_out(ctx.run_native_subset(x_t if is_3d else x_t.reshape(-1, width), g_idx)).reshape(bsz, p_size, width)

        for t in range(n_frames):
            if frame_mids is not None and t > 0 and frame_mids[t] != frame_mids[t - 1]:
                cur_prev_in = cur_prev_out = None
            f_start, f_end = t * p_size, (t + 1) * p_size
            x_t, v_t = h_b[:, f_start:f_end, :], tgt_all[:, f_start:f_end]
            if cur_prev_in is None or cur_prev_out is None or (bsz > 1 and k_keep >= p_size):
                out_t = _full_frame(x_t, f_start, f_end)
                cur_prev_in, cur_prev_out = x_t, out_t
            elif bsz == 1:
                def _recompute_single(x_sub: Tensor, local_idx: Tensor, _off: int = f_start) -> Tensor:
                    nonlocal total_active
                    g_idx = local_idx.to(device=dev, dtype=torch.int64) + _off
                    total_active += int(g_idx.shape[0])
                    if g_idx.shape[0] == per_sample and _off == 0 and n_frames == 1:
                        return _unwrap_block_out(ctx.run_native(hidden_states, None)).reshape(-1, width)
                    return _unwrap_block_out(ctx.run_native_subset(x_sub.unsqueeze(0) if is_3d else x_sub, g_idx)).reshape(-1, width)

                out_2d, rec_idx = patch_recompute_or_reuse(x_t[0], cur_prev_in[0], cur_prev_out[0], keep_count=k_keep, recompute_fn=_recompute_single, valid_mask=v_t[0])
                out_t = out_2d.unsqueeze(0)
                if rec_idx.numel() > 0:
                    ri = rec_idx[None, :, None].expand(1, -1, width)
                    cur_prev_in = cur_prev_in.scatter(1, ri, x_t.gather(1, ri))
                cur_prev_out = out_t
            elif k_keep <= 0:
                out_t = cur_prev_out
            else:
                score = torch.nan_to_num((x_t.float() - cur_prev_in.float()).square().mean(dim=-1))
                _, local_idx = dynamic_token_route_mask(score, k_keep, valid_mask=v_t)
                li_exp = local_idx[..., None].expand(-1, -1, width)
                x_sub = x_t.gather(1, li_exp)
                b_off = torch.arange(bsz, dtype=torch.int64, device=dev)[:, None] * per_sample
                updates = _unwrap_block_out(ctx.run_native_subset(x_sub if is_3d else x_sub.reshape(-1, width), (b_off + f_start + local_idx).reshape(-1))).reshape(bsz, k_keep, width)
                out_t = cur_prev_out.scatter(1, li_exp, updates.to(cur_prev_out.dtype))
                cur_prev_in, cur_prev_out = cur_prev_in.scatter(1, li_exp, x_sub.to(cur_prev_in.dtype)), out_t
                total_active += bsz * k_keep
            frame_outs.append(out_t)

        full_b = frame_outs[0] if len(frame_outs) == 1 else torch.cat(frame_outs, dim=1)
        if not ctx.is_replay and cur_prev_in is not None and cur_prev_out is not None:
            store[cache_key] = (cur_prev_in.detach(), cur_prev_out.detach())
        ctx.report_op_count(OpExecutionCount(f"stc_block:{ctx.site}", "ref" if ctx.prefer_ref else "accel", total_tokens, total_tokens, total_active))
        return _wrap_block_out(full_b.reshape_as(hidden_states), ctx)


# =============================================================================
# 2. ComputeOnce Attn & FFN Operators (Eq. 2 - Eq. 4)
# =============================================================================


def _select_causal_carriers(v_counts: tuple[int, ...], v_max: int, k_c: int, dev: torch.device) -> Tensor:
    """Strictly causal position-deterministic carrier ranks `[B, k_c]` (always starts at rank 0, zero sync)."""
    slots = torch.arange(k_c, device=dev, dtype=torch.int64)
    denom = max(1, k_c)
    hi = max(0, v_max - 1)
    rows = [(slots * max(1, int(c)) // denom).clamp(0, hi) for c in v_counts]
    return torch.stack(rows, dim=0).sort(dim=-1).values


def _build_compute_once_plan(
    hidden: Tensor,
    mmap: ModalityMap,
    token_scope: NamedScope,
    ratio: float,
    *,
    op_kind: Literal["attn", "ffn"],
    proj_dim: int,
    lambda_pos: float,
    window_m: int,
    state_dict: dict[Any, Any],
    is_replay: bool,
) -> dict[str, Any] | None:
    """Build or reuse carrier indices & receiver assignments (Eq. 3 / Eq. 4) with zero sync."""
    bsz, seq_len, _ = hidden.shape
    dev = hidden.device
    if seq_len <= 1 or ratio >= 1.0:
        return None
    if mmap.host_media_counts is not None and len(mmap.host_media_counts) > 1:
        return None
    valid_2d, vis_2d, tgt_mods = _target_mask_2d(mmap, token_scope, bsz, seq_len, dev)
    if tgt_mods is None:
        v_counts = tuple(mmap.host_sample_valid_counts) if mmap.host_sample_valid_counts is not None else (seq_len,) * bsz
    else:
        v_list: list[int] = []
        for b in range(bsz):
            c_b = mmap.count(tgt_mods, sample=b)
            if c_b is None and bsz == 1:
                c_b = mmap.count(tgt_mods)
            if c_b is None:
                return None
            v_list.append(int(c_b))
        v_counts = tuple(v_list)
    v_max = max(v_counts) if v_counts else 0
    if v_max <= 1:
        return None
    k_c = min(v_max, max(1, int(round(v_max * float(ratio)))))
    if k_c >= v_max:
        return None

    if mmap.host_sample_valid_counts is not None:
        sv_counts = mmap.host_sample_valid_counts
    elif bsz == 1 and mmap.host_valid_count is not None:
        sv_counts = (int(mmap.host_valid_count),)
    else:
        sv_counts = (seq_len,) * bsz
    q_act = min(seq_len, max(max(0, int(sv_counts[b]) - v_counts[b]) + min(v_counts[b], k_c) for b in range(bsz)))
    if q_act <= 0 or q_act >= seq_len:
        return None

    # Scope cache key by `id(mmap)` so cross-layer reuse stays within the same forward step.
    cache_key = ("compute_once_plan", op_kind, round(float(ratio), 6), mmap.version, id(mmap), bsz, seq_len)
    cached = state_dict.get(cache_key)
    if isinstance(cached, dict) and cached["carrier_seq_idx"].device == dev:
        if not is_replay:
            state_dict["reuse_hits"] = int(state_dict.get("reuse_hits", 0)) + 1
        return cached

    vis_pos = torch.argsort((~vis_2d).to(torch.uint8), dim=-1, stable=True)[:, :v_max]
    vis_valid = vis_2d.gather(1, vis_pos)
    vis_media = mmap.media_id.to(device=dev).reshape(bsz, seq_len).gather(1, vis_pos)
    h_vis = hidden.detach().gather(1, vis_pos[..., None].expand(-1, -1, hidden.shape[-1]))
    z_raw = _deterministic_signed_proj(h_vis, proj_dim=proj_dim)
    # Prefix-causal normalization (zero future-token mean leak) + deterministic causal carrier grid.
    z_vis = F.normalize(torch.where(vis_valid[..., None], z_raw, 0.0), dim=-1)
    c_rank = _select_causal_carriers(v_counts, v_max, k_c, dev)
    c_seq = vis_pos.gather(1, c_rank)
    c_val = vis_valid.gather(1, c_rank)
    c_media = vis_media.gather(1, c_rank)
    z_c = z_vis.gather(1, c_rank[..., None].expand(-1, -1, z_vis.shape[-1]))
    feat_sim = torch.matmul(z_vis, z_c.transpose(1, 2))
    same_media = c_media[:, None, :] == vis_media[:, :, None]
    non_future = (c_seq[:, None, :] <= vis_pos[:, :, None]) & c_val[:, None, :] & same_media

    if op_kind == "attn":
        phi_v = _positional_features(vis_pos, seq_len)
        phi_c = phi_v.gather(1, c_rank[..., None].expand(-1, -1, phi_v.shape[-1]))
        total_sim = feat_sim + float(lambda_pos) * torch.matmul(phi_v, phi_c.transpose(1, 2))
        c_ids_row = torch.arange(k_c, device=dev, dtype=torch.int64)[None, None, :]
        last_c = torch.where(non_future, c_ids_row, -1).amax(dim=-1, keepdim=True)
        in_win = non_future & (c_ids_row > last_c - max(1, int(window_m)))
        assign_logits = total_sim.masked_fill(~in_win, float("-inf"))
    else:
        in_win = non_future
        assign_logits = feat_sim.masked_fill(~in_win, float("-inf"))
    assign_idx = torch.where(in_win.any(dim=-1), assign_logits.argmax(dim=-1), torch.zeros_like(vis_pos))
    assign_idx = assign_idx.scatter(1, c_rank, torch.arange(k_c, device=dev, dtype=torch.int64)[None, :].expand(bsz, -1))

    carrier_2d = torch.zeros((bsz, seq_len + 1), dtype=torch.bool, device=dev).scatter_(
        1, torch.where(c_val, c_seq, seq_len), True
    )[:, :seq_len]
    is_active_2d = (valid_2d & (~vis_2d)) | carrier_2d
    active_idx = torch.argsort((~is_active_2d).to(torch.uint8), dim=-1, stable=True)[:, :q_act].sort(dim=-1).values
    active_valid = is_active_2d.gather(1, active_idx)
    seq_to_act = torch.full((bsz, seq_len + 1), q_act, dtype=torch.int64, device=dev).scatter_(
        1, torch.where(active_valid, active_idx, seq_len),
        torch.arange(q_act, device=dev, dtype=torch.int64)[None, :].expand(bsz, -1),
    )
    carrier_in_act = seq_to_act.gather(1, torch.where(c_val, c_seq, seq_len))

    plan = {
        "vis_pos": vis_pos.detach(), "vis_valid": vis_valid.detach(), "z_vis": z_vis.detach(),
        "carrier_vis_rank": c_rank.detach(), "carrier_seq_idx": c_seq.detach(), "carrier_valid": c_val.detach(),
        "assign_idx": assign_idx.detach(), "assign_logits": assign_logits.detach(), "in_win": in_win.detach(),
        "active_idx": active_idx.detach(), "active_valid": active_valid.detach(), "carrier_in_act": carrier_in_act.detach(),
        "q_act": q_act, "k_c": k_c,
    }
    if not is_replay:
        # Evict stale plans from earlier steps so GPU tensors never accumulate across N chunks.
        for old_k in [k for k in state_dict if isinstance(k, tuple) and len(k) == 7 and k[0] == "compute_once_plan" and k[1] == op_kind and k[4] != id(mmap)]:
            state_dict.pop(old_k, None)
        state_dict[cache_key] = plan
    return plan


def _distribute_carrier_updates(
    plan: dict[str, Any], u_act: Tensor, *, bsz: int, seq_len: int,
    soft_share: bool, top_m: int, similarity_temp: float, op_kind: Literal["attn", "ffn"],
) -> Tensor:
    """Distribute active carrier updates `u_act` (`[B, q_act, D]`) to all tokens `[B, seq_len, D]`."""
    width = int(u_act.shape[-1])
    u_pad = torch.cat((u_act, u_act.new_zeros((bsz, 1, width))), dim=1)
    delta_c = u_pad.gather(1, plan["carrier_in_act"][..., None].expand(-1, -1, width))
    vis_pos, vis_valid, c_rank, z_vis = plan["vis_pos"], plan["vis_valid"], plan["carrier_vis_rank"], plan["z_vis"]

    if soft_share:
        logits = plan["assign_logits"] / float(similarity_temp)
        in_win = plan["in_win"]
        k_eff = min(int(top_m), int(plan["k_c"])) if int(top_m) > 1 else int(plan["k_c"])
        if k_eff < int(plan["k_c"]):
            chosen = logits.topk(k_eff, dim=-1).indices
            keep_m = torch.zeros_like(in_win).scatter_(-1, chosen, True) & in_win
            logits = logits.masked_fill(~keep_m, float("-inf"))
        else:
            keep_m = in_win
        has_c = keep_m.any(dim=-1, keepdim=True)
        w = torch.softmax(torch.where(has_c, logits, 0.0), dim=-1) * has_c.to(torch.float32)
        u_vis = torch.matmul(w, delta_c.float()).to(u_act.dtype)
        c_dst = torch.where(plan["carrier_valid"], c_rank, vis_pos.shape[1])
        u_vis = torch.cat((u_vis, u_vis.new_zeros((bsz, 1, width))), dim=1).scatter(
            1, c_dst[..., None].expand(-1, -1, width), delta_c
        )[:, : vis_pos.shape[1]]
    else:
        u_vis = carrier_update_share(
            z_vis, c_rank, delta_c, bucket_ids=plan["assign_idx"],
            valid_mask=vis_valid, similarity_temp=similarity_temp, top_m=1,
        )
        u_vis = torch.where(plan["in_win"].any(dim=-1, keepdim=True), u_vis, 0.0)

    out_buf = u_act.new_zeros((bsz, seq_len + 1, width))
    out_buf = out_buf.scatter(1, torch.where(vis_valid, vis_pos, seq_len)[..., None].expand(-1, -1, width), u_vis.to(out_buf.dtype))
    out_buf = out_buf.scatter(1, torch.where(plan["active_valid"], plan["active_idx"], seq_len)[..., None].expand(-1, -1, width), u_act.to(out_buf.dtype))
    return out_buf[:, :seq_len, :]


class _ComputeOnceAttnOperator(nn.Module):
    """Attention `PreparedSiteOperator` for Compute Once, Update Many (Eq. 2 & Eq. 3)."""

    def __init__(self, *, ratio: float, token_scope: NamedScope, proj_dim: int, lambda_pos: float,
                 window_m: int, soft_share: bool, top_m: int, similarity_temp: float) -> None:
        super().__init__()
        self.ratio, self.token_scope, self.proj_dim = float(ratio), token_scope, int(proj_dim)
        self.lambda_pos, self.window_m = float(lambda_pos), int(window_m)
        self.soft_share, self.top_m, self.similarity_temp = bool(soft_share), int(top_m), float(similarity_temp)

    def forward_site(self, hidden_states: Tensor, ctx: Any) -> tuple[Tensor, Tensor | None]:
        params = dict(ctx.action.params)
        ratio = float(params.get("ratio", self.ratio))
        box = params.get("state_box")
        state_dict = box.data if isinstance(box, _StateBox) else ctx.scratch
        plan = _build_compute_once_plan(
            hidden_states, ctx.mmap, self.token_scope, ratio, op_kind="attn",
            proj_dim=self.proj_dim, lambda_pos=self.lambda_pos, window_m=self.window_m,
            state_dict=state_dict, is_replay=ctx.is_replay,
        )
        if plan is None:
            return ctx.run_native()

        bsz, q_len, width = hidden_states.shape
        dev = hidden_states.device
        num_heads, num_kv_heads, head_dim = int(ctx.num_heads), int(ctx.num_kv_heads), int(ctx.head_dim)
        gate_kind = str(ctx.extra.get("attn_output_gate", "none"))
        active_idx, q_act = plan["active_idx"], int(plan["q_act"])
        h_act = hidden_states.gather(1, active_idx[..., None].expand(-1, -1, width))

        k_raw = _call_proj(ctx.k_proj, hidden_states).view(bsz, q_len, num_kv_heads, head_dim)
        if ctx.k_norm is not None:
            k_raw = ctx.k_norm(k_raw)
        k_new = k_raw.transpose(1, 2)
        v_new = _call_proj(ctx.v_proj, hidden_states).view(bsz, q_len, num_kv_heads, head_dim).transpose(1, 2)

        q_proj_out = _call_proj(ctx.q_proj, h_act)
        if gate_kind != "none":
            q_raw, gate_act = q_proj_out.view(bsz, q_act, num_heads, 2 * head_dim).chunk(2, dim=-1)
        else:
            q_raw, gate_act = q_proj_out.view(bsz, q_act, num_heads, head_dim), None
        if ctx.q_norm is not None:
            q_raw = ctx.q_norm(q_raw)
        q_act_t = q_raw.transpose(1, 2)

        if ctx.apply_rope_fn is not None:
            if bsz == 1:
                q_act_t, k_new = ctx.apply_rope_fn(q_act_t, k_new, active_idx[0], None)
            else:
                q_buf = q_act_t.new_zeros((bsz, num_heads, q_len, head_dim)).scatter(
                    2, active_idx[:, None, :, None].expand(-1, num_heads, -1, head_dim), q_act_t
                )
                q_rot, k_new = ctx.apply_rope_fn(q_buf, k_new, None, None)
                q_act_t = q_rot.gather(2, active_idx[:, None, :, None].expand(-1, num_heads, -1, head_dim))

        k_all, v_all = (
            _update_kv_cache(ctx.past_key_values, k_new, v_new, ctx.layer_idx, is_replay=ctx.is_replay, scratch=ctx.scratch)
            if (ctx.use_cache and ctx.past_key_values is not None)
            else (k_new, v_new)
        )
        if ctx.capture_qk_cb is not None:
            q_cap = q_act_t.new_zeros((bsz, num_heads, q_len, head_dim)).scatter(
                2, active_idx[:, None, :, None].expand(-1, num_heads, -1, head_dim), q_act_t
            )
            ctx.capture_qk_cb(q_cap, k_all)

        kv_groups = max(1, num_heads // max(1, num_kv_heads))
        k_rep = k_all.repeat_interleave(kv_groups, dim=1) if kv_groups > 1 else k_all
        v_rep = v_all.repeat_interleave(kv_groups, dim=1) if kv_groups > 1 else v_all
        kv_total = int(k_rep.shape[2])
        past_len = kv_total - q_len

        k_pos = torch.arange(kv_total, device=dev, dtype=torch.int64)[None, None, None, :]
        allow = k_pos <= (past_len + active_idx)[:, None, :, None]
        k_val = _resolve_kv_valid(ctx, bsz, q_len, kv_total, dev)
        allow = allow & k_val[:, None, None, :]
        allow, add_bias = _resolve_base_mask_bias(ctx.base_causal_mask, allow, bsz, q_len, kv_total, active_idx=active_idx)

        attn_res = _safe_masked_attn(
            q_act_t, k_rep, v_rep, scaling=float(ctx.scaling), allow_mask=allow,
            add_bias=add_bias, return_probs=bool(ctx.output_attentions),
        )
        ctx_act, act_probs = attn_res if isinstance(attn_res, tuple) else (attn_res, None)
        o_in_act = _apply_output_gate(ctx_act.transpose(1, 2), gate_act, gate_kind).contiguous().view(bsz, q_act, num_heads * head_dim)
        if ctx.capture_o_in_cb is not None:
            ctx.capture_o_in_cb(_distribute_carrier_updates(
                plan, o_in_act, bsz=bsz, seq_len=q_len,
                soft_share=self.soft_share, top_m=self.top_m, similarity_temp=self.similarity_temp, op_kind="attn",
            ))

        out = _distribute_carrier_updates(
            plan, _call_proj(ctx.o_proj, o_in_act), bsz=bsz, seq_len=q_len,
            soft_share=self.soft_share, top_m=self.top_m, similarity_temp=self.similarity_temp, op_kind="attn",
        )
        out_weights = None
        if act_probs is not None:
            w_flat = _distribute_carrier_updates(
                plan, act_probs.transpose(1, 2).reshape(bsz, q_act, num_heads * kv_total),
                bsz=bsz, seq_len=q_len, soft_share=self.soft_share, top_m=self.top_m,
                similarity_temp=self.similarity_temp, op_kind="attn",
            )
            out_weights = w_flat.view(bsz, q_len, num_heads, kv_total).transpose(1, 2)
        ctx.report_op_count(OpExecutionCount(
            f"compute_once_attn:{ctx.site}", "ref" if ctx.prefer_ref else "accel", bsz * q_len, bsz * q_len, bsz * q_act
        ))
        return out, out_weights


class _ComputeOnceFFNOperator(nn.Module):
    """FFN `PreparedSiteOperator` for Compute Once, Update Many (Eq. 2 & Eq. 4)."""

    def __init__(self, *, ratio: float, token_scope: NamedScope, proj_dim: int,
                 soft_share: bool, top_m: int, similarity_temp: float) -> None:
        super().__init__()
        self.ratio, self.token_scope, self.proj_dim = float(ratio), token_scope, int(proj_dim)
        self.soft_share, self.top_m, self.similarity_temp = bool(soft_share), int(top_m), float(similarity_temp)

    def forward_site(self, hidden_states: Tensor, ctx: Any) -> Tensor:
        params = dict(ctx.action.params)
        ratio = float(params.get("ratio", self.ratio))
        box = params.get("state_box")
        state_dict = box.data if isinstance(box, _StateBox) else ctx.scratch
        is_2d = hidden_states.ndim == 2
        if is_2d and int(ctx.mmap.batch_size) > 1:
            return ctx.run_native(hidden_states)
        h_3d = hidden_states.unsqueeze(0) if is_2d else hidden_states
        plan = _build_compute_once_plan(
            h_3d, ctx.mmap, self.token_scope, ratio, op_kind="ffn",
            proj_dim=self.proj_dim, lambda_pos=0.0, window_m=1,
            state_dict=state_dict, is_replay=ctx.is_replay,
        )
        if plan is None:
            return ctx.run_native(hidden_states)

        bsz, seq_len, width = h_3d.shape
        q_act = int(plan["q_act"])
        h_act = h_3d.gather(1, plan["active_idx"][..., None].expand(-1, -1, width))
        mid_act = (
            ctx.act_fn(_call_proj(ctx.gate_proj, h_act)) * _call_proj(ctx.up_proj, h_act)
            if ctx.gate_proj is not None
            else ctx.act_fn(_call_proj(ctx.up_proj, h_act))
        )
        if ctx.want_down_in and ctx.capture_down_in_cb is not None:
            mid_full = _distribute_carrier_updates(
                plan, mid_act, bsz=bsz, seq_len=seq_len,
                soft_share=self.soft_share, top_m=self.top_m, similarity_temp=self.similarity_temp, op_kind="ffn",
            )
            ctx.capture_down_in_cb(mid_full[0] if is_2d else mid_full)

        out_3d = _distribute_carrier_updates(
            plan, _call_proj(ctx.down_proj, mid_act), bsz=bsz, seq_len=seq_len,
            soft_share=self.soft_share, top_m=self.top_m, similarity_temp=self.similarity_temp, op_kind="ffn",
        )
        ctx.report_op_count(OpExecutionCount(
            f"compute_once_ffn:{ctx.site}", "ref" if ctx.prefer_ref else "accel", bsz * seq_len, bsz * seq_len, bsz * q_act
        ))
        return out_3d[0] if is_2d else out_3d


# =============================================================================
# 3. VideoNSA 3-Branch Operator (Train-Only, Learnable Per-Head Gate)
# =============================================================================


class _VideoNSAAttnOperator(nn.Module):
    """3-branch Native Sparse Attention operator with learnable per-head branch gate."""

    def __init__(self, *, num_heads: int, head_dim: int, block_size: int, top_k_blocks: int,
                 window_size: int, token_scope: NamedScope = "all", weights_loaded: bool = False,
                 device: torch.device | None = None, dtype: torch.dtype | None = None) -> None:
        super().__init__()
        self.num_heads, self.head_dim = int(num_heads), int(head_dim)
        self.block_size, self.top_k_blocks, self.window_size = int(block_size), int(top_k_blocks), int(window_size)
        self.token_scope, self.weights_loaded = token_scope, bool(weights_loaded)
        self.branch_gate = nn.Linear(self.head_dim, 3, bias=True, device=device, dtype=dtype)
        self.head_gate_bias = nn.Parameter(torch.zeros((self.num_heads, 3), device=device, dtype=dtype))

    def forward_site(self, hidden_states: Tensor, ctx: Any) -> tuple[Tensor, Tensor | None]:
        params = dict(ctx.action.params)
        phase = str(params.get("phase", "train" if ctx.need_grad else "prefill"))
        if phase != "train" and not bool(params.get("weights_loaded", self.weights_loaded)):
            raise ConfigValidationError(
                "VideoNSAReplace is Train-Only: load trained branch-gate weights and set weights_loaded=True before inference."
            )

        bsz, q_len, _ = hidden_states.shape
        dev = hidden_states.device
        _, tgt_2d, tgt_mods = _target_mask_2d(ctx.mmap, self.token_scope, bsz, q_len, dev)
        n_tgt = ctx.mmap.count(tgt_mods) if tgt_mods is not None else bsz * q_len
        if tgt_mods is not None and n_tgt is not None and int(n_tgt) == 0:
            return ctx.run_native()

        num_heads, num_kv_heads, head_dim = int(ctx.num_heads), int(ctx.num_kv_heads), int(ctx.head_dim)
        gate_kind = str(ctx.extra.get("attn_output_gate", "none"))

        q_proj_out = _call_proj(ctx.q_proj, hidden_states)
        q_raw, out_gate = (
            q_proj_out.view(bsz, q_len, num_heads, 2 * head_dim).chunk(2, dim=-1)
            if gate_kind != "none"
            else (q_proj_out.view(bsz, q_len, num_heads, head_dim), None)
        )
        if ctx.q_norm is not None:
            q_raw = ctx.q_norm(q_raw)
        q = q_raw.transpose(1, 2)

        k_raw = _call_proj(ctx.k_proj, hidden_states).view(bsz, q_len, num_kv_heads, head_dim)
        if ctx.k_norm is not None:
            k_raw = ctx.k_norm(k_raw)
        k_new = k_raw.transpose(1, 2)
        v_new = _call_proj(ctx.v_proj, hidden_states).view(bsz, q_len, num_kv_heads, head_dim).transpose(1, 2)
        if ctx.apply_rope_fn is not None:
            q, k_new = ctx.apply_rope_fn(q, k_new, None, None)

        k_all, v_all = (
            _update_kv_cache(ctx.past_key_values, k_new, v_new, ctx.layer_idx, is_replay=ctx.is_replay, scratch=ctx.scratch)
            if (ctx.use_cache and ctx.past_key_values is not None)
            else (k_new, v_new)
        )
        if ctx.capture_qk_cb is not None:
            ctx.capture_qk_cb(q, k_all)

        kv_groups = max(1, num_heads // max(1, num_kv_heads))
        k_rep = k_all.repeat_interleave(kv_groups, dim=1) if kv_groups > 1 else k_all
        v_rep = v_all.repeat_interleave(kv_groups, dim=1) if kv_groups > 1 else v_all
        kv_total = int(k_rep.shape[2])
        past_len = kv_total - q_len
        q_pos = past_len + torch.arange(q_len, device=dev, dtype=torch.int64)
        k_valid = _resolve_kv_valid(ctx, bsz, q_len, kv_total, dev)
        base_allow = (torch.arange(kv_total, device=dev, dtype=torch.int64)[None, None, None, :] <= q_pos[None, None, :, None]) & k_valid[:, None, None, :]
        base_allow, add_bias = _resolve_base_mask_bias(ctx.base_causal_mask, base_allow, bsz, q_len, kv_total)
        base_exp = base_allow.expand(bsz, num_heads, q_len, kv_total)
        bias_exp = add_bias.expand(bsz, num_heads, q_len, kv_total) if add_bias is not None else None
        bh = bsz * num_heads

        # Branch 1: Compressed coarse-block attention (block valid only if all valid keys in block are allowed).
        blk = max(1, int(params.get("block_size", self.block_size)))
        n_blk = (kv_total + blk - 1) // blk
        pad_n = n_blk * blk - kv_total
        k_pad = F.pad(k_rep, (0, 0, 0, pad_n)) if pad_n > 0 else k_rep
        v_pad = F.pad(v_rep, (0, 0, 0, pad_n)) if pad_n > 0 else v_rep
        kv_pad_mask = F.pad(k_valid, (0, pad_n), value=False) if pad_n > 0 else k_valid
        kv_blk_m = kv_pad_mask.view(bsz, 1, 1, n_blk, blk)
        kv_w = kv_pad_mask.view(bsz, 1, n_blk, blk, 1).to(torch.float32)
        denom = kv_w.sum(dim=3).clamp_min(1.0)
        k_cmp = ((k_pad.view(bsz, num_heads, n_blk, blk, head_dim).float() * kv_w).sum(dim=3) / denom).to(k_rep.dtype)
        v_cmp = ((v_pad.view(bsz, num_heads, n_blk, blk, head_dim).float() * kv_w).sum(dim=3) / denom).to(v_rep.dtype)
        blk_end = (torch.arange(n_blk, device=dev, dtype=torch.int64) + 1) * blk - 1
        base_pad = F.pad(base_allow, (0, pad_n), value=False).view(bsz, base_allow.shape[1], q_len, n_blk, blk)
        cmp_allow = (blk_end[None, None, None, :] <= q_pos[None, None, :, None]) & kv_blk_m.any(dim=-1) & (base_pad | ~kv_blk_m).all(dim=-1)
        cmp_scores = torch.matmul(q.float(), k_cmp.float().transpose(-1, -2)) * float(ctx.scaling)
        if add_bias is not None:
            b_pad = F.pad(add_bias, (0, pad_n), value=0.0).view(bsz, add_bias.shape[1], q_len, n_blk, blk)
            kv_bf = kv_blk_m.to(torch.float32)
            cmp_scores = cmp_scores + (b_pad * kv_bf).sum(dim=-1) / kv_bf.sum(dim=-1).clamp_min(1.0)
        cmp_scores = cmp_scores.masked_fill(~cmp_allow, float("-inf"))
        cmp_has = cmp_allow.any(dim=-1, keepdim=True)
        p_cmp = torch.softmax(torch.where(cmp_has, cmp_scores, 0.0), dim=-1) * cmp_has.to(torch.float32)
        o_cmp = torch.matmul(p_cmp.to(v_cmp.dtype), v_cmp)

        # Branch 2: Selected fine-grained top-k block attention.
        k_sel = min(n_blk, max(1, int(params.get("top_k_blocks", self.top_k_blocks))))
        tie = (n_blk - torch.arange(n_blk, device=dev, dtype=torch.float32)) * 1e-12
        top_blk = (p_cmp.masked_fill(~cmp_allow, -1.0) + tie[None, None, None, :]).topk(k_sel, dim=-1).indices
        sel_idx = (top_blk.unsqueeze(-1) * blk + torch.arange(blk, device=dev, dtype=torch.int64)).reshape(bsz, num_heads, q_len, k_sel * blk)
        sel_safe = sel_idx.clamp(0, max(0, kv_total - 1))
        sel_valid = (sel_idx < kv_total) & base_exp.gather(-1, sel_safe)
        sel_flat = sel_safe.reshape(bh, q_len * k_sel * blk)
        k_sel_tok = k_rep.reshape(bh, kv_total, head_dim).gather(1, sel_flat[..., None].expand(-1, -1, head_dim)).view(bsz, num_heads, q_len, k_sel * blk, head_dim)
        v_sel_tok = v_rep.reshape(bh, kv_total, head_dim).gather(1, sel_flat[..., None].expand(-1, -1, head_dim)).view(bsz, num_heads, q_len, k_sel * blk, head_dim)
        slc_scores = (q.float().unsqueeze(-2) * k_sel_tok.float()).sum(dim=-1) * float(ctx.scaling)
        if bias_exp is not None:
            slc_scores = slc_scores + bias_exp.gather(-1, sel_safe)
        slc_scores = slc_scores.masked_fill(~sel_valid, float("-inf"))
        slc_has = sel_valid.any(dim=-1, keepdim=True)
        p_slc = torch.softmax(torch.where(slc_has, slc_scores, 0.0), dim=-1) * slc_has.to(torch.float32)
        o_slc = (p_slc.to(v_sel_tok.dtype).unsqueeze(-1) * v_sel_tok).sum(dim=-2)

        # Branch 3: Sliding local window attention (respecting base_allow + add_bias).
        w_eff = min(kv_total, max(1, int(params.get("window_size", self.window_size))))
        win_idx = q_pos[:, None] - torch.arange(w_eff - 1, -1, -1, device=dev, dtype=torch.int64)[None, :]
        win_safe = win_idx.clamp(0, max(0, kv_total - 1))
        win_valid_b = ((win_idx >= 0) & (win_idx < kv_total))[None, None, :, :] & base_exp.gather(
            -1, win_safe[None, None, :, :].expand(bsz, num_heads, -1, -1)
        )
        win_flat = win_safe.reshape(1, q_len * w_eff).expand(bh, -1)
        k_win = k_rep.reshape(bh, kv_total, head_dim).gather(1, win_flat[..., None].expand(-1, -1, head_dim)).view(bsz, num_heads, q_len, w_eff, head_dim)
        v_win = v_rep.reshape(bh, kv_total, head_dim).gather(1, win_flat[..., None].expand(-1, -1, head_dim)).view(bsz, num_heads, q_len, w_eff, head_dim)
        win_scores = (q.float().unsqueeze(-2) * k_win.float()).sum(dim=-1) * float(ctx.scaling)
        if bias_exp is not None:
            win_scores = win_scores + bias_exp.gather(-1, win_safe[None, None, :, :].expand(bsz, num_heads, -1, -1))
        win_scores = win_scores.masked_fill(~win_valid_b, float("-inf"))
        win_has = win_valid_b.any(dim=-1, keepdim=True)
        p_win = torch.softmax(torch.where(win_has, win_scores, 0.0), dim=-1) * win_has.to(torch.float32)
        o_win = (p_win.to(v_win.dtype).unsqueeze(-1) * v_win).sum(dim=-2)

        g_logits = self.branch_gate(q.to(self.branch_gate.weight.dtype)) + self.head_gate_bias[None, :, None, :].to(self.branch_gate.weight.dtype)
        gates = torch.softmax(g_logits.float(), dim=-1).to(o_win.dtype)
        ctx_out = gates[..., 0:1] * o_cmp + gates[..., 1:2] * o_slc + gates[..., 2:3] * o_win
        if tgt_mods is not None and (n_tgt is None or int(n_tgt) < bsz * q_len):
            ctx_dense = _safe_masked_attn(q, k_rep, v_rep, scaling=float(ctx.scaling), allow_mask=base_allow, add_bias=add_bias)
            ctx_out = torch.where(tgt_2d[:, None, :, None], ctx_out, ctx_dense)

        o_in = _apply_output_gate(ctx_out.transpose(1, 2), out_gate, gate_kind).contiguous().view(bsz, q_len, num_heads * head_dim)
        if ctx.capture_o_in_cb is not None:
            ctx.capture_o_in_cb(o_in)
        out = _call_proj(ctx.o_proj, o_in)
        branch_keys = n_blk + k_sel * blk + w_eff
        eff_keys = min(kv_total, branch_keys)
        act_equiv = max(1, (bsz * q_len * eff_keys + max(1, kv_total) - 1) // max(1, kv_total))
        ctx.report_op_count(OpExecutionCount(
            f"video_nsa:{ctx.site}", "ref" if ctx.prefer_ref else "accel", bsz * q_len, bsz * q_len, act_equiv,
            extra=(("branch_keys", branch_keys), ("kv_total", kv_total)),
        ))
        return out, None


# =============================================================================
# 4. AdaSpark Compensated Sparse FFN Operator
# =============================================================================


class _AdaSparkFFNOperator(nn.Module):
    """Norm-aware FFN sparse activation with per-sample nonzero residual compensation."""

    def __init__(self, *, keep_channel_ratio: float, norm: Literal["l2", "l1"], token_scope: NamedScope,
                 mode: Literal["calibrated", "trainable"], hidden_size: int = 0,
                 device: torch.device | None = None, dtype: torch.dtype | None = None) -> None:
        super().__init__()
        self.keep_channel_ratio, self.norm, self.token_scope, self.mode = float(keep_channel_ratio), norm, token_scope, mode
        if mode == "trainable" and hidden_size > 0:
            self.comp_scale = nn.Parameter(torch.ones((1,), device=device, dtype=dtype))
            self.comp_proj = nn.Linear(hidden_size, hidden_size, bias=False, device=device, dtype=dtype)
            nn.init.zeros_(self.comp_proj.weight)
        else:
            self.register_parameter("comp_scale", None)
            self.comp_proj = None

    @staticmethod
    def _project_disabled_mean(down_proj: Any, mu_dis: Tensor, disabled_ch: Tensor, inter_size: int) -> Tensor:
        """LoRA-safe bias-free `W_down[:, disabled_ch] @ mu_dis` for `[1, D_dis]`."""
        full_mu = mu_dis.new_zeros((1, inter_size)).scatter(1, disabled_ch[None, :], mu_dis)
        return _call_proj(down_proj, full_mu) - _call_proj(down_proj, mu_dis.new_zeros((1, inter_size)))

    def _compensate(self, down_proj: Any, h_sub: Tensor, act_sub: Tensor, out_sp: Tensor,
                    disabled_ch: Tensor, mask_1d: Tensor | None, inter_size: int) -> Tensor:
        a_dis = act_sub.index_select(-1, disabled_ch)
        if mask_1d is None:
            mu_dis = a_dis.float().mean(dim=0)
        else:
            m_f = mask_1d.to(torch.float32)[:, None]
            mu_dis = (a_dis.float() * m_f).sum(dim=0) / m_f.sum().clamp_min(1.0)
        alpha = ((a_dis.float() * mu_dis[None, :]).sum(dim=-1, keepdim=True) / (mu_dis * mu_dis).sum().clamp_min(1e-6)).to(out_sp.dtype)
        c_vec = self._project_disabled_mean(down_proj, mu_dis.unsqueeze(0).to(act_sub.dtype), disabled_ch, inter_size)
        comp = alpha * c_vec.view(1, -1).to(out_sp.dtype)
        if self.comp_scale is not None and self.comp_proj is not None:
            comp = self.comp_scale.to(out_sp.dtype) * comp + self.comp_proj(h_sub.to(self.comp_proj.weight.dtype)).to(out_sp.dtype)
        return out_sp + comp

    def _run_sample(self, h_s: Tensor, act_s: Tensor, tgt_s: Tensor, val_s: Tensor, *,
                    tgt_mods: tuple[Any, ...] | None, n_tgt_s: int | None, keep_ch_cnt: int, inter_size: int, ctx: Any) -> Tensor:
        seq_len = int(act_s.shape[0])
        sel_m = tgt_s if tgt_mods is not None else val_s
        disabled_ch, kept_ch = core_neuron_select(act_s, keep_ch_cnt, valid_mask=sel_m, norm=self.norm)
        if tgt_mods is not None and n_tgt_s is not None and 0 < n_tgt_s < seq_len:
            order = torch.argsort((~tgt_s).to(torch.uint8), stable=True)
            t_idx, o_idx = order[:n_tgt_s], order[n_tgt_s:]
            a_t, h_t = act_s.index_select(0, t_idx), h_s.index_select(0, t_idx)
            out_t = self._compensate(
                ctx.down_proj, h_t, a_t,
                _call_proj(ctx.down_proj, a_t.index_select(-1, kept_ch), in_sel=kept_ch, x_is_compact=True),
                disabled_ch, None, inter_size,
            )
            out_o = _call_proj(ctx.down_proj, act_s.index_select(0, o_idx))
            return out_o.new_empty((seq_len, out_o.shape[-1])).index_copy(0, t_idx, out_t.to(out_o.dtype)).index_copy(0, o_idx, out_o)
        out_c = self._compensate(
            ctx.down_proj, h_s, act_s,
            _call_proj(ctx.down_proj, act_s.index_select(-1, kept_ch), in_sel=kept_ch, x_is_compact=True),
            disabled_ch, sel_m, inter_size,
        )
        return torch.where(tgt_s[:, None], out_c, _call_proj(ctx.down_proj, act_s)) if tgt_mods is not None else out_c

    def forward_site(self, hidden_states: Tensor, ctx: Any) -> Tensor:
        keep_ratio = float(dict(ctx.action.params).get("keep_channel_ratio", self.keep_channel_ratio))
        inter_size = int(ctx.inter_size)
        is_2d = hidden_states.ndim == 2
        if is_2d and int(ctx.mmap.batch_size) > 1:
            return ctx.run_native(hidden_states)
        h_3d = hidden_states.unsqueeze(0) if is_2d else hidden_states
        bsz, seq_len, _ = h_3d.shape
        n_tok = bsz * seq_len
        if keep_ratio >= 1.0 or inter_size <= 1 or n_tok == 0:
            return ctx.run_native(hidden_states)
        keep_ch_cnt = min(inter_size, max(1, int(round(inter_size * keep_ratio))))
        if keep_ch_cnt >= inter_size:
            return ctx.run_native(hidden_states)

        valid_2d, tgt_2d, tgt_mods = _target_mask_2d(ctx.mmap, self.token_scope, bsz, seq_len, h_3d.device)
        n_tgt = ctx.mmap.count(tgt_mods) if tgt_mods is not None else n_tok
        if tgt_mods is not None and n_tgt is not None and int(n_tgt) == 0:
            return ctx.run_native(hidden_states)

        act_3d = (
            ctx.act_fn(_call_proj(ctx.gate_proj, h_3d)) * _call_proj(ctx.up_proj, h_3d)
            if ctx.gate_proj is not None
            else ctx.act_fn(_call_proj(ctx.up_proj, h_3d))
        )
        if ctx.want_down_in and ctx.capture_down_in_cb is not None:
            ctx.capture_down_in_cb(act_3d[0] if is_2d else act_3d)

        sample_outs = []
        for b in range(bsz):
            n_tb = (ctx.mmap.count(tgt_mods, sample=b) if bsz > 1 else n_tgt) if tgt_mods is not None else None
            if tgt_mods is not None and n_tb is not None and int(n_tb) == 0:
                sample_outs.append(_call_proj(ctx.down_proj, act_3d[b]))
            else:
                sample_outs.append(self._run_sample(
                    h_3d[b], act_3d[b], tgt_2d[b], valid_2d[b],
                    tgt_mods=tgt_mods, n_tgt_s=(int(n_tb) if n_tb is not None else None),
                    keep_ch_cnt=keep_ch_cnt, inter_size=inter_size, ctx=ctx,
                ))
        out_3d = torch.stack(sample_outs, dim=0)
        act_equiv = (
            ((n_tok - int(n_tgt)) + (int(n_tgt) * keep_ch_cnt + inter_size - 1) // inter_size)
            if (tgt_mods is not None and n_tgt is not None)
            else (n_tok * keep_ch_cnt + inter_size - 1) // inter_size
        )
        ctx.report_op_count(OpExecutionCount(
            f"adaspark_ffn:{ctx.site}", "ref" if ctx.prefer_ref else "accel", n_tok, n_tok, act_equiv
        ))
        return out_3d[0] if is_2d else out_3d


__all__ = [
    "_AdaSparkFFNOperator",
    "_ComputeOnceAttnOperator",
    "_ComputeOnceFFNOperator",
    "_STCBlockOperator",
    "_StateBox",
    "_VideoNSAAttnOperator",
]
