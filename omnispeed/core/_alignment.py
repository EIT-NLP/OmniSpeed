# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Origin-coordinate output alignment (`gather_origin_columns`) and `MediaGeometry`.

Layer L1 (`omnispeed.core`): depends ONLY on Python standard library and `torch`.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch

from omnispeed.core.layout import DeltaStatus, LayoutGraph
from omnispeed.core.types import ConfigValidationError


@dataclass(frozen=True)
class MediaGeometry:
    """Unified media grid & frame/crop/custom-modality geometry exposed on `RequestContext` and `SiteContext`."""

    grid_thw: tuple[tuple[int, int, int], ...] = ()
    video_grid_thw: tuple[tuple[int, int, int], ...] = ()
    frame_token_counts: tuple[int, ...] = ()
    video_frame_token_counts: tuple[tuple[int, ...], ...] = ()
    crop_token_counts: tuple[int, ...] = ()
    audio_chunk_counts: tuple[int, ...] = ()
    extras: tuple[tuple[str, tuple[Any, ...]], ...] = ()

    def get(self, key: str, default: tuple[Any, ...] = ()) -> tuple[Any, ...]:
        """Lookup open modality/alignment metadata in `extras` (e.g. `'chunk_seconds'`, `'av_pair'`, `'pointcloud_counts'`)."""
        for k, v in self.extras:
            if k == key:
                return v
        return default


@dataclass(frozen=True, eq=False)
class OutputAlignment:
    """Result of gathering or projecting between origin `input_ids` coordinates and final `llm` layout."""

    tensor: torch.Tensor
    valid_mask: torch.Tensor
    origin_positions: torch.Tensor
    target_slots: torch.Tensor


def normalize_logits_to_keep_cold(
    logits_to_keep: int | torch.Tensor,
    *,
    bsz: int,
    orig_seq_len: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Cold-entry normalization of `int | BoolTensor | LongTensor` `logits_to_keep` into `[B, K]` origin indices."""
    if isinstance(logits_to_keep, int) and not isinstance(logits_to_keep, bool):
        if logits_to_keep <= 0:
            return None
        k = min(int(logits_to_keep), orig_seq_len)
        pos = torch.arange(orig_seq_len - k, orig_seq_len, device=device, dtype=torch.int64)[None, :].expand(bsz, -1)
        return pos, torch.ones((bsz, k), dtype=torch.bool, device=device)

    if not isinstance(logits_to_keep, torch.Tensor):
        raise ConfigValidationError(f"Unsupported logits_to_keep type: {type(logits_to_keep).__name__}")

    t = logits_to_keep.to(device=device)
    if t.dtype == torch.bool:
        if t.ndim == 1:
            if int(t.shape[0]) != orig_seq_len:
                raise ConfigValidationError(
                    f"1D boolean logits_to_keep length {int(t.shape[0])} != orig_seq_len {orig_seq_len}."
                )
            k = int(t.to(torch.int64).sum().detach().cpu())  # check_public: allow-cold-sync
            idx_1d = torch.argsort((~t).to(torch.uint8), stable=True)[:k]
            pos = idx_1d[None, :].expand(bsz, -1)
            return pos, torch.ones((bsz, k), dtype=torch.bool, device=device)
        if t.ndim == 2 and int(t.shape[0]) == bsz and int(t.shape[1]) == orig_seq_len:
            row_cnts = t.to(torch.int64).sum(dim=1)
            k_max = int(row_cnts.max().detach().cpu()) if bsz > 0 else 0  # check_public: allow-cold-sync
            pos = torch.argsort((~t).to(torch.uint8), dim=1, stable=True)[:, :k_max]
            val = torch.arange(k_max, device=device, dtype=torch.int64)[None, :] < row_cnts[:, None]
            return pos, val
        raise ConfigValidationError(f"Unsupported boolean logits_to_keep shape {tuple(t.shape)}.")

    if t.dtype not in (torch.int64, torch.int32):
        raise ConfigValidationError(f"Tensor logits_to_keep must be int64/int32 or bool, got {t.dtype}.")
    t_i64 = t.to(torch.int64)
    if t_i64.numel() > 0:
        if orig_seq_len <= 0 or not bool(((t_i64 >= -orig_seq_len) & (t_i64 < orig_seq_len)).all().detach().cpu()):  # check_public: allow-cold-sync
            raise ConfigValidationError(
                f"Integer logits_to_keep index out of bounds for orig_seq_len={orig_seq_len}."
            )
    norm_t = torch.where(t_i64 < 0, t_i64 + orig_seq_len, t_i64)
    if norm_t.ndim == 1:
        pos = norm_t[None, :].expand(bsz, -1)
        return pos, torch.ones_like(pos, dtype=torch.bool)
    if norm_t.ndim == 2 and int(norm_t.shape[0]) in (1, bsz):
        pos = norm_t.expand(bsz, -1)
        return pos, torch.ones_like(pos, dtype=torch.bool)
    raise ConfigValidationError(f"Unsupported integer logits_to_keep shape {tuple(t.shape)}.")


def gather_origin_columns(
    hidden_or_logits: torch.Tensor,
    layout_graph: LayoutGraph,
    *,
    src_domain: str,
    dst_domain: str = "llm",
    origin_positions: torch.Tensor,
    request_valid_mask: torch.Tensor | None = None,
    require_intact: bool = False,
    fill_value: float = 0.0,
    pending_checks: list[tuple[torch.Tensor, str]] | None = None,
) -> OutputAlignment:
    """Zero-sync gather of `[B, K, ...]` columns indexed in `(src_domain, 0)` from compact `[B, L_cur, ...]`."""
    dev = hidden_or_logits.device
    bsz = int(hidden_or_logits.shape[0])
    s_len = int(hidden_or_logits.shape[1])
    trail_shape = tuple(int(s) for s in hidden_or_logits.shape[2:])

    src_map = layout_graph.get_map(src_domain, 0)
    orig_len = src_map.seq_len if src_map.seq_len is not None else (src_map.num_tokens // max(1, bsz))
    pos_2d = origin_positions.to(device=dev, dtype=torch.int64)
    if pos_2d.ndim == 1:
        pos_2d = pos_2d[None, :].expand(bsz, -1)
    k_keep = int(pos_2d.shape[1])
    if k_keep == 0 or s_len == 0:
        empty = hidden_or_logits.new_full((bsz, k_keep, *trail_shape), fill_value)
        z_mask = torch.zeros((bsz, k_keep), dtype=torch.bool, device=dev)
        return OutputAlignment(empty, z_mask, pos_2d, torch.full_like(pos_2d, -1))

    in_bounds = (pos_2d >= 0) & (pos_2d < orig_len)
    row_base = torch.arange(bsz, device=dev, dtype=torch.int64)[:, None] * orig_len
    flat_orig = (row_base + pos_2d.clamp(0, max(0, orig_len - 1))).reshape(-1)

    target_ver: int | None = None
    latest_v = layout_graph.latest_version(dst_domain)
    if layout_graph.get_map(dst_domain, latest_v).num_tokens != bsz * s_len:
        for (dom_k, ver_k), cand_m in sorted(layout_graph._maps.items(), reverse=True):
            if dom_k == dst_domain and cand_m.num_tokens == bsz * s_len:
                target_ver = ver_k
                break
        if target_ver is None:
            raise ConfigValidationError(
                f"gather_origin_columns tensor flat length {bsz * s_len} does not match any {dst_domain!r} layout."
            )

    delta = layout_graph.compose_path(src_domain, 0, dst_domain, target_version=target_ver)
    o2n = delta.old_to_new.to(device=dev, dtype=torch.int64)
    mapped_flat = o2n.gather(0, flat_orig).view(bsz, k_keep)
    src_valid_raw = src_map.valid_mask.to(device=dev, dtype=torch.bool).gather(0, flat_orig).view(bsz, k_keep)
    req_mask = (
        torch.ones_like(pos_2d, dtype=torch.bool)
        if request_valid_mask is None
        else request_valid_mask.to(device=dev, dtype=torch.bool)
    )
    src_valid = in_bounds & src_valid_raw & req_mask

    if require_intact:
        st = delta.status.to(device=dev).gather(0, flat_orig).view(bsz, k_keep)
        ok = ((~req_mask) | (in_bounds & ((~src_valid_raw) | ((mapped_flat >= 0) & (st == int(DeltaStatus.INTACT)))))).all()
        msg = "Origin output column references an out-of-bounds, pruned, or merged token; protect target positions via labels, logits_to_keep, or output_scope."
        if torch.compiler.is_compiling():
            torch._assert_async(ok)
        elif ok.is_cuda and pending_checks is not None:
            pending_checks.append((ok, msg))
        elif not bool(ok):  # check_public: allow-cold-sync
            raise ConfigValidationError(msg)

    surv_mask = src_valid & (mapped_flat >= 0) & (mapped_flat < bsz * s_len)
    safe_flat = mapped_flat.clamp(0, max(0, bsz * s_len - 1)).reshape(-1)
    flat_h = hidden_or_logits.reshape(bsz * s_len, *trail_shape)
    gathered = flat_h.index_select(0, safe_flat).view(bsz, k_keep, *trail_shape)
    mask_view = surv_mask.view(bsz, k_keep, *([1] * len(trail_shape)))
    fill_t = torch.full_like(gathered, fill_value)
    aligned = torch.where(mask_view, gathered, fill_t)
    return OutputAlignment(aligned, surv_mask, pos_2d, torch.where(surv_mask, mapped_flat, torch.full_like(mapped_flat, -1)))


def project_origin_tensor_to_layout(
    origin_tensor: torch.Tensor,
    layout_graph: LayoutGraph,
    *,
    src_domain: str,
    dst_domain: str = "llm",
    dst_version: int | None = None,
    pad_value: int | float = -100,
    reduce: str = "intact_only",
) -> torch.Tensor:
    """Zero-sync projection of `[B, L0, ...]` origin tensor into compact `[B, L_cur, ...]` layout."""
    dev = origin_tensor.device
    bsz = int(origin_tensor.shape[0])
    l0 = int(origin_tensor.shape[1])
    trail = tuple(int(s) for s in origin_tensor.shape[2:])
    src_map = layout_graph.get_map(src_domain, 0)
    eff_dst_ver = layout_graph.latest_version(dst_domain) if dst_version is None else dst_version
    dst_map = layout_graph.get_map(dst_domain, eff_dst_ver)
    delta = layout_graph.compose_path(src_domain, 0, dst_domain, target_version=eff_dst_ver)
    out_b = 1 if (dst_map.layout == "packed_1d" or delta.num_out % max(1, bsz) != 0) else bsz
    if delta.num_out == 0:
        return origin_tensor.new_full((out_b, 0, *trail), pad_value)
    l_cur = delta.num_out // max(1, out_b)
    o2n = delta.old_to_new.to(device=dev, dtype=torch.int64)
    src_val_1d = src_map.valid_mask.to(device=dev, dtype=torch.bool)
    flat_in = origin_tensor.reshape(bsz * l0, *trail)

    if reduce in ("weighted_mean", "sum") and (origin_tensor.is_floating_point() or origin_tensor.dtype == torch.bool):
        valid = src_val_1d & (o2n >= 0) & (o2n < delta.num_out)
        safe_dst = torch.where(valid, o2n, torch.full_like(o2n, delta.num_out))
        mask_view = valid.view(-1, *([1] * len(trail)))
        val_f32 = torch.where(mask_view, flat_in.to(torch.float32), torch.zeros_like(flat_in, dtype=torch.float32))
        acc = torch.zeros((delta.num_out + 1, *trail), dtype=torch.float32, device=dev).index_add(0, safe_dst, val_f32)
        cnt = torch.zeros((delta.num_out + 1,), dtype=torch.float32, device=dev).index_add(
            0, safe_dst, valid.to(torch.float32)
        )
        acc_valid = acc[: delta.num_out]
        cnt_valid = cnt[: delta.num_out].view(-1, *([1] * len(trail)))
        if reduce == "weighted_mean":
            acc_valid = acc_valid / cnt_valid.clamp(min=1.0)
        filled = torch.where(cnt_valid > 0, acc_valid, torch.full_like(acc_valid, float(pad_value)))
        out = (filled >= 0.5) if origin_tensor.dtype == torch.bool else filled.to(dtype=origin_tensor.dtype)
        return out.view(out_b, l_cur, *trail)

    if reduce == "first" and delta.rep_old is not None:
        rep = delta.rep_old.to(device=dev, dtype=torch.int64)
        valid_r = (rep >= 0) & (rep < bsz * l0)
        safe_r = rep.clamp(0, max(0, bsz * l0 - 1))
        valid_r = valid_r & src_val_1d.gather(0, safe_r) & dst_map.valid_mask.to(device=dev, dtype=torch.bool)
        gathered = flat_in.index_select(0, safe_r)
        r_mask = valid_r.view(-1, *([1] * len(trail)))
        return torch.where(r_mask, gathered, torch.full_like(gathered, pad_value)).view(out_b, l_cur, *trail)

    intact = src_val_1d & (delta.status.to(device=dev) == int(DeltaStatus.INTACT)) & (o2n >= 0) & (o2n < delta.num_out)
    safe_dst = torch.where(intact, o2n, torch.full_like(o2n, delta.num_out))
    out_buf = origin_tensor.new_full((delta.num_out + 1, *trail), pad_value)
    if not trail:
        src_vals = torch.where(intact, flat_in, torch.full_like(flat_in, pad_value))
        out_buf = out_buf.scatter(0, safe_dst, src_vals)
    else:
        idx_exp = safe_dst.view(-1, *([1] * len(trail))).expand_as(flat_in)
        mask_exp = intact.view(-1, *([1] * len(trail)))
        out_buf = out_buf.scatter(0, idx_exp, torch.where(mask_exp, flat_in, torch.full_like(flat_in, pad_value)))
    return out_buf[: delta.num_out].view(out_b, l_cur, *trail)


__all__ = [
    "MediaGeometry",
    "OutputAlignment",
    "gather_origin_columns",
    "normalize_logits_to_keep_cold",
    "project_origin_tensor_to_layout",
]
