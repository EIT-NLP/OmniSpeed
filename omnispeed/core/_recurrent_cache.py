# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Fixed-address `RecurrentLayerState`, `CoIndexedStream`, and `LoopCacheManager`.

Layer L1 (`omnispeed.core`): depends ONLY on Python standard library and `torch`.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

from omnispeed.core._layout_ops import project_group_merge, project_group_select
from omnispeed.core.layout import LayoutDelta, Modality, ModalityMap
from omnispeed.core.modality import ModalityCode
from omnispeed.core.types import ConfigValidationError


@dataclass
class RecurrentLayerState:
    """Fixed-shape `(conv_state, recurrent_state)` container for `recurrent_conv_state` layers (`GatedDeltaNet`).

    Shapes:
    - `conv_state`: `[B, conv_dim, conv_kernel - 1]` (last `K_conv - 1` pre-conv active frames; left-zero-padded).
    - `recurrent_state`: `[B, num_v_heads, k_head_dim, v_head_dim]` in `torch.float32`.
    In static mode (`static_allocated=True`), updates copy `.copy_()` in-place so `data_ptr()` never changes across
    Prefill -> Decode transitions, multi-request resets, or CUDA Graph warmup/capture rollbacks.
    """

    conv_state: torch.Tensor
    recurrent_state: torch.Tensor
    static_allocated: bool = False
    initialized: bool = True

    def zero_in_place(self) -> None:
        self.conv_state.zero_()
        self.recurrent_state.zero_()
        self.initialized = False

    def copy_from(self, conv: torch.Tensor, rec: torch.Tensor, *, initialized: bool = True) -> None:
        self.conv_state.copy_(conv.to(device=self.conv_state.device, dtype=self.conv_state.dtype))
        self.recurrent_state.copy_(rec.to(device=self.recurrent_state.device, dtype=self.recurrent_state.dtype))
        self.initialized = initialized

    def snapshot_tuple(self) -> tuple[torch.Tensor, torch.Tensor, bool]:
        return (self.conv_state.clone(), self.recurrent_state.clone(), self.initialized)

    def restore_tuple(self, snap: tuple[torch.Tensor, torch.Tensor, bool]) -> None:
        c_snap, r_snap, init_flag = snap
        self.conv_state.copy_(c_snap)
        self.recurrent_state.copy_(r_snap)
        self.initialized = init_flag


@dataclass
class CoIndexedStream:
    """Backbone-neutral `co_indexed_linear` side-stream entry (`mtp.*`, `loop_h0`, `Qwen3-VL DeepStack`).

    Uses deferred detached linear op logging (`_pending_ops`) so `Select / LinearMerge / Restore` occurring inside
    gradient-checkpointed blocks (`use_reentrant=False` or `True`) never mutate autograd saved-tensor counts inside the
    checkpoint frame or sever `grad_fn` under `no_grad()`, materializing cleanly when consumed outside checkpointing.
    """

    domain: str
    name: str
    tensor: torch.Tensor
    seq_dim: int = 0
    unit_ratio: int = 1
    slot_positions: torch.Tensor | None = None
    slot_modality: ModalityCode | None = None
    allow_linear_merge: bool = True
    allow_custom_transform: bool = False
    consumed: bool = False
    anchor_snapshots: dict[str, tuple[torch.Tensor, list[tuple[Any, ...]], tuple[int, ...], torch.Tensor | None]] | None = None
    _pending_ops: list[tuple[Any, ...]] = field(default_factory=list)
    _base_tensor: torch.Tensor | None = field(default=None, repr=False)
    _cur_shape: tuple[int, ...] = field(init=False)

    def __post_init__(self) -> None:
        if self._base_tensor is None:
            self._base_tensor = self.tensor
        self._cur_shape = tuple(int(s) for s in self.tensor.shape)

    def materialize(self) -> torch.Tensor:
        """Apply any deferred linear transformations onto `_base_tensor` in the caller's autograd context."""
        base_t = self._base_tensor if self._base_tensor is not None else self.tensor
        if not self._pending_ops:
            self.tensor = base_t
            self._cur_shape = tuple(int(s) for s in base_t.shape)
            return base_t

        def _unpack_w(w_obj: Any, dev: torch.device) -> torch.Tensor | None:
            wt = w_obj[0] if isinstance(w_obj, list) else w_obj
            return wt.to(dev) if isinstance(wt, torch.Tensor) else None

        def _unpack_qw(w_meta: Any, dev: torch.device) -> torch.Tensor | None:
            if isinstance(w_meta, tuple) and len(w_meta) == 4:
                wb, raw_dst, raw_nout, u_rat = w_meta
                wt = _unpack_w(wb, dev)
                if wt is None:
                    return None
                if u_rat > 1:
                    _, qw, _ = project_group_merge(raw_dst.to(dev), wt, raw_nout, u_rat)
                    return qw
                return wt
            return _unpack_w(w_meta, dev)

        cur = base_t
        for op in self._pending_ops:
            tag = op[0]
            if tag == "slice_empty_0":
                cur = cur[:0]
            elif tag == "select_dim":
                _, d_ax, idx = op
                cur = cur.index_select(d_ax, idx.to(cur.device))
            elif tag == "select_1d_padded":
                _, bsz, in_s, width, q_keep, dst_slots, out_s = op
                sel = cur.reshape(bsz * in_s, width).index_select(0, q_keep.to(cur.device)) if q_keep.numel() > 0 else cur.new_empty((0, width))
                if int(q_keep.shape[0]) == bsz * out_s:
                    cur = sel.view(bsz, out_s, width)
                else:
                    out_f = cur.new_zeros((bsz * out_s, width))
                    if q_keep.numel() > 0:
                        out_f = out_f.index_copy(0, dst_slots.to(cur.device), sel)
                    cur = out_f.view(bsz, out_s, width)
            elif tag == "merge_1d_slots":
                _, sub_dst, w_box, slots_idx, n_out, norm_w = op
                wt = _unpack_w(w_box, cur.device)
                sub_w = wt.index_select(0, slots_idx.to(cur.device)) if wt is not None else None
                cur = _normalized_merge_1d(cur, sub_dst.to(cur.device), sub_w, n_out, normalize_weights=norm_w)
            elif tag == "merge_1d":
                _, sub_dst, sub_w_m, n_out, norm_w = op if len(op) == 5 else (*op, True)
                cur = _normalized_merge_1d(
                    cur, sub_dst.to(cur.device), _unpack_qw(sub_w_m, cur.device), n_out, normalize_weights=norm_w
                )
            elif tag == "merge_1d_padded":
                _, bsz, in_s, width, q_dst, q_w_m, q_out, dst_slots, out_s, norm_w = op if len(op) == 10 else (*op, True)
                merged = _normalized_merge_1d(
                    cur.reshape(bsz * in_s, width), q_dst.to(cur.device), _unpack_qw(q_w_m, cur.device), q_out, normalize_weights=norm_w
                )
                if q_out == bsz * out_s:
                    cur = merged.view(bsz, out_s, width)
                else:
                    out_f = cur.new_zeros((bsz * out_s, width))
                    if q_out > 0:
                        out_f = out_f.index_copy(0, dst_slots.to(cur.device), merged)
                    cur = out_f.view(bsz, out_s, width)
            elif tag == "merge_3d_b1":
                _, q_dst, q_w_m, q_out, norm_w = op if len(op) == 5 else (*op, True)
                cur = _normalized_merge_1d(
                    cur.squeeze(0), q_dst.to(cur.device), _unpack_qw(q_w_m, cur.device), q_out, normalize_weights=norm_w
                ).unsqueeze(0)
            elif tag == "mix_1d":
                _, r_idx, c_idx, m_w, n_out, norm_w = op
                cur = _coo_mix_1d(
                    cur, r_idx.to(cur.device), c_idx.to(cur.device), _unpack_w(m_w, cur.device), n_out, normalize_weights=norm_w
                )
            elif tag == "mix_3d_b1":
                _, r_idx, c_idx, m_w, n_out, norm_w = op
                cur = _coo_mix_1d(
                    cur.squeeze(0), r_idx.to(cur.device), c_idx.to(cur.device), _unpack_w(m_w, cur.device), n_out, normalize_weights=norm_w
                ).unsqueeze(0)
            elif tag == "mix_1d_padded":
                _, bsz, in_s, width, r_idx, c_idx, m_w, n_out, dst_slots, out_s, norm_w = op
                mixed = _coo_mix_1d(
                    cur.reshape(bsz * in_s, width), r_idx.to(cur.device), c_idx.to(cur.device), _unpack_w(m_w, cur.device), n_out, normalize_weights=norm_w
                )
                if n_out == bsz * out_s:
                    cur = mixed.view(bsz, out_s, width)
                else:
                    out_f = cur.new_zeros((bsz * out_s, width))
                    if n_out > 0:
                        out_f = out_f.index_copy(0, dst_slots.to(cur.device), mixed)
                    cur = out_f.view(bsz, out_s, width)
            elif tag == "merge_3d_shared":
                _, bsz, width, safe_d, valid_d, q_w_m, q_out, norm_w = op
                sd_dev = safe_d.to(cur.device)
                vd_dev = valid_d.to(cur.device)
                qw_t = _unpack_qw(q_w_m, cur.device)
                if qw_t is None:
                    if norm_w:
                        cnt = torch.zeros(q_out + 1, dtype=torch.float32, device=cur.device).scatter_add_(0, sd_dev, vd_dev.to(torch.float32))
                        ew = torch.where(vd_dev, 1.0 / cnt.gather(0, sd_dev).clamp(min=1.0), 0.0)
                    else:
                        ew = vd_dev.to(torch.float32)
                else:
                    wr = torch.where(vd_dev, qw_t.to(torch.float32), 0.0)
                    if norm_w:
                        ws = torch.zeros(q_out + 1, dtype=torch.float32, device=cur.device).scatter_add_(0, sd_dev, wr)
                        ew = torch.where(vd_dev, wr / ws.gather(0, sd_dev).clamp(min=1e-12), 0.0)
                    else:
                        ew = wr
                buf = torch.zeros((bsz, q_out + 1, width), dtype=torch.float32, device=cur.device)
                buf = buf.index_add(1, sd_dev, cur.to(torch.float32) * ew[None, :, None])
                cur = buf[:, :q_out].to(cur.dtype)
            elif tag == "restore_slots":
                _, sub_src, anc_len = op
                if cur.shape[0] > 0 and anc_len > 0:
                    s_dev = sub_src.to(cur.device)
                    sel = cur.index_select(0, s_dev.clamp(min=0))
                    cur = torch.where((s_dev >= 0)[:, None], sel, torch.zeros_like(sel))
                else:
                    cur = cur.new_zeros((anc_len, cur.shape[1]))
            elif tag == "restore_full":
                _, d_ax, safe_idx, m_val, out_s = op
                n_out = int(safe_idx.shape[0])
                if cur.ndim == 3 and d_ax == 1 and out_s is not None and n_out == int(cur.shape[0]) * out_s:
                    bsz, in_s, width = cur.shape
                    flat = cur.reshape(bsz * in_s, width)
                    sel = flat.index_select(0, safe_idx.to(cur.device)) if (bsz * in_s > 0 and n_out > 0) else flat.new_zeros((n_out, width))
                    sel = torch.where(m_val.to(cur.device)[:, None], sel, torch.zeros_like(sel))
                    cur = sel.view(bsz, out_s, width)
                else:
                    sel = cur.index_select(d_ax, safe_idx.to(cur.device))
                    m_shape = [1] * cur.ndim
                    m_shape[d_ax] = n_out
                    cur = torch.where(m_val.to(cur.device).view(*m_shape), sel, torch.zeros_like(sel))
        self.tensor = cur
        self._cur_shape = tuple(int(s) for s in cur.shape)
        return cur


def _normalized_merge_1d(
    x_2d: torch.Tensor,
    src_to_dst: torch.Tensor,
    weights: torch.Tensor | None,
    num_out: int,
    *,
    normalize_weights: bool = True,
) -> torch.Tensor:
    """Differentiable FP32 sentinel-padded `index_add` merge along dim 0 (`[N_in, D] -> [num_out, D]`)."""
    dev = x_2d.device
    dst_i64 = src_to_dst.to(device=dev, dtype=torch.int64)
    valid = (dst_i64 >= 0) & (dst_i64 < num_out)
    safe_dst = torch.where(valid, dst_i64, torch.full_like(dst_i64, num_out))
    if weights is None:
        if normalize_weights:
            cnt = torch.zeros(num_out + 1, dtype=torch.float32, device=dev)
            cnt.scatter_add_(0, safe_dst, valid.to(torch.float32))
            eff_w = torch.where(valid, 1.0 / cnt.gather(0, safe_dst).clamp(min=1.0), 0.0)
        else:
            eff_w = valid.to(torch.float32)
    else:
        w_raw = torch.where(valid, weights.to(device=dev, dtype=torch.float32), 0.0)
        if normalize_weights:
            w_sum = torch.zeros(num_out + 1, dtype=torch.float32, device=dev)
            w_sum.scatter_add_(0, safe_dst, w_raw)
            eff_w = torch.where(valid, w_raw / w_sum.gather(0, safe_dst).clamp(min=1e-12), 0.0)
        else:
            eff_w = w_raw
    buf = torch.zeros((num_out + 1, x_2d.shape[1]), dtype=torch.float32, device=dev)
    buf = buf.index_add(0, safe_dst, x_2d.to(torch.float32) * eff_w[:, None])
    return buf[:num_out].to(x_2d.dtype)


def _coo_mix_1d(
    x_2d: torch.Tensor,
    row_idx: torch.Tensor,
    col_idx: torch.Tensor,
    weights: torch.Tensor | None,
    num_out: int,
    *,
    normalize_weights: bool = False,
) -> torch.Tensor:
    """Differentiable COO sparse linear mix `Y[row_idx[e]] += w[e] * X[col_idx[e]]`."""
    dev = x_2d.device
    n_in = int(x_2d.shape[0])
    r_i64 = row_idx.to(device=dev, dtype=torch.int64)
    c_i64 = col_idx.to(device=dev, dtype=torch.int64)
    valid = (r_i64 >= 0) & (r_i64 < num_out) & (c_i64 >= 0) & (c_i64 < n_in)
    safe_r = torch.where(valid, r_i64, torch.full_like(r_i64, num_out))
    safe_c = c_i64.clamp(0, max(0, n_in - 1))
    w_raw = valid.to(torch.float32) if weights is None else torch.where(valid, weights.to(device=dev, dtype=torch.float32), 0.0)
    if normalize_weights:
        w_sum = torch.zeros(num_out + 1, dtype=torch.float32, device=dev).scatter_add_(0, safe_r, w_raw)
        eff_w = torch.where(valid, w_raw / w_sum.gather(0, safe_r).clamp(min=1e-12), 0.0)
    else:
        eff_w = w_raw
    src_vals = x_2d.index_select(0, safe_c).to(torch.float32) * eff_w[:, None] if n_in > 0 else x_2d.new_zeros((int(safe_r.shape[0]), x_2d.shape[1]), dtype=torch.float32)
    buf = torch.zeros((num_out + 1, x_2d.shape[1]), dtype=torch.float32, device=dev).index_add(0, safe_r, src_vals)
    return buf[:num_out].to(x_2d.dtype)


def transform_coindexed_stream(
    stream: CoIndexedStream,
    *,
    kind: str,
    in_map: ModalityMap,
    new_map: ModalityMap,
    delta: LayoutDelta,
    site: str,
    keep_indices: torch.Tensor | None = None,
    src_to_dst: torch.Tensor | None = None,
    weights: Any = None,
    num_out: int | None = None,
    normalize_weights: bool = True,
    row_idx: torch.Tensor | None = None,
    col_idx: torch.Tensor | None = None,
    custom_transform: bool = False,
    dst_slots: torch.Tensor | None = None,
    out_seq_len: int | None = None,
    new_to_old: torch.Tensor | None = None,
    restore_from_site: str | None = None,
    record_restore_anchor: bool = False,
    req_metadata: dict[str, Any] | None = None,
) -> None:
    """Atomically synchronize an unconsumed `CoIndexedStream` via deferred linear op descriptors."""
    if stream.consumed:
        return
    if custom_transform and not stream.allow_custom_transform:
        raise ConfigValidationError(
            f"Co-indexed stream {stream.name!r} forbids custom non-linear transform at {site!r} (allow_custom_transform=False)."
        )
    dev = stream.tensor.device
    c_shape = stream._cur_shape if hasattr(stream, "_cur_shape") else tuple(int(s) for s in stream.tensor.shape)
    ndim = len(c_shape)
    dim = stream.seq_dim if stream.seq_dim >= 0 else ndim + stream.seq_dim
    w_box: list[torch.Tensor | None] = weights if isinstance(weights, list) else [weights]

    if record_restore_anchor:
        if stream.anchor_snapshots is None:
            stream.anchor_snapshots = {}
        if site not in stream.anchor_snapshots:
            base_ref = stream._base_tensor if stream._base_tensor is not None else stream.tensor
            stream.anchor_snapshots[site] = (
                base_ref,
                list(stream._pending_ops),
                c_shape,
                stream.slot_positions.clone() if stream.slot_positions is not None else None,
            )

    # Sub-stream indexed by `slot_positions` inside a larger multimodal sequence (e.g. DeepStack visual slots in LLM):
    if stream.slot_positions is not None:
        slots = stream.slot_positions.to(device=dev, dtype=torch.int64)
        o2n = delta.old_to_new.to(device=dev, dtype=torch.int64)
        mapped = o2n.index_select(0, slots) if slots.numel() > 0 else slots
        mod_target = stream.slot_modality or Modality.VISION
        n_surv_opt = new_map.count(mod_target)
        if n_surv_opt is not None:
            n_surv = int(n_surv_opt)
        elif not mapped.is_cuda:
            n_surv = int((mapped >= 0).sum().to(torch.int64))  # check_public: allow-cold-sync
        else:
            raise ConfigValidationError(
                f"ModalityMap.host_modality_counts[{mod_target.name}] is required for zero-sync co-indexed slot stream {stream.name!r}."
            )
        if kind == "select":
            if n_surv <= 0:
                stream._pending_ops.append(("slice_empty_0",))
                stream._cur_shape = (0, *c_shape[1:])
                stream.slot_positions = slots[:0].detach()
                return
            keep_sub = torch.argsort((mapped < 0).to(torch.uint8), stable=True)[:n_surv].detach()
            stream._pending_ops.append(("select_dim", 0, keep_sub))
            stream._cur_shape = (n_surv, *c_shape[1:])
            stream.slot_positions = mapped.index_select(0, keep_sub).detach()
            return
        if kind == "merge":
            if not stream.allow_linear_merge:
                raise ConfigValidationError(f"Co-indexed stream {stream.name!r} forbids LinearMerge at {site!r}.")
            if n_surv <= 0:
                stream._pending_ops.append(("slice_empty_0",))
                stream._cur_shape = (0, *c_shape[1:])
                stream.slot_positions = slots[:0].detach()
                return
            nm_mod = new_map.modality.to(dev)
            nm_val = new_map.valid_mask.to(dev)
            is_tgt_out = nm_val & (nm_mod == int(mod_target))
            surv_slots = torch.argsort((~is_tgt_out).to(torch.uint8), stable=True)[:n_surv].detach()
            in_val = in_map.valid_mask.to(dev)
            in_is_tgt = in_val & (in_map.modality.to(dev) == int(mod_target))
            in_non_tgt = in_val & (~in_is_tgt)
            inv_lut = torch.full((new_map.num_tokens + 1,), -1, dtype=torch.int64, device=dev)
            inv_lut.scatter_(0, surv_slots, torch.arange(n_surv, dtype=torch.int64, device=dev))
            safe_all = torch.where(o2n >= 0, o2n, torch.full_like(o2n, new_map.num_tokens))
            hit_vis = inv_lut.gather(0, safe_all) >= 0
            # Enforce bidirectional modality purity (neither non-target -> target NOR surviving target -> non-target!):
            no_cross = (~(in_non_tgt & hit_vis) & ~(in_is_tgt & (o2n >= 0) & (~hit_vis))).all()
            err_msg = f"Cross-modality LinearMerge touching {mod_target.name} slots is forbidden with active side-stream {stream.name!r}."
            if torch.compiler.is_compiling():
                torch._assert_async(no_cross)
            elif not no_cross.is_cuda:
                if not bool(no_cross):  # check_public: allow-cold-sync
                    raise ConfigValidationError(err_msg)
            elif req_metadata is not None:
                req_metadata.setdefault("_pending_cuda_checks", []).append((no_cross, err_msg))
            sub_dst = inv_lut.gather(0, torch.where(mapped >= 0, mapped, torch.full_like(mapped, new_map.num_tokens))).detach()
            stream._pending_ops.append(("merge_1d_slots", sub_dst, w_box, slots.detach(), n_surv, normalize_weights))
            stream._cur_shape = (n_surv, *c_shape[1:])
            stream.slot_positions = surv_slots
            return
        if kind == "mix":
            if not stream.allow_linear_merge:
                raise ConfigValidationError(f"Co-indexed stream {stream.name!r} forbids LinearMix at {site!r}.")
            assert row_idx is not None and col_idx is not None
            if n_surv <= 0:
                stream._pending_ops.append(("slice_empty_0",))
                stream._cur_shape = (0, *c_shape[1:])
                stream.slot_positions = slots[:0].detach()
                return
            nm_val = new_map.valid_mask.to(dev)
            is_tgt_out = nm_val & (new_map.modality.to(dev) == int(mod_target))
            surv_slots = torch.argsort((~is_tgt_out).to(torch.uint8), stable=True)[:n_surv].detach()
            inv_in = torch.full((in_map.num_tokens + 1,), -1, dtype=torch.int64, device=dev)
            if slots.numel() > 0:
                inv_in.scatter_(0, slots, torch.arange(int(slots.shape[0]), dtype=torch.int64, device=dev))
            inv_out = torch.full((new_map.num_tokens + 1,), -1, dtype=torch.int64, device=dev)
            inv_out.scatter_(0, surv_slots, torch.arange(n_surv, dtype=torch.int64, device=dev))
            r_dev = row_idx.to(device=dev, dtype=torch.int64)
            c_dev = col_idx.to(device=dev, dtype=torch.int64)
            r_lim = int(dst_slots.shape[0]) if dst_slots is not None else (num_out if num_out is not None else new_map.num_tokens)
            r_valid = (r_dev >= 0) & (r_dev < r_lim)
            if dst_slots is not None:
                ds_i64 = dst_slots.to(device=dev, dtype=torch.int64)
                r_pad = torch.where(
                    r_valid,
                    ds_i64.gather(0, r_dev.clamp(0, max(0, r_lim - 1))),
                    torch.full_like(r_dev, new_map.num_tokens),
                )
            else:
                r_pad = torch.where(r_valid, r_dev.clamp(0, new_map.num_tokens), torch.full_like(r_dev, new_map.num_tokens))
            c_valid = (c_dev >= 0) & (c_dev < in_map.num_tokens)
            c_pad = torch.where(c_valid, c_dev, torch.full_like(c_dev, in_map.num_tokens))
            sub_r = inv_out.gather(0, r_pad)
            sub_c = inv_in.gather(0, c_pad)
            edge_valid = r_valid & c_valid
            no_cross_mix = ((~edge_valid) | ((sub_r < 0) == (sub_c < 0))).all()
            err_mix = f"Cross-modality TokenPrune.mix touching {mod_target.name} slots is forbidden with active side-stream {stream.name!r}."
            if torch.compiler.is_compiling():
                torch._assert_async(no_cross_mix)
            elif not no_cross_mix.is_cuda:
                if not bool(no_cross_mix):  # check_public: allow-cold-sync
                    raise ConfigValidationError(err_mix)
            elif req_metadata is not None:
                req_metadata.setdefault("_pending_cuda_checks", []).append((no_cross_mix, err_mix))
            stream._pending_ops.append(("mix_1d", sub_r.detach(), sub_c.detach(), w_box, n_surv, normalize_weights))
            stream._cur_shape = (n_surv, *c_shape[1:])
            stream.slot_positions = surv_slots
            return
        if kind == "restore":
            assert restore_from_site is not None
            if stream.anchor_snapshots is None or restore_from_site not in stream.anchor_snapshots:
                raise ConfigValidationError(
                    f"Co-indexed stream {stream.name!r} missing Restore snapshot from {restore_from_site!r}."
                )
            _, _, _, anc_slots = stream.anchor_snapshots[restore_from_site]
            assert anc_slots is not None and new_to_old is not None
            merged_llm_slot = new_to_old.to(device=dev, dtype=torch.int64).index_select(0, anc_slots.to(dev))
            inv_cur = torch.full((in_map.num_tokens + 1,), -1, dtype=torch.int64, device=dev)
            if slots.numel() > 0:
                inv_cur.scatter_(0, slots, torch.arange(int(slots.shape[0]), dtype=torch.int64, device=dev))
            safe_m = torch.where(merged_llm_slot >= 0, merged_llm_slot.clamp(max=in_map.num_tokens), torch.full_like(merged_llm_slot, in_map.num_tokens))
            sub_src = inv_cur.gather(0, safe_m).detach()
            anc_len = int(anc_slots.shape[0])
            stream._pending_ops.append(("restore_slots", sub_src, anc_len))
            stream._cur_shape = (anc_len, *c_shape[1:])
            stream.slot_positions = anc_slots.to(dev).detach()
            return

    # Full-domain co-indexed stream (`unit_ratio == 1` or `unit_ratio > 1` post-merger quotient):
    if kind == "select":
        assert keep_indices is not None
        q_keep = project_group_select(keep_indices.to(device=dev, dtype=torch.int64), stream.unit_ratio).detach()
        if dst_slots is not None and out_seq_len is not None and stream.unit_ratio == 1 and ndim == 3 and dim == 1:
            bsz, in_s, width = c_shape
            stream._pending_ops.append(("select_1d_padded", bsz, in_s, width, q_keep, dst_slots.detach(), out_seq_len))
            stream._cur_shape = (bsz, out_seq_len, width)
        else:
            stream._pending_ops.append(("select_dim", dim, q_keep))
            ns = list(c_shape)
            ns[dim] = int(q_keep.shape[0])
            stream._cur_shape = tuple(ns)
        return

    if kind == "merge":
        if not stream.allow_linear_merge:
            raise ConfigValidationError(f"Co-indexed stream {stream.name!r} forbids LinearMerge at {site!r}.")
        assert src_to_dst is not None and num_out is not None
        raw_dst_d = src_to_dst.to(device=dev, dtype=torch.int64).detach()
        q_dst, _, q_out = project_group_merge(raw_dst_d, None, num_out, stream.unit_ratio)
        q_dst = q_dst.detach()
        q_w_meta = (w_box, raw_dst_d, num_out, stream.unit_ratio) if stream.unit_ratio > 1 else w_box
        if dst_slots is not None and out_seq_len is not None and stream.unit_ratio == 1 and ndim == 3 and dim == 1:
            bsz, in_s, width = c_shape
            stream._pending_ops.append(("merge_1d_padded", bsz, in_s, width, q_dst, q_w_meta, q_out, dst_slots.detach(), out_seq_len, normalize_weights))
            stream._cur_shape = (bsz, out_seq_len, width)
        elif ndim == 2 and dim == 0:
            stream._pending_ops.append(("merge_1d", q_dst, q_w_meta, q_out, normalize_weights))
            stream._cur_shape = (q_out, c_shape[1])
        elif ndim == 3 and dim == 1:
            bsz, in_s, width = c_shape
            if int(q_dst.shape[0]) == bsz * in_s and bsz == 1:
                stream._pending_ops.append(("merge_3d_b1", q_dst, q_w_meta, q_out, normalize_weights))
                stream._cur_shape = (1, q_out, width)
            else:
                valid = ((q_dst >= 0) & (q_dst < q_out)).detach()
                safe_d = torch.where(valid, q_dst, torch.full_like(q_dst, q_out)).detach()
                stream._pending_ops.append(("merge_3d_shared", bsz, width, safe_d, valid, q_w_meta, q_out, normalize_weights))
                stream._cur_shape = (bsz, q_out, width)
        else:
            raise ConfigValidationError(f"Unsupported co-indexed tensor shape {c_shape} on {stream.name!r}.")
        return

    if kind == "mix":
        if not stream.allow_linear_merge:
            raise ConfigValidationError(f"Co-indexed stream {stream.name!r} forbids LinearMix at {site!r}.")
        if stream.unit_ratio != 1:
            raise ConfigValidationError(f"TokenPrune.mix is not supported on quotient side-stream {stream.name!r} (unit_ratio={stream.unit_ratio}).")
        assert row_idx is not None and col_idx is not None and num_out is not None
        r_d = row_idx.to(device=dev, dtype=torch.int64).detach()
        c_d = col_idx.to(device=dev, dtype=torch.int64).detach()
        if dst_slots is not None and out_seq_len is not None and ndim == 3 and dim == 1:
            bsz, in_s, width = c_shape
            stream._pending_ops.append(("mix_1d_padded", bsz, in_s, width, r_d, c_d, w_box, num_out, dst_slots.detach(), out_seq_len, normalize_weights))
            stream._cur_shape = (bsz, out_seq_len, width)
        elif ndim == 2 and dim == 0:
            stream._pending_ops.append(("mix_1d", r_d, c_d, w_box, num_out, normalize_weights))
            stream._cur_shape = (num_out, c_shape[1])
        elif ndim == 3 and dim == 1 and c_shape[0] == 1:
            stream._pending_ops.append(("mix_3d_b1", r_d, c_d, w_box, num_out, normalize_weights))
            stream._cur_shape = (1, num_out, c_shape[2])
        else:
            raise ConfigValidationError(f"Unsupported co-indexed tensor shape {c_shape} for TokenPrune.mix on {stream.name!r}.")
        return

    if kind == "restore":
        if stream.unit_ratio != 1:
            if (
                restore_from_site is not None
                and stream.anchor_snapshots is not None
                and restore_from_site in stream.anchor_snapshots
            ):
                anc_t, anc_ops, anc_shape, _ = stream.anchor_snapshots[restore_from_site]
                stream._base_tensor = anc_t
                stream.tensor = anc_t
                stream._pending_ops = list(anc_ops)
                stream._cur_shape = anc_shape
                return
            raise ConfigValidationError(
                f"Restore across exported quotient side-stream {stream.name!r} (unit_ratio={stream.unit_ratio}) is forbidden."
            )
        assert new_to_old is not None
        idx = new_to_old.to(device=dev, dtype=torch.int64)
        n_out = int(idx.shape[0])
        safe_idx = idx.clamp(min=0).detach()
        m_val = (idx >= 0).detach()
        stream._pending_ops.append(("restore_full", dim, safe_idx, m_val, out_seq_len))
        if ndim == 3 and dim == 1 and out_seq_len is not None and n_out == c_shape[0] * out_seq_len:
            stream._cur_shape = (c_shape[0], out_seq_len, c_shape[2])
        else:
            ns = list(c_shape)
            ns[dim] = n_out
            stream._cur_shape = tuple(ns)


from omnispeed.core._loop_cache import LoopCacheManager

__all__ = [
    "CoIndexedStream",
    "LoopCacheManager",
    "RecurrentLayerState",
    "transform_coindexed_stream",
]
