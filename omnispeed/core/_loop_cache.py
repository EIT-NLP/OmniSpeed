# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""2D `(layer_idx, round_idx)` `LoopCacheManager` with GPU zero-sync & `B >= 1` cross-round KV assembly.

Layer L1 (`omnispeed.core`): depends ONLY on Python standard library and `torch`.
Strictly decouples the 4 Loop history facts:
1. Active Query set at round `r` (supports uniform depth, modality-level physical compaction, and dynamic per-token exit);
2. Legal visible history (`_visible_mask` — pruned/retired positions never resurrect across rounds);
3. Frozen exit source round `min(r, d_j)` for tokens exiting after round `d_j < r`;
4. Physical source completeness (`KVPrune` evicting a still-referenced frozen source or missing KV heads raises
   `ConfigValidationError` / `BackendCapabilityError`; GPU hot-path defers device checks to `flush_integrity_checks()`
   to keep `torch.cuda.set_sync_debug_mode("error")` 100% sync-free).

Fast-path guarantee: when no early exit or cross-round pruning has occurred (uniform depth, Tier-1),
`store_and_assemble_round_kv_batched` returns the current round's `(k, v, positions, valid_mask)` zero-copy.

Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Hashable

import torch

from omnispeed.core.types import (
    BackendCapabilityError,
    ConfigValidationError,
    KVPrune,
    OpExecutionCount,
)


@dataclass
class _LoopRoundKVSlot:
    k: torch.Tensor  # [B, H_kv, L, D]
    v: torch.Tensor  # [B, H_kv, L, D]
    positions: torch.Tensor  # [B, L] int64 canonical sequence position IDs (-1 for invalid pad)
    valid_mask: torch.Tensor  # [B, L] bool
    produced_kv_heads: frozenset[int]


class LoopCacheManager:
    """2D `(layer_idx, round_idx)` KV cache & 4-fact cross-round history resolver (`B >= 1`, CPU/CUDA sync-free)."""

    def __init__(self, max_rounds: int) -> None:
        self.max_rounds = int(max_rounds)
        self._slots: dict[tuple[int, int], _LoopRoundKVSlot] = {}
        self._total_positions: int = 0
        self._visible_mask: torch.Tensor | None = None  # [B, total_positions] bool
        self._frozen_round: torch.Tensor | None = None  # [B, total_positions] int64
        self._has_any_early_exit: bool = False
        self._has_any_pruned: bool = False
        self._has_any_padding_host: bool = False
        self._exited_rounds_host: set[int] = set()
        self._pending_integrity_violation: torch.Tensor | None = None
        self._pending_violation_meta: tuple[int, int, int] | None = None

    def reset(self) -> None:
        self._slots.clear()
        self._total_positions = 0
        self._visible_mask = None
        self._frozen_round = None
        self._has_any_early_exit = False
        self._has_any_pruned = False
        self._has_any_padding_host = False
        self._exited_rounds_host.clear()
        self._pending_integrity_violation = None
        self._pending_violation_meta = None

    def flush_integrity_checks(self) -> None:
        """Cold-path verification of deferred GPU physical source integrity flags (raises `ConfigValidationError`)."""
        flag = self._pending_integrity_violation
        meta = self._pending_violation_meta
        self._pending_integrity_violation = None
        self._pending_violation_meta = None
        if flag is not None and bool(flag.item()):  # check_public: allow-cold-sync
            l_idx, r_idx, r_cand = meta if meta is not None else (-1, -1, -1)
            raise ConfigValidationError(
                f"Loop physical source integrity violation at layer {l_idx} round {r_idx}: "
                f"visible frozen positions reference source round {r_cand}, whose KV slots were evicted!"
            )

    def init_step_positions(
        self,
        batch_size: int,
        seq_len: int,
        device: torch.device,
        valid_mask_2d: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Initialize or append `seq_len` canonical positions `[B, seq_len]` at loop step entry."""
        start = self._total_positions
        end = start + seq_len
        step_pos = torch.arange(start, end, dtype=torch.int64, device=device)[None, :].expand(batch_size, -1)
        step_vis = (
            valid_mask_2d.to(device=device, dtype=torch.bool)
            if valid_mask_2d is not None
            else torch.ones((batch_size, seq_len), dtype=torch.bool, device=device)
        )
        if valid_mask_2d is not None:
            self._has_any_padding_host = True
            step_pos = torch.where(step_vis, step_pos, torch.full_like(step_pos, -1))
        step_frz = torch.full((batch_size, seq_len), self.max_rounds - 1, dtype=torch.int64, device=device)
        if self._visible_mask is None or self._frozen_round is None:
            self._visible_mask = step_vis.clone()
            self._frozen_round = step_frz
        else:
            self._visible_mask = torch.cat([self._visible_mask.to(device), step_vis], dim=1)
            self._frozen_round = torch.cat([self._frozen_round.to(device), step_frz], dim=1)
        self._total_positions = end
        return step_pos

    def mark_token_pruned_positions(
        self,
        surviving_positions_2d: torch.Tensor,
        step_start_pos: int,
        prev_active_positions_2d: torch.Tensor | None = None,
        surviving_valid_2d: torch.Tensor | None = None,
        prev_active_valid_2d: torch.Tensor | None = None,
    ) -> None:
        """Permanently clear dropped current-step active positions from `_visible_mask` while preserving exited tokens."""
        if self._visible_mask is None:
            return
        self._has_any_pruned = True
        dev = self._visible_mask.device
        bsz = int(self._visible_mask.shape[0])
        step_len = self._total_positions - step_start_pos
        if step_len <= 0:
            return
        surv = surviving_positions_2d.to(device=dev, dtype=torch.int64)
        new_step_vis = torch.zeros((bsz, step_len + 1), dtype=torch.bool, device=dev)
        if surv.numel() > 0:
            rel = surv - step_start_pos
            valid = (rel >= 0) & (rel < step_len)
            if surviving_valid_2d is not None:
                valid = valid & surviving_valid_2d.to(device=dev, dtype=torch.bool)
            safe_rel = torch.where(valid, rel, torch.full_like(rel, step_len))
            new_step_vis.scatter_reduce_(1, safe_rel, valid, reduce="amax", include_self=True)
        new_vis_trim = new_step_vis[:, :step_len]

        if prev_active_positions_2d is not None:
            prev_act = prev_active_positions_2d.to(device=dev, dtype=torch.int64)
            was_act = torch.zeros((bsz, step_len + 1), dtype=torch.bool, device=dev)
            if prev_act.numel() > 0:
                rel_p = prev_act - step_start_pos
                valid_p = (rel_p >= 0) & (rel_p < step_len)
                if prev_active_valid_2d is not None:
                    valid_p = valid_p & prev_active_valid_2d.to(device=dev, dtype=torch.bool)
                safe_p = torch.where(valid_p, rel_p, torch.full_like(rel_p, step_len))
                was_act.scatter_reduce_(1, safe_p, valid_p, reduce="amax", include_self=True)
            keep_mask = (~was_act[:, :step_len]) | new_vis_trim
        else:
            keep_mask = new_vis_trim
        self._visible_mask = torch.cat(
            [self._visible_mask[:, :step_start_pos], self._visible_mask[:, step_start_pos:] & keep_mask],
            dim=1,
        )

    def mark_exited_after_round(
        self,
        exited_positions_2d: torch.Tensor,
        exit_mask_2d: torch.Tensor,
        round_idx: int,
        *,
        host_may_exit: bool = True,
    ) -> None:
        """Record exit depth `d_j = min(d_j, round_idx)` for tokens exiting after `round_idx` (zero-sync)."""
        if self._frozen_round is None or self._total_positions == 0:
            return
        if host_may_exit:
            self._has_any_early_exit = True
            self._exited_rounds_host.add(int(round_idx))
        dev = self._frozen_round.device
        pos = exited_positions_2d.to(device=dev, dtype=torch.int64)
        em = exit_mask_2d.to(device=dev, dtype=torch.bool)
        if pos.numel() == 0:
            return
        total_p = self._total_positions
        bsz = int(self._frozen_round.shape[0])
        valid_ex = em & (pos >= 0) & (pos < total_p)
        frz_ext = torch.cat(
            [self._frozen_round, torch.full((bsz, 1), self.max_rounds - 1, dtype=torch.int64, device=dev)],
            dim=1,
        )
        safe_p = torch.where(valid_ex, pos, torch.full_like(pos, total_p))
        cur_d = frz_ext.gather(1, safe_p)
        upd_d = torch.where(valid_ex, torch.minimum(cur_d, torch.full_like(cur_d, int(round_idx))), cur_d)
        frz_ext = frz_ext.scatter(1, safe_p, upd_d)
        self._frozen_round = frz_ext[:, :total_p]

    def _record_slot(
        self,
        *,
        layer_idx: int,
        round_idx: int,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        active_positions_2d: torch.Tensor,
        active_valid_2d: torch.Tensor | None,
        produced_kv_heads: frozenset[int],
        required_kv_heads: frozenset[int],
    ) -> _LoopRoundKVSlot:
        dev = k_new.device
        act_pos = active_positions_2d.to(device=dev, dtype=torch.int64)
        act_val = (
            active_valid_2d.to(device=dev, dtype=torch.bool)
            if active_valid_2d is not None
            else (act_pos >= 0)
        )
        key = (int(layer_idx), int(round_idx))
        prev_slot = self._slots.get(key)
        if prev_slot is None:
            cur_slot = _LoopRoundKVSlot(
                k=k_new, v=v_new, positions=act_pos, valid_mask=act_val, produced_kv_heads=produced_kv_heads
            )
        else:
            eff_prod = (
                produced_kv_heads & prev_slot.produced_kv_heads
                if not produced_kv_heads.issuperset(required_kv_heads)
                else (prev_slot.produced_kv_heads & produced_kv_heads)
            )
            cur_slot = _LoopRoundKVSlot(
                k=torch.cat([prev_slot.k.to(dev), k_new], dim=2),
                v=torch.cat([prev_slot.v.to(dev), v_new], dim=2),
                positions=torch.cat([prev_slot.positions.to(dev), act_pos], dim=1),
                valid_mask=torch.cat([prev_slot.valid_mask.to(dev), act_val], dim=1),
                produced_kv_heads=eff_prod,
            )
        self._slots[key] = cur_slot
        return cur_slot

    def store_and_assemble_round_kv_batched(
        self,
        *,
        layer_idx: int,
        round_idx: int,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        active_positions_2d: torch.Tensor,
        active_valid_2d: torch.Tensor | None = None,
        produced_kv_heads: frozenset[int] | None = None,
        required_kv_heads: frozenset[int] | None = None,
        strict_integrity: bool | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, bool]:
        """Store round `r` KV and assemble `(K_eff, V_eff, pos_2d, valid_2d, is_uniform_fastpath)` (`B >= 1`, zero-sync).

        - When no early exit or pruning has occurred (Tier-1 uniform depth) and current slot covers all `total_positions`,
          returns the round slot zero-copy with `is_uniform_fastpath=True`.
        - Otherwise performs fixed-capacity `[B, H_kv, total_positions, D]` cross-round assembly over `min(r, d_j)`
          with zero CUDA->CPU syncs (autograd-safe out-of-place `gather` / `where`).
        """
        bsz, num_kv_heads, _, head_dim = k_new.shape
        dev = k_new.device
        prod_h = frozenset(range(num_kv_heads)) if produced_kv_heads is None else produced_kv_heads
        req_h = frozenset(range(num_kv_heads)) if required_kv_heads is None else required_kv_heads

        cur_slot = self._record_slot(
            layer_idx=layer_idx,
            round_idx=round_idx,
            k_new=k_new,
            v_new=v_new,
            active_positions_2d=active_positions_2d,
            active_valid_2d=active_valid_2d,
            produced_kv_heads=prod_h,
            required_kv_heads=req_h,
        )

        if self._visible_mask is None or self._frozen_round is None:
            return cur_slot.k, cur_slot.v, cur_slot.positions, cur_slot.valid_mask, True

        total_p = self._total_positions
        # Zero-copy uniform-depth (Tier-1) fast path (only when no early-exit, no pruning, and no historical padding):
        if (
            (not self._has_any_early_exit)
            and (not self._has_any_pruned)
            and (not self._has_any_padding_host)
            and int(cur_slot.k.shape[2]) == total_p
            and req_h.issubset(cur_slot.produced_kv_heads)
        ):
            return cur_slot.k, cur_slot.v, cur_slot.positions, cur_slot.valid_mask, True

        if total_p == 0:
            empty_k = k_new.new_empty((bsz, num_kv_heads, 0, head_dim))
            empty_v = v_new.new_empty((bsz, num_kv_heads, 0, head_dim))
            empty_p = torch.empty((bsz, 0), dtype=torch.int64, device=dev)
            empty_m = torch.empty((bsz, 0), dtype=torch.bool, device=dev)
            return empty_k, empty_v, empty_p, empty_m, False

        vis_m = self._visible_mask.to(dev)
        frz_r = self._frozen_round.to(dev)
        canon_pos = torch.arange(total_p, dtype=torch.int64, device=dev)[None, :].expand(bsz, -1)
        src_rounds = torch.minimum(frz_r, torch.full((bsz, total_p), int(round_idx), dtype=torch.int64, device=dev))

        k_out = k_new.new_zeros((bsz, num_kv_heads, total_p, head_dim))
        v_out = v_new.new_zeros((bsz, num_kv_heads, total_p, head_dim))
        do_strict = (dev.type != "cuda") if strict_integrity is None else bool(strict_integrity)

        for r_cand in range(int(round_idx) + 1):
            in_r = vis_m & (src_rounds == r_cand)
            slot_r = self._slots.get((int(layer_idx), r_cand))
            if slot_r is None:
                if do_strict and bool(in_r.any()):  # check_public: allow-cold-sync
                    raise ConfigValidationError(
                        f"Loop KV source round {r_cand} at layer {layer_idx} does not exist for referenced visible tokens."
                    )
                if not do_strict:
                    miss_any = in_r.any()
                    self._pending_integrity_violation = (
                        miss_any if self._pending_integrity_violation is None else (self._pending_integrity_violation | miss_any)
                    )
                    if self._pending_violation_meta is None:
                        self._pending_violation_meta = (int(layer_idx), int(round_idx), r_cand)
                continue

            if not req_h.issubset(slot_r.produced_kv_heads):
                has_ref_host = (r_cand == int(round_idx)) or (r_cand in self._exited_rounds_host)
                if (do_strict and bool(in_r.any())) or ((not do_strict) and has_ref_host):  # check_public: allow-cold-sync
                    missing_h = sorted(req_h - slot_r.produced_kv_heads)
                    raise BackendCapabilityError(
                        f"Loop layer {layer_idx} round {round_idx} requires KV heads {missing_h} from source round {r_cand}, "
                        f"but round {r_cand} dropped them via Head Skip."
                    )

            l_slot = int(slot_r.k.shape[2])
            if l_slot == 0:
                if do_strict and bool(in_r.any()):  # check_public: allow-cold-sync
                    raise ConfigValidationError(
                        f"Loop physical source integrity violation at layer {layer_idx} round {round_idx}: "
                        f"source round {r_cand} KV slot is empty."
                    )
                if not do_strict:
                    miss_any = in_r.any()
                    self._pending_integrity_violation = (
                        miss_any if self._pending_integrity_violation is None else (self._pending_integrity_violation | miss_any)
                    )
                    if self._pending_violation_meta is None:
                        self._pending_violation_meta = (int(layer_idx), int(round_idx), r_cand)
                continue

            # Batched O(1) inverse LUT `[B, total_p + 1]` using trailing sentinel `total_p` (zero-sync):
            lut = torch.full((bsz, total_p + 1), -1, dtype=torch.int64, device=dev)
            slot_pos = slot_r.positions.to(dev)
            slot_val = slot_r.valid_mask.to(dev) & (slot_pos >= 0) & (slot_pos < total_p)
            safe_slot_p = torch.where(slot_val, slot_pos, torch.full_like(slot_pos, total_p))
            slot_ids = torch.arange(l_slot, dtype=torch.int64, device=dev)[None, :].expand(bsz, -1)
            lut.scatter_(1, safe_slot_p, torch.where(slot_val, slot_ids, torch.full_like(slot_ids, -1)))
            phys = lut[:, :total_p]  # [B, total_p]

            missing_m = in_r & (phys < 0)
            if do_strict:
                if bool(missing_m.any()):  # check_public: allow-cold-sync
                    missing_p = [int(p) for p in canon_pos[missing_m][:16]]  # check_public: allow-cold-sync
                    raise ConfigValidationError(
                        f"Loop physical source integrity violation at layer {layer_idx} round {round_idx}: "
                        f"visible frozen positions {missing_p} reference source round {r_cand}, whose KV slots were evicted!"
                    )
            elif self._has_any_pruned:
                miss_any = missing_m.any()
                self._pending_integrity_violation = (
                    miss_any if self._pending_integrity_violation is None else (self._pending_integrity_violation | miss_any)
                )
                if self._pending_violation_meta is None:
                    self._pending_violation_meta = (int(layer_idx), int(round_idx), r_cand)

            found = in_r & (phys >= 0)
            safe_phys = phys.clamp(min=0, max=l_slot - 1)
            idx_4d = safe_phys[:, None, :, None].expand(bsz, num_kv_heads, total_p, head_dim)
            k_src = torch.gather(slot_r.k.to(dev), 2, idx_4d)
            v_src = torch.gather(slot_r.v.to(dev), 2, idx_4d)
            found_4d = found[:, None, :, None]
            k_out = torch.where(found_4d, k_src, k_out)
            v_out = torch.where(found_4d, v_src, v_out)

        return k_out, v_out, canon_pos, vis_m, False

    def store_and_assemble_round_kv(
        self,
        *,
        layer_idx: int,
        round_idx: int,
        k_new: torch.Tensor,
        v_new: torch.Tensor,
        active_positions_2d: torch.Tensor,
        produced_kv_heads: frozenset[int] | None = None,
        required_kv_heads: frozenset[int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Backward-compatible 3-tuple assembly (`TinyLoopLLM` `B=1` compact on CPU; fixed-capacity on GPU)."""
        k_eff, v_eff, vis_pos, vis_m, is_fast = self.store_and_assemble_round_kv_batched(
            layer_idx=layer_idx,
            round_idx=round_idx,
            k_new=k_new,
            v_new=v_new,
            active_positions_2d=active_positions_2d,
            produced_kv_heads=produced_kv_heads,
            required_kv_heads=required_kv_heads,
        )
        if is_fast or vis_m.is_cuda or int(k_eff.shape[0]) != 1:
            return k_eff, v_eff, vis_pos
        vis_cols = torch.nonzero(vis_m[0], as_tuple=False).squeeze(-1)  # check_public: allow-cold-sync
        return k_eff.index_select(2, vis_cols), v_eff.index_select(2, vis_cols), vis_pos.index_select(1, vis_cols)

    def get_round_length(self, layer_idx: int, round_idx: int) -> int:
        slot = self._slots.get((int(layer_idx), int(round_idx)))
        return int(slot.k.shape[2]) if slot is not None else 0

    def apply_kv_prune(self, layer_idx: int, action: KVPrune) -> OpExecutionCount:
        """Apply round-scoped `KVPrune` keyed by `action.call_key = (..., layer_idx, round_idx)` (`B >= 1`, zero-sync)."""
        ck: Hashable = action.call_key
        if isinstance(ck, tuple) and len(ck) >= 2 and isinstance(ck[-1], int):
            r_idx = int(ck[-1])
        elif isinstance(ck, int):
            r_idx = int(ck)
        else:
            raise ConfigValidationError(f"Loop KVPrune requires round index in call_key, got {ck!r}.")
        slot = self._slots.get((int(layer_idx), r_idx))
        if slot is None:
            return OpExecutionCount("kv_prune", "accel", 0, 0, 0)
        bsz, num_kv_heads, used, head_dim = slot.k.shape
        dev = slot.k.device
        if action.kind != "evict" or action.keep_indices is None:
            raise ConfigValidationError("Loop KVPrune currently supports kind='evict' with 1D or 2D keep_indices.")
        keep = action.keep_indices.to(device=dev, dtype=torch.int64)
        if keep.ndim == 1:
            keep_2d = keep.unsqueeze(0).expand(bsz, -1)
        elif keep.ndim == 2 and int(keep.shape[0]) == bsz:
            keep_2d = keep
        else:
            raise ConfigValidationError(f"Loop KVPrune expects 1D or [B, K] keep_indices, got {tuple(keep.shape)}.")
        new_len = int(keep_2d.shape[1])
        if new_len > used:
            raise ConfigValidationError(f"Loop KVPrune keep_indices length {new_len} > cached round length {used}.")

        self._has_any_pruned = True
        keep_valid = (keep_2d >= 0) & (keep_2d < used)
        if action.sample_counts is not None and len(action.sample_counts) == bsz:
            sc_t = torch.tensor(tuple(int(c) for c in action.sample_counts), dtype=torch.int64).to(dev)[:, None]
            keep_valid = keep_valid & (torch.arange(new_len, dtype=torch.int64, device=dev)[None, :] < sc_t)
        safe_keep = keep_2d.clamp(min=0, max=max(0, used - 1))
        if action.visibility == "remove_from_reads" and self._visible_mask is not None and self._total_positions > 0:
            total_p = self._total_positions
            kept_flag = torch.zeros((bsz, used), dtype=torch.bool, device=dev)
            if new_len > 0:
                kept_flag.scatter_(1, safe_keep, keep_valid | kept_flag.gather(1, safe_keep))
            dropped_flag = slot.valid_mask.to(dev) & (~kept_flag)
            vis_ext = torch.cat([self._visible_mask.to(dev), torch.zeros((bsz, 1), dtype=torch.bool, device=dev)], dim=1)
            slot_p = slot.positions.to(dev)
            valid_drop = dropped_flag & (slot_p >= 0) & (slot_p < total_p)
            safe_p = torch.where(valid_drop, slot_p, torch.full_like(slot_p, total_p))
            cur_v = vis_ext.gather(1, safe_p)
            vis_ext = vis_ext.scatter(1, safe_p, torch.where(valid_drop, torch.zeros_like(cur_v), cur_v))
            self._visible_mask = vis_ext[:, :total_p]

        idx_4d = safe_keep[:, None, :, None].expand(bsz, num_kv_heads, new_len, head_dim)
        slot.k = torch.gather(slot.k, 2, idx_4d)
        slot.v = torch.gather(slot.v, 2, idx_4d)
        slot.positions = torch.where(keep_valid, torch.gather(slot.positions, 1, safe_keep), torch.full_like(safe_keep, -1))
        slot.valid_mask = keep_valid & torch.gather(slot.valid_mask, 1, safe_keep)
        return OpExecutionCount("kv_prune", "accel", used * bsz, new_len * bsz, new_len * bsz)


__all__ = ["LoopCacheManager"]
