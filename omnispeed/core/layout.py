# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Canonical 1D `ModalityMap`, zero-sync `LayoutDelta`, and stateless `resolve_positions`.

Layer L1 (`omnispeed.core`): depends ONLY on Python standard library and `torch`.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from enum import IntEnum
from typing import Mapping, Sequence

import torch

from omnispeed.core._layout_ops import (
    LayoutGraph,
    apply_mix_mmap,
    build_tower_modality_map,
    compute_padded_slot_indices,
    project_group_merge,
    project_group_select,
    resolve_positions,
    validate_modality_map_host_invariants,
)
from omnispeed.core.modality import Modality, ModalityCode, is_media_modality
from omnispeed.core.types import ConfigValidationError


class DeltaStatus(IntEnum):
    """Monotonic semiring status (`INTACT < MERGED < DROPPED`)."""

    INTACT = 0
    MERGED = 1
    DROPPED = 2


@dataclass(frozen=True, eq=False)
class ResolvedPositions:
    """Deterministic return payload of `resolve_positions` across `B>=1` and `Packed 1D`."""

    flat_indices: torch.Tensor
    sample_ids: torch.Tensor
    seq_positions: torch.Tensor
    status: torch.Tensor


@dataclass(frozen=True, eq=False)
class LayoutDelta:
    """Zero-sync tensorized lineage edge between `(src_domain, src_version)` and `(dst_domain, dst_version)`."""

    src_domain: str
    src_version: int
    dst_domain: str
    dst_version: int
    num_in: int
    num_out: int
    old_to_new: torch.Tensor
    status: torch.Tensor
    restore_from_node: tuple[str, int] | None = None
    new_to_old: torch.Tensor | None = None
    rep_old: torch.Tensor | None = None

    @classmethod
    def from_old_to_new(
        cls,
        *,
        src_domain: str,
        src_version: int,
        dst_domain: str,
        dst_version: int,
        num_in: int,
        num_out: int,
        old_to_new: torch.Tensor,
        forced_status: torch.Tensor | None = None,
        restore_from_node: tuple[str, int] | None = None,
        new_to_old: torch.Tensor | None = None,
        rep_old: torch.Tensor | None = None,
    ) -> LayoutDelta:
        dev = old_to_new.device
        old_to_new_i64 = old_to_new.to(dtype=torch.int64)
        if forced_status is not None:
            status = forced_status.to(dtype=torch.int8)
        elif num_out == 0:
            status = torch.full((num_in,), int(DeltaStatus.DROPPED), dtype=torch.int8, device=dev)
        else:
            valid = old_to_new_i64 >= 0
            # Sentinel slot at `num_out` absorbs all `-1` dropped entries without D2H sync or bounds error.
            safe_dst = torch.where(
                valid,
                old_to_new_i64,
                torch.full_like(old_to_new_i64, num_out),
            )
            counts = torch.zeros(num_out + 1, dtype=torch.int32, device=dev)
            counts.scatter_add_(0, safe_dst, valid.to(torch.int32))
            grp_size = counts.gather(0, safe_dst)
            status = torch.where(
                ~valid,
                torch.full((num_in,), int(DeltaStatus.DROPPED), dtype=torch.int8, device=dev),
                torch.where(
                    grp_size > 1,
                    torch.full((num_in,), int(DeltaStatus.MERGED), dtype=torch.int8, device=dev),
                    torch.zeros((num_in,), dtype=torch.int8, device=dev),
                ),
            )
        return cls(
            src_domain=src_domain, src_version=src_version, dst_domain=dst_domain, dst_version=dst_version,
            num_in=num_in, num_out=num_out, old_to_new=old_to_new_i64, status=status,
            restore_from_node=restore_from_node, new_to_old=new_to_old, rep_old=rep_old,
        )

    @classmethod
    def compose(cls, first: LayoutDelta, second: LayoutDelta) -> LayoutDelta:
        """Compose `second o first` using zero-sync sentinel gathering and semiring max status."""
        if (first.dst_domain, first.dst_version) != (second.src_domain, second.src_version):
            raise ConfigValidationError(
                f"Cannot compose disjoint LayoutDelta edges: "
                f"({first.dst_domain}, v{first.dst_version}) != ({second.src_domain}, v{second.src_version})."
            )
        dev = first.old_to_new.device
        if first.num_out == 0 or second.num_out == 0:
            return cls(
                src_domain=first.src_domain, src_version=first.src_version,
                dst_domain=second.dst_domain, dst_version=second.dst_version,
                num_in=first.num_in, num_out=second.num_out,
                old_to_new=torch.full((first.num_in,), -1, dtype=torch.int64, device=dev),
                status=torch.full((first.num_in,), int(DeltaStatus.DROPPED), dtype=torch.int8, device=dev),
            )

        valid1 = first.old_to_new >= 0
        safe_mid = torch.where(valid1, first.old_to_new, torch.full_like(first.old_to_new, first.num_out))
        second_idx = second.old_to_new.to(device=dev, dtype=torch.int64)
        second_st = second.status.to(device=dev, dtype=torch.int8)
        pad_next_idx = torch.cat([second_idx, torch.full((1,), -1, dtype=torch.int64, device=dev)], dim=0)
        pad_next_st = torch.cat(
            [second_st, torch.full((1,), int(DeltaStatus.DROPPED), dtype=torch.int8, device=dev)], dim=0
        )
        mapped_idx = pad_next_idx.gather(0, safe_mid)
        mapped_st = pad_next_st.gather(0, safe_mid)
        composed_idx = torch.where(valid1, mapped_idx, torch.full_like(mapped_idx, -1))
        composed_st = torch.where(valid1, torch.maximum(first.status, mapped_st), first.status)
        comp_rep: torch.Tensor | None = None
        if first.rep_old is not None and second.rep_old is not None:
            r2 = second.rep_old.to(device=dev, dtype=torch.int64)
            v2 = r2 >= 0
            s2 = torch.where(v2, r2, torch.full_like(r2, first.num_out))
            p1 = torch.cat([first.rep_old.to(device=dev, dtype=torch.int64), torch.full((1,), -1, dtype=torch.int64, device=dev)], dim=0)
            comp_rep = torch.where(v2, p1.gather(0, s2), torch.full_like(r2, -1))
        return cls(
            src_domain=first.src_domain, src_version=first.src_version,
            dst_domain=second.dst_domain, dst_version=second.dst_version,
            num_in=first.num_in, num_out=second.num_out, old_to_new=composed_idx, status=composed_st, rep_old=comp_rep,
        )


@dataclass(frozen=True, eq=False)
class ModalityMap:
    """Canonical 1D token attribution, native coordinates, and host-side counts."""

    domain: str
    version: int
    layout: str  # "packed_1d" | "padded_3d"
    batch_size: int
    seq_len: int | None
    sample_id: torch.Tensor
    media_id: torch.Tensor
    chunk_id: torch.Tensor
    modality: torch.Tensor
    valid_mask: torch.Tensor
    protected: torch.Tensor
    native_coords: torch.Tensor  # [C, N]
    mass: torch.Tensor  # [N]
    host_valid_count: int
    host_protected_count: int
    host_modality_counts: Mapping[Modality, int] | None = None
    host_unprotected_modality_counts: Mapping[Modality, int] | None = None
    host_media_counts: tuple[int, ...] | None = None
    pad_side: str = "left"
    merge_unit: int = 1
    merge_group_id: torch.Tensor | None = None
    host_sample_valid_counts: tuple[int, ...] | None = None
    host_sample_protected_counts: tuple[int, ...] | None = None
    host_sample_unprotected_modality_counts: tuple[Mapping[Modality, int], ...] | None = None
    host_sample_modality_counts: tuple[Mapping[Modality, int], ...] | None = None
    host_media_protected_counts: tuple[int, ...] | None = None
    host_chunk_counts: tuple[int, ...] | None = None
    host_chunk_protected_counts: tuple[int, ...] | None = None
    host_chunk_media_ids: tuple[int, ...] | None = None
    host_bucket_counts: tuple[int, ...] | None = None
    host_sample_bucket_counts: tuple[tuple[int, ...], ...] | None = None

    @property
    def num_tokens(self) -> int:
        return int(self.sample_id.shape[0])

    @property
    def device(self) -> torch.device:
        return self.sample_id.device

    @property
    def has_padding(self) -> bool:
        return self.host_valid_count < self.num_tokens

    def to_device(self, device: torch.device) -> ModalityMap:
        if self.device == device:
            return self
        return replace(
            self,
            sample_id=self.sample_id.to(device),
            media_id=self.media_id.to(device),
            chunk_id=self.chunk_id.to(device),
            modality=self.modality.to(device),
            valid_mask=self.valid_mask.to(device),
            protected=self.protected.to(device),
            native_coords=self.native_coords.to(device),
            mass=self.mass.to(device),
            merge_group_id=self.merge_group_id.to(device) if self.merge_group_id is not None else None,
        )

    @classmethod
    def for_text_only(
        cls,
        *,
        domain: str = "llm",
        version: int = 0,
        batch_size: int,
        seq_len: int,
        device: torch.device,
        protected_mask: torch.Tensor | None = None,
        host_protected_count: int | None = None,
        position_ids: torch.Tensor | None = None,
        valid_mask: torch.Tensor | None = None,
        pad_side: str = "left",
        host_sample_valid_counts: tuple[int, ...] | None = None,
        host_sample_protected_counts: tuple[int, ...] | None = None,
    ) -> ModalityMap:
        total = batch_size * seq_len
        sample_id = torch.arange(batch_size, device=device, dtype=torch.int64).repeat_interleave(seq_len)
        media_id = torch.full((total,), -1, device=device, dtype=torch.int64)
        chunk_id = torch.zeros((total,), device=device, dtype=torch.int64)
        if valid_mask is None:
            v_mask = torch.ones((total,), device=device, dtype=torch.bool)
            s_valid = host_sample_valid_counts or ((seq_len,) * batch_size)
        else:
            v_mask = valid_mask.reshape(total).to(device=device, dtype=torch.bool)
            if host_sample_valid_counts is None:
                raise ConfigValidationError("host_sample_valid_counts is required when valid_mask is provided.")
            s_valid = tuple(int(c) for c in host_sample_valid_counts)
        valid_total = sum(s_valid)
        modality = torch.where(
            v_mask,
            torch.full((total,), int(Modality.TEXT), device=device, dtype=torch.int8),
            torch.full((total,), int(Modality.PAD), device=device, dtype=torch.int8),
        )
        if protected_mask is None:
            protected = torch.zeros((total,), device=device, dtype=torch.bool)
            prot_cnt = 0
            s_prot = host_sample_protected_counts or ((0,) * batch_size)
        else:
            protected = protected_mask.reshape(total).to(device=device, dtype=torch.bool) & v_mask
            if host_protected_count is None:
                raise ConfigValidationError("host_protected_count is required when protected_mask is provided.")
            prot_cnt = int(host_protected_count)
            s_prot = host_sample_protected_counts or ((prot_cnt,) if batch_size == 1 else None)
        if position_ids is None:
            coords = torch.arange(seq_len, device=device, dtype=torch.int64).repeat(batch_size).unsqueeze(0)
        else:
            coords = position_ids.reshape(position_ids.shape[0] if position_ids.ndim == 3 else 1, total).to(device)
        mass = torch.where(v_mask, torch.ones((total,), device=device, dtype=torch.float32), torch.zeros((total,), device=device, dtype=torch.float32))
        s_mod = tuple({Modality.TEXT: sv} for sv in s_valid)
        s_unprot = (
            tuple({Modality.TEXT: max(0, sv - sp)} for sv, sp in zip(s_valid, s_prot))
            if s_prot is not None
            else None
        )
        s_bkts = tuple((max(0, sv - sp),) for sv, sp in zip(s_valid, s_prot)) if s_prot is not None else None
        return cls(
            domain=domain, version=version, layout="padded_3d", batch_size=batch_size, seq_len=seq_len,
            sample_id=sample_id, media_id=media_id, chunk_id=chunk_id, modality=modality,
            valid_mask=v_mask, protected=protected, native_coords=coords, mass=mass,
            host_valid_count=valid_total, host_protected_count=prot_cnt,
            host_modality_counts={Modality.TEXT: valid_total},
            host_unprotected_modality_counts={Modality.TEXT: max(0, valid_total - prot_cnt)},
            host_media_counts=(), pad_side=pad_side,
            host_sample_valid_counts=s_valid, host_sample_protected_counts=s_prot,
            host_sample_unprotected_modality_counts=s_unprot, host_sample_modality_counts=s_mod,
            host_bucket_counts=(max(0, valid_total - prot_cnt),) if batch_size == 1 else None,
            host_sample_bucket_counts=s_bkts,
        )

    @classmethod
    def for_tower(cls, **kwargs: object) -> ModalityMap:
        """Build a frontend-tower `ModalityMap` auto-deriving all `host_*` counts and validating invariants."""
        return build_tower_modality_map(**kwargs)  # type: ignore[arg-type]

    def validate_host_invariants(self) -> None:
        """Validate O(B + M) host-side counting invariants with zero GPU->CPU sync."""
        validate_modality_map_host_invariants(self)

    def _derive_updated_host_counts(
        self,
        num_out: int,
        updated_modality_counts: Mapping[Modality, int] | None,
        updated_media_counts: tuple[int, ...] | None,
    ) -> tuple[Mapping[Modality, int] | None, Mapping[Modality, int] | None, tuple[int, ...] | None]:
        dropped = self.host_valid_count - num_out
        if updated_modality_counts is not None:
            mod_counts: Mapping[Modality, int] | None = dict(updated_modality_counts)
            if self.host_modality_counts is not None and self.host_unprotected_modality_counts is not None:
                unprot_counts: Mapping[Modality, int] | None = {
                    m: max(0, self.host_unprotected_modality_counts.get(m, 0) - (self.host_modality_counts.get(m, 0) - c))
                    for m, c in mod_counts.items()
                }
            else:
                unprot_counts = None
        elif dropped == 0:
            mod_counts = self.host_modality_counts
            unprot_counts = self.host_unprotected_modality_counts
        elif self.host_modality_counts is not None and len(self.host_modality_counts) == 1:
            only_mod = next(iter(self.host_modality_counts.keys()))
            mod_counts = {only_mod: num_out}
            unprot_counts = {only_mod: max(0, num_out - self.host_protected_count)}
        elif self.host_modality_counts is not None and self.host_unprotected_modality_counts is not None:
            active_unprot = [m for m, c in self.host_unprotected_modality_counts.items() if c > 0]
            if len(active_unprot) == 1:
                m_key = active_unprot[0]
                next_mod = dict(self.host_modality_counts)
                next_mod[m_key] = max(0, next_mod.get(m_key, 0) - dropped)
                next_unprot = dict(self.host_unprotected_modality_counts)
                next_unprot[m_key] = max(0, next_unprot.get(m_key, 0) - dropped)
                mod_counts = next_mod
                unprot_counts = next_unprot
            else:
                mod_counts = None
                unprot_counts = None
        else:
            mod_counts = None
            unprot_counts = None

        if updated_media_counts is not None:
            media_counts: tuple[int, ...] | None = updated_media_counts
        elif self.host_media_counts is None or num_out == self.num_tokens:
            media_counts = self.host_media_counts
        elif len(self.host_media_counts) == 1 and mod_counts is not None:
            media_sum = sum(c for m, c in mod_counts.items() if is_media_modality(m))
            media_counts = (media_sum,)
        else:
            media_counts = None

        return mod_counts, unprot_counts, media_counts

    def _derive_sample_counts(
        self,
        next_sample_valid: tuple[int, ...] | None,
        updated_sample_mod: tuple[Mapping[Modality, int], ...] | None = None,
    ) -> tuple[tuple[Mapping[Modality, int], ...] | None, tuple[Mapping[Modality, int], ...] | None]:
        if updated_sample_mod is not None:
            s_mod = tuple(dict(d) for d in updated_sample_mod)
            if self.host_sample_modality_counts is not None and self.host_sample_unprotected_modality_counts is not None:
                s_unprot = tuple(
                    {m: max(0, old_u.get(m, 0) - (old_m.get(m, 0) - new_m.get(m, 0))) for m in new_m}
                    for old_m, old_u, new_m in zip(self.host_sample_modality_counts, self.host_sample_unprotected_modality_counts, s_mod)
                )
                return s_mod, s_unprot
            return s_mod, None
        if (
            next_sample_valid is None
            or self.host_sample_valid_counts is None
            or self.host_sample_unprotected_modality_counts is None
        ):
            return None, None
        out_m: list[Mapping[Modality, int]] | None = [] if self.host_sample_modality_counts is not None else None
        out_u: list[Mapping[Modality, int]] = []
        for b, (old_v, new_v, old_u) in enumerate(
            zip(self.host_sample_valid_counts, next_sample_valid, self.host_sample_unprotected_modality_counts)
        ):
            drop_b = max(0, old_v - new_v)
            if drop_b == 0:
                out_u.append(dict(old_u))
                if out_m is not None and self.host_sample_modality_counts is not None:
                    out_m.append(dict(self.host_sample_modality_counts[b]))
                continue
            active_m = [m for m, c in old_u.items() if c > 0]
            if len(active_m) == 1:
                m0 = active_m[0]
                nxt_u = dict(old_u)
                nxt_u[m0] = max(0, nxt_u[m0] - drop_b)
                out_u.append(nxt_u)
                if out_m is not None and self.host_sample_modality_counts is not None:
                    nxt_m = dict(self.host_sample_modality_counts[b])
                    nxt_m[m0] = max(0, nxt_m.get(m0, 0) - drop_b)
                    out_m.append(nxt_m)
            else:
                return None, None
        return (tuple(out_m) if out_m is not None else None), tuple(out_u)

    def count(
        self,
        modalities: ModalityCode | Sequence[ModalityCode],
        *,
        unprotected: bool = False,
        sample: int | None = None,
    ) -> int | None:
        """Unified host-known token count lookup for single modality or modality collection (`None` if unknown)."""
        mods = (modalities,) if isinstance(modalities, int) else tuple(modalities)
        if sample is not None:
            if unprotected:
                if self.host_sample_unprotected_modality_counts is not None:
                    src = self.host_sample_unprotected_modality_counts[sample]
                elif (
                    self.host_sample_modality_counts is not None
                    and self.host_sample_protected_counts is not None
                    and self.host_sample_protected_counts[sample] == 0
                ):
                    src = self.host_sample_modality_counts[sample]
                else:
                    return None
            else:
                if self.host_sample_modality_counts is None:
                    return None
                src = self.host_sample_modality_counts[sample]
        else:
            if unprotected:
                if self.host_unprotected_modality_counts is not None:
                    src = self.host_unprotected_modality_counts
                elif self.host_modality_counts is not None and self.host_protected_count == 0:
                    src = self.host_modality_counts
                else:
                    return None
            else:
                if self.host_modality_counts is None:
                    return None
                src = self.host_modality_counts
        return sum(int(src.get(m, 0)) for m in mods)

    def any_present(
        self,
        modalities: ModalityCode | Sequence[ModalityCode],
        *,
        sample: int | None = None,
    ) -> bool:
        """Return True if any modality in `modalities` has >0 host-known tokens (conservatively True when counts unknown)."""
        c = self.count(modalities, unprotected=False, sample=sample)
        return True if c is None else (c > 0)

    def _scatter_compact_to_padded(
        self,
        *,
        next_ver: int,
        sample_counts: tuple[int, ...],
        compact_media: torch.Tensor,
        compact_chunk: torch.Tensor,
        compact_mod: torch.Tensor,
        compact_prot: torch.Tensor,
        compact_coords: torch.Tensor,
        compact_mass: torch.Tensor,
        mod_counts: Mapping[ModalityCode, int] | None,
        unprot_counts: Mapping[ModalityCode, int] | None,
        media_counts: tuple[int, ...] | None,
        new_merge_unit: int,
        updated_sample_mod: tuple[Mapping[ModalityCode, int], ...] | None = None,
        updated_chunk_counts: tuple[int, ...] | None = None,
        protected_count_override: int | None = None,
        sample_prot_override: tuple[int, ...] | None = None,
    ) -> tuple[ModalityMap, torch.Tensor, int]:
        dev = self.device
        s_out = max(sample_counts) if sample_counts else 0
        grid_out = self.batch_size * s_out
        dst_slots = compute_padded_slot_indices(self.batch_size, s_out, sample_counts, self.pad_side, dev)
        valid_total = sum(sample_counts)

        sample_id = torch.arange(self.batch_size, device=dev, dtype=torch.int64).repeat_interleave(s_out)
        media_id = torch.full((grid_out,), -1, dtype=torch.int64, device=dev)
        chunk_id = torch.zeros((grid_out,), dtype=torch.int64, device=dev)
        modality = torch.full((grid_out,), int(Modality.PAD), dtype=torch.int8, device=dev)
        valid_mask = torch.zeros((grid_out,), dtype=torch.bool, device=dev)
        protected = torch.zeros((grid_out,), dtype=torch.bool, device=dev)
        coords = torch.zeros((compact_coords.shape[0], grid_out), dtype=compact_coords.dtype, device=dev)
        mass = torch.zeros((grid_out,), dtype=torch.float32, device=dev)

        if valid_total > 0:
            media_id.scatter_(0, dst_slots, compact_media)
            chunk_id.scatter_(0, dst_slots, compact_chunk)
            modality.scatter_(0, dst_slots, compact_mod)
            valid_mask.scatter_(0, dst_slots, torch.ones(valid_total, dtype=torch.bool, device=dev))
            protected.scatter_(0, dst_slots, compact_prot)
            coords.index_copy_(1, dst_slots, compact_coords)
            mass.scatter_(0, dst_slots, compact_mass)

        s_mod_out, s_unprot_out = self._derive_sample_counts(sample_counts, updated_sample_mod)
        next_m_prot = (
            self.host_media_protected_counts
            if (media_counts is not None and self.host_media_protected_counts is not None and len(media_counts) == len(self.host_media_protected_counts))
            else None
        )
        next_chunks = (
            updated_chunk_counts
            if updated_chunk_counts is not None
            else (self.host_chunk_counts if valid_total == self.host_valid_count else None)
        )
        next_c_prot = (
            self.host_chunk_protected_counts
            if (next_chunks is not None and self.host_chunk_protected_counts is not None and len(next_chunks) == len(self.host_chunk_protected_counts))
            else None
        )
        new_map = ModalityMap(
            domain=self.domain, version=next_ver, layout="padded_3d", batch_size=self.batch_size, seq_len=s_out,
            sample_id=sample_id, media_id=media_id, chunk_id=chunk_id, modality=modality,
            valid_mask=valid_mask, protected=protected, native_coords=coords, mass=mass,
            host_valid_count=valid_total,
            host_protected_count=self.host_protected_count if protected_count_override is None else protected_count_override,
            host_modality_counts=mod_counts, host_unprotected_modality_counts=unprot_counts,
            host_media_counts=media_counts, pad_side=self.pad_side, merge_unit=new_merge_unit, merge_group_id=None,
            host_sample_valid_counts=sample_counts,
            host_sample_protected_counts=self.host_sample_protected_counts if sample_prot_override is None else sample_prot_override,
            host_sample_unprotected_modality_counts=s_unprot_out, host_sample_modality_counts=s_mod_out,
            host_media_protected_counts=next_m_prot,
            host_chunk_counts=next_chunks,
            host_chunk_protected_counts=next_c_prot,
            host_chunk_media_ids=self.host_chunk_media_ids if next_chunks is not None else None,
        )
        return new_map, dst_slots, grid_out

    def _resolve_eff_sample_counts(self, num_valid_out: int, sample_counts: tuple[int, ...] | None) -> tuple[int, ...] | None:
        if sample_counts is not None:
            if len(sample_counts) != self.batch_size:
                raise ConfigValidationError(
                    f"sample_counts length {len(sample_counts)} != batch_size {self.batch_size}."
                )
            return sample_counts
        if self.batch_size == 1:
            return (num_valid_out,)
        if self.layout == "padded_3d":
            raise ConfigValidationError(
                "B > 1 padded_3d TokenPrune requires host-known sample_counts (populated automatically by SingleSitePruner / TokenMergePruner)."
            )
        return None

    def _derive_media_from_chunks(
        self,
        updated_media_counts: tuple[int, ...] | None,
        updated_chunk_counts: tuple[int, ...] | None,
    ) -> tuple[int, ...] | None:
        if updated_media_counts is not None or updated_chunk_counts is None or self.host_chunk_media_ids is None:
            return updated_media_counts
        if len(updated_chunk_counts) != len(self.host_chunk_media_ids) or self.host_media_counts is None:
            return updated_media_counts
        acc = [0] * len(self.host_media_counts)
        for c_cnt, m_id in zip(updated_chunk_counts, self.host_chunk_media_ids):
            if 0 <= m_id < len(acc):
                acc[m_id] += int(c_cnt)
        return tuple(acc)

    def apply_select(
        self,
        keep_indices: torch.Tensor,
        *,
        new_version: int | None = None,
        repack_merger_unit: bool = False,
        updated_modality_counts: Mapping[Modality, int] | None = None,
        updated_media_counts: tuple[int, ...] | None = None,
        updated_chunk_counts: tuple[int, ...] | None = None,
        sample_counts: tuple[int, ...] | None = None,
        updated_sample_modality_counts: tuple[Mapping[Modality, int], ...] | None = None,
    ) -> tuple[ModalityMap, LayoutDelta]:
        """Select surviving 1D slots in source order without GPU->CPU sync."""
        keep = keep_indices.to(dtype=torch.int64, device=self.device)
        num_in = self.num_tokens
        num_valid_out = int(keep.shape[0])
        next_ver = (self.version + 1) if new_version is None else new_version
        eff_sc = self._resolve_eff_sample_counts(num_valid_out, sample_counts)
        new_merge_unit = 1 if repack_merger_unit else self.merge_unit
        eff_media_in = self._derive_media_from_chunks(updated_media_counts, updated_chunk_counts)
        mod_counts, unprot_counts, media_counts = self._derive_updated_host_counts(
            num_valid_out, updated_modality_counts, eff_media_in
        )

        if self.layout == "padded_3d" and eff_sc is not None and (self.batch_size > 1 or max(eff_sc) != num_valid_out):
            new_map, dst_slots, grid_out = self._scatter_compact_to_padded(
                next_ver=next_ver,
                sample_counts=eff_sc,
                compact_media=self.media_id.index_select(0, keep),
                compact_chunk=self.chunk_id.index_select(0, keep),
                compact_mod=self.modality.index_select(0, keep),
                compact_prot=self.protected.index_select(0, keep),
                compact_coords=self.native_coords.index_select(1, keep),
                compact_mass=self.mass.index_select(0, keep),
                mod_counts=mod_counts,
                unprot_counts=unprot_counts,
                media_counts=media_counts,
                new_merge_unit=new_merge_unit,
                updated_sample_mod=updated_sample_modality_counts,
                updated_chunk_counts=updated_chunk_counts,
            )
            old_to_new = torch.full((num_in,), -1, dtype=torch.int64, device=self.device)
            grid_rep = torch.full((grid_out,), -1, dtype=torch.int64, device=self.device)
            if num_valid_out > 0:
                old_to_new.scatter_(0, keep, dst_slots)
                grid_rep.scatter_(0, dst_slots, keep)
            delta = LayoutDelta.from_old_to_new(
                src_domain=self.domain, src_version=self.version, dst_domain=self.domain, dst_version=next_ver,
                num_in=num_in, num_out=grid_out, old_to_new=old_to_new, rep_old=grid_rep,
            )
            return new_map, delta

        old_to_new = torch.full((num_in,), -1, dtype=torch.int64, device=self.device)
        if num_valid_out > 0:
            old_to_new.scatter_(0, keep, torch.arange(num_valid_out, dtype=torch.int64, device=self.device))

        delta = LayoutDelta.from_old_to_new(
            src_domain=self.domain, src_version=self.version, dst_domain=self.domain, dst_version=next_ver,
            num_in=num_in, num_out=num_valid_out, old_to_new=old_to_new, rep_old=keep,
        )
        new_seq_len = (num_valid_out // self.batch_size) if self.layout == "padded_3d" else None

        next_group_id = None
        if new_merge_unit > 1 and num_valid_out % new_merge_unit == 0:
            next_group_id = torch.arange(
                num_valid_out // new_merge_unit, dtype=torch.int64, device=self.device
            ).repeat_interleave(new_merge_unit)
        elif not repack_merger_unit and self.merge_group_id is not None:
            next_group_id = self.merge_group_id.index_select(0, keep)

        s_mod_out, s_unprot_out = self._derive_sample_counts(eff_sc, updated_sample_modality_counts)
        next_m_prot = (
            self.host_media_protected_counts
            if (media_counts is not None and self.host_media_protected_counts is not None and len(media_counts) == len(self.host_media_protected_counts))
            else None
        )
        next_chunks = updated_chunk_counts if updated_chunk_counts is not None else (
            self.host_chunk_counts if num_valid_out == self.num_tokens else None
        )
        next_c_prot = (
            self.host_chunk_protected_counts
            if (next_chunks is not None and self.host_chunk_protected_counts is not None and len(next_chunks) == len(self.host_chunk_protected_counts))
            else None
        )
        new_map = ModalityMap(
            domain=self.domain, version=next_ver, layout=self.layout, batch_size=self.batch_size, seq_len=new_seq_len,
            sample_id=self.sample_id.index_select(0, keep), media_id=self.media_id.index_select(0, keep),
            chunk_id=self.chunk_id.index_select(0, keep), modality=self.modality.index_select(0, keep),
            valid_mask=self.valid_mask.index_select(0, keep), protected=self.protected.index_select(0, keep),
            native_coords=self.native_coords.index_select(1, keep), mass=self.mass.index_select(0, keep),
            host_valid_count=num_valid_out, host_protected_count=self.host_protected_count,
            host_modality_counts=mod_counts, host_unprotected_modality_counts=unprot_counts,
            host_media_counts=media_counts, pad_side=self.pad_side, merge_unit=new_merge_unit, merge_group_id=next_group_id,
            host_sample_valid_counts=eff_sc, host_sample_protected_counts=self.host_sample_protected_counts,
            host_sample_unprotected_modality_counts=s_unprot_out, host_sample_modality_counts=s_mod_out,
            host_media_protected_counts=next_m_prot,
            host_chunk_counts=next_chunks, host_chunk_protected_counts=next_c_prot,
            host_chunk_media_ids=self.host_chunk_media_ids if next_chunks is not None else None,
        )
        return new_map, delta

    def apply_merge(
        self,
        src_to_dst: torch.Tensor,
        weights: torch.Tensor | None,
        *,
        num_out: int,
        position_policy: str,
        rep_indices: torch.Tensor | None = None,
        new_version: int | None = None,
        updated_modality_counts: Mapping[Modality, int] | None = None,
        updated_media_counts: tuple[int, ...] | None = None,
        updated_chunk_counts: tuple[int, ...] | None = None,
        sample_counts: tuple[int, ...] | None = None,
        updated_sample_modality_counts: tuple[Mapping[Modality, int], ...] | None = None,
    ) -> tuple[ModalityMap, LayoutDelta, torch.Tensor]:
        """Update `ModalityMap` for `LinearMerge` using sentinel-guarded GPU ops."""
        dev = self.device
        num_in = self.num_tokens
        next_ver = (self.version + 1) if new_version is None else new_version
        dst_i64 = src_to_dst.to(device=dev, dtype=torch.int64)
        valid = dst_i64 >= 0
        safe_dst = torch.where(valid, dst_i64, torch.full_like(dst_i64, num_out))
        eff_sc = self._resolve_eff_sample_counts(num_out, sample_counts)

        # Compute representative source index per output slot [0..num_out-1] using sentinel slot `num_out`.
        if rep_indices is not None:
            r_in = rep_indices.to(device=dev, dtype=torch.int64)
            reps_raw = torch.where((r_in >= 0) & (r_in < num_in), r_in, torch.full_like(r_in, -1))
        else:
            src_pos = torch.arange(num_in, device=dev, dtype=torch.int64)
            if position_policy == "last_source":
                rep_buf = torch.full((num_out + 1,), -1, dtype=torch.int64, device=dev)
                rep_buf.scatter_reduce_(
                    0,
                    safe_dst,
                    torch.where(valid, src_pos, torch.full_like(src_pos, -1)),
                    reduce="amax",
                    include_self=True,
                )
                reps_raw = rep_buf[:num_out]
            else:
                rep_buf = torch.full((num_out + 1,), num_in, dtype=torch.int64, device=dev)
                rep_buf.scatter_reduce_(
                    0,
                    safe_dst,
                    torch.where(valid, src_pos, torch.full_like(src_pos, num_in)),
                    reduce="amin",
                    include_self=True,
                )
                reps_raw = torch.where(rep_buf[:num_out] < num_in, rep_buf[:num_out], torch.full_like(rep_buf[:num_out], -1))
        reps = reps_raw.clamp(0, max(0, num_in - 1))

        # Mass conservation via sentinel-guarded scatter_add_.
        mass_buf = torch.zeros(num_out + 1, dtype=torch.float32, device=dev)
        mass_buf.scatter_add_(0, safe_dst, torch.where(valid, self.mass, torch.zeros_like(self.mass)))
        new_mass = mass_buf[:num_out]

        if position_policy == "weighted_mean":
            if weights is None:
                cnt_buf = torch.zeros(num_out + 1, dtype=torch.float32, device=dev)
                cnt_buf.scatter_add_(0, safe_dst, valid.to(torch.float32))
                denom = cnt_buf.gather(0, safe_dst).clamp(min=1.0)
                eff_w = torch.where(valid, 1.0 / denom, torch.zeros_like(denom))
            else:
                w_f32 = torch.where(valid, weights.to(device=dev, dtype=torch.float32), 0.0)
                w_sum_buf = torch.zeros(num_out + 1, dtype=torch.float32, device=dev)
                w_sum_buf.scatter_add_(0, safe_dst, w_f32)
                denom = w_sum_buf.gather(0, safe_dst).clamp(min=1e-12)
                eff_w = torch.where(valid, w_f32 / denom, torch.zeros_like(w_f32))
            coord_channels = self.native_coords.shape[0]
            coord_buf = torch.zeros((coord_channels, num_out + 1), dtype=torch.float32, device=dev)
            weighted_src = self.native_coords.to(torch.float32) * eff_w.unsqueeze(0)
            coord_buf.index_add_(1, safe_dst, weighted_src)
            new_coords = coord_buf[:, :num_out]
        else:
            new_coords = self.native_coords.index_select(1, reps)

        eff_media_in = self._derive_media_from_chunks(updated_media_counts, updated_chunk_counts)
        mod_counts, unprot_counts, media_counts = self._derive_updated_host_counts(
            num_out, updated_modality_counts, eff_media_in
        )

        if self.layout == "padded_3d" and eff_sc is not None and (self.batch_size > 1 or max(eff_sc) != num_out):
            new_map, dst_slots, grid_out = self._scatter_compact_to_padded(
                next_ver=next_ver,
                sample_counts=eff_sc,
                compact_media=self.media_id.index_select(0, reps),
                compact_chunk=self.chunk_id.index_select(0, reps),
                compact_mod=self.modality.index_select(0, reps),
                compact_prot=self.protected.index_select(0, reps),
                compact_coords=new_coords,
                compact_mass=new_mass,
                mod_counts=mod_counts,
                unprot_counts=unprot_counts,
                media_counts=media_counts,
                new_merge_unit=1,
                updated_sample_mod=updated_sample_modality_counts,
                updated_chunk_counts=updated_chunk_counts,
            )
            pad_slots = torch.cat([dst_slots, torch.full((1,), -1, dtype=torch.int64, device=dev)], dim=0)
            remapped = torch.where(valid, pad_slots.gather(0, safe_dst), torch.full_like(dst_i64, -1))
            base_delta = LayoutDelta.from_old_to_new(
                src_domain=self.domain,
                src_version=self.version,
                dst_domain=self.domain,
                dst_version=next_ver,
                num_in=num_in,
                num_out=num_out,
                old_to_new=dst_i64,
            )
            grid_rep = torch.full((grid_out,), -1, dtype=torch.int64, device=dev)
            if num_out > 0:
                grid_rep.scatter_(0, dst_slots, reps_raw)
            delta = LayoutDelta(
                src_domain=self.domain, src_version=self.version, dst_domain=self.domain, dst_version=next_ver,
                num_in=num_in, num_out=grid_out, old_to_new=remapped, status=base_delta.status, rep_old=grid_rep,
            )
            return new_map, delta, reps

        delta = LayoutDelta.from_old_to_new(
            src_domain=self.domain, src_version=self.version, dst_domain=self.domain, dst_version=next_ver,
            num_in=num_in, num_out=num_out, old_to_new=dst_i64, rep_old=reps_raw,
        )
        new_seq_len = (num_out // self.batch_size) if self.layout == "padded_3d" else None

        s_mod_out, s_unprot_out = self._derive_sample_counts(eff_sc, updated_sample_modality_counts)
        next_m_prot = (
            self.host_media_protected_counts
            if (media_counts is not None and self.host_media_protected_counts is not None and len(media_counts) == len(self.host_media_protected_counts))
            else None
        )
        next_chunks = updated_chunk_counts if updated_chunk_counts is not None else (
            self.host_chunk_counts if num_out == self.num_tokens else None
        )
        new_map = ModalityMap(
            domain=self.domain,
            version=next_ver,
            layout=self.layout,
            batch_size=self.batch_size,
            seq_len=new_seq_len,
            sample_id=self.sample_id.index_select(0, reps),
            media_id=self.media_id.index_select(0, reps),
            chunk_id=self.chunk_id.index_select(0, reps),
            modality=self.modality.index_select(0, reps),
            valid_mask=self.valid_mask.index_select(0, reps) & (reps_raw >= 0),
            protected=self.protected.index_select(0, reps),
            native_coords=new_coords,
            mass=new_mass,
            host_valid_count=num_out,
            host_protected_count=self.host_protected_count,
            host_modality_counts=mod_counts,
            host_unprotected_modality_counts=unprot_counts,
            host_media_counts=media_counts,
            pad_side=self.pad_side,
            merge_unit=1,
            merge_group_id=None,
            host_sample_valid_counts=eff_sc,
            host_sample_protected_counts=self.host_sample_protected_counts,
            host_sample_unprotected_modality_counts=s_unprot_out,
            host_sample_modality_counts=s_mod_out,
            host_media_protected_counts=next_m_prot,
            host_chunk_counts=next_chunks,
            host_chunk_media_ids=self.host_chunk_media_ids if next_chunks is not None else None,
            host_chunk_protected_counts=(
                self.host_chunk_protected_counts
                if (next_chunks is not None and self.host_chunk_protected_counts is not None and len(next_chunks) == len(self.host_chunk_protected_counts))
                else None
            ),
        )
        return new_map, delta, reps

    def apply_restore(
        self,
        *,
        anchor_map: ModalityMap,
        bubble_delta: LayoutDelta,
        new_version: int | None = None,
        allow_missing: bool = False,
        pending_checks: list[tuple[torch.Tensor, str]] | None = None,
    ) -> tuple[ModalityMap, LayoutDelta, torch.Tensor]:
        """Restore `self` back to `anchor_map` topology via one-to-many broadcast (`new_to_old`)."""
        dev = self.device
        next_ver = (self.version + 1) if new_version is None else new_version
        anc = anchor_map.to_device(dev)
        new_to_old = bubble_delta.old_to_new.to(device=dev, dtype=torch.int64)
        if int(new_to_old.shape[0]) != anc.num_tokens:
            raise ConfigValidationError(
                f"Restore bubble_delta length {int(new_to_old.shape[0])} != anchor_map length {anc.num_tokens}."
            )
        if not allow_missing:
            ok_all = ((new_to_old >= 0) | (~anc.valid_mask)).all()
            msg_res = "TokenPrune(kind='restore') cannot restore tokens that were permanently dropped without a representative."
            if torch.compiler.is_compiling():
                torch._assert_async(ok_all)
            elif new_to_old.is_cuda and pending_checks is not None:
                pending_checks.append((ok_all, msg_res))
            elif not bool(ok_all):  # check_public: allow-cold-sync
                raise ConfigValidationError(msg_res)

        bypass_idx = torch.where(
            anc.valid_mask,
            torch.arange(anc.num_tokens, dtype=torch.int64, device=dev),
            torch.full((anc.num_tokens,), -1, dtype=torch.int64, device=dev),
        )
        bypass_st = torch.where(
            anc.valid_mask,
            torch.zeros((anc.num_tokens,), dtype=torch.int8, device=dev),
            torch.full((anc.num_tokens,), int(DeltaStatus.DROPPED), dtype=torch.int8, device=dev),
        )
        delta = LayoutDelta(
            src_domain=self.domain, src_version=self.version, dst_domain=self.domain, dst_version=next_ver,
            num_in=anc.num_tokens, num_out=anc.num_tokens, old_to_new=bypass_idx, status=bypass_st,
            restore_from_node=(anc.domain, anc.version), new_to_old=new_to_old, rep_old=bypass_idx,
        )
        return replace(anc, version=next_ver), delta, new_to_old

    def apply_mix(
        self,
        row_idx: torch.Tensor,
        col_idx: torch.Tensor,
        weights: torch.Tensor | None,
        *,
        num_out: int,
        position_policy: str,
        rep_indices: torch.Tensor | None = None,
        custom_values_used: bool = False,
        new_version: int | None = None,
        updated_modality_counts: Mapping[Modality, int] | None = None,
        updated_media_counts: tuple[int, ...] | None = None,
        updated_chunk_counts: tuple[int, ...] | None = None,
        sample_counts: tuple[int, ...] | None = None,
        updated_sample_modality_counts: tuple[Mapping[Modality, int], ...] | None = None,
    ) -> tuple[ModalityMap, LayoutDelta, torch.Tensor]:
        return apply_mix_mmap(
            self,
            row_idx,
            col_idx,
            weights,
            num_out=num_out,
            position_policy=position_policy,
            rep_indices=rep_indices,
            custom_values_used=custom_values_used,
            new_version=new_version,
            updated_modality_counts=updated_modality_counts,
            updated_media_counts=updated_media_counts,
            updated_chunk_counts=updated_chunk_counts,
            sample_counts=sample_counts,
            updated_sample_modality_counts=updated_sample_modality_counts,
        )


__all__ = [
    "DeltaStatus",
    "LayoutDelta",
    "LayoutGraph",
    "Modality",
    "ModalityMap",
    "ResolvedPositions",
    "compute_padded_slot_indices",
    "project_group_merge",
    "project_group_select",
    "resolve_positions",
]
