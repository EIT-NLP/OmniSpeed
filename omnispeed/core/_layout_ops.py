# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Lineage DAG (`LayoutGraph`), `resolve_positions`, and group-quotient projection helpers.

Layer L1 (`omnispeed.core`): depends ONLY on Python standard library and `torch`.
Extracted from `omnispeed.core.layout` and re-exported there for 100% compatibility.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from collections import deque
from typing import TYPE_CHECKING

import torch

from omnispeed.core.types import ConfigValidationError

if TYPE_CHECKING:
    from omnispeed.core.layout import LayoutDelta, ModalityMap, ResolvedPositions


def compute_padded_slot_indices(
    batch_size: int,
    seq_len: int,
    sample_counts: tuple[int, ...],
    pad_side: str,
    device: torch.device,
) -> torch.Tensor:
    """Build zero-sync flat `int64` slot indices `[sum(sample_counts)]` inside `[batch_size, seq_len]`."""
    with torch.inference_mode(False):
        if seq_len <= 0 or not sample_counts or sum(sample_counts) == 0:
            return torch.empty(0, dtype=torch.int64, device=device)
        spans: list[torch.Tensor] = []
        for b, cnt in enumerate(sample_counts):
            if cnt <= 0:
                continue
            start = (b * seq_len + (seq_len - cnt)) if pad_side == "left" else (b * seq_len)
            end = start + cnt
            spans.append(
                torch.full((1,), start, dtype=torch.int64, device=device)
                if cnt == 1
                else torch.arange(start, end, dtype=torch.int64, device=device)
            )
        if not spans:
            return torch.empty(0, dtype=torch.int64, device=device)
        return spans[0] if len(spans) == 1 else torch.cat(spans, dim=0)


def project_group_select(keep_indices: torch.Tensor, unit_ratio: int) -> torch.Tensor:
    """Project `unit_ratio`-aligned patch `keep_indices` onto post-merger quotient slots (`keep[::u] // u`)."""
    if unit_ratio <= 1:
        return keep_indices
    n = int(keep_indices.shape[0])
    if n % unit_ratio != 0:
        raise ConfigValidationError(
            f"Co-indexed quotient Select requires keep_indices length {n} divisible by unit_ratio={unit_ratio}."
        )
    if n == 0:
        return keep_indices
    if keep_indices.device.type == "cpu":
        grp_mat = torch.div(keep_indices.view(-1, unit_ratio), unit_ratio, rounding_mode="floor")
        if not bool((grp_mat == grp_mat[:, :1]).all()):  # check_public: allow-cold-sync
            raise ConfigValidationError(
                f"Co-indexed quotient Select requires every {unit_ratio}-token block in keep_indices to stay within one intact merge_unit group."
            )
    return torch.div(keep_indices[::unit_ratio], unit_ratio, rounding_mode="floor")


def project_group_merge(
    src_to_dst: torch.Tensor,
    weights: torch.Tensor | None,
    num_out: int,
    unit_ratio: int,
) -> tuple[torch.Tensor, torch.Tensor | None, int]:
    """Project block-diagonal `unit_ratio`-aligned `LinearMerge` onto post-merger quotient slots."""
    if unit_ratio <= 1:
        return src_to_dst, weights, num_out
    n_in = int(src_to_dst.shape[0])
    if n_in % unit_ratio != 0 or num_out % unit_ratio != 0:
        raise ConfigValidationError(
            f"Co-indexed quotient LinearMerge requires num_in={n_in} and num_out={num_out} divisible by unit_ratio={unit_ratio}."
        )
    if n_in == 0:
        return src_to_dst[:0], (weights[:0] if weights is not None else None), 0
    grp_dst = src_to_dst.view(-1, unit_ratio)
    base_d = torch.div(grp_dst[:, 0], unit_ratio, rounding_mode="floor")
    q_dst = torch.where(grp_dst[:, 0] >= 0, base_d, torch.full_like(base_d, -1))
    q_w = weights.view(-1, unit_ratio).mean(dim=-1) if weights is not None else None
    return q_dst, q_w, num_out // unit_ratio


class LayoutGraph:
    """Per-request DAG of `LayoutDelta` edges supporting cross-domain and Restore resolution."""

    def __init__(self) -> None:
        self._edges: dict[tuple[str, int], list[LayoutDelta]] = {}
        self._maps: dict[tuple[str, int], ModalityMap] = {}
        self._latest_version: dict[str, int] = {}

    def reset(self) -> None:
        """Clear per-step token layout nodes and edges before a new forward step."""
        self._edges.clear()
        self._maps.clear()
        self._latest_version.clear()

    def reset_domain(self, domain: str) -> None:
        """Clear all versioned maps and incident lineage edges for `domain` before re-entering a reusable tower."""
        for k in [k for k in self._maps if k[0] == domain]:
            self._maps.pop(k, None)
        for sk in list(self._edges):
            if sk[0] == domain:
                self._edges.pop(sk, None)
            else:
                kept = [e for e in self._edges[sk] if e.dst_domain != domain]
                if kept:
                    self._edges[sk] = kept
                else:
                    self._edges.pop(sk, None)
        self._latest_version.pop(domain, None)

    def register_map(self, modality_map: ModalityMap) -> None:
        key = (modality_map.domain, modality_map.version)
        self._maps[key] = modality_map
        prev = self._latest_version.get(modality_map.domain, -1)
        if modality_map.version >= prev:
            self._latest_version[modality_map.domain] = modality_map.version

    def add_edge(self, delta: LayoutDelta, dst_map: ModalityMap | None = None) -> None:
        src_key = (delta.src_domain, delta.src_version)
        self._edges.setdefault(src_key, []).append(delta)
        if dst_map is not None:
            self.register_map(dst_map)
        else:
            prev = self._latest_version.get(delta.dst_domain, -1)
            if delta.dst_version > prev:
                self._latest_version[delta.dst_domain] = delta.dst_version

    def latest_version(self, domain: str) -> int:
        if domain not in self._latest_version:
            raise ConfigValidationError(f"Unknown layout domain {domain!r}.")
        return self._latest_version[domain]

    def get_map(self, domain: str, version: int | None = None) -> ModalityMap:
        ver = self.latest_version(domain) if version is None else version
        key = (domain, ver)
        if key not in self._maps:
            raise ConfigValidationError(f"No ModalityMap registered for ({domain!r}, v{ver}).")
        return self._maps[key]

    def compose_path(
        self,
        src_domain: str,
        src_version: int,
        target_domain: str,
        target_version: int | None = None,
    ) -> LayoutDelta:
        from omnispeed.core.layout import LayoutDelta

        dst_ver = self.latest_version(target_domain) if target_version is None else target_version
        start = (src_domain, src_version)
        goal = (target_domain, dst_ver)
        if start == goal:
            src_map = self.get_map(src_domain, src_version)
            n = src_map.num_tokens
            ident = torch.arange(n, dtype=torch.int64, device=src_map.device)
            return LayoutDelta(
                src_domain=src_domain,
                src_version=src_version,
                dst_domain=target_domain,
                dst_version=dst_ver,
                num_in=n,
                num_out=n,
                old_to_new=ident,
                status=torch.zeros((n,), dtype=torch.int8, device=src_map.device),
                rep_old=ident,
            )

        queue: deque[tuple[tuple[str, int], list[LayoutDelta]]] = deque([(start, [])])
        visited: set[tuple[str, int]] = {start}
        found_edges: list[LayoutDelta] | None = None

        bypass_edges: dict[tuple[str, int], list[LayoutDelta]] = {}
        for edge_list in self._edges.values():
            for edge in edge_list:
                if edge.restore_from_node is not None:
                    bypass_edges.setdefault(edge.restore_from_node, []).append(edge)

        while queue:
            curr, path = queue.popleft()
            candidates: list[LayoutDelta] = []
            for b_edge in bypass_edges.get(curr, ()):
                candidates.append(
                    LayoutDelta(
                        src_domain=curr[0],
                        src_version=curr[1],
                        dst_domain=b_edge.dst_domain,
                        dst_version=b_edge.dst_version,
                        num_in=b_edge.num_in,
                        num_out=b_edge.num_out,
                        old_to_new=b_edge.old_to_new,
                        status=b_edge.status,
                        rep_old=b_edge.rep_old,
                    )
                )
            for edge in self._edges.get(curr, ()):
                if edge.restore_from_node is not None and edge.new_to_old is not None:
                    continue
                candidates.append(edge)

            for edge in candidates:
                nxt = (edge.dst_domain, edge.dst_version)
                next_path = [*path, edge]
                if nxt == goal:
                    found_edges = next_path
                    queue.clear()
                    break
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append((nxt, next_path))

        if found_edges is None:
            raise ConfigValidationError(
                f"Cannot resolve lineage from ({src_domain!r}, v{src_version}) to "
                f"({target_domain!r}, v{dst_ver}); path does not exist or crosses a one-to-many Restore boundary."
            )

        acc = found_edges[0]
        for step in found_edges[1:]:
            acc = LayoutDelta.compose(acc, step)
        return acc

    def project_mass(
        self,
        src_domain: str,
        src_version: int,
        values: torch.Tensor,
        *,
        target_domain: str,
        target_version: int | None = None,
    ) -> torch.Tensor:
        """Project an extensive 1D mass tensor along lineage edges, conserving total mass across `Restore` boundaries.

        Along many-to-one `Select/Merge` edges, sums source mass into each destination slot.
        Along one-to-many `Restore` edges (`new_to_old` present), evenly splits each cluster's mass
        across its restored multiplicity (`A_c / m_c`, zero-sync via tail sentinel slot) so total mass is conserved.
        """
        dst_ver = self.latest_version(target_domain) if target_version is None else target_version
        start = (src_domain, src_version)
        goal = (target_domain, dst_ver)
        cur = values.reshape(-1).to(dtype=torch.float32)
        dev = cur.device
        if start == goal:
            return cur

        queue: deque[tuple[tuple[str, int], list[LayoutDelta]]] = deque([(start, [])])
        visited: set[tuple[str, int]] = {start}
        found_edges: list[LayoutDelta] | None = None

        while queue:
            curr, path = queue.popleft()
            for edge in self._edges.get(curr, ()):
                nxt = (edge.dst_domain, edge.dst_version)
                next_path = [*path, edge]
                if nxt == goal:
                    found_edges = next_path
                    queue.clear()
                    break
                if nxt not in visited:
                    visited.add(nxt)
                    queue.append((nxt, next_path))

        if found_edges is None:
            raise ConfigValidationError(
                f"Cannot project mass from ({src_domain!r}, v{src_version}) to "
                f"({target_domain!r}, v{dst_ver}); no directed lineage path exists."
            )

        for edge in found_edges:
            if edge.restore_from_node is not None and edge.new_to_old is not None:
                n_src = int(cur.shape[0])
                n2o = edge.new_to_old.to(device=dev, dtype=torch.int64)
                valid = (n2o >= 0) & (n2o < n_src)
                safe_src = torch.where(valid, n2o, torch.full_like(n2o, n_src))
                ones = torch.where(valid, torch.ones_like(n2o, dtype=torch.float32), 0.0)
                counts = torch.zeros(n_src + 1, dtype=torch.float32, device=dev).scatter_add(0, safe_src, ones)
                per_src = torch.zeros(n_src + 1, dtype=torch.float32, device=dev)
                per_src[:n_src] = cur / counts[:n_src].clamp(min=1.0)
                cur = torch.where(valid, per_src.index_select(0, safe_src), 0.0)
            else:
                o2n = edge.old_to_new.to(device=dev, dtype=torch.int64)
                valid = (o2n >= 0) & (o2n < edge.num_out)
                safe_dst = torch.where(valid, o2n, torch.full_like(o2n, edge.num_out))
                vals = torch.where(valid, cur, 0.0)
                cur = torch.zeros(edge.num_out + 1, dtype=torch.float32, device=dev).scatter_add(0, safe_dst, vals)[
                    : edge.num_out
                ]
        return cur


def resolve_positions(
    graph: LayoutGraph,
    src_domain: str,
    src_version: int,
    indices: torch.Tensor,
    *,
    target_domain: str,
    target_version: int | None = None,
) -> ResolvedPositions:
    """Stateless GPU-tensor coordinate lookup across multi-site transformations."""
    from omnispeed.core.layout import ResolvedPositions

    dst_ver = graph.latest_version(target_domain) if target_version is None else target_version
    delta = graph.compose_path(src_domain, src_version, target_domain, dst_ver)
    dst_map = graph.get_map(target_domain, dst_ver)
    src_map = graph.get_map(src_domain, src_version)

    q_idx = indices.to(device=delta.old_to_new.device, dtype=torch.int64)
    flat_dst = delta.old_to_new.index_select(0, q_idx)
    st = delta.status.index_select(0, q_idx)
    src_samples = src_map.sample_id.to(device=q_idx.device).index_select(0, q_idx)

    valid = flat_dst >= 0
    if dst_map.layout == "padded_3d" and dst_map.seq_len is not None and dst_map.seq_len > 0:
        seq_pos = torch.where(
            valid,
            flat_dst % dst_map.seq_len,
            torch.full_like(flat_dst, -1),
        )
    else:
        seq_pos = flat_dst

    return ResolvedPositions(
        flat_indices=flat_dst,
        sample_ids=src_samples,
        seq_positions=seq_pos,
        status=st,
    )


def apply_mix_mmap(
    mmap: ModalityMap,
    row_idx: torch.Tensor,
    col_idx: torch.Tensor,
    weights: torch.Tensor | None,
    *,
    num_out: int,
    position_policy: str,
    rep_indices: torch.Tensor | None = None,
    custom_values_used: bool = False,
    new_version: int | None = None,
    updated_modality_counts: object = None,
    updated_media_counts: tuple[int, ...] | None = None,
    updated_chunk_counts: tuple[int, ...] | None = None,
    sample_counts: tuple[int, ...] | None = None,
    updated_sample_modality_counts: object = None,
) -> tuple[ModalityMap, LayoutDelta, torch.Tensor]:
    """Zero-sync COO bipartite `mix` lineage & `ModalityMap` update."""
    from omnispeed.core.layout import DeltaStatus, LayoutDelta, ModalityMap as _MMap

    dev = mmap.device
    num_in = mmap.num_tokens
    next_ver = (mmap.version + 1) if new_version is None else new_version
    r_i64 = row_idx.to(device=dev, dtype=torch.int64)
    c_i64 = col_idx.to(device=dev, dtype=torch.int64)
    e_valid = (r_i64 >= 0) & (r_i64 < num_out) & (c_i64 >= 0) & (c_i64 < num_in)
    safe_r = torch.where(e_valid, r_i64, torch.full_like(r_i64, num_out))
    safe_c = torch.where(e_valid, c_i64, torch.full_like(c_i64, num_in))
    eff_sc = mmap._resolve_eff_sample_counts(num_out, sample_counts)

    in_deg = torch.zeros(num_out + 1, dtype=torch.int32, device=dev)
    out_deg = torch.zeros(num_in + 1, dtype=torch.int32, device=dev)
    ones_e = e_valid.to(torch.int32)
    in_deg.scatter_add_(0, safe_r, ones_e)
    out_deg.scatter_add_(0, safe_c, ones_e)

    o2n_buf = torch.full((num_in + 1,), num_out, dtype=torch.int64, device=dev)
    o2n_buf.scatter_reduce_(
        0, safe_c, torch.where(e_valid, r_i64, torch.full_like(r_i64, num_out)), reduce="amin", include_self=True
    )
    raw_o2n = o2n_buf[:num_in]
    has_dst = (out_deg[:num_in] > 0) & (raw_o2n < num_out)
    old_to_new = torch.where(has_dst, raw_o2n, torch.full_like(raw_o2n, -1))
    dst_in_deg = in_deg.gather(0, torch.where(has_dst, raw_o2n, torch.full_like(raw_o2n, num_out)))
    is_intact = has_dst & (out_deg[:num_in] == 1) & (dst_in_deg == 1) & (not custom_values_used)
    base_status = torch.where(
        ~has_dst,
        torch.full((num_in,), int(DeltaStatus.DROPPED), dtype=torch.int8, device=dev),
        torch.where(
            is_intact,
            torch.zeros((num_in,), dtype=torch.int8, device=dev),
            torch.full((num_in,), int(DeltaStatus.MERGED), dtype=torch.int8, device=dev),
        ),
    )

    if rep_indices is not None:
        r_in = rep_indices.to(device=dev, dtype=torch.int64)
        reps_raw = torch.where((r_in >= 0) & (r_in < num_in), r_in, torch.full_like(r_in, -1))
        # Ensure explicit anchor maps `old_to_new[reps[r]] = r` and promotes `DROPPED -> MERGED`:
        if num_out > 0 and num_in > 0:
            valid_rep = reps_raw >= 0
            o2n_pad = torch.cat([old_to_new, old_to_new.new_zeros(1)], dim=0)
            safe_rep = torch.where(valid_rep, reps_raw, torch.full_like(reps_raw, num_in))
            o2n_pad.scatter_(0, safe_rep, torch.arange(num_out, dtype=torch.int64, device=dev))
            old_to_new = o2n_pad[:num_in]
            st_pad = torch.cat([base_status, base_status.new_zeros(1)], dim=0)
            cur_st = st_pad.gather(0, safe_rep)
            upd_st = torch.where(
                valid_rep & (cur_st == int(DeltaStatus.DROPPED)),
                torch.full_like(cur_st, int(DeltaStatus.MERGED)),
                cur_st,
            )
            st_pad.scatter_(0, safe_rep, upd_st)
            base_status = st_pad[:num_in]
        reps = reps_raw.clamp(0, max(0, num_in - 1))
    elif position_policy == "last_source":
        rep_b = torch.full((num_out + 1,), -1, dtype=torch.int64, device=dev)
        rep_b.scatter_reduce_(0, safe_r, torch.where(e_valid, c_i64, torch.full_like(c_i64, -1)), reduce="amax", include_self=True)
        reps_raw = rep_b[:num_out]
        reps = reps_raw.clamp(0, max(0, num_in - 1))
    else:
        rep_b = torch.full((num_out + 1,), num_in, dtype=torch.int64, device=dev)
        rep_b.scatter_reduce_(
            0, safe_r, torch.where(e_valid, c_i64, torch.full_like(c_i64, num_in)), reduce="amin", include_self=True
        )
        reps_raw = torch.where(rep_b[:num_out] < num_in, rep_b[:num_out], torch.full_like(rep_b[:num_out], -1))
        reps = reps_raw.clamp(0, max(0, num_in - 1))

    w_e = torch.where(e_valid, weights.to(device=dev, dtype=torch.float32), 0.0) if weights is not None else e_valid.to(torch.float32)
    src_m = torch.cat([mmap.mass, torch.zeros(1, dtype=torch.float32, device=dev)], dim=0).gather(0, safe_c)
    mass_buf = torch.zeros(num_out + 1, dtype=torch.float32, device=dev)
    mass_buf.scatter_add_(0, safe_r, w_e * src_m)
    new_mass = mass_buf[:num_out]

    if position_policy == "weighted_mean" and num_out > 0:
        w_row_sum = torch.zeros(num_out + 1, dtype=torch.float32, device=dev)
        w_row_sum.scatter_add_(0, safe_r, w_e)
        norm_we = w_e / w_row_sum.gather(0, safe_r).clamp(min=1e-12)
        c_ch = int(mmap.native_coords.shape[0])
        pad_coords = torch.cat([mmap.native_coords.to(torch.float32), torch.zeros((c_ch, 1), dtype=torch.float32, device=dev)], dim=1)
        coord_buf = torch.zeros((c_ch, num_out + 1), dtype=torch.float32, device=dev)
        coord_buf.index_add_(1, safe_r, pad_coords.index_select(1, safe_c) * norm_we.unsqueeze(0))
        new_coords = coord_buf[:, :num_out]
    else:
        new_coords = mmap.native_coords.index_select(1, reps) if num_out > 0 else mmap.native_coords[:, :0]

    eff_media_in = mmap._derive_media_from_chunks(updated_media_counts, updated_chunk_counts)
    mod_counts, unprot_counts, media_counts = mmap._derive_updated_host_counts(
        num_out, updated_modality_counts, eff_media_in  # type: ignore[arg-type]
    )

    if mmap.layout == "padded_3d" and eff_sc is not None and (mmap.batch_size > 1 or max(eff_sc) != num_out):
        next_chunks_pad = updated_chunk_counts if updated_chunk_counts is not None else (
            mmap.host_chunk_counts if num_out == mmap.num_tokens else None
        )
        new_map, dst_slots, grid_out = mmap._scatter_compact_to_padded(
            next_ver=next_ver,
            sample_counts=eff_sc,
            compact_media=mmap.media_id.index_select(0, reps),
            compact_chunk=mmap.chunk_id.index_select(0, reps),
            compact_mod=mmap.modality.index_select(0, reps),
            compact_prot=mmap.protected.index_select(0, reps),
            compact_coords=new_coords,
            compact_mass=new_mass,
            mod_counts=mod_counts,
            unprot_counts=unprot_counts,
            media_counts=media_counts,
            new_merge_unit=1,
            updated_sample_mod=updated_sample_modality_counts,  # type: ignore[arg-type]
            updated_chunk_counts=next_chunks_pad,
        )
        pad_slots = torch.cat([dst_slots, torch.full((1,), -1, dtype=torch.int64, device=dev)], dim=0)
        remapped = torch.where(old_to_new >= 0, pad_slots.gather(0, old_to_new.clamp(0, num_out)), torch.full_like(old_to_new, -1))
        grid_rep = torch.full((grid_out,), -1, dtype=torch.int64, device=dev)
        if num_out > 0:
            grid_rep.scatter_(0, dst_slots, reps_raw)
        delta = LayoutDelta(
            src_domain=mmap.domain, src_version=mmap.version, dst_domain=mmap.domain, dst_version=next_ver,
            num_in=num_in, num_out=grid_out, old_to_new=remapped, status=base_status, rep_old=grid_rep,
        )
        return new_map, delta, reps

    delta = LayoutDelta(
        src_domain=mmap.domain, src_version=mmap.version, dst_domain=mmap.domain, dst_version=next_ver,
        num_in=num_in, num_out=num_out, old_to_new=old_to_new, status=base_status, rep_old=reps_raw,
    )
    new_seq_len = (num_out // mmap.batch_size) if mmap.layout == "padded_3d" else None
    s_mod_out, s_unprot_out = mmap._derive_sample_counts(eff_sc, updated_sample_modality_counts)  # type: ignore[arg-type]
    next_m_prot = (
        mmap.host_media_protected_counts
        if (media_counts is not None and mmap.host_media_protected_counts is not None and len(media_counts) == len(mmap.host_media_protected_counts))
        else None
    )
    next_chunks = updated_chunk_counts if updated_chunk_counts is not None else (
        mmap.host_chunk_counts if num_out == mmap.num_tokens else None
    )
    new_map = _MMap(
        domain=mmap.domain, version=next_ver, layout=mmap.layout, batch_size=mmap.batch_size, seq_len=new_seq_len,
        sample_id=mmap.sample_id.index_select(0, reps), media_id=mmap.media_id.index_select(0, reps),
        chunk_id=mmap.chunk_id.index_select(0, reps), modality=mmap.modality.index_select(0, reps),
        valid_mask=mmap.valid_mask.index_select(0, reps) & (reps_raw >= 0), protected=mmap.protected.index_select(0, reps),
        native_coords=new_coords, mass=new_mass, host_valid_count=num_out, host_protected_count=mmap.host_protected_count,
        host_modality_counts=mod_counts, host_unprotected_modality_counts=unprot_counts,
        host_media_counts=media_counts, pad_side=mmap.pad_side, merge_unit=1, merge_group_id=None,
        host_sample_valid_counts=eff_sc, host_sample_protected_counts=mmap.host_sample_protected_counts,
        host_sample_unprotected_modality_counts=s_unprot_out, host_sample_modality_counts=s_mod_out,
        host_media_protected_counts=next_m_prot, host_chunk_counts=next_chunks,
        host_chunk_media_ids=mmap.host_chunk_media_ids if next_chunks is not None else None,
        host_chunk_protected_counts=(
            mmap.host_chunk_protected_counts
            if (next_chunks is not None and mmap.host_chunk_protected_counts is not None and len(next_chunks) == len(mmap.host_chunk_protected_counts))
            else None
        ),
    )
    return new_map, delta, reps


def validate_modality_map_host_invariants(mmap: ModalityMap) -> None:
    """Validate O(B + M) host-side counting invariants on `ModalityMap` (zero GPU->CPU sync)."""
    n_tok = mmap.num_tokens
    if mmap.host_valid_count < 0 or mmap.host_valid_count > n_tok:
        raise ConfigValidationError(
            f"ModalityMap({mmap.domain!r}) host_valid_count={mmap.host_valid_count} out of [0, {n_tok}]."
        )
    if mmap.host_protected_count < 0 or mmap.host_protected_count > mmap.host_valid_count:
        raise ConfigValidationError(
            f"ModalityMap({mmap.domain!r}) host_protected_count={mmap.host_protected_count} > host_valid_count={mmap.host_valid_count}."
        )
    if mmap.host_modality_counts is not None:
        if any(v < 0 for v in mmap.host_modality_counts.values()) or sum(mmap.host_modality_counts.values()) != mmap.host_valid_count:
            raise ConfigValidationError(
                f"ModalityMap({mmap.domain!r}) sum(host_modality_counts)={sum(mmap.host_modality_counts.values())} != host_valid_count={mmap.host_valid_count}."
            )
    if mmap.host_unprotected_modality_counts is not None:
        exp_u = mmap.host_valid_count - mmap.host_protected_count
        if any(v < 0 for v in mmap.host_unprotected_modality_counts.values()) or sum(mmap.host_unprotected_modality_counts.values()) != exp_u:
            raise ConfigValidationError(
                f"ModalityMap({mmap.domain!r}) sum(host_unprotected_modality_counts)={sum(mmap.host_unprotected_modality_counts.values())} != {exp_u}."
            )
        if mmap.host_modality_counts is not None:
            for m_k, u_v in mmap.host_unprotected_modality_counts.items():
                tot_v = mmap.count(m_k) or 0
                if u_v > tot_v:
                    raise ConfigValidationError(
                        f"ModalityMap({mmap.domain!r}) unprotected count {u_v} > total {tot_v} for modality {m_k!r}."
                    )
    if mmap.host_sample_valid_counts is not None:
        if len(mmap.host_sample_valid_counts) != mmap.batch_size or any(c < 0 for c in mmap.host_sample_valid_counts) or sum(mmap.host_sample_valid_counts) != mmap.host_valid_count:
            raise ConfigValidationError(
                f"ModalityMap({mmap.domain!r}) host_sample_valid_counts={mmap.host_sample_valid_counts} inconsistent with batch_size={mmap.batch_size}, host_valid_count={mmap.host_valid_count}."
            )
    if mmap.host_sample_protected_counts is not None:
        if len(mmap.host_sample_protected_counts) != mmap.batch_size or any(c < 0 for c in mmap.host_sample_protected_counts) or sum(mmap.host_sample_protected_counts) != mmap.host_protected_count:
            raise ConfigValidationError(
                f"ModalityMap({mmap.domain!r}) host_sample_protected_counts={mmap.host_sample_protected_counts} inconsistent with host_protected_count={mmap.host_protected_count}."
            )
        if mmap.host_sample_valid_counts is not None and any(sp > sv for sp, sv in zip(mmap.host_sample_protected_counts, mmap.host_sample_valid_counts)):
            raise ConfigValidationError(f"ModalityMap({mmap.domain!r}) host_sample_protected_counts exceeds host_sample_valid_counts.")
    if mmap.host_sample_modality_counts is not None:
        if len(mmap.host_sample_modality_counts) != mmap.batch_size:
            raise ConfigValidationError(f"ModalityMap({mmap.domain!r}) len(host_sample_modality_counts) != batch_size={mmap.batch_size}.")
        if mmap.host_sample_valid_counts is not None:
            for b_i, (sm, sv) in enumerate(zip(mmap.host_sample_modality_counts, mmap.host_sample_valid_counts)):
                if sum(sm.values()) != sv:
                    raise ConfigValidationError(
                        f"ModalityMap({mmap.domain!r}) sample {b_i} modality sum {sum(sm.values())} != host_sample_valid_counts[{b_i}]={sv}."
                    )
    if mmap.host_media_counts is not None and mmap.host_media_protected_counts is not None:
        if len(mmap.host_media_protected_counts) != len(mmap.host_media_counts) or any(
            mp < 0 or mp > mc for mp, mc in zip(mmap.host_media_protected_counts, mmap.host_media_counts)
        ):
            raise ConfigValidationError(f"ModalityMap({mmap.domain!r}) host_media_protected_counts inconsistent with host_media_counts.")
    if mmap.host_chunk_counts is not None:
        if mmap.host_chunk_protected_counts is not None and (
            len(mmap.host_chunk_protected_counts) != len(mmap.host_chunk_counts)
            or any(cp < 0 or cp > cc for cp, cc in zip(mmap.host_chunk_protected_counts, mmap.host_chunk_counts))
        ):
            raise ConfigValidationError(f"ModalityMap({mmap.domain!r}) host_chunk_protected_counts inconsistent with host_chunk_counts.")
        if mmap.host_chunk_media_ids is not None and len(mmap.host_chunk_media_ids) != len(mmap.host_chunk_counts):
            raise ConfigValidationError(f"ModalityMap({mmap.domain!r}) len(host_chunk_media_ids) != len(host_chunk_counts).")


def build_tower_modality_map(
    *,
    domain: str,
    modality: Any,
    native_coords: torch.Tensor,
    media_counts: Sequence[int],
    batch_size: int = 1,
    media_owner_samples: Sequence[int] | None = None,
    sample_id: torch.Tensor | None = None,
    media_id: torch.Tensor | None = None,
    media_id_offset: int = 0,
    chunk_id: torch.Tensor | None = None,
    chunk_counts: Sequence[int] | None = None,
    chunk_media_ids: Sequence[int] | None = None,
    chunk_protected_counts: Sequence[int] | None = None,
    media_protected_counts: Sequence[int] | None = None,
    protected: torch.Tensor | None = None,
    merge_unit: int = 1,
    merge_group_id: torch.Tensor | None = None,
    version: int = 0,
) -> ModalityMap:
    """Unified frontend-tower `ModalityMap` factory auto-deriving all `host_*` counts with zero sync."""
    from omnispeed.core.layout import ModalityMap as _MMap

    dev = native_coords.device
    m_cnts = tuple(int(c) for c in media_counts)
    num_tokens = sum(m_cnts)
    if int(native_coords.shape[-1]) != num_tokens:
        raise ConfigValidationError(f"native_coords length {int(native_coords.shape[-1])} != sum(media_counts)={num_tokens}.")
    if media_owner_samples is not None and len(media_owner_samples) != len(m_cnts):
        raise ConfigValidationError("len(media_owner_samples) must match len(media_counts).")
    owners = tuple(int(o) for o in media_owner_samples) if media_owner_samples is not None else ((0,) * len(m_cnts))
    if sample_id is None:
        if batch_size == 1:
            s_id_t = torch.zeros(num_tokens, dtype=torch.int64, device=dev)
        else:
            s_id_t = torch.tensor([o for o, c in zip(owners, m_cnts) for _ in range(c)], dtype=torch.int64).to(dev)  # check_public: allow-cold-sync
    else:
        s_id_t = sample_id.to(device=dev, dtype=torch.int64)
    if media_id is None:
        m_id_t = (
            torch.tensor([media_id_offset + i for i, c in enumerate(m_cnts) for _ in range(c)], dtype=torch.int64).to(dev)  # check_public: allow-cold-sync
            if m_cnts
            else torch.empty(0, dtype=torch.int64, device=dev)
        )
    else:
        m_id_t = media_id.to(device=dev, dtype=torch.int64)
    c_cnts = tuple(int(c) for c in chunk_counts) if chunk_counts is not None else None
    c_mids = tuple(int(i) for i in chunk_media_ids) if chunk_media_ids is not None else None
    c_prot = tuple(int(c) for c in chunk_protected_counts) if chunk_protected_counts is not None else None
    m_prot = tuple(int(c) for c in media_protected_counts) if media_protected_counts is not None else None
    if chunk_id is None:
        c_id_t = (
            torch.tensor([i for i, c in enumerate(c_cnts) for _ in range(c)], dtype=torch.int64).to(dev)  # check_public: allow-cold-sync
            if c_cnts is not None
            else torch.zeros(num_tokens, dtype=torch.int64, device=dev)
        )
    else:
        c_id_t = chunk_id.to(device=dev, dtype=torch.int64)
    prot_t = protected.to(device=dev, dtype=torch.bool) if protected is not None else torch.zeros(num_tokens, dtype=torch.bool, device=dev)
    host_prot = sum(m_prot) if m_prot is not None else (sum(c_prot) if c_prot is not None else 0)
    s_valid: tuple[int, ...] | None = None
    s_prot: tuple[int, ...] | None = None
    s_mod: tuple[dict[Any, int], ...] | None = None
    s_unprot: tuple[dict[Any, int], ...] | None = None
    if batch_size == 1 or media_owner_samples is not None:
        sv_acc = [0] * batch_size
        sp_acc = [0] * batch_size
        for m_i, (own_b, cnt_m) in enumerate(zip(owners, m_cnts)):
            if not 0 <= own_b < batch_size:
                raise ConfigValidationError(f"media_owner_samples[{m_i}]={own_b} out of [0, {batch_size}).")
            sv_acc[own_b] += cnt_m
            if m_prot is not None:
                sp_acc[own_b] += m_prot[m_i]
        s_valid = tuple(sv_acc)
        s_mod = tuple({modality: c} for c in s_valid)
        if host_prot == 0 or m_prot is not None:
            s_prot = tuple(sp_acc)
            s_unprot = tuple({modality: max(0, sv - sp)} for sv, sp in zip(s_valid, s_prot))
    out_map = _MMap(
        domain=domain, version=version, layout="packed_1d", batch_size=batch_size, seq_len=None,
        sample_id=s_id_t, media_id=m_id_t, chunk_id=c_id_t,
        modality=torch.full((num_tokens,), int(modality), dtype=torch.int8, device=dev),
        valid_mask=torch.ones(num_tokens, dtype=torch.bool, device=dev),
        protected=prot_t, native_coords=native_coords,
        mass=torch.ones(num_tokens, dtype=torch.float32, device=dev),
        host_valid_count=num_tokens, host_protected_count=host_prot,
        host_modality_counts={modality: num_tokens},
        host_unprotected_modality_counts={modality: max(0, num_tokens - host_prot)},
        host_media_counts=m_cnts, host_media_protected_counts=m_prot,
        merge_unit=merge_unit, merge_group_id=merge_group_id,
        host_sample_valid_counts=s_valid, host_sample_protected_counts=s_prot,
        host_sample_modality_counts=s_mod, host_sample_unprotected_modality_counts=s_unprot,
        host_chunk_counts=c_cnts, host_chunk_media_ids=c_mids, host_chunk_protected_counts=c_prot,
    )
    validate_modality_map_host_invariants(out_map)
    return out_map


def _count_sorted_indices_in_segments(idx_list: Sequence[int], seg_counts: tuple[int, ...]) -> tuple[int, ...]:
    from bisect import bisect_right

    bounds: list[int] = []
    acc = 0
    for c in seg_counts:
        acc += c
        bounds.append(acc)
    out = [0] * len(seg_counts)
    n_seg = len(bounds)
    for pos in idx_list:
        s_i = bisect_right(bounds, pos)
        if 0 <= s_i < n_seg:
            out[s_i] += 1
    return tuple(out)


def select_token_prune_from_map(
    mmap: ModalityMap,
    keep_indices: torch.Tensor,
    *,
    allow_sync: bool = False,
    position_policy: str = "keep_native",
    repack_merger_unit: bool = False,
    sample_counts: Sequence[int] | None = None,
    media_counts: Sequence[int] | None = None,
    chunk_counts: Sequence[int] | None = None,
    modality_counts: Mapping[Any, int] | None = None,
    sample_modality_counts: Sequence[Mapping[Any, int]] | None = None,
) -> Any:
    """Build `TokenPrune.select(...)` auto-populating host counts (zero-sync by default; optional single D2H sync)."""
    from omnispeed.core.modality import Modality as _Mod
    from omnispeed.core.types import TokenPrune

    k_out = int(keep_indices.shape[0])
    sc_out = tuple(int(c) for c in sample_counts) if sample_counts is not None else None
    mc_out = tuple(int(c) for c in media_counts) if media_counts is not None else None
    cc_out = tuple(int(c) for c in chunk_counts) if chunk_counts is not None else None
    mod_out: dict[Any, int] | None = {k: int(v) for k, v in modality_counts.items()} if modality_counts is not None else None
    smod_out = tuple({k: int(v) for k, v in d.items()} for d in sample_modality_counts) if sample_modality_counts is not None else None

    # 1. Zero-sync host derivation for trivial / single-segment / no-drop cases:
    if k_out == mmap.host_valid_count:
        if sc_out is None:
            sc_out = mmap.host_sample_valid_counts
        if mc_out is None:
            mc_out = mmap.host_media_counts
        if cc_out is None:
            cc_out = mmap.host_chunk_counts
        if mod_out is None and mmap.host_modality_counts is not None:
            mod_out = dict(mmap.host_modality_counts)
        if smod_out is None and mmap.host_sample_modality_counts is not None:
            smod_out = tuple(dict(d) for d in mmap.host_sample_modality_counts)
    else:
        if sc_out is None and mmap.batch_size == 1:
            sc_out = (k_out,)
        if mc_out is None and mmap.host_media_counts is not None and len(mmap.host_media_counts) == 1:
            mc_out = (k_out,)
        if cc_out is None and mmap.host_chunk_counts is not None and len(mmap.host_chunk_counts) == 1:
            cc_out = (k_out,)
        if mmap.host_modality_counts is not None:
            act_mods = [m for m, c in mmap.host_modality_counts.items() if c > 0]
            if len(act_mods) == 1:
                if mod_out is None:
                    mod_out = {act_mods[0]: k_out}
                if smod_out is None and sc_out is not None:
                    smod_out = tuple({act_mods[0]: c} for c in sc_out)

    # 2. Optional single batched D2H derivation when `allow_sync=True` (or tensor already on CPU):
    need_mc = mc_out is None and mmap.host_media_counts is not None and len(mmap.host_media_counts) > 1 and sum(mmap.host_media_counts) == mmap.num_tokens
    need_cc = cc_out is None and mmap.host_chunk_counts is not None and len(mmap.host_chunk_counts) > 1 and sum(mmap.host_chunk_counts) == mmap.num_tokens
    need_any = (sc_out is None) or (mod_out is None) or (smod_out is None) or need_mc or need_cc
    if need_any and (allow_sync or keep_indices.device.type == "cpu"):
        dev = mmap.device
        idx_d = keep_indices.to(device=dev, dtype=torch.int64)
        packed = torch.stack(
            [
                idx_d,
                mmap.sample_id.index_select(0, idx_d),
                mmap.modality.index_select(0, idx_d).to(torch.int64),
            ],
            dim=0,
        )
        idx_l, sid_l, mod_l = packed.detach().to("cpu").tolist()  # check_public: allow-cold-sync
        if sc_out is None:
            s_acc = [0] * mmap.batch_size
            for s_v in sid_l:
                if 0 <= s_v < mmap.batch_size:
                    s_acc[s_v] += 1
            sc_out = tuple(s_acc)
        if mod_out is None or smod_out is None:
            builtin_vals = {int(m): m for m in _Mod}
            tot_m: dict[Any, int] = {}
            per_s: list[dict[Any, int]] = [{} for _ in range(mmap.batch_size)]
            for s_v, m_v in zip(sid_l, mod_l):
                if m_v == 0:
                    continue
                m_key: Any = builtin_vals.get(m_v, m_v)
                tot_m[m_key] = tot_m.get(m_key, 0) + 1
                if 0 <= s_v < mmap.batch_size:
                    per_s[s_v][m_key] = per_s[s_v].get(m_key, 0) + 1
            if mod_out is None:
                mod_out = tot_m
            if smod_out is None:
                smod_out = tuple(per_s)
        if need_mc and mmap.host_media_counts is not None:
            mc_out = _count_sorted_indices_in_segments(idx_l, mmap.host_media_counts)
        if need_cc and mmap.host_chunk_counts is not None:
            cc_out = _count_sorted_indices_in_segments(idx_l, mmap.host_chunk_counts)

    return TokenPrune.select(
        keep_indices,
        position_policy=position_policy,
        repack_merger_unit=repack_merger_unit,
        sample_counts=sc_out,
        media_counts=mc_out,
        chunk_counts=cc_out,
        modality_counts=mod_out,
        sample_modality_counts=smod_out,
    )


__all__ = [
    "LayoutGraph",
    "apply_mix_mmap",
    "build_tower_modality_map",
    "compute_padded_slot_indices",
    "project_group_merge",
    "project_group_select",
    "resolve_positions",
    "select_token_prune_from_map",
    "validate_modality_map_host_invariants",
]
