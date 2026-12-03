# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Core immutable data types, orthogonal regions, actions, protocols, and errors.

Layer L1 (`omnispeed.core`): depends ONLY on Python standard library and `torch`.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from dataclasses import dataclass
import inspect
from typing import Any, Callable, Hashable, Literal, Mapping, Sequence
import weakref

import torch

from omnispeed.core._spec_types import (
    ActionEffectSpec,
    AttnScoreQuery,
    AuxModelSpec,
    AxisSegment,
    ComponentSpec,
    ENC_ATTN_KEYS,
    ENC_ATTN_MASS,
    ENC_ATTN_NODIAG,
    ENC_ATTN_VMASS,
    LLM_ATTN_IN,
    LLM_ATTN_O_IN,
    LLM_ATTN_OUT,
    LLM_ATTN_QK,
    LLM_FFN_DOWN_IN,
    LLM_FFN_IN,
    LLM_FFN_OUT,
    LLM_MOE_ROUTER_LOGITS,
    LLM_ROPE_COS_SIN,
    LayerAttnSchema,
    LayerFFNSchema,
    LayerStateKind,
    LoopSpec,
    ManagedProjectionProtocol,
    ModelSpecProtocol,
    OpExecutionCount,
    PROJ_IN,
    ProjectionAxisSpec,
    ReadoutSpec,
    RecurrentStateSpec,
    SidePathSpec,
    SignalKey,
    SiteSpec,
    TowerSpec,
    VIT_ATTN_MASS,
    VIT_ATTN_NODIAG,
    VIT_ATTN_VMASS,
)

Phase = Literal["prefill", "decode", "train", "calibrate"]
ScopeSpec = str | tuple[str, ...] | torch.Tensor | Any
SubunitSpec = str | tuple[int, ...] | torch.Tensor

PREFILL_ONLY: tuple[Phase, ...] = ("prefill",)
DECODE_ONLY: tuple[Phase, ...] = ("decode",)
INFER_ALL: tuple[Phase, ...] = ("prefill", "decode")
TRAIN_ONLY: tuple[Phase, ...] = ("train",)
PREFILL_AND_TRAIN: tuple[Phase, ...] = ("prefill", "train")
ALL_ACTIVE: tuple[Phase, ...] = ("prefill", "decode", "train")

VALID_PHASES: frozenset[str] = frozenset({"prefill", "decode", "train", "calibrate"})
# Built-in static baseline scope names (use `valid_scope_names()` for dynamically registered modalities).
VALID_SCOPE_NAMES: frozenset[str] = frozenset(
    {"all", "media", "vision", "text", "post_vision_text", "post_media_text", "video", "audio", "system"}
)
VALID_MERGE_POLICIES: frozenset[str] = frozenset(
    {"anchor", "first_source", "last_source", "weighted_mean"}
)
_MERGE_POLICY_ALIASES: dict[str, str] = {
    "first": "first_source",
    "last": "last_source",
    "earliest": "first_source",
    "latest": "last_source",
}

from omnispeed.core._errors import (
    BackendCapabilityError,
    ConfigValidationError,
    OmniSpeedError,
    PatchConflictError,
    PlanConflictError,
    UnsupportedGenerationModeError,
)


def _safe_field_eq(lhs: Any, rhs: Any) -> bool:
    """Compare fields without triggering GPU->CPU tensor truthiness sync."""
    if type(lhs) is not type(rhs):
        return False
    if isinstance(lhs, torch.Tensor):
        return lhs is rhs
    if isinstance(lhs, tuple):
        return len(lhs) == len(rhs) and all(_safe_field_eq(a, b) for a, b in zip(lhs, rhs))
    return bool(lhs == rhs)


from omnispeed.core.modality import Modality, ModalityId, canonical_scope


def _normalize_scope(name: str, value: ScopeSpec) -> ScopeSpec:
    if isinstance(value, (str, tuple, list, set, frozenset, Modality, ModalityId)):
        return canonical_scope(value)
    if isinstance(value, torch.Tensor):
        if value.ndim not in (1, 2) or value.dtype not in (torch.bool, torch.int64, torch.int32):
            raise ConfigValidationError(f"{name} Tensor must be a 1D/2D bool mask or integer index Tensor.")
        return value
    raise ConfigValidationError(f"Unsupported {name} type: {type(value).__name__}")


def _normalize_subunits(name: str, value: Any) -> SubunitSpec:
    if isinstance(value, str) and value == "all":
        return "all"
    if isinstance(value, torch.Tensor):
        allowed_dims = (1, 2) if name == "channels" else (1,)
        allowed_dtypes = (torch.bool, torch.int64, torch.int32) if name == "channels" else (torch.int64, torch.int32)
        if value.ndim not in allowed_dims or value.dtype not in allowed_dtypes:
            raise ConfigValidationError(f"{name} Tensor has an unsupported shape or dtype.")
        return value
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        tup = tuple(int(v) for v in value)
        return tup
    raise ConfigValidationError(f"Invalid {name}={value!r}; expected 'all', sequence of ints, or 1D Tensor.")


@dataclass(frozen=True, eq=False)
class IndexSelection:
    """Fixed-capacity non-destructive sparse KV slot selector (`Skip(..., kv_mode='keep')`)."""

    indices: torch.Tensor
    counts: torch.Tensor | None = None
    capacity: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.indices, torch.Tensor) or self.indices.ndim not in (1, 2) or self.indices.dtype not in (torch.int64, torch.int32):
            raise ConfigValidationError("IndexSelection.indices must be a 1D `[K]` or 2D `[B, K]` int32/int64 Tensor.")
        if self.counts is not None:
            if not isinstance(self.counts, torch.Tensor) or self.counts.ndim != 1 or self.counts.dtype not in (torch.int64, torch.int32):
                raise ConfigValidationError("IndexSelection.counts must be a 1D `[B]` int32/int64 Tensor.")
        cap = int(self.indices.shape[-1]) if self.capacity is None else int(self.capacity)
        if cap < 0 or cap < int(self.indices.shape[-1]):
            raise ConfigValidationError(f"IndexSelection.capacity={cap} must be >= indices.shape[-1]={int(self.indices.shape[-1])}.")
        object.__setattr__(self, "capacity", cap)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, IndexSelection):
            return False
        return (
            _safe_field_eq(self.indices, other.indices)
            and _safe_field_eq(self.counts, other.counts)
            and self.capacity == other.capacity
        )


@dataclass(frozen=True, eq=False)
class Region:
    """Orthogonal computation coordinate shared by `Skip` and `Replace`."""

    target: str
    token_scope: ScopeSpec | None = None
    query_scope: ScopeSpec | None = None
    kv_scope: ScopeSpec = "all"
    heads: SubunitSpec = "all"
    state_groups: SubunitSpec | None = None
    channels: SubunitSpec = "all"
    channel_axis: Literal["ffn_channel", "rank"] = "ffn_channel"
    experts: SubunitSpec | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.target, str) or not self.target.strip():
            raise ConfigValidationError("Region.target must be a non-empty string.")
        if self.token_scope is not None and self.query_scope is not None:
            raise ConfigValidationError("Region.token_scope and Region.query_scope are mutually exclusive.")
        if self.token_scope is None and self.query_scope is None:
            object.__setattr__(self, "token_scope", "all")
        if self.token_scope is not None:
            object.__setattr__(self, "token_scope", _normalize_scope("token_scope", self.token_scope))
        if isinstance(self.kv_scope, IndexSelection):
            if self.query_scope is not None:
                object.__setattr__(self, "query_scope", _normalize_scope("query_scope", self.query_scope))
        elif self.query_scope is not None:
            object.__setattr__(self, "query_scope", _normalize_scope("query_scope", self.query_scope))
            object.__setattr__(self, "kv_scope", _normalize_scope("kv_scope", self.kv_scope))
        elif not isinstance(self.kv_scope, str) or self.kv_scope != "all":
            raise ConfigValidationError("Region.kv_scope != 'all' requires Region.query_scope or IndexSelection.")

        object.__setattr__(self, "heads", _normalize_subunits("heads", self.heads))
        if self.state_groups is not None:
            object.__setattr__(self, "state_groups", _normalize_subunits("state_groups", self.state_groups))
        object.__setattr__(self, "channels", _normalize_subunits("channels", self.channels))
        if self.experts is not None:
            object.__setattr__(self, "experts", _normalize_subunits("experts", self.experts))
        if self.channel_axis in (None, "intermediate"):
            object.__setattr__(self, "channel_axis", "ffn_channel")
        if self.channel_axis not in ("ffn_channel", "rank"):
            raise ConfigValidationError(f"Invalid channel_axis={self.channel_axis!r}.")

    def is_static(self) -> bool:
        return not any(
            isinstance(v, (torch.Tensor, IndexSelection))
            for v in (
                self.token_scope,
                self.query_scope,
                self.kv_scope,
                self.heads,
                self.state_groups,
                self.channels,
                self.experts,
            )
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Region):
            return False
        return all(
            _safe_field_eq(getattr(self, f), getattr(other, f))
            for f in (
                "target",
                "token_scope",
                "query_scope",
                "kv_scope",
                "heads",
                "state_groups",
                "channels",
                "channel_axis",
                "experts",
            )
        )


@dataclass(frozen=True, eq=False)
class TokenPrune:
    """Immutable token-stream transformation payload (`select`, `merge`, `mix`, `restore`)."""

    kind: Literal["select", "merge", "mix", "restore"]
    keep_indices: torch.Tensor | None = None
    src_to_dst: torch.Tensor | None = None
    weights: torch.Tensor | None = None
    rep_indices: torch.Tensor | None = None
    num_out: int | None = None
    restore_from_site: str | None = None
    position_policy: str | None = None
    repack_merger_unit: bool = False
    normalize_weights: bool = True
    row_idx: torch.Tensor | None = None
    col_idx: torch.Tensor | None = None
    custom_values: torch.Tensor | None = None
    restore_mode: Literal["layout", "value"] = "layout"
    restore_values: torch.Tensor | None = None
    sample_counts: tuple[int, ...] | None = None
    media_counts: tuple[int, ...] | None = None
    chunk_counts: tuple[int, ...] | None = None
    modality_counts: Mapping[Any, int] | None = None
    sample_modality_counts: tuple[Mapping[Any, int], ...] | None = None

    @property
    def values(self) -> torch.Tensor | None:
        return self.custom_values

    def __post_init__(self) -> None:
        norm_counts: tuple[int, ...] | None = None
        if self.sample_counts is not None:
            norm_counts = tuple(int(c) for c in self.sample_counts)
            if not norm_counts or any(c < 0 for c in norm_counts):
                raise ConfigValidationError(f"TokenPrune.sample_counts must be non-negative ints, got {self.sample_counts!r}.")
            object.__setattr__(self, "sample_counts", norm_counts)
        if self.media_counts is not None:
            m_counts = tuple(int(c) for c in self.media_counts)
            if any(c < 0 for c in m_counts):
                raise ConfigValidationError(f"TokenPrune.media_counts must be non-negative ints, got {self.media_counts!r}.")
            object.__setattr__(self, "media_counts", m_counts)
        if self.chunk_counts is not None:
            c_counts = tuple(int(c) for c in self.chunk_counts)
            if any(c < 0 for c in c_counts):
                raise ConfigValidationError(f"TokenPrune.chunk_counts must be non-negative ints, got {self.chunk_counts!r}.")
            object.__setattr__(self, "chunk_counts", c_counts)
        if self.modality_counts is not None:
            object.__setattr__(self, "modality_counts", {k: int(v) for k, v in self.modality_counts.items()})
        if self.sample_modality_counts is not None:
            object.__setattr__(self, "sample_modality_counts", tuple({k: int(v) for k, v in d.items()} for d in self.sample_modality_counts))

        if self.kind == "select":
            if self.keep_indices is None or not isinstance(self.keep_indices, torch.Tensor):
                raise ConfigValidationError("TokenPrune(kind='select') requires keep_indices Tensor.")
            if self.keep_indices.ndim != 1 or self.keep_indices.dtype not in (torch.int64, torch.int32):
                raise ConfigValidationError("keep_indices must be a 1D integer Tensor.")
            if self.src_to_dst is not None or self.restore_from_site is not None:
                raise ConfigValidationError("TokenPrune(kind='select') forbids merge/restore fields.")
            if norm_counts is not None and sum(norm_counts) != int(self.keep_indices.shape[0]):
                raise ConfigValidationError(
                    f"sum(sample_counts)={sum(norm_counts)} != len(keep_indices)={int(self.keep_indices.shape[0])}."
                )
            policy = self.position_policy or "keep_native"
            if policy != "keep_native":
                raise ConfigValidationError("TokenPrune(kind='select') only supports position_policy='keep_native'.")
            object.__setattr__(self, "position_policy", policy)
        elif self.kind == "merge":
            if self.src_to_dst is None or not isinstance(self.src_to_dst, torch.Tensor):
                raise ConfigValidationError("TokenPrune(kind='merge') requires src_to_dst Tensor.")
            if self.src_to_dst.ndim != 1 or self.src_to_dst.dtype not in (torch.int64, torch.int32):
                raise ConfigValidationError("src_to_dst must be a 1D integer Tensor.")
            if self.num_out is None or isinstance(self.num_out, bool) or not isinstance(self.num_out, int) or self.num_out < 0:
                raise ConfigValidationError("TokenPrune(kind='merge') requires non-negative Python int num_out.")
            if norm_counts is not None and sum(norm_counts) != self.num_out:
                raise ConfigValidationError(f"sum(sample_counts)={sum(norm_counts)} != num_out={self.num_out}.")
            if self.position_policy is None:
                raise ConfigValidationError(
                    "TokenPrune(kind='merge') requires an explicit position_policy "
                    "('anchor', 'first_source', 'last_source', or 'weighted_mean')."
                )
            norm_policy = _MERGE_POLICY_ALIASES.get(self.position_policy, self.position_policy)
            if norm_policy not in VALID_MERGE_POLICIES:
                raise ConfigValidationError(
                    f"Invalid merge position_policy={self.position_policy!r}; expected one of {sorted(VALID_MERGE_POLICIES)}."
                )
            object.__setattr__(self, "position_policy", norm_policy)
            if norm_policy == "anchor" and self.rep_indices is None:
                raise ConfigValidationError("position_policy='anchor' requires explicit rep_indices.")
            if self.rep_indices is not None and (self.rep_indices.ndim != 1 or self.rep_indices.shape[0] != self.num_out):
                raise ConfigValidationError("rep_indices must have shape [num_out].")
            if self.weights is not None and (self.weights.ndim != 1 or self.weights.shape[0] != self.src_to_dst.shape[0]):
                raise ConfigValidationError("weights must have the same 1D length as src_to_dst.")
        elif self.kind == "mix":
            if (
                self.row_idx is None or self.col_idx is None
                or not isinstance(self.row_idx, torch.Tensor) or not isinstance(self.col_idx, torch.Tensor)
                or self.row_idx.ndim != 1 or self.col_idx.ndim != 1
                or self.row_idx.shape[0] != self.col_idx.shape[0]
                or self.row_idx.dtype not in (torch.int64, torch.int32)
                or self.col_idx.dtype not in (torch.int64, torch.int32)
            ):
                raise ConfigValidationError("TokenPrune(kind='mix') requires matching 1D integer row_idx and col_idx Tensors.")
            if self.num_out is None or isinstance(self.num_out, bool) or not isinstance(self.num_out, int) or self.num_out < 0:
                raise ConfigValidationError("TokenPrune(kind='mix') requires non-negative Python int num_out.")
            if norm_counts is not None and sum(norm_counts) != self.num_out:
                raise ConfigValidationError(f"sum(sample_counts)={sum(norm_counts)} != num_out={self.num_out}.")
            norm_policy = _MERGE_POLICY_ALIASES.get(self.position_policy or "anchor", self.position_policy or "anchor")
            if norm_policy not in VALID_MERGE_POLICIES:
                raise ConfigValidationError(
                    f"Invalid mix position_policy={self.position_policy!r}; expected one of {sorted(VALID_MERGE_POLICIES)}."
                )
            object.__setattr__(self, "position_policy", norm_policy)
            if norm_policy == "anchor" and self.rep_indices is None:
                raise ConfigValidationError("TokenPrune(kind='mix', position_policy='anchor') requires rep_indices.")
            if self.rep_indices is not None and (self.rep_indices.ndim != 1 or self.rep_indices.shape[0] != self.num_out):
                raise ConfigValidationError("rep_indices must have shape [num_out].")
            if self.weights is not None and (self.weights.ndim != 1 or self.weights.shape[0] != self.row_idx.shape[0]):
                raise ConfigValidationError("TokenPrune(kind='mix') weights must match row_idx length.")
        elif self.kind == "restore":
            if not self.restore_from_site or not isinstance(self.restore_from_site, str):
                raise ConfigValidationError("TokenPrune(kind='restore') requires restore_from_site.")
            if self.restore_mode not in ("layout", "value"):
                raise ConfigValidationError(f"Invalid TokenPrune.restore_mode={self.restore_mode!r}.")
        else:
            raise ConfigValidationError(f"Unknown TokenPrune.kind={self.kind!r}.")

    @classmethod
    def select(
        cls,
        keep_indices: torch.Tensor,
        *,
        position_policy: str = "keep_native",
        repack_merger_unit: bool = False,
        sample_counts: Sequence[int] | None = None,
        media_counts: Sequence[int] | None = None,
        chunk_counts: Sequence[int] | None = None,
        modality_counts: Mapping[Any, int] | None = None,
        sample_modality_counts: Sequence[Mapping[Any, int]] | None = None,
    ) -> TokenPrune:
        return cls(
            kind="select",
            keep_indices=keep_indices,
            position_policy=position_policy,
            repack_merger_unit=repack_merger_unit,
            sample_counts=tuple(sample_counts) if sample_counts is not None else None,
            media_counts=tuple(media_counts) if media_counts is not None else None,
            chunk_counts=tuple(chunk_counts) if chunk_counts is not None else None,
            modality_counts=modality_counts,
            sample_modality_counts=tuple(sample_modality_counts) if sample_modality_counts is not None else None,
        )

    @classmethod
    def select_from(
        cls,
        modality_map: Any,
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
    ) -> TokenPrune:
        """Construct `TokenPrune.select(...)` auto-deriving host counts (zero-sync by default; optional single D2H sync)."""
        from omnispeed.core._layout_ops import select_token_prune_from_map

        return select_token_prune_from_map(
            modality_map,
            keep_indices,
            allow_sync=allow_sync,
            position_policy=position_policy,
            repack_merger_unit=repack_merger_unit,
            sample_counts=sample_counts,
            media_counts=media_counts,
            chunk_counts=chunk_counts,
            modality_counts=modality_counts,
            sample_modality_counts=sample_modality_counts,
        )

    @classmethod
    def merge(
        cls,
        src_to_dst: torch.Tensor,
        weights: torch.Tensor | None = None,
        *,
        num_out: int,
        position_policy: str,
        rep_indices: torch.Tensor | None = None,
        normalize_weights: bool = True,
        sample_counts: Sequence[int] | None = None,
        media_counts: Sequence[int] | None = None,
        chunk_counts: Sequence[int] | None = None,
        modality_counts: Mapping[Any, int] | None = None,
        sample_modality_counts: Sequence[Mapping[Any, int]] | None = None,
    ) -> TokenPrune:
        return cls(
            kind="merge",
            src_to_dst=src_to_dst,
            weights=weights,
            num_out=num_out,
            position_policy=position_policy,
            rep_indices=rep_indices,
            normalize_weights=bool(normalize_weights),
            sample_counts=tuple(sample_counts) if sample_counts is not None else None,
            media_counts=tuple(media_counts) if media_counts is not None else None,
            chunk_counts=tuple(chunk_counts) if chunk_counts is not None else None,
            modality_counts=modality_counts,
            sample_modality_counts=tuple(sample_modality_counts) if sample_modality_counts is not None else None,
        )

    @classmethod
    def mix(
        cls,
        row_idx: torch.Tensor,
        col_idx: torch.Tensor,
        weights: torch.Tensor | None = None,
        *,
        num_out: int,
        position_policy: str = "anchor",
        rep_indices: torch.Tensor | None = None,
        normalize_weights: bool = False,
        custom_values: torch.Tensor | None = None,
        values: torch.Tensor | None = None,
        sample_counts: Sequence[int] | None = None,
        media_counts: Sequence[int] | None = None,
        chunk_counts: Sequence[int] | None = None,
        modality_counts: Mapping[Any, int] | None = None,
        sample_modality_counts: Sequence[Mapping[Any, int]] | None = None,
    ) -> TokenPrune:
        eff_vals = custom_values if custom_values is not None else values
        return cls(
            kind="mix",
            row_idx=row_idx,
            col_idx=col_idx,
            weights=weights,
            num_out=num_out,
            position_policy=position_policy,
            rep_indices=rep_indices,
            normalize_weights=bool(normalize_weights),
            custom_values=eff_vals,
            sample_counts=tuple(sample_counts) if sample_counts is not None else None,
            media_counts=tuple(media_counts) if media_counts is not None else None,
            chunk_counts=tuple(chunk_counts) if chunk_counts is not None else None,
            modality_counts=modality_counts,
            sample_modality_counts=tuple(sample_modality_counts) if sample_modality_counts is not None else None,
        )

    @classmethod
    def restore(
        cls,
        restore_from_site: str,
        *,
        mode: Literal["layout", "value"] = "layout",
        values: torch.Tensor | None = None,
    ) -> TokenPrune:
        return cls(
            kind="restore",
            restore_from_site=restore_from_site,
            restore_mode=mode,
            restore_values=values,
        )

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, TokenPrune):
            return False
        return all(
            _safe_field_eq(getattr(self, f), getattr(other, f))
            for f in (
                "kind",
                "keep_indices",
                "src_to_dst",
                "weights",
                "rep_indices",
                "num_out",
                "restore_from_site",
                "position_policy",
                "repack_merger_unit",
                "normalize_weights",
                "row_idx",
                "col_idx",
                "custom_values",
                "restore_mode",
                "restore_values",
                "sample_counts",
                "media_counts",
                "chunk_counts",
                "modality_counts",
                "sample_modality_counts",
            )
        )


@dataclass(frozen=True, eq=False)
class KVPrune:
    """Immutable persistent KV-cache eviction or merge payload."""

    kind: Literal["evict", "merge"] = "evict"
    keep_indices: torch.Tensor | None = None
    src_to_dst: torch.Tensor | None = None
    weights: torch.Tensor | None = None
    num_out: int | None = None
    layer_indices: tuple[int, ...] | None = None
    heads: SubunitSpec = "all"
    timing: Literal["post_prefill"] = "post_prefill"
    call_key: Hashable | None = None
    batch_aligned: bool = False
    sample_counts: tuple[int, ...] | None = None
    visibility: Literal["source_only", "remove_from_reads"] = "source_only"

    def __post_init__(self) -> None:
        if self.kind not in ("evict", "merge"):
            raise ConfigValidationError(f"Invalid KVPrune.kind={self.kind!r}.")
        if self.timing != "post_prefill":
            raise ConfigValidationError(f"Invalid KVPrune.timing={self.timing!r}; expected 'post_prefill'.")
        if self.visibility not in ("source_only", "remove_from_reads"):
            raise ConfigValidationError(f"Invalid KVPrune.visibility={self.visibility!r}.")
        if self.kind == "evict":
            if self.keep_indices is None or not isinstance(self.keep_indices, torch.Tensor):
                raise ConfigValidationError("KVPrune(kind='evict') requires keep_indices integer Tensor.")
            if self.keep_indices.ndim not in (1, 2) or self.keep_indices.dtype not in (torch.int64, torch.int32):
                raise ConfigValidationError("KVPrune.keep_indices must be a 1D `[K]` or 2D `[H_kv|B, K]` int32/int64 Tensor.")
        elif self.kind == "merge":
            if (
                self.src_to_dst is None
                or not isinstance(self.src_to_dst, torch.Tensor)
                or self.src_to_dst.ndim not in (1, 2)
                or self.src_to_dst.dtype not in (torch.int64, torch.int32)
            ):
                raise ConfigValidationError("KVPrune(kind='merge') requires 1D `[L]` or 2D `[H_kv, L]` int32/int64 src_to_dst.")
            if self.weights is not None and (
                not isinstance(self.weights, torch.Tensor) or tuple(self.weights.shape) != tuple(self.src_to_dst.shape)
            ):
                raise ConfigValidationError("KVPrune.weights shape must match KVPrune.src_to_dst shape.")
            if self.num_out is None or isinstance(self.num_out, bool) or not isinstance(self.num_out, int) or self.num_out < 0:
                raise ConfigValidationError("KVPrune(kind='merge') requires non-negative Python int num_out.")
        if self.layer_indices is not None:
            object.__setattr__(self, "layer_indices", tuple(int(i) for i in self.layer_indices))
        if self.sample_counts is not None:
            s_cnts = tuple(int(c) for c in self.sample_counts)
            if not s_cnts or any(c < 0 for c in s_cnts):
                raise ConfigValidationError(f"KVPrune.sample_counts must be non-negative ints, got {self.sample_counts!r}.")
            object.__setattr__(self, "sample_counts", s_cnts)
        object.__setattr__(self, "heads", _normalize_subunits("heads", self.heads))

    @classmethod
    def evict(
        cls,
        keep_indices: torch.Tensor,
        *,
        heads: SubunitSpec = "all",
        timing: Literal["post_prefill"] = "post_prefill",
        batch_aligned: bool = False,
        sample_counts: Sequence[int] | None = None,
        call_key: Hashable | None = None,
        visibility: Literal["source_only", "remove_from_reads"] = "source_only",
    ) -> KVPrune:
        return cls(
            kind="evict",
            keep_indices=keep_indices,
            heads=heads,
            timing=timing,
            call_key=call_key,
            batch_aligned=batch_aligned,
            sample_counts=tuple(int(c) for c in sample_counts) if sample_counts is not None else None,
            visibility=visibility,
        )

    @classmethod
    def merge_kv(
        cls,
        src_to_dst: torch.Tensor,
        weights: torch.Tensor | None = None,
        *,
        num_out: int,
        heads: SubunitSpec = "all",
        timing: Literal["post_prefill"] = "post_prefill",
    ) -> KVPrune:
        return cls(kind="merge", src_to_dst=src_to_dst, weights=weights, num_out=num_out, heads=heads, timing=timing)

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, KVPrune):
            return False
        return all(
            _safe_field_eq(getattr(self, f), getattr(other, f))
            for f in (
                "kind",
                "keep_indices",
                "src_to_dst",
                "weights",
                "num_out",
                "layer_indices",
                "heads",
                "timing",
                "call_key",
                "batch_aligned",
                "sample_counts",
                "visibility",
            )
        )


@dataclass(frozen=True, eq=False)
class Skip:
    """Immutable conditional computation skip payload."""

    region: Region
    kv_mode: Literal["drop", "keep"] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.region, Region):
            raise ConfigValidationError("Skip.region must be a Region instance.")
        if self.kv_mode is not None and self.kv_mode not in ("drop", "keep"):
            raise ConfigValidationError(f"Invalid Skip.kv_mode={self.kv_mode!r}; expected 'drop', 'keep', or None.")

    def is_static(self) -> bool:
        return self.region.is_static()

    def __eq__(self, other: object) -> bool:
        return isinstance(other, Skip) and self.region == other.region and self.kv_mode == other.kv_mode


@dataclass(frozen=True, eq=False)
class Replace:
    """Immutable lightweight operator or attention-pattern replacement payload."""

    region: Region
    replace_kind: Literal["pattern_replace", "operator_replace"]
    variant: str
    params: tuple[tuple[str, Any], ...] = ()
    effective_state: LayerStateKind | None = None

    def __post_init__(self) -> None:
        if self.replace_kind not in ("pattern_replace", "operator_replace"):
            raise ConfigValidationError(f"Invalid Replace.replace_kind={self.replace_kind!r}.")
        if isinstance(self.params, Mapping):
            object.__setattr__(self, "params", tuple(sorted(self.params.items())))
        else:
            object.__setattr__(self, "params", tuple(self.params))
        if self.replace_kind == "operator_replace" and self.region.kv_scope != "all":
            raise ConfigValidationError("operator_replace requires region.kv_scope == 'all'.")

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Replace):
            return False
        return all(
            _safe_field_eq(getattr(self, f), getattr(other, f))
            for f in ("region", "replace_kind", "variant", "params", "effective_state")
        )


@dataclass(frozen=True, eq=False)
class Quant:
    """Immutable quantization specification payload."""

    target_kind: Literal["weight", "activation", "kv_cache"]
    bits: int
    group_size: int | None = None
    symmetric: bool = True
    region: Region | None = None
    projections: tuple[str, ...] | Literal["all"] = "all"
    scheme: str = "rtn"
    params: tuple[tuple[str, Any], ...] = ()

    def __post_init__(self) -> None:
        if self.target_kind not in ("weight", "activation", "kv_cache"):
            raise ConfigValidationError(f"Invalid Quant.target_kind={self.target_kind!r}.")
        if self.bits <= 0 or self.bits > 16:
            raise ConfigValidationError(f"Invalid Quant.bits={self.bits}.")
        if self.projections != "all" and not isinstance(self.projections, str):
            object.__setattr__(self, "projections", tuple(str(p) for p in self.projections))
        elif isinstance(self.projections, str) and self.projections != "all":
            object.__setattr__(self, "projections", (self.projections,))
        if isinstance(self.params, Mapping):
            object.__setattr__(self, "params", tuple(sorted(self.params.items())))
        else:
            object.__setattr__(self, "params", tuple(self.params))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Quant):
            return False
        return all(
            _safe_field_eq(getattr(self, f), getattr(other, f))
            for f in ("target_kind", "bits", "group_size", "symmetric", "region", "projections", "scheme", "params")
        )


Action = TokenPrune | KVPrune | Skip | Replace | Quant


class _PatchedCall:
    """Instance-bound callable wrapper preserving `__signature__` and blocking `deepcopy`."""

    __slots__ = ("_owner_ref", "_fn", "__signature__", "__wrapped__", "_runtime_id")

    def __init__(
        self,
        owner: Any,
        fn: Callable[..., Any],
        orig_bound: Callable[..., Any],
        runtime_id: int,
    ) -> None:
        self._owner_ref = weakref.ref(owner)
        self._fn = fn
        self.__signature__ = inspect.signature(orig_bound)
        self.__wrapped__ = orig_bound
        self._runtime_id = runtime_id

    @property
    def __self__(self) -> Any:
        return self._owner_ref()

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        if self._owner_ref() is None:
            raise PatchConflictError("Patched owner module has been garbage-collected.")
        return self._fn(*args, **kwargs)

    def __copy__(self) -> _PatchedCall:
        raise PatchConflictError(
            "Cannot copy a model with an active omnispeed.Runtime; copy before omnispeed.apply() or after rt.remove()."
        )

    def __deepcopy__(self, memo: dict[int, Any]) -> _PatchedCall:
        del memo
        raise PatchConflictError(
            "Cannot deepcopy a model with an active omnispeed.Runtime; deepcopy before omnispeed.apply() or after rt.remove()."
        )

    def __reduce__(self) -> Any:
        raise PatchConflictError(
            "Cannot pickle a model with an active omnispeed.Runtime; call rt.remove() before serialization."
        )


@dataclass(frozen=True)
class PatchSpec:
    """Pure patch descriptor returned by `backbones` and applied transactionally by `Runtime`."""

    owner: Any
    attr: str
    make_fn: Callable[[Callable[..., Any]], Callable[..., Any]] | None = None
    attr_value: Any = None
    kind: Literal["method", "attr", "submodule", "freeze_params"] = "method"


__all__ = [
    "ALL_ACTIVE",
    "Action",
    "ActionEffectSpec",
    "AttnScoreQuery",
    "AuxModelSpec",
    "AxisSegment",
    "BackendCapabilityError",
    "ComponentSpec",
    "ConfigValidationError",
    "DECODE_ONLY",
    "ENC_ATTN_KEYS",
    "ENC_ATTN_MASS",
    "ENC_ATTN_NODIAG",
    "ENC_ATTN_VMASS",
    "INFER_ALL",
    "IndexSelection",
    "KVPrune",
    "LLM_ATTN_IN",
    "LLM_ATTN_O_IN",
    "LLM_ATTN_OUT",
    "LLM_ATTN_QK",
    "LLM_FFN_DOWN_IN",
    "LLM_FFN_IN",
    "LLM_FFN_OUT",
    "LLM_MOE_ROUTER_LOGITS",
    "LLM_ROPE_COS_SIN",
    "LayerAttnSchema",
    "LayerFFNSchema",
    "LayerStateKind",
    "LoopSpec",
    "ManagedProjectionProtocol",
    "ModelSpecProtocol",
    "OmniSpeedError",
    "OpExecutionCount",
    "PREFILL_AND_TRAIN",
    "PREFILL_ONLY",
    "PROJ_IN",
    "PatchConflictError",
    "PatchSpec",
    "Phase",
    "PlanConflictError",
    "ProjectionAxisSpec",
    "Quant",
    "ReadoutSpec",
    "RecurrentStateSpec",
    "Region",
    "Replace",
    "ScopeSpec",
    "SidePathSpec",
    "SignalKey",
    "SiteSpec",
    "Skip",
    "SubunitSpec",
    "TRAIN_ONLY",
    "TokenPrune",
    "TowerSpec",
    "UnsupportedGenerationModeError",
    "VIT_ATTN_MASS",
    "VIT_ATTN_NODIAG",
    "VIT_ATTN_VMASS",
    "_PatchedCall",
]
