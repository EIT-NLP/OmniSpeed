# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Per-request execution state containers (`RequestState`, `RequestContext`, `SiteContext`).

Layer L1 (`omnispeed.core`): depends ONLY on Python standard library and `torch`.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Hashable, Literal, Mapping, Sequence

import torch

from omnispeed.core._alignment import MediaGeometry
from omnispeed.core._prepare import OperatorRegistration, PrepareContext, PreparedState
from omnispeed.core._recurrent_cache import CoIndexedStream, transform_coindexed_stream
from omnispeed.core.cache import LayeredCache
from omnispeed.core.layout import LayoutDelta, LayoutGraph, Modality, ModalityMap, ResolvedPositions, resolve_positions
from omnispeed.core.types import (
    Action,
    AttnScoreQuery,
    BackendCapabilityError,
    ConfigValidationError,
    OpExecutionCount,
    Phase,
    SignalKey,
)


@dataclass(frozen=True, eq=False)
class ReplayRecord:
    """Discrete decision record preserved across `gradient_checkpointing` recomputation."""

    input_version: int
    input_map: ModalityMap
    actions: tuple[Action, ...]
    has_grad_weights: bool = False
    output_map: ModalityMap | None = None


class RequestState:
    """Per-request isolated execution state (non-dataclass to prevent `accelerate` pytree cloning)."""

    __slots__ = (
        "phase", "layout_graph", "compressor_states", "signals", "replay_cache",
        "op_counts", "aux_losses", "custom_results", "cache", "debug_checks",
        "metadata", "step_cache", "coindexed_streams", "trainable_outputs",
        "media_geometry", "query_weights", "_runtime_ref",
        "stream_chunk_idx", "kv4_step_k", "kv4_step_len", "kv4_step_val", "kv4_step_sc",
    )

    def __init__(
        self,
        *,
        phase: Phase,
        cache: LayeredCache | None = None,
        debug_checks: bool = False,
        media_geometry: MediaGeometry | None = None,
        runtime_ref: Any = None,
    ) -> None:
        self.phase: Phase = phase
        self.layout_graph = LayoutGraph()
        self.compressor_states: dict[int, dict[str, Any]] = {}
        self.signals: dict[tuple[Hashable, str, Any], Any] = {}
        self.replay_cache: dict[tuple[Hashable, str, str, int], ReplayRecord] = {}
        self.op_counts: list[OpExecutionCount] = []
        self.aux_losses: list[torch.Tensor] = []
        self.custom_results: dict[str, Any] = {}
        self.cache = cache
        self.debug_checks = debug_checks
        self.metadata: dict[str, Any] = {}
        self.step_cache: dict[Any, Any] = {}
        self.coindexed_streams: dict[tuple[str, str], CoIndexedStream] = {}
        self.trainable_outputs: dict[str, torch.Tensor] = {}
        self.media_geometry: MediaGeometry | None = media_geometry
        self.query_weights: dict[str, torch.Tensor] = {}
        self._runtime_ref: Any = runtime_ref
        self.stream_chunk_idx: int = 0
        self.kv4_step_k: dict[int, torch.Tensor] = {}
        self.kv4_step_len: dict[int, int] = {}
        self.kv4_step_val: dict[int, torch.Tensor] = {}
        self.kv4_step_sc: dict[int, tuple[int, ...]] = {}

    def state_for(self, compressor_id: int) -> dict[str, Any]:
        return self.compressor_states.setdefault(compressor_id, {})

    def register_domain(self, modality_map: ModalityMap) -> None:
        self.layout_graph.register_map(modality_map)

    def current_map(self, domain: str) -> ModalityMap:
        return self.layout_graph.get_map(domain)

    def register_coindexed(
        self,
        domain: str,
        name: str,
        tensor: torch.Tensor,
        *,
        seq_dim: int = 0,
        unit_ratio: int = 1,
        slot_positions: torch.Tensor | None = None,
        slot_modality: Modality | None = None,
        allow_linear_merge: bool = True,
        allow_custom_transform: bool = False,
    ) -> CoIndexedStream:
        entry = CoIndexedStream(
            domain=domain,
            name=name,
            tensor=tensor,
            seq_dim=seq_dim,
            unit_ratio=unit_ratio,
            slot_positions=slot_positions,
            slot_modality=slot_modality,
            allow_linear_merge=allow_linear_merge,
            allow_custom_transform=allow_custom_transform,
        )
        self.coindexed_streams[(domain, name)] = entry
        return entry

    def get_coindexed(self, domain: str, name: str) -> CoIndexedStream | None:
        entry = self.coindexed_streams.get((domain, name))
        if entry is not None:
            entry.materialize()
        return entry

    def consume_coindexed(self, domain: str, name: str) -> CoIndexedStream | None:
        entry = self.coindexed_streams.get((domain, name))
        if entry is not None:
            entry.materialize()
            entry.consumed = True
        return entry

    def transfer_coindexed(
        self,
        src_domain: str,
        name: str,
        dst_domain: str,
        *,
        dst_name: str | None = None,
        unit_ratio: int = 1,
        slot_positions: torch.Tensor | None = None,
        slot_modality: Modality | None = None,
    ) -> CoIndexedStream | None:
        """Promote an unconsumed `CoIndexedStream` across domains while preserving deferred `_pending_ops`."""
        entry = self.coindexed_streams.get((src_domain, name))
        if entry is None or entry.consumed:
            return None
        entry.consumed = True
        eff_name = name if dst_name is None else dst_name
        promoted = CoIndexedStream(
            domain=dst_domain,
            name=eff_name,
            tensor=entry.tensor,
            seq_dim=entry.seq_dim,
            unit_ratio=unit_ratio,
            slot_positions=slot_positions,
            slot_modality=slot_modality,
            allow_linear_merge=entry.allow_linear_merge,
            allow_custom_transform=entry.allow_custom_transform,
            _pending_ops=list(entry._pending_ops),
            _base_tensor=entry._base_tensor,
        )
        promoted._cur_shape = entry._cur_shape
        self.coindexed_streams[(dst_domain, eff_name)] = promoted
        return promoted

    def transform_coindexed_streams(
        self,
        domain: str,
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
    ) -> None:
        for (s_dom, _), entry in list(self.coindexed_streams.items()):
            if s_dom != domain or entry.consumed:
                continue
            transform_coindexed_stream(
                entry,
                kind=kind,
                in_map=in_map,
                new_map=new_map,
                delta=delta,
                site=site,
                keep_indices=keep_indices,
                src_to_dst=src_to_dst,
                weights=weights,
                num_out=num_out,
                normalize_weights=normalize_weights,
                row_idx=row_idx,
                col_idx=col_idx,
                custom_transform=custom_transform,
                dst_slots=dst_slots,
                out_seq_len=out_seq_len,
                new_to_old=new_to_old,
                restore_from_site=restore_from_site,
                record_restore_anchor=record_restore_anchor,
                req_metadata=self.metadata,
            )


@dataclass(frozen=True, slots=True)
class TrainContext:
    """Read-only training step context passed to `Compressor` step/optimizer hooks."""

    step: int


@dataclass(frozen=True, slots=True)
class LossContext:
    """Read-only loss hook context passed to `Compressor.on_loss(ctx, loss)`."""

    step: int
    outputs: Mapping[str, Any]


class RequestContext:
    """Read-only request context passed to `Compressor.on_request_start / on_request_end`."""

    __slots__ = ("_phase", "_request_state", "_raw_inputs", "_embed_tokens_fn")

    def __init__(
        self,
        phase: Phase,
        request_state: RequestState,
        raw_inputs: Mapping[str, Any],
        embed_tokens_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> None:
        self._phase = phase
        self._request_state = request_state
        self._raw_inputs = raw_inputs
        self._embed_tokens_fn = embed_tokens_fn

    @property
    def phase(self) -> Phase:
        return self._phase

    @property
    def raw_inputs(self) -> Mapping[str, Any]:
        return self._raw_inputs

    @property
    def embed_tokens_fn(self) -> Callable[[torch.Tensor], torch.Tensor] | None:
        return self._embed_tokens_fn

    @property
    def media_geometry(self) -> MediaGeometry | None:
        return self._request_state.media_geometry

    @property
    def stream_chunk_idx(self) -> int:
        return int(self._request_state.stream_chunk_idx)

    def state_for(self, compressor: object) -> dict[str, Any]:
        return self._request_state.state_for(id(compressor))

    def record_result(self, key: str, value: Any) -> None:
        self._request_state.custom_results[key] = value

    publish_result = record_result
    set_result = record_result

    def get_result(self, key: str, default: Any = None) -> Any:
        return self._request_state.custom_results.get(key, default)

    def record_trainable(self, key: str, value: torch.Tensor) -> None:
        self._request_state.trainable_outputs[key] = value

    def publish_query_weights(self, key: str, weights: torch.Tensor) -> None:
        if not isinstance(weights, torch.Tensor) or weights.ndim not in (1, 2):
            raise ConfigValidationError("publish_query_weights expects a 1D `[L_q]` or 2D `[B, L_q]` float Tensor.")
        self._request_state.query_weights[key] = weights

    def aux_model(self, name: str) -> Any:
        rt = self._request_state._runtime_ref
        if rt is None:
            raise BackendCapabilityError("RequestContext.aux_model requires an active Runtime.")
        return rt.resolve_aux_model(name)

    def run_auxiliary(
        self,
        *args: Any,
        hooks: Literal["suspend", "read_only"] = "suspend",
        **kwargs: Any,
    ) -> Any:
        rt = self._request_state._runtime_ref
        if rt is None:
            raise BackendCapabilityError("RequestContext.run_auxiliary requires an active Runtime.")
        return rt.run_auxiliary_forward(*args, hooks=hooks, **kwargs)


class SiteContext:
    """Read-only observation view presented to `Compressor.on_pre_site / on_post_site`."""

    __slots__ = (
        "_site", "_timing", "_phase", "_call_key", "_hidden",
        "_modality_map", "_request_state", "_compressor_id",
    )

    def __init__(
        self, *, site: str, timing: Literal["pre", "post"], phase: Phase, call_key: Hashable,
        hidden: torch.Tensor, modality_map: ModalityMap, request_state: RequestState, compressor_id: int,
    ) -> None:
        self._site = site
        self._timing = timing
        self._phase = phase
        self._call_key = call_key
        self._hidden = hidden
        self._modality_map = modality_map
        self._request_state = request_state
        self._compressor_id = compressor_id

    @property
    def site(self) -> str:
        return self._site

    @property
    def timing(self) -> Literal["pre", "post"]:
        return self._timing

    @property
    def phase(self) -> Phase:
        return self._phase

    @property
    def call_key(self) -> Hashable:
        return self._call_key

    @property
    def hidden(self) -> torch.Tensor:
        return self._hidden

    @property
    def modality_map(self) -> ModalityMap:
        return self._modality_map

    @property
    def state(self) -> dict[str, Any]:
        return self._request_state.state_for(self._compressor_id)

    def has_signal(self, key: SignalKey[Any] | AttnScoreQuery) -> bool:
        return (self._call_key, self._site, key) in self._request_state.signals

    @property
    def has_cache(self) -> bool:
        return self._request_state.cache is not None

    @property
    def logical_clock(self) -> int:
        cache = self._request_state.cache
        return int(cache.logical_clock) if cache is not None and hasattr(cache, "logical_clock") else 0

    @property
    def stream_chunk_idx(self) -> int:
        return int(self._request_state.stream_chunk_idx)

    def set_step_artifact(self, key: Any, value: Any) -> None:
        """Store a transient per-step artifact (e.g., custom attention hook or operator scratch)."""
        self._request_state.step_cache[key] = value

    def get_step_artifact(self, key: Any, default: Any = None) -> Any:
        """Read a transient per-step artifact stored via `set_step_artifact`."""
        return self._request_state.step_cache.get(key, default)

    def layer_kv_length(self, layer_idx: int) -> int:
        pend_len = self._request_state.kv4_step_len.get(int(layer_idx))
        if pend_len is not None:
            return int(pend_len)
        cache = self._request_state.cache
        if cache is None:
            return 0
        if hasattr(cache, "layer_length"):
            return int(cache.layer_length(layer_idx))
        return int(cache.get_seq_length(layer_idx))

    def layer_kv_scope_tags(self, layer_idx: int) -> torch.Tensor | None:
        cache = self._request_state.cache
        return cache.get_kv_scope_tags(layer_idx) if cache is not None else None

    def layer_kv_valid_mask(self, layer_idx: int) -> torch.Tensor | None:
        pend_val = self._request_state.kv4_step_val.get(int(layer_idx))
        if pend_val is not None:
            return pend_val
        cache = self._request_state.cache
        return cache.get_kv_valid_mask(layer_idx) if cache is not None else None

    def layer_sample_kv_lengths(self, layer_idx: int) -> tuple[int, ...] | None:
        pend_sc = self._request_state.kv4_step_sc.get(int(layer_idx))
        if pend_sc is not None:
            return pend_sc
        cache = self._request_state.cache
        return cache.get_sample_kv_lengths(layer_idx) if cache is not None else None

    def compose_path(
        self, src_domain: str, src_version: int, dst_domain: str, dst_version: int | None = None
    ) -> Any:
        return self._request_state.layout_graph.compose_path(src_domain, src_version, dst_domain, dst_version)

    def project_mass(
        self,
        src_domain: str,
        src_version: int,
        values: torch.Tensor,
        dst_domain: str,
        dst_version: int | None = None,
    ) -> torch.Tensor:
        """Project an extensive 1D mass tensor along lineage edges (mass-conserving across `Restore`)."""
        return self._request_state.layout_graph.project_mass(
            src_domain, src_version, values, target_domain=dst_domain, target_version=dst_version
        )

    def get_signal(self, key: SignalKey[Any] | AttnScoreQuery) -> Any:
        lookup = (self._call_key, self._site, key)
        if lookup not in self._request_state.signals:
            raise ConfigValidationError(
                f"Signal {key!r} is not available at ({self._site!r}, call_key={self._call_key!r}); "
                "declare it in SiteBinding.signals first."
            )
        return self._request_state.signals[lookup]

    signal = get_signal

    def resolve_positions(
        self,
        src_domain: str,
        src_version: int,
        indices: torch.Tensor,
        *,
        target_domain: str | None = None,
        target_version: int | None = None,
    ) -> ResolvedPositions:
        tgt_dom = self._modality_map.domain if target_domain is None else target_domain
        tgt_ver = (
            self._modality_map.version
            if (target_domain is None and target_version is None)
            else target_version
        )
        return resolve_positions(
            self._request_state.layout_graph,
            src_domain,
            src_version,
            indices,
            target_domain=tgt_dom,
            target_version=tgt_ver,
        )

    def record_result(self, key: str, value: Any) -> None:
        self._request_state.custom_results[key] = value

    publish_result = record_result

    def record_trainable(self, key: str, value: torch.Tensor) -> None:
        self._request_state.trainable_outputs[key] = value

    def add_aux_loss(self, loss: torch.Tensor) -> None:
        self._request_state.aux_losses.append(loss)

    def defer_check(self, condition: torch.Tensor, message: str) -> None:
        """Register a zero-sync boolean scalar device invariant to be verified at cold request exit."""
        if torch.compiler.is_compiling():
            torch._assert_async(condition)
        elif condition.is_cuda:
            self._request_state.metadata.setdefault("_pending_cuda_checks", []).append((condition, message))
        elif not bool(condition):  # check_public: allow-cold-sync
            raise ConfigValidationError(message)

    @property
    def media_geometry(self) -> MediaGeometry | None:
        return self._request_state.media_geometry

    def aux_model(self, name: str) -> Any:
        rt = self._request_state._runtime_ref
        if rt is None:
            raise BackendCapabilityError("SiteContext.aux_model requires an active Runtime.")
        return rt.resolve_aux_model(name)

    def publish_query_weights(self, key: str, weights: torch.Tensor) -> None:
        """Publish `[B, L_q]` or `[L_q]` non-negative float query weights for `AttnScoreQuery(query_mode='weighted')`."""
        if not isinstance(weights, torch.Tensor) or weights.ndim not in (1, 2):
            raise ConfigValidationError("publish_query_weights expects a 1D `[L_q]` or 2D `[B, L_q]` float Tensor.")
        self._request_state.query_weights[key] = weights

    def run_layers(
        self,
        hidden: torch.Tensor,
        layer_indices: Sequence[int] | None = None,
        *,
        start_layer: int | None = None,
        end_layer: int | None = None,
        attention_mask: torch.Tensor | None = None,
        position_embeddings: tuple[torch.Tensor, torch.Tensor] | None = None,
        use_cache: bool = False,
    ) -> torch.Tensor:
        """Execute speculative / lookahead decoder layers inside an isolated `auxiliary_scope` (`TwigVLM`)."""
        del use_cache
        rt = self._request_state._runtime_ref
        if rt is None:
            raise BackendCapabilityError("SiteContext.run_layers requires an active Runtime.")
        return rt.run_speculative_layers(
            self,
            hidden,
            layer_indices=layer_indices,
            start_layer=start_layer,
            end_layer=end_layer,
            attention_mask=attention_mask,
            position_embeddings=position_embeddings,
        )

    def readout_logprobs(
        self,
        hidden: torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        *,
        token_ids: torch.Tensor | None = None,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        """Compute vocabulary or target-token log-probabilities via native `ReadoutSpec` (`final_norm + lm_head`)."""
        rt = self._request_state._runtime_ref
        if rt is None:
            raise BackendCapabilityError("SiteContext.readout_logprobs requires an active Runtime.")
        h_in = self._hidden if hidden is None else hidden
        return rt.compute_readout_logprobs(h_in, positions=positions, token_ids=token_ids, temperature=temperature)

    def readout_topk(
        self,
        first_arg: int | torch.Tensor = 5,
        hidden: torch.Tensor | None = None,
        *,
        k: int | None = None,
        positions: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `(top_logprobs, top_token_ids)` via native `ReadoutSpec` (`PredictionDynamics`)."""
        rt = self._request_state._runtime_ref
        if rt is None:
            raise BackendCapabilityError("SiteContext.readout_topk requires an active Runtime.")
        if isinstance(first_arg, torch.Tensor):
            h_in = first_arg
            eff_k = 5 if k is None else int(k)
        else:
            h_in = self._hidden if hidden is None else hidden
            eff_k = int(first_arg) if k is None else int(k)
        return rt.compute_readout_topk(h_in, k=eff_k, positions=positions)


__all__ = [
    "LayeredCache",
    "LossContext",
    "MediaGeometry",
    "OperatorRegistration",
    "PrepareContext",
    "PreparedState",
    "ReplayRecord",
    "RequestContext",
    "RequestState",
    "SiteContext",
    "TrainContext",
]
