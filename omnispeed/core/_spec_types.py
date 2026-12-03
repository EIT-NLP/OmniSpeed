# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Declarative topology, projection-axis, side-path, loop, and effect contracts.

Layer L1 (`omnispeed.core`): depends ONLY on Python standard library and `torch`.
Extracted from `omnispeed.core.types` and re-exported there for 100% compatibility.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Generic, Literal, Mapping, Protocol, TypeVar

import torch

LayerStateKind = Literal["token_kv_cache", "recurrent_conv_state", "stateless"]
T_co = TypeVar("T_co", covariant=True)


@dataclass(frozen=True)
class SignalKey(Generic[T_co]):
    """Typed open observation key subscribed via `SiteBinding.signals`."""

    name: str
    description: str = ""


ENC_ATTN_MASS: SignalKey[torch.Tensor] = SignalKey("enc_attn_mass", "Per-token encoder column attention mass [P]")
ENC_ATTN_VMASS: SignalKey[torch.Tensor] = SignalKey("enc_attn_vmass", "Per-token V-norm-weighted encoder attention mass [P]")
ENC_ATTN_NODIAG: SignalKey[torch.Tensor] = SignalKey("enc_attn_nodiag", "Per-token off-diagonal encoder attention mass [P]")
# Identity aliases preserving 100% compatibility with existing vision compressors and probes (`is`-identical):
VIT_ATTN_MASS = ENC_ATTN_MASS
VIT_ATTN_VMASS = ENC_ATTN_VMASS
VIT_ATTN_NODIAG = ENC_ATTN_NODIAG
ENC_ATTN_KEYS: SignalKey[torch.Tensor] = SignalKey("enc_attn_keys", "Frontend encoder post-RoPE key states")
PROJ_IN: SignalKey[torch.Tensor] = SignalKey("proj_in", "Pre-projector frontend hidden states")
LLM_ATTN_IN: SignalKey[torch.Tensor] = SignalKey("llm_attn_in", "Post-LN1 input to Q/K/V projections")
LLM_ATTN_O_IN: SignalKey[torch.Tensor] = SignalKey("llm_attn_o_in", "Pre-o_proj attention context input")
LLM_ATTN_OUT: SignalKey[torch.Tensor] = SignalKey("llm_attn_out", "Sublayer self-attention delta output")
LLM_ATTN_QK: SignalKey[tuple[torch.Tensor, torch.Tensor]] = SignalKey("llm_attn_qk", "Post-RoPE (Q, K) pair")
LLM_ROPE_COS_SIN: SignalKey[tuple[torch.Tensor, torch.Tensor]] = SignalKey("llm_rope_cos_sin", "Layer (cos, sin) RoPE")
LLM_FFN_IN: SignalKey[torch.Tensor] = SignalKey("llm_ffn_in", "Post-LN2 input to gate/up projections")
LLM_FFN_DOWN_IN: SignalKey[torch.Tensor] = SignalKey("llm_ffn_down_in", "Intermediate SiLU(gate)*up input to down_proj")
LLM_FFN_OUT: SignalKey[torch.Tensor] = SignalKey("llm_ffn_out", "Sublayer FFN/MoE delta output")
LLM_MOE_ROUTER_LOGITS: SignalKey[torch.Tensor] = SignalKey("llm_moe_router_logits", "MoE router gate logits [N, E]")


@dataclass(frozen=True)
class AttnScoreQuery:
    """FA2/SDPA-friendly subset attention score subscription."""

    query_mode: Literal["last_token", "last_text_token", "last_k", "text_only", "all", "weighted"] = "last_token"
    last_k: int = 1
    pre_rope: bool = False
    reduce_heads: Literal["mean", "max", "none"] = "mean"
    weight_key: str | None = None

    def __post_init__(self) -> None:
        if self.query_mode == "last":
            object.__setattr__(self, "query_mode", "last_token")


@dataclass(frozen=True)
class AuxModelSpec:
    """Declarative external guidance / encoder model resource loaded lazily by L4/L5."""

    name: str
    model_id_or_path: str = ""
    loader_kind: Literal["auto_model", "auto_causal_lm", "auto_processor", "custom"] = "auto_model"
    trust_remote_code: bool = False
    dtype: str = "auto"
    device: str = "model"
    custom_loader: Any = None
    model_path: str = ""

    def __post_init__(self) -> None:
        if not self.model_id_or_path and self.model_path:
            object.__setattr__(self, "model_id_or_path", self.model_path)
        elif self.model_id_or_path and not self.model_path:
            object.__setattr__(self, "model_path", self.model_id_or_path)


@dataclass(frozen=True)
class ReadoutSpec:
    """Backbone-native final norm + LM head readout descriptor."""

    norm: Any
    lm_head: Any
    vocab_size: int


@dataclass(frozen=True)
class LayerFFNSchema:
    """Declarative per-layer FFN / Sparse-MoE topology schema."""

    layer_idx: int
    is_moe: bool = False
    num_experts: int = 0
    num_experts_per_tok: int = 0
    has_shared_expert: bool = False
    moe_inter_size: int = 0
    dense_inter_size: int = 0
    shared_expert_inter_size: int = 0


@dataclass(frozen=True)
class TowerSpec:
    """Thin declarative frontend-tower relation (references existing `ComponentSpec`s without duplicating layer/merge fields)."""

    name: str
    encoder_component: str
    projector_component: str | None = None
    modalities: tuple[str, ...] = ()
    align_group: str | None = None
    depends_on: tuple[str, ...] = ()


def validate_towers_spec(
    towers: tuple[TowerSpec, ...], components: Mapping[str, Any], model_type: str
) -> None:
    """Validate unique `TowerSpec.name`, component refs, and acyclic `depends_on` graph."""
    from omnispeed.core._errors import ConfigValidationError

    seen_names: set[str] = set()
    for t in towers:
        if t.name in seen_names:
            raise ConfigValidationError(f"Duplicate TowerSpec.name={t.name!r} in ModelSpec({model_type!r}).")
        seen_names.add(t.name)
        if t.encoder_component not in components:
            raise ConfigValidationError(
                f"TowerSpec({t.name!r}).encoder_component={t.encoder_component!r} not in ModelSpec.components {sorted(components)}."
            )
        if t.projector_component is not None and t.projector_component not in components:
            raise ConfigValidationError(
                f"TowerSpec({t.name!r}).projector_component={t.projector_component!r} not in ModelSpec.components {sorted(components)}."
            )
    if not towers:
        return
    edges: dict[str, set[str]] = {t.name: set() for t in towers}
    indeg: dict[str, int] = {t.name: 0 for t in towers}
    for t in towers:
        for dep in t.depends_on:
            if dep not in seen_names:
                raise ConfigValidationError(
                    f"TowerSpec({t.name!r}).depends_on references unknown tower {dep!r}; available: {sorted(seen_names)}."
                )
            if dep == t.name:
                raise ConfigValidationError(f"TowerSpec({t.name!r}) cannot depend on itself.")
            if t.name not in edges[dep]:
                edges[dep].add(t.name)
                indeg[t.name] += 1
    q = [n for n, d in indeg.items() if d == 0]
    visited = 0
    while q:
        cur = q.pop(0)
        visited += 1
        for nxt in edges[cur]:
            indeg[nxt] -= 1
            if indeg[nxt] == 0:
                q.append(nxt)
    if visited != len(towers):
        cyc = sorted(n for n, d in indeg.items() if d > 0)
        raise ConfigValidationError(f"Cyclic TowerSpec.depends_on in ModelSpec({model_type!r}): {cyc}.")


@dataclass(frozen=True)
class ComponentSpec:
    """Modality-agnostic model component declaration (e.g. 'vision', 'audio', 'llm')."""

    name: str
    num_layers: int
    rope_seq_dim: int = 1
    metadata: tuple[tuple[str, Any], ...] = ()
    position_id_dims: Literal[1, 3] = 1
    decoder_returns_tuple: bool = True
    stream_group: str | None = None
    stream_order: int = 100
    is_frontend: bool = False
    grid_locked: bool = False
    ffn_is_gated: bool = True
    max_rounds: int = 1

    def get_meta(self, key: str, default: Any = None) -> Any:
        for k, v in self.metadata:
            if k == key:
                return v
        return default


@dataclass(frozen=True)
class SiteSpec:
    """Semantic intervention boundary declared by a `ModelSpec`."""

    name: str
    component: str
    layer_idx: int | None
    kind: str
    state_kind: LayerStateKind = "stateless"
    merge_unit: int = 1
    allow_token_prune_timings: tuple[str, ...] = ("post",)
    tags: frozenset[str] = field(default_factory=frozenset)
    subunit_axis: tuple[str, int] | None = None
    grid_locked: bool = False


@dataclass(frozen=True)
class AxisSegment:
    """Contiguous slice `offset + u * unit_stride + [0, width)` owned by unit `u` on a physical tensor dim."""

    field: str
    offset: int
    unit_stride: int
    width: int


@dataclass(frozen=True)
class ProjectionAxisSpec:
    """Logical axis metadata for a `ManagedProjection` (supports heterogeneous non-contiguous `segments`)."""

    axis_name: str
    dim: Literal[0, 1]
    num_units: int
    unit_size: int
    alignment: int = 1
    interleaved_fields: tuple[str, ...] = ()
    coupled_projections: tuple[str, ...] = ()
    segments: tuple[AxisSegment, ...] = ()
    role: str = "other"
    quantizable: bool = True


@dataclass(frozen=True)
class LayerAttnSchema:
    """Declarative per-layer token-mixer geometry (eliminates `hidden_size // num_heads` and model-name branches)."""

    layer_idx: int
    state_kind: LayerStateKind
    head_dim: int
    num_heads: int
    num_kv_heads: int
    head_v_dim: int | None = None
    rotary_dim: int | None = None
    has_qk_norm: bool = False
    attn_output_gate: Literal["none", "sigmoid", "silu"] = "none"
    rms_norm_zero_centered: bool = False
    conv_kernel_size: int = 0
    linear_proj_layout: Literal["none", "split_4", "fused_2"] = "none"


@dataclass(frozen=True)
class RecurrentStateSpec:
    """Fixed-shape per-layer state schema for `recurrent_conv_state` (`GatedDeltaNet`)."""

    conv_dim: int
    conv_kernel: int
    num_state_groups: int
    heads_per_group: int
    k_head_dim: int
    v_head_dim: int
    state_dtype: str = "float32"

    @property
    def v_heads_per_group(self) -> int:
        return self.heads_per_group


@dataclass(frozen=True)
class SidePathSpec:
    """Backbone-neutral `co_indexed_linear` side-stream specification (`mtp.*`, `loop_h0`, `DeepStack`)."""

    name: str
    kind: Literal["co_indexed_linear"] = "co_indexed_linear"
    source_domain: str = "vision"
    export_sites: tuple[str, ...] = ()
    inject_sites: tuple[str, ...] = ()
    allow_linear_merge: bool = True
    allow_custom_transform: bool = False
    active_by_default: bool = True


@dataclass(frozen=True)
class LoopSpec:
    """Declarative native depth-loop contract."""

    component: str = "llm"
    body_layers: tuple[int, ...] = ()
    max_rounds: int = 1
    inject_h0_residual: bool = True
    exit_policy: Literal["none", "token_exit"] = "token_exit"
    exit_kv_source: Literal["last_executed_round"] = "last_executed_round"


@dataclass(frozen=True)
class ActionEffectSpec:
    """Static summary of dynamic actions for 0.1s `bind()` preflight checks."""

    action_kind: Literal["token_prune", "kv_prune", "skip", "replace", "quant"]
    target: str | None = None
    token_scope_is_all: bool = False
    token_scope_all_tokens: bool | None = None
    kv_mode: Literal["drop", "keep"] | None = None
    replace_kind: Literal["pattern_replace", "operator_replace"] | None = None
    effective_state: LayerStateKind | None = None
    uses_kv_scope: bool = False
    uses_kv_positions: bool = False
    channel_axis: Literal["ffn_channel", "rank"] = "ffn_channel"
    trainable: bool = False
    repack_merger_unit: bool = False
    continuous_positions: bool = False
    is_temporary_merge: bool = False
    is_restore: bool = False
    restore_from_site: str | None = None
    uses_query_scope: bool = False
    uses_partial_heads: bool = False
    uses_partial_state_groups: bool = False
    uses_experts: bool = False
    replace_variant: str | None = None
    has_state_converter: bool = False
    custom_transform: bool = False


@dataclass(frozen=True)
class OpExecutionCount:
    """Real physical work ledger emitted by an `OpImpl` invocation."""

    op_name: str
    backend: Literal["accel", "ref"]
    input_tokens: int
    output_tokens: int
    active_tokens: int | None = None
    extra: tuple[tuple[str, Any], ...] = ()


class ModelSpecProtocol(Protocol):
    """L1 protocol exposing `ModelSpec` topology to `Compressor.bindings(spec)`."""

    @property
    def model_type(self) -> str: ...

    @property
    def components(self) -> Mapping[str, ComponentSpec]: ...

    @property
    def towers(self) -> tuple[TowerSpec, ...]: ...

    @property
    def sites(self) -> Mapping[str, SiteSpec]: ...

    @property
    def projections(self) -> Mapping[str, ProjectionAxisSpec]: ...

    @property
    def layer_state_types(self) -> tuple[LayerStateKind, ...]: ...

    @property
    def layer_schemas(self) -> tuple[LayerAttnSchema, ...]: ...

    @property
    def ffn_schemas(self) -> tuple[LayerFFNSchema, ...]: ...

    @property
    def recurrent_state_specs(self) -> Mapping[int, RecurrentStateSpec]: ...

    @property
    def side_paths(self) -> tuple[SidePathSpec, ...]: ...

    @property
    def loop_spec(self) -> LoopSpec | None: ...

    @property
    def deferred_components(self) -> frozenset[str]: ...

    def expand_sites(self, pattern: str) -> tuple[str, ...]: ...

    def query_sites(
        self,
        *,
        component: str | None = None,
        kind: str | None = None,
        tag: str | None = None,
        state_kind: LayerStateKind | None = None,
    ) -> tuple[str, ...]: ...

    def first_layer_with_state(
        self,
        state_kind: LayerStateKind,
        *,
        after: int = 0,
        component: str = "llm",
    ) -> int | None: ...

    def resolve_layer_site(
        self,
        kind: str,
        *,
        layer_idx: int,
        require_state: LayerStateKind | None = None,
        component: str = "llm",
    ) -> str: ...


class ManagedProjectionProtocol(Protocol):
    """L1 protocol for controlled linear projections."""

    @property
    def name(self) -> str: ...

    @property
    def axes(self) -> Mapping[str, ProjectionAxisSpec]: ...

    def project(
        self,
        x: torch.Tensor,
        in_sel: torch.Tensor | None = None,
        out_sel: torch.Tensor | None = None,
    ) -> torch.Tensor: ...


__all__ = [
    "ActionEffectSpec",
    "AttnScoreQuery",
    "AuxModelSpec",
    "AxisSegment",
    "ComponentSpec",
    "ENC_ATTN_KEYS",
    "ENC_ATTN_MASS",
    "ENC_ATTN_NODIAG",
    "ENC_ATTN_VMASS",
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
    "OpExecutionCount",
    "PROJ_IN",
    "ProjectionAxisSpec",
    "ReadoutSpec",
    "RecurrentStateSpec",
    "SidePathSpec",
    "SignalKey",
    "SiteSpec",
    "TowerSpec",
    "VIT_ATTN_MASS",
    "VIT_ATTN_NODIAG",
    "VIT_ATTN_VMASS",
]
