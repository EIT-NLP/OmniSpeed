# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""OmniSpeed L1 Core Contracts (PEP 562 lazy exports so `omnispeed.core.modality` stays zero-`torch`)."""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from omnispeed.core._alignment import (
        MediaGeometry,
        OutputAlignment,
        gather_origin_columns,
        project_origin_tensor_to_layout,
    )
    from omnispeed.core.backend_registry import (
        LinearBackend,
        get_linear_backend_factory,
        has_linear_backend,
        register_linear_backend,
    )
    from omnispeed.core.compressor import Compressor, SingleSitePruner, SiteBinding, allocate_modality_budget
    from omnispeed.core.layout import (
        DeltaStatus,
        LayoutDelta,
        LayoutGraph,
        ModalityMap,
        ResolvedPositions,
        compute_padded_slot_indices,
        resolve_positions,
    )
    from omnispeed.core.modality import (
        Modality,
        ModalityCode,
        ModalityId,
        canonical_scope,
        canonical_target_modality,
        get_modality,
        is_media_modality,
        list_modalities,
        media_modalities,
        modality_from_code,
        modality_name,
        register_modality,
        registered_custom_modalities,
        resolve_target_modalities,
        valid_scope_names,
    )
    from omnispeed.core.quant_format import (
        CanonicalInt4Weight,
        concat_canonical_int4,
        convert_canonical_to_aten_int4pack,
        dequantize_canonical_int4,
        emulate_per_token_fp8_e4m3,
        quantize_symmetric_int4_g128,
        slice_canonical_int4,
    )
    from omnispeed.core.regions import (
        CoordMode,
        SinkReferential,
        WindowPattern,
        decode_query_scope_matches,
        kv_tags_to_scope_mask_2d,
        modality_mask,
        parse_window_pattern,
        region_overlap_2d,
        region_overlap_3d,
        scope_atoms,
        scopes_overlap,
        subunits_overlap,
    )
    from omnispeed.core.state import (
        LayeredCache,
        LossContext,
        PrepareContext,
        PreparedState,
        ReplayRecord,
        RequestContext,
        RequestState,
        SiteContext,
        TrainContext,
    )
    from omnispeed.core.types import (
        ALL_ACTIVE,
        Action,
        ActionEffectSpec,
        AttnScoreQuery,
        AuxModelSpec,
        AxisSegment,
        BackendCapabilityError,
        ComponentSpec,
        ConfigValidationError,
        DECODE_ONLY,
        ENC_ATTN_KEYS,
        ENC_ATTN_MASS,
        ENC_ATTN_NODIAG,
        ENC_ATTN_VMASS,
        INFER_ALL,
        IndexSelection,
        KVPrune,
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
        OmniSpeedError,
        OpExecutionCount,
        PREFILL_AND_TRAIN,
        PREFILL_ONLY,
        PROJ_IN,
        PatchConflictError,
        PatchSpec,
        Phase,
        PlanConflictError,
        ProjectionAxisSpec,
        Quant,
        ReadoutSpec,
        RecurrentStateSpec,
        Region,
        Replace,
        SidePathSpec,
        SignalKey,
        SiteSpec,
        Skip,
        TRAIN_ONLY,
        TokenPrune,
        TowerSpec,
        UnsupportedGenerationModeError,
        VIT_ATTN_MASS,
        VIT_ATTN_NODIAG,
        VIT_ATTN_VMASS,
    )

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    **{
        k: ("omnispeed.core._alignment", k)
        for k in ("MediaGeometry", "OutputAlignment", "gather_origin_columns", "project_origin_tensor_to_layout")
    },
    **{
        k: ("omnispeed.core._errors", k)
        for k in (
            "BackendCapabilityError",
            "ConfigValidationError",
            "OmniSpeedError",
            "PatchConflictError",
            "PlanConflictError",
            "UnsupportedGenerationModeError",
        )
    },
    **{
        k: ("omnispeed.core.backend_registry", k)
        for k in ("LinearBackend", "get_linear_backend_factory", "has_linear_backend", "register_linear_backend")
    },
    **{k: ("omnispeed.core.compressor", k) for k in ("Compressor", "SingleSitePruner", "SiteBinding", "allocate_modality_budget")},
    **{
        k: ("omnispeed.core.layout", k)
        for k in (
            "DeltaStatus",
            "LayoutDelta",
            "LayoutGraph",
            "ModalityMap",
            "ResolvedPositions",
            "compute_padded_slot_indices",
            "resolve_positions",
        )
    },
    **{
        k: ("omnispeed.core.modality", k)
        for k in (
            "Modality",
            "ModalityCode",
            "ModalityId",
            "canonical_scope",
            "canonical_target_modality",
            "get_modality",
            "is_media_modality",
            "list_modalities",
            "media_modalities",
            "modality_from_code",
            "modality_name",
            "register_modality",
            "registered_custom_modalities",
            "resolve_target_modalities",
            "valid_scope_names",
        )
    },
    **{
        k: ("omnispeed.core.quant_format", k)
        for k in (
            "CanonicalInt4Weight",
            "concat_canonical_int4",
            "convert_canonical_to_aten_int4pack",
            "dequantize_canonical_int4",
            "emulate_per_token_fp8_e4m3",
            "quantize_symmetric_int4_g128",
            "slice_canonical_int4",
        )
    },
    **{
        k: ("omnispeed.core.regions", k)
        for k in (
            "CoordMode",
            "SinkReferential",
            "WindowPattern",
            "decode_query_scope_matches",
            "kv_tags_to_scope_mask_2d",
            "modality_mask",
            "parse_window_pattern",
            "region_overlap_2d",
            "region_overlap_3d",
            "scope_atoms",
            "scopes_overlap",
            "subunits_overlap",
        )
    },
    **{
        k: ("omnispeed.core.state", k)
        for k in (
            "LayeredCache",
            "LossContext",
            "PrepareContext",
            "PreparedState",
            "ReplayRecord",
            "RequestContext",
            "RequestState",
            "SiteContext",
            "TrainContext",
        )
    },
    **{
        k: ("omnispeed.core.types", k)
        for k in (
            "ALL_ACTIVE",
            "Action",
            "ActionEffectSpec",
            "AttnScoreQuery",
            "AuxModelSpec",
            "AxisSegment",
            "ComponentSpec",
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
            "OpExecutionCount",
            "PREFILL_AND_TRAIN",
            "PREFILL_ONLY",
            "PROJ_IN",
            "PatchSpec",
            "Phase",
            "ProjectionAxisSpec",
            "Quant",
            "ReadoutSpec",
            "RecurrentStateSpec",
            "Region",
            "Replace",
            "SidePathSpec",
            "SignalKey",
            "SiteSpec",
            "Skip",
            "TRAIN_ONLY",
            "TokenPrune",
            "TowerSpec",
            "VIT_ATTN_MASS",
            "VIT_ATTN_NODIAG",
            "VIT_ATTN_VMASS",
        )
    },
}

__all__ = sorted(_LAZY_EXPORTS)


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_path, attr_name = target
    val = getattr(importlib.import_module(mod_path), attr_name)  # check_public: allow-dynamic-import
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
