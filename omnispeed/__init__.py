# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""OmniSpeed v1.0 Public Package Facade.

Top-level `import omnispeed` uses PEP 562 lazy resolution so cold CLI preflight (`omnispeed {train,eval,profile,analyze}`)
runs in `< 0.05s` with zero `torch`, `transformers.models`, `swift`, `lmms_eval`, `llava`, or compressor imports.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from omnispeed._runtime.calibrate import calibrate
    from omnispeed._runtime.flops import FlopsReport, estimate_flops
    from omnispeed._runtime.trace import ForwardTrace, TraceEvent, TraceWarning
    from omnispeed.backbones import ManagedProjection, ModelSpec, get_model_spec
    from omnispeed.checkpoint import export_compressed_tensors, load_compressed, save_compressed
    from omnispeed.compressors.ops import OpImpl
    from omnispeed.core import (
        ALL_ACTIVE,
        Action,
        AttnScoreQuery,
        AuxModelSpec,
        Compressor,
        DECODE_ONLY,
        INFER_ALL,
        IndexSelection,
        KVPrune,
        LayeredCache,
        LossContext,
        MediaGeometry,
        Modality,
        ModalityId,
        ModalityMap,
        OmniSpeedError,
        OutputAlignment,
        PREFILL_AND_TRAIN,
        PREFILL_ONLY,
        PrepareContext,
        Quant,
        Region,
        Replace,
        RequestContext,
        SignalKey,
        SingleSitePruner,
        SiteBinding,
        SiteContext,
        Skip,
        TRAIN_ONLY,
        TokenPrune,
        TowerSpec,
        TrainContext,
        get_modality,
        list_modalities,
        register_modality,
    )
    from omnispeed.recipe import dump_recipe, list_methods, parse_recipe, register
    from omnispeed.runtime import ExecutionPlan, Runtime, apply, bind

__version__ = "1.0.0"

_CORE_EXPORTS: tuple[str, ...] = (
    "ALL_ACTIVE",
    "Action",
    "AttnScoreQuery",
    "AuxModelSpec",
    "Compressor",
    "DECODE_ONLY",
    "INFER_ALL",
    "IndexSelection",
    "KVPrune",
    "LayeredCache",
    "LossContext",
    "MediaGeometry",
    "ModalityMap",
    "OmniSpeedError",
    "OutputAlignment",
    "PREFILL_AND_TRAIN",
    "PREFILL_ONLY",
    "PrepareContext",
    "Quant",
    "Region",
    "Replace",
    "RequestContext",
    "SignalKey",
    "SingleSitePruner",
    "SiteBinding",
    "SiteContext",
    "Skip",
    "TRAIN_ONLY",
    "TokenPrune",
    "TowerSpec",
    "TrainContext",
)

_LAZY_FACADE_ATTRS: dict[str, tuple[str, str]] = {
    **{k: ("omnispeed.core", k) for k in _CORE_EXPORTS},
    "Modality": ("omnispeed.core.modality", "Modality"),
    "ModalityId": ("omnispeed.core.modality", "ModalityId"),
    "get_modality": ("omnispeed.core.modality", "get_modality"),
    "list_modalities": ("omnispeed.core.modality", "list_modalities"),
    "register_modality": ("omnispeed.core.modality", "register_modality"),
    "ManagedProjection": ("omnispeed.backbones", "ManagedProjection"),
    "ModelSpec": ("omnispeed.backbones", "ModelSpec"),
    "get_model_spec": ("omnispeed.backbones", "get_model_spec"),
    "dump_recipe": ("omnispeed.recipe", "dump_recipe"),
    "list_methods": ("omnispeed.recipe", "list_methods"),
    "parse_recipe": ("omnispeed.recipe", "parse_recipe"),
    "register": ("omnispeed.recipe", "register"),
    "ExecutionPlan": ("omnispeed.runtime", "ExecutionPlan"),
    "Runtime": ("omnispeed.runtime", "Runtime"),
    "apply": ("omnispeed.runtime", "apply"),
    "bind": ("omnispeed.runtime", "bind"),
    "calibrate": ("omnispeed._runtime.calibrate", "calibrate"),
    "estimate_flops": ("omnispeed._runtime.flops", "estimate_flops"),
    "FlopsReport": ("omnispeed._runtime.flops", "FlopsReport"),
    "ForwardTrace": ("omnispeed._runtime.trace", "ForwardTrace"),
    "TraceEvent": ("omnispeed._runtime.trace", "TraceEvent"),
    "TraceWarning": ("omnispeed._runtime.trace", "TraceWarning"),
    "OpImpl": ("omnispeed.compressors.ops", "OpImpl"),
    "export_compressed_tensors": ("omnispeed.checkpoint", "export_compressed_tensors"),
    "load_compressed": ("omnispeed.checkpoint", "load_compressed"),
    "save_compressed": ("omnispeed.checkpoint", "save_compressed"),
}

__all__ = [
    "ALL_ACTIVE",
    "Action",
    "AttnScoreQuery",
    "AuxModelSpec",
    "Compressor",
    "DECODE_ONLY",
    "ExecutionPlan",
    "FlopsReport",
    "ForwardTrace",
    "INFER_ALL",
    "IndexSelection",
    "KVPrune",
    "LayeredCache",
    "LossContext",
    "ManagedProjection",
    "MediaGeometry",
    "Modality",
    "ModalityId",
    "ModalityMap",
    "ModelSpec",
    "OmniSpeedError",
    "OpImpl",
    "OutputAlignment",
    "PREFILL_AND_TRAIN",
    "PREFILL_ONLY",
    "PrepareContext",
    "Quant",
    "Region",
    "Replace",
    "RequestContext",
    "Runtime",
    "SignalKey",
    "SingleSitePruner",
    "SiteBinding",
    "SiteContext",
    "Skip",
    "TRAIN_ONLY",
    "TokenPrune",
    "TowerSpec",
    "TraceEvent",
    "TraceWarning",
    "TrainContext",
    "__version__",
    "apply",
    "bind",
    "calibrate",
    "dump_recipe",
    "estimate_flops",
    "export_compressed_tensors",
    "get_modality",
    "get_model_spec",
    "list_methods",
    "list_modalities",
    "load_compressed",
    "parse_recipe",
    "register",
    "register_modality",
    "save_compressed",
]


def __getattr__(name: str) -> Any:
    target = _LAZY_FACADE_ATTRS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_path, attr_name = target
    val = getattr(importlib.import_module(mod_path), attr_name)  # check_public: allow-dynamic-import
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
