# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Lazy backbone registry and `get_model_spec` resolution.

Layer L2 (`omnispeed.backbones`): depends ONLY on `omnispeed.core`, `torch`, and stdlib.
Zero top-level `transformers` import so `bind(config_path, recipe)` executes in <0.1s.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

import importlib
import json
from os import PathLike
from pathlib import Path
from typing import Any, Mapping, Sequence

from omnispeed.backbones.spec import ManagedProjection, ModelSpec
from omnispeed.core.types import ConfigValidationError

_BACKBONE_MODULES: dict[str, str] = {
    "tiny_llm": "omnispeed.backbones.tiny_llm",
    "tiny_loop_llm": "omnispeed.backbones.tiny_loop_llm",
    "qwen2_5_vl": "omnispeed.backbones.qwen25_vl",
    "qwen3_vl": "omnispeed.backbones.qwen3_vl",
    "qwen3_vl_text": "omnispeed.backbones.qwen3_vl",
    "qwen3_vl_moe": "omnispeed.backbones.qwen3_vl_moe",
    "qwen3_vl_moe_text": "omnispeed.backbones.qwen3_vl_moe",
    "qwen2_5_omni": "omnispeed.backbones.qwen25_omni",
    "qwen2_5_omni_thinker": "omnispeed.backbones.qwen25_omni",
    "qwen3_omni_moe": "omnispeed.backbones.qwen3_omni_moe",
    "qwen3_omni_moe_thinker": "omnispeed.backbones.qwen3_omni_moe",
    "llava_qwen": "omnispeed.backbones.llava_ov",
    "qwen3_5": "omnispeed.backbones.qwen35",
    "qwen3_5_text": "omnispeed.backbones.qwen35",
    "qwen3_next": "omnispeed.backbones.qwen35",
}

_BACKBONE_BY_ARCH: dict[tuple[str, str], str] = {
    ("llava", "LlavaQwenForCausalLM"): "omnispeed.backbones.llava_ov",
}


def register_backbone(
    model_type: str,
    module_path: str,
    *,
    architecture: str | None = None,
) -> None:
    """Register a lazy module path (`build_spec` + `install`) for `model_type` (optionally scoped to `architecture`)."""
    if not model_type or not isinstance(model_type, str):
        raise ConfigValidationError("model_type must be a non-empty string.")
    if architecture is not None:
        if not isinstance(architecture, str) or not architecture:
            raise ConfigValidationError("architecture must be a non-empty string when provided.")
        key = (model_type, architecture)
        if key in _BACKBONE_BY_ARCH and _BACKBONE_BY_ARCH[key] != module_path:
            raise ConfigValidationError(f"Backbone {key!r} is already registered.")
        _BACKBONE_BY_ARCH[key] = module_path
        return
    if model_type in _BACKBONE_MODULES and _BACKBONE_MODULES[model_type] != module_path:
        raise ConfigValidationError(f"Backbone {model_type!r} is already registered.")
    _BACKBONE_MODULES[model_type] = module_path


def load_backbone_module(model_type: str, architectures: Sequence[str] = ()) -> Any:
    for arch in architectures:
        key = (model_type, str(arch))
        if key in _BACKBONE_BY_ARCH:
            return importlib.import_module(_BACKBONE_BY_ARCH[key])  # check_public: allow-dynamic-import
    if model_type in _BACKBONE_MODULES:
        return importlib.import_module(_BACKBONE_MODULES[model_type])  # check_public: allow-dynamic-import
    arch_for_mt = sorted(a for (mt, a) in _BACKBONE_BY_ARCH if mt == model_type)
    if arch_for_mt:
        raise ConfigValidationError(
            f"Unsupported architecture {list(architectures)!r} for model_type={model_type!r}; "
            f"supported architectures: {arch_for_mt}."
        )
    all_mt = sorted(set(_BACKBONE_MODULES) | {mt for (mt, _) in _BACKBONE_BY_ARCH})
    raise ConfigValidationError(
        f"Unsupported model_type={model_type!r}; registered backbones: {all_mt}."
    )


def unwrap_model(model: Any) -> Any:
    """Unwrap PEFT / DDP / FSDP / `torch.compile` wrappers to reach the native model."""
    cur = model
    for _ in range(8):
        if hasattr(cur, "get_base_model") and callable(cur.get_base_model):
            nxt = cur.get_base_model()
            if nxt is not None and nxt is not cur:
                cur = nxt
                continue
        for attr in ("_orig_mod", "_fsdp_wrapped_module", "module"):
            nxt = getattr(cur, attr, None)
            if nxt is not None and nxt is not cur:
                cur = nxt
                break
        else:
            break
    return cur


def _extract_config_dict(model_or_config: Any) -> dict[str, Any]:
    if isinstance(model_or_config, Mapping):
        return dict(model_or_config)
    if isinstance(model_or_config, (str, PathLike)):
        p = Path(model_or_config)
        cfg_file = p / "config.json" if p.is_dir() else p
        if not cfg_file.is_file():
            raise ConfigValidationError(f"Config file not found at {cfg_file}.")
        return json.loads(cfg_file.read_text(encoding="utf-8"))
    unwrapped = unwrap_model(model_or_config)
    cfg = getattr(unwrapped, "config", model_or_config)
    if hasattr(cfg, "to_dict") and callable(cfg.to_dict):
        return dict(cfg.to_dict())
    raise ConfigValidationError(
        f"Cannot extract model config from {type(model_or_config).__name__}; "
        "pass a ModelSpec, nn.Module with .config, config dict, or path to config.json."
    )


def get_model_spec(model_or_config: Any) -> ModelSpec:
    """Resolve `ModelSpec` in <0.1s from `ModelSpec`, `config.json` path, dict, or `nn.Module`."""
    if isinstance(model_or_config, ModelSpec):
        return model_or_config
    cfg_dict = _extract_config_dict(model_or_config)
    model_type = cfg_dict.get("model_type")
    if not isinstance(model_type, str) or not model_type:
        raise ConfigValidationError("Config dictionary is missing a valid 'model_type' string.")
    raw_archs = cfg_dict.get("architectures")
    archs: list[str] = [str(a) for a in raw_archs if a] if isinstance(raw_archs, (list, tuple)) else []
    if not isinstance(model_or_config, (Mapping, str, PathLike)):
        cls_name = type(unwrap_model(model_or_config)).__name__
        if cls_name and cls_name not in archs:
            archs.append(cls_name)
    mod = load_backbone_module(model_type, tuple(archs))
    return mod.build_spec(cfg_dict)


__all__ = [
    "ManagedProjection",
    "ModelSpec",
    "get_model_spec",
    "load_backbone_module",
    "register_backbone",
    "unwrap_model",
]
