# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Lazy `LLaVA-NeXT` / `LLaVA-OneVision` checkpoint loader bridge (`Layer L5`).

Never imported by top-level `import omnispeed` or `omnispeed.backbones.*`.
Automatically resolves offline `mm_vision_tower` relative sibling directories when the serialized
checkpoint `config.json` contains a stale training-machine path.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

import json
from os import PathLike
from pathlib import Path
from typing import Any

import torch
from torch import nn

from omnispeed.core.types import ConfigValidationError


def resolve_llava_vision_tower_path(
    model_path: str | PathLike[str],
    cfg_dict: dict[str, Any],
    *,
    vision_tower_path: str | PathLike[str] | None = None,
) -> str | None:
    """Resolve `mm_vision_tower` to an existing local directory without hardcoded cluster paths."""
    if vision_tower_path is not None:
        return str(vision_tower_path)
    raw_vt = cfg_dict.get("mm_vision_tower")
    if not isinstance(raw_vt, str) or not raw_vt:
        return None
    vt_p = Path(raw_vt)
    if vt_p.exists():
        return str(vt_p)
    model_dir = Path(model_path).resolve()
    if model_dir.is_file():
        model_dir = model_dir.parent
    sibling = model_dir.parent / Path(raw_vt.replace("\\", "/")).name
    if sibling.is_dir():
        return str(sibling)
    return raw_vt


def load_llava_onevision_model(
    model_path: str | PathLike[str],
    *,
    vision_tower_path: str | PathLike[str] | None = None,
    torch_dtype: torch.dtype = torch.bfloat16,
    attn_implementation: str = "flash_attention_2",
    device: str | torch.device | None = None,
) -> tuple[Any, nn.Module, Any]:
    """Lazily import `llava`, resolve `mm_vision_tower`, and load `(tokenizer, model, image_processor)`."""
    from llava.model.language_model.llava_qwen import LlavaQwenConfig, LlavaQwenForCausalLM
    from transformers import AutoTokenizer

    m_dir = Path(model_path)
    cfg_file = m_dir / "config.json" if m_dir.is_dir() else m_dir
    if not cfg_file.is_file():
        raise ConfigValidationError(f"LLaVA-OneVision config.json not found at {cfg_file}.")
    cfg_raw = json.loads(cfg_file.read_text(encoding="utf-8"))
    resolved_vt = resolve_llava_vision_tower_path(m_dir, cfg_raw, vision_tower_path=vision_tower_path)

    cfg_obj = LlavaQwenConfig.from_pretrained(str(m_dir))
    if resolved_vt is not None:
        cfg_obj.mm_vision_tower = resolved_vt
        cfg_obj.vision_tower = resolved_vt

    tokenizer = AutoTokenizer.from_pretrained(str(m_dir), use_fast=False)
    model = LlavaQwenForCausalLM.from_pretrained(
        str(m_dir),
        config=cfg_obj,
        torch_dtype=torch_dtype,
        attn_implementation=attn_implementation,
        low_cpu_mem_usage=True,
    )
    vt = model.get_vision_tower()
    if vt is not None:
        if not getattr(vt, "is_loaded", False):
            vt.load_model()
        vt.to(dtype=torch_dtype)
    if device is not None:
        model = model.to(device=device)
        if vt is not None:
            vt.to(device=device, dtype=torch_dtype)
    model.eval()
    image_processor = getattr(vt, "image_processor", None)
    return tokenizer, model, image_processor


def instantiate_empty_llava_onevision(
    model_path: str | PathLike[str],
    *,
    vision_tower_path: str | PathLike[str] | None = None,
) -> nn.Module:
    """Instantiate a `"meta"`-device `LlavaQwenForCausalLM` shell without loading tokenizer or weights."""
    from llava.model.language_model.llava_qwen import LlavaQwenConfig, LlavaQwenForCausalLM
    from llava.model.multimodal_encoder.siglip_encoder import SigLipVisionModel

    m_dir = Path(model_path)
    cfg_file = m_dir / "config.json" if m_dir.is_dir() else m_dir
    if not cfg_file.is_file():
        raise ConfigValidationError(f"LLaVA-OneVision config.json not found at {cfg_file}.")
    cfg_raw = json.loads(cfg_file.read_text(encoding="utf-8"))
    resolved_vt = resolve_llava_vision_tower_path(m_dir, cfg_raw, vision_tower_path=vision_tower_path)
    cfg_obj = LlavaQwenConfig.from_pretrained(str(cfg_file.parent))
    if resolved_vt is not None:
        cfg_obj.mm_vision_tower = resolved_vt
        cfg_obj.vision_tower = resolved_vt
    orig_unfreeze = getattr(cfg_obj, "unfreeze_mm_vision_tower", False)
    orig_tunable = getattr(cfg_obj, "mm_tunable_parts", None)
    cfg_obj.delay_load = True
    cfg_obj.unfreeze_mm_vision_tower = False
    if orig_tunable is not None:
        cfg_obj.mm_tunable_parts = ""
    with torch.device("meta"):
        model = LlavaQwenForCausalLM(cfg_obj)
        vt = model.get_vision_tower()
        if vt is not None and hasattr(vt, "config"):
            vt.vision_tower = SigLipVisionModel(vt.config)
            del vt.vision_tower.vision_model.encoder.layers[-1:]
            vt.vision_tower.vision_model.head = nn.Identity()
            vt.vision_tower.requires_grad_(False)
            vt.is_loaded = True
    cfg_obj.unfreeze_mm_vision_tower = orig_unfreeze
    if orig_tunable is not None:
        cfg_obj.mm_tunable_parts = orig_tunable
    return model


__all__ = [
    "instantiate_empty_llava_onevision",
    "load_llava_onevision_model",
    "resolve_llava_vision_tower_path",
]
