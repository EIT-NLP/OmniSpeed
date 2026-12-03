# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Thin pure-data model config/spec and TinyLLM factories shared by CPU unit tests."""

from __future__ import annotations

from typing import Any

import torch

from omnispeed.backbones.qwen25_omni import build_spec as build_qwen25_omni_spec
from omnispeed.backbones.qwen25_vl import build_spec as build_qwen25_vl_spec
from omnispeed.backbones.qwen35 import build_spec as build_qwen35_spec
from omnispeed.backbones.qwen3_omni_moe import build_spec as build_qwen3_omni_moe_spec
from omnispeed.backbones.tiny_llm import TinyLLM, TinyLLMConfig


def make_tiny_llm(
    *,
    vocab_size: int = 48,
    hidden_size: int = 32,
    intermediate_size: int = 64,
    num_hidden_layers: int = 3,
    num_attention_heads: int = 4,
    num_key_value_heads: int = 2,
    num_experts: int = 0,
    num_experts_per_tok: int = 2,
    seed: int | None = None,
    eval_mode: bool = True,
    **extra: Any,
) -> TinyLLM:
    """Build a fresh deterministic `TinyLLM` instance without sharing mutable state."""
    if seed is not None:
        torch.manual_seed(seed)
    cfg = TinyLLMConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_hidden_layers,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        num_experts=num_experts,
        num_experts_per_tok=num_experts_per_tok,
        **extra,
    )
    model = TinyLLM(cfg)
    return model.eval() if eval_mode else model


def qwen25_vl_cfg(*, num_layers: int = 4, hidden_size: int = 64, intermediate_size: int = 128, num_heads: int = 4, num_kv_heads: int = 2, vision_depth: int = 4, vocab_size: int = 151936) -> dict[str, Any]:
    return {
        "model_type": "qwen2_5_vl",
        "architectures": ["Qwen2_5_VLForConditionalGeneration"],
        "hidden_size": hidden_size,
        "intermediate_size": intermediate_size,
        "num_hidden_layers": num_layers,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "vocab_size": vocab_size,
        "vision_config": {
            "depth": vision_depth,
            "hidden_size": hidden_size,
            "intermediate_size": intermediate_size,
            "num_heads": num_heads,
            "spatial_merge_size": 2,
            "fullatt_block_indexes": [vision_depth - 1],
        },
    }


def qwen3_vl_cfg(*, num_layers: int = 8, vision_depth: int = 24, deepstack: list[int] | None = None) -> dict[str, Any]:
    return {
        "model_type": "qwen3_vl",
        "architectures": ["Qwen3VLForConditionalGeneration"],
        "vision_config": {
            "depth": vision_depth,
            "hidden_size": 256,
            "intermediate_size": 512,
            "num_heads": 4,
            "spatial_merge_size": 2,
            "deepstack_visual_indexes": list(deepstack) if deepstack is not None else [5, 11, 17],
        },
        "text_config": {
            "num_hidden_layers": num_layers,
            "hidden_size": 256,
            "intermediate_size": 512,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 64,
        },
    }


def qwen35_hybrid_cfg(
    *,
    num_layers: int = 8,
    g_ratio: int = 2,
    hidden_size: int = 64,
    intermediate_size: int = 128,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    enable_mtp: bool = False,
    with_vision: bool = True,
) -> dict[str, Any]:
    layer_types = ["full_attention" if (i + 1) % 4 == 0 else "linear_attention" for i in range(num_layers)]
    cfg: dict[str, Any] = {
        "model_type": "qwen3_5",
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "enable_mtp": enable_mtp,
        "text_config": {
            "num_hidden_layers": num_layers,
            "hidden_size": hidden_size,
            "intermediate_size": intermediate_size,
            "num_attention_heads": num_heads,
            "num_key_value_heads": num_kv_heads,
            "head_dim": max(8, hidden_size // num_heads),
            "layer_types": layer_types,
            "linear_num_key_heads": num_heads,
            "linear_num_value_heads": num_heads * g_ratio,
            "linear_key_head_dim": max(8, hidden_size // num_heads),
            "linear_value_head_dim": max(8, hidden_size // num_heads),
            "linear_conv_kernel_dim": 4,
            "full_attention_interval": 4,
            "mtp_num_hidden_layers": 1,
            "rope_parameters": {
                "mrope_interleaved": True,
                "mrope_section": [3, 3, 2],
                "partial_rotary_factor": 0.25,
                "rope_theta": 10000000,
            },
        },
    }
    if with_vision:
        cfg["vision_config"] = {
            "depth": 4,
            "hidden_size": hidden_size,
            "intermediate_size": intermediate_size,
            "num_heads": num_heads,
            "spatial_merge_size": 2,
        }
    return cfg


def qwen25_omni_cfg(*, outer: bool = True, num_layers: int = 4, vision_depth: int = 4, audio_layers: int = 2, hidden_size: int = 32) -> dict[str, Any]:
    thinker = {
        "model_type": "qwen2_5_omni_thinker",
        "vision_config": {
            "depth": vision_depth,
            "hidden_size": hidden_size,
            "intermediate_size": hidden_size * 2,
            "num_heads": 4,
            "spatial_merge_size": 2,
            "fullatt_block_indexes": [vision_depth - 1],
        },
        "audio_config": {
            "encoder_layers": audio_layers,
            "d_model": hidden_size,
            "encoder_attention_heads": 4,
            "encoder_ffn_dim": hidden_size * 2,
            "output_dim": hidden_size,
            "n_window": 100,
        },
        "text_config": {
            "num_hidden_layers": num_layers,
            "hidden_size": hidden_size,
            "intermediate_size": hidden_size * 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
        },
    }
    if not outer:
        return thinker
    return {"model_type": "qwen2_5_omni", "architectures": ["Qwen2_5OmniModel"], "thinker_config": thinker}


def qwen3_omni_moe_cfg(*, num_layers: int = 4, vision_depth: int = 4, audio_layers: int = 2) -> dict[str, Any]:
    return {
        "model_type": "qwen3_omni_moe",
        "thinker_config": {
            "vision_config": {"depth": vision_depth, "hidden_size": 32, "intermediate_size": 64, "num_heads": 4, "spatial_merge_size": 2, "deepstack_visual_indexes": [1, vision_depth - 1]},
            "audio_config": {"encoder_layers": audio_layers, "d_model": 32, "encoder_attention_heads": 4, "encoder_ffn_dim": 64},
            "text_config": {
                "num_hidden_layers": num_layers,
                "hidden_size": 32,
                "intermediate_size": 64,
                "moe_intermediate_size": 32,
                "num_experts": 8,
                "num_experts_per_tok": 2,
                "num_attention_heads": 4,
                "num_key_value_heads": 2,
                "head_dim": 8,
            },
        },
    }


def llava_ov_cfg(arch: str = "LlavaQwenForCausalLM", model_type: str = "llava", *, num_layers: int = 8) -> dict[str, Any]:
    return {
        "model_type": model_type,
        "architectures": [arch],
        "mm_vision_select_layer": -2,
        "mm_hidden_size": 1152,
        "vision_config": {"num_hidden_layers": 27, "hidden_size": 1152, "intermediate_size": 4304, "num_attention_heads": 16},
        "num_hidden_layers": num_layers,
        "hidden_size": 256,
        "intermediate_size": 512,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
    }


def qwen25_vl_spec(**kw: Any) -> Any:
    return build_qwen25_vl_spec(qwen25_vl_cfg(**kw))


def qwen35_hybrid_spec(**kw: Any) -> Any:
    return build_qwen35_spec(qwen35_hybrid_cfg(**kw))


def qwen25_omni_spec(**kw: Any) -> Any:
    return build_qwen25_omni_spec(qwen25_omni_cfg(**kw))


def qwen3_omni_moe_spec(**kw: Any) -> Any:
    return build_qwen3_omni_moe_spec(qwen3_omni_moe_cfg(**kw))
