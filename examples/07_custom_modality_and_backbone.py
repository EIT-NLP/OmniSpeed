#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Minimal custom modality (`register_modality`) and backbone adapter (`register_backbone`) demo on CPU.

Usage:
  python examples/07_custom_modality_and_backbone.py
"""

from __future__ import annotations

import copy
from typing import Any, Mapping

import torch

import omnispeed
from omnispeed import (
    ModelSpec,
    TowerSpec,
    get_modality,
    list_modalities,
    register_modality,
)
from omnispeed.backbones import register_backbone
from omnispeed.backbones.projection import build_decoder_fusion_groups
from omnispeed.backbones.spec import add_decoder_layer_specs
from omnispeed.backbones.tiny_llm import (
    TinyLLM,
    TinyLLMConfig,
    get_readout,
    install,
    locate_module,
    register_projections,
)
from omnispeed.core.types import ComponentSpec, LayerFFNSchema, ProjectionAxisSpec, SiteSpec

PC_MODALITY = register_modality("pointcloud")
SUPPORTED_TRANSFORMERS = ">=4.57.0,<4.58.0"


def build_spec(config: Mapping[str, Any]) -> ModelSpec:
    """Pure-metadata `ModelSpec` with a custom `pointcloud` tower and decoder layers."""
    num_layers = int(config["num_hidden_layers"])
    num_heads = int(config["num_attention_heads"])
    num_kv_heads = int(config.get("num_key_value_heads", num_heads))
    head_dim = int(config["hidden_size"]) // num_heads
    inter_size = int(config["intermediate_size"])

    sites: dict[str, SiteSpec] = {
        "pointcloud.after_proj": SiteSpec(
            name="pointcloud.after_proj",
            component="pointcloud",
            layer_idx=None,
            kind="projector",
        )
    }
    projections: dict[str, ProjectionAxisSpec] = {}
    add_decoder_layer_specs(
        sites,
        projections,
        num_layers=num_layers,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        inter_size=inter_size,
    )
    fusion_groups = build_decoder_fusion_groups(
        num_layers,
        layer_prefix="layers",
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        inter_size=inter_size,
    )
    return ModelSpec(
        model_type=str(config["model_type"]),
        components={
            "pointcloud": ComponentSpec(name="pointcloud", num_layers=1, is_frontend=True),
            "llm": ComponentSpec(
                name="llm",
                num_layers=num_layers,
                rope_seq_dim=1,
                metadata=(("vocab_size", int(config.get("vocab_size", 128))),),
            ),
        },
        sites=sites,
        projections=projections,
        layer_state_types=("token_kv_cache",) * num_layers,
        fusion_groups=fusion_groups,
        supported_transformers=SUPPORTED_TRANSFORMERS,
        ffn_schemas=tuple(
            LayerFFNSchema(layer_idx=i, is_moe=False, dense_inter_size=inter_size)
            for i in range(num_layers)
        ),
        towers=(
            TowerSpec(
                name="pointcloud",
                encoder_component="pointcloud",
                modalities=("pointcloud",),
                depends_on=(),
            ),
        ),
    )


def main() -> int:
    torch.manual_seed(0)

    # 1. Verify open modality registration
    assert get_modality("pointcloud") == PC_MODALITY
    assert 16 <= int(PC_MODALITY) <= 127
    assert "pointcloud" in list_modalities()

    # 2. Register lazy backbone module and test pure-metadata static bind()
    register_backbone("demo_pointcloud_llm", __name__)
    cfg = TinyLLMConfig(
        model_type="demo_pointcloud_llm",
        num_hidden_layers=2,
        hidden_size=32,
        intermediate_size=64,
        num_attention_heads=4,
    )
    recipe = [{"method": "hidden_stats_probe", "site": "llm.layer[*].block"}]
    plan = omnispeed.bind(cfg.to_dict(), recipe)
    assert not plan.is_noop
    spec_dict = plan.spec.to_dict()
    assert spec_dict["model_type"] == "demo_pointcloud_llm"

    # 3. Mount, execute, verify health trace, and restore cleanly
    model = TinyLLM(cfg).eval()
    input_ids = torch.randint(1, 32, (1, 10))
    with omnispeed.apply(model, recipe, trace=True) as rt:
        with torch.inference_mode():
            model(input_ids, use_cache=True)
        results = rt.pop_results()
        assert len(results) == 2
        trace = rt.last_trace()
        if trace is not None:
            trace.assert_healthy()

    cloned = copy.deepcopy(model)
    assert cloned.config.model_type == "demo_pointcloud_llm"
    print(f"Registered modality {PC_MODALITY!r}, bound & mounted {spec_dict['model_type']}: OK")
    return 0


__all__ = [
    "PC_MODALITY",
    "SUPPORTED_TRANSFORMERS",
    "build_spec",
    "get_readout",
    "install",
    "locate_module",
    "main",
    "register_projections",
]

if __name__ == "__main__":
    raise SystemExit(main())
