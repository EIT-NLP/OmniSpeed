#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Hybrid architecture (Qwen3.5/3.8) + KV-4bit (`kv_quant`) + W4G128 (`weight_quant`) + Decode CUDA Graph.

Examples:
  # Instant GPU-free plan verification:
  python examples/04_hybrid_kv4_and_graph.py --model /path/to/Qwen3.5-4B --dry_run

  # Real GPU generation with static LayeredCache + bucketed Decode CUDA Graph:
  python examples/04_hybrid_kv4_and_graph.py --model Qwen/Qwen3.5-4B --max_new_tokens 32
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import omnispeed


def load_config_dict(model_ref: str) -> dict[str, Any]:
    local_cfg = Path(model_ref) / "config.json"
    if local_cfg.is_file():
        return json.loads(local_cfg.read_text(encoding="utf-8"))
    from transformers import AutoConfig

    return AutoConfig.from_pretrained(model_ref).to_dict()


def main() -> int:
    parser = argparse.ArgumentParser(description="Hybrid KV-4bit + W4G128 + Decode CUDA Graph example.")
    parser.add_argument("--model", required=True, help="Qwen3.5 / Qwen3.8 or compatible VLM checkpoint path.")
    parser.add_argument(
        "--recipe",
        default="configs/hybrid_and_quant/qwen35_kv4_w4.yaml",
        help="Quantization recipe YAML/JSON path.",
    )
    parser.add_argument("--max_new_tokens", type=int, default=32, help="Decode token count.")
    parser.add_argument("--dry_run", "--dry-run", dest="dry_run", action="store_true", help="Run static bind() check only.")
    args = parser.parse_args()

    recipe = omnispeed.parse_recipe(args.recipe)
    if args.dry_run:
        plan = omnispeed.bind(load_config_dict(args.model), recipe)
        print(json.dumps(plan.to_dict(), indent=2, ensure_ascii=False))
        return 0

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model = AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="auto")
    tokenizer = AutoTokenizer.from_pretrained(args.model)
    inputs = tokenizer("Explain multimodal KV-cache quantization in one paragraph.", return_tensors="pt").to(model.device)

    with omnispeed.apply(
        model,
        recipe,
        cache_mode="static",
        decode_graph=True,
        fuse_projections=True,
        trace=True,
    ) as rt:
        with torch.inference_mode():
            out_ids = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
        print(tokenizer.decode(out_ids[0], skip_special_tokens=True))
        print("\n--- OmniSpeed Explain ---")
        print(rt.explain())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
