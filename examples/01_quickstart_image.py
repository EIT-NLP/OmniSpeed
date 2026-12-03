#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Quickstart: Image VLM multi-stage compression with `configs/image/*.yaml` and `rt.explain()`.

Examples:
  # Instant GPU-free static plan check (<0.1s from config.json):
  python examples/01_quickstart_image.py --model /path/to/Qwen2.5-VL-3B-Instruct --dry_run

  # Real GPU generation with VisionZip + FastV:
  python examples/01_quickstart_image.py --model Qwen/Qwen2.5-VL-3B-Instruct --recipe configs/image/visionzip_fastv.yaml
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
    parser = argparse.ArgumentParser(description="Image VLM compression quickstart with OmniSpeed.")
    parser.add_argument("--model", required=True, help="HuggingFace model ID or local checkpoint directory.")
    parser.add_argument("--recipe", default="configs/image/visionzip_fastv.yaml", help="Path to YAML/JSON recipe.")
    parser.add_argument("--prompt", default="Describe the key elements in this image briefly.", help="Prompt text.")
    parser.add_argument("--max_new_tokens", type=int, default=32, help="Maximum tokens to generate.")
    parser.add_argument("--dry_run", "--dry-run", dest="dry_run", action="store_true", help="Run static bind() check only.")
    args = parser.parse_args()

    recipe = omnispeed.parse_recipe(args.recipe)
    if args.dry_run:
        plan = omnispeed.bind(load_config_dict(args.model), recipe)
        print(json.dumps(plan.to_dict(), indent=2, ensure_ascii=False))
        return 0

    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    model = AutoModelForImageTextToText.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="auto")
    processor = AutoProcessor.from_pretrained(args.model)
    image = Image.new("RGB", (448, 448), color=(48, 128, 200))
    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": args.prompt}]}]
    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text], images=[image], return_tensors="pt").to(model.device)

    with omnispeed.apply(model, recipe, trace=True) as rt:
        with torch.inference_mode():
            out_ids = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
        print(processor.batch_decode(out_ids, skip_special_tokens=True)[0])
        print("\n--- OmniSpeed Explain ---")
        print(rt.explain())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
