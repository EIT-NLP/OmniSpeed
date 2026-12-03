#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Omni audio-visual compression (`OmniZip`, `SEATS`, `A-ToMe`) + `ForwardTrace.assert_healthy()`.

Examples:
  # Dry-run static plan check for Qwen2.5-Omni / Qwen3-Omni-MoE:
  python examples/03_omni_av_compression.py --model /path/to/Qwen2.5-Omni-3B --recipe configs/omni/seats.yaml --dry_run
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
    parser = argparse.ArgumentParser(description="Omni audio-visual compression with OmniSpeed.")
    parser.add_argument("--model", required=True, help="Qwen2.5-Omni or Qwen3-Omni-MoE model ID / local path.")
    parser.add_argument(
        "--recipe",
        default="configs/omni/seats.yaml",
        help="Recipe path (e.g. configs/omni/omnizip.yaml, configs/omni/seats.yaml, configs/audio/a_tome.yaml).",
    )
    parser.add_argument("--dry_run", "--dry-run", dest="dry_run", action="store_true", help="Run static bind() check only.")
    args = parser.parse_args()

    recipe = omnispeed.parse_recipe(args.recipe)
    if args.dry_run:
        plan = omnispeed.bind(load_config_dict(args.model), recipe)
        print(json.dumps(plan.to_dict(), indent=2, ensure_ascii=False))
        return 0

    import torch
    from transformers import AutoModel, AutoProcessor

    model = AutoModel.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="auto")
    processor = AutoProcessor.from_pretrained(args.model)
    inputs = processor(text=["Summarize the multimodal scene."], return_tensors="pt").to(model.device)

    with omnispeed.apply(model, recipe, trace=True) as rt:
        with torch.inference_mode():
            model(**inputs, use_cache=True)
        trace = rt.last_trace()
        if trace is not None:
            trace.assert_healthy()
        print(rt.explain())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
