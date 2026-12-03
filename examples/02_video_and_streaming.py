#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Video compression: offline FastVID and bounded-memory StreamingTOM with `rt.streaming_session()`.

Examples:
  # Dry-run static plan check for streaming video:
  python examples/02_video_and_streaming.py --model /path/to/Qwen2.5-VL-3B-Instruct --mode streaming --dry_run

  # Offline video compression (FastVID):
  python examples/02_video_and_streaming.py --model Qwen/Qwen2.5-VL-3B-Instruct --mode offline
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
    parser = argparse.ArgumentParser(description="Offline and streaming video compression with OmniSpeed.")
    parser.add_argument("--model", required=True, help="HuggingFace model ID or local checkpoint directory.")
    parser.add_argument("--mode", choices=("offline", "streaming"), default="offline", help="Video compression mode.")
    parser.add_argument("--chunks", type=int, default=3, help="Number of streaming chunks (streaming mode).")
    parser.add_argument("--max_new_tokens", type=int, default=24, help="Maximum tokens to generate.")
    parser.add_argument("--dry_run", "--dry-run", dest="dry_run", action="store_true", help="Run static bind() check only.")
    args = parser.parse_args()

    recipe_path = "configs/video/fastvid.yaml" if args.mode == "offline" else "configs/video/streamingtom.yaml"
    recipe = omnispeed.parse_recipe(recipe_path)
    if args.dry_run:
        plan = omnispeed.bind(load_config_dict(args.model), recipe)
        print(json.dumps(plan.to_dict(), indent=2, ensure_ascii=False))
        return 0

    import torch
    from PIL import Image
    from transformers import AutoModelForImageTextToText, AutoProcessor

    model = AutoModelForImageTextToText.from_pretrained(args.model, torch_dtype=torch.bfloat16, device_map="auto")
    processor = AutoProcessor.from_pretrained(args.model)

    with omnispeed.apply(model, recipe, trace=True) as rt:
        if args.mode == "offline":
            frames = [Image.new("RGB", (224, 224), color=(20 * i, 80, 160)) for i in range(4)]
            messages = [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": "Summarize the video."}]}]
            text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
            inputs = processor(text=[text], videos=[frames], return_tensors="pt").to(model.device)
            with torch.inference_mode():
                out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, do_sample=False)
            print(processor.batch_decode(out, skip_special_tokens=True)[0])
        else:
            with rt.streaming_session() as stream_cache:
                for step in range(args.chunks):
                    frame = Image.new("RGB", (224, 224), color=(40 * step, 120, 180))
                    messages = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": f"Chunk {step}"}]}]
                    text = processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
                    inputs = processor(text=[text], images=[frame], return_tensors="pt").to(model.device)
                    with torch.inference_mode():
                        model(**inputs, past_key_values=stream_cache, use_cache=True)
                    print(f"Chunk {step} processed | logical_clock={stream_cache.logical_clock}")
        print("\n--- OmniSpeed Explain ---")
        print(rt.explain())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
