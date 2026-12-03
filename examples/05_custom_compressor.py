#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Minimal custom `Compressor` template (~50 lines); runs end-to-end on CPU `TinyLLM` in <3 seconds.

Usage:
  python examples/05_custom_compressor.py
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

import omnispeed
from omnispeed import Compressor, ModelSpec, PREFILL_ONLY, SiteBinding, SiteContext, TokenPrune
from omnispeed.backbones.tiny_llm import TinyLLM, TinyLLMConfig


@omnispeed.register("demo_norm_pruner")
@dataclass
class DemoNormPruner(Compressor):
    """Keep the top-k highest L2-norm tokens at a chosen LLM layer (zero host-device sync)."""

    prune_layer: int = 1
    keep_ratio: float = 0.5
    target_modality: str = "all"

    def bindings(self, spec: ModelSpec) -> tuple[SiteBinding, ...]:
        return (
            SiteBinding(
                site=f"llm.layer.{self.prune_layer}.block",
                timing="post",
                phases=PREFILL_ONLY,
                mode="composable",
            ),
        )

    def on_post_site(self, ctx: SiteContext) -> TokenPrune | None:
        flat_h = ctx.hidden.reshape(-1, ctx.hidden.shape[-1])
        scores = flat_h.norm(dim=-1)
        num_tokens = int(scores.shape[0])
        keep_k = max(1, int(round(num_tokens * self.keep_ratio)))
        if keep_k >= num_tokens:
            return None
        keep_idx = scores.topk(keep_k).indices.sort().values
        return TokenPrune.select(keep_idx)


def main() -> int:
    torch.manual_seed(0)
    model = TinyLLM(TinyLLMConfig(num_hidden_layers=3, hidden_size=32, intermediate_size=64, num_attention_heads=4)).eval()
    input_ids = torch.randint(1, 32, (1, 16))
    recipe = [{"method": "demo_norm_pruner", "prune_layer": 1, "keep_ratio": 0.5}]

    with omnispeed.apply(model, recipe, trace=True) as rt:
        with torch.inference_mode():
            out = model(input_ids, use_cache=True)
        kv_lens = out.past_key_values.layer_lengths_snapshot()
        print(f"Compressed logits shape: {tuple(out.logits.shape)}")
        print(f"Layer KV lengths: {kv_lens}")
        assert kv_lens == (16, 16, 8), f"Expected layer-2 KV length 8 after pruning at layer 1, got {kv_lens}"
        trace = rt.last_trace()
        if trace is not None:
            trace.assert_healthy()
        print("\n--- OmniSpeed Explain ---")
        print(rt.explain())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
