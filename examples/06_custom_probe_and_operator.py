#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Minimal read-only probe, `OpImpl` parity, `PrepareContext` replacement, and `LinearBackend` demo on CPU.

Usage:
  python examples/06_custom_probe_and_operator.py
"""

from __future__ import annotations

import copy
from dataclasses import dataclass

import torch
from torch import nn

import omnispeed
from omnispeed import (
    Compressor,
    ModelSpec,
    OpImpl,
    PREFILL_ONLY,
    PrepareContext,
    Region,
    Replace,
    SiteBinding,
    SiteContext,
)
from omnispeed.backbones.tiny_llm import TinyLLM, TinyLLMConfig
from omnispeed.core.backend_registry import get_linear_backend_factory, register_linear_backend


def scale_ref(x: torch.Tensor, alpha: float) -> tuple[torch.Tensor, int, int, int]:
    y = x.float().mul(alpha).to(x.dtype)
    n = int(x.shape[-2])
    return y, n, n, n


def scale_accel(x: torch.Tensor, alpha: float) -> tuple[torch.Tensor, int, int, int]:
    y = x * alpha
    n = int(x.shape[-2])
    return y, n, n, n


DEMO_SCALE_OP = OpImpl(
    name="demo_scale_op",
    ref_fn=scale_ref,
    accel_fn=scale_accel,
    supports=lambda x, alpha: x.is_contiguous(),
)


class ScaledMLP(nn.Module):
    """Wrapper module installed transactionally via `PrepareContext.replace_submodule`."""

    def __init__(self, inner: nn.Module, factor: float) -> None:
        super().__init__()
        self.inner = inner
        self.factor = factor

    def compute(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = DEMO_SCALE_OP(self.inner(x), self.factor)
        return out

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.compute(x)

    def forward_site(self, hidden_states: torch.Tensor, ctx: object) -> torch.Tensor:
        del ctx
        # Call `self.compute(...)` (not `self.forward(...)`) because `install()` patches `block.mlp.forward`
        return self.compute(hidden_states)


@omnispeed.register("demo_l2_probe")
@dataclass
class DemoL2Probe(Compressor):
    """Read-only probe recording layer token norms via 0-D device tensors."""

    site: str = "llm.layer[*].block"

    def bindings(self, spec: ModelSpec) -> tuple[SiteBinding, ...]:
        return tuple(
            SiteBinding(site=s, timing="post", phases=PREFILL_ONLY, mode="read_only")
            for s in spec.expand_sites(self.site)
        )

    def on_post_site(self, ctx: SiteContext) -> None:
        h = ctx.hidden.detach().to(torch.float32).reshape(-1, ctx.hidden.shape[-1])
        norms = torch.linalg.vector_norm(h, ord=2, dim=-1)
        ctx.publish_result(f"demo_l2/{ctx.site}", {"mean_l2": norms.mean()})
        return None


@omnispeed.register("demo_static_mlp_scale")
@dataclass
class DemoStaticMLPScale(Compressor):
    """Prepare-time (`stage=10`) transactional submodule replacement."""

    layer: int = 0
    factor: float = 0.5
    prepare_stage: int = 10

    def bindings(self, spec: ModelSpec) -> tuple[SiteBinding, ...]:
        del spec
        return (
            SiteBinding(
                site=f"llm.layer.{self.layer}.ffn",
                timing="pre",
                phases=PREFILL_ONLY,
                static_actions=(
                    Replace(
                        region=Region(target="ffn"),
                        replace_kind="operator_replace",
                        variant="scaled_mlp",
                    ),
                ),
            ),
        )

    def on_prepare(self, ctx: PrepareContext) -> None:
        site = f"llm.layer.{self.layer}.ffn"
        block = ctx.get_module(site, role="block")
        orig_mlp = block.mlp
        wrapped = ScaledMLP(orig_mlp, self.factor)
        ctx.replace_submodule(block, "mlp", wrapped)
        ctx.register_operator(
            site,
            wrapped,
            full_replace=True,
            orig_module=orig_mlp,
            owner=block,
            attr="mlp",
            residency="1x_replaced",
            role="ffn",
        )

    def on_teardown(self, ctx: PrepareContext) -> None:
        ctx.unregister_operator(f"llm.layer.{self.layer}.ffn")


class DemoLinearBackend:
    """Minimal `LinearBackend` implementation registered via `register_linear_backend`."""

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None = None, group_size: int = 32) -> None:
        self.weight = weight
        self.bias = bias
        self.backend_group_size = group_size

    @property
    def scheme(self) -> str:
        return "demo_custom_linear"

    @property
    def in_features(self) -> int:
        return int(self.weight.shape[1])

    @property
    def out_features(self) -> int:
        return int(self.weight.shape[0])

    @property
    def group_size(self) -> int:
        return self.backend_group_size

    @property
    def supports_row_slice(self) -> bool:
        return True

    @property
    def supports_group_col_slice(self) -> bool:
        return False

    def __call__(
        self,
        x: torch.Tensor,
        *,
        in_sel: torch.Tensor | None = None,
        out_sel: torch.Tensor | None = None,
        x_is_compact: bool = False,
        prefer_ref: bool = False,
    ) -> torch.Tensor:
        del in_sel, out_sel, x_is_compact, prefer_ref
        return nn.functional.linear(x, self.weight, self.bias)


def main() -> int:
    torch.manual_seed(0)

    # 1. Verify OpImpl ref vs accel numerical parity
    sample = torch.randn(1, 8, 32)
    out_ref, cnt_ref = DEMO_SCALE_OP(sample, 0.5, prefer_ref=True)
    out_acc, cnt_acc = DEMO_SCALE_OP(sample, 0.5, prefer_ref=False)
    assert cnt_ref.backend == "ref" and cnt_acc.backend == "accel"
    assert torch.allclose(out_ref, out_acc, atol=1e-6)

    # 2. Verify LinearBackend registration round-trip
    register_linear_backend("demo_custom_linear", DemoLinearBackend)
    backend = get_linear_backend_factory("demo_custom_linear")(torch.randn(16, 32))
    assert backend(sample).shape == (1, 8, 16)

    # 3. Verify read-only probe + transactional PrepareContext replacement & restoration
    model = TinyLLM(TinyLLMConfig(num_hidden_layers=2, hidden_size=32, intermediate_size=64, num_attention_heads=4)).eval()
    orig_mlp = model.layers[0].mlp
    input_ids = torch.randint(1, 32, (1, 12))
    recipe = [
        {"method": "demo_static_mlp_scale", "layer": 0, "factor": 0.5},
        {"method": "demo_l2_probe", "site": "llm.layer[*].block"},
    ]
    with omnispeed.apply(model, recipe, trace=True) as rt:
        assert isinstance(model.layers[0].mlp, ScaledMLP)
        with torch.inference_mode():
            model(input_ids, use_cache=True)
        results = rt.pop_results()
        assert len(results) == 2, f"Expected 2 probed layers, got {sorted(results)}"
        trace = rt.last_trace()
        if trace is not None:
            trace.assert_healthy()
        print("Probe keys:", sorted(results))

    # 4. Assert 100% transactional restoration and deepcopy safety after exit
    assert model.layers[0].mlp is orig_mlp, "Expected original MLP to be restored after rt.remove()"
    cloned = copy.deepcopy(model)
    assert type(cloned.layers[0].mlp) is type(orig_mlp)
    print("OpImpl parity, LinearBackend, read-only probe, and transactional restore: OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
