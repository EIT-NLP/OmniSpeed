English | [简体中文](custom_operator.zh.md)

# Writing Custom Operators & Quantization Backends

This guide is for systems and kernel engineers extending OmniSpeed with physical operators (`OpImpl`), prepare-time static module replacements (`PrepareContext`), quantized linear backends (`LinearBackend`), and hardware-gated integrations (such as Hopper/Ada `Humming`).

> **Layer Boundaries**: Keep pure PyTorch/Triton kernels under **L0** (`omnispeed/_kernels/`, zero `omnispeed.*` imports), protocol registries under **L1** (`omnispeed/core/backend_registry.py`), `OpImpl` & `Compressor` drivers under **L3** (`omnispeed/compressors/`), and third-party GPU kernel bridges under **L5** (`omnispeed/integrations/`).

## Physical Operators (`OpImpl`) & Reference Parity

Every non-trivial physical operator in OmniSpeed pairs an independent reference implementation (`ref_fn`) with an accelerated path (`accel_fn`) inside `omnispeed.OpImpl` (`omnispeed/compressors/ops.py`):

```python
from typing import Any
import torch
from omnispeed import OpImpl

def _scale_ref(x: torch.Tensor, alpha: float) -> tuple[torch.Tensor, int, int, int]:
    y = x.float().mul(alpha).to(x.dtype)
    n = int(x.shape[-2])
    return y, n, n, n

def _scale_accel(x: torch.Tensor, alpha: float) -> tuple[torch.Tensor, int, int, int]:
    y = x * alpha
    n = int(x.shape[-2])
    return y, n, n, n

def _supports_scale(x: torch.Tensor, alpha: float) -> bool:
    del alpha
    return x.is_contiguous()

SCALE_OP = OpImpl(
    name="demo_scale",
    ref_fn=_scale_ref,
    accel_fn=_scale_accel,
    supports=_supports_scale,
)

x = torch.randn(1, 8, 32)
out_ref, cnt_ref = SCALE_OP(x, 0.5, prefer_ref=True)
out_acc, cnt_acc = SCALE_OP(x, 0.5, prefer_ref=False)
assert cnt_ref.backend == "ref" and cnt_acc.backend == "accel"
assert torch.allclose(out_ref, out_acc, atol=1e-6)
```

- **Return Tuple Contract**: Both `ref_fn` and `accel_fn` return either a 4-tuple `(out, input_tokens, output_tokens, active_tokens)` or a 5-tuple `(out, input_tokens, output_tokens, active_tokens, extra)`. `OpImpl.__call__` wraps the counts into `OpExecutionCount(op_name, backend, ...)` so `Runtime` and `estimate_flops()` stay accurate.
- **Deterministic Parity Gate**: Always test `prefer_ref=True` against `prefer_ref=False` across dtypes (`fp16`/`bf16`/`fp32`) and shapes. Users can also force `ref_fn` globally via `omnispeed.apply(model, recipe, prefer_ref=True)`.

## `prepare_stage` & Transactional `PrepareContext` Replacement

Static structural transforms (`Skip`, `Replace`, `Quant`, low-rank FFN factorization) should run **once** in `Compressor.on_prepare(ctx: PrepareContext)` so the hot path incurs zero Python callback overhead.

### Deterministic Stage Order (`Compressor.prepare_stage`)
`Runtime` executes `on_prepare()` in ascending `prepare_stage` order:
- **`10` (`operator_replace`)**: Whole-module replacement (e.g. `LowRankFFNReplace`, fused attention/FFN swap).
- **`20` (`static_permute_subset`)**: Channel permutation or static head/channel subsetting.
- **`30` (`canonical_quant`)**: Weight quantization (`WeightQuantCompressor` / custom quantized linear replacement).
- **`50` (`default`)**: Standard dynamic compressors and read-only probes.

### Transactional Replacement & Automatic `rt.remove()` Restoration
**Never mutate `model.layers[i].mlp = ...` directly.** Always go through `PrepareContext`'s managed methods so `rt.remove()` restores original modules cleanly and `PreparedState.has_weight_inequivalent_mutations()` tracks non-equivalent changes accurately:

```python
from dataclasses import dataclass
import torch
from torch import nn
import omnispeed
from omnispeed import Compressor, ModelSpec, PREFILL_ONLY, PrepareContext, Region, Replace, SiteBinding

class ScaledModule(nn.Module):
    def __init__(self, inner: nn.Module, factor: float) -> None:
        super().__init__()
        self.inner = inner
        self.factor = factor

    def compute(self, x: torch.Tensor) -> torch.Tensor:
        return self.inner(x) * self.factor

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.compute(x)

    def forward_site(self, hidden_states: torch.Tensor, ctx: object) -> torch.Tensor:
        del ctx
        # Never call `self.forward(...)` here: `install()` patches `block.mlp.forward`
        return self.compute(hidden_states)

@omnispeed.register("demo_static_scale_ffn")
@dataclass
class DemoStaticScaleFFN(Compressor):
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
        wrapped = ScaledModule(orig_mlp, self.factor)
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
```

Key `PrepareContext` APIs (zero public `.runtime` attribute):
- `ctx.get_module(site, role="site" | "block" | "attn" | "ffn")`
- `ctx.replace_submodule(owner, attr, module)` & `ctx.attach_submodule(owner, attr, module)` (automatically recorded for transactional `rt.remove()` rollback)
- `ctx.register_operator(...)` / `ctx.unregister_operator(site)`
- `ctx.get_projection(name)` / `ctx.register_factor_projection(name, module, axes)`
- `ctx.set_artifact(key, val)` / `ctx.get_artifact(key)`

See [examples/06_custom_probe_and_operator.py](../../examples/06_custom_probe_and_operator.py) for a complete runnable CPU demonstration verifying 100% restoration after `rt.remove()`.

## Custom Quantization Backends (`LinearBackend` & `register_linear_backend`)

Quantized and fused linear kernels plug in via L1 dependency inversion in `omnispeed.core.backend_registry` (note: this module is **not** re-exported at top-level `omnispeed`):

```python
import torch
from omnispeed.core.backend_registry import (
    LinearBackend,
    get_linear_backend_factory,
    register_linear_backend,
)

class MyLinearBackend:
    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None = None, group_size: int = 128) -> None:
        self._weight = weight
        self._bias = bias
        self._group_size = group_size

    @property
    def scheme(self) -> str:
        return "my_custom_w4"

    @property
    def in_features(self) -> int:
        return int(self._weight.shape[1])

    @property
    def out_features(self) -> int:
        return int(self._weight.shape[0])

    @property
    def group_size(self) -> int:
        return self._group_size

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
        return torch.nn.functional.linear(x, self._weight, self._bias)

register_linear_backend("my_custom_w4", MyLinearBackend)
factory = get_linear_backend_factory("my_custom_w4")
```

> **Important Truth About `WeightQuantCompressor.scheme`**: The built-in `WeightQuantCompressor` enforces a closed scheme whitelist (`"rtn_int4_g128"`, `"rtn"`, `"awq_lite"`, `"humming_wint4_afp8"`). Simply calling `register_linear_backend("my_custom_w4", ...)` will **not** automatically make `method: weight_quant` accept `"my_custom_w4"`. To consume a custom scheme, either:
> 1. Write a custom `prepare_stage = 30` `Compressor` that looks up `get_linear_backend_factory(self.scheme)` in `on_prepare()` and attaches the backend to `ManagedProjection` (or replaces submodules via `ctx.replace_submodule`), **or**
> 2. When contributing an official scheme upstream, add it to `WeightQuantCompressor`'s validated scheme set alongside its tests.

## L0 Kernel Layout & L5 Hardware-Gated Integrations (`Humming` Pattern)

When wrapping third-party CUDA/Triton libraries (e.g. `humming-kernels`, FlashInfer, CUTLASS):
1. **L0 (`omnispeed/_kernels/`)**: Place self-contained PyTorch/Triton math kernels here with **zero** `omnispeed.*` imports so both L1 and L3 can reuse them cleanly.
2. **L5 (`omnispeed/integrations/`)**: Follow `omnispeed/integrations/humming.py`:
   - Never import the third-party package at module top level; guard inside an explicit `enable()` call.
   - Perform fast capability checks (`torch.cuda.is_available()`, `torch.cuda.get_device_capability()` e.g. `SM89+`, package minimum version) and raise `BackendCapabilityError` with a clear fallback hint (e.g. `"use scheme='rtn_int4_g128' on SM80"`).
   - Pin deterministic kernel configs (like `build_humming_deterministic_configs`) so `M`-dependent heuristic switches never cause numerical drift across batch sizes.
   - Register the backend via `register_linear_backend(scheme, factory)` only after capability checks pass.

## Two-Stage Calibration (Stage A vs Stage B)

`omnispeed.calibrate(model, recipe, dataloader)` executes in two distinct stages (`omnispeed/_runtime/calibrate.py`) and returns an **already-mounted `Runtime`**:
- **Stage A (General compressors)**: Runs for compressors with `prepare_stage > 30` (excluding `LowRankFFNReplace` and `WeightQuantCompressor`) that override `on_calibrate_start` / `on_calibrate_end` or bind `phases=("calibrate",)`.
- **Stage B (Layer-wise streaming calibration)**: Runs **only** for built-in `LowRankFFNReplace` and `WeightQuantCompressor` (streaming activations layer by layer to bound peak VRAM during SVD / AWQ-Lite calibration). A third-party compressor with `prepare_stage = 30` does **not** automatically enter Stage B — if you need custom calibration, keep `prepare_stage > 30` for Stage A or implement your own calibration pass inside `on_calibrate_start` / `on_calibrate_end`.

## CUDA Zero-Sync & CUDA Graph Verification

Before marking any custom operator or backend production-ready on GPU:
1. Run `prefer_ref=True` vs `prefer_ref=False` parity tests (CPU + CUDA).
2. Wrap a steady-state forward pass with `torch.cuda.set_sync_debug_mode("error")` (after warmup) to prove zero implicit host-device synchronizations:

```python
import torch

def verify_zero_sync(fn, *args) -> None:
    fn(*args)  # warmup
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        fn(*args)
    finally:
        torch.cuda.set_sync_debug_mode("default")
```

3. For Decode-path operators intended to run under `decode_graph=True`, ensure fixed output shapes, static buffer addresses, and zero dynamic allocations inside `forward`.
