[English](custom_operator.md) | 简体中文

# 自定义算子与量化后端开发指南

本指南面向系统与算子工程师，说明如何在 OmniSpeed 中扩展 `OpImpl` 物理算子、`PrepareContext` 准备期静态模块替换、`LinearBackend` 量化线性后端，以及面向特定硬件的 L5 能力门禁集成（以 Ada/Hopper `Humming` 为范例）。

> **分层红线**：纯 PyTorch / Triton 数学核放在 **L0**（`omnispeed/_kernels/`，零 `omnispeed.*` 导入）；协议与注册表放在 **L1**（`omnispeed/core/backend_registry.py`）；`OpImpl` 与驱动用 `Compressor` 放在 **L3**（`omnispeed/compressors/`）；第三方 CUDA 核桥接放在 **L5**（`omnispeed/integrations/`）。

## 物理算子（`OpImpl`）与参考实现对账

OmniSpeed 中每个非平凡物理算子都通过 `omnispeed.OpImpl`（位于 `omnispeed/compressors/ops.py`）成对封装独立参考实现（`ref_fn`）与加速路径（`accel_fn`）：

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

- **返回值元组契约**：`ref_fn` 与 `accel_fn` 均须返回 4 元组 `(out, input_tokens, output_tokens, active_tokens)` 或 5 元组 `(out, input_tokens, output_tokens, active_tokens, extra)`。`OpImpl.__call__` 会自动打包成 `OpExecutionCount(op_name, backend, ...)`，保证 `Runtime` 统计与 `estimate_flops()` 精确一致。
- **确定性对账门禁**：务必在不同精度（`fp16`/`bf16`/`fp32`）与形状下对账 `prefer_ref=True` 与 `prefer_ref=False`。用户也可通过 `omnispeed.apply(model, recipe, prefer_ref=True)` 全局强制走参考实现排障。

## `prepare_stage` 与事务性 `PrepareContext` 模块替换

静态结构变换（`Skip`、`Replace`、`Quant`、低秩 FFN 分解）应在 `Compressor.on_prepare(ctx: PrepareContext)` 中**一次性完成原地/托管替换**，确保推理热路径零 Python 回调开销。

### 确定性准备阶段顺序（`Compressor.prepare_stage`）
`Runtime` 按 `prepare_stage` 从小到大依次执行 `on_prepare()`：
- **`10`（`operator_replace`）**：整模块算子替换（如 `LowRankFFNReplace`、融合 Attention/FFN 替换）。
- **`20`（`static_permute_subset`）**：通道重排或静态头/通道裁剪。
- **`30`（`canonical_quant`）**：权重量化（`WeightQuantCompressor` 或自定义量化线性层替换）。
- **`50`（`default`）**：常规动态压缩器与只读探针。

### 事务性替换与 `rt.remove()` 自动还原
**严禁直接写 `model.layers[i].mlp = ...` 篡改模型属性。**必须通过 `PrepareContext` 托管接口修改子模块，以确保 `rt.remove()` 100% 逆向还原原模块，并让 `PreparedState.has_weight_inequivalent_mutations()` 正确感知权重非等价改动：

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
        # 切勿在此调用 `self.forward(...)`：`install()` 会对 `block.mlp.forward` 打补丁导致递归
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

核心 `PrepareContext` 公开方法（无公开 `.runtime` 属性）：
- `ctx.get_module(site, role="site" | "block" | "attn" | "ffn")`
- `ctx.replace_submodule(owner, attr, module)` 与 `ctx.attach_submodule(owner, attr, module)`（自动登记事务补丁，退出 `rt.remove()` 自动恢复）
- `ctx.register_operator(...)` / `ctx.unregister_operator(site)`
- `ctx.get_projection(name)` / `ctx.register_factor_projection(name, module, axes)`
- `ctx.set_artifact(key, val)` / `ctx.get_artifact(key)`

完整纯 CPU 可运行示例（含 `rt.remove()` 100% 还原断言）见 [examples/06_custom_probe_and_operator.py](../../examples/06_custom_probe_and_operator.py)。

## 自定义量化后端（`LinearBackend` 与 `register_linear_backend`）

量化或融合线性核通过 L1 依赖倒置注册表 `omnispeed.core.backend_registry` 接入（注意：该模块**不在**顶层 `omnispeed` 重导出）：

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

> **关于 `WeightQuantCompressor.scheme` 的重要实情**：内置 `WeightQuantCompressor` 对 `scheme` 执行封闭白名单校验（仅接受 `"rtn_int4_g128"`、`"rtn"`、`"awq_lite"`、`"humming_wint4_afp8"`）。仅调用 `register_linear_backend("my_custom_w4", ...)` **不会**自动让内置 `method: weight_quant` 接收新 scheme。消费自定义 scheme 有两条路径：
> 1. 编写一个 `prepare_stage = 30` 的自定义 `Compressor`，在 `on_prepare()` 中调用 `get_linear_backend_factory(self.scheme)` 并挂载到 `ManagedProjection` 或通过 `ctx.replace_submodule` 替换；**或者**
> 2. 向社区上游贡献官方新方案时，同步扩展 `WeightQuantCompressor` 的合法 scheme 白名单并补齐对账测试。

## L0 核目录布局与 L5 硬件门禁集成（`Humming` 范式）

对接第三方 CUDA / Triton 核库（如 `humming-kernels`、FlashInfer、CUTLASS）时遵循以下模式：
1. **L0（`omnispeed/_kernels/`）**：放自包含纯 PyTorch / Triton 数学核，保持**零** `omnispeed.*` 导入，方便 L1 与 L3 共同复用。
2. **L5（`omnispeed/integrations/`）**：参照 `omnispeed/integrations/humming.py`：
   - 严禁在模块顶层导入第三方核库，统一在显式 `enable()` 中按需导入。
   - 做好能力门禁校验（`torch.cuda.is_available()`、`torch.cuda.get_device_capability()` 如 `SM89+`、依赖最小版本），不满足时抛出 `BackendCapabilityError` 并给出降级提示（如 `"SM80 机器请改用 scheme='rtn_int4_g128'"`）。
   - 固定确定性核配置（如 `build_humming_deterministic_configs`），避免因批大小 `M` 变化触发启发式切换导致数值漂移。
   - 仅在门禁全部通过后调用 `register_linear_backend(scheme, factory)`。

## 两段式校准边界（Stage A vs Stage B）

`omnispeed.calibrate(model, recipe, dataloader)` 内部按两段式执行（`omnispeed/_runtime/calibrate.py`），并返回**已挂载完成的 `Runtime`**：
- **Stage A（通用校准）**：面向 `prepare_stage > 30`（不含 `LowRankFFNReplace` 与 `WeightQuantCompressor`）且覆写了 `on_calibrate_start` / `on_calibrate_end` 或绑定了 `phases=("calibrate",)` 的压缩器。
- **Stage B（逐层流式校准）**：**仅针对**内置 `LowRankFFNReplace` 与 `WeightQuantCompressor`（逐层流式收集激活以压低 SVD / AWQ-Lite 峰值显存）。第三方编写 `prepare_stage = 30` 的压缩器**不会**自动进入 Stage B；若需自定义校准，请使用 `prepare_stage > 30` 走 Stage A，或在 `on_calibrate_start` / `on_calibrate_end` 中自行驱动。

## CUDA 零同步与 CUDA Graph 验证法

自定义算子或后端上线 GPU 前，必须通过三项校验：
1. `prefer_ref=True` vs `prefer_ref=False` 数值对账（CPU + CUDA）。
2. 热身完成后用 `torch.cuda.set_sync_debug_mode("error")` 包裹稳态前向，证明零隐式 GPU→CPU 同步：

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

3. 若算子需要工作在 `decode_graph=True` 的 Decode 路径下，须保证固定输出形状、固定地址 Buffer 且前向内零动态分配。
