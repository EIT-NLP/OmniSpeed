[English](custom_compressor.md) | 简体中文

# 自定义压缩器与只读探针开发指南

OmniSpeed 中所有压缩算法与只读机制探针统一继承 `Compressor`（L3 层）——或 1 层薄便捷子类 `SingleSitePruner`——并在切点钩子中返回 `frozen=True` 纯数据 `Action` 载荷（`TokenPrune | KVPrune | Skip | Replace | Quant`）或 `None`。

> **文档边界**：本指南聚焦 L3 算法开发、只读探针、流式状态、训练回调与 Stage-A 校准。若需编写 `OpImpl` 物理算子、`PrepareContext` 静态模块替换、自定义量化后端（`LinearBackend`）或了解 Stage-B 逐层校准，请查阅 [自定义算子与量化后端开发指南](custom_operator.zh.md)；若需注册新模态或接入新多模态基座，请查阅 [接入新多模态基座与新模态](custom_backbone.zh.md)。

## `SingleSitePruner` 与 `Compressor` 选型

| 开发场景 | 推荐基类 | 原因 |
| --- | --- | --- |
| 单切点打分式 `TokenPrune.select()`（支持任意模态、`B >= 1`、`merge_unit > 1`） | `SingleSitePruner` | 只需实现 `score(ctx) -> Tensor[N]`；主机已知比例配额、`PAD`/`protected` 掩码、`merge_unit` 分组池化与严格升序 `keep_indices` 均由基类零同步自动完成。 |
| 多切点协同、`TokenPrune.merge()`、`KVPrune`、`Skip`、`Replace`、`Quant`、流式跨 chunk 状态、只读探针或训练/校准钩子 | `Compressor` | 完整掌控 `bindings(spec)`、`on_pre_site`、`on_post_site`、`on_request_start/end`、`on_prepare/teardown`、`on_calibrate_*` 与四拍训练回调。 |

### 极简 `SingleSitePruner` 示例

```python
from dataclasses import dataclass
import torch
import omnispeed
from omnispeed import PREFILL_ONLY, SingleSitePruner, SiteContext

@omnispeed.register("demo_l2_single_site")
@dataclass
class DemoL2SingleSitePruner(SingleSitePruner):
    site: str = "llm.layer.2.block"
    keep_ratio: float = 0.5
    target_modality: str = "vision"
    phases: tuple[str, ...] = PREFILL_ONLY

    def score(self, ctx: SiteContext) -> torch.Tensor:
        return ctx.hidden.reshape(-1, ctx.hidden.shape[-1]).norm(dim=-1)
```

### 完整 `Compressor` 模板

```python
from dataclasses import dataclass
import omnispeed
from omnispeed import (
    AttnScoreQuery,
    Compressor,
    ModelSpec,
    PREFILL_ONLY,
    SiteBinding,
    SiteContext,
    TokenPrune,
)

@omnispeed.register("demo_attn_pruner")
@dataclass
class DemoAttnPruner(Compressor):
    prune_layer: int = 2
    keep_ratio: float = 0.5
    target_modality: str = "all"

    def bindings(self, spec: ModelSpec) -> tuple[SiteBinding, ...]:
        q = AttnScoreQuery(query_mode="last_token", reduce_heads="mean")
        return (
            SiteBinding(
                site=f"llm.layer.{self.prune_layer}.block",
                timing="post",
                phases=PREFILL_ONLY,
                mode="composable",
                signals=(q,),
            ),
        )

    def on_post_site(self, ctx: SiteContext) -> TokenPrune | None:
        q = AttnScoreQuery(query_mode="last_token", reduce_heads="mean")
        scores = ctx.get_signal(q).reshape(-1)
        n = int(scores.shape[0])
        k = max(1, int(round(n * self.keep_ratio)))
        if k >= n:
            return None
        keep_idx = scores.topk(k).indices.sort().values
        return TokenPrune.select(keep_idx)
```

可直接运行的纯 CPU 完整示例见 [examples/05_custom_compressor.py](../../examples/05_custom_compressor.py)。

## 切点绑定、信号订阅、`ModalityMap` 与流式状态

### 1. 幂等 `bindings(spec)` 与通配符展开
- `bindings(spec)` 会被 `bind()`、`apply()`、`explain()` 多次调用，必须保证返回完全一致的 `SiteBinding` 元组且不修改运行期状态。
- 优先使用 `spec.expand_sites("llm.layer[*].block")` 或 `spec.expand_sites("llm.layer[2:8:2].attn")`，不要硬编码模型总层数。
- 明确声明生效阶段 `phases`（`PREFILL_ONLY`、`DECODE_ONLY`、`PREFILL_AND_TRAIN`、`INFER_ALL`、`TRAIN_ONLY`、`ALL_ACTIVE`）。注意 `model.training == True` 会进入 `phase="train"`，推理脚本务必先调用 `model.eval()`。

### 2. 零全矩阵开销的信号订阅
- 严禁物化完整 `[B, H, L, L]` 注意力矩阵。应在 `SiteBinding.signals` 中按需订阅 FA2/SDPA 友好的 `AttnScoreQuery(query_mode="last_token" | "last_text_token" | "last_k" | "text_only" | "all" | "weighted", reduce_heads="mean" | "max" | "none")` 或强类型 `SignalKey`（如 `ENC_ATTN_MASS`、`LLM_ATTN_QK`、`LLM_FFN_IN`、`LLM_MOE_ROUTER_LOGITS`）。
- 在切点内通过 `ctx.get_signal(key)`（别名 `ctx.signal(key)`）读取信号。
- 优先复用 `omnispeed.compressors.functional/` 下的无同步打分、Top-K、多样性选择、二分合并与配额分配原语，避免重复造轮子。

### 3. `ModalityMap` 与流式分块状态
- `ctx.modality_map` 同时提供主机已知计数（`host_valid_count`、`host_protected_count`、`count(modalities, unprotected=True)`）与设备端掩码（`is_modality(...)`、`is_protected`），可在 CPU 侧直接算出整数配额 `k`，无需 `.item()` 或 `.nonzero()`。
- 单请求跨层传递张量请存入 `ctx.state`（按压缩器与请求隔离的 `dict`），步内临时产物使用 `ctx.set_step_artifact(key, value)` / `ctx.get_step_artifact(key)`。
- 面向多块流式视频/音频推理（`rt.streaming_session()`），通过 `ctx.stream_chunk_idx` 获取递增块序号，并将滚动质心或历史缓存保存在 `ctx.state` 中。

## 编写只读机制探针（`mode="read_only"`）

只读探针本质上是 `SiteBinding` 声明 **`mode="read_only"`** 且在 `on_pre_site` / `on_post_site` 中 **`return None`** 的标准 `Compressor`。`Runtime` 会静态拦截任何为只读绑定声明修改性 `static_actions` 或 `declared_effects` 的配置。

```python
from dataclasses import dataclass
import torch
import omnispeed
from omnispeed import Compressor, ModelSpec, PREFILL_ONLY, SiteBinding, SiteContext

@omnispeed.register("demo_norm_probe")
@dataclass
class DemoNormProbe(Compressor):
    site: str = "llm.layer[*].block"
    key_prefix: str = "demo_norm"

    def bindings(self, spec: ModelSpec) -> tuple[SiteBinding, ...]:
        return tuple(
            SiteBinding(site=s, timing="post", phases=PREFILL_ONLY, mode="read_only")
            for s in spec.expand_sites(self.site)
        )

    def on_post_site(self, ctx: SiteContext) -> None:
        h = ctx.hidden.detach().to(torch.float32).reshape(-1, ctx.hidden.shape[-1])
        norms = torch.linalg.vector_norm(h, ord=2, dim=-1)
        # 热路径仅入库 0-D 设备张量；调用 rt.pop_results() 时在冷路径自动卸载回 CPU
        ctx.publish_result(
            f"{self.key_prefix}/{ctx.site}",
            {"num_tokens": ctx.modality_map.num_tokens, "mean_l2": norms.mean()},
        )
        return None
```

- **热路径零同步发布**：通过 `ctx.publish_result(key, value)`（别名 `ctx.record_result`）写入 **0-D 设备张量**（如 `norms.mean()`），严禁在 `on_post_site` 里调用 `.item()`；调用 `rt.results` 或 `rt.pop_results()` 时框架会在冷路径自动 detach 并卸载回 CPU。
- **`omnispeed analyze` CLI 进程发现规则**：
  - **仓外扩展用法**：独立启动的 `omnispeed analyze` 进程只识别 `omnispeed/compressors/_catalog.py` 内置项以及当前进程已执行过 `@omnispeed.register` 的类，不会自动扫描外部 `.py` 文件。仓外探针请直接用 Python `omnispeed.apply(model, [{"method": "demo_norm_probe"}])` + `rt.pop_results()`，或写一个极薄启动脚本先 `import` 你的模块再调用 `omnispeed.cli.main.main(argv)`。
  - **仓内贡献用法**：将探针放入 `omnispeed/compressors/probes/`，在 `omnispeed/compressors/_catalog.py` 登记 `MethodProvenance`，并执行 `python scripts/generate_support_docs.py --write`。

可运行探针与算子示例见 [examples/06_custom_probe_and_operator.py](../../examples/06_custom_probe_and_operator.py)。

## 训练回调与 Stage-A 校准

### 1. 四拍训练生命周期
OmniSpeed 通过 4 个极简外层回调和 `SiteBinding.autograd` 驱动可训练压缩器（如可微路由、直通门控、蒸馏损失）：
- `on_train_step_start(self, ctx: TrainContext)` — `TrainContext` 仅含 **`ctx.step: int`**。
- `on_loss(self, ctx: LossContext, loss: torch.Tensor) -> torch.Tensor | None` — `LossContext` 仅含 **`ctx.step: int`** 与 **`ctx.outputs: Mapping[str, Any]`**。返回修改后的标量 loss（或 `None` 保持原 loss 不变）。
- `on_before_optimizer_step(self, ctx: TrainContext)` / `on_after_optimizer_step(self, ctx: TrainContext)`。
- **在切点内上报辅助损失**：在 `on_pre_site` / `on_post_site` 中调用 `ctx.add_aux_loss(aux_tensor)`（可通过 `rt.aux_loss()` 汇总，并在 `ms-swift` 集成中自动加权求和，详见 [训练、评测与 Checkpoint](training_and_eval.zh.md)）。
- **梯度流控制**：
  - `autograd="none"` *（默认）*：切点输入 detach，适合纯推理打分。
  - `autograd="retain"`：保留 `ctx.hidden` 的自动微分图，供可训练预测器或门控回传梯度。
  - `autograd="observe"`：不改前向张量，在反向传播时触发一次 `on_site_grad(self, ctx: SiteContext, grad: torch.Tensor)` 观察梯度。
- 单步内跨切点共享临时张量请使用 `SiteContext` 上的 `ctx.set_step_artifact(key, val)` / `ctx.get_step_artifact(key)`。

### 2. Stage-A 校准（`omnispeed.calibrate()`）
`omnispeed.calibrate(model, recipe, dataloader)` 分为两个阶段，返回值是**已经挂载完成的 `Runtime`**（切勿对返回模型再次调用 `omnispeed.apply()`）：
- **Stage A（通用校准）**：面向所有 `prepare_stage > 30`（默认 `50`，不含 `LowRankFFNReplace` 与 `WeightQuantCompressor`）且覆写了 `on_calibrate_start(ctx: PrepareContext)` / `on_calibrate_end(ctx: PrepareContext)` 或绑定了 `phases=("calibrate",)` 的压缩器。可在 `on_calibrate_end` 中通过 `ctx.set_artifact(...)` 持久化统计量。
- **Stage B（逐层流式校准）**：专属于 `LowRankFFNReplace` 与 `WeightQuantCompressor`；详见 [自定义算子与量化后端开发指南](custom_operator.zh.md#两段式校准边界stage-a-vs-stage-b)。

## 静默坑与工程自检表

| 常见静默坑 | 典型现象 | 正确写法 |
| --- | --- | --- |
| 推理脚本忘记 `model.eval()` | `PREFILL_ONLY` 切点完全不触发（误走 `phase="train"`） | 推理 `apply()` 前务必调用 `model.eval()`。 |
| 向 `TokenPrune.select()` 传入二维 `keep_indices` | 形状报错或索引错位 | 展平为规范 token 维度的 1D 升序 `int64` 索引（`scores.reshape(-1)`）。 |
| 裁剪文本 token 时未声明 `target_modality = "all"` | `trace.assert_healthy()` 抛出 `UNEXPECTED_TEXT_DROP` | 显式声明 `target_modality: str = "all"`（若只裁视觉则声明 `"vision"`），并在测试中断言 `rt.last_trace().assert_healthy()`。 |
| 在切点钩子调用 `.item()` / `.tolist()` / `.cpu()` / `.nonzero()` / `.unique()` / `.bincount()` | GPU→CPU 停顿、CUDA Graph 捕获失败、`check_public.py` 拦截 | 从主机整数（`hidden.shape[-2]`、`modality_map.host_valid_count`）计算长度，配合掩码 `topk`/`where`，并用 `torch.cuda.set_sync_debug_mode("error")` 验证。 |
| `@dataclass` 压缩器的内部缓存字段未加 `_` 前缀 | 暴露进 `comp.knobs()` / `set_knobs()` 可调超参 | 内部状态统一用 `_` 前缀并设 `init=False, repr=False`。 |
| `Runtime` 仍处于挂载态时调用 `copy.deepcopy(model)` 或 `pickle.dumps(model)` | 触发活动补丁保护报错 | 先退出 `with omnispeed.apply(...)` 或显式调用 `rt.remove()`。 |
| 把 `rt.last_trace` 当成属性访问 | 取到绑定方法对象或报错 | 按方法调用：`trace = rt.last_trace()`。 |
| 在 `omnispeed.calibrate()` 返回后再次调用 `omnispeed.apply()` | 重复挂载报错 | `calibrate()` 已返回就绪 `Runtime`，直接使用并在结束时 `rt.remove()`。 |

## 向上游贡献内置方法

将压缩器或探针合入 `omnispeed/compressors/` 时（SPDX 与许可条款见 [CONTRIBUTING.zh.md](../../CONTRIBUTING.zh.md)）：
1. 守住 L3 隔离红线：**严禁**导入 `omnispeed.backbones`、`omnispeed.runtime`、`transformers`、`swift`、`lmms_eval` 或 `llava`。
2. 在 `omnispeed/compressors/_catalog.py` 登记 `(module_path, class_name)` 与 `MethodProvenance`（`original` / `clean_room` / `adapted`）。
3. 执行 `python scripts/generate_support_docs.py --write` 刷新 `docs/support/methods.{md,zh.md}`。
4. 运行 `python scripts/check_public.py` 与 `pytest -m "not gpu" -q`。
