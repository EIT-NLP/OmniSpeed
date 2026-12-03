[English](quickstart.md) | 简体中文

# 快速上手与 Python API

OmniSpeed 对外收敛为唯一运行时入口 `omnispeed.apply(model, recipe) -> Runtime` 与静态预检入口 `omnispeed.bind(model_or_spec, recipe) -> ExecutionPlan`。

## 1. 免加载权重能力自省

无需加载权重，即可列出全部 88 项内置方法并从 `config.json` 导出基座声明式站点规格：

```python
import json, omnispeed

print("Built-in methods:", len(omnispeed.list_methods()))

cfg = json.loads(open("/path/to/Qwen2.5-VL-3B-Instruct/config.json").read())
spec = omnispeed.get_model_spec(cfg)
print(spec.to_dict().keys())  # family, sites, projections, towers, supported_transformers, ...
```

## 2. 静态预检（`bind`）、阶段解析与多方法组合（`apply`）

配方采用扁平列表而非外层按 `stage` 嵌套，因为每个压缩器通过 `bindings(spec)` 声明式解析自身切点（同时自然兼容单阶段方法与 `bifocal` / `seats` / `omnizip` 等跨阶段方法）。单切点方法支持通过可选 `site` 参数显式覆写目标切点，调用 `plan.to_dict()`（或 CLI `--dry_run`）可在不加载权重时查看所有解析后的阶段与切点：

```python
import torch, omnispeed

recipe = omnispeed.parse_recipe("configs/image/bifocal_mwop.yaml")
plan = omnispeed.bind(model, recipe)  # 毫秒级完成跨切点冲突检查与阶段解析

# 方式 A：上下文管理器（退出自动事务性还原模型）
with omnispeed.apply(model, recipe, cache_mode="static", decode_graph=True, trace=True) as rt:
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=64)
    print(rt.explain())
    trace = rt.last_trace()
    if trace is not None:
        trace.assert_healthy()

# 方式 B：持久挂载 + 显式卸载
rt = omnispeed.apply(model, recipe)
# ... 多轮推理 ...
rt.remove()
```

## 3. 流式会话（`Runtime.streaming_session`）

流式压缩方法（`streamingtom`、`timechat_dtd`、`streamprune`、`bgstream`、`vicostream`）可搭配 `rt.streaming_session()` 维护有界跨分块历史与单调 `logical_clock`：

```python
recipe = omnispeed.parse_recipe("configs/video/streamingtom.yaml")
with omnispeed.apply(model, recipe) as rt:
    with rt.streaming_session() as stream_cache:
        for chunk_inputs in stream_chunks:
            model(**chunk_inputs, past_key_values=stream_cache, use_cache=True)
```

## 4. 两段式校准（`calibrate`）

对于依赖校准数据的低秩替换（`low_rank_ffn`）、权重量化（`weight_quant`）或校准驱动剪枝（`fitprune`），使用：

```python
omnispeed.calibrate(model, recipe, calib_dataloader, num_samples=32)
```

更多端到端可运行脚本请见 [examples/](../../examples/README.zh.md)。
