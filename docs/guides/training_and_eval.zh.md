[English](training_and_eval.md) | 简体中文

# 训练、评测、Checkpoint 与仿真

## 1. 基于 `ms-swift` 的训练（SFT / KD / DPO / GRPO / RSI）

OmniSpeed 通过 `omnispeed/integrations/ms_swift.py` 与 `ms_swift_rl.py` 对接训练框架：
- **Shifted `labels` 对齐与梯度检查点**：跨 `after_mm` 与 LLM 阶段的 Token 剪枝与临时合并/还原自动维护标签对齐，并在开启 `gradient_checkpointing` 时通过离散重放保证前反向一致。
- **Teacher 与辅助作用域**：通过 `rt.teacher_scope()` 与 `rt.auxiliary_scope()` 无缝切换压缩开关，原生支持知识蒸馏（GKD）、DPO 参考前向、GRPO Rollout 与 RSI。
- **训练钩子契约**：可训练压缩器通过 `TrainContext`（`on_train_step_start` / `on_before_optimizer_step` / `on_after_optimizer_step`）与 `LossContext`（`on_loss(ctx, loss)`）接入训练步。

## 2. 基于 `lmms-eval` 的多模态评测

`pyproject.toml` 已声明 `lmms_eval.models` entry-point（`omnispeed = "omnispeed.integrations.lmms_eval:get_lmms_eval_manifest"`）。多卡评测自动收集各 rank 原子统计分片（`--stats_dir`），指定 `--output_path` 时一并回收 `*results.json` 并落盘 `omnispeed_eval_summary.json`。

## 3. 版本化压缩 Checkpoint

支持将低秩替换（`low_rank_ffn`）、权重量化（`weight_quant`）等结构与量化侧车信息写入 `omnispeed_meta.json` 并冷恢复：

```python
import omnispeed

with omnispeed.apply(model, recipe) as rt:
    omnispeed.save_compressed(model, rt, "./outputs/compressed_ckpt")

# 无需重复校准，直接冷恢复：
model, rt = omnispeed.load_compressed("./outputs/compressed_ckpt", loader=my_loader)
```

如需导出底层量化/分解张量给外部部署引擎，可调用 `omnispeed.export_compressed_tensors(model, rt)`。

## 4. 免卡硬件仿真（`Uni³Sim`）

`omnispeed profile --simulate --hardware nvidia_a800` 基于单源 FLOPs/HBM 代价核（`omnispeed._runtime.flop_ops`）将 `ExecutionPlan + ModelSpec` 降级为可序列化 `ProfileSpec`，并在隔离进程中调用 `Uni³Sim` 估算目标硬件延迟与吞吐。按需初始化方法见 [third_party/README.zh.md](../../third_party/README.zh.md)。
