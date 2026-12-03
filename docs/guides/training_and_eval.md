English | [简体中文](training_and_eval.zh.md)

# Training, Evaluation, Checkpoints & Simulation

## 1. Training via `ms-swift` (SFT / KD / DPO / GRPO / RSI)

OmniSpeed integrates with `ms-swift` through `omnispeed/integrations/ms_swift.py` and `ms_swift_rl.py`:
- **Shifted `labels` alignment & gradient checkpointing**: Token pruning and temporary merge/restore preserve shifted label alignment across `after_mm` and LLM stages, including discrete replay under `gradient_checkpointing`.
- **Teacher & auxiliary scopes**: `rt.teacher_scope()` and `rt.auxiliary_scope()` suspend or switch compression hooks cleanly for knowledge distillation (GKD), DPO reference forward passes, GRPO rollout generation, and RSI.
- **Lifecycle hooks**: Custom trainable compressors receive `TrainContext` (`on_train_step_start`, `on_before_optimizer_step`, `on_after_optimizer_step`) and `LossContext` (`on_loss(ctx, loss)`).

## 2. Evaluation via `lmms-eval`

`pyproject.toml` registers the `lmms_eval.models` entry point (`omnispeed = "omnispeed.integrations.lmms_eval:get_lmms_eval_manifest"`). Multi-GPU evaluation aggregates atomic per-rank telemetry shards (`--stats_dir`) and writes a combined `omnispeed_eval_summary.json` when `--output_path` is set.

## 3. Versioned Compressed Checkpoints

Save and cold-restore structural/quantized recipes (`low_rank_ffn`, `weight_quant`, etc.) together with `omnispeed_meta.json`:

```python
import omnispeed

with omnispeed.apply(model, recipe) as rt:
    omnispeed.save_compressed(model, rt, "./outputs/compressed_ckpt")

# Later cold-restore without re-calibrating:
model, rt = omnispeed.load_compressed("./outputs/compressed_ckpt", loader=my_loader)
```

Use `omnispeed.export_compressed_tensors(model, rt)` to extract raw quantized/factorized tensor payloads for custom deployment backends.

## 4. GPU-Free Hardware Simulation (`Uni³Sim`)

`omnispeed profile --simulate --hardware nvidia_a800` lowers `ExecutionPlan + ModelSpec` into a serializable `ProfileSpec` using OmniSpeed's single-source FLOPs/HBM cost primitives (`omnispeed._runtime.flop_ops`) and invokes `Uni³Sim` in an isolated subprocess. See [third_party/README.md](../../third_party/README.md) to enable the opt-in `uni3sim` submodule.
