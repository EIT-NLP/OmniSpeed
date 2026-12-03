[English](cli.md) | 简体中文

# CLI 命令手册

OmniSpeed 严格收敛为 **4 个子命令**：`train`、`eval`、`profile`、`analyze`。所有命令均在导入 `torch` 前执行 `< 0.05s` 纯标准库快速预检。

## 通用自动化与预检参数

- `--dry_run`：不加载模型权重，执行预检与 `bind()` 并在 `stdout` 返回包含 `"plan": plan.to_dict()` 的 JSON 回执。
- `--error_format {text,json}`：发生已捕获的预检错误或 `OmniSpeedError`（退出码 `2`）时，在 `stderr` 输出单行结构化 JSON：`{"ok": false, "error_type": "...", "stage": "...", "message": "..."}`。
- `--report_to {none,local,wandb,swanlab,all}` 及 `--project`、`--run_name`、`--log_dir`：统一实验指标上报。

## 1. `omnispeed profile`

测量 TTFT、Decode 吞吐、显存峰值与三档公平归因（`native` 未挂载原生模型、`baseline` 空配方 + 全加速栈、`full` 配方 + 全加速栈）：

```bash
# 多模态三档公平对比（JSON 输出）
omnispeed profile \
  --model /path/to/Qwen2.5-VL-3B-Instruct \
  --recipe configs/image/bifocal_mwop.yaml \
  --num_images 1 --image_size 448x448 \
  --max_new_tokens 32 \
  --compare baseline,full \
  --explain --format json

# 基于 Uni³Sim 的免卡硬件仿真
omnispeed profile \
  --model /path/to/Qwen2.5-VL-3B-Instruct \
  --recipe configs/image/visionzip_fastv.yaml \
  --simulate --hardware nvidia_a800
```

## 2. `omnispeed analyze`

运行只读诊断探针（`hidden_stats_probe`、`attn_mass_probe`、`av_flow_probe` 或任意所有绑定均满足 `binding.mode == "read_only"` 的自定义探针），复用与 `profile` 完全一致的多模态输入构造参数：

```bash
omnispeed analyze \
  --model /path/to/Qwen2.5-VL-3B-Instruct \
  --recipe /path/to/probe_recipe.yaml \
  --num_images 1 --image_size 448x448 \
  --output ./outputs/probe_report.json
```

支持媒体参数：`--num_images`、`--image_size`、`--video_frames`、`--audio_sec`、`--image`、`--video`、`--audio`、`--prompt`、`--seq_len`。

## 3. `omnispeed eval`

启动 `lmms-eval` 评测并在 `--` 后直通原生参数。指定 `--output_path` 时，评测结束后自动扫描本次新生成的 `*results.json` 挂入 `summary["eval_results"]` / `summary["eval_results_file"]`，并原子落盘 `<output_path>/omnispeed_eval_summary.json`（保留 `omnispeed_telemetry.json` 兼容）：

```bash
omnispeed eval \
  --model /path/to/Qwen2.5-VL-3B-Instruct \
  --tasks mmmu_val \
  --recipe configs/image/visionzip_fastv.yaml \
  --output_path ./outputs/eval_mmmu \
  -- --limit 64
```

## 4. `omnispeed train`

启动 `ms-swift` 训练（`--rl_type {sft,dpo,grpo,gkd}`），`--` 后直通所有原生训练参数：

```bash
omnispeed train \
  --model /path/to/Qwen2.5-VL-3B-Instruct \
  --recipe configs/image/visionzip_fastv.yaml \
  --rl_type sft \
  --output_dir ./outputs/sft_run \
  -- --dataset AI-ModelScope/LaTeX_OCR --num_train_epochs 1
```
