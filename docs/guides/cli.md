English | [简体中文](cli.zh.md)

# CLI Reference

OmniSpeed provides exactly **four subcommands**: `train`, `eval`, `profile`, and `analyze`. Every command performs a `< 0.05s` pure-stdlib preflight before importing `torch`.

## Global Automation & Preflight Flags

- `--dry_run`: Runs stdlib preflight + `bind()` without loading weights and prints a JSON receipt containing `"plan": plan.to_dict()`.
- `--error_format {text,json}`: On caught preflight or `OmniSpeedError` failures (exit code `2`), outputs a single-line JSON error on `stderr`: `{"ok": false, "error_type": "...", "stage": "...", "message": "..."}`.
- `--report_to {none,local,wandb,swanlab,all}` + `--project`, `--run_name`, `--log_dir`: Experiment telemetry reporting across `train`, `eval`, and `profile`.

## 1. `omnispeed profile`

Measures TTFT, decode throughput, peak VRAM, and speedup attribution across 3 fair tiers (`native` = unmounted model, `baseline` = empty recipe + full runtime stack, `full` = recipe + full runtime stack):

```bash
# Multimodal 3-tier comparison with JSON output
omnispeed profile \
  --model /path/to/Qwen2.5-VL-3B-Instruct \
  --recipe configs/image/bifocal_mwop.yaml \
  --num_images 1 --image_size 448x448 \
  --max_new_tokens 32 \
  --compare baseline,full \
  --explain --format json

# GPU-free hardware simulation via Uni³Sim
omnispeed profile \
  --model /path/to/Qwen2.5-VL-3B-Instruct \
  --recipe configs/image/visionzip_fastv.yaml \
  --simulate --hardware nvidia_a800
```

## 2. `omnispeed analyze`

Runs read-only diagnostic probes (`hidden_stats_probe`, `attn_mass_probe`, `av_flow_probe`, or any custom compressor whose bound entries all satisfy `binding.mode == "read_only"`). Supports the same multimodal input flags as `profile`:

```bash
omnispeed analyze \
  --model /path/to/Qwen2.5-VL-3B-Instruct \
  --recipe /path/to/probe_recipe.yaml \
  --num_images 1 --image_size 448x448 \
  --output ./outputs/probe_report.json
```

Supported media flags: `--num_images`, `--image_size`, `--video_frames`, `--audio_sec`, `--image`, `--video`, `--audio`, `--prompt`, `--seq_len`.

## 3. `omnispeed eval`

Launches `lmms-eval` with native passthrough arguments after `--`. When `--output_path` is provided, OmniSpeed harvests the newly generated `*results.json` into `summary["eval_results"]` / `summary["eval_results_file"]` and atomically writes `<output_path>/omnispeed_eval_summary.json` alongside `omnispeed_telemetry.json`:

```bash
omnispeed eval \
  --model /path/to/Qwen2.5-VL-3B-Instruct \
  --tasks mmmu_val \
  --recipe configs/image/visionzip_fastv.yaml \
  --output_path ./outputs/eval_mmmu \
  -- --limit 64
```

## 4. `omnispeed train`

Launches `ms-swift` (`--rl_type {sft,dpo,grpo,gkd}`) with native argument passthrough after `--`:

```bash
omnispeed train \
  --model /path/to/Qwen2.5-VL-3B-Instruct \
  --recipe configs/image/visionzip_fastv.yaml \
  --rl_type sft \
  --output_dir ./outputs/sft_run \
  -- --dataset AI-ModelScope/LaTeX_OCR --num_train_epochs 1
```
