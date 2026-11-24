# FastSLM HTA Integration with Qwen2.5-Omni

English | [简体中文](fastslm_hta.zh.md)

> Lifecycle: `target`. The implementation and configurations are available for explicit validation but have not entered the formal active registry;
> see [six candidate methods](candidate_methods.md) for activation gaps.

## Implementation Scope

Plugin `fastslm_hta_audio` attaches by default at Qwen2.5-Omni's
`audio_encoder_output_pre_projector`: after native `avg_pooler -> ln_post`,
before `audio_tower.proj`.

Research configurations may instead select `audio_projector_output_post_projector`; see
[execution positions](../../reference/audio_execution_families.md#3-projector-token-executor). The flow and parameter counts below describe the default recipe;
post-projector placement executes the native projector first, then HTA processes LLM-width features without projecting again.
`num_attention_heads=0` infers the count from actual width, preserving Encoder head width when divisible,
otherwise using one head. An explicit head count remains unchanged and is rejected if it cannot divide the target width; actual counts enter run records.

The implementation corresponds to arXiv:2601.06199v3 Section 3.1, Figure 2, Equations (1)–(4), and the official
`FastSLM-8BD3/models/model.py`:

1. Stage 1 uses 80 learnable queries for cross-attention over current audio features with sinusoidal positions;
2. Two double-convolution Downsamplers each downsample with stride 2; Stages 2/3 each use 80 queries;
3. Concatenate the three query representations, then use 50 final queries for Semantic Distillation;
4. Two Attention Blocks let compressed tokens attend again to original and two downsampled feature levels to restore detail;
5. The native Qwen audio projector maps to LLM hidden width.

HTA itself contains 52,861,440 trainable parameters. The approximately 56M in paper Table 9 also includes a linear projector from 1280 to
Qwen3-4B hidden width 2560. This integration reuses Qwen2.5-Omni's existing projector
without creating a duplicate.

## Qwen Token-rate Adaptation

The paper and official code process 1500 Whisper encoder tokens at 50 Hz per 30-second window, producing
50 tokens, approximately 1.67 token/s. The current target site follows Qwen's two-frame average pooler,
so its input is 25 Hz. Equivalent defaults are:

```text
window_tokens = 750
output_query_tokens = 50
keep_ratio = 50 / 750 = 1 / 15
```

Each audio unit is split into nonoverlapping 750-token windows. Global `keep_count` is allocated proportionally to valid window lengths,
with exactly that many output tokens. Window order and query-position order within windows remain unchanged. If
a custom small configuration with `keep_ratio=1` triggers identity, the framework returns the original tensor directly.

## Weights and Training

This is a trainable compressor, not a training-free token selector. Eval configurations must point
`FASTSLM_HTA_CHECKPOINT_PATH` to trained weights. The loader supports:

- Full official `FastSLM` PyTorch state dicts, automatically extracting `encoder.compressor*`,
  `encoder.stage*`, and `encoder.out_attn*`;
- HTA-only PyTorch state dict;
- HTA safetensors files when `safetensors` is installed.

Qwen uses position buffers of 750/375/188, while official checkpoints use
1500/750/375, so position buffers are regenerated for Qwen. All trainable tensors must be present with matching shapes in strict
mode.

Training registers HTA as Thinker submodule `_omnispeed_fastslm_hta_audio` before
optimizer creation. Current training configurations match the project's 7B LoRA baseline: rank 8, alpha 32,
learning rate 2e-5; the original paper uses rank 16, alpha 64. Configuration uses
`modules_to_save` for full-parameter HTA training and saving. If PEFT wraps the submodule as a trainer
module, the controller follows the registered wrapper so forward uses the actual trainable copy.

## Entry Points

```bash
# Training
scripts/train/qwen2_5_omni/train_aud_sft_fastslm_hta.sh

# Evaluate using official or platform-trained HTA weights
MODEL_PATH=/path/to/Qwen2.5-Omni-3B \
FASTSLM_HTA_CHECKPOINT_PATH=/path/to/Stage3_FastSLM.pt \
  scripts/eval/lmms_eval/qwen25_omni_1gpu_aud_fastslm_hta.sh
```

Qwen uses `MODEL_PATH`/`QWEN25_OMNI_MODEL_PATH`; HTA independently uses
`FASTSLM_HTA_CHECKPOINT_PATH`. If a full-SFT checkpoint contains both, both variables can point to
the same path; scripts do not fall back to a timestamped local run.

Callers still provide training data and its three-stage organization. A single YAML reproduces HTA structure, compression rate, and paper
LoRA hyperparameters, but does not invent the paper's short-speech pretraining, long-speech adaptation, and instruction-tuning datasets.
