# Run Training

English | [简体中文](1_run_training.zh.md)

This guide explains how to run baseline or compression-aware training through ms-swift and inspect checkpoints and Manifests.

`omnispeed train` validates platform configuration, constructs native ms-swift `swift sft` arguments, activates
an optional compression runtime, and collects native artifacts after training. Model templates, dataset
parsing, optimizers, and the trainer lifecycle remain the responsibility of the pinned ms-swift version.

Prepare the environment using the [installation guide](installation.md) and run commands from the repository root.
Model paths must point to downloaded checkpoints matching the recipe; see below for data preparation.

## 1. Minimal Training

The two introductory entry points use `examples/train/data/text_sft_smoke.jsonl` by default for one LoRA SFT step:

```bash
QWEN25_OMNI_MODEL_PATH=/absolute/path/to/Qwen2.5-Omni-3B \
bash examples/train/train_qwen25_omni_sft.sh --plan_only

QWEN25_OMNI_MODEL_PATH=/absolute/path/to/Qwen2.5-Omni-3B \
bash examples/train/train_qwen25_omni_sft.sh
```

The Qwen3-VL entry point is `examples/train/train_qwen3_vl_sft.sh`. `--plan_only` only checks
argv, environment, and expected artifacts; the second, real command loads the model and trains it.

The default text fixture only establishes the production training entry point and checkpoint lifecycle. It does not validate image, audio,
or video data templates or training quality. Read the relevant status page before choosing a production configuration.

## 2. Full Workflow

### Choose the Support Scope

Inference, one-step training, save/restore, and full training quality are separate conclusions; none implies the others.
Check the selected method, backbone, modality, and training mode against [ImageLLM Status](../support/image/status.md)
or [Qwen2.5-Omni Status](../support/audio/status.md). The support pages own exact counts and historical evidence.

### Choose Configuration and Data

- Minimal baseline: `examples/train/`;
- Qwen2.5-Omni training by input modality: `configs/train/qwen2_5_omni/`;
- Historical ImageLLM one-step training: `configs/train/imagellm/`;
- Comparison methods: choose recipes from [`configs/comparison/`](../../configs/comparison) and the [integration notes](../support/image/comparison_methods.md), checking training restrictions first;
- Image-branch Attention/FFN replacement for Qwen2.5-VL / Qwen3-VL: [Qwen2.5-VL SFT recipe](../../configs/modality_split/qwen25_vl_sft.yaml); see [modality-specific integration](../support/image/modality_split.md) for contracts and other recipes;
- MWOP head, path, and FFN masks for two backbones: [MWOP Masks](../support/image/mwop_fixed_mask.md);
- Production shell entry points: `scripts/train/qwen2_5_omni/`.

Qwen2.5-Omni training currently covers Thinker; Talker training is not active. Data must match the current
ms-swift template and modality-path conventions. Parsing a file is not a substitute for running a real batch.

Common overrides:

```bash
QWEN25_OMNI_MODEL_PATH=/absolute/path/to/Qwen2.5-Omni-3B \
OMNISPEED_TRAIN_DATASET=/absolute/path/to/train.jsonl \
OMNISPEED_TRAIN_RUN_DIR=/absolute/path/to/output \
bash examples/train/train_qwen25_omni_sft.sh --max_steps 10
```

Use the corresponding production entry point for Qwen2.5-Omni audio compression training, for example:

```bash
MODEL_PATH=/absolute/path/to/Qwen2.5-Omni-3B \
DATASET_PATH=/absolute/path/to/train_audio.jsonl \
OUTPUT_DIR=/absolute/path/to/segmentwise_output \
bash scripts/train/qwen2_5_omni/train_aud_sft_segmentwise_topk.sh
```

### Scale from One Step to Full Training

First complete forward/backward on one batch, finite non-zero gradients, and an optimizer step;
then increase `max_steps`, data volume, and GPU count. Structural or dynamic selection methods must also verify that gradient checkpoint
replay does not repeat selection or corrupt layouts.

Use a separate output directory for each full training run. Resume only from an explicitly chosen checkpoint; do not write a new run
over a failed run or a directory using a different protocol.

## 3. Outputs and Acceptance

Depending on the trainer and configuration, a successful run should include at least:

- Native ms-swift logs and `logging.jsonl`;
- `trainer_state.json`;
- A checkpoint or an explicit save record;
- A platform Manifest;
- Effective dataset, model, launcher, and train args;
- Stage, token/structure evidence, and applicable invariants for compressed training.

Finite loss alone is not sufficient. Claiming `train_step_verified` also requires actual compression, non-zero finite gradients,
an optimizer step, layout repair, and applicable checkpoint replay evidence. Claiming fully resumable training additionally requires
checkpoint reload.

## 4. Capability Boundaries

- A configuration file or successful `--plan_only` does not validate training;
- A one-step smoke test does not establish convergence or quality;
- LoRA, full-parameter, and compression-aware training are different support surfaces;
- Image/audio baselines do not establish video/audio-video support or LoRA support for every modality;
- Profiling and per-layer debugging change resource use and must not be mixed into production throughput conclusions.

Adding training capabilities belongs to [compression-method development](2_dev_compression_method.md) or
[backbone development](2_dev_backbone.md); for failures in existing training paths, use
[runtime troubleshooting](3_troubleshoot_runtime.md).
