# Runtime Examples and Outputs

English | [简体中文](1_runtime_examples.zh.md)

This guide collects detailed explanations, additional commands, and project structure from the README. Run all commands from the repository root. Start with the [README Quick Start](../../README.md#-quick-start).

## Installation

The release environment uses **Linux x86_64, Python 3.11, and PyTorch 2.8 / CUDA 12.8**,
along with compatible versions of llmcompressor 0.9.0.5 and compressed-tensors 0.13.0.
Install Conda first, then run the following from a checkout with its submodules:

```bash
git clone --recurse-submodules https://github.com/EIT-NLP/OmniSpeed.git
cd OmniSpeed
bash scripts/setup/install.sh OmniSpeed
conda activate OmniSpeed
```

The installer checks dependencies, media decoding, compression tools, and lmms-eval / ms-swift integration.
On a GPU machine, also run `python scripts/diagnostics/validate_environment.py --cuda`.
See the [installation guide](installation.md) for prerequisites, individual commands, cluster usage, and Datasets 4 changes.

## Core Workflow

```text
YAML / Python config
  -> run_experiment: configuration, plan, and run directory
  -> eval/train integration or analysis sample loop
  -> load model, prepare compression, and execute forward/generate
  -> result.json + native artifacts + success manifest
```

Each backbone combines a processor, model, state builder, validator, legalizer, and runner.
The catalog and backbone implementation declare fixed model capabilities; model and experiment modality settings belong in the run's YAML configuration.
External frameworks retain responsibility for their native execution boundaries.

## Single-sample Image Inference

The README uses Qwen2.5-VL-3B-Instruct for image question answering. After installation, set the local model and image paths:

```bash
export QWEN25_VL_MODEL_PATH=/absolute/path/to/Qwen2.5-VL-3B-Instruct
export IMAGE_PATH=/absolute/path/to/example.jpg
```

```python
from contextlib import closing
import os

from omnispeed.backbones.qwen25_vl import Qwen25VLSample
from omnispeed.config import load_config
from omnispeed.runtime import load_backbone_runtime

config = load_config("configs/eval/lmms_eval/qwen25_vl_14bench.yaml")
facade, runtime = load_backbone_runtime(config, device="cuda:0")
with closing(runtime):
    sample = Qwen25VLSample(
        sample_id="demo",
        conversation=[{"role": "user", "content": [
            {"type": "image", "image": os.environ["IMAGE_PATH"]},
            {"type": "text", "text": "Briefly describe the image."},
        ]}],
    )
    batch = facade.processor_adapter.prepare_inputs(runtime.processor, sample, phase="eval")
    state = facade.state_builder.build(batch, phase="eval")
    result = facade.runner.generate(
        runtime, state, processed_batch=batch,
        max_new_tokens=64, do_sample=False,
    )
    print(result.text.text[0])
```

- `IMAGE_PATH` points to a local image; the processor handles loading and preprocessing.
- This example reuses the model settings from the evaluation YAML without launching lmms-eval or loading evaluation data. The configuration uses `flash_attention_2` and loads the model and processor from a local directory.
- The configuration has an empty `pipeline.stages` list, so this inference example does not enable compression.
- `closing(runtime)` calls `runtime.close()` on completion or failure to release model references and uninstall runtime hooks.
- Direct inference returns a `GenerationResult` without creating an experiment directory or manifest. The artifact conventions below apply to `run_experiment()` and its CLI entry points.

## Compression-aware Image Training

The README training example uses the Qwen2.5-VL ToMe image encoder compression recipe for one LoRA SFT step through ms-swift. Each JSONL line contains one sample, for example:

```json
{"messages":[{"role":"user","content":"<image>Describe the image."},{"role":"assistant","content":"A red car is parked beside a tree."}],"images":["/absolute/path/to/example.jpg"]}
```

Replace the image path and answer with your actual training data and save it as `train_image.jsonl`. Each `<image>` marker corresponds to an entry in `images`, in order.

```bash
CUDA_VISIBLE_DEVICES=0 \
OMNISPEED_TRAIN_DATASET=/absolute/path/to/train_image.jsonl \
OMNISPEED_TRAIN_RUN_DIR=/absolute/path/to/new_training_run \
omnispeed train \
  --config configs/train/imagellm/qwen25_vl_tome_train_step.yaml \
  --max_steps 1
```

The model path comes from `QWEN25_VL_MODEL_PATH` above. This recipe sets both `r` and `output_r` to 1 for ToMe merging in the image encoder, with LoRA rank 4 and alpha 8. The one-step example exercises the training workflow; adjust the settings to your data and resources for a full training run.

README evaluation and analysis use the original pretrained model without automatically loading the LoRA adapter produced here. See [restoring a run](1_run_compression_experiment.md#restore-from-a-run) for training resume and evaluation artifact restrictions.

## Single-sample Audio Inference

The CLI provides `train`, `eval`, `analyze`, `discover`, and `compare`. For a single custom input, use Python's `load_backbone_runtime()` and the model facade; no evaluation dataset is required.

After installation, set `QWEN25_OMNI_MODEL_PATH` and `AUDIO_PATH`, then run:

```python
from contextlib import closing
import os

from omnispeed.backbones.qwen25_omni import Qwen25OmniSample
from omnispeed.config import load_config
from omnispeed.runtime import load_backbone_runtime

config = load_config("configs/eval/lmms_eval/qwen25_omni_aud_segmentwise_topk.yaml")
facade, runtime = load_backbone_runtime(config, device="cuda:0")
with closing(runtime):
    sample = Qwen25OmniSample(
        sample_id="demo",
        conversation=[{"role": "user", "content": [
            {"type": "audio", "audio": os.environ["AUDIO_PATH"]},
            {"type": "text", "text": "Briefly describe the sound."},
        ]}],
    )
    batch = facade.processor_adapter.prepare_inputs(runtime.processor, sample, phase="eval")
    state = facade.state_builder.build(batch, phase="eval")
    result = facade.runner.generate(
        runtime, state, processed_batch=batch,
        return_audio=False, thinker_max_new_tokens=64, thinker_do_sample=False,
    )
    print(result.text.text[0])
```

- `AUDIO_PATH` points to a local audio file; the processor handles decoding and preprocessing.
- This example reuses the model settings and compression stage from the evaluation YAML. Direct runtime calls do not launch lmms-eval or read the configured evaluation tasks.
- `load_backbone_runtime()` installs the configured compression method. This recipe targets 25% token retention; audio segmentation and rounding affect the actual token count.
- `return_audio=False` generates Thinker text only. `closing(runtime)` calls `runtime.close()` on completion or failure to release model references and uninstall runtime hooks.
- Direct inference returns a `GenerationResult` without creating an experiment directory or manifest. The artifact conventions below apply to `run_experiment()` and its CLI entry points.

## Minimal Analysis Example

For your first run with a real checkpoint, analyze one sample and one layer on the MMMU validation split (`mmmu_val`). Download or cache the `lmms-lab/MMMU` dataset for the first run:

```bash
MODEL_PATH=/absolute/path/to/Qwen2.5-VL-3B-Instruct \
CUDA_VISIBLE_DEVICES=0 \
bash scripts/analysis/run_analysis_method.sh representation_dynamics --tasks mmmu_val
```

A successful run produces an analysis artifact, an `AnalysisRecord`, and `manifest.json`.
The script writes to `outputs/analysis/methods/<backbone>/<method>/<timestamp>/`.

You can invoke the same experiment core from Python:

```python
from omnispeed.config import load_config
from omnispeed.experiments import run_experiment

config = load_config("examples/analysis/methods/qwen25_vl_representation_dynamics.yaml")
config.backbone.model_path = "/absolute/path/to/Qwen2.5-VL-3B-Instruct"
config.analysis.tasks = ["mmmu_val"]
result = run_experiment(config, task="analyze", device="cuda:0")
print(result.to_dict())
```

The `task` argument also accepts `eval` and `train` with the corresponding recipes.
Python's `plan_only=True` or the CLI's `--plan_only` returns a plan without writing artifacts.
Each call uses a configuration copy and its own run resources.
When `output` is omitted, standard configurations write to `runs/<experiment.name>/<run_id>/`.
An explicit `run_dir` / `--output_dir` specifies the exact directory; the default manifest path is `manifest.json` within it.
Nonempty run directories or existing manifests are rejected.

Before execution, the framework writes `effective_config.json` and a `result.json` with status `running`.
The latter records success or failure when execution ends; successful experiments also write a manifest.
The CLI may include backend logs in its output. For automation, read `result.json` for structured status and errors.
See [running compression experiments](1_run_compression_experiment.md) for Python usage, output overrides, and failure handling.

## Common Workflows

Qwen2.5-Omni image/audio training:

The training scripts below use an explicit `OUTPUT_DIR`. Choose a new directory for each experiment.
When resuming training, specify the input checkpoint and write new results to a separate directory.

```bash
MODEL_PATH=/path/to/Qwen2.5-Omni-3B \
DATASET_PATH=/path/to/train_image.jsonl \
OUTPUT_DIR=/path/to/image_sft_output \
bash scripts/train/qwen2_5_omni/train_img_sft.sh

MODEL_PATH=/path/to/Qwen2.5-Omni-3B \
DATASET_PATH=/path/to/train_audio.jsonl \
OUTPUT_DIR=/path/to/audio_sft_output \
bash scripts/train/qwen2_5_omni/train_aud_sft.sh
```

Qwen2.5-Omni audio compression training:

```bash
MODEL_PATH=/path/to/Qwen2.5-Omni-3B \
DATASET_PATH=/path/to/train_audio.jsonl \
OUTPUT_DIR=/path/to/segmentwise_output \
bash scripts/train/qwen2_5_omni/train_aud_sft_segmentwise_topk.sh

MODEL_PATH=/path/to/Qwen2.5-Omni-3B \
DATASET_PATH=/path/to/train_audio.jsonl \
OUTPUT_DIR=/path/to/atome_output \
bash scripts/train/qwen2_5_omni/train_aud_sft_atome.sh

# The default mode disables efficiency and per-layer debug collection.
# Add these options when needed:
# --profile  Collect efficiency metrics only.
# --debug    Collect per-stage/per-layer token statistics only.
```

Qwen2.5-Omni two-GPU image/audio evaluation entry points, respectively:

```bash
MODEL_PATH=/path/to/checkpoint \
bash scripts/eval/lmms_eval/qwen25_omni_2gpu.sh

MODEL_PATH=/path/to/checkpoint \
bash scripts/eval/lmms_eval/qwen25_omni_2gpu_aud.sh
```

## Project Structure

```text
omnispeed/    Core, backbones, pipeline, analysis, and integrations
configs/      Complete experiment configurations
scripts/      Training/evaluation entry points, analysis, postprocessing, and environment checks
examples/     Minimal analysis/evaluation/training and compression definition examples
tests/        Unit, contract, integration, and regression tests
docs/         Status, architecture, interfaces, and user guides
third_party/  Pinned lmms-eval, ms-swift, and optional LLaVA-NeXT submodules
```
