# Run Evaluation

English | [简体中文](1_run_evaluation.zh.md)

This guide explains how to run baseline or compressed evaluation through lmms-eval and inspect results and Manifests.

`omnispeed eval` parses platform configuration, activates an optional compression runtime, constructs native lmms-eval launch
arguments, collects metrics, and writes a Manifest. The pinned lmms-eval task YAML owns task semantics for
datasets, splits, prompts, generation, and metrics. Qwen RefCOCO REC additionally uses the explicit
coordinate scoring protocol below; record its version when comparing historical results.

Prepare the environment using the [installation guide](installation.md) and run commands from the repository root.
Model paths must point to downloaded checkpoints matching the recipe; see below for data preparation.

## 1. Minimal Evaluation

From the repository root, run a single-sample Qwen2.5-VL baseline on the MMMU validation split. Download or cache `lmms-lab/MMMU` before the first run:

```bash
QWEN25_VL_MODEL_PATH=/absolute/path/to/Qwen2.5-VL-3B-Instruct \
omnispeed eval \
  --config configs/eval/lmms_eval/qwen25_vl_14bench.yaml \
  --tasks mmmu_val \
  --device cuda:0 --sample_limit 1
```

`--tasks mmmu_val` overrides the default task list. Remove `--sample_limit 1` to evaluate the full validation split.

Add `--plan_only` to inspect the launch plan first. A successful plan still requires a real run to establish that the model,
data, platform bridge, and lmms-eval request chain work.

## 2. Full Workflow

### Choose a Configuration

- Introductory baseline: `examples/eval/`;
- Qwen2.5-Omni image/audio evaluation: `configs/eval/lmms_eval/qwen25_omni_*.yaml`;
- ImageLLM forward/generate probes: `*_imagellm_*` configurations in the same directory;
- Qwen2.5-VL Bifocal: [`qwen25_vl_14bench_bifocal.yaml`](../../configs/eval/lmms_eval/qwen25_vl_14bench_bifocal.yaml); [exact support remains declared](../support/image/status.md#bifocal-integration);
- DOP-V on three backbones: [`configs/comparison/`](../../configs/comparison); see [integration notes](../support/image/comparison_methods.md) for other methods' stages. Token evaluation uses `generate`; Operation retains `prepare`. Exact units are `declared`;
- 14-benchmark entry points: `scripts/eval/lmms_eval/*_14bench_1gpu.sh`.

For tasks such as MMMU that score samples independently, use `--sample_limit 1` for a minimal real run, then remove the limit for formal evaluation. MME scores paired questions for the same image and cannot use single-sample evaluation. `sample_limit` changes sample count and is only for checking execution; resulting metrics are not full benchmark results.

### Baseline and Compressed Runs

A baseline uses `compression_mode: none` and records `target: baseline`; a compressed run must
use a valid compression definition and record `target: compressed`. Keep the following consistent:

- Checkpoint, revision, and dtype;
- Task, split, and prompt/chat routing;
- Generation kwargs, seed, batch, and sample range;
- lmms-eval version and data environment;
- Change only the compression definition and corresponding output path.

Runnable Qwen2.5-Omni audio configurations are in `configs/eval/lmms_eval/`; algorithm boundaries are documented in
[Qwen2.5-Omni Status](../support/audio/status.md). For exact active
ImageLLM cells, see [ImageLLM Status](../support/image/status.md).

### Multiple GPUs on One Machine

Multi-GPU execution uses lmms-eval data parallelism: each worker loads its own model. This is not tensor parallelism:

```bash
QWEN25_OMNI_MODEL_PATH=/absolute/path/to/Qwen2.5-Omni-3B \
CUDA_VISIBLE_DEVICES=0,1 \
bash examples/eval/eval_qwen25_omni_3b_mme.sh \
  --num_processes 2 --main_process_port 29601
```

The default launcher is `accelerate`; `torchrun` can be selected explicitly. Do not fix
`--device cuda:0` for multiple GPUs; each worker must select its device by local rank.

### RefCOCO Grounding Scores

The platform's Qwen2.5-VL / Qwen3-VL plugins install `qwen-grounding-v2` scoring for bbox REC
tasks on RefCOCO, RefCOCO+, and RefCOCOg. It parses explicit bounding boxes and determines coordinates by backbone:

- Qwen3-VL: normalize 0–1000 coordinates.
- Qwen2.5-VL: normalize by actual processed image width and height. The inference bridge checks expected dimensions against `image_grid_thw`,
  rather than guessing the coordinate system from original dataset dimensions or output magnitudes.

Results record IoU, ACC@0.1/0.3/0.5/0.7/0.9, and Center_ACC. Unparseable or geometrically invalid boxes are not
valid predictions; non-REC tasks keep their original scoring. This implementation does not modify the shared lmms-eval submodule source.
Use the same protocol and processor pixel limits when comparing baseline, compressed, and historical results;
score changes caused by coordinate-scoring fixes do not imply improved model quality.
See the [scoring implementation](../../omnispeed/integrations/lmms_eval/grounding.py) and
[protocol tests](../../tests/unit/test_grounding.py) for source and CPU tests; these do not establish that full benchmarks have been rerun.

### Audio Evaluation

For tasks, downloads, and audio preparation, see lmms-eval's [audio data guide](../../third_party/frameworks/lmms-eval/docs/omnispeed_audio_data.zh.md);
task READMEs maintain prompt and scoring differences. Main-repository YAML selects tasks; platform scripts launch them.

Copy the environment template once in the OmniSpeed root and set this machine's data root and required judge-model paths:

```bash
cp configs/evaluation.env.example .env
# After editing .env, load it in each evaluation shell or job script:
source .env

MODEL_PATH=/absolute/path/to/Qwen2.5-Omni-7B \
OUTPUT_DIR=/absolute/path/to/new-empty-output \
bash scripts/eval/lmms_eval/qwen25_omni_1gpu_aud.sh
```

`.env` is Git-ignored and is not loaded automatically. Maintain it separately per machine; do not commit personal paths.
`configs/eval/lmms_eval/qwen25_omni_aud.yaml` determines default tasks; append `--tasks` to select a subset.
The two-GPU script does not read the `OUTPUT_DIR` environment variable; it forwards `--output_dir` through `"$@"`:

```bash
MODEL_PATH=/absolute/path/to/Qwen2.5-Omni-7B \
bash scripts/eval/lmms_eval/qwen25_omni_2gpu_aud.sh \
  --output_dir /absolute/path/to/new-empty-output \
  --plan_only
```

Inspect the plan with `--plan_only`, then remove it for the real run. A successful plan does not validate data, models, or scoring.
Use a new output directory for each formal run.

## 3. Outputs and Acceptance

A successful evaluation should produce at least:

- Native lmms-eval results and necessary sample logs;
- A platform `manifest.json`;
- Baseline or compressed `MetricRecord`;
- Checkpoint, task, effective plugin spec, and dependency-version records;
- Stage identity, runtime metadata, and applicable invariants for compressed runs.

A Manifest without finite numerical metrics does not complete formal evaluation. A successful process exit without
actual compression activation is not a compression result either.

## 4. Capability Boundaries

- `--plan_only` does not establish model loading or metric correctness;
- A single-sample smoke test does not establish benchmark quality;
- Multiple GPUs increase data throughput but do not solve insufficient single-GPU model memory;
- Configure local audio data and judge-model paths through [environment variables](#audio-evaluation), not personal paths in shared task YAML;
- Retry failed runs in a new output directory to avoid mixing partial results with a new run.

To add a task, read [Develop Evaluation Tasks](2_dev_evaluation_task.md).
