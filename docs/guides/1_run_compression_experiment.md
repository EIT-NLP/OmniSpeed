# Run Compression Experiments

English | [简体中文](1_run_compression_experiment.zh.md)

This guide explains how to compare baseline/compressed runs under matching protocols and save, compare, and restore experiments.

It focuses on experiments using existing algorithms. For currently runnable methods, see
[compression support](../support/README.md#query-implementations-and-evidence). To modify algorithms or add execution mechanisms, read [Develop Compression Methods](2_dev_compression_method.md). An algorithm file or YAML does not establish
runnability; select an exact algorithm, variant, backbone, modality, and phase.

## Complete One Main Workflow First

1. Choose an existing recipe for the model and fill in its model path and task data.
2. Add CLI `--plan_only` or Python `plan_only=True` to inspect `output.effective_config` and the actual backend plan.
3. After real execution, read `result.json`: status first, then metrics, checkpoints, and run directory.
4. Use `--from_run` / `restore_config` to continue training or evaluate training outputs while preserving the original method and model structure.
5. To modify an algorithm, use the [extension examples](../../examples/compression_extensions/README.md) while retaining this execution/restoration path.

Training, evaluation, and analysis validate their own actual inputs. Training may load from `train.checkpoint_in`,
evaluation from `eval.checkpoint_path`; if unset, they use `backbone.model_path/model_id`.
Evaluation data comes from `eval.tasks`; training data comes from `train.args.datasets` or `data.dataset_id`.
There is no need to fill placeholder fields for unrelated tasks.

Place parameters by consumer: model-loading options such as `attn_implementation` belong in `backbone.config`;
select a single device with CLI `--device` or Python `run_experiment(..., device="cuda:0")`.
`eval.args` goes directly to native lmms-eval CLI and `train.args` to native Swift. Do not mix model-loading
options into evaluation command arguments. Inspect the final command in `output.plan.argv`.


## 1. Choose Capabilities and Experiment Questions

First answer:

1. Is the compression target image, audio, video, or operation?
2. Which backbone and checkpoint?
3. Is the target position input, encoder, projector, or LLM?
4. Is forward, generate, prepare, or training evidence required?
5. Is the question about correctness, quality, efficiency, training, or combinations?

Sources for exact current status:

- [ImageLLM algorithms](../support/image/status.md);
- [Image comparison methods and three-backbone configurations](../support/image/comparison_methods.md);
- [Nine VideoLLM algorithms](../support/video/status.md);
- [MWOP Masks](../support/image/mwop_fixed_mask.md) and [modality-specific replacement](../support/image/modality_split.md);
- [Qwen2.5-Omni](../support/audio/status.md);
- [Qwen3-VL](../support/image/status.md).

An active inference unit does not establish training; evidence for one backbone does not extend to
another; an image variant does not establish video support.

Query actual bindings and evidence for your research scenario without launching experiments or loading models:

```bash
omnispeed discover --backbone qwen25_omni --modality audio --phase generate
```

Python uses the same query interface and returns a serializable dictionary:

```python
from omnispeed.experiment_tools import discover_capabilities

capabilities = discover_capabilities(
    backbone="qwen25_omni", modality="audio", phase="generate",
)
for item in capabilities["items"]:
    print(item["algorithm"], item["variant"], item["binding"], item["support"])
```

The CLI displays implementations and registered validation by default; `--details` and the Python API return full records.
An available executor is not necessarily validated, and unrecorded is not failed. Confirm inference, training, and reload separately.
See [capability queries](1_cli_and_config.md#query-capabilities) for filters, extensions, and field meanings.

## 2. Minimal Working Loop

### CLI: Inspect the Plan, Then Execute

`omnispeed eval`, `train`, and `analyze` all call `run_experiment`. All accept
`--plan_only`: check configuration and output locations, return a plan, and do not create directories, load models, or execute tasks.

For example, inspect a minimal analysis plan first; remove `--plan_only` after confirming model and task-data availability:

```bash
omnispeed analyze \
  --config examples/analysis/methods/qwen25_vl_representation_dynamics.yaml \
  --checkpoint /absolute/path/to/Qwen2.5-VL-3B-Instruct \
  --device cuda:0 --plan_only
```

For Qwen2.5-Omni audio Segmentwise Top-K, run baseline first on the same checkpoint and sample range,
then compressed:

First complete [audio evaluation setup](1_run_evaluation.md#audio-evaluation);
the linked lmms-eval guide owns task and data preparation. MMAU Test generates submissions only.
For minimal validation, append `--tasks mmau_omnispeed_test_mini --sample_limit 1`
and use the same task and sample range for baseline and compressed.

```bash
MODEL_PATH=/absolute/path/to/Qwen2.5-Omni-3B \
bash scripts/eval/lmms_eval/qwen25_omni_2gpu_aud.sh --sample_limit 1

MODEL_PATH=/absolute/path/to/Qwen2.5-Omni-3B \
bash scripts/eval/lmms_eval/qwen25_omni_2gpu_aud_segmentwise_topk.sh --sample_limit 1
```

On shared machines, adjust visible devices and process counts to actual GPU allocations. A minimal run should confirm:

- Both commands use the same lmms-eval task and chat/generation protocol;
- The compressed runtime reaches the intended stage;
- Tokens or structure actually change as configured;
- Legalizer/invariants pass;
- Each run writes its own Manifest and output directory.

Training continues to use existing ms-swift recipes. For example, inspect a compression-training plan:

```bash
MODEL_PATH=/absolute/path/to/Qwen2.5-Omni-3B \
DATASET_PATH=/absolute/path/to/train_audio.jsonl \
OUTPUT_DIR=/absolute/path/to/new_training_run \
bash scripts/train/qwen2_5_omni/train_aud_sft_segmentwise_topk.sh --plan_only
```

Remove `--plan_only` to train. The script's `OUTPUT_DIR` resolves to an explicit directory according to the recipe;
for example, Segmentwise uses its `segmentwise_topk/` subdirectory. Actual checkpoint and training-log
locations come from backend outputs in the result. `train.resume` specifies restoration input; resumed training still writes a new experiment directory.

### Python: Each Call Is a Separate Experiment

Python and CLI share configuration, capability checks, backends, and artifact logic; you need not install compression hooks yourself.
The example reuses an analysis recipe; for `eval` and `train`, pass the corresponding configuration and `task`:

```python
import json

from omnispeed.analysis.definition import AnalysisOverrides
from omnispeed.config import config_to_dict, load_config
from omnispeed.experiments import run_experiment

config = load_config(
    "examples/analysis/methods/qwen25_vl_representation_dynamics.yaml"
)
config.backbone.model_path = "/absolute/path/to/Qwen2.5-VL-3B-Instruct"
overrides = AnalysisOverrides(sample_limit=1)

plan = run_experiment(
    config, task="analyze", device="cuda:0",
    analysis_overrides=overrides, plan_only=True,
)
print(json.dumps(plan.to_dict(), ensure_ascii=False, indent=2))

# Execute the experiment; another call starts an independent experiment.
result = run_experiment(
    config, task="analyze", device="cuda:0", analysis_overrides=overrides,
)
report = result.to_dict()
if report["status"] == "failed":
    print(report["error"])
else:
    print(report["paths"]["run_dir"])

# run_experiment uses a configuration copy; generated run_id, paths, and overrides do not modify the input.
original_recipe = config_to_dict(config)
```

`run_experiment(config, task="eval")` and `run_experiment(config, task="train")`
run lmms-eval and ms-swift recipes respectively. Reuse configuration to reuse a recipe, not a closed
model runtime. Set environment variables before `load_config` if fields used by this task contain `${...}`.
Unused-task string placeholders may remain; evaluation, for example, does not require training data. Overall configuration types must still be valid.

### Output Directories and Overrides

Ordinary recipes may omit the entire `output` section. The default directory is
`runs/<experiment.name>/<run_id>/`; an omitted `run_id` generates a fresh identity on each run.
An explicit configuration `run_dir` or CLI `--output_dir` is the exact directory, without appending
`run_id`. Changing only `run_id` does not move an explicit directory.

Omitted `manifest_path` / `--manifest` defaults to this run's `run_dir/manifest.json`. For example,
`--output_dir /absolute/path/to/new_run` alone also determines the default Manifest location.
An explicit Manifest may live elsewhere, but an existing Manifest or nonempty run directory is rejected; old experiments are not overwritten.
Existing empty directories are allowed. Use a new directory after failure; simply rerun recipes using automatic directories.

Relative `run_dir` and explicit `manifest_path` resolve once against the caller's working directory; an external Manifest
is not joined to `run_dir` again. `ExperimentPaths` records `run_dir`, `effective_config`,
`result`, and `manifest` as absolute paths. Effective configuration also records actual absolute
`output.run_dir` and `output.manifest_path`. The caller's configuration object remains unchanged and reusable;
normalization neither moves an explicit directory nor appends a run ID.

Environment-variable directories in training scripts and timestamped directories in analysis wrappers remain explicit conventions.
Choose new directories through their variables or CLI arguments;
do not assume shared defaults append directories for them. `plan_only` checks conflicts without writing files;
an automatically generated plan identity is not automatically reused by the next real call.

Minimum artifacts for each real experiment:

| File | Purpose |
| --- | --- |
| `effective_config.json` | Written before execution; reloadable resolved configuration, actual task defaults, run identity, output paths, and analysis overrides |
| `result.json` | Written as `running` before execution and updated to `succeeded` or `failed`; unified paths, exit codes, task outputs, and errors |
| `manifest.json` or explicit Manifest | Experiment, compression, and validation records written after success; failure does not produce a successful Manifest |

A reused `effective_config.json` already contains an explicit identity and directory. Set new output locations
or clear those fields to return to automatic directories. Native backend results, analysis artifacts,
checkpoints, and logs retain their own formats and are located through result paths.

### Restore from a Run

`restore_config` reads `effective_config.json` and `result.json` from a run directory and returns configuration for
`run_experiment`. By default it selects the actual checkpoint output recorded in training results; it does not treat
an evaluation input model as training output or guess the latest checkpoint from directory names.

```python
from omnispeed.experiments import restore_config, run_experiment

config = restore_config("/absolute/path/to/training_run", task="eval")
config.eval.tasks = ["mmau_omnispeed_test_mini"]
config.eval.sample_limit = 1
result = run_experiment(config, task="eval")
```

CLI uses the same entry point: replace `--config` with `--from_run`; other task arguments remain overridable:

```bash
omnispeed eval --from_run /absolute/path/to/training_run \
  --tasks mmau_omnispeed_test_mini --sample_limit 1 --plan_only
omnispeed train --from_run /absolute/path/to/training_run --max_steps 4
```

Restoration clears the original `run_id`, run directory, Manifest path, and diagnostic output filenames without modifying
the source run. A new directory is generated by default; alternatively specify new `--output_dir` and `--manifest` paths.
If an interrupted run has an actual checkpoint that its result has not recorded, select it explicitly with
`--checkpoint /absolute/path/to/checkpoint`. In restoration mode, this selects a restoration artifact;
the entry point determines whether it represents model weights, an HTA module, or Swift resume. Training `--from_run` and
`--resume` cannot be used together.

| Artifact | Restoration behavior |
| --- | --- |
| Full Hugging Face weights directory | Requires `config.json` and actual weight files; every file referenced by a shard index must exist. Eval/Analysis load this model |
| Materialized layer-pruned checkpoint | Disable already-applied stages of the same name based on checkpoint `omnispeed_operations` or historical Operation export records; fail explicitly without evidence |
| HTA inside a full checkpoint | Keep original positions, module names, and architecture configuration, then load corresponding HTA weights from the checkpoint |
| Single HTA state-dict file | Select through explicit `checkpoint`; the original recipe must have exactly one enabled HTA stage and retains its backbone. The existing HTA loader validates tensors and shapes |
| Swift training checkpoint | Retain the initial model and compression structure; pass the actual checkpoint to `train.resume`. Native Swift restores weights, optimizer, scheduler, RNG, and other state |
| PEFT adapter | Can resume native Swift training; Eval/Analysis currently have no generic PEFT loading/merging entry point and require full merged weights |
| selected-parameter / final-norm diagnostic artifact | Explicitly rejected; it supports existing diagnostics, not a full model or native training state |

Training restoration requires native `trainer_state.json`; diagnostic `training_state.json` is not a substitute.
The restoration entry point explicitly uses `resume_only_model=false`, overriding old recipes' weights-only warm-start mode.
Thinker-only checkpoints lack Talker; Eval/Analysis restoration disables Talker automatically.

Omni dynamic token-compression generation enables KV Cache by default. Restored evaluation does not inherit training's cache-disabled default.
This generation path currently rejects explicit `use_cache=False`; direct training `forward` is unaffected.

`restore_config` only checks configuration and artifact structure. It does not load models, train, or revalidate historical
support claims; existing models and backends perform actual loading and execution. Original relative input paths remain unchanged;
when changing working directories, confirm that model, data, and external-module paths still resolve.

### Structured Results and Failures

The return value is `ExperimentResult`; `to_dict()` and final CLI output share the same structure:
`schema_version`, `task`, `status`, `run_id`, `paths`, `returncode`,
`native_returncode`, `output`, `error`. Plan status is `planned`, with plans in
`output.plan` / `output.versions`; analysis plans are in `output.definition`.
All three plans provide `output.effective_config` for checking CLI overrides, defaults, and expanded
compression identities; unused-task placeholders retain their original values.
`paths` contains `run_dir`, `effective_config`, `result`, and `manifest`.

Expected failures return `failed` with `error.type`, `error.stage`, and `error.message`. Check
`returncode`, not merely whether output files exist. Backend exit codes are preserved in `native_returncode`;
for example, native signal exit `-15` maps to public exit code `143`. Unexpected Python exceptions record failure when a result can be written,
then re-raise. Failures without a usable output location do not overwrite conflicting directories or guarantee a new result file.

CLI retains upstream logs, so stdout may contain logs and final JSON together. Scripts and agents tracking real
experiments should read `result.json`; plans have no result file, so use their returned contents directly.

### After Failure, Check Editable Fields First

| Result or error | Next step |
| --- | --- |
| Configuration/validation `error.stage` containing `${...}` and a field path | Fill the listed fields or set corresponding environment variables before loading YAML |
| Missing `eval.tasks` / `analysis.tasks` | Specify the current task name; training data does not replace evaluation tasks |
| Output directory conflict | Choose a new `--output_dir` or omit the explicit directory for an automatic separate run directory |
| Method, binding, or phase mismatch | Check expanded identities in the plan's effective configuration and query the mechanism's declarations |
| Backend execution failure | Read `native_returncode` and native run logs, then use [layered troubleshooting](3_troubleshoot_runtime.md) |

Scripts and agents can follow the same sequence: read plans, status, and errors, then modify configuration for a new experiment.
Planning does not execute models, and one successful run does not automatically promote formal method support.

## 3. Full Experiment Workflow

### Fix the Protocol

Before expanding samples, fix:

```text
checkpoint + revision
task + split + prompt/chat protocol
generation kwargs + seed
precision + cache + batch
sample set
compression definition
quality/profile output locations
```

Change only the compression definition and output identity between baseline and compressed. Do not change
checkpoint, prompt, batch, or generation parameters simultaneously and attribute the differences to compression.

### Configure Stages

An expanded generic v2 stage uses exact identities:

```text
algorithm -> variant -> binding
```

Placement, phase, target modalities, operation, and budget/schedule must match the binding.
Omit fields only when uniquely inferable from the registry. Explicitly select among multiple valid choices and check
resolution in effective configuration (`plugin` matches `algorithm`). See [Develop Compression Methods](2_dev_compression_method.md) for registration and execution.

Below is a stage fragment from an existing Segmentwise Top-K recipe; use the
[full example](../../examples/compression/qwen25_omni_audio_segmentwise_topk.yaml) for model, data, and task fields:

```yaml
pipeline:
  stages:
    - name: audio_segmentwise_topk
      algorithm: segmentwise_topk_audio
      variant: segmentwise_topk_audio.audio
      binding: segmentwise_topk_audio.audio.qwen25_omni
      placement: projector_level
      execution_phase: forward
      target_modalities: [audio]
      operation:
        type: keep
        target_site: audio_encoder_output_pre_projector
      schedule:
        keep_ratio: 0.25
```

Budgets and scoring parameters are method-specific; do not apply one method's layer-index or ratio rules to another.
For position exploration, first read [Compression Positions and Scoring Sources](../reference/compression_positions.md):
[Audio](../reference/compression_positions.md#audio),
[Image](../reference/compression_positions.md#image),
[Video](../reference/compression_positions.md#video) separately lists allowed boundaries, signal availability, and layout constraints.
Confirm actual positions in effective configuration and run records before comparing quality/cost; moving a position does not inherit the original position's evidence.

### Expand from Correctness to Quality and Efficiency

Start with a real-checkpoint single-sample run, then compare baseline/compressed on a small matched-protocol sample set;
after confirming the workflow, expand to full quality evaluation and profile separately. For training, see the [training guide](1_run_training.md).
After changing an algorithm, first complete [method validation](2_dev_compression_method.md#6-complete-research-iterations-with-sufficient-validation).

`--profile` collects efficiency data; `--debug` collects per-stage/per-layer statistics. Both can change synchronization, memory, and
latency. Do not enable both by default or treat debug runs as formal efficiency results.

### Compare Completed Runs

Use actual directories from each result's `paths.run_dir`:

```bash
omnispeed compare /absolute/path/to/baseline_run /absolute/path/to/compressed_run \
  --output reports/comparison.json
```

Python returns the same dictionary; write it to JSON if needed:

```python
from omnispeed.experiment_tools import compare_runs

comparison = compare_runs(
    "/absolute/path/to/baseline_run", "/absolute/path/to/compressed_run",
)
print(comparison["protocol"])
print(comparison["metrics"])
```

First inspect run statuses, exit codes, and missing artifacts in `left` and `right`, then inspect `protocol`:

| `protocol.matched` | Meaning |
| --- | --- |
| `true` | Checked protocol fields match and required records are present |
| `false` | Known differences exist; `differences` gives fields and both values; `missing` may still be nonempty |
| `null` | No known differences found, but required records are missing, so matching cannot be confirmed |

For example, if a server-synchronized source directory or installed package lacks project Git metadata, the Manifest does not record
source identity. `missing` then identifies `source_tree_hash` / `source_scope`; comparison still returns recorded
metrics but cannot confirm complete protocol matching. This differs from evaluation failure; inspect execution status and
comparison evidence separately. See [Manifest conventions](../platform/interface_spec.md) for source-recording scope.

`metrics` aligns raw values by `(task, split, metric)`. `absolute_delta` is right minus left;
`relative_delta` divides that difference by the left value. Missing metrics stay `null`, not zero; relative differences are not computed
when the left value is zero. Training metrics come from native training results. Analysis retains both sides' `analysis_records`
summaries, sample counts, and artifact paths without forcing different probe summaries into a unified quality metric.
`config_differences` separately lists effective-configuration differences, excluding output identity and other run-location fields.

These are numerical differences in records: a positive delta is not necessarily better, and matching protocols alone do not establish
a causal compression benefit. Interpret metric direction, sample scope, and experimental controls.

`audio_efficiency` currently compares only Qwen2.5-Omni baseline/compressed audio profile
records. Efficiency ratios require both sides to use `runtime_mode=profile` and pass the existing audio comparator's protocol, trace, sample-count,
and environment checks; insufficient evidence returns `status: unavailable` with reasons.
Do not extrapolate this to image/video speed. Comparison only reads existing artifacts; it does not rerun models.

### Multiple Stages

Multiple stages require explicit ordering/dependencies and continuous layout maintenance:

- Later stages use the previous stage's effective tokens/layout;
- Do not re-infer token budgets, positions, masks, placeholders, or caches from the original input;
- Multiple target streams require explicit coupling policy and alignment;
- Two independent single-modality stages are not a joint audio-video method.

A valid configuration combination does not establish real-model validation of that combination.

For method-specific multi-step positions, scoring dependencies, and DeepStack/cache handling, see
[Compression Positions and Scoring Sources](../reference/compression_positions.md). Before changing an application layer, confirm that
the step's original scoring source is available at the new boundary, retaining stage order and budget constraints.

## 4. Acceptance and Claim Boundaries

A compression experiment should separately answer at least:

| Question | Required evidence |
| --- | --- |
| Does the algorithm execute as defined? | Kernel/Strategy assertions and budget/layout records |
| Is it integrated into a real model? | Checkpoint runtime, target positions, and invariants |
| Does it preserve quality? | Full baseline/compressed metrics under the same protocol |
| Does it improve efficiency? | Separate profiling and resource statistics |
| Does it support training? | Backward, gradients, optimizer, checkpoint/reload |

Successful single-sample generation proves only a real execution-chain smoke test; one training step proves only the corresponding training unit. Paper defaults,
target-scale quality, and convergence still need independent experiments. Retain baseline/compressed
Manifests, native-framework results, and actual commands alongside results, not just the final comparison table.
