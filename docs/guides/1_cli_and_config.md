# CLI and Configuration

English | [简体中文](1_cli_and_config.zh.md)

This guide covers arguments and configuration rules for `analyze`, `eval`, `train`, `discover`, and `compare`.

It focuses on commands, parameter ownership, and override rules. Before your first run, complete
[installation](installation.md), then follow the [main compression workflow](1_run_compression_experiment.md#complete-one-main-workflow-first)
to choose a recipe, inspect its plan, and read results. Run all commands from the repository root.

## 1. Top-level Commands

The platform provides three experiment commands and two query commands:

- `omnispeed analyze`: observe or intervene in model internals; see `examples/analysis/` and the [guide](1_run_analysis.md).
- `omnispeed eval`: evaluate; see `examples/eval/` and the [guide](1_run_evaluation.md).
- `omnispeed train`: train; see `examples/train/` and the [guide](1_run_training.md).
- `omnispeed discover`: query capability declarations, bindings, and recorded validation evidence.
- `omnispeed compare`: read two run directories and compare metrics and recorded protocols.


Note:
- `examples/` holds introductory and minimal execution entry points.
- `configs/` holds the project's current full evaluation and training configurations.
- Compression configurations attach to Analysis, Evaluation, or Training runs. See [Compression Experiments](1_run_compression_experiment.md) for baseline/compressed protocols.
- Run `--help` for detailed top-level command arguments.

## 2. Command Form

The three experiment commands share one form. `discover` and `compare` do not require `--config`; see [Capability Queries and Result Comparison](#6-capability-queries-and-result-comparison):

```bash
omnispeed <analyze|eval|train> --config /path/to/config.yaml [CLI overrides]
```

To restore from an actual checkpoint of an existing run, replace `--config` with `--from_run /path/to/run`.
They are mutually exclusive. Restoration still supports the original command's task, device, and output overrides and creates a separate new experiment.
See [Restore from a Run](1_run_compression_experiment.md#restore-from-a-run) for usage and artifact boundaries.

For complete CLI / Python examples, see the [minimal working loop](1_run_compression_experiment.md#2-minimal-working-loop);
for single-sample inference and analysis, see [Runtime Examples](1_runtime_examples.md).

## 3. Parameter Configuration

Do not maintain the same value in multiple places. Assign ownership by lifecycle:

| Location | Suitable contents | Examples |
| --- | --- | --- |
| YAML | Reusable, reproducible experiment protocols | Backbone, task, Probe, generation, train args, compression stages |
| CLI | Overrides for this run only | Checkpoint, sample limit, GPU, process count, max steps, output path |
| Environment variables | Machine- or scheduler-specific values | Local model/data paths, run root, `CUDA_VISIBLE_DEVICES` |
| Shell wrapper | Repeated launch conventions | Configuration paths, environment defaults, common CLI arguments |

Resolved precedence is: `project defaults < YAML < explicit CLI overrides`.



Environment variables usually substitute `${...}` in YAML first or are converted into CLI arguments by wrappers. Do not write machine-specific absolute
paths back into long-lived configurations.

Read a YAML configuration in this order:

1. `experiment`: name, run ID, and seed;
2. `backbone`: model family, checkpoint, or model ID;
3. `analysis`, `eval`, or `train`: task protocol for this command;
4. `pipeline.stages`: required only for compressed runs;
5. `data`: training data or data identity the platform can reliably record;
6. `output`: new run directory and Manifest path.

Note:
- See the [configuration field reference](../reference/config.md) for meanings, defaults, and CLI equivalents.
- Start from existing configurations in `examples/` and `configs/`.
- To add or change a compression stage, use [Develop Compression Methods](2_dev_compression_method.md) rather than inferring fields from this guide.

## 4. Common CLI Overrides

`analyze`, `eval`, and `train` all require `--config` or `--from_run` and support:

| Argument | Purpose |
| --- | --- |
| `--run_id` | Change run identity |
| `--output_dir` | Change the artifact directory |
| `--manifest` | Change the Manifest path |
| `--compression_mode` | Select `none` or `compressed` |
| `--log_level` | Change platform logging level |

`--output_dir` specifies the exact directory without appending a run ID. When `output.run_dir` is omitted,
the default is `runs/<experiment.name>/<run_id>/`. Relative output paths resolve against the launch working directory;
result `paths` and effective-configuration output paths are recorded as absolute paths. `--manifest` also resolves once against the launch directory
and may be outside the run directory; it defaults to this run's `run_dir/manifest.json`.
Existing nonempty run directories or existing Manifests are rejected.

Common command-specific overrides:

| Purpose | Analysis | Evaluation | Training |
| --- | --- | --- | --- |
| Change input model | `--checkpoint` | `--checkpoint` | `--checkpoint` |
| Resume training state | — | — | `--resume` |
| Reduce minimal-run cost | `--sample_limit` | `--sample_limit` | `--max_steps` |
| Select tasks or methods | `--tasks`, `--probe` | `--tasks` | Set in YAML |
| Select devices or multiple GPUs | `--device` | `--device`, `--num_processes` | Controlled by launcher and visible devices |


## 5. Checks Before and After Launch

All three experiment commands can inspect a plan first:

```bash
omnispeed eval --config /path/to/eval.yaml --plan_only
omnispeed train --config /path/to/train.yaml --plan_only
omnispeed analyze --config /path/to/analysis.yaml --plan_only
```

`--plan_only` checks configuration and output locations without creating files or loading models. Evaluation and Training
return native argv, environment, working directory, dependency versions, and expected artifacts; Analysis returns the resolved analysis definition.
A plan is not evidence that the real execution chain works. Analysis can then perform a minimal real run using one sample, one probe, and one layer.


Execution steps, artifacts, and failure handling are collected in the [main workflow](1_run_compression_experiment.md#complete-one-main-workflow-first),
[structured results and failures](1_run_compression_experiment.md#structured-results-and-failures), and
[acceptance and claim boundaries](1_run_compression_experiment.md#4-acceptance-and-claim-boundaries).
See [Restore from a Run](1_run_compression_experiment.md#restore-from-a-run) for restoration rules, and
[Runtime Troubleshooting](3_troubleshoot_runtime.md) when valid configurations fail during execution.

## 6. Capability Queries and Result Comparison

### Query Capabilities

```bash
omnispeed discover --backbone qwen25_omni --modality audio --phase generate
omnispeed discover --kind analysis
```

`discover` outputs JSON without loading or instantiating models or constructing compression executors. Available filters:

| Argument | Meaning |
| --- | --- |
| `--kind` | `compressor` (default), `backbone`, `analysis`, `integration` |
| `--name` | Exact capability name; the algorithm name for compressor queries |
| `--method` | `token_compression`, `operation_compression`, `quantization` |
| `--variant` | Exact variant name |
| `--binding` | Exact binding name |
| `--backbone` | Target backbone name |
| `--modality` | `text`, `image`, `video`, `audio`, `scene_3d` |
| `--phase` | `prepare`, `forward`, `generate` |
| `--extension` | Explicit `package.module:register` entry point; repeatable |
| `--details` | Full JSON including parameter defaults, internal status, and evidence sources |

`--method` through `--extension` apply only to `--kind compressor`. For example, after integrating a research module,
query its declarations with `--extension my_research.methods:register`; registration affects only
this query, not the global catalog. `--method quantization` currently returns no implemented bindings.

By default, compression queries return target modalities, `executor_available`, and `validation` for each binding/phase.
`executor_available` means an executor is integrated, not that the model can run in the current environment. `validation`
lists registered checks by target modality: `passed` (passing records), `failed` (failure records),
`not_recorded` (no registered records), and `passed_and_failed` (both passing and failure records).
`kernel` denotes algorithm-kernel checks, `cpu_contract` CPU contracts, and `real_checkpoint` real-model
checks. Training-step, backward, restoration, quality, and efficiency checks are listed separately and are not interchangeable. Empty `validation`
means no exact SupportUnit is registered, not that execution is impossible. Unrecorded is not failed; a test file is not a passing result.

Add `--details` for full JSON; Python `discover_capabilities()` returns the same full view.
Python queries accept identically named filters such as `name`, `method`, `variant`, and `binding`; register extensions through
`extensions=["my_research.methods:register"]`, affecting only this query.
Detailed `support.missing_evidence` lists passing records needed to promote internal support status, not failures;
`evidence` retains dates and sources. Training filtering still follows registered training evidence.
Research bindings without evidence remain discoverable; one inference pass does not establish training or checkpoint reload. See [Choose Capabilities and Experiment Questions](1_run_compression_experiment.md#1-choose-capabilities-and-experiment-questions) for details and Python examples.

Qwen3-VL Attention/FFN replacements are registered through `prepare` bindings; query their actual
executors and support evidence:

```bash
omnispeed discover --backbone qwen3_vl --method operation_compression --phase prepare
```

These algorithms appear in `items`. `catalog_only` lists only catalog entries that have not entered the compression Algorithm registry;
it does not invent variants, phases, or support evidence.

### Compare Run Directories

```bash
omnispeed compare /absolute/path/to/baseline_run /absolute/path/to/compressed_run
omnispeed compare /absolute/path/to/baseline_run /absolute/path/to/compressed_run \
  --output reports/comparison.json
```

Both positional arguments are run directories. The command reads `result.json`, Manifests, and effective-configuration snapshots;
it also supports historical directories containing only the default `manifest.json`. Results are JSON; `--output` additionally
writes a specified JSON file without rerunning experiments.

`metrics` aligns values by task, split, and metric; `protocol` reports known differences and missing evidence.
Interpret differences alongside run status and `protocol.matched`; see
[Compare Completed Runs](1_run_compression_experiment.md#compare-completed-runs). Expected input or file errors
produce `status: failed`, an error type and message, and exit code `2`. Successful comparison means only that
records were compared, not that both experiments succeeded or their protocols match.
