# Top-level Command Design

English | [简体中文](top_level_commands.zh.md)

> Type: Specification<br>
> Scope: `omnispeed` top-level routing, shared arguments, and command lifecycles<br>
> Current status: Active

This page defines user-facing top-level commands. Algorithm configuration, external-framework parameters, and individual analysis methods are not
repeated here; see the [Interface Specification](interface_spec.md),
[External Framework Integration](framework_integration.md), and
[Analysis Guide](../guides/1_run_analysis.md).

## 1. Command Set

There are three experiment commands and two experiment helpers:

| Command | Responsibility | Normal successful artifacts |
|---|---|---|
| `omnispeed analyze` | Run one or more analysis probes in a real sample loop | Analysis artifacts, `AnalysisRecord`, Manifest |
| `omnispeed eval` | Baseline/compressed evaluation through an active backend | Native results, metrics, Manifest |
| `omnispeed train` | Baseline/compressed training through an active backend | Native checkpoints, training logs, Manifest |
| `omnispeed discover` | Query actual declarations, mechanisms, and evidence | Capability JSON without model loading |
| `omnispeed compare` | Compare two recorded experiments | JSON of metric differences, missing items, protocol differences |

Top-level commands form a closed set. There are no separate `dry_run`, `validate_manifest`, or `infer`
commands. Add commands only after establishing a real, maintainable end-to-end lifecycle;
do not expose placeholders first.

Inspect current commands or live arguments with:

```bash
omnispeed --help
omnispeed analyze --help
omnispeed eval --help
omnispeed train --help
omnispeed discover --help
omnispeed compare --help
```

## 2. Routing and Shared Lifecycle

The top-level parser recognizes only the first positional argument and forwards the rest. Each command owns its own
parser; do not duplicate subcommand arguments in the root parser.

```text
argv
  -> top-level routing: analyze | eval | train
  -> subcommand parser
  -> load YAML
  -> apply explicit CLI overrides
  -> run_experiment: resolve effective configuration, validate definition, allocate independent outputs
  -> return a read-only plan, or record effective configuration/run status and execute
  -> record structured results; write Manifest after actual success
```

`discover` projects the same registry; `compare` reads existing artifacts. Neither creates experiments or loads
models; they reuse Python `discover_capabilities` and `compare_runs` respectively.

### 2.1 Configuration and Override Precedence

Highest to lowest:

1. Explicit CLI overrides for this invocation;
2. Corresponding YAML `analysis`, `eval`, or `train` sections;
3. Command-defined backend defaults.

CLI overrides apply before runnable-config checks, allowing current models, tasks, and paths to be filled or replaced.
Checks use merged effective configuration; unresolved environment variables still fail. CLI and Python
share `run_experiment`, which does not mutate input configuration.

After overrides, all three commands use the shared compression-definition validator. `compression_mode=compressed`
requires at least one enabled stage; `none`
does not activate configured stages.

### 2.2 Shared Arguments

| Argument | analyze | eval | train | Meaning |
|---|:---:|:---:|:---:|---|
| `--config PATH` | ✓ | ✓ | ✓ | Experiment YAML; mutually exclusive with `--from_run` |
| `--from_run PATH` | ✓ | ✓ | ✓ | Build a separate experiment from a prior effective configuration and actual checkpoint |
| `--log_level LEVEL` | ✓ | ✓ | ✓ | Platform logging interface, distinct from upstream verbosity |
| `--compression_mode none\|compressed` | ✓ | ✓ | ✓ | Override compression mode for this run |
| `--output_dir PATH` | ✓ | ✓ | ✓ | Override `output.run_dir` |
| `--manifest PATH` | ✓ | ✓ | ✓ | Override `output.manifest_path` |
| `--run_id ID` | ✓ | ✓ | ✓ | Override `experiment.run_id` |
| `--plan_only` | ✓ | ✓ | ✓ | Read-only resolution/planning without writing run files |
| `--tasks a,b` | ✓ | ✓ | — | Override task list |
| `--sample_limit N` | ✓ | ✓ | — | Limit samples, mainly for smoke tests |
| `--device DEVICE` | ✓ | ✓ | — | Device override for analysis/eval |
| `--runtime_batch_size N` | ✓ | ✓ | — | Batch size per analysis/eval worker |

Training devices, distributed strategies, and framework-specific arguments remain owned by train backends and `train.args`, not duplicated
in top-level `train`.

With `--from_run`, `--checkpoint` selects the restoration artifact; if omitted, use the checkpoint recorded in source training
results. Restoration rebuilds original positions by artifact type, avoiding repeated materialized pruning; Swift still restores
full training state. See [Run Compression Experiments](../guides/1_run_compression_experiment.md) for artifacts/limits.

## 3. Execution Modes

All three commands offer real execution and read-only planning:

| Mode | Argument | Load model/data | Launch upstream task | Write Manifest |
|---|---|:---:|:---:|:---:|
| Real execution | No control argument | Yes | Yes | After success |
| Launch plan | `--plan_only` | No | No | No |

Both load full configuration, apply CLI overrides, and validate effective compression
definitions. `eval/train --plan_only` emits argv, environment, cwd, versions, and expected artifacts in
`output.plan` and `output.versions`; `analyze --plan_only` emits
`output.definition`. Plans create no directories and do not prove model forward/training success. To check installed frameworks/plugins alone, use
`python scripts/diagnostics/validate_framework_integrations.py`, without a separate command mode.

`eval --dry_run` is currently a legacy alias of `eval --plan_only`, not a top-level command. New scripts and documentation
must use `--plan_only`.

## 4. `analyze`

### 4.1 Responsibilities

`analyze` reuses lmms-eval sample iteration and backbone semantic bindings, registering probes inside models
and cleaning hooks after collection. It owns no independent data loop or schema-only bypass.

```text
effective config
  -> AnalysisDefinition
  -> load backbone runtime
  -> lmms-eval sample loop
  -> Probe observe/intervene
  -> artifacts + AnalysisRecord
  -> Manifest
```

### 4.2 Argument Groups

| Group | Arguments | Description |
|---|---|---|
| Model and phase | `--checkpoint`, `--phase` | Override checkpoint; record `pre_compression` or `post_compression` |
| Probe selection | `--probe NAME` | Repeatable; override enabled YAML probes |
| Common probe overrides | `--layers`, `--metrics`, `--save_raw` | Temporary layer/metric/raw-artifact overrides |
| Method-specific overrides | `--token_groups`, `--collect_points`, `--operations`, `--target_token_types`, `--attn_edges` | Apply only to probes declaring field support |

Comma-separated arguments normalize during definition resolution. If no selected probe supports an override,
fail explicitly rather than silently ignore it. Full configurations and per-method scripts are in
the [Analysis Guide](../guides/1_run_analysis.md).

Minimal example:

```bash
omnispeed analyze \
  --config examples/analysis/qwen25_vl_analysis_matrix.yaml \
  --probe representation_dynamics \
  --sample_limit 1
```

## 5. `eval`

### 5.1 Responsibilities

`eval` defaults to `lmms_eval`. The platform owns effective configuration, plugin specs, native-command
construction, launch, result location, and Manifests. lmms-eval owns task loops, sharding, metric aggregation,
and standard result files.

### 5.2 Argument Groups

| Group | Arguments | Description |
|---|---|---|
| Backend and model | `--backend`, `--checkpoint` | Backend defaults to `eval.backend`, then `lmms_eval` |
| Result semantics | `--target baseline\|compressed` | Infer from effective compression mode if omitted |
| Generation | `--generation_max_new_tokens`, `--use_cache` / `--no-use_cache`, `--temperature`, `--top_p` | Override corresponding `eval.generation` fields |
| Distributed | `--num_processes`, `--distributed_launcher`, `--main_process_port` | Single-node multiprocess data parallelism; `accelerate` or `torchrun` |
| Runtime observation | `--runtime_mode`, `--profile`, `--debug` | Mutually exclusive; latter two are mode shortcuts |
| Control mode | `--plan_only` | Emit launch plan without evaluation |

`runtime_batch_size` is per worker. With `num_processes > 1`, do not fix every
worker to `--device cuda:0`. See
[External Framework Integration](framework_integration.md) for full native CLI/ownership details.

Launch-plan example:

```bash
export QWEN25_OMNI_MODEL_PATH=/path/to/Qwen2.5-Omni-3B
omnispeed eval \
  --config configs/eval/lmms_eval/qwen25_omni_img.yaml \
  --plan_only
```

## 6. `train`

### 6.1 Responsibilities

`train` defaults to `ms_swift`, also allowing other active catalog backends declaring a train
interface. The platform owns effective configuration, compression definitions, command construction, process state, artifact location,
and Manifests. Upstream backends own Trainers, optimizers, data pipelines, distributed training, and checkpoint
saving.

### 6.2 Argument Groups

| Group | Arguments | Description |
|---|---|---|
| Backend and input | `--backend`, `--checkpoint`, `--resume` | Select backend, initial training checkpoint, or restored state |
| Smoke and artifacts | `--max_steps`, `--artifact_format transformers` | Temporary step limit and reloadable compressed-artifact format |
| Runtime observation | `--runtime_mode`, `--profile`, `--debug` | Mutually exclusive |
| Control mode | `--plan_only` | Emit launch plan without training |

Other training-framework parameters belong in `train.args`; do not add a platform CLI option for every upstream flag.

ImageLLM compression training checks method, backbone, phase, and actual mechanism constraints before backend launch.
Historical `train_step_verified` evidence describes validated scope; missing evidence does not block valid research runs.
`python -m scripts.train.render_imagellm_config` generates three-backbone eval recipes for 24 methods and
Swift train recipes for 23. SGL lacks forward Bindings; D2Pruner is outside validated recipes,
so neither gets generated training configurations.

Launch-plan example:

```bash
export QWEN25_OMNI_MODEL_PATH=/path/to/Qwen2.5-Omni-3B
export OMNISPEED_TRAIN_DATASET=/path/to/train_audio.jsonl
export OMNISPEED_TRAIN_RUN_DIR=/path/to/output
omnispeed train \
  --config configs/train/qwen2_5_omni/train_aud_sft.yaml \
  --plan_only
```

A static ImageLLM entry-point example is
`configs/train/imagellm/qwen25_vl_tome_train_step.yaml`.

## 7. Outputs, Errors, and Exit Status

- All three commands end with a unified JSON envelope containing `status`, `run_id`, `paths`,
  `returncode`, `native_returncode`, `output`, and `error`. Native subprocess logs still connect directly to
  stdout/stderr; programs/agents should read `result.json`, not parse all stdout as one JSON object.
- Argument, runnable-config, and definition errors fail before expensive work.
- `0` means the requested command mode completed successfully. Missing dependencies or recognized configuration/integration errors use
  nonzero statuses; native eval/train failures retain corresponding shell-return-code semantics.

Callers must check process exit status and expected artifacts, not match log text for success.

Run directories, `result.json` states, and Manifest-writing conditions are centralized in
the [artifact contract](interface_spec.md#48-metadata-trace-and-manifest). For full examples, see
[Run Compression Experiments](../guides/1_run_compression_experiment.md).

## 8. Discovery and Comparison

```bash
omnispeed discover --backbone qwen25_omni --modality audio
omnispeed compare runs/baseline/run-1 runs/compressed/run-2 --output comparison.json
```

Compression queries show executor availability and `validation` summaries by default; `--details` shows positions, configuration,
and raw `support`. Unrecorded validation is not failed, and executors do not guarantee real-model success. `--extension`
accepts repeated explicit registration entry points. Comparison reuses native metrics and existing audio-efficiency protocol checks; missing metrics are not
zero and protocol differences are listed separately. Both return 0 on success; recognized input/artifact errors return 2 with
structured errors. `compare --output` additionally writes the same result to the specified file.

## 9. Evolution Rules

Adding/changing top-level commands requires all of:

1. A real lifecycle, not a schema display or placeholder;
2. Shared effective-configuration/definition validation for experiments and the same registry/artifacts for helpers;
3. Stable cross-backend CLI arguments only; framework-specific options remain in `*.args`;
4. Explicit normal/plan applicability, without overlapping switches;
5. Synchronized specification, `--help`, argument tests, and at least one real or contract entry-point test;
6. On removal, delete dispatcher entries, modules, tests, examples, and active documentation references together.

The [Interface Specification](interface_spec.md) remains authoritative for
command lifecycle data objects and activation rules.
