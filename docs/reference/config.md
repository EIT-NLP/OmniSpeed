# Configuration Reference

English | [简体中文](config.zh.md)

YAML under `examples/` provides minimal runnable examples, not every optional parameter. Below are annotated
Analysis, Evaluation, Training, and compression-stage configurations. Copy only
sections needed by the current task.

The platform expands `${NAME}` environment variables before parsing YAML. Unknown public fields fail. Before launch, check
`experiment.name`, `backbone.name`, and model/data sources for the task. Unused tasks, disabled stages,
and compression recipes unused by baselines may retain placeholders; consumed fields cannot contain unresolved variables.

Code-block labels describe actual command requirements:

- `Required`: the command cannot start without it.
- `Conditionally required`: required under the stated condition.
- `Optional`: may be omitted; platform defaults are stated in comments where available.
- `Inferable`: registry declarations uniquely fill a single-binding stage; multiple valid choices require explicit selection.

`backbone.config`, `analysis.probes[*]`, `eval.generation`, `eval.args`,
`train.args` and compression-stage subconfiguration are interpreted by the selected Backbone, Probe, backend, or plugin;
the selected implementation determines which nested fields are required.

## Analysis

`analysis` selects tasks, sample scope, and probes. Probe-owned parameters belong under the corresponding
`probes` entry.

```yaml
experiment:                              # Required: basic information for all runs
  name: my_analysis                      # Required: experiment name
  # run_id: analysis-001                 # Optional: each experiment generates a new ID by default
  seed: 42                               # Optional, default 42: random seed

backbone:                                # Required: model and loading options
  name: qwen25_vl                        # Required: registered Backbone name
  model_id: Qwen/Qwen2.5-VL-3B-Instruct # Conditionally required: provide this or model_path
  # model_path: /path/to/model           # Optional: local weights; takes precedence over model_id
  model_revision: revision-or-commit     # Optional: repository revision or commit
  trust_remote_code: false               # Optional, unset by default: allow remote model code
  config:                                # Optional, default {}: loading arguments passed to this Backbone
    torch_dtype: bfloat16                # Optional: model computation dtype
    attn_implementation: eager           # Optional: Attention implementation

pipeline:                                # Optional: omission configures no compression stages
  stages: []                             # Optional, default []: leave empty for baseline

analysis:                                # Required: Analysis tasks and Probes
  backend: lmms_eval                     # Optional, default lmms_eval: sample input backend
  compression_mode: none                 # Optional, default none: none or compressed
  phase: pre_compression                 # Optional, default pre_compression: result phase
  tasks: [mme]                           # Required: nonempty lmms-eval task list
  runtime_batch_size: 1                  # Optional, default 1: samples per forward pass
  sample_limit: 1                        # Optional, unlimited by default: positive integer
  probes:                                # Required: at least one enabled Probe
    - name: representation_dynamics      # Conditionally required: provide name or method
      enabled: true                      # Optional, default true: execute this Probe
      layers: [0]                        # Optional, default all: layer-number list or all
      metrics: [cosine]                  # Optional, default [cosine]: output metrics
      token_groups: [system, text, vision] # Optional: defaults to system, text, vision
      save_raw: false                    # Optional, default false: save per-sample results

output:                                  # Optional: omission allocates an independent run directory
  run_dir: ${RUN_DIR}                    # Optional: exact run directory; must be empty or new
  manifest_path: ${RUN_DIR}/manifest.json # Optional: defaults to run_dir/manifest.json
```

There is no universal complete set of `probes[*]` subfields. See
[Run Analysis](../guides/1_run_analysis.md) for current configurations and results.

## Evaluation

Evaluation selects only lmms-eval tasks and run protocols in platform configuration. Task YAML still owns dataset paths, splits,
prompts, sample conversion, and metrics.

```yaml
experiment:                              # Required: basic information for all runs
  name: my_eval                          # Required: experiment name
  # run_id: eval-001                     # Optional: each experiment generates a new ID by default
  seed: 42                               # Optional, default 42: passed to lmms-eval

backbone:                                # Required: model and loading options
  name: qwen25_omni                      # Required: registered Backbone name
  model_path: ${MODEL_PATH}              # Conditionally required: provide this or model_id
  # model_id: Qwen/Qwen2.5-Omni-3B       # Optional: model repository ID; model_path takes precedence
  # model_revision: revision-or-commit   # Optional: repository revision or commit
  trust_remote_code: false               # Optional, unset by default: allow remote model code
  config:                                # Optional, default {}: loading arguments passed to this Backbone
    torch_dtype: bfloat16                # Optional: model computation dtype
    attn_implementation: flash_attention_2 # Optional: Attention implementation
    enable_talker: false                 # Optional: load Qwen2.5-Omni Talker

pipeline:                                # Optional: may be omitted for baseline
  stages: []                             # Conditionally required: at least one stage when compressed

eval:                                    # Required: Evaluation tasks and execution protocol
  backend: lmms_eval                     # Optional, default lmms_eval: evaluation backend
  compression_mode: none                 # Optional, default none: none or compressed
  target: baseline                       # Optional: inferred from compression_mode by default
  tasks: [mme]                           # Required: nonempty lmms-eval task list
  runtime_batch_size: 1                  # Optional, default 1: batch size per worker
  sample_limit: 10                       # Optional, unlimited by default: maximum evaluated samples
  # checkpoint_path: /path/to/model      # Optional: overrides backbone.model_path/model_id
  num_processes: 1                       # Optional, default 1: local worker count
  distributed_launcher: accelerate      # Optional, default accelerate: or torchrun
  # main_process_port: 29601             # Optional: multiprocessing rendezvous port
  runtime_mode: default                  # Optional, default default: or profile, debug
  generation:                            # Optional, default {}: generation protocol for this run
    max_new_tokens: 128                  # Optional: maximum generated tokens
    use_cache: true                      # Optional: use generation KV cache
    temperature: 0.0                    # Optional: sampling temperature; 0 means greedy generation
    top_p: 1.0                           # Optional: nucleus sampling threshold
  args:                                  # Optional, default {}: additional lmms-eval arguments
    log_samples: true                    # Optional: save per-sample outputs
    verbosity: INFO                      # Optional: lmms-eval log level

output:                                  # Optional: omission allocates an independent run directory
  run_dir: ${RUN_DIR}                    # Optional: exact evaluation output directory
  manifest_path: ${RUN_DIR}/manifest.json # Optional: defaults to run_dir/manifest.json
```

See [Run Evaluation](../guides/1_run_evaluation.md) for execution and multi-GPU constraints.

## Training

`train` stores platform-owned entry fields; specific SFT, LoRA, batch, optimizer, and save policies
belong in `train.args`, interpreted by the training backend.

`experiment.seed` passes to ms-swift by default; explicit `train.args.seed` overrides it,
and `--seed` in `train.args.native_argv` has final precedence. Actual launch arguments are recorded in result
backend `argv`. This does not override method-local seeds or restored checkpoint RNG state.

```yaml
experiment:                              # Required: basic information for all runs
  name: my_train                         # Required: experiment name
  # run_id: train-001                    # Optional: each experiment generates a new ID by default
  seed: 42                               # Optional, default 42: random seed

backbone:                                # Required: model and loading options
  name: qwen25_omni                      # Required: registered Backbone name
  model_path: ${MODEL_PATH}              # Conditionally required: provide this or model_id
  # model_id: Qwen/Qwen2.5-Omni-3B       # Optional: model repository ID; model_path takes precedence
  # model_revision: revision-or-commit   # Optional: repository revision or commit
  trust_remote_code: false               # Optional, unset by default: allow remote model code
  config: {}                             # Optional, default {}: loading arguments passed to this Backbone

pipeline:                                # Optional: may be omitted for ordinary training
  stages: []                             # Conditionally required: at least one stage when compressed

train:                                   # Required: Training backend and arguments
  backend: ms_swift                      # Optional, default ms_swift: training backend
  compression_mode: none                 # Optional, default none: none or compressed
  runtime_mode: default                  # Optional, default default: or profile, debug
  # checkpoint_in: /path/to/model        # Optional: CLI --checkpoint writes this field with highest priority
  # resume: /path/to/checkpoint          # Optional: restore Trainer state, not the input model
  max_steps: 1                           # Optional: maximum training steps; usually 1 for minimal validation
  args:                                  # Optional, default {}: fields below are passed to ms-swift
    datasets: ['${DATASET_PATH}']        # Conditionally required: provide this or data.dataset_id
    trainable_branch: thinker            # Optional: restrict trainable model branches
    enable_audio_output: false           # Optional: train Qwen2.5-Omni audio output
    torch_dtype: bfloat16                # Optional: training computation dtype
    tuner_type: lora                     # Optional: fine-tuning method
    per_device_train_batch_size: 1       # Optional: training batch size per device
    gradient_accumulation_steps: 1       # Optional: gradient accumulation steps
    learning_rate: 0.0001                # Optional: learning rate
    lora_rank: 4                         # Optional: LoRA rank
    lora_alpha: 8                        # Optional: LoRA scaling factor
    target_modules: [all-linear]         # Optional: modules adapted by LoRA

data:                                    # Conditionally required: used when train.args specifies no data
  dataset_id: '${DATASET_PATH}'          # Conditionally required: dataset ID or local data path
  # dataset_commit: revision-or-commit   # Optional: dataset revision or commit
  sample_split: train                    # Optional: data split recorded in Manifest

output:                                  # Optional: omission allocates an independent run directory
  run_dir: ${RUN_DIR}                    # Optional: exact experiment directory; native backend may create subdirectories
  manifest_path: ${RUN_DIR}/manifest.json # Optional: defaults to run_dir/manifest.json
```

`train.args.datasets` is the data actually read by ms-swift; `data` records traceable identity.
Full configurations are in `configs/train/`; see
[Run Training](../guides/1_run_training.md) for execution.

## Compression stage

Compression is not a fourth standalone configuration type. Add the following `pipeline` to Analysis, Evaluation,
or Training and set that command's `compression_mode` to `compressed`.

Below is a Qwen2.5-Omni Segmentwise Top-K stage. Single-binding requests supply enough identity through `algorithm`,
`variant`, or `binding` to uniquely select an implementation; the registry fills remaining identity, modality, and type fields.
Select explicitly when phases/positions are ambiguous. Explicit values must match declarations.
`binding` and `bindings` are mutually exclusive. Compound stages do not use single-binding inference and require complete identities.

```yaml
pipeline:
  extensions: []                         # Optional: list of package.module:register entry points
  stages:                               # At least one enabled stage when compressed
    - name: audio_segmentwise_topk       # Required: unique within the pipeline
      algorithm: segmentwise_topk_audio  # This example specifies algorithm; variant and binding are uniquely inferred
      execution_phase: forward          # This example explicitly selects forward; generate is also supported
      enabled: true                     # Optional, default true
      placement: projector_level        # Inferable: input/encoder/projector/llm_level
      target_modalities: [audio]        # Inferable: must match variant
      operation:
        type: keep                      # This method accepts only keep
        target_site: audio_encoder_output_pre_projector
      criterion:
        score_source: encoder_last_layer_attention # Default scoring source
      schedule:
        keep_ratio: 0.25                # Default 0.25
      config: {}                        # Optional: other method parameters
      depends_on: []                    # Optional: names of prerequisite stages
      token_roles: [observation]        # Optional, default []

      # The following fields are inferred in this example; explicit values must match registration:
      # variant: segmentwise_topk_audio.audio
      # binding: segmentwise_topk_audio.audio.qwen25_omni
      # plugin: segmentwise_topk_audio   # Matches algorithm
      # method: token_compression       # Or operation_compression; quantization is not runnable yet
      # object_family: tensor_slot      # Corresponds to method
      # conditioning_modalities: []
      # preserved_modalities: [image, text, video]
      # coupling_policy: independent
      # media_alignment: temporal
      # object_subtype: audio_encoder_output_pre_projector # Optional: refine the compression object

      # The following mappings are optional, default {}; methods define their semantics:
      # activation_scope: {}
      # quantization: {}
      # calibration: {}
```

Compound `bindings` is a list with `binding` (registered name),
`target_modalities` (if supplied, matches declarations), `depends_on` (default `[]`), `order` (default `0`,
unique across bindings), and `config` (default `{}`). See
[Develop Compression Methods](../guides/2_dev_compression_method.md) for actual multitarget integration.

Algorithms interpret mappings such as `operation`, `criterion`, `schedule`, and `config`; there is no complete
cross-algorithm nested-field set. For new methods/bindings, read
[Develop Compression Methods](../guides/2_dev_compression_method.md); public stage constraints are in
the [Config rules](../platform/interface_spec.md#8-config-rules).

Position exploration reuses the same stage without a method-specific configuration layer. Applicable fields follow; methods and backbones jointly
validate sites, scoring sources, and step counts. See [Compression Positions](compression_positions.md) for usage.

| Field | Meaning |
| --- | --- |
| `operation.target_site` | Actual application location, e.g. before/after projection, full-layer output, or after Attention residual and before FFN; site names do not permit crossing incompatible phases |
| `operation.layers` | Zero-based application layers: increasing, nonnegative, unique integers; scoring layers/budgets retain original method fields |
| `operation.layer_edge` | Full-layer sites default to `after`; explicit use requires `layers`. `before k` normalizes to previous-layer output; `before 0` means first-layer input. Intra-layer sites reject this field |
| `operation.targets.<target_id>` | Set step positions by existing compound target names while retaining other steps/dependencies; single-target methods allow root shorthand |

Without position overrides, original recipes remain unchanged. Equivalent physical boundaries execute only once. Manifests record
actual positions and scoring sources while retaining historical references; moved exploratory configurations do not inherit standard-recipe exact validation.
Module replacement, structural layer removal, and KV operations keep their module targets/lifecycles rather than substituting token boundaries.

Methods configure applicable scoring, selection, grouping, aggregation, transformation, or operation decisions through
`operation.rules.<rule_name>`. Each uses `{callable: 'package.module:function', params: {...}}`; omission retains
the original rule. Qwen3 module replacement uses `factory`. Legacy `criterion.scorer` and
`operation.selector/grouper/aggregator` normalize to the same entry; duplicate names fail.
Rules and positions configure independently; methods need not share identical interfaces. Rule-changing experiments retain historical references but not
exact original-recipe evidence. Names, backbones, and function contracts are in the
[rule catalog](../../examples/compression_rules/methods.md); configuration examples are in
[Custom Compression Rules](../../examples/compression_rules/README.md).

Three-backbone comparison parameters belong in stage `config`; they do not automatically accept historical methods'
`operation.rules` or arbitrary target sites. Token training/evaluation uses `forward`/`generate`;
Operations use `prepare` for both, describing installation timing without restricting runtime decision counts. Runnable
DOP-V recipes and calibration fields are in [comparison-method notes](../support/image/comparison_methods.md).

## Experiment Outputs and Research Extensions

CLI and `run_experiment(config, task=...)` share output-identity allocation. The entire `output` section is optional;
default directory is `runs/<experiment.name>/<run_id>/`. Explicit `run_dir` is exact and does not append
a run ID. Nonempty directories or existing Manifests fail. Omitted `manifest_path` uses
`run_dir/manifest.json`. `plan_only` checks locations without creating files.

Relative `run_dir` and explicit `manifest_path` resolve once against the caller's working directory; external Manifests
are not joined to `run_dir`. Execution uses a configuration copy, recording absolute paths in `output.run_dir`,
`output.manifest_path`, and result `paths.run_dir`, `effective_config`, `result`,
and `manifest`, while caller configuration remains unchanged. Explicit paths keep their actual location,
without run IDs appended by normalization.

Before real execution, save reloadable `effective_config.json` and `result.json` status.
The snapshot retains the full recipe. With current-command `compression_mode: none`, Manifest stages are empty;
unused recipes are not resolved after baseline completion. Compressed stages/positions come from definitions resolved before execution.
Update structured results on completion; only success writes a Manifest. See
[Run Compression Experiments](../guides/1_run_compression_experiment.md) for CLI/Python fields and examples.

Restore saved training artifacts with `restore_config(run_dir, task=..., checkpoint=None)`
or replace CLI `--config` with `--from_run`. Returned configuration preserves recipes, resets identity/outputs,
and distinguishes full weights, materialized Operations, HTA, and native training state. See
[Restore from a Run](../guides/1_run_compression_experiment.md#restore-from-a-run).

`pipeline.extensions` lists explicit registration entry points, e.g. `[my_research.methods:register]`.
Each function receives this experiment's independent registry; both parent and native workers must import the module.
Extensions neither modify global catalog nor require another runtime mode. Research methods without formal SupportUnits
may run when actual contracts are satisfied. See
the [research extension guide](../guides/2_dev_compression_method.md#4-register-your-method) for code and limits.

Query the same extension with `omnispeed discover --extension my_research.methods:register`
or `discover_capabilities(extensions=["my_research.methods:register"])` without loading
models. `discover`, `compare`, and Python counterparts add no configuration sections; see
[Capability Queries and Result Comparison](../guides/1_cli_and_config.md#6-capability-queries-and-result-comparison).

## Environment Variables and CLI Arguments

- `${NAME}` expands before YAML parsing; fields consumed by the task cannot retain undefined variables.
- `--run_id`, `--output_dir`, and `--manifest` modify `experiment.run_id`,
  `output.run_dir`, and `output.manifest_path` respectively.
- `analyze --checkpoint` changes `backbone.model_path`.
- `eval --checkpoint` changes `eval.checkpoint_path`.
- `train --checkpoint` changes `train.checkpoint_in`; `--resume` restores Trainer state only.
- Analysis/Evaluation `--tasks` and `--sample_limit` affect only this run;
  Training uses `--max_steps` for a temporary step limit.

CLI overrides merge into base configuration before runnable-config checks. CLI can supply
model, task, or output paths, but final configuration must satisfy execution requirements. See
[CLI and Configuration](../guides/1_cli_and_config.md) for commands and precedence.

## Fields Not to Use Currently

Although loaders still accept `backbone.source_path`, `train.script_path`, and `train.args_path`,
active runtimes/backends do not read them. New configurations should use `model_path`,
`model_id`, and `train.args`.
