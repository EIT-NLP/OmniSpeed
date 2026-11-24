# Mechanistic Analysis across Backbones: Execution and Interpretation

English | [简体中文](1_run_analysis.zh.md)

This guide covers selecting active Analysis Probes, running analysis, and reading results.

It is intended for users preparing analysis experiments and answers:

1. Which probe fits the research question;
2. How to run single-method examples or a full matrix;
3. How to read result files;
4. Where to start when understanding or extending the implementation.

For a first run, read Sections 2–6 in order; for implementation details, go directly to Section 7.

## 1. Scope of `analyze`

`omnispeed analyze` observes or intervenes in model internals using real lmms-eval samples and writes
analysis artifacts and `AnalysisRecord`. It does not reimplement datasets, compute
full benchmark accuracy, automatically generate pruning configurations, train models, or overwrite checkpoints.

Multiple probes share one model, lmms-eval sample iterator, and `AnalysisSample`. Thus a full
matrix traverses the dataset only once, although interventions, layered collection, and Taylor may still require extra forward or
backward.

Currently active scope:

| Backbone argument | Model family | Minimal validation checkpoint |
| --- | --- | --- |
| `llava_onevision` | LLaVA-OneVision | `lmms-lab/llava-onevision-qwen2-0.5b-ov` |
| `qwen25_vl` | Qwen2.5-VL | `Qwen/Qwen2.5-VL-3B-Instruct` |
| `qwen25_omni` | Qwen2.5-Omni (Thinker/LLM audio tokens) | `Qwen/Qwen2.5-Omni-3B` |
| `qwen3_vl` | Qwen3-VL | `Qwen/Qwen3-VL-2B-Instruct` |

For actual model revisions, use
[`examples/analysis/methods/`](../../examples/analysis/README.md) and the four
`*_analysis_matrix.yaml` files rather than maintaining a duplicate version table here. Qwen2.5-Omni's
seven probes observe only audio tokens already inserted into the Thinker/LLM prompt; they do not enter the Audio
Encoder, Talker, or Token2Wav. HardConcrete gates, LoRA recovery, compression training, and speed
optimization are also outside the analysis runtime.

## 2. Quick Start

Prepare the environment using the [installation guide](installation.md). Run all commands from the repository root;
they require real models and lmms-eval datasets specified by the recipes. The first run may download or cache data.

### 2.1 Run a Lightweight Probe

```bash
MODEL_PATH=/absolute/path/to/Qwen2.5-VL-3B-Instruct \
CUDA_VISIBLE_DEVICES=0 \
bash scripts/analysis/run_analysis_method.sh representation_dynamics
```

`MODEL_PATH` is optional; when omitted, the YAML-pinned Hugging Face model and revision are used. Alternatively,
use `QWEN25_VL_MODEL_PATH`. Single-method examples fix `sample_limit: 1` and `layers: [0]`
to validate configuration, model bindings, and artifact structure first.

Default outputs are located at:

```text
outputs/analysis/methods/<backbone>/representation_dynamics/<timestamp>/
├── manifest.json
└── analysis/
    └── representation_dynamics/
        └── representation_dynamics.aggregate.json
```

Judge this minimal run by more than its process exit code. Confirm that a checkpoint and real sample were actually loaded,
the probe produced a nonempty `AnalysisRecord`, Manifest invariants passed, and no samples were skipped.
Configuration checks and external-framework diagnostics do not replace this execution evidence.

### 2.2 Run the Full Matrix

```bash
MODEL_PATH=/absolute/path/to/Qwen2.5-VL-3B-Instruct \
bash scripts/analysis/run_analysis_matrix.sh qwen25_vl
```

Select individual methods with `--probe NAME`; for the Qwen audio matrix, use:

```bash
MODEL_PATH=/absolute/path/to/Qwen2.5-Omni-3B \
bash scripts/analysis/run_analysis_matrix.sh qwen25_omni
```

The matrix script supports `llava_onevision`, `qwen25_vl`, `qwen25_omni`, and `qwen3_vl`.
It only selects YAML, sets the device, and creates a new output directory; execution still uses the unified
`omnispeed analyze` CLI.

## 3. Choose a Method

Choose one probe for your research question rather than running everything immediately. Costs below are relative at equal layer
and sample counts.

| Research question | Recommended probe | Type | Main extra execution | Relative cost |
| --- | --- | --- | --- | --- |
| How much does each layer change target-modality/text representations? | `representation_dynamics` | Observation | Residual-hook forward | Low |
| At which layer does the model begin forming its final answer? | `prediction_dynamics` | Observation | Logit-lens forward | Low |
| Which heads directly route attention to target-modality tokens? | `attention_flow` | Observation | Layer-batched Attention forwards | Medium–high |
| What do Attention/FFN write into the residual stream? | `residual_stream_decomposition` | Observation + intervention | Observation plus update deletion | Medium–high |
| What happens when a Layer, Attention, FFN, or modality edge is removed? | `layer_importance` | Intervention | Baseline plus each intervention | High |
| When does target-modality information enter, and when can interaction stop? | `late_injection_early_exit` | Intervention | Baseline plus each threshold | High |
| Which Paths, Heads, Neurons, Sublayers, and Layers matter to loss? | `hierarchical_taylor` | Gradient + intervention | Forward/backward plus causal controls | Highest |

Start with `representation_dynamics` and `prediction_dynamics`, then use
`attention_flow` to locate candidate layers or heads, followed by intervention methods and finally
`hierarchical_taylor` for fine-grained ranking and causal cross-validation. Observational metrics describe what happened;
large Attention mass or residual norms do not automatically imply causal importance.

## 4. Configuration and CLI

Do not guess fields from an empty file. Qwen2.5-VL and Qwen2.5-Omni each have seven single-method configurations indexed in
[`examples/analysis/methods/`](../../examples/analysis/README.md), which also documents the full matrices for four backbones.
For a Qwen audio single-method run, set
`ANALYSIS_BACKBONE=qwen25_omni`.

### 4.1 Common `analysis` Fields

| Field | Meaning | Suggested starting point |
| --- | --- | --- |
| `tasks` | lmms-eval task names | Start with one small task |
| `sample_limit` | Sample limit passed to the analysis backend | `1`, then expand after checking |
| `runtime_batch_size` | lmms-eval runtime batch | Currently `1` |
| `compression_mode` | Analyze the original or compressed model | `none` for baseline |
| `phase` | Phase recorded in `AnalysisRecord` | `pre_compression` for baseline |
| `probes` | Probes opened in the same data loop | Enable only one initially |

Section 5 and corresponding YAML files describe probe-specific fields.

### 4.2 Common CLI Overrides

Launch scripts forward subsequent arguments unchanged to `omnispeed analyze`:

```bash
bash scripts/analysis/run_analysis_matrix.sh qwen3_vl \
  --probe prediction_dynamics \
  --layers 0,8,16 \
  --tasks mme \
  --sample_limit 4 \
  --save_raw
```

| Argument | Effect |
| --- | --- |
| `--probe NAME` | Select a probe from the matrix; repeatable |
| `--layers all` or `--layers 0,8,16` | Override layers for selected probes |
| `--tasks a,b` | Override lmms-eval tasks |
| `--sample_limit N` | Override sample count |
| `--metrics a,b` | Override metrics for selected probes |
| `--save_raw` | Also save per-sample results |
| `--checkpoint PATH` | Override model path; scripts also support `MODEL_PATH` |

## 5. Seven Probes

### 5.1 `representation_dynamics`

Measures how each layer's Attention and FFN change residual representations for different token groups. It collects
`before_attn`, `attn_only`, `after_attn`, `ffn_only`, and `after_ffn`, then computes:

- `attn_res`: residuals before and after Attention;
- `attn_pure`: input residual versus pure Attention update;
- `ffn_res`: residuals before and after FFN;
- `ffn_pure`: post-Attention residual versus pure FFN update;
- `full_layer_res`: full-layer input versus output.

Read `payload.layers` and `payload.task_aggregates`. Cosine closer to 1 indicates more similar directions;
lower values indicate larger directional changes, but alone do not establish performance contributions.

- Configuration: [`qwen25_vl_representation_dynamics.yaml`](../../examples/analysis/methods/qwen25_vl_representation_dynamics.yaml)
- Script: `bash scripts/analysis/run_analysis_method.sh representation_dynamics`
- Artifact: `representation_dynamics.aggregate.json`
- Code: [`representation_dynamics.py`](../../omnispeed/analysis/probes/representation_dynamics.py), [`representation.py`](../../omnispeed/analysis/common/representation.py)

### 5.2 `prediction_dynamics`

Identifies when intermediate layers form a first-answer-token distribution close to the final layer. Selected hidden states pass
through the model's native final norm and LM head before comparison with final output; this is not a full free-generation trajectory.

- Lower `js` and `kl_final_to_layer` mean closer layer/final distributions;
- `top1_matches_final` closer to 1 means more stable layer top-1 predictions;
- Lower `rank_of_final_top1` means the final answer candidate ranks highly earlier.

- Configuration: [`qwen25_vl_prediction_dynamics.yaml`](../../examples/analysis/methods/qwen25_vl_prediction_dynamics.yaml)
- Script: `bash scripts/analysis/run_analysis_method.sh prediction_dynamics`
- Artifact: `prediction_dynamics.aggregate.json`
- Code: [`prediction_dynamics.py`](../../omnispeed/analysis/probes/prediction_dynamics.py), [`prediction.py`](../../omnispeed/analysis/common/prediction.py)

### 5.3 `attention_flow`

Measures direct Attention mass routed from one query group to one key group for each head and layer. Visual configurations
use `system`, `text`, and `vision`; Qwen audio uses `system`, `text`, and
`audio`. Common metrics include same-modality, text-to-modality, and decision-to-modality mass and conditional entropy. It does not perform
cross-layer rollout or interpret Attention weights directly as causal importance.

Read `payload.layers.<layer>.heads`, layer means, and `mass_conservation`. This method requires
`attn_implementation: eager`; larger `layer_batch_size` reduces forward counts
but increases peak GPU memory.

- Configuration: [`qwen25_vl_attention_flow.yaml`](../../examples/analysis/methods/qwen25_vl_attention_flow.yaml)
- Script: `bash scripts/analysis/run_analysis_method.sh attention_flow`
- Artifact: `attention_flow.aggregate.json`
- Code: [`attention_flow.py`](../../omnispeed/analysis/probes/attention_flow.py), [`common/attention_flow.py`](../../omnispeed/analysis/common/attention_flow.py)

### 5.4 `residual_stream_decomposition`

Observes Attention/FFN residual updates and tests how deleting them changes answer distributions.
`payload.residual_stats` reports norm, ratio, and cosine; `payload.causal` reports KL, JS, and top-1 changes after zeroing
selected Attention or FFN updates. Larger `update_norm` only
means a larger write and does not replace an actual deletion result.

Main fields are `layers`, `causal_layers`, `causal_operations`, `token_groups`,
`metrics`, `ranking_metric`, and `collect_residual_stats`.

- Configuration: [`qwen25_vl_residual_stream_decomposition.yaml`](../../examples/analysis/methods/qwen25_vl_residual_stream_decomposition.yaml)
- Script: `bash scripts/analysis/run_analysis_method.sh residual_stream_decomposition`
- Artifact: `residual_stream_decomposition.aggregate.json`
- Code: [`residual_stream_decomposition.py`](../../omnispeed/analysis/probes/residual_stream_decomposition.py), [`residual.py`](../../omnispeed/analysis/common/residual.py)

### 5.5 `layer_importance`

Compares output-distribution changes after removing a Layer, Attention, FFN, or specified cross-modal Attention edges.
`operations` supports `layer`, `layer_strict`, `attn`, and `ffn`; `attn_edges` uses
target-to-source notation, e.g. `t2v` means text queries to visual keys. Qwen audio uses
`a2a`, `a2t`, `t2a`, and `t2t`. Attention interventions only
remove edges already visible under the causal mask, never exposing future tokens; when no edge can be safely removed,
the result is marked unavailable.

Read `payload.layers` and `payload.task_rank_aggregation`. Higher KL/JS usually indicates
a stronger intervention effect; lower `changed_prob_on_base_top1` indicates a stronger effect.

- Configuration: [`qwen25_vl_layer_importance.yaml`](../../examples/analysis/methods/qwen25_vl_layer_importance.yaml)
- Script: `bash scripts/analysis/run_analysis_method.sh layer_importance`
- Artifact: `layer_importance.aggregate.json`
- Code: [`layer_importance.py`](../../omnispeed/analysis/probes/layer_importance.py), [`interventions.py`](../../omnispeed/analysis/common/interventions.py)

### 5.6 `late_injection_early_exit`

Studies the layer where target-modality/text interaction must begin and how long it remains useful. Visual
backbones use `target_modality: image`; Qwen audio uses `audio`:

- `early_exit(k)` keeps cross-modal interactions in layers `0..k` and blocks bidirectional cross-modal edges after `k`;
- `late_injection(k)` blocks cross-modal edges before `k`, reinjects baseline
  target-modality states at layer `k`, then restores subsequent interactions.

Compare every threshold with an unintervened baseline. Read `payload.early_exit`,
`payload.late_injection`, and `payload.task_rank_aggregation`; a low-impact threshold does not establish
a generalizable safe-pruning conclusion.

- Configuration: [`qwen25_vl_late_injection_early_exit.yaml`](../../examples/analysis/methods/qwen25_vl_late_injection_early_exit.yaml)
- Script: `bash scripts/analysis/run_analysis_method.sh late_injection_early_exit`
- Artifact: `late_injection_early_exit.aggregate.json`
- Code: [`late_injection_early_exit.py`](../../omnispeed/analysis/probes/late_injection_early_exit.py), [`interventions.py`](../../omnispeed/analysis/common/interventions.py)

### 5.7 `hierarchical_taylor`

Builds a unified importance view for Paths, Heads, FFN Neurons, Attention/FFN
Sublayers, and Whole Layers under the same teacher-forced loss. For component contribution `z` and loss gradient `g`:

```text
normalized_score     = mean(abs(g * z))
direct_removal_score = abs(sum(g * z))
```

`normalized_score` ranks across samples and tasks; `direct_removal_score` approximates loss change from
removing an entire component. They are not interchangeable. `causal_validation` selects components at the same granularity and compares
teacher-forced native loss deltas with equal-sized, disjoint random controls fixed by seed.

This method requires reference answers, teacher-forced backward, eager Attention, and semantic projection
handles. Main artifacts are `hierarchical_taylor.task_scores.json` and
`hierarchical_taylor.task_ranks.json`; raw hierarchical structures are written only with `save_raw: true`.

- Configuration: [`qwen25_vl_hierarchical_taylor.yaml`](../../examples/analysis/methods/qwen25_vl_hierarchical_taylor.yaml)
- Script: `bash scripts/analysis/run_analysis_method.sh hierarchical_taylor`
- Code: [`hierarchical_taylor.py`](../../omnispeed/analysis/probes/hierarchical_taylor.py), [`taylor.py`](../../omnispeed/analysis/common/taylor.py), [`taylor_validation.py`](../../omnispeed/analysis/common/taylor_validation.py)

## 6. Read the Outputs

Except for Taylor, each probe writes one `*.aggregate.json` by default, plus
`*.raw.json` when `save_raw: true`. The shared envelope contains `schema_version`, `artifact_kind`, `probe`,
`phase`, `backbone`, `metadata`, and `payload`.

Recommended inspection order:

1. Open `manifest.json` and confirm that `analysis_records` count matches the selected probe count;
2. Check `summary.successful_samples`, `summary.skipped_samples`, and
   `artifact_paths`;
3. Confirm `metadata`, `payload.binding_evidence`, configured layers, and token groups in the aggregate;
4. Read `payload.layers`, `payload.causal`, or Taylor scores/ranks;
5. Use `task_rank_aggregation` across tasks rather than mixing raw values with different task scales;
6. Resolve skipped-sample reasons before interpreting only the remaining finite values.

`save_raw: false` does not mean missing evidence. Aggregates still retain sample counts, task aggregates, configuration,
bindings, skip reasons, and quality checks. Enable raw output for per-sample diagnostics only; Taylor FFN vectors
can produce particularly large files.

## 7. Implementation Guide

For extending probes or tracing calls, see [Develop Analysis Methods](2_dev_analysis_method.md#source-entry-points);
for model integration, see [Develop Backbones](2_dev_backbone.md#analysis-and-compression).

Qwen2.5-Omni preferentially reads the effective post-compression token layout exposed by the runtime. Projector/Encoder
compression uses the final Thinker input layout; LLM token compression groups by the selected decoder layer's entry layout,
so probes do not interpret compressed hidden states using pre-compression audio spans. Structural compression
uses rewritten consecutive layer indices.

## 8. Common Questions

| Symptom | Action |
| --- | --- |
| Configuration fails before model loading | Check probe names, backbone scope, tasks, layer indices, and overrides against the error. |
| `does not declare support for backbone` | Only the four listed backbones are supported; complete semantic binding and real validation rather than only changing configuration names. |
| `requires exact eager attention weights` | Set `attn_implementation: eager` for Attention Flow or Taylor; FlashAttention/SDPA do not provide the required full exact matrix. |
| Output directory already exists | Use the shared script to create a new directory or specify new `--output_dir` and `--manifest` paths together. |
| Insufficient GPU memory | Run probes separately, reduce `layers`, keep both batch sizes at `1`, and reduce visual tokens. `sample_limit` mainly affects total time rather than single-sample peak memory. |
| Skipped samples | Read the reasons first; common causes include missing reference answers, token layouts, Attention weights, or semantic handles. |
| Taylor has no usable loss | The task must supply reference answers through `doc_to_target` and use `teacher_forced_answer_cross_entropy_v1`. |

Do not reuse an old Manifest or nonempty `run_dir/analysis` after failure. After changing model weights, save new
Manifests, binding evidence, and analysis results rather than reusing previous validation conclusions.
