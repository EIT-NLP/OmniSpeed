# OmniSpeed Interface Specification

English | [简体中文](interface_spec.zh.md)

> Type: Specification
> Current status: Active
> Languages: Chinese and English

This page defines current code contracts, command lifecycles, validation rules, and activation criteria. See [Top-level Commands](top_level_commands.md) for CLI, `../guides/2_dev_compression_method.md` for research integration, [Audio Execution Families](../reference/audio_execution_families.md) for existing Qwen2.5-Omni methods, `core_concepts.md` for concepts, and `configs/` for complete configurations.

## 1. Scope and Status Labels

### 1.1 Scope

This specification covers configuration, method contracts, lifecycles, and backbone boundaries, not method counts or active-name lists.
Query current capabilities with `omnispeed discover`; for paper classification versus exact support, see
[Compression Support](../support/README.md#query-implementations-and-evidence). Historical Phase 1a scope remains in archived designs
and does not determine current implementation status.

### 1.2 Status Labels

Catalog `CapabilityStatus` has only three values:

| Label | Meaning |
|---|---|
| `active` | Implemented, appropriately validated, included in active registry |
| `target` | Awaiting activation; executable scope depends on capability kind and execution contracts |
| `future` | Reserved future direction |

Exact `SupportUnit` `SupportStatus` and evidence separately express compression support. `declared` belongs
to this support system, not Catalog.

Backbone, Analysis, and backend runtime registries accept only `active`. Global compression `target`
does not imply non-executable: admission depends on algorithm schema, Binding, phase, model structure, and
conflicts. Experiments retain historical evidence. `active` does not validate arbitrary models, positions, or training modes.

- Algorithm/Variant/Binding describe algorithms, modalities, and mechanisms; SupportUnits describe validation scope.
- Dynamic Tokens use `forward` or `generate`; distinguish prefill from incremental decode within generation, with decision scope declared by methods. Static structural Operations rewrite during `prepare`. See [terminology](core_concepts.md#structural-positions-and-generation-phases) for structure versus phases.
- Definitions, plan-only, and CPU contracts do not replace real-checkpoint, restoration, or quality evidence.

## 2. Module Boundaries

| Module | May contain | Must not contain |
|---|---|---|
| `core` | Cross-backbone state/action/plan/manifest/invariant | Concrete model loading, algorithms |
| `backbones` | Facade, profile, processor/model/state/legalizer/runner | Generic compression algorithms |
| `compressors` | Native compression algorithms/selectors | External-framework calls |
| `pipeline` | Plan execution, legalization, operation application, traces | Algorithm scoring |
| `analysis` | Probes, hooks, artifacts | Duplicate independent data loops |
| `integrations` | lmms-eval/training-framework wrappers | Reusable compression algorithms |
| `export` | Checkpoint/operation artifacts | Training/evaluation workflows |
| `runtime` | Processor/model loading, devices, resources | Compression scoring and backend task loops |

Do not put algorithms in `third_party`, temporary wrappers, or shell scripts.

## 3. Command Lifecycles

`configs/` holds complete runnable eval/train configurations, without template directories or YAML composition. Runnable analysis lives in `examples/analysis/`; compression-contract examples in `examples/compression/`. Real analyze/train/eval entry points first call `validate_runnable_config()`, rejecting missing essentials or unresolved environment variables.

### 3.1 Shared Definition Validation

There is no standalone compression dry-run. `analyze`, `eval`, and `train` call `resolve_compression_definition()` after CLI overrides
and before backend entry; runtime activation applies the same validation to direct
calls. Checks cover:

1. Backbone and command-backend capabilities;
2. Runtime batch limits;
3. Enabled stages, unique names, and cross-method invariants;
4. Method descriptors and compressor schemas;
5. v2 Algorithm/Variant/Binding contracts, phases, dependencies, conflicts, and associated exact SupportUnit evidence.

Definition validation calls no model forward, planner, legalizer, or operation applier, so cannot alone
establish runnable pipelines. To inspect launch plans, use real `analyze`/`eval`/`train`
`--plan_only`, which still uses the same validator first.

### 3.2 Shared Experiment Entry Point

CLI and Python both call `omnispeed.experiments.run_experiment()`:

```text
configuration copy + explicit overrides
  -> validate configuration and definition
  -> allocate run identity and paths
  -> plan_only returns a plan, or write effective_config/result and execute the task
  -> collect native artifacts, results, and compression run records
  -> write success Manifest, or record structured failure
```

Analysis obtains samples through lmms-eval, installs compression/probes on its BackboneRuntime,
saves artifacts after `forward/generate`, and releases probes/resources on success or failure.
Eval constructs native lmms-eval plans and model plugins attach compression to actual requests. Train constructs Swift plans;
ModelLoader installs structural operations/dynamic executors before optimizer creation.

Native backends produce checkpoints, training logs, and effective arguments; the platform records returned paths. Successful execution, one-step
backward, save/restore, and convergence are distinct evidence. See
[Run Compression Experiments](../guides/1_run_compression_experiment.md) for Python results, directories, and failures.

## 4. Core Data Models

### 4.1 `TokenSpan`

```python
@dataclass(frozen=True)
class TokenSpan:
    sample_index: int
    start: int
    end: int
    modality: Literal["text", "image", "video", "audio", "scene_3d"]
    role: Literal["instruction", "observation", "answer"]
    source: str | None = None
    media_unit: str | None = None
    time_span: tuple[float, float] | None = None
    encoder_origin: str | None = None
    alignment_group: str | None = None
```

`start` is inclusive, `end` exclusive. `modality_token_spans` is the sole canonical span field. Qwen2.5-Omni produces image/video/audio spans; Qwen3-VL produces image/video spans, permitting disjoint spans per modality with video-timestamp alignment. `scene_3d` remains reserved.

### 4.2 `ForwardState`

Stable field groups:

| Group | Fields |
|---|---|
| token carrier | `input_ids`, `inputs_embeds` |
| derived token fields | `attention_mask`, `position_ids`, `labels` |
| image | `pixel_values`, `image_grid_thw` |
| video | `video_pixel_values`, `video_grid_thw`, `video_second_per_grid` |
| audio | `audio_values`, `audio_attention_mask`, `audio_feature_lengths` |
| provider-native | `native_model_inputs` |
| normalized metadata | `token_type_mask`, `modality_token_spans`, `modality_metadata` |
| runtime | `hidden_states`, `sample_ids`, `stage_history` |

Constraints:

- StateBuilder creates state;
- Compressors read state only;
- Legalizers return new state without in-place mutation;
- Only the executing compression path's owner writes `stage_history`: generic token pipelines record their execution, Qwen2.5-Omni Binding controllers record v2 stages. Integrations cannot bypass executors to write it;
- Backbone-specific position/grid rules do not belong in generic core.

### 4.3 Runtime, Outputs, and Traces

A command lifecycle owns `BackboneRuntime`, containing model, processor, device, and dtype; facades hold no heavyweight runtime objects.

```python
@dataclass
class TextGenerationOutput:
    token_ids: Any
    text: list[str]

@dataclass
class SpeechGenerationOutput:
    waveform: Any
    sample_rate: int
    speaker: str | None = None
    codec_token_ids: Any | None = None

@dataclass
class GenerationResult:
    text: TextGenerationOutput | None = None
    speech: SpeechGenerationOutput | None = None
    traces: TraceArtifacts | None = None
    sample_ids: list[str | int] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
```

Generic text logits/hidden states/attentions/KV cache are retained through hooks only on explicit `TraceRequest`. Qwen2.5-Omni additionally exposes `thinker_reply_part`, Talker intermediates, and Token2Wav input traces. Composite `generate()` defaults to full text sequence or `(text sequence, waveform)`; Talker codecs cannot masquerade as default model returns. Qwen3-VL returns only text, with empty speech.

Validated Transformers 4.57.3 has no public Qwen2.5-Omni composite text/speech streaming-return contract. The platform records `streaming_supported=false` without simulating streaming. Omni speech output batch size is 1; Qwen3-VL full-result streaming is not active either.

### 4.4 `TokenAction`

```python
@dataclass
class TokenAction:
    op: Literal["keep", "drop", "merge", "pool", "reorder", "reweight"]
    target_indices: Tensor
    merge_groups: Tensor | None = None
    weights: Tensor | None = None
    metadata: dict[str, Any] = field(default_factory=dict)
```

Retentive token compressors should currently produce `op="keep"` for unified legalizer application.

### 4.5 `LegalizationPolicy`

Stable policies:

- position: `compact`, `preserve_absolute`, `m_rope_rebuild`, `backbone_default`;
- mask: `rebuild_from_tokens`, `preserve`, `backbone_default`;
- label: `rebuild_ignore_index`, `preserve`, `backbone_default`;
- coordinate: `preserve`, `drop_removed`, `backbone_default`.

Qwen legalizers and backbone-specific invariants own Qwen2.5-Omni M-RoPE layouts.

### 4.6 `OperationAction`

Minimal retained semantics:

- operation: `skip`, `mask`, `prune`, `replace`;
- target: layer, attention, FFN, head, channel, expert, module, projector;
- apply mode: runtime gate, static mask, structural rewrite;
- semantic `module_path`;
- route: `v2v`, `v2t`, `t2v`, `t2t`.

The following are two early reference OperationAction/applier subsets, not all Operation bindings.
The first removes complete Qwen2.5-Omni Thinker LLM layers:

```text
op=prune
target_kind=layer
target_scope=llm
apply_mode=structural_rewrite
shape_effect=remove_module
requires_checkpoint_export=true
```

The prepare-time Qwen `OperationApplier` executes this subset. SPADE structural checkpoints, hash
Manifests, reload, and generation after reload have [historical evidence](../support/audio/status.md#llm-level-lifecycle-smoke-tests);
see [GPU smoke test source](../../tests/integration/test_qwen25_omni_llm_level_compression_gpu_smoke.py) for checks.
Scope is recorded explicit/precomputed layer selection and whole-layer removal, not automatic selection, head/FFN pruning, or Talker.

The second performs shape-preserving Qwen3-VL LLM Attention/FFN replacement:

```text
op=replace
target_kind=attention | ffn
target_scope=llm
apply_mode=structural_rewrite
shape_effect=preserve_io_shape
requires_checkpoint_export=false
```

Attention plugins activate `attn_linear_attention`, `attn_cnn`, `attn_identity`, `attn_lolcats_linear_window`, `attn_nha`, and `attn_sparse_window`; FFN plugins activate `ffn_low_rank`, `ffn_identity`, and `ffn_two_layer_mlp`. YAML installs them at `llm.layer[n].attn` or `llm.layer[n].ffn` after original checkpoint loading. Session removal restores original modules; reload must reapply configuration, without separate replacement-checkpoint export.

These replacements are `.shared_llm`; other paths include Qwen2.5-VL/Qwen3-VL `.image_llm`
[modality-split compilation/save/restore](../support/image/modality_split.md), two-backbone
[MWOP masks](../support/image/mwop_fixed_mask.md), and [three-backbone comparison methods](../support/image/comparison_methods.md).
Each uses its own Binding with exact units `declared`. Specific mask/gate/skip implementations
do not establish a generic OperationAction executor for arbitrary targets/combinations or Talker.
`OperationAction`, `OperationApplyResult`, and `OperationExportRecord` are re-exported from stable top-level `omnispeed.core`; fuller route/composition helpers remain explicit-module imports.

### 4.7 `CompressionPlan`

`CompressionPlan` is the handoff contract between reference plugins and generic token pipelines.
Real methods may instead attach through Binding executors without implementing this interface first (Section 7).

```python
@dataclass
class CompressionPlan:
    stage_name: str
    placement: Literal["input_level", "encoder_level", "projector_level", "llm_level"]
    execution_phase: Literal["prepare", "forward", "generate"]
    modalities: set[str]
    token_roles: set[str]
    method: Literal["token_compression", "operation_compression", "quantization"]
    object_family: Literal["tensor_slot", "module_unit", "weight", "weight_activation"]
    object_subtype: str | None
    token_actions: list[TokenAction]
    legalization_policy: LegalizationPolicy | None
    operation_actions: list[OperationAction]
```

`quantization` is a reserved method marker without executable methods, outside current stable interfaces.

### 4.8 Metadata, Trace, and Manifest

`StageMetadata` records changed indices/spans, stats, and artifacts. Token traces record at least:

- sample id;
- Stage and placement;
- original/kept token count;
- affected spans;
- changed indices.

A successful Manifest snapshots this experiment's results. Schema v2 retains singular
`compressor_name/config` serialization projections for existing callers; these do not select Qwen runtimes. The main
`compression_stages: list[CompressionStageRecord]` records per-stage identities,
SupportUnit evidence, layout summaries, and `per_stage_stats`. The structure already supports multiple
stages, but combination correctness still requires interaction evidence, not merely existing fields.

Python/CLI share `run_experiment()` and one directory/artifact contract:

- Omitted output paths generate `runs/<experiment.name>/<run_id>/` per run; explicit `output.run_dir`
  is exact without appending run IDs. Nonempty directories/existing Manifests are rejected to avoid overwriting artifacts.
- Omitted Manifest paths use `run_dir/manifest.json`.
- Before execution, analyze/eval/train write `effective_config.json` and `result.json` with
  `running`; success writes the final Manifest then sets result status to `succeeded`.
- Failed experiments with prepared directories retain structured errors without a successful Manifest.
- `plan_only=True` writes no run files. Python returns `ExperimentResult`; CLI protocol is in
  [Outputs, Errors, and Exit Status](top_level_commands.md#7-outputs-errors-and-exit-status).

`run_experiment` passes its pre-execution resolved `CompressionDefinition` to Manifest construction, reusing
effective Bindings and algorithm configuration. Baselines omit unexecuted stages; snapshots still retain full recipes.
Standalone `build_run_manifest(config)` retains recipe-projection behavior. For an actual command, pass its
`compression_definition` to avoid recording another task's enabled recipes as execution.

## 5. Invariant

### 5.1 Generic Invariants

`ForwardStateInvariant` checks:

- Basic batch/sequence-carrier consistency;
- Label alignment;
- Canonical span samples, order, boundaries, overlaps;
- NaNs in available tensors.

Generic invariants must not assume all `position_ids` are ordinary `[B, L]`. Backbone-specific invariants check Qwen M-RoPE and similar layouts; affected paths cannot activate before these checks exist.

### 5.2 Operation invariant

Generic invariants check action IDs, semantic module paths, acyclic dependencies, width-coupled modules, and export signatures. Qwen appliers also check actual layer counts, config updates, parameter changes, and exports; these structural checks do not replace reload and generate/backward validation.

### 5.3 Errors

| Error | Purpose |
|---|---|
| `ConfigError` | Invalid configuration/overrides |
| `RegistryError` | Inactive capabilities or invalid factories |
| `InvariantError` | Failed state/plan invariants |
| `ManifestValidationError` | Incomplete/invalid Manifest |
| `BackendIntegrationError` | External-framework failure |
| `NotActivatedError` | Unimplemented reserved/target capability |

Unimplemented capabilities must fail, never silently skip.

## 6. Backbone Interfaces

### 6.1 Capability Profile

Profiles declare at least:

- name, family, code origin, source ref, loader strategy;
- image/video/audio support;
- output modality;
- position system;
- Processor output keys and required state fields;
- Span strategy and projector boundary;
- Analysis/eval runtime batch limits.

Query actual backbones/capabilities through `omnispeed discover`; validation scope is in
[Capabilities and Validation](../README.md#capabilities-and-validation). Early integration milestone numbers do not denote runtime support.

### 6.2 Component Protocols

```python
@dataclass
class BackboneRuntime:
    model: Any
    processor: Any
    model_path_or_id: str | None = None
    revision: str | None = None
    device: Any | None = None
    dtype: Any | None = None
    metadata: dict[str, Any] = field(default_factory=dict)

@dataclass
class ProcessedBatch:
    model_inputs: dict[str, Any]
    sample_ids: list[str | int]
    prompt_lengths: list[int]
    metadata: dict[str, Any] = field(default_factory=dict)

class ProcessorAdapter(Protocol):
    def capabilities(self) -> BackboneCapabilities: ...
    def load_processor(self, model_path_or_id: str, *, revision=None, **kwargs) -> Any: ...
    def prepare_inputs(self, processor, raw_sample, *, phase: str, **kwargs) -> ProcessedBatch: ...
    def detokenize(self, processor, token_ids, **kwargs) -> list[str]: ...

class ModelAdapter(Protocol):
    def capabilities(self) -> BackboneCapabilities: ...
    def load_model(self, model_path_or_id: str, *, train: bool, revision=None, **kwargs) -> Any: ...
    def structural_handles(self, model: Any) -> Mapping[str, Any]: ...
    def external_code_info(self) -> dict[str, Any]: ...

class StateBuilder(Protocol):
    def build(self, processed_batch: ProcessedBatch, *, raw_batch=None, phase="eval") -> ForwardState: ...

class NativeValidator(Protocol):
    def validate_state(self, runtime, state, processed_batch) -> list[InvariantViolation]: ...
    def validate_generation(self, runtime, state, processed_batch, result) -> list[InvariantViolation]: ...

class Legalizer(Protocol):
    def apply(self, state: ForwardState, *, token_actions, policy, stage_name) -> ForwardState: ...

class Runner(Protocol):
    def forward_train(self, runtime: BackboneRuntime, state: ForwardState) -> Any: ...
    def generate(self, runtime, state, *, processed_batch, trace_request=None, **kwargs) -> GenerationResult: ...

class OperationApplier(Protocol):
    def validate(self, *, model, structural_handles, actions) -> list[InvariantViolation]: ...
    def apply(self, *, model, structural_handles, actions, stage_name, dry_run=False) -> OperationApplyResult: ...
```

`forward_train` is an existing direct-forward interface also used by Analysis; its name alone implies neither training nor generation
prefill. Each call determines labels, backward, and KV Cache use.
Qwen2.5-VL/Qwen3-VL video teacher forcing disables cache when labels exist and `use_cache` is unset,
still rejecting explicitly cached direct forwards that bypass generation lifecycle.

### 6.3 Composed Facade

```python
@dataclass(frozen=True)
class BackboneFacade:
    processor_adapter: ProcessorAdapter
    model_adapter: ModelAdapter
    state_builder: StateBuilder
    legalizer: Legalizer
    runner: Runner
    operation_applier: OperationApplier | None = None
    native_validator: NativeValidator | None = None
```

Processor/model profiles must match during construction. Registry type:

```python
BackboneFactory = Callable[[], BackboneFacade]
ACTIVE_BACKBONES: dict[str, BackboneFactory]
```

Configuration selects built-ins only through `backbone.name`, for example:

```yaml
backbone:
  name: qwen25_omni
  model_id: ${QWEN25_OMNI_MODEL_ID}
  model_revision: ${QWEN25_OMNI_REVISION}
```

The same `omnispeed.registry.catalog` capability record supplies factory, profile, status, and activation stage; do not duplicate them in YAML. Model-specific run-varying loader parameters belong in `backbone.config`.

Factory support status projects from catalog; backbone status pages own real-model, I/O, and external-framework evidence.

### 6.4 Structural Handles

Operation compression uses stable semantic paths:

```text
llm.layers
llm.layer[i]
llm.layer[i].attn
llm.layer[i].ffn
vision_encoder
audio_encoder
projector
```

Plugins must not locate modules by guessing source attributes.

## 7. Compressors, Analysis, and Pipelines

### 7.1 Compressor

```python
class CompressorPlugin(Protocol):
    name: str
    version: str | None
    def validate_config(self, config: dict[str, Any]) -> None: ...
    def plan(self, *, state, context, config) -> CompressionPlan: ...
    def state_dict(self) -> dict[str, Any]: ...
    def load_state_dict(self, state: dict[str, Any]) -> None: ...
```

This is the reference Plan interface: such plugins do not mutate state/models, only produce `CompressionPlan`.
Real methods need not implement it first. Built-in ImageLLM and Qwen2.5-Omni
AudioLLM use public AlgorithmDescriptor, ModalityVariantDescriptor,
and BackbonePlacementBinding declarations, with separate exact SupportUnit evidence. Shared sessions, lmms-eval,
and ms-swift do not branch by paper method names. A new method in the same execution family/site implements algorithm objects and
registers four-layer v2 contracts rather than modifying shared execution.

`CompressionMethodDescriptor` remains only for explicitly injected external non-Qwen compressors; the built-in
descriptor registry is empty. It is not a Qwen production path, fallback, or new built-in extension API.

Binding `strategy_factory` and `executor_family` are explicit execution fields;
`exclusive_runtime_slot`, `prepare_after_slots`, and `canonical_executor_family` describe slots,
dependencies, and position adaptation. Metadata is supplementary only. Research modules register through `pipeline.extensions`
`package.module:register` into independent per-experiment registries without changing global catalog.

Use `discover --details` for current methods, positions, and full evidence; see the
[research guide](../guides/2_dev_compression_method.md) for new methods.

### 7.2 Analysis

`AnalysisSample` required keys:

- `sample_id`
- `task_name`
- `processor_outputs`

Raw docs, media, and metadata are optional. Analysis plugins consume samples built by lmms-eval wrappers without a second data loop.

Analysis runtime resolves built-in probes only from active registry and shares
lmms-eval iteration, backbone semantic bindings, typed artifact envelopes,
`AnalysisRecord`, and Manifests across probes. For built-ins, backbones, and validation, see
the [multibackbone analysis guide](../guides/1_run_analysis.md); catalog is the sole
capability-status authority.

### 7.3 Pipeline and Runtime Activation

Generic token pipelines must:

- Process stages in order;
- Resolve active plugins from registry;
- Generate plans through plugins and apply Token actions through caller-provided legalizers;
- Explicitly reject Operation actions, preventing structural rewriting in forward-state paths;
- Run generic/backbone invariants before and after mutation;
- Generate `StageMetadata` and update their executed stages' `state.stage_history`; integrations cannot bypass executors. Calling runtime/integration lifecycles collect traces, training evidence, and Manifests.

`CompressionPipeline.apply` implements reference token plans, legalization, generic invariants, metadata,
and stage history, retaining the
`from omnispeed.pipeline.runner import CompressionPipeline` import and `apply` behavior,
without owning model-hook lifecycles. Real eval/train/analyze
projects Algorithm/Variant/Binding/SupportUnit through `activate_runtime_compression()` and `RuntimeCompressionDispatcher`;
`CompressionSession` manages dependencies, installation, rollback,
release, and per-stage metadata. Qwen executor families return valid
state and records inside Binding providers.

Qwen LLM Operations bypass generic token pipelines and execute within the same v2 session's Binding
activation, post-load/pre-runner/pre-optimizer.

Definition validators retain resolved v2 projections, passed to the Dispatcher and video executors for reuse within one
activation. Runtime still checks phases, model structural handles, executors,
and physical contracts. Historical evidence does not gate research admission. Direct Dispatcher/video-executor calls still
perform corresponding definition/config checks, which do not replace actual planner, legalizer, provider/operation
application, or forward validation.

Video executors select native bridges, ownership, and projector callback sites through `backbones/_video_bridge.py`;
`backbones/_provider_patching.py` provides reversible, signature-preserving method replacement.
Executors still own algorithm callbacks and installation/rollback/removal order. Two Qwen2.5-Omni audio compression paths
share native RoPE length-argument conversion, while their controllers own request state and whether conversion is enabled.

Generic token legalization and unified checkpoint bundles remain future designs, without placeholder APIs
that only raise not-implemented errors. Backbone legalizers/bridges perform actual token repair;
supported structural pruning exports use `omnispeed.export.operation_export.export_operation_actions`.
Training integrates through `ms_swift`, without unimplemented source-training backend placeholders.

## 8. Config Rules

Allowed top-level sections follow, without template booleans duplicating directory semantics. Irrelevant sections
may be omitted and filled with typed loader defaults:

```text
experiment
backbone
pipeline
analysis
train
eval
data
output
```

Shared configurations must not contain machine-local absolute paths. Expanded paths enter effective configuration and Manifests.

Public stage fields:

| Field | Status |
|---|---|
| `name`, `enabled`, `placement`, `execution_phase`, `plugin` | stable |
| `method`, `object_family`, `object_subtype`, `modalities`, `token_roles` | stable |
| `operation`, `criterion`, `schedule`, `config` | Shared token/operation entry points |
| `algorithm`, `variant`, `binding` | v2 method/execution identities |
| `depends_on` | Every Stage independently validates mechanisms, phase, dependencies, conflicts |
| `activation_scope` | Layer scope according to method schema |
| `quantization`, `calibration` | Parsed reserved fields, not implemented quantization mechanisms |

Loaders immediately normalize every `pipeline.stages` mapping to `CompressionStageConfig`. Commands, validators, and activation consume only this typed form. Unknown top-level, section, or stage fields fail during loading.

Configuration example:

- baseline analysis: `examples/analysis/qwen25_vl_analysis_matrix.yaml`
- compression definition: `examples/compression/qwen25_omni_audio_segmentwise_topk.yaml`

Complete runnable configurations live in `configs/eval/lmms_eval/`, `configs/train/qwen2_5_omni/`, and
`configs/train/imagellm/`; generators select declared methods from registry. Interface declarations do not establish formal support,
nor single-stage evidence arbitrary combinations. Dynamic Token training uses `execution_phase: forward`;
structural pruning uses `execution_phase: prepare`, installed according to actual dependencies.
`train.backend=ms_swift` alone does not make unknown plugins or Talker training available.

## 9. Registry and Activation

- `catalog` projects built-in providers, profiles, and lifecycles, generating `ACTIVE_*` names.
- Compression registries declare multimodal algorithms, variants, and backbone execution; exact SupportUnits record validation.
- Explicit research extensions clone built-in registries before registration; definitions, runtimes, native workers, and Manifests share identities.
- Bindings without evidence may run under actual contracts; status labels cannot supply missing executors/model mechanisms.
- Backbone registry values are facade factories; wrong return types/profiles fail with capability names in errors.

Query actual capabilities rather than maintain another list:

```bash
omnispeed discover --kind backbone
omnispeed discover --kind analysis
omnispeed discover --kind integration
omnispeed discover --backbone qwen25_omni --modality audio
omnispeed discover --backbone qwen25_omni --modality audio --details
```

Compression queries return executor availability and `validation` summaries by default; `--details` returns positions, configuration,
and raw `support`. Python `discover_capabilities()` retains full results.
One-step training does not replace cached generate, resumed training, or final task quality.
Input modality support does not establish compression mechanisms for that modality.
`discover.items` represents exact v2 Bindings; legacy catalog-only capabilities appear separately in
`catalog_only`, without fabricated phases, modalities, or evidence.

## 10. Minimal Examples

### 10.1 Projector Token Compression

```text
audio ForwardState
  -> Segmentwise plan fixes each audio N_i -> K_i budget
  -> Qwen legalizer compacts placeholder/mask/labels/M-RoPE state
  -> Projector controller selects real encoder outputs
  -> generate or training forward/backward
  -> report and evidence record realized counts
```

Use Segmentwise YAML in `configs/` for full parameters.

### 10.2 LLM Operation

```python
OperationAction(
    action_id="prune_llm_layer_10",
    op="prune",
    target_kind="layer",
    target_scope="llm",
    module_path="llm.layer[10]",
    apply_mode="structural_rewrite",
    shape_effect="remove_module",
    original_shape=(36,),
    pruned_shape=(35,),
    target_indices=[10],
    requires_checkpoint_export=True,
)
```

Qwen-specific appliers execute this action during prepare; full export still requires checkpoint
hash Manifest and reload validation.

### 10.3 Quantization (reserved)

```yaml
method: quantization
object_family: weight_activation
```

Only method-family entry points are retained here. Format, scheme, calibration, and export fields will be defined with the first scheduled real quantization implementation.

## Runtime Diagnostics and Source Identity

Video-executor `runtime_metadata()` returns details only for the latest video request
(`records_scope=latest_video_request`), while call counts accumulate. Read the current list after each request
and use cumulative counts to check execution; do not slice by previous-request list length.
Diagnostic lists do not own computational gradient, replay, or cache-repair state.

Each lmms-eval request, each forward/generate of the three image backbone runners, and each outer ms-swift
image-training forward clears previous-request activation diagnostics. Analysis probes
use the same runners, keeping multisample analysis bounded. Image multi-layer/multiple-decode records remain within
one request; lifecycle, cumulative counters, and computational state are not cleared. Compressed evaluation emits per-worker
schema-2 compression-runtime JSON summaries and `.requests.jsonl` details.
Details append per request; summaries include cumulative request counts, activation state, record counts, latest requests,
and trace paths. Full token mappings live in JSONL. Each completed write closes the detail file and atomically refreshes
the summary, preserving completed records if later model requests fail. New runs reinitialize both artifacts.
Top-level Manifests reference them as `compression_runtime_N` and `compression_requests_N` respectively.
Efficiency aggregation still reads `lmms_eval_diagnostic_N`, not compression details or pretty text.

New Manifests use `source_scope=runtime_sources_v1`: `source_tree_hash` identifies only the executing platform checkout's
`omnispeed`, scripts, patches, package configuration, and vendored runtime packages used by this backend
(LLaVA `llava`, lmms-eval `lmms_eval`, ms-swift `swift`).
It reads only source/resource formats: Python, JSON, YAML, TOML, text, shell, Jinja, patches;
not tests, docs, task logs, archives, checkpoints, or outputs. Uninitialized submodules record pinned Git references.
Effective configuration is written separately. Source identity resolves from the executing package, not configuration-file location.
`source_commit` retains the platform commit; `source_dirty` indicates uncommitted changes within that source scope.
Analysis identifies runtime packages from result backends, including default-lmms-eval analysis-only
configurations. Source deletion has the same digest before/after staging, both dirty; committing deletion changes only commit reference/dirty status.
Without project Git metadata in an installation, all three source-identity fields and scope are null, never borrowed from another repository.

Under the new scope, audio comparisons check source digests plus existing checkpoint, task, version, and generation protocols,
without rejecting identical-code experiments for documentation-only commits or staging differences. Old Manifests compare under original strict rules;
old/new scopes differ and cannot be treated as the same source protocol.
