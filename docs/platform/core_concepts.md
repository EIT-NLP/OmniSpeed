# OmniSpeed Core Concepts

English | [简体中文](core_concepts.zh.md)

> Type: Reference / Tutorial
> Current status: Active
> Formal contract: [Interface Specification](interface_spec.md)

This is a tutorial. `interface_spec.md` is authoritative for formal fields and acceptance criteria.
Start with [your task's entry point](#15-recommended-code-reading-order); reading every class and model adapter first is unnecessary.

## 1. Main Flow at a Glance

```text
config
  -> run_experiment (shared by Python and CLI)
  -> independent run directory / effective config / definition validation
  -> lmms-eval / ms-swift backend or analysis runtime
  -> load BackboneRuntime through BackboneFacade
  -> install Binding executors in CompressionSession
  -> backend calls model forward / generate
     -> executor runs compression and backbone repairs model state
  -> result.json / trace / manifest / cleanup
```

Responsibilities:

1. Config describes experiments; `run_experiment` owns independent runs; definitions validate/resolve methods and execution requirements;
2. External training/evaluation backends own data loops, using platform integrations to load models and install compression executors;
3. Dynamic compression chooses retention/merging during actual model calls; backbone adapters repair corresponding state;
4. Static Operations rewrite models during installation, before runners or optimizers use them;
5. `result.json` records success/failure; traces and Manifests record execution and outcomes.

This describes the built-in multimodal v2 path. Qwen3-VL Attention/FFN replacement currently attaches through explicit
Operation bindings to the same session. `ForwardState → CompressionPlan → Legalizer`
is a retained reference interface (Sections 8–9); real eval/train does not require all methods to use it first.

## 2. Why Unified Abstractions

Multimodal models differ substantially in processor output, modality-token locations, masks, positions, labels, and module names. If every algorithm directly edits model tensors, it owns mathematics, adaptation, and repair together, making reuse and diagnosis difficult.

The platform separates them:

- Model differences stay in backbones;
- Algorithm intent stays in compressors;
- Sessions own installation/dependencies; backbone executors/bridges own tensor-layout and model-state repair;
- Traces/Manifests own experimental facts.

### Structural Positions and Generation Phases

Describe where compression executes separately from when it executes:

| Dimension | Term | Meaning |
| --- | --- | --- |
| Model structure | Encoder / Projector / LLM-level | Affected modules/layers; native models often call LLM Transformer layers Decoder layers |
| Generation phase | prefill | Process input context; establish corresponding KV state for cached generation |
| Generation phase | decode (incremental decoding) | Generate subsequent tokens using existing context state |
| Direct forward | Training / inference or analysis forward | Compute a given sequence directly; training teacher forcing is not decode |

Use LLM layer or LLM-level for structure; Decoder alone must not mean incremental decode.
`forward()` is a call form used by prefill, decode, and training. A Stage's `generate` covers a generation request,
without implying that compression decisions occur during decode. Each method must state prefill, decode, or both.
KV synchronization repair during prefill token compression does not establish decode-stage KV compression.
Retain original class/file/`target_site`/enum names and explain them using these dimensions.

### State Ownership

Model parameters, request decisions, and generation caches have different lifetimes: model modules own trainable parameters; executors
own configuration and installation handles; request contexts own current signals, layouts, and replayable decisions; generation history follows actual
caches. Weight-derived proxies invalidate after weight updates, and beam reordering must reorder recurrent history too.
See the [architecture ownership table](architecture.md#3-stages-and-runtime) for implementations and boundaries.
Reusing a Python model object does not justify reusing previous-request decisions or values derived before a weight update.

## 3. Composed `BackboneFacade`

The facade is a unified model-integration entry point, not a monolithic class:

```text
BackboneFacade
  ├─ processor_adapter
  ├─ model_adapter
  ├─ state_builder
  ├─ native_validator
  ├─ legalizer
  ├─ runner
  └─ operation_applier (optional)
```

Processor/model adapters share a capability profile. Loaded model/processor instances live in a run's `BackboneRuntime`, not the facade. Its owner must close it; `close()` removes compression/debug sessions and releases model/processor references.

This allows independent state-building/legalization tests and component reuse across Qwen2.5-Omni, Qwen3-VL, and Qwen2.5-VL.

## 4. `ForwardState`

`ForwardState` is the unified model state seen by compressors/pipelines, containing:

- Token carrier: `input_ids` or `inputs_embeds`;
- Derived fields: `attention_mask`, `position_ids`, `labels`;
- Media tensors and grids;
- `modality_token_spans`;
- Sample IDs, hidden states, and stage history.

### `modality_token_spans`

A span is a half-open sequence interval for one sample's modality:

```text
sample 0: image tokens occupy [35, 611)
```

Native Qwen2.5-Omni integration requires image/video/audio spans; Qwen3-VL requires image/video spans and permits multiple disjoint spans for one video after timestamp alignment. Scene/3D types remain reserved for future extension.

Key rules:

- StateBuilder creates spans;
- Compressors read spans;
- Legalizers repair spans after token-count changes;
- Invariants check order, boundaries, and overlaps.

### Native I/O and Compression-state Repair Are Distinct

`ProcessorAdapter.prepare_inputs` converts conversations/media into `ProcessedBatch`; `StateBuilder` normalizes fields; `native_validator` checks native backbone contracts. Qwen2.5-Omni covers image/video/audio, `use_audio_in_video`, Thinker text, Talker codecs, and Token2Wav waveforms. Qwen3-VL covers text/image/video and text output, explicitly rejecting audio/Talker.

Compression `Legalizer` handles only token/grid/mask/position/span changes caused by token actions. Native audio or Talker support does not establish audio compression.

`GenerationResult` separately stores `TextGenerationOutput` and optional `SpeechGenerationOutput`. Generic text logits/hidden states/attentions/KV cache are not retained by default. Qwen2.5-Omni additionally supports Thinker/Talker, `thinker_reply_part`, and codec traces. Hooks write `TraceArtifacts` only on explicit `TraceRequest`.

## 5. `TokenAction`

`TokenAction` expresses intended token transformations, for example:

- keep;
- drop;
- merge;
- pool;
- reorder;
- reweight.

The reference fixed visual-token drop can produce:

```python
TokenAction(op="keep", target_indices=...)
```

Actions themselves do not change `attention_mask`, `position_ids`, `labels`, or spans.

## 6. `Legalizer`

Legalizers apply actions to state and repair all derived fields.

Removing image tokens may affect at least:

- Token-carrier sequence length;
- attention mask;
- labels;
- modality span;
- Qwen M-RoPE position.

Legalizers must therefore be backbone-specific. Generic pipelines invoke them without assuming identical position layouts across models.

Legalizers return new `ForwardState` objects without mutating input state.

## 7. `OperationAction`

Method declarations and execution actions share object semantics. When `AlgorithmDescriptor.method` is
`operation_compression`, `operations` uses `OperationKind`, for example
`frozenset({OperationKind.PRUNE})`, and the Variant explicitly declares `token_unit=None`.
Token methods still use `TokenOperation` and corresponding token units. The registry checks this distinction;
pure structural operations no longer borrow token deletion terminology.

OperationAction describes static computation-path changes, not token changes, for example:

- skip layer/attention/FFN;
- mask attention route;
- prune head/channel;
- replace module.

Routes run from target queries to source keys/values:

```text
v2v  v2t  t2v  t2t
```

Whole-layer pruning changes structure, while Attention/FFN replacement may preserve input/output shapes;
their installation, removal, and checkpoint restoration requirements differ. Fields, integrated subsets, and validation boundaries are centralized in
[Operation interfaces](interface_spec.md#46-operationaction). Action names do not imply support for arbitrary targets/combinations.

## 8. `CompressionPlan`

A plan is the compressor/pipeline handoff, describing:

- Stage, placement, and execution phase;
- Target modality and token role;
- Method and object family;
- token actions;
- legalization policy;
- operation actions.

The central generic token-plan rule is:

```text
compressor only supplies the plan
pipeline executes the plan
```

This describes the `CompressionPlan`/legalizer reference contract. ImageLLM and
Qwen2.5-Omni AudioLLM first resolve Algorithm/Variant/Binding, then
`CompressionSession` manages Binding executors. Qwen dynamic Token controllers and
prepare-time OperationApplier are their Bindings' physical executors. SupportUnits independently record exact-identity
validation; valid research methods may lack SupportUnits without gaining formal support automatically.

`method="quantization"` remains reserved configuration vocabulary without executable algorithm contracts. Distinguishing Token and
Operation declarations does not implement quantization or arbitrary cross-type combinations.

## 9. `CompressionPipeline` and Real Runtime

`CompressionPipeline` is a reference executor for token plans, legalizers, and state invariants.
Real model execution uses Binding/session paths for attachment and resource lifecycles. Integrations must
choose paths matching their phases, rather than treating the reference executor as a model-hook manager.

Execution order, Operation installation timing, contract checks, and artifact ownership are centralized in
[Pipeline and Runtime Activation](interface_spec.md#73-pipeline-and-runtime-activation).

## 10. `StructuralHandles`

Operation compression requires stable semantic paths, for example:

```text
llm.layer[0]
llm.layer[0].attn
llm.layer[0].ffn
vision_encoder
audio_encoder
projector
```

Plugins use these paths rather than guessing Python attribute names across source trees.

## 11. Analysis and Eval

The lmms-eval wrapper owns:

- task document;
- prompt;
- image/media;
- task metadata.

The platform owns:

- processor/state;
- compression-aware execution;
- mechanism probe;
- Artifacts, metrics, and Manifests.

Analysis and eval share sample construction, avoiding two preprocessing implementations for one task.

Analysis obtains samples through lmms-eval data interfaces, activates configured compression on BackboneRuntime, opens
probe sessions, then collects artifacts and releases resources. See the current lifecycle in
[Shared Experiment Entry Point](interface_spec.md#32-shared-experiment-entry-point); model/compression-combination validation remains defined by status pages.

## 12. Manifest

The Manifest is an experiment ledger answering:

- Which config and overrides were used?
- Which model, revision, and environment?
- What compression did each stage perform?
- How did token counts and invariants change?
- Where are analysis/eval artifacts?
- Can the run be reproduced?

Manifests save actual task-returned metrics, checkpoints, analysis records, and available compression-runtime metadata.
They cross-reference detailed traces, native training logs, and exports; missing fields do not establish validation.
These records are available, but do not replace arbitrary algorithms' training-restoration validation or imply generic quantization
or checkpoint bundles for all multimodal combinations.

Fields, directories, and success/failure artifact rules are centralized in
[Metadata, Trace, and Manifest](interface_spec.md#48-metadata-trace-and-manifest);
see [Run Compression Experiments](../guides/1_run_compression_experiment.md) for usage.

## 13. Native Backbone Invocation

```text
text / image / audio / video sample
  -> Qwen processor
  -> ProcessedBatch keeps provider-native inputs
  -> StateBuilder creates image/video/audio spans
  -> native validator checks grids/features/placeholders
  -> Thinker generates text
  -> optional Talker generates codec tokens
  -> Token2Wav generates waveform
  -> opt-in hooks record cross-stage artifacts
  -> smoke report records environment and outputs
```

Selected Binding executors attach compression to this native path. Exact training, structural restoration, and modality-combination scope follows
method contracts and evidence; native backbone I/O does not automatically become compression or quantization support.

## 14. Common Questions

### Why Do Compressors Not Edit Tensors Directly?

Otherwise mask/position/label/span repair would be scattered across algorithms and could not be reused across backbones.

### When Are Research Methods Rejected?

Missing executable factories, undeclared phases/positions/modalities, or model structures incompatible with Bindings cause failures.
Methods with existing mechanisms and valid contracts can run. Without historical SupportUnit evidence, records retain that fact
rather than treating a research run as formal promotion.

### Can Integrations or third_party Contain Algorithms?

No. Wrappers only connect external frameworks; reusable algorithms belong in `compressors`, `pipeline`, or `analysis`.


## 15. Recommended Code Reading Order

| Task | Start here | When to continue deeper |
| --- | --- | --- |
| Compression user: run, compare, restore | [Experiment guide](../guides/1_run_compression_experiment.md) → YAML → `experiment_tools.discover_capabilities` / `experiments.run_experiment` → results and `compare_runs` | For rejected configuration, inspect `config/schema.py`, `pipeline/definition.py`; trace exceptions through the selected Binding. |
| Researcher: rules or new methods | [Extension guide](../guides/2_dev_compression_method.md) → kernel, Spec, rule consumers → numerical tests | For new signals/positions/state, read `contracts.py`, Binding factories, providers. Reuse existing mechanisms with `compressors/extensions.py::register_method`, starting from complete `examples/compression_extensions` methods. |
| Maintainer: wiring and lifecycles | `pipeline/definition.py` / `v2_validation.py` → `runtime_session.py` → executor/provider | Locate responsibility through actual tensor/layout/cache calls; then inspect `run_manifest.py`, `core/manifest.py`. Start analysis flows at `analysis/runtime.py`. |
| Agent: experiment APIs | Discover, plan, run, compare, restore | Use researcher entry points for methods and maintainer entry points for execution mechanisms. |

Agents reuse the same experiment APIs and artifacts. Plan-only establishes parseable configuration; a successful single run establishes
that execution completed. Neither automatically promotes support status.

To study reference plan/legalizer interfaces, read `core/state.py`, `core/actions.py`,
`core/plan.py`, and `pipeline/runner.py` afterward.
