# Unified Multimodal Compression Framework: Architecture

English | [简体中文](architecture.zh.md)

> Type: Architecture
> Scope: stable abstractions for multiple modalities, backbones, stages, and compression types
> Current status: Active
> Exact ImageLLM algorithm status: [status page](../support/image/status.md)

## 1. Goals and Boundaries

The project provides an extensible multimodal compression research framework rather than one-off model or paper implementations. It extends along four independent dimensions:

- Modalities: image, video, audio, and future joint audio-video;
- Backbones: one algorithm kernel, with backbone adapters owning actual insertion points and layout repair;
- Stages: input, encoder, generalized projector, LLM, and others compose according to dependencies;
- Types: token compression, implemented Operation and KV-cache mechanisms, and future quantization integration.

Projector is a generalized stage: compression after Encoder output and before LLM input is `projector_level`, whether or not the model has a separate module named projector.

This page describes stable architectural contracts only. Availability for an algorithm/backbone/modality/phase must be checked in corresponding SupportUnits and status pages, never inferred from architecture.

The framework serves four roles: compression users run/compare experiments; researchers develop methods; platform maintainers
maintain model integrations/lifecycles; agents iterate experiments, develop methods, and evaluate improvements in research capabilities through programmatic interfaces.
Agents are a distinct target audience that can perform the other three roles' tasks. They need machine-readable capability discovery,
plans, results, and errors while reusing the same CLI/Python implementation.
[Read by task](core_concepts.md#15-recommended-code-reading-order).

## 2. Four-layer Capability Model

```text
AlgorithmDescriptor
  └─ ModalityVariantDescriptor
       └─ BackbonePlacementBinding
            └─ SupportUnit(algorithm, variant, backbone, modality, phase)
```

### 2.1 Algorithm: Shared Mathematical Kernel

`AlgorithmDescriptor` describes name, version, compression type, logical stage, token operations, and kernel factory. It contains no concrete backbone class names and does not repair model layouts.

Kernels should be reusable across backbones with the same modality semantics. For example, the reference ImageLLM slice has one shared implementation each for ToMe, VisionZip, and PyramidDrop:

- `omnispeed/compressors/image/tome.py`
- `omnispeed/compressors/image/visionzip.py`
- `omnispeed/compressors/image/pyramid_drop.py`

### 2.2 Variant: Modality Semantics

`ModalityVariantDescriptor` explicitly describes:

- Compressed `target_modalities`;
- Scoring-only, unremoved `conditioning_modalities`;
- Required `preserved_modalities`;
- Token units, cross-stream coupling, and alignment rules.

Image, video, audio, and joint audio-video require separate variants. Sharing visual/acoustic encoders does not imply shared support claims.

### 2.3 Binding: Physical Backbone Insertion Points

`BackbonePlacementBinding` connects a variant to an exact backbone location and declares:

- Placement and execution phase;
- Required structural handles;
- executor/provider factory;
- Layout, mask, position, placeholder, label, and cache repair;
- Dependencies and conflicts with other bindings.

Do not duplicate mathematics in backbone adapters. Adapters handle only backbone dataflow, lifecycle, and structural invariants.

Physical declarations for three image backbones live by model in `compressors/image/contracts/`. Adapters and the central
registry share variants, callback positions, and native metadata. Central Bindings add logical targets,
per-target handles, and executor factories instead of another handwritten physical-position table. LLaVA callback timing, capabilities, and repair requirements
remain backbone declarations; equal fields do not imply interchangeable execution across models.

### 2.4 SupportUnit: Exact Capability Claims

The smallest support identity is:

```text
(algorithm, variant, backbone, target_modality, phase)
```

The registry accepts explicit units only, not a Cartesian product of algorithms, backbones, and modalities. None of these alone establishes support:

- An existing algorithm kernel;
- A successful backbone baseline;
- A binding declaring an insertion point;
- The same method passing another modality or phase.

`forward`, `generate`, and `prepare` are execution phases. Separate training evidence establishes training support;
one successful inference forward or generate does not.

## 3. Stages and Runtime

A stage specifies algorithm variant, placement, phase, and compressed modalities. Runtime proceeds as follows:

1. Validate exact algorithm/variant/binding/backbone/modality/phase agreement;
2. Check actual executors and constraints, reading exact SupportUnit evidence; valid research configurations without evidence may also execute;
3. Apply `prepare` structural transformations in dependency order, then install request-phase provider activations;
4. Execute the model and collect layout changes and per-stage statistics;
5. Explicitly release activations in reverse order after success.

Dynamic hooks install transactionally: on failure, installed items undergo reverse-order best-effort rollback; normal completion also releases in reverse order. `rollback_safe` only describes whether an executor guarantees restoration. After irreversible static structural rewriting, cleanup does not make the runtime reusable; reload the checkpoint.

Definition resolution determines contracts; the dispatcher computes installation dependencies from resolved Binding slots, reusing existing `CompressionDefinition` projections. A v2 binding's `executor_factory` is called only when installation reaches that item, returning an executor with `install`, `uninstall`, and `runtime_metadata`. Actual model structure is reread then, preventing later Token hooks from holding Operation-replaced layers. `prepare` retains its own phase; dynamic items must match the current `forward`/`generate` request. Cycles and real conflicts remain rejected. Ordering alone does not validate arbitrary combinations.

`prepare` also installs Operations that work during later forward/generate, not only static
weight changes. New comparison methods, MWOP masks, and modality-specific replacement reuse the public Session but retain
their own decision, layout, cache, and save/restore constraints. Do not route comparison Operations into the modality-split compiler.
See [compression support](../support/README.md#query-implementations-and-evidence) for current implementations.

Multiple stages are not arbitrary hook stacking. Each stage declares dependencies, conflicts, and input-layout requirements while preserving token semantics between adjacent stages.

Qwen3 Attention/FFN replacements use the same definition/installation path, registered through
`compressors/operation_registry.py`; Session no longer dispatches built-in method names through another entry point.
Operation planners, module construction, and rollback retain separate responsibilities; Token, KV, and quantization remain distinguished by actual
physical behavior. Quantization has no executable implementation yet; this shared installation path does not make it composable.

Assign state by actual scope rather than placing everything on activations:

| State | Current owner and invalidation |
| --- | --- |
| Model parameters and learnable components | Actual model modules, registered during executor installation and used through original optimizers, state dicts, and method restoration paths. Activations own method configuration and registration handles. |
| Signals and discrete decisions for one forward/generate | Image `Method.new_call()`, `ImageDecoderLifecycle`, and provider request contexts; recomputation replays existing decisions. Signal providers such as LLaMA-VID also use request contexts, never previous-request features as new input. |
| Caches derived from mutable weights | ZOO activation low-rank proxies invalidate by actual weight versions; inference tensors without version counters rebuild each time, while full proxies reference original modules. Unchanged addresses do not imply unchanged weights. |
| KV and recurrent generation history | Lives with actual cache objects. DyCoKe activations weakly reference surviving cache controllers; Qwen3 LoLCATs/NHA histories attach per layer to native caches, and `reorder_cache(beam_idx)` reorders KV and history together. |

These describe ownership for implemented mechanisms, not universal multi-request concurrency or beam-search support.
Selected Bindings/providers enforce exact limits; replacing a cache, updating weights, and starting a request are distinct events.

Image LLM selection follows `Binding.strategy_factory` → Method → `new_call()` →
provider request signals → Call selection → native layout repair. FastV, PyramidDrop, BTP, HalfV,
TransPrune, DART, D²Pruner, FEATHER, IVC-Prune, FinePruner, SparseVLM, and PACT use this path.
Method owns configuration and immutable algorithm resources; Call owns current signals and decision history.
Shared mechanisms read `LayoutDelta` for selection/merging output order and checkpoint replay. Qwen3
DeepStack, Qwen M-RoPE, and LLaVA AnyRes/newlines remain in their providers.
PACT's Call owns fixed scoring sources and cluster mass; providers supply native projections. Existing direct LLaVA
callbacks reuse the same method/layout repair. RESTORE's `RestoreAttentionState` owns calibration positions
and token mass, handling first-layer mass, decode appends, and mask composition. Provider request contexts manage
its lifecycle and supply native positions/causal masks; diagnostics do not own execution state. SGL activations
still manage guide lifecycle and pass `consume_scores` to `SGLDecoderMethod`; target
selection, layouts, and recomputation reuse Method/Call. Nüwa's compound activation manages first-stage
visual aggregation; `NuwaDecoderMethod` holds fixed scores and selects in stage two. Native positions,
DeepStack, and checkpoint replay reuse the same backbone mechanism. Compound registration passes only decoder-selection
objects to decoder sites; visual sites continue receiving aggregation requests.
Execution reuse does not change method support statuses.

## 4. Layout and Cross-modal Alignment

`LayoutDelta` is the unified token-layout result, expressing at least:

- Source/result token counts;
- kept, dropped, protected indices;
- Merge groups and `old_to_new` mappings;
- Media units, token units, and optional coordinates.

Consecutive deltas compose only with compatible token units and counts. Providers must also synchronize model-specific placeholders, masks, positions, labels, grids, M-RoPE, and other branch layouts.

Multistream methods maintain separate `LayoutDelta` per stream and express preserve/cascade/lockstep/joint relations through `AlignmentDelta`. Two independent single-modality methods are not joint audio-video compression.

## 5. Three Reference ImageLLM Stages

The reference design places three image algorithms at three logical stages:

| Logical stage | Algorithm | Image variant |
|---|---|---|
| Encoder | ToMe | `tome.image.encoder_dense_boundary` |
| Generalized Projector | VisionZip | `visionzip.image` |
| LLM | PyramidDrop | `pyramid_drop.image` |

These names describe algorithms and stages, not activation of every backbone or phase. See [ImageLLM Status](../support/image/status.md) for exact matrices and restrictions.

### 5.1 ToMe Backbone Boundaries

ToMe merges tokens inside visual Encoder layers and emits `LayoutDelta`. Some downstream structures still require dense grids, so bindings may restore a dense view at family-specific boundaries:

- Qwen2.5-VL protects window layout and the visual merger;
- LLaVA-OneVision protects AnyRes packing;
- Qwen3-VL also protects DeepStack and the final merger.

The implementation restores dense views temporarily before these structural consumers, then permanently compacts outputs using the same ToMe merge groups afterward.
[Public CPU test source](../../tests/integration/test_image_tome_positions_cpu.py) uses hooks to
assert Encoder attention/MLP token counts and LLM sequence lengths at different merge positions.
These assertions cover computational shapes: some Encoder layers process fewer tokens, while structural boundaries may restore dense lengths;
they do not establish reduced computation at every layer or real-model FLOPs/latency benefits.
See [historical validation](../support/image/status.md#one-step-training-evidence) for real-checkpoint one-step training scope;
that record does not establish quality or speed benefits.

### 5.2 VisionZip's Generalized Projector Boundary

VisionZip selects/merges visual tokens after Encoder and before LLM splice/scatter. Each backbone separately repairs:

- LLaVA-OneVision: AnyRes packing, image newlines, crop metadata;
- Qwen2.5-VL: placeholders and sparse M-RoPE;
- Qwen3-VL: synchronized main and all DeepStack branch layouts.

### 5.3 PyramidDrop's LLM Boundary

PyramidDrop removes image tokens in layer-wise stages inside the LLM loop; these differ from generation prefill/decode. Selection currently occurs in prefill or direct forward, never repeatedly during incremental decode. Bindings must atomically update hidden states, masks, positions, and media indices for the next layer; ordinary output hooks are insufficient. Generation with KV cache is a separate support surface, not implied by cache-free forward results.

## 6. Qwen2.5-Omni AudioLLM and Future Modalities

Qwen2.5-Omni audio methods and ImageLLM share the four-layer capability model. The multimodal registry registers Audio Algorithms/
Variants; Qwen Bindings select Projector Token, Encoder Token,
LLM Token, or LLM Operation executors. Controllers and OperationApplier own only Qwen physical
execution and invariant repair. Query methods, positions, and validation through `omnispeed discover --details`;
structural refactoring or one research run does not implicitly promote existing support.

Register corresponding variants, bindings, and SupportUnits for new video/audio/joint audio-video methods, maintaining temporal, spatial, or cross-stream alignment.

## 7. Key Source Entry Points

- Capability contracts: `omnispeed/compressors/contracts.py`
- Multimodal registry: `omnispeed/compressors/multimodal_registry.py`
- AudioLLM registry: `omnispeed/compressors/audio_multimodal_registry.py`
- Support status: `omnispeed/core/support.py`
- Layout/alignment: `omnispeed/core/layout.py`
- Shared validation: `omnispeed/pipeline/v2_validation.py`
- Multi-stage runtime: `omnispeed/pipeline/runtime_session.py`
- Qwen AudioLLM Binding executor: `omnispeed/backbones/qwen25_omni/v2_compression.py`
- Provider bridges: `omnispeed/backbones/{llava_onevision,qwen25_vl,qwen3_vl}/provider_bridge.py`
- Manifest: `omnispeed/core/manifest.py`, `omnispeed/run_manifest.py`

See the [development guide](../guides/2_dev_compression_method.md) for concrete steps to add a compression method.
