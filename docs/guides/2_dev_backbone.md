# Develop and Integrate a Backbone

English | [简体中文](2_dev_backbone.zh.md)

This guide covers integrating a new backbone or native modality capability and validating its declared scope.

Backbone integration is more than a Transformers wrapper. The platform requires processor, model, state,
validator, legalizer, runner, and structural handles to form a composable `BackboneFacade`, so
lmms-eval, ms-swift, analysis, and compression bindings use the same model semantics. For stable protocols, see
the [Interface Specification](../platform/interface_spec.md#6-backbone-interfaces).

## 1. Define the Extension and Prepare

Fix the exact scope first:

- Model family and pinned revision;
- text/image/audio/video inputs;
- Native forward, generate, and training forward;
- Whether lmms-eval, ms-swift, or analysis is integrated;
- Semantic handles to expose for encoder, projector, decoder, attention, FFN, and other components;
- Modalities, phases, and external frameworks not currently claimed.

Choose a structurally similar reference implementation:

| Feature | Reference directory |
| --- | --- |
| AnyRes, external LLaVA source | `omnispeed/backbones/llava_onevision/` |
| Qwen2.5 visual layout and M-RoPE | `omnispeed/backbones/qwen25_vl/` |
| DeepStack, operation replacement | `omnispeed/backbones/qwen3_vl/` |
| image/audio/video, Thinker/Talker | `omnispeed/backbones/qwen25_omni/` |

Do not copy another backbone's class and patch structural differences with extensive branching. Keep shared algorithms in compressors
or common components, and model-specific physical differences in the backbone.

## 2. Minimal Integration

Start with the following complete set of files:

```text
omnispeed/backbones/<name>/
├── __init__.py
├── backbone.py
├── implementation.py
├── validation.py
└── README.md

tests/unit/test_<name>_backbone.py
tests/integration/test_<name>_gpu_smoke.py
```

The minimal version declares one genuinely supported modality and one native path, completing:

1. Capability declarations in `profiles.py` and the catalog;
2. Processor/model loading and `BackboneRuntime` construction;
3. Processor generation of `ProcessedBatch`;
4. State-builder generation of `ForwardState` with exact token spans;
5. Validator rejection of inputs violating model constraints;
6. A real-checkpoint forward or generate through the runner;
7. Session closure without residual hooks or model patches.

Do not simultaneously integrate compression, analysis, and both external frameworks before the minimal native path passes.

## 3. Full Implementation Workflow

### Compose the Facade

`BackboneFacade` composes behavior rather than inheriting everything. Responsibilities are:

- processor: convert raw multimodal input into a model batch;
- model: load weights and provide the model object;
- state builder: construct `ForwardState` from the batch and model semantics;
- validator: check input, state, generation, and model-specific invariants;
- legalizer: repair masks, positions, grids, placeholders, caches, and other state after compression;
- runner: unify native forward/generate/train boundaries;
- structural handles: expose stable semantic locations to operations, analysis, and bindings.

Do not make integrations or compressors reparse provider-private tensors to compensate for missing state-builder behavior;
do not make the legalizer execute paper algorithms.

### Register and Load

Register the backbone factory, profile, and actual support scope in the Catalog. Use `target` for
backbones awaiting implementation or validation and `future` for later directions; set `active` after validating the declared scope.
`registry/backbones.py` includes only `active` providers in the runtime registry. Other statuses cannot be loaded through
`get_backbone()`. Active backbones still validate concrete input, modality, and model contracts; they cannot fall back to an approximate model.

This is the backbone registration threshold. A `target` compression method with an available binding can be used for research
when its actual execution contract is satisfied; independent SupportUnits record its support evidence.

Example configurations should specify a fixed model ID/revision while allowing local-path overrides through `--checkpoint` or wrapper environment variables.
Do not put server absolute paths in long-lived YAML.

### External Frameworks

lmms-eval integration reuses the platform plugin and unified model bridge and registers a `ModelManifest`. Validate and declare only
the supported request protocols, confirming that requests pass through the platform Processor, StateBuilder, and Runner. Currently,
LLaVA-OneVision supports only simple; new backbones are not all required to support chat as well.

ms-swift integration must specify model type, template, target modules, dataset semantics, and training boundaries.
Constructing argv only proves that a plan is constructible; at least one real batch is required to claim successful integration.

### Analysis and Compression

Analysis resolves decoder layers, attention, FFN, norm, lm head,
input embeddings, and special bypass semantics through `analysis/bindings.py`. Provide consecutive `llm.layer[i]`, `.attn`, `.ffn`,
and `llm.final_norm`, `lm_head`, Attention head geometry, and processor/state token layout.
Taylor also requires input embeddings, `v_proj`, `o_proj`, and FFN `down_proj`.
Handle DeepStack, AnyRes, and GQA/MQA differences in bindings or shared semantic layers; probes reuse these interfaces.
Every declared backbone still requires a catalog record and real-checkpoint validation.

Compression reuses existing Algorithms/Variants, adding only the new model's
`BackbonePlacementBinding`, executor/provider, legalizer, and exact SupportUnits. Bindings
must not duplicate shared kernels. Multiple synchronized branches use a compound binding and the same layout decision.

## 4. Tests, Activation, and Boundaries

Recommended evidence order:

1. config/profile/registry contract;
2. Deterministic processor and state unit tests;
3. validator/legalizer invariant;
4. provider/executor CPU contract;
5. Minimal native execution with a real checkpoint;
6. A single lmms-eval sample;
7. A one-step ms-swift run when training is claimed;
8. analysis semantic binding;
9. Independent evidence for each compression SupportUnit.

Activate the corresponding catalog/SupportUnit only after completing real-checkpoint evidence for the declared scope.
Passing one modality or phase does not create an implicit support matrix. For runtime failures, see
[Runtime Troubleshooting](3_troubleshoot_runtime.md).
