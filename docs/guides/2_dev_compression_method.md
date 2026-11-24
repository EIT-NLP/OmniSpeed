# Develop Compression Methods

English | [简体中文](2_dev_compression_method.zh.md)

For a first extension, modify the FirstK example below: algorithm and registration live in one Python file,
and recipes use the existing training/evaluation commands. Section 2 gets it running; consult later execution details as needed.

## 1. Choose the Scope of Change

| Goal | What to write | Where to start |
| --- | --- | --- |
| Change scoring, selection, grouping, or aggregation in an existing method | The corresponding rule function/object and `operation.rules` | [Rule catalog](../../examples/compression_rules/methods.md), [configuration examples](../../examples/compression_rules/README.md) |
| Reuse existing signals, positions, and execution for a new method | Algorithm implementation, required declarations, and one `register_method` call | [Complete examples](../../examples/compression_extensions/README.md) and this guide |
| Add a missing signal, position, state, or model integration | Method implementation and the corresponding Binding/provider | Section 5, then model-specific references |

Changing only scoring does not require a new algorithm registration. Use the second path for an independent method identity and parameters.
The framework continues to own installation, physical layouts, labels, positions, caches, and removal. The method owns its mathematics, required inputs,
and replayable decisions. See Section 3 for actual execution-family interfaces.

[Image Comparison Methods](../support/image/comparison_methods.md) provides Token/Operation integration examples for three backbones,
but these do not automatically support every rule or position-exploration interface below. Check the actual binding and executor
before choosing a reusable mechanism.

## 2. Run a Complete, Editable Method First

Open [first_k_audio.py](../../examples/compression_extensions/first_k_audio.py),
which retains the first K audio tokens in temporal order. Focus on:

1. `FirstKStrategy.compress`: take features and a budget; return retained values, original indices, and method records.
2. `ALGORITHM`: your method name.
3. `register`: explicitly choose the reused execution mechanism and attach the strategy; the plan also reuses existing budget and configuration rules.

The core selection logic is:

```python
indices = torch.arange(keep_count, device=hidden_states.device)
return hidden_states.index_select(0, indices), indices, {}
```

After replacing this logic, still return the budgeted count and corresponding original indices. For merging or different budgets, use
the appropriate Section 3 interface. Registration reuses the existing plan and configuration rules without renaming plugin classes or redeclaring operation types.

Update the `algorithm` name in the [training recipe](../../examples/compression_extensions/first_k_audio_train.yaml)
and adjust `config.keep_ratio`. The method already supplies scoring and segmentation defaults.
From the repository root, set model and data paths and inspect the plan first:

```bash
export PYTHONPATH="$PWD${PYTHONPATH:+:$PYTHONPATH}"
export QWEN25_OMNI_MODEL_PATH=/absolute/path/to/Qwen2.5-Omni-3B
export OMNISPEED_TRAIN_DATASET=/absolute/path/to/audio_train.jsonl
omnispeed train --config examples/compression_extensions/first_k_audio_train.yaml --plan_only
```

Inspect `output.plan`, remove `--plan_only` to execute, and read results and artifact paths from `result.json`.
See the [example guide](../../examples/compression_extensions/README.md) for Python calls and training resumption.

If you see `Invalid config for algorithm 'researcher_first_k_audio': keep_ratio ...`,
first correct recipe `config.keep_ratio` to `0 < keep_ratio <= 1`. If the source does not support
plan/config reuse, the registration error names that method; declare your interfaces explicitly as in Section 4.

## 3. Check Whether the Execution Mechanism Is Reusable

First inspect what the executor passes to the method and consumes from its result. Being able to fill in the same
Binding does not establish algorithm interchangeability; validate reuse by running another algorithm's value processing and lifecycle through the same executor.

| Example | Algorithm author implements | Execution mechanism owns |
| --- | --- | --- |
| [Image LLM selection](../../examples/compression_extensions/image_selection.py) | Method creates request state; `select` returns `ImageTokenSelection` | Values/layout by position; native layer boundaries, masks/positions/cache, DeepStack or AnyRes repair and replay |
| [Exact audio selection](../../examples/compression_extensions/first_k_audio.py) | `Strategy.compress`, reusing the existing budget | Projector attachment, count planning, placeholders, and M-RoPE |
| [Audio merging](../../examples/compression_extensions/ltbm_audio.py) | Required grouping/aggregation rules and method parameters | Original grouping/merging replay and audio layout |
| [Video Projector](../../examples/compression_extensions/stride_video.py) | Callable method and `replay(features, result)` | Video layout, backbone bridge, signal-capture lifecycle, Qwen3 bypass integration; VQToken/FastVID/VisionZip share this executor |
| [Video tokens and decode KV views](../../examples/compression_extensions/stride_recent_video.py) | Token method, `replay`, per-cache `new_decode_policy` | Prefill layout, single-token decode, native RoPE, full cache writes, and sparse read views |
| Qwen3 Attention/FFN replacement | Method `plan` and `build_replacement`, or an existing `factory` rule | Module location/replacement, parameter ownership, duplicate-install checks, and rollback |

These interfaces differ because of actual request-state, exact-budget, and bypass-replay requirements. Reusing one mechanism
does not require learning or rewriting the others. Examples retain existing `researcher_*` algorithm identities, but their code
lives in `examples` and does not import test modules.

A pure image-selection method only returns image positions to retain in the current sequence, for example:

```python
from omnispeed.compressors.image import ImageTokenSelection

return ImageTokenSelection(kept_image_indices=selected_positions)
```

Positions index the current full sequence. The executor preserves order, all text, and protected structural tokens,
then produces compressed values, removed indices, and `LayoutDelta`. Algorithms may add scores and diagnostics without depending on
`FastVResult` or reimplementing gather. Built-in FastV uses this shared processing too. Merging and history-based selection
still return the results they actually need; a set of indices alone cannot express numerical aggregation.

When model signals are needed, first select a matching Method/Call in `compressors/image/decoder_selection.py`.
The method declares scoring sources and application positions; the provider delivers signals. A request's Call holds temporary tensors and decisions,
releasing signals after selection. Checkpoint recomputation replays decisions without rescoring, reselecting, or merging again; incremental decode
follows the corresponding cache rules. Existing execution mechanisms still maintain Qwen3 DeepStack, layout, and gradient constraints.
See the [Image LLM execution reference](../reference/compression_execution.md#sources-application-and-recomputation-for-image-compression-within-llm-layers) for interfaces and algorithms.
Implement `prepare(runtime)` for checkpoint resources: load and validate before hooks are installed; position planning does not load resources.

Qwen3 Attention/FFN replacement also installs through Algorithm, Variant, Binding, and Session.
New recipes select methods with `algorithm`, retaining `config.strategy` and `schedule.targets`;
replacement parameters attach to the model before optimizer creation. To change module construction, first use the existing
[`operation.rules.factory`](../../examples/compression_rules/README.md#qwen3-vl-模块替换).

Video Projector methods are created by a no-argument `strategy_factory()`; both compression and replay receive `config`
and `rules`. Replacing an algorithm does not require installing hooks or reimplementing DeepStack. Choose a mechanism with the appropriate
capture when encoder signals are needed. A KV-view policy's `plan_view` returns retained positions for this step. The mechanism keeps full
physical KV and does not claim reduced cache storage. A new cache representation requires its own physical integration.

### Structural Positions, Request Phases, and State

LLM/Decoder denotes model structure. Prefill processes a generation prompt, decode generates incrementally,
and teacher-forced training is a direct forward; not every `forward` is prefill. `generate` includes
prefill and decode. The mechanism must explicitly state where a method changes tokens or KV.

Learnable parameters belong to the model, per-request signals/decisions to the request, and generation history to the corresponding cache. Training recomputation
uses saved decisions without advancing dynamic selection again. See
[state ownership](../platform/architecture.md#3-stages-and-runtime) and
the [method execution reference](../reference/compression_execution.md).

## 4. Register Your Method

The Section 2 shorthand applies to strategy replacement retaining the existing plan, budget, and configuration rules. For a different plan, parameter
rules, or execution interface, pass `AlgorithmDescriptor` to the same `register_method`, explicitly providing
the mathematical kernel, operation semantics, position type, and configuration validation. See the [image example](../../examples/compression_extensions/image_selection.py).
`variant` defaults to a name based on the method and target modality; it can also be specified explicitly.

Load your module through `pipeline.extensions: [my_research.methods:register]`. It registers only in this
experiment's registry, without changing the global catalog; every native worker must be able to import it.

### What to Reuse and What to Declare

- `algorithm`: a string reuses the source's plan and configuration; `AlgorithmDescriptor` declares these semantics yourself.
- `reuse_bindings`: explicitly choose compatible model integrations to borrow, retaining physical targets, structural handles, phases, and installation dependencies.
- `strategy_factory`: replace a strategy exposed by an existing executor; alternatively provide `executor_factory` and explicitly connect the execution family's method interface. Choose one.
- `config_defaults`, `config_validator`, `supported_rules`, `conditioning_modalities`, `position_resolver`: declare only what the new method uses; these algorithm settings are not copied from the original by default.

The helper generates standard Algorithm, Variant, and Binding objects. Physical conflict restrictions still apply: reuse does not allow arbitrary
method combinations or inherit the original method's SupportUnits or validation results.

Full low-level declarations remain available through `registry.register_algorithm/variant/binding`. Read the
[four-layer architecture](../platform/architecture.md#2-four-layer-capability-model) and
[capability contracts](../../omnispeed/compressors/contracts.py) only when a new mechanism needs them. A valid research method need not register a SupportUnit before running.

## 5. When to Modify the Framework

Describe the actual behavior missing from the existing mechanism, then change the responsible layer:

| New requirement | Change location |
| --- | --- |
| Add a backbone to an existing algorithm | New backbone Binding and physical adaptation, reusing the algorithm |
| Add a modality or joint audio-video | Variant describes actual target/conditioning/preserved modalities and alignment; Binding connects the streams |
| New signal, layer position, or bypass behavior | Corresponding provider/controller, with explicit collection and consumption timing |
| New cache representation or decode state | Actual cache/Attention interface; a token LayoutDelta does not replace KV storage |
| New structural replacement or quantization module | Actual prepare/load/save/restore attachment points; install required parameters before optimizer creation |

Quantization is still an integration design; registering a name alone
does not implement it. Enabling two separate single-modality methods is not joint audio-video compression either.

For concrete maintainer call chains and edit locations, see [runtime troubleshooting](3_troubleshoot_runtime.md#find-the-responsible-code-by-change-type).
Keep new code on existing session, backend, and artifact paths; do not create another Trainer or runner for a method.

## 6. Complete Research Iterations with Sufficient Validation

Start with a small deterministic mathematical example: given inputs, specify expected indices, groups, values, or budgets.
Then choose an existing native integration regression for the execution family and verify that the method actually runs and preserves layout.

| Change | Required validation |
| --- | --- |
| Algorithm/rule only; physical mechanism unchanged | Your mathematical assertions and a representative integration for the family |
| New position, state, or bypass handling | Changed layout, request/recomputation, or cache behavior |
| Claim training support | Finite loss, target gradients, parameter updates; full training resumption also requires saving and continued updates |
| Claim quality or efficiency improvements | Baseline/compressed evaluation or profiling under the same protocol |

Existing research-entry regressions are in
[test_researcher_extension_contract.py](../../tests/unit/test_researcher_extension_contract.py),
Reuse native integration cases for the target modality when validating integration.

Keep runnable experiments separate from formal support claims. Record real evidence for the exact backbone/modality/phase before publishing support. Missing historical evidence is not
a reason to block research; interface mismatches and actual invariant failures still require direct fixes.

## 7. Minimum Evidence by Execution Family

Apply the following requirements to mechanisms actually changed by the new method. Real-checkpoint checks require corresponding resources; explicitly record unrun checks as unverified. Claim training, quality, or efficiency only with the relevant evidence.

### 7.1 Projector Token

New methods have different requirements from already validated methods. At minimum:

1. Small, manually checkable kernel/Strategy tests: scores, budgets, selection/merging, identity, and ordering;
2. Isolation across audio units and concatenated/per-item Projector-call tests;
3. Agreement between plan budgets and runtime output lengths per audio item;
4. Qwen CPU contracts: consistent score alignment, Projector site, placeholders, M-RoPE, and reports;
5. Real-checkpoint forward/generate smoke tests;
6. Only when claiming training, add finite loss, non-zero target gradients, and checkpoint/reload evidence.

These detect algorithm errors, cross-media contamination, budget errors, backbone integration errors, and training-graph errors respectively.
Fix only the responsible layer when a check fails; do not rewrite the entire shared Controller because a new algorithm failed.

### 7.2 Encoder Token

New methods have different requirements from already validated methods. At minimum:

1. Small, manually checkable kernel/Strategy tests: scores, selection, exact budgets, identity, and ordering;
2. Isolation across audio units and chunks;
3. Agreement between planned and runtime per-layer lengths;
4. Qwen CPU contracts: consistent pooler, placeholders, M-RoPE, and reports;
5. Real-checkpoint forward/generate smoke tests;
6. Only when claiming training, add finite loss, non-zero target gradients, and checkpoint/reload evidence.

These detect algorithm errors, cross-media contamination, length-planning errors, backbone integration errors, and training-graph errors respectively.
Fix only the responsible layer when a check fails; do not rewrite the entire shared Controller because a new algorithm failed.

### 7.3 LLM Token

A new method requires at least:

1. Manually checkable score, length, Top-K, and identity tests;
2. Isolation of target/conditioning/preserved token roles;
3. Multiple audio units and batch layouts;
4. Consistent masks, positions, labels, and physical widths at every stage;
5. One prefill, multiple decodes, and KV-cache behavior;
6. Real-checkpoint generate;
7. Backward and checkpoint replay/reload when claiming training.

### 7.4 Static LLM Operation

A new selector requires at least:

1. Expected source-layer indices for a small model;
2. Rejection of invalid indices, duplicate indices, and removal of all layers;
3. Correct source→result mapping, configuration, and parameter counts;
4. Generate and backward on the rewritten model;
5. An optimizer without removed parameters;
6. Transformers export, reload, and generate after reload.

Dynamic or hybrid Operations cannot use this evidence as proof of their support. Build independent SupportUnits and validation around their actual decision timing, gate/skip, cache,
and export policies.
