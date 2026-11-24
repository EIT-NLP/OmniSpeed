# Qwen2.5-Omni Audio Compression v2 Execution Families

English | [简体中文](audio_execution_families.zh.md)

> Type: Backbone-specific Reference
>
> Scope: Qwen2.5-Omni AudioLLM method contracts and four execution families
>
> Current status: current multimodal v2 path

This is not a second method-development tutorial. The sole end-to-end tutorial is
[Develop Compression Methods](../guides/2_dev_compression_method.md); this reference records only Qwen
Binding sites, `executor_family`, lifecycles, and invariants. Capability status and actual
execution evidence are maintained in [Qwen2.5-Omni Status](../support/audio/status.md).

## 1. Method Identity, Execution Families, and Evidence

Qwen audio methods use exact identities:

```text
AlgorithmDescriptor
  -> Audio ModalityVariantDescriptor
  -> Qwen2.5-Omni BackbonePlacementBinding
```

SupportUnits record status/evidence by algorithm, variant, backbone, modality, and phase.
They neither select executors nor gate valid research. Extensions without support records may run
on implemented mechanisms without gaining active status. Query current exact capabilities:

```bash
omnispeed discover --backbone qwen25_omni --modality audio
```

Configuration `plugin` is the algorithm ID and must equal `algorithm` in resolved Qwen v2 stages.
Projector is generalized: all compression after Audio Encoder output and before LLM input belongs here.

| `executor_family` | Physical boundary owned |
| --- | --- |
| `projector_token` | Audio Encoder output, before/after Projector |
| `encoder_token` | Audio Encoder layer boundaries or after MHSA residual/before FFN |
| `llm_token` | Thinker decoder boundaries or post-Attention, prefill selection/layout replay |
| `llm_operation` | Thinker LLM structural rewriting during `prepare` |

Bindings, position resolvers, and evidence separately describe original positions, movable positions, and actual validation.
See [candidate methods](../support/audio/candidate_methods.md) for research-path restrictions.

## 2. Single Runtime Path

```text
v2 YAML stage
  -> definition validates algorithm / variant / binding
  -> executor / interface / phase / physical contract validation
  -> RuntimeCompressionDispatcher / CompressionSession
  -> Qwen Binding executor factory
  -> projector_token | encoder_token | llm_token | llm_operation
  -> runtime metadata / Manifest
```

Built-in declarations reside in `omnispeed/compressors/audio_multimodal_registry.py`, aggregated by
`builtin_multimodal_compression_contracts()`. External research methods explicitly register through
`pipeline.extensions: ["package.module:register"]` into independent per-run registries;
registration functions receive registries without scanning directories or modifying global built-ins. Qwen executor factories are in
`omnispeed/backbones/qwen25_omni/v2_compression.py`.

Ordinary configurations may specify only algorithms/exact Bindings and required phases/parameters. Resolution fills only uniquely
determined identities, modalities, and position families. Multiple valid variants, families, or phases require explicit selection,
never guessing by candidate order. Expanded and fully explicit configurations share definition validation.

Algorithm Specs and strategy factories normalize parameters and reuse validated semantics;
they are v2 Algorithm/Binding internals, not a separate registration/runtime path.
New research methods need no paper-name branches in catalog, lmms-eval, ms-swift, or shared sessions.

For generic relationships among `generate`, training `forward`, prefill, decode, and `prepare`, see
[phases and state](../guides/2_dev_compression_method.md#structural-positions-request-phases-and-state).
Qwen-specific constraints:

- Projector/Encoder methods run on initial prompt processing; decode does not rerun Audio Encoder;
- LLM Tokens select/merge only at specified prefill layers; decode reuses established short KV layouts;
- LLM Operations materialize statically post-load/pre-runner/pre-optimizer;
- No Audio Encoder-specific Analysis Probe exists; shared probes observe Thinker/LLM audio tokens;
- Talker and Token2Wav are outside this compression path.

## 3. Projector Token executor

Reusable sites:

| Target site | Input tensor | Hook |
| --- | --- | --- |
| `audio_encoder_output_pre_projector` | After pooler and `ln_post` | Projector pre-hook |
| `audio_projector_output_post_projector` | After `audio_tower.proj` | Projector forward-hook |

Algorithms/strategies own scores, segmentation/merging, and exact budgets;
`Qwen25OmniAudioCompressionController` owns independent audio-unit splitting, attention capture,
length checks, placeholder/M-RoPE legalization, autograd, and telemetry. New methods of this family should not add
algorithm-name branches to `audio_compression.py`.

Qwen audio Projector preserves temporal order/token counts across projection, though feature widths may differ. All seven existing
Projector methods can choose either site through `operation.target_site`, retaining original defaults.
Attention scores retain their original Encoder source. FastSLM HTA constructs trainable modules at actual boundary widths,
rejecting incompatible old checkpoint shapes. UnSeg no-grad precomputation and actual compression read features at the same
site, planning placeholder counts by natural peaks rather than fixed budgets.

With Encoder compression, UnSeg precomputation runs inside the prepared upstream request and reuses provider
batched-audio packing. Attention rules use actual scoring-site chunk/audio layouts. If Encoder compression follows capture,
retain only normalized inputs at the original scoring layer, map them through compression replay, and compute importance once
in the final layout with the original scorer. A private layout callback notifies after checkpoint return, without
mutating request state during backward recomputation. Standard recipes without upstream compression keep original capture paths.

LTBM reuses the same Encoder/LLM layer-adaptation interface. It computes local cosine from application-boundary features,
with `requires_layer_input=False` and no independent Q/K scoring layer. Original Projector kernels/replay share
per-round equal-mean value computation; layer adapters retain only source→destination decisions per round for replay and pending-score-source
mapping. LLM absolute positions inherit actual destinations; Encoder budgets remain per chunk.

Segmentwise uniform/random branches reuse this adapter, deriving external-score requirements from resolved
specs. Selection indices directly form replay plans for recomputation and downstream score alignment;
original Projector selection, segmentation, and reporting remain unchanged. LLM value transforms receive `audio_unit_index`
to preserve per-audio random seeds; Encoder uses chunk indices.
With layer-budget adapters, Encoder planning sets `defer_token_budget`, letting original plugins first provide
unshortened spans before adapters compute final pre-pooler chunk budgets. Segmentwise does not first apply
`paper_floor` checks to post-projection lengths. Requests do not retain requested-count fields for temporary budgets.
Default Encoder-Attention Segmentwise is integrated into Encoder: rules declare available families by actual spec;
adapters provide fixed scoring-layer indices and Q/K probes, returning per-chunk scores to original Segmentwise
selection. Controllers separate rule-stage indices from actual scoring layers, sharing one mapping for capture, normalization, scoring, availability,
and reports, without changing default scoring layers for the original three Encoder rules.
SA-MAP reuses both layer families with a fixed penultimate scoring source, retaining merge/prune importance by actual
position. `sa_map_audio_importance()` shares original Q/K and attention reduction. Projector/LLM
uses actual two-frame pooling with odd-query exclusion; Encoder uses unpooled chunk scores.
Intra-layer scoring passes two-column tensors ordered merge, prune; standard Projector Mapping interfaces
remain. LLM fixed-source components synchronize both columns' upstream layouts using the single-score reference lifecycle.
Rule replay-plan factories receive current `scores`, retaining only original groups, merge importance, and final selection;
`merge_sa_map_groups()` shares all groups' weighted value paths between original kernels and recomputation, then applies original selection,
preserving nonreentrant checkpoint graphs. Replay neither regroups/reruns DPP nor replaces weighted merges with equal means.
Default LLM Segmentwise uses real Encoder references through `AudioAttentionReference`.
This component owns only cross-module score capture/request state; original LLM controllers/strategies still compress.
It reuses Encoder layout notifications, chains a Projector notification, and restores callbacks on removal. Original Q/K
scores become per-audio scores through pooling; subsequent selection/merging synchronizes via rule `map_reference()`.
Six Projector rules with indexed/segmentation/merging correspondence are integrated. HTA's nonlinear, multihead, multiscale
query network defines no fixed Encoder-token importance transfer, so combinations passing through nonidentity HTA after
score capture fail explicitly. HTA before scoring sources or identity may combine. This limits fixed-reference
inheritance, not HTA placement. Repeated LLM application reads references by absolute position; source features/score tables release after requests,
and recomputation reuses integer selection plans. Configuration requires `audio_encoder` and `llm` handles; records include
`encoder_score_layer_zero_based`, separate from LLM `score_layers_zero_based`.

HTA also supports Encoder/LLM layer boundaries through TemporalResampling and existing query kernels.
Three controllers share registration/refresh helpers. Projector retains original module names; layer modules append
`_encoder_token`/`_llm_token`, constructing at actual widths before optimizer creation and following registered children
after trainer replacement. Encoder runs per chunk; LLM windows per audio unit, using evenly spaced original positions as query anchors.
Anchors serve M-RoPE, not old-token identities. HTA checkpoint replay preserves the same learnable-network
graph. With frozen-backbone HTA training, Encoder enables hidden-input gradients before checkpoints containing trainable modules;
LLM installs an input hook before native layer checkpoints. Backbone parameters stay
frozen and hooks uninstall. Independent reference mapping is separate from replay; network recomputation is not linear transfer of old importance.

### Projector Physical Invariants

- `input_features`, `feature_attention_mask`, and complete Audio Encoder lengths stay unchanged;
- Audio units are independent and never share budgets/scores;
- Received attention is computed independently within native Qwen chunks, never fabricated across chunks;
- Encoder scores map correctly to post-pooler Projector token granularity;
- Per-audio runtime output lengths equal planned `keep_count`;
- Selected indices and output hidden states retain temporal order;
- Projector calls/concatenation splits match planned audio units;
- Projector audio-token counts, LLM placeholders, and M-RoPE input lengths agree;
- Identity (`keep_ratio=1`) preserves original tensor semantics;
- Retained/merged training value paths preserve autograd.

These are Backbone Binding/Controller contracts, not the Segmentwise algorithm itself.

## 4. Encoder Token executor

Reusable sites:

- `audio_encoder_layer_post_mhsa_pre_ffn`: compress after native MHSA residual, then run FFN on the shorter sequence;
- `audio_encoder_layer_output_post_block`: compress after a full block, passing updated `cu_seqlens` onward.

Algorithms/strategies provide active layers, per-layer output lengths, identity conditions,
`compress()` and `replay()`. Scored rules add `probe()` for scoring context. `compress()` selects/merges at the supplied boundary,
returning features, chunk lengths, reports, and replay plans; `replay()` only applies plans.
`Qwen25OmniEncoderCompressionController` owns Attention, residuals, FFNs, variable-length encoder
loops, chunk boundaries, pooler minimum lengths, gradient-checkpoint replay, and reports.
All three existing rules select either site through `operation.target_site`, retaining defaults.
`operation.layers` separately sets application layers; full-layer `layer_edge: before` normalizes to previous-layer
output, with 0 representing initial input before the first layer. Original active layers still determine scoring and stage budgets.
Application cannot precede required scoring-layer input. While delayed, pending features follow other selections/merges
and release after use; checkpoints replay decisions without rescoring or retaining full scoring features.
UniSamp/UniAvg also support Encoder sites with explicit `operation.layers`, declaring
`requires_layer_input=False` and reusing original sampling/pooling independently per native chunk,
with the same compression factor at each layer. Adapters handle only chunk budgets/post-pooler placeholders;
configurations unable to produce one pooler output fail during preparation without rewriting rule budgets.
UnSeg shares the interface, with unknown chunk outputs `None`. Preparation enables the controller
request and performs no-grad natural segmentation in the same Encoder loop, using actual lengths for pooler/
placeholder planning before legalization. Precomputation saves/restores RNG, uses native audio packing,
and validates once counts are known. Real forward recomputes natural segmentation and checks planned counts. Checkpoint closures retain
actual lengths/original segments; backward replays means without redetecting peaks. Upstream layout notifications still
carry only rule plans for downstream reference mapping; no second preplanning executor is needed.
This is the current v2 protocol; extensions register the same Algorithm/Variant/Binding contracts and reuse actual families.

Every audio unit must retain enough Encoder tokens for pooling. Runtime lengths must match plans;
`cu_seqlens`, feature lengths, projector outputs, placeholders, and M-RoPE counts must
converge on one layout.

### Encoder Physical Invariants

- Independent audio units, without shared budgets;
- Independent Encoder chunks, without cross-chunk merges/drops;
- `sum(chunk_lengths)` equals current hidden-state token count;
- Per-layer output lengths equal planned `output_lengths()`;
- Temporal output order;
- Enough final tokens per audio unit for pooling;
- Post-pooler audio counts, placeholders, and M-RoPE lengths agree;
- Merged training values preserve gradients; discrete selection may be nondifferentiable;
- Gradient-checkpoint recomputation reuses one deterministic length plan.

These are Backbone Binding/Controller contracts, not the A-ToME paper algorithm itself.

## 5. LLM Token executor

Audio-Pyramid retains audio tokens progressively after configured decoder layers using received attention
from instruction queries to audio keys, restoring temporal order. FastAdaSP and HeadRouter
share `llm_token` while retaining separate semantics/evidence.

Algorithms/strategies provide stage layers, lengths, and metadata. Scored rules additionally provide
audio scores/index selection; value transforms provide compression/replay. UniSamp/UniAvg reuse this family through explicit
`operation.layers` and LLM sites with `requires_layer_input=False`,
without capturing layer inputs or constructing unused scores. Original Projector strategies/kernels still perform sampling/pooling.
LLM adapters handle per-audio multistage budgets, absolute positions, and replay; standard Projector recipes remain unchanged.
UnSeg also uses this interface; `output_length()` returns `None` for feature-dependent budgets.
`merge_audio_tokens()` reuses natural-peak segmentation/means; controllers read actual counts
and repair subsequent layouts using each segment's first-token absolute position. Recomputation replays segments only.
LLM plans retain unknown counts (`null`) without inventing fixed ratios or running Projector preflight.
Original Projector mode retains site-specific preplanning; Encoder preplanning is described above.

`Qwen25OmniLLMTokenCompressionController` owns:

```text
Prefill layer i
  -> save original scoring-layer inputs; initial-boundary compression may precede layer-0 Attention
  -> adapt causal mask / M-RoPE / cache_position to the layer-entry layout
  -> native Attention/residual; compress before FFN for within-layer positions
  -> native FFN/residual; compress after the complete layer for inter-layer positions
  -> save absolute positions and semantic layout for next-layer entry

Decode token t
  -> no reselection or repeated compression
  -> adapt masks to each layer's compact prompt KV length
  -> native DynamicCache appends the current Token
```

The `preserve_absolute` policy retains original three-axis M-RoPE for surviving tokens; physical compaction
does not rewrite later text positions. Training selection may use `no_grad`, but hidden gathers must not detach;
checkpoint backward replays selection layouts or saved weighted-merge plans without rescoring or reporting again.

`operation.layers` controls applications; `operation.layer_edge=before` normalizes full-layer sites to previous-layer
outputs, with 0 as initial input, not a separate executor. Original stage layers retain scoring/budget
semantics; `LayerPosition` describes actual boundaries only. Executors separately retain layer-call inputs, actual Attention inputs,
and compressed result layouts to align initial compression, recomputation, and per-layer KV lengths.
Capture scoring inputs at source layers and map by current absolute positions; HeadRouter always uses initial embeddings/original probe-layer weights.
Reject applications before required source-layer inputs rather than invent future features. Examples are in the main usage guide.

Analysis reads effective semantics at layer entry. After compression at layer 8 exit, observe post-compression representations
at layer 9; do not combine layer 8 pre-compression Attention/FFN widths with compressed layer outputs
in one record.

### Audio-Pyramid Per-layer Layouts and Positions

#### 2.1 Decoder Layers May Have Different Prompt Lengths

Defaults compress after zero-based `[8, 17, 26]` with `keep_ratio=0.5` per stage. Starting from 25 audio
tokens, current rules use `ceil` with minimum 2, producing:

```text
25 → 13 → 7 → 4 Audio Token
```

Non-audio tokens remain. Layers 0–8, 9–17, 18–26, and 27 onward see different physical
prompt lengths, so one mask update before LLM input is insufficient.

#### 2.2 Select during Prefill, Never Again during Decode

`generate()` prefill builds per-layer KV caches from the full prompt. Audio-Pyramid removes audio hidden states at stage-layer
output boundaries, yielding different downstream prompt KV lengths. During decode:

- Do not recompute instruction→audio scores;
- Do not compress audio tokens again;
- Append new tokens incrementally to each layer's compact KV cache;
- Rebuild decode masks from that layer's prefill-entry layout.

Decode reselection would change existing KV topology, unsupported by current contracts.

#### 2.3 Preserve Absolute Positions, Not Renumbered Sequences

Physical tensors compact, but retained tokens keep original absolute three-axis M-RoPE positions. Controllers store
current-slot → original-position mappings in `current_positions`, gathering:

- `position_embeddings` / `position_ids`;
- Prefill/decode attention masks;
- Training labels;
- instruction/audio semantic mask.

`cache_position` describes physical cache writes and is rebuilt at compact widths when necessary. Do not conflate
it with retained semantic absolute M-RoPE positions.

## 6. LLM Operation executor

`structured_llm_layer_pruning` removes whole layers. SPADE Operation-Only selection comes
from explicit/precomputed indices, excluding WLI automatic selection, teachers, distillation, head/FFN pruning,
and Talker.

Qwen OperationApplier centralizes ModuleList rewriting, `layer_idx` reindexing,
`num_hidden_layers`, parameter counts, and old-to-new mappings. Static head/FFN-channel
pruning has different shape coupling and requires target-kind contract extensions; dynamic skipping/gating/
routing needs forward/generate lifecycles, not disguised `prepare` static rewriting.

`prepare` follows original checkpoint loading, so first conversion does not lower initial loading peaks. Only
separately exported structural checkpoints reduce constructed layers on subsequent loading. Minimal smoke tests may validate
rewriting, generate, and backward without exporting large 3B checkpoints; checkpoint
reload claims still require independent export/reload evidence.

### Static Structural Rewriting and Reload

#### 2.1 First Conversion Still Loads the Complete Original Checkpoint

Current order:

```text
from_pretrained: load complete original model parameters
  → prepare: remove complete Thinker layers specified by configuration
  → generate, or create optimizer and train
  → optionally export the pruned checkpoint
```

First conversion therefore does not skip disk loading of removed-layer parameters. Direct loading of smaller structure occurs on
reload after export. Parameters excluded from final models/optimizers must not be described as parameters never loaded
from the original checkpoint.

#### 2.2 Eval and Train Use Their Prepared Models

- Eval: runner calls `generate()` on the shallower prepared model;
- Train: ms-swift rewrites before Trainer/optimizer creation, then ordinary forward/backward;
- Operations neither reexecute each forward nor vary per sample;
- Current rewriting is irreversible; `uninstall()` does not restore removed modules.

This covers current static execution only. Dynamic skip/gate prepare should install controllers, with decisions during
forward/prefill/decode, rather than copying this structural rewrite.

## 3. From Layer Indices to Reloadable Models

#### 3.1 Strategies Produce Semantic OperationActions

`StructuredLLMLayerPruningStrategy.plan_operations()` validates layer ranges and prevents removing all layers, then
produces per source layer:

```text
op=prune
target_scope=llm
target_kind=layer
module_path=llm.layer[source_index]
apply_mode=structural_rewrite
shape_effect=remove_module
requires_checkpoint_export=True
```

SPADE currently accepts only `selection_source=explicit/precomputed`. New papers producing whole-layer
indices should reuse the same Action/Applier, not paper-specific Qwen removal code.

#### 3.2 Qwen OperationApplier Materializes Structure

`Qwen25OmniOperationApplier` centrally:

- Validates fields, semantic paths, index ranges/uniqueness;
- Builds a retained-layer `ModuleList` from `thinker.model.layers`;
- Reindexes retained `self_attn.layer_idx` consecutively;
- Updates relevant `num_hidden_layers` and layer-type configuration;
- Records source→result mappings and parameter reductions;
- Validates consecutive state-dict layer indices;
- Returns irreversible `OperationApplyResult`.

Appliers do not decide importance. Changing selection algorithms without changing target/action semantics should not change appliers.

#### 3.3 Export/Reload Completes Static Operations

In-memory `36 → 33` layers with working forward do not fully establish static compression; export and reload are required:

```text
rewritten model + processor + apply_result
  → export_qwen25_omni_operation_checkpoint()
  → thinker_only Transformers artifact
  → operation_compression_manifest.json
  → reload model/processor from the export directory
  → consistent layer count/config and contiguous layer_idx
  → generate after reload
```

Qwen exports currently require `thinker_only`, disable Talker, and copy `spk_dict.pt` required for provider reload.
Manifest/hash is part of the existing export contract identifying file sets and reload artifacts; new similar
selectors need no separate exporter.

## 7. Add Similar Qwen Methods

First follow the general guide for Algorithm/Audio Variant, then complete Qwen-specific work:

1. Declare Algorithm, Audio Variant, and Qwen Binding in research `register(registry)` and load through `pipeline.extensions`; consolidate into `audio_multimodal_registry.py` when integrating built-ins.
2. Reuse families: `executor_family`, `strategy_factory`, `exclusive_runtime_slot`, `prepare_after_slots` are explicit execution fields; `targets` declares sites/handles and `metadata.required_runtime_context` describes request context. Do not hide execution control in metadata again.
3. Declare Specs, Variant defaults/validation, and actually consumable `supported_rules`; omit only uniquely inferable identities.
4. Validate numerics/replay, contract projection, executor lifecycle, and necessary real-model checks for declared training/generation/restoration scope.
5. Create/promote exact SupportUnits when formally claiming validated support; this does not gate earlier valid research runs.

Modify shared executors only for new physical positions, state, or structural shapes. New methods need no
changes to `RuntimeCompressionDispatcher`, lmms-eval, ms-swift, or new Descriptors.

## 8. Representative Configurations and Validation Entry Points

| Execution family | Representative method | Eval configuration | Main tests |
| --- | --- | --- | --- |
| Projector Token | Segmentwise Top-K | `configs/eval/lmms_eval/qwen25_omni_aud_segmentwise_topk.yaml` | `test_qwen25_omni_audio_compression_{cpu,gpu_smoke}.py` |
| Encoder Token | A-ToME | `configs/eval/lmms_eval/qwen25_omni_aud_atome.yaml` | `test_qwen25_omni_encoder_compression_{cpu,gpu_smoke}.py` |
| LLM Token | Audio-Pyramid | `configs/eval/lmms_eval/qwen25_omni_aud_audio_pyramid.yaml` | `test_qwen25_omni_llm_{token_cpu,level_compression_gpu_smoke}.py` |
| LLM Operation | SPADE Operation-Only | `configs/eval/lmms_eval/qwen25_omni_spade_operation_only.yaml` | `test_operation_compression.py` and LLM-Level integration |

See [Eight-method Contracts](audio_methods_contract.md) for original recipe identities
and adaptation boundaries; discover/evidence determine current support. Physical constraints for the four families are in
[Projector](#3-projector-token-executor), [Encoder](#4-encoder-token-executor),
[LLM Token](#5-llm-token-executor) and
[LLM Operation](#6-llm-operation-executor).

In addition to generic validation, Qwen must confirm:

- Exact Algorithm/Variant/Binding agreement, without recording missing evidence as formal support;
- Current provider structure matches Binding sites;
- Valid Encoder/Projector chunks, poolers, placeholders, masks, M-RoPE;
- Valid LLM prefill/decode, absolute M-RoPE, KV cache, labels, layer-entry layouts;
- Consecutive Operation layer indices and synchronized configuration, plus independent export/reload evidence when claimed;
- Eval/train/analysis Manifests trace actual identities, existing SupportUnit evidence, and available runtime metadata, honestly retaining absent support records.
