# Compression Mechanisms and Method State Reference

English | [简体中文](compression_execution.zh.md)

This page explains how existing execution mechanisms preserve scoring sources, algorithm state, model layouts, and checkpoint recomputation.
For steps to add a method, see the [researcher guide](../guides/2_dev_compression_method.md);
for application-position syntax, see the [compression position reference](compression_positions.md).
These rules describe the current implementation. A substep or exploratory configuration does not establish a new capability for the complete method.

## Audio execution families

The 14 Qwen2.5-Omni audio methods resolve the same complete four-level identity as ImageLLM. Audio Variants,
Qwen Bindings, and SupportUnits are defined in
`omnispeed/compressors/audio_multimodal_registry.py`; the general registry is aggregated by
`builtin_multimodal_compression_contracts()`. At runtime,
`omnispeed/backbones/qwen25_omni/v2_compression.py` dispatches each exact Binding to one of four
Qwen executor families:

| executor_family | Physical responsibility | Representative method |
| --- | --- | --- |
| `projector_token` | Selection, merging, or pooling between Audio Encoder output and LLM splice | Segmentwise Top-K |
| `encoder_token` | Variable-length execution within/between Audio Encoder layers | A-ToME |
| `llm_token` | Audio Token compression between Thinker prefill layers, with KV/position/labels repair | Audio-Pyramid |
| `llm_operation` | Static Thinker layer restructuring before runner/optimizer creation | SPADE Operation-Only |

New Qwen methods in these families follow these boundaries:

- Algorithm owns the algorithm plugin, configuration Spec, and reusable mathematical semantics;
- Audio Variant owns the audio target, conditioning/preserved modalities, and temporal/Token alignment;
- Binding owns executor_family, target site, required structural handles, and Qwen runtime context;
- The exact SupportUnit owns status and evidence for `forward`, `generate`, or `prepare`;
- Placeholder, chunk, pooler, M-RoPE, mask, prefill/decode, KV cache, labels, and structural renumbering stay in the Qwen executor/legalizer;
- Runtime, lmms-eval, and ms-swift do not add branches keyed by paper method names.

The Binding's `position_resolver` resolves configurable positions into an effective Binding copy. General v2 validation,
execution dispatch, and Manifest use the same resolver. Individual exploratory configurations do not change the standard registry.
Encoder strategies supply scoring context through `probe` and select or merge features at the given boundary through
`compress`; the Encoder executor controls Attention, residuals, FFN, and chunk/mask updates.

## Image Encoder and permanent output merging

Image ToMe uses the same resolution mechanism. `operation.targets.encoder_merge` controls only the
BindingTarget named `encoder_merge`; other structural restoration and final output merging steps remain. The three providers
choose a post-residual, complete-layer-output, or starting boundary within their original execution loops. Initial compression uses first-layer input scores;
Qwen2.5-VL and Qwen3-VL share the existing proportional Attention calculation, while the default Qwen2.5-VL path
still calls native Attention. Bare LLaVA callbacks continue to use the default complete-layer boundary.
`criterion.score_layer` specifies only the layer-input Key source for encoder_merge. Each provider samples in its original loop,
using ToMe's existing mass and LayoutDelta mapping references. Dense restoration at the end of Qwen2.5 layers and compact
cross-layer propagation in Qwen3/LLaVA follow their respective layouts; moving the application layer must not resample a fixed source.

Independent permanent output merging resolves `operation.targets.permanent_output_merge.target_site` through `tome_output_site`. All three backbones reuse the original output ToMe kernel, unit initial mass, budget, fixed Keys, and order-preserving rules. Qwen retains complete raw spatial groups and calls the same output function before or after the original merger as configured; Qwen3 reuses the same mappings for the main branch and DeepStack. LLaVA reuses raw AnyRes correspondence and content projection/newline restoration in its original packed callback. The original flow still computes the full projected QK reference and records its actual cost. Structural restoration only broadcasts existing Encoder mappings; original grid consumers constrain its position. This path supports only FORWARD without cache, not generation.

When combining public LLaVA callbacks, only one packed reducer may precede the Projector. Two consecutive pre-projector operations require tracking the second raw input and scoring-source layout; the first original mapping cannot be reused. This combination raises an explicit error. The order of the original single pre-projector operation and default post-projector ToMe is preserved. Ordinary experiment configurations remain subject to existing conflicts between methods.

## Sources, application, and recomputation for image compression within LLM layers

Here, LLM layer denotes a structural position. The shared image Token selection below runs during generation prefill or a direct forward pass;
training forward is described separately. Incremental generation decode reuses the selected state without selecting again.
The code retains its `Decoder*` and `decoder_*` names; see [terminology](../platform/core_concepts.md#structural-positions-and-generation-phases).

Image FastV configures its actual boundary between LLM layers through `operation.targets.decoder_prune_boundary`.
All three backbones reuse their original LLM layer loops and layout repair. With `config.prune_layer > 0`, the original
layer `prune_layer - 1` input Q/K source is retained; `prune_layer=0` retains random selection. Moving the application layer
does not move the source. A source may be sampled first at the same layer entry, but cannot read a later layer. The stack-end
boundary compresses between the last layer and final norm; Qwen3-VL preserves the order after that layer's DeepStack injection.
Caching remains compact-prefix: only caches already formed before the application boundary are compressed, and decode does not select again.
The pre-FFN position uses the shared `decoder_post_attention_boundary` to call Attention, normalization, and MLP
in each backbone's native order, inserting compression after the Attention residual merge. Module and complete-layer-output
hooks preserve actual call semantics, including device hooks. Each call owns its checkpoint
closure; the first forward stores only discrete decisions, and forward/recomputation replay the value computation graph with the same decisions,
without repeated scoring, layout updates, or cache updates. The boundary's compact-prefix includes KV already formed by the current Attention;
Qwen3-VL uses differentiable indexing to synchronize current and later DeepStack branches after the layer call and before injection.

Method objects, fixed scoring sources, per-forward state, and kernel calls for FastV, PyramidDrop, BTP, HalfV, TransPrune, DART, D²Pruner, FEATHER, IVC-Prune, FinePruner, SparseVLM, and PACT are centralized in
`compressors/image/decoder_selection.py`; parameter Specs remain in their algorithm files. Position planning and registered execution share `decoder_config.resolve_decoder_method_config`:
Variant defaults are overridden in order by explicit legacy parameters, `stage.config`, and parameters of the selected Binding; planning reads parameters without rewriting the stage.
Adapters read the method's Spec and positions directly; the three providers decide whether to apply selection through `application_positions`.
Q/K are captured only when requested by the method. Qwen3 positions, masks, cache, and DeepStack are updated inside the provider;
LLaVA registered methods and public callbacks share newline, layout, and cache repair. Public callbacks retain their own stage-recording semantics.
These methods record the actual application position in both `LayoutDelta.source_layout` and `result_layout`
as `application_position: {boundary, index}`. Scoring sources remain separately recorded in
`score_layers`; reading old run artifacts does not require rewriting historical records.

Pure selection may return `ImageTokenSelection`, whose indices identify image positions in the current complete sequence.
`execute_decoder_selection` uses shared materialization code to retain text and protected positions and construct differentiable gathers and
`LayoutDelta`; existing complete results continue through the original layout handling. FastV shares materialization while retaining the public
`FastVResult` type. This interface does not change merged values, request history, or checkpoint replay semantics.

The Method/Call signal interfaces are listed below. Providers own native projections; algorithms own scoring and decisions:

| Interface | Purpose and constraints |
| --- | --- |
| `capture_input` / `capture_output`, `output_hidden_layer` | Request native Q/K at a fixed layer or normalized features after a complete layer; DART combines both signals, while D²Pruner uses last-prompt-Token Attention at a fixed layer |
| `output_feature_layers` / `record_output_features` | Supply complete-layer features, layer modules, and native input RoPE; Qwen3 supplies them after DeepStack injection. FEATHER reuses scoring without RoPE, and IVC-Prune reuses coordinates and Value projections |
| `output_projection_layers` / `record_output_projection` | Specify the completed layer and projection-weight source; supply pre-RoPE Q/K and rotated Keys for PACT scoring and clustering |
| `prepare(runtime)` | Load and validate checkpoint resources before hook installation; position planning does not load them. D²Pruner calibration priors use this entry point |

Complete-layer feature callbacks run only on the first forward pass; checkpoint recomputation and incremental decode reuse existing decisions.
Call stores temporary signals without holding modules and releases them after consumption; request Tensors are not stored in method configuration.
PACT adds cluster mass to later layers' Attention masks through `prepare_attention_mask`; adapters install and restore
the Attention implementation according to `requires_eager_attention`.

DART and FastV share `decoder_token_operation` / `decoder_token_position` and the provider boundaries
above. DART captures Keys at a fixed layer entry and normalized hidden states after that complete layer, then calls the original selection kernel;
position resolution additionally checks that the complete-layer source is available. Fixed scoring tensors are aligned to the actual device at application time,
preserving original normalization, pivots, quotas, and pruning rules. Public factories and Manifest resolve positions from the final binding config;
equivalent boundaries continue to use original records. Moving a position only marks the applicability of historical evidence; it does not rewrite that evidence.

D²Pruner also reuses these boundaries and shares fixed-layer input Q/K capture with FastV. Existing Attention reduction
produces image scores, which the original D²Pruner kernel uses for prior debiasing and graph/pivot/MIS selection.
Prior model identity and scorer_layer validation remain tied to the scoring source, not rewritten according to the application layer.

IVC-Prune retains the original complete-layer-output V projection and that layer's RoPE coordinates; sampling is independent of application_position.
Call requests complete-layer observations through `output_feature_layers`, stores the signal, and consumes it;
the three providers supply native features. Default and exploratory positions share selection and repair, while recomputation only replays indices.
Qwen3 synchronizes current and later DeepStack branches before FFN and preserves injection order after a complete layer;
available positions depend on scoring sources and layout mappings. FEATHER uses its own schedules.

SparseVLM's Call uses `initialize` to select text raters once from initial embeddings, separating original scoring-layer entries from actual application boundaries.
Native RoPE Q/K and the causal denominator over all Keys are preserved for each source. If an earlier stage and a later source share an entry, apply the earlier stage before capturing the later source.
Later-source scores captured early merge column mass according to `LayoutDelta`; discarded columns no longer participate in later selection.
`decoder_layout_replay` fixes selection indices or merge membership from `LayoutDelta`. Pre-FFN
checkpoint recomputation replays the same decision, and later DeepStack branches use the same membership and aggregation rules.
PACT also uses this utility. SparseVLM retains `compact_prefix` and continuous positions; PACT retains
per-layer caches. Providers handle prefill and decode according to each method's actual cache and position policies.
Run records store scoring sources and actual application positions, including the actual positions of identity stages; historical evidence applicability follows existing rules.

PACT's Method/Call reuses the same application boundaries and per-layer caches. After the original scoring layer completes, the provider uses
the next layer's native projections to supply pre-RoPE Q/K and rotated clustering Keys; Call stores EUTI scores and Keys.
The actual application position only consumes this source. Pre-FFN checkpoint recomputation replays means using fixed cluster membership,
without rescoring or reclustering. Remaining Qwen3 DeepStack branches use the same membership mapping and retain branch gradients outside decision recomputation.
Cluster mass and proportional Attention belong to the current Call and apply to later layers of the current prefill / training forward pass;
incremental decode reuses existing caches without maintaining mass state across calls. The three backbones share `pact_attention_mask`;
LLaVA direct callbacks retain their original Q/K requests and reuse the shared method and layout repair.
Run records distinguish `score_layers` from `application_positions`; equivalent inter-layer expressions continue to reuse original recipe evidence.

HalfV and PyramidDrop reuse the same multi-stage selection, layout updates, and within-layer replay.
FinePruner's Method/Call also uses these execution boundaries: IAC applies the original LSH first-representative selection to application features; ARP requests native Attention at fixed layers through `capture_input`, with per-head scores held by Call.
If IAC occurs after an ARP source, Call maps captured per-head Attention using retained image indices. These probabilities must not be renormalized or replaced by scores from another layer. ARP releases scores after consumption, and Call manages stage state.
Qwen continuous positions and per-layer decode positions derive from the actual first application boundary; Qwen3 current and later DeepStack branches reuse the shared selection mapping. Original IAC/ARP recipe layer counts remain rule-stage identities, while layout and run records separately store `application_position`.
Cross-stage capability depends on the complete operation's input dependencies. Full FinePruner ARP requires LLM Attention; extracting its IAC substep as a new algorithm does not establish that the complete method can run in the Encoder/Projector.
TransPrune reuses the same selection and cache path. It captures TTV history snapshots and IGA computed using next-layer weights at original complete scoring layers; delayed application consumes only that stage's snapshot.
Its method object holds history, IGA, and selection results. `begin_transition()` requests native Attention/FFN
normalized inputs and module outputs only when needed; after the layer completes, the backbone returns observations through `record_transition()`. The backbone removes temporary hooks on exit.
After within-layer pruning, Attention TTV is computed over the original full domain before selecting survivors; FFN TTV uses the actual shortened domain.
`score_layers` denotes IGA sources; TTV accumulation layers remain specified by the method's `accumulating_layers`.
When compressing within a layer that is accumulating TTV, Attention and FFN each apply the original formula and softmax to their actual inputs. Only then are Attention visual scores mapped to the Tokens retained for FFN and added. Pruning Attention features before renormalization would change the original rule.
Each selection maps both global TTV history and snapshots of pending stages; no unconsumed TTV is collected after the final scoring source.
HalfV's two Attention scores and IVR complete-layer features remain fixed at their original sources. PyramidDrop scores after complete-layer output using next-layer weights.
Later-stage scores obtained early are mapped by the visual indices actually retained. Original layer arguments in callbacks preserve stage identity; `application_positions` determines physical execution positions.
PyramidDrop's `layer_local` cache policy checks caches for layers whose Attention has executed, allowing compression between layers or after residuals before FFN without rewriting existing KV.
Earlier Qwen3-VL compression reuses index mappings for remaining DeepStack branches; recorded DeepStack state is calculated from actual application positions.
The registered LLaVA PyramidDrop executor calls only actual stages.
Bare public callbacks can still be registered through `register_callback(PYRAMID_DROP_SITE, callback)`: declaring
`callback._mllm_algorithm = "pyramid_drop"` without the internal `_mllm_pyramid_schedule`
receives the original per-layer `LlavaDecoderLayerRequest` and original Q/K; `_mllm_prune_layers`
can restrict source layers. The original FastV bare callback's `_mllm_algorithm = "fastv"`, `_mllm_prune_layer`,
and optional `_mllm_score_source` are also preserved. These public forms are converted into explicit request adapters at registration;
registered methods and bare callbacks share native capture and application entry points.

Registered FastV, PyramidDrop, BTP, HalfV, and TransPrune on all three backbones execute through
`apply_decoder_selection`; Qwen2.5's `decoder_layer_loop` remains only as a semantic site name.
LLaVA also provides public callback adapters for FastV, PyramidDrop, and PACT; registered methods use the common execution entry point.

BTP's original callback layer argument and `schedule` retain rule-stage identities for matching original budgets;
`application_positions` independently determines actual physical boundaries. Providers capture scores at fixed source-layer entries,
call the same kernel at each actual position, and continue with existing cache, mask, position, and DeepStack mappings.
At a shared layer entry, an earlier application must precede source capture for a later stage. Moving all scoring to the start of the loop
must not change the compressed layout that sequential stages originally observe. FinalWipe neither samples Attention nor constructs future sources.

Nüwa's composite activation retains first-stage visual aggregation; `NuwaDecoderMethod` and Call manage
fixed second-stage scoring and selection, while providers handle native integration.
The released Attention is captured from the actual input of the original `stage2_after_layer-1`, using the original last-prompt
query and complete visible Key domain; random/cosine branches do not sample this source. Scores are released after selection;
recomputation only replays selection, and incremental decode does not repeat compression.
`decoder_target_site` describes only the second stage; composite registration passes visual aggregation and decoder selection
to their respective sites. Second-stage records set `source_layout.stage` to `stage2` and retain
`application_position`, the fixed `score_layer`, and the original RPME position description.
First-stage aggregation weights and RPME retain their original implementations. Remaining Qwen3 DeepStack branches, LLaVA newlines,
and caches follow the same layout repair; within-layer compression uses existing checkpoint replay.

FEATHER reuses the same decoder loop and within-layer residual function. The two resolved application_positions
map in order to the original spec.stage_layers; the kernel still computes budgets by original stage, while actual positions are recorded separately.
Call computes both scores without RoPE from requested complete-layer outputs, preserving the tensor and module contexts of the original rule callbacks.
Next-round scores already captured but not yet consumed are mapped by this round's selected_visual_indices; sources not yet captured
observe subsequent current features directly. Recomputation only replays selection, without rerunning stages or consuming scores again.

SGL activation constructs `SGLDecoderMethod` after the actual target depth is known, injecting the existing guide's
`consume_scores`. Call consumes scores once at the application position and invokes the original kernel; all three backbones reuse existing
layout repair, compact-prefix caching, and checkpoint replay. Guide loading and
attach/stage/consume/finish/detach remain managed by `SGLGuideController` and activation.
Application recomputation only replays selected indices without consuming guide scores again; incremental decode does not select again.
`prune_layer_fraction` retains only the default layer rule; target depth and explicit configuration resolve actual application positions.
This does not extend the original GENERATE support phase. Training compatibility validation still uses the existing GENERATE activation's
teacher-forced entry point.

RESTORE visual aggregation follows the original Projector path. Training forward and prefill construct
`RestoreAttentionState` from aggregation results: ordinary layers use actual cluster mass, while the first layer selects uniform or cluster mass
according to `first_layer_size`. Incremental decode only appends native positions and unit mass. All layers share calibration and
mask composition without repeating visual aggregation. Each provider's request context owns this state independently of diagnostic records.
Qwen M-RoPE axes, actual LLaVA AnyRes representative positions, and text continuation remain handled by the respective backbones;
RESTORE preserves native physical KV storage without additional KV pruning.

Algorithm Specs provide image method parameter names and defaults. Built-in registration reads Spec defaults, preserving
existing omission semantics for D²Pruner resource paths and single-image restrictions for FEATHER/IVC. Legacy direct entry points reuse
the Method's `legacy_config_keys`. Parameter precedence is legacy sections, then
`stage.config`, then binding configuration; unrecognized explicit parameters continue to raise errors. Research methods reusing existing executors
resolve configuration through their selected binding and own variant, without joining the built-in method table of the legacy entry point.

## Reusing audio methods across execution families

Projector/LLM adaptations of A-ToMe and Encoder Top-K/Progressive share compress/replay from the original Encoder rules,
reusing the two controllers' layouts and lifecycles respectively. LLM retains mask, position, labels, checkpoint, and cache
handling; Projector selects round by round at one projection boundary and passes cumulative indices to downstream layout observers. Each fixed Encoder
scoring layer reuses the existing AudioAttentionReference. Multiple sources install in order and uninstall in reverse, preserving the upstream
layout observation chain; Projector's own sources observe only upstream stages when installed. Plans convert counts, position policies, and lifecycles
according to actual audio spans and application families, rather than treating original Encoder budgets as execution results.

A-ToMe references store pooled Key vectors. Projector maps later sources with the method's replay each round and passes the original replay plan
returned by compression to downstream reference mapping; adapters do not reconstruct algorithm plans from diagnostic fields such as
`selected_pair_starts`. Plans are used only within the current layout observation chain and removed from public records after all observers execute.
Independent strategies may use their own plan types without inheriting A-ToMe or Encoder Top-K implementation classes.
The resolver checks the `compress`, `replay`, budget, representative-index, and scoring-source interfaces actually consumed by the executor.
After merging in a normal forward pass, LLM updates absolute position mappings for each Key source using the saved replay;
checkpoint recomputation reuses the original value graph without recapturing or updating sources. Scalar Attention sources retain
their original selection semantics; merged Keys must not be simplified to only the representative Token's Key.

Moving the application position must not implicitly move the scoring source. The LLM executor likewise uses resolved boundaries to choose
complete-layer output or post-Attention-residual execution and maintains training recomputation, labels, and caches.

Audio LLM first forward and checkpoint recomputation share `_run_compressed_layer`. Within-layer application directly
reuses `decoder_post_attention_forward` in `_decoder_boundary.py`, executing native
Attention → compression → FFN. It neither temporarily replaces MLP with zero output nor runs FFN normalization an extra time before compression.
Image and video `decoder_post_attention_boundary` also call this numerical implementation;
their callers still manage checkpointing and decision replay. The audio path retains outer Omni checkpointing
and Accelerate whole-layer device/offload hooks. Selection/merging mathematics, source scores, and replay plans remain owned by the method.
Layout adaptation returns only native kwargs that need changing. First-layer compression uses original RoPE without constructing mask/position copies
that would immediately be discarded. Incremental decode rewrites only the mask for existing caches and takes no unused hidden argument.

Variable-length samples use PyTorch `pad_sequence` directly. Preparation follows the tokenizer's left/right
padding; after LLM selection/merging, values are padded with zeros on the right and positions with `-1`. The merged sequence concatenates
uncompressed text and merged results in ordered audio spans; normal forward and plan replay share this process.

The same configuration resolver expands the complete Stage identity. Fields uniquely determined by method, backbone, and task may be omitted;
fields with multiple legal choices must be explicit. Execution validation uses actual contracts, not historical support evidence as a gate for research runs.
Query current validation status through `discover`; moving positions or changing rules does not automatically inherit original recipe evidence.

For detailed target sites, runtime semantics, and validation entry points, see the
[Qwen2.5-Omni execution-family integration reference](audio_execution_families.md).

## Video Projector and decode KV views

VQToken, FastVID, and VisionZip share `VideoProjectorExecutor` in
`backbones/video_projector.py`. The Binding's `strategy_factory()` creates a method object; the executor calls
`method(payload, config=..., rules=...)` and, when replaying Qwen3 DeepStack,
`method.replay(features, result, config=..., rules=...)`. Built-in kernels use this interface too.
Algorithms own decisions and numerical replay; the executor owns installation/release of video bridges, callbacks, and signal capture, layout records,
and side-branch application. FastVID/VisionZip retain their actual signal sources and diagnostics; custom methods or rules do not inherit
validation conclusions for original paper recipes. The [Stride video example](../../examples/compression_extensions/stride_video.py)
replaces the algorithm deciding which Tokens to retain without requiring a custom executor.

DyCoKe's combined Token and decode KV mechanism additionally requires a policy per cache.
`backbones/dycoke_video.py` owns prefill layout, native Query/RoPE capture, complete DynamicCache
writes, single-Token decode reads, and unloading; `compressors/video/dycoke.py` owns Token compression,
replay, visual Attention scoring, and historical decisions. `new_decode_policy(config=..., rules=...)`
creates a policy for each new cache; `plan_view(...)` returns the positions read at the current step. Teacher-forced forward only
performs Token compression, without creating decode history. Generation prefill first prepares layout and cache;
subsequent incremental decode selects KV read views.

The [Stride + recent visual KV example](../../examples/compression_extensions/stride_recent_video.py)
replaces both algorithmic decisions while reusing physical integration for all three video backbones. It retains all nonvisual KV and selects
recent visual KV by original positions, without Attention similarity calculation, so that record is `None`. This mechanism preserves
full physical KV and reduces only the actual read view; physical cache compression still requires changes to the relevant cache interface.

## Lifecycle of comparison methods

Comparison methods share Algorithm/Variant/Binding/SupportUnit and Session, installing at their respective model boundaries.
Token stages use `forward` for training and `generate` for evaluation; Operation stages use
`prepare` for both. Here `prepare` denotes installation timing, not proof that decisions run only once: AdaLLaVA,
for example, schedules at runtime, and DOP-V also performs visual Token reduction.

Enable one comparison stage at a time. OV preserves native AnyRes geometry; Qwen preserves MRoPE;
Qwen3 selection/aggregation maps DeepStack consistently. Replay should reuse discrete decisions and retain value-path gradients. Each method's
checkpoint replay evidence is maintained separately; AdaLLaVA training currently requires gradient checkpointing to be disabled.
Swift records Token changes and Operation execution separately; reduced Token counts are not evidence of operation compression.

AdaLLaVA and Skip-Vision learnable parameters have native full-model sidecar save/restore tests; the Swift/PEFT
adapter-only path still needs validation. For exact support status, scope, calibration assets, and configuration, see
[comparison method integration](../support/image/comparison_methods.md).

## Constructing and installing Qwen3 Operations

Attention/FFN methods declare `strategies`, generate plans, and construct modules through `build_replacement`
in their respective `compressors/llm_level/qwen3_vl_*_replacement.py` files. Methods own mathematical parameters and default construction;
the existing `factory` rule can replace the construction result. `qwen3_vl/operation_applier.py` only consumes that result,
handling physical targets, replacement order, module/parameter ownership, duplicate-installation checks, and restoration.
Structural changes finish before optimizer creation, reusing Session and the training backend.

The above describes reversible module replacement for `.shared_llm`. The two plugins' `.image_llm` variants on Qwen2.5-VL /
Qwen3-VL are jointly compiled by the common pipeline, maintaining separate image/text branches and save/restore; see
[modality splitting](../support/image/modality_split.md). The MWOP Mask form is instead an independent
[head, path, and FFN mask](../support/image/mwop_fixed_mask.md), not executed through this module-replacement path.

## Method projection positions and side-branch integration details

Consult the following when modifying signals, value application positions, or native integration. To add an algorithm using an existing mechanism, start with the
[extension guide](../guides/2_dev_compression_method.md).

Image VisionZip/PruMerge/GAP/DivPrune/AIM/VisPruner/MMTok/ZooPrune and the Qwen3/LLaVA SAINT packed variants resolve original Projector targets through `image_projector_sites`;
the three providers apply original kernels to input or output values according to final sites. Qwen pre-projector values are complete
spatial patch groups before the original LayerNorm. Qwen3 main/DeepStack retain shared layout decisions; LLaVA retains existing scoring sources and actual AnyRes layout.
When scores and actual values are on different devices, tensors are aligned without changing weights, aggregation, or selection formulas. Standard and exploratory paths share these implementations;
the resolver preserves default bindings and historical evidence. For configurations, fixed-scoring computation costs, and mathematically unsupported layouts, see the
[compression position reference](compression_positions.md#image).

Qwen2.5 SAINT retains its Encoder variant and resolves original steps to actual boundaries through `saint_encoder_positions`.
`layer_indices` continues to select original norm/QKV Key projection modules; `operation.layers/layer_edge` determines application positions.
Module selection and application boundaries are recorded separately as `key_projection_layers` and `application_positions`.
This vision execution and pruning path does not support vision-block checkpoint recomputation.

MMTok/ZooPrune retain original projected scoring inputs and sample current values using original kernel indices.
The complete projected reference required before projection is passed separately from actual compressed values, with its full scoring-projection cost recorded.
Raw visual features cannot replace inputs for text-coverage or diversity scoring in projected space.

Nüwa/RESTORE `image_projector_sites` returns only original Projector targets; the resolver preserves subsequent decoder/auxiliary targets.
Nüwa Stage1 and Stage2 may both be configured by target. Original main-branch weights/membership apply to each branch's actual values;
scoring sources, Token representatives/sizes, and subsequent position/cache handling retain their original mechanisms.
The old LLaVA callbacks for both methods internally aggregate raw values before projection; only explicit `post_vision_projector` switches to aggregation of projected values.
Value-space semantics at default and historical sites remain; records distinguish `callback_site` and `value_space`. For mathematical differences, see the [position reference](compression_positions.md#nüwa-first-stage-and-restore).

Video VQToken resolves the original `fixed_k_cluster` step through `video.positions`, then chooses the actual value boundary through the existing video bridge's `register_callback(..., projector_position="before")`; default `after` preserves the old call. The algorithm receives `VideoTokenPayload` and returns the corresponding result type. Inside the original vision call, the Qwen bridge defers the merger, passes complete raw spatial groups through original sorting/splitting, then sends compressed results through the complete original merger; temporary methods are restored even on exceptions. LLaVA uses original pooled raw features; original preparation results serve only as layout/newline references. It projects after compression and reuses the original splice. This pre-projector position preserves the original pooled Token domain and must record `video_pre_vision_projector_pooled` plus the cost of full preparation projection; pooling and nonlinear projection must not be claimed to commute. Input restrictions of fixed-grid spatial projectors still apply.

Video VisionZip/FastVID positions continue to reuse original kernels, signal providers, and video bridges. FastVID provider's `requires_projected_reference` has a concrete purpose: for pre-projector Qwen, the restored original main merger generates a full projected reference for existing `enrich_payload` frame means, then restores raw actual values for the callback. VisionZip's fixed vision-layer signals need no full projected reference. Only scoring tensors used in computation move across devices; the independent raw stream retains original coordinates and sources, without copying complete raw features for layout validation.

DyTok/DyCoKe position resolution preserves every original `Binding.targets` entry, including order, roles, and dependencies. `video_detection_layers` resolves DyTok auxiliary detector layers and passes them to actual per-layer QK capture in the original frozen detector. Detector preparation validates against its own depth, not main-model depth. Its fixed VisionZip signals reuse the original provider; value aggregation may occur before or after projection without adding a full projected scoring reference. `video_decode_prune_layer` resolves DyCoKe's first sparse layer; the original request-local cache controller adjusts scoring layers, attachment points, and the set of layers completed during prefill, while preserving physical cache, sparse return views, and single-Token decode lifecycle. Both reuse their respective executors and video bridges. Manifest retains existing `score_layers`, `application_positions`, and historical-evidence applicability rules, distinguishing auxiliary detector from main decoder by target name.

LLaMA-VID/LongVU learned projectors are wired by original executors, shared kernels, and original Torch modules; their LLM-width output must not be sent through the backbone projector again. LLaMA-VID's `video_learned_projector_position` resolves default aggregation before its own output projection; when moved, it still obtains the same Attention from raw QFormer/Keys, runs original val/content projectors per Token, then aggregates with original weights. LongVU's `video_longvu_frame_selection_site` moves only application of original DINO selection indices, retaining the combined target and fixed SVA. After SVA processes all frames, selection may occur before or after output projection. Modules register before optimizer creation and save/restore uses strict state reload. Default injection of custom modules retains original calls; new positions require modules to explicitly accept required position arguments, never silently ignore them. Run records and Manifest describe internal steps through `application_positions`; original video callback sites remain default compatibility aliases.

METok/PruneVid share native loops for all three backbones in `backbones/video_decoder.py`. Backbone integration owns
Q/K capture, masks, positions, caches, and DeepStack; `METokDecoderCall` owns event budgets, historical
score mapping, and cumulative selection, while `PruneVidDecoderCall` owns scoring and selection for a single VTP.
`video_decoder_positions` separates original scoring layers from actual application points. The loop interleaves sampling
and application in method-stage order so later stages at the same layer do not incorrectly observe a pre-compression layout; METok's final round does not request scores.
LLaVA METok retains source positions and PruneVid uses continuous positions; Qwen retains original sparse M-RoPE for both.
Within-layer execution calls `decoder_post_attention_boundary`; one checkpoint scope covers Attention,
fixed-index replay, and FFN. `compact_dynamic_cache_prefix` updates caches according to layers actually written;
pending DeepStack is gathered outside decision callbacks to preserve gradients. Labels, cumulative positions, and incremental
decode repair remain owned by the original video bridge; diagnostics do not participate in algorithm state or checkpoint replay.

Qwen3 video requests/responses validate DeepStack branch counts, shapes, and shared source groups.
`shared_main_deepstack_layout` establishes only layout consistency, not numerical replay or gradient correctness; the latter require independent tests.
Diagnostics read existing results without repeating pooling, aggregation, or custom rules. DyCoKe cache updates must return
original physical storage, with sparse read views constructed on top of it.

Pre-projector execution requests the full scoring reference actually used through original `register_callback` with `preserve_projected_values=True`, passing it through existing `signals['projector_reference_features']`; default calls need no such argument. Qwen and FastVID share one full main-projection reference computation; LLaVA reuses original preparation output, then original plans replay bilinear pooling or grouped means onto raw values respectively. Rule-layer fields denote scoring sources; `application_position` denotes the actual execution boundary. Manifest retains `score_layers` / `application_positions` to determine evidence applicability.
