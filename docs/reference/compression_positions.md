# Compression Positions and Scoring Sources

English | [简体中文](compression_positions.zh.md)

For position exploration with Audio, Image, and Video Token methods; actual execution is constrained by exact binding and runtime contracts.

This page collects application positions, scoring sources, budgets, layout constraints, and cache constraints by modality. For ordinary configuration, execution, restoration, and comparison, see
[Running compression experiments](../guides/1_run_compression_experiment.md); for public fields, see the
[configuration reference](config.md). For new-method interfaces, see [Developing compression methods](../guides/2_dev_compression_method.md).

- [Audio](#audio): Qwen2.5-Omni Encoder, Projector, and LLM methods.
- [Image](#image): Encoder, Projector, and LLM structural boundaries on three image backbones.
- [Video](#video): video Projector, auxiliary models, learnable modules, LLM structural boundaries, and KV steps during incremental decode.

Positions and scoring sources are configured and recorded separately. Moving an application position does not automatically change the original scoring rule,
and quality, efficiency, or training evidence from a historical position cannot directly support the new configuration. Method-specific scope follows below.
Structural positions and prefill / decode generation phases are described separately; see [terminology](../platform/core_concepts.md#structural-positions-and-generation-phases).

## Audio

### LLM and Encoder boundaries

Position exploration reuses the same v2 stage. Qwen2.5-Omni AudioPyramid, FastAdaSP, and HeadRouter
currently select the following LLM boundaries through `operation.target_site`, while `activation_scope.layers`
retains each method's existing layer-number semantics:

| target_site | Computation in the current layer |
| --- | --- |
| `llm_decoder_layer_output_audio_tokens` | Compress after the complete layer; later layers use compressed results |
| `llm_decoder_layer_post_attention_audio_tokens` | Compress after the Attention residual merge; the current FFN uses compressed results |

Omni LLM and Encoder Token methods can specify application layers independently through `operation.layers`; original `activation_scope.layers`
and method schedule layer numbers still control scoring sources and budgets. The number of application layers must match the original number of stages.
For complete-layer sites, `operation.layer_edge` defaults to `after`; `before` requires explicit
`operation.layers`. For example, before `[2]` and after `[1]` both resolve to inter-layer boundary `index=2`, executed once.
Before `[0]` resolves to initial input `index=0`; both first-layer Attention and FFN use compressed results:

```yaml
# Single-stage Audio-Pyramid example; retain remaining v2 identity and budget fields.
activation_scope:
  layers: [0]                 # use layer-0 input and Q/K scores
  lifecycle: prefill_only
operation:
  type: keep
  target_site: llm_decoder_layer_output_audio_tokens
  layers: [0]                 # application position
  layer_edge: before
```

Post-Attention-residual, pre-FFN sites use `operation.layers` for the current layer and reject `layer_edge`.
Moving an application boundary does not change the scoring source to the preceding layer: executors retain original scoring-layer inputs. LLM reads values from the current absolute layout;
Encoder maps pending scoring features through selections or mean merges already performed.
Inputs from future layers that have not yet run are explicitly rejected. HeadRouter uses initial embeddings and fixed probe weights, preserving
its original calibration source, so future-layer hidden-state restrictions do not apply. Run records separately list `score_layers_zero_based`
and `application_positions`; the latter's `inter_layer` index denotes the number of completed layers.

Encoder A-ToMe, Encoder Attention Top-K, and Progressive Attention Pruning likewise
support `audio_encoder_layer_post_mhsa_pre_ffn` and `audio_encoder_layer_output_post_block`.
Both retain each method's layer-input Q/K scoring source, changing only the features selected/merged and subsequent computation.
Complete-layer sites also accept `layer_edge: before`. Compression before layer 0 acts on initial Encoder inputs after CNN and positional embeddings,
without reading a nonexistent preceding layer. Later layer entries share execution boundaries with preceding layer outputs.
The backbone centrally maintains residuals, ragged chunk layouts, Attention masks, and checkpoint recomputation.

### Projector boundaries

The seven existing Projector methods can select `audio_encoder_output_pre_projector` (after pooler and
`ln_post`, before projection) or `audio_projector_output_post_projector` (after projection).
Token order and counts match at both sites, but feature widths may differ. FastSLM HTA builds modules for the actual width,
rejecting old weights with incompatible dimensions; UnSeg precomputes natural segment counts at the selected position.

### UniSamp and UniAvg

UniSamp and UniAvg can also change `placement` to `llm_level`, use either LLM
site above, and specify `operation.layers` explicitly. Complete-layer sites support `layer_edge: before`.
These rules have no scoring layers and require no instruction query. Each application independently performs the original stride sampling
or window mean for each audio unit. Multiple layers repeat the original compression factor, retaining text and other modalities.
Mean pooling retains the original tail-dropping rule and continues M-RoPE from each window's first Token absolute position;
sampling retains original positions of selected Tokens. The configured actual executor determines stage conflicts. Repeated compression in one LLM
executor belongs in a single stage's `operation.layers`.
Multiple audio stages reuse existing dependency ordering, preparing layouts in Encoder → Projector → LLM order; configuration list
order does not change this physical order. An explicit `depends_on` that contradicts it reports a dependency cycle before installation.

UniSamp/UniAvg can likewise set `placement` to `encoder_level`, select an Encoder site above,
and explicitly set `operation.layers`; complete-layer sites support `layer_edge: before` and the initial layer-0 boundary.
Rules run independently within each native audio chunk, retaining original sampling strides or window means and tail rules.
Final chunk counts are aggregated through the native pooler to determine LLM placeholder counts.
Preparation rejects configurations whose budgets cannot produce at least one pooler output.

### LTBM

LTBM also supports the Encoder and LLM sites above and explicit `operation.layers`/`layer_edge`.
Each application uses the original `keep_ratio` budget for local bipartite merging on current-boundary features; Encoder
chunks are processed independently. Multiple rounds retain equal-weight means per round, and checkpointing replays each original decision.
LLM merged results retain original absolute positions of destination Tokens, recorded as `preserve_absolute_destination`.

### UnSeg

UnSeg can set `placement` to `llm_level`, with the LLM sites above and explicit `operation.layers`;
complete-layer sites also support `layer_edge: before`. At the actual boundary it detects strict local peaks of adjacent-Token
cosine differences per audio unit, then averages natural segments. Each application layer redetects natural segments,
without a fixed keep ratio. LLM planning records counts as `null` (determined at runtime), without executing Encoder early;
run reports record actual counts. Recomputation reuses first-pass segments without redetecting peaks; each output retains the absolute position
of its segment's first Token. The original Projector recipe retains preplanning at the actual position and natural-count validation.
UnSeg also supports the Encoder sites and layer settings above, segmenting each native chunk independently. Preparation runs the current
Encoder loop once without gradients while preserving RNG, determining post-pooler placeholders per audio;
the actual forward recomputes features and segments and checks counts against the plan. Checkpointing only replays the current segmentation.
Final Encoder outputs with fewer than the two Tokens required by the pooler per audio are explicitly rejected; no segments are artificially added.

### SA-MAP

SA-MAP also supports these Encoder/LLM sites with `operation.type: merge_prune` and explicit
`operation.layers`. Scores still come from normalized inputs of the penultimate Encoder layer; Encoder application
cannot precede that input's availability. Merge importance uses received aggregation of per-head maximum Attention; pruning
importance uses the diagonal of mean Attention across heads. These remain separate. Encoder computes per current chunk, while LLM
references pass through actual pooler and upstream selection/merge mappings; no two-frame pooling is invented at positions before the pooler.
LLM outputs retain absolute positions of the selected groups' first Tokens. Grouping thresholds, Attention-weighted means, and DPP pruning
retain their original rules; fewer groups than the requested budget still requires increasing `similarity_threshold`, rather than forcibly splitting groups.

### Segmentwise Top-K

Segmentwise Top-K with `criterion.score_source: uniform` or `random` can also use these
Encoder/LLM sites and explicit `operation.layers`. Each application repeats original `keep_ratio`,
`num_segments`, and allocation budgets; `paper_floor` may reduce counts through rounding even at ratio 1.
Encoder segments native chunks and plans before the pooler; LLM segments audio units and retains original absolute positions.
Random retains `random_seed + item_index`: Encoder items are chunks in the current request, while LLM items are
audio units numbered across samples. Recomputation and later scoring-source mapping replay selected indices without resampling.
Default `encoder_last_layer_attention` also supports Encoder sites. Scoring fixes normalization and Q/K to final Encoder-layer
inputs, applying original segmentwise selection within each chunk. Application may occur at the last-layer input,
after its Attention residual, or after its complete output. Positions before the scoring input are rejected; a single-layer Encoder
can use the initial layer-0 boundary. `operation.layers` does not move the scoring layer.
Default Attention also supports these LLM sites: the current request must actually execute Audio Encoder, reusing final-layer
Attention scores and original pooler mapping to select per audio unit at the chosen LLM boundary. Repeated applications read the same Encoder
reference by retained absolute positions, without substituting LLM Attention scores.
Earlier Encoder compression synchronizes original scoring inputs. Earlier Segmentwise, UniSamp, UniAvg, LTBM, UnSeg,
or SA-MAP Projector compression synchronizes references using actual selection, segmentation, or weighted merging. HTA produces query Tokens through nonlinear, multi-head,
multi-scale transforms; existing fixed Encoder-token scoring defines no transfer rule to those queries.
If HTA changes Tokens after scoring-source capture, fixed-reference consumers explicitly reject it. HTA may coexist when it executes before the scoring source
or is actually identity. Run records separately list actual Encoder scoring layers;
references are released after the request, without rerunning Encoder for checkpoint recomputation.

### FastSLM HTA

FastSLM HTA also supports these Encoder/LLM sites, explicit `operation.layers`, and complete-layer `layer_edge`.
Each application reuses the original query network and budget; Encoder windows native chunks, and LLM windows audio units.
Modules register for actual boundary widths before optimizer creation. One model may have separate Encoder, Projector,
and LLM HTA modules; applications at different layers reuse their stage's module. Checkpoint recomputation reruns the same trainable
network, retaining module and input gradients. When the backbone is frozen and only HTA trains, backbone wiring establishes necessary gradient entry points at checkpoint inputs,
while backbone parameters stay frozen. LLM queries are numbered within windows; query q has a position anchor at the window
start plus `floor(q * window_length / query_count)`, recorded as `preserve_absolute_window_query_anchor`;
this is only an M-RoPE position, not a claim that the query corresponds to an original Token or inherits its importance. Window length counts Tokens at the actual
boundary; exploratory positions do not inherit sampling-frequency conclusions from the standard Projector. Original HTA checkpoints
can be reused when widths match. Platform checkpoints containing multiple HTAs must include the module for the current physical stage;
weights from another stage cannot substitute for it.

### Cross-stage application of Encoder Top-K, Progressive, and A-ToMe

Audio Encoder Top-K and Progressive can also apply at the LLM layer boundaries above.
`activation_scope.layers` (or original cadence) still selects Encoder scoring layers; `operation.layers`
selects LLM application layers, with matching event counts. Original budgets/linear pruning order are retained. Mean received Attention within chunks
at each scoring layer passes through actual audio pooling and upstream layout mapping to the corresponding LLM compression event.
For example, sources `[0, 2]` can execute at LLM `layers: [0, 2], layer_edge: before` respectively.
Encoder scoring does not read LLM answer Tokens. Each audio unit is selected independently, preserving original stable Top-K, temporal order,
and gradient replay rules. Exploratory positions do not inherit effectiveness conclusions from original positions.

Both rules also support `placement: projector_level`, targeting
`audio_encoder_output_pre_projector` or `audio_projector_output_post_projector`.
In that case, omit `operation.layers`/`layer_edge`. Original `activation_scope.layers` or cadence
still determines scoring layers and per-round budgets; rounds execute in Encoder-layer order at the chosen projection boundary, aligning later scores through selected
indices. Budgets use actual Token counts per audio unit at that boundary. LLM placeholders, positions, and labels
use Projector compact-layout handling. Records include both actual projection positions and per-round Encoder scoring sources.

A-ToMe also supports these Projector/LLM positions, preserving `operation.type: merge` and original
`schedule.merge_ratio`. `activation_scope.layers` still specifies Encoder Key sources. Key
references pass through actual audio pooling and upstream layout transformations; each merge averages the same pairs before subsequent events
compute adjacent-Key cosine similarity. Merging acts on Token values at the application boundary, retaining original disjoint adjacent pairing, stable
selection, and mean formulas. LLM uses absolute positions of pair starts; Projector uses compact placeholders.
Layer-0 entry needs no invented preceding-layer Keys: these sources were already produced by Encoder forward.

## Image

### Fixed positions of comparison methods

Comparison implementations declare positions in their own bindings: CDPruner, DPPruner, EADP, and HiPrune
use the Projector region; VLM-Pruner, TwigVLM, and CoreMatching use LLM Token boundaries; the others use LLM
Operations. DOP-V also includes Projector Token reduction, but integrates as a complete `prepare` Operation.
Movable positions and custom rules for other methods below do not automatically apply to these bindings.

OV `tokens_per_crop` is a per-crop patch budget; Qwen uses a total single-image post-merger budget.
Final OV Token counts also depend on unpad/newline. For exact parameters, three-backbone mappings, and scope, see
[comparison methods](../support/image/comparison_methods.md).

### ToMe: Encoder and permanent Projector steps

All three image ToMe backbones can configure the `encoder_merge` step separately:

```yaml
operation:
  type: merge
  targets:
    encoder_merge:
      target_site: visual_block_output
      layers: [1]
```

Qwen2.5-VL and Qwen3-VL use `visual_block_output` or
`visual_block_post_attention_residual_pre_mlp`; LLaVA-OneVision uses the corresponding `vision_` prefix.
The old Qwen recipe spelling `vision_block_post_attention_residual_pre_mlp` remains valid.
`layers` gives zero-based application layer numbers; by default, merging occurs after each layer's Attention residual and before FFN. At layer outputs,
`layers: [1]` and `layers: [2], layer_edge: before` are equivalent: both merge after layer 1 FFN.
`layers: [0], layer_edge: before` denotes first-layer input, using Key scores computable from that input;
compressed Tokens enter first-layer Attention and FFN without inventing a preceding-layer context.

Changing only the merging step preserves dense restoration, final output merging, and AnyRes/DeepStack order.
ToMe still matches Keys from that layer's Attention input; moving to layer output does not substitute Keys reprojected after FFN.
`criterion: {score_layer: 0}` fixes the Key source to layer-0 entry and can accompany any available application
boundary above. Capture occurs before compression in that layer; later merges map the same reference by actual Token mass rather than resampling
application-layer Keys. The source must be computable at the application boundary: `before k` can use layer-k input Keys, computed at that boundary
with native norm/projection without running future Attention or FFN. If Qwen2.5 needs dense-window inputs,
scoring inputs are first constructed through existing structural restoration mappings; compression retains its original order. Layer-0 entry can use only layer-0 sources,
not future layers. Omitting `score_layer` retains the original application-layer Attention-input Keys.
Run events record both `score_layer` and `application_position`; Manifest retains historical references
and marks fixed-scoring-source configurations as exploratory. Original Key sources for final output merging are unaffected.
When assigning new application layers to existing LLaVA `config.layers`/`r_by_layer` recipes, original budgets map in order to
new positions, whose count must match the original budget sequence. Layers with zero merging in old budgets do not require the fixed source to be available. Qwen2.5-VL retains per-layer dense-window restoration,
so layouts are restored after complete-layer-output merging; first-layer-input compression also restores original windows at the end of the first layer.
First-layer compact Attention uses selected representative Tokens' RoPE and cumulative Token weights. Subsequent steps in a single-layer Encoder
consume actual Attention Q/K and restored references, not stale pre-merge Q/K.
This differs from Qwen3-VL compact Token propagation across layers.

ToMe `permanent_output_merge` is a second compression with an independent `output_r` budget; its Projector position is separately configurable:

```yaml
operation:
  targets:
    encoder_merge:
      target_site: visual_block_output  # LLaVA uses vision_block_output
      layers: [1]
    permanent_output_merge:
      target_site: projector_input
config:
  r: 1
  output_r: 1
```

Omitting the permanent-output position or setting `projector_output` retains the original post-projection recipe; old physical site names remain valid per backbone. Old top-level `operation.layers`/`target_site` shorthand still controls Encoder; configure Projector positions through the step name above. `criterion.score_layer` still affects only Encoder. Permanent output compression retains its original scoring source and independent grouping, without replaying old Encoder merge results.

Qwen2.5-VL aggregates complete raw 2×2 spatial groups before original LN/merger, reversing window ordering only once. Qwen3-VL main and all DeepStack branches share output grouping, then project independently. LLaVA uses raw values corresponding to the original AnyRes layout, retaining layer-0 decoder QK scoring references from complete projected packed features; after compression it projects content and restores original newlines. Thus pre-projector LLaVA still incurs full scoring-projection cost. Actual resize/pooling or fixed-grid projectors that cannot satisfy existing raw-layout mapping conditions are explicitly rejected.

Structural restoration such as `dense_restore` remains before original grid consumers. Explicit positions must be original physical sites and cannot move with output compression. Run records and Manifest separately record Encoder and permanent-output positions and distinguish historical evidence applicability. These three existing ToMe providers still support `forward` with `use_cache=False`, retaining original generate/cache rejection.

### FastV: inter-layer and pre-FFN boundaries

Image FastV can apply fixed scoring rules at different LLM inter-layer boundaries on all three backbones, for example:

```yaml
config:
  prune_layer: 2       # retain original layer-1 input Q/K scoring source
  prune_ratio: 0.5
operation:
  targets:
    decoder_prune_boundary:
      target_site: llm_decoder_layer_output_image_tokens
      layers: [3]     # complete layer-3 output, i.e. layer-4 entry
```

`layers: [4], layer_edge: before` expresses the same boundary. `before 0` denotes first-layer input;
`before N` denotes stack-end output for an N-layer model. Original `llm_decoder_pre_prune_layer_image_tokens`
still denotes layer entry; omitting position fields retains the original recipe. Scoring sources must already be computable: for example,
`prune_layer: 1` allows compression at first-layer input, but `prune_layer: 2` cannot move that early.
`prune_layer: 0` retains original random selection and can use these inter-layer positions. Selection runs once per prefill;
later decode reuses compressed caches. Qwen3-VL layer output remains after that layer's DeepStack injection.
FastV also supports `llm_decoder_layer_post_attention_image_tokens`, executing in layer k specified by
`layers: [k]`, after the Attention residual merge and before FFN. Current Attention uses original Tokens; current FFN
and later layers use compressed Tokens. This site rejects `layer_edge`. During cached generation prefill, corresponding KV
layout repair includes KV already written by current Attention; this does not imply repeating KV compression decisions during later incremental decode.
The current Qwen3-VL layer's DeepStack branch is subsequently injected using the new layout. Training recomputation reuses
the current selection, preserving Token-value gradients without rescoring or changing run records.

Omitting positions uses the standard recipe. Exploratory positions retain the same algorithm, scoring rules, and budget and undergo backbone-wiring validation.
Manifest records actual positions and historical evidence applicability; exploration does not require reactivating support units.
Quality, efficiency, and training conclusions still require validation under the actual configuration.

### DART

DART also uses the above inter-layer/pre-FFN positions under `operation.targets.decoder_prune_boundary`.
`config.prune_after_layer=p` retains rotary Keys from original layer `p-1` entry and similarity features from that complete layer's output
after decoder norm; Qwen3-VL complete output includes that layer's DeepStack injection.
Moving application layers does not move either source. The earliest application is inter-layer boundary `p` or before layer `p` FFN;
these scores cannot be used before the source layer completes. The last layer may be a source for stack-end application, where no subsequent FFN exists.
Default `prune_after_layer`, retention budgets, and pivot/allocation rules remain unchanged.

### D²Pruner

D²Pruner uses the same application-position configuration. `config.prune_after_layer=p` fixes Attention scoring to layer `p-1` entry;
the earliest application is inter-layer boundary `p-1` (including initial `0`) or before layer `p-1` FFN.
`bias_prior_path` must still supply a prior matching the original model and scoring layer. Moving application boundaries neither changes
the prior's scoring layer nor triggers recalibration. Graph features come from the actual application position; score debiasing,
pivot/MIS, and keep-ratio rules retain the original implementation.

### SGL

SGL's guide supplies scores before target execution. With `operation.targets.decoder_guide_prune_boundary`
or root-operation position shorthand, the target can choose initial,
inter-layer, pre-FFN, or stack-end boundaries. Original `prune_layer_fraction` still determines the default application layer when not overridden,
without changing the guide's Attention source or aggregation rules; guide/target visual Token alignment checks remain.
SGL retains the original GENERATE recipe and guide lifecycle. New positions are recorded as exploratory. Before execution,
a layer fraction without loaded target depth does not establish historical-evidence equivalence with explicit layer numbers. Runtime records
the actual resolved layer number.

### IVC-Prune

IVC-Prune can also select inter-layer, pre-FFN, and stack-end boundaries. Its LLaVA operation target is
`native_rope_coordinate_prune`; both Qwen-VL backbones use `native_mrope_coordinate_prune`.
Root `operation` position shorthand is also supported. `config.prune_layer=p` retains RoPE coordinates from original layer `p-1`
and the V projection of its complete output (including DeepStack injection in Qwen3); earliest application is inter-layer `p`
or before layer `p` FFN. Moving application positions does not change coordinate anchors, semantic seeds, foreground scores, or budget rules.
Old configurations still compress before layer `p`; layer-0 entry cannot use complete-layer scores that do not yet exist.

### FEATHER

FEATHER `config.stage_layers=[p, q]` still defines two original complete-layer scoring sources and corresponding budgets.
Set two application `layers` through `operation.targets.two_stage_no_rope_prune` (or root-operation shorthand);
select the inter-layer or pre-FFN sites above, including stack end for inter-layer boundaries. Application layers map in order to the two stages,
and each must follow completion of its scoring layer. Neither stage may be omitted, reversed, or combined.
Without overrides, application remains before layers `p` and `q`. If second-stage scores exist before first-round compression, the framework updates them
with first-round retained indices, without rescoring. Original-span budgets and the union of Attention/uniform sampling remain unchanged.

### Nüwa second stage

Nüwa's second stage uses `operation.targets.stage2_last_prompt_attention_selection`
to select these LLM inter-layer, pre-FFN, or stack-end positions; first-stage visual aggregation and Qwen3 DeepStack aggregation
targets retain original order. Under the released Attention rule, `config.stage2_after_layer=p` fixes scoring
to layer `p-1` entry. Application may begin at that entry or before that layer's FFN; the default remains before layer `p`.
`random_stage2=true` and `stage2_score=paper_text_cosine` do not depend on this Attention
and can use first-layer entry; cosine uses image/text features at the actual application boundary. `semantic_hidden_start/end`
always denotes first-stage visual Encoder sources, not LLM scoring layers. Moving positions does not change the two-stage budgets;
run records separately store second-stage positions and scoring sources, with historical evidence applicability determined by original configurations.

### HalfV

HalfV uses two `layers` in `operation.targets.decoder_ivr_ssr_boundaries` for IVR and SSR application boundaries respectively.
Original `ivr_layer_index`, `ssr_layer_index`, and budgets remain: IVR requires Attention without RoPE from original scoring-layer entry plus normalized complete-layer output; SSR requires RoPE Attention from original scoring-layer entry.
Thus IVR cannot precede completion of its original scoring layer; SSR can apply at its scoring-layer entry or before FFN. When IVR removes all visual Tokens, SSR is skipped according to the original rule.

### FinePruner

FinePruner configures each IAC and final ARP application through `operation.targets.decoder_iac_arp_boundaries`, providing `layers` in execution order.
IAC applies original hash grouping and first-representative selection to features at the chosen position. ARP still uses LLM Attention specified by `arp_center_after_layer` and `arp_layer_offsets`, and cannot precede availability of the last scoring-layer input.
Inter-layer positions use `llm_decoder_layer_output_image_tokens` with `layer_edge: before/after`; within-layer positions use `llm_decoder_layer_post_attention_image_tokens`. IAC may use layer-0 entry, and ARP may use final-layer output. Original stage parameters and budgets remain; caching stays `layer_local`, and continuous positions are rebuilt after pruning.
Full FinePruner includes ARP, which depends on LLM Attention, so changing position fields alone cannot move the entire method to Encoder or Projector; compatible LLM positions remain configurable.

### TransPrune

TransPrune configures each stage's application boundary through `operation.targets.decoder_ttv_iga_boundaries`, matching the order/count of `prune_after_layers`; inter-layer, pre-FFN, and stack-end positions are supported.
`accumulating_layers` and `prune_after_layers` still determine original TTV/IGA scoring sources. Each application must follow its corresponding complete scoring layer. Delayed application does not include later statistics in the current stage; intermediate pruning synchronizes already captured statistics.
Original keep ratios, continuous positions, and `layer_local` caching remain. The complete method depends on LLM Attention, FFN transition statistics, and text queries after images, so it cannot be placed directly in Encoder/Projector without those inputs.

### SparseVLM

SparseVLM configures selection, recycling, and merging positions through `operation.targets.decoder_merge_boundaries`,
matching the count of `config.prune_layers`; inter-layer, layer-output, and pre-FFN positions use the same fields.
`prune_layers` still specifies zero-based scoring layers; default application follows their complete outputs. New positions may begin at the corresponding source-layer entry,
including layer-0 input for source 0. Initial text raters are selected once; every stage still uses Attention from its original source-layer entry.
If later scores are captured early, an earlier merge sums probability mass in corresponding Attention columns according to layout mappings.
Selection budgets, recycling ratios, and clustering rules remain. Features at actual application positions participate in mean merging; positions retain continuous numbering and completed KV prefixes are mean-merged consistently.

### PACT

PACT specifies one LLM application position through `operation.targets.decoder_pact_boundary`, using the same
`target_site`, `layers`, and `layer_edge` fields for inter-layer, post-Attention-residual/pre-FFN, or stack-end positions.
`reduction_layer` still denotes the original complete scoring layer (one-based); its output and next-layer Q/K weights determine
EUTI scores and clustering Keys. Application must follow this source. Delayed application averages original cluster members at the new position,
preserving budgets, pruning/clustering rules, per-layer caches, and the proportional Attention switch; later Qwen3 DeepStack branches aggregate consistently.

### PyramidDrop

PyramidDrop configures stage application positions through `operation.targets.decoder_stage_boundary`, matching the original stage count.
Default uniform scheduling (and Qwen `config.layer_indices`) still determines original complete scoring layers; scores still use next-layer Q/K projections and original instruction queries.
Application may be delayed to inter-layer, pre-FFN, or stack-end boundaries, but not moved before complete scoring layers. Per-layer KV lengths remain independent: caches whose Attention has run retain their lengths, while later Attention uses compressed sequences.
These multi-stage configurations use the `target_site`, `layers`, and `layer_edge` syntax above; historical evidence applicability and actual application positions are recorded separately.

### BTP

BTP configures each stage's LLM application position through `operation.targets.decoder_balanced_pruning_boundaries`;
`layers` must match the original stage count and retain final FinalWipe. Defaults still use
the original counting convention of `config.prune_before_layers`: value `p` means Attention scoring at zero-based layer `p-2`
entry and application after its complete output. Exploratory configurations may move application to inter-layer, pre-FFN, or stack end;
nonfinal stages cannot precede their scoring sources, while FinalWipe has no scoring dependency. Stage budgets, Attention seeds,
diversity, and rebalancing rules retain the original recipe. If an earlier application and later scoring share a layer entry,
the framework applies the earlier stage before sampling later-stage inputs; scores captured early are synchronized through retained indices.

### Projector steps for VisionZip, PruMerge, GAP, and DivPrune

Image Projector steps for VisionZip, PruMerge, GAP, and DivPrune select before/after projection through
`operation.target_site: projector_input` or `projector_output`; omission preserves the original output position.
Projector rejects `layers` and `layer_edge`. Qwen3 can separately set `target_site` for original main-branch and
DeepStack targets under `operation.targets`: VisionZip/DivPrune use `main_image_features` / `deepstack_image_features`,
PruMerge uses `main_adaptive_merge` / `deepstack_adaptive_merge`, and GAP uses
`main_grounding_aware_prune` / `deepstack_grounding_aware_prune`. Unspecified targets retain defaults, and all branches still share layout decisions.

Qwen pre-projection compression units are complete 2×2 patch groups; compressed groups return to the original merger starting at LayerNorm.
Qwen2.5 first restores window order; Qwen3 may mix main/DeepStack before/after positions. VisionZip, PruMerge, and GAP
retain original Attention/Key sources and selection/aggregation formulas; DivPrune computes original cosine distances on features at the actual application position.
When coexisting with ToMe, pre-projection steps are still followed by ToMe's original projection-output step.

The first three LLaVA methods depend on original LLM layer-0 QK scores from complete projected packed features; pre-projection positions still need this full reference,
so the position name alone does not establish saved projection computation. Actual compression acts on vision features, then projects content Tokens and retains original newline values and gradients.
Pure rearrangement, unpad, and nobase layouts can correspond to vision inputs. Actual resize/pooling does not commute with nonlinear projection, and fixed spatial Poolers
cannot accept arbitrary shortened sequences; pre-projection configurations explicitly reject these inputs. Original DivPrune uses protected Tokens as initial distance centers,
but newline exists only in LLM space, so its pre-projection position applies only to actual layouts without newlines. Default post-projection behavior remains.

Run records and Manifest store final physical positions. Explicit `projector_output` reuses default evidence; moving positions retains historical references and marks their applicability.
Position configuration retains existing phase capabilities. Pure Projector methods on the three native bridges currently have no independent generate lifecycle;
historical VisionZip/DivPrune generate registry declarations do not establish generation support on this native path.

### AIM and VisPruner

AIM and VisPruner use the same Projector input/output configuration. AIM runs original iterative bipartite merging on actual main features,
retaining original means and representative order. Qwen3 DeepStack retains synchronization by final-member means; after multiple rounds this should not
be described as identical aggregation weights to the main branch. VisPruner retains original vision features and Attention as selection sources,
applying selection to actual input/output values. LLaVA retains original per-crop budgets and SigLIP sources.
Original Qwen3 AIM targets match VisionZip; VisPruner uses `visual_attention_main_image_features` /
`deepstack_image_features`, Qwen2.5 uses `visual_attention_merged_image_features`, and LLaVA uses
`visual_attention_crop_features`. These position configurations do not change algorithm parameters or recollect evidence.

LLaVA VisPruner requires SigLIP Attention in one-to-one correspondence with original crop Tokens. When combined with ToMe Encoder compression,
if only hidden features are restored to dense layout while Attention remains compressed, that Attention cannot serve as original crop scores;
the combination is explicitly rejected. A supported combination enables only ToMe's permanent Projector output step (Encoder `r=0`,
`output_r>0`), preserving original crop scoring and per-crop selection semantics.

### SAINT

SAINT retains each backbone's existing adaptation stage. Qwen2.5 `saint.image.encoder_progressive_prune` configures
positions through `operation.targets.encoder_progressive_prune`: `visual_block_output_progressive_patch_prune`
(or `visual_block_output`) with `layers`/`layer_edge` denotes inter-layer/complete-layer output;
`visual_block_post_attention_residual_pre_mlp` denotes after the Attention residual and before FFN.
Use `0` in `layers` with `layer_edge: before` for layer-0 entry; use layer count with `before` for stack end.
Position count must match the original progressive step count.

`config.layer_indices` still selects original norm/QKV modules and default positions for each step; `keep_ratios` retains original budgets.
At the chosen position, the step's original module computes raw Keys from current features; historical Attention is unnecessary, and the projection module
need not have participated in forward yet. Manifest separately records module indices in `key_projection_layers` and actual positions in `application_positions`.
Original source-patch ordering, sequential window reconstruction, Token/group selection rules, and final merger count constraints remain.
The SAINT vision path calls Attention/FFN manually and does not support vision-block checkpoint recomputation.

LLaVA and Qwen3 SAINT remain `saint.image.packed_feature_prune`, using the Projector input/output syntax above
with the same targets as VisionZip; they retain complete packed decoder QK and final vision Key scoring sources respectively.
Moving positions adds no stage and changes no scoring rule, parameter, or evidence conclusion in existing recipes.

### MMTok and ZooPrune

MMTok and ZooPrune also use `projector_input` / `projector_output`. MMTok retains coverage scores from original complete projected features,
vision features, and text embeddings. ZooPrune retains projected-feature diversity scoring and sensitivity estimates/proxies for MLP inputs
after original merger LayerNorm. Original selection indices apply to features at the current position before passing them through original projection modules.
Thus pre-projection configurations still require the full main projection for scoring and cannot claim that computation is saved.
Qwen3 main targets are `multisource_main_image_features` and `projector_sensitivity_main_image_features` respectively;
both use `deepstack_image_features` for DeepStack, with separately configurable before/after positions reusing main-branch selection.
Qwen2.5 uses `multisource_merged_image_features` and `projector_sensitivity_merged_image_features`;
LLaVA uses `multisource_anyres_features` and `projector_sensitivity_crop_features`, retaining original per-crop budgets,
mapped packed indices, and newlines. Actual AnyRes/pooling restrictions above still apply.

### Nüwa first stage and RESTORE

Nüwa first-stage and RESTORE visual steps also support before/after Projector positions. Both original Nüwa stages can be configured together:

```yaml
operation:
  targets:
    stage1_regional_visual_aggregation:
      target_site: projector_input
    stage2_last_prompt_attention_selection:
      target_site: llm_decoder_layer_post_attention_image_tokens
      layers: [2]
```

The second stage remains constrained by availability of original scoring sources. Qwen3 can additionally configure `stage1_deepstack_aggregation`,
sharing original aggregation weights with the main branch. RESTORE's visual target is `vispruner_pristine_plus_distinctive_anchor_merge`;
Qwen3 also has `shared_deepstack_distinctive_anchor_merge`, sharing original membership, representative positions, and Token sizes.
RESTORE Attention calibration is a logits bias per decoder layer with its original lifecycle; it is not a Token compression step that can move before FFN.
Nüwa RPME/second-stage and RESTORE calibration/cache mechanisms remain effective.

These two LLaVA methods have a historical distinction: old `post_anyres_pack_pre_llm_splice` is a callback name,
whose internal execution aggregates raw vision features before projection. Omitting positions or explicitly using that old site preserves this behavior.
`projector_input` (`pre_vision_projector`) uses common wiring to project aggregated visual values;
`projector_output` (`post_vision_projector`) actually aggregates projected values without projecting again afterward.
The two calculations are `P(WV)` and `W P(V)`, which may differ under nonlinear projection; explicit output is not an alias for these methods' old defaults.
Run layouts distinguish callback and actual value space through `callback_site` and `value_space`.
Nüwa retains final SigLIP features and original semantic/Attention/Key sources; RESTORE retains penultimate features and Attention.
Default parameters, per-crop budgets, newlines, representative positions, and Token sizes remain unchanged. Full projection required before compression supplies AnyRes packing references,
and its actual cost remains recorded. Actual AnyRes/pooling structural restrictions above still apply.

## Video

### VQToken projection positions

`vqtoken.video` supports `operation.target_site: projector_input` or `projector_output` on all three existing video backbones; original step names can also configure it:

```yaml
operation:
  targets:
    fixed_k_cluster:
      target_site: projector_input
```

Omitting positions or selecting `projector_output` retains the original default recipe. Pre-projection retains original K=32, L2 normalization, whole-video clustering, and member means. Rules act directly on features at the selected position, so grouping may change with position. Qwen3 main and all DeepStack branches move together and reuse main-branch grouping and original branch-normalized means.

Qwen2.5/Qwen3 pre-projection inputs are complete 2×2 vision-feature groups before LN; compressed groups pass through original LN and projectors. Source coordinates remain complete groups, preserving Qwen2.5 window restoration and Qwen3 DeepStack alignment. Positions are recorded as `video_pre_vision_merger` and `video_pre_main_and_deepstack_mergers` respectively.

LLaVA video retains original pooled grids and newline Tokens. Let original vision features be V, pooling S, projection P, and compression C: default execution is C(S(P(V))), while pre-projection is P(C(S(V))), recorded as `video_pre_vision_projector_pooled`. Pooling and nonlinear projection do not commute, so results may differ. Pre-projection uses pooled raw vision features, not unpooled-grid Token budgets. The original full preparation still runs to obtain layout/newline references, retaining one full projection computation; pre-projection configuration cannot establish savings for that cost. Spatial PoolerProjector requiring a complete fixed grid cannot accept compressed irregular rows, and pre-projection reports this restriction.

New positions are recorded as exploratory. Defaults continue to reuse original support and experiment records; historical checkpoint evidence is not relabeled as validation of pre-projection effectiveness.

### VisionZip and FastVID projection positions

Video `visionzip.video` and `fastvid.video` likewise support `projector_input` / `projector_output` on all three backbones, with original step names `dominant_contextual_reduce` and `dyseg_stprune_dtm`. Backbone input-feature domains, synchronized Qwen3 branches, and LLaVA pooling order follow the video positions above. Default budgets and rules remain unchanged. VisionZip retains original penultimate Attention/hidden scoring, per-frame 126+21 budgets, and the target-value-plus-other-member-mean formula; positions change only the values aggregated by these groups. FastVID retains original segmentation signals, while density and later aggregation use features at the selected position. LLaVA still uses its original SigLIP pooling head; Qwen still uses final vision-layer Attention and fully projected frame means. Thus pre-projection Qwen FastVID must retain a full main-branch projection as a scoring reference, recorded as a separate cost; DeepStack needs no such full scoring projection.

### Independent DyTok and DyCoKe steps

Both methods configure existing steps separately through `operation.targets`; omitting a step's configuration preserves its default. Projector steps are DyTok `dynamic_visionzip_reduce` and DyCoKe `ttm_visual_merge`, both supporting the before/after projection feature domains of all three video backbones above.

DyTok `detection_budget_provider.layers` specifies Attention layers in the **auxiliary detector** actually used for frame importance, default 16–23. It neither changes main-model decoder layers nor denotes Token compression boundaries. Layer numbers must be nonempty, increasing, unique, and below the detector's actual depth. Original detection, dynamic budgets, and VisionZip rules remain unchanged.

```yaml
operation:
  targets:
    detection_budget_provider:
      layers: [12, 16, 20]
    dynamic_visionzip_reduce:
      target_site: projector_input
```

DyCoKe `decode_kv_view_prune.layers` contains one layer number: the **first decode layer using a sparse KV view**. Full-KV Attention in the preceding layer supplies selection scores. From that layer onward, later layers use sparse return views while physical cache remains complete. Defaults are first sparse layer 3 and scoring layer 2; configurable range is 1 through the final decoder layer. Layer 0 cannot be first sparse because no preceding layer supplies scores. This operation runs before decode Attention consumes KV and rejects Token boundaries such as pre-FFN or layer output. Forward still executes only differentiable TTM without installing a decode controller.

```yaml
operation:
  targets:
    ttm_visual_merge:
      target_site: projector_input
    decode_kv_view_prune:
      layers: [1]  # score at layer 0; use sparse KV views from layer 1
```

Run records separately store actual Projector positions, detection layers, or KV scoring/application layers. Moving any step retains historical evidence as references, but no longer as quality/training validation for the new configuration; explicitly setting original default positions preserves evidence applicability.

### LLaMA-VID and LongVU internal projection modules

These methods compress within their own learnable modules; all three backbones retain original video callbacks. Here `projector_input` / `projector_output` denotes the **method's own output projector**. Original backbone projection and layout preparation still execute, so backbone projection savings must not be inferred. Omitting configuration, specifying the original video callback site, or setting `projector_input` all retain the original recipe.

LLaMA-VID `qformer_context_content_pool` aggregates before its own projection by default. It can instead project each Token before aggregation:

```yaml
operation:
  targets:
    qformer_context_content_pool:
      target_site: projector_output
```

Original 32 QFormer queries, raw Keys, and Attention weights remain; each frame still outputs two Tokens, context and content. Default context applies linear projection after an Attention-weighted mean; content applies nonlinear projection after a mean. At the output position, both first pass each Token through original projectors, then aggregate with original weights. Context is theoretically equivalent under linear operations; nonlinear projection may change content values and gradients. Qwen3 DeepStack retains original weighted-context and mean-content mappings. Actual positions are recorded as `llamavid_pre_output_projectors` or `llamavid_post_output_projectors`.

LongVU's original `dino_frame_select_sva_fusion` combines frame selection and SVA. SVA queries, Keys/Values, residuals, and normalization depend on fixed visual hidden width; they cannot cross a nonlinear output projector while preserving original parameters/rules. Setting the entire step to `projector_output` explicitly fails. Existing DINO frame selection can move its **application position** independently:

```yaml
operation:
  targets:
    dino_frame_select_sva_fusion:
      frame_selection_site: post_output_projector
```

| `frame_selection_site` | Actual execution order |
| --- | --- |
| `pre_sva` (default) | Select frames → SVA on selected frames → output projection |
| `pre_output_projector` | SVA on all frames → select frames → output projection |
| `post_output_projector` | SVA and output projection on all frames → select frames |

All three positions use the same original DINO scores and selected frame indices. SVA is independent per frame; selected-frame mathematics and the 144-query budget per frame remain. Delaying selection increases frames processed by SVA or output projection, and run records reflect actual counts. `target_site` may be omitted or set to `projector_input` to explicitly keep SVA before its output projector. Manifest separately records actual frame-selection and SVA positions; moving frame selection also makes historical evidence no longer precisely applicable to the new configuration.

### METok and PruneVid Projector and decoder steps

METok `event_pool` and PruneVid `temporal_spatial_reduce` both support `projector_input` or `projector_output`, defaulting to after projection. Segmentation, clustering, and important-event decisions retain full projected-feature sources. Pre-projection applies original plans to raw values before the original projector: METok replays bilinear pooling; PruneVid replays grouped means. Full projection-reference computation is still incurred; Qwen3 uses the same plan for main and DeepStack branches.

LLM scoring layers use existing `config` fields; corresponding `operation.targets` independently configure actual application positions:

| Method | Scoring-layer field and default | Application step and default |
| --- | --- | --- |
| METok | First two entries of `pruning_layers: [3, 10, 19]` determine Attention scoring layers; the third determines the final step's default position | `prefill_attention_prune`: three steps at entries of layers 3, 10, and 19 |
| PruneVid | `vtp_selected_layer: 10` | `vtp_prefill_prune`: after complete output of layer 10 |

These two existing layer fields are configurable; other budgets and rules retain original specifications. METok retains three increasing nonnegative layer numbers and three steps; the final step deletes all remaining visual Tokens without Attention scores. After explicit position overrides, the third nominal layer need not exist as a scoring layer in the model.

```yaml
config:
  pruning_layers: [0, 2, 19]
operation:
  targets:
    event_pool:
      target_site: projector_input
    prefill_attention_prune:
      target_site: llm_decoder_layer_post_attention_video_tokens
      layers: [0, 2, 4]
```

The example above obtains original METok Attention scores at layer-0/2 entries and applies three steps **after Attention residuals, before FFN** in layers 0, 2, and 4. The final step does not wait for layer 19. The actual model must contain all three application layers.

Complete-layer boundaries use `llm_decoder_layer_output_video_tokens`, defaulting to `layer_edge: after`. For example, PruneVid with `vtp_selected_layer: 0` and `vtp_prefill_prune` set to this site, `layers: [0]`, `layer_edge: before` executes at first-layer input. `before k` and preceding complete-layer output resolve to the same inter-layer boundary; `before 0` is initial input and `before layer_count` is stack end. Within-layer sites reject `layer_edge`.

Scored steps cannot precede their scoring-layer entries, and METok's three applications retain order. Delayed application keeps original source scores; after an earlier step deletes Tokens, captured scores are updated only by retained indices, without renormalization. Qwen3 synchronizes pending DeepStack branches; within-layer pruning also prunes caches already written by current Attention. Run-record `application_position` denotes the actual boundary; old `boundary_layer` / `selected_layer` fields retain rule-index or scoring-source meanings. Changes to scoring layers or actual positions are exploratory; defaults and equivalent boundaries continue to reuse old evidence.

## ImageLLM paper position classification

The table retains existing paper-method classifications. Bifocal, newly integrated on 2026-10-02, currently supports only Qwen2.5-VL
Projector-Level single-image forward/generate; implementation position is not a claim of complete paper coverage. Both exact
SupportUnits remain `declared`; for dedicated configurations and test scope, see [Bifocal integration](../support/image/status.md#bifocal-integration).

The table strictly distinguishes two kinds of position:

- **Paper compression position**: where the paper actually reduces Token counts or skips computation; `●` denotes only this;
- **Implementation target**: the physical hook installation site. Structural restoration, position repair, Attention calibration, and cross-backbone
  adaptation may appear in bindings without becoming additional paper compression positions.

Thus `AlgorithmDescriptor.supported_placements` describes where the current implementation can install, not a direct
paper classification. `—` means the paper defines no core compression at that position, not necessarily that the framework has no auxiliary hook there.

<table>
  <thead>
    <tr>
      <th rowspan="2">Method</th>
      <th rowspan="2">Publication</th>
      <th rowspan="2">Input-Level</th>
      <th colspan="2">Encoder-Level</th>
      <th rowspan="2">Projector-Level</th>
      <th colspan="2">LLM-Level</th>
      <th rowspan="2">Paper classification and adaptation notes</th>
    </tr>
    <tr>
      <th>Token</th>
      <th>Operation</th>
      <th>Token</th>
      <th>Operation</th>
    </tr>
  </thead>
  <tbody>
    <tr><td><a href="https://arxiv.org/abs/2412.03248">AIM</a></td><td>ICCV'25</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">●</td><td align="center">●</td><td align="center">—</td><td>Partial implementation: LLM pruning missing</td></tr>
    <tr><td><a href="https://arxiv.org/abs/2505.22038">BTP</a></td><td>NeurIPS'25</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">●</td><td align="center">—</td><td>—</td></tr>
    <tr><td><a href="https://arxiv.org/abs/2502.11494">DART</a></td><td>EMNLP'25</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">●</td><td align="center">—</td><td>—</td></tr>
    <tr><td><a href="https://arxiv.org/abs/2512.19443">D2Pruner</a></td><td>AAAI'26</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">●</td><td align="center">—</td><td>Declared: external calibrated prior required; no real-model matrix evidence</td></tr>
    <tr><td><a href="https://arxiv.org/abs/2503.02175">DivPrune</a></td><td>CVPR'25</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">●</td><td align="center">—</td><td align="center">—</td><td>—</td></tr>
    <tr><td><a href="https://arxiv.org/abs/2403.06764">FastV</a></td><td>ECCV'24</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">●</td><td align="center">—</td><td>—</td></tr>
    <tr><td><a href="https://arxiv.org/abs/2412.13180">FEATHER</a></td><td>ICCV'25</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">●</td><td align="center">—</td><td>—</td></tr>
    <tr><td><a href="https://github.com/PKU-ICST-MIPL/FinePruner_TIP2026">FinePruner</a></td><td>IEEE TIP'26</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">●</td><td align="center">—</td><td>—</td></tr>
    <tr><td><a href="https://arxiv.org/abs/2506.21873">GAP</a></td><td>arXiv'25</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">●*</td><td align="center">—</td><td align="center">—</td><td>Platform combination*</td></tr>
    <tr><td><a href="https://arxiv.org/abs/2604.16462">HalfV</a></td><td>ACL'26</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">●</td><td align="center">●</td><td>Partial implementation: LLaVA operation path missing</td></tr>
    <tr><td><a href="https://arxiv.org/abs/2602.03060">IVC-Prune</a></td><td>ICLR'26</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">●</td><td align="center">—</td><td>—</td></tr>
    <tr><td><a href="https://arxiv.org/abs/2508.18264">MMTok</a></td><td>ICLR'26</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">●</td><td align="center">—</td><td align="center">—</td><td>—</td></tr>
    <tr><td><a href="https://arxiv.org/abs/2602.02951">Nüwa</a></td><td>arXiv'26</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">●</td><td align="center">●</td><td align="center">—</td><td>—</td></tr>
    <tr><td><a href="https://arxiv.org/abs/2504.08966">PACT</a></td><td>CVPR'25</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">●</td><td align="center">—</td><td>—</td></tr>
    <tr><td><a href="https://arxiv.org/abs/2403.15388">PruMerge</a></td><td>ICCV'25</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">●</td><td align="center">—</td><td align="center">—</td><td>—</td></tr>
    <tr><td><a href="https://arxiv.org/abs/2410.17247">PyramidDrop</a></td><td>CVPR'25</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">●</td><td align="center">—</td><td>—</td></tr>
    <tr><td><a href="https://arxiv.org/abs/2606.01711">RESTORE</a></td><td>ICML'26</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">●</td><td align="center">—</td><td align="center">—</td><td>Aligned; LLM calibration is auxiliary</td></tr>
    <tr><td><a href="https://arxiv.org/abs/2503.11549">SAINT</a></td><td>arXiv'25</td><td align="center">—</td><td align="center">●</td><td align="center">—</td><td align="center">—</td><td align="center">●</td><td align="center">—</td><td>Partial implementation: LLM-only path missing</td></tr>
    <tr><td><a href="https://arxiv.org/abs/2412.03324">SGL</a></td><td>CVPR'25</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">●</td><td align="center">—</td><td>—</td></tr>
    <tr><td><a href="https://arxiv.org/abs/2410.04417">SparseVLM</a></td><td>ICML'25</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">●</td><td align="center">—</td><td>—</td></tr>
    <tr><td><a href="https://arxiv.org/abs/2210.09461">ToMe</a></td><td>ICLR'23</td><td align="center">—</td><td align="center">●</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td>Aligned; additional framework output compaction</td></tr>
    <tr><td><a href="https://arxiv.org/abs/2507.20630">TransPrune</a></td><td>CVPR'26</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">●</td><td align="center">—</td><td>—</td></tr>
    <tr><td><a href="https://arxiv.org/abs/2412.04467">VisionZip</a></td><td>CVPR'25</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">●</td><td align="center">—</td><td align="center">—</td><td>—</td></tr>
    <tr><td><a href="https://arxiv.org/abs/2412.01818">VisPruner</a></td><td>ICCV'25</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">●</td><td align="center">—</td><td align="center">—</td><td>—</td></tr>
    <tr><td><a href="https://arxiv.org/abs/2509.24837">ZOO-Prune</a></td><td>CVPR'26</td><td align="center">—</td><td align="center">—</td><td align="center">—</td><td align="center">●</td><td align="center">—</td><td align="center">—</td><td>—</td></tr>
  </tbody>
</table>

Distinguish these paper positions from framework adaptations:

- **ToMe**: the paper merges Tokens layer by layer only inside ViT / Encoder. The current implementation first performs Encoder merging,
  temporarily restores dense layout to meet backbone structural constraints, then compacts output again. The latter is framework
  adaptation, so ToMe is no longer classified as Projector-Level.
- **AIM**: the paper includes Token merging before LLM and progressive pruning within LLM. The current implementation includes only
  the first part, so the table retains both paper positions and explicitly marks partial implementation.
- **SAINT**: the paper supports ViT-only, LLM-only, and Hybrid. Current `qwen25_vl` implements the Encoder path;
  `llava_onevision` and `qwen3_vl` use pre-LLM adaptation paths. LLM-only pruning is not implemented yet.
- **HalfV**: the paper uses different second stages for different architectures. Qwen continues reducing visual Tokens within LLM;
  LLaVA / Vicuna stops Attention / FFN updates for visual Tokens. All three current backbones reuse
  the Qwen Token path; the LLaVA Operation Compression path is still missing.
- **RESTORE**: Token reduction and distinctive-anchor merging occur before LLM. Within-LLM
  Attention calibration compensates for Token mass and RoPE distance distortion, without reducing Tokens or skipping/deleting
  computational modules, so it is not LLM-Level Token / Operation Compression.
- **GAP**: the paper defines GAP as a position-ID repair plugin for existing pruning methods, without proposing a unique
  Token selection metric. `●*` means pruning in the paper's experiments occurs before LLM; the current plugin combines a platform
  baseline selector with GAP's original-position preservation strategy. The selector must not also be attributed to the paper.

D2Pruner implements loading and validation of external calibrated priors but provides no calibration workflow yet. For research-run conditions and
formal support evidence, see [D2Pruner boundaries](../support/image/status.md#d2pruner-boundaries).
`discover` returns exact target sites, variants, phases, and evidence per backbone; see [ImageLLM status](../support/image/status.md) for validation records.
