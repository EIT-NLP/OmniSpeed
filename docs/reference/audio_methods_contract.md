# Contracts for Eight Qwen2.5-Omni Audio Methods

English | [简体中文](audio_methods_contract.zh.md)

> Type: Reference
> Scope: algorithm semantics, adaptation scope, and validation boundaries for eight AudioLLM methods
> Current status: Active

This is a **reference card for criteria**, not another operations manual.

It targets researchers familiar with multimodal compression but not repository internals. Normal acceptance does not require reading every line or manually computing full DPP, merge, or attention matrices.

## 1. Quick Reference

- [Method card 1: Segmentwise Top-K](#p1)
- [Method card 2: A-ToME](#p2)
- [Method card 3: LTBM](#p3)
- [Method card 4: SA-MAP](#p4)
- [Method card 5: Encoder Attention TopK](#p5)
- [Method card 6: Progressive Pruning](#p6)
- [Method card 7: Audio-Pyramid](#p7)
- [Method card 8: SPADE Operation-Only](#p8)
- [Validation Evidence Boundaries](#validation-evidence-boundaries)
- [Quality and Efficiency Evidence Boundaries](#quality-and-efficiency-evidence-boundaries)

Validate algorithm, real-model path, and training value path separately; minimum evidence is in the [development guide](../guides/2_dev_compression_method.md#7-minimum-evidence-by-execution-family).

## 2. Implementation Scope and Rejection Criteria

| Label | Meaning |
| --- | --- |
| `PASS-ADAPTED` | Core paper idea adapted to Qwen2.5-Omni with recorded backbone, budget, or lifecycle differences |
| `PASS-VARIANT` | Project method inspired by related work, not a direct paper reproduction |
| `PASS-PARTIAL` | Only an explicitly bounded paper subset implemented |

The following do not establish implementation correctness or validated support:

- Wrong position, object, or compression direction;
- Unexplained budget differences from configuration/acceptance cards;
- Incorrect pairing across audio units, chunks, or samples;
- NaN/Inf, inconsistent length metadata, broken temporal order, or decode/cache failure;
- Describing `VARIANT`/`PARTIAL` as full paper reproduction;
- Process exit without relevant behavior assertions/evidence.

Rounding, minimum token counts, Qwen chunks, M-RoPE, and training bridges unspecified by papers may be recorded as adaptations; such known differences alone do not cause failure.

Labels describe implementation scope only, not actual evidence for each execution scenario.

## 3. Specification Sources

| Method | Normative source | Identity |
| --- | --- | --- |
| Segmentwise Top-K | Validated project-baseline contract; [Projector execution family](audio_execution_families.md#3-projector-token-executor) | `ADAPTED` |
| A-ToME | Validated project-baseline contract; [Encoder execution family](audio_execution_families.md#4-encoder-token-executor) | `ADAPTED` |
| LTBM | *Locality Matters for Training-Free Audio Token Compression in ALMs*, arXiv:2605.25179v1 | `ADAPTED` |
| SA-MAP | *Similarity-Attention Boosted Token Compression via Merging-and-Pruning for Efficient Speech LLMs*, Preprints.org v1, 2026-06-09 | `ADAPTED` |
| Encoder TopK | Lee & Lee, *Token Pruning in Audio Transformers*, arXiv:2504.01690v2 | `ADAPTED` |
| Progressive | Chen et al., *Efficient Speech-to-Text Translation: Progressive Pruning for Accelerated Speech Pre-trained Model*, ICME 2024 | `ADAPTED` |
| Audio-Pyramid | Project LLM-Level Token contract; SpeechPrune is related motivation only; [LLM-Token execution family](audio_execution_families.md#5-llm-token-executor) | `VARIANT` |
| SPADE Operation-Only | Structural layer-removal subset of *SPADE: Structured Pruning and Adaptive Distillation for Efficient LLM-TTS*, §2.1; [LLM-Operation execution family](audio_execution_families.md#6-llm-operation-executor) | `PARTIAL` |

PDF page numbers are viewer pages. SA-MAP has a cover page, so PDF page numbers exceed manuscript pages by 1.

<a id="p1"></a>
## Method Card 1. Segmentwise Top-K

**Goal:** After Audio Encoder and before projector, retain high-scoring tokens within temporal segments using final-layer encoder attention, independently per audio item.

Required properties:

1. Exact location: after `avg_pooler → ln_post`, before `audio_tower.proj`; do not truncate inputs to the Encoder's 32 layers early.
2. Process audio independently; align final-layer incoming attention to post-pooler tokens before segment allocation/Top-K.
3. Restore temporal order; synchronize placeholders, M-RoPE, and projector lengths; identity must equal baseline.
4. Short/multiple audio and nondivisible budgets cannot borrow tokens across audio items or retain zero tokens.

Allowed adaptations: `floor(N × keep_ratio)`, minimum retention, and Qwen chunk/pooler alignment are project contracts, not attributed to a particular paper.

Code: `omnispeed/compressors/projector_level/segmentwise_topk.py`. Automated evidence: `test_segmentwise_topk.py`, Projector CPU/GPU smoke, compressed-training backward.

Accepted wording: development validation passed; algorithm scope is the existing project `ADAPTED` baseline contract.

<a id="p2"></a>
## Method Card 2. A-ToME

**Goal:** After MHSA residual and before FFN in selected Audio Encoder layers, choose nonoverlapping adjacent pairs by similarity and mean-merge within each current chunk.

Required properties:

1. Default zero-based active layers are `[2,5,8,11,14,17,20,23,26,29]`, at `post_mhsa_pre_ffn`.
2. Candidates are only `(0,1),(2,3),...`; choose highest normalized-key cosine pairs, retaining odd tail tokens unchanged.
3. Mean selected values with gradients preserved; scoring/pair selection is nondifferentiable.
4. Budget independently per chunk, rebuild boundaries each layer, preserve temporal order and pooler/placeholder/M-RoPE length agreement.

Allowed adaptations: default layers, per-chunk rounding, Qwen variable-length FlashAttention controllers, and pooler repair are Qwen adaptations.

Code: `omnispeed/compressors/encoder_level/adjacent_token_merging.py`. Automated evidence: `test_adjacent_token_merging.py`, Encoder CPU/GPU smoke, compressed-training backward.

Accepted wording: development validation passed; algorithm scope is the existing project `ADAPTED` baseline contract.

<a id="p3"></a>
## Method Card 3. LTBM

**Paper anchors:** PDF p.2 Fig.1, p.3 §3.1–3.2 Eq.(1)–(2), p.4 Eq.(3)–(6), p.5 Eq.(7). The method performs local bipartite cosine matching after average pooler and before projector, preserving temporal order.

Required properties:

1. Pre-projector placement; cosine matching within local windows between source/destination bipartite sets.
2. Merge to the exact platform keep budget, retaining unmerged tokens and restoring temporal order.
3. Multiple sources may enter one destination in a round; equally average that destination and its current-round sources.
4. `w=8` is the paper default window; `keep_ratio=0.5` is one experimental point, not a quality guarantee.

Required `ADAPTED` disclosures:

- The paper uses target `round(ρL)`; the platform uses `floor(ρL)`, so `25×0.5` becomes `12`.
- Local windows use S/D subsequence indices. Each round first finds all sources' best destinations,
  sorts by similarity, then merges in a batch; repartition the current sequence only for the next round.
- Each destination and assigned current-round sources use ordinary Eq.(5) means. The next round treats that result as one
  current token, without restoring original-mass weights.
- The paper studies training-free inference; T/Swift establishes only platform training-value-path compatibility.

Code: `omnispeed/compressors/projector_level/local_temporal_bipartite_merging.py`. Automated evidence: `test_projector_extension_methods.py -k ltbm`, extension GPU smoke, compressed-training backward.

Scope: `ADAPTED`, not exact numerical reproduction.

<a id="p4"></a>
## Method Card 4. SA-MAP

**Paper anchors:** PDF p.5 §3.1, p.6 Eq.(2)–(4), p.7 Eq.(5)–(7)/Fig.2, p.8 Eq.(8)–(9), p.14 Algorithm A1. G-SAM merging must precede ADPruner.

Required properties:

1. Post-projector, pre-LLM: merge adjacent similar groups, then prune to the remaining budget.
2. Use penultimate encoder attention and attention-weighted merge means.
3. Pruning combines similarity, diversity, and attention importance, using greedy MAP/DPP-style selection to meet exact budgets.
4. `threshold=0.80` is only an adapted initial value from the paper's Qwen2-Audio speech-understanding 50% compression setting.

Required `ADAPTED` disclosures:

- Grouping averages cosine similarities between the next token and every group token, independently of
  final budget. Fewer than `m` groups causes rejection with a request to raise threshold, not truncated merging.
- Merge importance takes head max under Eq.(4); prune importance independently uses the diagonal of
  head-mean attention. Both map explicitly through Qwen's two-token pooler, a Qwen adaptation.
- With `attention_power=1.0`, DPP uses Eq.(8) `diag(A) L diag(A)`. Configurable power and
  `dpp_jitter=1e-6` are platform numerical extensions; record actual values.
- A separate mask continually excludes selected DPP candidates. Normalization, kernels, and recurrence use FP64 with
  autocast disabled during selection to address repeated-feature error. Outputs gather original merged features, preserving dtype/gradients.
  This fix preserves kernel formula, grouping threshold, budget, and jitter, without TopK completion or diagonal regularization;
  measure FP64's extra compute/memory on target GPUs.
- Current scope is training-free, excluding the paper's two-stage tuning with added Q/K linear layers.

Code: `omnispeed/compressors/projector_level/similarity_attention_merge_prune.py`. Automated evidence: `test_projector_extension_methods.py -k sa_map`, `test_sa_map_dpp.py` (four repeated-feature budgets, independent determinant references, BF16 autocast/gradients), extension GPU smoke, compressed-training backward.

Scope: `ADAPTED`; do not claim `SA-MAP(tuning)` reproduction.

<a id="p5"></a>
## Method Card 5. Encoder Attention TopK

**Paper anchors:** PDF p.2 §3 Eq.(1)–(2), §3.1; p.3 Fig.2. Pruning follows MHSA residual and precedes MLP in ViT blocks 4, 7, 10, zero-based `[3,6,9]`.

Required properties:

1. Layers `[3,6,9]`, site `audio_encoder_layer_post_mhsa_pre_ffn`.
2. Qwen uses the paper's AudioMAE-style received attention, aggregating attention received per token over heads/queries.
3. Three active blocks repeatedly apply the same keep ratio to current lengths before subsequent FFNs/blocks.
4. Default `keep_ratio=0.90` is a paper sweep point; the paper sweeps `0.4–0.9` without one unique default.

Required `ADAPTED` disclosures: omitting `/N` changes only a positive chunk-wise constant, preserving Top-K rankings. `floor`, minimum 2 tokens, per-chunk selection, temporal reordering, and stride-2 pooler repair fill unspecified details through Qwen adaptation.

Simple length check: `50 → 45 → 40 → 36` encoder tokens, then `18` audio tokens after pooler.

Code: `omnispeed/compressors/encoder_level/attention_topk.py`. Automated evidence: `test_encoder_extension_methods.py -k attention_topk`, extension GPU smoke, compressed-training backward.

Scope: `ADAPTED`. Paper AudioMAE/AST classification MAC/accuracy results are not hard Qwen acceptance gates.

<a id="p6"></a>
## Method Card 6. Progressive Pruning

**Paper anchors:** PDF p.1 Fig.1(b), p.2 Fig.2, p.3 §III-A Eq.(1)–(2), p.3–4 §III-B Eq.(3), p.4 Table I. After full blocks, remove low received-attention tokens based on current lengths, with fixed or linearly increasing rates.

Required properties:

1. Site `audio_encoder_layer_output_post_block`; complete the current block before affecting the next.
2. Incoming/received-attention scores; constant fixed schedules and endpoint-inclusive interpolation between first/last active stages for linear schedules.
3. Production eval/train uses `[6,12,18]` with rates `[0.05,0.125,0.20]`.
4. Simple length check: `50 → 47 → 41 → 32` encoder tokens, post-pooler `25 → 16`.

Required `ADAPTED` disclosures:

- Main paper experiments use 12-layer HuBERT, initial pruning layer `6`, then pruning at selected layers. `[6,12,18]` maps Qwen depth/budget into three stages, not literal paper layer indices.
- Eq.(2) indices and received-attention prose are ambiguous; this project follows prose using column-wise incoming attention.
- Eq.(3) omits explicit first/last ordinals; the project uses endpoint-inclusive `position/(m-1)`.
- Full paper training includes unpruned fine-tuning then retraining; T/Swift proves only current training-framework compatibility.

Code: `omnispeed/compressors/encoder_level/progressive_attention_pruning.py`. Automated evidence: `test_encoder_extension_methods.py -k progressive`, extension GPU smoke, compressed-training backward.

Scope: `ADAPTED`.

<a id="p7"></a>
## Method Card 7. Audio-Pyramid

**Identity boundary:** A project AudioLLM `VARIANT`. SpeechPrune PDF p.3 Fig.1, p.4 Eq.(4)–(13) supports related motivation for query/attention-aware audio pruning before the LLM. SpeechPrune itself is a two-stage pre-LLM method, not progressive compression at multiple decoder-layer outputs.

Required properties:

1. Select only audio observation tokens after configured decoder layers; preserve system/instruction/response/special tokens.
2. Scores use received attention from instruction queries to audio keys, forming a pyramid with per-stage keep ratios.
3. Compress only in prefill; decode bypasses reselection, keeping KV cache, positions, M-RoPE, and masks consistent.
4. Automated assertions cover eval generate, gradient-checkpoint backward, and Prefill/Decode counts.

Default layers `[8,17,26]` and per-stage `0.5` are Audio-Pyramid experiment settings, not from SpeechPrune. Do not call it a SpeechPrune reproduction.

Code: `omnispeed/compressors/llm_level/audio_pyramid.py`. Automated evidence: `test_llm_level_compression.py`, LLM CPU/GPU eval-train smoke.

Accepted wording: development validation passed; algorithm scope is project `VARIANT`.

<a id="p8"></a>
## Method Card 8. SPADE Operation-Only

**Paper anchors:** SPADE PDF p.2 §2.1 Eq.(1) uses WLI to assess removal impact and select low-contribution layers; p.3 §2.2 Eq.(2) uses multilevel teacher distillation. This project implements only structural removal given layer indices.

Required properties:

1. Remove whole Thinker LLM layers at prepare using explicit/precomputed indices, never all layers.
2. Keep resulting layer/module indices consecutive and synchronize `num_hidden_layers`, state dict, and runtime configuration.
3. Eval generate/backward work; exported Transformers checkpoints, operation Manifests, and hashes support reload.
4. Identical removal plans reproduce; invalid indices and unsupported Operation fields fail explicitly.

Excluded: WLI analysis/automatic selection, teacher recovery, CE/logit/latent/attention/embedding distillation, dynamic teacher targets. Head/FFN/Talker pruning are future extension objects, not this SPADE subset.

Code: `omnispeed/compressors/llm_level/structured_layer_pruning.py` and `omnispeed/export/operation_export.py`. Automated evidence: `test_operation_compression.py`, LLM CPU/GPU export-reload smoke.

Scope: `PARTIAL (Operation-Only)`. Do not attribute full SPADE-system quality results to this implementation.

## Validation Evidence Boundaries

- Algorithm/config unit tests check budgets, indices, grouping, value transformations, invalid parameters. Separate Qwen CPU integration checks actual module boundaries, length repair, lifecycles, and export contracts; the former does not replace the latter.
- Real-checkpoint paths must show finite generate outputs, actual activation, configured token/structural changes, and applicable audio-unit/chunk, temporal-order, placeholder/M-RoPE/cache invariants; identity equals baseline where applicable. This is not an MMAU quality conclusion.
- Token training requires finite loss and non-zero finite audio-value gradients. Discrete choices may be nondifferentiable, but retained/merged value paths must stay connected. SPADE also needs post-removal backward, export, hash Manifest, and reload; none establishes convergence.

## Quality and Efficiency Evidence Boundaries

- A Swift plan generated from training YAML does not establish training execution; a real Swift step producing checkpoints/Manifests does not establish convergence or final quality.
- Task metrics under fixed protocols do not establish superiority over baseline/paper targets; profile timing/memory alone does not establish statistical significance or cross-machine comparability.

Run quality and efficiency separately. Runners enforce identical `max_new_tokens` (default 16) and `use_cache=true` for baseline/compressed; profiling does not replace default-mode quality results.

Compare performance under the same code sync, checkpoint, task, data version, GPU, batch size, and generation protocol. Without predefined thresholds, report experiment completion, not performance passed.
