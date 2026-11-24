# Video Compression Support and Validation

English | [简体中文](status.zh.md)

Updated: 2026-09-10.

Nine independent `.video` variants, 27 formal video bindings, and 54 exact phase units have
real-checkpoint execution evidence. For each backbone, `generate` covers the same four NExT-QA MC test samples;
`forward` covers the same test-derived SFT fixture, required optimizer steps, lightweight checkpoint
save/reload, and compressed inference after reload. Final aggregate regressions and independent review records appear below.

## Current Conclusions


### Support Matrix

Inference/training in each cell corresponds to separate `generate`/`forward` SupportUnits; support is not inherited from image
variants, other backbones, or the other phase.

| Algorithm variant | LLaVA-OneVision | Qwen2.5-VL | Qwen3-VL |
|---|---|---|---|
| `metok.video` | Inference/training passed | Inference/training passed | Inference/training passed |
| `prunevid.video` | Inference/training passed | Inference/training passed | Inference/training passed |
| `visionzip.video` | Inference/training passed | Inference/training passed | Inference/training passed |
| `fastvid.video` | Inference/training passed | Inference/training passed | Inference/training passed |
| `vqtoken.video` | Inference/training passed | Inference/training passed | Inference/training passed |
| `dytok.video` | Inference/training passed | Inference/training passed | Inference/training passed |
| `longvu.video` | Inference/training passed | Inference/training passed | Inference/training passed |
| `llamavid.video` | Inference/training passed | Inference/training passed | Inference/training passed |
| `dycoke.video` | Inference/training passed | Inference/training passed | Inference/training passed |

Evidence types, passing statuses, and dates for each method/backbone/phase are recorded in
[`omnispeed/compressors/video/evidence.py`](../../../omnispeed/compressors/video/evidence.py).
Raw run reports are not distributed with the public release.


### Canonical Configurations

The configuration authority is `CANONICAL_VIDEO_CONFIGS` in
[`config.py`](../../../omnispeed/compressors/video/config.py). Empty `config: {}` resolves to the full settings below. Different values,
unknown fields, and noncanonical ablations do not inherit these support claims.

| Variant | Frozen configuration and defining stages |
|---|---|
| METok | `segmentation_method=similarity,num_segments=4,keyframe_method=similarity,keyframe_ratio=0.4,top_k_events=3,distinguish_important_events=true,s1_important=2,s2_important=4,s1_normal=4,s2_normal=8,pool_mode=bilinear,non_keyframe_method=adaptive_pool,keyframe_pool_enable=false,inside_compression=true,pruning_layers=[3,10,19],ratio=0.76`; event/keyframe pooling and three decoder prunings. |
| PruneVid | `tau=0.8,cluster_ratio=0.5,temporal_ratio=0.25,k=7,min_tokens_for_cluster=14,enable_vtp=true,vtp_selected_layer=10,vtp_alpha=0.4`; temporal clustering, static/dynamic spatial compression, and VTP. |
| VisionZip | `dominant_num=126,contextual_num=21,attn_layer=-2,hidden_state_layer=-2`; per-time-slice dominant selection and contextual merging. |
| FastVID | `retention_ratio=0.10,dyseg_c=8,dyseg_tau=0.9,stprune_d=0.4,dtm_p=4,dtm_beta=0.6`;DySeg, STPrune, DTM. |
| VQToken | `num_clusters=32,adaptive=false,use_cross_attention=false`; fixed-K clustering over the full video. |
| DyToK | `mode=dynamic,base_compressor=visionzip,base_config={dominant_num:126,contextual_num:21,attn_layer:-2,hidden_state_layer:-2},llm_config={target_layers:[16,17,18,19,20,21,22,23]},upper_limit=196`; independent detector attention and dynamic VisionZip allocation at a fixed total budget. |
| LongVU | `window_size=16,threshold=0.83,max_frames=400,min_frames=1,dino_interp_size=576,vision_hidden_size=1024,query_num=144,connector_depth=3`; frozen DINOv2 temporal selection and trainable SVA fusion. |
| LLaMA-VID | `num_query=32,bert_type=qformer,compress_type=mean`; local BERT QFormer text-conditioned context and mean-content tokens, two output tokens per temporal unit. |
| DyCoKe | `merging_ratio=0.7,decoder_prune_layer=3,kv_drop_ratio=0.8,attention_similarity_threshold=0.9`; TTM and visual KV-view pruning during generation. |

Validated DyCoKe generation behavior: full-KV attention at layer 2 determines the visual subset; layer 3 and later layers use
that sparse KV view, reusing the visual selection when similarity meets the threshold. Physical `DynamicCache` retains complete,
append-only K/V; all nonvisual tokens, including generated tokens and LLaVA newlines, remain visible.
This compresses the KV view used by attention and **does not claim reduced physical KV memory storage**.


### Evidence Maintenance Boundaries

`omnispeed/compressors/video/evidence.py` lists evidence categories,
passing statuses, and recorded dates for all 54 units. The registry does not duplicate historical token counts, gradients, losses, or check counts.
Installed Python modules suffice to recover exact support statuses without external report files.
Removing a unit's evidence returns it to declared; missing required evidence precludes active or training-verified claims.
Evidence statuses do not gate research runs; execution still must satisfy actual model, phase, configuration, and layout constraints.
Tests retain exact identities, evidence types, and status derivation checks; algorithm numerical tests and backbone-layout tests remain independent.

## Capabilities That Must Not Be Extrapolated

This migration does not reproduce paper quality/efficiency, run full NExT-QA, or claim convergence, benchmark gains, or
lossless compression. Scope is these canonical configurations, batch=1, one video per sample; joint audio-video compression,
multiple videos, long training, and other ablations are excluded. Existing image/text and ImageLLM SupportUnits remain separate.

## Key Evidence

### Backbones and Local Resources

Validation checkpoints are LLaVA-OneVision Qwen2 0.5B, Qwen2.5-VL 3B Instruct,
and Qwen3-VL 2B Instruct. Original validation used
PyTorch 2.8.0+cu128, Transformers 4.57.3.

| Local auxiliary resource | Purpose and ownership |
|---|---|
| SigLIP SO400M patch14 384 | Native LLaVA vision tower; METok text/cross-backbone image signals and DyToK detector. Frozen auxiliary resources are excluded from trainable compressor checkpoints. |
| DINOv2 Giant | Frozen LongVU external encoder; provider metadata key `longvu_dino_path`. |
| BERT Base Uncased | LLaMA-VID QFormer initialization; metadata key `llamavid_bert_path`. Left truncation at 256, adding `[DEC]`; assistant targets are not conditioning inputs. |
| LLaVA-OneVision 0.5B detection model | Frozen independent DyToK detector reading visual attention from decoder layers 16–23. |

Original DINOv2 Giant and BERT validation versions:
`AI-ModelScope/dinov2-giant@0c788bb0964e17e4d3a68871e50057c997d3978c`,
`AI-ModelScope/bert-base-uncased@e36409b0e76ac5ebd555fdd3938f523ba67c7c23`.
Validation used local paths and `local_files_only=true`.
LongVU/LLaMA-VID neither depend on nor claim method-specific trained weights.

This is functional adaptation, not an exact layer-by-layer architecture replica. The LLaMA-VID provider reuses standard BERT embeddings
and encoder FFNs, adding alternating query-only visual cross-attention. It does not reproduce the reference's
separate query FFN or removal of token-type embeddings. Both defining output stages, text-conditioned context and
mean-content, are implemented and validated.

LLaVA retains native 32-frame concatenation and structural newlines. Qwen2.5 retains original `video_grid_thw`,
time intervals, and sparse MRoPE; Qwen3 synchronizes MRoPE, three DeepStack branches, and
`visual_pos_masks`. Irregular compression results are not represented as new dense grids.

Fixed Qwen video validation uses 1 FPS, normally with `max_pixels=128*(2*patch_size)^2`;
LongVU uses the following to support a 12×12 SVA query raster:
`min_pixels=256*(2*patch_size)^2,max_pixels=320*(2*patch_size)^2`.
Each compressed run uses the same preprocessing as its baseline. This input-size difference is not an algorithm ablation
or a cross-algorithm efficiency comparison.

### Minimal Training and Save/Reload

Fixed inference doc IDs are `3849/442/28/205`. The training fixture derives only from test doc `442`
(video `3064389881`, answer `D`), with identical question, options, and target for every unit,
batch=1. This checks code correctness and is not a training-set or benchmark result.

Historical evidence uses three steps for DyCoKe, LongVU, and LLaMA-VID units, five for others.
Each step requires actual compression, finite loss, backward, non-zero gradients, and parameter updates;
save at the final step, reload the original backbone and lightweight checkpoint, then run compressed forward again.
Lightweight checkpoints lack optimizer, scheduler, and RNG state and cannot establish full Trainer
resume; independent real-Trainer validation covers Swift restoration.

Training-free algorithms update only backbone final norm; LongVU/LLaMA-VID also train complete provider-owned
compression modules, validating non-zero gradients and updates in 89/268 parameter tensors respectively. External DINO, detectors,
and auxiliary SigLIP stay frozen. LongVU/LLaMA-VID save the existing lightweight final-norm path and
`compression_model.safetensors`, strictly saved/reloaded through
`compression_state_dict` / `load_compression_state_dict`, without bundling full backbones or frozen external encoders.

### Historical Validation Records

The 2026-09-07 migration review used candidate `7e40131`; `c0d2dbc` fixed DyCoKe isolation for nonvideo batch
requests, and affected areas passed re-review. That version's server unit/contract results were
`1842 passed, 1 skipped`, locally `1465 passed, 223 skipped`; skips are not passes.
At completion, raw reports for all 54 units were checked; the public release retains evidence types, passing statuses, and dates.
These are historical conclusions, not full-regression results for the current commit.
