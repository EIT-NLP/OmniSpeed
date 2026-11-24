# Audio Compression and Qwen2.5-Omni Validation Status

English | [简体中文](status.zh.md)

> Type: Status
> Scope: Qwen2.5-Omni baselines, training, AudioLLM v2 compression, evaluation, and Thinker analysis
> Last updated: 2026-10-03 (audio experiment entry points synchronized; existing real-model evidence not fully rerun)

This page summarizes training, compression, evaluation, and analysis for Qwen2.5-Omni baselines and active methods. Per-method candidate
evidence is maintained in [Candidate Status](candidate_methods.md). Individual logs,
checkpoints, and raw benchmark results remain in run directories outside the repository.

This page also retains Omni image SFT/MME and Thinker/LLM baseline evidence; placement under audio does not change their original validation scope.

## Current Conclusions

The fixed minimal validation weights are `Qwen2.5-Omni-3B`. Before running scripts, set a local weights path through
`MODEL_PATH` or `QWEN25_OMNI_MODEL_PATH`.

The following Qwen2.5-Omni-3B paths have completed real-server retesting:

- Image full-parameter SFT;
- Audio full-parameter SFT;
- MME image evaluation of training checkpoints;
- MMAU-test-mini audio evaluation of training checkpoints;
- lmms-eval two-GPU data parallelism and rank-0 aggregation;
- Key parameter alignment between platform training/evaluation and reference ms-swift/lmms-eval paths.
- Dynamic single-stage Segmentwise Top-K and A-ToMe audio compression training, checkpoints, and Manifests;
- Real 3B generate and loss backward for LTBM, SA-MAP, Encoder Attention TopK, and Progressive Pruning.
- Real 3B multi-step Decode, gradient-checkpoint backward, and Prefill-only selection for Audio-Pyramid;
- Real 3B structural rewriting, generate/backward, structural checkpoints, hash Manifests, and generation after reload for SPADE Operation-Only.
- v2 resolution of 14 AudioLLM methods through Algorithm/Audio Variant/Qwen Binding/exact SupportUnit;
  eight active and six target statuses remain unchanged, and Qwen production no longer falls back to legacy Descriptors;
- Minimal real 3B baseline validation of seven shared Analysis Probes on Thinker/LLM audio tokens,
  plus representative Projector, Encoder, LLM Token, and LLM Operation compression combinations.

Retesting found no remaining correctness blockers for the active baselines and eight active compression methods above. This conclusion
excludes the six `target` candidates below. This page does not freeze individual scores; scores and per-sample outputs are
artifacts of their corresponding runs.

### Six Target Candidates

The six candidates have implementations, full v2 contracts, and eval/train entry points for research under actual mechanism contracts.
Catalog lifecycle remains `target`, excluded from `ACTIVE_COMPRESSORS`; exact SupportUnits
remain `declared`, truthfully recorded in Manifest `compression_stages[].support_status`.

Existing evidence includes numerical/native-small-model tests and real 3B HTA joint training
and full Swift restoration with a selected Operation combination. For each method's evidence, remaining scope, and weight entry points, see
[Six Candidate Methods](candidate_methods.md). Candidate interfaces and validated scenarios
do not automatically extend to other combinations, target-scale convergence, or quality support.

## Capabilities That Must Not Be Extrapolated

Image/audio baselines do not establish the following:

- video SFT;
- audio-video SFT;
- Target-scale image/audio/video/audio-video LoRA training;
- Talker training;
- Full-dataset convergence, final task quality, or target-scale evaluation of compressed training;
- Full Swift checkpoint/Manifest runs for LTBM, SA-MAP, Encoder TopK, and Progressive Pruning;
- Target-scale MMAU quality/efficiency experiments or full Swift checkpoint/Manifest runs for Audio-Pyramid and SPADE Operation-Only;
- Unvalidated engineering scenarios and target-scale quality/efficiency for six target candidates; see [Candidate Status](candidate_methods.md), excluding its already completed numerical tests and HTA joint-training restoration;
- Multinode training/evaluation or tensor parallelism.

Configurations may pass plan/contract tests, but remain contract-validated only until real execution completes.

## Key Evidence

### Audio Entry Points and Protocols

The 2026-10-02 audio experiment integration retains existing support levels for eight active and six target methods; configurations and scripts do not add real-model or quality evidence.
See [evaluation configurations](../../../configs/eval/lmms_eval/README.md) and [training scripts](../../../scripts/train/qwen2_5_omni/README.md).

Chunks, rounding, and poolers affect target retention ratios; record actual token counts in comparisons.


### Training Baselines

Production entry points:

| Modality | Configuration | Script | Validation status |
| --- | --- | --- | --- |
| Image SFT | `configs/train/qwen2_5_omni/train_img_sft.yaml` | `scripts/train/qwen2_5_omni/train_img_sft.sh` | Executed |
| Audio SFT | `configs/train/qwen2_5_omni/train_aud_sft.yaml` | `scripts/train/qwen2_5_omni/train_aud_sft.sh` | Executed |

Both baselines use:

- `tuner_type: full`;
- Thinker/LLM-only training, with visual encoder and aligner frozen;
- bfloat16, length 4096, learning rate `1e-5`, 1 epoch;
- Per-GPU train batch 16, gradient accumulation 4, two-GPU global batch 128;
- DeepSpeed ZeRO-2;
- `ENABLE_AUDIO_OUTPUT=0`, without Talker training.

The image baseline explicitly uses `max_pixels: 451584`; audio uses 16 kHz input (`SAMPLING_RATE=16000`) and `use_audio_in_video: false`. These native model/processor options live in `backbone.config`, mapped by the ms-swift adapter to native Qwen environment variables; trainer arguments remain in `train.args`.


### Audio Compression Training and Backward

| Placement | Plugin | Production configuration | Real single-step result | Evidence level |
| --- | --- | --- | --- | --- |
| Projector-Level | `segmentwise_topk_audio` | `train_aud_sft_segmentwise_topk.yaml` | 251→62 audio tokens | Swift forward/backward, checkpoint, Manifest |
| Projector-Level | `local_temporal_bipartite_merging_audio` | `train_aud_sft_ltbm.yaml` | 25→12 audio tokens; finite non-zero input gradients | Real 3B backward + Swift bridge contract |
| Projector-Level | `similarity_attention_merge_prune_audio` | `train_aud_sft_sa_map.yaml` | 25→12 audio tokens; finite non-zero input gradients | Real 3B backward + Swift bridge contract |
| Encoder-Level | `adjacent_token_merging_audio` | `train_aud_sft_atome.yaml` | 251→93 audio tokens | Swift forward/backward, checkpoint, Manifest |
| Encoder-Level | `encoder_attention_topk_audio` | `train_aud_sft_encoder_topk.yaml` | 25→18 audio tokens; finite non-zero input gradients | Real 3B checkpointing backward + Swift bridge contract |
| Encoder-Level | `progressive_attention_pruning_audio` | `train_aud_sft_progressive_pruning.yaml` | 25→16 audio tokens; finite non-zero input gradients | Real 3B checkpointing backward + Swift bridge contract |
| LLM-Level Token | `audio_pyramid_attention_pruning` | `train_aud_sft_audio_pyramid.yaml` | 25→4 audio tokens; finite non-zero input gradients | Real 3B Prefill/Decode + checkpointing backward + Swift bridge contract |
| LLM-Level Operation | `structured_llm_layer_pruning` | `train_aud_sft_spade_operation_only.yaml` | 36→33 Thinker layers; 231,230,976 fewer parameters | Real 3B generate/backward + Transformers export/reload + Swift bridge contract |

Eight active methods and six target candidates maintain Algorithm, Audio Variant,
Qwen Binding, and exact SupportUnits only in the multimodal registry, served by four Binding executors: Projector Token, Encoder Token, LLM Token,
and LLM Operation. The Swift bridge prepares semantic labels and runtime context under exact v2 contracts:
Projector/Encoder compress audio representations before Thinker
forward; LLM Token compresses at decoder Prefill layer boundaries; LLM Operation rewrites structure
before optimizer creation.

Distinguish evidence levels: Segmentwise Top-K and A-ToMe passed full Swift single-step subprocess,
checkpoint, and Manifest acceptance. Four newer methods passed real Qwen2.5-Omni-3B
forward/backward, non-zero input gradients, and Swift bridge/launch-plan regressions. Audio-Pyramid and
SPADE passed equivalent real backward; SPADE additionally passed generic Transformers structural export, hash Manifest,
and reload. Those latter six methods have not completed full Swift checkpoint/Manifest runs. This establishes framework training
paths and autograd, not full-dataset convergence.

Runtime modes were also tested: `default` has empty timing/debug; `profile` records forward time and
CUDA peaks; `debug` records 32 Audio Encoder layers and 36 LLM layers, including before/after token counts
for all 10 enabled A-ToMe layers. This validates training integration and single-step trainability,
not full-dataset convergence or final task quality.

For execution families and integration constraints, see [Audio Execution Families](../../reference/audio_execution_families.md).


### Evaluation Baselines

| Task | Configuration | Two-GPU entry point | Validation status |
| --- | --- | --- | --- |
| MME | `configs/eval/lmms_eval/qwen25_omni_img.yaml` | `scripts/eval/lmms_eval/qwen25_omni_2gpu.sh` | Retested |
| MMAU-test-mini | `configs/eval/lmms_eval/qwen25_omni_aud.yaml` | `scripts/eval/lmms_eval/qwen25_omni_2gpu_aud.sh` | Retested |

Shared run conditions:

- bfloat16 and FlashAttention2;
- Default lmms-eval chat path, without `--force_simple`;
- One model copy per worker; Accelerate shards data and aggregates results;
- `use_audio_in_video: false`;
- Checkpoints injected through `MODEL_PATH` or `QWEN25_OMNI_MODEL_PATH`, without binding scripts to a particular run.

The MMAU task owns `max_new_tokens` and `do_sample`. Platform audio configurations set `until: []` to prevent lmms-eval's default `"\n\n"` delimiter from truncating decoded replies, matching full-response scoring in the current native Qwen2.5-Omni chat wrapper.


### Real-checkpoint Smoke Tests for New Compression Methods

Four new methods completed `generate` on the same Qwen2.5-Omni-3B checkpoint and a single real audio sample;
all generated at least one token, with actual lengths reconciled through controller reports: LTBM
25→12, SA-MAP 25→12, Encoder TopK 25→18, Progressive Pruning 25→16.
These results validate real-model integration, not target-scale MMAU quality or efficiency comparisons.


### LLM-level Lifecycle Smoke Tests

On the same real Qwen2.5-Omni-3B checkpoint, Audio-Pyramid successively compressed 25 audio tokens to
13, 7, and 4; recorded 1 Prefill and 3 Decode steps, with `selection_repeated_during_decode=false`.
The run also covered native three-axis M-RoPE, standard `DynamicCache`, and gradient-checkpointed SFT
loss backward, with 12,800 non-zero audio-input gradient elements.

Before optimizer creation, SPADE Operation-Only rewrote Thinker from 36 to 33 layers, removing
231,230,976 parameters. The rewritten model completed generate/backward and exported a Transformers checkpoint and hash Manifest as a `thinker_only` artifact.
After reload it retained 33 layers and generated another 4
tokens. This validates only explicit/precomputed layer selection and whole-layer removal, excluding WLI analysis, automatic layer selection, distillation,
head/FFN pruning, and Talker.


### AudioLLM v2 and Analysis Minimal Retest

This minimal retest used an existing Qwen2.5-Omni-3B, synthetic 1-second 16 kHz WAV, and a fully offline environment.

| Scope | Real 3B result |
| --- | --- |
| Uncompressed Analysis baseline | Each of seven probes produced one nonempty `AnalysisRecord`; 0 skipped; Manifest invariants passed |
| Segmentwise Top-K + Representation | Nonempty record after Projector compression; 0 skipped; 25→6 audio tokens, LLM input 81→62 |
| A-ToME + Representation | Nonempty record after Encoder compression; 0 skipped; 50→20 Encoder tokens, 25→10 audio tokens |
| Audio-Pyramid + Representation | Compression at layer 8 exit, observation at layer 9 entry; nonempty record; 0 skipped; 25→13→7→4 |
| SPADE + Representation | Nonempty record after 36→33 Thinker layers; 0 skipped; consecutive structural indices |
| Backward across four execution families | Finite Segmentwise, A-ToME, Audio-Pyramid, and SPADE losses; target inputs each have 12,800 finite non-zero gradient elements |

Seven probes reuse shared ImageLLM implementations; Qwen adds audio semantics only in semantic bindings and effective-token-layout
providers. Scope is audio tokens already inserted into Thinker/LLM prompts, excluding
Audio Encoder-specific probes, Talker, and Token2Wav. LLM token compression groups by each layer's effective entry layout,
never interpreting compressed hidden states using pre-compression audio spans.
