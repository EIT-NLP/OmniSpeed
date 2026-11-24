# Six Audio Compression Candidates for Qwen2.5-Omni

English | [简体中文](candidate_methods.zh.md)

> Lifecycle: `target`
> Last updated: 2026-09-16

This page records six candidates with Algorithm/Audio Variant/Qwen Binding/declared SupportUnit declarations, eval/train
configurations, and thin scripts. Research runs are allowed when actual mechanism contracts are satisfied. The configuration loader can infer unique identities;
expanded `algorithm/variant/binding` values enter effective configuration and run records. These methods do not enter
`ACTIVE_COMPRESSORS`; configuration or script existence does not establish formal support.

| Method | Plugin | Position | Existing evidence | Still needed before activation |
| --- | --- | --- | --- | --- |
| FastSLM HTA | `fastslm_hta_audio` | Projector Token | Numerical/native-small-model tests, weight restoration at two projector positions, real 3B joint-training loop below | Target-scale evidence for other declared scenarios; separate MMAU/efficiency validation |
| Uniform Average Pooling (UniAvg) | `uniform_average_pooling_audio` | Projector Token | Algorithm, numerical/native-small-model tests, v2 contracts, eval/train configurations | Real 3B generate/backward; separate MMAU/efficiency validation |
| Uniform Sampling (UniSamp) | `uniform_sampling_audio` | Projector Token | Algorithm, numerical/native-small-model tests, v2 contracts, eval/train configurations | Real 3B generate/backward; separate MMAU/efficiency validation |
| Unsupervised Segmentation (UnSeg) | `unsupervised_segmentation_audio` | Projector Token | Algorithm, natural-peak budget, numerical/native-small-model replay tests, v2 contracts, eval/train configurations | Real 3B generate/backward; separate MMAU/efficiency validation |
| FastAdaSP | `fastadasp_weighted_token_merging` | LLM Token | Paper-algorithm mapping, four-layer v2 contracts, eval/train configurations, representative real 3B compression/input-gradient/generation validation below | Prefill/Decode/cache/M-RoPE, checkpointing backward, and save/restore evidence for other declared scenarios; separate MMAU/efficiency validation |
| HeadRouter | `headrouter_dynamic_audio_pruning` | LLM Token | Official 3B profile mapping, four-layer v2 contracts, eval/train configurations | Real 3B profile path, Prefill/Decode/cache/M-RoPE, checkpointing backward, MMAU/efficiency |

All six v2 Algorithm/catalog entries declare candidate `eval` and `train` interfaces; exact SupportUnits
remain `declared`. Here, `train` means configurations can enter
the compression-training path for further validation, not that the paper proposes a training algorithm. Interpret backward/checkpoint evidence by
its specific scenario; it does not imply convergence or training quality. FastAdaSP, HeadRouter, UniAvg, UniSamp, and UnSeg compression
rules remain training-free; candidate training configurations train Qwen Thinker under fixed compression rules.

## Entry Points and Weights

Eval configurations are in `configs/eval/lmms_eval/qwen25_omni_aud_<method>.yaml`; train configurations are in
`configs/train/qwen2_5_omni/train_aud_sft_<method>.yaml`. Corresponding scripts use matching method suffixes.

Unlike the other five methods, FastSLM HTA has independent learnable weights. Evaluation must provide both a Qwen
backbone and an HTA checkpoint:

```bash
MODEL_PATH=/path/to/Qwen2.5-Omni-3B \
FASTSLM_HTA_CHECKPOINT_PATH=/path/to/Stage3_FastSLM.pt \
  scripts/eval/lmms_eval/qwen25_omni_1gpu_aud_fastslm_hta.sh
```

If a platform full-SFT checkpoint contains both Qwen and registered HTA, both variables may point to the same directory.
Scripts no longer guess a timestamped local run directory.

## Validated HTA Joint-training Scenario

On 2026-09-09, a real Qwen2.5-Omni-3B on one GPU with BF16/eager and two synthetic audio samples
ran through the public entry point: an Operation removed one layer, HTA attached at its original pre-projector position, and
HTA and final-norm parameters trained jointly. Two uninterrupted steps and a second step resumed from the first-step checkpoint matched exactly in parameters, Adam,
scheduler, and RNG; both parameter groups actually updated. The public restoration entry point then retained 35 layers,
loaded trained HTA, generated two tokens, and compressed 25 audio tokens to 1.

This evidence covers
the described full Swift checkpoint restoration, not full-parameter training, LoRA/DeepSpeed, other combinations, or quality benefits;
it does not automatically expand formal catalog or SupportUnit scope.

## Validated Representative FastAdaSP Scenario

A real Qwen2.5-Omni-3B validation with one second of audio is recorded: FastAdaSP
merged 25 audio tokens into 13, input gradients were finite and non-zero, and generation did not repeat selection. This adds
real-model evidence for a representative scenario, not validation of all configurations, cache/position scenarios, full training save/restore, or quality/efficiency.
Its catalog lifecycle remains `target` and exact SupportUnits remain `declared`.

## Activation Rules

Promote candidates item by item within explicit engineering scope, with behavior- and risk-based validation:

1. Method-specific schema, independent numerical references, exact-length/identity, and error-boundary tests;
2. Real generation with a fixed Qwen2.5-Omni-3B checkpoint, reconciling lengths against compression reports;
3. Corresponding gradient-checkpoint backward when claiming `train`; FastSLM additionally requires HTA save/reload;
4. Separate experiments for quality, efficiency, or paper reproduction under matching baseline/compressed protocols; these do not replace engineering evidence or gate every research run;
5. After recording evidence on status pages, promote catalog lifecycle and corresponding exact SupportUnits separately according to evidence; do not update only one layer.

Manifests from valid candidate v2 runs record
`compression_stages[].support_status` as `declared`, retaining exact SupportUnit keys;
catalog lifecycle remains `target`, distinct from formally active SupportUnits.
