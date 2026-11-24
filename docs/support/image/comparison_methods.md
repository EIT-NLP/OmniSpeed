# OV Comparison-method Integration

English | [简体中文](comparison_methods.zh.md)

This page covers implementation, configuration, and validation boundaries for new image comparison methods.
Code lives in `omnispeed/compressors/comparison/`; group counts are maintained in the [support matrix](../README.md#comparison-method-counts).

The three backbones are `llava_onevision`, `qwen25_vl`, and `qwen3_vl`. Methods have integrated executors;
`discover` shows executors and registered validation by default. `not_recorded` means no record, not failure.
Documented test results are not automatically registered in every exact SupportUnit; use `--details` for full records.
Internal SupportUnits remain `declared`, without automatic promotion from display changes:
native-small-model CPU forward, gradient, cache, generation, and persistence tests do not establish real-checkpoint quality, speed, or paper-result reproduction.
Existing methods' validation statuses are unchanged; historical runs from the input archive are not relabeled as framework evidence.

## Execution and Support Boundaries

Token methods use Projector/LLM `forward` for training or `generate` for evaluation;
Operation methods install through `prepare`, with actual compression occurring in subsequent model calls.
Current scope is batch 1, one static image, and native dense models with eager/SDPA; exact units are `declared`.
They do not automatically inherit historical image-matrix, position-exploration, or `operation.rules` coverage. Integration pages own configuration and calibration requirements.

## Implementations and Execution Phases

| Group | Algorithm ID | Actual integration | stage.execution_phase |
| --- | --- | --- | --- |
| CDPruner / DPPruner | `cdpruner`, `dppruner` | Instruction-conditioned DPP / visual-only DPP | `forward` / `generate` |
| EADP | `eadp` | Instruction-entropy filtering, spatial smoothing, importance quotas, facility-location selection | Same as above |
| HiPrune | `hiprune` | Shallow anchors/neighborhoods; deep attention fills the budget | Same as above |
| VLM-Pruner | `vlm_pruner` | Native K features, spatial-distance selection, weighted aggregation | `forward` / `generate` |
| TwigVLM | `twigvlm` | Backbone-initialized Twig branch, TTP, FinalWipe | `forward` / `generate` |
| CoreMatching | `core_matching` | Prefill core-neuron statistics and token selection; indexed FFN during decode | `forward` / `generate` |
| DOP | `dop` | DOP-V with VisPruner + depth truncation, plus depth-only; compact per-layer KV | `prepare` |
| ShortV | `shortv` | Retain full K/V in selected layers, skipping visual Q/O and FFN updates | `prepare` |
| Skip-Vision | `skip_vision` | Dominant/contextual grouping/aggregation, two learnable summaries, FFN skipping, post-prefill KV compaction | `prepare` |
| RedundancyLens | `redundancy_lens` | Hollow Attention, probe-activation channel pruning | `prepare` |
| YOPO | `yopo` | Calibrated head masks, deep visual-read truncation, optional local attention and FFN masks | `prepare` |
| AdaLLaVA | `adallava_l`, `adallava_h`, `adallava` | Latency token, L/H scheduling, straight-through training sampling, inference-plan reuse | `prepare` |
| Short-LVLM | `short_lvlm` | Calibrated layer removal and SCP subspace input projection | `prepare` |
| Structural-Pruning-LVLM | `structural_pruning` | Calibrated block-influence layer policy, synchronized prefill/decode skipping | `prepare` |

`prepare` means installation after model loading; installed methods affect forward and generation, not only one computation during preparation.
Operation methods retain the native decoder loop. Token methods reuse layout/label/cache repair or synchronize selection at native decoder input boundaries.

All new bindings require **batch size 1, one static image, native dense models with eager/SDPA**, excluding video, multiple images, packing, padding-free, MoE, and quantized models.
Enable one new comparison stage at a time; it shares a mutually exclusive runtime slot with existing image compression stages.

## Backbone Adaptation

- **OneVision**: preserves actual AnyRes crop/unpad layouts. CD/DP/EADP/HiPrune/DOP-V select within crops, then map to packed images, generally retaining `image_newline`. Budgets count patches per crop; unpadding/newlines affect final token counts. VLM-Pruner and TwigVLM selection over the entire visual span may remove newlines.
- **Qwen2.5-VL**: uses the actual `image_grid_thw` post-merger rectangular grid and retains three-axis MRoPE. HiPrune uses window attention with actual per-layer `cu_seqlens`, restoring spatial order through native window permutations.
- **Qwen3-VL**: preserves native Q/K norm and MRoPE. Token selection, weighted aggregation, and Skip-Vision mappings synchronize DeepStack; Twig retains corresponding-layer DeepStack injection.
- CDPruner/EADP extract only the current ChatML user instruction, excluding system text, role/image markers, and supervised answers. Standard Qwen ChatML templates are required.
- Qwen lacks OV's multicrop budget: `tokens_per_crop` means the current image's **total post-merger token budget** in Qwen bindings. OV total-token ratios cannot be directly interpreted as equivalent Qwen ratios.
- DOP-V uses specified SigLIP-layer features/attention on OV. Qwen groups native visual-layer patch features and aggregates attention, selecting at merger output. This differs from the paper's Qwen input-scaling strategy.

## Configuration

Complete dual-purpose training/evaluation examples are in [`configs/comparison/`](../../../configs/comparison):
[`llava_onevision_dop_v.yaml`](../../../configs/comparison/llava_onevision_dop_v.yaml),
[`qwen25_vl_dop_v.yaml`](../../../configs/comparison/qwen25_vl_dop_v.yaml),
[`qwen3_vl_dop_v.yaml`](../../../configs/comparison/qwen3_vl_dop_v.yaml).
Set the corresponding model-path variable, `OMNISPEED_TRAIN_DATASET`, and `OMNISPEED_RUN_DIR`, then use ordinary `omnispeed train/eval --config ...`.
These are interface smoke-test policies, not quality-calibrated recommended budgets; real-checkpoint Swift/lmms-eval runs are not complete.

For example, inspect a Qwen2.5-VL dual-purpose configuration from the repository root without loading models or creating artifacts:

```bash
export QWEN25_VL_MODEL_PATH=/absolute/path/to/Qwen2.5-VL-3B-Instruct
export OMNISPEED_TRAIN_DATASET=/absolute/path/to/image_train.jsonl
export OMNISPEED_RUN_DIR=/absolute/path/to/runs/qwen25_dop_eval
python -m omnispeed.cli.main eval --plan_only --config configs/comparison/qwen25_vl_dop_v.yaml
export OMNISPEED_RUN_DIR=/absolute/path/to/runs/qwen25_dop_train
python -m omnispeed.cli.main train --plan_only --config configs/comparison/qwen25_vl_dop_v.yaml
```

Remove `--plan_only` for real execution; use different new directories for training and evaluation. For OV or Qwen3-VL, use
`LLAVA_ONEVISION_MODEL_PATH` or `QWEN3_VL_MODEL_PATH` and matching configurations. Evaluation requires only model/output variables consumed
by its task; training also needs image training data. A successful plan does not validate weights, data, or calibration quality.

Exact identities are `algorithm=<ID>`, `variant=<ID>.image`, `binding=<ID>.image.<backbone>`.
The first three groups use `placement=projector_level`, `method=token_compression`, and `object_family=tensor_slot`.
VLM-Pruner, TwigVLM, and CoreMatching use the same method/object_family with `placement=llm_level`.
Others use `placement=llm_level`, `method=operation_compression`, and `object_family=module_unit`.

The DOP configuration below fits in `pipeline.stages`. Depth 1 is for interface smoke tests only; formal experiments must use depth calibrated for current weights:

```yaml
- name: dop
  enabled: true
  plugin: dop
  algorithm: dop
  variant: dop.image
  binding: dop.image.qwen25_vl
  placement: llm_level
  method: operation_compression
  object_family: module_unit
  execution_phase: prepare
  modalities: [image]
  target_modalities: [image]
  config:
    token_reducer: none
    mha_depth: 1
    mlp_depth: 1
```

Token-method example:

```yaml
- name: cdpruner
  plugin: cdpruner
  algorithm: cdpruner
  variant: cdpruner.image
  binding: cdpruner.image.qwen3_vl
  placement: projector_level
  method: token_compression
  object_family: tensor_slot
  execution_phase: forward
  modalities: [image]
  target_modalities: [image]
  config: {tokens_per_crop: 128}
```

Token training stages use `forward`; Token evaluation on all three backbones uses `generate`.
Operation stages retain `prepare` for both training and evaluation.

| Method | Required/common parameters | Constraints |
| --- | --- | --- |
| CD/DP | `tokens_per_crop` | OV uses `anyres_assembly: onevision_unpad`, `position_id_mode: reindex` |
| EADP | `tokens_per_crop`, `alpha`, `beta`, `spatial_kernel_size` | Qwen smooths over actual dimensions; single-row/column grids supported |
| HiPrune | `tokens_per_crop`, `alpha`, `object_layer`, `vision_layer` | Object layer is one-based; vision layer is zero-based and allows `-1`; default Qwen shallow layers map by encoder depth |
| VLM-Pruner | `prune_after_layer`, `retain_ratio` | Subsequent decoder layers must remain |
| TwigVLM | `twig_start_layer`, `twig_layer_count`, `average_retention_ratio`, `final_wipe_layer_fraction` | Branch cannot exceed depth; FinalWipe follows TTP and precedes the final layer |
| CoreMatching | `prune_after_layer`, `token_core_ratio`, `sentence_core_ratio` | Optional `minimum_visual_retain_ratio` / `maximum_visual_retain_ratio` adapt budgets; decode currently requires ordinary Linear FFNs |
| DOP | `mha_depth`, `mlp_depth`, `token_reducer`, `tokens_per_crop` | `vispruner` is the default DOP-V path; `none` prunes operation depth only; depths cannot exceed the model |
| ShortV | `replaced_layers` | Calibrate for the current decoder; zero-based indices |
| Skip-Vision | `attention_visual_retain_ratio`, `ffn_visual_retain_ratio` | Two trainable summary modules; required groups may prevent nominal budgets on small images |
| RedundancyLens | `attention_reduction_layers`, `ffn_reduction_layers`, `attention_range`, `operation_backend` | Original mask semantics and `indexed_structural` supported; not a sparse attention kernel |
| YOPO | `head_mask_source`, `head_mask_path`, `head_prune_start_layer`, `layer_drop_start_layer` | `file` loads a current-checkpoint calibrated mask; `none` explicitly disables head pruning for ablation |
| AdaLLaVA-L | `num_prefix_layers`, `active_layers`, `target_flops_retain_ratio` | `adallava` aliases L; active includes the fixed prefix |
| AdaLLaVA-H | `num_prefix_layers`, `active_units`, `target_flops_retain_ratio` | GQA group alignment; native head count/depth must match; nondivisible FFN channels use contiguous near-equal groups |
| Short-LVLM | `pruned_layers`, `candidate_layers`, `projection_pairs`, `calibration_asset_path`, `subspace_rank` | Consistent calibrated FLOPs and geometry fields are also required; see below |
| Structural | `pruned_layers`, `original_layer_count`, `target_flops_retain_ratio` | Retain ratio must equal retained whole-layer fraction, with at least one layer remaining |

## Weights, Calibration, and Reproduction Scope

- **TwigVLM** is fixed to `initialization_only`, without a trained twig checkpoint; it is not a trained paper model and does not implement self-speculative decoding.
- **Structural-Pruning** covers the input package's ShortGPT depth branch, not all width-pruning branches or recovery-training results.
- **DOP, CoreMatching, Short-LVLM** retain the input package's stated paper-formula/adaptation implementations, without a new claim of equivalence to official results.
- **YOPO** retains distinct `qwen2vl_pre_softmax` and `llava_post_softmax` semantics. This release bundles no precomputed masks; defaults require `head_mask_source: file` and `head_mask_path` calibrated for the current checkpoint. `none` disables head pruning only, not other YOPO pruning. Generate masks through the workflow below; shared LLM backbones or geometry do not justify direct reuse. Optional neighborhood masks require `neighbor_grid_width` matching actual grids; OV AnyRes multiple views are not one rectangle, so this ablation is disabled by default.
- **Short-LVLM** requires external SCP `.pt`; the input archive did not provide the referenced binary. Assets contain `format: short_lvlm_scp_asset_v1`, `projection_pairs`, `metadata.hidden_size`, and `bases[str(retained_layer)]`, with basis shape `[hidden_size, subspace_rank]`. Configuration `flops_reference_decoder_layers`, `calibrated_flops_ratio`, `calibrated_absolute_target_error`, and `target_flops_ratio` must match the policy. Current removable input projections implement `W(I+VVᵀ)` without in-place weight changes; forward equivalence does not establish identical optimization or speed.
- New AdaLLaVA / Skip-Vision parameters are saved by `model.save_pretrained()` as `comparison_adallava.safetensors` / `comparison_skip_vision.safetensors` and restored on reinstall from that directory. Native full-checkpoint save/restore is tested; saving new parameters in PEFT/Swift adapter-only checkpoints lacks real-run evidence and cannot be assumed.
- AdaLLaVA training currently requires `gradient_checkpointing: false`. Check test files for methods with independent checkpoint-replay tests; do not extrapolate one method's validation to all methods.
- FLOPs formulas and fixed OV calibration geometry in the input package are reference-implementation context only. Token retention, simulated FLOPs, physical parameter reduction, and measured latency are different metrics.

## YOPO User-provided Calibration Masks

The project retains attribution to the [YOPO paper](https://arxiv.org/abs/2410.06169) and the team's reimplementation.
No precomputed masks are currently provided; publication will be decided after complete artifacts are organized. Users must calibrate their actual checkpoint
through the YOPO analysis workflow. Successful loading or a shared LLM architecture does not establish effectiveness.

1. Fix model-weight version, processor, prompt template, and calibration samples; record actual visual-token spans.
   Check OV AnyRes and Qwen2.5-VL preprocessing separately.
2. Collect per-layer/per-head attention statistics on the target model. In the [implementation](../../../omnispeed/compressors/comparison/yopo.py),
   `yopo_visual_attention_ratio` takes attention probabilities and visual spans and computes the selected query's
   visual/nonvisual attention mass ratio. The default query is the final position; collection must match the experiment.
3. Aggregate `[layers, heads]` statistics according to the calibration design, then generate a budgeted mask.
   `select_yopo_active_head_mask` selects a fixed average number of retained heads;
   `select_yopo_flops_policy` searches budgets using existing statistics, sample shapes, and model dimensions.
   These helpers do not automatically collect calibration samples from real models.
4. Save retained head indices per layer as JSON `active_heads`, or save a `[layers, heads]`
   boolean matrix. JSON indices are layer-ordered, zero-based, and unique within a layer; `true` means retain.
   Separately record checkpoint, data, budget, and analysis configuration; a generic model name does not replace actual provenance.
5. Add these parameters to YOPO configuration and run real inference/evaluation to establish effectiveness and computation behavior separately:

   ```yaml
   head_mask_source: file
   head_mask_path: /path/to/your/calibrated_mask.json
   ```

This is a parameter fragment, not a complete experiment configuration. The repository provides scoring, selection, and loading functions, but no generic
one-command OV/Qwen2.5-VL collection, aggregation, and export pipeline. Users must integrate their own analysis scripts;
no generation or validation records are added here. `head_mask_source: none` is only for explicit head-pruning-disabled ablations,
not a default substitute for a missing calibration file.

## Validation Entry Points

On 2026-10-03, relevant regressions ran in the Dev environment with `CUDA_VISIBLE_DEVICES=""`: **378 passed**.
Scope included all new tests, three-backbone provider bridges, MWOP, Swift lifecycle, compression session/definition/registry,
and `tests/integration/test_modality_split_cpu.py`; no GPUs or real-weight benchmarks were used.

New `tests/unit/test_comparison_*.py` tests cover independent DPP references, native three-backbone training/decode, VLM weighted-gradient replay,
rectangular grids, Qwen DeepStack, SCP assets, scheduler/summary-module save/restore, and public configuration/training transport for 51 exact bindings.
Training adapters record token changes separately from actual operation compression; Operation methods do not fabricate token-reduction evidence.

```powershell
python -m omnispeed.cli.main discover --kind compressor --name cdpruner
python -m pytest -q tests/unit/test_comparison_registry.py
```

Full native tests require the project's Python 3.10.20, PyTorch, Transformers 4.57.3, and OV vendored LLaVA.
Real-checkpoint end-to-end lmms-eval/ms-swift, target-dataset metrics, throughput, memory, and adapter-only reload of new parameters remain separately unverified.
