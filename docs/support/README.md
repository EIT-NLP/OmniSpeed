# Model and Compression Method Support Matrix

English | [简体中文](README.zh.md)

This table summarizes integrated compression methods by modality, compression stage, action, and supported model.
Checked on: 2026-11-24; code baseline: `wh/dev-hpc@134bb9e`.

## Backbone and Modality Entry Points

This table distinguishes compression paths. A native model accepting an input does not establish compression or training evidence for that path.

| Backbone | Image compression | Audio compression | Video compression |
| --- | --- | --- | --- |
| Qwen2.5-VL | [Image status](image/status.md) | Outside this table's scope | [Video status](video/status.md) |
| Qwen3-VL | [Image status](image/status.md) | Outside this table's scope | [Video status](video/status.md) |
| LLaVA-OneVision | [Image status](image/status.md) | Outside this table's scope | [Video status](video/status.md) |
| Qwen2.5-Omni | Native image baseline: [Omni validation](audio/status.md); does not inherit the ImageLLM compression matrix | [Audio and Omni status](audio/status.md) | Not inferred from image/audio results |

## How to Read This Table

- **Integrated** means a corresponding Binding and callable executor are registered; it does not establish real-model, full-training, quality, or speed validation. See detailed documentation below for configurations and validation scope.
- **Compression stage** follows the implementation's actual location: Encoder, Projector, LLM, or a combination; auxiliary calibration is not a compression stage.
- **Compression actions** use project categories: `Prune` includes token pruning/merging; `Skip` includes computation skipping and layer/head/channel pruning; `Replace` uses lightweight modules; `Quant` denotes quantization, with no integrated entries yet.
- Method names link to papers or implementation notes; `(OmniSpeed)` marks project-owned implementations.
- **Three image backbones** means Qwen2.5-VL, Qwen3-VL, and LLaVA-OneVision; results for one do not establish missing-backbone support.
- Counts use method × modality: a method is counted separately across modalities; AdaLLaVA-L/H and aliases form one item, while CDPruner/DPPruner are separate.

## Count Summary

| Modality | Token | Operation | Total |
| --- | ---: | ---: | ---: |
| Image | 33 | 11 | 44 |
| Audio | 13 | 1 (structural pruning implemented; public release pending) | 14 |
| Video | 9 | 0 (public release pending) | 9 |
| Total | 55 | 12 | 67 |

Counts cover only implementations present on this branch, excluding unpublished content, other-branch-only implementations, and planned methods. Quantization, 3D compression, and new joint audio-video methods are excluded.
Audio structural layer pruning is implemented here and counted; pending public release describes its external release status.

### Comparison-method Counts

New image comparison implementations comprise **14 groups, 17 algorithm IDs, and 51 three-backbone bindings**.
CDPruner/DPPruner form one group; AdaLLaVA-L/H and the `adallava` alias form one group.
This differs from the method × modality totals above. See
[Comparison-method Integration](image/comparison_methods.md) for implementations, configurations, and validation boundaries.

## Image

| Method | Compression stage | Compression action | Supported models |
| --- | --- | --- | --- |
| [ToMe](https://mlanthology.org/iclr/2023/bolya2023iclr-token/) | Encoder / Projector | Prune | Three image backbones |
| [SAINT](https://arxiv.org/abs/2503.11549) | Qwen2.5-VL: Encoder; others: Projector | Prune | Three image backbones |
| [AIM](https://openaccess.thecvf.com/content/ICCV2025/html/Zhong_AIM_Adaptive_Inference_of_Multi-Modal_LLMs_via_Token_Merging_and_ICCV_2025_paper.html) | Projector | Prune | Three image backbones |
| [PACT](https://openaccess.thecvf.com/content/CVPR2025/html/Dhouib_PACT_Pruning_and_Clustering-Based_Token_Reduction_for_Faster_Visual_Language_CVPR_2025_paper.html) | LLM | Prune | Three image backbones |
| [VisionZip](https://openaccess.thecvf.com/content/CVPR2025/html/Yang_VisionZip_Longer_is_Better_but_Not_Necessary_in_Vision_Language_CVPR_2025_paper.html) | Projector | Prune | Three image backbones |
| [PyramidDrop](https://arxiv.org/abs/2410.17247) | LLM | Prune | Three image backbones |
| [DivPrune](https://openaccess.thecvf.com/content/CVPR2025/html/Alvar_DivPrune_Diversity-based_Visual_Token_Pruning_for_Large_Multimodal_Models_CVPR_2025_paper.html) | Projector | Prune | Three image backbones |
| [MMTok](https://proceedings.iclr.cc/paper_files/paper/2026/hash/4f8745c0ca5c951a92844ad7668cfca5-Abstract-Conference.html) | Projector | Prune | Three image backbones |
| [VisPruner](https://openaccess.thecvf.com/content/ICCV2025/html/Zhang_Beyond_Text-Visual_Attention_Exploiting_Visual_Cues_for_Effective_Token_Pruning_ICCV_2025_paper.html) | Projector | Prune | Three image backbones |
| [ZOO-Prune](https://openaccess.thecvf.com/content/CVPR2026/html/Kim_ZOO-Prune_Training-Free_Token_Pruning_via_Zeroth-Order_Gradient_Estimation_in_Vision-Language_Models_CVPR_2026_paper.html) | Projector | Prune | Three image backbones |
| [FastV](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/6290_ECCV_2024_paper.php) | LLM | Prune | Three image backbones |
| [SGL](https://arxiv.org/abs/2412.03324) | LLM | Prune | Three image backbones |
| [DART](https://aclanthology.org/2025.emnlp-main.505/) | LLM | Prune | Three image backbones |
| [D2Pruner](https://arxiv.org/abs/2512.19443) | LLM | Prune | Three image backbones |
| [SparseVLM](https://proceedings.mlr.press/v267/zhang25s.html) | LLM | Prune | Three image backbones |
| [FinePruner](https://doi.org/10.1109/TIP.2026.3687073) | LLM | Prune | Three image backbones |
| [BTP](https://proceedings.neurips.cc/paper_files/paper/2025/hash/5aab3631d0d3131281fb88265db69480-Abstract-Conference.html) | LLM | Prune | Three image backbones |
| [HalfV](https://arxiv.org/abs/2604.16462) | LLM | Prune | Three image backbones |
| [TransPrune](https://openaccess.thecvf.com/content/CVPR2026/html/Li_TransPrune_Token_Transition_Pruning_for_Efficient_Large_Vision-Language_Model_CVPR_2026_paper.html) | LLM | Prune | Three image backbones |
| [Nüwa](https://proceedings.iclr.cc/paper_files/paper/2026/hash/a46156bd3579c3b268108ea6aca71d13-Abstract-Conference.html) | Projector / LLM | Prune | Three image backbones |
| [RESTORE](https://proceedings.mlr.press/v306/cho26b.html) | Projector | Prune | Three image backbones |
| [PruMerge](https://openaccess.thecvf.com/content/ICCV2025/html/Shang_LLaVA-PruMerge_Adaptive_Token_Reduction_for_Efficient_Large_Multimodal_Models_ICCV_2025_paper.html) | Projector | Prune | Three image backbones |
| [GAP](https://arxiv.org/abs/2506.21873) | Projector | Prune | Three image backbones |
| [FEATHER](https://openaccess.thecvf.com/content/ICCV2025/html/Endo_Feather_the_Throttle_Revisiting_Visual_Token_Pruning_for_Vision-Language_Model_ICCV_2025_paper.html) | LLM | Prune | Three image backbones |
| [IVC-Prune](https://openreview.net/forum?id=T6np2Ld3ag) | LLM | Prune | Three image backbones |
| [Bifocal](https://arxiv.org/abs/2610.18399) | Projector | Prune | Qwen2.5-VL |
| [CDPruner](https://proceedings.neurips.cc/paper_files/paper/2025/hash/2433fec2144ccf5fea1c9c5ebdbc3924-Abstract-Conference.html) | Projector | Prune | Three image backbones |
| [DPPruner](https://proceedings.neurips.cc/paper_files/paper/2025/hash/2433fec2144ccf5fea1c9c5ebdbc3924-Abstract-Conference.html) | Projector | Prune | Three image backbones |
| [EADP](https://arxiv.org/abs/2607.02484) | Projector | Prune | Three image backbones |
| [HiPrune](https://aclanthology.org/2026.findings-acl.162/) | Projector | Prune | Three image backbones |
| [VLM-Pruner](https://openaccess.thecvf.com/content/CVPR2026/html/Wu_VLM-Pruner_Buffering_for_Spatial_Sparsity_in_an_Efficient_VLM_Centrifugal_CVPR_2026_paper.html) | LLM | Prune | Three image backbones |
| [TwigVLM](https://openaccess.thecvf.com/content/ICCV2025/html/Shao_Growing_a_Twig_to_Accelerate_Large_Vision-Language_Models_ICCV_2025_paper.html) | LLM | Prune | Three image backbones |
| [CoreMatching](https://proceedings.mlr.press/v267/wang25eb.html) | LLM | Prune | Three image backbones |
| [MWOP Mask](https://arxiv.org/abs/2610.01434) | LLM | Skip | Qwen2.5-VL, LLaVA-OneVision |
| [DOP](https://arxiv.org/abs/2507.02909) | LLM | Skip | Three image backbones |
| [ShortV](https://openaccess.thecvf.com/content/ICCV2025/html/Yuan_ShortV_Efficient_Multimodal_Large_Language_Models_by_Freezing_Visual_Tokens_ICCV_2025_paper.html) | LLM | Skip | Three image backbones |
| [Skip-Vision](https://openaccess.thecvf.com/content/ICCV2025/html/Zeng_Skip-Vision_Efficient_and_Scalable_Acceleration_of_Vision-Language_Models_via_Adaptive_ICCV_2025_paper.html) | LLM | Skip | Three image backbones |
| [RedundancyLens](https://aclanthology.org/2025.findings-acl.1233/) | LLM | Skip | Three image backbones |
| [YOPO](https://arxiv.org/abs/2410.06169) | LLM | Skip | Three image backbones |
| [AdaLLaVA (L / H)](https://openaccess.thecvf.com/content/ICCV2025/html/Xu_Learning_to_Inference_Adaptively_for_Multimodal_Large_Language_Models_ICCV_2025_paper.html) | LLM | Skip | Three image backbones |
| [Short-LVLM](https://doi.org/10.1145/3746027.3755122) | LLM | Skip | Three image backbones |
| [Structural-Pruning-LVLM](https://link.springer.com/article/10.1007/s11263-026-02865-5) | LLM | Skip | Three image backbones |
| Attention Replacement (OmniSpeed) | LLM | Replace | Qwen2.5-VL, Qwen3-VL |
| FFN Replacement (OmniSpeed) | LLM | Replace | Qwen2.5-VL, Qwen3-VL |

Image scope notes:

- ToMe includes Encoder merging and output compaction; RESTORE's LLM integration is for calibration, not a claim of LLM token compression.
- AIM, SAINT, HalfV, and others differ in paper coverage; D2Pruner requires external calibrated priors. See image documentation below for restrictions.
- New comparison methods are restricted to one static image, batch 1, native dense models with eager/SDPA, and stage mutual exclusion.
- MWOP masks cover image/text masking. Replacement image branches cover two Qwen backbones, while shared image/text paths cover only Qwen3-VL. See [interfaces](../platform/interface_spec.md#46-operationaction) for shared replacement.

## Audio

| Method | Compression stage | Compression action | Supported models |
| --- | --- | --- | --- |
| [A-ToMe](https://www.isca-archive.org/interspeech_2023/li23i_interspeech.html) | Encoder | Prune | Qwen2.5-Omni |
| [Encoder Attention Top-K](https://arxiv.org/abs/2504.01690v2) | Encoder | Prune | Qwen2.5-Omni |
| [Progressive Attention Pruning](https://doi.org/10.1109/ICME57554.2024.10688073) | Encoder | Prune | Qwen2.5-Omni |
| [Segmentwise Top-K](https://arxiv.org/abs/2511.14293) | Projector | Prune | Qwen2.5-Omni |
| [LTBM](https://arxiv.org/abs/2605.25179) | Projector | Prune | Qwen2.5-Omni |
| [SA-MAP](https://www.preprints.org/manuscript/202606.0741/v1) | Projector | Prune | Qwen2.5-Omni |
| [FastSLM HTA](https://arxiv.org/abs/2601.06199v3) | Projector | Prune | Qwen2.5-Omni |
| [UniAvg](https://arxiv.org/html/2511.20973v1) | Projector | Prune | Qwen2.5-Omni |
| [UniSamp](https://arxiv.org/html/2511.20973v1) | Projector | Prune | Qwen2.5-Omni |
| [UnSeg](https://arxiv.org/html/2511.20973v1) | Projector | Prune | Qwen2.5-Omni |
| Audio-Pyramid (OmniSpeed) | LLM | Prune | Qwen2.5-Omni |
| [FastAdaSP](https://aclanthology.org/2024.emnlp-industry.33/) | LLM | Prune | Qwen2.5-Omni |
| [HeadRouter](https://arxiv.org/abs/2604.23717) | LLM | Prune | Qwen2.5-Omni |
| [Structural layer pruning (public release pending)](../reference/audio_methods_contract.md#p8) | LLM | Skip | Qwen2.5-Omni |

Audio methods act on corresponding Qwen2.5-Omni audio paths; they do not establish Talker training or arbitrary audio-video combinations.
Structural layer pruning uses algorithm ID `structured_llm_layer_pruning`, implementing SPADE's layer-removal subset given layer indices, without automatic selection or distillation. It is not audio MWOP; homepage Audio Operation remains pending release.

## Video

| Method | Compression stage | Compression action | Supported models |
| --- | --- | --- | --- |
| [METok](https://aclanthology.org/2025.emnlp-main.954/) | Projector / LLM | Prune | Video paths of the three backbones above |
| [PruneVid](https://arxiv.org/abs/2412.16117) | Projector / LLM | Prune | Video paths of the three backbones above |
| [VisionZip](https://openaccess.thecvf.com/content/CVPR2025/html/Yang_VisionZip_Longer_is_Better_but_Not_Necessary_in_Vision_Language_CVPR_2025_paper.html) | Projector | Prune | Video paths of the three backbones above |
| [FastVID](https://proceedings.neurips.cc/paper_files/paper/2025/hash/b2e63e36c57e153b9015fece2352a9f9-Abstract-Conference.html) | Projector | Prune | Video paths of the three backbones above |
| [VQToken](https://proceedings.neurips.cc/paper_files/paper/2025/hash/2f4d6f8e0f4f543db12260696b2a3551-Abstract-Conference.html) | Projector | Prune | Video paths of the three backbones above |
| [DyToK](https://proceedings.neurips.cc/paper_files/paper/2025/hash/e618beb9449d00eb87496f25ad404e46-Abstract-Conference.html) | Projector / LLM | Prune | Video paths of the three backbones above |
| [LongVU](https://proceedings.mlr.press/v267/shen25j.html) | Projector | Prune | Video paths of the three backbones above |
| [LLaMA-VID](https://arxiv.org/abs/2311.17043) | Projector | Prune | Video paths of the three backbones above |
| [DyCoKe](https://openaccess.thecvf.com/content/CVPR2025/html/Tao_DyCoke_Dynamic_Compression_of_Tokens_for_Fast_Video_Large_Language_CVPR_2025_paper.html) | Projector / LLM | Prune | Video paths of the three backbones above |

Video methods use independent `.video` variants; see video documentation below for model, phase, auxiliary-model, and fixed-configuration restrictions.
DyCoKe KV-view compression does not imply reduced physical KV-cache memory. There is currently no independent video Operation method; the homepage still marks it pending release.

## Detailed Documentation

- **Image**: [implementation and limitations](image/status.md), [comparison methods](image/comparison_methods.md), [MWOP masks](image/mwop_fixed_mask.md), [Attention / FFN replacement](image/modality_split.md).
- **Audio**: [status and baselines](audio/status.md), [basic methods and Audio-Pyramid](../reference/audio_methods_contract.md), [UniAvg / UniSamp / UnSeg](audio/candidate_methods.md), [FastSLM HTA](audio/fastslm_hta.md), [FastAdaSP](audio/fastadasp.md), [HeadRouter](audio/headrouter.md), [structural layer pruning](../reference/audio_methods_contract.md#p8).
- **Video**: [implementation and limitations](video/status.md).

## Query Implementations and Evidence

Paper positions, execution mechanisms, and validation evidence answer different questions:

| Question | Where to look | Supported conclusion |
| --- | --- | --- |
| Where does the paper reduce tokens or computation? | Paper-position classification below and paper descriptions | Original algorithm semantics, not implementation on the current backbone |
| Does the current configuration have an execution path? | `discover`'s `executor_available`, `--details` `targets` / `required_handles`, and the real task's `--plan_only` | An executor exists and static configuration satisfies contracts; actual model execution still needs validation |
| How far has validation progressed? | Exact Binding/modality/phase `validation`, with sources in `--details` | Registered passing/failing checks; unrecorded does not mean failed |

```bash
omnispeed discover --backbone qwen25_omni --modality audio --phase forward
omnispeed discover --backbone qwen25_vl --modality image --phase generate
omnispeed discover --backbone qwen3_vl --modality video --phase generate
omnispeed discover --backbone qwen25_omni --method operation_compression --phase prepare
```

Results project registered Algorithms/Variants/Bindings and `SupportUnit` records. This page no longer manually duplicates
active counts, phase lists, or complete evidence matrices. Narrow by `--name`, `--variant`, and `--binding`;
research modules use the same `--extension package.module:register` as execution configuration.
The Python entry point is `omnispeed.experiment_tools.discover_capabilities()`.

Default queries show implementation and `validation`: `passed` / `failed` / `not_recorded` mean registered
passes / failures / no records; `passed_and_failed` means both kinds exist. Empty `validation`
means no exact SupportUnit is registered for that binding. A test file is not a passing result; unrecorded is not failed.
`--details` and Python retain full `support`; `evidence` supplies historical sources.
`missing_evidence` lists passing records needed for internal status promotion, not failed tests;
`inference_active`, `train_step_verified`, and `train_verified` represent distinct evidence and are not interchangeable.
Research Bindings without SupportUnits remain discoverable with empty detailed `support`; missing evidence alone does not block valid research runs.
Unimplemented mechanisms, unknown configuration, unmet model structure, and actual execution conflicts are still rejected.

Changing positions, layer indices, custom rules, or combinations changes the applicability of historical evidence.
Runnability does not grant a new position the standard recipe's quality/training/efficiency conclusions; multiple individual-method records do not validate combinations.

## Operations and Unimplemented Mechanisms

Qwen2.5-Omni structural layer pruning and Qwen3-VL Attention/FFN replacement rewrite models during `prepare`,
before dynamic compression that depends on actual layer structure installs. Qwen3-VL replacement registers
Algorithm, Variant, and `prepare` Binding through `compressors/operation_registry.py`,
sharing definition resolution and Session installation with token methods. Capability status is `active`; newly registered
exact text/image `prepare` SupportUnits remain `declared` without inheriting token-method evidence.
These `.shared_llm` replacements restore original modules when the session ends; reloading the original checkpoint requires reapplying configuration.

Both plugins also have `.image_llm` variants selecting image-branch replacement with `modalities: [image]`
on Qwen2.5-VL / Qwen3-VL, jointly compiled by the public pipeline into physical modality-specific execution. Calling an individual image
binding executor cannot bypass joint compilation. Native text and image branches execute separately; selected Attention
layers exclude cross-modal edges, while unselected layers retain original behavior. Exact `prepare` SupportUnits remain `declared`.
See [modality-specific integration](image/modality_split.md) for configuration, CPU test scope, and full-model/branch-state save/restore.
Shared-module reconstruction and modality-specific sidecar restoration are distinct paths, not substitutes.

MWOP masks integrate as `fixed_mask.image_text` `prepare` Operations on LLaVA-OneVision
and Qwen2.5-VL, applying dense head/path/FFN masking with exact units `declared`. `fixed_mask` is this implementation's
code identifier. See [MWOP Masks](image/mwop_fixed_mask.md) for limited combinations and validation; arbitrary stacking with modality-specific replacement is unsupported.

```bash
omnispeed discover --name qwen3_vl_attention_replacement
omnispeed discover --backbone qwen25_vl --variant qwen3_vl_attention_replacement.image_llm --phase prepare
omnispeed discover --name fixed_mask --phase prepare
```

These Qwen3-VL methods appear in `items`; filter by backbone, modality, and `prepare`
phase for actual executors and exact evidence. `catalog_only` lists only catalog entries absent from the compression Algorithm
registry, without inventing variants, phases, or SupportUnits; exact modality/phase
filters exclude these entries.

Operation enums, quantization configuration, or KV terminology do not establish implementation. Execution requires corresponding mechanisms and
backbone contracts; nonidentity replacement does not automatically yield quality or efficiency benefits.

## Usage Entry Points

- Configure, run, and compare experiments: [Run Compression Experiments](../guides/1_run_compression_experiment.md)
- Public stage fields: [Configuration Reference](../reference/config.md#compression-stage)
- New methods and rules: [Develop Compression Methods](../guides/2_dev_compression_method.md)
