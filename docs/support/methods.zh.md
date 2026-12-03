[English](methods.md) | 简体中文

<!-- 由 `python scripts/generate_support_docs.py --write` 自动生成，请勿手工修改。 -->

# 内置方法目录（共 88 项）

OmniSpeed v1.0 内置 **88 项压缩方法、基础原语与只读探针**，无需加载模型权重即可通过 `omnispeed.list_methods()` 秒级枚举。

## 分类统计

| 类别 | 数量 |
| --- | ---: |
| Token 压缩（`token`） | 56 |
| 算子压缩（`operation`） | 24 |
| KV 缓存压缩（`kv`） | 1 |
| 量化（`quant`） | 2 |
| 只读诊断探针（`probe`） | 3 |
| 基础原语（`primitive`） | 2 |
| **总计** | **88** |

## Token 压缩（`token`）（56）

| 方法键 | 实现类 | 适用范围 | 溯源类别 | 论文 / 参考来源 |
| --- | --- | --- | --- | --- |
| `a_tome` | `AToMePruner` | `audio` | `clean_room` | Accelerating Transducers through Adjacent Token Merging (A-ToMe, Interspeech 2023, arXiv:2306.16009) |
| `apack` | `APACKPruner` | `omni` | `clean_room` | Deferred Audio Pruning with Local Audio-Visual Dynamics for Omni-LLMs (A-PACK, arXiv:2608.08794) |
| `audiotetris` | `AudioTETRISPruner` | `audio` | `clean_room` | AudioTETRIS: Acoustic-Flux and Cross-Modal Attention Audio Token Pruning (OpenReview 2026, arXiv:2610.13600) |
| `bgstream` | `BGStreamPruner` | `video, streaming` | `clean_room` | BGStream: Online Bilateral Grid Aggregation for Streaming Video LLMs (OpenReview 2026) |
| `bifocal` | `BifocalPruner` | `image` | `original` | Bifocal: Training-Free Mixed Granularity Visual Token Pruning for Multimodal LLMs (The OmniSpeed Authors) |
| `cdpruner` | `CDPruner` | `image` | `clean_room` | Beyond Attention or Similarity: Maximizing Conditional Diversity for Token Pruning in MLLMs (CDPruner, NeurIPS 2025) |
| `dap_audio` | `AffinityPoolingPruner` | `audio` | `clean_room` | Do We Need Distinct Representations for Every Speech Token? (Affinity Pooling / DAP, ACL 2026 Findings) |
| `dart` | `DARTPruner` | `image` | `clean_room` | Stop Looking for Important Tokens in Multimodal Language Models: Duplication Matters More (DART, EMNLP 2025) |
| `dash_omni` | `DASHPruner` | `omni` | `clean_room` | DASH: Dynamic Audio-Driven Semantic Chunking for Efficient Omnimodal Token Compression (ECCV 2026, arXiv:2603.15685) |
| `divprune` | `DivPrunePruner` | `image` | `clean_room` | DivPrune: Diversity-based Visual Token Pruning for Large Multimodal Models (CVPR 2025) |
| `dycoke` | `DyCokePruner` | `video` | `clean_room` | DyCoke: Dynamic Compression of Tokens for Fast Video Large Language Models (CVPR 2025) |
| `dynvid` | `DynVidPruner` | `video` | `clean_room` | DynVid: Dynamic Spatiotemporal Token Allocation for Video Large Language Models (OpenReview 2026) |
| `fastadasp` | `FastAdaSPPruner` | `audio` | `clean_room` | FastAdaSP: Multitask-Adapted Efficient Inference for Large Speech Language Models (EMNLP 2024 Industry) |
| `fastv` | `FastVPruner` | `image` | `clean_room` | An Image is Worth 1/2 Tokens After Layer 2: Plug-and-Play Inference Acceleration for Large Vision-Language Models (Chen et al., ECCV 2024, arXiv:2403.06764) |
| `fastvid` | `FastVIDPruner` | `video` | `clean_room` | FastVID: Dynamic Density Pruning for Fast Video Large Language Models (NeurIPS 2025, arXiv:2503.11187) |
| `feather` | `FEATHERPruner` | `image` | `clean_room` | Feather the Throttle: Revisiting Visual Token Pruning for Vision-Language Model Acceleration (FEATHER, ICCV 2025) |
| `ficoco_v` | `FiCoCoVPruner` | `image` | `clean_room` | Filter, Correlate, Compress: Training-Free Token Reduction for MLLM Acceleration (AAAI 2026) |
| `fitprune` | `FitPrunePruner` | `image` | `clean_room` | Fit and Prune: Fast and Training-free Visual Token Pruning for Multi-modal Large Language Models (FitPrune, AAAI 2025, arXiv:2409.10197) |
| `flashgaze` | `FlashGazePruner` | `video` | `clean_room` | FlashGaze: Multi-Scale Adaptive Video Token Compression (OpenReview 2026, arXiv:2610.04225) |
| `flowcut` | `FlowCutPruner` | `image` | `clean_room` | FlowCut: Rethinking Redundancy via Information Flow for Efficient Vision-Language Models (NeurIPS 2025) |
| `framefusion` | `FrameFusionPruner` | `video` | `clean_room` | FrameFusion: Combining Similarity and Importance for Video Token Reduction on Large Vision Language Models (ICCV 2025) |
| `headrouter` | `HeadRouterPruner` | `audio` | `clean_room` | HeadRouter: Dynamic Head-Weight Routing for Task-Adaptive Audio Token Pruning in Large Audio Language Models (ACM MM 2026, arXiv:2604.23717) |
| `holitom` | `HoliTomPruner` | `video` | `clean_room` | HoliTom: Holistic Token Merging for Fast Video Large Language Models (NeurIPS 2025) |
| `illava` | `ILLaVAPruner` | `image` | `clean_room` | iLLaVA: An Image is Worth Fewer Than 1/3 Input Tokens in Large Multimodal Models (ICLR 2026) |
| `longvu` | `LongVUPruner` | `video` | `clean_room` | LongVU: Spatiotemporal Adaptive Compression for Long Video-Language Understanding (ICML 2025) |
| `ltbm` | `LTBMPruner` | `audio` | `clean_room` | Locality Matters for Training-Free Audio Token Compression in Audio-Language Models (LTBM, arXiv:2605.25179) |
| `mmtok` | `MMTokPruner` | `image` | `clean_room` | MMTok: Multimodal Coverage Maximization for Efficient Inference of VLMs (ICLR 2026) |
| `moco_omni` | `MoCoPruner` | `omni` | `clean_room` | MoCo: Modality-Decoupled Token Compression for Omni-Modal LLMs (OpenReview 2026) |
| `mustdrop` | `MustDropPruner` | `image` | `clean_room` | Multi-Stage Vision Token Dropping: Towards Efficient Multimodal Large Language Model (MustDrop, arXiv:2411.10803) |
| `omnifit` | `OmniFitPruner` | `omni` | `clean_room` | OmniFit: Bridging Modalities via Layer-Adaptive Token Compression for Omnimodal Large Language Models (ICML 2026) |
| `omnifocus` | `OmniFocusPruner` | `omni` | `clean_room` | OmniFocus: Query-Guided Modality-Balanced Token Compression for Omni-Modal Large Language Models (arXiv:2607.03050) |
| `omnipack` | `OmniPackPruner` | `omni` | `clean_room` | OmniPack: Unified Token Compression for Efficient Omni-modal Large Language Models (arXiv:2608.03812) |
| `omnisift` | `OmniSIFTPruner` | `omni` | `clean_room` | OmniSIFT: Modality-Asymmetric Token Compression for Efficient Omni-modal Large Language Models (ICML 2026) |
| `omnitrim` | `OmniTrimPruner` | `omni` | `clean_room` | OmniTrim: Activity-Balanced Audio-Visual Token Compression for Omni-Modal LLMs (OpenReview 2026) |
| `omnizip` | `OmniZipPruner` | `omni` | `clean_room` | OmniZip: Audio-Guided Dynamic Token Compression for Fast Omnimodal Large Language Models (CVPR 2026) |
| `pact` | `PACTPruner` | `image` | `clean_room` | PACT: Pruning and Clustering-Based Token Reduction for Faster Visual Language Models (CVPR 2025) |
| `prumerge` | `PruMergePruner` | `image` | `clean_room` | LLaVA-PruMerge: Adaptive Token Reduction for Efficient Large Multimodal Models (ICCV 2025, arXiv:2403.15388) |
| `prunevid` | `PruneVidPruner` | `video` | `clean_room` | PruneVid: Visual Token Pruning for Efficient Video Large Language Models (ACL 2025 Findings) |
| `pyramid_drop`（别名：`pdrop`） | `PyramidDropPruner` | `image` | `clean_room` | Conical Visual Concentration for Efficient Large Vision-Language Models (PyramidDrop / PDrop, CVPR 2025) |
| `q_cal` | `QCalPruner` | `image` | `clean_room` | Q-Cal: Query-Calibrated Visual Token Pruning for Multimodal Large Language Models (OpenReview 2026) |
| `seats` | `SEATSPruner` | `omni` | `clean_room` | Stage-Adaptive Token Selection for Efficient Omni-Modal LLMs (SEATS, arXiv:2605.20035) |
| `segmentwise_topk` | `SegmentwiseTopKPruner` | `audio` | `clean_room` | Segmentwise Pruning in Audio-Language Models (ICASSP 2026, arXiv:2511.14293) |
| `slowfast` | `SlowFastPruner` | `video` | `clean_room` | SlowFast-LLaVA-1.5: A Family of Token-Efficient Video Large Language Models for Long-Form Video Understanding (COLM 2025, arXiv:2503.18943) |
| `sparsevlm` | `SparseVLMPruner` | `image` | `clean_room` | SparseVLM: Visual Token Sparsification for Efficient Vision-Language Model Inference (ICML 2025) |
| `speechprune` | `SpeechPrunePruner` | `audio` | `clean_room` | SpeechPrune: Context-aware Token Pruning for Speech Information Retrieval (ICME 2025, arXiv:2412.12009) |
| `streamingtom` | `StreamingTOMPruner` | `video, streaming` | `clean_room` | StreamingTOM: Streaming Token Compression for Efficient Video Understanding (CVPR 2026, arXiv:2510.18269) |
| `streamprune` | `StreamPrunePruner` | `video, streaming` | `clean_room` | StreamPrune: Causal Query-Free Streaming Video Token Pruning (OpenReview 2026) |
| `timechat_dtd` | `TimeChatDTDPruner` | `video, streaming` | `clean_room` | TimeChat-Online: 80% Visual Tokens are Naturally Redundant in Streaming Videos (ACM MM 2025, arXiv:2504.17343) |
| `timeprune` | `TimePrunePruner` | `audio` | `clean_room` | TimePrune: Adaptive Temporal Resolution for Audio-Language Models (OpenReview 2026) |
| `tome` | `ToMePruner` | `image` | `clean_room` | Token Merging: Your ViT But Faster (Bolya et al., ICLR 2023, arXiv:2210.09461) |
| `unseg` | `UnSegPruner` | `audio` | `clean_room` | Towards Audio Token Compression in Large Audio Language Models (UnSeg, arXiv:2511.20973) |
| `vicostream` | `ViCoStreamCompressor` | `video, streaming` | `original` | ViCoStream: Streaming VideoLLMs Can Run Beyond 100 FPS with Stage-Wise Coordinated Inference (The OmniSpeed Authors, arXiv:2606.19849) |
| `visionzip` | `VisionZipPruner` | `image` | `clean_room` | VisionZip: Longer is Better but Not Necessary in Vision Language Models (CVPR 2025) |
| `vispruner` | `VisPruner` | `image` | `clean_room` | Beyond Text-Visual Attention: Exploiting Visual Cues for Effective Token Pruning in VLMs (VisPruner, ICCV 2025) |
| `vtw` | `VTWPruner` | `image` | `clean_room` | Boosting Multimodal Large Language Models with Visual Tokens Withdrawal for Rapid Inference (VTW, AAAI 2025, arXiv:2405.05803) |
| `zoo_prune`（别名：`zoo-prune`, `zooprune`） | `ZOOPrunePruner` | `image` | `clean_room` | ZOO-Prune: Training-Free Token Pruning via Zeroth-Order Gradient Estimation in Vision-Language Models (ZOO-Prune, CVPR 2026) |

## 算子压缩（`operation`）（24）

| 方法键 | 实现类 | 适用范围 | 溯源类别 | 论文 / 参考来源 |
| --- | --- | --- | --- | --- |
| `adaspark` | `AdaSparkCompressor` | `video` | `clean_room` | AdaSpark: Adaptive Sparsity for Efficient Long-Video Understanding (CVPR 2026) |
| `adavskip` | `AdaVSkipCompressor` | `image, general` | `clean_room` | AdaVSkip: Adaptive Visual Token Skipping across Layers for Efficient MLLMs Inference (arXiv:2609.15131) |
| `block_drop` | `BlockDropSkip` | `general` | `clean_room` | ShortGPT: Layers in Large Language Models are More Redundant Than You Expect (Men et al., ACL 2025 Findings, arXiv:2403.03853) |
| `compute_once` | `ComputeOnceCompressor` | `video, general` | `clean_room` | Compute Once, Update Many: Sharing Computation for Efficient Video-LLM Understanding (OpenReview 2026) |
| `core_matching` | `CoreMatchingCompressor` | `image, general` | `clean_room` | CoreMatching: A Co-adaptive Sparse Inference Framework with Token and Neuron Pruning for Comprehensive Acceleration of Vision-Language Models (ICML 2025) |
| `d_attn` | `DAttnReplace` | `image, general` | `clean_room` | D-Attn: Decomposed Attention for Vision-Language Models (ICCV 2025) |
| `dop` | `DOPCompressor` | `image, general` | `clean_room` | Fine-Grained Token Allocation via Operation Pruning for Efficient MLLMs (DOP, arXiv:2507.02909) |
| `group_route` | `GroupRouteCompressor` | `image, general` | `original` | GeoGR: Spatial-Semantic Token Compression and Group Routing for Efficient 3D VLMs (arXiv:2610.13035) |
| `halfv` | `HalfVCompressor` | `image, general` | `clean_room` | From Inheritance to Saturation: HalfV (ACL 2026 Main) |
| `hidrop` | `HiDropCompressor` | `image, general` | `original` | HiDrop: Hierarchical Vision Token Reduction in MLLMs via Late Injection, Concave Pyramid Pruning, and Early Exit (ICLR 2026, arXiv:2602.23699) |
| `hilberta` | `HilbertAReplace` | `image, general` | `clean_room` | HilbertA: Hilbert-Curve-Aligned Sparse Attention for 2D Structured Data (ICML 2026) |
| `low_rank_ffn` | `LowRankFFNReplace` | `general` | `original` | OmniSpeed v1.0 原创 |
| `mwop` | `MWOPCompressor` | `omni` | `original` | MWOP: Modality-aware Width-wise Operation Pruning for Efficient MLLMs (The OmniSpeed Authors) |
| `opskip` | `OpSkipCompressor` | `image, general` | `clean_room` | OpSkip: Fine-Grained Visual Operation Skipping for MLLMs (OpenReview 2026) |
| `reroute` | `RerouteCompressor` | `image, general` | `clean_room` | Reroute, Don't Remove: Recoverable Visual Token Routing for Vision-Language Models (arXiv:2606.12412) |
| `shortv` | `ShortVSkip` | `image, video` | `clean_room` | ShortV: Efficient Multimodal Large Language Models by Freezing Visual Tokens (Yuan et al., ICCV 2025, arXiv:2504.00502) |
| `stc` | `STCCompressor` | `video` | `clean_room` | Accelerating Streaming Video Large Language Models via Hierarchical Token Compression (STC, CVPR 2026, arXiv:2512.00891) |
| `todre` | `ToDRECompressor` | `image, general` | `clean_room` | ToDRE: Effective Visual Token Pruning via Token Diversity and Task Relevance (ECCV 2026, arXiv:2505.18757) |
| `vica` | `ViCACompressor` | `image, general` | `original` | ViCA: Efficient Multimodal LLMs with Vision-Only Cross-Attention (arXiv:2602.07574) |
| `video_nsa` | `VideoNSAReplace` | `video` | `clean_room` | VideoNSA: Native Sparse Attention Scales Video Understanding (arXiv:2510.02295) |
| `visipruner_op` | `VisiPrunerOpCompressor` | `image, general` | `clean_room` | VisiPruner: Decoding Discontinuous Cross-Modal Attention for Visual Token Pruning (EMNLP 2025 Main) |
| `window_attention` | `WindowAttentionReplace` | `general` | `original` | OmniSpeed v1.0 原创 |
| `yopo` | `YOPOCompressor` | `image, general` | `clean_room` | Treat Visual Tokens as Text? But Your MLLM Only Needs Fewer Efforts to See (YOPO, arXiv:2410.06169) |
| `zipvl` | `ZipVLReplace` | `image, general` | `clean_room` | ZipVL: Accelerating Vision-Language Models through Dynamic Token Sparsity (ICCV 2025) |

## KV 缓存压缩（`kv`）（1）

| 方法键 | 实现类 | 适用范围 | 溯源类别 | 论文 / 参考来源 |
| --- | --- | --- | --- | --- |
| `snapkv` | `SnapKVPruner` | `general` | `clean_room` | SnapKV: LLM Knows What You are Looking for Before Generation (Li et al., NeurIPS 2024, arXiv:2404.14469) |

## 量化（`quant`）（2）

| 方法键 | 实现类 | 适用范围 | 溯源类别 | 论文 / 参考来源 |
| --- | --- | --- | --- | --- |
| `kv_quant` | `KVCacheQuantCompressor` | `general` | `clean_room` | KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache (Liu et al., ICML 2024, arXiv:2402.02750) |
| `weight_quant` | `WeightQuantCompressor` | `general` | `clean_room` | AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration (Lin et al., MLSys 2024, arXiv:2306.00978) |

## 只读诊断探针（`probe`）（3）

| 方法键 | 实现类 | 适用范围 | 溯源类别 | 论文 / 参考来源 |
| --- | --- | --- | --- | --- |
| `attn_mass_probe` | `AttnMassProbe` | `general` | `original` | OmniSpeed v1.0 原创 |
| `av_flow_probe` | `AudioVisualFlowProbe` | `omni` | `clean_room` | From Senses to Decisions: The Information Flow of Auditory and Visual Perception in Multimodal LLMs (NeurIPS 2026, arXiv:2606.10147) |
| `hidden_stats_probe` | `HiddenStatsProbe` | `general` | `original` | OmniSpeed v1.0 原创 |

## 基础原语（`primitive`）（2）

| 方法键 | 实现类 | 适用范围 | 溯源类别 | 论文 / 参考来源 |
| --- | --- | --- | --- | --- |
| `token_merge` | `TokenMergePruner` | `general` | `original` | OmniSpeed v1.0 原创 |
| `token_select` | `TokenSelectPruner` | `general` | `original` | OmniSpeed v1.0 原创 |
