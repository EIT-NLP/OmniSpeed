# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Pure-stdlib lazy catalog for built-in `Compressor` algorithms and `OpImpl` exports.

Layer L3 (`omnispeed.compressors`): imports ONLY Python standard library so CLI preflight
(`omnispeed.cli._preflight`) can validate method names in `< 0.005s` prior to importing `torch`,
and `import omnispeed` loads zero concrete compressor modules until requested.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

import importlib
from dataclasses import dataclass
from typing import Any, Literal

ProvenanceKind = Literal["original", "clean_room", "adapted"]
ALLOWED_ADAPTED_LICENSES = frozenset({"MIT", "BSD-2-Clause", "BSD-3-Clause", "Apache-2.0"})


@dataclass(frozen=True)
class MethodProvenance:
    """Paper and incorporated-code attribution, independent of runtime dependencies."""

    method_key: str
    kind: ProvenanceKind
    category: Literal["token", "operation", "kv", "quant", "probe", "primitive"]
    domain_tags: tuple[str, ...]
    paper: str | None = None
    upstream_license: str | None = None
    upstream_repo: str | None = None
    upstream_commit: str | None = None
    notes: str = ""

# Canonical YAML/CLI method name -> `(module_path, class_name)` (88 entries: 80 Token/Op + 5 built-ins + 3 probes).
BUILTIN_COMPRESSOR_CATALOG: dict[str, tuple[str, str]] = {
    'a_tome': ('omnispeed.compressors.prune.audio_encoder', 'AToMePruner'),
    'adaspark': ('omnispeed.compressors.replace.video_ops', 'AdaSparkCompressor'),
    'adavskip': ('omnispeed.compressors.skip.dynamic_routing', 'AdaVSkipCompressor'),
    'apack': ('omnispeed.compressors.prune.omni_frontend', 'APACKPruner'),
    'attn_mass_probe': ('omnispeed.compressors.probes.basic', 'AttnMassProbe'),
    'audiotetris': ('omnispeed.compressors.prune.audio_llm', 'AudioTETRISPruner'),
    'av_flow_probe': ('omnispeed.compressors.probes.av_flow', 'AudioVisualFlowProbe'),
    'bgstream': ('omnispeed.compressors.prune.video_streaming', 'BGStreamPruner'),
    'bifocal': ('omnispeed.compressors.prune.bifocal', 'BifocalPruner'),
    'block_drop': ('omnispeed.compressors.skip.block_drop', 'BlockDropSkip'),
    'cdpruner': ('omnispeed.compressors.prune.image_projector', 'CDPruner'),
    'compute_once': ('omnispeed.compressors.replace.video_ops', 'ComputeOnceCompressor'),
    'core_matching': ('omnispeed.compressors.skip.dynamic_width', 'CoreMatchingCompressor'),
    'd_attn': ('omnispeed.compressors.replace.decomposed_attn', 'DAttnReplace'),
    'dap_audio': ('omnispeed.compressors.prune.audio_llm', 'AffinityPoolingPruner'),
    'dart': ('omnispeed.compressors.prune.image_projector', 'DARTPruner'),
    'dash_omni': ('omnispeed.compressors.prune.omni_frontend', 'DASHPruner'),
    'divprune': ('omnispeed.compressors.prune.image_projector', 'DivPrunePruner'),
    'dop': ('omnispeed.compressors.skip.static_schedule', 'DOPCompressor'),
    'dycoke': ('omnispeed.compressors.prune.video_offline', 'DyCokePruner'),
    'dynvid': ('omnispeed.compressors.prune.video_offline', 'DynVidPruner'),
    'fastadasp': ('omnispeed.compressors.prune.audio_llm', 'FastAdaSPPruner'),
    'fastv': ('omnispeed.compressors.prune.attn_pruners', 'FastVPruner'),
    'fastvid': ('omnispeed.compressors.prune.video_offline', 'FastVIDPruner'),
    'feather': ('omnispeed.compressors.prune.image_llm', 'FEATHERPruner'),
    'ficoco_v': ('omnispeed.compressors.prune.image_encoder', 'FiCoCoVPruner'),
    'fitprune': ('omnispeed.compressors.prune.image_llm', 'FitPrunePruner'),
    'flashgaze': ('omnispeed.compressors.prune.video_offline', 'FlashGazePruner'),
    'flowcut': ('omnispeed.compressors.prune.image_encoder', 'FlowCutPruner'),
    'framefusion': ('omnispeed.compressors.prune.video_offline', 'FrameFusionPruner'),
    'group_route': ('omnispeed.compressors.skip.dynamic_routing', 'GroupRouteCompressor'),
    'halfv': ('omnispeed.compressors.skip.static_schedule', 'HalfVCompressor'),
    'headrouter': ('omnispeed.compressors.prune.audio_llm', 'HeadRouterPruner'),
    'hidden_stats_probe': ('omnispeed.compressors.probes.basic', 'HiddenStatsProbe'),
    'hidrop': ('omnispeed.compressors.skip.static_schedule', 'HiDropCompressor'),
    'hilberta': ('omnispeed.compressors.replace.sparse_attn', 'HilbertAReplace'),
    'holitom': ('omnispeed.compressors.prune.video_offline', 'HoliTomPruner'),
    'illava': ('omnispeed.compressors.prune.image_encoder', 'ILLaVAPruner'),
    'kv_quant': ('omnispeed.compressors.quant.kv_quant', 'KVCacheQuantCompressor'),
    'longvu': ('omnispeed.compressors.prune.video_offline', 'LongVUPruner'),
    'low_rank_ffn': ('omnispeed.compressors.replace.low_rank_ffn', 'LowRankFFNReplace'),
    'ltbm': ('omnispeed.compressors.prune.audio_encoder', 'LTBMPruner'),
    'mmtok': ('omnispeed.compressors.prune.image_projector', 'MMTokPruner'),
    'moco_omni': ('omnispeed.compressors.prune.omni_llm', 'MoCoPruner'),
    'mustdrop': ('omnispeed.compressors.prune.image_llm', 'MustDropPruner'),
    'mwop': ('omnispeed.compressors.skip.mwop', 'MWOPCompressor'),
    'omnifit': ('omnispeed.compressors.prune.omni_llm', 'OmniFitPruner'),
    'omnifocus': ('omnispeed.compressors.prune.omni_frontend', 'OmniFocusPruner'),
    'omnipack': ('omnispeed.compressors.prune.omni_llm', 'OmniPackPruner'),
    'omnisift': ('omnispeed.compressors.prune.omni_llm', 'OmniSIFTPruner'),
    'omnitrim': ('omnispeed.compressors.prune.omni_frontend', 'OmniTrimPruner'),
    'omnizip': ('omnispeed.compressors.prune.omni_frontend', 'OmniZipPruner'),
    'opskip': ('omnispeed.compressors.skip.static_schedule', 'OpSkipCompressor'),
    'pact': ('omnispeed.compressors.prune.image_projector', 'PACTPruner'),
    'prumerge': ('omnispeed.compressors.prune.image_projector', 'PruMergePruner'),
    'prunevid': ('omnispeed.compressors.prune.video_offline', 'PruneVidPruner'),
    'pyramid_drop': ('omnispeed.compressors.prune.image_llm', 'PyramidDropPruner'),
    'q_cal': ('omnispeed.compressors.prune.image_llm', 'QCalPruner'),
    'reroute': ('omnispeed.compressors.skip.dynamic_routing', 'RerouteCompressor'),
    'seats': ('omnispeed.compressors.prune.omni_llm', 'SEATSPruner'),
    'segmentwise_topk': ('omnispeed.compressors.prune.audio_encoder', 'SegmentwiseTopKPruner'),
    'shortv': ('omnispeed.compressors.skip.shortv', 'ShortVSkip'),
    'slowfast': ('omnispeed.compressors.prune.video_offline', 'SlowFastPruner'),
    'snapkv': ('omnispeed.compressors.prune.attn_pruners', 'SnapKVPruner'),
    'sparsevlm': ('omnispeed.compressors.prune.image_llm', 'SparseVLMPruner'),
    'speechprune': ('omnispeed.compressors.prune.audio_llm', 'SpeechPrunePruner'),
    'stc': ('omnispeed.compressors.replace.video_ops', 'STCCompressor'),
    'streamingtom': ('omnispeed.compressors.prune.video_streaming', 'StreamingTOMPruner'),
    'streamprune': ('omnispeed.compressors.prune.video_streaming', 'StreamPrunePruner'),
    'timechat_dtd': ('omnispeed.compressors.prune.video_streaming', 'TimeChatDTDPruner'),
    'timeprune': ('omnispeed.compressors.prune.audio_encoder', 'TimePrunePruner'),
    'todre': ('omnispeed.compressors.skip.dynamic_routing', 'ToDRECompressor'),
    'token_merge': ('omnispeed.compressors.prune.basic', 'TokenMergePruner'),
    'token_select': ('omnispeed.compressors.prune.basic', 'TokenSelectPruner'),
    'tome': ('omnispeed.compressors.prune.tome', 'ToMePruner'),
    'unseg': ('omnispeed.compressors.prune.audio_encoder', 'UnSegPruner'),
    'vica': ('omnispeed.compressors.skip.static_schedule', 'ViCACompressor'),
    'vicostream': ('omnispeed.compressors.prune.video_streaming', 'ViCoStreamCompressor'),
    'video_nsa': ('omnispeed.compressors.replace.video_ops', 'VideoNSAReplace'),
    'visionzip': ('omnispeed.compressors.prune.image_encoder', 'VisionZipPruner'),
    'visipruner_op': ('omnispeed.compressors.skip.dynamic_routing', 'VisiPrunerOpCompressor'),
    'vispruner': ('omnispeed.compressors.prune.image_projector', 'VisPruner'),
    'vtw': ('omnispeed.compressors.prune.image_llm', 'VTWPruner'),
    'weight_quant': ('omnispeed.compressors.quant.weight_quant', 'WeightQuantCompressor'),
    'window_attention': ('omnispeed.compressors.replace.window', 'WindowAttentionReplace'),
    'yopo': ('omnispeed.compressors.skip.static_schedule', 'YOPOCompressor'),
    'zipvl': ('omnispeed.compressors.replace.sparse_attn', 'ZipVLReplace'),
    'zoo_prune': ('omnispeed.compressors.prune.image_projector', 'ZOOPrunePruner'),
}

# Convenience aliases resolved to canonical `BUILTIN_COMPRESSOR_CATALOG` keys (not duplicated in `list_methods()`).
BUILTIN_METHOD_ALIASES: dict[str, str] = {
    'pdrop': 'pyramid_drop',
    'zoo-prune': 'zoo_prune',
    'zooprune': 'zoo_prune',
}

BUILTIN_METHOD_PROVENANCE: dict[str, MethodProvenance] = {
    'a_tome': MethodProvenance('a_tome', 'clean_room', 'token', ('audio',), paper='Accelerating Transducers through Adjacent Token Merging (A-ToMe, Interspeech 2023, arXiv:2306.16009)'),
    'adaspark': MethodProvenance('adaspark', 'clean_room', 'operation', ('video',), paper='AdaSpark: Adaptive Sparsity for Efficient Long-Video Understanding (CVPR 2026)'),
    'adavskip': MethodProvenance('adavskip', 'clean_room', 'operation', ('image', 'general'), paper='AdaVSkip: Adaptive Visual Token Skipping across Layers for Efficient MLLMs Inference (arXiv:2609.15131)'),
    'apack': MethodProvenance('apack', 'clean_room', 'token', ('omni',), paper='Deferred Audio Pruning with Local Audio-Visual Dynamics for Omni-LLMs (A-PACK, arXiv:2608.08794)'),
    'attn_mass_probe': MethodProvenance('attn_mass_probe', 'original', 'probe', ('general',)),
    'audiotetris': MethodProvenance('audiotetris', 'clean_room', 'token', ('audio',), paper='AudioTETRIS: Acoustic-Flux and Cross-Modal Attention Audio Token Pruning (OpenReview 2026, arXiv:2610.13600)'),
    'av_flow_probe': MethodProvenance('av_flow_probe', 'clean_room', 'probe', ('omni',), paper='From Senses to Decisions: The Information Flow of Auditory and Visual Perception in Multimodal LLMs (NeurIPS 2026, arXiv:2606.10147)'),
    'bgstream': MethodProvenance('bgstream', 'clean_room', 'token', ('video', 'streaming'), paper='BGStream: Online Bilateral Grid Aggregation for Streaming Video LLMs (OpenReview 2026)'),
    'bifocal': MethodProvenance('bifocal', 'original', 'token', ('image',), paper='Bifocal: Training-Free Mixed Granularity Visual Token Pruning for Multimodal LLMs (The OmniSpeed Authors)'),
    'block_drop': MethodProvenance('block_drop', 'clean_room', 'operation', ('general',), paper='ShortGPT: Layers in Large Language Models are More Redundant Than You Expect (Men et al., ACL 2025 Findings, arXiv:2403.03853)', notes='Static layer-drop primitive implementing the published layer-redundancy paradigm.'),
    'cdpruner': MethodProvenance('cdpruner', 'clean_room', 'token', ('image',), paper='Beyond Attention or Similarity: Maximizing Conditional Diversity for Token Pruning in MLLMs (CDPruner, NeurIPS 2025)'),
    'compute_once': MethodProvenance('compute_once', 'clean_room', 'operation', ('video', 'general'), paper='Compute Once, Update Many: Sharing Computation for Efficient Video-LLM Understanding (OpenReview 2026)'),
    'core_matching': MethodProvenance('core_matching', 'clean_room', 'operation', ('image', 'general'), paper='CoreMatching: A Co-adaptive Sparse Inference Framework with Token and Neuron Pruning for Comprehensive Acceleration of Vision-Language Models (ICML 2025)', notes='Default request-energy proxy; calibration capture is opt-in and request-local.'),
    'd_attn': MethodProvenance('d_attn', 'clean_room', 'operation', ('image', 'general'), paper='D-Attn: Decomposed Attention for Vision-Language Models (ICCV 2025)', notes='Fixed-alpha diagonal visual branch; full causal attention for non-target/protected queries.'),
    'dap_audio': MethodProvenance('dap_audio', 'clean_room', 'token', ('audio',), paper='Do We Need Distinct Representations for Every Speech Token? (Affinity Pooling / DAP, ACL 2026 Findings)'),
    'dart': MethodProvenance('dart', 'clean_room', 'token', ('image',), paper='Stop Looking for Important Tokens in Multimodal Language Models: Duplication Matters More (DART, EMNLP 2025)'),
    'dash_omni': MethodProvenance('dash_omni', 'clean_room', 'token', ('omni',), paper='DASH: Dynamic Audio-Driven Semantic Chunking for Efficient Omnimodal Token Compression (ECCV 2026, arXiv:2603.15685)'),
    'divprune': MethodProvenance('divprune', 'clean_room', 'token', ('image',), paper='DivPrune: Diversity-based Visual Token Pruning for Large Multimodal Models (CVPR 2025)'),
    'dop': MethodProvenance('dop', 'clean_room', 'operation', ('image', 'general'), paper='Fine-Grained Token Allocation via Operation Pruning for Efficient MLLMs (DOP, arXiv:2507.02909)'),
    'dycoke': MethodProvenance('dycoke', 'clean_room', 'token', ('video',), paper='DyCoke: Dynamic Compression of Tokens for Fast Video Large Language Models (CVPR 2025)', notes='Covers pre-LLM token merging and LLM token pruning stages; decode KV eviction is deferred to v1.1.'),
    'dynvid': MethodProvenance('dynvid', 'clean_room', 'token', ('video',), paper='DynVid: Dynamic Spatiotemporal Token Allocation for Video Large Language Models (OpenReview 2026)'),
    'fastadasp': MethodProvenance('fastadasp', 'clean_room', 'token', ('audio',), paper='FastAdaSP: Multitask-Adapted Efficient Inference for Large Speech Language Models (EMNLP 2024 Industry)'),
    'fastv': MethodProvenance('fastv', 'clean_room', 'token', ('image',), paper='An Image is Worth 1/2 Tokens After Layer 2: Plug-and-Play Inference Acceleration for Large Vision-Language Models (Chen et al., ECCV 2024, arXiv:2403.06764)'),
    'fastvid': MethodProvenance('fastvid', 'clean_room', 'token', ('video',), paper='FastVID: Dynamic Density Pruning for Fast Video Large Language Models (NeurIPS 2025, arXiv:2503.11187)'),
    'feather': MethodProvenance('feather', 'clean_room', 'token', ('image',), paper='Feather the Throttle: Revisiting Visual Token Pruning for Vision-Language Model Acceleration (FEATHER, ICCV 2025)'),
    'ficoco_v': MethodProvenance('ficoco_v', 'clean_room', 'token', ('image',), paper='Filter, Correlate, Compress: Training-Free Token Reduction for MLLM Acceleration (AAAI 2026)'),
    'fitprune': MethodProvenance('fitprune', 'clean_room', 'token', ('image',), paper='Fit and Prune: Fast and Training-free Visual Token Pruning for Multi-modal Large Language Models (FitPrune, AAAI 2025, arXiv:2409.10197)'),
    'flashgaze': MethodProvenance('flashgaze', 'clean_room', 'token', ('video',), paper='FlashGaze: Multi-Scale Adaptive Video Token Compression (OpenReview 2026, arXiv:2610.04225)', notes='v1.0 binds projector*:post 2D grid; pixel-level ViT-pre binding is deferred to v1.1.'),
    'flowcut': MethodProvenance('flowcut', 'clean_room', 'token', ('image',), paper='FlowCut: Rethinking Redundancy via Information Flow for Efficient Vision-Language Models (NeurIPS 2025)'),
    'framefusion': MethodProvenance('framefusion', 'clean_room', 'token', ('video',), paper='FrameFusion: Combining Similarity and Importance for Video Token Reduction on Large Vision Language Models (ICCV 2025)'),
    'group_route': MethodProvenance('group_route', 'original', 'operation', ('image', 'general'), paper='GeoGR: Spatial-Semantic Token Compression and Group Routing for Efficient 3D VLMs (arXiv:2610.13035)'),
    'halfv': MethodProvenance('halfv', 'clean_room', 'operation', ('image', 'general'), paper='From Inheritance to Saturation: HalfV (ACL 2026 Main)'),
    'headrouter': MethodProvenance('headrouter', 'clean_room', 'token', ('audio',), paper='HeadRouter: Dynamic Head-Weight Routing for Task-Adaptive Audio Token Pruning in Large Audio Language Models (ACM MM 2026, arXiv:2604.23717)'),
    'hidden_stats_probe': MethodProvenance('hidden_stats_probe', 'original', 'probe', ('general',)),
    'hidrop': MethodProvenance('hidrop', 'original', 'operation', ('image', 'general'), paper='HiDrop: Hierarchical Vision Token Reduction in MLLMs via Late Injection, Concave Pyramid Pruning, and Early Exit (ICLR 2026, arXiv:2602.23699)'),
    'hilberta': MethodProvenance('hilberta', 'clean_room', 'operation', ('image', 'general'), paper='HilbertA: Hilbert-Curve-Aligned Sparse Attention for 2D Structured Data (ICML 2026)'),
    'holitom': MethodProvenance('holitom', 'clean_room', 'token', ('video',), paper='HoliTom: Holistic Token Merging for Fast Video Large Language Models (NeurIPS 2025)'),
    'illava': MethodProvenance('illava', 'clean_room', 'token', ('image',), paper='iLLaVA: An Image is Worth Fewer Than 1/3 Input Tokens in Large Multimodal Models (ICLR 2026)'),
    'kv_quant': MethodProvenance('kv_quant', 'clean_room', 'quant', ('general',), paper='KIVI: A Tuning-Free Asymmetric 2bit Quantization for KV Cache (Liu et al., ICML 2024, arXiv:2402.02750)', notes="KIVI-inspired asymmetric grouping with OmniSpeed's 4-bit KV-cache boundary; not the paper's 2-bit default."),
    'longvu': MethodProvenance('longvu', 'clean_room', 'token', ('video',), paper='LongVU: Spatiotemporal Adaptive Compression for Long Video-Language Understanding (ICML 2025)', notes='Defaults to host ViT/projector features for temporal deduplication; optional external DINOv2 feature hook can be supplied via request state.'),
    'low_rank_ffn': MethodProvenance('low_rank_ffn', 'original', 'operation', ('general',)),
    'ltbm': MethodProvenance('ltbm', 'clean_room', 'token', ('audio',), paper='Locality Matters for Training-Free Audio Token Compression in Audio-Language Models (LTBM, arXiv:2605.25179)'),
    'mmtok': MethodProvenance('mmtok', 'clean_room', 'token', ('image',), paper='MMTok: Multimodal Coverage Maximization for Efficient Inference of VLMs (ICLR 2026)'),
    'moco_omni': MethodProvenance('moco_omni', 'clean_room', 'token', ('omni',), paper='MoCo: Modality-Decoupled Token Compression for Omni-Modal LLMs (OpenReview 2026)'),
    'mustdrop': MethodProvenance('mustdrop', 'clean_room', 'token', ('image',), paper='Multi-Stage Vision Token Dropping: Towards Efficient Multimodal Large Language Model (MustDrop, arXiv:2411.10803)', notes='Covers Vision/Projector/LLM token-dropping stages; decode-stage KV eviction is deferred to v1.1.'),
    'mwop': MethodProvenance('mwop', 'original', 'operation', ('omni',), paper='MWOP: Modality-aware Width-wise Operation Pruning for Efficient MLLMs (The OmniSpeed Authors)'),
    'omnifit': MethodProvenance('omnifit', 'clean_room', 'token', ('omni',), paper='OmniFit: Bridging Modalities via Layer-Adaptive Token Compression for Omnimodal Large Language Models (ICML 2026)'),
    'omnifocus': MethodProvenance('omnifocus', 'clean_room', 'token', ('omni',), paper='OmniFocus: Query-Guided Modality-Balanced Token Compression for Omni-Modal Large Language Models (arXiv:2607.03050)'),
    'omnipack': MethodProvenance('omnipack', 'clean_room', 'token', ('omni',), paper='OmniPack: Unified Token Compression for Efficient Omni-modal Large Language Models (arXiv:2608.03812)'),
    'omnisift': MethodProvenance('omnisift', 'clean_room', 'token', ('omni',), paper='OmniSIFT: Modality-Asymmetric Token Compression for Efficient Omni-modal Large Language Models (ICML 2026)'),
    'omnitrim': MethodProvenance('omnitrim', 'clean_room', 'token', ('omni',), paper='OmniTrim: Activity-Balanced Audio-Visual Token Compression for Omni-Modal LLMs (OpenReview 2026)'),
    'omnizip': MethodProvenance('omnizip', 'clean_room', 'token', ('omni',), paper='OmniZip: Audio-Guided Dynamic Token Compression for Fast Omnimodal Large Language Models (CVPR 2026)'),
    'opskip': MethodProvenance('opskip', 'clean_room', 'operation', ('image', 'general'), paper='OpSkip: Fine-Grained Visual Operation Skipping for MLLMs (OpenReview 2026)'),
    'pact': MethodProvenance('pact', 'clean_room', 'token', ('image',), paper='PACT: Pruning and Clustering-Based Token Reduction for Faster Visual Language Models (CVPR 2025)'),
    'prumerge': MethodProvenance('prumerge', 'clean_room', 'token', ('image',), paper='LLaVA-PruMerge: Adaptive Token Reduction for Efficient Large Multimodal Models (ICCV 2025, arXiv:2403.15388)'),
    'prunevid': MethodProvenance('prunevid', 'clean_room', 'token', ('video',), paper='PruneVid: Visual Token Pruning for Efficient Video Large Language Models (ACL 2025 Findings)'),
    'pyramid_drop': MethodProvenance('pyramid_drop', 'clean_room', 'token', ('image',), paper='Conical Visual Concentration for Efficient Large Vision-Language Models (PyramidDrop / PDrop, CVPR 2025)'),
    'q_cal': MethodProvenance('q_cal', 'clean_room', 'token', ('image',), paper='Q-Cal: Query-Calibrated Visual Token Pruning for Multimodal Large Language Models (OpenReview 2026)'),
    'reroute': MethodProvenance('reroute', 'clean_room', 'operation', ('image', 'general'), paper="Reroute, Don't Remove: Recoverable Visual Token Routing for Vision-Language Models (arXiv:2606.12412)"),
    'seats': MethodProvenance('seats', 'clean_room', 'token', ('omni',), paper='Stage-Adaptive Token Selection for Efficient Omni-Modal LLMs (SEATS, arXiv:2605.20035)'),
    'segmentwise_topk': MethodProvenance('segmentwise_topk', 'clean_room', 'token', ('audio',), paper='Segmentwise Pruning in Audio-Language Models (ICASSP 2026, arXiv:2511.14293)'),
    'shortv': MethodProvenance('shortv', 'clean_room', 'operation', ('image', 'video'), paper='ShortV: Efficient Multimodal Large Language Models by Freezing Visual Tokens (Yuan et al., ICCV 2025, arXiv:2504.00502)', notes='Static visual-token freezing with read-only KV preservation and optional attention/FFN sublayer skips.'),
    'slowfast': MethodProvenance('slowfast', 'clean_room', 'token', ('video',), paper='SlowFast-LLaVA-1.5: A Family of Token-Efficient Video Large Language Models for Long-Form Video Understanding (COLM 2025, arXiv:2503.18943)'),
    'snapkv': MethodProvenance('snapkv', 'clean_room', 'kv', ('general',), paper='SnapKV: LLM Knows What You are Looking for Before Generation (Li et al., NeurIPS 2024, arXiv:2404.14469)'),
    'sparsevlm': MethodProvenance('sparsevlm', 'clean_room', 'token', ('image',), paper='SparseVLM: Visual Token Sparsification for Efficient Vision-Language Model Inference (ICML 2025)'),
    'speechprune': MethodProvenance('speechprune', 'clean_room', 'token', ('audio',), paper='SpeechPrune: Context-aware Token Pruning for Speech Information Retrieval (ICME 2025, arXiv:2412.12009)'),
    'stc': MethodProvenance('stc', 'clean_room', 'operation', ('video',), paper='Accelerating Streaming Video Large Language Models via Hierarchical Token Compression (STC, CVPR 2026, arXiv:2512.00891)'),
    'streamingtom': MethodProvenance('streamingtom', 'clean_room', 'token', ('video', 'streaming'), paper='StreamingTOM: Streaming Token Compression for Efficient Video Understanding (CVPR 2026, arXiv:2510.18269)'),
    'streamprune': MethodProvenance('streamprune', 'clean_room', 'token', ('video', 'streaming'), paper='StreamPrune: Causal Query-Free Streaming Video Token Pruning (OpenReview 2026)'),
    'timechat_dtd': MethodProvenance('timechat_dtd', 'clean_room', 'token', ('video', 'streaming'), paper='TimeChat-Online: 80% Visual Tokens are Naturally Redundant in Streaming Videos (ACM MM 2025, arXiv:2504.17343)'),
    'timeprune': MethodProvenance('timeprune', 'clean_room', 'token', ('audio',), paper='TimePrune: Adaptive Temporal Resolution for Audio-Language Models (OpenReview 2026)'),
    'todre': MethodProvenance('todre', 'clean_room', 'operation', ('image', 'general'), paper='ToDRE: Effective Visual Token Pruning via Token Diversity and Task Relevance (ECCV 2026, arXiv:2505.18757)'),
    'token_merge': MethodProvenance('token_merge', 'original', 'primitive', ('general',)),
    'token_select': MethodProvenance('token_select', 'original', 'primitive', ('general',)),
    'tome': MethodProvenance('tome', 'clean_room', 'token', ('image',), paper='Token Merging: Your ViT But Faster (Bolya et al., ICLR 2023, arXiv:2210.09461)', notes='Zero-sync, bucket-local matching respecting protected tokens and merge units.'),
    'unseg': MethodProvenance('unseg', 'clean_room', 'token', ('audio',), paper='Towards Audio Token Compression in Large Audio Language Models (UnSeg, arXiv:2511.20973)'),
    'vica': MethodProvenance('vica', 'original', 'operation', ('image', 'general'), paper='ViCA: Efficient Multimodal LLMs with Vision-Only Cross-Attention (arXiv:2602.07574)'),
    'vicostream': MethodProvenance('vicostream', 'original', 'token', ('video', 'streaming'), paper='ViCoStream: Streaming VideoLLMs Can Run Beyond 100 FPS with Stage-Wise Coordinated Inference (The OmniSpeed Authors, arXiv:2606.19849)'),
    'video_nsa': MethodProvenance('video_nsa', 'clean_room', 'operation', ('video',), paper='VideoNSA: Native Sparse Attention Scales Video Understanding (arXiv:2510.02295)'),
    'visionzip': MethodProvenance('visionzip', 'clean_room', 'token', ('image',), paper='VisionZip: Longer is Better but Not Necessary in Vision Language Models (CVPR 2025)'),
    'visipruner_op': MethodProvenance('visipruner_op', 'clean_room', 'operation', ('image', 'general'), paper='VisiPruner: Decoding Discontinuous Cross-Modal Attention for Visual Token Pruning (EMNLP 2025 Main)'),
    'vispruner': MethodProvenance('vispruner', 'clean_room', 'token', ('image',), paper='Beyond Text-Visual Attention: Exploiting Visual Cues for Effective Token Pruning in VLMs (VisPruner, ICCV 2025)'),
    'vtw': MethodProvenance('vtw', 'clean_room', 'token', ('image',), paper='Boosting Multimodal Large Language Models with Visual Tokens Withdrawal for Rapid Inference (VTW, AAAI 2025, arXiv:2405.05803)'),
    'weight_quant': MethodProvenance('weight_quant', 'clean_room', 'quant', ('general',), paper='AWQ: Activation-aware Weight Quantization for On-Device LLM Compression and Acceleration (Lin et al., MLSys 2024, arXiv:2306.00978)', notes='RTN / AWQ-lite W4G128 variants; not a claim of full upstream AWQ implementation parity.'),
    'window_attention': MethodProvenance('window_attention', 'original', 'operation', ('general',)),
    'yopo': MethodProvenance('yopo', 'clean_room', 'operation', ('image', 'general'), paper='Treat Visual Tokens as Text? But Your MLLM Only Needs Fewer Efforts to See (YOPO, arXiv:2410.06169)'),
    'zipvl': MethodProvenance('zipvl', 'clean_room', 'operation', ('image', 'general'), paper='ZipVL: Accelerating Vision-Language Models through Dynamic Token Sparsity (ICCV 2025)'),
    'zoo_prune': MethodProvenance('zoo_prune', 'clean_room', 'token', ('image',), paper='ZOO-Prune: Training-Free Token Pruning via Zeroth-Order Gradient Estimation in Vision-Language Models (ZOO-Prune, CVPR 2026)', notes='Uses native projector low-rank/full proxy with PROJ_IN when bound to a projector site; falls back to feature salience when pre-projector inputs are unavailable or dimension-mismatched.'),
}

# PEP 562 lazy export map for `omnispeed.compressors.__init__`.
LAZY_COMPRESSOR_EXPORTS: dict[str, tuple[str, str]] = {
    'APACKPruner': ('omnispeed.compressors.prune.omni_frontend', 'APACKPruner'),
    'ATTN_KEEP_KV_SKIP_OP': ('omnispeed.compressors.ops', 'ATTN_KEEP_KV_SKIP_OP'),
    'ATTN_PATTERN_OP': ('omnispeed.compressors.ops_attn_pattern', 'ATTN_PATTERN_OP'),
    'ATTN_ROUTE_SKIP_OP': ('omnispeed.compressors.ops', 'ATTN_ROUTE_SKIP_OP'),
    'ATTN_SUBSET_OP': ('omnispeed.compressors.ops', 'ATTN_SUBSET_OP'),
    'AToMePruner': ('omnispeed.compressors.prune.audio_encoder', 'AToMePruner'),
    'AdaSparkCompressor': ('omnispeed.compressors.replace.video_ops', 'AdaSparkCompressor'),
    'AdaVSkipCompressor': ('omnispeed.compressors.skip.dynamic_routing', 'AdaVSkipCompressor'),
    'AffinityPoolingPruner': ('omnispeed.compressors.prune.audio_llm', 'AffinityPoolingPruner'),
    'AttnHeadPatternGroup': ('omnispeed.compressors.ops_attn_pattern', 'AttnHeadPatternGroup'),
    'AttnMassProbe': ('omnispeed.compressors.probes.basic', 'AttnMassProbe'),
    'AudioTETRISPruner': ('omnispeed.compressors.prune.audio_llm', 'AudioTETRISPruner'),
    'AudioVisualFlowProbe': ('omnispeed.compressors.probes.av_flow', 'AudioVisualFlowProbe'),
    'BGStreamPruner': ('omnispeed.compressors.prune.video_streaming', 'BGStreamPruner'),
    'BifocalPruner': ('omnispeed.compressors.prune.bifocal', 'BifocalPruner'),
    'BlockDropSkip': ('omnispeed.compressors.skip.block_drop', 'BlockDropSkip'),
    'CDPruner': ('omnispeed.compressors.prune.image_projector', 'CDPruner'),
    'COMPACT_SCATTER_OP': ('omnispeed.compressors.ops', 'COMPACT_SCATTER_OP'),
    'ComputeOnceCompressor': ('omnispeed.compressors.replace.video_ops', 'ComputeOnceCompressor'),
    'CoreMatchingCompressor': ('omnispeed.compressors.skip.dynamic_width', 'CoreMatchingCompressor'),
    'CustomAttnPatternHook': ('omnispeed.compressors.ops_attn_pattern', 'CustomAttnPatternHook'),
    'DARTPruner': ('omnispeed.compressors.prune.image_projector', 'DARTPruner'),
    'DASHPruner': ('omnispeed.compressors.prune.omni_frontend', 'DASHPruner'),
    'DAttnReplace': ('omnispeed.compressors.replace.decomposed_attn', 'DAttnReplace'),
    'DOPCompressor': ('omnispeed.compressors.skip.static_schedule', 'DOPCompressor'),
    'DivPrunePruner': ('omnispeed.compressors.prune.image_projector', 'DivPrunePruner'),
    'DyCokePruner': ('omnispeed.compressors.prune.video_offline', 'DyCokePruner'),
    'DynVidPruner': ('omnispeed.compressors.prune.video_offline', 'DynVidPruner'),
    'FEATHERPruner': ('omnispeed.compressors.prune.image_llm', 'FEATHERPruner'),
    'FFN_SUBSET_OP': ('omnispeed.compressors.ops', 'FFN_SUBSET_OP'),
    'FastAdaSPPruner': ('omnispeed.compressors.prune.audio_llm', 'FastAdaSPPruner'),
    'FastVIDPruner': ('omnispeed.compressors.prune.video_offline', 'FastVIDPruner'),
    'FastVPruner': ('omnispeed.compressors.prune.attn_pruners', 'FastVPruner'),
    'FiCoCoVPruner': ('omnispeed.compressors.prune.image_encoder', 'FiCoCoVPruner'),
    'FitPrunePruner': ('omnispeed.compressors.prune.image_llm', 'FitPrunePruner'),
    'FlashGazePruner': ('omnispeed.compressors.prune.video_offline', 'FlashGazePruner'),
    'FlowCutPruner': ('omnispeed.compressors.prune.image_encoder', 'FlowCutPruner'),
    'FrameFusionPruner': ('omnispeed.compressors.prune.video_offline', 'FrameFusionPruner'),
    'GDNStateGroupBucket': ('omnispeed.compressors.ops_linear_attn', 'GDNStateGroupBucket'),
    'GDN_BUCKET_OP': ('omnispeed.compressors.ops_linear_attn', 'GDN_BUCKET_OP'),
    'GroupRouteCompressor': ('omnispeed.compressors.skip.dynamic_routing', 'GroupRouteCompressor'),
    'HalfVCompressor': ('omnispeed.compressors.skip.static_schedule', 'HalfVCompressor'),
    'HeadRouterPruner': ('omnispeed.compressors.prune.audio_llm', 'HeadRouterPruner'),
    'HiDropCompressor': ('omnispeed.compressors.skip.static_schedule', 'HiDropCompressor'),
    'HiddenStatsProbe': ('omnispeed.compressors.probes.basic', 'HiddenStatsProbe'),
    'HilbertAReplace': ('omnispeed.compressors.replace.sparse_attn', 'HilbertAReplace'),
    'HoliTomPruner': ('omnispeed.compressors.prune.video_offline', 'HoliTomPruner'),
    'ILLaVAPruner': ('omnispeed.compressors.prune.image_encoder', 'ILLaVAPruner'),
    'KV4_DECODE_ATTN_OP': ('omnispeed.compressors.ops_kv_quant', 'KV4_DECODE_ATTN_OP'),
    'KVCacheQuantCompressor': ('omnispeed.compressors.quant.kv_quant', 'KVCacheQuantCompressor'),
    'LINEAR_MERGE_OP': ('omnispeed.compressors.ops', 'LINEAR_MERGE_OP'),
    'LTBMPruner': ('omnispeed.compressors.prune.audio_encoder', 'LTBMPruner'),
    'LongVUPruner': ('omnispeed.compressors.prune.video_offline', 'LongVUPruner'),
    'LowRankFFNReplace': ('omnispeed.compressors.replace.low_rank_ffn', 'LowRankFFNReplace'),
    'LowRankLinear': ('omnispeed.compressors.replace.low_rank_ffn', 'LowRankLinear'),
    'LowRankSwiGLUBranch': ('omnispeed.compressors.replace.low_rank_ffn', 'LowRankSwiGLUBranch'),
    'MMTokPruner': ('omnispeed.compressors.prune.image_projector', 'MMTokPruner'),
    'MWOPCompressor': ('omnispeed.compressors.skip.mwop', 'MWOPCompressor'),
    'MoCoPruner': ('omnispeed.compressors.prune.omni_llm', 'MoCoPruner'),
    'MustDropPruner': ('omnispeed.compressors.prune.image_llm', 'MustDropPruner'),
    'OmniFitPruner': ('omnispeed.compressors.prune.omni_llm', 'OmniFitPruner'),
    'OmniFocusPruner': ('omnispeed.compressors.prune.omni_frontend', 'OmniFocusPruner'),
    'OmniPackPruner': ('omnispeed.compressors.prune.omni_llm', 'OmniPackPruner'),
    'OmniSIFTPruner': ('omnispeed.compressors.prune.omni_llm', 'OmniSIFTPruner'),
    'OmniTrimPruner': ('omnispeed.compressors.prune.omni_frontend', 'OmniTrimPruner'),
    'OmniZipPruner': ('omnispeed.compressors.prune.omni_frontend', 'OmniZipPruner'),
    'OpImpl': ('omnispeed.compressors.ops', 'OpImpl'),
    'OpSkipCompressor': ('omnispeed.compressors.skip.static_schedule', 'OpSkipCompressor'),
    'PACTPruner': ('omnispeed.compressors.prune.image_projector', 'PACTPruner'),
    'PruMergePruner': ('omnispeed.compressors.prune.image_projector', 'PruMergePruner'),
    'PruneVidPruner': ('omnispeed.compressors.prune.video_offline', 'PruneVidPruner'),
    'PyramidDropPruner': ('omnispeed.compressors.prune.image_llm', 'PyramidDropPruner'),
    'QCalPruner': ('omnispeed.compressors.prune.image_llm', 'QCalPruner'),
    'RESTORE_TOKENS_OP': ('omnispeed.compressors.ops', 'RESTORE_TOKENS_OP'),
    'RerouteCompressor': ('omnispeed.compressors.skip.dynamic_routing', 'RerouteCompressor'),
    'SEATSPruner': ('omnispeed.compressors.prune.omni_llm', 'SEATSPruner'),
    'SELECT_TOKENS_OP': ('omnispeed.compressors.ops', 'SELECT_TOKENS_OP'),
    'STCCompressor': ('omnispeed.compressors.replace.video_ops', 'STCCompressor'),
    'SUBSET_LINEAR_OP': ('omnispeed.compressors.ops', 'SUBSET_LINEAR_OP'),
    'SegmentwiseTopKPruner': ('omnispeed.compressors.prune.audio_encoder', 'SegmentwiseTopKPruner'),
    'ShortVSkip': ('omnispeed.compressors.skip.shortv', 'ShortVSkip'),
    'SlowFastPruner': ('omnispeed.compressors.prune.video_offline', 'SlowFastPruner'),
    'SnapKVPruner': ('omnispeed.compressors.prune.attn_pruners', 'SnapKVPruner'),
    'SparseVLMPruner': ('omnispeed.compressors.prune.image_llm', 'SparseVLMPruner'),
    'SpeechPrunePruner': ('omnispeed.compressors.prune.audio_llm', 'SpeechPrunePruner'),
    'StaticLayerScheduleSkip': ('omnispeed.compressors.skip.static_schedule', 'StaticLayerScheduleSkip'),
    'StreamPrunePruner': ('omnispeed.compressors.prune.video_streaming', 'StreamPrunePruner'),
    'StreamingTOMPruner': ('omnispeed.compressors.prune.video_streaming', 'StreamingTOMPruner'),
    'TOKEN_MIX_OP': ('omnispeed.compressors.ops', 'TOKEN_MIX_OP'),
    'TimeChatDTDPruner': ('omnispeed.compressors.prune.video_streaming', 'TimeChatDTDPruner'),
    'TimePrunePruner': ('omnispeed.compressors.prune.audio_encoder', 'TimePrunePruner'),
    'ToDRECompressor': ('omnispeed.compressors.skip.dynamic_routing', 'ToDRECompressor'),
    'ToMePruner': ('omnispeed.compressors.prune.tome', 'ToMePruner'),
    'TokenMergePruner': ('omnispeed.compressors.prune.basic', 'TokenMergePruner'),
    'TokenSelectPruner': ('omnispeed.compressors.prune.basic', 'TokenSelectPruner'),
    'UnSegPruner': ('omnispeed.compressors.prune.audio_encoder', 'UnSegPruner'),
    'VTWPruner': ('omnispeed.compressors.prune.image_llm', 'VTWPruner'),
    'ViCACompressor': ('omnispeed.compressors.skip.static_schedule', 'ViCACompressor'),
    'ViCoStreamCompressor': ('omnispeed.compressors.prune.video_streaming', 'ViCoStreamCompressor'),
    'VideoNSAReplace': ('omnispeed.compressors.replace.video_ops', 'VideoNSAReplace'),
    'VisPruner': ('omnispeed.compressors.prune.image_projector', 'VisPruner'),
    'VisiPrunerOpCompressor': ('omnispeed.compressors.skip.dynamic_routing', 'VisiPrunerOpCompressor'),
    'VisionZipPruner': ('omnispeed.compressors.prune.image_encoder', 'VisionZipPruner'),
    'W4G128LinearBackend': ('omnispeed.compressors.ops_quant', 'W4G128LinearBackend'),
    'W4G128_LINEAR_OP': ('omnispeed.compressors.ops_quant', 'W4G128_LINEAR_OP'),
    'WeightQuantCompressor': ('omnispeed.compressors.quant.weight_quant', 'WeightQuantCompressor'),
    'WindowAttentionReplace': ('omnispeed.compressors.replace.window', 'WindowAttentionReplace'),
    'YOPOCompressor': ('omnispeed.compressors.skip.static_schedule', 'YOPOCompressor'),
    'ZOOPrunePruner': ('omnispeed.compressors.prune.image_projector', 'ZOOPrunePruner'),
    'ZipVLReplace': ('omnispeed.compressors.replace.sparse_attn', 'ZipVLReplace'),
}


def resolve_method_name(method_name: str) -> str:
    """Resolve a built-in alias (e.g. ``'pdrop' -> 'pyramid_drop'``) to its canonical catalog key."""
    key = method_name.strip()
    return BUILTIN_METHOD_ALIASES.get(key, key)


def list_builtin_method_names() -> tuple[str, ...]:
    """Return sorted tuple of all built-in catalog method names (zero `torch` import)."""
    return tuple(sorted(BUILTIN_COMPRESSOR_CATALOG))


def get_method_provenance(method_key: str) -> MethodProvenance:
    """Return attribution for a built-in method or alias; raise `KeyError` for unknown keys."""
    return BUILTIN_METHOD_PROVENANCE[resolve_method_name(method_key)]


def resolve_catalog_class(method_name: str) -> Any:
    """Import and return the concrete `Compressor` class for `method_name` (or its alias)."""
    canonical = resolve_method_name(method_name)
    entry = BUILTIN_COMPRESSOR_CATALOG.get(canonical)
    if entry is None:
        raise KeyError(method_name)
    mod_path, cls_name = entry
    mod = importlib.import_module(mod_path)  # check_public: allow-dynamic-import
    return getattr(mod, cls_name)


__all__ = [
    "ALLOWED_ADAPTED_LICENSES",
    "BUILTIN_COMPRESSOR_CATALOG",
    "BUILTIN_METHOD_ALIASES",
    "BUILTIN_METHOD_PROVENANCE",
    "LAZY_COMPRESSOR_EXPORTS",
    "MethodProvenance",
    "ProvenanceKind",
    "get_method_provenance",
    "list_builtin_method_names",
    "resolve_catalog_class",
    "resolve_method_name",
]
