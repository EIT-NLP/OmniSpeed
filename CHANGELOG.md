English | [简体中文](CHANGELOG.zh.md)

# Changelog

All notable changes to **OmniSpeed** are documented in this file.

## [1.0.0] - 2026-12-03

### Highlights

**OmniSpeed v1.0.0** is a clean-slate architectural release for unified multimodal LLM acceleration. The prior v0.1.0 snapshot is archived on the `legacy/v0.1.0` branch.

### Architecture & Runtime
- **Strict L0–L5 one-way layered architecture** (`L0 _kernels <- L1 core <- {L2 backbones, L3 compressors} <- L4 {runtime, _runtime (0-cycle), checkpoint, recipe} <- L5 {cli, integrations}`) enforced by AST gates with zero top-level `torch` imports on cold CLI startup (`< 0.05s`).
- **Single public facade**: `omnispeed.apply(model, recipe) -> Runtime` (both context-manager and persistent lifecycle with transactional `rt.remove()`) plus static preflight `omnispeed.bind(model_or_spec, recipe) -> ExecutionPlan`.
- **Unified 5-action × 7-dimension `Region` algebra**: `TokenPrune`, `KVPrune`, `Skip`, `Replace`, and `Quant` composable across Encoder, Projector, and LLM sites (`B >= 1` padding-isolated batches, 3D M-RoPE / TMRoPE, and multi-turn incremental prefill).
- **Zero-sync hot paths & hardware-oriented execution**: static `Skip`/`Replace`/`Quant` fused in `on_prepare`, `LayeredCache` with fixed-address bucketed Decode CUDA Graph (`seqused_k`), unified-boundary KIVI KV-4bit (`kv_quant`) with Triton Split-K FlashDecoding, `W4G128` weight quantization (`weight_quant` + Humming backend hook), and two-stage layer-wise `calibrate()` with rollback.
- **Native Streaming, Hybrid, MoE, and Loop support**: `Runtime.streaming_session()`, `GatedDeltaNet` hybrid linear-attention state bucketing, Sparse-MoE `Region.experts` routing, and Tier-2 GPU depth-loop execution.
- **Observability & single-source cost model**: `ForwardTrace`, `rt.explain()`, `ForwardTrace.assert_healthy()`, single-source theoretical FLOPs/HBM estimator, and 3-tier fair benchmarking (`native` / `baseline` / `full`) + optional `Uni³Sim` simulation.

### Models & Built-in Method Catalog
- **7 production multimodal backbones** (`Qwen2.5-VL`, `Qwen3-VL`, `Qwen3-VL-MoE`, `Qwen3.5 / Qwen3.8`, `Qwen2.5-Omni`, `Qwen3-Omni-MoE`, `LLaVA-OneVision`) + 2 CPU test backbones (`TinyLLM`, `TinyLoopLLM`).
- **88 built-in compression methods, primitives, and read-only probes** across image, video, streaming video, audio, omni, KV-cache, quantization, and general operator compression—all SPDX-verified with three-tier Apache-2.0 provenance in [NOTICE](NOTICE).

### CLI, Training, Evaluation & Automation Seams
- **Four-command CLI**: `omnispeed {train, eval, profile, analyze}` with `< 0.05s` stdlib preflight, native argument passthrough (`--`) to `ms-swift` (SFT/KD/DPO/GRPO/RSI) and `lmms-eval`, and experiment reporters (`none | local | wandb | swanlab`).
- **Machine-friendly orchestration seams**: multimodal `omnispeed analyze` with true `binding.mode == "read_only"` enforcement, global `--error_format text|json`, `--dry_run` plan JSON receipts, `omnispeed eval` automatic `*results.json` summary harvesting (`omnispeed_eval_summary.json`), and weight-free capability introspection (`omnispeed.list_methods()`, `ModelSpec.to_dict()`).
- **Versioned compressed checkpoints**: `save_compressed`, `load_compressed`, and `export_compressed_tensors`.
