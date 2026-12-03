English | [简体中文](architecture.zh.md)

# Architecture Overview

OmniSpeed v1.0 is built around three core design principles: **strict L0–L5 one-way layering**, **an orthogonal 5-action × 7-dimension compression algebra**, and **zero-sync hardware-oriented execution**.

## 1. L0–L5 One-Way Layered Architecture

```text
L0  omnispeed/_kernels/       Pure PyTorch / Triton kernels (gdn, kv4, int4); 0 omnispeed.* imports
        ▲
L1  omnispeed/core/           Action, Region, ModalityMap, LayeredCache, Compressor, TrainContext/LossContext
        ▲
   ┌────┴──────────────────────┐
L2 backbones/            L3 compressors/        Strictly isolated; zero cross-imports
   └────┬──────────────────────┘
        ▼
L4  runtime.py · _runtime/ (0-cycle DAG) · checkpoint.py · recipe.py
        ▲
L5  cli/ (train|eval|profile|analyze) · integrations/ (ms-swift, lmms-eval, Uni³Sim, reporters)
```

Every layer boundary—including the **0-cycle DFS check on L4 `_runtime/`**, zero top-level `torch` import on cold startup, and `Compressor` hook signatures—is continuously enforced by `scripts/check_public.py`.

## 2. Five Actions × Seven Orthogonal `Region` Dimensions

Compressors never mutate model weights or hidden states directly in hot paths. Instead, they declare `SiteBinding`s and emit frozen `Action` dataclasses:
- **`TokenPrune`**: `select`, `merge`, `mix`, or `restore` along sequence tokens while updating `ModalityMap`, `LayoutDelta` lineage, 3D M-RoPE / TMRoPE positions, and `B >= 1` padding masks.
- **`KVPrune`**: Per-layer / per-head KV cache eviction or merging tracked inside `LayeredCache`.
- **`Skip`**: Bypass whole blocks, Attention/FFN sublayers, specific heads, FFN channels, Sparse-MoE `Region.experts`, or hybrid `state_groups` (including `V2V / T2V / T2T` attention routes and `kv_mode="keep"`).
- **`Replace`**: Swap standard attention or FFN sublayers with fused `OpImpl` modules (window/sparse/decomposed attention, low-rank FFN, causal patch reuse).
- **`Quant`**: Unified-boundary KV-4bit (`kv_quant`) and `W4G128` weight quantization (`weight_quant` with extensible `OpImpl` / Humming backends).

Static `Skip / Replace / Quant` actions are lowered in `on_prepare` directly into fused modules so steady-state execution incurs zero Python dispatch overhead.

## 3. `LayeredCache`, KV-4bit, Hybrid States & Decode CUDA Graph

- **`LayeredCache`**: Exposes a single monotonic `logical_clock` to HuggingFace `generate()`, while internally maintaining variable per-layer KV lengths (`seqused_k`) and optional fixed-address static buffers (`cache_mode="static"`).
- **Bucketed Decode CUDA Graph**: Captures 128-token bucketed decode graphs over fixed-address `LayeredCache` and hybrid `RecurrentLayerState` (`GatedDeltaNet`), executing varlen FlashAttention via `seqused_k` with zero host-device synchronization.
- **Unified-Boundary KV-4bit (`kv_quant`)**: Keeps recent residual tokens in FP16/BF16 and packs older KV groups into 4-bit buffers with Triton Split-K FlashDecoding, fully compatible with Static Decode CUDA Graph.
- **GPU Depth Loop & Streaming**: Supports native `TinyLoopLLM` and Tier-2 GPU depth-loop execution (`_loop_runner.py`), plus `Runtime.streaming_session()` for bounded cross-chunk streaming inference.
