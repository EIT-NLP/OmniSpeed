[English](architecture.md) | 简体中文

# 架构总览

OmniSpeed v1.0 围绕三大核心工程原则构建：**严格 L0–L5 单向分层**、**正交五动作 × 七维压缩代数** 与 **零同步硬件友好执行**。

## 1. L0–L5 单向分层架构

```text
L0  omnispeed/_kernels/       纯 PyTorch / Triton 数学核（gdn、kv4、int4）；零 omnispeed.* 导入
        ▲
L1  omnispeed/core/           Action、Region、ModalityMap、LayeredCache、Compressor、TrainContext/LossContext
        ▲
   ┌────┴──────────────────────┐
L2 backbones/            L3 compressors/        严格隔离，严禁互相导入
   └────┬──────────────────────┘
        ▼
L4  runtime.py · _runtime/（0 环 DAG）· checkpoint.py · recipe.py
        ▲
L5  cli/（train|eval|profile|analyze）· integrations/（ms-swift、lmms-eval、Uni³Sim、reporters）
```

所有层级边界（包括 **L4 `_runtime/` 全图 0 环 DFS 校验**、顶层零 `torch` 冷启动与 `Compressor` 钩子签名检查）均由 `scripts/check_public.py` 自动化门禁守卫。

## 2. 五动作 × 七维正交 `Region` 代数

压缩器不在热路径直接破坏模型内部状态，而是通过声明 `SiteBinding` 并返回不可变纯数据 `Action` 载荷交由运行时统一执行：
- **`TokenPrune`**：支持 `select` / `merge` / `mix` / `restore`，自动同步更新 `ModalityMap`、`LayoutDelta` 血缘、3D M-RoPE / TMRoPE 位置编码与 `B >= 1` Padding 掩码。
- **`KVPrune`**：逐层/逐头 KV 缓存驱逐与合并，由 `LayeredCache` 统一维护。
- **`Skip`**：支持整层、Attention/FFN 子层、注意力头、FFN 通道、Sparse-MoE `Region.experts`、混合架构 `state_groups` 跳算，以及 `V2V / T2V / T2T` 路由与 `kv_mode="keep"` 控制。
- **`Replace`**：将标准 Attention / FFN 原地替换为融合 `OpImpl` 算子（窗口/稀疏/分解注意力、低秩 FFN、Patch 因果复用）。
- **`Quant`**：统一边界 KV-4bit（`kv_quant`）与 `W4G128` 权重量化（`weight_quant`，支持 Humming 等外部量化核扩展）。

静态 `Skip / Replace / Quant` 在 `on_prepare` 阶段直接降级为原地融合模块，稳态推理零 Python 回调开销。

## 3. `LayeredCache`、KV-4bit、混合状态与 Decode CUDA Graph

- **`LayeredCache`**：对外向 HuggingFace `generate()` 提供单调一致的 `logical_clock`，对内按层维护变长 KV（`seqused_k`）与面向 CUDA Graph 的预分配固定地址缓冲（`cache_mode="static"`）。
- **分桶 Decode CUDA Graph**：在固定地址 `LayeredCache` 与混合 `RecurrentLayerState`（`GatedDeltaNet`）上按 128-token 分桶捕获重放，基于 `seqused_k` 执行变长 FlashAttention 且全程零同步。
- **统一边界 KV-4bit（`kv_quant`）**：尾窗保留高精度残差，历史 KV 分组 4-bit 打包并由 Triton Split-K FlashDecoding 核执行，完整兼容静态 Decode CUDA Graph。
- **GPU 深度循环与流式会话**：内置原生 `TinyLoopLLM` 与 Tier-2 GPU Loop 执行器（`_loop_runner.py`），并通过 `Runtime.streaming_session()` 支撑有界跨分块流式推理。
