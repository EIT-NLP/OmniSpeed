[English](CHANGELOG.md) | 简体中文

# 更新日志

本文件记录 **OmniSpeed** 的所有重要版本变更。

## [1.0.0] - 2026-12-03

### 版本亮点

**OmniSpeed v1.0.0** 是面向多模态大语言模型（MLLM）统一加速的彻底重构版本；早期 v0.1.0 快照已归档至只读分支 `legacy/v0.1.0`。

### 架构与运行时
- **严格 L0–L5 单向分层架构**（`L0 _kernels <- L1 core <- {L2 backbones, L3 compressors} <- L4 {runtime, _runtime (全图 0 环), checkpoint, recipe} <- L5 {cli, integrations}`），由 AST 门禁强制保障，顶层 `import omnispeed` 零 `torch` 导入（`< 0.05s` 冷启动预检）。
- **唯一顶层公共入口**：`omnispeed.apply(model, recipe) -> Runtime`（同时支持 `with` 上下文自动还原与持久挂载 + 事务性 `rt.remove()`），辅以毫秒级静态预检 `omnispeed.bind(model_or_spec, recipe) -> ExecutionPlan`。
- **统一五动作 × 七维正交 `Region` 代数**：`TokenPrune`、`KVPrune`、`Skip`、`Replace`、`Quant` 支持跨 Encoder / Projector / LLM 自由组合，原生覆盖 `B >= 1` 混合 Padding 批次隔离、3D M-RoPE / TMRoPE 与多轮增量 Prefill。
- **零同步热路径与硬件友好执行**：静态 `Skip / Replace / Quant` 在 `on_prepare` 期原地融合替换；`LayeredCache` 支持固定地址分桶 Decode CUDA Graph（`seqused_k`）；内置 Unified-Boundary KIVI KV-4bit（`kv_quant`）与 Triton Split-K FlashDecoding、`W4G128` 权重量化（`weight_quant` + Humming 扩展槽）及两段式可回滚 `calibrate()`。
- **原生流式、混合线性注意力、MoE 与 Loop 支持**：`Runtime.streaming_session()`、`GatedDeltaNet` 混合状态分桶跳算、Sparse-MoE `Region.experts` 路由以及 Tier-2 GPU 深度循环执行。
- **可观测性与单源代价模型**：`ForwardTrace`、`rt.explain()`、`ForwardTrace.assert_healthy()`、单源理论 FLOPs/HBM 估算，以及三档公平剖析（`native` / `baseline` / `full`）与可选 `Uni³Sim` 硬件仿真。

### 基座模型与 88 项内置方法目录
- **7 大真实多模态基座**（`Qwen2.5-VL`、`Qwen3-VL`、`Qwen3-VL-MoE`、`Qwen3.5 / Qwen3.8`、`Qwen2.5-Omni`、`Qwen3-Omni-MoE`、`LLaVA-OneVision`）+ 2 个纯 CPU 基座（`TinyLLM`、`TinyLoopLLM`）。
- **88 项内置压缩方法、原语与只读探针**：覆盖图像、离线视频、流式视频、音频、Omni、KV 缓存、量化与通用算子压缩，全部通过 SPDX 许可与三类 Apache-2.0 溯源校验（见 [NOTICE](NOTICE)）。

### CLI、训练评测与自动化编排接缝
- **四命令 CLI**：`omnispeed {train, eval, profile, analyze}`，具备 `< 0.05s` 纯标准库预检、原生参数直通（`--`）至 `ms-swift`（SFT/KD/DPO/GRPO/RSI）与 `lmms-eval`，支持多后端实验上报（`none | local | wandb | swanlab`）。
- **面向外层编排的通用接缝**：多模态 `omnispeed analyze` 与真语义 `binding.mode == "read_only"` 校验、全局 `--error_format text|json`、`--dry_run` 回执内嵌 `"plan"`、`omnispeed eval` 自动回收 `*results.json` 并原子落盘 `omnispeed_eval_summary.json`，以及免权重能力查询 `omnispeed.list_methods()` 与 `ModelSpec.to_dict()`。
- **版本化压缩 Checkpoint**：支持 `save_compressed`、`load_compressed` 与 `export_compressed_tensors`。
