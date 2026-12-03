[English](README.md) | 简体中文

# OmniSpeed v1.0 文档导航

欢迎查阅 **OmniSpeed v1.0** 技术文档。

## 使用与开发指南
- [安装与兼容矩阵](guides/installation.zh.md) — 轻量核心安装、PyTorch / CUDA / `transformers 4.57` 兼容区间与按需子模块。
- [快速上手与 Python API](guides/quickstart.zh.md) — `apply()`、`bind()`、多方法组合、`streaming_session()`、`explain()`、`list_methods()` 与 `ModelSpec.to_dict()`。
- [CLI 命令手册](guides/cli.zh.md) — `train | eval | profile | analyze`、三档剖析、多模态 `analyze`、`--error_format json`、`--dry_run` 与 `--report_to`。
- [训练、评测、Checkpoint 与仿真](guides/training_and_eval.zh.md) — `ms-swift`、`lmms-eval`、压缩 Checkpoint 与 `Uni³Sim`。
- [自定义压缩器与只读探针开发](guides/custom_compressor.zh.md) — `SingleSitePruner`、`Compressor`、只读探针（`mode="read_only"`）、`TrainContext` / `LossContext`、Stage-A `calibrate()` 与静默坑速查表。
- [自定义算子与量化后端开发](guides/custom_operator.zh.md) — `OpImpl` 对账、`prepare_stage` 与 `PrepareContext` 事务替换、`LinearBackend` / `register_linear_backend`、Humming SM89+ 范式与 Stage-B `calibrate()`。
- [接入新多模态基座与新模态](guides/custom_backbone.zh.md) — `register_modality`、声明式 `ModelSpec` / `TowerSpec` 与事务性实例补丁。

## 平台架构与支持矩阵
- [架构总览](platform/architecture.zh.md) — L0–L5 单向分层、L4 `_runtime/` 0 环 DAG、五动作 × 七维 `Region`、`LayeredCache`、KV-4bit 与 GPU Loop。
- [支持模型矩阵](support/models.zh.md) — 7 大真实多模态基座（含 `Qwen3.5 / Qwen3.8`）+ 2 个 CPU 测试基座。
- [内置方法目录（88 项）](support/methods.zh.md) — 由 `omnispeed/compressors/_catalog.py` 自动生成。
