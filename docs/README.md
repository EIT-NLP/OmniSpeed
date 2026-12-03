English | [简体中文](README.zh.md)

# OmniSpeed v1.0 Documentation

Welcome to the **OmniSpeed v1.0** documentation hub.

## User & Developer Guides
- [Installation & Compatibility Matrix](guides/installation.md) — Core install, PyTorch / CUDA / `transformers 4.57` bounds, and opt-in submodules.
- [Quickstart & Python API](guides/quickstart.md) — `apply()`, `bind()`, recipe composition, `streaming_session()`, `explain()`, `list_methods()`, and `ModelSpec.to_dict()`.
- [CLI Reference](guides/cli.md) — `train | eval | profile | analyze`, 3-tier profiling, multimodal `analyze`, `--error_format json`, `--dry_run`, and `--report_to`.
- [Training, Evaluation, Checkpoints & Simulation](guides/training_and_eval.md) — `ms-swift`, `lmms-eval`, compressed checkpoints, and `Uni³Sim`.
- [Writing Custom Compressors & Read-Only Probes](guides/custom_compressor.md) — `SingleSitePruner`, `Compressor`, read-only probes (`mode="read_only"`), `TrainContext` / `LossContext`, Stage-A `calibrate()`, and silent-pitfalls checklist.
- [Writing Custom Operators & Quantization Backends](guides/custom_operator.md) — `OpImpl` parity, `prepare_stage` & `PrepareContext` transactional replacement, `LinearBackend` / `register_linear_backend`, Humming SM89+ pattern, and Stage-B `calibrate()`.
- [Adding Custom Backbones & Modalities](guides/custom_backbone.md) — `register_modality`, declarative `ModelSpec` / `TowerSpec`, and transactional instance patching.

## Platform & Support Matrices
- [Architecture Overview](platform/architecture.md) — L0–L5 one-way layering, L4 `_runtime/` 0-cycle DAG, 5-action × 7-dim `Region`, `LayeredCache`, KV-4bit, and GPU Loop.
- [Supported Models](support/models.md) — 7 production multimodal backbones (`Qwen3.5 / Qwen3.8` included) + 2 CPU test backbones.
- [Built-in Method Catalog (88 Methods)](support/methods.md) — Auto-generated from `omnispeed/compressors/_catalog.py`.
