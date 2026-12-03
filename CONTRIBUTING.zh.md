[English](CONTRIBUTING.md) | 简体中文

# 参与贡献指南

欢迎为 **OmniSpeed** 贡献代码与文档，包括新压缩算法、新多模态基座适配、算子优化、缺陷修复、示例与文档完善。

## 架构与工程铁律

所有 Pull Request 必须通过 `python scripts/check_public.py` 门禁检查：

1. **严格 L0–L5 单向分层依赖**：
   ```text
   L0  omnispeed/_kernels/          （零 omnispeed.* 导入；纯 PyTorch / Triton 数学核）
   L1  omnispeed/core/              （仅依赖 stdlib + torch + L0）
   L2  omnispeed/backbones/         （声明式 ModelSpec 与实例级补丁；严禁导入 compressors 或顶层导入 transformers）
   L3  omnispeed/compressors/       （Compressor 算法、functional/ 原语、probes/ 探针；严禁导入 backbones 或 runtime）
   L4  omnispeed/{runtime.py, _runtime/, checkpoint.py, recipe.py}   （_runtime/ 模块图严格 0 环）
   L5  omnispeed/{cli/, integrations/}  （CLI 预检与可选 ms-swift / lmms-eval / Uni³Sim 集成）
   ```
2. **冷启动零重依赖**：顶层 `import omnispeed` 严禁导入 `torch`、`transformers`、`swift`、`lmms_eval`、`llava` 或具体压缩方法模块。
3. **热路径零 GPU→CPU 同步**：推理热路径禁止 `.item()`、`.tolist()`、`.cpu()`、`.numpy()`、`.nonzero()`、`.unique()`、`.bincount()` 及 `torch.tensor(..., device=...)`（仅允许冷路径标注 `# check_public: allow-cold-sync`）。
4. **Hook 回调签名契约**：`Compressor` 训练与校准钩子须遵循 v1.0 契约：
   - `on_calibrate_start(self, ctx: PrepareContext)` / `on_calibrate_end(self, ctx: PrepareContext)`
   - `on_train_step_start(self, ctx: TrainContext)` / `on_loss(self, ctx: LossContext, loss: torch.Tensor)`
   - `on_before_optimizer_step(self, ctx: TrainContext)` / `on_after_optimizer_step(self, ctx: TrainContext)`
   - 步内临时产物请通过 `ctx.set_step_artifact(key, value)` / `ctx.get_step_artifact(key)` 读写。
5. **单文件行数限制**：所有 Python 文件须严格 `< 950` 行（部分薄适配器有更紧预算，由门禁自动校验）。

## 接入新压缩方法、算子后端或基座

- **新增压缩方法或只读探针**：在 `omnispeed/compressors/`（或 `omnispeed/compressors/probes/` 配合 `mode="read_only"`）下继承 `Compressor`（或 `SingleSitePruner`），在 `omnispeed/compressors/_catalog.py` 登记 `MethodProvenance`（`original` / `clean_room` / `adapted`），执行 `python scripts/generate_support_docs.py --write` 刷新方法总表，并补充精干 CPU 契约单测。详见 [docs/guides/custom_compressor.zh.md](docs/guides/custom_compressor.zh.md)（[编写只读机制探针](docs/guides/custom_compressor.zh.md#编写只读机制探针moderead_only)）。
- **新增物理算子或量化后端**：在 `OpImpl` 中成对封装 `ref_fn` / `accel_fn`，通过 `PrepareContext` 完成事务性静态替换，并在 L0/L5 严格分层下使用 `omnispeed.core.backend_registry.register_linear_backend` 注册量化线性后端。详见 [docs/guides/custom_operator.zh.md](docs/guides/custom_operator.zh.md)。
- **新增多模态基座或新模态**：通过 `register_modality(...)` 注册开放模态，在 `omnispeed/backbones/` 下实现声明式 `build_spec(config)` 与事务性 `install(model, plan, runtime)`，严禁在 `omnispeed/runtime.py` 中添加模型名硬编码分支。详见 [docs/guides/custom_backbone.zh.md](docs/guides/custom_backbone.zh.md)。

## 许可证与溯源规范

- `omnispeed/`、`scripts/`、`tests/` 下所有 `.py` 文件前 5 行须包含：
  ```python
  # SPDX-License-Identifier: Apache-2.0
  # Copyright 2026 The OmniSpeed Authors
  ```
- 仅允许宽松 SPDX 许可（`Apache-2.0`、`MIT`、`BSD-2-Clause`、`BSD-3-Clause`，禁止 `WITH` 例外）。
- `adapted` 类型方法必须在 [NOTICE](NOTICE) 中如实登记上游许可证、仓库 URL 与 commit SHA。

## 提交 PR 前自检

```bash
python scripts/check_public.py
python scripts/generate_support_docs.py --check
pytest -m "not gpu" -q
```

涉及文档改动时，请保持严格双语对称（`.md` 与 `.zh.md` 成对更新）。
