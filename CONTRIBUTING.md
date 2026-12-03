English | [简体中文](CONTRIBUTING.zh.md)

# Contributing to OmniSpeed

Thank you for your interest in contributing to **OmniSpeed**! We welcome new compression algorithms, multimodal backbone adapters, kernel optimizations, bug fixes, examples, and documentation improvements.

## Architecture & Engineering Invariants

All pull requests must preserve the invariants enforced by `python scripts/check_public.py`:

1. **Strict L0–L5 One-Way Layering**:
   ```text
   L0  omnispeed/_kernels/          (zero omnispeed.* imports; pure PyTorch/Triton kernels)
   L1  omnispeed/core/              (stdlib + torch + L0)
   L2  omnispeed/backbones/         (declarative ModelSpec & instance patching; NEVER imports compressors or top-level transformers)
   L3  omnispeed/compressors/       (Compressor methods, functional/ primitives, probes/; NEVER imports backbones or runtime)
   L4  omnispeed/{runtime.py, _runtime/, checkpoint.py, recipe.py}   (_runtime/ graph is strictly 0-cycle)
   L5  omnispeed/{cli/, integrations/}  (CLI preflight & optional ms-swift / lmms-eval / Uni³Sim adapters)
   ```
2. **Cold Startup & Lazy Imports**: Top-level `import omnispeed` must never import `torch`, `transformers`, `swift`, `lmms_eval`, `llava`, or concrete compressors.
3. **Zero-Sync Hot Paths**: Never call `.item()`, `.tolist()`, `.cpu()`, `.numpy()`, `.nonzero()`, `.unique()`, `.bincount()`, or `torch.tensor(..., device=...)` inside hot execution paths (cold paths require an explicit `# check_public: allow-cold-sync` rationale).
4. **Hook Contracts**: Training and calibration hooks on `Compressor` must follow the v1.0 signatures:
   - `on_calibrate_start(self, ctx: PrepareContext)` / `on_calibrate_end(self, ctx: PrepareContext)`
   - `on_train_step_start(self, ctx: TrainContext)` / `on_loss(self, ctx: LossContext, loss: torch.Tensor)`
   - `on_before_optimizer_step(self, ctx: TrainContext)` / `on_after_optimizer_step(self, ctx: TrainContext)`
   - Use `ctx.set_step_artifact(key, value)` / `ctx.get_step_artifact(key)` for transient per-step state.
5. **Single-File Budget**: Keep every Python module `< 950` lines (stricter limits apply to selected thin adapters; enforced automatically).

## Adding a Compression Method, Operator, or Backbone

- **New Compressor or Read-Only Probe**: Subclass `Compressor` (or `SingleSitePruner`) under `omnispeed/compressors/` (or `omnispeed/compressors/probes/` with `mode="read_only"`), register it in `omnispeed/compressors/_catalog.py` with a `MethodProvenance` entry (`original` / `clean_room` / `adapted`), regenerate `docs/support/methods.{md,zh.md}` via `python scripts/generate_support_docs.py --write`, and add focused CPU tests. See [docs/guides/custom_compressor.md](docs/guides/custom_compressor.md) (and [Read-Only Probes](docs/guides/custom_compressor.md#writing-read-only-analysis-probes-moderead_only)).
- **New Operator or Quantization Backend**: Pair `ref_fn` / `accel_fn` inside `OpImpl`, perform static replacements via `PrepareContext`, and register quantized linear kernels via `omnispeed.core.backend_registry.register_linear_backend` with L0/L5 isolation. See [docs/guides/custom_operator.md](docs/guides/custom_operator.md).
- **New Backbone or Modality**: Register custom modalities via `register_modality(...)` and implement a declarative `build_spec(config)` + transactional `install(model, plan, runtime)` adapter under `omnispeed/backbones/` with zero model-name branches in `omnispeed/runtime.py`. See [docs/guides/custom_backbone.md](docs/guides/custom_backbone.md).

## Licensing & Provenance

- Every `.py` file under `omnispeed/`, `scripts/`, and `tests/` must begin with:
  ```python
  # SPDX-License-Identifier: Apache-2.0
  # Copyright 2026 The OmniSpeed Authors
  ```
- Only permissive SPDX expressions (`Apache-2.0`, `MIT`, `BSD-2-Clause`, `BSD-3-Clause`, no `WITH` exceptions) are accepted.
- Any `adapted` method must record its upstream license, repository URL, and commit SHA in [NOTICE](NOTICE).

## Pre-PR Verification Checklist

Run these checks locally before opening a pull request:

```bash
python scripts/check_public.py
python scripts/generate_support_docs.py --check
pytest -m "not gpu" -q
```

For documentation edits, maintain strict bilingual symmetry (`.md` + `.zh.md` pairs).
