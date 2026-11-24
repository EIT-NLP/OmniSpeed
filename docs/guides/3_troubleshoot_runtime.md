# Troubleshoot Runtime Issues

English | [简体中文](3_troubleshoot_runtime.zh.md)

Use this guide to diagnose `analyze`, `eval`, `train`, and compression runtime problems.

Start at the earliest failing boundary rather than modifying algorithms or adding fallbacks first. Save the original command, complete traceback, effective
configuration, output directory, and environment; retry in a new directory. For model-specific details, consult
`docs/reference/`; this guide maintains only the cross-model diagnostic sequence.

## Find the Responsible Code by Change Type

The ordinary model-loading path is:

```text
run_experiment → runtime/loader → activate_runtime_compression
  → CompressionDefinition → Dispatcher.resolve → Session.install
  → Binding.executor_factory → corresponding provider/controller → model.forward/generate
```

Swift owns the training loop; the same compression session attaches after its model loader returns. Each Binding
produces an installation record, and the Session creates and installs executors in dependency order. `prepare` can change model structure,
so physical handles are reread before executor installation; this serves a different purpose from configuration-time validation.

| Change | Read first | When to go deeper |
| --- | --- | --- |
| Mathematics, scoring, selection, merging | Selected `compressors` method and rule consumption point | Enter the corresponding provider only when existing signals or execution positions are insufficient |
| Reuse an existing mechanism for a new method | [Method interfaces](2_dev_compression_method.md#3-check-whether-the-execution-mechanism-is-reusable) and [extension examples](../../examples/compression_extensions/README.md) | Check input, result, and state compatibility, then register through `compressors/extensions.py` |
| Backbone positions and callbacks for image methods | Corresponding backbone file in `compressors/image/contracts/` | Central registry and adapters share this physical declaration; actual layout handling stays in the backbone |
| Qwen3 Attention/FFN replacement | `compressors/operation_registry.py` and `backbones/qwen3_vl/operation_binding.py` | Algorithms plan and construct; Session installs and rolls back in prepare order |
| Configuration, plans, pre-launch errors | `config/validators.py`, `experiments.py`, `pipeline/definition.py` | Start with `error.stage` and the field path |
| Installation order, exception cleanup, hooks after structural changes | `pipeline/runtime_session.py` | Follow the selected Binding's factory to the installed object |
| Masks, labels, positions, bypass layouts | Backbone `provider_bridge.py` or Omni controller | `decoder_lifecycle.py` manages image LLM request phases |
| Swift arguments, training loading, restoration | `integrations/ms_swift/adapter.py`, `training_plugin.py`, `restoration.py` | Native Swift owns optimizer/data loops; do not build another Trainer inside an algorithm |
| Decode KV reads, cleanup, beam reordering | DyCoKe controller or `qwen3_vl/attention_replacement.py` | Selection policies live in `compressors/video/dycoke.py`; distinguish physical cache, sparse read views, and recursive history |

`ForwardState → CompressionPlan → Legalizer` remains a reference interface. For actual compression methods,
trace the selected Binding first; reading the reference executor is not a prerequisite.

## 1. Minimal Reproduction

Reduce the problem to:

- One fixed checkpoint;
- One task/sample or training batch;
- One probe or compression stage;
- One process and one GPU, unless the problem only occurs with multiple GPUs;
- Default runtime mode, without simultaneous profile/debug;
- A fresh output directory.

Record:

```bash
python -V
python scripts/diagnostics/validate_framework_integrations.py
nvidia-smi
```

`validate_framework_integrations.py` diagnoses dependencies; it is not a general preflight and does not load models.
`analyze/eval/train --plan_only` checks plans; `output.effective_config` shows the actual configuration. Passing a plan or
configuration check does not establish reproduction or resolution of the real problem.

## 2. Diagnose by Layer

### A. Configuration and Definition

Typical symptoms before model loading include `ConfigError`, unknown keys, inactive capabilities, or definition conflicts.

Check:

- Agreement between the command and YAML workflow;
- `compression_mode`, target, and enabled stages;
- Exact algorithm/variant/binding/placement/phase matching;
- Empty values or invalid combinations introduced by CLI overrides;
- Output/Manifest paths pointing to an existing nonempty run;
- Catalog activation of task/probe names.

### B. Dependencies and Launch Plans

If integrations are missing, versions are wrong, or launcher argv is incorrect:

```bash
python scripts/diagnostics/validate_framework_integrations.py
omnispeed eval --config /path/to/eval.yaml --plan_only
omnispeed train --config /path/to/train.yaml --plan_only
```

Confirm that the current Python environment imports the expected source with `python -c "import omnispeed; print(omnispeed.__file__)"`.
Check paths especially carefully with editable installs; use separate environments for parallel validation of different versions.

### C. Native Backbone

Disable compression and run a native baseline on the same checkpoint and sample. If the baseline
fails, do not attribute the failure to the compressor. Check in order:

- Processor output and media loading;
- model/device/dtype/attention implementation;
- `ForwardState` token spans;
- Native validators;
- runner forward/generate;
- Prompt/chat and output parsing.

See backbone directory READMEs and `tests/integration/test_*_gpu_smoke.py` for specialized entry points.

### D. Compression Bindings and Legalizers

When baseline passes but compressed fails, first confirm deterministic kernel/Strategy tests, then check:

- Hooks/target sites hit once and only in the intended phases;
- Source/result token counts and budgets;
- `LayoutDelta`/Alignment semantics;
- placeholder, grid, mask, position, M-RoPE, DeepStack, AnyRes;
- Prefill/decode and KV cache;
- runtime metadata;
- Uninstall and exception cleanup.

Do not make a command succeed by silently skipping stages or reverting to baseline. Missing target positions or failed invariants
must produce explicit errors.

### E. lmms-eval/ms-swift

If native execution passes but an external framework fails, compare its final argv, environment, and logs:

- lmms-eval model name, plugin spec, task, batch, seed, output path;
- Chat/simple routing and media requests;
- accelerate/torchrun ranks, ports, and GPU visibility;
- ms-swift model type, template, dataset, target modules, and output;
- Correct platform collection of native results.

Supply local data paths through supported task environment variables or machine-local configuration. Verify that variables reach the actual process
and check task YAML against final argv; do not write personal paths into shared configurations.

### F. Training

If forward succeeds but backward/step fails, check:

- Loss connectivity to the target value path;
- Accidentally detached hidden states;
- Whether discrete selection permits training and needs learnable parameters;
- Repeated dynamic selection during gradient checkpoint replay;
- Labels, padding, positions, and teacher forcing;
- finite non-zero gradient;
- Checkpoint save scope and reload contracts.

If one-step training passes but full training fails, check data scale, OOM, distributed state, resume, and long-sequence
boundaries rather than rewriting the already-passing algorithm kernel.

### G. Outputs and Manifests

If a command succeeds without valid results, check:

- Output paths and actual native-framework artifacts;
- Tasks, metrics, stages, invariants, and traces in the Manifest;
- skipped samples;
- baseline/compressed target;
- Reuse of old directories;
- Correct rank ownership of multiprocess aggregation and file writing.

Empty metrics, empty `AnalysisRecord`, missing actual compression metadata, or mixed old artifacts do not count as
successful execution.

## 3. Common Symptoms

| Symptom | Check first |
| --- | --- |
| Research method has no SupportUnit | This does not itself block execution; follow the actual error to factory, phase, position, and input requirements |
| Generation fails after token counts change | Layout, placeholders, positions, masks, grids |
| Prefill passes, decode fails | KV cache, positions, repeated selection |
| Finite loss but zero gradients | Detach, target value paths, discrete-selection semantics |
| Results drift with gradient checkpointing | Dynamic decisions executed again during replay |
| Reload returns to baseline | Export scope or YAML reapplication contract |
| One GPU passes, multiple GPUs fail | Local rank, ports, GPU visibility, output aggregation |
| Quality is normal but profiling slows down | Debug hooks, synchronization, dense kernels still used after sparsification |
| Manifest exists without metrics | Native result parsing and target classification |

## 4. Choose Sufficient Regressions

| Change | Preferred check |
| --- | --- |
| Documentation only, moving presentation code | Relevant links or existing presentation behavior |
| Algorithm/rule | Small deterministic inputs with expected values, indices, or groups for each transformation |
| Research-method registration | `test_researcher_extension_contract.py` and one native integration case for the family |
| Installation, rollback, dependency order | `test_runtime_compression_session.py`; add existing Swift session cases if training is affected |
| Training state or restoration | `test_experiment_restore_cpu.py` and the relevant native-backend lifecycle |
| Real layout/cache | Corresponding model, position, or cache case; add GPU checks only for actual device behavior changes |

Choose cases directly covering the change; validate each backbone's layouts, positions, gradients, and cache behavior separately.

## 5. Accept a Fix

Rerun only the minimal set establishing that the original failure is gone and neighboring contracts remain intact:

1. The original minimal reproduction;
2. Unit/contract tests directly covering the change;
3. Applicable minimal real-checkpoint runs;
4. A native-framework single sample or training step for integration changes;
5. Corresponding lifecycle regressions for reload/multi-stage/multi-GPU changes.

Record commands, exit status, environment, and new artifacts. Explain unrun checks; do not count them as passed.
