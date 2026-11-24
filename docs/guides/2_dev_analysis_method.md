# Develop Analysis Methods

English | [简体中文](2_dev_analysis_method.zh.md)

This guide explains how to add an Analysis Probe while reusing the sample loop, semantic interfaces, and artifact records.

An Analysis Probe observes or intervenes in model internals but does not own the dataset loop, model loading, output-directory
lifecycle, or Manifest. All probes share the lmms-eval sample iterator in `analysis/runtime.py` and
access backbones through semantic bindings. For usage, see [Run Analysis](1_run_analysis.md).

## Source Entry Points

| Order | File | Question answered |
| --- | --- | --- |
| 1 | [`registry/catalog.py`](../../omnispeed/registry/catalog.py) | Which probes are active, and which backbones do they support? |
| 2 | [`cli/analyze.py`](../../omnispeed/cli/analyze.py) | How do CLI overrides enter configuration? |
| 3 | [`analysis/definition.py`](../../omnispeed/analysis/definition.py) | How are CLI overrides and configuration resolved before model loading? |
| 4 | [`analysis/runtime.py`](../../omnispeed/analysis/runtime.py) | How does one data loop drive multiple sessions? |
| 5 | [`analysis/bindings.py`](../../omnispeed/analysis/bindings.py) | How do backbones map to unified decoder semantics? |
| 6 | [`representation_dynamics.py`](../../omnispeed/analysis/probes/representation_dynamics.py) | What is the full lifecycle of a simple probe? |
| 7 | [`analysis/artifacts.py`](../../omnispeed/analysis/artifacts.py) | How are artifacts and records written? |

Mathematics, hooks, interventions, and aggregation share `omnispeed/analysis/common/`; see the
[Interface Specification](../platform/interface_spec.md) for contracts.

## 1. Define the Extension and Prepare

Before implementation, specify:

- The research question and mathematical definition;
- Required model semantic nodes;
- pre/post compression phase;
- Per-sample results and aggregation;
- Whether interventions, additional forwards, or backward are required;
- Backbones that can be validated;
- Causal controls or conservation conditions that artifacts must record.

If `AnalysisBackboneBinding` cannot express the required semantics, extend the shared binding and contract first;
do not locate private layers by model class name inside a probe.

## 2. Minimal Extension

A built-in method needs integration in the following files; a local prototype can initially provide only its own probe module and use the Python debugging entry point in Section 3:

```text
omnispeed/analysis/probes/<method>.py
omnispeed/analysis/probes/__init__.py
omnispeed/registry/catalog.py
examples/analysis/methods/qwen25_vl_<method>.yaml
tests/unit/test_<method>.py
```

A probe provider must implement at least strict configuration validation and `open(...)`. `open` returns a session with
the fixed lifecycle:

```text
open(backbone, runtime, config, phase, output_dir)
  -> process(sample)  # called for every sample in the shared iterator
  -> finish()         # return one AnalysisRecord
  -> close()          # cleanup is required on success and failure
```

Follow `representation_dynamics.py`; do not create a separate lmms-eval adapter, reload the model,
or independently choose the overall output directory inside a probe.

If teacher-forced input containing reference answers is required, declare
`requires_teacher_forcing = True` on the actual provider class; `HierarchicalTaylor` currently uses this. The runtime aggregates selected
probe requirements and asks the shared sample iterator to prepare this input once per sample; it is not needed by default. Ordinary observation probes can still
read `target_text` / `target_source` without triggering a second multimodal input preparation.

## 3. Full Implementation Workflow

### Config and Definition

New fields need explicit types, defaults, invalid combinations, and boundaries. Ambiguous booleans, unknown keys, duplicate logical names,
empty layer sets, and unsupported metrics must fail before model loading. CLI overrides should override existing stable semantics;
do not introduce a top-level command for an individual probe.

### Semantic binding

Use `resolve_analysis_binding()` and shared selectors for decoder layers, attention, FFN,
norm, lm head, input embeddings, DeepStack, and other semantics. When adding a handle, also add:

- The binding data structure;
- Resolution for each target backbone;
- Explicit errors for missing semantics;
- `tests/unit/test_analysis_bindings.py` contract.

### Hooks, Interventions, and Cleanup

Manage forward/pre-forward hooks with `HookSession`. Temporary model changes must be reversible and cleaned up after sample processing,
finish, or exceptions. Intervention methods should record replacement locations, control semantics, and applicable masks rather than save
only a final score.

### Streaming Aggregation and Artifacts

Prefer `StreamingAnalysisRecords` to retaining every sample tensor in memory. Distinguish:

- sample artifact;
- task aggregate;
- overall aggregate;
- Skipped samples and reasons;
- Binding, layout, hook, and numerical-stability evidence.

`finish()` must return a valid `AnalysisRecord` with at least nonempty name/method, phase, summary,
artifact paths, and sample count. Fail if no sample succeeds; do not produce an empty record that appears complete.

For probes using an aggregate plus optional raw files, call
`analysis.artifacts.write_streaming_analysis_result()` to publish artifacts and return the record; see
`finish()` in `representation_dynamics.py`. The method computes its aggregate and specific summary;
the shared function fills success/skip counts, streams retained raw samples, and standardizes record identity. `filename_stem`
explicitly sets the filename prefix independently of logical probe aliases. Pass additional aggregate metadata through
`aggregate_metadata`; Taylor's separate scores/ranks artifacts continue to use the lower-level artifact writer.

### Registration and Examples

Analysis catalog statuses are `active`, `target`, and `future`, not `inactive` or `declared`.
Providers of `active` entries enter the runtime registry in `registry/analyses.py`; `target` and `future`
record candidates or later directions that the runtime refuses to execute. These are not compression SupportUnit evidence statuses.

An unregistered local probe can initially use the existing Python debugging entry point, sharing model loading, sample iteration, and cleanup:

```python
from omnispeed.analysis.definition import AnalysisDefinition
from omnispeed.analysis.runtime import execute_analysis
from omnispeed.config.loader import load_config
from my_probe import MyProbe  # implements validate_config / open and the session lifecycle

config = load_config("examples/analysis/methods/qwen25_vl_representation_dynamics.yaml")
config.output.run_dir = "outputs/local_probe_trial"  # use a new empty directory
config.output.manifest_path = "outputs/local_probe_trial/manifest.json"
probe = {"name": "local_probe", "method": "my_probe", "layers": [0]}
MyProbe().validate_config(probe)
definition = AnalysisDefinition(
    compression_mode="none", phase="pre_compression",
    tasks=list(config.analysis.tasks), sample_limit=1, runtime_batch_size=1,
    probes=[probe],
)
execution = execute_analysis(config, definition, provider_resolver=lambda name: MyProbe)
print(execution.records)
```

This entry point marks uncataloged methods `external`, returns records, and writes the probe's own artifacts. It does not automatically write
`run_experiment`'s `result.json` or Manifest, or apply its definition validation; the example therefore explicitly
calls the new probe's validator. It does not bypass restrictions on existing `target` / `future` entries.

To use a new method through the unified CLI and `run_experiment(config, task="analyze")`, import
the provider locally and add a catalog `CapabilitySpec` with `CapabilityKind.ANALYSIS` and `CapabilityStatus.ACTIVE`,
setting the new method's name and provider.
Restrict supported backbones through `metadata["backbones"]`. A new process builds its runtime registry from the catalog; there is no need
to edit `ACTIVE_ANALYSES` manually. Provide a single-sample, single-layer YAML to run and record results through the unified entry point;
there is currently no Analysis equivalent of `pipeline.extensions`, which only loads compression registration functions.

## 4. Tests, Activation, and Boundaries

Minimum evidence includes:

1. Deterministic unit tests for the mathematical definition;
2. Strict config and definition regressions;
3. Session lifecycle, exception cleanup, and output isolation;
4. Semantic bindings and token-group/layout invariants;
5. Artifact envelopes and `AnalysisRecord`;
6. At least one single-sample real-checkpoint run;
7. Independent evidence for every backbone to be activated.

Methods requiring backward, attention probabilities, or causal intervention must also validate finite values, gradient
paths, eager/SDPA boundaries, and controlled experiments. Expand the support matrix cell by cell after one backbone passes;
do not describe reusable code as validation of all models.

After completion, update the usage guide, example README, and catalog support scope.
