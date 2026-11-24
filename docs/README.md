# Documentation Index

English | [简体中文](README.zh.md)

Documentation is organized into task guides, configuration references, stable platform specifications, and capability status pages. Start with
the guide for your role rather than inferring implementation status from filenames. Execution contracts determine whether a configuration can run;
exact SupportUnits and their status pages describe the available validation evidence.

Documentation is maintained in both Chinese and English. Each topic has exactly two files: `name.md` (English, default) and `name.zh.md` (Chinese). Keep code identifiers, configuration keys, historical results, and validation boundaries consistent across versions.

## Guide

For your first setup, read [Installation and Environment Validation](guides/installation.md).

- [Runtime Examples and Outputs](guides/1_runtime_examples.md): single-sample inference, the Python API, additional training/evaluation commands, output conventions, and project structure.
- [Run Compression Experiments](guides/1_run_compression_experiment.md): train, evaluate, and resume with existing methods.
- [Develop Compression Methods](guides/2_dev_compression_method.md): customize compression rules or integrate new methods.

Use the [Guide Index](guides/README.md) to choose installation, experiments, method development, or troubleshooting.
The CLI, Python API, and agents share the same configuration and experiment interface.
Numeric prefixes distinguish usage, development, and maintenance documents; they do not indicate implementation priority or a strict reading order.

## Configuration References

- [Configuration Fields](reference/config.md): public YAML fields, defaults, meanings, and CLI equivalents.
- [Compression Positions](reference/compression_positions.md): application positions, scoring sources, budgets, and model restrictions for each method.
- [Mechanisms and Method State](reference/compression_execution.md): signal collection, state updates, caching, bypasses, and checkpoint recomputation.

- [Audio Execution Families](reference/audio_execution_families.md): attachment points, lifecycles, and invariants of Qwen audio bindings.
- [Contracts for Eight Audio Methods](reference/audio_methods_contract.md): algorithm boundaries, adaptation scope, and the SPADE method card.

## Platform Specifications

- [Unified Compression Architecture](platform/architecture.md): stable abstractions across modalities, backbones, and stages.
- [Top-level Commands](platform/top_level_commands.md): routing and execution modes for `analyze`, `eval`, and `train`.
- [Core Concepts](platform/core_concepts.md): state, action, plan, legalizer, pipeline, and Manifest.
- [Interface Specification](platform/interface_spec.md): stable interfaces, lifecycles, invariants, and activation rules.
- [External Framework Integration](platform/framework_integration.md): responsibilities and parameter boundaries for lmms-eval and ms-swift.

`platform/` explains stable contracts, `reference/` explains fields, positions, and mechanisms,
and `guides/` explains how to complete tasks. Do not duplicate full interface definitions in guides or use
architecture documents in place of runnable steps.

## Capabilities and Validation

- [Model and Compression Method Matrix](support/README.md): the canonical count summary, backbone-by-modality entry points, capability queries, and validation levels.
- [Image Status](support/image/status.md): the historical three-backbone matrix, Bifocal, Operation, and uncovered areas.
- [Image Comparison Methods](support/image/comparison_methods.md): implementations, configurations, calibration, and independent validation boundaries.
- [MWOP Masks](support/image/mwop_fixed_mask.md): head, path, and FFN masks for two backbones, and manifest generation.
- [Modality-specific Module Replacement](support/image/modality_split.md): Qwen image/text branches, caching, training, saving, and restoration.
- [Audio and Omni Status](support/audio/status.md): audio compression, Thinker analysis, and existing image/audio baseline evidence.
- [Audio Candidate Methods](support/audio/candidate_methods.md): target methods, existing evidence, and research boundaries.
- [Video Status](support/video/status.md): inference, minimal training, and save/reload evidence for independent video variants.
- [RefCOCO Grounding Scores](guides/1_run_evaluation.md#refcoco-grounding-scores): coordinate protocol and evaluation comparability.

Formal support depends on exact SupportUnits and corresponding evidence. Configurations, algorithm files, and `--plan_only` do not prove successful real execution.
For audio tasks and data preparation, see [Audio Evaluation](guides/1_run_evaluation.md#audio-evaluation).

## Maintenance Conventions

- [Licensing and External Resources](reference/licensing.md): licensing boundaries for original code, paper reimplementations, external assets, and dependencies.
- [TODO](TODO.md): confirmed maintenance work, currently including compression-method references and asset provenance.

- Guide filename prefixes indicate readership, not priority; do not add secondary numbering such as `1_1_`.
- Maintain the guide directory and task entry points in the [Guide Index](guides/README.md).
- Organize guides around task outcomes, usually covering preparation, a minimal working loop, a full workflow, acceptance criteria, and boundaries. Add configuration explanations,
  output interpretation, and FAQs as needed; no fixed section count is required.
- Put stable architecture and interfaces in `platform/`, public configuration fields in `reference/`, and current implementation status in
  `support/*/status.md`.
- Put execution families, physical constraints, and algorithm contracts in `reference/`; keep status, method descriptions, and validation boundaries in `support/`.
- Do not put run logs, personal server absolute paths, or one-off reports in long-lived documentation.
- Do not describe future/target capabilities as active. Support claims must specify algorithm, variant, backbone, modality, and phase.

## Directory Indexes

- [Task guides](guides/README.md)
- [Platform specifications](platform/README.md)
- [Configuration and execution references](reference/README.md)
- [Support matrix](support/README.md)
- [Audio and Omni](support/audio/README.md)
- [Image compression](support/image/README.md)
- [Video compression](support/video/README.md)
