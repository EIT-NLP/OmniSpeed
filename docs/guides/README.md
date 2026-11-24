# Use the Framework by Task

English | [简体中文](README.zh.md)

Start with the task you need to complete; you do not need to read all platform specifications first.

| Task | Entry point |
| --- | --- |
| Install the environment | [Installation and Environment Validation](installation.md) |
| Run single-sample inference or call Python | [Runtime Examples](1_runtime_examples.md) |
| Run, compare, and resume compression experiments | [Run Compression Experiments](1_run_compression_experiment.md) |
| Train an existing model or method | [Run Training](1_run_training.md) |
| Evaluate a baseline or compressed model | [Run Evaluation](1_run_evaluation.md) |
| Analyze model internals | [Run Analysis](1_run_analysis.md) |
| Modify or add a compression method | [Develop Compression Methods](2_dev_compression_method.md) |
| Diagnose runtime failures | [Troubleshoot Runtime Issues](3_troubleshoot_runtime.md) |

## Configuration and Support Scope

- Parameters and override rules: [CLI and Configuration](1_cli_and_config.md).
- Integrated methods and models: [Full Support Matrix](../support/README.md). Follow its detailed documentation links for restrictions and validation scope.
- Audio tasks: [Evaluation Setup and Launch](1_run_evaluation.md#audio-evaluation), [Training Recipes and Boundaries](../support/audio/status.md#audio-entry-points-and-protocols). The evaluation guide links to lmms-eval for task definitions and data preparation.

## Extend the Framework

For new integrations, see [Backbones](2_dev_backbone.md), [Analysis Methods](2_dev_analysis_method.md), and [Evaluation Tasks](2_dev_evaluation_task.md).
The CLI, Python API, and agents share configuration, `run_experiment`, and result formats.
