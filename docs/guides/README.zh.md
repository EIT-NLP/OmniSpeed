# 按任务使用框架

[English](README.md) | 简体中文

从需要完成的任务开始，无需先读完平台规范。

| 任务 | 入口 |
| --- | --- |
| 安装环境 | [安装与环境验证](installation.zh.md) |
| 单次推理或 Python 调用 | [运行示例](1_runtime_examples.zh.md)（[English](1_runtime_examples.md)） |
| 完成压缩实验、比较与恢复 | [运行压缩实验](1_run_compression_experiment.zh.md) |
| 训练已有模型或方法 | [运行训练](1_run_training.zh.md) |
| 评测 baseline 或压缩模型 | [运行评测](1_run_evaluation.zh.md) |
| 分析模型内部行为 | [运行分析](1_run_analysis.zh.md) |
| 修改或新增压缩方法 | [开发压缩方法](2_dev_compression_method.zh.md) |
| 定位运行失败 | [排查运行时问题](3_troubleshoot_runtime.zh.md) |

## 配置与支持范围

- 参数和覆盖规则：[CLI 与配置](1_cli_and_config.zh.md)。
- 已接入的方法与模型：[完整支持矩阵](../support/README.zh.md)；具体限制和验证范围见矩阵中的详细文档链接。
- 音频任务：[评测环境与启动](1_run_evaluation.zh.md#音频评测入口)、[训练配方与边界](../support/audio/status.zh.md#音频入口与协议)。任务定义和数据准备由评测指南链接到 lmms-eval。

## 扩展框架

新增接入分别见 [Backbone](2_dev_backbone.zh.md)、[Analysis 方法](2_dev_analysis_method.zh.md)和 [Evaluation Task](2_dev_evaluation_task.zh.md)。
CLI、Python 和 Agent 使用同一配置、`run_experiment` 与结果格式。
