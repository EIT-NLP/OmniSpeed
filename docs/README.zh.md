# 文档索引

[English](README.md) | 简体中文

文档按“任务 Guide、配置参考、稳定平台规范、具体能力状态”组织。先根据
当前角色选择 Guide，不要从文件名猜测实现状态。实际执行合同决定能否运行；
精确 SupportUnit 和对应状态页说明已有验证证据。

除 assets 外，项目文档提供中英文版本，每个主题只保留 `name.md`（默认英文）和 `name.zh.md`（中文）两份；各页顶部可切换语言。代码标识、配置键和必要的技术术语保留英文原名；中英文版本应保持历史结果和验证边界一致。

## Guide

首次使用先阅读 [环境安装与验证](guides/installation.zh.md)。

- [运行示例与产物说明](guides/1_runtime_examples.zh.md)（[English](guides/1_runtime_examples.md)）：单次推理、Python API、更多训练/评测命令、输出约定与项目结构。
- [运行压缩实验](guides/1_run_compression_experiment.zh.md)：使用已有方法完成训练、评测与恢复。
- [开发压缩方法](guides/2_dev_compression_method.zh.md)：自定义压缩规则或接入新方法。

从 [Guide 索引](guides/README.zh.md) 按安装、运行实验、开发方法或排查问题选择入口。
CLI、Python 和 Agent 使用同一配置与实验接口。
数字前缀只用于区分使用、开发和维护文档，不表示实现优先级或严格阅读顺序。

## 配置参考

- [配置字段参考](reference/config.zh.md)：公共 YAML 字段、默认值、含义和 CLI 对应关系。
- [压缩位置参考](reference/compression_positions.zh.md)：各方法的应用位置、评分来源、预算及模型限制。
- [机制与方法状态参考](reference/compression_execution.zh.md)：信号采集、状态更新、缓存、旁路和 checkpoint 重算。

- [音频执行族参考](reference/audio_execution_families.zh.md)：Qwen 音频 Binding 的接点、生命周期和不变量。
- [音频八方法契约](reference/audio_methods_contract.zh.md)：算法边界、适配范围与 SPADE 方法卡。

## 平台规范

- [统一压缩框架架构](platform/architecture.zh.md)：长期稳定的多模态、多基座、多阶段抽象。
- [顶层命令设计](platform/top_level_commands.zh.md)：`analyze`、`eval`、`train` 的路由和执行模式。
- [核心概念](platform/core_concepts.zh.md)：state、action、plan、legalizer、pipeline 和 Manifest。
- [接口规范](platform/interface_spec.zh.md)：稳定接口、生命周期、不变量和激活规则。
- [外部框架接入](platform/framework_integration.zh.md)：lmms-eval 与 ms-swift 的职责和参数边界。

`platform/` 回答“当前稳定契约是什么”，`reference/` 回答“字段、位置和机制如何工作”，
`guides/` 回答“怎样完成一个任务”。不要在 Guide 中复制完整接口定义，也不要用
架构文档替代可运行步骤。

## 具体能力与验证

- [模型与压缩方法总表](support/README.zh.md)：唯一数量汇总、基座×模态入口、能力查询与验证层级。
- [图像状态](support/image/status.zh.md)：历史三基座矩阵、Bifocal、Operation 与未覆盖范围。
- [图像对比方法](support/image/comparison_methods.zh.md)：实现、配置、校准及独立验证边界。
- [MWOP Mask](support/image/mwop_fixed_mask.zh.md)：双基座头、路径、FFN 遮罩及清单生成。
- [分模态模块替换](support/image/modality_split.zh.md)：Qwen 图像/文本分支、缓存、训练与保存恢复。
- [音频与 Omni 状态](support/audio/status.zh.md)：音频压缩、Thinker 分析及原有图像/音频基线证据。
- [音频候选方法](support/audio/candidate_methods.zh.md)：target 方法、已有证据与研究边界。
- [视频状态](support/video/status.zh.md)：独立 video 变体的推理、最小训练及保存重载证据。
- [RefCOCO 定位评分](guides/1_run_evaluation.zh.md#refcoco-定位评分)：坐标协议与评测可比性。

正式支持以精确 SupportUnit 和对应证据为准；配置、算法文件或 `--plan_only` 不代表真实运行通过。
音频任务与数据准备见[音频评测入口](guides/1_run_evaluation.zh.md#音频评测入口)。

## 维护约定

- [许可证与外部资源说明](reference/licensing.zh.md)：原创代码、论文复现、外部资产与依赖的许可边界。
- [待办清单](TODO.zh.md)：已确认的后续维护事项，当前包括压缩方法参考资料与资产来源补全。

- Guide 文件名前缀只表达读者层级，不表达优先级；不增加 `1_1_` 等二级序号。
- Guide 目录和任务入口统一维护在 [Guide 索引](guides/README.zh.md)。
- Guide 围绕任务结果组织，通常包含“准备、最小闭环、完整流程、验收与边界”；配置说明、
  产物解读和常见问题按需添加，不要求固定段数。
- 稳定架构与接口写在 `platform/`，公共配置字段写在 `reference/`；当前实现状态写在
  `support/*/status.zh.md`。
- 执行族、物理约束与算法契约放在 `reference/`；`support/` 保留状态、方法说明和验证边界。
- 运行日志、个人服务器绝对路径和一次性报告不写入长期文档。
- future/target 能力不得写成 active；支持声明必须精确到算法、variant、基座、模态和 phase。

## 目录索引

- [任务指南](guides/README.zh.md)
- [平台规范](platform/README.zh.md)
- [配置与执行参考](reference/README.zh.md)
- [支持总表](support/README.zh.md)
- [音频与 Omni](support/audio/README.zh.md)
- [图像压缩](support/image/README.zh.md)
- [视频压缩](support/video/README.zh.md)
