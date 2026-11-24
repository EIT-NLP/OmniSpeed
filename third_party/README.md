# 第三方代码

本目录只用于外部源码快照或 submodule，不放置平台压缩算法。
`.gitmodules` 指定 fork 和跟踪分支；实际使用版本由主仓 gitlink 固定，不能仅凭分支名判断内容。

## 当前固定组件

| 组件 / 上游仓库 | 所基于的上游版本 | Fork 分支与固定提交 | 许可证 | 改动用途 |
| --- | --- | --- | --- | --- |
| [lmms-eval](https://github.com/EvolvingLMMs-Lab/lmms-eval) | [`v0.7.2` / `cb45ac4d4a667ea5ef89c7a148bff69b3489b981`](https://github.com/EvolvingLMMs-Lab/lmms-eval/commit/cb45ac4d4a667ea5ef89c7a148bff69b3489b981) | [HarrisonWu42/lmms-eval](https://github.com/HarrisonWu42/lmms-eval)，`wh/omnispeed` @ [`486e02dbec8870e6570a3556588ceae9222253bf`](https://github.com/HarrisonWu42/lmms-eval/commit/486e02dbec8870e6570a3556588ceae9222253bf) | [LICENSE](frameworks/lmms-eval/LICENSE)：主 pipeline 为 MIT；新增 tasks/models 按文件声明为 Apache-2.0 | 包含：数据路径展开、模型适配、音频任务、图像/视频评测协议及相应文档和测试；评测任务/指标由此 fork 承接。 |
| [ms-swift](https://github.com/modelscope/ms-swift) | [`v4.4.0` / `0bf4560c321fea823c147461085d8a20a9cd762b`](https://github.com/modelscope/ms-swift/commit/0bf4560c321fea823c147461085d8a20a9cd762b) | [HarrisonWu42/ms-swift](https://github.com/HarrisonWu42/ms-swift)，`wh/omnispeed` @ [`510b4d3540320085a06de52186fba9b5cf8ef1f9`](https://github.com/HarrisonWu42/ms-swift/commit/510b4d3540320085a06de52186fba9b5cf8ef1f9) | [Apache-2.0](frameworks/ms-swift/LICENSE) | 在上游标签上增加原始 LLaVA-OneVision Qwen checkpoint 的模型、template、LoRA 适配及测试，承接训练生命周期；`wh/omnispeed` 另补充中英文 OmniSpeed fork 使用入口；`comp-v4.4.0` 保留清理前的兼容版本 `26d4f8b`。 |
| [LLaVA-NeXT](https://github.com/LLaVA-VL/LLaVA-NeXT) | 上游提交 [`bce12e479bc4dfee2b9c50c88137b01ff51bd483`](https://github.com/LLaVA-VL/LLaVA-NeXT/commit/bce12e479bc4dfee2b9c50c88137b01ff51bd483)；包版本 `1.7.0.dev0`，不是 release tag | [HarrisonWu42/LLaVA-NeXT](https://github.com/HarrisonWu42/LLaVA-NeXT)，`main` @ [`dba0fb6ccae2725b275d71cce819fa0b132d5a9b`](https://github.com/HarrisonWu42/LLaVA-NeXT/commit/dba0fb6ccae2725b275d71cce819fa0b132d5a9b) | [Apache-2.0](backbones/LLaVA-NeXT/LICENSE)，并保留目录内已有第三方声明 | 兼容性提交 `0b6fd550` 与 `ee14dbd`：依赖/ms-swift extra、模型/视觉模块兼容、来源兼容检查，以及避免导入时提前加载 Llama-3 tokenizer；提供原生 OneVision 源码；后续文档提交补充 OmniSpeed fork 入口并区分历史环境。 |

版本依据为固定提交、上游 tag/commit 和仓库内版本/许可证文件（2026-11-23 核对）。
Fork 继续托管在 HarrisonWu42 下；公开主仓地址的变化不迁移这些 fork。
安装时使用 `git submodule update --init --recursive` 获取主仓记录的提交，不自动升级到分支最新版本。

## 维护边界

- 每个新组件记录上游 URL、固定版本、许可证、必要修改及引入原因；优先使用明确版本的 submodule 或源码快照。
- 保留各组件自己的 LICENSE / NOTICE 和文件头声明；上述表是来源记录，不是许可证兼容性审查结论。
- 数据集、模型权重及可选第三方代码可能有独立条款，不能从组件顶层许可证推导其授权。
- 主仓 comparison 移植实现不属于这三个 submodule，其已知来源与待核项见[专属来源说明](../omnispeed/compressors/comparison/NOTICE.md)。
