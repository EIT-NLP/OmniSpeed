# 第三方 Framework

本目录通过 Git submodule 固定平台使用的外部 framework fork。实际源码版本以父仓库的
gitlink commit 为准；`.gitmodules` 的 branch 只用于显式更新，不代替固定提交。

上游仓库、fork 分支、固定提交、许可证及改动用途统一维护在
[第三方组件表](../README.md)，本页不重复维护版本表。
平台适配器位于 `omnispeed/integrations`；平台原生压缩算法由主仓维护。

## lmms-eval

提供评测任务、数据集、提示词与媒体构造、指标及原生评测循环，也为分析提供任务样本。
平台通过模型插件接入四个基座，具体输入模态和请求限制见
[lmms-eval 接入说明](../../omnispeed/integrations/lmms_eval/README.md)。
许可证按 [LICENSE](lmms-eval/LICENSE) 中的代码范围区分，不能把整个组件概括为 MIT。

## ms-swift

当前已接入训练，负责模型与模板加载、数据准备、Trainer、优化器、分布式训练、
checkpoint 和恢复。平台在模型加载后、优化器创建前安装压缩组件；
支持基座、训练边界和验证范围见 [ms-swift 接入说明](../../omnispeed/integrations/ms_swift/README.md)。

## 更新规则

1. 在对应 fork 的维护分支完成修改和验证；分支以 `.gitmodules` 和第三方组件表为准。
2. 在父仓库中显式更新 submodule gitlink。
3. 同步更新[第三方组件表](../README.md)中的版本、改动说明及许可证信息；保留组件自身的声明。
4. 在 Manifest 或环境锁定记录中保存实际运行所用的 gitlink commit。
5. 不仅依赖浮动 branch 复现实验；可通用且不含平台耦合的修复优先整理为上游贡献。
