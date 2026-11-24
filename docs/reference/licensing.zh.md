# 许可证与外部资源

[English](licensing.md) | 简体中文

OmniSpeed 自身代码按根目录 [LICENSE](../../LICENSE) 声明 Apache-2.0。
[NOTICE](../../NOTICE) 和 [comparison 来源说明](../../omnispeed/compressors/comparison/NOTICE.md)
说明来源及外部资产边界；这些说明不会替第三方授予许可。

## 原创工作与论文复现

MWOP 是本项目作者与合作者的原创研究工作，公开版本与 OmniSpeed 集成版本的差异
按版本和集成选择记录。其他论文算法按团队自行复现记录；论文引用、同名算法、
参考仓库及代码相似性本身不证明代码复制关系，也不能把参考仓库许可证直接套到本地实现。
确有证据直接采用的代码应单独保留适用的版权、许可和修改说明。

## YOPO 分析流程与 mask

项目作者确认，团队通过自己复现的 [YOPO 启发式分析流程](https://arxiv.org/abs/2410.06169)
为 OV 和 Qwen2.5-VL 分析生成 mask，没有直接下载使用官方 mask。YOPO 方法及论文归属原作者，mask 是团队自产校准结果，
不再列为“外部资产待授权”。这一来源声明不替代具体 checkpoint 的效果验证。

当前版本暂不附带预计算 mask；待完整产物找齐并整理后再决定提供。
这是发布范围调整，不是外部资产授权未解决。现有文件已从当前源码树及
[包数据配置](../../pyproject.toml) 中移除，历史提交未改写。
用户应按 [YOPO 自备校准流程](../support/image/comparison_methods.zh.md#yopo-自备校准-mask)
为自己的 checkpoint 生成文件，以 `head_mask_source: file` 和 `head_mask_path` 加载；
`none` 仅用于关闭 head pruning 的消融。共享 LLM 结构不代表不同模型的校准结果可直接复用。

## 外部模型与数据

配置中的本地路径、示例链接及支持声明不表示项目拥有对应权重或数据的再分发权。
实际使用者应按自己的模型版本、数据来源及使用方式核对条款。以下是已核对的公开参考版本，
不代表用户本地 checkpoint 已与这些版本对应：

| 资源 | 参考版本的许可声明 | 使用边界 |
| --- | --- | --- |
| [Qwen2.5-VL-3B-Instruct](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct/blob/66285546d2b821cf421d4f5eb2576359d3770cd3/LICENSE) | Qwen RESEARCH LICENSE AGREEMENT | 研究／评估用途；商业使用须另行申请许可；再分发另有协议、署名等要求 |
| [Qwen2.5-Omni-3B](https://huggingface.co/Qwen/Qwen2.5-Omni-3B/blob/f75b40e3da2003cdd6e1829b1f420ca70797c34e/LICENSE) | Qwen RESEARCH LICENSE AGREEMENT | 同上，不能按 Qwen 家族名称推定所有尺寸均为 Apache-2.0 |
| [NV-Embed-v2](https://huggingface.co/nvidia/NV-Embed-v2/blob/3fa59658547db50a1e8e3346cf057fd0c77ed6ef/README.md) | CC-BY-NC-4.0 | 模型卡明确排除商业用途；主仓 MMAU-Pro 环境示例引用此模型 |

这些模型未随主仓代码打包；研究用途限制不等于 OmniSpeed 自身代码只能用于研究。
MMMU 等数据及压缩、训练后产生的 checkpoint 应按实际来源和适用条款分别判断，
不能从 `--plan_only`、模型可以加载或测试通过推断许可成立。

## 依赖与二进制

`pyproject.toml`、`requirements/` 和 `constraints/` 声明依赖，不等于把依赖代码
全部装入 OmniSpeed wheel。发布包含依赖的环境、容器或安装包时，应核对其中实际文件。

- [zhconv 1.4.3](https://github.com/gumblex/zhconv/blob/0f066eb3df92f73714eedf36f287839e993fa922/README.md)
  的代码为 MIT，转换表另按 GPLv2+；不能将整个组件简写为 MIT。
- [FFmpeg](https://ffmpeg.org/legal.html) 的条款取决于具体构建及启用组件；版本号本身不足以确定二进制条款。
- CUDA 运行库须按对应版本的 [NVIDIA 条款](https://docs.nvidia.com/cuda/archive/12.8.0/eula/index.html)
  核对再分发范围，不能从能通过 pip 安装推断可任意打包。
- PyPI 元数据中的许可字段是核查线索，不能替代发行归档中的许可文件、嵌套组件或实际构建证据。

## 发布边界

主仓源码、OmniSpeed wheel、完整运行环境和模型／数据包是不同的分发内容。
发布前应针对实际内容处理适用的许可与声明。项目所有者已确认当前文档素材的使用权限
没有问题；此项按所有者确认记录，不再列为待决事项。实际 wheel/sdist 验证按所有者要求
暂不执行，保留未验证状态，不作为本轮完成条件。

本轮许可证核查按项目所有者要求排除三个子模块及其内部材料，因此不能据此宣称
包含这些子模块的完整发行版已通过检查。未关闭的来源与资产事项见[待办清单](../TODO.zh.md)。
