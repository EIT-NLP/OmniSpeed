# 模型与压缩方法支持总表

[English](README.md) | 简体中文

本表汇总当前仓库已接入的压缩方法，按模态展示压缩阶段、压缩动作与支持模型。
核对日期：2026-11-24；代码基线：`wh/dev-hpc@134bb9e`。

## 基座与模态入口

本表区分压缩路径；原生模型能接受某种输入，不代表该路径已有压缩或训练证据。

| 基座 | 图像压缩 | 音频压缩 | 视频压缩 |
| --- | --- | --- | --- |
| Qwen2.5-VL | [图像状态](image/status.zh.md) | 不在本表范围 | [视频状态](video/status.zh.md) |
| Qwen3-VL | [图像状态](image/status.zh.md) | 不在本表范围 | [视频状态](video/status.zh.md) |
| LLaVA-OneVision | [图像状态](image/status.zh.md) | 不在本表范围 | [视频状态](video/status.zh.md) |
| Qwen2.5-Omni | 原生图像基线见[Omni 验证记录](audio/status.zh.md)；不继承 ImageLLM 压缩矩阵 | [音频与 Omni 状态](audio/status.zh.md) | 不由图像/音频结果推导 |

## 阅读说明

- **已接入**表示注册了对应 Binding 和可调用的执行器；不等于真实模型、完整训练、质量或速度均已验证。配置和验证范围见文末详细文档。
- **压缩阶段**按当前实现的作用位置归为 Encoder、Projector、LLM 或跨阶段组合；辅助校准不计为压缩阶段。
- **压缩动作**沿用本项目分类：`Prune` 包含 Token 剪枝与合并；`Skip` 包含计算跳过和层、头、通道剪枝；`Replace` 为轻量模块替换；`Quant` 为量化（当前暂无已接入条目）。
- 方法名链接指向论文或对应实现说明；`（OmniSpeed）` 标记本项目自有实现。
- **图像三基座**指 Qwen2.5-VL、Qwen3-VL、LLaVA-OneVision；缺少的基座不由其他基座的结果推导。
- 数量按“方法 × 模态”统计：同一方法跨模态分别计数；AdaLLaVA-L/H 及其别名合为一项，CDPruner/DPPruner 分别列出。

## 数量概览

| 模态 | Token | Operation | 合计 |
| --- | ---: | ---: | ---: |
| 图像 | 33 | 11 | 44 |
| 音频 | 13 | 1（已有结构剪枝，对外待发布） | 14 |
| 视频 | 9 | 0（对外待发布） | 9 |
| 合计 | 55 | 12 | 67 |

统计范围仅限本分支已有实现，不统计尚未发布到本分支的内容，包括其他分支独有实现和规划方法。量化、3D 压缩和新的联合音视频方法不计入上述数量。
音频结构层剪枝已在本分支实现，因此计入；“对外待发布”指其对外发布状态。

### 对比方法数量

新增图像对比实现共 **14 组、17 个 algorithm ID、51 个三基座 binding**。
CDPruner/DPPruner 合为一组；AdaLLaVA-L/H 和 `adallava` 别名合为一组。
这与上表按“方法 × 模态”汇总的口径不同。具体实现、配置和验证边界见
[对比方法接入](image/comparison_methods.zh.md)。

## 图像

| 方法 | 压缩阶段 | 压缩动作 | 支持模型 |
| --- | --- | --- | --- |
| [ToMe](https://mlanthology.org/iclr/2023/bolya2023iclr-token/) | Encoder / Projector | Prune | 图像三基座 |
| [SAINT](https://arxiv.org/abs/2503.11549) | Qwen2.5-VL：Encoder；其余：Projector | Prune | 图像三基座 |
| [AIM](https://openaccess.thecvf.com/content/ICCV2025/html/Zhong_AIM_Adaptive_Inference_of_Multi-Modal_LLMs_via_Token_Merging_and_ICCV_2025_paper.html) | Projector | Prune | 图像三基座 |
| [PACT](https://openaccess.thecvf.com/content/CVPR2025/html/Dhouib_PACT_Pruning_and_Clustering-Based_Token_Reduction_for_Faster_Visual_Language_CVPR_2025_paper.html) | LLM | Prune | 图像三基座 |
| [VisionZip](https://openaccess.thecvf.com/content/CVPR2025/html/Yang_VisionZip_Longer_is_Better_but_Not_Necessary_in_Vision_Language_CVPR_2025_paper.html) | Projector | Prune | 图像三基座 |
| [PyramidDrop](https://arxiv.org/abs/2410.17247) | LLM | Prune | 图像三基座 |
| [DivPrune](https://openaccess.thecvf.com/content/CVPR2025/html/Alvar_DivPrune_Diversity-based_Visual_Token_Pruning_for_Large_Multimodal_Models_CVPR_2025_paper.html) | Projector | Prune | 图像三基座 |
| [MMTok](https://proceedings.iclr.cc/paper_files/paper/2026/hash/4f8745c0ca5c951a92844ad7668cfca5-Abstract-Conference.html) | Projector | Prune | 图像三基座 |
| [VisPruner](https://openaccess.thecvf.com/content/ICCV2025/html/Zhang_Beyond_Text-Visual_Attention_Exploiting_Visual_Cues_for_Effective_Token_Pruning_ICCV_2025_paper.html) | Projector | Prune | 图像三基座 |
| [ZOO-Prune](https://openaccess.thecvf.com/content/CVPR2026/html/Kim_ZOO-Prune_Training-Free_Token_Pruning_via_Zeroth-Order_Gradient_Estimation_in_Vision-Language_Models_CVPR_2026_paper.html) | Projector | Prune | 图像三基座 |
| [FastV](https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/6290_ECCV_2024_paper.php) | LLM | Prune | 图像三基座 |
| [SGL](https://arxiv.org/abs/2412.03324) | LLM | Prune | 图像三基座 |
| [DART](https://aclanthology.org/2025.emnlp-main.505/) | LLM | Prune | 图像三基座 |
| [D2Pruner](https://arxiv.org/abs/2512.19443) | LLM | Prune | 图像三基座 |
| [SparseVLM](https://proceedings.mlr.press/v267/zhang25s.html) | LLM | Prune | 图像三基座 |
| [FinePruner](https://doi.org/10.1109/TIP.2026.3687073) | LLM | Prune | 图像三基座 |
| [BTP](https://proceedings.neurips.cc/paper_files/paper/2025/hash/5aab3631d0d3131281fb88265db69480-Abstract-Conference.html) | LLM | Prune | 图像三基座 |
| [HalfV](https://arxiv.org/abs/2604.16462) | LLM | Prune | 图像三基座 |
| [TransPrune](https://openaccess.thecvf.com/content/CVPR2026/html/Li_TransPrune_Token_Transition_Pruning_for_Efficient_Large_Vision-Language_Model_CVPR_2026_paper.html) | LLM | Prune | 图像三基座 |
| [Nüwa](https://proceedings.iclr.cc/paper_files/paper/2026/hash/a46156bd3579c3b268108ea6aca71d13-Abstract-Conference.html) | Projector / LLM | Prune | 图像三基座 |
| [RESTORE](https://proceedings.mlr.press/v306/cho26b.html) | Projector | Prune | 图像三基座 |
| [PruMerge](https://openaccess.thecvf.com/content/ICCV2025/html/Shang_LLaVA-PruMerge_Adaptive_Token_Reduction_for_Efficient_Large_Multimodal_Models_ICCV_2025_paper.html) | Projector | Prune | 图像三基座 |
| [GAP](https://arxiv.org/abs/2506.21873) | Projector | Prune | 图像三基座 |
| [FEATHER](https://openaccess.thecvf.com/content/ICCV2025/html/Endo_Feather_the_Throttle_Revisiting_Visual_Token_Pruning_for_Vision-Language_Model_ICCV_2025_paper.html) | LLM | Prune | 图像三基座 |
| [IVC-Prune](https://openreview.net/forum?id=T6np2Ld3ag) | LLM | Prune | 图像三基座 |
| [Bifocal](https://arxiv.org/abs/2610.18399) | Projector | Prune | Qwen2.5-VL |
| [CDPruner](https://proceedings.neurips.cc/paper_files/paper/2025/hash/2433fec2144ccf5fea1c9c5ebdbc3924-Abstract-Conference.html) | Projector | Prune | 图像三基座 |
| [DPPruner](https://proceedings.neurips.cc/paper_files/paper/2025/hash/2433fec2144ccf5fea1c9c5ebdbc3924-Abstract-Conference.html) | Projector | Prune | 图像三基座 |
| [EADP](https://arxiv.org/abs/2607.02484) | Projector | Prune | 图像三基座 |
| [HiPrune](https://aclanthology.org/2026.findings-acl.162/) | Projector | Prune | 图像三基座 |
| [VLM-Pruner](https://openaccess.thecvf.com/content/CVPR2026/html/Wu_VLM-Pruner_Buffering_for_Spatial_Sparsity_in_an_Efficient_VLM_Centrifugal_CVPR_2026_paper.html) | LLM | Prune | 图像三基座 |
| [TwigVLM](https://openaccess.thecvf.com/content/ICCV2025/html/Shao_Growing_a_Twig_to_Accelerate_Large_Vision-Language_Models_ICCV_2025_paper.html) | LLM | Prune | 图像三基座 |
| [CoreMatching](https://proceedings.mlr.press/v267/wang25eb.html) | LLM | Prune | 图像三基座 |
| [MWOP Mask](https://arxiv.org/abs/2610.01434) | LLM | Skip | Qwen2.5-VL、LLaVA-OneVision |
| [DOP](https://arxiv.org/abs/2507.02909) | LLM | Skip | 图像三基座 |
| [ShortV](https://openaccess.thecvf.com/content/ICCV2025/html/Yuan_ShortV_Efficient_Multimodal_Large_Language_Models_by_Freezing_Visual_Tokens_ICCV_2025_paper.html) | LLM | Skip | 图像三基座 |
| [Skip-Vision](https://openaccess.thecvf.com/content/ICCV2025/html/Zeng_Skip-Vision_Efficient_and_Scalable_Acceleration_of_Vision-Language_Models_via_Adaptive_ICCV_2025_paper.html) | LLM | Skip | 图像三基座 |
| [RedundancyLens](https://aclanthology.org/2025.findings-acl.1233/) | LLM | Skip | 图像三基座 |
| [YOPO](https://arxiv.org/abs/2410.06169) | LLM | Skip | 图像三基座 |
| [AdaLLaVA（L / H）](https://openaccess.thecvf.com/content/ICCV2025/html/Xu_Learning_to_Inference_Adaptively_for_Multimodal_Large_Language_Models_ICCV_2025_paper.html) | LLM | Skip | 图像三基座 |
| [Short-LVLM](https://doi.org/10.1145/3746027.3755122) | LLM | Skip | 图像三基座 |
| [Structural-Pruning-LVLM](https://link.springer.com/article/10.1007/s11263-026-02865-5) | LLM | Skip | 图像三基座 |
| Attention Replacement（OmniSpeed） | LLM | Replace | Qwen2.5-VL、Qwen3-VL |
| FFN Replacement（OmniSpeed） | LLM | Replace | Qwen2.5-VL、Qwen3-VL |

图像范围说明：

- ToMe 包含 Encoder 合并和输出 compact；RESTORE 的 LLM 接入用于校准，不能据此声称 LLM Token 压缩。
- AIM、SAINT、HalfV 等存在论文覆盖差异；D2Pruner 需要外部 calibrated prior，具体限制见文末图像文档。
- 新增 comparison 方法限定单张静态图像、batch 1、原生稠密模型 eager/SDPA，并有 stage 互斥限制。
- MWOP Mask 同时覆盖 image/text 遮罩；Replacement 的图像分支覆盖两个 Qwen 基座，共享 image/text 路径仅覆盖 Qwen3-VL。共享替换见[接口说明](../platform/interface_spec.zh.md#46-operationaction)。

## 音频

| 方法 | 压缩阶段 | 压缩动作 | 支持模型 |
| --- | --- | --- | --- |
| [A-ToMe](https://www.isca-archive.org/interspeech_2023/li23i_interspeech.html) | Encoder | Prune | Qwen2.5-Omni |
| [Encoder Attention Top-K](https://arxiv.org/abs/2504.01690v2) | Encoder | Prune | Qwen2.5-Omni |
| [Progressive Attention Pruning](https://doi.org/10.1109/ICME57554.2024.10688073) | Encoder | Prune | Qwen2.5-Omni |
| [Segmentwise Top-K](https://arxiv.org/abs/2511.14293) | Projector | Prune | Qwen2.5-Omni |
| [LTBM](https://arxiv.org/abs/2605.25179) | Projector | Prune | Qwen2.5-Omni |
| [SA-MAP](https://www.preprints.org/manuscript/202606.0741/v1) | Projector | Prune | Qwen2.5-Omni |
| [FastSLM HTA](https://arxiv.org/abs/2601.06199v3) | Projector | Prune | Qwen2.5-Omni |
| [UniAvg](https://arxiv.org/html/2511.20973v1) | Projector | Prune | Qwen2.5-Omni |
| [UniSamp](https://arxiv.org/html/2511.20973v1) | Projector | Prune | Qwen2.5-Omni |
| [UnSeg](https://arxiv.org/html/2511.20973v1) | Projector | Prune | Qwen2.5-Omni |
| Audio-Pyramid（OmniSpeed） | LLM | Prune | Qwen2.5-Omni |
| [FastAdaSP](https://aclanthology.org/2024.emnlp-industry.33/) | LLM | Prune | Qwen2.5-Omni |
| [HeadRouter](https://arxiv.org/abs/2604.23717) | LLM | Prune | Qwen2.5-Omni |
| [结构层剪枝（对外待发布）](../reference/audio_methods_contract.zh.md#p8) | LLM | Skip | Qwen2.5-Omni |

音频方法作用于 Qwen2.5-Omni 的相应音频路径；不代表 Talker 训练或任意音视频组合。
结构层剪枝的 algorithm ID 为 `structured_llm_layer_pruning`，实现 SPADE 的给定层号后删层子集，不含自动选层和蒸馏，也不等同于音频 MWOP；主页 Audio Operation 仍标为“待发布”。

## 视频

| 方法 | 压缩阶段 | 压缩动作 | 支持模型 |
| --- | --- | --- | --- |
| [METok](https://aclanthology.org/2025.emnlp-main.954/) | Projector / LLM | Prune | 上述三基座的视频路径 |
| [PruneVid](https://arxiv.org/abs/2412.16117) | Projector / LLM | Prune | 上述三基座的视频路径 |
| [VisionZip](https://openaccess.thecvf.com/content/CVPR2025/html/Yang_VisionZip_Longer_is_Better_but_Not_Necessary_in_Vision_Language_CVPR_2025_paper.html) | Projector | Prune | 上述三基座的视频路径 |
| [FastVID](https://proceedings.neurips.cc/paper_files/paper/2025/hash/b2e63e36c57e153b9015fece2352a9f9-Abstract-Conference.html) | Projector | Prune | 上述三基座的视频路径 |
| [VQToken](https://proceedings.neurips.cc/paper_files/paper/2025/hash/2f4d6f8e0f4f543db12260696b2a3551-Abstract-Conference.html) | Projector | Prune | 上述三基座的视频路径 |
| [DyToK](https://proceedings.neurips.cc/paper_files/paper/2025/hash/e618beb9449d00eb87496f25ad404e46-Abstract-Conference.html) | Projector / LLM | Prune | 上述三基座的视频路径 |
| [LongVU](https://proceedings.mlr.press/v267/shen25j.html) | Projector | Prune | 上述三基座的视频路径 |
| [LLaMA-VID](https://arxiv.org/abs/2311.17043) | Projector | Prune | 上述三基座的视频路径 |
| [DyCoKe](https://openaccess.thecvf.com/content/CVPR2025/html/Tao_DyCoke_Dynamic_Compression_of_Tokens_for_Fast_Video_Large_Language_CVPR_2025_paper.html) | Projector / LLM | Prune | 上述三基座的视频路径 |

视频方法使用独立 `.video` variant；模型、执行阶段、辅助模型和固定配置限制见文末视频文档。
DyCoKe 的 KV view 压缩不等于物理 KV cache 显存下降。当前没有独立视频 Operation 方法，主页仍标“待发布”。

## 详细文档

- **图像**：[实现与限制](image/status.zh.md)、[对比方法](image/comparison_methods.zh.md)、[MWOP Mask](image/mwop_fixed_mask.zh.md)、[Attention / FFN 替换](image/modality_split.zh.md)。
- **音频**：[状态与基线](audio/status.zh.md)、[基础方法与 Audio-Pyramid](../reference/audio_methods_contract.zh.md)、[UniAvg / UniSamp / UnSeg](audio/candidate_methods.zh.md)、[FastSLM HTA](audio/fastslm_hta.zh.md)、[FastAdaSP](audio/fastadasp.zh.md)、[HeadRouter](audio/headrouter.zh.md)、[结构层剪枝](../reference/audio_methods_contract.zh.md#p8)。
- **视频**：[实现与限制](video/status.zh.md)。

## 查询实现与证据

论文位置、执行机制和验证证据分别回答不同的问题：

| 问题 | 查看哪里 | 能得出的结论 |
| --- | --- | --- |
| 论文在哪里减少 Token 或计算？ | 下方论文位置分类与论文说明 | 算法的原始语义；不表示当前基座已经实现 |
| 当前配置是否有执行路径？ | `discover` 的 `executor_available`、`--details` 的 `targets` / `required_handles`，以及真实任务的 `--plan_only` | 存在执行器且静态配置满足契约；模型运行仍需实际验证 |
| 已经验证到什么程度？ | 精确 Binding/模态/phase 的 `validation`，来源见 `--details` | 已登记的通过 / 失败检查；未登记不代表失败 |

```bash
omnispeed discover --backbone qwen25_omni --modality audio --phase forward
omnispeed discover --backbone qwen25_vl --modality image --phase generate
omnispeed discover --backbone qwen3_vl --modality video --phase generate
omnispeed discover --backbone qwen25_omni --method operation_compression --phase prepare
```

结果由注册的 Algorithm/Variant/Binding 和 `SupportUnit` 投影生成；本文不再手工复制
Active 数量、phase 清单或完整支持矩阵。可按 `--name`、`--variant` 和 `--binding`
缩小范围；研究模块使用与运行配置相同的 `--extension package.module:register`。
Python 入口为 `omnispeed.experiment_tools.discover_capabilities()`。

默认查询显示实现与 `validation`：`passed` / `failed` / `not_recorded` 分别表示登记的
通过 / 失败 / 暂无记录，`passed_and_failed` 表示同时存在两种记录。空 `validation`
表示该 binding 没有登记精确支持单元。有测试文件不等于通过，未登记不等于失败。
`--details` 或 Python API 保留完整 `support`；`evidence` 提供历史记录来源。
`missing_evidence` 是内部状态升级所缺的通过记录，不是测试失败清单；
`inference_active`、`train_step_verified` 与 `train_verified` 各自表示相应证据，不能互相替代。
没有 SupportUnit 的研究 Binding 仍可被发现，详细视图的 `support` 为空；缺少证据本身不阻止合法研究运行。
未实现的机制、未知配置、模型结构不满足或真实执行冲突仍会拒绝。

一次实验中改变位置、层号、自定义规则或组合方式，会改变历史证据的适用范围。
可执行不代表新位置已获得标准配方的质量、训练或效率结论；多个单方法证据也不能证明组合。

## Operation 与尚未实现的机制

Qwen2.5-Omni 的结构层剪枝和 Qwen3-VL 的 Attention/FFN replacement 都在 `prepare`
阶段改写模型，随后才安装依赖实际层结构的动态压缩。Qwen3-VL replacement 已通过
`compressors/operation_registry.py` 注册 Algorithm、Variant 和 `prepare` Binding，
与 Token 方法共用定义解析和 Session 安装路径。其 capability 声明为 `active`，新注册的
精确 text/image `prepare` SupportUnit 仍为 `declared`，不继承 Token 方法的支持证据。
上述 `.shared_llm` replacement 在 session 结束时恢复原模块，重新加载原始 checkpoint 后需要重新应用配置。

两插件另有 `.image_llm` variant，在 Qwen2.5-VL / Qwen3-VL 上以 `modalities: [image]`
选择图像分支替换，由公共 pipeline 联合编译为物理分模态执行；不能直接调用单个 image
binding 的 executor 来绕过联合编译。原生文本分支与图像分支各自执行，在选中的 Attention
层排除跨模态边，未选择的层仍按原模型执行。精确 `prepare` SupportUnit 仍为 `declared`。
配置、CPU 测试范围与完整模型/分支状态保存恢复见[分模态说明](image/modality_split.zh.md)。
共享模块重建与分模态 sidecar 恢复是不同路径，不互相代替。

MWOP 的 Mask 形式以 `fixed_mask.image_text` 接入 `prepare` Operation，绑定 LLaVA-OneVision
与 Qwen2.5-VL；执行稠密头/路径/FFN 遮罩，精确单元为 `declared`。`fixed_mask` 是该实现
的代码标识。有限组合及验证范围见[MWOP Mask](image/mwop_fixed_mask.zh.md)，不与分模态替换任意叠加。

```bash
omnispeed discover --name qwen3_vl_attention_replacement
omnispeed discover --backbone qwen25_vl --variant qwen3_vl_attention_replacement.image_llm --phase prepare
omnispeed discover --name fixed_mask --phase prepare
```

上述 Qwen3-VL 方法出现在结果的 `items` 中，可按 backbone、modality 和 `prepare`
phase 查询实际执行器及精确支持证据。`catalog_only` 仅列出尚未进入压缩 Algorithm
注册表的 catalog 条目，不补造 variant、phase 或 SupportUnit；使用精确模态或 phase
过滤器时不会返回这类条目。

Operation 枚举、量化配置或 KV 相关术语的存在不等于实现。是否可执行必须有对应机制与
基座契约；非 identity replacement 也不自动带来质量或效率收益。

## 使用入口

- 配置、运行和比较实验：[运行压缩实验](../guides/1_run_compression_experiment.zh.md)
- 公共 stage 字段：[配置参考](../reference/config.zh.md#compression-stage)
- 新方法与规则接入：[开发压缩方法](../guides/2_dev_compression_method.zh.md)
