# 视频压缩支持与验证

[English](status.md) | 简体中文

更新：2026-09-10。

九个独立 `.video` variant、27 个正式 video binding、54 个精确 phase 单元均已有
真实 checkpoint 运行证据。每个基座的 `generate` 覆盖相同四个 NExT-QA MC 测试样本，
`forward` 覆盖同一个测试派生 SFT fixture、所需 optimizer steps、轻量 checkpoint
保存/重载及重载后压缩推理。最终聚合回归与独立审查记录见本页末尾。

## 当前结论


### 支持矩阵

每格的“推理／训练”分别对应独立的 `generate`／`forward` SupportUnit；不从 image
变体、其他基座或另一 phase 继承支持。

| 算法 variant | LLaVA-OneVision | Qwen2.5-VL | Qwen3-VL |
|---|---|---|---|
| `metok.video` | 推理／训练通过 | 推理／训练通过 | 推理／训练通过 |
| `prunevid.video` | 推理／训练通过 | 推理／训练通过 | 推理／训练通过 |
| `visionzip.video` | 推理／训练通过 | 推理／训练通过 | 推理／训练通过 |
| `fastvid.video` | 推理／训练通过 | 推理／训练通过 | 推理／训练通过 |
| `vqtoken.video` | 推理／训练通过 | 推理／训练通过 | 推理／训练通过 |
| `dytok.video` | 推理／训练通过 | 推理／训练通过 | 推理／训练通过 |
| `longvu.video` | 推理／训练通过 | 推理／训练通过 | 推理／训练通过 |
| `llamavid.video` | 推理／训练通过 | 推理／训练通过 | 推理／训练通过 |
| `dycoke.video` | 推理／训练通过 | 推理／训练通过 | 推理／训练通过 |

各方法、基座和阶段的证据类型、通过状态及日期记录在
[`omnispeed/compressors/video/evidence.py`](../../../omnispeed/compressors/video/evidence.py)。
原始运行报告不随公开版分发。


### 唯一推荐配置

配置真值是 [`config.py`](../../../omnispeed/compressors/video/config.py)
中的 `CANONICAL_VIDEO_CONFIGS`。空 `config: {}` 会解析成下列完整配置；不同值、
未知字段及非 canonical ablation 不继承这里的支持声明。

| variant | 冻结配置与定义性阶段 |
|---|---|
| METok | `segmentation_method=similarity,num_segments=4,keyframe_method=similarity,keyframe_ratio=0.4,top_k_events=3,distinguish_important_events=true,s1_important=2,s2_important=4,s1_normal=4,s2_normal=8,pool_mode=bilinear,non_keyframe_method=adaptive_pool,keyframe_pool_enable=false,inside_compression=true,pruning_layers=[3,10,19],ratio=0.76`；事件/关键帧池化与三次 decoder pruning。 |
| PruneVid | `tau=0.8,cluster_ratio=0.5,temporal_ratio=0.25,k=7,min_tokens_for_cluster=14,enable_vtp=true,vtp_selected_layer=10,vtp_alpha=0.4`；时间聚类、静态/动态空间压缩与 VTP。 |
| VisionZip | `dominant_num=126,contextual_num=21,attn_layer=-2,hidden_state_layer=-2`；逐时间切片的 dominant selection 与 contextual merge。 |
| FastVID | `retention_ratio=0.10,dyseg_c=8,dyseg_tau=0.9,stprune_d=0.4,dtm_p=4,dtm_beta=0.6`；DySeg、STPrune、DTM。 |
| VQToken | `num_clusters=32,adaptive=false,use_cross_attention=false`；全视频固定 K 聚类。 |
| DyToK | `mode=dynamic,base_compressor=visionzip,base_config={dominant_num:126,contextual_num:21,attn_layer:-2,hidden_state_layer:-2},llm_config={target_layers:[16,17,18,19,20,21,22,23]},upper_limit=196`；独立检测模型注意力与固定总量的动态 VisionZip 分配。 |
| LongVU | `window_size=16,threshold=0.83,max_frames=400,min_frames=1,dino_interp_size=576,vision_hidden_size=1024,query_num=144,connector_depth=3`；冻结 DINOv2 时间选择与可训练 SVA 融合。 |
| LLaMA-VID | `num_query=32,bert_type=qformer,compress_type=mean`；本地 BERT QFormer 文本条件 context token 与 mean-content token，每时间单元输出两个 token。 |
| DyCoKe | `merging_ratio=0.7,decoder_prune_layer=3,kv_drop_ratio=0.8,attention_similarity_threshold=0.9`；TTM 与生成阶段的视觉 KV view pruning。 |

DyCoKe 的生成阶段已验证：层 2 的完整 KV attention 决定视觉子集，层 3 及后续层使用
该稀疏 KV view；相似度达到阈值时复用视觉选择。物理 `DynamicCache` 继续保留完整、
只追加的 K/V，所有非视觉 token（包括新生成 token 和 LLaVA newline）保持可见。
这是对 attention 所用 KV view 的压缩，**不声明物理 KV 存储显存下降**。


### 证据的维护边界

`omnispeed/compressors/video/evidence.py` 逐项列出 54 个支持单元的证据类别、
通过状态和记录日期；registry 不复制历史 token 数、梯度、训练损失或检查次数。
安装包中的 Python 模块即可恢复精确支持状态，不需要外部报告文件。
删除某个单元的证据记录会使该单元恢复 declared；缺少必要证据时不能声明 active 或训练已验证。
这些证据状态不作为研究运行门禁；执行仍需满足实际模型、phase、配置和布局约束。
测试保留精确身份、证据类型与状态推导校验，算法数值和基座布局测试继续独立执行。

## 不应外推的能力

本迁移不复现论文质量或效率，不运行完整 NExT-QA，不声明收敛、benchmark 提升或
无损压缩。只支持这里的 canonical 配置、batch=1、单样本单视频，不覆盖音视频联合压缩、
多视频、长期训练及其他 ablation。现有 image/text 和 ImageLLM 支持单元保持独立。

## 关键证据

### 基座与本地资源

验证 checkpoint 为 LLaVA-OneVision Qwen2 0.5B、Qwen2.5-VL 3B Instruct、
Qwen3-VL 2B Instruct。原验证使用
PyTorch 2.8.0+cu128、Transformers 4.57.3。

| 本地辅助资源 | 用途与所有权 |
|---|---|
| SigLIP SO400M patch14 384 | LLaVA 原生 vision tower；METok 的文本/跨基座图像信号及 DyToK detector。冻结辅助资源不进入 trainable compressor checkpoint。 |
| DINOv2 Giant | LongVU 的冻结外部 encoder；provider metadata 键 `longvu_dino_path`。 |
| BERT Base Uncased | LLaMA-VID QFormer 初始化；metadata 键 `llamavid_bert_path`。左截断 256，加入 `[DEC]`，不把 assistant target 用作条件。 |
| LLaVA-OneVision 0.5B detection model | DyToK 的冻结独立 detector，读取 decoder 层 16–23 的视觉注意力。 |

DINOv2 Giant 与 BERT 的原验证版本为：
`AI-ModelScope/dinov2-giant@0c788bb0964e17e4d3a68871e50057c997d3978c`、
`AI-ModelScope/bert-base-uncased@e36409b0e76ac5ebd555fdd3938f523ba67c7c23`。
验证使用本地路径和 `local_files_only=true`。
LongVU/LLaMA-VID 不依赖或声称具有方法专用训练权重。

这里是功能迁移，不是逐层架构复刻：LLaMA-VID provider 复用标准 BERT embeddings
和 encoder FFN，并添加隔层 query-only 视觉 cross-attention；没有复刻参考实现中
独立的 query FFN 和去除 token-type embeddings 的结构。文本条件 context 与
mean-content 两个定义性输出阶段均已实现并验证。

LLaVA 保留原生 32 帧拼接与结构 newline。Qwen2.5 保留原始 `video_grid_thw`、
时间间隔及稀疏 MRoPE；Qwen3 同步 MRoPE、三个 DeepStack 分支与
`visual_pos_masks`。不把不规则压缩结果伪装成新的密集 grid。

固定验证中 Qwen 视频均为 1 FPS：通常 `max_pixels=128*(2*patch_size)^2`；
LongVU 为支持 12×12 SVA query raster，使用
`min_pixels=256*(2*patch_size)^2,max_pixels=320*(2*patch_size)^2`。
每个压缩运行与其 baseline 使用相同预处理。该输入尺寸差异不是算法 ablation，
也不构成跨算法效率比较。

### 最小训练与保存/重载

固定推理 doc IDs 是 `3849/442/28/205`。训练 fixture 只由测试 doc `442`
（video `3064389881`、答案 `D`）派生，所有单元都使用相同问题、选项和 target，
batch=1。这是代码正确性检查，不能视为训练集或 benchmark 结果。

历史证据中，DyCoKe、LongVU、LLaMA-VID 单元采用三步，其余单元采用五步。
每步要求实际压缩、有限 loss、backward、非零梯度和参数更新；
最后一步保存，重新加载原始基座和轻量 checkpoint 后再做压缩 forward。
轻量 checkpoint 不包含 optimizer、scheduler 或 RNG 状态，不能作为完整 Trainer
resume 的证据；Swift 恢复由独立的真实 Trainer 验证承担。

训练自由的算法仅更新基座 final norm；LongVU/LLaMA-VID 还训练完整 provider-owned
压缩模块，分别验证 89/268 个参数张量的非零梯度和更新。外部 DINO、detector、
辅助 SigLIP 保持冻结。LongVU/LLaMA-VID 保存已有 final-norm 轻量路径，以及通过
`compression_state_dict`／`load_compression_state_dict` 严格保存重载的
`compression_model.safetensors`；没有把完整基座或冻结外部 encoder 打包进去。

### 历史验证记录

2026-09-07 的迁移审查以 `7e40131` 为候选，`c0d2dbc` 修复 DyCoKe 对非视频批量
请求的隔离问题，受影响部分复查通过。该版本的服务器 unit/contract 结果为
`1842 passed, 1 skipped`，本地为 `1465 passed, 223 skipped`；跳过不计为通过。
收口时 54 个支持单元对应的原始运行报告均已核对；公开版保留证据类型、通过状态和日期。
这些是历史验证结论，不是当前提交的全量回归结果。
