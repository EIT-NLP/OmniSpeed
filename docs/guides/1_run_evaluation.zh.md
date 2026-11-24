# 运行评测

[English](1_run_evaluation.md) | 简体中文

本文说明如何通过 lmms-eval 运行 baseline 或 compressed 评测，并检查结果与 Manifest。

`omnispeed eval` 负责解析平台配置、激活可选压缩 runtime、构造 lmms-eval 原生启动
参数、收集指标并写入 Manifest。dataset、split、prompt、generation 和 metric 的
任务语义由固定版本的 lmms-eval task YAML 拥有；Qwen RefCOCO REC 路径另应用下述显式
坐标评分协议，比较历史结果时须记录其版本。

开始前按[安装指南](installation.zh.md)准备环境，并从仓库根目录执行命令。
模型路径应指向已下载且与配方匹配的 checkpoint；数据准备见下文。

## 1. 最小评测

从仓库根目录运行 Qwen2.5-VL 在 MMMU 验证集上的单样本 baseline。首次运行需下载或缓存 `lmms-lab/MMMU` 数据集：

```bash
QWEN25_VL_MODEL_PATH=/absolute/path/to/Qwen2.5-VL-3B-Instruct \
omnispeed eval \
  --config configs/eval/lmms_eval/qwen25_vl_14bench.yaml \
  --tasks mmmu_val \
  --device cuda:0 --sample_limit 1
```

`--tasks mmmu_val` 覆盖配置中的默认任务列表；去掉 `--sample_limit 1` 后评估完整验证集。

先查看启动计划时添加 `--plan_only`。计划通过后仍需执行真实命令，才能证明模型、
数据、平台 bridge 和 lmms-eval 请求链路可用。

## 2. 完整流程

### 选择配置

- 教学 baseline：`examples/eval/`；
- Qwen2.5-Omni 图像／音频评测：`configs/eval/lmms_eval/qwen25_omni_*.yaml`；
- ImageLLM forward/generate probe：同目录的 `*_imagellm_*` 配置；
- Qwen2.5-VL Bifocal：[`qwen25_vl_14bench_bifocal.yaml`](../../configs/eval/lmms_eval/qwen25_vl_14bench_bifocal.yaml)，[精确支持仍为 declared](../support/image/status.zh.md#bifocal-接入)；
- 三基座 DOP-V：[`configs/comparison/`](../../configs/comparison)，其他对比方法的 stage 见[接入说明](../support/image/comparison_methods.zh.md)。Token 评测使用 `generate`，Operation 保持 `prepare`；精确单元为 `declared`；
- 14 benchmark 入口：`scripts/eval/lmms_eval/*_14bench_1gpu.sh`。

对于 MMMU 等支持独立样本计分的任务，可先用 `--sample_limit 1` 完成最小真实运行，再取消限制执行正式评测。MME 要求同一图像的两条问答成对计分，不能使用单样本评估。`sample_limit` 改变样本数，只用于链路检查，不能把所得指标当作完整 benchmark 结果。

### Baseline 与 compressed

Baseline 使用 `compression_mode: none` 并记录 `target: baseline`；compressed 运行必须
使用有效的 compression definition，并记录 `target: compressed`。两次运行应保持：

- checkpoint、revision 与 dtype 相同；
- task、split、prompt/chat 路由相同；
- generation kwargs、seed、batch 和样本范围相同；
- lmms-eval 版本和数据环境相同；
- 只改变 compression definition 与对应输出路径。

当前 Qwen2.5-Omni 音频方法的可运行配置位于 `configs/eval/lmms_eval/`，算法边界见
[Qwen2.5-Omni 状态](../support/audio/status.zh.md)。ImageLLM 的精确 active
格子见[ImageLLM 状态](../support/image/status.zh.md)。

### 单机多卡

多卡使用 lmms-eval 数据并行，每个 worker 各加载一份模型，不是 tensor parallel：

```bash
QWEN25_OMNI_MODEL_PATH=/absolute/path/to/Qwen2.5-Omni-3B \
CUDA_VISIBLE_DEVICES=0,1 \
bash examples/eval/eval_qwen25_omni_3b_mme.sh \
  --num_processes 2 --main_process_port 29601
```

默认 launcher 为 `accelerate`，可显式选择 `torchrun`。多卡时不要固定
`--device cuda:0`，每个 worker 必须按 local rank 选择设备。

### RefCOCO 定位评分

平台的 Qwen2.5-VL / Qwen3-VL 插件为 RefCOCO、RefCOCO+、RefCOCOg 的 bbox REC
任务安装 `qwen-grounding-v2` 评分。它解析显式 bbox，并按基座确定坐标系：

- Qwen3-VL：将 0–1000 坐标归一化。
- Qwen2.5-VL：按实际处理后图像的宽高归一化；推理桥将预期尺寸与 `image_grid_thw`
  核对，不按原数据集图像尺寸或输出数值大小猜测坐标系。

结果记录 IoU、ACC@0.1/0.3/0.5/0.7/0.9 和 Center_ACC。无法解析或几何无效的框不作为
有效预测；非 REC 任务沿用原任务评分。实现不修改共享 lmms-eval 子模块源码。
Baseline、compressed 与历史结果比较时，应统一此协议和 processor 的像素边界；
坐标评分修复引起的分数变化不代表模型质量提升。
源码与 CPU 测试见[评分实现](../../omnispeed/integrations/lmms_eval/grounding.py)和
[协议测试](../../tests/unit/test_grounding.py)，不据此宣称完整 benchmark 已重跑。

### 音频评测入口

任务、数据下载与音频准备见 lmms-eval 的[音频数据指南](../../third_party/frameworks/lmms-eval/docs/omnispeed_audio_data.zh.md)；
提示词和评分区别由各任务 README 维护。主仓 YAML 选择任务，平台脚本负责启动。

在 OmniSpeed 根目录复制一次环境模板，填写本机数据根目录及所需裁判模型路径：

```bash
cp configs/evaluation.env.example .env
# 编辑 .env 后，在每个评测 shell 或作业脚本中加载：
source .env

MODEL_PATH=/absolute/path/to/Qwen2.5-Omni-7B \
OUTPUT_DIR=/absolute/path/to/new-empty-output \
bash scripts/eval/lmms_eval/qwen25_omni_1gpu_aud.sh
```

`.env` 被 Git 忽略，不会自动加载；每台机器单独维护，不提交个人路径。
默认任务由 `configs/eval/lmms_eval/qwen25_omni_aud.yaml` 决定，可追加 `--tasks` 选择子集。
两卡脚本不读取 `OUTPUT_DIR` 环境变量，而是通过 `"$@"` 转发 `--output_dir` 参数：

```bash
MODEL_PATH=/absolute/path/to/Qwen2.5-Omni-7B \
bash scripts/eval/lmms_eval/qwen25_omni_2gpu_aud.sh \
  --output_dir /absolute/path/to/new-empty-output \
  --plan_only
```

先用 `--plan_only` 查看计划，正式运行时移除该参数；计划通过不表示数据、模型或评分
已验证。每次正式运行使用新的输出目录。

## 3. 输出与验收

一次通过的评测至少应产生：

- lmms-eval 原生结果和必要的 sample log；
- 平台 `manifest.json`；
- baseline 或 compressed `MetricRecord`；
- checkpoint、task、effective plugin spec 与依赖版本记录；
- compressed 运行中的 stage identity、runtime metadata 和适用 invariant。

Manifest 存在但没有有限数值指标，不算正式评测完成。进程退出成功但 compression
没有实际触发，也不能作为压缩结果。

## 4. 能力边界

- `--plan_only` 不证明模型加载或指标正确；
- 单样本 smoke 不证明 benchmark 质量；
- 多卡只扩大数据吞吐，不解决单卡模型显存不足；
- 本地音频数据和裁判模型路径通过[环境变量](#音频评测入口)配置，不把个人路径写入共享 task YAML；
- 失败重跑使用新的输出目录，避免把部分结果和新运行混合。

需要新增 task 时阅读[开发评测任务](2_dev_evaluation_task.zh.md)。
