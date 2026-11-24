# 运行示例与产物说明

[English](1_runtime_examples.md) | 简体中文

本文收录主页快速开始的详细说明、更多命令与项目结构。所有命令从仓库根目录执行。首次使用可先阅读[主页快速使用](../../README.zh.md#-快速使用)。

## 环境安装

发布环境使用 **Linux x86_64、Python 3.11、PyTorch 2.8 / CUDA 12.8**，同时安装
与当前框架兼容的 llmcompressor 0.9.0.5 和 compressed-tensors 0.13.0。
先准备 Conda，然后在包含 submodule 的 checkout 中执行：

```bash
git clone --recurse-submodules https://github.com/EIT-NLP/OmniSpeed.git
cd OmniSpeed
bash scripts/setup/install.sh OmniSpeed
conda activate OmniSpeed
```

安装入口会检查依赖、媒体解码、压缩工具，以及 lmms-eval / ms-swift 集成。
GPU 上再运行 `python scripts/diagnostics/validate_environment.py --cuda`。
完整前置条件、分步命令、集群使用方式及 Datasets 4 的变化见
[安装指南](installation.zh.md)。

## 核心流程

```text
YAML / Python config
  -> run_experiment: 配置、计划与本次运行目录
  -> eval/train integration 或 analysis 样本循环
  -> 加载模型、准备压缩并执行模型 forward/generate
  -> result.json + 原生产物 + 成功 Manifest
```

每个 backbone 由 processor、model、state builder、validator、legalizer 和 runner 组合而成。模型固定能力由 catalog/backbone 实现声明；模型与实验相关的模态参数写在本次运行的 YAML 中；外部框架只负责其原生执行边界。

## 单次图像推理

主页使用 Qwen2.5-VL-3B-Instruct 展示图像问答。完成安装后设置本地模型和图像路径：

```bash
export QWEN25_VL_MODEL_PATH=/absolute/path/to/Qwen2.5-VL-3B-Instruct
export IMAGE_PATH=/absolute/path/to/example.jpg
```

```python
from contextlib import closing
import os

from omnispeed.backbones.qwen25_vl import Qwen25VLSample
from omnispeed.config import load_config
from omnispeed.runtime import load_backbone_runtime

config = load_config("configs/eval/lmms_eval/qwen25_vl_14bench.yaml")
facade, runtime = load_backbone_runtime(config, device="cuda:0")
with closing(runtime):
    sample = Qwen25VLSample(
        sample_id="demo",
        conversation=[{"role": "user", "content": [
            {"type": "image", "image": os.environ["IMAGE_PATH"]},
            {"type": "text", "text": "Briefly describe the image."},
        ]}],
    )
    batch = facade.processor_adapter.prepare_inputs(runtime.processor, sample, phase="eval")
    state = facade.state_builder.build(batch, phase="eval")
    result = facade.runner.generate(
        runtime, state, processed_batch=batch,
        max_new_tokens=64, do_sample=False,
    )
    print(result.text.text[0])
```

- `IMAGE_PATH` 指向本地图像，processor 负责读取和预处理。
- 此处复用评估 YAML 的模型配置，不会启动 lmms-eval 或加载评测数据。该配置使用 `flash_attention_2`，模型和 processor 从本地目录读取。
- 配置中的 `pipeline.stages` 为空，因此该推理示例不启用压缩。
- `closing(runtime)` 在结束或异常时调用 `runtime.close()`，释放模型引用并卸载运行时 hook。
- 直接推理返回 `GenerationResult`，不创建实验目录或 Manifest；下文的产物约定适用于 `run_experiment()` 及其 CLI 入口。

## 图像压缩感知训练

主页的训练示例采用 Qwen2.5-VL 的 ToMe 图像编码器压缩配方，通过 ms-swift 进行一步 LoRA SFT。JSONL 文件每行包含一个样本，例如：

```json
{"messages":[{"role":"user","content":"<image>Describe the image."},{"role":"assistant","content":"A red car is parked beside a tree."}],"images":["/absolute/path/to/example.jpg"]}
```

将图像路径与回答替换为实际训练数据，保存为 `train_image.jsonl`。`<image>` 标记与 `images` 中的图像依次对应。

```bash
CUDA_VISIBLE_DEVICES=0 \
OMNISPEED_TRAIN_DATASET=/absolute/path/to/train_image.jsonl \
OMNISPEED_TRAIN_RUN_DIR=/absolute/path/to/new_training_run \
omnispeed train \
  --config configs/train/imagellm/qwen25_vl_tome_train_step.yaml \
  --max_steps 1
```

模型路径沿用上面的 `QWEN25_VL_MODEL_PATH`。该配方的 `r` 与 `output_r` 均为 1，启用图像编码器中的 ToMe 合并；LoRA 的 rank 为 4，alpha 为 8。一步示例用于运行训练流程，正式训练时按数据和资源调整参数。

主页中的评估与分析仍使用原始预训练模型，未自动加载本步骤生成的 LoRA adapter；恢复训练及评测产物的限制见[从运行恢复](1_run_compression_experiment.zh.md#从运行恢复)。

## 单次音频推理

当前 CLI 提供 `train`、`eval`、`analyze`、`discover` 和 `compare`。单次自定义输入使用 Python 的 `load_backbone_runtime()` 和模型 facade，不需要评测数据集。

完成安装并设置 `QWEN25_OMNI_MODEL_PATH` 与 `AUDIO_PATH` 后执行：

```python
from contextlib import closing
import os

from omnispeed.backbones.qwen25_omni import Qwen25OmniSample
from omnispeed.config import load_config
from omnispeed.runtime import load_backbone_runtime

config = load_config("configs/eval/lmms_eval/qwen25_omni_aud_segmentwise_topk.yaml")
facade, runtime = load_backbone_runtime(config, device="cuda:0")
with closing(runtime):
    sample = Qwen25OmniSample(
        sample_id="demo",
        conversation=[{"role": "user", "content": [
            {"type": "audio", "audio": os.environ["AUDIO_PATH"]},
            {"type": "text", "text": "Briefly describe the sound."},
        ]}],
    )
    batch = facade.processor_adapter.prepare_inputs(runtime.processor, sample, phase="eval")
    state = facade.state_builder.build(batch, phase="eval")
    result = facade.runner.generate(
        runtime, state, processed_batch=batch,
        return_audio=False, thinker_max_new_tokens=64, thinker_do_sample=False,
    )
    print(result.text.text[0])
```

- `AUDIO_PATH` 指向本地音频文件，processor 负责解码和预处理。
- 此处复用评测 YAML 中的模型配置与压缩 stage；直接调用 runtime 不会启动 lmms-eval，也不会读取 YAML 的评测任务。
- `load_backbone_runtime()` 安装配置中的压缩方法；该配方使用 25% 目标保留比例，实际 Token 数受音频分段与取整影响。
- `return_audio=False` 仅生成 Thinker 文本。`closing(runtime)` 会在结束或异常时调用 `runtime.close()` 释放模型引用并卸载运行时 hook。
- 直接推理返回 `GenerationResult`，不会自动创建实验目录或 Manifest；下面的产物约定适用于 `run_experiment()` 及其 CLI 入口。

## 最小分析示例

安装完成后，可在 MMMU 验证集（`mmmu_val`）上运行单样本、单层的 Analysis。首次运行需下载或缓存 `lmms-lab/MMMU` 数据集：

```bash
MODEL_PATH=/absolute/path/to/Qwen2.5-VL-3B-Instruct \
CUDA_VISIBLE_DEVICES=0 \
bash scripts/analysis/run_analysis_method.sh representation_dynamics --tasks mmmu_val
```

成功后应生成 analysis artifact、`AnalysisRecord` 和 `manifest.json`。脚本保留
`outputs/analysis/methods/<backbone>/<method>/<timestamp>/` 的显式输出协议。

也可以从 Python 运行同一实验核心：

```python
from omnispeed.config import load_config
from omnispeed.experiments import run_experiment

config = load_config("examples/analysis/methods/qwen25_vl_representation_dynamics.yaml")
config.backbone.model_path = "/absolute/path/to/Qwen2.5-VL-3B-Instruct"
config.analysis.tasks = ["mmmu_val"]
result = run_experiment(config, task="analyze", device="cuda:0")
print(result.to_dict())
```

`task` 也支持 `eval` 和 `train`，复用对应配方；`plan_only=True` 或 CLI 的
`--plan_only` 只返回计划、不写产物。每次调用使用配置副本与独立运行资源。
普通配置省略 `output` 时默认写入 `runs/<experiment.name>/<run_id>/`；显式
`run_dir` / `--output_dir` 是精确目录，省略 Manifest 路径时采用该目录下的
`manifest.json`。非空运行目录或已有 Manifest 会被拒绝。

正式执行前保存 `effective_config.json` 和状态为 `running` 的 `result.json`；
后者在结束时记录成功或失败，成功实验另写 Manifest。CLI 可能同时输出后端日志，
自动化读取 `result.json` 获取结构化状态与错误。Python、目录覆盖和失败处理的完整
用法见[运行压缩实验](1_run_compression_experiment.zh.md)。

## 常用运行入口

Qwen2.5-Omni 图像/音频训练：

下列训练脚本保留显式 `OUTPUT_DIR` 约定，每次实验需使用新目录。恢复训练的 checkpoint
作为输入指定，新的结果仍写入独立目录。

```bash
MODEL_PATH=/path/to/Qwen2.5-Omni-3B \
DATASET_PATH=/path/to/train_image.jsonl \
OUTPUT_DIR=/path/to/image_sft_output \
bash scripts/train/qwen2_5_omni/train_img_sft.sh

MODEL_PATH=/path/to/Qwen2.5-Omni-3B \
DATASET_PATH=/path/to/train_audio.jsonl \
OUTPUT_DIR=/path/to/audio_sft_output \
bash scripts/train/qwen2_5_omni/train_aud_sft.sh
```

Qwen2.5-Omni 音频压缩训练：

```bash
MODEL_PATH=/path/to/Qwen2.5-Omni-3B \
DATASET_PATH=/path/to/train_audio.jsonl \
OUTPUT_DIR=/path/to/segmentwise_output \
bash scripts/train/qwen2_5_omni/train_aud_sft_segmentwise_topk.sh

MODEL_PATH=/path/to/Qwen2.5-Omni-3B \
DATASET_PATH=/path/to/train_audio.jsonl \
OUTPUT_DIR=/path/to/atome_output \
bash scripts/train/qwen2_5_omni/train_aud_sft_atome.sh

# default 不启用效率或逐层调试采集；需要时显式追加：
# --profile  仅采集效率数据
# --debug    仅采集逐阶段/逐层 Token 统计
```

Qwen2.5-Omni 双卡图像／音频评测入口（依次对应下列两个脚本）：

```bash
MODEL_PATH=/path/to/checkpoint \
bash scripts/eval/lmms_eval/qwen25_omni_2gpu.sh

MODEL_PATH=/path/to/checkpoint \
bash scripts/eval/lmms_eval/qwen25_omni_2gpu_aud.sh
```

## 项目目录

```text
omnispeed/    平台核心、backbone、pipeline、analysis 与 integration
configs/      项目级完整可运行配置
scripts/      train/eval 入口、通用分析与结果后处理、环境诊断工具
examples/     最小 analysis/eval/train 与 compression definition 示例
tests/        unit、contract、integration 与 regression
docs/         当前状态、稳定设计、接口和使用指南
third_party/  固定版本的 lmms-eval、ms-swift 与可选 LLaVA-NeXT
```
