[English](README.md) | 简体中文

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/omnispeed-logo-dark.png">
    <img src="docs/assets/omnispeed-logo-light.png" alt="OmniSpeed" width="800">
  </picture>
</p>

<p align="center">
  <strong>A Unified Framework for Accelerating Multimodal Large Language Models</strong>
</p>

<p align="center">
  📖 <a href="docs/README.zh.md">Documentation</a>
  📝 <span>Technical Report (coming soon)</span>
  💬 <a href="docs/assets/community-qr.jpg">Community</a>
</p>

## 🔥 最新进展

- **[2026.11.24]** 🎉 **OmniSpeed v0.1.0 正式开源！** 我们发布了面向多模态大模型加速的统一框架，提供 Token 与 Operation 压缩的统一动作空间，贯通训练、评估、分析与推理，支持压缩方法的复用、组合与扩展。欢迎体验、反馈并参与共建！

- **框架重构进行中**：我们正在改善面向用户、开发者、研究者和 AI Agent 的使用与扩展体验。欢迎有软件架构设计经验的朋友参与讨论与共建。

<details>
<summary><strong> TODO</strong></summary>

- [ ] 发布技术报告。
- [ ] 发布 ImageLLMs 量化支持。
- [ ] 发布 3DLLMs 支持及其 Token、Operation 压缩方法。
- [ ] 扩展 OmniLLMs 的 Token 与 Operation 压缩支持。

</details>

## 🌟 关键特性

- **统一加速框架**：为多模态大模型加速提供统一框架，通过统一的配置、模型接入与执行接口，贯通训练、评估、分析与推理，支持跨模型的压缩方法复用，以及自定义压缩策略、新方法与新模型的灵活接入。
- **全模态与流式支持**：面向图像、音频、视频、3D、音视频等模态，支持多种主流多模态大模型，并将持续扩展对流式多模态大模型的支持。
- **多阶段压缩动作空间**：覆盖 Encoder、Projector 和 LLM 等阶段，提供包含 Token 与 Operation 压缩的统一动作空间，并持续拓展量化支持，支持跨阶段、跨类型的压缩组合与协同加速研究。
- **面向 Agent 的研究流程**：提供可编程的能力查询、实验规划与执行接口，以及结构化的结果和错误反馈，便于研究者与 AI Agent 开展批量实验、方法迭代和结果分析。
- **理论与实际效率**：结合 Token 数量、计算量等理论指标与延迟、吞吐量、显存占用等实测指标，评估压缩方案的实际收益，关注从理论计算缩减到硬件执行加速的差距。
- **持续算法创新**：本框架除了集成工业界与学术界的主流压缩算法，还持续自主研发更高效的压缩方法，并将陆续开源我们的算法与模型。

## 💼 技术概览

### 压缩动作空间

OmniSpeed 从**压缩阶段**与**压缩动作**两个维度组织压缩空间。

压缩阶段划分参考 综述 [From Data to Model: A Survey of the Compression Lifecycle in MLLMs](https://doi.org/10.36227/techrxiv.177220375.55495124/v1)，按压缩发生的位置覆盖 Input、Encoder、Projector 和 LLM。OmniSpeed 当前聚焦其中三个模型内部阶段：

- **Encoder**：模态编码阶段，主要涉及图像、音频等输入的特征提取与表示构建。
- **Projector**：涵盖 Encoder 之后、LLM 之前的所有部分，包括特征映射、表示对齐及相关衔接过程。
- **LLM**：语言模型处理阶段，包括 Prefill 和 Decode，主要涉及多模态信息交互、推理与生成。

在这些阶段，OmniSpeed 将压缩动作分为四类：

- **Prune**：减少参与后续计算的 Token 数量，例如只保留关键视觉 Token。
- **Skip**：按模态跳过部分计算，例如跳过视觉 Token 在部分层中的 FFN 计算。
- **Replace**：用更轻量的模块承担原模块的功能，例如用低秩 FFN 替换原 FFN。
- **Quant**：降低数值表示精度，例如将权重从 FP16 量化为 INT8。

下表按“动作 × 阶段”展示本框架支持的压缩动作空间。

<table align="center">
  <thead>
    <tr>
      <th rowspan="2" align="center" valign="middle"><div align="center">动作</div></th>
      <th colspan="3" align="center" valign="middle"><div align="center">压缩阶段</div></th>
    </tr>
    <tr>
      <th align="center" valign="middle">Encoder</th>
      <th align="center" valign="middle">Projector</th>
      <th align="center" valign="middle">LLM</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center" valign="middle"><strong>Prune</strong></td>
      <td align="left" valign="middle"><ul><li>图像 / 音频 Token 选择、合并</li><li>音频采样与池化</li></ul></td>
      <td align="left" valign="middle"><ul><li>图像 / 音频 / 视频 Token 选择、合并（包括池化或聚合）</li></ul></td>
      <td align="left" valign="middle"><ul><li>图像 / 音频 / 视频 Token 选择、合并（包括池化）</li></ul></td>
    </tr>
    <tr>
      <td align="center" valign="middle"><strong>Skip</strong></td>
      <td align="left" valign="middle"><ul><li>建设中</li></ul></td>
      <td align="center" valign="middle">—</td>
      <td align="left" valign="middle"><ul><li>深度：整层、Attn／FFN 子模块</li><li>宽度：Attn 头、FFN 通道</li><li>Attn路径分解：V2V／T2V／T2T 控制</li></ul></td>
    </tr>
    <tr>
      <td align="center" valign="middle"><strong>Replace</strong></td>
      <td align="left" valign="middle"><ul><li>建设中</li></ul></td>
      <td align="center" valign="middle">—</td>
      <td align="left" valign="middle"><ul><li>Attn → Sparse Attn</li><li>FFN → Low-rank FFN</li></ul></td>
    </tr>
    <tr>
      <td align="center" valign="middle"><strong>Quant</strong></td>
      <td align="center" valign="middle">—</td>
      <td align="center" valign="middle">—</td>
      <td align="left" valign="middle"><ul><li>待发布</li></ul></td>
    </tr>
  </tbody>
</table>

### 模型与方法支持

完整支持情况见[支持矩阵](docs/support/README.zh.md)（图像 44 项、音频 14 项、视频 9 项），下表仅展示 **Selected Work**。

<table align="center">
  <thead>
    <tr>
      <th rowspan="2" align="center" valign="middle"><div align="center">模型类别</div></th>
      <th rowspan="2" align="center" valign="middle"><div align="center">模型</div></th>
      <th colspan="4" align="center" valign="middle"><div align="center">压缩方法</div></th>
    </tr>
    <tr>
      <th align="center" valign="middle">Token 压缩</th>
      <th align="center" valign="middle">Operation 压缩</th>
      <th align="center" valign="middle">量化</th>
      <th align="center" valign="middle">其他技术</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left" valign="middle">ImageLLMs</td>
      <td align="left" valign="middle"><div><a href="https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct" title="Qwen/Qwen2.5-VL-3B-Instruct">Qwen2.5-VL</a><br>
          <a href="https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct" title="Qwen/Qwen3-VL-2B-Instruct">Qwen3-VL</a><br>
          <a href="https://huggingface.co/lmms-lab/llava-onevision-qwen2-0.5b-ov" title="lmms-lab/llava-onevision-qwen2-0.5b-ov">LLaVA-OneVision</a></div></td>
      <td align="left" valign="middle">
        <ul><li><strong>Encoder</strong>
        <div><a href="https://mlanthology.org/iclr/2023/bolya2023iclr-token/">ToMe</a></div></li></ul>
        <ul><li><strong>Projector</strong>
        <div><a href="https://openaccess.thecvf.com/content/CVPR2025/html/Alvar_DivPrune_Diversity-based_Visual_Token_Pruning_for_Large_Multimodal_Models_CVPR_2025_paper.html">DivPrune</a><br>
          <a href="https://proceedings.iclr.cc/paper_files/paper/2026/hash/4f8745c0ca5c951a92844ad7668cfca5-Abstract-Conference.html">MMTok</a><br>
          <a href="https://openaccess.thecvf.com/content/ICCV2025/html/Shang_LLaVA-PruMerge_Adaptive_Token_Reduction_for_Efficient_Large_Multimodal_Models_ICCV_2025_paper.html">PruMerge</a><br>
          <a href="https://proceedings.mlr.press/v306/cho26b.html">RESTORE</a><br>
          <a href="https://openaccess.thecvf.com/content/CVPR2025/html/Yang_VisionZip_Longer_is_Better_but_Not_Necessary_in_Vision_Language_CVPR_2025_paper.html">VisionZip</a><br>
          <a href="https://openaccess.thecvf.com/content/ICCV2025/html/Zhang_Beyond_Text-Visual_Attention_Exploiting_Visual_Cues_for_Effective_Token_Pruning_ICCV_2025_paper.html">VisPruner</a><br>
          <a href="https://openaccess.thecvf.com/content/CVPR2026/html/Kim_ZOO-Prune_Training-Free_Token_Pruning_via_Zeroth-Order_Gradient_Estimation_in_Vision-Language_CVPR_2026_paper.html">ZOO-Prune</a><br>
          <a href="https://proceedings.neurips.cc/paper_files/paper/2025/hash/2433fec2144ccf5fea1c9c5ebdbc3924-Abstract-Conference.html">CDPruner</a><br>
          <a href="https://arxiv.org/abs/2607.02484">EADP</a></div></li></ul>
        <ul><li><strong>LLM</strong>
        <div><a href="https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/10478_ECCV_2024_paper.php">FastV</a><br>
          <a href="https://openaccess.thecvf.com/content/ICCV2025/html/Endo_Feather_the_Throttle_Revisiting_Visual_Token_Pruning_for_Vision-Language_Model_ICCV_2025_paper.html">FEATHER</a><br>
          <a href="https://openaccess.thecvf.com/content/CVPR2025/html/Dhouib_PACT_Pruning_and_Clustering-Based_Token_Reduction_for_Faster_Visual_Language_CVPR_2025_paper.html">PACT</a><br>
          <a href="https://arxiv.org/abs/2410.17247">PyramidDrop</a><br>
          <a href="https://arxiv.org/abs/2412.03324">SGL</a><br>
          <a href="https://proceedings.mlr.press/v267/zhang25s.html">SparseVLM</a><br>
          <a href="https://openaccess.thecvf.com/content/CVPR2026/html/Li_TransPrune_Token_Transition_Pruning_for_Efficient_Large_Vision-Language_Model_CVPR_2026_paper.html">TransPrune</a><br>
          <a href="https://openaccess.thecvf.com/content/ICCV2025/html/Shao_Growing_a_Twig_to_Accelerate_Large_Vision-Language_Models_ICCV_2025_paper.html">TwigVLM</a></div></li></ul>
        <ul><li><strong>Projector-LLM</strong>
        <div><a href="https://proceedings.iclr.cc/paper_files/paper/2026/hash/a46156bd3579c3b268108ea6aca71d13-Abstract-Conference.html">Nüwa</a></div></li></ul>
        <ul><li>持续建设中</li></ul>
      </td>
      <td align="left" valign="middle">
        <ul><li><strong>Depth</strong>
        <div><a href="https://arxiv.org/abs/2507.02909">DOP</a><br>
          <a href="https://openaccess.thecvf.com/content/ICCV2025/html/Xu_Learning_to_Inference_Adaptively_for_Multimodal_Large_Language_Models_ICCV_2025_paper.html">AdaLLaVA-L</a><br>
          <a href="https://doi.org/10.1145/3746027.3755122">Short-LVLM</a><br>
          <a href="https://arxiv.org/abs/2410.06169">YOPO</a></div></li></ul>
        <ul><li><strong>Width</strong>
        <div><a href="https://arxiv.org/abs/2610.01434">MWOP</a><br>
          <a href="https://openaccess.thecvf.com/content/ICCV2025/html/Yuan_ShortV_Efficient_Multimodal_Large_Language_Models_by_Freezing_Visual_Tokens_ICCV_2025_paper.html">ShortV</a><br>
          <a href="https://openaccess.thecvf.com/content/ICCV2025/html/Zeng_Skip-Vision_Efficient_and_Scalable_Acceleration_of_Vision-Language_Models_via_Adaptive_ICCV_2025_paper.html">Skip-Vision</a><br>
          <a href="https://aclanthology.org/2025.findings-acl.1233/">RedundancyLens</a><br>
          <a href="https://arxiv.org/abs/2410.06169">YOPO</a><br>
          <a href="https://openaccess.thecvf.com/content/ICCV2025/html/Xu_Learning_to_Inference_Adaptively_for_Multimodal_Large_Language_Models_ICCV_2025_paper.html">AdaLLaVA-H</a><br>
          Attn Replacement<br>
          FFN Replacement</div></li></ul>
        <ul><li>持续建设中</li></ul>
      </td>
      <td align="left" valign="middle"><ul><li>待发布</li></ul></td>
      <td align="center" valign="middle">—</td>
    </tr>
    <tr>
      <td align="left" valign="middle">AudioLLMs</td>
      <td align="left" valign="middle"><div><a href="https://huggingface.co/Qwen/Qwen2.5-Omni-3B" title="Qwen/Qwen2.5-Omni-3B">Qwen2.5-Omni</a></div></td>
      <td align="left" valign="middle">
        <ul><li><strong>Encoder</strong>
        <div><a href="https://www.isca-archive.org/interspeech_2023/li23i_interspeech.html">A-ToMe</a></div></li></ul>
        <ul><li><strong>Projector</strong>
        <div><a href="https://arxiv.org/abs/2605.25179">LTBM</a><br>
          <a href="https://www.preprints.org/manuscript/202606.0741/v1">SA-MAP</a><br>
          <a href="https://arxiv.org/abs/2601.06199v3">FastSLM HTA</a><br>
          <a href="https://arxiv.org/html/2511.20973v1">UniAvg</a><br>
          <a href="https://arxiv.org/html/2511.20973v1">UniSamp</a><br>
          <a href="https://arxiv.org/html/2511.20973v1">UnSeg</a></div></li></ul>
        <ul><li><strong>Thinker LLM</strong>
        <div>Audio-Pyramid<br>
          <a href="https://aclanthology.org/2024.emnlp-industry.33/">FastAdaSP</a><br>
          <a href="https://arxiv.org/abs/2604.23717">HeadRouter</a></div></li></ul>
        <ul><li>持续建设中</li></ul>
      </td>
      <td align="left" valign="middle"><ul><li>待发布</li></ul></td>
      <td align="left" valign="middle"><ul><li>建设中</li></ul></td>
      <td align="center" valign="middle">—</td>
    </tr>
    <tr>
      <td align="left" valign="middle">VideoLLMs</td>
      <td align="left" valign="middle"><div><a href="https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct" title="Qwen/Qwen2.5-VL-3B-Instruct">Qwen2.5-VL</a><br>
          <a href="https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct" title="Qwen/Qwen3-VL-2B-Instruct">Qwen3-VL</a><br>
          <a href="https://huggingface.co/lmms-lab/llava-onevision-qwen2-0.5b-ov" title="lmms-lab/llava-onevision-qwen2-0.5b-ov">LLaVA-OneVision</a></div></td>
      <td align="left" valign="middle">
        <ul><li><strong>Projector</strong>
        <div><a href="https://openaccess.thecvf.com/content/CVPR2025/html/Yang_VisionZip_Longer_is_Better_but_Not_Necessary_in_Vision_Language_CVPR_2025_paper.html">VisionZip</a><br>
          <a href="https://proceedings.neurips.cc/paper_files/paper/2025/hash/b2e63e36c57e153b9015fece2352a9f9-Abstract-Conference.html">FastVID</a><br>
          <a href="https://proceedings.neurips.cc/paper_files/paper/2025/hash/2f4d6f8e0f4f543db12260696b2a3551-Abstract-Conference.html">VQToken</a><br>
          <a href="https://proceedings.neurips.cc/paper_files/paper/2025/hash/e618beb9449d00eb87496f25ad404e46-Abstract-Conference.html">DyToK</a><br>
          <a href="https://proceedings.mlr.press/v267/shen25j.html">LongVU</a><br>
          <a href="https://arxiv.org/abs/2311.17043">LLaMA-VID</a></div></li></ul>
        <ul><li><strong>Projector-LLM</strong>
        <div><a href="https://aclanthology.org/2025.emnlp-main.954/">METok</a><br>
          <a href="https://arxiv.org/abs/2412.16117">PruneVid</a><br>
          <a href="https://openaccess.thecvf.com/content/CVPR2025/html/Tao_DyCoke_Dynamic_Compression_of_Tokens_for_Fast_Video_Large_Language_CVPR_2025_paper.html">DyCoKe</a></div></li></ul>
        <ul><li>持续建设中</li></ul>
      </td>
      <td align="left" valign="middle"><ul><li>待发布</li></ul></td>
      <td align="left" valign="middle"><ul><li>建设中</li></ul></td>
      <td align="center" valign="middle">—</td>
    </tr>
    <tr>
      <td align="left" valign="middle">3DLLMs<br><small>（待发布）</small></td>
      <td align="left" valign="middle"><div><a href="https://huggingface.co/lmms-lab/llava-onevision-qwen2-0.5b-ov" title="lmms-lab/llava-onevision-qwen2-0.5b-ov">LLaVA-OneVision</a><br>
          <a href="https://huggingface.co/zd11024/Video3D-LLM-LLaVA-Qwen-Uniform-32" title="zd11024/Video3D-LLM-LLaVA-Qwen-Uniform-32">Video3D LLM</a></div></td>
      <td align="left" valign="middle"><ul><li>待发布</li></ul></td>
      <td align="left" valign="middle"><ul><li>待发布</li></ul></td>
      <td align="left" valign="middle"><ul><li>建设中</li></ul></td>
      <td align="center" valign="middle">—</td>
    </tr>
    <tr>
      <td align="left" valign="middle">OmniLLMs</td>
      <td align="left" valign="middle"><div><a href="https://huggingface.co/Qwen/Qwen2.5-Omni-3B" title="Qwen/Qwen2.5-Omni-3B">Qwen2.5-Omni</a></div></td>
      <td align="left" valign="middle"><ul><li>建设中</li></ul></td>
      <td align="left" valign="middle"><ul><li>建设中</li></ul></td>
      <td align="left" valign="middle"><ul><li>建设中</li></ul></td>
      <td align="center" valign="middle">—</td>
    </tr>
  </tbody>
</table>

表中汇总已接入方法；具体基座覆盖、使用限制与验证范围见[支持文档](docs/support/README.zh.md#查询实现与证据)。

## 🚀 快速使用

以下示例均从仓库根目录运行，使用 **Qwen2.5-VL-3B-Instruct**，依次展示推理、训练、评估与分析。

<details open>
<summary><strong>1. 安装</strong></summary>

准备 Linux x86_64、Conda 和 NVIDIA GPU，安装 Python 3.11 / PyTorch 2.8 / CUDA 12.8 环境，并设置本地模型路径：

```bash
git clone --recurse-submodules https://github.com/EIT-NLP/OmniSpeed.git
cd OmniSpeed
bash scripts/setup/install.sh OmniSpeed
conda activate OmniSpeed

export QWEN25_VL_MODEL_PATH=/absolute/path/to/Qwen2.5-VL-3B-Instruct
```

环境检查与其他安装选项见[安装指南](docs/guides/installation.zh.md)。

</details>

<details open>
<summary><strong>2. 推理</strong></summary>

准备一张本地图像，通过 Python 接口生成文本回答。此处使用未压缩模型。

```bash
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

输入格式、模型加载与资源释放见[单次推理说明](docs/guides/1_runtime_examples.zh.md#单次图像推理)。

</details>

<details>
<summary><strong>3. 训练</strong></summary>

使用图像问答数据，通过 **ToMe + LoRA** 完成一步压缩感知训练。准备 JSONL 数据，并为本次运行指定新的输出目录；数据格式见[图像训练示例](docs/guides/1_runtime_examples.zh.md#图像压缩感知训练)。

```bash
CUDA_VISIBLE_DEVICES=0 \
OMNISPEED_TRAIN_DATASET=/absolute/path/to/train_image.jsonl \
OMNISPEED_TRAIN_RUN_DIR=/absolute/path/to/new_training_run \
omnispeed train \
  --config configs/train/imagellm/qwen25_vl_tome_train_step.yaml \
  --max_steps 1
```

添加 `--plan_only` 可先查看启动计划。此配方默认只训练一步；可调整 `--max_steps` 和配置中的训练参数，开展更长的训练。

</details>

<details>
<summary><strong>4. 评估</strong></summary>

使用 lmms-eval 在 MMMU 验证集（`mmmu_val`）上运行单样本基线评估。首次运行需下载或缓存 `lmms-lab/MMMU` 数据集；去掉样本限制后运行完整验证集评估。

```bash
omnispeed eval \
  --config configs/eval/lmms_eval/qwen25_vl_14bench.yaml \
  --tasks mmmu_val \
  --device cuda:0 --sample_limit 1
```

该示例评估上面设置的预训练模型，未加载前一步的 LoRA 训练产物。数据准备、压缩对比与训练产物评估见[评估指南](docs/guides/1_run_evaluation.zh.md)。

</details>

<details>
<summary><strong>5. 分析</strong></summary>

在 MMMU 验证集的一个样本上，分析未压缩模型的图像与文本表示。此配方仅采集第 0 层，使用余弦相似度观察 Attention 与 FFN 前后的表示变化。

```bash
omnispeed analyze \
  --config examples/analysis/methods/qwen25_vl_representation_dynamics.yaml \
  --tasks mmmu_val \
  --checkpoint "$QWEN25_VL_MODEL_PATH" \
  --device cuda:0 --sample_limit 1
```

探针与分析配置见[分析指南](docs/guides/1_run_analysis.zh.md)。实验产物、Python API、更多运行示例与项目结构见[运行示例与产物说明](docs/guides/1_runtime_examples.zh.md)。

</details>

## 🤝 贡献

我们欢迎社区共同建设 OmniSpeed，包括接入新的多模态模型与压缩算法、优化执行效率、修复问题，以及完善文档和示例。

- **交流与讨论**：欢迎加入 [OmniSpeed 社区群](docs/assets/community-qr.jpg)，交流使用经验、讨论技术问题与研究想法。
- **反馈与建议**：通过 [Issue](https://github.com/EIT-NLP/OmniSpeed/issues) 报告问题、提出功能需求或讨论新的研究方向。
- **代码与文档贡献**：Fork 仓库并创建开发分支，完成修改和相关验证后提交 [Pull Request](https://github.com/EIT-NLP/OmniSpeed/pulls)，说明修改内容与验证结果。较大的改动建议先通过 [Issue](https://github.com/EIT-NLP/OmniSpeed/issues) 讨论。
- **模型与算法接入**：参考[模型接入](docs/guides/2_dev_backbone.zh.md)与[压缩方法开发](docs/guides/2_dev_compression_method.zh.md)指南；涉及压缩效果或性能优化时，请附上实验配置及质量与效率对比结果。
- **合作联系**：如有合作意向，请联系 [xyshen@eitech.edu.cn](mailto:xyshen@eitech.edu.cn)。

### 核心团队

**EIT-NLP Lab** and **AntGroup SCT and Inference Team**

<table>
  <tr>
    <td align="center" valign="top" width="140">
      <a href="https://scholar.google.com/citations?user=BWfPrE4AAAAJ&amp;hl=zh-CN"><img src="docs/assets/contributors/chin-gyou.svg" width="64" height="64" alt="沈晓宇的个人主页头像"></a><br>
      <a href="https://scholar.google.com/citations?user=BWfPrE4AAAAJ&amp;hl=zh-CN"><strong>沈晓宇</strong></a><br>
      (Advisor)
    </td>
    <td align="center" valign="top" width="140">
      <a href="mailto:yudian.zy@antgroup.com"><img src="docs/assets/contributors/yun-zhang.svg" width="64" height="64" alt="张云的默认头像"></a><br>
      <a href="mailto:yudian.zy@antgroup.com"><strong>张云</strong></a>
    </td>
  </tr>
</table>

<table>
  <tr>
    <td align="center" valign="top" width="140">
      <a href="https://scholar.google.com/citations?user=Ix9RD18AAAAJ&amp;hl=zh-CN"><img src="docs/assets/contributors/HarrisonWu42.svg" width="64" height="64" alt="吴浩的 GitHub 头像"></a><br>
      <a href="https://scholar.google.com/citations?user=Ix9RD18AAAAJ&amp;hl=zh-CN"><strong>吴浩</strong></a><br>
      (Project&nbsp;Leader)
    </td>
    <td align="center" valign="top" width="140">
      <a href="mailto:yanfeng.jyf@antgroup.com"><img src="docs/assets/contributors/yanfeng-jiang.svg" width="64" height="64" alt="江焰丰的默认头像"></a><br>
      <a href="mailto:yanfeng.jyf@antgroup.com"><strong>江焰丰</strong></a>
    </td>
    <td align="center" valign="top" width="140">
      <a href="https://scholar.google.com/citations?user=o8XplNkAAAAJ&amp;hl=zh-CN"><img src="docs/assets/contributors/Sophie10001b.svg" width="64" height="64" alt="胡昊哲的 GitHub 头像"></a><br>
      <a href="https://scholar.google.com/citations?user=o8XplNkAAAAJ&amp;hl=zh-CN"><strong>胡昊哲</strong></a>
    </td>
    <td align="center" valign="top" width="140">
      <a href="https://github.com/SandyCrystal"><img src="docs/assets/contributors/SandyCrystal.svg" width="64" height="64" alt="王旭东的 GitHub 头像"></a><br>
      <a href="https://github.com/SandyCrystal"><strong>王旭东</strong></a>
    </td>
    <td align="center" valign="top" width="140">
      <a href="https://github.com/Yippr"><img src="docs/assets/contributors/Yippr.svg" width="64" height="64" alt="尹培燃的 GitHub 头像"></a><br>
      <a href="https://github.com/Yippr"><strong>尹培燃</strong></a>
    </td>
  </tr>
</table>

### 社区贡献者

<table>
  <tr>
    <td align="center" valign="top" width="140">
      <a href="https://github.com/AndyDufrenseLU"><img src="docs/assets/contributors/AndyDufrenseLU.svg" width="64" height="64" alt="陆博文的 GitHub 头像"></a><br>
      <a href="https://github.com/AndyDufrenseLU"><strong>陆博文</strong></a>
    </td>
    <td align="center" valign="top" width="140">
      <a href="https://github.com/keys2023190905023"><img src="docs/assets/contributors/keys2023190905023.svg" width="64" height="64" alt="刘倡言的 GitHub 头像"></a><br>
      <a href="https://github.com/keys2023190905023"><strong>刘倡言</strong></a>
    </td>
    <td align="center" valign="top" width="140">
      <a href="https://github.com/ZFYXXX"><img src="docs/assets/contributors/ZFYXXX.svg" width="64" height="64" alt="周峰宇的 GitHub 头像"></a><br>
      <a href="https://github.com/ZFYXXX"><strong>周峰宇</strong></a>
    </td>
  </tr>
</table>

## 📄 许可证

OmniSpeed 自身代码采用 [Apache License 2.0](LICENSE)。来源与校准产物说明见 [NOTICE](NOTICE)，具体边界见[许可证与外部资源说明](docs/reference/licensing.zh.md)。外部资产、依赖、模型权重和数据集各自适用其条款。

## 📚 引用

技术报告即将发布。
