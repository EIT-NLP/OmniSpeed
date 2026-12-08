[English](README.md) | 简体中文

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/omnispeed-logo-dark.png">
    <img src="docs/assets/omnispeed-logo-light.png" alt="OmniSpeed" width="800">
  </picture>
</p>

<p align="center">
  <strong>面向多模态大语言模型（MLLM）的统一压缩加速框架</strong>
</p>

<p align="center">
  📖 <a href="docs/README.zh.md">文档导航</a> ·
  📝 <span>技术报告（即将发布）</span> ·
  💬 <a href="docs/assets/community-qr.jpg">交流群</a>
</p>

<p align="center">
  <a href="docs/assets/omnispeed-feature.pdf">
    <img src="docs/assets/omnispeed-feature.png" alt="OmniSpeed 能力总览：跨模态、压缩位置与压缩动作的组合压缩，以及支持的架构、硬件高效执行与研究工具链。" width="100%">
  </a>
</p>

## 🔥 最新进展

- **[2026.12.03]** 🎉 **OmniSpeed v1.0.0 正式发布！** 本次版本完成了框架全面重构，提供更简洁的统一入口 `omnispeed.apply(model, recipe)`，覆盖 **Prune**（含 `TokenPrune` 与 `KVPrune`）、**Skip**、**Replace** 与 **Quant** 四类压缩动作，新增支持 `Qwen3.5 / Qwen3.8` 混合架构、`Qwen3-Omni-MoE` 与流式多模态推理，共内置 **88 项压缩方法与诊断探针**。旧版 v0.1.0 已归档至 `legacy/v0.1.0` 分支。
- **[2026.11.24]** 🎉 **OmniSpeed v0.1.0 正式开源！** 我们发布了面向多模态大模型加速的统一框架，提供 Token 与 Operation 压缩的统一动作空间，贯通训练、评估、分析与推理，支持压缩方法的复用、组合与扩展。

<details>
<summary><strong>TODO</strong></summary>

- [ ] 发布技术报告。
- [ ] 发布 v1.0.0 完整精度与硬件延迟基准测试榜单。
- [ ] 发布 3DLLMs 支持及 3D 压缩方法。

</details>

## 🌟 关键特性

- **统一加速框架**：通过唯一可组合的 Python 入口（`omnispeed.apply` / `omnispeed.bind`）与统一命令行工具，贯通推理、训练、评估、剖析与分析，支持跨模型复用压缩方法，以及自定义压缩算法、算子后端、新模态与新基座的灵活接入。
- **全模态、混合架构与流式支持**：覆盖图像、视频、音频与音视频模态，原生支持稠密 VLM、Sparse-MoE、混合循环注意力架构（`Qwen3.5 / Qwen3.8`）、全模态 Omni 模型以及多块流式推理。
- **多阶段压缩动作空间**：覆盖 Encoder、Projector 与 LLM（Prefill & Decode）三个阶段，统一提供四类可自由组合的压缩动作（包含 `TokenPrune` 与 `KVPrune` 的 **Prune**，以及 **Skip**、**Replace**、**Quant**），并在加载权重前静态完成跨阶段冲突预检。
- **面向 Agent 的研究流程**：提供可编程的能力查询、实验规划与执行接口，以及结构化的结果和错误反馈，便于研究者与 AI Agent 开展批量实验、方法迭代和结果分析。
- **理论与实际效率**：结合 Token 数量、计算量等理论指标与延迟、吞吐量、显存占用等实测指标，评估压缩方案的实际收益，关注从理论计算缩减到硬件执行加速的差距。
- **持续算法创新**：除集成工业界与学术界 **88** 项主流压缩算法、基础原语与诊断探针外，我们持续自主研发更高效的压缩方法，并将陆续开源新算法与评测基准。

## 💼 技术概览

### 压缩动作空间

OmniSpeed 从**压缩阶段**与**压缩动作**两个维度组织压缩空间。

压缩阶段划分参考综述 [From Data to Model: A Survey of the Compression Lifecycle in MLLMs](https://doi.org/10.36227/techrxiv.177220375.55495124/v1)，按压缩发生的位置覆盖 Input、Encoder、Projector 和 LLM。OmniSpeed 当前聚焦模型内部的三个阶段：

- **Encoder**：模态编码阶段，主要涉及图像、音频等输入的特征提取与表示构建。
- **Projector**：涵盖 Encoder 之后、LLM 之前的所有组件，包括特征映射、表示对齐及相关跨模态衔接过程。
- **LLM**：语言模型处理阶段，涵盖 Prefill 与 Decode，主要涉及多模态信息交互、推理与生成。

在这些阶段，OmniSpeed 将压缩动作分为四类：

- **Prune**：减少参与后续计算的 Token 或 KV 缓存数量，例如只保留关键视觉 Token。
- **Skip**：按模态跳过部分计算，例如跳过视觉 Token 在部分层中的 FFN 计算。
- **Replace**：用更轻量的模块承担原模块的功能，例如用低秩 FFN 替换原 FFN。
- **Quant**：降低数值表示精度，例如将权重或 KV 缓存从 FP16 量化为 INT4。

下表按“动作 × 阶段”展示 OmniSpeed v1.0 支持的压缩动作空间：

<table align="center">
  <thead>
    <tr>
      <th rowspan="2" align="center" valign="middle"><div align="center">动作</div></th>
      <th colspan="3" align="center" valign="middle"><div align="center">压缩阶段</div></th>
    </tr>
    <tr>
      <th align="center" valign="middle">Encoder</th>
      <th align="center" valign="middle">Projector</th>
      <th align="center" valign="middle">LLM（Prefill 与 Decode）</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center" valign="middle"><strong>Prune</strong><br><code>TokenPrune</code> / <code>KVPrune</code></td>
      <td align="left" valign="middle"><ul><li>图像 / 音频 Token 选择与合并（兼容 2×2 窗口重排）</li><li>音频采样与池化</li></ul></td>
      <td align="left" valign="middle"><ul><li>图像 / 视频 / 音频 / Omni Token 选择、合并与池化</li><li>有界流式记忆压缩</li></ul></td>
      <td align="left" valign="middle"><ul><li><strong>TokenPrune</strong>：多层渐进裁剪、Token 混合与跨层临时合并/还原</li><li><strong>KVPrune</strong>：逐层 / 逐头 KV 驱逐与合并（<code>LayeredCache</code>）</li></ul></td>
    </tr>
    <tr>
      <td align="center" valign="middle"><strong>Skip</strong><br><code>Skip</code></td>
      <td align="left" valign="middle"><ul><li>编码器整层与子层跳算</li></ul></td>
      <td align="center" valign="middle">—</td>
      <td align="left" valign="middle"><ul><li>深度：整层、Attn / FFN 子模块</li><li>宽度：Attn 头、FFN 通道、MoE 专家、循环状态组</li><li>Attn 路径分解：V2V / T2V / T2T 控制</li></ul></td>
    </tr>
    <tr>
      <td align="center" valign="middle"><strong>Replace</strong><br><code>Replace</code></td>
      <td align="left" valign="middle"><ul><li>Patch 复用与重算控制</li></ul></td>
      <td align="center" valign="middle">—</td>
      <td align="left" valign="middle"><ul><li>Attn → 稀疏 / 窗口 / 分解注意力</li><li>FFN → 低秩 FFN 与自定义算子</li></ul></td>
    </tr>
    <tr>
      <td align="center" valign="middle"><strong>Quant</strong><br><code>Quant</code></td>
      <td align="center" valign="middle">—</td>
      <td align="center" valign="middle">—</td>
      <td align="left" valign="middle"><ul><li>统一边界 KV-4bit（<code>kv_quant</code>）</li><li>W4G128 权重量化（<code>weight_quant</code>）</li></ul></td>
    </tr>
  </tbody>
</table>

### 分层架构概览

```text
L0  omnispeed/_kernels/     （零 omnispeed.* 导入；纯 PyTorch / Triton 核）
        ▲
L1  omnispeed/core/         （Action、Region、ModalityMap、LayeredCache、Compressor）
        ▲
   ┌────┴──────────────────────┐
L2 backbones/            L3 compressors/        （严格隔离，严禁互相导入）
   └────┬──────────────────────┘
        ▼
L4  runtime.py · _runtime/（0 环 DAG）· checkpoint.py · recipe.py
        ▲
L5  cli/（train|eval|profile|analyze）· integrations/（ms-swift、lmms-eval、Uni³Sim）
```

完整架构设计见 [docs/platform/architecture.zh.md](docs/platform/architecture.zh.md)。

### 支持模型与方法

完整基座覆盖与方法总表见 [支持模型矩阵](docs/support/models.zh.md)（**7 类主流多模态基座** + 2 个纯 CPU 测试基座 `TinyLLM` / `TinyLoopLLM`）与自动生成的 [内置方法目录](docs/support/methods.zh.md)（**88 项内置方法、基础原语与诊断探针**）。下表展示 **Selected Work**（`⭐` 标注 OmniSpeed 团队原创方法）：

<table align="center">
  <thead>
    <tr>
      <th rowspan="2" align="center" valign="middle"><div align="center">模型类别</div></th>
      <th rowspan="2" align="center" valign="middle"><div align="center">模型</div></th>
      <th colspan="3" align="center" valign="middle"><div align="center">压缩方法</div></th>
    </tr>
    <tr>
      <th align="center" valign="middle">Prune<br>（<code>TokenPrune</code> / <code>KVPrune</code>）</th>
      <th align="center" valign="middle">Skip &amp; Replace<br>（算子压缩）</th>
      <th align="center" valign="middle">Quant<br>（量化）</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="left" valign="middle"><strong>ImageLLMs</strong></td>
      <td align="left" valign="middle"><div>
        <a href="https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct">Qwen2.5-VL</a><br>
        <a href="https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct">Qwen3-VL</a><br>
        <a href="https://huggingface.co/Qwen/Qwen3-VL-30B-A3B-Instruct">Qwen3-VL-MoE</a><br>
        <a href="https://huggingface.co/Qwen/Qwen3.5-4B">Qwen3.5</a> / Qwen3.8<br>
        <a href="https://huggingface.co/lmms-lab/llava-onevision-qwen2-0.5b-ov">LLaVA-OneVision</a>
      </div></td>
      <td align="left" valign="middle">
        <ul><li><strong>Encoder</strong>
        <div><a href="https://mlanthology.org/iclr/2023/bolya2023iclr-token/">ToMe</a><br>
          <a href="https://openaccess.thecvf.com/content/CVPR2025/html/Yang_VisionZip_Longer_is_Better_but_Not_Necessary_in_Vision_Language_CVPR_2025_paper.html">VisionZip</a></div></li></ul>
        <ul><li><strong>Projector</strong>
        <div><strong>⭐ Bifocal</strong><br>
          <a href="https://openaccess.thecvf.com/content/CVPR2025/html/Alvar_DivPrune_Diversity-based_Visual_Token_Pruning_for_Large_Multimodal_Models_CVPR_2025_paper.html">DivPrune</a><br>
          <a href="https://openaccess.thecvf.com/content/ICCV2025/html/Shang_LLaVA-PruMerge_Adaptive_Token_Reduction_for_Efficient_Large_Multimodal_Models_ICCV_2025_paper.html">PruMerge</a><br>
          <a href="https://openaccess.thecvf.com/content/ICCV2025/html/Zhang_Beyond_Text-Visual_Attention_Exploiting_Visual_Cues_for_Effective_Token_Pruning_ICCV_2025_paper.html">VisPruner</a></div></li></ul>
        <ul><li><strong>LLM 与 KV</strong>
        <div><a href="https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/10478_ECCV_2024_paper.php">FastV</a><br>
          <a href="https://arxiv.org/abs/2410.17247">PyramidDrop</a><br>
          <a href="https://proceedings.mlr.press/v267/zhang25s.html">SparseVLM</a><br>
          <a href="https://arxiv.org/abs/2404.14469">SnapKV</a></div></li></ul>
      </td>
      <td align="left" valign="middle">
        <ul><li><strong>深度与路由</strong>
        <div><strong>⭐ <a href="https://arxiv.org/abs/2602.23699">HiDrop</a></strong><br>
          <strong>⭐ <a href="https://arxiv.org/abs/2610.13035">GeoGR</a></strong><br>
          <a href="https://arxiv.org/abs/2507.02909">DOP</a><br>
          <a href="https://arxiv.org/abs/2410.06169">YOPO</a></div></li></ul>
        <ul><li><strong>宽度与注意力路径</strong>
        <div><strong>⭐ <a href="https://arxiv.org/abs/2610.01434">MWOP</a></strong><br>
          <strong>⭐ <a href="https://arxiv.org/abs/2602.07574">ViCA</a></strong><br>
          <a href="https://openaccess.thecvf.com/content/ICCV2025/html/Yuan_ShortV_Efficient_Multimodal_Large_Language_Models_by_Freezing_Visual_Tokens_ICCV_2025_paper.html">ShortV</a></div></li></ul>
        <ul><li><strong>算子替换</strong>
        <div>D-Attn<br>
          ZipVL<br>
          Low-Rank FFN</div></li></ul>
      </td>
      <td align="left" valign="middle">
        <ul><li><a href="https://arxiv.org/abs/2402.02750">KV-4bit</a></li>
        <li><a href="https://arxiv.org/abs/2306.00978">W4G128</a></li></ul>
      </td>
    </tr>
    <tr>
      <td align="left" valign="middle"><strong>VideoLLMs</strong><br><small>（离线与流式）</small></td>
      <td align="left" valign="middle"><div>
        <a href="https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct">Qwen2.5-VL</a><br>
        <a href="https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct">Qwen3-VL</a><br>
        <a href="https://huggingface.co/Qwen/Qwen3.5-4B">Qwen3.5</a> / Qwen3.8<br>
        <a href="https://huggingface.co/lmms-lab/llava-onevision-qwen2-0.5b-ov">LLaVA-OneVision</a>
      </div></td>
      <td align="left" valign="middle">
        <ul><li><strong>流式视频</strong>
        <div><strong>⭐ <a href="https://arxiv.org/abs/2606.19849">ViCoStream</a></strong><br>
          <a href="https://arxiv.org/abs/2510.18269">StreamingTOM</a><br>
          <a href="https://arxiv.org/abs/2504.17343">TimeChat-DTD</a></div></li></ul>
        <ul><li><strong>离线视频</strong>
        <div><a href="https://proceedings.neurips.cc/paper_files/paper/2025/hash/b2e63e36c57e153b9015fece2352a9f9-Abstract-Conference.html">FastVID</a><br>
          <a href="https://proceedings.mlr.press/v267/shen25j.html">LongVU</a><br>
          <a href="https://arxiv.org/abs/2412.16117">PruneVid</a><br>
          <a href="https://openaccess.thecvf.com/content/CVPR2025/html/Tao_DyCoke_Dynamic_Compression_of_Tokens_for_Fast_Video_Large_Language_CVPR_2025_paper.html">DyCoKe</a></div></li></ul>
      </td>
      <td align="left" valign="middle">
        <ul><li><a href="https://arxiv.org/abs/2512.00891">STC</a></li>
        <li><a href="https://arxiv.org/abs/2510.02295">VideoNSA</a></li>
        <li>AdaSpark</li></ul>
      </td>
      <td align="left" valign="middle">
        <ul><li><a href="https://arxiv.org/abs/2402.02750">KV-4bit</a></li>
        <li><a href="https://arxiv.org/abs/2306.00978">W4G128</a></li></ul>
      </td>
    </tr>
    <tr>
      <td align="left" valign="middle"><strong>AudioLLMs</strong></td>
      <td align="left" valign="middle"><div>
        <a href="https://huggingface.co/Qwen/Qwen2.5-Omni-3B">Qwen2.5-Omni</a><br>
        <a href="https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct">Qwen3-Omni-MoE</a>
      </div></td>
      <td align="left" valign="middle">
        <ul><li><strong>Encoder 与 Projector</strong>
        <div><a href="https://www.isca-archive.org/interspeech_2023/li23i_interspeech.html">A-ToMe</a><br>
          <a href="https://arxiv.org/abs/2605.25179">LTBM</a><br>
          <a href="https://arxiv.org/abs/2511.20973">UnSeg</a></div></li></ul>
        <ul><li><strong>Thinker LLM</strong>
        <div><a href="https://aclanthology.org/2024.emnlp-industry.33/">FastAdaSP</a><br>
          <a href="https://arxiv.org/abs/2604.23717">HeadRouter</a><br>
          <a href="https://arxiv.org/abs/2412.12009">SpeechPrune</a></div></li></ul>
      </td>
      <td align="left" valign="middle">
        <ul><li><strong>⭐ <a href="https://arxiv.org/abs/2610.01434">MWOP</a></strong></li>
        <li>Low-Rank FFN</li>
        <li><a href="https://arxiv.org/abs/2403.03853">BlockDrop</a></li></ul>
      </td>
      <td align="left" valign="middle">
        <ul><li><a href="https://arxiv.org/abs/2402.02750">KV-4bit</a></li>
        <li><a href="https://arxiv.org/abs/2306.00978">W4G128</a></li></ul>
      </td>
    </tr>
    <tr>
      <td align="left" valign="middle"><strong>OmniLLMs</strong></td>
      <td align="left" valign="middle"><div>
        <a href="https://huggingface.co/Qwen/Qwen2.5-Omni-3B">Qwen2.5-Omni</a><br>
        <a href="https://huggingface.co/Qwen/Qwen3-Omni-30B-A3B-Instruct">Qwen3-Omni-MoE</a>
      </div></td>
      <td align="left" valign="middle">
        <ul><li><strong>前端编码与投影</strong>
        <div>OmniZip<br>
          <a href="https://arxiv.org/abs/2608.08794">A-PACK</a><br>
          <a href="https://arxiv.org/abs/2603.15685">DASH</a></div></li></ul>
        <ul><li><strong>Thinker LLM</strong>
        <div><a href="https://arxiv.org/abs/2605.20035">SEATS</a><br>
          <a href="https://arxiv.org/abs/2608.03812">OmniPack</a><br>
          OmniSIFT</div></li></ul>
      </td>
      <td align="left" valign="middle">
        <ul><li><strong>⭐ <a href="https://arxiv.org/abs/2610.01434">MWOP</a></strong></li>
        <li>Low-Rank FFN</li>
        <li><a href="https://arxiv.org/abs/2606.10147">AV-Flow Probe</a></li></ul>
      </td>
      <td align="left" valign="middle">
        <ul><li><a href="https://arxiv.org/abs/2402.02750">KV-4bit</a></li>
        <li><a href="https://arxiv.org/abs/2306.00978">W4G128</a></li></ul>
      </td>
    </tr>
    <tr>
      <td align="left" valign="middle"><strong>3DLLMs</strong><br><small>（待发布）</small></td>
      <td align="left" valign="middle"><div>
        <a href="https://huggingface.co/lmms-lab/llava-onevision-qwen2-0.5b-ov">LLaVA-OneVision</a><br>
        <a href="https://huggingface.co/zd11024/Video3D-LLM-LLaVA-Qwen-Uniform-32">Video3D LLM</a>
      </div></td>
      <td align="left" valign="middle"><ul><li>待发布</li></ul></td>
      <td align="left" valign="middle"><ul><li><strong>⭐ <a href="https://arxiv.org/abs/2610.13035">GeoGR</a></strong> <small>（路由核已内置；完整 3D 套件待发布）</small></li></ul></td>
      <td align="left" valign="middle"><ul><li>待发布</li></ul></td>
    </tr>
  </tbody>
</table>

## 🚀 快速使用

以下示例均从仓库根目录运行，以 **Qwen2.5-VL-3B-Instruct** 演示安装、推理、剖析、评测、训练与分析流程。更多开箱即用 YAML 配方与可运行脚本见 [configs/](configs/README.zh.md) 与 [examples/](examples/README.zh.md)。

<details open>
<summary><strong>1. 安装</strong></summary>

核心安装保持轻量、不覆盖你已有的 CUDA PyTorch 环境（Python `>= 3.10`，`transformers >= 4.57,<4.58`）：

```bash
git clone https://github.com/EIT-NLP/OmniSpeed.git
cd OmniSpeed
pip install -e ".[hf]"

export MODEL_PATH=/absolute/path/to/Qwen2.5-VL-3B-Instruct
```

音频依赖、日志上报与按需子模块（`ms-swift`、`lmms-eval`、`LLaVA-NeXT`、`Uni³Sim`）详见 [docs/guides/installation.zh.md](docs/guides/installation.zh.md)。

</details>

<details open>
<summary><strong>2. 推理（Python API）</strong></summary>

5 行代码挂载任意单方法或多阶段 YAML 配方，退出 `with` 上下文自动事务还原（`rt.remove()`），并通过 `rt.explain()` 查看各切点实际生效轨迹：

```python
import omnispeed

recipe = omnispeed.parse_recipe("configs/image/visionzip_fastv.yaml")
with omnispeed.apply(model, recipe, trace=True) as rt:
    out = model.generate(**inputs, max_new_tokens=64)
    print(rt.explain())
```

详见 [docs/guides/quickstart.zh.md](docs/guides/quickstart.zh.md) 与 [examples/01_quickstart_image.py](examples/01_quickstart_image.py)（支持 `--dry_run` 免权重预检）。

</details>

<details>
<summary><strong>3. 性能剖析</strong></summary>

在统一口径下对比三档 TTFT、Decode 吞吐与峰值显存（`native` / `baseline` / `full`），或通过 `Uni³Sim` 无 GPU 硬件仿真：

```bash
omnispeed profile \
  --model "$MODEL_PATH" \
  --recipe configs/image/bifocal_mwop.yaml \
  --num_images 1 --image_size 448x448 \
  --max_new_tokens 64 \
  --compare baseline,full \
  --explain
```

附加 `--dry_run` 可在不加载权重的前提下 `< 0.05s` 输出静态执行计划 JSON。详见 [docs/guides/cli.zh.md](docs/guides/cli.zh.md)。

</details>

<details>
<summary><strong>4. 基准评测</strong></summary>

通过 `lmms-eval` 启动多模态基准评测（`--` 后的原生参数直接透传给 `lmms-eval`）：

```bash
omnispeed eval \
  --model "$MODEL_PATH" \
  --tasks mmmu_val \
  --recipe configs/image/visionzip_fastv.yaml \
  --output_path ./outputs/eval_mmmu \
  -- --limit 64
```

压缩 Checkpoint 与完整评测流程见 [docs/guides/training_and_eval.zh.md](docs/guides/training_and_eval.zh.md)。

</details>

<details>
<summary><strong>5. 压缩感知训练</strong></summary>

通过 `ms-swift` 启动压缩感知训练（SFT / DPO / GRPO / GKD，`--` 后原生参数直接透传）：

```bash
omnispeed train \
  --model "$MODEL_PATH" \
  --recipe configs/image/visionzip_fastv.yaml \
  --rl_type sft \
  --output_dir ./outputs/sft_run \
  -- --dataset AI-ModelScope/LaTeX_OCR --num_train_epochs 1
```

训练钩子、辅助损失与 Checkpoint 保存/加载详见 [docs/guides/training_and_eval.zh.md](docs/guides/training_and_eval.zh.md)。

</details>

<details>
<summary><strong>6. 机制分析探针</strong></summary>

运行只读诊断探针（`hidden_stats_probe`、`attn_mass_probe`、`av_flow_probe` 或自定义 `mode="read_only"` 探针），对模型前向输出零侵入：

```bash
omnispeed analyze \
  --model "$MODEL_PATH" \
  --recipe /path/to/probe_recipe.yaml \
  --num_images 1 --image_size 448x448 \
  --output ./outputs/probe_report.json
```

详见 [docs/guides/cli.zh.md](docs/guides/cli.zh.md) 与 [自定义压缩器与只读探针开发](docs/guides/custom_compressor.zh.md)。

</details>

## 📊 基准测试（Benchmarks）

> *覆盖图像、视频、音频与全模态数据集的 `v1.0.0` 完整精度与延迟榜单正在整理中，将于后续补充。*

可使用以下单行命令在任意支持模型上复现三档公平实测（`native` → `baseline` → `full`）：

```bash
omnispeed profile \
  --model /path/to/Qwen2.5-VL-3B-Instruct \
  --recipe configs/image/bifocal_mwop.yaml \
  --num_images 1 \
  --max_new_tokens 64 \
  --compare native,baseline,full
```

## 🤝 贡献

我们欢迎社区共同建设 OmniSpeed，包括接入新的多模态模型与压缩算法、核函数与执行效率优化、基准评测、问题修复以及文档和示例完善。

- **交流与讨论**：欢迎加入 [OmniSpeed 社区群](docs/assets/community-qr.jpg)，交流使用经验、讨论技术问题与研究想法。
- **反馈与建议**：通过 [Issue](https://github.com/EIT-NLP/OmniSpeed/issues) 报告问题、提出功能需求或讨论新的研究方向。
- **代码与文档贡献**：先阅读 [CONTRIBUTING.zh.md](CONTRIBUTING.zh.md)，Fork 仓库完成验证后提交 [Pull Request](https://github.com/EIT-NLP/OmniSpeed/pulls)。
- **二次开发指南**：详见 [自定义压缩器与只读探针](docs/guides/custom_compressor.zh.md)、[自定义算子与量化后端](docs/guides/custom_operator.zh.md) 与 [接入新多模态基座与新模态](docs/guides/custom_backbone.zh.md)。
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

## 📄 许可证与溯源

OmniSpeed 自身代码采用 [Apache License 2.0](LICENSE)。内置方法三类溯源记录见根目录 [NOTICE](NOTICE)，外部子模块许可证见 [third_party/README.zh.md](third_party/README.zh.md)。外部资产、依赖、模型权重和数据集各自适用其条款。

## 📚 引用

技术报告即将发布。
