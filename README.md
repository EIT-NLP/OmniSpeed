English | [简体中文](README.zh.md)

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
  📖 <a href="docs/README.md">Documentation</a>
  📝 <span>Technical Report (coming soon)</span>
  💬 <a href="docs/assets/community-qr.jpg">Community</a>
</p>

## 🔥 Latest News

- **[2026.11.24]** 🎉 **OmniSpeed v0.1.0 is now open source!** We introduce a unified framework for accelerating multimodal large language models, providing a unified action space for Token and Operation compression across training, evaluation, analysis, and inference. OmniSpeed enables compression methods to be reused, combined, and extended. Try it out, share your feedback, and contribute!

- **Framework refactoring in progress**: We are improving the experience of using and extending OmniSpeed for users, developers, researchers, and AI agents. We welcome people with software architecture experience to join the discussion and contribute.

<details>
<summary><strong> TODO</strong></summary>

- [ ] Publish the technical report.
- [ ] Release quantization support for ImageLLMs.
- [ ] Release support for 3DLLMs and their Token and Operation compression methods.
- [ ] Expand Token and Operation compression support for OmniLLMs.

</details>

## 🌟 Key Features

- **Unified Acceleration Framework**: Provides a unified framework for accelerating multimodal large language models through shared configuration, model integration, and execution interfaces across training, evaluation, analysis, and inference. It enables compression methods to be reused across models and supports flexible integration of custom compression strategies, new methods, and new models.
- **Omni-modal and Streaming Support**: Covers modalities including images, audio, video, 3D, and audio-video, supporting a range of mainstream multimodal large language models, with continued expansion of support for streaming multimodal large language models.
- **Multi-stage Compression Action Space**: Spans Encoder, Projector, and LLM stages, providing a unified action space for Token and Operation compression with continually expanding quantization support, enabling research into cross-stage, cross-type compression combinations and coordinated acceleration.
- **Agent-friendly Research Workflow**: Provides programmable interfaces for capability discovery, experiment planning, and execution, along with structured results and error feedback, enabling researchers and AI agents to run batch experiments, iterate on methods, and analyze results.
- **Theoretical and Practical Efficiency**: Evaluates compression benefits by combining theoretical metrics such as token counts and computational cost with measured latency, throughput, and GPU memory usage, examining the gap between theoretical compute reduction and actual hardware acceleration.
- **Continuous Algorithm Innovation**: In addition to integrating mainstream compression algorithms from industry and academia, we continually develop more efficient compression methods within this framework and will progressively open-source our algorithms and models.

## 💼 Technical Overview

### Compression Action Space

OmniSpeed organizes its compression space along two dimensions: **compression stages** and **compression actions**.

The stage taxonomy draws on the survey [From Data to Model: A Survey of the Compression Lifecycle in MLLMs](https://doi.org/10.36227/techrxiv.177220375.55495124/v1), which organizes compression by its location across Input, Encoder, Projector, and LLM. OmniSpeed currently focuses on the three stages within the model:

- **Encoder**: The modality-encoding stage, primarily concerned with feature extraction and representation building for inputs such as images and audio.
- **Projector**: Covers all components after the Encoder and before the LLM, including feature mapping, representation alignment, and related bridging operations.
- **LLM**: The language-model stage, including Prefill and Decode, primarily concerned with multimodal information exchange, reasoning, and generation.

OmniSpeed groups compression actions at these stages into four categories:

- **Prune**: Reduce the number of tokens processed downstream, for example by retaining only key visual tokens.
- **Skip**: Bypass selected computation by modality, for example by skipping FFN computation for visual tokens in selected layers.
- **Replace**: Use a lighter module to perform the original module’s function, for example by replacing an FFN with a low-rank FFN.
- **Quant**: Reduce numerical precision, for example by quantizing weights from FP16 to INT8.

The table below presents the framework's supported compression action space by action and stage.

<table align="center">
  <thead>
    <tr>
      <th rowspan="2" align="center" valign="middle"><div align="center">Action</div></th>
      <th colspan="3" align="center" valign="middle"><div align="center">Compression Stage</div></th>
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
      <td align="left" valign="middle"><ul><li>Image / audio token selection and merging</li><li>Audio sampling and pooling</li></ul></td>
      <td align="left" valign="middle"><ul><li>Image / audio / video token selection and merging (including pooling or aggregation)</li></ul></td>
      <td align="left" valign="middle"><ul><li>Image / audio / video token selection and merging (including pooling)</li></ul></td>
    </tr>
    <tr>
      <td align="center" valign="middle"><strong>Skip</strong></td>
      <td align="left" valign="middle"><ul><li>In development</li></ul></td>
      <td align="center" valign="middle">—</td>
      <td align="left" valign="middle"><ul><li>Depth: whole layers, Attn / FFN submodules</li><li>Width: Attn heads, FFN channels</li><li>Attn path decomposition: V2V / T2V / T2T control</li></ul></td>
    </tr>
    <tr>
      <td align="center" valign="middle"><strong>Replace</strong></td>
      <td align="left" valign="middle"><ul><li>In development</li></ul></td>
      <td align="center" valign="middle">—</td>
      <td align="left" valign="middle"><ul><li>Attn → Sparse Attn</li><li>FFN → Low-rank FFN</li></ul></td>
    </tr>
    <tr>
      <td align="center" valign="middle"><strong>Quant</strong></td>
      <td align="center" valign="middle">—</td>
      <td align="center" valign="middle">—</td>
      <td align="left" valign="middle"><ul><li>Pending release</li></ul></td>
    </tr>
  </tbody>
</table>

### Model and Method Support

See the [full support matrix](docs/support/README.md) (44 image methods, 14 audio methods, 9 video methods) for complete coverage; the table below shows **Selected Work** only.

<table align="center">
  <thead>
    <tr>
      <th rowspan="2" align="center" valign="middle"><div align="center">Model Category</div></th>
      <th rowspan="2" align="center" valign="middle"><div align="center">Models</div></th>
      <th colspan="4" align="center" valign="middle"><div align="center">Compression Methods</div></th>
    </tr>
    <tr>
      <th align="center" valign="middle">Token<br>Compression</th>
      <th align="center" valign="middle">Operation<br>Compression</th>
      <th align="center" valign="middle">Quantization</th>
      <th align="center" valign="middle">Other Techniques</th>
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
        <ul><li>Ongoing development</li></ul>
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
        <ul><li>Ongoing development</li></ul>
      </td>
      <td align="left" valign="middle"><ul><li>Pending release</li></ul></td>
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
        <ul><li>Ongoing development</li></ul>
      </td>
      <td align="left" valign="middle"><ul><li>Pending release</li></ul></td>
      <td align="left" valign="middle"><ul><li>In development</li></ul></td>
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
        <ul><li>Ongoing development</li></ul>
      </td>
      <td align="left" valign="middle"><ul><li>Pending release</li></ul></td>
      <td align="left" valign="middle"><ul><li>In development</li></ul></td>
      <td align="center" valign="middle">—</td>
    </tr>
    <tr>
      <td align="left" valign="middle">3DLLMs<br><small>(Pending release)</small></td>
      <td align="left" valign="middle"><div><a href="https://huggingface.co/lmms-lab/llava-onevision-qwen2-0.5b-ov" title="lmms-lab/llava-onevision-qwen2-0.5b-ov">LLaVA-OneVision</a><br>
          <a href="https://huggingface.co/zd11024/Video3D-LLM-LLaVA-Qwen-Uniform-32" title="zd11024/Video3D-LLM-LLaVA-Qwen-Uniform-32">Video3D LLM</a></div></td>
      <td align="left" valign="middle"><ul><li>Pending release</li></ul></td>
      <td align="left" valign="middle"><ul><li>Pending release</li></ul></td>
      <td align="left" valign="middle"><ul><li>In development</li></ul></td>
      <td align="center" valign="middle">—</td>
    </tr>
    <tr>
      <td align="left" valign="middle">OmniLLMs</td>
      <td align="left" valign="middle"><div><a href="https://huggingface.co/Qwen/Qwen2.5-Omni-3B" title="Qwen/Qwen2.5-Omni-3B">Qwen2.5-Omni</a></div></td>
      <td align="left" valign="middle"><ul><li>In development</li></ul></td>
      <td align="left" valign="middle"><ul><li>In development</li></ul></td>
      <td align="left" valign="middle"><ul><li>In development</li></ul></td>
      <td align="center" valign="middle">—</td>
    </tr>
  </tbody>
</table>

The table summarizes integrated methods; see the [support documentation](docs/support/README.md#query-implementations-and-evidence) for backbone coverage, usage constraints, and validation scope.

## 🚀 Quick Start

Run the following examples from the repository root. They use **Qwen2.5-VL-3B-Instruct** to demonstrate inference, training, evaluation, and analysis.

<details open>
<summary><strong>1. Installation</strong></summary>

Prepare Linux x86_64, Conda, and an NVIDIA GPU. Install the Python 3.11 / PyTorch 2.8 / CUDA 12.8 environment and set your local model path:

```bash
git clone --recurse-submodules https://github.com/EIT-NLP/OmniSpeed.git
cd OmniSpeed
bash scripts/setup/install.sh OmniSpeed
conda activate OmniSpeed

export QWEN25_VL_MODEL_PATH=/absolute/path/to/Qwen2.5-VL-3B-Instruct
```

See the [installation guide](docs/guides/installation.md) for environment checks and other installation options.

</details>

<details open>
<summary><strong>2. Inference</strong></summary>

Prepare a local image and generate a text response through the Python API. This example uses the uncompressed model.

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

See [single-sample inference](docs/guides/1_runtime_examples.md#single-sample-image-inference) for input formatting, model loading, and resource cleanup.

</details>

<details>
<summary><strong>3. Training</strong></summary>

Run one compression-aware training step with **ToMe + LoRA** on image question-answer data. Prepare a JSONL dataset and choose a new output directory for this run; see the [image training example](docs/guides/1_runtime_examples.md#compression-aware-image-training) for the data format.

```bash
CUDA_VISIBLE_DEVICES=0 \
OMNISPEED_TRAIN_DATASET=/absolute/path/to/train_image.jsonl \
OMNISPEED_TRAIN_RUN_DIR=/absolute/path/to/new_training_run \
omnispeed train \
  --config configs/train/imagellm/qwen25_vl_tome_train_step.yaml \
  --max_steps 1
```

Add `--plan_only` to inspect the launch plan. This recipe defaults to one training step; adjust `--max_steps` and the training settings for a longer run.

</details>

<details>
<summary><strong>4. Evaluation</strong></summary>

Run a single-sample baseline evaluation on the MMMU validation split (`mmmu_val`) with lmms-eval. Download or cache the `lmms-lab/MMMU` dataset for the first run; remove the sample limit to evaluate the full validation split.

```bash
omnispeed eval \
  --config configs/eval/lmms_eval/qwen25_vl_14bench.yaml \
  --tasks mmmu_val \
  --device cuda:0 --sample_limit 1
```

This example evaluates the pretrained model configured above without loading the LoRA adapter from the training step. See the [evaluation guide](docs/guides/1_run_evaluation.md) for data preparation, compression comparisons, and evaluation of trained checkpoints.

</details>

<details>
<summary><strong>5. Analysis</strong></summary>

Analyze image and text representations of the uncompressed model on one MMMU validation sample. This recipe collects layer 0 and uses cosine similarity to examine representation changes around attention and FFN operations.

```bash
omnispeed analyze \
  --config examples/analysis/methods/qwen25_vl_representation_dynamics.yaml \
  --tasks mmmu_val \
  --checkpoint "$QWEN25_VL_MODEL_PATH" \
  --device cuda:0 --sample_limit 1
```

See the [analysis guide](docs/guides/1_run_analysis.md) for probes and configuration. For experiment artifacts, the Python API, more examples, and project structure, see [runtime examples and outputs](docs/guides/1_runtime_examples.md).

</details>

## 🤝 Contributing

We welcome contributions to OmniSpeed, including support for new multimodal models and compression algorithms, performance improvements, bug fixes, documentation, and examples.

- **Community discussions**: Join the [OmniSpeed community group](docs/assets/community-qr.jpg) to share experiences and discuss technical questions and research ideas.
- **Feedback and suggestions**: Open an [issue](https://github.com/EIT-NLP/OmniSpeed/issues) to report a problem, request a feature, or discuss a new research direction.
- **Code and documentation**: Fork the repository and create a branch for your changes. After making and validating your changes, submit a [pull request](https://github.com/EIT-NLP/OmniSpeed/pulls) describing the changes and validation results. For larger changes, we recommend discussing the proposal in an [issue](https://github.com/EIT-NLP/OmniSpeed/issues) first.
- **Model and algorithm integration**: See the [model integration](docs/guides/2_dev_backbone.md) and [compression method development](docs/guides/2_dev_compression_method.md) guides. For changes affecting compression quality or performance, include experiment configurations and comparisons of quality and efficiency.
- **Collaboration**: For collaboration inquiries, please contact [xyshen@eitech.edu.cn](mailto:xyshen@eitech.edu.cn).

### Core Team

**EIT-NLP Lab** and **AntGroup SCT and Inference Team**

<table>
  <tr>
    <td align="center" valign="top" width="140">
      <a href="https://scholar.google.com/citations?user=BWfPrE4AAAAJ&amp;hl=zh-CN"><img src="docs/assets/contributors/chin-gyou.svg" width="64" height="64" alt="Xiaoyu Shen personal homepage avatar"></a><br>
      <a href="https://scholar.google.com/citations?user=BWfPrE4AAAAJ&amp;hl=zh-CN"><strong>Xiaoyu&nbsp;Shen</strong></a><br>
      (Advisor)
    </td>
    <td align="center" valign="top" width="140">
      <a href="mailto:yudian.zy@antgroup.com"><img src="docs/assets/contributors/yun-zhang.svg" width="64" height="64" alt="Yun Zhang default avatar"></a><br>
      <a href="mailto:yudian.zy@antgroup.com"><strong>Yun&nbsp;Zhang</strong></a>
    </td>
  </tr>
</table>

<table>
  <tr>
    <td align="center" valign="top" width="140">
      <a href="https://scholar.google.com/citations?user=Ix9RD18AAAAJ&amp;hl=zh-CN"><img src="docs/assets/contributors/HarrisonWu42.svg" width="64" height="64" alt="Hao Wu GitHub avatar"></a><br>
      <a href="https://scholar.google.com/citations?user=Ix9RD18AAAAJ&amp;hl=zh-CN"><strong>Hao&nbsp;Wu</strong></a><br>
      (Project&nbsp;Leader)
    </td>
    <td align="center" valign="top" width="140">
      <a href="mailto:yanfeng.jyf@antgroup.com"><img src="docs/assets/contributors/yanfeng-jiang.svg" width="64" height="64" alt="Yanfeng Jiang default avatar"></a><br>
      <a href="mailto:yanfeng.jyf@antgroup.com"><strong>Yanfeng&nbsp;Jiang</strong></a>
    </td>
    <td align="center" valign="top" width="140">
      <a href="https://scholar.google.com/citations?user=o8XplNkAAAAJ&amp;hl=zh-CN"><img src="docs/assets/contributors/Sophie10001b.svg" width="64" height="64" alt="Haozhe Hu GitHub avatar"></a><br>
      <a href="https://scholar.google.com/citations?user=o8XplNkAAAAJ&amp;hl=zh-CN"><strong>Haozhe&nbsp;Hu</strong></a>
    </td>
    <td align="center" valign="top" width="140">
      <a href="https://github.com/SandyCrystal"><img src="docs/assets/contributors/SandyCrystal.svg" width="64" height="64" alt="Xudong Wang GitHub avatar"></a><br>
      <a href="https://github.com/SandyCrystal"><strong>Xudong&nbsp;Wang</strong></a>
    </td>
    <td align="center" valign="top" width="140">
      <a href="https://github.com/Yippr"><img src="docs/assets/contributors/Yippr.svg" width="64" height="64" alt="Peiran Yin GitHub avatar"></a><br>
      <a href="https://github.com/Yippr"><strong>Peiran&nbsp;Yin</strong></a>
    </td>
  </tr>
</table>

### Community Contributors

<table>
  <tr>
    <td align="center" valign="top" width="140">
      <a href="https://github.com/AndyDufrenseLU"><img src="docs/assets/contributors/AndyDufrenseLU.svg" width="64" height="64" alt="Bowen Lu GitHub avatar"></a><br>
      <a href="https://github.com/AndyDufrenseLU"><strong>Bowen&nbsp;Lu</strong></a>
    </td>
    <td align="center" valign="top" width="140">
      <a href="https://github.com/keys2023190905023"><img src="docs/assets/contributors/keys2023190905023.svg" width="64" height="64" alt="Changyan Liu GitHub avatar"></a><br>
      <a href="https://github.com/keys2023190905023"><strong>Changyan&nbsp;Liu</strong></a>
    </td>
    <td align="center" valign="top" width="140">
      <a href="https://github.com/ZFYXXX"><img src="docs/assets/contributors/ZFYXXX.svg" width="64" height="64" alt="Fengyu Zhou GitHub avatar"></a><br>
      <a href="https://github.com/ZFYXXX"><strong>Fengyu&nbsp;Zhou</strong></a>
    </td>
  </tr>
</table>

## 📄 License

OmniSpeed's own code is licensed under the [Apache License 2.0](LICENSE). See [NOTICE](NOTICE) and the [licensing and external-resource guide](docs/reference/licensing.md) for source and calibration-result boundaries. External assets, dependencies, model weights and datasets retain their own terms.

## 📚 Citation

Technical report coming soon.
