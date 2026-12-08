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
  📖 <a href="docs/README.md">Documentation</a> ·
  📝 <span>Technical Report (coming soon)</span> ·
  💬 <a href="docs/assets/community-qr.jpg">Community</a>
</p>

<p align="center">
  <a href="docs/assets/omnispeed-feature.pdf">
    <img src="docs/assets/omnispeed-feature.png" alt="OmniSpeed overview: composable compression across modalities, compression sites, and compression actions, with architecture support, hardware-efficient execution, and research tools." width="100%">
  </a>
</p>

## 🔥 Latest News

- **[2026.12.03]** 🎉 **OmniSpeed v1.0.0 is released!** This major release features a comprehensive framework overhaul with a streamlined `omnispeed.apply(model, recipe)` interface across four compression action categories: **Prune** (`TokenPrune` & `KVPrune`), **Skip**, **Replace**, and **Quant**. It adds support for `Qwen3.5 / Qwen3.8` hybrid architectures, `Qwen3-Omni-MoE`, and streaming multimodal inference, with **88 built-in compression methods and diagnostic probes**. The previous v0.1.0 release is archived on the `legacy/v0.1.0` branch.
- **[2026.11.24]** 🎉 **OmniSpeed v0.1.0 is now open source!** We introduced a unified framework for accelerating multimodal large language models, providing a unified action space for Token and Operation compression across training, evaluation, analysis, and inference.

<details>
<summary><strong>TODO</strong></summary>

- [ ] Publish the technical report.
- [ ] Publish comprehensive v1.0.0 accuracy and hardware latency benchmark tables.
- [ ] Release support for 3DLLMs and 3D compression methods.

</details>

## 🌟 Key Features

- **Unified Acceleration Framework**: Provides a single composable Python interface (`omnispeed.apply` / `omnispeed.bind`) and unified CLI across inference, training, evaluation, profiling, and analysis, enabling compression methods to be reused across models and cleanly extended with custom algorithms, operators, modalities, and backbones.
- **Omni-Modal, Hybrid & Streaming Support**: Covers image, video, audio, and audio-visual modalities across dense VLMs, Sparse-MoE, hybrid recurrent-attention models (`Qwen3.5 / Qwen3.8`), Omni models, and multi-chunk streaming inference.
- **Multi-Stage Compression Action Space**: Spans Encoder, Projector, and LLM (Prefill & Decode) stages with four composable action categories (**Prune** including `TokenPrune` and `KVPrune`, **Skip**, **Replace**, and **Quant**), enabling cross-stage, cross-type compression combinations with static preflight conflict checks before loading weights.
- **Agent-Friendly Research Workflow**: Provides programmable interfaces for capability discovery, experiment planning, and execution, along with structured results and error feedback, enabling researchers and AI agents to run batch experiments, iterate on methods, and analyze results.
- **Theoretical and Practical Efficiency**: Evaluates compression benefits by combining theoretical metrics such as token counts and computational cost with measured latency, throughput, and GPU memory usage, examining the gap between theoretical compute reduction and actual hardware acceleration.
- **Continuous Algorithm Innovation**: Integrates **88** mainstream compression methods, primitives, and diagnostic probes from academia and industry alongside our own research, and will continue releasing new efficient algorithms and benchmarks.

## 💼 Technical Overview

### Compression Action Space

OmniSpeed organizes its compression space along two dimensions: **compression stages** and **compression actions**.

The stage taxonomy draws on the survey [From Data to Model: A Survey of the Compression Lifecycle in MLLMs](https://doi.org/10.36227/techrxiv.177220375.55495124/v1), which organizes compression by its location across Input, Encoder, Projector, and LLM. OmniSpeed currently focuses on the three stages inside the model:

- **Encoder**: The modality-encoding stage, primarily concerned with feature extraction and representation building for inputs such as images and audio.
- **Projector**: Covers all components after the Encoder and before the LLM, including feature mapping, representation alignment, and cross-modal bridging.
- **LLM**: The language-model stage, including both Prefill and Decode, primarily concerned with multimodal information exchange, reasoning, and generation.

Across these stages, OmniSpeed groups compression actions into four categories:

- **Prune**: Reduce the number of tokens or KV cache entries processed downstream, for example by retaining only key visual tokens.
- **Skip**: Bypass selected computation by modality, for example by skipping FFN computation for visual tokens in selected layers.
- **Replace**: Use a lighter module to perform the original module's function, for example by replacing an FFN with a low-rank FFN.
- **Quant**: Reduce numerical precision, for example by quantizing weights or KV caches from FP16 to INT4.

The table below summarizes OmniSpeed v1.0's supported compression action space by action and stage:

<table align="center">
  <thead>
    <tr>
      <th rowspan="2" align="center" valign="middle"><div align="center">Action</div></th>
      <th colspan="3" align="center" valign="middle"><div align="center">Compression Stage</div></th>
    </tr>
    <tr>
      <th align="center" valign="middle">Encoder</th>
      <th align="center" valign="middle">Projector</th>
      <th align="center" valign="middle">LLM (Prefill &amp; Decode)</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <td align="center" valign="middle"><strong>Prune</strong><br><code>TokenPrune</code> / <code>KVPrune</code></td>
      <td align="left" valign="middle"><ul><li>Image / audio token selection &amp; merging (2×2 window-aware)</li><li>Audio sampling &amp; pooling</li></ul></td>
      <td align="left" valign="middle"><ul><li>Image / video / audio / omni token selection, merging &amp; pooling</li><li>Bounded streaming memory compression</li></ul></td>
      <td align="left" valign="middle"><ul><li><strong>TokenPrune</strong>: multi-layer progressive pruning, token mixing &amp; temporary merge/restore</li><li><strong>KVPrune</strong>: per-layer / per-head KV eviction &amp; merging (<code>LayeredCache</code>)</li></ul></td>
    </tr>
    <tr>
      <td align="center" valign="middle"><strong>Skip</strong><br><code>Skip</code></td>
      <td align="left" valign="middle"><ul><li>Encoder layer &amp; sublayer bypass</li></ul></td>
      <td align="center" valign="middle">—</td>
      <td align="left" valign="middle"><ul><li>Depth: whole layers, Attn / FFN sublayers</li><li>Width: Attn heads, FFN channels, MoE experts, recurrent state groups</li><li>Attn path decomposition: V2V / T2V / T2T control</li></ul></td>
    </tr>
    <tr>
      <td align="center" valign="middle"><strong>Replace</strong><br><code>Replace</code></td>
      <td align="left" valign="middle"><ul><li>Patch recompute / reuse</li></ul></td>
      <td align="center" valign="middle">—</td>
      <td align="left" valign="middle"><ul><li>Attn → Sparse / window / decomposed attention</li><li>FFN → Low-rank FFN &amp; custom operators</li></ul></td>
    </tr>
    <tr>
      <td align="center" valign="middle"><strong>Quant</strong><br><code>Quant</code></td>
      <td align="center" valign="middle">—</td>
      <td align="center" valign="middle">—</td>
      <td align="left" valign="middle"><ul><li>Unified-boundary KV-4bit (<code>kv_quant</code>)</li><li>W4G128 weight quantization (<code>weight_quant</code>)</li></ul></td>
    </tr>
  </tbody>
</table>

### Layered Architecture

```text
L0  omnispeed/_kernels/     (zero omnispeed.* imports; pure PyTorch / Triton kernels)
        ▲
L1  omnispeed/core/         (Action, Region, ModalityMap, LayeredCache, Compressor)
        ▲
   ┌────┴──────────────────────┐
L2 backbones/            L3 compressors/        (strictly isolated, never import each other)
   └────┬──────────────────────┘
        ▼
L4  runtime.py · _runtime/ (0-cycle DAG) · checkpoint.py · recipe.py
        ▲
L5  cli/ (train|eval|profile|analyze) · integrations/ (ms-swift, lmms-eval, Uni³Sim)
```

See [docs/platform/architecture.md](docs/platform/architecture.md) for the full design.

### Supported Models & Methods

See [docs/support/models.md](docs/support/models.md) (**7 mainstream multimodal backbones** + 2 CPU test backbones `TinyLLM` / `TinyLoopLLM`) and the auto-generated [full method catalog](docs/support/methods.md) (**88 built-in methods, primitives, and probes**). The table below highlights **Selected Work** (`⭐` denotes original methods from the OmniSpeed team):

<table align="center">
  <thead>
    <tr>
      <th rowspan="2" align="center" valign="middle"><div align="center">Model Category</div></th>
      <th rowspan="2" align="center" valign="middle"><div align="center">Models</div></th>
      <th colspan="3" align="center" valign="middle"><div align="center">Compression Methods</div></th>
    </tr>
    <tr>
      <th align="center" valign="middle">Prune<br>(<code>TokenPrune</code> / <code>KVPrune</code>)</th>
      <th align="center" valign="middle">Skip &amp; Replace<br>(Operation)</th>
      <th align="center" valign="middle">Quant</th>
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
        <ul><li><strong>LLM &amp; KV</strong>
        <div><a href="https://www.ecva.net/papers/eccv_2024/papers_ECCV/html/10478_ECCV_2024_paper.php">FastV</a><br>
          <a href="https://arxiv.org/abs/2410.17247">PyramidDrop</a><br>
          <a href="https://proceedings.mlr.press/v267/zhang25s.html">SparseVLM</a><br>
          <a href="https://arxiv.org/abs/2404.14469">SnapKV</a></div></li></ul>
      </td>
      <td align="left" valign="middle">
        <ul><li><strong>Depth &amp; Routing</strong>
        <div><strong>⭐ <a href="https://arxiv.org/abs/2602.23699">HiDrop</a></strong><br>
          <strong>⭐ <a href="https://arxiv.org/abs/2610.13035">GeoGR</a></strong><br>
          <a href="https://arxiv.org/abs/2507.02909">DOP</a><br>
          <a href="https://arxiv.org/abs/2410.06169">YOPO</a></div></li></ul>
        <ul><li><strong>Width &amp; Attn Route</strong>
        <div><strong>⭐ <a href="https://arxiv.org/abs/2610.01434">MWOP</a></strong><br>
          <strong>⭐ <a href="https://arxiv.org/abs/2602.07574">ViCA</a></strong><br>
          <a href="https://openaccess.thecvf.com/content/ICCV2025/html/Yuan_ShortV_Efficient_Multimodal_Large_Language_Models_by_Freezing_Visual_Tokens_ICCV_2025_paper.html">ShortV</a></div></li></ul>
        <ul><li><strong>Replace</strong>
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
      <td align="left" valign="middle"><strong>VideoLLMs</strong><br><small>(Offline &amp; Streaming)</small></td>
      <td align="left" valign="middle"><div>
        <a href="https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct">Qwen2.5-VL</a><br>
        <a href="https://huggingface.co/Qwen/Qwen3-VL-2B-Instruct">Qwen3-VL</a><br>
        <a href="https://huggingface.co/Qwen/Qwen3.5-4B">Qwen3.5</a> / Qwen3.8<br>
        <a href="https://huggingface.co/lmms-lab/llava-onevision-qwen2-0.5b-ov">LLaVA-OneVision</a>
      </div></td>
      <td align="left" valign="middle">
        <ul><li><strong>Streaming</strong>
        <div><strong>⭐ <a href="https://arxiv.org/abs/2606.19849">ViCoStream</a></strong><br>
          <a href="https://arxiv.org/abs/2510.18269">StreamingTOM</a><br>
          <a href="https://arxiv.org/abs/2504.17343">TimeChat-DTD</a></div></li></ul>
        <ul><li><strong>Offline</strong>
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
        <ul><li><strong>Encoder &amp; Projector</strong>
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
        <ul><li><strong>Frontend</strong>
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
      <td align="left" valign="middle"><strong>3DLLMs</strong><br><small>(Pending release)</small></td>
      <td align="left" valign="middle"><div>
        <a href="https://huggingface.co/lmms-lab/llava-onevision-qwen2-0.5b-ov">LLaVA-OneVision</a><br>
        <a href="https://huggingface.co/zd11024/Video3D-LLM-LLaVA-Qwen-Uniform-32">Video3D LLM</a>
      </div></td>
      <td align="left" valign="middle"><ul><li>Pending release</li></ul></td>
      <td align="left" valign="middle"><ul><li><strong>⭐ <a href="https://arxiv.org/abs/2610.13035">GeoGR</a></strong> <small>(routing core ready; full 3D suite pending release)</small></li></ul></td>
      <td align="left" valign="middle"><ul><li>Pending release</li></ul></td>
    </tr>
  </tbody>
</table>

## 🚀 Quick Start

Run the following examples from the repository root. They use **Qwen2.5-VL-3B-Instruct** to demonstrate installation, inference, profiling, evaluation, training, and analysis. Browse ready-to-use YAML recipes in [configs/](configs/README.md) and runnable scripts in [examples/](examples/README.md).

<details open>
<summary><strong>1. Installation</strong></summary>

Core installation keeps your existing CUDA PyTorch environment untouched (Python `>= 3.10`, `transformers >= 4.57,<4.58`):

```bash
git clone https://github.com/EIT-NLP/OmniSpeed.git
cd OmniSpeed
pip install -e ".[hf]"

export MODEL_PATH=/absolute/path/to/Qwen2.5-VL-3B-Instruct
```

See [docs/guides/installation.md](docs/guides/installation.md) for optional extras (`audio`, `logging`, `dev`) and opt-in submodules (`ms-swift`, `lmms-eval`, `LLaVA-NeXT`, `Uni³Sim`).

</details>

<details open>
<summary><strong>2. Inference (Python API)</strong></summary>

Attach any single or multi-stage YAML recipe in 5 lines with transactional cleanup (`rt.remove()` on exit) and inspect exact per-site effects via `rt.explain()`:

```python
import omnispeed

recipe = omnispeed.parse_recipe("configs/image/visionzip_fastv.yaml")
with omnispeed.apply(model, recipe, trace=True) as rt:
    out = model.generate(**inputs, max_new_tokens=64)
    print(rt.explain())
```

See [docs/guides/quickstart.md](docs/guides/quickstart.md) and [examples/01_quickstart_image.py](examples/01_quickstart_image.py) (supports `--dry_run` without loading weights).

</details>

<details>
<summary><strong>3. Profiling</strong></summary>

Measure fair 3-tier TTFT, decode throughput, and peak VRAM (`native` / `baseline` / `full`) or run GPU-free simulation via `Uni³Sim`:

```bash
omnispeed profile \
  --model "$MODEL_PATH" \
  --recipe configs/image/bifocal_mwop.yaml \
  --num_images 1 --image_size 448x448 \
  --max_new_tokens 64 \
  --compare baseline,full \
  --explain
```

Add `--dry_run` to validate the recipe and inspect the static execution plan in `< 0.05s` without loading weights. See [docs/guides/cli.md](docs/guides/cli.md).

</details>

<details>
<summary><strong>4. Evaluation</strong></summary>

Launch multimodal benchmark evaluation via `lmms-eval` (native arguments pass straight through after `--`):

```bash
omnispeed eval \
  --model "$MODEL_PATH" \
  --tasks mmmu_val \
  --recipe configs/image/visionzip_fastv.yaml \
  --output_path ./outputs/eval_mmmu \
  -- --limit 64
```

See [docs/guides/training_and_eval.md](docs/guides/training_and_eval.md) for compressed checkpoints and full evaluation workflows.

</details>

<details>
<summary><strong>5. Training</strong></summary>

Launch compression-aware training (SFT / DPO / GRPO / GKD) via `ms-swift` (native arguments pass straight through after `--`):

```bash
omnispeed train \
  --model "$MODEL_PATH" \
  --recipe configs/image/visionzip_fastv.yaml \
  --rl_type sft \
  --output_dir ./outputs/sft_run \
  -- --dataset AI-ModelScope/LaTeX_OCR --num_train_epochs 1
```

See [docs/guides/training_and_eval.md](docs/guides/training_and_eval.md) for training hooks, auxiliary losses, and checkpoint saving/loading.

</details>

<details>
<summary><strong>6. Analysis</strong></summary>

Run read-only diagnostic probes (`hidden_stats_probe`, `attn_mass_probe`, `av_flow_probe`, or custom `mode="read_only"` probes) with zero impact on model outputs:

```bash
omnispeed analyze \
  --model "$MODEL_PATH" \
  --recipe /path/to/probe_recipe.yaml \
  --num_images 1 --image_size 448x448 \
  --output ./outputs/probe_report.json
```

See [docs/guides/cli.md](docs/guides/cli.md) and [Writing Custom Compressors & Read-Only Probes](docs/guides/custom_compressor.md).

</details>

## 📊 Benchmarks

> *Comprehensive v1.0.0 accuracy and latency benchmark tables across Image, Video, Audio, and Omni datasets are being compiled and will be published here.*

Reproduce fair 3-tier hardware profiling (`native` → `baseline` → `full`) on any supported model with a single command:

```bash
omnispeed profile \
  --model /path/to/Qwen2.5-VL-3B-Instruct \
  --recipe configs/image/bifocal_mwop.yaml \
  --num_images 1 \
  --max_new_tokens 64 \
  --compare native,baseline,full
```

## 🤝 Contributing

We welcome contributions to OmniSpeed, including support for new multimodal models and compression algorithms, kernel optimizations, benchmarks, bug fixes, documentation, and examples.

- **Community discussions**: Join the [OmniSpeed community group](docs/assets/community-qr.jpg) to share experiences and discuss technical questions and research ideas.
- **Feedback and suggestions**: Open an [issue](https://github.com/EIT-NLP/OmniSpeed/issues) to report a problem, request a feature, or discuss a new research direction.
- **Code and documentation**: Read [CONTRIBUTING.md](CONTRIBUTING.md), fork the repository, and submit a [pull request](https://github.com/EIT-NLP/OmniSpeed/pulls) with validation results.
- **Extensibility guides**: See [Custom Compressors & Probes](docs/guides/custom_compressor.md), [Custom Operators & Quantization Backends](docs/guides/custom_operator.md), and [Custom Backbones & Modalities](docs/guides/custom_backbone.md).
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

## 📄 License & NOTICE

OmniSpeed's own code is licensed under the [Apache License 2.0](LICENSE). Method provenance records are maintained in [NOTICE](NOTICE), and external submodule licenses are documented in [third_party/README.md](third_party/README.md). External assets, dependencies, model weights, and datasets retain their own terms.

## 📚 Citation

Technical report coming soon.
