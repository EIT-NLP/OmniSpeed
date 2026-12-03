English | [简体中文](installation.zh.md)

# Installation & Compatibility Matrix

OmniSpeed's core package intentionally depends only on `PyYAML` and `typing_extensions` so `pip install` never overwrites your existing CUDA PyTorch installation.

## Recommended Environment Matrix

| Component | Recommended Version | Notes |
| --- | --- | --- |
| Python | `3.10` – `3.12` (tested on `3.11`) | Required by `pyproject.toml` |
| PyTorch | `>= 2.6` (verified on `2.8.0+cu128`) | Install the CUDA build matching your driver first |
| `transformers` | `>= 4.57.0, < 4.58.0` | Common verified intersection for all 7 backbones (`qwen35.py` also supports native `transformers >= 5.2`) |
| `flash-attn` | `>= 2.7` (verified on `2.8.3`, optional) | Enables FlashAttention-2 & varlen `seqused_k` Decode CUDA Graph |
| `triton` | `>= 3.2` (verified on `3.4.0`, optional) | Enables Split-K FlashDecoding kernels for `kv_quant` (KV-4bit) |

## Core Installation

```bash
# 1. Install PyTorch matching your CUDA toolkit (example: CUDA 12.8)
pip install torch --index-url https://download.pytorch.org/whl/cu128

# 2. Install OmniSpeed with HuggingFace & Qwen multimodal helpers
pip install -e ".[hf]"
```

Available optional extras in `pyproject.toml`:
- `.[hf]` (alias `.[qwen]`): `transformers>=4.57.0,<4.58.0`, `accelerate>=1.0.0`, `qwen-vl-utils>=0.0.8`
- `.[audio]`: `soundfile>=0.12.0`, `librosa>=0.10.0` (for real audio file inputs)
- `.[logging]`: `wandb>=0.17.0`, `swanlab>=0.3.0` (for `--report_to wandb|swanlab`)
- `.[dev]`: `pytest>=8.0`, `build>=1.2.0`

## Optional Submodules (Zero Dependency for Core Inference)

Pure Python inference (`omnispeed.apply`), `omnispeed profile`, and `omnispeed analyze` require **zero submodules**. Initialize optional components only when needed:

```bash
# Evaluation (lmms-eval) & Training (ms-swift)
git submodule update --init --recursive
pip install --no-deps -e third_party/frameworks/lmms-eval
pip install --no-deps -e third_party/frameworks/ms-swift

# Native LLaVA-OneVision checkpoints (update = none)
git submodule update --init third_party/backbones/LLaVA-NeXT
pip install --no-deps -e third_party/backbones/LLaVA-NeXT

# Uni³Sim GPU-free hardware simulator (update = none, Linux x86_64 + git-lfs)
git submodule update --init third_party/simulators/uni3sim
```

See [third_party/README.md](../../third_party/README.md) for pinned commits and licenses.
