[English](installation.md) | 简体中文

# 安装与兼容矩阵

OmniSpeed 核心包仅依赖 `PyYAML` 与 `typing_extensions`，不会在 `pip install` 时覆盖用户已装好的 CUDA 版 PyTorch。

## 推荐环境矩阵

| 组件 | 推荐版本 | 说明 |
| --- | --- | --- |
| Python | `3.10` – `3.12`（主力验证 `3.11`） | 满足 `pyproject.toml` 要求 |
| PyTorch | `>= 2.6`（实测 `2.8.0+cu128`） | 请先按本机驱动安装对应 CUDA 版本 |
| `transformers` | `>= 4.57.0, < 4.58.0` | 全部 7 大真实基座的共同实测交集（`qwen35.py` 另兼容 `>= 5.2` 原生模块） |
| `flash-attn` | `>= 2.7`（实测 `2.8.3`，可选） | 开启 FlashAttention-2 与变长 `seqused_k` Decode CUDA Graph |
| `triton` | `>= 3.2`（实测 `3.4.0`，可选） | 开启 `kv_quant`（KV-4bit）的 Triton Split-K FlashDecoding 核 |

## 核心安装

```bash
# 1. 安装匹配本机 CUDA 的 PyTorch（示例：CUDA 12.8）
pip install torch --index-url https://download.pytorch.org/whl/cu128

# 2. 安装 OmniSpeed 及 HuggingFace / Qwen 多模态辅助依赖
pip install -e ".[hf]"
```

`pyproject.toml` 提供的可选扩展：
- `.[hf]`（别名 `.[qwen]`）：`transformers>=4.57.0,<4.58.0`、`accelerate>=1.0.0`、`qwen-vl-utils>=0.0.8`
- `.[audio]`：`soundfile>=0.12.0`、`librosa>=0.10.0`（用于真实音频文件输入）
- `.[logging]`：`wandb>=0.17.0`、`swanlab>=0.3.0`（用于 `--report_to wandb|swanlab`）
- `.[dev]`：`pytest>=8.0`、`build>=1.2.0`

## 可选子模块（核心推理零依赖）

纯 Python 推理（`omnispeed.apply`）、`omnispeed profile` 与 `omnispeed analyze` **不依赖任何子模块**。仅在需要对应生态能力时按需初始化：

```bash
# 评测（lmms-eval）与训练（ms-swift）
git submodule update --init --recursive
pip install --no-deps -e third_party/frameworks/lmms-eval
pip install --no-deps -e third_party/frameworks/ms-swift

# 原生 LLaVA-OneVision 源码（update = none）
git submodule update --init third_party/backbones/LLaVA-NeXT
pip install --no-deps -e third_party/backbones/LLaVA-NeXT

# Uni³Sim 免卡硬件仿真器（update = none，需 Linux x86_64 + git-lfs）
git submodule update --init third_party/simulators/uni3sim
```

各子模块固定提交与许可证详见 [third_party/README.zh.md](../../third_party/README.zh.md)。
