# 安装与环境验证

[English](installation.md) | 简体中文

## 支持范围

这份安装配置面向 Linux x86_64（glibc ≥2.34）、Conda 和 NVIDIA GPU；
实测系统为 Ubuntu 22.04 和 Red Hat Enterprise Linux 9.6。Python 使用 3.11；
PyTorch 使用 2.8.0 的 CUDA 12.8 wheel。安装过程本身不需要 GPU，集群上可以先在
允许联网的登录节点安装，再在分配到的 GPU 节点运行 CUDA 检查。

| 组件 | 固定版本 |
| --- | --- |
| Python | 3.11.x |
| PyTorch / torchvision / torchaudio | 2.8.0 / 0.23.0 / 2.8.0，cu128 |
| Transformers / Tokenizers | 4.57.3 / 0.22.2 |
| Datasets / TRL / PEFT | 4.4.1 / 0.19.1 / 0.19.1 |
| FlashAttention / TorchCodec / FFmpeg | 2.8.3 / 0.7.0 / 7.x |
| llmcompressor / compressed-tensors | 0.9.0.5 / 0.13.0 |
| lmms-eval / ms-swift | 0.7.2 / 4.4.0，仓库固定的 fork |

压缩工具使用与当前框架兼容的固定版本。llmcompressor 0.15.0 要求
Transformers ≥5.15，而当前 ms-swift fork 要求 <5.13；直接升级到最新版不属于
这套环境的兼容范围。Python 3.11 是发布环境的选择，并不表示上表两个旧版压缩工具
自身都要求 Python ≥3.11。关键兼容约束见 `constraints/unified-cu128.txt`；
`constraints/linux-py311-cu128.lock.txt` 固定已验证环境的传递依赖，安装入口同时应用两者。
Conda 配置固定 Python 3.11.18、pip 26.2.2 和 FFmpeg 7.1.1。

安装包含框架、训练入口、图像/音频/视频处理、LLaVA-OneVision，以及两个压缩工具。
基础 `pip install -e .` 只安装轻量框架依赖；模型运行、评测和训练使用本页的完整环境入口。
lmms-eval 安装 `audio,video` extras；依赖外部服务、浏览器或特定评测指标的额外任务
需要按相应任务说明补装，并继续使用同一约束。DeepSpeed 分布式训练不包含在默认配置中。
压缩工具共存及独立量化测试的验证，不等于 OmniSpeed 已实现量化 pipeline。

## 一次安装

先准备 Conda、Git、可访问 PyPI / PyTorch wheel index / GitHub 的网络，以及可写的环境
目录和临时目录。PyTorch 和 CUDA 库体积较大，建议安装前保留至少 30 GB 可用空间。
脚本关闭 pip 下载缓存。使用预编译 FlashAttention wheel，不需要本地编译 CUDA 扩展。
GPU 节点需要支持这套 CUDA runtime 的 NVIDIA 驱动；最终以 CUDA 检查结果为准。

```bash
git clone --recurse-submodules https://github.com/EIT-NLP/OmniSpeed.git
cd OmniSpeed
bash scripts/setup/install.sh OmniSpeed
conda activate OmniSpeed
```

若已有 checkout，先执行 `git submodule update --init --recursive`。
安装脚本依据自身位置查找源码，不依赖调用时的工作目录。
环境名可以替换，但每个独立开发 checkout 应使用独立环境。脚本会创建缺失的环境；
已有环境必须为 Python 3.11，并已安装 FFmpeg 7。不要将其指向其他项目使用的环境。
中途网络失败后可以重跑同一命令。

非交互 shell 找不到 Conda 时，显式指定已有安装：

```bash
CONDA_EXE=/path/to/miniconda3/bin/conda bash scripts/setup/install.sh OmniSpeed
```

脚本默认从官方 release 下载匹配 Python 3.11、Torch 2.8 和 C++ ABI 的 FlashAttention
wheel。GitHub 下载受限时，可以先将同一个 wheel 放到服务器，再指定：

```bash
FLASH_ATTN_WHEEL=/absolute/path/to/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp311-cp311-linux_x86_64.whl \
  bash scripts/setup/install.sh OmniSpeed
```

ABI 应与 `python -c 'import torch; print(torch._C._GLIBCXX_USE_CXX11_ABI)'` 一致。
这只替代 wheel 的下载位置，其他依赖仍需联网获取。

### 受限网络

如果计算容器不能直连软件源，先准备管理员允许的 HTTPS 下载代理，然后把代理设置传给安装入口：

```bash
HTTPS_PROXY=http://127.0.0.1:16883 HTTP_PROXY=http://127.0.0.1:16883 \
  CONDA_EXE=/path/to/miniconda3/bin/conda bash scripts/setup/install.sh OmniSpeed
```

上例端口只是示例，必须有实际代理监听。如果允许通过自己的联网机器下载，可在本机仓库启动
临时代理，然后另开终端做 SSH 转发：

```bash
# 本机终端一：打印 PORT=<本机端口>，保持运行
python scripts/setup/download_proxy.py
# 本机终端二：替换 LOCAL_PORT 和 SSH_TARGET；远端 16883 必须空闲
ssh -NT -o ExitOnForwardFailure=yes -R 127.0.0.1:16883:127.0.0.1:LOCAL_PORT SSH_TARGET
```

随后在服务器执行前面的代理安装命令。代理只监听 localhost，仅转发 HTTPS CONNECT，
不解密 TLS。下载过程中保持两个本机终端；安装完成后分别按 Ctrl-C 关闭。
已安装的环境和离线诊断不依赖代理。安装脚本不改全局代理设置，不关闭 TLS 证书校验。

Conda 基础依赖使用 `requirements/conda-linux.txt` 和显式 `--override-channels`；
这样不会意外合并机器已有的 defaults channel，也不依赖不同 Conda 版本对 YAML
`nodefaults` 的处理。

## 分步安装

一键入口中的实际步骤如下，可用于集群安装排错。始终从仓库根目录执行：

```bash
conda create --override-channels -c conda-forge -n OmniSpeed --file requirements/conda-linux.txt -y
conda activate OmniSpeed
export PIP_NO_CACHE_DIR=1
python -m pip install -c constraints/unified-cu128.txt \
  -c constraints/linux-py311-cu128.lock.txt \
  torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements/unified-cu128.txt \
  -e . -e './third_party/frameworks/lmms-eval[audio,video]' \
  -e ./third_party/frameworks/ms-swift \
  -e './third_party/backbones/LLaVA-NeXT[ms-swift]'
ABI=$(python -c 'import torch; print(str(torch._C._GLIBCXX_USE_CXX11_ABI).upper())')
python -m pip install -c constraints/unified-cu128.txt \
  "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3%2Bcu12torch2.8cxx11abi${ABI}-cp311-cp311-linux_x86_64.whl"
python scripts/setup/install_decord_wheel.py
python -m pip check
python scripts/diagnostics/validate_environment.py
python scripts/diagnostics/validate_framework_integrations.py
```

LLaVA 使用本仓库 fork 的 `ms-swift` extra。不要安装其旧版 `train` extra，后者固定了另一套
Torch/Transformers。所有 editable 安装都应指向当前 checkout；检查脚本会验证真实源码路径。

Decord 0.6.0 的官方 Linux wheel 内部错误标注了 `cp36-cp36m`，与其 `py3-none` 文件名不一致，
会导致 `pip check` 报平台不支持（[上游问题](https://github.com/dmlc/decord/issues/366)）。
安装入口修正这一标签，并使用 `wheel pack` 重建 wheel 的 RECORD 后重装；
不改 Decord 的 Python 代码或动态库。
检查脚本还会实际运行 Decord 视频解码，不以标签修正代替运行验证。

## 验证内容

安装脚本自动运行 `pip check` 和两个诊断脚本。诊断不下载模型或数据集，包含：

- 固定版本、editable 源码路径、torchvision 和 FlashAttention 扩展导入。
- compressed-tensors 稀疏张量保存/加载，llmcompressor 对随机 tiny Llama 的 W8A16 量化、
  保存和 Transformers 重新加载后的 forward。
- FFmpeg 生成小型音频/视频文件，TorchCodec 实际解码。
- lmms-eval 插件以及 ms-swift 四种 backbone loader 和训练入口。

在分配到的 GPU 上额外运行：

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/diagnostics/validate_environment.py --cuda
```

此检查比较 FlashAttention 与 PyTorch SDPA 的数值，并执行反向传播。Slurm 作业应遵从集群
分配的 `CUDA_VISIBLE_DEVICES`，不要在登录节点运行 CUDA 检查或直接选择未分配的设备。
这些检查验证安装和小规模运行，不代替真实模型评测或完整训练。

已有 Slurm 交互式分配时，在获分配的计算节点 shell 中运行检查。
先确认 `hostname`、`SLURM_JOB_ID` 和分配的可见设备；登录节点 shell 不会自动获得计算资源：

```bash
conda activate OmniSpeed
cd /path/to/OmniSpeed
python -m pip check
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python scripts/diagnostics/validate_environment.py --cuda
python scripts/diagnostics/validate_framework_integrations.py
```

命令沿用调度器设置的可见设备；需要缩小到单卡时，只能从当前分配中的空闲 GPU 选择。

其他采用批任务的集群可使用五分钟、单 GPU 的模板，从仓库根目录提交：

```bash
mkdir -p outputs/environment
sbatch --partition=YOUR_GPU_PARTITION scripts/setup/validate_slurm.sh OmniSpeed
```

按所在集群要求选择分区、补充 `--account` 并调整资源。
用 `sacct -j JOB_ID --format=JobID,State,ExitCode` 确认结束状态，并阅读
`outputs/environment/slurm-JOB_ID.log`。提交成功或排队不等于 CUDA 验证通过。

可进一步运行仓库现有 CPU 测试：

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m pytest tests/unit tests/contract \
  tests/integration/test_datasets_audio_cpu.py \
  tests/integration/test_ms_swift_compression_session_cpu.py \
  tests/integration/test_qwen25_omni_audio_compression_cpu.py \
  tests/integration/test_projector_qwen25_vl_positions_cpu.py \
  tests/integration/test_projector_qwen3_vl_positions_cpu.py \
  tests/integration/test_projector_llava_onevision_positions_cpu.py -q
```

## Datasets 4 的差异

本环境固定 Datasets 4.4.1。框架的 lmms-eval 入口支持 `AudioDecoder`，
将多声道混为单声道并重采样到
processor 所需采样率；对应回归使用真实的 Datasets 音频列。
Datasets 4 不再执行旧的远端 dataset Python 脚本（见 [上游 4.0 发布说明](https://github.com/huggingface/datasets/releases/tag/4.0.0)）。使用 Parquet/JSON/Arrow 数据的任务可继续
使用；仍依赖旧脚本的数据集需要先转换为数据文件，不能靠 `trust_remote_code=True` 恢复支持。
不同评测集的下载、授权和数据准备仍按各任务文档处理。
