# Installation and Environment Validation

English | [简体中文](installation.zh.md)

## Supported Environment

This installation configuration targets Linux x86_64 (glibc ≥2.34), Conda, and NVIDIA GPUs;
tested systems are Ubuntu 22.04 and Red Hat Enterprise Linux 9.6. It uses Python 3.11
and the PyTorch 2.8.0 CUDA 12.8 wheel. Installation itself does not require a GPU. On a cluster, install
on a login node where network access is permitted, then run CUDA checks on an allocated GPU node.

| Component | Pinned version |
| --- | --- |
| Python | 3.11.x |
| PyTorch / torchvision / torchaudio | 2.8.0 / 0.23.0 / 2.8.0, cu128 |
| Transformers / Tokenizers | 4.57.3 / 0.22.2 |
| Datasets / TRL / PEFT | 4.4.1 / 0.19.1 / 0.19.1 |
| FlashAttention / TorchCodec / FFmpeg | 2.8.3 / 0.7.0 / 7.x |
| llmcompressor / compressed-tensors | 0.9.0.5 / 0.13.0 |
| lmms-eval / ms-swift | 0.7.2 / 4.4.0, repository-pinned forks |

Compression tools use pinned versions compatible with the current framework. llmcompressor 0.15.0 requires
Transformers ≥5.15, whereas the current ms-swift fork requires <5.13; upgrading directly to the latest version is outside
this environment's compatibility scope. Python 3.11 is the release-environment choice; it does not mean that both older compression tools
listed above themselves require Python ≥3.11. Key compatibility constraints are in `constraints/unified-cu128.txt`;
`constraints/linux-py311-cu128.lock.txt` pins transitive dependencies from the validated environment. The installer applies both.
The Conda configuration pins Python 3.11.18, pip 26.2.2, and FFmpeg 7.1.1.

Installation includes the framework, training entry points, image/audio/video processing, LLaVA-OneVision, and two compression tools.
Basic `pip install -e .` installs only lightweight framework dependencies; use the complete environment entry point on this page for models, evaluation, and training.
lmms-eval installs the `audio,video` extras. Tasks requiring external services, browsers, or specific metrics
need additional installation according to their task documentation, under the same constraints. DeepSpeed distributed training is not included by default.
Validation of compression-tool coexistence and standalone quantization does not establish an OmniSpeed quantization pipeline.

## One-command Installation

Prepare Conda, Git, access to PyPI / the PyTorch wheel index / GitHub, and writable environment
and temporary directories. PyTorch and CUDA libraries are large; at least 30 GB of free space is recommended before installation.
The script disables pip's download cache. It uses a prebuilt FlashAttention wheel, without compiling CUDA extensions locally.
GPU nodes require an NVIDIA driver compatible with this CUDA runtime; the CUDA check determines the final result.

```bash
git clone --recurse-submodules https://github.com/EIT-NLP/OmniSpeed.git
cd OmniSpeed
bash scripts/setup/install.sh OmniSpeed
conda activate OmniSpeed
```

For an existing checkout, first run `git submodule update --init --recursive`.
The installer locates source relative to itself, independently of the caller's working directory.
You may change the environment name, but each independent development checkout should have its own environment. The script creates a missing environment;
an existing one must use Python 3.11 and already contain FFmpeg 7. Do not point it at an environment used by another project.
Rerun the same command after an interrupted network download.

If a non-interactive shell cannot find Conda, specify the existing installation explicitly:

```bash
CONDA_EXE=/path/to/miniconda3/bin/conda bash scripts/setup/install.sh OmniSpeed
```

By default, the script downloads a FlashAttention wheel matching Python 3.11, Torch 2.8, and the C++ ABI
from the official release. If GitHub downloads are restricted, place the same wheel on the server first and specify:

```bash
FLASH_ATTN_WHEEL=/absolute/path/to/flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp311-cp311-linux_x86_64.whl \
  bash scripts/setup/install.sh OmniSpeed
```

The ABI must match `python -c 'import torch; print(torch._C._GLIBCXX_USE_CXX11_ABI)'`.
This changes only the wheel's download location; other dependencies still require network access.

### Restricted Networks

If the compute container cannot directly reach package sources, prepare an administrator-approved HTTPS download proxy and pass its settings to the installer:

```bash
HTTPS_PROXY=http://127.0.0.1:16883 HTTP_PROXY=http://127.0.0.1:16883 \
  CONDA_EXE=/path/to/miniconda3/bin/conda bash scripts/setup/install.sh OmniSpeed
```

The port above is only an example; an actual proxy must listen there. If downloading through your own connected machine is permitted, start
a temporary proxy in the local repository, then use another terminal for SSH forwarding:

```bash
# Local terminal 1: prints PORT=<local_port>; keep running
python scripts/setup/download_proxy.py
# Local terminal 2: replace LOCAL_PORT and SSH_TARGET; remote port 16883 must be free
ssh -NT -o ExitOnForwardFailure=yes -R 127.0.0.1:16883:127.0.0.1:LOCAL_PORT SSH_TARGET
```

Then run the proxy installation command above on the server. The proxy listens only on localhost, forwards only HTTPS CONNECT,
and does not decrypt TLS. Keep both local terminals open during downloads; close each with Ctrl-C when installation finishes.
The installed environment and offline diagnostics do not depend on the proxy. The installer neither changes global proxy settings nor disables TLS certificate verification.

Conda base dependencies use `requirements/conda-linux.txt` with explicit `--override-channels`;
this avoids accidentally merging the machine's existing defaults channel and does not depend on how different Conda versions handle YAML
`nodefaults`.

## Step-by-step Installation

The one-command entry point performs the steps below; use them for cluster installation troubleshooting. Always run from the repository root:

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

LLaVA uses this repository fork's `ms-swift` extra. Do not install its old `train` extra, which pins a different
Torch/Transformers stack. All editable installations must point to the current checkout; the checker verifies actual source paths.

The official Decord 0.6.0 Linux wheel incorrectly labels its contents `cp36-cp36m`, inconsistent with its `py3-none` filename,
causing `pip check` to report an unsupported platform ([upstream issue](https://github.com/dmlc/decord/issues/366)).
The installer corrects this tag, rebuilds the wheel's RECORD using `wheel pack`, and reinstalls it;
it does not alter Decord Python code or shared libraries.
The checker also performs real Decord video decoding; tag correction is not a substitute for runtime validation.

## Validation Coverage

The installer automatically runs `pip check` and two diagnostic scripts. Diagnostics do not download models or datasets and include:

- Pinned versions, editable source paths, and torchvision/FlashAttention extension imports.
- compressed-tensors sparse tensor save/load; llmcompressor W8A16 quantization of a random tiny Llama,
  saving, and forward execution after reloading with Transformers.
- FFmpeg generation of small audio/video files and actual TorchCodec decoding.
- The lmms-eval plugin and ms-swift's four backbone loaders and training entry point.

Additionally, on an allocated GPU, run:

```bash
CUDA_VISIBLE_DEVICES=0 python scripts/diagnostics/validate_environment.py --cuda
```

This compares FlashAttention with PyTorch SDPA numerically and performs backpropagation. Slurm jobs must respect the cluster-assigned
`CUDA_VISIBLE_DEVICES`; do not run CUDA checks on login nodes or directly select unallocated devices.
These checks validate installation and small-scale execution, not real-model evaluation or full training.

With an existing interactive Slurm allocation, run checks in the allocated compute node's shell.
First confirm `hostname`, `SLURM_JOB_ID`, and assigned visible devices; a login-node shell does not automatically acquire compute resources:

```bash
conda activate OmniSpeed
cd /path/to/OmniSpeed
python -m pip check
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python scripts/diagnostics/validate_environment.py --cuda
python scripts/diagnostics/validate_framework_integrations.py
```

Commands retain scheduler-assigned visible devices. When narrowing to one GPU, select only an idle GPU within the current allocation.

On clusters using batch jobs, submit the five-minute, single-GPU template from the repository root:

```bash
mkdir -p outputs/environment
sbatch --partition=YOUR_GPU_PARTITION scripts/setup/validate_slurm.sh OmniSpeed
```

Choose the partition, add `--account`, and adjust resources according to cluster requirements.
Check completion with `sacct -j JOB_ID --format=JobID,State,ExitCode` and read
`outputs/environment/slurm-JOB_ID.log`. Submission or queueing does not establish successful CUDA validation.

You can also run the existing repository CPU tests:

```bash
OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python -m pytest tests/unit tests/contract \
  tests/integration/test_datasets_audio_cpu.py \
  tests/integration/test_ms_swift_compression_session_cpu.py \
  tests/integration/test_qwen25_omni_audio_compression_cpu.py \
  tests/integration/test_projector_qwen25_vl_positions_cpu.py \
  tests/integration/test_projector_qwen3_vl_positions_cpu.py \
  tests/integration/test_projector_llava_onevision_positions_cpu.py -q
```

## Datasets 4 Differences

This environment pins Datasets 4.4.1. The framework's lmms-eval entry point supports `AudioDecoder`,
mixes multiple channels to mono, and resamples to
the processor's required rate; the regression uses a real Datasets audio column.
Datasets 4 no longer executes legacy remote dataset Python scripts (see the [upstream 4.0 release notes](https://github.com/huggingface/datasets/releases/tag/4.0.0)). Tasks using Parquet/JSON/Arrow data remain
supported; datasets relying on old scripts must first be converted into data files. `trust_remote_code=True` cannot restore that support.
Follow individual task documentation for dataset downloads, authorization, and preparation.
