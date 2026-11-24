#!/usr/bin/env bash
# Linux x86_64: create/reuse the named Conda environment and install this checkout.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)
env_name=${1:-OmniSpeed}
if [[ $# -gt 1 || "$env_name" == --help ]]; then
    echo "Usage: bash scripts/setup/install.sh [CONDA_ENV_NAME]"
    echo "Optional: CONDA_EXE=/path/to/conda; FLASH_ATTN_WHEEL=/path/to/matching.whl"
    exit 0
fi
[[ $(uname -s) == Linux && $(uname -m) == x86_64 ]] || {
    echo 'This installation profile supports Linux x86_64.' >&2; exit 1;
}
cd "$root"
for source in third_party/frameworks/lmms-eval third_party/frameworks/ms-swift third_party/backbones/LLaVA-NeXT; do
    [[ -f "$source/pyproject.toml" || -f "$source/setup.py" ]] || {
        echo "Missing $source. Run: git submodule update --init --recursive" >&2; exit 1;
    }
done
conda_exe=${CONDA_EXE:-$(command -v conda || true)}
[[ -n "$conda_exe" ]] || { echo 'Initialize Conda or set CONDA_EXE first.' >&2; exit 1; }
eval "$("$conda_exe" shell.bash hook)"
if ! conda activate "$env_name" 2>/dev/null; then
    conda create --override-channels -c conda-forge --name "$env_name" \
        --file requirements/conda-linux.txt --yes
    conda activate "$env_name"
fi
python -c 'import sys; assert sys.version_info[:2] == (3,11), "Use a fresh Python 3.11 environment"'
ffmpeg -version >/dev/null
export PIP_NO_CACHE_DIR=1
python -m pip install -c constraints/unified-cu128.txt \
    -c constraints/linux-py311-cu128.lock.txt \
    torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements/unified-cu128.txt \
    -e . -e './third_party/frameworks/lmms-eval[audio,video]' \
    -e ./third_party/frameworks/ms-swift \
    -e './third_party/backbones/LLaVA-NeXT[ms-swift]'
abi=$(python -c 'import torch; print(str(torch._C._GLIBCXX_USE_CXX11_ABI).upper())')
wheel="https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3%2Bcu12torch2.8cxx11abi${abi}-cp311-cp311-linux_x86_64.whl"
python -m pip install -c constraints/unified-cu128.txt "${FLASH_ATTN_WHEEL:-$wheel}"
python scripts/setup/install_decord_wheel.py
python -m pip check
python scripts/diagnostics/validate_environment.py
python scripts/diagnostics/validate_framework_integrations.py
echo "Installed into $CONDA_PREFIX from $root"
echo "GPU check (on an allocated GPU): conda run -n $env_name python scripts/diagnostics/validate_environment.py --cuda"
