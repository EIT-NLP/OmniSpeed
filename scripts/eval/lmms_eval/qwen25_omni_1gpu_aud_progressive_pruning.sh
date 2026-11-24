#!/usr/bin/env bash
set -euo pipefail

script_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
root_dir="$(cd -- "${script_dir}/../../.." && pwd)"
config="${root_dir}/configs/eval/lmms_eval/qwen25_omni_aud_progressive_pruning.yaml"

if [[ ! -f "${config}" ]]; then
  printf 'Missing Progressive Pruning eval config: %s\n' "${config}" >&2
  exit 2
fi

export QWEN25_OMNI_MODEL_PATH="${MODEL_PATH:-${QWEN25_OMNI_MODEL_PATH:-}}"
: "${QWEN25_OMNI_MODEL_PATH:?Set MODEL_PATH or QWEN25_OMNI_MODEL_PATH}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export PYTHONUNBUFFERED=1

cd "${root_dir}"
exec "${PYTHON_BIN:-python}" -m omnispeed.cli.main eval \
  --config "${config}" \
  --num_processes 1 \
  "$@"
