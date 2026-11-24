#!/usr/bin/env bash
set -euo pipefail

root_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${root_dir}"

export QWEN3_VL_MODEL_PATH="${QWEN3_VL_MODEL_PATH:-}"
: "${QWEN3_VL_MODEL_PATH:?Set QWEN3_VL_MODEL_PATH}"
export OMNISPEED_RUN_DIR="${OMNISPEED_RUN_DIR:-${root_dir}/runs/qwen3_vl_mme}"

exec python -m omnispeed.cli.main eval \
  --config examples/eval/qwen3_vl_mme.yaml \
  "$@"
