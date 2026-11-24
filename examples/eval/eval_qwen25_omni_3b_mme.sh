#!/usr/bin/env bash
set -euo pipefail

root_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${root_dir}"

export QWEN25_OMNI_MODEL_PATH="${QWEN25_OMNI_MODEL_PATH:-}"
: "${QWEN25_OMNI_MODEL_PATH:?Set QWEN25_OMNI_MODEL_PATH}"
export OMNISPEED_RUN_DIR="${OMNISPEED_RUN_DIR:-${root_dir}/runs/qwen25_omni_3b_mme}"

exec python -m omnispeed.cli.main eval \
  --config examples/eval/qwen25_omni_3b_mme.yaml \
  --sample_limit 100 \
  "$@"
