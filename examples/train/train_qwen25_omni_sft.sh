#!/usr/bin/env bash
set -euo pipefail

root_dir="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd)"
cd "${root_dir}"

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export QWEN25_OMNI_MODEL_PATH="${QWEN25_OMNI_MODEL_PATH:-}"
: "${QWEN25_OMNI_MODEL_PATH:?Set QWEN25_OMNI_MODEL_PATH}"
export OMNISPEED_TRAIN_DATASET="${OMNISPEED_TRAIN_DATASET:-${root_dir}/examples/train/data/text_sft_smoke.jsonl}"
export OMNISPEED_TRAIN_RUN_DIR="${OMNISPEED_TRAIN_RUN_DIR:-${root_dir}/runs/qwen25_omni_3b_sft}"

exec python -m omnispeed.cli.main train \
  --config examples/train/qwen25_omni_sft.yaml \
  "$@"
