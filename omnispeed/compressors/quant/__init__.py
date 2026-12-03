# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Grouped low-bit quantization compressors (`WeightQuantCompressor`).

Layer L3 (`omnispeed.compressors`): depends ONLY on `omnispeed.core`, `torch`, and stdlib.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from omnispeed.compressors.quant.kv_quant import KVCacheQuantCompressor
from omnispeed.compressors.quant.weight_quant import WeightQuantCompressor

__all__ = ["KVCacheQuantCompressor", "WeightQuantCompressor"]
