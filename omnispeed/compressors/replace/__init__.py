# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Managed `Replace` compressors (`WindowAttentionReplace` & `LowRankFFNReplace`).

Layer L3 (`omnispeed.compressors`): depends ONLY on `omnispeed.core`, `torch`, and stdlib.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from omnispeed.compressors.replace.low_rank_ffn import (
    LowRankFFNReplace,
    LowRankLinear,
    LowRankSwiGLUBranch,
)
from omnispeed.compressors.replace.window import WindowAttentionReplace

__all__ = [
    "LowRankFFNReplace",
    "LowRankLinear",
    "LowRankSwiGLUBranch",
    "WindowAttentionReplace",
]
