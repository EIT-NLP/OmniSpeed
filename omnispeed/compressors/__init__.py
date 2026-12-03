# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Layer L3 (`omnispeed.compressors`): PEP 562 lazy algorithms, probes, and `OpImpl` kernels.

Importing `omnispeed` or `omnispeed.compressors` loads zero concrete compressor modules until
explicitly accessed or resolved by `omnispeed.recipe`.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

from omnispeed.compressors._catalog import LAZY_COMPRESSOR_EXPORTS

if TYPE_CHECKING:
    from omnispeed.compressors.ops import (
        ATTN_KEEP_KV_SKIP_OP,
        ATTN_ROUTE_SKIP_OP,
        ATTN_SUBSET_OP,
        COMPACT_SCATTER_OP,
        FFN_SUBSET_OP,
        LINEAR_MERGE_OP,
        OpImpl,
        RESTORE_TOKENS_OP,
        SELECT_TOKENS_OP,
        SUBSET_LINEAR_OP,
        TOKEN_MIX_OP,
    )
    from omnispeed.compressors.ops_attn_pattern import ATTN_PATTERN_OP, AttnHeadPatternGroup
    from omnispeed.compressors.ops_linear_attn import GDN_BUCKET_OP, GDNStateGroupBucket
    from omnispeed.compressors.ops_quant import W4G128_LINEAR_OP, W4G128LinearBackend
    from omnispeed.compressors.probes import AttnMassProbe, HiddenStatsProbe
    from omnispeed.compressors.prune import (
        BifocalPruner,
        FastVPruner,
        SnapKVPruner,
        ToMePruner,
        TokenMergePruner,
        TokenSelectPruner,
    )
    from omnispeed.compressors.quant import WeightQuantCompressor
    from omnispeed.compressors.replace import (
        LowRankFFNReplace,
        LowRankLinear,
        LowRankSwiGLUBranch,
        WindowAttentionReplace,
    )
    from omnispeed.compressors.skip import BlockDropSkip, MWOPCompressor, ShortVSkip

__all__ = [
    "ATTN_KEEP_KV_SKIP_OP",
    "ATTN_PATTERN_OP",
    "ATTN_ROUTE_SKIP_OP",
    "ATTN_SUBSET_OP",
    "AttnHeadPatternGroup",
    "AttnMassProbe",
    "BifocalPruner",
    "BlockDropSkip",
    "COMPACT_SCATTER_OP",
    "FFN_SUBSET_OP",
    "FastVPruner",
    "GDNStateGroupBucket",
    "GDN_BUCKET_OP",
    "HiddenStatsProbe",
    "LINEAR_MERGE_OP",
    "LowRankFFNReplace",
    "LowRankLinear",
    "LowRankSwiGLUBranch",
    "MWOPCompressor",
    "OpImpl",
    "RESTORE_TOKENS_OP",
    "SELECT_TOKENS_OP",
    "SUBSET_LINEAR_OP",
    "ShortVSkip",
    "SnapKVPruner",
    "TOKEN_MIX_OP",
    "ToMePruner",
    "TokenMergePruner",
    "TokenSelectPruner",
    "W4G128LinearBackend",
    "W4G128_LINEAR_OP",
    "WeightQuantCompressor",
    "WindowAttentionReplace",
]


def __getattr__(name: str) -> Any:
    target = LAZY_COMPRESSOR_EXPORTS.get(name)
    if target is None:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    mod_path, attr_name = target
    val = getattr(importlib.import_module(mod_path), attr_name)  # check_public: allow-dynamic-import
    globals()[name] = val
    return val


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
