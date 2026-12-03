# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Linear visual self-updates with full causal attention for text queries."""

from dataclasses import dataclass
import math

import torch
from torch import nn

from omnispeed.compressors.replace.sparse_attn import (
    AttentionReplaceBase, attend, attention_bias, finish_attention, project_attention, query_partitions,
)
from omnispeed.core.types import ConfigValidationError, OpExecutionCount

__all__ = ["DAttnReplace"]


class _DecomposedOperator(nn.Module):
    def __init__(self, scope, alpha):
        super().__init__()
        self.scope, self.alpha = scope, alpha

    def forward_site(self, hidden_states, ctx):
        q, k, v, current_v, gate = project_attention(hidden_states, ctx)
        total, qlen = k.shape[-2], q.shape[-2]
        bias = attention_bias(ctx, hidden_states, total)
        contexts, all_weights = [], []
        pairs, diagonal = 0, 0
        for sample, visual, other in query_partitions(ctx.mmap, self.scope):
            result = q.new_zeros((1, ctx.num_heads, qlen, ctx.head_dim))
            weights = q.new_zeros((1, ctx.num_heads, qlen, total)) if ctx.output_attentions else None
            if other.numel():
                out, w = attend(q[sample:sample + 1].index_select(2, other), k[sample:sample + 1],
                                v[sample:sample + 1], bias[sample:sample + 1].index_select(2, other),
                                ctx.scaling, ctx.output_attentions)
                result = result.index_copy(2, other, out)
                if weights is not None:
                    weights = weights.index_copy(2, other, w.to(weights.dtype))
                pairs += ctx.num_heads * other.numel() * total
            if visual.numel():
                result = result.index_copy(2, visual, self.alpha * current_v[sample:sample + 1].index_select(2, visual))
                diagonal += ctx.num_heads * visual.numel()
                if weights is not None:
                    keys = visual + total - qlen
                    local = weights.new_zeros((1, ctx.num_heads, visual.numel(), total))
                    local = local.scatter(3, keys[None, None, :, None].expand(1, ctx.num_heads, -1, 1), self.alpha)
                    weights = weights.index_copy(2, visual, local)
            contexts.append(result)
            if weights is not None:
                all_weights.append(weights)
        ctx.report_op_count(OpExecutionCount("d_attn_attention", "ref", hidden_states.shape[0] * qlen,
                                            hidden_states.shape[0] * qlen, extra=(("attention_pairs", pairs),
                                            ("diagonal_updates", diagonal),
                                            ("dense_attention_pairs", q.numel() // ctx.head_dim * total))))
        return finish_attention(torch.cat(contexts), gate, ctx), torch.cat(all_weights) if all_weights else None


@dataclass
class DAttnReplace(AttentionReplaceBase):
    """Replace visual quadratic attention by alpha * V, then the native O.

    Non-target and protected queries retain full causal attention over every
    key, including visual keys. KV projection and cache visibility are full
    length in prefill and decode. This clean-room variant uses a fixed alpha
    and reports the exact dense text pairs and linear visual updates.
    """

    alpha: float = 1.0

    def __post_init__(self):
        super().__post_init__()
        if not math.isfinite(self.alpha):
            raise ConfigValidationError("D-Attn alpha must be finite")

    def make_operator(self):
        return _DecomposedOperator(self.token_scope, self.alpha)
