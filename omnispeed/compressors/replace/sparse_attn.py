# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Scoped Hilbert patterns and online block-probed sparse attention operators."""

from dataclasses import dataclass, field
import math

import torch
from torch import nn
from torch.nn import functional as F

from omnispeed.compressors.functional import hilbert_order_2d
from omnispeed.compressors.functional.budget import resolve_eligible_layers
from omnispeed.compressors.ops import _call_proj, _update_cache_generic, _apply_attn_gate
from omnispeed.compressors.ops_attn_pattern import CustomAttnPatternHook
from omnispeed.compressors.skip.dynamic_routing import _pools
from omnispeed.compressors.skip.static_schedule import layer_index, scope_mask
from omnispeed.core.compressor import Compressor, SiteBinding
from omnispeed.core.modality import canonical_scope, scope_kv_tags
from omnispeed.core.types import ActionEffectSpec, ConfigValidationError, OpExecutionCount, Region, Replace

__all__ = ["HilbertAReplace", "ZipVLReplace", "AttentionReplaceBase"]


@dataclass
class HilbertAReplace(Compressor):
    """Shifted Hilbert windows, isolated to the named query/key intersection.

    Grid dimensions describe one raster-ordered media unit. Multiple units
    use independent Hilbert ranks. Cross-modal edges remain untouched by
    the runtime's in_scope isolation, and Skip cuts retain final priority.
    """

    layers: tuple[int, ...] | str = "all_full_attn"
    grid_height: int = 2
    grid_width: int = 2
    window_radius: int = 1
    shifted: bool = True
    token_scope: str | tuple[str, ...] = "vision"
    phases: tuple[str, ...] = ("prefill", "train")

    def __post_init__(self):
        self.layers = self.layers if isinstance(self.layers, str) else tuple(self.layers)
        self.phases = tuple(self.phases) if not isinstance(self.phases, str) else (self.phases,)
        self.token_scope = canonical_scope(self.token_scope)
        if min(self.grid_height, self.grid_width) < 1 or self.window_radius < 0:
            raise ConfigValidationError("positive grid dimensions and nonnegative window radius required")

    def bindings(self, spec):
        return tuple(SiteBinding(f"llm.layer.{i}.attn", self.phases, timing="pre",
                                declared_effects=(ActionEffectSpec("replace", target="attn",
                                    replace_kind="pattern_replace", uses_kv_scope=True),))
                     for i in resolve_eligible_layers(spec, self.layers, require_full_attn=True)[0])

    def on_pre_site(self, ctx):
        layer = layer_index(ctx.site)
        mmap = ctx.modality_map
        if ctx.hidden.ndim == 2:
            if mmap.batch_size != 1:
                raise ConfigValidationError("HilbertAReplace requires 3D padded layout when batch_size > 1")
            batch, length = 1, int(ctx.hidden.shape[0])
        else:
            batch, length = int(ctx.hidden.shape[0]), int(ctx.hidden.shape[1])
            if batch != mmap.batch_size:
                raise ConfigValidationError("HilbertAReplace hidden batch does not match ModalityMap.batch_size")
        current = scope_mask(mmap, self.token_scope).view(batch, length)
        prefix_len = ctx.layer_kv_length(layer)
        cur_media = mmap.media_id.to(device=ctx.hidden.device).view(batch, length)
        if prefix_len:
            tags = ctx.layer_kv_scope_tags(layer)
            if tags is None:
                raise ConfigValidationError("HilbertA cached history requires KV scope tags")
            tags = tags.reshape(batch, -1)[:, :prefix_len]
            codes = scope_kv_tags(self.token_scope)
            prefix = torch.ones_like(tags, dtype=torch.bool) if codes is None else torch.zeros_like(tags, dtype=torch.bool)
            for code in codes or ():
                prefix = prefix | (tags == code)
            full = torch.cat((prefix, current), 1)
            full_media = None
        else:
            full = current
            full_media = cur_media
        _, rank = hilbert_order_2d(self.grid_height, self.grid_width, device=ctx.hidden.device, return_rank=True)
        size = self.grid_height * self.grid_width
        ordinal = (full.long().cumsum(1) - 1).clamp_min(0)
        ranks = rank[ordinal.remainder(size)]
        shift = (self.window_radius + 1) // 2 if self.shifted and layer % 2 else 0
        # Non-wrapping shifted Hilbert window buckets (avoids wrap-around pairing of distant corners).
        window = 2 * self.window_radius + 1
        win_id = (ranks + shift) // window
        units = full_media if full_media is not None else (ordinal // size)
        def allow(qs, qe, kv_total):
            if kv_total != full.shape[1]:
                raise ConfigValidationError("HilbertA KV layout changed after hook preparation")
            qw = win_id[:, prefix_len + qs:prefix_len + qe, None]
            return (qw == win_id[:, None, :]) & (
                units[:, prefix_len + qs:prefix_len + qe, None] == units[:, None, :])
        key = ("hilberta", id(self), layer)
        ctx.set_step_artifact(("_custom_attn_hook", ctx.call_key, ctx.site, key), CustomAttnPatternHook(allow_fn=allow))
        return Replace(Region("attn", query_scope=self.token_scope, kv_scope=self.token_scope),
                       "pattern_replace", "custom_pattern", params=(("artifact_key", key),))


def project_attention(hidden, ctx):
    """Managed projections, per-head normalization, RoPE, and replay-safe KV.

    The nested scratch record is seeded before runtime snapshots the context,
    so checkpoint replay sees the original prefix even after later appends.
    """
    b, qlen, _ = hidden.shape
    extra = ctx.extra
    gate_kind = extra.get("attn_output_gate", "none")
    qraw = _call_proj(ctx.q_proj, hidden)
    if gate_kind != "none":
        qraw, gate = qraw.view(b, qlen, ctx.num_heads, 2 * ctx.head_dim).chunk(2, -1)
    else:
        qraw, gate = qraw.view(b, qlen, ctx.num_heads, ctx.head_dim), None
    kraw = _call_proj(ctx.k_proj, hidden).view(b, qlen, ctx.num_kv_heads, ctx.head_dim)
    if ctx.q_norm is not None:
        qraw = ctx.q_norm(qraw)
    if ctx.k_norm is not None:
        kraw = ctx.k_norm(kraw)
    q, k = qraw.transpose(1, 2), kraw.transpose(1, 2)
    v = _call_proj(ctx.v_proj, hidden).view(b, qlen, ctx.num_kv_heads, ctx.head_dim).transpose(1, 2)
    if ctx.apply_rope_fn is not None:
        q, k = ctx.apply_rope_fn(q, k, None, None)
    current_v = v
    if ctx.use_cache and ctx.past_key_values is not None:
        record = ctx.scratch.setdefault("attention", {})
        if ctx.is_replay:
            if "prefix" not in record:
                raise ConfigValidationError("cached replay requires the original request attention scratch")
            old_k, old_v = record["prefix"]
            k, v = torch.cat((old_k, k), 2), torch.cat((old_v, v), 2)
        else:
            k, v = _update_cache_generic(ctx.past_key_values, k, v, ctx.layer_idx)
            prefix = (k[:, :, :k.shape[2] - qlen], v[:, :, :v.shape[2] - qlen])
            record["prefix"] = tuple(t.clone() for t in prefix) if getattr(ctx.past_key_values, "mode", None) == "static" else prefix
    if ctx.capture_qk_cb is not None:
        ctx.capture_qk_cb(q, k)
    repeat = ctx.num_heads // ctx.num_kv_heads
    if repeat != 1:
        k, v, current_v = (t.repeat_interleave(repeat, dim=1) for t in (k, v, current_v))
    return q, k, v, current_v, gate


def attention_bias(ctx, hidden, total):
    """Bottom-right causal mask plus padding and native additive biases."""
    b, qlen, _ = hidden.shape
    dev = hidden.device
    key = torch.arange(total, device=dev)
    query = torch.arange(qlen, device=dev) + total - qlen
    allowed = (key[None, :] <= query[:, None])[None, None].expand(b, 1, -1, -1)
    current_valid = ctx.mmap.valid_mask.view(b, qlen)
    prefix_valid = torch.ones(b, total - qlen, device=dev, dtype=torch.bool)
    if ctx.past_key_values is not None and hasattr(ctx.past_key_values, "get_kv_valid_mask"):
        cached = ctx.past_key_values.get_kv_valid_mask(ctx.layer_idx)
        if cached is not None:
            prefix_valid = cached[:, :total - qlen]
    allowed = allowed & torch.cat((prefix_valid, current_valid), 1)[:, None, None, :]
    bias = torch.zeros((), device=dev, dtype=torch.float32).expand(b, 1, qlen, total)
    base = ctx.base_causal_mask
    if base is not None:
        if base.ndim == 2:
            allowed = allowed & base[:, None, None, :total].bool()
        elif base.ndim == 4:
            base = base[..., -qlen:, :total]
            if base.dtype == torch.bool:
                allowed = allowed & base
            else:
                allowed = allowed & (base > torch.finfo(base.dtype).min * 0.5)
                bias = bias + base.float()
        else:
            raise ConfigValidationError("attention mask must have rank 2 or 4")
    return bias.masked_fill(~allowed, -torch.inf)


def attend(q, k, v, bias, scaling, weights=False):
    has_keys = torch.isfinite(bias).any(-1, keepdim=True)
    if weights:
        logits = q.float() @ k.float().transpose(-1, -2) * scaling + bias
        probs = torch.where(has_keys, logits, 0).softmax(-1) * has_keys
        return (probs.to(v.dtype) @ v), probs
    safe_bias = torch.where(has_keys, bias, 0.0).to(q.dtype)
    out = F.scaled_dot_product_attention(q, k, v, attn_mask=safe_bias, dropout_p=0.0, scale=scaling)
    return out * has_keys.to(out.dtype), None


def finish_attention(context, gate, ctx):
    b, _, qlen, _ = context.shape
    values = _apply_attn_gate(context.transpose(1, 2), gate, ctx.extra.get("attn_output_gate", "none"))
    values = values.reshape(b, qlen, -1)
    if ctx.capture_o_in_cb is not None:
        ctx.capture_o_in_cb(values)
    return _call_proj(ctx.o_proj, values)


def query_partitions(mmap, scope):
    for sample, start, width, visual in _pools(mmap, scope):
        local = visual - start
        marked = torch.zeros(width, device=visual.device, dtype=torch.bool).scatter(0, local, True)
        other = torch.argsort(marked.to(torch.uint8), stable=True)[:width - local.numel()]
        yield sample, local, other


@dataclass
class AttentionReplaceBase(Compressor):
    layers: tuple[int, ...] | str = "all_full_attn"
    token_scope: str | tuple[str, ...] = "vision"
    phases: tuple[str, ...] = ("prefill", "decode", "train")
    _sites: tuple[str, ...] = field(default=(), init=False, repr=False)

    def __post_init__(self):
        self.layers = self.layers if isinstance(self.layers, str) else tuple(self.layers)
        self.phases = tuple(self.phases) if not isinstance(self.phases, str) else (self.phases,)
        self.token_scope = canonical_scope(self.token_scope)

    def _resolve_sites(self, spec):
        return tuple(f"llm.layer.{i}.attn" for i in resolve_eligible_layers(spec, self.layers, require_full_attn=True)[0])

    def bindings(self, spec):
        sites = self._resolve_sites(spec)
        out = tuple(SiteBinding(site, self.phases, timing="pre", autograd="retain",
                                declared_effects=(ActionEffectSpec("replace", target="attn", replace_kind="operator_replace"),))
                    for site in sites)
        self._sites = sites
        return out

    def on_pre_site(self, ctx):
        scratch_key = ("_site_op_scratch", ctx.call_key, ctx.site)
        scratch = ctx.get_step_artifact(scratch_key)
        if scratch is None:
            scratch = {}
            ctx.set_step_artifact(scratch_key, scratch)
        scratch.setdefault("attention", {})
        return Replace(Region("attn"), "operator_replace", type(self).__name__)

    def make_operator(self):
        raise NotImplementedError

    def on_prepare(self, ctx):
        sites = self._sites or self._resolve_sites(ctx.spec)
        self._sites = sites
        for site in sites:
            if ctx.layer_scope is not None and ctx.layer_scope != ("llm", layer_index(site)):
                continue
            ctx.register_operator(site, self.make_operator(), role="attn", full_replace=False)

    def on_teardown(self, ctx):
        for site in self._sites:
            ctx.unregister_operator(site)


class _ZipVLOperator(nn.Module):
    def __init__(self, scope, ratio, block_size, sink_size, local_window):
        super().__init__()
        self.scope, self.ratio, self.block_size = scope, ratio, block_size
        self.sink_size, self.local_window = sink_size, local_window

    def forward_site(self, hidden_states, ctx):
        q, k, v, _, gate = project_attention(hidden_states, ctx)
        bias = attention_bias(ctx, hidden_states, k.shape[-2])
        total, qlen = k.shape[-2], q.shape[-2]
        contexts, all_weights = [], []
        pairs, probes = 0, 0
        for sample, visual, other in query_partitions(ctx.mmap, self.scope):
            result = q.new_zeros((1, ctx.num_heads, qlen, ctx.head_dim))
            weight = q.new_zeros((1, ctx.num_heads, qlen, total)) if ctx.output_attentions else None
            if other.numel():
                out, w = attend(q[sample:sample + 1].index_select(2, other), k[sample:sample + 1],
                                v[sample:sample + 1], bias[sample:sample + 1].index_select(2, other),
                                ctx.scaling, ctx.output_attentions)
                result = result.index_copy(2, other, out)
                if weight is not None:
                    weight = weight.index_copy(2, other, w.to(weight.dtype))
                pairs += ctx.num_heads * other.numel() * total
            for start in range(0, visual.numel(), self.block_size):
                rows = visual[start:start + self.block_size]
                queries = q[sample:sample + 1].index_select(2, rows)
                # The first query is causal for every row in this block. A
                # mean-query probe would leak future token information.
                probe = queries[:, :, :1].float() @ k[sample:sample + 1].float().transpose(-1, -2) * ctx.scaling
                columns = torch.arange(total, device=q.device)
                first = rows[0] + total - qlen
                available = columns <= first
                probe_bias = bias[sample:sample + 1].index_select(2, rows[:1])
                has_probe_keys = torch.isfinite(probe_bias).any(-1, keepdim=True)
                mass = (torch.where(has_probe_keys, probe + probe_bias, 0).softmax(-1)
                        * has_probe_keys).mean(1).squeeze(1)
                mass = torch.nan_to_num(mass).masked_fill(~available, -torch.inf)
                positions = rows + total - qlen
                eff_win = max(1, self.local_window)
                local = ((columns[None, :] <= positions[:, None]) &
                         (columns[None, :] > positions[:, None] - eff_win)).any(0)
                valid_cols = torch.isfinite(bias[sample:sample + 1].index_select(2, rows)).any(2).any(1).squeeze(0)
                mandatory = ((columns < self.sink_size) & valid_cols) | local
                # Union size is bounded by sink_size + rows * eff_win,
                # including noncontiguous visual rows, without scalar reads.
                keep = min(total, max(math.ceil(total * self.ratio), self.sink_size + rows.numel() * eff_win))
                selected = mass.masked_fill(mandatory, torch.inf).topk(keep, dim=-1).indices.sort(-1).values[0]
                sparse_bias = bias[sample:sample + 1].index_select(2, rows).index_select(3, selected)
                out, w = attend(queries, k[sample:sample + 1].index_select(2, selected),
                                v[sample:sample + 1].index_select(2, selected), sparse_bias, ctx.scaling, ctx.output_attentions)
                result = result.index_copy(2, rows, out)
                if weight is not None:
                    full_w = weight.new_zeros((1, ctx.num_heads, rows.numel(), total)).index_copy(3, selected, w.to(weight.dtype))
                    weight = weight.index_copy(2, rows, full_w)
                pairs += ctx.num_heads * rows.numel() * keep
                probes += ctx.num_heads * total
            contexts.append(result)
            if weight is not None:
                all_weights.append(weight)
        ctx.report_op_count(OpExecutionCount("zipvl_attention", "ref", hidden_states.shape[0] * qlen,
                                            hidden_states.shape[0] * qlen, extra=(("attention_pairs", pairs),
                                            ("probe_pairs", probes), ("dense_attention_pairs", q.numel() // ctx.head_dim * total))))
        return finish_attention(torch.cat(contexts), gate, ctx), torch.cat(all_weights) if all_weights else None


@dataclass
class ZipVLReplace(AttentionReplaceBase):
    """Online key selection with dense non-target queries and a causal probe."""

    keep_ratio: float = 0.5
    block_size: int = 16
    sink_size: int = 1
    local_window: int = 1

    def __post_init__(self):
        super().__post_init__()
        if not 0 < self.keep_ratio <= 1 or self.block_size < 1 or min(self.sink_size, self.local_window) < 0:
            raise ConfigValidationError("invalid ZipVL budget or block/window dimensions")

    def make_operator(self):
        return _ZipVLOperator(self.token_scope, self.keep_ratio, self.block_size, self.sink_size, self.local_window)
