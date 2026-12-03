# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Recoverable visual routing, calibrated exits, and prepared trainable gates."""

from dataclasses import dataclass, field
import math

import torch
from torch import nn
from torch.nn import functional as F

from omnispeed.compressors.functional import dynamic_token_route_mask
from omnispeed.compressors.functional.budget import resolve_eligible_layers
from omnispeed.compressors.skip.static_schedule import layer_index, scope_mask, select_visual
from omnispeed.core.compressor import Compressor, SiteBinding
from omnispeed.core.modality import canonical_scope, resolve_target_modalities
from omnispeed.core.types import ActionEffectSpec, ConfigValidationError, LLM_ATTN_QK, Region, Replace, Skip

__all__ = ["RerouteCompressor", "ToDRECompressor", "VisiPrunerOpCompressor", "GroupRouteCompressor",
           "AdaVSkipCompressor"]


def _pools(mmap, token_scope):
    """Yield sample-local unprotected pools with host-known cardinalities."""
    mask = scope_mask(mmap, token_scope) & ~mmap.protected
    codes = resolve_target_modalities(token_scope)
    counts = mmap.host_sample_valid_counts
    if counts is None:
        if mmap.batch_size != 1:
            raise ConfigValidationError("routing requires host per-sample counts")
        fallback_c = mmap.host_valid_count if mmap.host_valid_count is not None else mmap.seq_len
        if fallback_c is None:
            raise ConfigValidationError("routing requires host_valid_count or seq_len")
        counts = (int(fallback_c),)
    prot_counts = mmap.host_sample_protected_counts
    start = 0
    for sample, count in enumerate(counts):
        width = int(mmap.seq_len) if mmap.layout == "padded_3d" else int(count)
        if codes is None:
            if mmap.host_modality_counts:
                amount = mmap.count(tuple(mmap.host_modality_counts), sample=sample, unprotected=True)
                if amount is None and mmap.batch_size == 1:
                    amount = mmap.count(tuple(mmap.host_modality_counts), unprotected=True)
            else:
                p_c = int(prot_counts[sample]) if prot_counts is not None else (int(mmap.host_protected_count) if mmap.batch_size == 1 else None)
                amount = max(0, int(count) - p_c) if p_c is not None else None
        else:
            amount = mmap.count(codes, sample=sample, unprotected=True)
            if amount is None and mmap.batch_size == 1:
                amount = mmap.count(codes, unprotected=True)
        if amount is None:
            raise ConfigValidationError("routing requires host unprotected modality counts")
        pool = torch.argsort((~mask[start:start + width]).to(torch.uint8), stable=True)[:int(amount)] + start
        yield sample, start, width, pool
        start += width


def _route(scores, mmap, scope, keep_count, keep_ratio):
    parts = []
    for _, _, _, pool in _pools(mmap, scope):
        n = pool.numel()
        k = min(n, keep_count if keep_count is not None else math.ceil(n * keep_ratio))
        skip, _ = dynamic_token_route_mask(scores.reshape(-1).index_select(0, pool), k)
        parts.append(pool.index_select(0, skip))
    return torch.cat(parts) if parts else torch.empty(0, device=scores.device, dtype=torch.int64)


def _skip(target, scope):
    return Skip(Region(target, token_scope=scope), kv_mode=None if target == "ffn" else "keep")


def _binding(layer, target, phases, **kwargs):
    return SiteBinding(f"llm.layer.{layer}.{target}", phases, timing="pre", **kwargs)


@dataclass
class RerouteCompressor(Compressor):
    """Keep an exact visual budget per sample; non-route layers recover naturally."""

    route_layers: tuple[int, ...] = (1,)
    recovery_layers: tuple[int, ...] = ()
    keep_count: int | None = None
    keep_ratio: float = 0.5
    deviation_weight: float = 1.0
    token_scope: str | tuple[str, ...] = "vision"
    phases: tuple[str, ...] = ("prefill", "train")

    def __post_init__(self):
        self.route_layers, self.recovery_layers = tuple(self.route_layers), tuple(self.recovery_layers)
        self.token_scope = canonical_scope(self.token_scope)
        self.phases = (self.phases,) if isinstance(self.phases, str) else tuple(self.phases)
        if not 0 <= self.keep_ratio <= 1 or (self.keep_count is not None and self.keep_count < 0):
            raise ConfigValidationError("invalid routing budget")
        if self.deviation_weight < 0:
            raise ConfigValidationError("deviation_weight must be nonnegative")

    def bindings(self, spec):
        layers, _ = resolve_eligible_layers(spec, self.route_layers)
        resolve_eligible_layers(spec, self.recovery_layers)
        return tuple(_binding(i, "block", self.phases,
                              declared_effects=(ActionEffectSpec("skip", target="block", kv_mode="keep"),))
                     for i in layers if i not in self.recovery_layers)

    def on_pre_site(self, ctx):
        x = ctx.hidden.reshape(-1, ctx.hidden.shape[-1]).float()
        layer = layer_index(ctx.site)
        step_id = id(ctx.modality_map)
        hist = ctx.state.setdefault("reroute_hist", {})
        if ctx.state.get("reroute_step") != step_id:
            hist.clear()
            ctx.state["reroute_step"] = step_id
        prev_layers = [l for l in hist if l < layer]
        previous = hist[max(prev_layers)] if prev_layers else None
        score = x.square().mean(-1)
        if previous is not None and previous.shape == x.shape:
            score = score + self.deviation_weight * (x - previous).square().mean(-1)
        if layer not in hist:
            hist[layer] = x.detach()
        ctx.state["previous"] = hist[layer]
        return _skip("block", _route(score, ctx.modality_map, self.token_scope, self.keep_count, self.keep_ratio))


@dataclass
class ToDRECompressor(Compressor):
    """Calibrated zero-sync exit; optional measured dual-attention thresholds.

    Dynamic decisions are made after the candidate attention and take effect
    at the next block. Each batch member has independent exit state.
    """

    exit_layer: int = 2
    prune_layer: int = 1
    keep_ratio: float = 0.5
    candidate_layers: tuple[int, ...] = ()
    text_threshold: float = 0.1
    vision_threshold: float = 0.1
    allow_sync: bool = False
    token_scope: str | tuple[str, ...] = "vision"
    phases: tuple[str, ...] = ("prefill", "train")
    _candidates: tuple[int, ...] = field(default=(), init=False, repr=False)

    def __post_init__(self):
        self.candidate_layers = tuple(self.candidate_layers)
        self.token_scope = canonical_scope(self.token_scope)
        self.phases = tuple(self.phases) if not isinstance(self.phases, str) else (self.phases,)
        if self.exit_layer < 0 or self.prune_layer < 0 or not 0 < self.keep_ratio <= 1:
            raise ConfigValidationError("invalid ToDRE schedule or budget")

    def bindings(self, spec):
        layers, _ = resolve_eligible_layers(spec, "all")
        if self.exit_layer > len(layers):
            raise ConfigValidationError(f"ToDRE exit_layer={self.exit_layer} exceeds depth {len(layers)}")
        resolve_eligible_layers(spec, (self.prune_layer,))
        self._candidates = tuple(i for i in resolve_eligible_layers(
            spec, self.candidate_layers or "all_full_attn", require_full_attn=True)[0]
            if i < self.exit_layer) if self.allow_sync else ()
        out = []
        for i in layers:
            effects = [] if i in self._candidates else [ActionEffectSpec("skip", target="block", kv_mode="keep")]
            if i == self.prune_layer and self.keep_ratio < 1:
                effects.insert(0, ActionEffectSpec("token_prune"))
            out.append(_binding(i, "block", self.phases, declared_effects=tuple(effects),
                                mode="composable" if effects else "read_only"))
        for i in self._candidates:
            # Candidate layers need signals, which cannot coexist with block
            # Skip. Equivalent paired sublayer skips preserve both residuals.
            for target in ("attn", "ffn"):
                out.append(_binding(i, target, self.phases, declared_effects=(ActionEffectSpec(
                    "skip", target=target, kv_mode="keep" if target == "attn" else None),)))
            out.append(SiteBinding(f"llm.layer.{i}.attn", self.phases, timing="post",
                                   mode="read_only", signals=(LLM_ATTN_QK,)))
        return tuple(out)

    def on_pre_site(self, ctx):
        layer = layer_index(ctx.site)
        target = ctx.site.rsplit(".", 1)[-1]
        mmap = ctx.modality_map
        if target == "block" and layer == 0:
            ctx.state.pop("exited", None)
            ctx.state.pop("active_exit", None)
        if target != "block":
            if "active_exit" not in ctx.state:
                return None
            mask = scope_mask(mmap, self.token_scope) & ctx.state["active_exit"].index_select(0, mmap.sample_id.long())
            return _skip(target, mask)
        if self.allow_sync and "exited" in ctx.state:
            ctx.state["active_exit"] = ctx.state["exited"]
        out = []
        if layer == self.prune_layer and self.keep_ratio < 1:
            out.append(select_visual(ctx, self.keep_ratio, self.token_scope, diversity=True))
        if layer >= self.exit_layer:
            out.append(_skip("block", self.token_scope))
        elif self.allow_sync and "exited" in ctx.state and layer not in self._candidates:
            mask = scope_mask(mmap, self.token_scope) & ctx.state["exited"].index_select(0, mmap.sample_id.long())
            # Avoid combining a current-stream Tensor scope with a preceding prune.
            if not out:
                out.append(_skip("block", mask))
        return tuple(out) if out else None

    def on_post_site(self, ctx):
        if not self.allow_sync:
            return
        q, k = ctx.get_signal(LLM_ATTN_QK)
        if k.shape[1] != q.shape[1]:
            k = k.repeat_interleave(q.shape[1] // k.shape[1], dim=1)
        qlen, klen = q.shape[-2], k.shape[-2]
        mmap = ctx.modality_map
        if qlen != klen or mmap.layout != "padded_3d":
            return  # Thresholds describe a full padded prefill, not cached-history mixtures.
        vision = scope_mask(mmap, self.token_scope).view(q.shape[0], qlen)
        valid = mmap.valid_mask.view_as(vision)
        text = valid & ~vision
        causal = torch.arange(klen, device=q.device)[None, :] <= torch.arange(qlen, device=q.device)[:, None]
        logits = (q.float() @ k.float().transpose(-1, -2)) / math.sqrt(q.shape[-1])
        allow = causal[None, None] & valid[:, None, None, :]
        mass = logits.masked_fill(~allow, -1e30).softmax(-1).mean(1)
        visual_mass = (mass * vision[:, None, :]).sum(-1)
        def average(mask):
            return (visual_mass * mask).sum(-1) / mask.sum(-1).clamp_min(1)
        exited = (average(text) < self.text_threshold) & (average(vision) < self.vision_threshold) & text.any(-1) & vision.any(-1)
        ctx.state["exited"] = (ctx.state.get("exited", torch.zeros_like(exited)) | exited).detach()


@dataclass
class VisiPrunerOpCompressor(Compressor):
    """Sink-preserving V2V edge skips and optional per-sample perturbation exit."""

    shallow_layers: tuple[int, ...] = (0,)
    exit_layer: int = 2
    sink_tokens: int = 1
    perturbation_threshold: float = 0.01
    allow_sync: bool = False
    token_scope: str | tuple[str, ...] = "vision"
    phases: tuple[str, ...] = ("prefill", "train")
    _shallow: tuple[int, ...] = field(default=(), init=False, repr=False)

    def __post_init__(self):
        self.shallow_layers = tuple(self.shallow_layers)
        self.token_scope = canonical_scope(self.token_scope)
        self.phases = tuple(self.phases) if not isinstance(self.phases, str) else (self.phases,)
        if min(self.exit_layer, self.sink_tokens, self.perturbation_threshold) < 0:
            raise ConfigValidationError("exit, sink budget, and threshold must be nonnegative")

    def bindings(self, spec):
        layers, _ = resolve_eligible_layers(spec, "all")
        shallow, _ = resolve_eligible_layers(spec, self.shallow_layers, require_full_attn=True)
        self._shallow = tuple(shallow)
        out = []
        for i in layers:
            if i >= self.exit_layer:
                out.append(_binding(i, "block", self.phases,
                                    declared_effects=(ActionEffectSpec("skip", target="block", kv_mode="keep"),)))
            elif self.allow_sync:
                is_sh = i in self._shallow
                out.append(_binding(i, "block", self.phases,
                                    declared_effects=() if is_sh else (ActionEffectSpec("skip", target="block", kv_mode="keep"),),
                                    mode="read_only" if is_sh else "composable"))
        attn_eff = (
            (ActionEffectSpec("skip", target="attn", kv_mode="keep", uses_kv_scope=True),
             ActionEffectSpec("skip", target="attn", kv_mode="keep"))
            if self.allow_sync
            else (ActionEffectSpec("skip", target="attn", kv_mode="keep", uses_kv_scope=True),)
        )
        out.extend(_binding(i, "attn", self.phases, declared_effects=attn_eff) for i in self._shallow if i < self.exit_layer)
        if self.allow_sync:
            out.extend(_binding(i, "ffn", self.phases, declared_effects=(ActionEffectSpec("skip", target="ffn"),))
                       for i in self._shallow if i < self.exit_layer)
        return tuple(out)

    def on_pre_site(self, ctx):
        mmap = ctx.modality_map
        target = scope_mask(mmap, self.token_scope)
        layer = layer_index(ctx.site)
        if ctx.site.endswith(".ffn"):
            exited = ctx.state.get("exited", torch.zeros(mmap.batch_size, dtype=torch.bool, device=ctx.hidden.device))
            return _skip("ffn", target & exited.index_select(0, mmap.sample_id.long()))
        if ctx.site.endswith(".attn"):
            # Preserve protected tokens and the first visual sinks per sample without extra argsort.
            mask = torch.zeros_like(target)
            counts = mmap.host_sample_valid_counts or ((mmap.host_valid_count or mmap.seq_len or target.numel(),),)
            start = 0
            for c in counts:
                width = int(mmap.seq_len) if mmap.layout == "padded_3d" else int(c)
                local = target[start:start + width]
                mask[start:start + width] = local & (local.long().cumsum(0) > self.sink_tokens)
                start += width
            edge = Skip(Region("attn", query_scope=mask & ~mmap.protected, kv_scope=self.token_scope), kv_mode="keep")
            if self.allow_sync and "exited" in ctx.state:
                return (edge, _skip("attn", target & ctx.state["exited"].index_select(0, mmap.sample_id.long())))
            return edge
        if layer >= self.exit_layer:
            return _skip("block", self.token_scope)
        if not self.allow_sync:
            return None
        x = ctx.hidden.reshape(-1, ctx.hidden.shape[-1]).float()
        hist = ctx.state.setdefault("vp_hist", {})
        if layer == 0:
            hist.clear()
            ctx.state.pop("exited", None)
        prev_layers = [l for l in hist if l < layer]
        prev = hist[max(prev_layers)] if prev_layers else None
        if layer not in hist:
            hist[layer] = x.detach()
        exited = ctx.state.get("exited", torch.zeros(mmap.batch_size, dtype=torch.bool, device=x.device))
        if prev is not None and prev.shape == x.shape:
            changes = (x - prev).square().mean(-1) / prev.square().mean(-1).clamp_min(1e-8)
            means = torch.zeros(mmap.batch_size, device=x.device).scatter_add(0, mmap.sample_id.long(), changes * target)
            counts_s = torch.zeros_like(means).scatter_add(0, mmap.sample_id.long(), target.float())
            exited = exited | ((means / counts_s.clamp_min(1) < self.perturbation_threshold) & (counts_s > 0))
        ctx.state["exited"] = exited.detach()
        if layer in (self._shallow or self.shallow_layers):
            return None
        return _skip("block", target & exited.index_select(0, mmap.sample_id.long()))


def _router_input(x, query, layer):
    return torch.cat((x, query.expand_as(x), x.new_full((*x.shape[:-1], 1), layer / 100.0)), -1)


def _routing_gates(hidden, mmap, scope, router, layer, *, groups=0, keep_ratio=0.5, heuristic=False):
    """Return full-stream gates; all protected/non-target/PAD rows stay active."""
    x = hidden.reshape(-1, hidden.shape[-1])
    outputs = router[-1].out_features if router is not None else 1
    result = x.new_ones((x.shape[0], outputs))
    for _, start, width, pool in _pools(mmap, scope):
        n = pool.numel()
        if not n:
            continue
        text = (~scope_mask(mmap, scope)[start:start + width] & mmap.valid_mask[start:start + width]).float()
        query = (torch.where(text[:, None].bool(), torch.nan_to_num(x[start:start + width].float()), 0).sum(0)
                 / text.sum().clamp_min(1)).to(x.dtype)
        local = torch.nan_to_num(x.index_select(0, pool))
        if groups:
            g = min(groups, n)
            ids = torch.arange(n, device=x.device) * g // n
            sums = torch.zeros(g, x.shape[-1], device=x.device, dtype=torch.float32).index_add(0, ids, local.float())
            sizes = torch.zeros(g, device=x.device).index_add(0, ids, torch.ones(n, device=x.device))
            values = (sums / sizes[:, None].clamp_min(1)).to(x.dtype)
        else:
            values, ids, g = local, None, n
        if heuristic:
            logits = (F.cosine_similarity(values.float(), query.float()[None], dim=-1)
                      + values.float().square().mean(-1).sqrt()).unsqueeze(-1)
        else:
            r_in = _router_input(values, query, layer)
            r_w = router[0].weight
            logits = router(r_in.to(device=r_w.device, dtype=r_w.dtype))
        soft = logits.sigmoid()
        hard = torch.zeros_like(soft)
        for axis in range(outputs):
            _, kept = dynamic_token_route_mask(logits[:, axis], math.ceil(g * keep_ratio))
            hard[:, axis] = hard[:, axis].scatter(0, kept, 1)
        gates = hard + (soft - soft.detach()) if router is not None and torch.is_grad_enabled() else hard
        if ids is not None:
            gates = gates.index_select(0, ids)
        result = result.index_copy(0, pool, gates.to(result.dtype))
    return result.reshape(*hidden.shape[:-1], outputs)


class _TrainGateOperator(nn.Module):
    """Dense straight-through training surrogate; inference uses physical Skip."""

    def __init__(self, router, scope, target, axis, groups, ratio):
        super().__init__()
        self.router, self.scope, self.target, self.axis = router, scope, target, axis
        self.groups, self.ratio = groups, ratio

    def forward_site(self, hidden, ctx):
        gate = _routing_gates(hidden, ctx.mmap, self.scope, self.router, ctx.layer_idx,
                              groups=self.groups, keep_ratio=self.ratio)[..., self.axis:self.axis + 1]
        if self.target == "block":
            native = ctx.run_native(hidden, None)
        elif self.target == "attn":
            native = ctx.run_native()
        else:
            native = ctx.run_native(hidden)
        out = native[0] if isinstance(native, tuple) else native
        out = hidden + (out - hidden) * gate if self.target == "block" else out * gate
        return (out, *native[1:]) if isinstance(native, tuple) else out


def _resolve_router_width_dev_dtype(pctx, layer):
    """Derive router hidden width, device, and dtype without hardcoding `attn.q_proj` (Hybrid GDN safe)."""
    for suffix in ("ffn.up_proj", "ffn.gate_proj", "attn.q_proj"):
        key = f"llm.layer.{layer}.{suffix}"
        if pctx.has_projection(key):
            mod = pctx.get_projection(key).module
            w = getattr(mod, "weight", None)
            if w is None:
                w = next(mod.parameters(), None)
            width = int(getattr(mod, "in_features", w.shape[1] if w is not None and w.ndim >= 2 else 0))
            if width > 0 and w is not None:
                return width, w.device, w.dtype
    owner = pctx.get_module(f"llm.layer.{layer}.block", role="block")
    p = next(owner.parameters(), None)
    comp_spec = pctx.spec.components.get("llm")
    width = int(getattr(comp_spec, "hidden_size", 0) or 0)
    if width <= 0:
        raise ConfigValidationError(f"Cannot infer hidden width for router at llm.layer.{layer}")
    return width, (p.device if p is not None else torch.device("cpu")), (p.dtype if p is not None else torch.float32)


def _prepare_routers(comp, pctx, targets, outputs, routers):
    if pctx.workload not in ("train", "rl") and not comp.weights_loaded:
        raise ConfigValidationError(f"{type(comp).__name__} inference requires weights_loaded=True and prepared trained routers")
    need_full_attn = any(t == "attn" for t, _ in targets)
    for layer in resolve_eligible_layers(pctx.spec, comp.route_layers, require_full_attn=need_full_attn)[0]:
        if pctx.layer_scope is not None and pctx.layer_scope != ("llm", layer):
            continue
        width, dev, dt = _resolve_router_width_dev_dtype(pctx, layer)
        block_site = f"llm.layer.{layer}.block"
        owner = pctx.get_module(block_site if block_site in pctx.spec.sites else f"llm.layer.{layer}.attn", role="block")
        name = f"_omnispeed_{type(comp).__name__.lower()}_{pctx.compressor_idx}"
        router = getattr(owner, name, None)
        if router is None:
            router = nn.Sequential(nn.Linear(2 * width + 1, comp.router_width), nn.SiLU(), nn.Linear(comp.router_width, outputs))
            router.to(device=dev, dtype=dt)
            pctx.attach_submodule(owner, name, router)
        routers[layer] = router
        if "train" in comp.phases:
            for target, axis in targets:
                op = _TrainGateOperator(router, comp.token_scope, target, axis,
                                        getattr(comp, "num_groups", 0), comp.keep_ratio)
                pctx.register_operator(f"llm.layer.{layer}.{target}", op, role=target, full_replace=False)


def _learned_bindings(comp, spec, targets):
    need_full_attn = any(t == "attn" for t, _ in targets)
    layers, _ = resolve_eligible_layers(spec, comp.route_layers, require_full_attn=need_full_attn)
    out = []
    for layer in layers:
        for target, _ in targets:
            infer = tuple(p for p in comp.phases if p != "train")
            if infer:
                out.append(_binding(layer, target, infer, declared_effects=(ActionEffectSpec("skip", target=target,
                                    kv_mode=None if target == "ffn" else "keep"),)))
            if "train" in comp.phases:
                action = Replace(Region(target), "operator_replace", "straight_through_router")
                out.append(_binding(layer, target, ("train",), static_actions=(action,), autograd="retain"))
    return tuple(out)


@dataclass
class GroupRouteCompressor(Compressor):
    route_layers: tuple[int, ...] = (1,)
    num_groups: int = 4
    keep_ratio: float = 0.5
    mode: str = "heuristic"
    ffn_only: bool = False
    router_width: int = 16
    weights_loaded: bool = False
    token_scope: str | tuple[str, ...] = "vision"
    phases: tuple[str, ...] = ("prefill", "train")
    _routers: dict = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self):
        self.route_layers = tuple(self.route_layers)
        self.phases = tuple(self.phases) if not isinstance(self.phases, str) else (self.phases,)
        self.token_scope = canonical_scope(self.token_scope)
        if self.mode not in ("heuristic", "router") or min(self.num_groups, self.router_width) < 1 or not 0 <= self.keep_ratio <= 1:
            raise ConfigValidationError("invalid group routing mode, dimensions, or budget")

    def bindings(self, spec):
        target = "ffn" if self.ffn_only else "block"
        if self.mode == "router":
            return _learned_bindings(self, spec, ((target, 0),))
        return tuple(_binding(i, target, self.phases, declared_effects=(ActionEffectSpec("skip", target=target,
                                kv_mode=None if target == "ffn" else "keep"),))
                     for i in resolve_eligible_layers(spec, self.route_layers)[0])

    def on_prepare(self, ctx):
        if self.mode == "router":
            _prepare_routers(self, ctx, (("ffn" if self.ffn_only else "block", 0),), 1, self._routers)

    def on_pre_site(self, ctx):
        layer = layer_index(ctx.site)
        router = self._routers.get(layer)
        if self.mode == "router" and (router is None or (ctx.phase != "train" and not self.weights_loaded)):
            raise ConfigValidationError("GroupRoute inference requires prepared, loaded router weights")
        gates = _routing_gates(ctx.hidden, ctx.modality_map, self.token_scope, router, layer,
                               groups=self.num_groups, keep_ratio=self.keep_ratio, heuristic=self.mode == "heuristic")
        return _skip("ffn" if self.ffn_only else "block", (gates[..., 0].detach() < 0.5).reshape(-1))

    def on_teardown(self, ctx):
        for layer in self._routers:
            ctx.unregister_operator(f"llm.layer.{layer}.{'ffn' if self.ffn_only else 'block'}")
        self._routers.clear()


@dataclass
class AdaVSkipCompressor(Compressor):
    """Two independently trained attention/FFN gates per decoder layer.

    Train phase evaluates dense deltas with straight-through gates so task
    loss reaches router parameters. Inference emits Skip and requires the
    caller to declare that trained model state was loaded after preparation.
    """

    route_layers: tuple[int, ...] = (1,)
    target: str = "both"
    keep_ratio: float = 0.5
    router_width: int = 16
    weights_loaded: bool = False
    token_scope: str | tuple[str, ...] = "vision"
    phases: tuple[str, ...] = ("prefill", "train")
    _routers: dict = field(default_factory=dict, init=False, repr=False)

    def __post_init__(self):
        self.route_layers = tuple(self.route_layers)
        self.phases = tuple(self.phases) if not isinstance(self.phases, str) else (self.phases,)
        self.token_scope = canonical_scope(self.token_scope)
        if self.target not in ("both", "block", "attn", "ffn") or self.router_width < 1 or not 0 <= self.keep_ratio <= 1:
            raise ConfigValidationError("invalid AdaVSkip target, router width, or budget")

    def _targets(self):
        return (("attn", 0), ("ffn", 1)) if self.target == "both" else ((self.target, int(self.target == "ffn")),)

    def bindings(self, spec):
        return _learned_bindings(self, spec, self._targets())

    def on_prepare(self, ctx):
        _prepare_routers(self, ctx, self._targets(), 2, self._routers)

    def on_pre_site(self, ctx):
        layer = layer_index(ctx.site)
        if layer not in self._routers or (ctx.phase != "train" and not self.weights_loaded):
            raise ConfigValidationError("AdaVSkip requires a prepared router and trained weights_loaded=True for inference")
        target = ctx.site.rsplit(".", 1)[-1]
        gates = _routing_gates(ctx.hidden, ctx.modality_map, self.token_scope, self._routers[layer], layer,
                               keep_ratio=self.keep_ratio)
        return _skip(target, (gates[..., int(target == "ffn")].detach() < 0.5).reshape(-1))

    def on_teardown(self, ctx):
        for layer in self._routers:
            for target, _ in self._targets():
                ctx.unregister_operator(f"llm.layer.{layer}.{target}")
        self._routers.clear()
