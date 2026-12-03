# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Image projector selectors: salience, diversity, DPP, coverage and clustering.

These are clean-room implementations of the stated selection mechanisms.
Defaults use host-known budgets. Optional query embeddings are request data,
never recipe fields; text embeddings at an LLM pre-site are another query source.
All decisions preserve the sample, media and chunk boundaries of the input map.
"""

from dataclasses import dataclass, field, replace
import math
from typing import Any, Literal, Sequence

import torch
from torch import nn
from torch.nn import functional as F

from omnispeed.compressors.functional._image_ops import dpp_select, mad_adaptive_select, cluster_merge, sads_select
from omnispeed.compressors.functional.merging import MergePlan, anchor_recycle_merge
from omnispeed.compressors.functional.scoring import cosine_redundancy
from omnispeed.compressors.functional.selection import (
    maxmin_diversity_select, submodular_coverage_select, topk_preserve_order,
)
from omnispeed.compressors.prune.image_encoder import ImageTokenCompressor, visual_scores
from omnispeed.core.modality import Modality
from omnispeed.core.types import BackendCapabilityError, ConfigValidationError, PROJ_IN

__all__ = ["VisPruner", "DivPrunePruner", "DARTPruner", "CDPruner", "PruMergePruner",
           "MMTokPruner", "PACTPruner", "ZOOPrunePruner", "query_relevance"]


def query_relevance(ctx):
    """Sample-local cosine relevance to text or request-provided embeddings.

    At an LLM boundary all valid text tokens supply the query mean. At a
    projector boundary, query_embeddings may be [D], [Q,D], or [B,Q,D];
    absent or dimension-incompatible queries contribute zero. A [Q,D] query
    is deliberately a shared query, whereas [B,Q,D] uses sample identity.
    """
    mmap = ctx.modality_map
    if mmap.num_tokens == 0:
        return ctx.hidden.new_empty(0, dtype=torch.float32)
    x = ctx.hidden.reshape(mmap.num_tokens, ctx.hidden.shape[-1]).float()
    x = torch.where(mmap.valid_mask[:, None], x, 0.0)
    f = F.normalize(x, dim=-1)
    if ctx.site.startswith("llm."):
        text = mmap.valid_mask & (mmap.modality == int(Modality.TEXT))
        ids = mmap.sample_id.clamp(0, mmap.batch_size - 1).long()
        sums = x.new_zeros((mmap.batch_size, x.shape[-1])).index_add(0, ids, x * text[:, None])
        counts = x.new_zeros(mmap.batch_size).index_add(0, ids, text.float())
        means = F.normalize(sums / counts.clamp_min(1)[:, None], dim=-1)
        return (f * means[ids]).sum(-1)
    query = ctx.state.get("query_embeddings")
    if not isinstance(query, torch.Tensor) or query.ndim == 0 or query.shape[-1] != x.shape[-1]:
        return x.new_zeros(x.shape[0])
    q = query.to(device=x.device, dtype=torch.float32)
    if q.ndim == 1:
        return f @ F.normalize(q, dim=-1)
    if q.ndim == 2:
        return f @ F.normalize(q.mean(0), dim=-1) if q.shape[0] else x.new_zeros(x.shape[0])
    if q.ndim == 3 and q.shape[0] == mmap.batch_size and q.shape[1]:
        means = F.normalize(q.mean(1), dim=-1)
        return (f * means[mmap.sample_id.clamp(0, mmap.batch_size - 1).long()]).sum(-1)
    return x.new_zeros(x.shape[0])


def _capture_query(compressor, ctx):
    """Capture explicit queries or embed a masked text prompt once per request."""
    state = ctx.state_for(compressor)
    state.clear()
    query = ctx.raw_inputs.get("query_embeddings")
    if isinstance(query, torch.Tensor):
        state["query_embeddings"] = query.detach()
        return
    ids = ctx.raw_inputs.get("input_ids")
    if not isinstance(ids, torch.Tensor) or ids.ndim != 2 or ctx.embed_tokens_fn is None:
        return
    with torch.no_grad():
        embeddings = ctx.embed_tokens_fn(ids)
    valid = torch.ones_like(ids, dtype=torch.bool)
    attention = ctx.raw_inputs.get("attention_mask")
    if isinstance(attention, torch.Tensor) and attention.shape == ids.shape:
        valid = valid & attention.bool()
    for name in ("image_token_id", "video_token_id", "audio_token_id"):
        marker = ctx.raw_inputs.get(name)
        if isinstance(marker, int):
            valid = valid & (ids != marker)
    weighted = torch.where(valid[:, :, None], embeddings.float(), 0.0)
    mean = weighted.sum(1) / valid.sum(1).clamp_min(1)[:, None]
    state["query_embeddings"] = mean[:, None, :].detach()


def _normalize(scores):
    s = scores.float()
    if s.numel() == 0:
        return s
    valid = torch.isfinite(s)
    lo = torch.where(valid.any(), s.masked_fill(~valid, torch.inf).amin(), 0.0)
    hi = torch.where(valid.any(), s.masked_fill(~valid, -torch.inf).amax(), 0.0)
    return torch.where(valid, (s - lo) / (hi - lo).clamp_min(1e-8), 0.0)


def _normalize_samples(ctx, scores):
    """Do not let another sample's magnitude alter a sample's quality prior."""
    mmap = ctx.modality_map
    out = torch.zeros_like(scores, dtype=torch.float32)
    for sample in range(mmap.batch_size):
        valid = mmap.valid_mask & (mmap.sample_id == sample)
        normalized = _normalize(scores.masked_fill(~valid, -torch.inf))
        out = out + normalized
    return out


def _validate_fraction(name, value):
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ConfigValidationError(f"{name} must be finite and in [0,1]")


@dataclass
class VisPruner(ImageTokenCompressor):
    """Important visual anchors followed by farthest-first contextual tokens.

    important_ratio is the fraction of the output budget reserved for visual
    salience. These points initialize diversity coverage and remain immutable.
    The inherited scope adapter keeps protected and unrelated modalities.
    """

    important_ratio: float = 0.5

    def __post_init__(self):
        super().__post_init__()
        _validate_fraction("important_ratio", self.important_ratio)

    def pick(self, x, k, scores, buckets):
        important = topk_preserve_order(scores, round(k * self.important_ratio))
        fixed = torch.zeros(x.shape[0], device=x.device, dtype=torch.bool).scatter(0, important, True)
        return maxmin_diversity_select(x, k, init_scores=scores, bucket_ids=buckets, protected_mask=fixed)


@dataclass
class DivPrunePruner(ImageTokenCompressor):
    """Pure max-min cosine diversity in independent sample/media/chunk buckets.

    The first token is the largest-norm feature, then the algorithm repeatedly
    keeps the feature least represented by existing anchors. No attention
    subscription or cached model-specific tensor is required.
    """

    def pick(self, x, k, scores, buckets):
        return maxmin_diversity_select(x, k, bucket_ids=buckets)


@dataclass
class DARTPruner(ImageTokenCompressor):
    """Pivot-conditioned duplication avoidance, with the pivots retained.

    Pivots are chosen by salience. Other points rank by their maximum cosine
    similarity to an eligible pivot, with the least duplicated points kept.
    A bucket without a pivot has zero pivot similarity instead of borrowing
    another image's query neighborhood.
    """

    num_pivots: int = 4

    def __post_init__(self):
        super().__post_init__()
        if self.num_pivots < 1:
            raise ConfigValidationError("num_pivots must be positive")

    def pick(self, x, k, scores, buckets):
        if k == 0:
            return torch.empty(0, device=x.device, dtype=torch.int64)
        pivot = topk_preserve_order(scores, min(k, self.num_pivots))
        f = F.normalize(x.float(), dim=-1)
        same = (buckets[:, None, :] == buckets[pivot][None, :, :]).all(-1)
        similarity = (f @ f[pivot].t()).masked_fill(~same, -torch.inf).amax(-1)
        similarity = torch.where(same.any(-1), similarity, 0.0)
        fixed = torch.zeros(x.shape[0], device=x.device, dtype=torch.bool).scatter(0, pivot, True)
        return topk_preserve_order(-similarity, k, protected_mask=fixed)


@dataclass
class CDPruner(ImageTokenCompressor):
    """Conditional DPP with visual-quality and optional text-query conditioning.

    Quality is positive: 1 plus normalized salience plus query_weight times
    shifted cosine query relevance. The DPP kernel then trades this quality
    against representation redundancy using a Cholesky residual update.
    """

    query_weight: float = 0.5
    jitter: float = 1e-5

    def __post_init__(self):
        super().__post_init__()
        if not math.isfinite(self.query_weight) or self.query_weight < 0 or not math.isfinite(self.jitter) or self.jitter <= 0:
            raise ConfigValidationError("query_weight must be nonnegative and jitter positive")

    def on_request_start(self, ctx):
        _capture_query(self, ctx)

    def score(self, ctx):
        return 1 + _normalize_samples(ctx, visual_scores(ctx)) + self.query_weight * (query_relevance(ctx) + 1) / 2

    def pick(self, x, k, scores, buckets):
        return dpp_select(x, k, quality=scores, bucket_ids=buckets, jitter=self.jitter)


@dataclass
class PruMergePruner(ImageTokenCompressor):
    """MAD outlier anchors plus nearest-cosine recycling of discarded tokens.

    Fixed budgets are the default and require no device-to-host reads.
    allow_sync explicitly opts into data-dependent MAD outlier counts; this
    option is intended for calibration/offline use rather than graph capture.
    Anchors remain self-mapped, and source masses weight runtime averaging.
    """

    alpha: float = 1.0
    allow_sync: bool = False

    def __post_init__(self):
        super().__post_init__()
        if not math.isfinite(self.alpha) or self.alpha < 0:
            raise ConfigValidationError("MAD alpha must be finite and nonnegative")

    def pick(self, x, k, scores, buckets):
        anchors = mad_adaptive_select(scores, k_fixed=None if self.allow_sync and k else k,
                                      alpha=self.alpha, allow_sync=self.allow_sync)
        return anchor_recycle_merge(x, anchors, bucket_ids=buckets)


@dataclass
class MMTokPruner(ImageTokenCompressor):
    """Facility-location coverage with additive text-query coverage.

    Host-proven single-bucket pools use submodular_coverage_select directly.
    For mixed buckets the same facility-location objective uses a masked
    cosine matrix; this avoids an O(N*N*D) orthogonal feature expansion.
    """

    lam: float = 0.5

    def __post_init__(self):
        super().__post_init__()
        if not math.isfinite(self.lam) or self.lam < 0:
            raise ConfigValidationError("lam must be finite and nonnegative")

    def on_request_start(self, ctx):
        _capture_query(self, ctx)

    def score(self, ctx):
        return visual_scores(ctx)

    def compress(self, ctx, *, ratio=None):
        from omnispeed.compressors.prune.image_encoder import image_action

        # Preserve separate visual coverage weights and query marginal gain.
        # A uniform-salience image still has a nonzero facility objective.
        # Query-free ties should be settled by coverage, not input position.
        quality = _normalize_samples(ctx, visual_scores(ctx)) + 1e-6
        query = (query_relevance(ctx) + 1) / 2
        combined = torch.stack((quality, query), dim=-1)
        mmap = ctx.modality_map
        sample_buckets = mmap.host_sample_bucket_counts
        one_bucket = (sample_buckets is not None and all(len(row) == 1 for row in sample_buckets))
        if mmap.batch_size == 1 and mmap.host_bucket_counts is not None:
            one_bucket = len(mmap.host_bucket_counts) == 1

        def coverage(x, k, scores, buckets):
            return self.pick(x, k, scores, None if one_bucket else buckets)

        return image_action(ctx, coverage, keep_ratio=self.keep_ratio if ratio is None else ratio,
                            token_scope=self.token_scope, min_keep=self.min_keep, scores=combined)

    def pick(self, x, k, scores, buckets):
        n = x.shape[0]
        if n == 0 or k == 0:
            return torch.empty(0, dtype=torch.int64, device=x.device)
        if buckets is None:
            return submodular_coverage_select(x, k, salience=scores[:, 0],
                                              query_scores=scores[:, 1], lam=self.lam).sort().values
        f = F.normalize(x.float(), dim=-1)
        same = (buckets[:, None, :] == buckets[None, :, :]).all(-1)
        similarity = (f @ f.t()).masked_fill(~same, 0.0)
        salience = scores[:, 0] / scores[:, 0].amax().clamp_min(1e-8)
        covered = x.new_zeros(n, dtype=torch.float32)
        free = torch.ones(n, dtype=torch.bool, device=x.device)
        selected = []
        for _ in range(k):
            gain = (torch.relu(similarity - covered[None, :]) * salience[None, :]).sum(-1)
            gain = gain + self.lam * scores[:, 1]
            best = gain.masked_fill(~free, -torch.inf).argmax().reshape(1)
            selected.append(best)
            free = free.scatter(0, best, False)
            covered = torch.maximum(covered, similarity[best].reshape(n))
        return torch.cat(selected).sort().values


@dataclass
class PACTPruner(ImageTokenCompressor):
    """Importance prefiltering followed by fixed-budget DPC-kNN clustering.

    candidate_ratio controls the intermediate retained candidate pool, with
    at least the requested final number of clusters. Pruned candidates have
    no lineage contribution, while retained candidates are recycled only
    into centers in their sample/media/chunk/modality bucket.
    """

    candidate_ratio: float = 0.8
    density_k: int = 5
    distance_weight: float = 0.5

    def __post_init__(self):
        super().__post_init__()
        _validate_fraction("candidate_ratio", self.candidate_ratio)
        if self.density_k < 1:
            raise ConfigValidationError("density_k must be positive")
        _validate_fraction("distance_weight", self.distance_weight)

    def pick(self, x, k, scores, buckets):
        n = x.shape[0]
        # A high-salience duplicate need not occupy the candidate pool when
        # a distinctive region contributes information the anchors lack.
        redundancy = cosine_redundancy(x, mode="global_max", bucket_ids=buckets)
        importance = (1 - self.distance_weight) * _normalize(scores)
        importance = importance + self.distance_weight * (1 - redundancy) / 2
        candidate = topk_preserve_order(importance, max(k, round(n * self.candidate_ratio)))
        plan = cluster_merge(x[candidate], k, bucket_ids=buckets[candidate], density_k=self.density_k)
        mapping = torch.full((n,), -1, device=x.device, dtype=torch.int64).scatter(0, candidate, plan.src_to_dst)
        weights = torch.zeros(n, device=x.device).scatter(0, candidate, plan.weights)
        return MergePlan("merge", n, plan.num_out, candidate[plan.rep_indices], src_to_dst=mapping, weights=weights)


class _LowRankLinear:
    """Detached low-rank linear factor kept off model `state_dict()`."""

    __slots__ = ("left", "right", "bias")

    def __init__(self, left: torch.Tensor, right: torch.Tensor, bias: torch.Tensor | None) -> None:
        self.left = left
        self.right = right
        self.bias = bias

    def __call__(self, inputs: torch.Tensor) -> torch.Tensor:
        return F.linear(F.linear(inputs, self.right), self.left, self.bias)


class _ProjectorProxy:
    """Callable projector proxy chain carrying its target device and dtype."""

    __slots__ = ("layers", "device", "dtype", "solver_used")

    def __init__(
        self,
        layers: Sequence[Any],
        *,
        device: torch.device,
        dtype: torch.dtype,
        solver_used: str,
    ) -> None:
        self.layers = tuple(layers)
        self.device = device
        self.dtype = dtype
        self.solver_used = solver_used

    def __call__(self, inputs: torch.Tensor) -> torch.Tensor:
        hidden = inputs
        for layer in self.layers:
            hidden = layer(hidden)
        return hidden


def _randomized_svd(work: torch.Tensor, rank: int, *, seed: int) -> tuple[torch.Tensor, torch.Tensor]:
    if work.is_cuda:
        index = work.device.index
        dev_idx = torch.cuda.current_device() if index is None else int(index)
        with torch.random.fork_rng(devices=[dev_idx]):
            with torch.cuda.device(dev_idx):
                torch.cuda.manual_seed(seed)
                u, singular, v = torch.svd_lowrank(work, q=rank, niter=4)
    else:
        with torch.random.fork_rng(devices=[]):
            torch.random.default_generator.manual_seed(seed)
            u, singular, v = torch.svd_lowrank(work, q=rank, niter=4)
    return u[:, :rank] * singular[:rank].unsqueeze(0), v[:, :rank].transpose(0, 1)


def _truncated_svd(
    weight: torch.Tensor,
    rank: int,
    *,
    solver: str,
    seed: int,
) -> tuple[torch.Tensor, torch.Tensor, str]:
    work = weight.detach().float()
    resolved_rank = min(rank, int(work.shape[0]), int(work.shape[1]))
    solver_used = solver
    if solver == "exact":
        try:
            u, singular, vh = torch.linalg.svd(work, full_matrices=False)
            left = u[:, :resolved_rank] * singular[:resolved_rank].unsqueeze(0)
            right = vh[:resolved_rank]
        except RuntimeError:
            solver_used = "randomized_fallback"
            left, right = _randomized_svd(work, resolved_rank, seed=seed)
    else:
        left, right = _randomized_svd(work, resolved_rank, seed=seed)
    return (
        left.to(device=weight.device, dtype=weight.dtype),
        right.to(device=weight.device, dtype=weight.dtype),
        solver_used,
    )


def _extract_projector_parts(module: nn.Module) -> tuple[nn.Module | None, tuple[nn.Module, ...], int]:
    """Extract `(optional_pre_norm, mlp_layers, first_linear_in_dim)` from a projector module."""
    norm = getattr(module, "ln_q", None)
    if norm is None:
        norm = getattr(module, "norm", None)
    mlp = getattr(module, "mlp", None)
    if isinstance(mlp, nn.Sequential):
        layers = tuple(mlp.children())
    elif isinstance(module, nn.Sequential):
        layers = tuple(module.children())
    elif isinstance(module, nn.Linear):
        layers = (module,)
    else:
        fc1 = getattr(module, "linear_fc1", getattr(module, "fc1", getattr(module, "proj1", None)))
        fc2 = getattr(module, "linear_fc2", getattr(module, "fc2", getattr(module, "proj2", None)))
        act = getattr(module, "act_fn", getattr(module, "act", None))
        if isinstance(fc1, nn.Module) and isinstance(fc2, nn.Module):
            layers = (fc1, act, fc2) if callable(act) else (fc1, fc2)
        else:
            layers = ()
    first_linear = next((layer for layer in layers if isinstance(layer, nn.Linear)), None)
    if first_linear is None:
        return None, (), 0
    return (norm if callable(norm) else None), layers, int(first_linear.in_features)


def _proxy_cache_key(
    layers: tuple[nn.Module, ...],
    *,
    projector_proxy: str,
    low_rank_rank: int,
    low_rank_solver: str,
    seed: int,
) -> tuple[Any, ...] | None:
    layer_keys: list[Any] = []
    for layer in layers:
        if isinstance(layer, nn.Linear):
            weight = layer.weight
            if projector_proxy == "low_rank" and torch.is_inference(weight):
                return None
            layer_keys.append(
                ("linear", id(layer), int(weight.data_ptr()), tuple(weight.shape), str(weight.device), str(weight.dtype))
            )
        else:
            layer_keys.append(("exact", id(layer)))
    return (projector_proxy, low_rank_rank, low_rank_solver, seed, tuple(layer_keys))


def _build_projector_proxy(
    layers: tuple[nn.Module, ...],
    *,
    projector_proxy: str,
    low_rank_rank: int,
    low_rank_solver: str,
    seed: int,
) -> _ProjectorProxy:
    first_linear = next(layer for layer in layers if isinstance(layer, nn.Linear))
    dev = first_linear.weight.device
    dtype = first_linear.weight.dtype
    if projector_proxy == "full":
        return _ProjectorProxy(layers, device=dev, dtype=dtype, solver_used="full")
    proxy_layers: list[Any] = []
    solvers: list[str] = []
    for layer in layers:
        if isinstance(layer, nn.Linear):
            left, right, used = _truncated_svd(layer.weight, low_rank_rank, solver=low_rank_solver, seed=seed)
            bias = None if layer.bias is None else layer.bias.detach()
            proxy_layers.append(_LowRankLinear(left, right, bias))
            solvers.append(used)
        else:
            proxy_layers.append(layer)
    return _ProjectorProxy(proxy_layers, device=dev, dtype=dtype, solver_used="+".join(solvers))


def _apply_pre_norm(norm: nn.Module | None, x: torch.Tensor) -> torch.Tensor:
    if norm is None:
        return x
    weight = getattr(norm, "weight", None)
    n_dim: int | None = None
    if isinstance(weight, torch.Tensor) and weight.ndim >= 1:
        n_dim = int(weight.shape[-1])
    else:
        ns = getattr(norm, "normalized_shape", None)
        if isinstance(ns, int):
            n_dim = ns
        elif isinstance(ns, (tuple, list)) and ns:
            n_dim = int(ns[-1])
    target_dev = weight.device if isinstance(weight, torch.Tensor) else x.device
    target_dtype = weight.dtype if isinstance(weight, torch.Tensor) else x.dtype
    work = x.to(device=target_dev, dtype=target_dtype)
    d_in = int(work.shape[-1])
    if n_dim is not None and n_dim != d_in and d_in % n_dim == 0:
        return norm(work.reshape(-1, n_dim)).reshape_as(work)
    return norm(work)


def _sample_zoo_directions(
    count: int,
    dimension: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
    seed: int,
) -> torch.Tensor:
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    dirs = torch.randn(count, dimension, device=device, dtype=torch.float32, generator=gen)
    return F.normalize(dirs, dim=-1, eps=1e-12).to(dtype=dtype)


@dataclass
class ZOOPrunePruner(ImageTokenCompressor):
    """Zeroth-order projector sensitivity estimation with SADS diverse selection (ZOO-Prune).

    On projector sites that publish pre-projector features (`PROJ_IN`) matching the
    native projector MLP input width, builds a detached low-rank (or full) proxy in
    `on_prepare` and scores each token via zero-sync centered finite differences before
    running bucket-isolated Sensitivity-Aware Diverse Selection (`sads_select`).
    Falls back to CLS-free visual feature salience on non-projector sites or when
    `PROJ_IN` is unavailable / dimension-mismatched.
    """

    num_directions: int = 64
    step_size: float = 0.01
    projector_proxy: Literal["low_rank", "full"] = "low_rank"
    low_rank_rank: int = 128
    low_rank_solver: Literal["exact", "randomized"] = "exact"
    direction_batch_size: int = 4
    seed: int = 0
    _site_projectors: dict[str, tuple[nn.Module | None, tuple[nn.Module, ...], int]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _proxy_cache: dict[str, tuple[tuple[Any, ...] | None, _ProjectorProxy]] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )
    _dir_cache: dict[tuple[int, int, str, torch.dtype, int], torch.Tensor] = field(
        default_factory=dict, init=False, repr=False, compare=False
    )

    def __post_init__(self):
        super().__post_init__()
        if isinstance(self.num_directions, bool) or self.num_directions < 1:
            raise ConfigValidationError("num_directions must be a positive integer")
        if not math.isfinite(self.step_size) or self.step_size <= 0:
            raise ConfigValidationError("step_size must be finite and positive")
        if self.projector_proxy not in ("low_rank", "full"):
            raise ConfigValidationError("projector_proxy must be 'low_rank' or 'full'")
        if isinstance(self.low_rank_rank, bool) or self.low_rank_rank < 1:
            raise ConfigValidationError("low_rank_rank must be a positive integer")
        if self.low_rank_solver not in ("exact", "randomized"):
            raise ConfigValidationError("low_rank_solver must be 'exact' or 'randomized'")
        if isinstance(self.direction_batch_size, bool) or self.direction_batch_size < 1:
            raise ConfigValidationError("direction_batch_size must be a positive integer")
        if isinstance(self.seed, bool) or not isinstance(self.seed, int):
            raise ConfigValidationError("seed must be an integer")

    def bindings(self, spec):
        base = super().bindings(spec)
        out = []
        for b in base:
            if b.site in spec.sites and spec.sites[b.site].kind == "projector" and PROJ_IN not in b.signals:
                out.append(replace(b, signals=(*b.signals, PROJ_IN)))
            else:
                out.append(b)
        return tuple(out)

    def _resolve_proxy(self, site: str, layers: tuple[nn.Module, ...]) -> _ProjectorProxy:
        key = _proxy_cache_key(
            layers,
            projector_proxy=self.projector_proxy,
            low_rank_rank=self.low_rank_rank,
            low_rank_solver=self.low_rank_solver,
            seed=self.seed,
        )
        cached = self._proxy_cache.get(site)
        if key is not None and cached is not None and cached[0] == key:
            return cached[1]
        proxy = _build_projector_proxy(
            layers,
            projector_proxy=self.projector_proxy,
            low_rank_rank=self.low_rank_rank,
            low_rank_solver=self.low_rank_solver,
            seed=self.seed,
        )
        self._proxy_cache[site] = (key, proxy)
        return proxy

    def _get_directions(self, dim: int, *, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
        dkey = (self.num_directions, dim, str(device), dtype, self.seed)
        dirs = self._dir_cache.get(dkey)
        if dirs is None:
            dirs = _sample_zoo_directions(self.num_directions, dim, device=device, dtype=dtype, seed=self.seed)
            self._dir_cache[dkey] = dirs
        return dirs

    def on_prepare(self, ctx) -> None:
        self._site_projectors.clear()
        self._proxy_cache.clear()
        self._dir_cache.clear()
        for site in self._active_sites:
            if site not in ctx.spec.sites or ctx.spec.sites[site].kind != "projector":
                continue
            try:
                module = ctx.get_module(site)
            except (BackendCapabilityError, ConfigValidationError):
                continue
            norm, layers, in_dim = _extract_projector_parts(module)
            if layers and in_dim > 0:
                self._site_projectors[site] = (norm, layers, in_dim)
                self._resolve_proxy(site, layers)

    def on_after_optimizer_step(self, ctx) -> None:
        del ctx
        self._proxy_cache.clear()

    def on_teardown(self, ctx) -> None:
        del ctx
        self._site_projectors.clear()
        self._proxy_cache.clear()
        self._dir_cache.clear()

    def score(self, ctx):
        n = ctx.modality_map.num_tokens
        if n == 0:
            return ctx.hidden.new_empty(0, dtype=torch.float32)
        proj_info = self._site_projectors.get(ctx.site)
        if proj_info is None or not ctx.has_signal(PROJ_IN):
            return visual_scores(ctx)
        norm, layers, in_dim = proj_info
        raw_in = ctx.get_signal(PROJ_IN)
        if not isinstance(raw_in, torch.Tensor) or int(raw_in.shape[-1]) != in_dim or raw_in.numel() != n * in_dim:
            return visual_scores(ctx)
        proxy = self._resolve_proxy(ctx.site, layers)
        step_size = float(self.step_size)
        with torch.no_grad():
            valid = ctx.modality_map.valid_mask.to(device=raw_in.device)
            clean_in = torch.where(valid[:, None], raw_in.detach().reshape(n, in_dim), 0.0)
            h_in = _apply_pre_norm(norm, clean_in)
            h_in = h_in.to(device=proxy.device, dtype=proxy.dtype)
            directions = self._get_directions(in_dim, device=proxy.device, dtype=proxy.dtype)
            total = torch.zeros(n, device=proxy.device, dtype=torch.float32)
            for start in range(0, self.num_directions, self.direction_batch_size):
                d_batch = directions[start : start + self.direction_batch_size]
                offsets = step_size * d_batch[:, None, :]
                plus = proxy(h_in.unsqueeze(0) + offsets)
                minus = proxy(h_in.unsqueeze(0) - offsets)
                response = (plus - minus).float().norm(dim=-1) / (2.0 * step_size)
                total = total + response.sum(dim=0)
            sensitivity = torch.where(valid.to(device=proxy.device), total / float(self.num_directions), 0.0)
        ctx.defer_check(torch.isfinite(sensitivity).all(), "ZOO-Prune sensitivity must be finite.")
        return sensitivity.to(device=ctx.hidden.device)

    def pick(self, x, k, scores, buckets):
        return sads_select(x, k, scores, bucket_ids=buckets)
