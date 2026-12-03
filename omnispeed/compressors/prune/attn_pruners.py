# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Attention-guided `FastV` (`TokenPrune`) and `SnapKV` (`KVPrune`) compressors.

Layer L3 (`omnispeed.compressors`): depends ONLY on `omnispeed.core`, `torch`, and stdlib.
Provenance: Clean-slate reimplementations of FastV (ECCV 2024) and SnapKV (NeurIPS 2024) for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Mapping, Sequence

import torch
from torch.nn import functional as F

from omnispeed.compressors.functional.budget import resolve_eligible_layers
from omnispeed.compressors.functional.selection import topk_preserve_order
from omnispeed.core.compressor import Compressor, SingleSitePruner, SiteBinding
from omnispeed.core.modality import NamedScope
from omnispeed.core.state import SiteContext
from omnispeed.core.types import (
    Action,
    ActionEffectSpec,
    AttnScoreQuery,
    ConfigValidationError,
    KVPrune,
    ModelSpecProtocol,
    PREFILL_AND_TRAIN,
    PREFILL_ONLY,
    Phase,
)


@dataclass
class FastVPruner(SingleSitePruner):
    """`FastV` decoder visual token pruning ranked by shallow-layer attention scores."""

    site: str = ""
    prune_layer: int = 2
    layer: int | None = None
    keep_ratio: float | None = 0.5
    keep_tokens: int | None = None
    query_mode: Literal["last_token", "last_text_token", "text_only"] = "last_token"
    target_modality: NamedScope = "vision"
    modality_weights: tuple[tuple[str, float], ...] | Mapping[str, float] = ()
    budget_mode: Literal["proportional"] = "proportional"
    timing: Literal["pre", "post"] = "post"
    phases: tuple[Phase, ...] = PREFILL_AND_TRAIN
    min_keep: int = 1
    auto_snap_full_attn: bool = True
    _query: AttnScoreQuery = field(init=False, repr=False, compare=False)
    _explicit_site: bool = field(init=False, repr=False, compare=False)
    _binding_notes: list[tuple[str, str]] = field(init=False, default_factory=list, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.phases = (self.phases,) if isinstance(self.phases, str) else tuple(self.phases)
        if self.layer is not None:
            if self.prune_layer != 2 and int(self.layer) != int(self.prune_layer):
                raise ConfigValidationError(
                    f"FastVPruner received conflicting prune_layer={self.prune_layer} and layer={self.layer}."
                )
            self.prune_layer = int(self.layer)
            self.layer = None
        if self.prune_layer < 0:
            raise ConfigValidationError(f"FastV prune_layer must be >= 0, got {self.prune_layer}.")
        if self.timing != "post":
            raise ConfigValidationError(f"FastV requires timing='post' (post-attention signal), got {self.timing!r}.")
        self._explicit_site = bool(self.site)
        self._query = AttnScoreQuery(query_mode=self.query_mode, reduce_heads="mean")
        self.signals = (self._query,)

    def bindings(self, spec: ModelSpecProtocol) -> Sequence[SiteBinding]:
        self._binding_notes = []
        self._resolved_modality_weights()
        self._target_modalities()
        if self._explicit_site:
            resolved_site = self.site
        else:
            req_site = f"llm.layer.{self.prune_layer}.block"
            if self.auto_snap_full_attn:
                resolved_site = spec.resolve_layer_site(
                    "block", layer_idx=self.prune_layer, require_state="token_kv_cache", component="llm"
                )
                if resolved_site != req_site:
                    self._binding_notes.append(("auto_snap", f"FastVPruner: {req_site} -> {resolved_site}"))
            else:
                resolved_site = req_site
        return (
            SiteBinding(
                site=resolved_site,
                phases=self.phases,
                timing=self.timing,
                mode="composable",
                signals=self.signals,
                declared_effects=(ActionEffectSpec(action_kind="token_prune"),),
            ),
        )

    def score(self, ctx: SiteContext) -> torch.Tensor:
        raw = ctx.get_signal(self._query)
        mmap = ctx.modality_map
        if raw.ndim == 2 and mmap.layout == "padded_3d" and mmap.seq_len is not None:
            q_len = mmap.seq_len
            cur_2d = raw[:, -q_len:] if int(raw.shape[1]) > q_len else raw
            return cur_2d.reshape(-1)
        scores = raw.reshape(-1)
        cur_n = mmap.num_tokens
        return scores[-cur_n:] if int(scores.shape[0]) > cur_n else scores


@dataclass
class SnapKVPruner(Compressor):
    """`SnapKV` observation-window pooled KV-cache eviction (`KVPrune` fast-lane)."""

    site: str = "llm.layer[*].attn"
    keep_ratio: float | None = None
    max_capacity_prompt: int | None = None
    window_size: int = 16
    kernel_size: int = 5
    min_keep: int = 16
    phases: tuple[Phase, ...] = PREFILL_ONLY
    auto_snap_full_attn: bool = True
    _query: AttnScoreQuery = field(init=False, repr=False, compare=False)
    _binding_notes: list[tuple[str, str]] = field(init=False, default_factory=list, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.phases = (self.phases,) if isinstance(self.phases, str) else tuple(self.phases)
        if self.window_size < 1:
            raise ConfigValidationError(f"SnapKV window_size must be >= 1, got {self.window_size}.")
        if self.min_keep < 0:
            raise ConfigValidationError(f"SnapKV min_keep must be >= 0, got {self.min_keep}.")
        if self.kernel_size < 1 or self.kernel_size % 2 == 0:
            raise ConfigValidationError(f"SnapKV kernel_size must be positive odd int, got {self.kernel_size}.")
        if self.keep_ratio is not None and self.max_capacity_prompt is not None:
            raise ConfigValidationError("SnapKV accepts either `keep_ratio` or `max_capacity_prompt`, not both.")
        if self.keep_ratio is not None and not (0.0 < self.keep_ratio <= 1.0):
            raise ConfigValidationError(f"SnapKV keep_ratio must be in (0, 1], got {self.keep_ratio}.")
        if self.keep_ratio is None and self.max_capacity_prompt is None:
            self.max_capacity_prompt = 128
        if self.max_capacity_prompt is not None and self.max_capacity_prompt < 1:
            raise ConfigValidationError(f"SnapKV max_capacity_prompt must be >= 1, got {self.max_capacity_prompt}.")
        self._query = AttnScoreQuery(query_mode="last_k", last_k=self.window_size, reduce_heads="mean")

    def bindings(self, spec: ModelSpecProtocol) -> Sequence[SiteBinding]:
        self._binding_notes = []
        raw_sites = spec.expand_sites(self.site)
        # Wildcard pattern (`llm.layer[*].attn`) auto-filters to `token_kv_cache` layers with deduplication;
        # explicit single-layer `site="llm.layer.0.attn"` NEVER snaps (preserves strict PlanConflictError):
        if "*" in self.site and self.auto_snap_full_attn:
            eligible, _ = resolve_eligible_layers(spec, "all_full_attn")
            sites = tuple(dict.fromkeys(
                s for s in raw_sites if spec.sites[s].state_kind == "token_kv_cache"
                and (spec.sites[s].component != "llm" or spec.sites[s].layer_idx in eligible)
            ))
            if len(sites) < len(raw_sites):
                self._binding_notes.append(
                    ("auto_filter", f"SnapKVPruner: filtered {len(raw_sites)} -> {len(sites)} token_kv_cache layers")
                )
        else:
            sites = raw_sites
        eff = ActionEffectSpec(action_kind="kv_prune")
        return tuple(
            SiteBinding(
                site=s,
                timing="post",
                phases=self.phases,
                mode="composable",
                signals=(self._query,),
                declared_effects=(eff,),
            )
            for s in sites
        )

    def on_post_site(self, ctx: SiteContext) -> Action | None:
        if not ctx.has_cache:
            return None
        raw = ctx.get_signal(self._query).to(torch.float32)
        scores_2d = raw.unsqueeze(0) if raw.ndim == 1 else raw
        bsz, kv_len = int(scores_2d.shape[0]), int(scores_2d.shape[1])
        dev = raw.device

        site_parts = ctx.site.split(".")
        l_idx = int(site_parts[2]) if (len(site_parts) >= 3 and site_parts[2].isdigit()) else None
        kv_val = ctx.layer_kv_valid_mask(l_idx) if l_idx is not None else None
        sample_lens = ctx.layer_sample_kv_lengths(l_idx) if l_idx is not None else None

        if kv_val is not None and sample_lens is not None and int(kv_val.shape[-1]) == kv_len:
            sample_keeps: list[int] = []
            for v_len in sample_lens:
                t_b = int(round(v_len * self.keep_ratio)) if self.keep_ratio is not None else int(self.max_capacity_prompt or v_len)
                sample_keeps.append(min(v_len, max(self.min_keep, self.window_size, t_b)))
            keep_max = max(sample_keeps) if sample_keeps else 0
            if keep_max >= kv_len and all(kb == vl for kb, vl in zip(sample_keeps, sample_lens)):
                return None
            rows_keep: list[torch.Tensor] = []
            kv_val_d = kv_val.to(dev)
            for b, (v_len, k_b) in enumerate(zip(sample_lens, sample_keeps)):
                val_idx = torch.argsort((~kv_val_d[b]).to(torch.uint8), stable=True)[:v_len]
                pad_idx = torch.argsort(kv_val_d[b].to(torch.uint8), stable=True)[: max(0, kv_len - v_len)]
                if k_b >= v_len:
                    sel_val = val_idx
                else:
                    pre_b = v_len - self.window_size
                    s_val = scores_2d[b].index_select(0, val_idx)
                    pooled_b = F.avg_pool1d(
                        s_val[:pre_b].view(1, 1, pre_b), kernel_size=self.kernel_size, stride=1, padding=self.kernel_size // 2
                    ).view(pre_b)
                    n_pre = max(0, k_b - self.window_size)
                    top_l = topk_preserve_order(pooled_b, n_pre)
                    win_l = torch.arange(pre_b, v_len, device=dev, dtype=torch.int64)
                    loc_keep, _ = torch.sort(torch.cat([top_l, win_l], dim=0))
                    sel_val = val_idx.index_select(0, loc_keep)
                pad_need = keep_max - k_b
                row_full, _ = torch.sort(torch.cat([sel_val, pad_idx[:pad_need]], dim=0) if pad_need > 0 else sel_val)
                rows_keep.append(row_full)
            keep_2d = torch.stack(rows_keep, dim=0)
            sc_tup = tuple(sample_keeps)
            if bsz == 1:
                return KVPrune.evict(keep_2d[0], timing="post_prefill", sample_counts=sc_tup)
            return KVPrune.evict(keep_2d, timing="post_prefill", batch_aligned=True, sample_counts=sc_tup)

        if self.keep_ratio is not None:
            target = int(round(kv_len * self.keep_ratio))
        else:
            assert self.max_capacity_prompt is not None
            target = int(self.max_capacity_prompt)
        keep_cnt = min(kv_len, max(self.min_keep, self.window_size, target))
        if keep_cnt >= kv_len:
            return None

        prefix_len = kv_len - self.window_size
        prefix_scores = scores_2d[:, :prefix_len].unsqueeze(1)
        pooled = F.avg_pool1d(
            prefix_scores, kernel_size=self.kernel_size, stride=1, padding=self.kernel_size // 2
        ).squeeze(1)
        win_idx = torch.arange(prefix_len, kv_len, device=dev, dtype=torch.int64)[None, :].expand(bsz, -1)
        n_prefix_keep = keep_cnt - self.window_size
        if n_prefix_keep > 0:
            top_pre = topk_preserve_order(pooled, n_prefix_keep)
            keep_2d, _ = torch.sort(torch.cat([top_pre, win_idx], dim=1), dim=1)
        else:
            keep_2d = win_idx
        if bsz == 1:
            return KVPrune.evict(keep_2d[0], timing="post_prefill")
        return KVPrune.evict(keep_2d, timing="post_prefill", batch_aligned=True)


__all__ = ["FastVPruner", "SnapKVPruner"]
