# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Read-only multimodal audio-visual information-flow probe (`AudioVisualFlowProbe`).

Layer L3 (`omnispeed.compressors.probes`): depends ONLY on `omnispeed.core`,
`omnispeed.compressors.*`, `torch`, and Python stdlib.
Provenance: Clean-room implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Sequence

import torch
from torch import Tensor

from omnispeed.compressors.functional._omni_ops import temporal_linear_cka
from omnispeed.compressors.functional.budget import resolve_eligible_layers
from omnispeed.core.compressor import Compressor, SiteBinding
from omnispeed.core.layout import Modality, ModalityMap
from omnispeed.core.state import RequestContext, SiteContext
from omnispeed.core.types import (
    AttnScoreQuery,
    ConfigValidationError,
    ModelSpecProtocol,
    PREFILL_ONLY,
    Phase,
)

ProbeQueryMode = Literal["last_token", "last_text_token", "last_k", "text_only", "all"]


def _layer_idx_from_site(site: str) -> int:
    parts = site.split(".")
    if len(parts) >= 4 and parts[1] == "layer" and parts[2].isdigit():
        return int(parts[2])
    return -1


def _sample_ranges(mmap: ModalityMap) -> list[tuple[int, int]]:
    n = mmap.num_tokens
    if mmap.layout == "padded_3d" and mmap.seq_len is not None:
        seq_l = int(mmap.seq_len)
        return [(b * seq_l, (b + 1) * seq_l) for b in range(mmap.batch_size)]
    if mmap.batch_size > 1 and mmap.host_sample_valid_counts is not None and sum(mmap.host_sample_valid_counts) == n:
        out: list[tuple[int, int]] = []
        off = 0
        for sv in mmap.host_sample_valid_counts:
            out.append((off, off + sv))
            off += sv
        return out
    return [(0, n)]


def _align_attn_scores(raw: Tensor, mmap: ModalityMap) -> Tensor:
    scores = raw.detach().to(dtype=torch.float32)
    if scores.ndim == 2 and mmap.layout == "padded_3d" and mmap.seq_len is not None:
        seq_l = int(mmap.seq_len)
        if int(scores.shape[1]) > seq_l:
            scores = scores[:, -seq_l:]
        return scores.reshape(-1)
    flat = scores.reshape(-1)
    if int(flat.shape[0]) > mmap.num_tokens:
        return flat[-mmap.num_tokens :]
    return flat


@dataclass
class AudioVisualFlowProbe(Compressor):
    """Read-only probe measuring per-layer modality attention mass and audio-visual Temporal CKA."""

    attn_site: str = "llm.layer[*].attn"
    block_site: str = "llm.layer[*].block"
    query_mode: ProbeQueryMode = "last_text_token"
    last_k: int = 8
    num_bins: int = 8
    phases: tuple[Phase, ...] = PREFILL_ONLY
    key_prefix: str = "av_flow"
    _llm_q: AttnScoreQuery = field(init=False, repr=False, compare=False)
    _attn_sites: frozenset[str] = field(default_factory=frozenset, init=False, repr=False, compare=False)
    _block_sites: frozenset[str] = field(default_factory=frozenset, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.phases = (self.phases,) if isinstance(self.phases, str) else tuple(self.phases)
        if self.num_bins < 3:
            raise ConfigValidationError(f"AudioVisualFlowProbe num_bins must be >= 3 to avoid degenerate 2-bin CKA, got {self.num_bins}.")
        if self.last_k < 1:
            raise ConfigValidationError(f"AudioVisualFlowProbe last_k must be >= 1, got {self.last_k}.")
        self._llm_q = AttnScoreQuery(query_mode=self.query_mode, last_k=self.last_k, reduce_heads="mean")

    def bindings(self, spec: ModelSpecProtocol) -> Sequence[SiteBinding]:
        eligible_attn, _ = resolve_eligible_layers(spec, "all_full_attn", require_full_attn=True)
        eligible_set = frozenset(eligible_attn)
        attn_set: set[str] = set()
        block_set: set[str] = set()
        site_order: list[str] = []

        for s in spec.expand_sites(self.attn_site):
            l_idx = _layer_idx_from_site(s)
            if l_idx >= 0 and l_idx not in eligible_set:
                continue
            if s not in attn_set:
                attn_set.add(s)
                site_order.append(s)
        for s in spec.expand_sites(self.block_site):
            block_set.add(s)
            if s not in attn_set and s not in site_order:
                site_order.append(s)

        out = [
            SiteBinding(
                site=s,
                timing="post",
                phases=self.phases,
                mode="read_only",
                signals=(self._llm_q,) if s in attn_set else (),
            )
            for s in site_order
        ]
        self._attn_sites = frozenset(attn_set)
        self._block_sites = frozenset(block_set)
        return tuple(out)

    def _publish_summary(self, ctx: SiteContext | RequestContext, st: dict[str, Any]) -> None:
        summary = {
            "attn_mass_by_modality": dict(st.get("attn_mass_by_modality", {})),
            "temporal_cka_by_layer": dict(st.get("temporal_cka_by_layer", {})),
        }
        ctx.record_result(self.key_prefix, summary)

    def on_request_start(self, ctx: RequestContext) -> None:
        st = ctx.state_for(self)
        st["attn_mass_by_modality"] = {}
        st["temporal_cka_by_layer"] = {}

    def on_request_end(self, ctx: RequestContext) -> None:
        st = ctx.state_for(self)
        self._publish_summary(ctx, st)

    @torch.no_grad()
    def on_post_site(self, ctx: SiteContext) -> None:
        st = ctx.state
        attn_map: dict[int, dict[str, Tensor]] = st.setdefault("attn_mass_by_modality", {})
        cka_map: dict[int, Tensor] = st.setdefault("temporal_cka_by_layer", {})
        l_idx = _layer_idx_from_site(ctx.site)
        mmap = ctx.modality_map

        if ctx.site in self._attn_sites:
            scores = _align_attn_scores(ctx.get_signal(self._llm_q), mmap)
            if int(scores.shape[0]) != mmap.num_tokens:
                raise ConfigValidationError(
                    f"AudioVisualFlowProbe attention length mismatch at {ctx.site!r}: "
                    f"got {int(scores.shape[0])}, expected {mmap.num_tokens}."
                )
            dev = scores.device
            zero = torch.zeros((), dtype=torch.float32, device=dev)
            valid = mmap.valid_mask.to(device=dev)
            mod = mmap.modality.to(device=dev)
            safe_sc = torch.where(valid, scores, zero)
            is_vis = valid & ((mod == int(Modality.VISION)) | (mod == int(Modality.VIDEO)))
            is_aud = valid & (mod == int(Modality.AUDIO))
            is_txt = valid & ((mod == int(Modality.TEXT)) | (mod == int(Modality.SYSTEM)))
            entry = {
                "vision_mass": torch.where(is_vis, safe_sc, zero).sum(),
                "audio_mass": torch.where(is_aud, safe_sc, zero).sum(),
                "text_mass": torch.where(is_txt, safe_sc, zero).sum(),
                "total_mass": safe_sc.sum(),
            }
            attn_map[l_idx] = entry
            ctx.record_result(f"{self.key_prefix}/{ctx.site}", entry)
            self._publish_summary(ctx, st)

        if ctx.site in self._block_sites:
            h = ctx.hidden.detach().reshape(-1, ctx.hidden.shape[-1])
            dev = h.device
            valid = mmap.valid_mask.to(device=dev)
            mod = mmap.modality.to(device=dev)
            is_vis = valid & ((mod == int(Modality.VISION)) | (mod == int(Modality.VIDEO)))
            is_aud = valid & (mod == int(Modality.AUDIO))
            ranges = _sample_ranges(mmap)
            if ranges:
                ckas = []
                pair_w = []
                for s, e in ranges:
                    v_sl, a_sl = is_vis[s:e], is_aud[s:e]
                    ckas.append(temporal_linear_cka(h[s:e], h[s:e], num_bins=self.num_bins, valid_a=v_sl, valid_b=a_sl))
                    pair_w.append((v_sl.any() & a_sl.any()).to(dtype=torch.float32))
                w_stack = torch.stack(pair_w, dim=0)
                cka_val = (torch.stack(ckas, dim=0) * w_stack).sum() / w_stack.sum().clamp_min(1.0)
            else:
                cka_val = torch.zeros((), dtype=torch.float32, device=dev)
            cka_map[l_idx] = cka_val
            ctx.record_result(f"{self.key_prefix}/{ctx.site}", {"temporal_cka": cka_val})
            self._publish_summary(ctx, st)
        return None


__all__ = ["AudioVisualFlowProbe"]
