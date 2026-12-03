# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Zero-boilerplate read-only analysis probes (`mode='read_only'`).

Layer L3 (`omnispeed.compressors.probes`): depends ONLY on `omnispeed.core`, `torch`, and stdlib.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Sequence

import torch

from omnispeed.core.compressor import Compressor, SiteBinding
from omnispeed.core.layout import Modality
from omnispeed.core.state import SiteContext
from omnispeed.core.types import (
    ActionEffectSpec,
    AttnScoreQuery,
    ENC_ATTN_MASS,
    ModelSpecProtocol,
    PREFILL_ONLY,
    Phase,
)


@dataclass
class HiddenStatsProbe(Compressor):
    """Read-only probe recording token counts and L2 norms at arbitrary `site` patterns into `rt.results`."""

    site: str = "llm.layer[*].block"
    timing: Literal["pre", "post"] = "post"
    phases: tuple[Phase, ...] = PREFILL_ONLY
    key_prefix: str = "hidden_stats"

    def __post_init__(self) -> None:
        self.phases = (self.phases,) if isinstance(self.phases, str) else tuple(self.phases)

    def bindings(self, spec: ModelSpecProtocol) -> Sequence[SiteBinding]:
        return tuple(
            SiteBinding(site=s, timing=self.timing, phases=self.phases, mode="read_only")
            for s in spec.expand_sites(self.site)
        )

    def _record(self, ctx: SiteContext) -> None:
        h = ctx.hidden.detach().to(torch.float32).reshape(-1, ctx.hidden.shape[-1])
        norms = torch.linalg.vector_norm(h, ord=2, dim=-1)
        ctx.record_result(
            f"{self.key_prefix}/{ctx.site}:{ctx.timing}",
            {
                "num_tokens": ctx.modality_map.num_tokens,
                "mean_l2": norms.mean(),
                "max_l2": norms.amax(),
            },
        )

    def on_pre_site(self, ctx: SiteContext) -> None:
        if self.timing == "pre":
            self._record(ctx)
        return None

    def on_post_site(self, ctx: SiteContext) -> None:
        if self.timing == "post":
            self._record(ctx)
        return None


@dataclass
class AttnMassProbe(Compressor):
    """Read-only probe capturing vision vs text attention mass distribution across subscribed sites."""

    site: str = "llm.layer[*].attn"
    query_mode: Literal["last_token", "last_k", "text_only", "all"] = "last_token"
    last_k: int = 8
    target_modality: str | tuple[str, ...] = "vision"
    phases: tuple[Phase, ...] = PREFILL_ONLY
    key_prefix: str = "attn_mass"
    _llm_q: AttnScoreQuery = field(init=False, repr=False, compare=False)
    _encoder_sites: frozenset[str] = field(default_factory=frozenset, init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        from omnispeed.core.modality import canonical_target_modality, resolve_target_modalities

        self.phases = (self.phases,) if isinstance(self.phases, str) else tuple(self.phases)
        self.target_modality = canonical_target_modality(self.target_modality)
        resolve_target_modalities(self.target_modality)
        self._llm_q = AttnScoreQuery(query_mode=self.query_mode, last_k=self.last_k, reduce_heads="mean")

    def bindings(self, spec: ModelSpecProtocol) -> Sequence[SiteBinding]:
        out: list[SiteBinding] = []
        enc_sites: set[str] = set()
        for s in spec.expand_sites(self.site):
            s_spec = spec.sites[s]
            comp_spec = spec.components.get(s_spec.component)
            is_encoder = (
                bool(comp_spec.is_frontend) and s_spec.kind != "projector"
                if comp_spec is not None
                else s_spec.component in ("vision", "audio")
            )
            if is_encoder:
                enc_sites.add(s)
            sig = (ENC_ATTN_MASS,) if is_encoder else (self._llm_q,)
            out.append(SiteBinding(site=s, timing="post", phases=self.phases, mode="read_only", signals=sig))
        self._encoder_sites = frozenset(enc_sites)
        return tuple(out)

    def on_post_site(self, ctx: SiteContext) -> None:
        if ctx.site in self._encoder_sites:
            mass = ctx.get_signal(ENC_ATTN_MASS).detach()
            ctx.record_result(f"{self.key_prefix}/{ctx.site}", {"total_mass": mass.sum(), "max_mass": mass.amax()})
        else:
            from omnispeed.core.modality import resolve_target_modalities, scope_to_kv_tag

            scores = ctx.get_signal(self._llm_q).detach().reshape(-1)
            mmap = ctx.modality_map
            tgt_mods = resolve_target_modalities(self.target_modality)
            if scores.shape[0] == mmap.num_tokens:
                if tgt_mods is None:
                    is_tgt = mmap.valid_mask.to(scores.device)
                else:
                    mod_d = mmap.modality.to(scores.device)
                    is_tgt = torch.zeros_like(mod_d, dtype=torch.bool)
                    for m_e in tgt_mods:
                        is_tgt = is_tgt | (mod_d == int(m_e))
                vis_share = torch.where(is_tgt, scores, torch.zeros_like(scores)).sum()
            else:
                parts = ctx.site.split(".")
                l_idx = int(parts[2]) if (len(parts) >= 4 and parts[1] == "layer" and parts[2].isdigit()) else -1
                tags = ctx.layer_kv_scope_tags(l_idx) if l_idx >= 0 else None
                tags_flat = tags.reshape(-1) if tags is not None else None
                if tags_flat is not None and tags_flat.shape[0] == scores.shape[0]:
                    tf = tags_flat.to(scores.device)
                    if tgt_mods is None:
                        is_tgt = tf != 0
                    else:
                        is_tgt = torch.zeros_like(tf, dtype=torch.bool)
                        for m_e in tgt_mods:
                            t_code = scope_to_kv_tag(getattr(m_e, "scope_name", m_e.name.lower()))
                            if t_code is not None:
                                is_tgt = is_tgt | (tf == t_code)
                    vis_share = torch.where(is_tgt, scores, torch.zeros_like(scores)).sum()
                else:
                    vis_share = torch.full((), float("nan"), dtype=scores.dtype, device=scores.device)
            res_key = f"{self.key_prefix}/{ctx.site}:decode" if ctx.phase == "decode" else f"{self.key_prefix}/{ctx.site}"
            ctx.record_result(
                res_key,
                {"total_mass": scores.sum(), "vision_mass": vis_share},
            )
        return None


__all__ = ["AttnMassProbe", "HiddenStatsProbe"]
