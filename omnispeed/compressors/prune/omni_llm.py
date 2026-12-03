# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""LLM-stage and multi-stage omni-modal token compressors (5 methods).

Layer L3 (`omnispeed.compressors`): depends ONLY on `omnispeed.core`,
`omnispeed.compressors.*`, `torch`, and Python stdlib.
Provenance: Clean-room implementations for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Literal, Sequence

import torch
from torch import Tensor, nn
from torch.nn import functional as F

from omnispeed.compressors.functional._omni_ops import cross_modal_cosine
from omnispeed.compressors.functional.budget import resolve_eligible_layers, stage_layer_schedule
from omnispeed.compressors.functional.scoring import cosine_redundancy, feature_salience
from omnispeed.compressors.functional.selection import maxmin_diversity_select, topk_preserve_order
from omnispeed.compressors.prune.omni_frontend import (
    QueryMode,
    execute_omni_token_action,
    extract_attn_scores,
    host_sample_slices,
    norm_01,
    resolve_omni_towers,
    validate_ratio,
)
from omnispeed.core.compressor import Compressor, SiteBinding
from omnispeed.core.layout import Modality
from omnispeed.core.modality import ModalityCode, NamedScope, canonical_target_modality, resolve_target_modalities
from omnispeed.core.state import PrepareContext, SiteContext
from omnispeed.core.types import (
    Action, ActionEffectSpec, AttnScoreQuery, ConfigValidationError,
    ModelSpecProtocol, PREFILL_AND_TRAIN, Phase,
)

_PRUNE_EFF = (ActionEffectSpec(action_kind="token_prune"),)


def _select_per_mod_scores(scores: Tensor, cand_b: Tensor, mod_b: Tensor, keep_m: dict[ModalityCode, int], keep_tot: int) -> Tensor:
    if not keep_m:
        return topk_preserve_order(scores, keep_tot, valid_mask=cand_b)
    picks = [topk_preserve_order(scores, km, valid_mask=cand_b & (mod_b == int(m))) for m, km in keep_m.items() if km > 0]
    return torch.cat(picks, dim=0).sort().values if picks else torch.empty(0, dtype=torch.int64, device=scores.device)


def _window_ids_for_mask(mask: Tensor, window_size: int) -> Tensor:
    rank = (mask.long().cumsum(0) - 1).clamp_min(0)
    return torch.where(mask, rank // max(1, int(window_size)), torch.zeros_like(rank))


def _align_vector_dim(vec: Tensor, target_dim: int) -> Tensor:
    d_in = int(vec.shape[-1])
    if d_in == target_dim:
        return vec
    return vec[..., :target_dim] if d_in > target_dim else F.pad(vec, (0, target_dim - d_in))


class _OmniSIFTSteRouter(nn.Module):
    """Lightweight 2-layer MLP Straight-Through Estimator router for `OmniSIFTPruner`."""

    def __init__(self, in_dim: int, hidden_dim: int = 64) -> None:
        super().__init__()
        self.in_dim = int(in_dim)
        self.fc1 = nn.Linear(self.in_dim, int(hidden_dim))
        self.fc2 = nn.Linear(int(hidden_dim), 1)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(F.gelu(self.fc1(x))).squeeze(-1)


@dataclass
class SEATSPruner(Compressor):
    """`SEATS`: stage-adaptive frontend diversity + mid-layer attention + deep-layer withdrawal."""

    frontend_keep_ratio: float = 0.75
    mid_keep_ratio: float = 0.5
    withdraw_keep_ratio: float = 0.25
    mid_layer: int = 1
    withdraw_layer: int | None = 3
    window_size: int = 8
    token_scope: NamedScope = "media"
    query_mode: QueryMode = "last_text_token"
    auto_snap_full_attn: bool = True
    min_keep: int = 1
    phases: tuple[Phase, ...] = PREFILL_AND_TRAIN
    _frontend_sites: frozenset[str] = field(default_factory=frozenset, init=False, repr=False, compare=False)
    _mid_site: str = field(default="", init=False, repr=False, compare=False)
    _withdraw_site: str = field(default="", init=False, repr=False, compare=False)
    _attn_q: AttnScoreQuery = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.phases = (self.phases,) if isinstance(self.phases, str) else tuple(self.phases)
        validate_ratio("SEATSPruner frontend_keep_ratio", self.frontend_keep_ratio)
        validate_ratio("SEATSPruner mid_keep_ratio", self.mid_keep_ratio)
        validate_ratio("SEATSPruner withdraw_keep_ratio", self.withdraw_keep_ratio, allow_zero=True)
        if self.mid_layer < 0 or self.window_size < 1 or self.min_keep < 0 or (self.withdraw_layer is not None and self.withdraw_layer < 0):
            raise ConfigValidationError("SEATSPruner requires mid_layer>=0, withdraw_layer>=0, window_size>=1, min_keep>=0.")
        self.token_scope = canonical_target_modality(self.token_scope)
        self._attn_q = AttnScoreQuery(query_mode=self.query_mode, reduce_heads="mean")

    def bindings(self, spec: ModelSpecProtocol) -> Sequence[SiteBinding]:
        vis_s, aud_s, _, _ = resolve_omni_towers(spec, require_both=False)
        fe_sites = tuple(dict.fromkeys(s for s in (vis_s, aud_s) if s is not None))
        self._frontend_sites = frozenset(fe_sites)
        out = [SiteBinding(site=s, phases=self.phases, timing="post", mode="composable", declared_effects=_PRUNE_EFF) for s in fe_sites]

        mid_idx = resolve_eligible_layers(spec, (int(self.mid_layer),), require_full_attn=True, auto_snap=self.auto_snap_full_attn)[0][0]
        self._mid_site = f"llm.layer.{mid_idx}.block"
        out.append(SiteBinding(site=self._mid_site, phases=self.phases, timing="post", mode="composable", signals=(self._attn_q,), declared_effects=_PRUNE_EFF))

        self._withdraw_site = ""
        if self.withdraw_layer is not None and float(self.withdraw_keep_ratio) < 1.0:
            all_llm = resolve_eligible_layers(spec, "all", require_full_attn=False)[0]
            if all_llm:
                w_idx = min(int(self.withdraw_layer), all_llm[-1])
                if w_idx > mid_idx and f"llm.layer.{w_idx}.block" in spec.sites:
                    self._withdraw_site = f"llm.layer.{w_idx}.block"
                    out.append(SiteBinding(site=self._withdraw_site, phases=self.phases, timing="post", mode="composable", declared_effects=_PRUNE_EFF))
        return tuple(out)

    @torch.no_grad()
    def on_post_site(self, ctx: SiteContext) -> Action | None:
        if ctx.site in self._frontend_sites:
            win = int(self.window_size)

            def _pick_fe(b, sl, h_s, v_b, cand_b, kf_b, mod_b, keep_m, keep_tot):
                del b, sl, v_b, kf_b
                sal = norm_01(feature_salience(h_s, mode="l2", valid_mask=cand_b), cand_b)
                if not keep_m:
                    return maxmin_diversity_select(h_s, keep_tot, init_scores=sal, bucket_ids=_window_ids_for_mask(cand_b, win), valid_mask=cand_b)
                picks = [
                    maxmin_diversity_select(h_s, km, init_scores=sal, bucket_ids=_window_ids_for_mask(cand_b & (mod_b == int(m)), win), valid_mask=cand_b & (mod_b == int(m)))
                    for m, km in keep_m.items() if km > 0
                ]
                return torch.cat(picks, dim=0).sort().values if picks else torch.empty(0, dtype=torch.int64, device=h_s.device)

            return execute_omni_token_action(ctx, self.token_scope, self.frontend_keep_ratio, self.min_keep, _pick_fe)

        if ctx.site == self._mid_site:
            attn_sc = extract_attn_scores(ctx, self._attn_q)
            return execute_omni_token_action(
                ctx, self.token_scope, self.mid_keep_ratio, self.min_keep,
                lambda b, sl, h_s, v_b, cand_b, kf_b, mod_b, keep_m, keep_tot: _select_per_mod_scores(attn_sc[sl], cand_b, mod_b, keep_m, keep_tot),
            )

        if self._withdraw_site and ctx.site == self._withdraw_site:
            w_min = 0 if float(self.withdraw_keep_ratio) == 0.0 else self.min_keep
            return execute_omni_token_action(
                ctx, self.token_scope, self.withdraw_keep_ratio, w_min,
                lambda b, sl, h_s, v_b, cand_b, kf_b, mod_b, keep_m, keep_tot: _select_per_mod_scores(feature_salience(h_s, mode="l2", valid_mask=cand_b), cand_b, mod_b, keep_m, keep_tot),
            )
        return None


@dataclass
class OmniPackPruner(Compressor):
    """`OmniPack`: unified frontend intra-modal deduplication + LLM attention refinement with recycling."""

    frontend_keep_ratio: float = 0.75
    llm_keep_ratio: float = 0.5
    llm_layer: int = 2
    token_scope: NamedScope = "media"
    query_mode: QueryMode = "last_text_token"
    auto_snap_full_attn: bool = True
    min_keep: int = 1
    phases: tuple[Phase, ...] = PREFILL_AND_TRAIN
    _frontend_sites: frozenset[str] = field(default_factory=frozenset, init=False, repr=False, compare=False)
    _llm_site: str = field(default="", init=False, repr=False, compare=False)
    _attn_q: AttnScoreQuery = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.phases = (self.phases,) if isinstance(self.phases, str) else tuple(self.phases)
        validate_ratio("OmniPackPruner frontend_keep_ratio", self.frontend_keep_ratio)
        validate_ratio("OmniPackPruner llm_keep_ratio", self.llm_keep_ratio)
        if self.llm_layer < 0 or self.min_keep < 0:
            raise ConfigValidationError("OmniPackPruner requires llm_layer>=0 and min_keep>=0.")
        self.token_scope = canonical_target_modality(self.token_scope)
        self._attn_q = AttnScoreQuery(query_mode=self.query_mode, reduce_heads="mean")

    def bindings(self, spec: ModelSpecProtocol) -> Sequence[SiteBinding]:
        vis_s, aud_s, _, _ = resolve_omni_towers(spec, require_both=False)
        fe_sites = tuple(dict.fromkeys(s for s in (vis_s, aud_s) if s is not None))
        self._frontend_sites = frozenset(fe_sites)
        out = [SiteBinding(site=s, phases=self.phases, timing="post", mode="composable", declared_effects=_PRUNE_EFF) for s in fe_sites]
        resolved = resolve_eligible_layers(spec, (int(self.llm_layer),), require_full_attn=True, auto_snap=self.auto_snap_full_attn)[0]
        self._llm_site = f"llm.layer.{resolved[0]}.block"
        out.append(SiteBinding(site=self._llm_site, phases=self.phases, timing="post", mode="composable", signals=(self._attn_q,), declared_effects=_PRUNE_EFF))
        return tuple(out)

    @torch.no_grad()
    def on_post_site(self, ctx: SiteContext) -> Action | None:
        if ctx.site in self._frontend_sites:
            def _pick_fe(b, sl, h_s, v_b, cand_b, kf_b, mod_b, keep_m, keep_tot):
                del b, sl, v_b, kf_b
                non_red = norm_01(1.0 - cosine_redundancy(h_s, mode="adjacent", bucket_ids=mod_b, valid_mask=cand_b), cand_b)
                sal = norm_01(feature_salience(h_s, mode="l2", valid_mask=cand_b), cand_b)
                return _select_per_mod_scores(non_red + 0.25 * sal, cand_b, mod_b, keep_m, keep_tot)

            return execute_omni_token_action(ctx, self.token_scope, self.frontend_keep_ratio, self.min_keep, _pick_fe, merge_dropped=True)

        if ctx.site == self._llm_site:
            attn_sc = extract_attn_scores(ctx, self._attn_q)
            return execute_omni_token_action(
                ctx, self.token_scope, self.llm_keep_ratio, self.min_keep,
                lambda b, sl, h_s, v_b, cand_b, kf_b, mod_b, keep_m, keep_tot: _select_per_mod_scores(attn_sc[sl], cand_b, mod_b, keep_m, keep_tot),
                merge_dropped=True,
            )
        return None


@dataclass
class OmniFitPruner(Compressor):
    """`OmniFit`: multi-layer adaptive intra-modal redundancy + cross-modal alignment + attention pruning."""

    keep_ratio: float = 0.5
    stages: tuple[int, ...] = ()
    schedule_shape: Literal["linear", "concave", "pyramid", "step"] = "pyramid"
    attn_weight: float = 0.5
    cross_weight: float = 0.3
    intra_weight: float = 0.2
    token_scope: NamedScope = "media"
    query_mode: QueryMode = "last_text_token"
    auto_snap_full_attn: bool = True
    min_keep: int = 1
    phases: tuple[Phase, ...] = PREFILL_AND_TRAIN
    _ratios: dict[str, float] = field(default_factory=dict, init=False, repr=False, compare=False)
    _attn_q: AttnScoreQuery = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.phases = (self.phases,) if isinstance(self.phases, str) else tuple(self.phases)
        self.stages = tuple(int(i) for i in self.stages)
        validate_ratio("OmniFitPruner keep_ratio", self.keep_ratio)
        if self.schedule_shape not in ("linear", "concave", "pyramid", "step"):
            raise ConfigValidationError(f"Unsupported OmniFitPruner schedule_shape={self.schedule_shape!r}.")
        if self.min_keep < 0 or self.attn_weight < 0.0 or self.cross_weight < 0.0 or self.intra_weight < 0.0:
            raise ConfigValidationError("OmniFitPruner weights and min_keep must be nonnegative.")
        self.token_scope = canonical_target_modality(self.token_scope)
        self._attn_q = AttnScoreQuery(query_mode=self.query_mode, reduce_heads="mean")

    def bindings(self, spec: ModelSpecProtocol) -> Sequence[SiteBinding]:
        if self.stages:
            layers = resolve_eligible_layers(spec, self.stages, require_full_attn=True, auto_snap=self.auto_snap_full_attn)[0]
        else:
            all_full = resolve_eligible_layers(spec, "all_full_attn", require_full_attn=True)[0]
            layers = all_full[1:] if len(all_full) > 1 else all_full
        layers = tuple(sorted(set(layers)))
        if not layers:
            raise ConfigValidationError("OmniFitPruner found no eligible full-attention decoder layers.")
        sched = stage_layer_schedule(max(layers) + 1, layers, shape=self.schedule_shape, final_ratio=self.keep_ratio, relative_to="current")
        self._ratios = {f"llm.layer.{i}.block": r for i, r in sched.items()}
        return tuple(
            SiteBinding(site=s, phases=self.phases, timing="post", mode="composable", signals=(self._attn_q,), declared_effects=_PRUNE_EFF)
            for s in self._ratios
        )

    @torch.no_grad()
    def on_post_site(self, ctx: SiteContext) -> Action | None:
        ratio = self._ratios.get(ctx.site)
        if ratio is None:
            return None
        attn_sc = extract_attn_scores(ctx, self._attn_q)

        def _pick(b, sl, h_s, v_b, cand_b, kf_b, mod_b, keep_m, keep_tot):
            del b, v_b, kf_b
            vis_m = cand_b & ((mod_b == int(Modality.VISION)) | (mod_b == int(Modality.VIDEO)))
            aud_m = cand_b & (mod_b == int(Modality.AUDIO))
            a_norm = norm_01(attn_sc[sl], cand_b)
            intra_nov = norm_01(1.0 - cosine_redundancy(h_s, mode="adjacent", bucket_ids=mod_b, valid_mask=cand_b), cand_b)
            cm_v = cross_modal_cosine(h_s, h_s, reduce="max", valid_primary=vis_m, valid_guide=aud_m)
            cm_a = cross_modal_cosine(h_s, h_s, reduce="max", valid_primary=aud_m, valid_guide=vis_m)
            cross_norm = norm_01(torch.where(vis_m, cm_v, cm_a), cand_b)
            scores = float(self.attn_weight) * a_norm + float(self.cross_weight) * cross_norm + float(self.intra_weight) * intra_nov
            return _select_per_mod_scores(scores, cand_b, mod_b, keep_m, keep_tot)

        return execute_omni_token_action(ctx, self.token_scope, ratio, self.min_keep, _pick)


@dataclass
class MoCoPruner(Compressor):
    """`MoCo`: modality-decoupled LLM pruning (early audio pruning, later vision pruning)."""

    audio_layer: int = 1
    vision_layer: int = 2
    audio_keep_ratio: float = 0.5
    vision_keep_ratio: float = 0.5
    token_scope: NamedScope = "media"
    query_mode: QueryMode = "last_text_token"
    auto_snap_full_attn: bool = True
    min_keep: int = 1
    phases: tuple[Phase, ...] = PREFILL_AND_TRAIN
    _audio_site: str = field(default="", init=False, repr=False, compare=False)
    _vision_site: str = field(default="", init=False, repr=False, compare=False)
    _attn_q: AttnScoreQuery = field(init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.phases = (self.phases,) if isinstance(self.phases, str) else tuple(self.phases)
        validate_ratio("MoCoPruner audio_keep_ratio", self.audio_keep_ratio)
        validate_ratio("MoCoPruner vision_keep_ratio", self.vision_keep_ratio)
        if self.audio_layer < 0 or self.vision_layer < 0 or self.min_keep < 0:
            raise ConfigValidationError("MoCoPruner requires audio_layer>=0, vision_layer>=0, min_keep>=0.")
        self.token_scope = canonical_target_modality(self.token_scope)
        self._attn_q = AttnScoreQuery(query_mode=self.query_mode, reduce_heads="mean")

    def bindings(self, spec: ModelSpecProtocol) -> Sequence[SiteBinding]:
        aud_l = resolve_eligible_layers(spec, (int(self.audio_layer),), require_full_attn=True, auto_snap=self.auto_snap_full_attn)[0][0]
        vis_l = resolve_eligible_layers(spec, (int(self.vision_layer),), require_full_attn=True, auto_snap=self.auto_snap_full_attn)[0][0]
        self._audio_site, self._vision_site = f"llm.layer.{aud_l}.block", f"llm.layer.{vis_l}.block"
        sites = tuple(dict.fromkeys((self._audio_site, self._vision_site)))
        return tuple(
            SiteBinding(site=s, phases=self.phases, timing="post", mode="composable", signals=(self._attn_q,), declared_effects=_PRUNE_EFF)
            for s in sites
        )

    @torch.no_grad()
    def on_post_site(self, ctx: SiteContext) -> Action | None:
        if ctx.site not in (self._audio_site, self._vision_site):
            return None
        tgt_set = resolve_target_modalities(self.token_scope)
        allow_aud = tgt_set is None or (Modality.AUDIO in tgt_set)
        allow_vis = tgt_set is None or bool(set(tgt_set) & {Modality.VISION, Modality.VIDEO})
        attn_sc = extract_attn_scores(ctx, self._attn_q)
        pick = lambda b, sl, h_s, v_b, cand_b, kf_b, mod_b, keep_m, keep_tot: _select_per_mod_scores(attn_sc[sl], cand_b, mod_b, keep_m, keep_tot)
        if self._audio_site == self._vision_site:
            if not allow_aud and not allow_vis:
                return None
            if allow_aud and not allow_vis:
                return execute_omni_token_action(ctx, "audio", self.audio_keep_ratio, self.min_keep, pick)
            if allow_vis and not allow_aud:
                return execute_omni_token_action(ctx, ("vision", "video"), self.vision_keep_ratio, self.min_keep, pick)
            mmap = ctx.modality_map
            n_aud = mmap.count(Modality.AUDIO, unprotected=True) or 0
            n_vis = mmap.count((Modality.VISION, Modality.VIDEO), unprotected=True) or 0
            tot = n_aud + n_vis
            eff_r = (
                (n_aud * float(self.audio_keep_ratio) + n_vis * float(self.vision_keep_ratio)) / float(tot)
                if tot > 0
                else 0.5 * (float(self.audio_keep_ratio) + float(self.vision_keep_ratio))
            )
            w = {Modality.AUDIO: float(self.audio_keep_ratio), Modality.VISION: float(self.vision_keep_ratio), Modality.VIDEO: float(self.vision_keep_ratio)}
            return execute_omni_token_action(ctx, self.token_scope, min(1.0, max(1e-6, eff_r)), self.min_keep, pick, weights=w)
        if ctx.site == self._audio_site:
            return execute_omni_token_action(ctx, "audio", self.audio_keep_ratio, self.min_keep, pick) if allow_aud else None
        return execute_omni_token_action(ctx, ("vision", "video"), self.vision_keep_ratio, self.min_keep, pick) if allow_vis else None


@dataclass
class OmniSIFTPruner(Compressor):
    """`OmniSIFT`: vision-guided asymmetric audio pruning (visual projector -> audio projector).

    Supports trainable `mode='ste_router'` (fail-fast on inference if `weights_loaded=False`)
    and explicit training-free `mode='similarity_approx'`.
    """

    keep_ratio: float = 0.5
    mode: Literal["ste_router", "similarity_approx"] = "ste_router"
    weights_loaded: bool = False
    hidden_dim: int = 64
    token_scope: NamedScope = "audio"
    min_keep: int = 1
    phases: tuple[Phase, ...] = PREFILL_AND_TRAIN
    _vis_site: str = field(default="", init=False, repr=False, compare=False)
    _aud_site: str = field(default="", init=False, repr=False, compare=False)
    _router_mod: _OmniSIFTSteRouter | None = field(default=None, init=False, repr=False, compare=False)
    _router_attr: str = field(default="_omnisift_ste_router", init=False, repr=False, compare=False)

    def __post_init__(self) -> None:
        self.phases = (self.phases,) if isinstance(self.phases, str) else tuple(self.phases)
        validate_ratio("OmniSIFTPruner keep_ratio", self.keep_ratio)
        if self.mode not in ("ste_router", "similarity_approx") or self.hidden_dim < 1 or self.min_keep < 0:
            raise ConfigValidationError("OmniSIFTPruner requires valid mode, hidden_dim>=1, min_keep>=0.")
        if self.mode == "ste_router" and not self.weights_loaded and "train" not in self.phases:
            raise ConfigValidationError(
                "OmniSIFTPruner(mode='ste_router') with inference-only phases requires weights_loaded=True "
                "(or switch to mode='similarity_approx')."
            )
        self.token_scope = canonical_target_modality(self.token_scope)

    def bindings(self, spec: ModelSpecProtocol) -> Sequence[SiteBinding]:
        vis_s, aud_s, vis_tower, _ = resolve_omni_towers(spec, require_both=True)
        assert vis_s is not None and aud_s is not None
        self._vis_site, self._aud_site = vis_s, aud_s
        return (
            SiteBinding(site=vis_s, phases=self.phases, timing="post", mode="read_only"),
            SiteBinding(site=aud_s, phases=self.phases, timing="post", mode="composable", declared_effects=_PRUNE_EFF, depends_on_towers=(vis_tower,)),
        )

    def on_prepare(self, ctx: PrepareContext) -> None:
        if self.mode != "ste_router":
            return
        owner = ctx.get_module(self._aud_site, role="site")
        existing = getattr(owner, self._router_attr, None)
        if isinstance(existing, _OmniSIFTSteRouter):
            self._router_mod = existing
            return
        comp = ctx.spec.components.get(self._aud_site)
        out_dim = int(dict(getattr(comp, "metadata", ())).get("out_dim", 0)) if comp is not None else 0
        if out_dim <= 0:
            for m in reversed(list(owner.modules())):
                if isinstance(m, nn.Linear):
                    out_dim = int(m.out_features)
                    break
        if out_dim <= 0:
            if self.weights_loaded:
                raise ConfigValidationError(
                    f"OmniSIFTPruner(mode='ste_router', weights_loaded=True) cannot resolve router out_dim at {self._aud_site!r}."
                )
            return
        router = _OmniSIFTSteRouter(out_dim, self.hidden_dim)
        p0 = next(owner.parameters(), None)
        if p0 is not None:
            router = router.to(device=p0.device, dtype=torch.float32)
        ctx.attach_submodule(owner, self._router_attr, router)
        self._router_mod = router

    def on_teardown(self, ctx: PrepareContext) -> None:
        del ctx
        self._router_mod = None

    def _ensure_router(self, in_dim: int, device: torch.device, *, is_train: bool) -> _OmniSIFTSteRouter:
        if self._router_mod is None or self._router_mod.in_dim != in_dim:
            if not is_train:
                raise ConfigValidationError(
                    f"OmniSIFTPruner(mode='ste_router') missing prepared trained router matching in_dim={in_dim} during inference."
                )
            self._router_mod = _OmniSIFTSteRouter(in_dim, self.hidden_dim).to(device=device, dtype=torch.float32)
            self.weights_loaded = False
        elif next(self._router_mod.parameters()).device != device:
            self._router_mod = self._router_mod.to(device=device)
        return self._router_mod

    def on_post_site(self, ctx: SiteContext) -> Action | None:
        mmap = ctx.modality_map
        if ctx.site == self._vis_site or (not self._vis_site and mmap.domain in ("projector", "projector_video")):
            h_flat = ctx.hidden.detach().reshape(-1, ctx.hidden.shape[-1])
            slices, _ = host_sample_slices(mmap)
            ctx.state["omnisift_vis_feats"] = [(h_flat[s:e].detach(), mmap.valid_mask[s:e].detach()) for s, e, _ in slices]
            return None
        is_audio_stream = bool(self._aud_site and ctx.site == self._aud_site) or (
            not self._aud_site and bool(mmap.host_modality_counts) and set(mmap.host_modality_counts) == {Modality.AUDIO}
        )
        if not is_audio_stream:
            return None
        if self.mode == "ste_router" and ctx.phase != "train" and not self.weights_loaded:
            raise ConfigValidationError(
                "OmniSIFTPruner(mode='ste_router') requires trained weights (weights_loaded=True) during inference; "
                "train/load the STE router or switch to mode='similarity_approx'."
            )

        cached_vis: list[tuple[Tensor, Tensor]] = ctx.state.get("omnisift_vis_feats", [])
        aud_slices, _ = host_sample_slices(mmap)
        if self.mode == "ste_router":
            is_train = ctx.phase == "train"
            router = self._ensure_router(int(ctx.hidden.shape[-1]), ctx.hidden.device, is_train=is_train)
            ste_gates, aux_losses = [], []

            def _pick_ste(b, sl, h_s, v_b, cand_b, kf_b, mod_b, keep_m, keep_tot):
                del sl, v_b, kf_b
                with torch.set_grad_enabled(is_train):
                    x_in = h_s.float()
                    if len(cached_vis) == len(aud_slices) and b < len(cached_vis):
                        hv_dev, vv_dev = cached_vis[b][0].to(device=x_in.device).float(), cached_vis[b][1].to(device=x_in.device)
                        v_sum = torch.where(vv_dev[:, None], hv_dev, 0.0).sum(dim=0) / vv_dev.float().sum().clamp_min(1.0)
                        x_in = x_in + _align_vector_dim(v_sum, int(x_in.shape[-1]))[None, :]
                    logits = router(x_in)
                    probs = torch.sigmoid(logits)
                    sel = _select_per_mod_scores(logits.detach(), cand_b, mod_b, keep_m, keep_tot)
                    if is_train:
                        hard = torch.zeros_like(probs).scatter(0, sel, 1.0)
                        ste_gates.append(hard + (probs - probs.detach()))
                        cand_mean = torch.where(cand_b, probs, 0.0).sum() / cand_b.float().sum().clamp_min(1.0)
                        aux_losses.append((cand_mean - float(self.keep_ratio)) ** 2)
                return sel

            act = execute_omni_token_action(ctx, self.token_scope, self.keep_ratio, self.min_keep, _pick_ste)
            if is_train and ste_gates:
                ctx.record_trainable("omnisift_ste_gate", torch.cat(ste_gates, dim=0))
                ctx.add_aux_loss(torch.stack(aux_losses, dim=0).mean())
            return act

        with torch.no_grad():
            def _pick_approx(b, sl, h_s, v_b, cand_b, kf_b, mod_b, keep_m, keep_tot):
                del sl, v_b, kf_b
                sal = norm_01(feature_salience(h_s, mode="mean_dev", valid_mask=cand_b), cand_b)
                if b < len(cached_vis) and int(cached_vis[b][0].shape[-1]) == int(h_s.shape[-1]):
                    hv, vv = cached_vis[b]
                    cm = cross_modal_cosine(h_s, hv.to(device=h_s.device), reduce="max", valid_primary=cand_b, valid_guide=vv.to(device=h_s.device))
                    scores = 0.6 * norm_01(cm, cand_b) + 0.4 * sal
                else:
                    scores = sal + 0.5 * norm_01(1.0 - cosine_redundancy(h_s, mode="adjacent", valid_mask=cand_b), cand_b)
                return _select_per_mod_scores(scores, cand_b, mod_b, keep_m, keep_tot)

            return execute_omni_token_action(ctx, self.token_scope, self.keep_ratio, self.min_keep, _pick_approx)


__all__ = ["MoCoPruner", "OmniFitPruner", "OmniPackPruner", "OmniSIFTPruner", "SEATSPruner"]
