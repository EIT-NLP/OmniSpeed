# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Video Operation Compression (Slice M5.3b: STC, ComputeOnce, VideoNSA, AdaSpark).

Layer L3 (`omnispeed.compressors`): depends ONLY on `omnispeed.core`,
`omnispeed.compressors.*`, `torch`, and Python stdlib.
Provenance: Clean-room implementations for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Mapping, Sequence

import torch
from torch import Tensor, nn

from omnispeed.compressors.functional import resolve_eligible_layers
from omnispeed.compressors.functional._video_ops import temporal_change
from omnispeed.compressors.functional.scoring import feature_salience
from omnispeed.compressors.functional.selection import topk_preserve_order
from omnispeed.compressors.prune.video_offline import (
    apply_batched_select,
    derive_frame_ids,
    resolve_video_projector_sites,
)
from omnispeed.compressors.replace._video_op_modules import (
    _AdaSparkFFNOperator,
    _ComputeOnceAttnOperator,
    _ComputeOnceFFNOperator,
    _STCBlockOperator,
    _StateBox,
    _VideoNSAAttnOperator,
)
from omnispeed.core.compressor import Compressor, SiteBinding
from omnispeed.core.modality import NamedScope, canonical_target_modality
from omnispeed.core.state import PrepareContext, SiteContext
from omnispeed.core.types import (
    ALL_ACTIVE,
    Action,
    ActionEffectSpec,
    AttnScoreQuery,
    ConfigValidationError,
    ModelSpecProtocol,
    PREFILL_AND_TRAIN,
    PREFILL_ONLY,
    Phase,
    Region,
    Replace,
)

_PRUNE_EFF = (ActionEffectSpec(action_kind="token_prune"),)


def _resolve_dense_ffn_layers(spec: ModelSpecProtocol, layers: Sequence[int] | None, component: str = "llm") -> tuple[int, ...]:
    """Resolve dense (non-MoE) FFN layer indices, validating explicit indices against MoE & site specs."""
    comp = spec.components.get(component)
    num_layers = int(comp.num_layers) if comp is not None else 0
    ffn_schemas = getattr(spec, "ffn_schemas", ())
    if layers is not None:
        out: list[int] = []
        for idx in layers:
            li = int(idx)
            if li < 0 or li >= num_layers:
                raise ConfigValidationError(f"Layer index {li} out of range [0, {num_layers}) for {component!r}.")
            if li < len(ffn_schemas) and bool(ffn_schemas[li].is_moe):
                raise ConfigValidationError(f"Layer {li} is MoE; dense FFN operator cannot bind to MoE layer {li}.")
            if f"{component}.layer.{li}.ffn" not in spec.sites:
                raise ConfigValidationError(f"Missing FFN site '{component}.layer.{li}.ffn' in {spec.model_type!r}.")
            if li not in out:
                out.append(li)
        return tuple(out)
    return tuple(
        li for li in range(num_layers)
        if not (li < len(ffn_schemas) and bool(ffn_schemas[li].is_moe)) and f"{component}.layer.{li}.ffn" in spec.sites
    )


def _resolve_layer_ratio_map(raw: Mapping[Any, Any] | Sequence[Any] | None) -> tuple[tuple[int, float], ...]:
    if raw is None:
        return ()
    items = raw.items() if isinstance(raw, Mapping) else raw
    parsed: dict[int, float] = {}
    for k, v in items:
        li, rv = int(k), float(v)
        if li < 0 or not (0.0 < rv <= 1.0):
            raise ConfigValidationError(f"Layer carrier ratio ({li}: {rv}) must have layer>=0 and ratio in (0, 1].")
        parsed[li] = rv
    return tuple(sorted(parsed.items()))


@dataclass
class STCCompressor(Compressor):
    """`STC` (CVPR 2026): ViT causal patch recompute-or-reuse + optional projector token pruning."""

    prepare_stage: int = field(default=10, init=False, repr=False)

    recompute_ratio: float = 0.5
    min_recompute: int = 0
    prune_ratio: float = 1.0
    min_keep: int = 1
    num_frames: int | None = None
    token_scope: NamedScope = "video"
    site: str = ""
    projector_site: str = ""
    layers: Sequence[int] | None = None
    phases: tuple[Phase, ...] = PREFILL_AND_TRAIN

    def __post_init__(self) -> None:
        self.phases = (self.phases,) if isinstance(self.phases, str) else tuple(self.phases)
        if not (0.0 <= float(self.recompute_ratio) <= 1.0):
            raise ConfigValidationError(f"STC recompute_ratio must be in [0, 1], got {self.recompute_ratio}.")
        if int(self.min_recompute) < 0 or int(self.min_keep) < 0:
            raise ConfigValidationError("STC requires min_recompute >= 0 and min_keep >= 0.")
        if not (0.0 < float(self.prune_ratio) <= 1.0):
            raise ConfigValidationError(f"STC prune_ratio must be in (0, 1], got {self.prune_ratio}.")
        if self.num_frames is not None and int(self.num_frames) < 1:
            raise ConfigValidationError("STC num_frames must be >= 1 when specified.")
        self.token_scope = canonical_target_modality(self.token_scope)
        if self.layers is not None:
            self.layers = tuple(int(l) for l in self.layers)

    def _resolve_block_sites(self, spec: ModelSpecProtocol) -> tuple[str, ...]:
        if self.site and self.site.strip():
            return spec.expand_sites(self.site)
        comp = "vision" if "vision" in spec.components else "llm"
        if self.layers is not None:
            sites = tuple(f"{comp}.layer.{li}.block" for li in self.layers)
            for s in sites:
                if s not in spec.sites:
                    raise ConfigValidationError(f"Unknown STC block site {s!r} for {spec.model_type!r}.")
            return sites
        expanded = spec.expand_sites(f"{comp}.layer[*].block")
        if not expanded:
            raise ConfigValidationError(f"No block sites found in ModelSpec({spec.model_type!r}) for STC.")
        return expanded

    def bindings(self, spec: ModelSpecProtocol) -> Sequence[SiteBinding]:
        eff = ActionEffectSpec(action_kind="replace", target="block", replace_kind="operator_replace")
        out: list[SiteBinding] = [
            SiteBinding(site=s, timing="pre", phases=self.phases, mode="composable", declared_effects=(eff,))
            for s in self._resolve_block_sites(spec)
        ]
        if float(self.prune_ratio) < 1.0:
            for ps in resolve_video_projector_sites(spec, self.projector_site, optional=True):
                out.append(SiteBinding(site=ps, timing="post", phases=self.phases, declared_effects=_PRUNE_EFF))
        return tuple(out)

    def on_prepare(self, ctx: PrepareContext) -> None:
        reg_sites: list[str] = []
        for s_name in self._resolve_block_sites(ctx.spec):
            s_spec = ctx.spec.sites[s_name]
            if ctx.layer_scope is not None and (s_spec.component, s_spec.layer_idx) != ctx.layer_scope:
                continue
            op = _STCBlockOperator(
                recompute_ratio=self.recompute_ratio, min_recompute=self.min_recompute,
                num_frames=self.num_frames, token_scope=self.token_scope,
            )
            ctx.register_operator(s_name, op, full_replace=False, role="block")
            reg_sites.append(s_name)
        ctx.set_artifact(("_stc_sites", id(self)), tuple(reg_sites))

    def on_teardown(self, ctx: PrepareContext) -> None:
        for s_name in ctx.pop_artifact(("_stc_sites", id(self)), ()):
            ctx.unregister_operator(s_name)

    def on_pre_site(self, ctx: SiteContext) -> Action | None:
        if not ctx.site.endswith(".block"):
            return None
        return Replace(
            region=Region(target="block", token_scope=self.token_scope),
            replace_kind="operator_replace",
            variant="stc_patch_reuse",
            params=(
                ("min_recompute", int(self.min_recompute)),
                ("num_frames", self.num_frames),
                ("recompute_ratio", float(self.recompute_ratio)),
                ("state_box", _StateBox(ctx.state)),
            ),
            effective_state=None,
        )

    @torch.no_grad()
    def on_post_site(self, ctx: SiteContext) -> Action | None:
        if float(self.prune_ratio) >= 1.0 or not ctx.site.startswith("projector"):
            return None
        if ctx.modality_map.domain not in ("projector", "projector_video"):
            return None
        frames = derive_frame_ids(ctx, self.num_frames, allow_hint=(ctx.stream_chunk_idx == 0))
        return apply_batched_select(
            ctx, self.token_scope, self.prune_ratio, self.min_keep,
            lambda _sl, h, fr, _val, cand, _kf, _pool, kp, _kb: topk_preserve_order(
                0.7 * temporal_change(h, fr, mode="cosine_diff", valid_mask=cand, aligned=True)
                + 0.3 * feature_salience(h, mode="l2", valid_mask=cand),
                kp, valid_mask=cand, descending=True,
            ),
            frame_ids=frames,
        )


@dataclass
class ComputeOnceCompressor(Compressor):
    """`Compute Once, Update Many` (OpenReview 2026): carrier-receiver prefill update sharing."""

    prepare_stage: int = field(default=10, init=False, repr=False)

    attn_carrier_ratio: float = 0.5
    ffn_carrier_ratio: float = 0.5
    enable_attn: bool = True
    enable_ffn: bool = True
    proj_dim: int = 32
    lambda_pos: float = 1.0
    window_m: int = 16
    soft_share: bool = False
    top_m: int = 1
    similarity_temp: float = 0.25
    token_scope: NamedScope = ("vision", "video")
    attn_layers: Sequence[int] | None = None
    ffn_layers: Sequence[int] | None = None
    attn_layer_ratios: Mapping[int, float] | Sequence[tuple[int, float]] | None = None
    ffn_layer_ratios: Mapping[int, float] | Sequence[tuple[int, float]] | None = None
    auto_snap_full_attn: bool = True
    phases: tuple[Phase, ...] = PREFILL_ONLY

    _attn_ratio_table: tuple[tuple[int, float], ...] = field(default=(), init=False, repr=False)
    _ffn_ratio_table: tuple[tuple[int, float], ...] = field(default=(), init=False, repr=False)

    def __post_init__(self) -> None:
        self.phases = (self.phases,) if isinstance(self.phases, str) else tuple(self.phases)
        if not (0.0 < float(self.attn_carrier_ratio) <= 1.0) or not (0.0 < float(self.ffn_carrier_ratio) <= 1.0):
            raise ConfigValidationError("ComputeOnce carrier ratios must lie in (0, 1].")
        if int(self.proj_dim) < 1 or int(self.window_m) < 1 or int(self.top_m) < 1:
            raise ConfigValidationError("ComputeOnce requires proj_dim>=1, window_m>=1, top_m>=1.")
        if float(self.lambda_pos) < 0.0 or float(self.similarity_temp) <= 0.0:
            raise ConfigValidationError("ComputeOnce requires lambda_pos>=0 and similarity_temp>0.")
        self.token_scope = canonical_target_modality(self.token_scope)
        if self.attn_layers is not None:
            self.attn_layers = tuple(int(l) for l in self.attn_layers)
        if self.ffn_layers is not None:
            self.ffn_layers = tuple(int(l) for l in self.ffn_layers)
        self._attn_ratio_table = _resolve_layer_ratio_map(self.attn_layer_ratios)
        self._ffn_ratio_table = _resolve_layer_ratio_map(self.ffn_layer_ratios)
        if self.attn_layer_ratios is not None:
            self.attn_layer_ratios = {str(k): v for k, v in self._attn_ratio_table}  # type: ignore[assignment]
        if self.ffn_layer_ratios is not None:
            self.ffn_layer_ratios = {str(k): v for k, v in self._ffn_ratio_table}  # type: ignore[assignment]

    def _ratio_for(self, kind: Literal["attn", "ffn"], layer_idx: int) -> float:
        for li, rv in (self._attn_ratio_table if kind == "attn" else self._ffn_ratio_table):
            if li == layer_idx:
                return rv
        return float(self.attn_carrier_ratio if kind == "attn" else self.ffn_carrier_ratio)

    def sharing_level(self, num_layers: int) -> float:
        """Normalized sharing level S = 1 - (1 / 2L) * sum_l (r^A_l + r^F_l) (Eq. 5)."""
        if num_layers <= 0:
            return 0.0
        total_r = sum(
            (self._ratio_for("attn", li) if self.enable_attn else 1.0)
            + (self._ratio_for("ffn", li) if self.enable_ffn else 1.0)
            for li in range(num_layers)
        )
        return 1.0 - total_r / float(2 * num_layers)

    def _resolve_targets(self, spec: ModelSpecProtocol) -> tuple[tuple[int, ...], tuple[int, ...]]:
        a_layers: tuple[int, ...] = ()
        if self.enable_attn:
            policy = self.attn_layers if self.attn_layers is not None else ("all_full_attn" if self.auto_snap_full_attn else "all")
            a_layers, _ = resolve_eligible_layers(spec, policy, require_full_attn=True, auto_snap=self.auto_snap_full_attn)
            a_layers = tuple(li for li in a_layers if f"llm.layer.{li}.attn" in spec.sites)
        f_layers = _resolve_dense_ffn_layers(spec, self.ffn_layers, "llm") if self.enable_ffn else ()
        return a_layers, f_layers

    def bindings(self, spec: ModelSpecProtocol) -> Sequence[SiteBinding]:
        a_layers, f_layers = self._resolve_targets(spec)
        a_eff = ActionEffectSpec(action_kind="replace", target="attn", replace_kind="operator_replace", effective_state="token_kv_cache")
        f_eff = ActionEffectSpec(action_kind="replace", target="ffn", replace_kind="operator_replace", effective_state="stateless")
        return tuple(
            [SiteBinding(site=f"llm.layer.{li}.attn", timing="pre", phases=self.phases, mode="composable", declared_effects=(a_eff,)) for li in a_layers]
            + [SiteBinding(site=f"llm.layer.{li}.ffn", timing="pre", phases=self.phases, mode="composable", declared_effects=(f_eff,)) for li in f_layers]
        )

    def on_prepare(self, ctx: PrepareContext) -> None:
        a_layers, f_layers = self._resolve_targets(ctx.spec)
        reg_sites: list[str] = []
        for li in a_layers:
            s_name = f"llm.layer.{li}.attn"
            if ctx.layer_scope is not None and ("llm", li) != ctx.layer_scope:
                continue
            op_a = _ComputeOnceAttnOperator(
                ratio=self._ratio_for("attn", li), token_scope=self.token_scope, proj_dim=self.proj_dim,
                lambda_pos=self.lambda_pos, window_m=self.window_m, soft_share=self.soft_share,
                top_m=self.top_m, similarity_temp=self.similarity_temp,
            )
            ctx.register_operator(s_name, op_a, full_replace=False, role="attn")
            reg_sites.append(s_name)
        for li in f_layers:
            s_name = f"llm.layer.{li}.ffn"
            if ctx.layer_scope is not None and ("llm", li) != ctx.layer_scope:
                continue
            op_f = _ComputeOnceFFNOperator(
                ratio=self._ratio_for("ffn", li), token_scope=self.token_scope, proj_dim=self.proj_dim,
                soft_share=self.soft_share, top_m=self.top_m, similarity_temp=self.similarity_temp,
            )
            ctx.register_operator(s_name, op_f, full_replace=False, role="ffn")
            reg_sites.append(s_name)
        ctx.set_artifact(("_co_sites", id(self)), tuple(reg_sites))

    def on_teardown(self, ctx: PrepareContext) -> None:
        for s_name in ctx.pop_artifact(("_co_sites", id(self)), ()):
            ctx.unregister_operator(s_name)

    def on_pre_site(self, ctx: SiteContext) -> Action | None:
        if ctx.site.endswith(".attn"):
            li = int(ctx.site.split(".")[2])
            return Replace(
                region=Region(target="attn", token_scope=self.token_scope),
                replace_kind="operator_replace", variant="compute_once_attn",
                params=(("ratio", self._ratio_for("attn", li)), ("state_box", _StateBox(ctx.state))),
                effective_state="token_kv_cache",
            )
        if ctx.site.endswith(".ffn"):
            li = int(ctx.site.split(".")[2])
            return Replace(
                region=Region(target="ffn", token_scope=self.token_scope),
                replace_kind="operator_replace", variant="compute_once_ffn",
                params=(("ratio", self._ratio_for("ffn", li)), ("state_box", _StateBox(ctx.state))),
                effective_state="stateless",
            )
        return None


@dataclass
class VideoNSAReplace(Compressor):
    """`VideoNSA` (`arXiv:2510.02295`, Train-Only): 3-branch Native Sparse Attention with learnable gate."""

    prepare_stage: int = field(default=10, init=False, repr=False)

    block_size: int = 16
    top_k_blocks: int = 2
    window_size: int = 32
    weights_loaded: bool = False
    trainable: bool = True
    token_scope: NamedScope = "all"
    layers: Sequence[int] | None = None
    auto_snap_full_attn: bool = True
    phases: tuple[Phase, ...] = ALL_ACTIVE

    _prepared_sites: set[str] = field(default_factory=set, init=False, repr=False)

    def __post_init__(self) -> None:
        self.phases = (self.phases,) if isinstance(self.phases, str) else tuple(self.phases)
        if int(self.block_size) < 1 or int(self.top_k_blocks) < 1 or int(self.window_size) < 1:
            raise ConfigValidationError("VideoNSA requires block_size>=1, top_k_blocks>=1, window_size>=1.")
        self.token_scope = canonical_target_modality(self.token_scope)
        if self.layers is not None:
            self.layers = tuple(int(l) for l in self.layers)

    def _resolve_layers(self, spec: ModelSpecProtocol) -> tuple[int, ...]:
        policy = self.layers if self.layers is not None else ("all_full_attn" if self.auto_snap_full_attn else "all")
        eligible, _ = resolve_eligible_layers(spec, policy, require_full_attn=True, auto_snap=self.auto_snap_full_attn)
        return tuple(li for li in eligible if f"llm.layer.{li}.attn" in spec.sites)

    def bindings(self, spec: ModelSpecProtocol) -> Sequence[SiteBinding]:
        eff = ActionEffectSpec(
            action_kind="replace", target="attn", replace_kind="operator_replace",
            effective_state="token_kv_cache", trainable=self.trainable,
        )
        return tuple(
            SiteBinding(site=f"llm.layer.{li}.attn", timing="pre", phases=self.phases, mode="composable", declared_effects=(eff,))
            for li in self._resolve_layers(spec)
        )

    def on_prepare(self, ctx: PrepareContext) -> None:
        if ctx.workload not in ("train", "rl") and not self.weights_loaded:
            raise ConfigValidationError(
                "VideoNSAReplace is Train-Only: load trained branch-gate weights (`weights_loaded=True`) before inference."
            )
        reg_sites: list[str] = []
        for li in self._resolve_layers(ctx.spec):
            s_name = f"llm.layer.{li}.attn"
            if ctx.layer_scope is not None and ("llm", li) != ctx.layer_scope:
                continue
            orig_attn = ctx.get_module(s_name, role="site")
            o_key, q_key = f"{s_name}.o_proj", f"{s_name}.q_proj"
            if o_key in ctx.spec.projections:
                p_spec = ctx.spec.projections[o_key]
                num_heads, head_dim = int(p_spec.num_units), int(p_spec.unit_size)
            elif q_key in ctx.spec.projections:
                p_spec = ctx.spec.projections[q_key]
                num_heads, head_dim = int(p_spec.num_units), int(p_spec.unit_size)
            else:
                cfg = getattr(orig_attn, "config", None)
                num_heads = int(getattr(orig_attn, "num_heads", getattr(cfg, "num_attention_heads", 0)) or 0)
                head_dim = int(getattr(orig_attn, "head_dim", getattr(cfg, "head_dim", 0)) or 0)
                if num_heads <= 0 or head_dim <= 0:
                    raise ConfigValidationError(f"VideoNSAReplace cannot determine (num_heads, head_dim) at {s_name!r}.")
            ref_param = ctx.get_projection(o_key).module.weight if ctx.has_projection(o_key) else next(orig_attn.parameters(), None)
            dev = ref_param.device if isinstance(ref_param, Tensor) else None
            dt = ref_param.dtype if isinstance(ref_param, Tensor) else None
            sub_attr = "video_nsa_gate" if ctx.compressor_idx == 0 else f"video_nsa_gate_{ctx.compressor_idx}"
            existing = getattr(orig_attn, sub_attr, None)
            if isinstance(existing, _VideoNSAAttnOperator) and existing.num_heads == num_heads and existing.head_dim == head_dim:
                op_mod = existing
                op_mod.weights_loaded = bool(self.weights_loaded)
                op_mod.token_scope = self.token_scope
            else:
                op_mod = _VideoNSAAttnOperator(
                    num_heads=num_heads, head_dim=head_dim, block_size=self.block_size,
                    top_k_blocks=self.top_k_blocks, window_size=self.window_size,
                    token_scope=self.token_scope, weights_loaded=self.weights_loaded, device=dev, dtype=dt,
                )
                ctx.attach_submodule(orig_attn, sub_attr, op_mod)
            op_mod.requires_grad_(bool(self.trainable))
            ctx.register_operator(
                s_name, op_mod, full_replace=False, orig_module=orig_attn,
                owner=orig_attn, attr=sub_attr, residency="2x_resident", role="attn",
            )
            reg_sites.append(s_name)
            self._prepared_sites.add(s_name)
        ctx.set_artifact(("_vnsa_sites", id(self)), tuple(reg_sites))

    def on_teardown(self, ctx: PrepareContext) -> None:
        for s_name in ctx.pop_artifact(("_vnsa_sites", id(self)), ()):
            ctx.unregister_operator(s_name)
            self._prepared_sites.discard(s_name)

    def on_pre_site(self, ctx: SiteContext) -> Action | None:
        if ctx.phase != "train" and (not self.weights_loaded or ctx.site not in self._prepared_sites):
            raise ConfigValidationError(
                "VideoNSAReplace is Train-Only: prepare and load trained gate weights (`weights_loaded=True`) before inference."
            )
        return Replace(
            region=Region(target="attn", token_scope=self.token_scope),
            replace_kind="operator_replace", variant="video_nsa",
            params=(
                ("block_size", int(self.block_size)), ("phase", ctx.phase),
                ("top_k_blocks", int(self.top_k_blocks)), ("weights_loaded", bool(self.weights_loaded)),
                ("window_size", int(self.window_size)),
            ),
            effective_state="token_kv_cache",
        )


@dataclass
class AdaSparkCompressor(Compressor):
    """`AdaSpark` (CVPR 2026): optional query-guided token pruning + norm-aware compensated sparse FFN."""

    prepare_stage: int = field(default=10, init=False, repr=False)

    keep_channel_ratio: float = 0.5
    norm: Literal["l2", "l1"] = "l2"
    mode: Literal["calibrated", "trainable"] = "calibrated"
    token_keep_ratio: float = 1.0
    prune_layer: int = 2
    min_keep: int = 1
    num_frames: int | None = None
    token_scope: NamedScope = "all"
    prune_token_scope: NamedScope = "video"
    layers: Sequence[int] | None = None
    auto_snap_full_attn: bool = True
    phases: tuple[Phase, ...] = PREFILL_AND_TRAIN

    def __post_init__(self) -> None:
        self.phases = (self.phases,) if isinstance(self.phases, str) else tuple(self.phases)
        if not (0.0 < float(self.keep_channel_ratio) <= 1.0):
            raise ConfigValidationError(f"AdaSpark keep_channel_ratio must be in (0, 1], got {self.keep_channel_ratio}.")
        if self.norm not in ("l1", "l2"):
            raise ConfigValidationError(f"AdaSpark norm must be 'l1' or 'l2', got {self.norm!r}.")
        if self.mode not in ("calibrated", "trainable"):
            raise ConfigValidationError(f"AdaSpark mode must be 'calibrated' or 'trainable', got {self.mode!r}.")
        if not (0.0 < float(self.token_keep_ratio) <= 1.0) or int(self.min_keep) < 0:
            raise ConfigValidationError("AdaSpark requires token_keep_ratio in (0, 1] and min_keep >= 0.")
        self.token_scope = canonical_target_modality(self.token_scope)
        self.prune_token_scope = canonical_target_modality(self.prune_token_scope)
        if self.layers is not None:
            self.layers = tuple(int(l) for l in self.layers)

    def bindings(self, spec: ModelSpecProtocol) -> Sequence[SiteBinding]:
        f_layers = _resolve_dense_ffn_layers(spec, self.layers, "llm")
        eff = ActionEffectSpec(
            action_kind="replace", target="ffn", replace_kind="operator_replace",
            effective_state="stateless", trainable=(self.mode == "trainable"),
        )
        out: list[SiteBinding] = [
            SiteBinding(site=f"llm.layer.{li}.ffn", timing="pre", phases=self.phases, mode="composable", declared_effects=(eff,))
            for li in f_layers
        ]
        if float(self.token_keep_ratio) < 1.0:
            resolved, _ = resolve_eligible_layers(spec, (int(self.prune_layer),), require_full_attn=True, auto_snap=self.auto_snap_full_attn)
            if not resolved:
                raise ConfigValidationError("AdaSpark token pruning requires at least one full-attention LLM layer.")
            p_site = f"llm.layer.{resolved[0]}.block"
            if p_site in spec.sites:
                out.append(SiteBinding(
                    site=p_site, timing="post", phases=self.phases,
                    signals=(AttnScoreQuery(query_mode="last_text_token"),), declared_effects=_PRUNE_EFF,
                ))
        return tuple(out)

    def on_prepare(self, ctx: PrepareContext) -> None:
        reg_sites: list[str] = []
        for li in _resolve_dense_ffn_layers(ctx.spec, self.layers, "llm"):
            s_name = f"llm.layer.{li}.ffn"
            if ctx.layer_scope is not None and ("llm", li) != ctx.layer_scope:
                continue
            d_key = f"{s_name}.down_proj"
            hidden_sz, dev, dt = 0, None, None
            if ctx.has_projection(d_key):
                w = ctx.get_projection(d_key).module.weight
                hidden_sz, dev, dt = int(w.shape[0]), w.device, w.dtype
            if self.mode == "trainable" and hidden_sz <= 0:
                raise ConfigValidationError(f"AdaSpark(mode='trainable') requires down_proj projection at {s_name!r}.")
            if self.mode == "trainable":
                orig_mlp = ctx.get_module(s_name, role="site")
                sub_attr = "adaspark_comp" if ctx.compressor_idx == 0 else f"adaspark_comp_{ctx.compressor_idx}"
                existing = getattr(orig_mlp, sub_attr, None)
                if isinstance(existing, _AdaSparkFFNOperator):
                    op_mod = existing
                else:
                    op_mod = _AdaSparkFFNOperator(
                        keep_channel_ratio=self.keep_channel_ratio, norm=self.norm,
                        token_scope=self.token_scope, mode=self.mode,
                        hidden_size=hidden_sz, device=dev, dtype=dt,
                    )
                    ctx.attach_submodule(orig_mlp, sub_attr, op_mod)
                ctx.register_operator(
                    s_name, op_mod, full_replace=False, orig_module=orig_mlp,
                    owner=orig_mlp, attr=sub_attr, residency="2x_resident", role="ffn",
                )
            else:
                op_mod = _AdaSparkFFNOperator(
                    keep_channel_ratio=self.keep_channel_ratio, norm=self.norm,
                    token_scope=self.token_scope, mode=self.mode,
                    hidden_size=hidden_sz, device=dev, dtype=dt,
                )
                ctx.register_operator(s_name, op_mod, full_replace=False, role="ffn")
            reg_sites.append(s_name)
        ctx.set_artifact(("_adaspark_sites", id(self)), tuple(reg_sites))

    def on_teardown(self, ctx: PrepareContext) -> None:
        for s_name in ctx.pop_artifact(("_adaspark_sites", id(self)), ()):
            ctx.unregister_operator(s_name)

    def on_pre_site(self, ctx: SiteContext) -> Action | None:
        if not ctx.site.endswith(".ffn"):
            return None
        return Replace(
            region=Region(target="ffn", token_scope=self.token_scope),
            replace_kind="operator_replace", variant="adaspark_ffn",
            params=(("keep_channel_ratio", float(self.keep_channel_ratio)), ("mode", self.mode)),
            effective_state="stateless",
        )

    @torch.no_grad()
    def on_post_site(self, ctx: SiteContext) -> Action | None:
        if float(self.token_keep_ratio) >= 1.0 or not ctx.site.endswith(".block"):
            return None
        frames = derive_frame_ids(ctx, self.num_frames, allow_hint=True)
        q_key = AttnScoreQuery(query_mode="last_text_token")
        attn_s = None
        if ctx.has_signal(q_key):
            raw_a = ctx.get_signal(q_key)
            mmap = ctx.modality_map
            cur_w = int(mmap.seq_len) if (mmap.layout == "padded_3d" and mmap.seq_len is not None) else mmap.num_tokens
            if raw_a.shape[-1] > cur_w:
                raw_a = raw_a[..., -cur_w:]
            attn_s = raw_a.reshape(-1)
        return apply_batched_select(
            ctx, self.prune_token_scope, self.token_keep_ratio, self.min_keep,
            lambda sl, h, fr, _val, cand, _kf, _pool, kp, _kb: topk_preserve_order(
                (attn_s[sl].float() if attn_s is not None else feature_salience(h, mode="l2", valid_mask=cand))
                + 0.25 * temporal_change(h, fr, mode="cosine_diff", valid_mask=cand, aligned=True),
                kp, valid_mask=cand, descending=True,
            ),
            frame_ids=frames,
        )


__all__ = [
    "AdaSparkCompressor",
    "ComputeOnceCompressor",
    "STCCompressor",
    "VideoNSAReplace",
]
