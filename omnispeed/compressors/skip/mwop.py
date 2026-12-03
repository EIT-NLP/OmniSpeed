# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""`MWOP` orthogonal head-route & modality-adaptive FFN `Skip` compressor with `[A|B|C|E]` permutation.

Layer L3 (`omnispeed.compressors`): depends ONLY on `omnispeed.core`, `omnispeed.presets`, `torch`, and stdlib.
Provenance: Original research implementation by the OmniSpeed authors (Apache-2.0).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from os import PathLike
from typing import Any, Literal, Mapping, Sequence

import torch
from torch import nn

from omnispeed.core.compressor import Compressor, SiteBinding
from omnispeed.core.state import PrepareContext
from omnispeed.core.types import (
    ActionEffectSpec,
    ConfigValidationError,
    ModelSpecProtocol,
    PREFILL_ONLY,
    Phase,
    Region,
    Skip,
)
from omnispeed.presets import MWOP_MASK_KINDS, load_preset, normalize_mwop_mask_dict, validate_mwop_geometry


def _resolve_mask_source(
    source: str | PathLike[str] | Mapping[str, Any] | None,
) -> dict[str, Any] | None:
    if source is None:
        return None
    if isinstance(source, (str, PathLike)):
        return load_preset(source)
    if isinstance(source, Mapping):
        return normalize_mwop_mask_dict(source)
    raise ConfigValidationError(f"Unsupported MWOP mask source type {type(source).__name__}.")


def _build_layer_actions(
    mask_dict: Mapping[str, Any],
    layer_idx: int,
    *,
    attn_kv_mode: Literal["keep", "drop"],
) -> tuple[tuple[Skip, ...], tuple[Skip, ...]]:
    """Translate 7-kind MWOP layer selections into canonical `(attn_skips, ffn_skips)`."""
    t_scope = "post_vision_text" if mask_dict.get("text_scope", "post_image") == "post_image" else "text"
    attn_acts: list[Skip] = []
    ffn_acts: list[Skip] = []

    heads_dis = mask_dict["heads"].get(layer_idx, ())
    if heads_dis:
        attn_acts.append(
            Skip(region=Region(target="attn", token_scope="all", heads=heads_dis), kv_mode=attn_kv_mode)
        )
    for kind, q_sc, k_sc in (
        ("v2v", "vision", "vision"),
        ("t2v", t_scope, "vision"),
        ("t2t", t_scope, t_scope),
    ):
        r_heads = mask_dict[kind].get(layer_idx, ())
        if r_heads:
            attn_acts.append(
                Skip(region=Region(target="attn", query_scope=q_sc, kv_scope=k_sc, heads=r_heads), kv_mode="keep")
            )

    for kind, tok_sc in (
        ("state_groups_all", "all"),
        ("state_groups_vision", "vision"),
        ("state_groups_text", "text"),
    ):
        sg_dis = mask_dict.get(kind, {}).get(layer_idx, ())
        if sg_dis:
            attn_acts.append(Skip(region=Region(target="attn", token_scope=tok_sc, state_groups=sg_dis), kv_mode=None))
    for sc_name, l_map in (mask_dict.get("state_groups_by_scope") or {}).items():
        sg_dis = l_map.get(layer_idx, ())
        if sg_dis:
            attn_acts.append(Skip(region=Region(target="attn", token_scope=sc_name, state_groups=sg_dis), kv_mode=None))

    for kind, tok_sc in (("ffn_all", "all"), ("ffn_vision", "vision"), ("ffn_text", "text")):
        ch_dis = mask_dict[kind].get(layer_idx, ())
        if ch_dis:
            ffn_acts.append(Skip(region=Region(target="ffn", token_scope=tok_sc, channels=ch_dis)))
    for sc_name, l_map in (mask_dict.get("ffn_by_scope") or {}).items():
        ch_dis = l_map.get(layer_idx, ())
        if ch_dis:
            ffn_acts.append(Skip(region=Region(target="ffn", token_scope=sc_name, channels=ch_dis)))

    return tuple(attn_acts), tuple(ffn_acts)


def build_abce_channel_permutation(
    inter_size: int,
    dis_all: set[int],
    dis_vis: set[int],
    dis_txt: set[int],
) -> tuple[list[int], list[int], tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]]:
    """Partition `[0, inter_size)` into `[A (vis-only) | B (shared) | C (txt-only) | E (disabled)]`.

    Makes retained vision channels `[0 : |A|+|B|]`, retained text channels `[|A| : |A|+|B|+|C|]`,
    and retained other channels `[0 : |A|+|B|+|C|]` strictly contiguous slices!
    """
    vis_keep = {c for c in range(inter_size) if c not in (dis_all | dis_vis)}
    txt_keep = {c for c in range(inter_size) if c not in (dis_all | dis_txt)}
    oth_keep = {c for c in range(inter_size) if c not in dis_all}

    part_a = sorted(vis_keep - txt_keep)
    part_b = sorted(vis_keep & txt_keep)
    part_c = sorted(txt_keep - vis_keep)
    part_d_oth = sorted(oth_keep - (vis_keep | txt_keep))
    part_e = sorted(set(range(inter_size)) - oth_keep)

    perm = [*part_a, *part_b, *part_c, *part_d_oth, *part_e]
    inv = [0] * inter_size
    for new_pos, old_pos in enumerate(perm):
        inv[old_pos] = new_pos

    n_a, n_b, n_c, n_d = len(part_a), len(part_b), len(part_c), len(part_d_oth)
    ret_vis_perm = tuple(range(0, n_a + n_b))
    ret_txt_perm = tuple(range(n_a, n_a + n_b + n_c))
    ret_oth_perm = tuple(range(0, n_a + n_b + n_c + n_d))
    return perm, inv, (ret_vis_perm, ret_txt_perm, ret_oth_perm)


@dataclass
class MWOPCompressor(Compressor):
    """Modality-Wise Operator Pruning (`MWOP`, `prepare_stage = 20`).

    Supports all 7 orthogonal mask kinds (`heads`, `v2v`, `t2v`, `t2t`, `ffn_all`, `ffn_vision`, `ffn_text`),
    `P != D` schedules, and Stage-20 `[A | B | C | E]` coupled SwiGLU channel permutation prior to `W4G128`
    quantization / fusion.
    """

    prepare_stage: int = field(default=20, init=False, repr=False)

    preset: str | PathLike[str] | None = None
    heads: Mapping[int | str, Sequence[int]] | None = None
    v2v: Mapping[int | str, Sequence[int]] | None = None
    t2v: Mapping[int | str, Sequence[int]] | None = None
    t2t: Mapping[int | str, Sequence[int]] | None = None
    state_groups_all: Mapping[int | str, Sequence[int]] | None = None
    state_groups_vision: Mapping[int | str, Sequence[int]] | None = None
    state_groups_text: Mapping[int | str, Sequence[int]] | None = None
    ffn_all: Mapping[int | str, Sequence[int]] | None = None
    ffn_vision: Mapping[int | str, Sequence[int]] | None = None
    ffn_text: Mapping[int | str, Sequence[int]] | None = None
    ffn_by_scope: Mapping[str, Mapping[int | str, Sequence[int]]] | None = None
    state_groups_by_scope: Mapping[str, Mapping[int | str, Sequence[int]]] | None = None
    text_scope: Literal["post_image", "all_text"] = "post_image"
    phases: tuple[Phase, ...] = PREFILL_ONLY
    prefill_config: str | PathLike[str] | Mapping[str, Any] | None = None
    decode_config: str | PathLike[str] | Mapping[str, Any] | None = None
    kv_mode: Literal["keep", "drop"] = "keep"
    permute_channels: Literal["auto", "always", "never"] = "auto"
    component: str = "llm"

    _permuted_layers: list[tuple[nn.Module, nn.Module, nn.Module, list[int]]] = field(
        default_factory=list, init=False, repr=False
    )
    _artifact_keys: list[Any] = field(default_factory=list, init=False, repr=False)

    def __post_init__(self) -> None:
        self.phases = (self.phases,) if isinstance(self.phases, str) else tuple(self.phases)
        if self.kv_mode not in ("keep", "drop"):
            raise ConfigValidationError(f"MWOP kv_mode must be 'keep' or 'drop', got {self.kv_mode!r}.")
        if self.permute_channels not in ("auto", "always", "never"):
            raise ConfigValidationError(f"Invalid permute_channels={self.permute_channels!r}.")

    def _resolve_phase_specs(self) -> dict[Phase, dict[str, Any]]:
        if self.prefill_config is not None or self.decode_config is not None:
            out: dict[Phase, dict[str, Any]] = {}
            p_spec = _resolve_mask_source(self.prefill_config)
            d_spec = _resolve_mask_source(self.decode_config)
            if p_spec is not None:
                out["prefill"] = p_spec
            if d_spec is not None:
                out["decode"] = d_spec
            if "train" in self.phases and p_spec is not None:
                out["train"] = p_spec
            if not out:
                raise ConfigValidationError("MWOP prefill_config / decode_config resolved to empty specs.")
            return out

        if self.preset is not None:
            base = load_preset(self.preset)
        else:
            raw: dict[str, Any] = {"text_scope": self.text_scope}
            for kind in MWOP_MASK_KINDS:
                val = getattr(self, kind)
                if val is not None:
                    raw[kind] = val
            if self.ffn_by_scope is not None:
                raw["ffn_by_scope"] = self.ffn_by_scope
            if self.state_groups_by_scope is not None:
                raw["state_groups_by_scope"] = self.state_groups_by_scope
            base = normalize_mwop_mask_dict(raw)
        return {ph: base for ph in self.phases}

    def bindings(self, spec: ModelSpecProtocol) -> Sequence[SiteBinding]:
        phase_specs = self._resolve_phase_specs()
        for m_spec in phase_specs.values():
            validate_mwop_geometry(m_spec, spec, component=self.component)

        num_layers = spec.components[self.component].num_layers
        grouped: list[tuple[str, tuple[Skip, ...], list[Phase]]] = []
        has_decode = "decode" in phase_specs

        def _append_group(s_name: str, acts: tuple[Skip, ...], phase_val: Phase) -> None:
            for ex_site, ex_acts, ex_phases in grouped:
                if ex_site == s_name and ex_acts == acts:
                    if phase_val not in ex_phases:
                        ex_phases.append(phase_val)
                    return
            grouped.append((s_name, acts, [phase_val]))

        for ph, m_spec in phase_specs.items():
            eff_kv: Literal["keep", "drop"] = (
                "keep" if (ph == "prefill" and not has_decode and self.kv_mode == "drop") else self.kv_mode
            )
            for l_idx in range(num_layers):
                attn_acts, ffn_acts = _build_layer_actions(m_spec, l_idx, attn_kv_mode=eff_kv)
                if attn_acts:
                    _append_group(f"{self.component}.layer.{l_idx}.attn", attn_acts, ph)
                if ffn_acts:
                    _append_group(f"{self.component}.layer.{l_idx}.ffn", ffn_acts, ph)

        bindings_out: list[SiteBinding] = []
        for site_name, acts, ph_list in grouped:
            target_kind = "attn" if site_name.endswith(".attn") else "ffn"
            effects = tuple(
                ActionEffectSpec(
                    action_kind="skip",
                    target=target_kind,
                    token_scope_is_all=(
                        a.region.token_scope == "all"
                        and a.region.heads == "all"
                        and a.region.channels == "all"
                        and a.region.state_groups in (None, "all")
                    ),
                    kv_mode=a.kv_mode,
                    uses_kv_scope=(a.region.kv_scope != "all"),
                    uses_partial_heads=(a.region.heads != "all"),
                    uses_partial_state_groups=(a.region.state_groups is not None and a.region.state_groups != "all"),
                )
                for a in acts
            )
            bindings_out.append(
                SiteBinding(
                    site=site_name,
                    timing="pre",
                    phases=tuple(ph_list),
                    mode="composable",
                    static_actions=acts,
                    declared_effects=effects,
                )
            )
        return tuple(bindings_out)

    @torch.no_grad()
    def on_prepare(self, ctx: PrepareContext) -> None:
        """Precompile retained FFN channel tuples, optionally apply `[A|B|C|E]` permutation, and cluster attention routes."""
        spec = ctx.spec
        num_layers = spec.components[self.component].num_layers
        phase_specs = self._resolve_phase_specs()
        has_decode = "decode" in phase_specs
        has_co_quant_or_fuse = (
            self.permute_channels == "always"
            or (
                self.permute_channels == "auto"
                and (ctx.fuse_projections or ctx.has_stage(30))
            )
        )

        # Pre-check per-layer whether all phases share the SAME FFN channel schedule AND Cover ALL active phases
        # (if e.g. `P-only` leaves `decode` unskipped while `ffn_all` is non-empty, only permute when `dis_all` is empty
        # or all active phases bind `ffn_acts` — Wait: since `P^T P = I` is an exact identity on full FFN, unskipped `decode`
        # running full `mlp(x)` is 100% INVARIANT to any channel permutation `P`!! Only conflicting `P != D` partial channel skips
        # with DIFFERENT schedules on `P` vs `D` would disagree!).
        layer_ffn_schedules: dict[int, set[tuple[tuple[Any, Any], ...]]] = {}
        for ph, m_spec in phase_specs.items():
            eff_kv_tmp: Literal["keep", "drop"] = "keep" if (ph == "prefill" and not has_decode and self.kv_mode == "drop") else self.kv_mode
            for l_idx in range(num_layers):
                _, f_acts = _build_layer_actions(m_spec, l_idx, attn_kv_mode=eff_kv_tmp)
                if f_acts:
                    layer_ffn_schedules.setdefault(l_idx, set()).add(tuple((s.region.token_scope, s.region.channels) for s in f_acts))

        teardown_key = ("_mwop_td", id(self))
        td_rec = ctx.prepared_state.artifacts.setdefault(teardown_key, {"keys": [], "perms": []})
        my_keys: list[Any] = td_rec["keys"]
        my_perms: list[Any] = td_rec["perms"]

        for ph, m_spec in phase_specs.items():
            eff_kv: Literal["keep", "drop"] = (
                "keep" if (ph == "prefill" and not has_decode and self.kv_mode == "drop") else self.kv_mode
            )
            for l_idx in range(num_layers):
                if ctx.layer_scope is not None and (self.component, l_idx) != ctx.layer_scope:
                    continue
                attn_acts, ffn_acts = _build_layer_actions(m_spec, l_idx, attn_kv_mode=eff_kv)
                if ffn_acts:
                    f_site = f"{self.component}.layer.{l_idx}.ffn"
                    g_key, u_key, d_key = f"{f_site}.gate_proj", f"{f_site}.up_proj", f"{f_site}.down_proj"
                    if g_key in spec.projections:
                        inter_size = spec.projections[g_key].num_units
                        dis_all: set[int] = set()
                        dis_vis: set[int] = set()
                        dis_txt: set[int] = set()
                        for s in ffn_acts:
                            d_set = set(range(inter_size)) if s.region.channels == "all" else {int(x) for x in s.region.channels if 0 <= int(x) < inter_size}
                            if s.region.token_scope == "all":
                                dis_all |= d_set
                            elif s.region.token_scope == "vision":
                                dis_vis |= d_set
                            elif s.region.token_scope == "text":
                                dis_txt |= d_set
                        full_ch = range(inter_size)
                        sig_tup = tuple((s.region.token_scope, s.region.channels) for s in ffn_acts)
                        static_key = ("_ffn_ch", f_site, ph, sig_tup)
                        ctx.prepared_state.artifacts[static_key] = (
                            tuple(c for c in full_ch if c not in (dis_all | dis_vis)),
                            tuple(c for c in full_ch if c not in (dis_all | dis_txt)),
                            tuple(c for c in full_ch if c not in dis_all),
                        )
                        my_keys.append(static_key)

                        has_extra_ffn_sc = any(
                            isinstance(s.region.token_scope, str) and s.region.token_scope not in ("all", "vision", "text")
                            for s in ffn_acts
                        )
                        has_lr_at_site = ctx.get_operator(f_site) is not None
                        inv_key = ("_ffn_perm_inv", f_site)
                        fwd_key = ("_ffn_perm_fwd", f_site)
                        pre_applied_key = ("_ffn_perm_preapplied", f_site)
                        force_perm_key = ("_ffn_perm_force", f_site)
                        can_perm_layer = (
                            (has_co_quant_or_fuse or ctx.get_artifact(force_perm_key) is not None)
                            and ctx.has_projection(g_key)
                            and not has_lr_at_site
                            and not has_extra_ffn_sc
                        )
                        if can_perm_layer and inv_key not in ctx.prepared_state.artifacts:
                            gm = ctx.get_projection(g_key).module
                            um = ctx.get_projection(u_key).module
                            dm = ctx.get_projection(d_key).module
                            if (
                                isinstance(getattr(gm, "weight", None), torch.Tensor)
                                and isinstance(getattr(um, "weight", None), torch.Tensor)
                                and isinstance(getattr(dm, "weight", None), torch.Tensor)
                                and not hasattr(ctx.get_projection(g_key).raw_module, "base_layer")
                            ):
                                # Aggregate all static FFN channel Skips bound at `f_site` across the plan so multi-MWOP shares ONE permutation!
                                u_all, u_vis, u_txt = set(dis_all), set(dis_vis), set(dis_txt)
                                for e_f in ctx.plan_entries_at(f_site):
                                    if e_f.binding.mode != "read_only":
                                        for a_f in e_f.binding.static_actions:
                                            if isinstance(a_f, Skip) and a_f.region.channel_axis == "ffn_channel":
                                                ds = set(range(inter_size)) if a_f.region.channels == "all" else {int(x) for x in a_f.region.channels if 0 <= int(x) < inter_size}
                                                if a_f.region.token_scope == "all":
                                                    u_all |= ds
                                                elif a_f.region.token_scope == "vision":
                                                    u_vis |= ds
                                                elif a_f.region.token_scope == "text":
                                                    u_txt |= ds
                                perm, inv, perm_tuples = build_abce_channel_permutation(inter_size, u_all, u_vis, u_txt)
                                pre_applied = ctx.get_artifact(pre_applied_key)
                                if perm != list(range(inter_size)):
                                    if pre_applied == perm:
                                        # Idempotent cold reload from `load_compressed` (`perm_sha256` already verified!):
                                        ctx.set_artifact(inv_key, inv)
                                        ctx.set_artifact(fwd_key, perm)
                                        my_keys.extend([inv_key, fwd_key])
                                    else:
                                        _apply_swiglu_permutation_inplace(gm, um, dm, perm)
                                        my_perms.append((gm, um, dm, inv))
                                        ctx.set_artifact(inv_key, inv)
                                        ctx.set_artifact(fwd_key, perm)
                                        my_keys.extend([inv_key, fwd_key])
                                    rms_dn = ctx.get_artifact(("_cal_rms", f_site, "down_in"))
                                    if isinstance(rms_dn, torch.Tensor) and int(rms_dn.numel()) == inter_size:
                                        p_idx = torch.tensor(perm, dtype=torch.int64).to(rms_dn.device)
                                        rms_p_key = ("_cal_rms_permuted", f_site, "down_in")
                                        ctx.set_artifact(rms_p_key, rms_dn.index_select(0, p_idx).contiguous())
                                        my_keys.append(rms_p_key)
                                if len(layer_ffn_schedules.get(l_idx, ())) == 1 and (u_all, u_vis, u_txt) == (dis_all, dis_vis, dis_txt):
                                    perm_key = ("_ffn_ch_permuted", f_site, ph, sig_tup)
                                    ctx.set_artifact(perm_key, perm_tuples)
                                    my_keys.append(perm_key)

                if attn_acts:
                    a_site = f"{self.component}.layer.{l_idx}.attn"
                    q_key = f"{a_site}.q_proj"
                    if q_key in spec.projections:
                        num_heads = spec.projections[q_key].num_units
                        disabled_q: set[int] = set()
                        drops_kv = False
                        routes: dict[int, list[tuple[Any, Any]]] = {h: [] for h in range(num_heads)}
                        for s in attn_acts:
                            reg = s.region
                            h_set = set(range(num_heads)) if reg.heads == "all" else {int(x) for x in reg.heads if 0 <= int(x) < num_heads}
                            if reg.query_scope is not None:
                                for h in h_set:
                                    routes[h].append((reg.query_scope, reg.kv_scope))
                            elif reg.heads != "all" and reg.token_scope == "all":
                                disabled_q |= h_set
                                if s.kv_mode == "drop":
                                    drops_kv = True
                        act_q = tuple(h for h in range(num_heads) if h not in disabled_q)
                        clustered: dict[tuple[tuple[Any, Any], ...], list[int]] = {}
                        for h in act_q:
                            clustered.setdefault(tuple(routes[h]), []).append(h)
                        a_key = ("_attn_grp", a_site, ph, tuple((s.region.token_scope, s.region.query_scope, s.region.kv_scope, s.region.heads, s.kv_mode) for s in attn_acts))
                        ctx.prepared_state.artifacts[a_key] = (
                            act_q,
                            drops_kv,
                            tuple((sig, tuple(hl)) for sig, hl in clustered.items()),
                        )
                        my_keys.append(a_key)

    @torch.no_grad()
    def on_teardown(self, ctx: PrepareContext) -> None:
        td_rec = ctx.prepared_state.artifacts.pop(("_mwop_td", id(self)), None)
        keys_to_pop = list(td_rec["keys"]) if isinstance(td_rec, dict) else list(self._artifact_keys)
        perms_to_undo = list(td_rec["perms"]) if isinstance(td_rec, dict) else list(self._permuted_layers)
        for k_art in keys_to_pop:
            ctx.prepared_state.artifacts.pop(k_art, None)
        self._artifact_keys.clear()
        while perms_to_undo:
            gm, um, dm, inv = perms_to_undo.pop()
            _apply_swiglu_permutation_inplace(gm, um, dm, inv)
        self._permuted_layers.clear()


@torch.no_grad()
def _apply_swiglu_permutation_inplace(
    gate_mod: nn.Module, up_mod: nn.Module, down_mod: nn.Module, order: list[int]
) -> None:
    if (
        not isinstance(getattr(gate_mod, "weight", None), torch.Tensor)
        or not isinstance(getattr(up_mod, "weight", None), torch.Tensor)
        or not isinstance(getattr(down_mod, "weight", None), torch.Tensor)
        or gate_mod.weight.numel() == 0
        or up_mod.weight.numel() == 0
        or down_mod.weight.numel() == 0
    ):
        return
    idx_g = torch.tensor(order, dtype=torch.int64).to(device=gate_mod.weight.device, non_blocking=True)
    gate_mod.weight.copy_(gate_mod.weight.index_select(0, idx_g))
    if isinstance(getattr(gate_mod, "bias", None), torch.Tensor) and gate_mod.bias.numel() > 0:
        gate_mod.bias.copy_(gate_mod.bias.index_select(0, idx_g))
    idx_u = idx_g.to(device=up_mod.weight.device, non_blocking=True)
    up_mod.weight.copy_(up_mod.weight.index_select(0, idx_u))
    if isinstance(getattr(up_mod, "bias", None), torch.Tensor) and up_mod.bias.numel() > 0:
        up_mod.bias.copy_(up_mod.bias.index_select(0, idx_u))
    idx_d = idx_g.to(device=down_mod.weight.device, non_blocking=True)
    down_mod.weight.copy_(down_mod.weight.index_select(1, idx_d))


__all__ = [
    "MWOPCompressor",
    "build_abce_channel_permutation",
]
