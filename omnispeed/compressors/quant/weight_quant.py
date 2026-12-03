# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""`WeightQuantCompressor` (`W4G128` RTN / AWQ-lite / Humming `WINT4+AFP8`, `prepare_stage = 30`).

Layer L3 (`omnispeed.compressors`): depends ONLY on `omnispeed.core`, `omnispeed.compressors.ops_quant`,
`torch`, and stdlib (zero third-party imports).
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal, Sequence

import torch
from torch import nn

from omnispeed.compressors.ops_quant import ensure_builtin_w4_backends
from omnispeed.core.backend_registry import has_linear_backend
from omnispeed.core.compressor import Compressor, SiteBinding
from omnispeed.core.quant_format import dequantize_canonical_int4, quantize_symmetric_int4_g128
from omnispeed.core.state import PrepareContext
from omnispeed.core.types import (
    ActionEffectSpec,
    BackendCapabilityError,
    ConfigValidationError,
    INFER_ALL,
    LLM_ATTN_IN,
    LLM_FFN_DOWN_IN,
    LLM_FFN_IN,
    ModelSpecProtocol,
    Phase,
    Quant,
)

_LLM_PROJ_SUFFIXES: tuple[str, ...] = (
    "attn.q_proj",
    "attn.k_proj",
    "attn.v_proj",
    "attn.o_proj",
    "attn.in_proj_qkv",
    "attn.in_proj_z",
    "attn.in_proj_qkvz",
    "attn.out_proj",
    "ffn.gate_proj",
    "ffn.up_proj",
    "ffn.down_proj",
)
_NON_QUANTIZABLE_SHORT: frozenset[str] = frozenset(
    {"in_proj_a", "in_proj_b", "in_proj_ba", "conv1d", "attn.in_proj_a", "attn.in_proj_b", "attn.in_proj_ba", "attn.conv1d"}
)
_SHORT_TO_SUFFIX: dict[str, str] = {
    "q_proj": "attn.q_proj",
    "k_proj": "attn.k_proj",
    "v_proj": "attn.v_proj",
    "o_proj": "attn.o_proj",
    "in_proj_qkv": "attn.in_proj_qkv",
    "in_proj_z": "attn.in_proj_z",
    "in_proj_qkvz": "attn.in_proj_qkvz",
    "out_proj": "attn.out_proj",
    "gate_proj": "ffn.gate_proj",
    "up_proj": "ffn.up_proj",
    "down_proj": "ffn.down_proj",
}


@torch.no_grad()
def _search_awq_col_scale(
    weights: Sequence[torch.Tensor],
    rms_in: torch.Tensor,
    *,
    group_size: int = 128,
) -> torch.Tensor:
    """5-point AWQ-lite grid search `alpha in {0.0, 0.25, 0.5, 0.75, 1.0}` minimizing activation-weighted W4 error."""
    w_cat = weights[0].detach().to(torch.float32) if len(weights) == 1 else torch.cat([w.detach().to(torch.float32) for w in weights], dim=0)
    dev = w_cat.device
    rx = rms_in.to(device=dev, dtype=torch.float32).clamp(min=1e-5)
    best_scale = torch.ones_like(rx)
    best_err: torch.Tensor | None = None

    for alpha in (0.0, 0.25, 0.5, 0.75, 1.0):
        if alpha == 0.0:
            cand = torch.ones_like(rx)
        else:
            cand = rx.pow(alpha)
            mean_log = cand.log().mean().exp().clamp(min=1e-5)
            cand = (cand / mean_log).clamp(min=1e-3, max=1e3)
        canon = quantize_symmetric_int4_g128(w_cat, group_size=group_size, col_scale=cand)
        w_deq = dequantize_canonical_int4(canon, dtype=torch.float32) / cand.view(1, -1)
        err = ((w_cat - w_deq) * rx.view(1, -1)).pow(2).mean()
        if best_err is None:
            best_err = err
            best_scale = cand
        else:
            take = err < best_err
            best_err = torch.where(take, err, best_err)
            best_scale = torch.where(take, cand, best_scale)
    return best_scale


@dataclass
class WeightQuantCompressor(Compressor):
    """Symmetric `W4G128` & collaborator `Humming (WINT4+AFP8)` LLM weight quantizer (`prepare_stage = 30`).

    - Strictly restricts quantization to LLM linear projections (`q/k/v/o/gate/up/down` + `LowRankFFN` factors
      with `in_features % group_size == 0`), keeping ViT, Projector, Norms, `lm_head`, and KV cache in BF16/FP16.
    - Encodes canonical `(qweight, scales, bias)` in Stage 30 so Stage 40 can concatenate `QKV / gate_up`
      BEFORE hardware `int4pack / Humming` layout transformation.
    """

    prepare_stage: int = field(default=30, init=False, repr=False)

    site: str | Sequence[str] = "llm.layer[*].block"
    bits: int = 4
    group_size: int = 128
    scheme: Literal["rtn_int4_g128", "rtn", "awq_lite", "humming_wint4_afp8"] = "rtn_int4_g128"
    projections: tuple[str, ...] | Literal["all"] = "all"
    emulate_fp8: bool = False
    orig_weight_policy: Literal["cpu_offload", "keep_gpu", "drop"] = "cpu_offload"
    layers: Sequence[int] | None = None
    component: str = "llm"
    phases: tuple[Phase, ...] = INFER_ALL

    def __post_init__(self) -> None:
        self.phases = (self.phases,) if isinstance(self.phases, str) else tuple(self.phases)
        if self.component != "llm":
            raise ConfigValidationError("WeightQuantCompressor only targets LLM layers (`component='llm'`); ViT/Projector stay BF16.")
        if int(self.bits) != 4:
            raise ConfigValidationError(f"WeightQuantCompressor in Slice 2 supports 4-bit grouped quantization (`bits=4`), got {self.bits}.")
        if int(self.group_size) <= 0 or int(self.group_size) % 8 != 0:
            raise ConfigValidationError(f"group_size must be a positive multiple of 8, got {self.group_size}.")
        if self.scheme not in ("rtn_int4_g128", "rtn", "awq_lite", "humming_wint4_afp8"):
            raise ConfigValidationError(f"Unsupported WeightQuant scheme={self.scheme!r}.")
        if self.orig_weight_policy not in ("cpu_offload", "keep_gpu", "drop"):
            raise ConfigValidationError(f"Invalid orig_weight_policy={self.orig_weight_policy!r}.")
        if self.projections != "all":
            p_raw = (self.projections,) if isinstance(self.projections, str) else tuple(self.projections)
            norm_p: list[str] = []
            for p in p_raw:
                if p in _NON_QUANTIZABLE_SHORT:
                    raise ConfigValidationError(
                        f"Projection {p!r} controls recurrent state decay/gating (`quantizable=False`) and must remain BF16/FP16."
                    )
                mapped = _SHORT_TO_SUFFIX.get(p, p)
                if mapped not in _LLM_PROJ_SUFFIXES:
                    raise ConfigValidationError(f"Unknown LLM projection {p!r}; expected one of {list(_SHORT_TO_SUFFIX)} or 'all'.")
                if mapped not in norm_p:
                    norm_p.append(mapped)
            self.projections = tuple(norm_p)
        if self.layers is not None:
            self.layers = tuple(int(l) for l in self.layers)

    def _target_layer_indices(self, spec: ModelSpecProtocol) -> tuple[int, ...]:
        if self.layers is not None:
            num_l = spec.components["llm"].num_layers
            for l_i in self.layers:
                if not (0 <= l_i < num_l):
                    raise ConfigValidationError(f"Layer index {l_i} out of range `[0, {num_l})`.")
            return self.layers
        patterns = (self.site,) if isinstance(self.site, str) else tuple(self.site)
        found: list[int] = []
        for pat in patterns:
            for s_name in spec.expand_sites(pat):
                s_spec = spec.sites[s_name]
                if s_spec.component != "llm" or s_spec.layer_idx is None:
                    raise ConfigValidationError(f"WeightQuantCompressor cannot bind non-LLM site {s_name!r}.")
                if s_spec.layer_idx not in found:
                    found.append(s_spec.layer_idx)
        return tuple(sorted(found))

    def _effective_backend_scheme(self) -> str:
        ensure_builtin_w4_backends()
        if self.scheme == "humming_wint4_afp8":
            if self.emulate_fp8:
                return "emulate_humming_afp8"
            if not has_linear_backend("humming_wint4_afp8"):
                # Attempt lazy enable of `omnispeed.integrations.humming` via backend registry check;
                # if unavailable on SM80 / missing package, raise explicit `BackendCapabilityError`.
                raise BackendCapabilityError(
                    "scheme='humming_wint4_afp8' requires SM89/SM90+ GPU and `omnispeed.integrations.humming.enable()` "
                    "(on A800 SM80, use `scheme='rtn_int4_g128'` or set `emulate_fp8=True` for reference verification)."
                )
            return "humming_wint4_afp8"
        return self.scheme

    def bindings(self, spec: ModelSpecProtocol) -> Sequence[SiteBinding]:
        layer_ids = self._target_layer_indices(spec)
        q_act = Quant(
            target_kind="weight",
            bits=self.bits,
            group_size=self.group_size,
            symmetric=True,
            projections=self.projections,
            scheme=self.scheme,
            params=(("emulate_fp8", self.emulate_fp8), ("orig_weight_policy", self.orig_weight_policy)),
        )
        eff_ffn = ActionEffectSpec(action_kind="quant", target="ffn")
        eff_attn = ActionEffectSpec(action_kind="quant", target="attn")
        req_only_attn = self.projections != "all" and all(p.startswith("attn.") for p in self.projections)
        out: list[SiteBinding] = []

        for l_idx in layer_ids:
            is_moe_l = l_idx < len(spec.ffn_schemas) and spec.ffn_schemas[l_idx].is_moe
            bind_attn = req_only_attn or (self.projections == "all" and is_moe_l)
            out.append(
                SiteBinding(
                    site=f"llm.layer.{l_idx}.{'attn' if bind_attn else 'ffn'}",
                    timing="pre",
                    phases=self.phases,
                    mode="composable",
                    static_actions=(q_act,),
                    declared_effects=((eff_attn,) if bind_attn else (eff_ffn,)),
                )
            )
            if self.scheme == "awq_lite":
                out.append(
                    SiteBinding(
                        site=f"llm.layer.{l_idx}.attn",
                        timing="post",
                        phases=("calibrate",),
                        mode="read_only",
                        signals=(LLM_ATTN_IN,),
                    )
                )
                if not bind_attn:
                    out.append(
                        SiteBinding(
                            site=f"llm.layer.{l_idx}.ffn",
                            timing="post",
                            phases=("calibrate",),
                            mode="read_only",
                            signals=(LLM_FFN_IN, LLM_FFN_DOWN_IN),
                        )
                    )
        return tuple(out)

    @torch.no_grad()
    def on_prepare(self, ctx: PrepareContext) -> None:
        backend_scheme = self._effective_backend_scheme()
        spec = ctx.spec
        layer_ids = self._target_layer_indices(spec)
        wanted_suffixes = _LLM_PROJ_SUFFIXES if self.projections == "all" else self.projections
        projs = ctx.prepared_state.projections

        td_key = ("_wq_td", id(self))
        saved_weights, quantized_keys = ctx.prepared_state.artifacts.setdefault(td_key, ([], []))

        for l_idx in layer_ids:
            if ctx.layer_scope is not None and ("llm", l_idx) != ctx.layer_scope:
                continue
            prefix = f"llm.layer.{l_idx}"
            if self.projections == "all":
                layer_wanted: tuple[str, ...] = tuple(
                    k[len(f"{prefix}.") :]
                    for k, p_spec in spec.projections.items()
                    if k.startswith(f"{prefix}.") and p_spec.quantizable
                ) or _LLM_PROJ_SUFFIXES
            else:
                layer_wanted = wanted_suffixes

            # Compute shared AWQ-lite scales on coupled input groups (`qkv` / `in_proj_*` and `gate_up`) so Stage 40 fusion stays valid!
            shared_scales: dict[str, torch.Tensor] = {}
            if self.scheme == "awq_lite":
                rms_attn = ctx.prepared_state.artifacts.get(("_cal_rms", f"{prefix}.attn", "attn_in"))
                if isinstance(rms_attn, torch.Tensor):
                    attn_in_sfxs = ("attn.q_proj", "attn.k_proj", "attn.v_proj", "attn.in_proj_qkv", "attn.in_proj_z", "attn.in_proj_qkvz")
                    qkv_mods = [
                        projs[f"{prefix}.{sfx}"].module
                        for sfx in attn_in_sfxs
                        if sfx in layer_wanted and f"{prefix}.{sfx}" in projs and isinstance(getattr(projs[f"{prefix}.{sfx}"].module, "weight", None), torch.Tensor)
                    ]
                    if qkv_mods and int(qkv_mods[0].weight.shape[1]) == int(rms_attn.numel()) and int(qkv_mods[0].weight.shape[1]) % self.group_size == 0:
                        sc_qkv = _search_awq_col_scale([m.weight for m in qkv_mods], rms_attn, group_size=self.group_size)
                        for sfx in attn_in_sfxs:
                            if f"{prefix}.{sfx}" in projs:
                                shared_scales[f"{prefix}.{sfx}"] = sc_qkv

                rms_ffn = ctx.prepared_state.artifacts.get(("_cal_rms", f"{prefix}.ffn", "ffn_in"))
                if isinstance(rms_ffn, torch.Tensor):
                    gu_mods = [
                        projs[f"{prefix}.{sfx}"].module
                        for sfx in ("ffn.gate_proj", "ffn.up_proj")
                        if sfx in layer_wanted and f"{prefix}.{sfx}" in projs and isinstance(getattr(projs[f"{prefix}.{sfx}"].module, "weight", None), torch.Tensor)
                    ]
                    if gu_mods and int(gu_mods[0].weight.shape[1]) == int(rms_ffn.numel()) and int(gu_mods[0].weight.shape[1]) % self.group_size == 0:
                        sc_gu = _search_awq_col_scale([m.weight for m in gu_mods], rms_ffn, group_size=self.group_size)
                        for sfx in ("ffn.gate_proj", "ffn.up_proj"):
                            shared_scales[f"{prefix}.{sfx}"] = sc_gu

                rms_down = (
                    ctx.prepared_state.artifacts.get(("_cal_rms_permuted", f"{prefix}.ffn", "down_in"))
                    if ("_cal_rms_permuted", f"{prefix}.ffn", "down_in") in ctx.prepared_state.artifacts
                    else ctx.prepared_state.artifacts.get(("_cal_rms", f"{prefix}.ffn", "down_in"))
                )
                d_key = f"{prefix}.ffn.down_proj"
                if isinstance(rms_down, torch.Tensor) and "ffn.down_proj" in layer_wanted and d_key in projs:
                    d_mod = projs[d_key].module
                    if isinstance(getattr(d_mod, "weight", None), torch.Tensor) and int(d_mod.weight.shape[1]) == int(rms_down.numel()) and int(d_mod.weight.shape[1]) % self.group_size == 0:
                        shared_scales[d_key] = _search_awq_col_scale([d_mod.weight], rms_down, group_size=self.group_size)

            # Collect candidate keys (matching ONLY quantizable selected projections & their corresponding LowRankFFN factors!):
            cand_keys: list[str] = []
            for sfx in layer_wanted:
                full_k = f"{prefix}.{sfx}"
                if full_k in spec.projections and not spec.projections[full_k].quantizable:
                    continue
                if full_k in projs:
                    cand_keys.append(full_k)
            has_gate = "ffn.gate_proj" in layer_wanted
            has_up = "ffn.up_proj" in layer_wanted
            has_down = "ffn.down_proj" in layer_wanted
            if has_gate or has_up or has_down:
                for extra_k in list(projs.keys()):
                    if not extra_k.startswith(f"{prefix}.ffn.") or extra_k in cand_keys:
                        continue
                    tail = extra_k[len(f"{prefix}.ffn.") :]
                    if tail in ("gate_proj", "up_proj", "down_proj"):
                        continue
                    is_gate_f = ("gate_proj." in tail) or tail.endswith(".u_gate") or tail == "u_gate"
                    is_up_f = ("up_proj." in tail) or tail.endswith(".u_up") or tail == "u_up"
                    is_sh_f = tail.endswith(".v_shared") or tail == "v_shared"
                    is_dn_f = "down_proj." in tail
                    if (is_gate_f and has_gate) or (is_up_f and has_up) or (is_sh_f and has_gate and has_up) or (is_dn_f and has_down):
                        cand_keys.append(extra_k)

            for p_key in cand_keys:
                mp = projs[p_key]
                if hasattr(mp.raw_module, "base_layer"):
                    base_w = getattr(mp.module, "weight", None)
                    if getattr(mp.raw_module, "merged", False) or bool(getattr(base_w, "requires_grad", False)):
                        raise BackendCapabilityError(
                            f"WeightQuantCompressor cannot quantize merged or trainable-base PEFT wrapper at {p_key!r}; freeze base_layer for QLoRA or merge & unload first."
                        )
                mod = mp.module
                if ctx.workload in ("train", "rl") and (
                    bool(getattr(getattr(mod, "weight", None), "requires_grad", False))
                    or bool(getattr(getattr(mod, "bias", None), "requires_grad", False))
                ):
                    raise BackendCapabilityError(
                        f"WeightQuantCompressor in workload={ctx.workload!r} requires frozen base Linear weights (`requires_grad=False`) at {p_key!r} (e.g. QLoRA)."
                    )
                if ("_canon_w4", p_key) in ctx.prepared_state.artifacts:
                    # Pre-populated by `omnispeed.load_compressed` from canonical sidecar:
                    quantized_keys.append(p_key)
                    w_cur = getattr(mod, "weight", None)
                    if isinstance(w_cur, torch.Tensor) and w_cur.numel() > 0:
                        if self.orig_weight_policy == "cpu_offload":
                            orig_b = mod.bias if isinstance(getattr(mod, "bias", None), nn.Parameter) else None
                            saved_w = nn.Parameter(w_cur.detach().to("cpu"), requires_grad=w_cur.requires_grad)
                            saved_b = nn.Parameter(orig_b.detach().to("cpu"), requires_grad=orig_b.requires_grad) if orig_b is not None else None
                            saved_weights.append((mod, saved_w, saved_b))
                            mod.weight = nn.Parameter(torch.empty(0, dtype=w_cur.dtype, device=w_cur.device), requires_grad=False)
                        elif self.orig_weight_policy == "drop":
                            mod.weight = nn.Parameter(torch.empty(0, dtype=w_cur.dtype, device=w_cur.device), requires_grad=False)
                    continue
                w = getattr(mod, "weight", None)
                if not isinstance(w, torch.Tensor) or w.ndim != 2 or not w.is_floating_point():
                    # E.g. `LowRankLinear` outer container (its `.v_proj` / `.u_proj` factors are visited separately):
                    continue
                if int(w.shape[1]) % self.group_size != 0:
                    # Skip low-rank inner factor whose `rank` < 128 or not a multiple of `group_size`:
                    if ".u_proj" in p_key or ".u_gate" in p_key or ".u_up" in p_key:
                        continue
                    raise ConfigValidationError(
                        f"Projection {p_key!r} has in_features={int(w.shape[1])} not divisible by group_size={self.group_size}."
                    )

                col_sc = shared_scales.get(p_key)
                b_orig = getattr(mod, "bias", None)
                canon = quantize_symmetric_int4_g128(w, b_orig, group_size=self.group_size, col_scale=col_sc)
                inv_sc = (1.0 / col_sc).to(dtype=w.dtype, device=w.device) if col_sc is not None else None

                ctx.prepared_state.artifacts[("_canon_w4", p_key)] = (canon, backend_scheme, inv_sc, self.emulate_fp8)
                quantized_keys.append(p_key)

                if self.orig_weight_policy == "cpu_offload":
                    orig_p = mod.weight
                    orig_b = mod.bias if isinstance(getattr(mod, "bias", None), nn.Parameter) else None
                    saved_w = nn.Parameter(orig_p.detach().to("cpu"), requires_grad=orig_p.requires_grad)
                    saved_b = nn.Parameter(orig_b.detach().to("cpu"), requires_grad=orig_b.requires_grad) if orig_b is not None else None
                    saved_weights.append((mod, saved_w, saved_b))
                    mod.weight = nn.Parameter(torch.empty(0, dtype=orig_p.dtype, device=orig_p.device), requires_grad=False)
                elif self.orig_weight_policy == "drop":
                    mod.weight = nn.Parameter(torch.empty(0, dtype=w.dtype, device=w.device), requires_grad=False)
                elif self.orig_weight_policy == "keep_gpu" and w.device.type != "cpu":
                    ctx.prepared_state.residency[f"{p_key}.quant"] = "2x_resident"

    def on_teardown(self, ctx: PrepareContext) -> None:
        td_pair = ctx.prepared_state.artifacts.pop(("_wq_td", id(self)), None)
        if td_pair is None:
            return
        saved_weights, quantized_keys = td_pair
        for p_key in quantized_keys:
            ctx.prepared_state.artifacts.pop(("_canon_w4", p_key), None)
            ctx.prepared_state.residency.pop(f"{p_key}.quant", None)
            if p_key in ctx.prepared_state.projections:
                ctx.prepared_state.projections[p_key].attach_backend(None)
        while saved_weights:
            mod, saved_w, saved_b = saved_weights.pop()
            target_dev = mod.weight.device
            mod.weight = nn.Parameter(saved_w.data.to(target_dev), requires_grad=saved_w.requires_grad)
            if saved_b is not None:
                mod.bias = nn.Parameter(saved_b.data.to(target_dev), requires_grad=saved_b.requires_grad)


__all__ = ["WeightQuantCompressor"]
