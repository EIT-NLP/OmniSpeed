# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Single-source theoretical FLOPs (TFLOPs) & HBM traffic (GB) calculator (`omnispeed.estimate_flops`).

Layer L4 (`omnispeed._runtime.flops`): aggregates the EXACT same op stream emitted by
`omnispeed._runtime.profile.to_profile_spec` (LLM) and `omnispeed._runtime.flop_ops.emit_frontend_tower_ops`
(Vision/Audio/Projector), guaranteeing zero formula drift with `Uni³Sim`.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping

from omnispeed._runtime.plan import ExecutionPlan, bind
from omnispeed._runtime.profile import to_profile_spec
from omnispeed._runtime.flop_ops import emit_frontend_tower_ops
from omnispeed.core.types import ConfigValidationError


@dataclass(frozen=True)
class FlopsReport:
    """Structured theoretical compute (TFLOPs) & memory traffic (theoretical HBM GB) report."""

    model_type: str
    mode: str
    completeness: str
    prefill_tflops: float
    decode_tflops: float
    total_tflops: float
    prefill_hbm_gb: float
    decode_hbm_gb: float
    total_hbm_gb: float
    by_component: Mapping[str, Mapping[str, float]]
    baseline_total_tflops: float
    baseline_total_hbm_gb: float
    flops_reduction_ratio: float
    hbm_reduction_ratio: float
    unsupported_components: tuple[tuple[str, str], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "model_type": self.model_type,
            "mode": self.mode,
            "completeness": self.completeness,
            "prefill_tflops": round(self.prefill_tflops, 6),
            "decode_tflops": round(self.decode_tflops, 6),
            "total_tflops": round(self.total_tflops, 6),
            "prefill_hbm_gb": round(self.prefill_hbm_gb, 6),
            "decode_hbm_gb": round(self.decode_hbm_gb, 6),
            "total_hbm_gb": round(self.total_hbm_gb, 6),
            "by_component": {k: {mk: round(mv, 6) for mk, mv in v.items()} for k, v in self.by_component.items()},
            "baseline_total_tflops": round(self.baseline_total_tflops, 6),
            "baseline_total_hbm_gb": round(self.baseline_total_hbm_gb, 6),
            "flops_reduction_ratio": round(self.flops_reduction_ratio, 6),
            "hbm_reduction_ratio": round(self.hbm_reduction_ratio, 6),
            "unsupported_components": [list(x) for x in self.unsupported_components],
        }

    def format_markdown(self) -> str:
        lines = [
            f"### Theoretical FLOPs & HBM Traffic (`{self.model_type}`, mode=`{self.mode}`, completeness=`{self.completeness}`)",
            "",
            "| Component | TFLOPs | Theoretical HBM (GB) |",
            "| :--- | ---: | ---: |",
        ]
        for comp, stats in self.by_component.items():
            lines.append(f"| `{comp}` | {stats['tflops']:.4f} | {stats['hbm_gb']:.4f} |")
        lines.append(
            f"| **Total (Compressed)** | **{self.total_tflops:.4f}** | **{self.total_hbm_gb:.4f}** |"
        )
        lines.append(
            f"| **Baseline (Uncompressed)** | **{self.baseline_total_tflops:.4f}** | **{self.baseline_total_hbm_gb:.4f}** |"
        )
        lines.append(
            f"| **Theoretical Reduction** | **{self.flops_reduction_ratio * 100:.1f}%** | **{self.hbm_reduction_ratio * 100:.1f}%** |"
        )
        if self.unsupported_components:
            lines.append("")
            lines.append(
                "> Partial frontend coverage: "
                + "; ".join(f"`{c}` ({r})" for c, r in self.unsupported_components)
            )
        return "\n".join(lines)


def _extract_config_dict(plan_or_spec_or_config: Any, plan: ExecutionPlan) -> Mapping[str, Any]:
    if isinstance(plan_or_spec_or_config, Mapping):
        return plan_or_spec_or_config
    if hasattr(plan_or_spec_or_config, "config") and hasattr(plan_or_spec_or_config.config, "to_dict"):
        return plan_or_spec_or_config.config.to_dict()
    if hasattr(plan_or_spec_or_config, "to_dict") and not isinstance(plan_or_spec_or_config, ExecutionPlan):
        d = plan_or_spec_or_config.to_dict()
        if isinstance(d, Mapping) and ("hidden_size" in d or "text_config" in d):
            return d
    # Derive minimal config dict from `ModelSpec` schemas or projections when only `ExecutionPlan`/`ModelSpec` was given:
    spec = plan.spec
    if spec.layer_schemas:
        s0 = spec.layer_schemas[0]
        hidden_sz = int(s0.num_heads * s0.head_dim)
    else:
        q_sp = spec.projections.get("llm.layer.0.attn.q_proj")
        if q_sp is None:
            raise ConfigValidationError(
                "estimate_flops() requires a config dict, model, or ExecutionPlan whose ModelSpec defines layer_schemas or llm projections."
            )
        hidden_sz = int(q_sp.num_units * q_sp.unit_size)
    if spec.ffn_schemas and (spec.ffn_schemas[0].dense_inter_size or spec.ffn_schemas[0].moe_inter_size):
        inter_sz = int(spec.ffn_schemas[0].dense_inter_size or spec.ffn_schemas[0].moe_inter_size)
    else:
        g_sp = spec.projections.get("llm.layer.0.ffn.gate_proj") or spec.projections.get("llm.layer.0.ffn.up_proj")
        inter_sz = int(g_sp.num_units * g_sp.unit_size) if g_sp is not None else hidden_sz * 4
    vocab_meta = spec.components["llm"].get_meta("vocab_size") if "llm" in spec.components else None
    vocab_sz = int(vocab_meta) if vocab_meta is not None and int(vocab_meta) > 0 else 0
    return {
        "hidden_size": hidden_sz,
        "intermediate_size": inter_sz,
        "vocab_size": vocab_sz,
    }


def _aggregate_plan_costs(
    plan: ExecutionPlan,
    config_dict: Mapping[str, Any],
    *,
    batch_size: int,
    seq_len: int,
    max_new_tokens: int,
    vision_tokens: int,
    audio_tokens: int,
    num_crops: int | None,
    dtype_bytes: int,
    layer_token_overrides: Mapping[tuple[str, int], int] | None = None,
    llm_prefill_override: Sequence[int] | None = None,
) -> tuple[float, float, float, float, dict[str, dict[str, float]], tuple[tuple[str, str], ...]]:
    dtype_str = "bf16" if int(dtype_bytes) == 2 else "fp32"
    pspec = to_profile_spec(
        plan,
        config_dict,
        seq_len=seq_len,
        max_new_tokens=max_new_tokens,
        batch_size=batch_size,
        dtype=dtype_str,
        prefill_tokens_override=llm_prefill_override,
    )
    pf_flops = 0
    dc_flops = 0
    pf_bytes = 0
    dc_bytes = 0
    by_comp_raw: dict[str, list[int]] = {}

    for op in pspec.get("ops", ()):
        cc = max(1, int(op.get("call_count", 1)))
        f_i = int(op.get("flops", 0)) * cc
        b_i = int(op.get("bytes_io", 0)) * cc
        ph = str(op.get("phase", "prefill"))
        comp_k = "llm_decode" if ph == "decode" else "llm_prefill"
        if ph == "decode":
            dc_flops += f_i
            dc_bytes += b_i
        else:
            pf_flops += f_i
            pf_bytes += b_i
        acc = by_comp_raw.setdefault(comp_k, [0, 0])
        acc[0] += f_i
        acc[1] += b_i

    fe_ops, unsupported = emit_frontend_tower_ops(
        plan.spec,
        vision_tokens=vision_tokens,
        audio_tokens=audio_tokens,
        batch_size=batch_size,
        num_crops=num_crops,
        dtype_bytes=dtype_bytes,
        layer_token_overrides=layer_token_overrides,
    )
    for fop in fe_ops:
        pf_flops += fop.flops
        pf_bytes += fop.bytes_io
        acc = by_comp_raw.setdefault(fop.component, [0, 0])
        acc[0] += fop.flops
        acc[1] += fop.bytes_io

    t_div = 1e12
    g_div = 1e9
    by_comp = {k: {"tflops": v[0] / t_div, "hbm_gb": v[1] / g_div} for k, v in by_comp_raw.items()}
    return pf_flops / t_div, dc_flops / t_div, pf_bytes / g_div, dc_bytes / g_div, by_comp, unsupported


def estimate_flops(
    plan_or_spec_or_config: ExecutionPlan | Any,
    recipe: Any = None,
    *,
    trace: Any | None = None,
    batch_size: int = 1,
    seq_len: int | None = None,
    max_new_tokens: int | None = None,
    vision_tokens: int = 0,
    audio_tokens: int = 0,
    num_crops: int | None = None,
    dtype_bytes: int = 2,
) -> FlopsReport:
    """Compute theoretical TFLOPs & HBM traffic (GB) from static `ExecutionPlan` or observed `ForwardTrace`."""
    if trace is not None and seq_len is not None:
        raise ConfigValidationError("Pass either `trace` OR explicit `seq_len`, not both.")

    if isinstance(plan_or_spec_or_config, ExecutionPlan):
        if recipe is not None:
            raise ConfigValidationError("Cannot pass `recipe` when first argument is already an ExecutionPlan.")
        plan = plan_or_spec_or_config
    else:
        plan = bind(plan_or_spec_or_config, recipe)

    cfg_dict = _extract_config_dict(plan_or_spec_or_config, plan)
    mode = "trace" if trace is not None else "static"
    bsz = max(1, int(batch_size))
    eff_seq = int(seq_len) if seq_len is not None else 1024
    eff_new = int(max_new_tokens) if max_new_tokens is not None else 128
    eff_vis = int(vision_tokens)
    eff_aud = int(audio_tokens)
    layer_overrides: dict[tuple[str, int], int] = {}
    llm_prefill_override: list[int] | None = None
    extra_unsup: list[tuple[str, str]] = []

    cfg_v = int(cfg_dict.get("vocab_size") or (cfg_dict.get("text_config") or {}).get("vocab_size") or 0)
    if cfg_v <= 0:
        llm_v = plan.spec.components["llm"].get_meta("vocab_size", 0) if "llm" in plan.spec.components else 0
        if int(llm_v or 0) <= 0:
            extra_unsup.append(("llm.lm_head", "missing vocab_size in config_dict / ComponentSpec.metadata"))

    if trace is not None:
        eff_new = int(getattr(trace, "decode_steps", 0)) + 1
        seen_llm_in = 0
        llm_prunes: dict[int, int] = {}
        fe_prunes: dict[tuple[str, int], int] = {}
        for ev in getattr(trace, "events", ()):
            if ev.phase == "prefill" and ev.in_tokens is not None:
                in_ps = max(1, int(ev.in_tokens) // bsz)
                out_ps = max(1, int(ev.out_tokens) // bsz) if ev.out_tokens is not None else in_ps
                if ev.domain == "llm":
                    seen_llm_in = max(seen_llm_in, in_ps)
                if ev.in_modalities:
                    eff_vis = max(
                        eff_vis,
                        (int(ev.in_modalities.get("vision", 0)) + int(ev.in_modalities.get("video", 0))) // bsz,
                    )
                    eff_aud = max(eff_aud, int(ev.in_modalities.get("audio", 0)) // bsz)
                s_sp = plan.spec.sites.get(ev.site)
                if s_sp is not None and s_sp.layer_idx is not None and ev.action_kind == "TokenPrune" and out_ps != in_ps:
                    if ev.domain == "llm":
                        llm_prunes[int(s_sp.layer_idx)] = out_ps
                    else:
                        fe_prunes[(ev.domain, int(s_sp.layer_idx))] = out_ps
        if seen_llm_in > 0:
            eff_seq = seen_llm_in
        else:
            eff_seq = 128
            extra_unsup.append(("trace.seq_len", "trace contained no prefill token-count events; used fallback 128"))

        num_llm = int(plan.spec.components["llm"].num_layers) if "llm" in plan.spec.components else len(plan.spec.layer_schemas)
        if llm_prunes and num_llm > 0:
            cur_l = eff_seq
            llm_prefill_override = []
            for l_i in range(num_llm):
                llm_prefill_override.append(cur_l)
                if l_i in llm_prunes:
                    cur_l = llm_prunes[l_i]
        for (dom, p_l), out_ps in fe_prunes.items():
            comp_sp = plan.spec.components.get(dom)
            if comp_sp is not None:
                for l_i in range(p_l + 1, int(comp_sp.num_layers)):
                    layer_overrides[(dom, l_i)] = out_ps

    pf_tf, dc_tf, pf_gb, dc_gb, by_comp, unsup = _aggregate_plan_costs(
        plan,
        cfg_dict,
        batch_size=bsz,
        seq_len=eff_seq,
        max_new_tokens=eff_new,
        vision_tokens=eff_vis,
        audio_tokens=eff_aud,
        num_crops=num_crops,
        dtype_bytes=dtype_bytes,
        layer_token_overrides=layer_overrides,
        llm_prefill_override=llm_prefill_override,
    )
    all_unsup = tuple(unsup) + tuple(extra_unsup)
    base_plan = bind(plan.spec, [])
    b_pf_tf, b_dc_tf, b_pf_gb, b_dc_gb, _, _ = _aggregate_plan_costs(
        base_plan,
        cfg_dict,
        batch_size=bsz,
        seq_len=eff_seq,
        max_new_tokens=eff_new,
        vision_tokens=eff_vis,
        audio_tokens=eff_aud,
        num_crops=num_crops,
        dtype_bytes=dtype_bytes,
    )
    tot_tf = pf_tf + dc_tf
    tot_gb = pf_gb + dc_gb
    base_tf = b_pf_tf + b_dc_tf
    base_gb = b_pf_gb + b_dc_gb
    red_f = (1.0 - tot_tf / base_tf) if base_tf > 0 else 0.0
    red_h = (1.0 - tot_gb / base_gb) if base_gb > 0 else 0.0

    return FlopsReport(
        model_type=plan.spec.model_type,
        mode=mode,
        completeness="partial" if all_unsup else "full",
        prefill_tflops=pf_tf,
        decode_tflops=dc_tf,
        total_tflops=tot_tf,
        prefill_hbm_gb=pf_gb,
        decode_hbm_gb=dc_gb,
        total_hbm_gb=tot_gb,
        by_component=by_comp,
        baseline_total_tflops=base_tf,
        baseline_total_hbm_gb=base_gb,
        flops_reduction_ratio=red_f,
        hbm_reduction_ratio=red_h,
        unsupported_components=all_unsup,
    )


__all__ = [
    "FlopsReport",
    "estimate_flops",
]
