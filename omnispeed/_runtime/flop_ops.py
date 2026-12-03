# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Single-source theoretical FLOPs & HBM traffic op-cost primitives (zero `torch`, zero model-name branches).

Layer L4 (`omnispeed._runtime.flop_ops`): depends ONLY on Python standard library.
Shared by `omnispeed._runtime.profile.to_profile_spec` (`Uni³Sim`) and `omnispeed._runtime.flops.estimate_flops`
so static FLOPs, trace-driven FLOPs, and hardware simulation stay 100% single-source.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping


@dataclass(frozen=True)
class FlopOp:
    """Single theoretical compute & memory traffic op descriptor."""

    component: str
    phase: str
    layer_idx: int | None
    op_type: str
    flops: int
    bytes_io: int
    weight_bytes: int = 0


def expected_hit_experts(num_experts_avail: int, top_k: int, num_tokens: int) -> float:
    """Expected number of distinct experts hit by `num_tokens` tokens each selecting `top_k` of `num_experts_avail`."""
    e_av = max(1, int(num_experts_avail))
    k = max(1, min(int(top_k), e_av))
    m = max(0, int(num_tokens))
    if m == 0:
        return 0.0
    if k >= e_av:
        return float(e_av)
    return float(e_av) * (1.0 - (1.0 - float(k) / float(e_av)) ** m)


def kv_quant_bytes_per_elem(bits: int = 4, group_size: int = 32, scale_dtype_bytes: int = 2) -> float:
    """Theoretical bytes per KV element for asymmetric grouped quantization (`G=32` FP16 scale+zp -> `0.625` B/elem, `3.2x` vs BF16)."""
    return (float(bits) / 8.0) + (2.0 * float(scale_dtype_bytes)) / float(max(1, int(group_size)))


def linear_op(
    component: str,
    phase: str,
    layer_idx: int | None,
    m: int,
    k: int,
    n: int,
    *,
    dtype_bytes: int = 2,
    weight_bytes_per_elem: float | None = None,
    op_type: str = "gemm",
) -> FlopOp:
    w_bpe = float(dtype_bytes) if weight_bytes_per_elem is None else float(weight_bytes_per_elem)
    flops = 2 * max(0, int(m)) * max(0, int(k)) * max(0, int(n))
    w_bytes = int(round(max(0, int(k)) * max(0, int(n)) * w_bpe))
    act_bytes = (max(0, int(m)) * max(0, int(k)) + max(0, int(m)) * max(0, int(n))) * int(dtype_bytes)
    return FlopOp(component, phase, layer_idx, op_type, flops, act_bytes + w_bytes, w_bytes)


def moe_ffn_op(
    component: str,
    phase: str,
    layer_idx: int,
    m_tokens: int,
    hidden_size: int,
    moe_inter: int,
    *,
    num_experts_avail: int,
    top_k: int,
    shared_inter: int = 0,
    dtype_bytes: int = 2,
    observed_hit_experts: float | None = None,
) -> FlopOp:
    """Theoretical FLOPs & HBM traffic for SwiGLU Sparse-MoE + optional shared expert."""
    m = max(0, int(m_tokens))
    h = max(0, int(hidden_size))
    inter = max(0, int(moe_inter))
    e_hit = (
        float(observed_hit_experts)
        if observed_hit_experts is not None
        else expected_hit_experts(num_experts_avail, top_k, m)
    )
    # 3 GEMMs (gate, up, down) per routed token slot + router gate linear:
    flops = 6 * m * max(1, int(top_k)) * h * inter + 2 * m * h * max(1, int(num_experts_avail))
    w_bytes = int(round(e_hit * 3.0 * h * inter * dtype_bytes)) + h * max(1, int(num_experts_avail)) * dtype_bytes
    act_bytes = m * (h * (1 + max(1, int(top_k))) + 3 * max(1, int(top_k)) * inter) * dtype_bytes
    if shared_inter > 0:
        flops += 6 * m * h * int(shared_inter)
        w_bytes += 3 * h * int(shared_inter) * dtype_bytes
        act_bytes += m * (2 * h + 3 * int(shared_inter)) * dtype_bytes
    return FlopOp(component, phase, layer_idx, "fused_moe", flops, act_bytes + w_bytes, w_bytes)


def emit_frontend_tower_ops(
    spec: Any,
    *,
    vision_tokens: int = 0,
    audio_tokens: int = 0,
    batch_size: int = 1,
    num_crops: int | None = None,
    dtype_bytes: int = 2,
    layer_token_overrides: Mapping[tuple[str, int], int] | None = None,
) -> tuple[tuple[FlopOp, ...], tuple[tuple[str, str], ...]]:
    """Emit theoretical frontend encoder & projector ops purely from declarative `ComponentSpec.metadata` & `spec.projections`."""
    ops: list[FlopOp] = []
    unsupported: list[tuple[str, str]] = []
    bsz = max(1, int(batch_size))
    overrides = layer_token_overrides or {}

    for comp_name, comp in spec.components.items():
        if not getattr(comp, "is_frontend", False):
            continue
        is_audio = "audio" in comp_name
        is_proj = "projector" in comp_name or comp.num_layers == 0
        raw_tok = int(audio_tokens if is_audio else vision_tokens)
        if raw_tok <= 0:
            continue

        if is_proj:
            # Infer projector linear dims from `spec.projections` or `comp.metadata`:
            proj_axes = [
                (k, p)
                for k, p in spec.projections.items()
                if k == comp_name or k.startswith(f"{comp_name}.")
            ]
            if proj_axes:
                for p_key, p_sp in proj_axes:
                    axis_d = int(p_sp.num_units * p_sp.unit_size)
                    if int(p_sp.dim) == 1:
                        in_d = axis_d
                        out_d = int(comp.get_meta("out_dim", axis_d))
                    else:
                        in_d = int(comp.get_meta("in_dim", axis_d))
                        out_d = axis_d
                    ops.append(linear_op(comp_name, "prefill", None, bsz * raw_tok, in_d, out_d, dtype_bytes=dtype_bytes, op_type=f"projector:{p_key}"))
            else:
                h_in = comp.get_meta("in_dim")
                h_out = comp.get_meta("out_dim")
                if h_in is not None and h_out is not None:
                    h_mid = int(comp.get_meta("hidden_dim", h_out))
                    ops.append(linear_op(comp_name, "prefill", None, bsz * raw_tok, int(h_in), h_mid, dtype_bytes=dtype_bytes, op_type="projector_fc1"))
                    ops.append(linear_op(comp_name, "prefill", None, bsz * raw_tok, h_mid, int(h_out), dtype_bytes=dtype_bytes, op_type="projector_fc2"))
                else:
                    unsupported.append((comp_name, "missing declarative projector dims in ComponentSpec.metadata / projections"))
            continue

        # Frontend encoder tower (vision / audio):
        h_dim = comp.get_meta("hidden_size")
        n_heads = comp.get_meta("num_heads")
        inter_sz = comp.get_meta("inter_size")
        if h_dim is None or n_heads is None or inter_sz is None:
            unsupported.append((comp_name, "missing declarative hidden_size/num_heads/inter_size in ComponentSpec.metadata"))
            continue
        h_dim_i = int(h_dim)
        n_heads_i = max(1, int(n_heads))
        head_dim_i = int(comp.get_meta("head_dim", h_dim_i // n_heads_i))
        inter_i = int(inter_sz)
        merge_u = max(1, int(comp.get_meta("merge_unit", 1)))
        # Convert LLM-side tokens back to encoder patch tokens:
        enc_tok = raw_tok * merge_u
        win_tok = comp.get_meta("attn_window_tokens")
        n_crops = max(1, int(num_crops)) if num_crops is not None else 1

        # Optional audio / vision stem convs:
        stem_convs = comp.get_meta("stem_conv_specs") or ()
        for c_spec in stem_convs:
            # Tuple `(in_c, out_c, k_size, out_len)` per conv layer:
            if isinstance(c_spec, (tuple, list)) and len(c_spec) >= 4:
                ic, oc, ks, o_len = int(c_spec[0]), int(c_spec[1]), int(c_spec[2]), int(c_spec[3])
                c_flops = 2 * bsz * max(1, o_len) * ic * oc * ks
                c_w = ic * oc * ks * dtype_bytes
                c_act = bsz * max(1, o_len) * (ic + oc) * dtype_bytes
                ops.append(FlopOp(comp_name, "prefill", None, "stem_conv", c_flops, c_w + c_act, c_w))

        is_gated = bool(getattr(comp, "ffn_is_gated", False))
        ffn_mult = 3 if is_gated else 2

        for l_i in range(int(comp.num_layers)):
            tok_l = int(overrides.get((comp_name, l_i), enc_tok))
            m_l = bsz * tok_l
            # QKV + O projections:
            ops.append(linear_op(comp_name, "prefill", l_i, m_l, h_dim_i, 3 * n_heads_i * head_dim_i, dtype_bytes=dtype_bytes, op_type="enc_qkv"))
            ops.append(linear_op(comp_name, "prefill", l_i, m_l, n_heads_i * head_dim_i, h_dim_i, dtype_bytes=dtype_bytes, op_type="enc_o"))
            # Self-attention (window vs full, or AnyRes per-crop):
            s_blk = spec.sites.get(f"{comp_name}.layer.{l_i}.block")
            is_win = s_blk is not None and "window_attn" in s_blk.tags and win_tok is not None and int(win_tok) > 0
            eff_kv = min(tok_l, int(win_tok)) if is_win else max(1, tok_l // n_crops)
            attn_flops = 4 * bsz * n_heads_i * tok_l * eff_kv * head_dim_i
            attn_bytes = 4 * bsz * n_heads_i * tok_l * head_dim_i * dtype_bytes
            ops.append(FlopOp(comp_name, "prefill", l_i, "enc_window_attn" if is_win else "enc_full_attn", attn_flops, attn_bytes, 0))
            # Encoder FFN (2-layer GELU or 3-layer SwiGLU):
            ops.append(linear_op(comp_name, "prefill", l_i, m_l, h_dim_i, (ffn_mult - 1) * inter_i, dtype_bytes=dtype_bytes, op_type="enc_ffn_up"))
            ops.append(linear_op(comp_name, "prefill", l_i, m_l, inter_i, h_dim_i, dtype_bytes=dtype_bytes, op_type="enc_ffn_down"))

    return tuple(ops), tuple(unsupported)


__all__ = [
    "FlopOp",
    "emit_frontend_tower_ops",
    "expected_hit_experts",
    "kv_quant_bytes_per_elem",
    "linear_op",
    "moe_ffn_op",
]
