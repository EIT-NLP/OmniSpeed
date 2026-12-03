# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""`GDN_BUCKET_OP` (`OpImpl`) for `GatedDeltaNet` `1:G state_group` modal-bucket zero-flush execution.

Layer L3 (`omnispeed.compressors`): depends ONLY on L0 (`omnispeed._kernels`), L1 (`omnispeed.core`),
`omnispeed.compressors.ops`, `torch`, and stdlib (zero `triton` or `backbones` imports).
Directly invokes L0 `omnispeed._kernels.gdn` paired `*_ref` / `*_accel` kernels.

Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Sequence

import torch

from omnispeed._kernels.gdn import (
    causal_conv1d_prefill_ref,
    causal_conv1d_step_accel,
    causal_conv1d_step_ref,
    chunk_gated_delta_rule_accel,
    chunk_gated_delta_rule_ref,
    compute_gdn_gates,
    recurrent_gated_delta_step_accel,
    recurrent_gated_delta_step_ref,
    rms_norm_gated,
)
from omnispeed.compressors.ops import OpImpl, _call_proj, _tuple_to_dev_i64


@dataclass(frozen=True, eq=False)
class GDNStateGroupBucket:
    """Disjoint subset of `state_groups` sharing the exact same active token positions."""

    state_groups: tuple[int, ...]
    active_mask_2d: torch.Tensor | None  # `bool[B, L]`, or `None` when all `B * L` slots are active
    host_sample_active_counts: tuple[int, ...]  # Exact host `int` count per sample `b in [0, B)`
    is_full_unpadded: bool


def _expand_sg_indices(
    state_groups: tuple[int, ...],
    *,
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
) -> tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...]]:
    """Return `(qkv_cols, v_cols, v_head_indices)` for `state_groups` (`1:G` QK-to-V grouping)."""
    g_ratio = num_v_heads // num_k_heads
    k_total = num_k_heads * head_k_dim
    v_grp_width = g_ratio * head_v_dim

    q_cols = [m * head_k_dim + d for m in state_groups for d in range(head_k_dim)]
    k_cols = [k_total + m * head_k_dim + d for m in state_groups for d in range(head_k_dim)]
    v_cols_qkv = [2 * k_total + m * v_grp_width + d for m in state_groups for d in range(v_grp_width)]
    qkv_cols = tuple(q_cols + k_cols + v_cols_qkv)

    v_cols = tuple(m * v_grp_width + d for m in state_groups for d in range(v_grp_width))
    v_heads = tuple(m * g_ratio + g for m in state_groups for g in range(g_ratio))
    return qkv_cols, v_cols, v_heads


def _project_four_or_two(
    h_in: torch.Tensor,
    *,
    in_proj_qkv: Any,
    in_proj_z: Any,
    in_proj_a: Any,
    in_proj_b: Any,
    in_proj_qkvz: Any,
    in_proj_ba: Any,
    state_groups: tuple[int, ...],
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    qkv_sel: torch.Tensor | None,
    v_sel: torch.Tensor | None,
    vh_sel: torch.Tensor | None,
    prefer_ref: bool,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Project `(mixed_qkv, z_4d, a_3d, b_3d)` supporting both 4-matrix (`Qwen3.5/3.8`) and 2-matrix (`Qwen3-Next`)."""
    bsz, s_len, _ = h_in.shape
    m_cnt = len(state_groups)
    g_ratio = num_v_heads // num_k_heads
    hv_sub = m_cnt * g_ratio

    if in_proj_qkv is not None:
        mixed_qkv = _call_proj(in_proj_qkv, h_in, out_sel=qkv_sel, prefer_ref=prefer_ref)
        z_raw = _call_proj(in_proj_z, h_in, out_sel=v_sel, prefer_ref=prefer_ref)
        a_3d = _call_proj(in_proj_a, h_in, out_sel=vh_sel, prefer_ref=prefer_ref)
        b_3d = _call_proj(in_proj_b, h_in, out_sel=vh_sel, prefer_ref=prefer_ref)
        return mixed_qkv, z_raw.view(bsz, s_len, hv_sub, head_v_dim), a_3d, b_3d

    # 2-matrix `Qwen3-Next` (`in_proj_qkvz` & `in_proj_ba` grouped per `state_group` `[Q(d_k), K(d_k), V(G*d_v), Z(G*d_v)]`):
    grp_qkvz = 2 * head_k_dim + 2 * g_ratio * head_v_dim
    grp_ba = 2 * g_ratio
    qkvz_sel = (
        None
        if m_cnt == num_k_heads
        else _tuple_to_dev_i64(tuple(m * grp_qkvz + d for m in state_groups for d in range(grp_qkvz)), h_in.device)
    )
    ba_sel = (
        None
        if m_cnt == num_k_heads
        else _tuple_to_dev_i64(tuple(m * grp_ba + d for m in state_groups for d in range(grp_ba)), h_in.device)
    )
    p_qkvz = _call_proj(in_proj_qkvz, h_in, out_sel=qkvz_sel, prefer_ref=prefer_ref).view(bsz, s_len, m_cnt, grp_qkvz)
    p_ba = _call_proj(in_proj_ba, h_in, out_sel=ba_sel, prefer_ref=prefer_ref).view(bsz, s_len, m_cnt, grp_ba)
    q_p, k_p, v_p, z_p = torch.split(
        p_qkvz, [head_k_dim, head_k_dim, g_ratio * head_v_dim, g_ratio * head_v_dim], dim=-1
    )
    b_p, a_p = torch.split(p_ba, [g_ratio, g_ratio], dim=-1)
    mixed_qkv = torch.cat(
        [q_p.reshape(bsz, s_len, -1), k_p.reshape(bsz, s_len, -1), v_p.reshape(bsz, s_len, -1)], dim=-1
    )
    return (
        mixed_qkv,
        z_p.reshape(bsz, s_len, hv_sub, head_v_dim),
        a_p.reshape(bsz, s_len, hv_sub),
        b_p.reshape(bsz, s_len, hv_sub),
    )


def _run_gdn_buckets_impl(
    hidden: torch.Tensor,
    *,
    buckets: Sequence[GDNStateGroupBucket],
    num_k_heads: int,
    num_v_heads: int,
    head_k_dim: int,
    head_v_dim: int,
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor | None,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    out_proj: Any,
    in_proj_qkv: Any = None,
    in_proj_z: Any = None,
    in_proj_a: Any = None,
    in_proj_b: Any = None,
    in_proj_qkvz: Any = None,
    in_proj_ba: Any = None,
    init_conv_state: torch.Tensor | None = None,
    init_rec_state: torch.Tensor | None = None,
    need_final_state: bool = True,
    is_single_step_decode: bool = False,
    use_accel: bool = True,
) -> tuple[tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None], int, int, int, tuple[tuple[str, Any], ...]]:
    bsz, seq_len, _ = hidden.shape
    dev = hidden.device
    dt = hidden.dtype
    g_ratio = num_v_heads // num_k_heads
    conv_dim = 2 * num_k_heads * head_k_dim + num_v_heads * head_v_dim
    w_3d = conv_weight.unsqueeze(1) if conv_weight.ndim == 2 else conv_weight
    conv_hist_len = max(1, int(w_3d.shape[-1]) - 1)
    total_v_dim = num_v_heads * head_v_dim

    active_sg_set: list[int] = [m for bkt in buckets for m in bkt.state_groups]
    bucket_tok_counts = tuple(sum(bkt.host_sample_active_counts) for bkt in buckets)
    extra_ledger = (
        ("active_state_groups", len(active_sg_set)),
        ("total_state_groups", num_k_heads),
        ("bucket_token_counts", bucket_tok_counts),
    )
    n_tok_in = bsz * seq_len
    max_act_tok = max(bucket_tok_counts, default=0)

    if not buckets or max_act_tok == 0:
        next_c = (
            (init_conv_state.clone() if init_conv_state is not None else torch.zeros((bsz, conv_dim, conv_hist_len), dtype=dt, device=dev))
            if need_final_state
            else None
        )
        next_r = (
            (init_rec_state.clone() if init_rec_state is not None else torch.zeros((bsz, num_v_heads, head_k_dim, head_v_dim), dtype=torch.float32, device=dev))
            if need_final_state
            else None
        )
        b_out = getattr(getattr(out_proj, "module", out_proj), "bias", None)
        z_h = b_out.to(device=dev, dtype=dt).view(1, 1, -1).expand_as(hidden).clone() if isinstance(b_out, torch.Tensor) else torch.zeros_like(hidden)
        return (z_h, next_c, next_r), n_tok_in, n_tok_in, 0, extra_ledger

    conv_step_fn = causal_conv1d_step_accel if use_accel else None
    rec_step_fn = recurrent_gated_delta_step_accel if use_accel else None
    chunk_fn = chunk_gated_delta_rule_accel if use_accel else None

    # Fast single-bucket full unpadded path (covers `seq_len=1` Decode merge AND unskipped Prefill!):
    if len(buckets) == 1 and buckets[0].is_full_unpadded and len(buckets[0].state_groups) == num_k_heads:
        mixed_qkv, z_4d, a_3d, b_3d = _project_four_or_two(
            hidden,
            in_proj_qkv=in_proj_qkv, in_proj_z=in_proj_z, in_proj_a=in_proj_a, in_proj_b=in_proj_b,
            in_proj_qkvz=in_proj_qkvz, in_proj_ba=in_proj_ba,
            state_groups=buckets[0].state_groups,
            num_k_heads=num_k_heads, num_v_heads=num_v_heads, head_k_dim=head_k_dim, head_v_dim=head_v_dim,
            qkv_sel=None, v_sel=None, vh_sel=None, prefer_ref=(not use_accel),
        )
        qkv_bcl = mixed_qkv.transpose(1, 2)
        if is_single_step_decode and seq_len == 1 and init_conv_state is not None:
            if conv_step_fn is not None:
                conv_out_bcl, next_conv = conv_step_fn(qkv_bcl, init_conv_state, w_3d, conv_bias, apply_silu=True)
            else:
                conv_out_bcl, next_conv = causal_conv1d_step_ref(qkv_bcl, init_conv_state, w_3d, conv_bias, apply_silu=True)
        else:
            conv_out_bcl, next_conv = causal_conv1d_prefill_ref(
                qkv_bcl, w_3d, conv_bias, init_conv_state=init_conv_state, apply_silu=True
            )
        k_tot = num_k_heads * head_k_dim
        q_raw, k_raw, v_raw = torch.split(conv_out_bcl.transpose(1, 2), [k_tot, k_tot, total_v_dim], dim=-1)
        q_4d = q_raw.view(bsz, seq_len, num_k_heads, head_k_dim)
        k_4d = k_raw.view(bsz, seq_len, num_k_heads, head_k_dim)
        v_4d = v_raw.view(bsz, seq_len, num_v_heads, head_v_dim)
        if g_ratio > 1:
            q_4d = q_4d.repeat_interleave(g_ratio, dim=2)
            k_4d = k_4d.repeat_interleave(g_ratio, dim=2)
        g_3d, beta_3d = compute_gdn_gates(a_3d, b_3d, a_log, dt_bias)

        if is_single_step_decode and seq_len == 1:
            if rec_step_fn is not None:
                core_out, next_rec = rec_step_fn(
                    q_4d, k_4d, v_4d, g_3d, beta_3d, init_rec_state,
                    output_final_state=need_final_state, use_qk_l2norm=True,
                )
            else:
                core_out, next_rec = recurrent_gated_delta_step_ref(
                    q_4d, k_4d, v_4d, g_3d, beta_3d, init_rec_state,
                    output_final_state=need_final_state, use_qk_l2norm=True,
                )
        else:
            if chunk_fn is not None:
                core_out, next_rec = chunk_fn(
                    q_4d, k_4d, v_4d, g_3d, beta_3d,
                    initial_state=init_rec_state, output_final_state=need_final_state, use_qk_l2norm=True,
                )
            else:
                core_out, next_rec = chunk_gated_delta_rule_ref(
                    q_4d, k_4d, v_4d, g_3d, beta_3d,
                    initial_state=init_rec_state, output_final_state=need_final_state, use_qk_l2norm=True,
                )

        normed = rms_norm_gated(core_out, z_4d, norm_weight, eps=norm_eps).reshape(bsz, seq_len, total_v_dim)
        out_h = _call_proj(out_proj, normed, prefer_ref=(not use_accel))
        return (
            (out_h, (next_conv if need_final_state else None), next_rec),
            n_tok_in,
            n_tok_in,
            max_act_tok,
            extra_ledger,
        )

    # General multi-bucket / modal-bypass / padded execution:
    next_conv_full = (
        (init_conv_state.to(device=dev, dtype=dt).clone() if init_conv_state is not None else torch.zeros((bsz, conv_dim, conv_hist_len), dtype=dt, device=dev))
        if need_final_state
        else None
    )
    next_rec_full = (
        (init_rec_state.to(device=dev, dtype=torch.float32).clone() if init_rec_state is not None else torch.zeros((bsz, num_v_heads, head_k_dim, head_v_dim), dtype=torch.float32, device=dev))
        if need_final_state
        else None
    )

    all_v_cols: list[int] = []
    bucket_normed_parts: list[torch.Tensor] = []

    for bkt in buckets:
        m_cnt = len(bkt.state_groups)
        if m_cnt == 0:
            continue
        qkv_tup, v_tup, vh_tup = _expand_sg_indices(
            bkt.state_groups,
            num_k_heads=num_k_heads, num_v_heads=num_v_heads, head_k_dim=head_k_dim, head_v_dim=head_v_dim,
        )
        all_v_cols.extend(v_tup)
        hv_sub = len(vh_tup)
        v_sub_dim = len(v_tup)

        l_max = max(bkt.host_sample_active_counts, default=0)
        if l_max == 0:
            bucket_normed_parts.append(hidden.new_zeros((bsz, seq_len, v_sub_dim)))
            continue

        is_all_sg = m_cnt == num_k_heads
        qkv_sel = None if is_all_sg else _tuple_to_dev_i64(qkv_tup, dev)
        v_sel = None if is_all_sg else _tuple_to_dev_i64(v_tup, dev)
        vh_sel = None if is_all_sg else _tuple_to_dev_i64(vh_tup, dev)

        # Compact active tokens BEFORE `in_proj_qkv + conv1d + delta_rule` so skipped visual/pad slots NEVER flush conv/S!
        if bkt.is_full_unpadded and l_max == seq_len:
            h_sub = hidden
            idx_2d = None
            compact_mask = None
            cnt_dev = None
        else:
            assert bkt.active_mask_2d is not None
            act_m = bkt.active_mask_2d.to(device=dev, dtype=torch.bool)
            idx_2d = torch.argsort((~act_m).to(torch.uint8), dim=1, stable=True)[:, :l_max]
            h_sub = hidden.gather(1, idx_2d.unsqueeze(-1).expand(-1, -1, hidden.shape[-1]))
            cnt_dev = _tuple_to_dev_i64(bkt.host_sample_active_counts, dev)
            compact_mask = torch.arange(l_max, device=dev, dtype=torch.int64)[None, :] < cnt_dev[:, None]

        mixed_qkv, z_4d, a_3d, b_3d = _project_four_or_two(
            h_sub,
            in_proj_qkv=in_proj_qkv, in_proj_z=in_proj_z, in_proj_a=in_proj_a, in_proj_b=in_proj_b,
            in_proj_qkvz=in_proj_qkvz, in_proj_ba=in_proj_ba,
            state_groups=bkt.state_groups,
            num_k_heads=num_k_heads, num_v_heads=num_v_heads, head_k_dim=head_k_dim, head_v_dim=head_v_dim,
            qkv_sel=qkv_sel, v_sel=v_sel, vh_sel=vh_sel, prefer_ref=(not use_accel),
        )

        w_sub = w_3d if qkv_sel is None else w_3d.index_select(0, qkv_sel)
        b_sub = conv_bias if (conv_bias is None or qkv_sel is None) else conv_bias.index_select(0, qkv_sel)
        init_c_sub = (
            None
            if init_conv_state is None
            else (init_conv_state if qkv_sel is None else init_conv_state.index_select(1, qkv_sel))
        )
        init_r_sub = (
            None
            if init_rec_state is None
            else (init_rec_state if vh_sel is None else init_rec_state.index_select(1, vh_sel))
        )

        qkv_bcl = mixed_qkv.transpose(1, 2)
        if is_single_step_decode and l_max == 1 and compact_mask is None and init_c_sub is not None:
            if conv_step_fn is not None:
                conv_out_bcl, next_c_sub = conv_step_fn(qkv_bcl, init_c_sub, w_sub, b_sub, apply_silu=True)
            else:
                conv_out_bcl, next_c_sub = causal_conv1d_step_ref(qkv_bcl, init_c_sub, w_sub, b_sub, apply_silu=True)
        else:
            conv_out_bcl, next_c_sub = causal_conv1d_prefill_ref(
                qkv_bcl, w_sub, b_sub, init_conv_state=init_c_sub, sample_valid_lens=cnt_dev, apply_silu=True
            )

        k_sub_tot = m_cnt * head_k_dim
        q_raw, k_raw, v_raw = torch.split(conv_out_bcl.transpose(1, 2), [k_sub_tot, k_sub_tot, v_sub_dim], dim=-1)
        q_4d = q_raw.view(bsz, l_max, m_cnt, head_k_dim)
        k_4d = k_raw.view(bsz, l_max, m_cnt, head_k_dim)
        v_4d = v_raw.view(bsz, l_max, hv_sub, head_v_dim)
        if g_ratio > 1:
            q_4d = q_4d.repeat_interleave(g_ratio, dim=2)
            k_4d = k_4d.repeat_interleave(g_ratio, dim=2)

        alog_sub = a_log if vh_sel is None else a_log.index_select(0, vh_sel)
        dtb_sub = dt_bias if vh_sel is None else dt_bias.index_select(0, vh_sel)
        g_3d, beta_3d = compute_gdn_gates(a_3d, b_3d, alog_sub, dtb_sub)

        if is_single_step_decode and l_max == 1:
            if rec_step_fn is not None:
                core_out, next_r_sub = rec_step_fn(
                    q_4d, k_4d, v_4d, g_3d, beta_3d, init_r_sub,
                    output_final_state=need_final_state, use_qk_l2norm=True, active_mask_2d=compact_mask,
                )
            else:
                core_out, next_r_sub = recurrent_gated_delta_step_ref(
                    q_4d, k_4d, v_4d, g_3d, beta_3d, init_r_sub,
                    output_final_state=need_final_state, use_qk_l2norm=True, active_mask_2d=compact_mask,
                )
        else:
            if chunk_fn is not None:
                core_out, next_r_sub = chunk_fn(
                    q_4d, k_4d, v_4d, g_3d, beta_3d,
                    initial_state=init_r_sub, output_final_state=need_final_state,
                    use_qk_l2norm=True, active_mask_2d=compact_mask,
                )
            else:
                core_out, next_r_sub = chunk_gated_delta_rule_ref(
                    q_4d, k_4d, v_4d, g_3d, beta_3d,
                    initial_state=init_r_sub, output_final_state=need_final_state,
                    use_qk_l2norm=True, active_mask_2d=compact_mask,
                )

        normed_sub = rms_norm_gated(core_out, z_4d, norm_weight, eps=norm_eps).reshape(bsz, l_max, v_sub_dim)
        if compact_mask is not None:
            normed_sub = torch.where(compact_mask.unsqueeze(-1), normed_sub, torch.zeros_like(normed_sub))

        if idx_2d is None:
            scattered = normed_sub
        else:
            scattered = hidden.new_zeros((bsz, seq_len, v_sub_dim)).scatter_add(
                1, idx_2d.unsqueeze(-1).expand(-1, -1, v_sub_dim), normed_sub
            )
        bucket_normed_parts.append(scattered)

        if need_final_state:
            assert next_conv_full is not None and next_rec_full is not None and next_r_sub is not None
            if qkv_sel is None:
                next_conv_full = next_c_sub
            else:
                next_conv_full = next_conv_full.index_copy(1, qkv_sel, next_c_sub.to(next_conv_full.dtype))
            if vh_sel is None:
                next_rec_full = next_r_sub
            else:
                next_rec_full = next_rec_full.index_copy(1, vh_sel, next_r_sub.to(torch.float32))

    cat_normed = bucket_normed_parts[0] if len(bucket_normed_parts) == 1 else torch.cat(bucket_normed_parts, dim=-1)
    if all_v_cols == list(range(total_v_dim)):
        out_h = _call_proj(out_proj, cat_normed, prefer_ref=(not use_accel))
    else:
        v_all_sel = _tuple_to_dev_i64(tuple(all_v_cols), dev)
        out_h = _call_proj(out_proj, cat_normed, in_sel=v_all_sel, x_is_compact=True, prefer_ref=(not use_accel))

    return (out_h, next_conv_full, next_rec_full), n_tok_in, n_tok_in, max_act_tok, extra_ledger


def _gdn_bucket_ref(hidden: torch.Tensor, **kwargs: Any) -> Any:
    return _run_gdn_buckets_impl(hidden, use_accel=False, **kwargs)


def _gdn_bucket_accel(hidden: torch.Tensor, **kwargs: Any) -> Any:
    return _run_gdn_buckets_impl(hidden, use_accel=True, **kwargs)


GDN_BUCKET_OP = OpImpl(name="gdn_bucket_skip", ref_fn=_gdn_bucket_ref, accel_fn=_gdn_bucket_accel)


__all__ = [
    "GDNStateGroupBucket",
    "GDN_BUCKET_OP",
]
