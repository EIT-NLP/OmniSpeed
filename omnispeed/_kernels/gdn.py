# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""L0 `GatedDeltaNet` (`conv1d` + WY chunked prefill + fused Decode step) `*_ref` & `*_accel` kernels.

Layer L0 (`omnispeed._kernels`): STRICTLY ZERO `omnispeed.*` imports!
Depends ONLY on Python standard library, `torch`, and function-local lazy `triton` imports.
Paired `*_ref` (autograd-safe pure PyTorch) and `*_accel` (Triton CUDA) callables are provided
for independent Kernel-RSI parity and throughput benchmarking.

Provenance: Clean-room mathematical & Triton implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from typing import Any

import torch
from torch.nn import functional as F

_COMPILED_TRITON_KERNELS: dict[str, Any] = {}


def gdn_l2norm(x: torch.Tensor, dim: int = -1, eps: float = 1e-6) -> torch.Tensor:
    """L2-normalize `x` in FP32 and cast back to `x.dtype` (matching `Qwen3Next` / `Qwen3.5` kernel convention)."""
    xf = x.to(torch.float32)
    inv = torch.rsqrt((xf * xf).sum(dim=dim, keepdim=True) + eps)
    return (xf * inv).to(x.dtype)


def rms_norm_zero_centered(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """`(1.0 + weight) * x * rsqrt(mean(x^2) + eps)` used by `Qwen3.5 / Qwen3.8 / Qwen3-Next` text norms."""
    xf = x.to(torch.float32)
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    normed = xf * torch.rsqrt(var + eps)
    return (normed * (1.0 + weight.to(torch.float32))).to(x.dtype)


def rms_norm_gated(x: torch.Tensor, z: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """`weight * rms_norm(x) * silu(z)` used by `GatedDeltaNet.norm` (`RMSNormGated`)."""
    xf = x.to(torch.float32)
    zf = z.to(torch.float32)
    var = xf.pow(2).mean(dim=-1, keepdim=True)
    out = weight.to(torch.float32) * (xf * torch.rsqrt(var + eps)) * F.silu(zf)
    return out.to(x.dtype)


def compute_gdn_gates(
    a: torch.Tensor,
    b: torch.Tensor,
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute `(g, beta)` where `g = -exp(A_log.float()) * softplus(a.float() + dt_bias.float())` and `beta = sigmoid(b)`."""
    g = -a_log.to(torch.float32).exp() * F.softplus(a.to(torch.float32) + dt_bias.to(torch.float32))
    beta = torch.sigmoid(b)
    return g, beta


def causal_conv1d_prefill_ref(
    mixed_qkv_bcl: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor | None = None,
    *,
    init_conv_state: torch.Tensor | None = None,
    sample_valid_lens: torch.Tensor | None = None,
    apply_silu: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Run causal depthwise `conv1d` over left-aligned `[B, C, L]` inputs and extract `[B, C, K-1]` final `conv_state`.

    When `sample_valid_lens` (`int64[B]`, `0 <= len_b <= L`) is provided, extracts each sample's exact last
    `K - 1` pre-conv active frames `padded[b, :, len_b : len_b + K - 1]` so right-padding never pollutes `conv_state`
    and `len_b == 0` preserves `init_conv_state` untouched.
    """
    bsz, channels, seq_len = mixed_qkv_bcl.shape
    w_3d = conv_weight.unsqueeze(1) if conv_weight.ndim == 2 else conv_weight
    k_size = int(w_3d.shape[-1])
    hist_len = max(1, k_size - 1)
    dev = mixed_qkv_bcl.device
    dt = mixed_qkv_bcl.dtype

    if init_conv_state is not None:
        prefix = init_conv_state.to(device=dev, dtype=dt)
    else:
        prefix = torch.zeros((bsz, channels, hist_len), dtype=dt, device=dev)

    padded = torch.cat([prefix, mixed_qkv_bcl], dim=2)
    if sample_valid_lens is not None:
        offsets = torch.arange(hist_len, device=dev, dtype=torch.int64)[None, None, :]
        gather_idx = (
            sample_valid_lens.to(device=dev, dtype=torch.int64).clamp(min=0, max=seq_len)[:, None, None] + offsets
        ).expand(bsz, channels, hist_len)
        next_conv_state = padded.gather(2, gather_idx).contiguous()
    else:
        next_conv_state = padded[:, :, -hist_len:].contiguous()

    if seq_len == 0:
        return mixed_qkv_bcl.clone(), next_conv_state

    bias_t = conv_bias.to(device=dev, dtype=dt) if isinstance(conv_bias, torch.Tensor) else None
    conv_out = F.conv1d(padded, w_3d.to(device=dev, dtype=dt), bias=bias_t, stride=1, padding=0, groups=channels)
    conv_out = conv_out[:, :, :seq_len]
    if apply_silu:
        conv_out = F.silu(conv_out)
    return conv_out, next_conv_state


def causal_conv1d_step_ref(
    mixed_qkv_bcl: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor | None = None,
    *,
    apply_silu: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-step (`L = 1`) causal depthwise `conv1d` update returning `(out_bcl, next_conv_state)`."""
    dt = mixed_qkv_bcl.dtype
    dev = mixed_qkv_bcl.device
    w_2d = (conv_weight.squeeze(1) if conv_weight.ndim == 3 else conv_weight).to(device=dev, dtype=dt)
    window = torch.cat([conv_state.to(device=dev, dtype=dt), mixed_qkv_bcl], dim=2)
    next_state = window[:, :, 1:].contiguous()
    acc = (window * w_2d.unsqueeze(0)).sum(dim=-1, keepdim=True)
    if isinstance(conv_bias, torch.Tensor):
        acc = acc + conv_bias.to(device=dev, dtype=dt).view(1, -1, 1)
    out = F.silu(acc) if apply_silu else acc
    return out, next_state


def chunk_gated_delta_rule_ref(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    chunk_size: int = 64,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = True,
    use_qk_l2norm: bool = True,
    active_mask_2d: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Autograd-safe `B_c=64` WY chunked `GatedDeltaNet` reference (`[B, L, H_v, D]`).

    When `active_mask_2d` (`bool[B, L]`) is supplied, inactive/padding positions have `(q, k, v, g, beta)`
    exact-zeroed AFTER L2 normalization so `exp(g_t) = 1, beta_t = 0, o_t = 0` (zero state decay or drift).
    """
    orig_dtype = query.dtype
    bsz, seq_len, num_heads, k_dim = key.shape
    v_dim = int(value.shape[-1])
    dev = query.device

    if seq_len == 0:
        st_empty = (
            torch.zeros((bsz, num_heads, k_dim, v_dim), dtype=torch.float32, device=dev)
            if initial_state is None
            else initial_state.to(device=dev, dtype=torch.float32).clone()
        )
        return query.new_zeros((bsz, 0, num_heads, v_dim)), (st_empty if output_final_state else None)

    if use_qk_l2norm:
        query = gdn_l2norm(query, dim=-1, eps=1e-6)
        key = gdn_l2norm(key, dim=-1, eps=1e-6)

    q_f, k_f, v_f, beta_f, g_f = (
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    )
    if active_mask_2d is not None:
        m_3d = active_mask_2d.to(device=dev, dtype=torch.bool).unsqueeze(1)  # [B, 1, L]
        m_4d = m_3d.unsqueeze(-1)
        q_f = torch.where(m_4d, q_f, torch.zeros_like(q_f))
        k_f = torch.where(m_4d, k_f, torch.zeros_like(k_f))
        v_f = torch.where(m_4d, v_f, torch.zeros_like(v_f))
        beta_f = torch.where(m_3d, beta_f, torch.zeros_like(beta_f))
        g_f = torch.where(m_3d, g_f, torch.zeros_like(g_f))

    pad_size = (chunk_size - seq_len % chunk_size) % chunk_size
    if pad_size > 0:
        q_f = F.pad(q_f, (0, 0, 0, pad_size))
        k_f = F.pad(k_f, (0, 0, 0, pad_size))
        v_f = F.pad(v_f, (0, 0, 0, pad_size))
        beta_f = F.pad(beta_f, (0, pad_size))
        g_f = F.pad(g_f, (0, pad_size))

    total_len = seq_len + pad_size
    num_chunks = total_len // chunk_size
    scale = k_dim**-0.5
    q_f = q_f * scale
    v_beta = v_f * beta_f.unsqueeze(-1)
    k_beta = k_f * beta_f.unsqueeze(-1)

    q_c = q_f.reshape(bsz, num_heads, num_chunks, chunk_size, k_dim)
    k_c = k_f.reshape(bsz, num_heads, num_chunks, chunk_size, k_dim)
    v_b_c = v_beta.reshape(bsz, num_heads, num_chunks, chunk_size, v_dim)
    k_b_c = k_beta.reshape(bsz, num_heads, num_chunks, chunk_size, k_dim)
    g_c = g_f.reshape(bsz, num_heads, num_chunks, chunk_size).cumsum(dim=-1)

    strict_upper = torch.triu(torch.ones((chunk_size, chunk_size), dtype=torch.bool, device=dev), diagonal=0)
    decay_mask = (g_c.unsqueeze(-1) - g_c.unsqueeze(-2)).tril().exp().tril()
    raw_low = -((k_b_c @ k_c.transpose(-1, -2)) * decay_mask).masked_fill(strict_upper, 0.0)

    # Out-of-place unit-lower-triangular inversion `(I + L)^{-1}` (autograd-safe for `workload='train'`):
    inv_rows: list[torch.Tensor] = [raw_low[..., 0:1, :]]
    for i in range(1, chunk_size):
        row_i = raw_low[..., i : i + 1, :i]
        prev_sub = torch.cat(inv_rows, dim=-2)[..., :i, :i]
        resolved_prefix = row_i + torch.matmul(row_i, prev_sub)
        inv_rows.append(F.pad(resolved_prefix, (0, chunk_size - i)))
    attn_inv = torch.cat(inv_rows, dim=-2) + torch.eye(chunk_size, dtype=torch.float32, device=dev)

    u_val = torch.matmul(attn_inv, v_b_c)
    w_cum = torch.matmul(attn_inv, k_b_c * g_c.exp().unsqueeze(-1))

    state = (
        torch.zeros((bsz, num_heads, k_dim, v_dim), dtype=torch.float32, device=dev)
        if initial_state is None
        else initial_state.to(device=dev, dtype=torch.float32)
    )
    causal_upper = torch.triu(torch.ones((chunk_size, chunk_size), dtype=torch.bool, device=dev), diagonal=1)
    chunk_outs: list[torch.Tensor] = []

    for c_i in range(num_chunks):
        q_i = q_c[:, :, c_i]
        k_i = k_c[:, :, c_i]
        u_i = u_val[:, :, c_i]
        w_i = w_cum[:, :, c_i]
        g_i = g_c[:, :, c_i]
        intra = (torch.matmul(q_i, k_i.transpose(-1, -2)) * decay_mask[:, :, c_i]).masked_fill(causal_upper, 0.0)
        v_new = u_i - torch.matmul(w_i, state)
        inter = torch.matmul(q_i * g_i.unsqueeze(-1).exp(), state)
        chunk_outs.append(inter + torch.matmul(intra, v_new))
        g_end = g_i[:, :, -1:]
        k_decayed = k_i * (g_end - g_i).exp().unsqueeze(-1)
        state = state * g_end.unsqueeze(-1).exp() + torch.matmul(k_decayed.transpose(-1, -2), v_new)

    out_all = torch.cat(chunk_outs, dim=2)[:, :, :seq_len, :]
    out_bhld = out_all.transpose(1, 2).contiguous().to(orig_dtype)
    return out_bhld, (state if output_final_state else None)


def recurrent_gated_delta_step_ref(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    *,
    output_final_state: bool = True,
    use_qk_l2norm: bool = True,
    active_mask_2d: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Stepwise recurrent `GatedDeltaNet` update (`[B, L, H_v, D]`, zero-loop fast path when `L == 1`)."""
    orig_dtype = query.dtype
    bsz, seq_len, num_heads, k_dim = key.shape
    v_dim = int(value.shape[-1])
    dev = query.device

    if use_qk_l2norm:
        query = gdn_l2norm(query, dim=-1, eps=1e-6)
        key = gdn_l2norm(key, dim=-1, eps=1e-6)

    q_f = query.transpose(1, 2).to(torch.float32) * (k_dim**-0.5)
    k_f = key.transpose(1, 2).to(torch.float32)
    v_f = value.transpose(1, 2).to(torch.float32)
    beta_f = beta.transpose(1, 2).to(torch.float32)
    g_f = g.transpose(1, 2).to(torch.float32)

    if active_mask_2d is not None:
        m_3d = active_mask_2d.to(device=dev, dtype=torch.bool).unsqueeze(1)
        m_4d = m_3d.unsqueeze(-1)
        q_f = torch.where(m_4d, q_f, torch.zeros_like(q_f))
        k_f = torch.where(m_4d, k_f, torch.zeros_like(k_f))
        v_f = torch.where(m_4d, v_f, torch.zeros_like(v_f))
        beta_f = torch.where(m_3d, beta_f, torch.zeros_like(beta_f))
        g_f = torch.where(m_3d, g_f, torch.zeros_like(g_f))

    state = (
        torch.zeros((bsz, num_heads, k_dim, v_dim), dtype=torch.float32, device=dev)
        if initial_state is None
        else initial_state.to(device=dev, dtype=torch.float32)
    )

    if seq_len == 1:
        q_t = q_f[:, :, 0]
        k_t = k_f[:, :, 0]
        v_t = v_f[:, :, 0]
        decay = g_f[:, :, 0].exp().unsqueeze(-1).unsqueeze(-1)
        b_t = beta_f[:, :, 0].unsqueeze(-1)
        state = state * decay
        kv_mem = (state * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - kv_mem) * b_t
        state = state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        out_t = (state * q_t.unsqueeze(-1)).sum(dim=-2)
        out = out_t.unsqueeze(1).to(orig_dtype)
        return out, (state if output_final_state else None)

    outs: list[torch.Tensor] = []
    for t in range(seq_len):
        q_t = q_f[:, :, t]
        k_t = k_f[:, :, t]
        v_t = v_f[:, :, t]
        decay = g_f[:, :, t].exp().unsqueeze(-1).unsqueeze(-1)
        b_t = beta_f[:, :, t].unsqueeze(-1)
        state = state * decay
        kv_mem = (state * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - kv_mem) * b_t
        state = state + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        outs.append((state * q_t.unsqueeze(-1)).sum(dim=-2))
    out_all = torch.stack(outs, dim=1).to(orig_dtype)
    return out_all, (state if output_final_state else None)


def _get_triton_kernels() -> dict[str, Any] | None:
    if _COMPILED_TRITON_KERNELS:
        return _COMPILED_TRITON_KERNELS
    if not torch.cuda.is_available():
        return None
    try:
        import triton
        import triton.language as tl
    except Exception:
        return None

    @triton.jit
    def _conv1d_k4_step_inplace_kernel(
        x_ptr,
        state_ptr,
        w_ptr,
        bias_ptr,
        out_ptr,
        channels,
        total_bc,
        HAS_BIAS: tl.constexpr,
        APPLY_SILU: tl.constexpr,
        BLOCK_C: tl.constexpr,
    ):
        pid = tl.program_id(0)
        offs = pid * BLOCK_C + tl.arange(0, BLOCK_C)
        mask = offs < total_bc
        c_idx = offs % channels

        st_base = state_ptr + offs * 3
        s0 = tl.load(st_base + 0, mask=mask, other=0.0).to(tl.float32)
        s1 = tl.load(st_base + 1, mask=mask, other=0.0).to(tl.float32)
        s2 = tl.load(st_base + 2, mask=mask, other=0.0).to(tl.float32)
        x0_raw = tl.load(x_ptr + offs, mask=mask, other=0.0)
        x0 = x0_raw.to(tl.float32)

        w_base = w_ptr + c_idx * 4
        w0 = tl.load(w_base + 0, mask=mask, other=0.0).to(tl.float32)
        w1 = tl.load(w_base + 1, mask=mask, other=0.0).to(tl.float32)
        w2 = tl.load(w_base + 2, mask=mask, other=0.0).to(tl.float32)
        w3 = tl.load(w_base + 3, mask=mask, other=0.0).to(tl.float32)

        acc = s0 * w0 + s1 * w1 + s2 * w2 + x0 * w3
        if HAS_BIAS:
            b_val = tl.load(bias_ptr + c_idx, mask=mask, other=0.0).to(tl.float32)
            acc = acc + b_val
        if APPLY_SILU:
            acc = acc * (1.0 / (1.0 + tl.exp(-acc)))

        st_ty = state_ptr.dtype.element_ty
        tl.store(st_base + 0, s1.to(st_ty), mask=mask)
        tl.store(st_base + 1, s2.to(st_ty), mask=mask)
        tl.store(st_base + 2, x0.to(st_ty), mask=mask)
        tl.store(out_ptr + offs, acc.to(out_ptr.dtype.element_ty), mask=mask)

    @triton.jit
    def _gdn_step_inplace_kernel(
        q_ptr,
        k_ptr,
        v_ptr,
        g_ptr,
        beta_ptr,
        state_ptr,
        out_ptr,
        num_heads,
        k_dim,
        v_dim,
        USE_L2NORM: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        offs_k = tl.arange(0, BLOCK_K)
        mask_k = offs_k < k_dim

        qk_base = pid_bh * k_dim
        q_vec = tl.load(q_ptr + qk_base + offs_k, mask=mask_k, other=0.0).to(tl.float32)
        k_vec = tl.load(k_ptr + qk_base + offs_k, mask=mask_k, other=0.0).to(tl.float32)

        if USE_L2NORM:
            q_inv = tl.rsqrt(tl.sum(q_vec * q_vec, axis=0) + 1e-6)
            k_inv = tl.rsqrt(tl.sum(k_vec * k_vec, axis=0) + 1e-6)
            q_vec = q_vec * q_inv
            k_vec = k_vec * k_inv

        scale = 1.0 / tl.sqrt(k_dim.to(tl.float32))
        q_vec = q_vec * scale

        g_val = tl.load(g_ptr + pid_bh).to(tl.float32)
        decay = tl.exp(g_val)
        beta_val = tl.load(beta_ptr + pid_bh).to(tl.float32)

        st_bh_base = state_ptr + pid_bh * k_dim * v_dim
        v_bh_base = pid_bh * v_dim

        for v_start in range(0, v_dim, BLOCK_V):
            offs_v = v_start + tl.arange(0, BLOCK_V)
            mask_v = offs_v < v_dim
            mask_kv = mask_k[:, None] & mask_v[None, :]

            st_ptrs = st_bh_base + offs_k[:, None] * v_dim + offs_v[None, :]
            s_tile = tl.load(st_ptrs, mask=mask_kv, other=0.0).to(tl.float32)
            v_tile = tl.load(v_ptr + v_bh_base + offs_v, mask=mask_v, other=0.0).to(tl.float32)

            s_tile = s_tile * decay
            kv_mem = tl.sum(s_tile * k_vec[:, None], axis=0)
            delta = (v_tile - kv_mem) * beta_val
            s_new = s_tile + k_vec[:, None] * delta[None, :]
            tl.store(st_ptrs, s_new.to(state_ptr.dtype.element_ty), mask=mask_kv)

            o_tile = tl.sum(s_new * q_vec[:, None], axis=0)
            tl.store(out_ptr + v_bh_base + offs_v, o_tile.to(out_ptr.dtype.element_ty), mask=mask_v)

    @triton.jit
    def _gdn_inter_chunk_scan_kernel(
        q_ptr,
        k_ptr,
        u_ptr,
        w_ptr,
        g_ptr,
        init_state_ptr,
        final_state_ptr,
        v_new_ptr,
        inter_ptr,
        num_chunks,
        k_dim,
        v_dim,
        HAS_INIT: tl.constexpr,
        SAVE_FINAL: tl.constexpr,
        CHUNK_SIZE: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BLOCK_V: tl.constexpr,
    ):
        pid_bh = tl.program_id(0)
        pid_v = tl.program_id(1)

        offs_c = tl.arange(0, CHUNK_SIZE)
        offs_k = tl.arange(0, BLOCK_K)
        offs_v = pid_v * BLOCK_V + tl.arange(0, BLOCK_V)
        mask_k = offs_k < k_dim
        mask_v = offs_v < v_dim
        mask_kv = mask_k[:, None] & mask_v[None, :]

        if HAS_INIT:
            st_in_ptrs = init_state_ptr + pid_bh * k_dim * v_dim + offs_k[:, None] * v_dim + offs_v[None, :]
            state = tl.load(st_in_ptrs, mask=mask_kv, other=0.0).to(tl.float32)
        else:
            state = tl.zeros((BLOCK_K, BLOCK_V), dtype=tl.float32)

        bh_ck_stride = num_chunks * CHUNK_SIZE * k_dim
        bh_cv_stride = num_chunks * CHUNK_SIZE * v_dim
        bh_cg_stride = num_chunks * CHUNK_SIZE

        for c_i in tl.range(0, num_chunks, num_stages=1):
            ck_base = pid_bh * bh_ck_stride + c_i * CHUNK_SIZE * k_dim
            cv_base = pid_bh * bh_cv_stride + c_i * CHUNK_SIZE * v_dim
            cg_base = pid_bh * bh_cg_stride + c_i * CHUNK_SIZE

            g_i = tl.load(g_ptr + cg_base + offs_c).to(tl.float32)
            g_end = tl.load(g_ptr + cg_base + CHUNK_SIZE - 1).to(tl.float32)

            w_i = tl.load(w_ptr + ck_base + offs_c[:, None] * k_dim + offs_k[None, :], mask=mask_k[None, :], other=0.0).to(tl.float32)
            u_i = tl.load(u_ptr + cv_base + offs_c[:, None] * v_dim + offs_v[None, :], mask=mask_v[None, :], other=0.0).to(tl.float32)
            v_new = u_i - tl.dot(w_i, state, input_precision="ieee")
            tl.store(v_new_ptr + cv_base + offs_c[:, None] * v_dim + offs_v[None, :], v_new, mask=mask_v[None, :])

            q_i = tl.load(q_ptr + ck_base + offs_c[:, None] * k_dim + offs_k[None, :], mask=mask_k[None, :], other=0.0).to(tl.float32)
            q_dec = q_i * tl.exp(g_i)[:, None]
            inter = tl.dot(q_dec, state, input_precision="ieee")
            tl.store(inter_ptr + cv_base + offs_c[:, None] * v_dim + offs_v[None, :], inter, mask=mask_v[None, :])

            k_i = tl.load(k_ptr + ck_base + offs_c[:, None] * k_dim + offs_k[None, :], mask=mask_k[None, :], other=0.0).to(tl.float32)
            k_dec = k_i * tl.exp(g_end - g_i)[:, None]
            state = state * tl.exp(g_end) + tl.dot(tl.trans(k_dec), v_new, input_precision="ieee")

        if SAVE_FINAL:
            st_out_ptrs = final_state_ptr + pid_bh * k_dim * v_dim + offs_k[:, None] * v_dim + offs_v[None, :]
            tl.store(st_out_ptrs, state.to(final_state_ptr.dtype.element_ty), mask=mask_kv)

    _COMPILED_TRITON_KERNELS.update(
        {
            "triton": triton,
            "conv1d_k4_step": _conv1d_k4_step_inplace_kernel,
            "gdn_step": _gdn_step_inplace_kernel,
            "inter_chunk": _gdn_inter_chunk_scan_kernel,
        }
    )
    return _COMPILED_TRITON_KERNELS


def _invert_unit_lower_tri_pow2(raw_low: torch.Tensor) -> torch.Tensor:
    """Compute `(I - raw_low)^{-1}` for strictly lower-triangular `raw_low: [..., 64, 64]` in 5 batched GEMMs."""
    n = int(raw_low.shape[-1])
    lead = raw_low.shape[:-2]
    eye = torch.eye(n, dtype=raw_low.dtype, device=raw_low.device)
    cur_b = 2
    num_b = n // cur_b
    blocks_4d = raw_low.view(*lead, num_b, cur_b, num_b, cur_b)
    inv_diag = eye[:cur_b, :cur_b] + torch.diagonal(blocks_4d, dim1=-4, dim2=-2).movedim(-1, -3)

    while cur_b < n:
        half_nb = num_b // 2
        pair = inv_diag.view(*lead, half_nb, 2, cur_b, cur_b)
        a0 = pair[..., 0, :, :]
        a1 = pair[..., 1, :, :]
        sub_full = raw_low.view(*lead, half_nb, 2 * cur_b, half_nb, 2 * cur_b)
        diag_2b = torch.diagonal(sub_full, dim1=-4, dim2=-2).movedim(-1, -3)
        n10 = diag_2b[..., cur_b:, :cur_b]
        bl = torch.matmul(a1, torch.matmul(n10, a0))
        z01 = torch.zeros_like(a0)
        top = torch.cat([a0, z01], dim=-1)
        bot = torch.cat([bl, a1], dim=-1)
        inv_diag = torch.cat([top, bot], dim=-2)
        cur_b *= 2
        num_b = half_nb

    return inv_diag.squeeze(-3)


def causal_conv1d_step_accel(
    mixed_qkv_bcl: torch.Tensor,
    conv_state: torch.Tensor,
    conv_weight: torch.Tensor,
    conv_bias: torch.Tensor | None = None,
    *,
    apply_silu: bool = True,
    inplace_state: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """CUDA/Triton single-step (`L = 1`) causal `conv1d` update (with optional in-place `conv_state` update)."""
    bsz, channels, seq_len = mixed_qkv_bcl.shape
    w_2d = conv_weight.squeeze(1) if conv_weight.ndim == 3 else conv_weight
    tk = _get_triton_kernels() if (mixed_qkv_bcl.is_cuda and not torch.is_grad_enabled()) else None
    if tk is not None and seq_len == 1 and int(w_2d.shape[-1]) == 4 and int(conv_state.shape[-1]) == 3 and channels > 0:
        triton_mod = tk["triton"]
        st_buf = conv_state if (inplace_state and conv_state.is_contiguous()) else conv_state.contiguous().clone()
        x_flat = mixed_qkv_bcl.squeeze(-1).contiguous()
        w_c = w_2d.contiguous()
        out = torch.empty_like(mixed_qkv_bcl)
        has_b = isinstance(conv_bias, torch.Tensor)
        b_ptr = conv_bias.contiguous() if has_b else w_c
        total_bc = bsz * channels
        block_c = 256
        grid = (triton_mod.cdiv(total_bc, block_c),)
        tk["conv1d_k4_step"][grid](
            x_flat, st_buf, w_c, b_ptr, out.squeeze(-1),
            channels, total_bc, HAS_BIAS=has_b, APPLY_SILU=apply_silu, BLOCK_C=block_c,
        )
        if inplace_state and st_buf is not conv_state:
            conv_state.copy_(st_buf)
            return out, conv_state
        return out, st_buf

    out_ref, next_st = causal_conv1d_step_ref(
        mixed_qkv_bcl, conv_state, conv_weight, conv_bias, apply_silu=apply_silu
    )
    if inplace_state:
        conv_state.copy_(next_st)
        return out_ref, conv_state
    return out_ref, next_st


def recurrent_gated_delta_step_accel(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor | None = None,
    *,
    output_final_state: bool = True,
    use_qk_l2norm: bool = True,
    active_mask_2d: torch.Tensor | None = None,
    inplace_state: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Triton fused single-step (`L = 1`) recurrent `GatedDeltaNet` update (CUDA-Graph capturable)."""
    bsz, seq_len, num_heads, k_dim = key.shape
    v_dim = int(value.shape[-1])
    tk = _get_triton_kernels() if (query.is_cuda and not torch.is_grad_enabled()) else None
    if (
        tk is not None
        and seq_len == 1
        and active_mask_2d is None
        and num_heads > 0
        and k_dim <= 256
        and v_dim <= 256
    ):
        triton_mod = tk["triton"]
        if initial_state is None:
            st_buf = torch.zeros((bsz, num_heads, k_dim, v_dim), dtype=torch.float32, device=query.device)
        elif inplace_state and initial_state.dtype == torch.float32 and initial_state.is_contiguous():
            st_buf = initial_state
        else:
            st_buf = initial_state.to(device=query.device, dtype=torch.float32).contiguous().clone()

        q_c = query[:, 0].contiguous()
        k_c = key[:, 0].contiguous()
        v_c = value[:, 0].contiguous()
        g_c = g[:, 0].to(torch.float32).contiguous()
        b_c = beta[:, 0].to(torch.float32).contiguous()
        out = torch.empty((bsz, 1, num_heads, v_dim), dtype=query.dtype, device=query.device)

        block_k = max(16, triton_mod.next_power_of_2(k_dim))
        block_v = min(32, max(16, triton_mod.next_power_of_2(v_dim)))
        grid = (bsz * num_heads,)
        tk["gdn_step"][grid](
            q_c, k_c, v_c, g_c, b_c, st_buf, out[:, 0],
            num_heads, k_dim, v_dim,
            USE_L2NORM=use_qk_l2norm, BLOCK_K=block_k, BLOCK_V=block_v,
        )
        if inplace_state and initial_state is not None and st_buf is not initial_state:
            initial_state.copy_(st_buf)
            st_buf = initial_state
        return out, (st_buf if output_final_state else None)

    out_r, st_r = recurrent_gated_delta_step_ref(
        query, key, value, g, beta, initial_state,
        output_final_state=output_final_state, use_qk_l2norm=use_qk_l2norm, active_mask_2d=active_mask_2d,
    )
    if inplace_state and initial_state is not None and st_r is not None:
        initial_state.copy_(st_r)
        return out_r, initial_state
    return out_r, st_r


def chunk_gated_delta_rule_accel(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    chunk_size: int = 64,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = True,
    use_qk_l2norm: bool = True,
    active_mask_2d: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Tensor-Core WY chunked prefill + Triton SRAM inter-chunk state scan (`chunk_size = 64`)."""
    orig_dtype = query.dtype
    bsz, seq_len, num_heads, k_dim = key.shape
    v_dim = int(value.shape[-1])
    dev = query.device

    if seq_len == 0 or num_heads == 0 or not query.is_cuda or torch.is_grad_enabled() or chunk_size != 64 or k_dim > 256:
        return chunk_gated_delta_rule_ref(
            query, key, value, g, beta,
            chunk_size=chunk_size, initial_state=initial_state,
            output_final_state=output_final_state, use_qk_l2norm=use_qk_l2norm, active_mask_2d=active_mask_2d,
        )

    tk = _get_triton_kernels()
    if tk is None:
        return chunk_gated_delta_rule_ref(
            query, key, value, g, beta,
            chunk_size=chunk_size, initial_state=initial_state,
            output_final_state=output_final_state, use_qk_l2norm=use_qk_l2norm, active_mask_2d=active_mask_2d,
        )

    if use_qk_l2norm:
        query = gdn_l2norm(query, dim=-1, eps=1e-6)
        key = gdn_l2norm(key, dim=-1, eps=1e-6)

    q_f, k_f, v_f, beta_f, g_f = (
        x.transpose(1, 2).contiguous().to(torch.float32) for x in (query, key, value, beta, g)
    )
    if active_mask_2d is not None:
        m_3d = active_mask_2d.to(device=dev, dtype=torch.bool).unsqueeze(1)
        m_4d = m_3d.unsqueeze(-1)
        q_f = torch.where(m_4d, q_f, torch.zeros_like(q_f))
        k_f = torch.where(m_4d, k_f, torch.zeros_like(k_f))
        v_f = torch.where(m_4d, v_f, torch.zeros_like(v_f))
        beta_f = torch.where(m_3d, beta_f, torch.zeros_like(beta_f))
        g_f = torch.where(m_3d, g_f, torch.zeros_like(g_f))

    pad_size = (chunk_size - seq_len % chunk_size) % chunk_size
    if pad_size > 0:
        q_f = F.pad(q_f, (0, 0, 0, pad_size))
        k_f = F.pad(k_f, (0, 0, 0, pad_size))
        v_f = F.pad(v_f, (0, 0, 0, pad_size))
        beta_f = F.pad(beta_f, (0, pad_size))
        g_f = F.pad(g_f, (0, pad_size))

    total_len = seq_len + pad_size
    num_chunks = total_len // chunk_size
    q_f = q_f * (k_dim**-0.5)
    v_beta = v_f * beta_f.unsqueeze(-1)
    k_beta = k_f * beta_f.unsqueeze(-1)

    q_c = q_f.reshape(bsz, num_heads, num_chunks, chunk_size, k_dim).contiguous()
    k_c = k_f.reshape(bsz, num_heads, num_chunks, chunk_size, k_dim).contiguous()
    v_b_c = v_beta.reshape(bsz, num_heads, num_chunks, chunk_size, v_dim)
    k_b_c = k_beta.reshape(bsz, num_heads, num_chunks, chunk_size, k_dim)
    g_c = g_f.reshape(bsz, num_heads, num_chunks, chunk_size).cumsum(dim=-1).contiguous()

    strict_upper = torch.triu(torch.ones((chunk_size, chunk_size), dtype=torch.bool, device=dev), diagonal=0)
    decay_mask = (g_c.unsqueeze(-1) - g_c.unsqueeze(-2)).tril().exp().tril()
    raw_low = -((k_b_c @ k_c.transpose(-1, -2)) * decay_mask).masked_fill(strict_upper, 0.0)
    attn_inv = _invert_unit_lower_tri_pow2(raw_low)

    u_val = torch.matmul(attn_inv, v_b_c).contiguous()
    w_cum = torch.matmul(attn_inv, k_b_c * g_c.exp().unsqueeze(-1)).contiguous()

    triton_mod = tk["triton"]
    block_k = max(64, triton_mod.next_power_of_2(k_dim))
    block_v = min(32, max(16, triton_mod.next_power_of_2(v_dim)))
    v_new_all = torch.empty((bsz, num_heads, num_chunks, chunk_size, v_dim), dtype=torch.float32, device=dev)
    inter_all = torch.empty((bsz, num_heads, num_chunks, chunk_size, v_dim), dtype=torch.float32, device=dev)
    final_st = (
        torch.empty((bsz, num_heads, k_dim, v_dim), dtype=torch.float32, device=dev)
        if output_final_state
        else torch.empty(1, dtype=torch.float32, device=dev)
    )
    has_init = initial_state is not None
    init_st_c = initial_state.to(device=dev, dtype=torch.float32).contiguous() if has_init else final_st

    grid = (bsz * num_heads, triton_mod.cdiv(v_dim, block_v))
    tk["inter_chunk"][grid](
        q_c, k_c, u_val, w_cum, g_c, init_st_c, final_st, v_new_all, inter_all,
        num_chunks, k_dim, v_dim,
        HAS_INIT=has_init, SAVE_FINAL=output_final_state,
        CHUNK_SIZE=chunk_size, BLOCK_K=block_k, BLOCK_V=block_v,
        num_warps=4, num_stages=1,
    )

    causal_upper = torch.triu(torch.ones((chunk_size, chunk_size), dtype=torch.bool, device=dev), diagonal=1)
    intra = (torch.matmul(q_c, k_c.transpose(-1, -2)) * decay_mask).masked_fill(causal_upper, 0.0)
    out_all = (inter_all + torch.matmul(intra, v_new_all)).reshape(bsz, num_heads, total_len, v_dim)[:, :, :seq_len, :]
    out_bhld = out_all.transpose(1, 2).contiguous().to(orig_dtype)
    return out_bhld, (final_st if output_final_state else None)


def is_triton_gdn_available() -> bool:
    """Return True iff CUDA + Triton GDN kernels are importable and compiled."""
    return _get_triton_kernels() is not None


__all__ = [
    "causal_conv1d_prefill_ref",
    "causal_conv1d_step_accel",
    "causal_conv1d_step_ref",
    "chunk_gated_delta_rule_accel",
    "chunk_gated_delta_rule_ref",
    "compute_gdn_gates",
    "gdn_l2norm",
    "is_triton_gdn_available",
    "recurrent_gated_delta_step_accel",
    "recurrent_gated_delta_step_ref",
    "rms_norm_gated",
    "rms_norm_zero_centered",
]
