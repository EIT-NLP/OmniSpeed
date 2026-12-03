# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""L0 Unified-Boundary KIVI KV-4bit `*_ref` & lazy-`triton` `*_accel` kernels (`ring_flush` + GQA Split-K FlashDecoding).

Layer L0 (`omnispeed._kernels`): STRICTLY ZERO `omnispeed.*` imports!
Depends ONLY on Python standard library, `torch`, and function-local lazy `triton` imports.
Uses local structural `Protocol` typing (`_KV4BufferLike`) for duck-typed `KV4LayerBuffer` access
so L0 stays completely decoupled from L1 `omnispeed.core`.

Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0); KIVI asymmetric grouping
inspired by KIVI (ICML 2024, Liu et al., arXiv:2402.02750).
"""

from __future__ import annotations

from typing import Any, Protocol

import torch

_COMPILED_KV4_KERNELS: dict[str, Any] = {}


class _KV4SpecLike(Protocol):
    @property
    def group_size(self) -> int: ...

    @property
    def residual_length(self) -> int: ...


class _KV4BufferLike(Protocol):
    spec: _KV4SpecLike
    k_pack: torch.Tensor
    k_scale: torch.Tensor
    k_zp: torch.Tensor
    v_pack: torch.Tensor
    v_scale: torch.Tensor
    v_zp: torch.Tensor
    k_res_ring: torch.Tensor
    v_res_ring: torch.Tensor
    seqused_k: torch.Tensor

    @property
    def batch_size(self) -> int: ...

    @property
    def num_kv_heads(self) -> int: ...

    @property
    def head_dim(self) -> int: ...

    @property
    def max_groups(self) -> int: ...

    @property
    def dtype(self) -> torch.dtype: ...

    @property
    def device(self) -> torch.device: ...


def kv4_packed_groups_int(seq_len: int, group_size: int, residual_length: int) -> int:
    """Closed-form host packed-group count for a scalar sequence length `seq_len`."""
    if seq_len < residual_length:
        return 0
    return (seq_len - residual_length) // group_size + 1


def kv4_packed_groups_tensor(seq_lens: torch.Tensor, group_size: int, residual_length: int) -> torch.Tensor:
    """Closed-form device packed-group count `[B]` from `seqused_k` with zero host sync."""
    return torch.where(
        seq_lens >= residual_length,
        torch.div(seq_lens - residual_length, group_size, rounding_mode="floor") + 1,
        torch.zeros_like(seq_lens),
    )


def pack_k_groups_ref(k_grp: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Asymmetric 4-bit per-channel quantization of Key groups `[..., G, D]` -> `(pack [..., G//2, D], scale [..., D], zp [..., D])`."""
    kf = k_grp.to(torch.float32)
    k_min = kf.amin(dim=-2)
    k_max = kf.amax(dim=-2)
    k_scale = ((k_max - k_min) / 15.0).clamp(min=1e-6).to(torch.float16)
    k_zp = k_min.to(torch.float16)
    q = torch.floor((kf - k_zp.to(torch.float32).unsqueeze(-2)) / k_scale.to(torch.float32).unsqueeze(-2) + 0.5)
    q_u8 = q.clamp(0.0, 15.0).to(torch.uint8)
    packed = (q_u8[..., 0::2, :] & 0x0F) | ((q_u8[..., 1::2, :] & 0x0F) << 4)
    return packed.contiguous(), k_scale.contiguous(), k_zp.contiguous()


def pack_v_groups_ref(v_grp: torch.Tensor, group_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Asymmetric 4-bit per-token quantization of Value groups `[..., G, D]` -> `(pack [..., G, D//2], scale [..., G, D//G], zp [..., G, D//G])`."""
    *lead, g_t, head_dim = v_grp.shape
    if head_dim % group_size != 0:
        raise ValueError(f"KV-4bit head_dim ({head_dim}) must be divisible by group_size ({group_size}).")
    d_groups = head_dim // group_size
    vf = v_grp.to(torch.float32).view(*lead, g_t, d_groups, group_size)
    v_min = vf.amin(dim=-1)
    v_max = vf.amax(dim=-1)
    v_scale = ((v_max - v_min) / 15.0).clamp(min=1e-6).to(torch.float16)
    v_zp = v_min.to(torch.float16)
    q = torch.floor((vf - v_zp.to(torch.float32).unsqueeze(-1)) / v_scale.to(torch.float32).unsqueeze(-1) + 0.5)
    q_u8 = q.clamp(0.0, 15.0).to(torch.uint8).view(*lead, g_t, head_dim)
    packed = (q_u8[..., 0::2] & 0x0F) | ((q_u8[..., 1::2] & 0x0F) << 4)
    return packed.contiguous(), v_scale.contiguous(), v_zp.contiguous()


def unpack_k_groups_ref(k_pack: torch.Tensor, k_scale: torch.Tensor, k_zp: torch.Tensor, out_dtype: torch.dtype) -> torch.Tensor:
    """Dequantize Key groups `[..., G//2, D]` -> `[..., G, D]`."""
    low = (k_pack & 0x0F).to(torch.float32)
    high = ((k_pack >> 4) & 0x0F).to(torch.float32)
    q = torch.stack([low, high], dim=-2).reshape(*k_pack.shape[:-2], k_pack.shape[-2] * 2, k_pack.shape[-1])
    out = q * k_scale.to(torch.float32).unsqueeze(-2) + k_zp.to(torch.float32).unsqueeze(-2)
    return out.to(out_dtype)


def unpack_v_groups_ref(
    v_pack: torch.Tensor, v_scale: torch.Tensor, v_zp: torch.Tensor, group_size: int, out_dtype: torch.dtype
) -> torch.Tensor:
    """Dequantize Value groups `[..., G, D//2]` -> `[..., G, D]`."""
    low = (v_pack & 0x0F).to(torch.float32)
    high = ((v_pack >> 4) & 0x0F).to(torch.float32)
    *lead, g_t, half_d = v_pack.shape
    head_dim = half_d * 2
    d_groups = head_dim // group_size
    q = torch.stack([low, high], dim=-1).reshape(*lead, g_t, d_groups, group_size)
    out = q * v_scale.to(torch.float32).unsqueeze(-1) + v_zp.to(torch.float32).unsqueeze(-1)
    return out.reshape(*lead, g_t, head_dim).to(out_dtype)


def kv4_ring_flush_ref(
    buf: _KV4BufferLike,
    k_new_bhsd: torch.Tensor,
    v_new_bhsd: torch.Tensor,
) -> None:
    """Zero-sync pure-PyTorch Write-Ring + Predicated Micro-Flush matching Triton `_kv4_micro_flush_kernel` bit-for-bit."""
    bsz, h_kv, _, head_dim = k_new_bhsd.shape
    dev = buf.device
    g = buf.spec.group_size
    r = buf.spec.residual_length
    d_groups = head_dim // g

    l_prev = buf.seqused_k.to(torch.int64)  # [B]
    slot = (l_prev % r).view(bsz, 1, 1, 1).expand(bsz, 1, h_kv, head_dim)
    k_step = k_new_bhsd.to(device=dev, dtype=buf.dtype).transpose(1, 2)  # [B, 1, H_kv, D]
    v_step = v_new_bhsd.to(device=dev, dtype=buf.dtype).transpose(1, 2)
    buf.k_res_ring.scatter_(1, slot, k_step)
    buf.v_res_ring.scatter_(1, slot, v_step)

    buf.seqused_k.add_(1)
    l_now = buf.seqused_k.to(torch.int64)  # [B]
    g_idx_raw = torch.div((l_now - r).clamp(min=0), g, rounding_mode="floor")
    do_flush = (l_now >= r) & ((l_now % g) == 0) & (g_idx_raw < buf.max_groups)  # [B] bool
    g_idx = g_idx_raw.clamp(max=max(0, buf.max_groups - 1))  # [B]

    t_offs = torch.arange(g, device=dev, dtype=torch.int64)[None, :]  # [1, G]
    ring_slots = (g_idx[:, None] * g + t_offs) % r  # [B, G]
    idx_ring = ring_slots[:, :, None, None].expand(bsz, g, h_kv, head_dim)
    k_grp = torch.gather(buf.k_res_ring, 1, idx_ring).transpose(1, 2)  # [B, H_kv, G, D]
    v_grp = torch.gather(buf.v_res_ring, 1, idx_ring).transpose(1, 2)

    kp, ks, kz = pack_k_groups_ref(k_grp)     # [B, H_kv, G//2, D], [B, H_kv, D]
    vp, vs, vz = pack_v_groups_ref(v_grp, g)  # [B, H_kv, G, D//2], [B, H_kv, G, D//G]

    g_col = g_idx.view(bsz, 1, 1)
    old_kp = torch.gather(buf.k_pack, 2, g_col[:, :, :, None, None].expand(bsz, h_kv, 1, g // 2, head_dim)).squeeze(2)
    old_ks = torch.gather(buf.k_scale, 2, g_col[:, :, :, None].expand(bsz, h_kv, 1, head_dim)).squeeze(2)
    old_kz = torch.gather(buf.k_zp, 2, g_col[:, :, :, None].expand(bsz, h_kv, 1, head_dim)).squeeze(2)
    old_vp = torch.gather(buf.v_pack, 2, g_col[:, :, :, None, None].expand(bsz, h_kv, 1, g, head_dim // 2)).squeeze(2)
    old_vs = torch.gather(buf.v_scale, 2, g_col[:, :, :, None, None].expand(bsz, h_kv, 1, g, d_groups)).squeeze(2)
    old_vz = torch.gather(buf.v_zp, 2, g_col[:, :, :, None, None].expand(bsz, h_kv, 1, g, d_groups)).squeeze(2)

    m4 = do_flush.view(bsz, 1, 1, 1)
    m3 = do_flush.view(bsz, 1, 1)
    buf.k_pack.scatter_(2, g_col[:, :, :, None, None].expand(bsz, h_kv, 1, g // 2, head_dim), torch.where(m4, kp, old_kp).unsqueeze(2))
    buf.k_scale.scatter_(2, g_col[:, :, :, None].expand(bsz, h_kv, 1, head_dim), torch.where(m3, ks, old_ks).unsqueeze(2))
    buf.k_zp.scatter_(2, g_col[:, :, :, None].expand(bsz, h_kv, 1, head_dim), torch.where(m3, kz, old_kz).unsqueeze(2))
    buf.v_pack.scatter_(2, g_col[:, :, :, None, None].expand(bsz, h_kv, 1, g, head_dim // 2), torch.where(m4, vp, old_vp).unsqueeze(2))
    buf.v_scale.scatter_(2, g_col[:, :, :, None, None].expand(bsz, h_kv, 1, g, d_groups), torch.where(m4, vs, old_vs).unsqueeze(2))
    buf.v_zp.scatter_(2, g_col[:, :, :, None, None].expand(bsz, h_kv, 1, g, d_groups), torch.where(m4, vz, old_vz).unsqueeze(2))


def dequant_kv4_layer_ref(
    buf: _KV4BufferLike,
    max_len: int,
    *,
    out_dtype: torch.dtype | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Dequantize `[0, L_b)` (packed + ring) into transient `[B, H_kv, max_len, D]` + `valid_mask [B, max_len]` (zero-sync)."""
    bsz, h_kv, head_dim = buf.batch_size, buf.num_kv_heads, buf.head_dim
    dev = buf.device
    dt = out_dtype or buf.dtype
    g = buf.spec.group_size
    r = buf.spec.residual_length
    if max_len <= 0:
        empty = torch.empty((bsz, h_kv, 0, head_dim), dtype=dt, device=dev)
        return empty, empty, torch.empty((bsz, 0), dtype=torch.bool, device=dev)

    l_vec = buf.seqused_k.to(torch.int64)  # [B]
    n_groups_vec = kv4_packed_groups_tensor(l_vec, g, r)  # [B]
    packed_tok_vec = n_groups_vec * g  # [B]
    max_ng = min(buf.max_groups, kv4_packed_groups_int(max_len, g, r))

    k_out = torch.zeros((bsz, h_kv, max_len, head_dim), dtype=dt, device=dev)
    v_out = torch.zeros((bsz, h_kv, max_len, head_dim), dtype=dt, device=dev)
    t_idx = torch.arange(max_len, device=dev, dtype=torch.int64)[None, :]  # [1, max_len]
    valid_2d = t_idx < l_vec[:, None]
    in_packed = t_idx < packed_tok_vec[:, None]

    ring_slot = (t_idx % r).expand(bsz, max_len)  # [B, max_len]
    ring_idx4 = ring_slot[:, :, None, None].expand(bsz, max_len, h_kv, head_dim)
    k_ring_all = torch.gather(buf.k_res_ring, 1, ring_idx4).transpose(1, 2).to(dt)  # [B, H_kv, max_len, D]
    v_ring_all = torch.gather(buf.v_res_ring, 1, ring_idx4).transpose(1, 2).to(dt)
    in_res_4d = (valid_2d & (~in_packed))[:, None, :, None]
    k_out = torch.where(in_res_4d, k_ring_all, k_out)
    v_out = torch.where(in_res_4d, v_ring_all, v_out)

    if max_ng > 0:
        pt_max = min(max_len, max_ng * g)
        kp_deq = unpack_k_groups_ref(
            buf.k_pack[:, :, :max_ng], buf.k_scale[:, :, :max_ng], buf.k_zp[:, :, :max_ng], dt
        ).reshape(bsz, h_kv, max_ng * g, head_dim)[:, :, :pt_max, :]
        vp_deq = unpack_v_groups_ref(
            buf.v_pack[:, :, :max_ng], buf.v_scale[:, :, :max_ng], buf.v_zp[:, :, :max_ng], g, dt
        ).reshape(bsz, h_kv, max_ng * g, head_dim)[:, :, :pt_max, :]
        in_p_4d = in_packed[:, :pt_max][:, None, :, None]
        k_out[:, :, :pt_max, :] = torch.where(in_p_4d, kp_deq, k_out[:, :, :pt_max, :])
        v_out[:, :, :pt_max, :] = torch.where(in_p_4d, vp_deq, v_out[:, :, :pt_max, :])

    return k_out, v_out, valid_2d


def kv4_decode_attn_ref(
    q_bhsd: torch.Tensor,
    buf: _KV4BufferLike,
    *,
    scaling: float,
    max_len: int,
) -> torch.Tensor:
    """Exact pure-PyTorch FP32-accumulated reference Decode attention over KV4 buffer (`[B, H_q, 1, D]`)."""
    _, h_q, _, _ = q_bhsd.shape
    h_kv = buf.num_kv_heads
    k_deq, v_deq, valid_2d = dequant_kv4_layer_ref(buf, max_len=max_len, out_dtype=torch.float32)
    if h_q != h_kv:
        rep = h_q // h_kv
        k_deq = k_deq.repeat_interleave(rep, dim=1)
        v_deq = v_deq.repeat_interleave(rep, dim=1)
    q_f = q_bhsd.to(torch.float32)
    scores = torch.matmul(q_f, k_deq.transpose(-2, -1)) * float(scaling)  # [B, H_q, 1, max_len]
    allow = valid_2d[:, None, None, :]
    scores = scores.masked_fill(~allow, float("-inf"))
    has_k = allow.any(dim=-1, keepdim=True)
    probs = torch.where(has_k, torch.softmax(torch.where(has_k, scores, 0.0), dim=-1), 0.0)
    return torch.matmul(probs, v_deq).to(q_bhsd.dtype)


def _get_triton_kv4_kernels() -> dict[str, Any] | None:
    if _COMPILED_KV4_KERNELS:
        return _COMPILED_KV4_KERNELS
    if not torch.cuda.is_available():
        return None
    try:
        import triton
        import triton.language as tl
    except Exception:
        return None

    @triton.jit
    def _kv4_write_ring_and_micro_flush_kernel(
        k_new_ptr,
        v_new_ptr,
        k_ring_ptr,
        v_ring_ptr,
        k_pack_ptr,
        k_scale_ptr,
        k_zp_ptr,
        v_pack_ptr,
        v_scale_ptr,
        v_zp_ptr,
        seqused_k_ptr,
        max_groups,
        H_KV: tl.constexpr,
        G: tl.constexpr,
        R: tl.constexpr,
        D: tl.constexpr,
        HALF_G: tl.constexpr,
        HALF_D: tl.constexpr,
        D_GROUPS: tl.constexpr,
    ):
        b = tl.program_id(0)
        h = tl.program_id(1)
        l_prev = tl.load(seqused_k_ptr + b)
        slot = l_prev % R

        d_offs = tl.arange(0, D)
        new_base = (b * H_KV + h) * D
        kn = tl.load(k_new_ptr + new_base + d_offs)
        vn = tl.load(v_new_ptr + new_base + d_offs)

        ring_w_base = ((b * R + slot) * H_KV + h) * D
        tl.store(k_ring_ptr + ring_w_base + d_offs, kn)
        tl.store(v_ring_ptr + ring_w_base + d_offs, vn)

        l_now = l_prev + 1
        should_flush = (l_now >= R) & ((l_now % G) == 0)
        if not should_flush:
            return
        g_idx = (l_now - R) // G
        if g_idx >= max_groups:
            return

        t_offs = tl.arange(0, G)
        r_slots = (g_idx * G + t_offs) % R  # [G]
        r_ptrs = ((b * R + r_slots[:, None]) * H_KV + h) * D + d_offs[None, :]
        k_loaded = tl.load(k_ring_ptr + r_ptrs)
        v_loaded = tl.load(v_ring_ptr + r_ptrs)
        is_new_slot = r_slots[:, None] == slot
        k_blk = tl.where(is_new_slot, kn[None, :], k_loaded).to(tl.float32)  # [G, D]
        v_blk = tl.where(is_new_slot, vn[None, :], v_loaded).to(tl.float32)  # [G, D]

        # 1. Key per-channel asymmetric 4-bit quantization along G:
        k_min = tl.min(k_blk, axis=0)
        k_max = tl.max(k_blk, axis=0)
        k_sc_f16 = tl.maximum(tl.div_rn(k_max - k_min, 15.0), 1e-6).to(tl.float16)
        k_zp_f16 = k_min.to(tl.float16)
        k_meta_base = ((b * H_KV + h) * max_groups + g_idx) * D
        tl.store(k_scale_ptr + k_meta_base + d_offs, k_sc_f16)
        tl.store(k_zp_ptr + k_meta_base + d_offs, k_zp_f16)

        k_sc_f32 = k_sc_f16.to(tl.float32)
        k_zp_f32 = k_zp_f16.to(tl.float32)
        hg_offs = tl.arange(0, HALF_G)
        even_slots = (g_idx * G + hg_offs * 2) % R
        odd_slots = (g_idx * G + hg_offs * 2 + 1) % R
        k_e_raw = tl.load(k_ring_ptr + ((b * R + even_slots[:, None]) * H_KV + h) * D + d_offs[None, :])
        k_o_raw = tl.load(k_ring_ptr + ((b * R + odd_slots[:, None]) * H_KV + h) * D + d_offs[None, :])
        k_e = tl.where(even_slots[:, None] == slot, kn[None, :], k_e_raw).to(tl.float32)
        k_o = tl.where(odd_slots[:, None] == slot, kn[None, :], k_o_raw).to(tl.float32)
        kq_e = tl.minimum(tl.maximum(tl.floor(tl.div_rn(k_e - k_zp_f32[None, :], k_sc_f32[None, :]) + 0.5), 0.0), 15.0).to(tl.uint8)
        kq_o = tl.minimum(tl.maximum(tl.floor(tl.div_rn(k_o - k_zp_f32[None, :], k_sc_f32[None, :]) + 0.5), 0.0), 15.0).to(tl.uint8)
        k_packed = (kq_e & 0x0F) | ((kq_o & 0x0F) << 4)
        k_pack_base = ((b * H_KV + h) * max_groups + g_idx) * HALF_G * D
        tl.store(k_pack_ptr + k_pack_base + hg_offs[:, None] * D + d_offs[None, :], k_packed)

        # 2. Value per-token asymmetric 4-bit quantization across D in chunks of G:
        v_meta_base = ((b * H_KV + h) * max_groups + g_idx) * G * D_GROUPS
        v_pack_base = ((b * H_KV + h) * max_groups + g_idx) * G * HALF_D
        v_blk_g = tl.reshape(v_blk, (G, D_GROUPS, G))
        v_min = tl.min(v_blk_g, axis=2)  # [G, D_GROUPS]
        v_max = tl.max(v_blk_g, axis=2)  # [G, D_GROUPS]
        v_sc_f16 = tl.maximum(tl.div_rn(v_max - v_min, 15.0), 1e-6).to(tl.float16)
        v_zp_f16 = v_min.to(tl.float16)
        dg_offs = tl.arange(0, D_GROUPS)
        tl.store(v_scale_ptr + v_meta_base + t_offs[:, None] * D_GROUPS + dg_offs[None, :], v_sc_f16)
        tl.store(v_zp_ptr + v_meta_base + t_offs[:, None] * D_GROUPS + dg_offs[None, :], v_zp_f16)

        hd_offs = tl.arange(0, HALF_D)
        v_sc_cols = tl.reshape(
            tl.broadcast_to(v_sc_f16.to(tl.float32)[:, :, None], (G, D_GROUPS, HALF_G)),
            (G, HALF_D),
        )
        v_zp_cols = tl.reshape(
            tl.broadcast_to(v_zp_f16.to(tl.float32)[:, :, None], (G, D_GROUPS, HALF_G)),
            (G, HALF_D),
        )

        v_e_raw = tl.load(v_ring_ptr + ((b * R + r_slots[:, None]) * H_KV + h) * D + (hd_offs * 2)[None, :])
        v_o_raw = tl.load(v_ring_ptr + ((b * R + r_slots[:, None]) * H_KV + h) * D + (hd_offs * 2 + 1)[None, :])
        vn_e = tl.load(v_new_ptr + new_base + hd_offs * 2)
        vn_o = tl.load(v_new_ptr + new_base + hd_offs * 2 + 1)
        v_e = tl.where(is_new_slot, vn_e[None, :], v_e_raw).to(tl.float32)
        v_o = tl.where(is_new_slot, vn_o[None, :], v_o_raw).to(tl.float32)
        vq_e = tl.minimum(tl.maximum(tl.floor(tl.div_rn(v_e - v_zp_cols, v_sc_cols) + 0.5), 0.0), 15.0).to(tl.uint8)
        vq_o = tl.minimum(tl.maximum(tl.floor(tl.div_rn(v_o - v_zp_cols, v_sc_cols) + 0.5), 0.0), 15.0).to(tl.uint8)
        v_packed = (vq_e & 0x0F) | ((vq_o & 0x0F) << 4)
        tl.store(v_pack_ptr + v_pack_base + t_offs[:, None] * HALF_D + hd_offs[None, :], v_packed)

    @triton.jit
    def _kv4_decode_attn_splitk_kernel(
        q_ptr,
        k_pack_ptr,
        k_scale_ptr,
        k_zp_ptr,
        v_pack_ptr,
        v_scale_ptr,
        v_zp_ptr,
        k_ring_ptr,
        v_ring_ptr,
        seqused_k_ptr,
        out_split_ptr,
        lse_split_ptr,
        scaling,
        max_groups,
        H_Q: tl.constexpr,
        H_KV: tl.constexpr,
        GQA_GROUP: tl.constexpr,
        BLOCK_GQA: tl.constexpr,
        G: tl.constexpr,
        R: tl.constexpr,
        D: tl.constexpr,
        HALF_G: tl.constexpr,
        HALF_D: tl.constexpr,
        D_GROUPS: tl.constexpr,
        SPLIT_K: tl.constexpr,
        BLOCK_R: tl.constexpr,
    ):
        b = tl.program_id(0)
        h_kv = tl.program_id(1)
        sk = tl.program_id(2)

        l_total = tl.load(seqused_k_ptr + b)
        n_groups = tl.minimum(tl.where(l_total >= R, (l_total - R) // G + 1, 0), max_groups)
        packed_tokens = n_groups * G
        res_len = l_total - packed_tokens

        g_start = (n_groups * sk) // SPLIT_K
        g_end = (n_groups * (sk + 1)) // SPLIT_K
        do_res = (sk == 0) & (res_len > 0)

        gqa_offs = tl.arange(0, BLOCK_GQA)
        gqa_mask = gqa_offs < GQA_GROUP
        d_offs = tl.arange(0, D)
        hd_offs = tl.arange(0, HALF_D)
        hg_offs = tl.arange(0, HALF_G)
        hd_dg = hd_offs // HALF_G

        if (g_start >= g_end) & (not do_res):
            q_head_ids = h_kv * GQA_GROUP + gqa_offs
            lse_off = (b * H_Q + q_head_ids) * SPLIT_K + sk
            tl.store(lse_split_ptr + lse_off, tl.full([BLOCK_GQA], -1e30, dtype=tl.float32), mask=gqa_mask)
            return

        q_head_ids = h_kv * GQA_GROUP + gqa_offs
        q_ptrs = q_ptr + (b * H_Q + q_head_ids[:, None]) * D + d_offs[None, :]
        q_tile = tl.load(q_ptrs, mask=gqa_mask[:, None], other=0.0).to(tl.float32) * scaling

        m_i = tl.full([BLOCK_GQA], -1e30, dtype=tl.float32)
        l_i = tl.zeros([BLOCK_GQA], dtype=tl.float32)
        acc_e = tl.zeros([BLOCK_GQA, HALF_D], dtype=tl.float32)
        acc_o = tl.zeros([BLOCK_GQA, HALF_D], dtype=tl.float32)

        bh_base = (b * H_KV + h_kv) * max_groups
        for g_idx in range(g_start, g_end):
            k_meta_off = (bh_base + g_idx) * D
            k_sc = tl.load(k_scale_ptr + k_meta_off + d_offs).to(tl.float32)
            k_zp = tl.load(k_zp_ptr + k_meta_off + d_offs).to(tl.float32)

            k_pack_off = (bh_base + g_idx) * HALF_G * D
            kp_u8 = tl.load(k_pack_ptr + k_pack_off + hg_offs[:, None] * D + d_offs[None, :])

            v_pack_off = (bh_base + g_idx) * G * HALF_D
            v_meta_off = (bh_base + g_idx) * G * D_GROUPS

            # 1a. Even rows (0, 2, ..., G-2):
            k_e = (kp_u8 & 0x0F).to(tl.float32) * k_sc[None, :] + k_zp[None, :]
            sc_e = tl.dot(q_tile, tl.trans(k_e), input_precision="ieee")
            m_new = tl.maximum(m_i, tl.max(sc_e, axis=1))
            alpha = tl.exp(m_i - m_new)
            p_e = tl.exp(sc_e - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p_e, axis=1)
            acc_e = acc_e * alpha[:, None]
            acc_o = acc_o * alpha[:, None]
            m_i = m_new

            ev_rows = hg_offs * 2
            vp_e = tl.load(v_pack_ptr + v_pack_off + ev_rows[:, None] * HALF_D + hd_offs[None, :])
            vsc_e = tl.load(v_scale_ptr + v_meta_off + ev_rows[:, None] * D_GROUPS + hd_dg[None, :]).to(tl.float32)
            vzp_e = tl.load(v_zp_ptr + v_meta_off + ev_rows[:, None] * D_GROUPS + hd_dg[None, :]).to(tl.float32)
            ve_lo = (vp_e & 0x0F).to(tl.float32) * vsc_e + vzp_e
            ve_hi = ((vp_e >> 4) & 0x0F).to(tl.float32) * vsc_e + vzp_e
            acc_e += tl.dot(p_e, ve_lo, input_precision="ieee")
            acc_o += tl.dot(p_e, ve_hi, input_precision="ieee")

            # 1b. Odd rows (1, 3, ..., G-1):
            k_o = ((kp_u8 >> 4) & 0x0F).to(tl.float32) * k_sc[None, :] + k_zp[None, :]
            sc_o = tl.dot(q_tile, tl.trans(k_o), input_precision="ieee")
            m_new = tl.maximum(m_i, tl.max(sc_o, axis=1))
            alpha = tl.exp(m_i - m_new)
            p_o = tl.exp(sc_o - m_new[:, None])
            l_i = l_i * alpha + tl.sum(p_o, axis=1)
            acc_e = acc_e * alpha[:, None]
            acc_o = acc_o * alpha[:, None]
            m_i = m_new

            od_rows = hg_offs * 2 + 1
            vp_o = tl.load(v_pack_ptr + v_pack_off + od_rows[:, None] * HALF_D + hd_offs[None, :])
            vsc_o = tl.load(v_scale_ptr + v_meta_off + od_rows[:, None] * D_GROUPS + hd_dg[None, :]).to(tl.float32)
            vzp_o = tl.load(v_zp_ptr + v_meta_off + od_rows[:, None] * D_GROUPS + hd_dg[None, :]).to(tl.float32)
            vo_lo = (vp_o & 0x0F).to(tl.float32) * vsc_o + vzp_o
            vo_hi = ((vp_o >> 4) & 0x0F).to(tl.float32) * vsc_o + vzp_o
            acc_e += tl.dot(p_o, vo_lo, input_precision="ieee")
            acc_o += tl.dot(p_o, vo_hi, input_precision="ieee")

        if do_res:
            r_offs = tl.arange(0, BLOCK_R)
            for r_base in range(0, R, BLOCK_R):
                t_rel = r_base + r_offs
                r_valid = t_rel < res_len
                if r_base < res_len:
                    r_slot = (packed_tokens + t_rel) % R
                    kr_ptrs = k_ring_ptr + ((b * R + r_slot[:, None]) * H_KV + h_kv) * D + d_offs[None, :]
                    k_r = tl.load(kr_ptrs, mask=r_valid[:, None], other=0.0).to(tl.float32)
                    sc_r = tl.dot(q_tile, tl.trans(k_r), input_precision="ieee")
                    sc_r = tl.where(r_valid[None, :], sc_r, -1e30)

                    m_new = tl.maximum(m_i, tl.max(sc_r, axis=1))
                    alpha = tl.exp(m_i - m_new)
                    p_r = tl.where(r_valid[None, :], tl.exp(sc_r - m_new[:, None]), 0.0)
                    l_i = l_i * alpha + tl.sum(p_r, axis=1)
                    acc_e = acc_e * alpha[:, None]
                    acc_o = acc_o * alpha[:, None]
                    m_i = m_new

                    vr_base = v_ring_ptr + ((b * R + r_slot[:, None]) * H_KV + h_kv) * D
                    vr_e = tl.load(vr_base + (hd_offs * 2)[None, :], mask=r_valid[:, None], other=0.0).to(tl.float32)
                    vr_o = tl.load(vr_base + (hd_offs * 2 + 1)[None, :], mask=r_valid[:, None], other=0.0).to(tl.float32)
                    acc_e += tl.dot(p_r, vr_e, input_precision="ieee")
                    acc_o += tl.dot(p_r, vr_o, input_precision="ieee")

        inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
        lse_val = tl.where(l_i > 0.0, m_i + tl.log(tl.maximum(l_i, 1e-30)), -1e30)
        out_base = out_split_ptr + ((b * H_Q + q_head_ids[:, None]) * SPLIT_K + sk) * D
        tl.store(out_base + (hd_offs * 2)[None, :], acc_e * inv_l[:, None], mask=gqa_mask[:, None])
        tl.store(out_base + (hd_offs * 2 + 1)[None, :], acc_o * inv_l[:, None], mask=gqa_mask[:, None])
        tl.store(lse_split_ptr + (b * H_Q + q_head_ids) * SPLIT_K + sk, lse_val, mask=gqa_mask)

    @triton.jit
    def _kv4_splitk_combine_kernel(
        out_split_ptr,
        lse_split_ptr,
        out_ptr,
        H_Q: tl.constexpr,
        D: tl.constexpr,
        SPLIT_K: tl.constexpr,
    ):
        b = tl.program_id(0)
        h_q = tl.program_id(1)
        sk_offs = tl.arange(0, SPLIT_K)
        d_offs = tl.arange(0, D)

        lse_base = (b * H_Q + h_q) * SPLIT_K
        lse = tl.load(lse_split_ptr + lse_base + sk_offs)  # [SPLIT_K]
        valid_sk = lse > -1e20
        m_max = tl.max(lse, axis=0)
        w = tl.where(valid_sk, tl.exp(lse - m_max), 0.0)
        denom = tl.sum(w, axis=0)
        w_norm = tl.where(denom > 0.0, w / tl.maximum(denom, 1e-30), 0.0)

        in_base = ((b * H_Q + h_q) * SPLIT_K + sk_offs[:, None]) * D + d_offs[None, :]
        vals = tl.load(out_split_ptr + in_base, mask=valid_sk[:, None], other=0.0)  # [SPLIT_K, D]
        out_v = tl.sum(vals * w_norm[:, None], axis=0)
        tl.store(out_ptr + (b * H_Q + h_q) * D + d_offs, out_v)

    _COMPILED_KV4_KERNELS["ring_flush"] = _kv4_write_ring_and_micro_flush_kernel
    _COMPILED_KV4_KERNELS["splitk_attn"] = _kv4_decode_attn_splitk_kernel
    _COMPILED_KV4_KERNELS["splitk_combine"] = _kv4_splitk_combine_kernel
    return _COMPILED_KV4_KERNELS


def kv4_ring_flush_accel(
    buf: _KV4BufferLike,
    k_new_bhsd: torch.Tensor,
    v_new_bhsd: torch.Tensor,
) -> None:
    """CUDA-Graph-capturable Triton Write-Ring + Predicated Micro-Flush (falls back cleanly on CPU)."""
    kernels = _get_triton_kv4_kernels() if k_new_bhsd.is_cuda else None
    if kernels is None or buf.head_dim < 32 or (buf.head_dim & (buf.head_dim - 1)) != 0:
        kv4_ring_flush_ref(buf, k_new_bhsd, v_new_bhsd)
        return
    bsz, h_kv, _, head_dim = k_new_bhsd.shape
    g = buf.spec.group_size
    r = buf.spec.residual_length
    k_c = k_new_bhsd.to(dtype=buf.dtype).contiguous()
    v_c = v_new_bhsd.to(dtype=buf.dtype).contiguous()
    kernels["ring_flush"][(bsz, h_kv)](
        k_c, v_c,
        buf.k_res_ring, buf.v_res_ring,
        buf.k_pack, buf.k_scale, buf.k_zp,
        buf.v_pack, buf.v_scale, buf.v_zp,
        buf.seqused_k,
        buf.max_groups,
        H_KV=h_kv, G=g, R=r, D=head_dim,
        HALF_G=g // 2, HALF_D=head_dim // 2, D_GROUPS=head_dim // g,
    )
    buf.seqused_k.add_(1)


def kv4_decode_attn_accel(
    q_bhsd: torch.Tensor,
    buf: _KV4BufferLike,
    *,
    scaling: float,
    split_k: int = 8,
) -> torch.Tensor | None:
    """GQA-shared Split-K Triton FlashDecoding over KV4 buffer (`[B, H_q, 1, D]` -> `[B, H_q, 1, D]`)."""
    kernels = _get_triton_kv4_kernels() if q_bhsd.is_cuda else None
    bsz, h_q, q_len, head_dim = q_bhsd.shape
    h_kv = buf.num_kv_heads
    if (
        kernels is None
        or q_len != 1
        or head_dim < 32
        or (head_dim & (head_dim - 1)) != 0
        or (h_q % h_kv) != 0
    ):
        return None
    gqa_grp = h_q // h_kv
    block_gqa = 16
    while block_gqa < gqa_grp:
        block_gqa *= 2
    g = buf.spec.group_size
    r = buf.spec.residual_length
    sk = max(1, int(split_k))
    if (sk & (sk - 1)) != 0:
        sk = 8
    q_c = q_bhsd.contiguous()
    out_split = torch.empty((bsz, h_q, sk, head_dim), dtype=torch.float32, device=q_c.device)
    lse_split = torch.empty((bsz, h_q, sk), dtype=torch.float32, device=q_c.device)
    out = torch.empty((bsz, h_q, 1, head_dim), dtype=q_c.dtype, device=q_c.device)

    kernels["splitk_attn"][(bsz, h_kv, sk)](
        q_c,
        buf.k_pack, buf.k_scale, buf.k_zp,
        buf.v_pack, buf.v_scale, buf.v_zp,
        buf.k_res_ring, buf.v_res_ring,
        buf.seqused_k,
        out_split, lse_split,
        float(scaling),
        buf.max_groups,
        H_Q=h_q, H_KV=h_kv, GQA_GROUP=gqa_grp, BLOCK_GQA=block_gqa,
        G=g, R=r, D=head_dim, HALF_G=g // 2, HALF_D=head_dim // 2, D_GROUPS=head_dim // g,
        SPLIT_K=sk, BLOCK_R=16,
    )
    kernels["splitk_combine"][(bsz, h_q)](
        out_split, lse_split, out,
        H_Q=h_q, D=head_dim, SPLIT_K=sk,
    )
    return out


def is_triton_kv4_available() -> bool:
    """Return True iff CUDA + Triton KV-4bit kernels are importable and compiled."""
    return _get_triton_kv4_kernels() is not None


__all__ = [
    "dequant_kv4_layer_ref",
    "is_triton_kv4_available",
    "kv4_decode_attn_accel",
    "kv4_decode_attn_ref",
    "kv4_packed_groups_int",
    "kv4_packed_groups_tensor",
    "kv4_ring_flush_accel",
    "kv4_ring_flush_ref",
    "pack_k_groups_ref",
    "pack_v_groups_ref",
    "unpack_k_groups_ref",
    "unpack_v_groups_ref",
]
