# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Unified-Boundary KIVI KV-4bit side-car storage & zero-drift closed-form state machine.

Layer L1 (`omnispeed.core`): depends ONLY on Python standard library and `torch`.
Stores quantized KV strictly in a dedicated side-car (`KV4LayerBuffer`), NEVER pretending to be
floating-point `_k_store / _v_store`. Key (per-channel over `G` tokens) and Value (per-token over
`G` head channels) share the EXACT same packed/residual boundary `[0, packed_tokens)` vs
`[packed_tokens, L)` derived closed-form from `seqused_k[b]`:

    n_packed_groups = where(L >= R, (L - R) // G + 1, 0)
    packed_tokens   = n_packed_groups * G
    res_len         = L - packed_tokens   # always in [0, R - 1]

Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0); KIVI asymmetric grouping
inspired by KIVI (ICML 2024, Liu et al., arXiv:2402.02750).
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from omnispeed._kernels.kv4 import (
    dequant_kv4_layer_ref,
    kv4_packed_groups_int,
    kv4_packed_groups_tensor,
    kv4_ring_flush_ref as append_decode_step_kv4_ref,
    pack_k_groups_ref,
    pack_v_groups_ref as _pack_v_groups_ref_l0,
    unpack_k_groups_ref,
    unpack_v_groups_ref,
)
from omnispeed.core.types import ConfigValidationError


@dataclass(frozen=True)
class KV4LayerSpec:
    """Validated golden single-path KV-4bit quantization parameters for a decoder layer."""

    bits: int = 4
    group_size: int = 32
    residual_length: int = 128
    scheme: str = "kivi_int4"
    symmetric: bool = False

    def __post_init__(self) -> None:
        if self.bits != 4:
            raise ConfigValidationError(f"KV-4bit requires bits == 4, got bits={self.bits}.")
        if self.symmetric:
            raise ConfigValidationError("KV-4bit KIVI requires asymmetric quantization (symmetric=False).")
        if self.scheme != "kivi_int4":
            raise ConfigValidationError(f"Unsupported KV-4bit scheme {self.scheme!r}; expected 'kivi_int4'.")
        if self.group_size not in (32, 64, 128):
            raise ConfigValidationError(f"KV-4bit group_size must be in (32, 64, 128), got {self.group_size}.")
        if self.residual_length < self.group_size or (self.residual_length % self.group_size) != 0:
            raise ConfigValidationError(
                f"KV-4bit residual_length ({self.residual_length}) must be >= group_size ({self.group_size}) "
                f"and divisible by group_size."
            )


def pack_v_groups_ref(v_grp: torch.Tensor, group_size: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Asymmetric 4-bit per-token quantization of Value groups `[..., G, D]` -> `(pack, scale, zp)`."""
    head_dim = int(v_grp.shape[-1])
    if head_dim % group_size != 0:
        raise ConfigValidationError(f"KV-4bit head_dim ({head_dim}) must be divisible by group_size ({group_size}).")
    return _pack_v_groups_ref_l0(v_grp, group_size)


@dataclass
class KV4LayerBuffer:
    """Per-layer side-car storage for Unified-Boundary KIVI KV-4bit (`dynamic` or fixed-address `static`)."""

    spec: KV4LayerSpec
    k_pack: torch.Tensor       # uint8   [B, H_kv, max_groups, G//2, D]
    k_scale: torch.Tensor      # float16 [B, H_kv, max_groups, D]
    k_zp: torch.Tensor         # float16 [B, H_kv, max_groups, D]
    v_pack: torch.Tensor       # uint8   [B, H_kv, max_groups, G, D//2]
    v_scale: torch.Tensor      # float16 [B, H_kv, max_groups, G, D//G]
    v_zp: torch.Tensor         # float16 [B, H_kv, max_groups, G, D//G]
    k_res_ring: torch.Tensor   # bf16    [B, R, H_kv, D]
    v_res_ring: torch.Tensor   # bf16    [B, R, H_kv, D]
    seqused_k: torch.Tensor    # int32   [B]
    static_allocated: bool = False

    @property
    def batch_size(self) -> int:
        return int(self.k_res_ring.shape[0])

    @property
    def num_kv_heads(self) -> int:
        return int(self.k_res_ring.shape[2])

    @property
    def head_dim(self) -> int:
        return int(self.k_res_ring.shape[3])

    @property
    def max_groups(self) -> int:
        return int(self.k_pack.shape[2])

    @property
    def dtype(self) -> torch.dtype:
        return self.k_res_ring.dtype

    @property
    def device(self) -> torch.device:
        return self.k_res_ring.device

    def memory_bytes(self) -> int:
        tensors = (
            self.k_pack, self.k_scale, self.k_zp,
            self.v_pack, self.v_scale, self.v_zp,
            self.k_res_ring, self.v_res_ring,
        )
        return sum(int(t.numel()) * int(t.element_size()) for t in tensors)

    def zero_in_place(self, *, keep_seqused: bool = False) -> None:
        self.k_pack.zero_()
        self.k_scale.zero_()
        self.k_zp.zero_()
        self.v_pack.zero_()
        self.v_scale.zero_()
        self.v_zp.zero_()
        self.k_res_ring.zero_()
        self.v_res_ring.zero_()
        if not keep_seqused:
            self.seqused_k.zero_()

    def clone_detached(self, *, static_allocated: bool = False) -> KV4LayerBuffer:
        return KV4LayerBuffer(
            spec=self.spec,
            k_pack=self.k_pack.clone(),
            k_scale=self.k_scale.clone(),
            k_zp=self.k_zp.clone(),
            v_pack=self.v_pack.clone(),
            v_scale=self.v_scale.clone(),
            v_zp=self.v_zp.clone(),
            k_res_ring=self.k_res_ring.clone(),
            v_res_ring=self.v_res_ring.clone(),
            seqused_k=self.seqused_k.clone(),
            static_allocated=static_allocated,
        )

    def copy_from_in_place(self, src: KV4LayerBuffer) -> None:
        """Copy packed groups + residual ring from `src` preserving all buffer addresses."""
        g_copy = min(self.max_groups, src.max_groups)
        same_seq = (self.seqused_k is src.seqused_k) or (
            self.seqused_k.device == src.seqused_k.device
            and self.seqused_k.data_ptr() == src.seqused_k.data_ptr()
        )
        self.zero_in_place(keep_seqused=same_seq)
        if g_copy > 0:
            self.k_pack[:, :, :g_copy].copy_(src.k_pack[:, :, :g_copy].to(device=self.device))
            self.k_scale[:, :, :g_copy].copy_(src.k_scale[:, :, :g_copy].to(device=self.device))
            self.k_zp[:, :, :g_copy].copy_(src.k_zp[:, :, :g_copy].to(device=self.device))
            self.v_pack[:, :, :g_copy].copy_(src.v_pack[:, :, :g_copy].to(device=self.device))
            self.v_scale[:, :, :g_copy].copy_(src.v_scale[:, :, :g_copy].to(device=self.device))
            self.v_zp[:, :, :g_copy].copy_(src.v_zp[:, :, :g_copy].to(device=self.device))
        self.k_res_ring.copy_(src.k_res_ring.to(device=self.device, dtype=self.dtype))
        self.v_res_ring.copy_(src.v_res_ring.to(device=self.device, dtype=self.dtype))
        if not same_seq:
            self.seqused_k.copy_(src.seqused_k.to(device=self.device, dtype=torch.int32))


def allocate_kv4_buffer(
    *,
    spec: KV4LayerSpec,
    batch_size: int,
    num_kv_heads: int,
    head_dim: int,
    max_groups: int,
    dtype: torch.dtype,
    device: torch.device,
    seqused_k: torch.Tensor | None = None,
    static_allocated: bool = False,
) -> KV4LayerBuffer:
    if head_dim % spec.group_size != 0:
        raise ConfigValidationError(f"KV-4bit head_dim ({head_dim}) must be divisible by group_size ({spec.group_size}).")
    g = spec.group_size
    r = spec.residual_length
    mg = max(1, int(max_groups))
    d_groups = head_dim // g
    seq_t = (
        seqused_k
        if (seqused_k is not None and tuple(seqused_k.shape) == (batch_size,) and seqused_k.device == device)
        else torch.zeros((batch_size,), dtype=torch.int32, device=device)
    )
    return KV4LayerBuffer(
        spec=spec,
        k_pack=torch.zeros((batch_size, num_kv_heads, mg, g // 2, head_dim), dtype=torch.uint8, device=device),
        k_scale=torch.zeros((batch_size, num_kv_heads, mg, head_dim), dtype=torch.float16, device=device),
        k_zp=torch.zeros((batch_size, num_kv_heads, mg, head_dim), dtype=torch.float16, device=device),
        v_pack=torch.zeros((batch_size, num_kv_heads, mg, g, head_dim // 2), dtype=torch.uint8, device=device),
        v_scale=torch.zeros((batch_size, num_kv_heads, mg, g, d_groups), dtype=torch.float16, device=device),
        v_zp=torch.zeros((batch_size, num_kv_heads, mg, g, d_groups), dtype=torch.float16, device=device),
        k_res_ring=torch.zeros((batch_size, r, num_kv_heads, head_dim), dtype=dtype, device=device),
        v_res_ring=torch.zeros((batch_size, r, num_kv_heads, head_dim), dtype=dtype, device=device),
        seqused_k=seq_t,
        static_allocated=static_allocated,
    )


def ensure_kv4_capacity(buf: KV4LayerBuffer, required_groups: int) -> KV4LayerBuffer:
    """Grow dynamic `KV4LayerBuffer` packed capacity geometrically (never mutates static buffers)."""
    if required_groups <= buf.max_groups:
        return buf
    if buf.static_allocated:
        raise ConfigValidationError(
            f"Static KV4LayerBuffer overflow: required_groups={required_groups} > max_groups={buf.max_groups}."
        )
    new_mg = max(required_groups, buf.max_groups * 2)
    grown = allocate_kv4_buffer(
        spec=buf.spec,
        batch_size=buf.batch_size,
        num_kv_heads=buf.num_kv_heads,
        head_dim=buf.head_dim,
        max_groups=new_mg,
        dtype=buf.dtype,
        device=buf.device,
        seqused_k=buf.seqused_k,
        static_allocated=False,
    )
    grown.copy_from_in_place(buf)
    return grown


def pack_prefill_into_kv4_ref(
    buf: KV4LayerBuffer,
    k_bhsd: torch.Tensor,
    v_bhsd: torch.Tensor,
    *,
    valid_mask_2d: torch.Tensor | None = None,
    sample_counts: tuple[int, ...] | None = None,
) -> tuple[int, tuple[int, ...]]:
    """Left-align valid tokens `[B, H_kv, S, D]` (zero PAD) and pack `[0, packed_tokens)` + `[packed_tokens, L_b)` ring.

    Returns `(max_valid_len, per_sample_lengths)`. 100% zero-sync!
    """
    bsz, h_kv, seq_len, head_dim = k_bhsd.shape
    dev = buf.device
    g = buf.spec.group_size
    r = buf.spec.residual_length

    k_in = k_bhsd.to(device=dev, dtype=buf.dtype)
    v_in = v_bhsd.to(device=dev, dtype=buf.dtype)

    if valid_mask_2d is not None:
        vm = valid_mask_2d[:, :seq_len].to(device=dev, dtype=torch.bool)
        order = torch.argsort((~vm).to(torch.uint8), dim=1, stable=True)  # [B, S]
        idx_4d = order[:, None, :, None].expand(bsz, h_kv, seq_len, head_dim)
        k_in = torch.gather(k_in, 2, idx_4d)
        v_in = torch.gather(v_in, 2, idx_4d)
        if sample_counts is None:
            raise ConfigValidationError("Host sample_counts is required alongside valid_mask_2d for zero-sync KV-4bit prefill packing.")
        eff_counts = tuple(int(c) for c in sample_counts)
    else:
        eff_counts = tuple(int(c) for c in sample_counts) if sample_counts is not None else ((seq_len,) * bsz)

    max_len = max(eff_counts) if eff_counts else 0
    max_groups_need = kv4_packed_groups_int(max_len, g, r)
    if max_groups_need > buf.max_groups:
        raise ConfigValidationError(
            f"KV4LayerBuffer capacity ({buf.max_groups} groups) too small for prefill max_len={max_len} (need {max_groups_need})."
        )

    buf.zero_in_place()
    for b_i, l_b in enumerate(eff_counts):
        if l_b <= 0:
            continue
        ng_b = kv4_packed_groups_int(l_b, g, r)
        pt_b = ng_b * g
        if ng_b > 0:
            k_g = k_in[b_i, :, :pt_b, :].view(h_kv, ng_b, g, head_dim)
            v_g = v_in[b_i, :, :pt_b, :].view(h_kv, ng_b, g, head_dim)
            kp, ks, kz = pack_k_groups_ref(k_g)
            vp, vs, vz = pack_v_groups_ref(v_g, g)
            buf.k_pack[b_i, :, :ng_b].copy_(kp)
            buf.k_scale[b_i, :, :ng_b].copy_(ks)
            buf.k_zp[b_i, :, :ng_b].copy_(kz)
            buf.v_pack[b_i, :, :ng_b].copy_(vp)
            buf.v_scale[b_i, :, :ng_b].copy_(vs)
            buf.v_zp[b_i, :, :ng_b].copy_(vz)
        res_b = l_b - pt_b
        if res_b > 0:
            t_pos = torch.arange(pt_b, l_b, device=dev, dtype=torch.int64) % r
            # `k_in[b_i, :, pt_b:l_b, :]` is `[H_kv, res_b, D]` -> transpose to `[res_b, H_kv, D]`:
            buf.k_res_ring[b_i].index_copy_(0, t_pos, k_in[b_i, :, pt_b:l_b, :].transpose(0, 1))
            buf.v_res_ring[b_i].index_copy_(0, t_pos, v_in[b_i, :, pt_b:l_b, :].transpose(0, 1))

    seq_host = torch.tensor(eff_counts, dtype=torch.int32)
    buf.seqused_k.copy_(seq_host.to(device=dev, non_blocking=True))
    return max_len, eff_counts


def append_prefill_chunk_into_kv4_ref(
    buf: KV4LayerBuffer,
    k_new_bhsd: torch.Tensor,
    v_new_bhsd: torch.Tensor,
    *,
    prev_counts: tuple[int, ...],
    valid_mask_2d: torch.Tensor | None = None,
    new_counts: tuple[int, ...] | None = None,
) -> tuple[int, tuple[int, ...]]:
    """Incrementally append a warm-cache prefill chunk without re-quantizing existing packed groups `[0, old_ng)`."""
    bsz, h_kv, seq_len, head_dim = k_new_bhsd.shape
    dev = buf.device
    g = buf.spec.group_size
    r = buf.spec.residual_length

    k_in = k_new_bhsd.to(device=dev, dtype=buf.dtype)
    v_in = v_new_bhsd.to(device=dev, dtype=buf.dtype)
    if valid_mask_2d is not None:
        vm = valid_mask_2d[:, :seq_len].to(device=dev, dtype=torch.bool)
        order = torch.argsort((~vm).to(torch.uint8), dim=1, stable=True)
        idx_4d = order[:, None, :, None].expand(bsz, h_kv, seq_len, head_dim)
        k_in = torch.gather(k_in, 2, idx_4d)
        v_in = torch.gather(v_in, 2, idx_4d)
        if new_counts is None:
            raise ConfigValidationError("Host new_counts is required alongside valid_mask_2d for warm-cache KV-4bit append.")
        add_counts = tuple(int(c) for c in new_counts)
    else:
        add_counts = tuple(int(c) for c in new_counts) if new_counts is not None else ((seq_len,) * bsz)

    tot_counts = tuple(int(a) + int(b) for a, b in zip(prev_counts, add_counts))
    max_len = max(tot_counts) if tot_counts else 0
    max_groups_need = kv4_packed_groups_int(max_len, g, r)
    if max_groups_need > buf.max_groups:
        raise ConfigValidationError(
            f"KV4LayerBuffer capacity ({buf.max_groups} groups) too small for warm-cache prefill max_len={max_len} (need {max_groups_need})."
        )

    for b_i, (old_l, add_l, tot_l) in enumerate(zip(prev_counts, add_counts, tot_counts)):
        if add_l <= 0:
            continue
        old_ng = kv4_packed_groups_int(old_l, g, r)
        old_pt = old_ng * g
        old_res = old_l - old_pt
        new_ng = kv4_packed_groups_int(tot_l, g, r)
        new_pt = new_ng * g
        k_add = k_in[b_i, :, :add_l, :]
        v_add = v_in[b_i, :, :add_l, :]
        if old_res > 0:
            old_slots = torch.arange(old_pt, old_l, device=dev, dtype=torch.int64) % r
            k_tail = buf.k_res_ring[b_i].index_select(0, old_slots).transpose(0, 1)
            v_tail = buf.v_res_ring[b_i].index_select(0, old_slots).transpose(0, 1)
            k_cat = torch.cat([k_tail, k_add], dim=1)
            v_cat = torch.cat([v_tail, v_add], dim=1)
        else:
            k_cat, v_cat = k_add, v_add

        delta_ng = new_ng - old_ng
        if delta_ng > 0:
            d_tok = delta_ng * g
            kp, ks, kz = pack_k_groups_ref(k_cat[:, :d_tok, :].view(h_kv, delta_ng, g, head_dim))
            vp, vs, vz = pack_v_groups_ref(v_cat[:, :d_tok, :].view(h_kv, delta_ng, g, head_dim), g)
            buf.k_pack[b_i, :, old_ng:new_ng].copy_(kp)
            buf.k_scale[b_i, :, old_ng:new_ng].copy_(ks)
            buf.k_zp[b_i, :, old_ng:new_ng].copy_(kz)
            buf.v_pack[b_i, :, old_ng:new_ng].copy_(vp)
            buf.v_scale[b_i, :, old_ng:new_ng].copy_(vs)
            buf.v_zp[b_i, :, old_ng:new_ng].copy_(vz)
        rem_start = delta_ng * g
        rem_len = tot_l - new_pt
        if rem_len > 0:
            t_pos = torch.arange(new_pt, tot_l, device=dev, dtype=torch.int64) % r
            buf.k_res_ring[b_i].index_copy_(0, t_pos, k_cat[:, rem_start : rem_start + rem_len, :].transpose(0, 1))
            buf.v_res_ring[b_i].index_copy_(0, t_pos, v_cat[:, rem_start : rem_start + rem_len, :].transpose(0, 1))

    seq_host = torch.tensor(tot_counts, dtype=torch.int32)
    buf.seqused_k.copy_(seq_host.to(device=dev, non_blocking=True))
    return max_len, tot_counts


__all__ = [
    "KV4LayerBuffer",
    "KV4LayerSpec",
    "allocate_kv4_buffer",
    "append_decode_step_kv4_ref",
    "append_prefill_chunk_into_kv4_ref",
    "dequant_kv4_layer_ref",
    "ensure_kv4_capacity",
    "kv4_packed_groups_int",
    "kv4_packed_groups_tensor",
    "pack_k_groups_ref",
    "pack_prefill_into_kv4_ref",
    "pack_v_groups_ref",
    "unpack_k_groups_ref",
    "unpack_v_groups_ref",
]
