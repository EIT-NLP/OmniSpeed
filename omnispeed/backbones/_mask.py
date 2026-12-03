# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Zero-sync causal and padded attention mask utilities shared across L2 backbones.

Layer L2 (`omnispeed.backbones`): depends ONLY on `omnispeed.core`, `torch`, and stdlib.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from typing import Any

import torch
from torch.nn import functional as F

from omnispeed.core.state import LayeredCache
from omnispeed.core.types import ConfigValidationError, Phase


def parse_padded_attention_mask(
    attention_mask: torch.Tensor | None,
    *,
    batch_size: int,
    raw_q_len: int,
    device: torch.device,
    phase: Phase,
) -> tuple[torch.Tensor | None, str, tuple[int, ...], bool]:
    """Parse 2D `attention_mask` (`left` or `right` contiguous padding) on cold entry (zero sync on Decode)."""
    if attention_mask is None:
        return None, "left", (raw_q_len,) * batch_size, False
    if attention_mask.ndim != 2 or int(attention_mask.shape[0]) != batch_size:
        raise ConfigValidationError(
            f"Expected 2D attention_mask of batch_size={batch_size}, got {tuple(attention_mask.shape)}."
        )
    q_mask = attention_mask[:, -raw_q_len:] if int(attention_mask.shape[1]) > raw_q_len else attention_mask
    if int(q_mask.shape[1]) != raw_q_len:
        raise ConfigValidationError(
            f"attention_mask length {int(q_mask.shape[1])} is shorter than query length {raw_q_len}."
        )
    if phase == "decode" and raw_q_len == 1:
        return None, "left", (1,) * batch_size, False
    if torch.compiler.is_compiling():
        return None, "left", (raw_q_len,) * batch_size, False

    rows_cpu = [[int(x) for x in r] for r in q_mask.detach().cpu().tolist()]  # check_public: allow-cold-sync
    any_left = False
    any_right = False
    sample_counts: list[int] = []
    for b, row in enumerate(rows_cpu):
        ones = [j for j, v in enumerate(row) if v != 0]
        if not ones:
            raise ConfigValidationError(f"Sample {b} in attention_mask contains 0 valid tokens (all-PAD row).")
        if ones[-1] - ones[0] + 1 != len(ones):
            raise ConfigValidationError(
                f"Sample {b} in attention_mask has discontiguous internal 0s; pass contiguous left or right padding."
            )
        has_l = ones[0] > 0
        has_r = ones[-1] < raw_q_len - 1
        if has_l and has_r:
            raise ConfigValidationError(f"Sample {b} in attention_mask mixes both left and right padding.")
        any_left = any_left or has_l
        any_right = any_right or has_r
        sample_counts.append(len(ones))
    if any_left and any_right:
        raise ConfigValidationError("Batch attention_mask mixes left-padded and right-padded sample rows.")
    pad_side = "right" if any_right else "left"
    sc_tup = tuple(sample_counts)
    has_pad = sum(sc_tup) < batch_size * raw_q_len
    return (q_mask.to(device=device, dtype=torch.bool) if has_pad else None), pad_side, sc_tup, has_pad


def validate_unpadded_2d_mask(attention_mask: torch.Tensor | None, phase: Phase) -> None:
    """Validate 2D `attention_mask` rank."""
    del phase
    if attention_mask is not None and attention_mask.ndim != 2:
        raise ConfigValidationError("Expected 2D attention_mask or None.")


def build_causal_mask(
    *,
    past_key_values: Any,
    layer_idx: int,
    q_len: int,
    batch_size: int,
    dtype: torch.dtype,
    device: torch.device,
    attn_impl: str = "eager",
    sliding_window: int | None = None,
    dynamic_eager_when_past_zero: bool = True,
    q_valid_mask: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Zero-sync per-layer causal additive mask supporting `B>=1` padding, static BSHD, and unequal KV."""
    past_kv_valid = (
        past_key_values.get_kv_valid_mask(layer_idx) if isinstance(past_key_values, LayeredCache) else None
    )
    has_any_pad = (q_valid_mask is not None) or (past_kv_valid is not None)

    if isinstance(past_key_values, LayeredCache) and past_key_values.mode == "static" and not has_any_pad:
        if attn_impl == "flash_attention_2":
            return None
        return past_key_values.build_static_additive_mask(
            layer_idx, q_len, batch_size=batch_size, dtype=dtype, device=device
        )
    if attn_impl == "flash_attention_2":
        return None
    past_phys = past_key_values.layer_length(layer_idx) if isinstance(past_key_values, LayeredCache) else 0
    if not has_any_pad:
        if attn_impl == "sdpa" and sliding_window is None and (past_phys == 0 or q_len == 1):
            return None
        if not dynamic_eager_when_past_zero and sliding_window is None and past_phys == 0:
            return None
        kv_len = past_phys + q_len
        q_idx = torch.arange(q_len, device=device, dtype=torch.int64)[:, None]
        k_idx = torch.arange(kv_len, device=device, dtype=torch.int64)[None, :]
        allow_2d = k_idx <= (past_phys + q_idx)
        if sliding_window is not None and sliding_window > 0:
            allow_2d = allow_2d & (k_idx > (past_phys + q_idx - sliding_window))
        zero = torch.zeros((), dtype=dtype, device=device)
        neg_inf = torch.full((), torch.finfo(dtype).min, dtype=dtype, device=device)
        return torch.where(allow_2d[None, None, :, :], zero, neg_inf).expand(batch_size, 1, q_len, kv_len)

    is_static = isinstance(past_key_values, LayeredCache) and past_key_values.mode == "static"
    total_cap = (
        int(past_key_values._max_cache_len_val)
        if (is_static and past_key_values._max_cache_len_val is not None)
        else (past_phys + q_len)
    )
    eff_q_val = (
        q_valid_mask.to(device=device, dtype=torch.bool)
        if q_valid_mask is not None
        else torch.ones((batch_size, q_len), dtype=torch.bool, device=device)
    )
    if past_phys > 0:
        p_val = (
            past_kv_valid[:, :past_phys].to(device=device, dtype=torch.bool)
            if past_kv_valid is not None
            else torch.ones((batch_size, past_phys), dtype=torch.bool, device=device)
        )
        used_kv_val = torch.cat([p_val, eff_q_val], dim=1)
    else:
        used_kv_val = eff_q_val
    full_kv_val = (
        F.pad(used_kv_val, (0, total_cap - (past_phys + q_len)), value=False)
        if total_cap > past_phys + q_len
        else used_kv_val[:, :total_cap]
    )

    q_idx = torch.arange(q_len, device=device, dtype=torch.int64)[None, None, :, None]
    k_idx = torch.arange(total_cap, device=device, dtype=torch.int64)[None, None, None, :]
    causal = k_idx <= (past_phys + q_idx)
    if sliding_window is not None and sliding_window > 0:
        causal = causal & (k_idx > (past_phys + q_idx - sliding_window))
    valid_allow = eff_q_val[:, None, :, None] & full_kv_val[:, None, None, :] & causal
    pad_diag = (~eff_q_val[:, None, :, None]) & (k_idx == (past_phys + q_idx))
    allow = valid_allow | pad_diag
    zero = torch.zeros((), dtype=dtype, device=device)
    neg_inf = torch.full((), torch.finfo(dtype).min, dtype=dtype, device=device)
    return torch.where(allow, zero, neg_inf)


__all__ = ["build_causal_mask", "parse_padded_attention_mask", "validate_unpadded_2d_mask"]
