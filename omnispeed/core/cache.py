# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Dual-mode (`dynamic` / `static`) per-layer variable-length `LayeredCache`.

Layer L1 (`omnispeed.core`): depends ONLY on Python standard library and `torch`.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Literal, Mapping

import torch

from omnispeed._kernels.kv4 import kv4_ring_flush_accel
from omnispeed.core._kv_edit import apply_kv_prune_impl
from omnispeed.core._kv_quant_cache import (
    KV4LayerBuffer,
    KV4LayerSpec,
    allocate_kv4_buffer,
    append_decode_step_kv4_ref,
    append_prefill_chunk_into_kv4_ref,
    dequant_kv4_layer_ref,
    ensure_kv4_capacity,
    kv4_packed_groups_int,
    pack_prefill_into_kv4_ref,
)
from omnispeed.core._recurrent_cache import LoopCacheManager, RecurrentLayerState
from omnispeed.core._static_cache import (
    adopt_dynamic_prefix_impl,
    build_static_additive_mask_impl,
    update_static_kv_impl,
)
from omnispeed.core.types import (
    BackendCapabilityError,
    ConfigValidationError,
    KVPrune,
    LayerStateKind,
    OpExecutionCount,
)

if TYPE_CHECKING:
    from omnispeed.core.state import RequestState

Iterable_Int = tuple[int, ...] | list[int] | set[int] | frozenset[int]
Sequence_or_Tuple = tuple[LayerStateKind, ...] | list[LayerStateKind]


class LayeredCache:
    """Per-layer variable-length KV cache with decoupled monotonic `logical_clock`.

    Supports two physical storage modes:
    - `"dynamic"` (default): per-layer variable-length `[B, H_kv, L_layer, D_head]` tensors.
    - `"static"`: pre-allocated fixed-address BSHD buffers `[B, max_cache_len, H_kv, D_head]`
      (`B=1` `buf[0]` is contiguous `[max_cache_len, H_kv, D_head]` varlen layout) paired with
      GPU-resident `torch.int32[B]` `seqused_k` cursors for zero-sync Decode CUDA Graphs.

    All internal attributes use leading underscores to avoid colliding with HuggingFace
    `Cache` read-only `@property` descriptors (`max_cache_len`, `is_compileable`, etc.).
    """

    def __init__(
        self,
        num_layers: int | None = None,
        *,
        layer_state_types: Sequence_or_Tuple | None = None,
        mode: Literal["dynamic", "static"] = "dynamic",
        max_cache_len: int | None = None,
        kv_quant_specs: Mapping[int, KV4LayerSpec] | None = None,
    ) -> None:
        if layer_state_types is not None:
            state_types = tuple(layer_state_types)
        elif num_layers is not None:
            state_types = ("token_kv_cache",) * int(num_layers)
        else:
            raise ConfigValidationError("LayeredCache requires either num_layers or layer_state_types.")

        if mode not in ("dynamic", "static"):
            raise ConfigValidationError(f"Unsupported LayeredCache mode={mode!r}.")
        if mode == "static" and (max_cache_len is None or max_cache_len <= 0):
            raise ConfigValidationError("LayeredCache(mode='static') requires positive max_cache_len.")

        n_layers = len(state_types)
        self._layer_state_types: tuple[LayerStateKind, ...] = state_types
        self._mode: Literal["dynamic", "static"] = mode
        self._max_cache_len_val: int | None = int(max_cache_len) if max_cache_len is not None else None

        self._logical_clock: int = 0
        self._logical_clock_buf: torch.Tensor | None = None

        self._layer_lengths: list[int] = [0] * n_layers
        self._k_store: list[torch.Tensor | None] = [None] * n_layers
        self._v_store: list[torch.Tensor | None] = [None] * n_layers
        self._seqused_k_gpu: list[torch.Tensor | None] = [None] * n_layers
        self._kv_valid_mask: list[torch.Tensor | None] = [None] * n_layers
        self._sample_kv_lengths: list[tuple[int, ...] | None] = [None] * n_layers
        self._kv_scope_tags: list[torch.Tensor | None] = [None] * n_layers
        self._kv_src_pos: list[torch.Tensor | None] = [None] * n_layers
        self._kv_mass: list[torch.Tensor | None] = [None] * n_layers
        self._static_tags_allocated: list[bool] = [False] * n_layers
        self._static_pos_allocated: list[bool] = [False] * n_layers
        self._recurrent_states: list[RecurrentLayerState | None] = [None] * n_layers
        self._kv_quant_specs: dict[int, KV4LayerSpec] = {int(k): v for k, v in (kv_quant_specs or {}).items()}
        self._kv4_buffers: list[KV4LayerBuffer | None] = [None] * n_layers
        self._loop_cache: LoopCacheManager | None = None

        self.request_state: RequestState | None = None
        self.rope_deltas: torch.Tensor | None = None
        self.corrupted: bool = False
        self._step_valid_hint: tuple[torch.Tensor, tuple[int, ...] | None] | None = None
        self._had_vis_sample: torch.Tensor | None = None
        self._had_media_sample: torch.Tensor | None = None
        self._src_clk_samples: tuple[int, ...] | None = None
        self._stream_chunk_idx: int = 0
        self._stream_media_offset: int = 0
        self._stream_chunk_offset: int = 0

    def set_step_valid_hint(
        self, valid_2d: torch.Tensor | None, sample_counts: tuple[int, ...] | None = None
    ) -> tuple[torch.Tensor, tuple[int, ...] | None] | None:
        prev = self._step_valid_hint
        self._step_valid_hint = (valid_2d, sample_counts) if valid_2d is not None else None
        return prev

    def restore_step_valid_hint(self, prev: tuple[torch.Tensor, tuple[int, ...] | None] | None) -> None:
        self._step_valid_hint = prev

    @property
    def mode(self) -> Literal["dynamic", "static"]:
        return self._mode

    @property
    def logical_clock(self) -> int:
        return self._logical_clock

    def get_logical_clock_tensor(self, device: torch.device) -> torch.Tensor:
        if self._logical_clock_buf is None or self._logical_clock_buf.device != device:
            self._logical_clock_buf = torch.full(
                (1,), self._logical_clock, dtype=torch.int64, device=device
            )
        return self._logical_clock_buf

    def advance_logical_clock(self, delta: int) -> None:
        if delta < 0:
            raise ConfigValidationError(f"logical_clock delta must be non-negative, got {delta}.")
        self._logical_clock += int(delta)
        if self._logical_clock_buf is not None:
            self._logical_clock_buf.add_(int(delta))

    def get_seq_length(self, layer_idx: int | None = 0) -> int:
        """LSP-consistent global sequence clock expected by HuggingFace `GenerationMixin`."""
        del layer_idx
        return self._logical_clock

    def layer_length(self, layer_idx: int) -> int:
        """Return exact host-mirrored physical KV slot count for `layer_idx` (zero GPU sync)."""
        if not 0 <= layer_idx < len(self._layer_lengths):
            return 0
        return self._layer_lengths[layer_idx]

    def layer_lengths_snapshot(self) -> tuple[int, ...]:
        return tuple(self._layer_lengths)

    def get_seqused_k(
        self, layer_idx: int, device: torch.device | None = None, batch_size: int = 1
    ) -> torch.Tensor:
        """Return fixed-address `torch.int32[B]` device cursor (`seqused_k`) for FlashAttention varlen / Decode Graph."""
        cur = self._seqused_k_gpu[layer_idx]
        if device is None:
            if cur is not None:
                return cur
            buf = self._k_store[layer_idx]
            device = buf.device if buf is not None else torch.device("cpu")
        if cur is None or int(cur.shape[0]) != batch_size:
            cur = torch.full((batch_size,), self._layer_lengths[layer_idx], dtype=torch.int32, device=device)
            self._seqused_k_gpu[layer_idx] = cur
        elif cur.device != device:
            cur = cur.to(device=device, dtype=torch.int32)
            self._seqused_k_gpu[layer_idx] = cur
        return cur

    def layer_length_tensor(self, layer_idx: int, device: torch.device, batch_size: int = 1) -> torch.Tensor:
        return self.get_seqused_k(layer_idx, device, batch_size)

    def get_static_bshd_buffers(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Return `[B, max_cache_len, H_kv, D_head]` static buffers (`buf[0]` is `[capacity, H_kv, D]` for `B=1`)."""
        if self.is_kv_quant_layer(layer_idx):
            raise BackendCapabilityError(
                f"Layer {layer_idx} uses KV-4bit side-car storage; float get_static_bshd_buffers() is forbidden."
            )
        if self._mode != "static":
            raise BackendCapabilityError("get_static_bshd_buffers is only valid in static cache mode.")
        k_buf = self._k_store[layer_idx]
        v_buf = self._v_store[layer_idx]
        if k_buf is None or v_buf is None:
            raise BackendCapabilityError(f"Static buffer for layer {layer_idx} has not been initialized.")
        return k_buf, v_buf

    def is_kv_quant_layer(self, layer_idx: int) -> bool:
        return int(layer_idx) in self._kv_quant_specs

    def get_kv_quant_spec(self, layer_idx: int) -> KV4LayerSpec | None:
        return self._kv_quant_specs.get(int(layer_idx))

    def get_kv4_buffer(self, layer_idx: int) -> KV4LayerBuffer | None:
        if not 0 <= layer_idx < len(self._kv4_buffers):
            return None
        return self._kv4_buffers[layer_idx]

    def set_kv4_buffer(self, layer_idx: int, buf: KV4LayerBuffer | None) -> None:
        self._kv4_buffers[layer_idx] = buf
        if buf is not None:
            self._seqused_k_gpu[layer_idx] = buf.seqused_k

    def ensure_kv4_buffer(
        self,
        layer_idx: int,
        *,
        batch_size: int,
        num_kv_heads: int,
        head_dim: int,
        min_tokens: int,
        dtype: torch.dtype,
        device: torch.device,
    ) -> KV4LayerBuffer:
        spec = self._kv_quant_specs.get(int(layer_idx))
        if spec is None:
            raise ConfigValidationError(f"Layer {layer_idx} is not configured for KV-4bit quantization.")
        eff_max_tok = max(
            int(min_tokens),
            int(self._max_cache_len_val or 0),
            spec.residual_length + spec.group_size,
        )
        req_groups = max(1, kv4_packed_groups_int(eff_max_tok, spec.group_size, spec.residual_length) + 1)
        cur = self._kv4_buffers[layer_idx]
        if (
            cur is not None
            and cur.batch_size == batch_size
            and cur.num_kv_heads == num_kv_heads
            and cur.head_dim == head_dim
            and cur.device == device
            and cur.dtype == dtype
        ):
            if req_groups > cur.max_groups:
                cur = ensure_kv4_capacity(cur, req_groups)
                self._kv4_buffers[layer_idx] = cur
                self._seqused_k_gpu[layer_idx] = cur.seqused_k
            return cur
        seq_t = self.get_seqused_k(layer_idx, device, batch_size)
        buf = allocate_kv4_buffer(
            spec=spec,
            batch_size=batch_size,
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            max_groups=req_groups,
            dtype=dtype,
            device=device,
            seqused_k=seq_t,
            static_allocated=(self._mode == "static"),
        )
        self._kv4_buffers[layer_idx] = buf
        self._seqused_k_gpu[layer_idx] = buf.seqused_k
        return buf

    def commit_kv4_prefill(
        self,
        layer_idx: int,
        k_bhsd: torch.Tensor,
        v_bhsd: torch.Tensor,
        *,
        valid_mask_2d: torch.Tensor | None = None,
        sample_counts: tuple[int, ...] | None = None,
    ) -> KV4LayerBuffer:
        """Left-align and pack `[B, H_kv, S, D]` Prefill KV directly into layer's KV-4bit side-car buffer."""
        if self.corrupted:
            raise ConfigValidationError("LayeredCache was marked corrupted by a prior aborted forward pass.")
        bsz, h_kv, seq_len, head_dim = k_bhsd.shape
        eff_max = max((int(c) for c in sample_counts), default=0) if sample_counts is not None else seq_len
        if self._mode == "static" and self._max_cache_len_val is not None and eff_max > self._max_cache_len_val:
            raise ConfigValidationError(
                f"Static KV-4bit cache overflow at layer {layer_idx}: prefill len {eff_max} > max_cache_len {self._max_cache_len_val}."
            )
        buf = self.ensure_kv4_buffer(
            layer_idx,
            batch_size=bsz,
            num_kv_heads=h_kv,
            head_dim=head_dim,
            min_tokens=eff_max if self._mode == "static" else (eff_max + 16),
            dtype=k_bhsd.dtype,
            device=k_bhsd.device,
        )
        max_len, eff_counts = pack_prefill_into_kv4_ref(
            buf, k_bhsd, v_bhsd, valid_mask_2d=valid_mask_2d, sample_counts=sample_counts
        )
        self._layer_lengths[layer_idx] = max_len
        self._sample_kv_lengths[layer_idx] = eff_counts
        self._kv_valid_mask[layer_idx] = None
        return buf

    def commit_kv4_prefill_chunk(
        self,
        layer_idx: int,
        k_new_bhsd: torch.Tensor,
        v_new_bhsd: torch.Tensor,
        *,
        valid_mask_2d: torch.Tensor | None = None,
        new_counts: tuple[int, ...] | None = None,
    ) -> KV4LayerBuffer:
        """Append warm-cache prefill chunk without re-quantizing existing packed groups `[0, old_ng)`."""
        if self.corrupted:
            raise ConfigValidationError("LayeredCache was marked corrupted by a prior aborted forward pass.")
        bsz, h_kv, seq_len, head_dim = k_new_bhsd.shape
        prev_sc = self._sample_kv_lengths[layer_idx] or ((self._layer_lengths[layer_idx],) * bsz)
        add_sc = tuple(int(c) for c in new_counts) if new_counts is not None else ((seq_len,) * bsz)
        tot_max = max((a + b for a, b in zip(prev_sc, add_sc)), default=0)
        if self._mode == "static" and self._max_cache_len_val is not None and tot_max > self._max_cache_len_val:
            raise ConfigValidationError(
                f"Static KV-4bit cache overflow at layer {layer_idx}: warm prefill len {tot_max} > max_cache_len {self._max_cache_len_val}."
            )
        buf = self.ensure_kv4_buffer(
            layer_idx,
            batch_size=bsz,
            num_kv_heads=h_kv,
            head_dim=head_dim,
            min_tokens=tot_max if self._mode == "static" else (tot_max + 16),
            dtype=k_new_bhsd.dtype,
            device=k_new_bhsd.device,
        )
        max_len, eff_counts = append_prefill_chunk_into_kv4_ref(
            buf,
            k_new_bhsd,
            v_new_bhsd,
            prev_counts=prev_sc,
            valid_mask_2d=valid_mask_2d,
            new_counts=add_sc,
        )
        self._layer_lengths[layer_idx] = max_len
        self._sample_kv_lengths[layer_idx] = eff_counts
        self._kv_valid_mask[layer_idx] = None
        return buf

    def dequant_kv4_prefix(
        self, layer_idx: int, *, out_dtype: torch.dtype | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """Transiently dequantize packed + ring prefix for Warm-Cache multi-turn Prefill."""
        buf = self._kv4_buffers[layer_idx]
        max_len = self._layer_lengths[layer_idx]
        if buf is None or max_len <= 0:
            return None
        return dequant_kv4_layer_ref(buf, max_len=max_len, out_dtype=out_dtype)

    def commit_kv4_decode_step(
        self,
        layer_idx: int,
        k_bhsd: torch.Tensor,
        v_bhsd: torch.Tensor,
        *,
        prefer_ref: bool = False,
    ) -> KV4LayerBuffer:
        """Append single Decode token into ring buffer and predicate-flush oldest `G` tokens (zero-sync)."""
        if self.corrupted:
            raise ConfigValidationError("LayeredCache was marked corrupted by a prior aborted forward pass.")
        bsz, h_kv, _, head_dim = k_bhsd.shape
        next_len = self._layer_lengths[layer_idx] + 1
        if self._mode == "static" and self._max_cache_len_val is not None and next_len > self._max_cache_len_val:
            raise ConfigValidationError(
                f"Static KV-4bit cache overflow at layer {layer_idx}: decode len {next_len} > max_cache_len {self._max_cache_len_val}."
            )
        buf = self.ensure_kv4_buffer(
            layer_idx,
            batch_size=bsz,
            num_kv_heads=h_kv,
            head_dim=head_dim,
            min_tokens=next_len,
            dtype=k_bhsd.dtype,
            device=k_bhsd.device,
        )
        if not prefer_ref and k_bhsd.is_cuda:
            kv4_ring_flush_accel(buf, k_bhsd, v_bhsd)
        else:
            append_decode_step_kv4_ref(buf, k_bhsd, v_bhsd)
        self._layer_lengths[layer_idx] = next_len
        if self._sample_kv_lengths[layer_idx] is not None:
            self._sample_kv_lengths[layer_idx] = tuple(c + 1 for c in self._sample_kv_lengths[layer_idx])  # type: ignore[union-attr]
        return buf

    def kv_memory_bytes(self) -> int:
        """Return exact physical bytes currently allocated across float `_k_store/_v_store` & KV-4bit side-cars."""
        total = 0
        for i in range(len(self._layer_lengths)):
            qb = self._kv4_buffers[i]
            if qb is not None:
                total += qb.memory_bytes()
            else:
                ks, vs = self._k_store[i], self._v_store[i]
                if ks is not None:
                    total += int(ks.numel()) * int(ks.element_size())
                if vs is not None:
                    total += int(vs.numel()) * int(vs.element_size())
        return total

    def _set_static_or_dyn_tags(self, layer_idx: int, tags_2d: torch.Tensor, cap: int) -> None:
        bsz, l_in = int(tags_2d.shape[0]), int(tags_2d.shape[1])
        buf = self._kv_scope_tags[layer_idx]
        if self._static_tags_allocated[layer_idx] and buf is not None and tuple(buf.shape) == (bsz, cap):
            buf.zero_()
            if l_in > 0:
                buf[:, :l_in].copy_(tags_2d[:, :l_in])
        else:
            self._kv_scope_tags[layer_idx] = tags_2d

    def _set_static_or_dyn_src_pos(self, layer_idx: int, pos_2d: torch.Tensor, cap: int) -> None:
        bsz, l_in = int(pos_2d.shape[0]), int(pos_2d.shape[1])
        buf = self._kv_src_pos[layer_idx]
        if self._static_pos_allocated[layer_idx] and buf is not None and tuple(buf.shape) == (bsz, cap):
            buf.zero_()
            if l_in > 0:
                buf[:, :l_in].copy_(pos_2d[:, :l_in])
        else:
            self._kv_src_pos[layer_idx] = pos_2d

    def ensure_static_metadata_buffers(
        self,
        *,
        batch_size: int,
        device: torch.device,
        tag_layers: Iterable_Int = (),
        pos_layers: Iterable_Int = (),
    ) -> None:
        if self._mode != "static" or self._max_cache_len_val is None:
            return
        cap = self._max_cache_len_val
        for l_idx in tag_layers:
            cur = self._kv_scope_tags[l_idx]
            if not self._static_tags_allocated[l_idx] or cur is None or tuple(cur.shape) != (batch_size, cap) or cur.device != device:
                buf = torch.zeros((batch_size, cap), dtype=torch.int8, device=device)
                if cur is not None:
                    c2 = cur.unsqueeze(0) if cur.ndim == 1 else cur
                    u = min(cap, int(c2.shape[1]))
                    buf[:, :u].copy_(c2.to(device).expand(batch_size, -1)[:, :u])
                self._kv_scope_tags[l_idx] = buf
                self._static_tags_allocated[l_idx] = True
        for l_idx in pos_layers:
            cur = self._kv_src_pos[l_idx]
            if not self._static_pos_allocated[l_idx] or cur is None or tuple(cur.shape) != (batch_size, cap) or cur.device != device:
                buf = torch.zeros((batch_size, cap), dtype=torch.int32, device=device)
                if cur is not None:
                    c2 = cur.unsqueeze(0) if cur.ndim == 1 else cur
                    u = min(cap, int(c2.shape[1]))
                    buf[:, :u].copy_(c2.to(device=device, dtype=torch.int32).expand(batch_size, -1)[:, :u])
                self._kv_src_pos[l_idx] = buf
                self._static_pos_allocated[l_idx] = True

    def advance_host_decode_step(self, writes_kv: tuple[bool, ...], clock_delta: int = 1) -> None:
        """Advance Python host-side KV lengths & `logical_clock` after a `CUDAGraph.replay()`."""
        self._logical_clock += int(clock_delta)
        if self._src_clk_samples is not None:
            self._src_clk_samples = tuple(c + int(clock_delta) for c in self._src_clk_samples)
        for l_idx, writes in enumerate(writes_kv):
            if writes and l_idx < len(self._layer_lengths):
                self._layer_lengths[l_idx] += 1
                if self._sample_kv_lengths[l_idx] is not None:
                    self._sample_kv_lengths[l_idx] = tuple(c + 1 for c in self._sample_kv_lengths[l_idx])  # type: ignore[union-attr]

    def adopt_dynamic_prefix(self, src: LayeredCache) -> LayeredCache:
        return adopt_dynamic_prefix_impl(self, src)

    def to_static(self, max_cache_len: int) -> LayeredCache:
        """Convert a `"dynamic"` Prefill cache in-place into fixed-capacity `"static"` mode for Decode."""
        if max_cache_len <= 0:
            raise ConfigValidationError(f"max_cache_len must be positive, got {max_cache_len}.")
        if self._mode == "static":
            if self._max_cache_len_val != max_cache_len:
                raise ConfigValidationError(
                    f"LayeredCache is already static with max_cache_len={self._max_cache_len_val} != {max_cache_len}."
                )
            return self
        snap = LayeredCache(
            layer_state_types=self._layer_state_types, mode="dynamic", kv_quant_specs=self._kv_quant_specs
        )
        snap._k_store, snap._v_store = list(self._k_store), list(self._v_store)
        snap._kv4_buffers = list(self._kv4_buffers)
        snap._layer_lengths = list(self._layer_lengths)
        snap._kv_valid_mask = list(self._kv_valid_mask)
        snap._sample_kv_lengths = list(self._sample_kv_lengths)
        snap._kv_scope_tags = list(self._kv_scope_tags)
        snap._kv_src_pos = list(self._kv_src_pos)
        snap._kv_mass = list(self._kv_mass)
        snap._recurrent_states = list(self._recurrent_states)
        snap._logical_clock = self._logical_clock
        snap.rope_deltas = self.rope_deltas
        snap._had_vis_sample = self._had_vis_sample
        snap._had_media_sample = self._had_media_sample
        snap._src_clk_samples = self._src_clk_samples
        snap.corrupted = self.corrupted

        self._mode = "static"
        self._max_cache_len_val = int(max_cache_len)
        self._k_store = [None] * len(self._layer_state_types)
        self._v_store = [None] * len(self._layer_state_types)
        self._kv4_buffers = [None] * len(self._layer_state_types)
        self._seqused_k_gpu = [None] * len(self._layer_state_types)
        self._kv_mass = [None] * len(self._layer_state_types)
        return self.adopt_dynamic_prefix(snap)

    def get_kv_scope_tags(self, layer_idx: int) -> torch.Tensor | None:
        t = self._kv_scope_tags[layer_idx]
        if t is not None and t.ndim == 2 and t.shape[0] == 1:
            return t[0]
        return t

    def get_kv_scope_tags_2d(self, layer_idx: int) -> torch.Tensor | None:
        t = self._kv_scope_tags[layer_idx]
        if t is not None and t.ndim == 1:
            return t.unsqueeze(0)
        return t

    def append_kv_scope_tags(self, layer_idx: int, new_tags: torch.Tensor, *, advance_static: bool = False) -> None:
        """Append 1D `[L_new]` or 2D `[B, L_new]` `int8` token scope tags for `layer_idx`."""
        t = new_tags.to(dtype=torch.int8)
        t2 = t.unsqueeze(0) if t.ndim == 1 else t
        if self._static_tags_allocated[layer_idx] and self._kv_scope_tags[layer_idx] is not None:
            buf = self._kv_scope_tags[layer_idx]
            assert buf is not None
            bsz, step_len = int(t2.shape[0]), int(t2.shape[1])
            cur = self.get_seqused_k(layer_idx, buf.device, bsz).to(torch.int64)
            base = cur if not advance_static else (cur - step_len).clamp(min=0)
            pos = base[:, None] + torch.arange(step_len, device=buf.device, dtype=torch.int64)[None, :]
            buf.scatter_(1, pos, t2.to(buf.device))
            return
        prev = self.get_kv_scope_tags_2d(layer_idx)
        if prev is None:
            used_before = self._layer_lengths[layer_idx]
            if used_before > 0:
                prev = torch.ones((t2.shape[0], used_before), dtype=torch.int8, device=t2.device)
        if prev is not None and prev.shape[0] != t2.shape[0]:
            prev = prev.expand(t2.shape[0], -1)
        self._kv_scope_tags[layer_idx] = t2 if prev is None else torch.cat([prev.to(t2.device), t2], dim=1)

    def get_kv_src_pos_2d(self, layer_idx: int) -> torch.Tensor | None:
        p = self._kv_src_pos[layer_idx]
        if p is not None and p.ndim == 1:
            return p.unsqueeze(0)
        return p

    def append_kv_src_pos(self, layer_idx: int, new_pos: torch.Tensor, *, advance_static: bool = False) -> None:
        """Append 1D `[L_new]` or 2D `[B, L_new]` `int32` pre-prune source positions for `layer_idx`."""
        p = new_pos.to(dtype=torch.int32)
        p2 = p.unsqueeze(0) if p.ndim == 1 else p
        if self._static_pos_allocated[layer_idx] and self._kv_src_pos[layer_idx] is not None:
            buf = self._kv_src_pos[layer_idx]
            assert buf is not None
            bsz, step_len = int(p2.shape[0]), int(p2.shape[1])
            cur = self.get_seqused_k(layer_idx, buf.device, bsz).to(torch.int64)
            base = cur if not advance_static else (cur - step_len).clamp(min=0)
            pos = base[:, None] + torch.arange(step_len, device=buf.device, dtype=torch.int64)[None, :]
            buf.scatter_(1, pos, p2.to(buf.device))
            return
        prev = self.get_kv_src_pos_2d(layer_idx)
        if prev is None:
            used_before = self._layer_lengths[layer_idx]
            if used_before > 0:
                prev = torch.arange(used_before, dtype=torch.int32, device=p2.device).unsqueeze(0).expand(p2.shape[0], -1)
        if prev is not None and prev.shape[0] != p2.shape[0]:
            prev = prev.expand(p2.shape[0], -1)
        self._kv_src_pos[layer_idx] = p2 if prev is None else torch.cat([prev.to(p2.device), p2], dim=1)

    def append_kv_mass(self, layer_idx: int, new_mass: torch.Tensor) -> None:
        """Append `[B, L_new]` `float32` pre-update KV token mass for `layer_idx`."""
        m = new_mass.to(dtype=torch.float32)
        m2 = m.unsqueeze(0) if m.ndim == 1 else m
        bsz = int(m2.shape[0])
        used_before = self._layer_lengths[layer_idx]
        prev = self._kv_mass[layer_idx]
        if prev is not None and int(prev.shape[-1]) >= used_before:
            pm = prev[:, :used_before].to(m2.device).expand(bsz, -1)
        elif used_before > 0:
            pm = torch.ones((bsz, used_before), dtype=torch.float32, device=m2.device)
        else:
            pm = None
        self._kv_mass[layer_idx] = m2 if pm is None else torch.cat([pm, m2], dim=1)

    def get_sample_kv_lengths(self, layer_idx: int) -> tuple[int, ...] | None:
        return self._sample_kv_lengths[layer_idx]

    def append_kv_valid_mask(
        self,
        layer_idx: int,
        step_valid_2d: torch.Tensor,
        sample_step_counts: tuple[int, ...] | None = None,
    ) -> None:
        """Append `[B, q_len]` boolean KV validity mask and advance host per-sample KV counts (BEFORE or WITH update)."""
        v2 = step_valid_2d.to(dtype=torch.bool)
        bsz, step_len = int(v2.shape[0]), int(v2.shape[1])
        prev = self._kv_valid_mask[layer_idx]
        if prev is None:
            prev_len = self._layer_lengths[layer_idx]
            if prev_len > 0:
                prev = torch.ones((bsz, prev_len), dtype=torch.bool, device=v2.device)
        self._kv_valid_mask[layer_idx] = v2 if prev is None else torch.cat([prev.to(v2.device), v2], dim=1)
        if sample_step_counts is not None:
            prev_sc = self._sample_kv_lengths[layer_idx]
            if prev_sc is None:
                base_len = 0 if prev is None else int(prev.shape[1])
                prev_sc = (base_len,) * bsz
            self._sample_kv_lengths[layer_idx] = tuple(a + b for a, b in zip(prev_sc, sample_step_counts))
        else:
            prev_sc = self._sample_kv_lengths[layer_idx]
            if prev_sc is not None:
                self._sample_kv_lengths[layer_idx] = tuple(a + step_len for a in prev_sc)

    def enable_loop_cache(self, max_rounds: int) -> LoopCacheManager:
        if self._loop_cache is None or self._loop_cache.max_rounds != int(max_rounds):
            self._loop_cache = LoopCacheManager(int(max_rounds))
        return self._loop_cache

    @property
    def loop_cache(self) -> LoopCacheManager | None:
        return self._loop_cache

    def get_recurrent_state(self, layer_idx: int) -> RecurrentLayerState | None:
        if not 0 <= layer_idx < len(self._recurrent_states):
            return None
        rec = self._recurrent_states[layer_idx]
        return rec if (rec is not None and rec.initialized) else None

    def get_recurrent_pool_slot(self, layer_idx: int) -> RecurrentLayerState | None:
        if not 0 <= layer_idx < len(self._recurrent_states):
            return None
        return self._recurrent_states[layer_idx]

    def set_recurrent_state(
        self,
        layer_idx: int,
        conv_state: torch.Tensor,
        recurrent_state: torch.Tensor,
        *,
        initialized: bool = True,
    ) -> RecurrentLayerState:
        if self.corrupted:
            raise ConfigValidationError(
                "LayeredCache was marked corrupted by a prior aborted forward pass; reset or create a new cache."
            )
        if self._layer_state_types[layer_idx] != "recurrent_conv_state":
            raise ConfigValidationError(
                f"Layer {layer_idx} has state_kind={self._layer_state_types[layer_idx]!r}, not 'recurrent_conv_state'."
            )
        cur = self._recurrent_states[layer_idx]
        if (
            cur is not None
            and (self._mode == "static" or cur.static_allocated)
            and tuple(cur.conv_state.shape) == tuple(conv_state.shape)
            and tuple(cur.recurrent_state.shape) == tuple(recurrent_state.shape)
            and cur.conv_state.device == conv_state.device
        ):
            if cur.conv_state.data_ptr() != conv_state.data_ptr():
                cur.conv_state.copy_(conv_state.to(dtype=cur.conv_state.dtype))
            if cur.recurrent_state.data_ptr() != recurrent_state.data_ptr():
                cur.recurrent_state.copy_(recurrent_state.to(dtype=cur.recurrent_state.dtype))
            cur.initialized = initialized
            return cur
        rec = RecurrentLayerState(
            conv_state=conv_state,
            recurrent_state=recurrent_state,
            static_allocated=(self._mode == "static"),
            initialized=initialized,
        )
        self._recurrent_states[layer_idx] = rec
        return rec

    def ensure_static_recurrent_buffers(
        self,
        layer_idx: int,
        *,
        batch_size: int,
        conv_dim: int,
        conv_kernel: int,
        num_v_heads: int,
        k_head_dim: int,
        v_head_dim: int,
        conv_dtype: torch.dtype,
        device: torch.device,
        state_dtype: torch.dtype = torch.float32,
    ) -> RecurrentLayerState:
        """Allocate or preserve fixed-address `(conv_state, recurrent_state)` pools for CUDA Graph Decode."""
        c_shape = (batch_size, conv_dim, max(1, conv_kernel - 1))
        r_shape = (batch_size, num_v_heads, k_head_dim, v_head_dim)
        cur = self._recurrent_states[layer_idx]
        if (
            cur is not None
            and cur.static_allocated
            and tuple(cur.conv_state.shape) == c_shape
            and tuple(cur.recurrent_state.shape) == r_shape
            and cur.conv_state.device == device
        ):
            return cur
        c_buf = torch.zeros(c_shape, dtype=conv_dtype, device=device)
        r_buf = torch.zeros(r_shape, dtype=state_dtype, device=device)
        init_flag = False
        if cur is not None and cur.initialized:
            c_buf.copy_(cur.conv_state.to(device=device, dtype=conv_dtype))
            r_buf.copy_(cur.recurrent_state.to(device=device, dtype=state_dtype))
            init_flag = True
        rec = RecurrentLayerState(conv_state=c_buf, recurrent_state=r_buf, static_allocated=True, initialized=init_flag)
        self._recurrent_states[layer_idx] = rec
        return rec

    def snapshot_recurrent_states(self) -> dict[int, tuple[torch.Tensor, torch.Tensor, bool]]:
        return {
            i: rec.snapshot_tuple()
            for i, rec in enumerate(self._recurrent_states)
            if rec is not None
        }

    def restore_recurrent_states(self, snap: dict[int, tuple[torch.Tensor, torch.Tensor, bool]]) -> None:
        for i, tup in snap.items():
            rec = self._recurrent_states[i]
            if rec is not None:
                rec.restore_tuple(tup)

    def apply_kv_prune(self, layer_idx: int, action: KVPrune) -> OpExecutionCount:
        """Fast-lane non-sequence-changing KV eviction/merge on `layer_idx` (`logical_clock` unchanged)."""
        return apply_kv_prune_impl(self, layer_idx, action)

    def get_kv_valid_mask(self, layer_idx: int) -> torch.Tensor | None:
        return self._kv_valid_mask[layer_idx]

    def set_kv_valid_mask(self, layer_idx: int, mask: torch.Tensor | None) -> None:
        self._kv_valid_mask[layer_idx] = mask

    def build_static_additive_mask(
        self,
        layer_idx: int,
        q_len: int,
        *,
        batch_size: int,
        dtype: torch.dtype,
        device: torch.device,
        q_valid_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        return build_static_additive_mask_impl(
            self, layer_idx, q_len, batch_size=batch_size, dtype=dtype, device=device, q_valid_mask=q_valid_mask
        )

    def update(
        self,
        key_states: torch.Tensor,
        value_states: torch.Tensor,
        layer_idx: int,
        cache_kwargs: dict[str, Any] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Append `[B, H_kv, q_len, D]` states to `layer_idx` using physical layer cursors."""
        advance_host = True if cache_kwargs is None else bool(cache_kwargs.get("advance_host", True))
        if self.corrupted:
            raise ConfigValidationError(
                "LayeredCache was marked corrupted by a prior aborted forward pass; reset or create a new cache."
            )
        if self._layer_state_types[layer_idx] != "token_kv_cache":
            raise ConfigValidationError(
                f"Layer {layer_idx} has state_kind={self._layer_state_types[layer_idx]!r}, not 'token_kv_cache'."
            )
        if self.is_kv_quant_layer(layer_idx):
            raise BackendCapabilityError(
                f"Layer {layer_idx} uses KV-4bit side-car storage; float LayeredCache.update() is forbidden."
            )

        bsz, _, q_len, _ = key_states.shape
        dev = key_states.device
        if advance_host and q_len > 0 and (self._step_valid_hint is not None or self._kv_valid_mask[layer_idx] is not None):
            if self._step_valid_hint is not None and tuple(self._step_valid_hint[0].shape) == (bsz, q_len):
                v_step, sc_step = self._step_valid_hint
            else:
                v_step = torch.ones((bsz, q_len), dtype=torch.bool, device=dev)
                sc_step = (q_len,) * bsz
            self.append_kv_valid_mask(layer_idx, v_step.to(dev), sc_step)

        if self._mode == "dynamic":
            prev_k = self._k_store[layer_idx]
            prev_v = self._v_store[layer_idx]
            if prev_k is None or prev_v is None:
                new_k, new_v = key_states, value_states
            else:
                if prev_k.device != dev:
                    prev_k, prev_v = prev_k.to(dev), prev_v.to(dev)
                new_k = torch.cat([prev_k, key_states], dim=2)
                new_v = torch.cat([prev_v, value_states], dim=2)
            self._k_store[layer_idx] = new_k
            self._v_store[layer_idx] = new_v
            self._layer_lengths[layer_idx] += q_len
            return new_k, new_v

        return update_static_kv_impl(self, key_states, value_states, layer_idx, advance_host=advance_host)

    def reset_cache(self) -> None:
        n_layers = len(self._layer_lengths)
        self._logical_clock = 0
        if self._logical_clock_buf is not None:
            self._logical_clock_buf.zero_()
        for i in range(n_layers):
            self._layer_lengths[i] = 0
            if self._mode == "dynamic":
                self._k_store[i] = None
                self._v_store[i] = None
                self._seqused_k_gpu[i] = None
                self._kv_scope_tags[i] = None
                self._kv_src_pos[i] = None
                self._static_tags_allocated[i] = False
                self._static_pos_allocated[i] = False
            else:
                if self._k_store[i] is not None:
                    self._k_store[i].zero_()
                if self._v_store[i] is not None:
                    self._v_store[i].zero_()
                if self._seqused_k_gpu[i] is not None:
                    self._seqused_k_gpu[i].zero_()
                if self._static_tags_allocated[i] and self._kv_scope_tags[i] is not None:
                    self._kv_scope_tags[i].zero_()
                else:
                    self._kv_scope_tags[i] = None
                if self._static_pos_allocated[i] and self._kv_src_pos[i] is not None:
                    self._kv_src_pos[i].zero_()
                else:
                    self._kv_src_pos[i] = None
            self._kv_valid_mask[i] = None
            self._sample_kv_lengths[i] = None
            self._kv_mass[i] = None
            rec = self._recurrent_states[i]
            if self._mode == "static" and rec is not None and rec.static_allocated:
                rec.zero_in_place()
            else:
                self._recurrent_states[i] = None
            qb = self._kv4_buffers[i]
            if self._mode == "static" and qb is not None and qb.static_allocated:
                qb.zero_in_place()
            else:
                self._kv4_buffers[i] = None
        if self._loop_cache is not None:
            self._loop_cache.reset()
        self.request_state = None
        self.rope_deltas = None
        self.corrupted = False
        self._step_valid_hint = None
        self._had_vis_sample = None
        self._had_media_sample = None
        self._src_clk_samples = None
        self._stream_chunk_idx = 0
        self._stream_media_offset = 0
        self._stream_chunk_offset = 0
        self._last_dg_clock: int | None = None


__all__ = ["LayeredCache"]
