# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Internal HuggingFace `Cache` bridge for `LayeredCache`.

Lazily imported ONLY when mounting onto a HuggingFace `transformers` model so that
`omnispeed.core` and top-level `import omnispeed` remain 100% `transformers`-free.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence

import torch
from transformers.cache_utils import Cache

from omnispeed.core.state import LayeredCache
from omnispeed.core.types import LayerStateKind, UnsupportedGenerationModeError


class _HFLayeredCache(LayeredCache, Cache):
    """Dual-inheriting cache satisfying both `isinstance(..., LayeredCache)` and `isinstance(..., Cache)`."""

    def __init__(
        self,
        num_layers: int | None = None,
        *,
        layer_state_types: Sequence[LayerStateKind] | None = None,
        mode: str = "dynamic",
        max_cache_len: int | None = None,
        kv_quant_specs: Mapping[int, Any] | None = None,
    ) -> None:
        LayeredCache.__init__(
            self,
            num_layers=num_layers,
            layer_state_types=list(layer_state_types) if layer_state_types is not None else None,
            mode=mode,  # type: ignore[arg-type]
            max_cache_len=max_cache_len,
            kv_quant_specs=kv_quant_specs,
        )
        Cache.__init__(self, layers=[])

    @property
    def is_compileable(self) -> bool:
        # Must remain False so HF `GenerationMixin` does not pre-build Layer-0 4D masks
        # or auto-wrap `forward` in recompile-prone `torch.compile`.
        return False

    @property
    def is_initialized(self) -> bool:
        return self._logical_clock > 0 or any(length > 0 for length in self._layer_lengths)

    @property
    def is_sliding(self) -> list[bool]:
        return [False] * len(self._layer_lengths)

    @property
    def max_batch_size(self) -> int | None:
        for k_tensor in self._k_store:
            if k_tensor is not None:
                return int(k_tensor.shape[0])
        for qb in self._kv4_buffers:
            if qb is not None:
                return qb.batch_size
        return None

    @property
    def max_cache_len(self) -> int | None:
        return self._max_cache_len_val

    def __len__(self) -> int:
        return len(self._layer_lengths)

    def __getitem__(self, layer_idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        if not 0 <= layer_idx < len(self._layer_lengths):
            raise IndexError(f"Layer index {layer_idx} out of range for LayeredCache of {len(self._layer_lengths)} layers.")
        k_t = self._k_store[layer_idx]
        v_t = self._v_store[layer_idx]
        if k_t is None or v_t is None:
            raise KeyError(f"Layer {layer_idx} has no cached KV tensors.")
        if self._mode == "static":
            cur_len = self._layer_lengths[layer_idx]
            return k_t[:, :cur_len].transpose(1, 2), v_t[:, :cur_len].transpose(1, 2)
        return k_t, v_t

    def __bool__(self) -> bool:
        return True

    def get_max_cache_shape(self, layer_idx: int = 0) -> int | None:
        del layer_idx
        return self._max_cache_len_val if self._mode == "static" else None

    def get_mask_sizes(self, cache_position: torch.Tensor, layer_idx: int) -> tuple[int, int]:
        if self._mode == "static" and self._max_cache_len_val is not None:
            return self._max_cache_len_val, 0
        return self.layer_length(layer_idx) + int(cache_position.shape[0]), 0

    def reset(self) -> None:
        self.reset_cache()

    def crop(self, max_length: int) -> None:
        del max_length
        raise UnsupportedGenerationModeError("crop() is not supported on heterogeneous LayeredCache.")

    def batch_repeat_interleave(self, repeats: int) -> None:
        if repeats == 1:
            return
        raise UnsupportedGenerationModeError(
            "batch_repeat_interleave(repeats > 1) is not supported in Slice 1a."
        )

    def batch_select_indices(self, indices: torch.Tensor) -> None:
        del indices
        raise UnsupportedGenerationModeError("batch_select_indices() is not supported in Slice 1a.")

    def reorder_cache(self, beam_idx: torch.LongTensor) -> None:
        del beam_idx
        raise UnsupportedGenerationModeError("Beam search reorder_cache() is not supported in Slice 1a.")


__all__ = ["_HFLayeredCache"]
