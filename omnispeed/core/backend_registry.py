# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Dependency-inversion registry for quantized and specialized linear backends.

Layer L1 (`omnispeed.core`): depends ONLY on Python standard library and `torch`.
Allows L3 (`compressors`) and L5 (`integrations`, e.g. Humming) to register hardware
backends without cross-importing `backbones` or third-party packages at import time.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from typing import Any, Callable, Protocol

import torch

from omnispeed.core.types import BackendCapabilityError


class LinearBackend(Protocol):
    """Protocol for quantized, fused, or low-rank linear execution backends."""

    @property
    def scheme(self) -> str: ...

    @property
    def in_features(self) -> int: ...

    @property
    def out_features(self) -> int: ...

    @property
    def group_size(self) -> int: ...

    @property
    def supports_row_slice(self) -> bool: ...

    @property
    def supports_group_col_slice(self) -> bool: ...

    def __call__(
        self,
        x: torch.Tensor,
        *,
        in_sel: torch.Tensor | None = None,
        out_sel: torch.Tensor | None = None,
        x_is_compact: bool = False,
        prefer_ref: bool = False,
    ) -> torch.Tensor: ...


LinearBackendFactory = Callable[..., LinearBackend]
_BACKEND_REGISTRY: dict[str, LinearBackendFactory] = {}


def register_linear_backend(scheme: str, factory: LinearBackendFactory) -> None:
    key = scheme.strip().lower()
    if not key:
        raise ValueError("LinearBackend scheme must be non-empty.")
    _BACKEND_REGISTRY[key] = factory


def has_linear_backend(scheme: str) -> bool:
    return scheme.strip().lower() in _BACKEND_REGISTRY


def get_linear_backend_factory(scheme: str) -> LinearBackendFactory:
    key = scheme.strip().lower()
    if key not in _BACKEND_REGISTRY:
        raise BackendCapabilityError(
            f"Quantization/linear scheme {scheme!r} is not registered or supported on this environment "
            "(for Humming SM89/SM90+ WINT4+AFP8, call `omnispeed.integrations.humming.enable()` first)."
        )
    return _BACKEND_REGISTRY[key]


__all__ = [
    "LinearBackend",
    "LinearBackendFactory",
    "get_linear_backend_factory",
    "has_linear_backend",
    "register_linear_backend",
]
