# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Pure-stdlib OmniSpeed structured exception hierarchy (zero `torch` import).

Layer L1 (`omnispeed.core`): depends ONLY on Python standard library so cold CLI
preflight and `omnispeed.register_modality(...)` never trigger `import torch`.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations


class OmniSpeedError(Exception):
    """Base structured exception for OmniSpeed."""

    stage: str = "general"


class ConfigValidationError(OmniSpeedError):
    """Raised when recipe, action, or input arguments violate contracts."""

    stage = "config"


class PlanConflictError(OmniSpeedError):
    """Raised during `bind()` when placements, phases, or states conflict."""

    stage = "bind"


class PatchConflictError(OmniSpeedError):
    """Raised on duplicate mounting, unexpected patch mutation, or deepcopy."""

    stage = "patch"


class UnsupportedGenerationModeError(OmniSpeedError):
    """Raised when `generate()` or cache arguments request unsupported modes."""

    stage = "runtime"


class BackendCapabilityError(OmniSpeedError):
    """Raised when a requested physical backend cannot satisfy state contracts."""

    stage = "backend"


__all__ = [
    "BackendCapabilityError",
    "ConfigValidationError",
    "OmniSpeedError",
    "PatchConflictError",
    "PlanConflictError",
    "UnsupportedGenerationModeError",
]
