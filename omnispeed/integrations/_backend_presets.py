# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Canonical 5-key backend preset registry shared by `omnispeed.integrations` and `omnispeed.cli`.

Layer L5 (`omnispeed.integrations`): strictly stdlib-only (zero `torch`, zero `yaml`, zero
third-party imports) so cold CLI preflight and integration bridges share `BACKEND_PRESETS`
without creating a `cli <-> integrations` import cycle.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from typing import Any

# Canonical 5 backend presets shared across `train | eval | profile | analyze`.
BACKEND_PRESETS: dict[str, dict[str, Any]] = {
    "native": {
        "mount_omnispeed": False,
        "prefer_ref": False,
        "cache_mode": "dynamic",
        "decode_graph": False,
        "fuse_projections": False,
        "llm_layout": "padded_3d",
        "simulate": False,
    },
    "ref": {
        "mount_omnispeed": True,
        "prefer_ref": True,
        "cache_mode": "dynamic",
        "decode_graph": False,
        "fuse_projections": False,
        "llm_layout": "padded_3d",
        "simulate": False,
    },
    "eager": {
        "mount_omnispeed": True,
        "prefer_ref": False,
        "cache_mode": "dynamic",
        "decode_graph": False,
        "fuse_projections": False,
        "llm_layout": "padded_3d",
        "simulate": False,
    },
    "full": {
        "mount_omnispeed": True,
        "prefer_ref": False,
        "cache_mode": "static",
        "decode_graph": "auto",
        "fuse_projections": True,
        "llm_layout": "auto",
        "simulate": False,
    },
    "simulated": {
        "mount_omnispeed": True,
        "prefer_ref": False,
        "cache_mode": "static",
        "decode_graph": "auto",
        "fuse_projections": True,
        "llm_layout": "auto",
        "simulate": True,
    },
}

__all__ = ["BACKEND_PRESETS"]
