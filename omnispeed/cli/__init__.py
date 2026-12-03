# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Layer L5 (`omnispeed.cli`): sole four-command CLI (`train | eval | profile | analyze`)."""

from omnispeed.cli._preflight import BACKEND_PRESETS, PreflightResult, run_preflight
from omnispeed.cli.main import main

__all__ = [
    "BACKEND_PRESETS",
    "PreflightResult",
    "main",
    "run_preflight",
]
