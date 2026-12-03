# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""L0 private kernel primitives (`omnispeed._kernels`) with paired `*_ref` and `*_accel` implementations.

Layer L0 (`omnispeed._kernels`): STRICTLY ZERO `omnispeed.*` imports!
Depends ONLY on Python standard library, `torch`, and function-local lazy `triton` imports.
Each kernel family exposes paired pure-PyTorch `*_ref` and hardware-accelerated `*_accel`
functions for independent Kernel-RSI benchmarking and verification.

Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

__all__ = ["gdn", "int4", "kv4"]
