# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Pure-PyTorch `GatedDeltaNet` (`3:1` hybrid linear attention) reference & autograd math facade.

Layer L1 (`omnispeed.core`): delegates pure kernel math to L0 (`omnispeed._kernels.gdn`).
Provenance: Clean-room mathematical implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from omnispeed._kernels.gdn import (
    causal_conv1d_prefill_ref,
    causal_conv1d_step_ref,
    chunk_gated_delta_rule_ref,
    compute_gdn_gates,
    gdn_l2norm,
    recurrent_gated_delta_step_ref,
    rms_norm_gated,
    rms_norm_zero_centered,
)

__all__ = [
    "causal_conv1d_prefill_ref",
    "causal_conv1d_step_ref",
    "chunk_gated_delta_rule_ref",
    "compute_gdn_gates",
    "gdn_l2norm",
    "recurrent_gated_delta_step_ref",
    "rms_norm_gated",
    "rms_norm_zero_centered",
]
