# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Pure-host calibration for static operation skipping."""

import math
from typing import Mapping, Sequence

__all__ = ["calibrate_op_skip_plan"]


def calibrate_op_skip_plan(
    layer_importance: Mapping[int, float] | Mapping[tuple[int, str], float], *,
    target_skip_count: int | None = None, threshold: float | None = None,
    protected_layers: Sequence[int] = (0,),
) -> dict[int, tuple[str, ...]]:
    """Pick least-important eligible operations, breaking ties by layer/target.

    Integer keys mean block; tuple keys name block, attn, or ffn. Threshold
    is inclusive and filters candidates before target_skip_count is applied.
    A block key and sublayer keys on the same layer are ambiguous and rejected.
    Values must already be host floats (offline calibration, no tensor reads).
    """
    if target_skip_count is None and threshold is None:
        raise ValueError("provide target_skip_count or threshold")
    if target_skip_count is not None and (
        isinstance(target_skip_count, bool) or not isinstance(target_skip_count, int) or target_skip_count < 0
    ):
        raise ValueError("target_skip_count must be a nonnegative integer")
    if threshold is not None and (
        isinstance(threshold, bool) or not isinstance(threshold, (int, float)) or not math.isfinite(threshold)
    ):
        raise ValueError("threshold must be a finite host number")
    protected: set[int] = set()
    for p in protected_layers:
        if isinstance(p, bool) or not isinstance(p, int):
            raise ValueError(f"protected_layers must contain integers, got {p!r}")
        protected.add(p)
    candidates = []
    targets: dict[int, set[str]] = {}
    for key, value in layer_importance.items():
        if isinstance(key, int) and not isinstance(key, bool):
            layer, target = key, "block"
        elif isinstance(key, tuple) and len(key) == 2:
            layer, target = key
        else:
            raise ValueError(f"invalid operation key {key!r}")
        if isinstance(layer, bool) or not isinstance(layer, int) or layer < 0 or target not in ("block", "attn", "ffn"):
            raise ValueError(f"invalid operation key {key!r}")
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError("importance values must be finite host numbers")
        prior = targets.setdefault(layer, set())
        if target in prior:
            raise ValueError(f"duplicate operation importance key for layer {layer} target {target!r}")
        prior.add(target)
        if "block" in prior and len(prior) > 1:
            raise ValueError("cannot mix block and sublayer importance on one layer")
        if layer not in protected and (threshold is None or value <= threshold):
            candidates.append((float(value), layer, target))
    candidates.sort()
    if target_skip_count is not None:
        if target_skip_count > len(candidates):
            raise ValueError("target_skip_count exceeds eligible operation count")
        candidates = candidates[:target_skip_count]
    result = {}
    for _, layer, target in sorted(candidates, key=lambda entry: (entry[1], entry[2])):
        result[layer] = result.get(layer, ()) + (target,)
    return result
