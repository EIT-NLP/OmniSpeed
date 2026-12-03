# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Lazy, framework-free public surface for compression primitives."""

import importlib

_EXPORTS = {
    "scoring": ("attn_importance", "feature_salience", "cosine_redundancy"),
    "selection": ("topk_preserve_order", "batch_indices_to_flat", "maxmin_diversity_select",
                  "submodular_coverage_select", "segmentwise_select_by_ids"),
    "merging": ("MergePlan", "bipartite_soft_match_merge", "anchor_recycle_merge"),
    "budget": ("allocate_modality_budget", "stage_layer_schedule", "resolve_eligible_layers",
               "allocate_segment_budget"),
    "routing": ("calibrate_op_skip_plan",),
    "reuse": ("carrier_update_share", "patch_recompute_or_reuse"),
    "_routing_ops": ("dynamic_token_route_mask", "hilbert_order_2d", "core_neuron_select"),
    "_image_ops": ("dpp_select", "mad_adaptive_select", "cluster_merge", "multiscale_pool_or_quadtree", "sads_select"),
    "_video_ops": ("temporal_change", "adjacent_similarity_merge", "dynamic_semantic_chunk"),
    "_omni_ops": ("cross_modal_cosine", "temporal_linear_cka"),
}
__all__ = list(_EXPORTS) + [name for names in _EXPORTS.values() for name in names]


def __getattr__(name):
    for module, names in _EXPORTS.items():
        if name == module or name in names:
            loaded = importlib.import_module(f"{__name__}.{module}")  # check_public: allow-dynamic-import
            value = loaded if name == module else getattr(loaded, name)
            globals()[name] = value
            return value
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted(set(globals()) | set(__all__))
