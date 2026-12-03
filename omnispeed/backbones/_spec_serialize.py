# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Pure-stdlib JSON serializer for `ModelSpec.to_dict()` read-only capability catalogs.

Layer L2 (`omnispeed.backbones`): zero third-party or `torch` imports; keeps `spec.py`
compact while exporting a stable, JSON-serializable topology catalog.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


def _json_safe(val: Any) -> Any:
    if val is None or isinstance(val, (bool, int, float, str)):
        return val
    if isinstance(val, Mapping):
        return {str(k): _json_safe(v) for k, v in val.items()}
    if isinstance(val, (list, tuple)):
        return [_json_safe(v) for v in val]
    if isinstance(val, (set, frozenset)):
        return sorted((_json_safe(v) for v in val), key=str)
    return str(val)


def serialize_model_spec(spec: Any) -> dict[str, Any]:
    """Export `ModelSpec` into a pure JSON-serializable read-only capability dictionary."""
    components = {
        name: {
            "name": comp.name,
            "num_layers": int(comp.num_layers),
            "rope_seq_dim": int(comp.rope_seq_dim),
            "position_id_dims": int(comp.position_id_dims),
            "decoder_returns_tuple": bool(comp.decoder_returns_tuple),
            "stream_group": comp.stream_group,
            "stream_order": int(comp.stream_order),
            "is_frontend": bool(comp.is_frontend),
            "grid_locked": bool(comp.grid_locked),
            "ffn_is_gated": bool(comp.ffn_is_gated),
            "max_rounds": int(comp.max_rounds),
            "metadata": {str(k): _json_safe(v) for k, v in comp.metadata},
        }
        for name, comp in spec.components.items()
    }
    sites = {
        name: {
            "name": site.name,
            "component": site.component,
            "layer_idx": site.layer_idx,
            "kind": site.kind,
            "state_kind": site.state_kind,
            "merge_unit": int(site.merge_unit),
            "allow_token_prune_timings": list(site.allow_token_prune_timings),
            "tags": sorted(site.tags),
            "subunit_axis": list(site.subunit_axis) if site.subunit_axis is not None else None,
            "grid_locked": bool(site.grid_locked),
        }
        for name, site in spec.sites.items()
    }
    towers = [
        {
            "name": tower.name,
            "encoder_component": tower.encoder_component,
            "projector_component": tower.projector_component,
            "modalities": list(tower.modalities),
            "align_group": tower.align_group,
            "depends_on": list(tower.depends_on),
        }
        for tower in spec.towers
    ]
    projections = {
        name: {
            "axis_name": proj.axis_name,
            "dim": int(proj.dim),
            "num_units": int(proj.num_units),
            "unit_size": int(proj.unit_size),
            "alignment": int(proj.alignment),
            "interleaved_fields": list(proj.interleaved_fields),
            "coupled_projections": list(proj.coupled_projections),
            "segments": [
                {
                    "field": seg.field,
                    "offset": int(seg.offset),
                    "unit_stride": int(seg.unit_stride),
                    "width": int(seg.width),
                }
                for seg in proj.segments
            ],
            "role": proj.role,
            "quantizable": bool(proj.quantizable),
        }
        for name, proj in spec.projections.items()
    }
    side_paths = [
        {
            "name": sp.name,
            "kind": sp.kind,
            "source_domain": sp.source_domain,
            "export_sites": list(sp.export_sites),
            "inject_sites": list(sp.inject_sites),
            "allow_linear_merge": bool(sp.allow_linear_merge),
            "allow_custom_transform": bool(sp.allow_custom_transform),
            "active_by_default": bool(sp.active_by_default),
        }
        for sp in spec.side_paths
    ]
    loop_spec = (
        {
            "component": spec.loop_spec.component,
            "body_layers": list(spec.loop_spec.body_layers),
            "max_rounds": int(spec.loop_spec.max_rounds),
            "inject_h0_residual": bool(spec.loop_spec.inject_h0_residual),
            "exit_policy": spec.loop_spec.exit_policy,
            "exit_kv_source": spec.loop_spec.exit_kv_source,
        }
        if spec.loop_spec is not None
        else None
    )
    return {
        "model_type": spec.model_type,
        "architectures": list(spec.architectures),
        "supported_transformers": spec.supported_transformers,
        "deferred_components": sorted(spec.deferred_components),
        "components": components,
        "sites": sites,
        "layer_state_types": list(spec.layer_state_types),
        "towers": towers,
        "projections": projections,
        "side_paths": side_paths,
        "loop_spec": loop_spec,
    }


__all__ = ["serialize_model_spec"]
