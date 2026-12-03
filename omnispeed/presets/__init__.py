# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Lightweight, geometry-validated preset mask loader (`omnispeed.presets`).

Layer L1.5 (`omnispeed.presets`): depends ONLY on stdlib, `yaml`, and `omnispeed.core`.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

import json
from os import PathLike
from pathlib import Path
from typing import Any, Mapping

import yaml

from omnispeed.core.types import ConfigValidationError, ModelSpecProtocol

PRESET_DIR = Path(__file__).resolve().parent
MWOP_MASK_KINDS: tuple[str, ...] = (
    "heads",
    "v2v",
    "t2v",
    "t2t",
    "state_groups_all",
    "state_groups_vision",
    "state_groups_text",
    "ffn_all",
    "ffn_vision",
    "ffn_text",
)


def normalize_mwop_mask_dict(raw: Mapping[str, Any]) -> dict[str, Any]:
    """Validate and canonicalize a 7-kind MWOP fixed-mask specification dictionary."""
    if not isinstance(raw, Mapping):
        raise ConfigValidationError("MWOP mask specification must be a mapping.")
    allowed_keys = {
        *MWOP_MASK_KINDS,
        "ffn_by_scope",
        "state_groups_by_scope",
        "schema_version",
        "text_scope",
        "geometry",
        "provenance",
    }
    unknown = set(raw) - allowed_keys
    if unknown:
        raise ConfigValidationError(f"Unknown MWOP mask fields: {sorted(unknown)}.")
    schema_ver = int(raw.get("schema_version", 1))
    if schema_ver != 1:
        raise ConfigValidationError(f"Unsupported MWOP mask schema_version={schema_ver}; expected 1.")
    text_scope = str(raw.get("text_scope", "post_image"))
    if text_scope not in ("post_image", "all_text"):
        raise ConfigValidationError(f"Invalid MWOP text_scope={text_scope!r}; expected 'post_image' or 'all_text'.")

    out: dict[str, Any] = {
        "schema_version": 1,
        "text_scope": text_scope,
        "geometry": dict(raw["geometry"]) if isinstance(raw.get("geometry"), Mapping) else None,
        "provenance": dict(raw.get("provenance") or {}),
    }
    for kind in MWOP_MASK_KINDS:
        entries = raw.get(kind) or {}
        if not isinstance(entries, Mapping):
            raise ConfigValidationError(f"MWOP field {kind!r} must map layer index -> disabled unit indices.")
        norm_layers: dict[int, tuple[int, ...]] = {}
        for k_layer, unit_list in entries.items():
            if isinstance(k_layer, bool) or not str(k_layer).lstrip("-").isdigit():
                raise ConfigValidationError(f"Invalid layer index {k_layer!r} in MWOP {kind!r}.")
            l_idx = int(k_layer)
            if l_idx < 0 or l_idx in norm_layers:
                raise ConfigValidationError(f"Negative or duplicate layer index {k_layer!r} in MWOP {kind!r}.")
            if not isinstance(unit_list, (list, tuple)):
                raise ConfigValidationError(f"MWOP {kind}[{l_idx}] must be a list/tuple of ints.")
            ints = [int(u) for u in unit_list]
            if any(isinstance(u, bool) or not isinstance(u, int) or u < 0 for u in unit_list):
                raise ConfigValidationError(f"MWOP {kind}[{l_idx}] requires non-negative integer indices.")
            if len(set(ints)) != len(ints):
                raise ConfigValidationError(f"MWOP {kind}[{l_idx}] contains duplicate unit indices.")
            if ints:
                norm_layers[l_idx] = tuple(sorted(ints))
        out[kind] = dict(sorted(norm_layers.items()))

    from omnispeed.core.modality import is_valid_scope_name, normalize_scope_name

    for scoped_key in ("ffn_by_scope", "state_groups_by_scope"):
        raw_sc = raw.get(scoped_key) or {}
        if not isinstance(raw_sc, Mapping):
            raise ConfigValidationError(f"MWOP field {scoped_key!r} must map scope name -> {{layer_idx: unit_indices}}.")
        norm_sc: dict[str, dict[int, tuple[int, ...]]] = {}
        for sc_name, layer_map in raw_sc.items():
            sc_norm = normalize_scope_name(str(sc_name))
            if not is_valid_scope_name(sc_norm):
                raise ConfigValidationError(f"Unknown MWOP scope {sc_name!r} in {scoped_key!r}.")
            if not isinstance(layer_map, Mapping):
                raise ConfigValidationError(f"MWOP {scoped_key}[{sc_name!r}] must map layer index -> unit indices.")
            n_layers: dict[int, tuple[int, ...]] = {}
            for k_l, u_list in layer_map.items():
                if isinstance(k_l, bool) or not str(k_l).lstrip("-").isdigit():
                    raise ConfigValidationError(f"Invalid layer key {k_l!r} in MWOP {scoped_key}[{sc_name!r}].")
                l_i = int(k_l)
                if l_i < 0 or l_i in n_layers:
                    raise ConfigValidationError(f"Negative or duplicate layer index {k_l!r} in MWOP {scoped_key}[{sc_name!r}].")
                ints = [int(u) for u in u_list]
                if any(isinstance(u, bool) or not isinstance(u, int) or u < 0 for u in u_list) or len(set(ints)) != len(ints):
                    raise ConfigValidationError(f"MWOP {scoped_key}[{sc_name!r}][{l_i}] requires unique non-negative ints.")
                if ints:
                    n_layers[l_i] = tuple(sorted(ints))
            if n_layers:
                norm_sc[sc_norm] = dict(sorted(n_layers.items()))
        if norm_sc:
            out[scoped_key] = norm_sc
    return out


def validate_mwop_geometry(mask_dict: Mapping[str, Any], spec: ModelSpecProtocol, component: str = "llm") -> None:
    """Fail-fast check that `mask_dict` matches `spec` layer count, head count, and FFN width."""
    if component not in spec.components:
        raise ConfigValidationError(f"ModelSpec({spec.model_type!r}) has no component {component!r}.")
    num_layers = spec.components[component].num_layers
    geom = mask_dict.get("geometry")
    if isinstance(geom, Mapping):
        if "model_type" in geom and geom["model_type"] != spec.model_type:
            raise ConfigValidationError(
                f"MWOP preset model_type={geom['model_type']!r} mismatches target {spec.model_type!r}."
            )
        if "num_layers" in geom and int(geom["num_layers"]) != num_layers:
            raise ConfigValidationError(
                f"MWOP preset num_layers={geom['num_layers']} mismatches target {num_layers}."
            )
        if num_layers > 0:
            q0 = spec.projections.get(f"{component}.layer.0.attn.q_proj")
            g0 = spec.projections.get(f"{component}.layer.0.ffn.gate_proj")
            if "num_heads" in geom and q0 is not None and int(geom["num_heads"]) != q0.num_units:
                raise ConfigValidationError(
                    f"MWOP preset num_heads={geom['num_heads']} mismatches target {q0.num_units}."
                )
            if "intermediate_size" in geom and g0 is not None and int(geom["intermediate_size"]) != g0.num_units:
                raise ConfigValidationError(
                    f"MWOP preset intermediate_size={geom['intermediate_size']} mismatches target {g0.num_units}."
                )

    for kind in MWOP_MASK_KINDS:
        for l_idx, disabled in mask_dict[kind].items():
            if not 0 <= l_idx < num_layers:
                raise ConfigValidationError(
                    f"MWOP {kind} layer {l_idx} out of range [0, {num_layers}) for {spec.model_type!r}."
                )
            if kind.startswith("state_groups_"):
                rec_sp = spec.recurrent_state_specs.get(l_idx)
                if rec_sp is not None and disabled and max(disabled) >= rec_sp.num_state_groups:
                    raise ConfigValidationError(
                        f"MWOP {kind}[{l_idx}] max index {max(disabled)} >= {rec_sp.num_state_groups} state_groups."
                    )
                continue
            proj_key = (
                f"{component}.layer.{l_idx}.ffn.gate_proj"
                if kind.startswith("ffn_")
                else f"{component}.layer.{l_idx}.attn.q_proj"
            )
            proj_ax = spec.projections.get(proj_key)
            if proj_ax is not None and disabled and max(disabled) >= proj_ax.num_units:
                raise ConfigValidationError(
                    f"MWOP {kind}[{l_idx}] max index {max(disabled)} >= {proj_ax.num_units} ({proj_key})."
                )

    for sc_name, l_map in (mask_dict.get("ffn_by_scope") or {}).items():
        for l_idx, disabled in l_map.items():
            if not 0 <= l_idx < num_layers:
                raise ConfigValidationError(
                    f"MWOP ffn_by_scope[{sc_name!r}] layer {l_idx} out of range [0, {num_layers}) for {spec.model_type!r}."
                )
            proj_ax = spec.projections.get(f"{component}.layer.{l_idx}.ffn.gate_proj")
            if proj_ax is not None and disabled and max(disabled) >= proj_ax.num_units:
                raise ConfigValidationError(
                    f"MWOP ffn_by_scope[{sc_name!r}][{l_idx}] max index {max(disabled)} >= {proj_ax.num_units}."
                )

    for sc_name, l_map in (mask_dict.get("state_groups_by_scope") or {}).items():
        for l_idx, disabled in l_map.items():
            if not 0 <= l_idx < num_layers:
                raise ConfigValidationError(
                    f"MWOP state_groups_by_scope[{sc_name!r}] layer {l_idx} out of range [0, {num_layers}) for {spec.model_type!r}."
                )
            rec_sp = spec.recurrent_state_specs.get(l_idx)
            if rec_sp is not None and disabled and max(disabled) >= rec_sp.num_state_groups:
                raise ConfigValidationError(
                    f"MWOP state_groups_by_scope[{sc_name!r}][{l_idx}] max index {max(disabled)} >= {rec_sp.num_state_groups} state_groups."
                )


def load_preset(name_or_path: str | PathLike[str]) -> dict[str, Any]:
    """Load a named preset from `omnispeed/presets/` or an explicit `.json/.yaml` file path."""
    cand = Path(name_or_path)
    if not cand.is_file():
        stem = str(name_or_path).strip()
        for ext in ("", ".json", ".yaml", ".yml"):
            builtin = PRESET_DIR / f"{stem}{ext}"
            if builtin.is_file():
                cand = builtin
                break
        else:
            raise ConfigValidationError(f"Preset {name_or_path!r} not found as file or built-in preset.")
    raw_text = cand.read_text(encoding="utf-8")
    loaded = json.loads(raw_text) if cand.suffix.lower() == ".json" else yaml.safe_load(raw_text)
    if not isinstance(loaded, Mapping):
        raise ConfigValidationError(f"Preset file {cand} must contain a top-level mapping.")
    return normalize_mwop_mask_dict(loaded)


__all__ = [
    "MWOP_MASK_KINDS",
    "PRESET_DIR",
    "load_preset",
    "normalize_mwop_mask_dict",
    "validate_mwop_geometry",
]
