# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Two-tier fail-fast preflight (`< 0.05s` pure-stdlib check + `< 0.02s` canonical `bind()`).

Layer L5 (`omnispeed.cli`): zero `torch` import at module load time so invalid CLI flags,
missing `config.json / adapter_config.json / omnispeed_meta.json`, or unknown `_catalog.py`
compressor method names fail in `< 0.02s` before `torch` or distributed launchers start.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import time
from typing import Any, Literal, Mapping

from omnispeed.compressors._catalog import BUILTIN_COMPRESSOR_CATALOG, resolve_method_name
from omnispeed.integrations._backend_presets import BACKEND_PRESETS

# `omnispeed profile`-only preset registry adding `"baseline"` (empty recipe + full runtime stack)
# without altering the canonical 5-key `BACKEND_PRESETS` contract shared with `train | eval | analyze`.
PROFILE_PRESETS: dict[str, dict[str, Any]] = {
    **BACKEND_PRESETS,
    "baseline": {
        **BACKEND_PRESETS["full"],
        "force_empty_recipe": True,
    },
}


class CLIPreflightError(ValueError):
    """Raised during two-tier CLI preflight (stdlib check or post-bind semantic validation)."""

    stage: str = "preflight"


@dataclass(frozen=True)
class PreflightResult:
    """Validated preflight metadata and timing telemetry."""

    model_dir: Path
    config_path: Path
    config_dict: dict[str, Any]
    meta_dict: dict[str, Any] | None
    adapter_dict: dict[str, Any] | None
    recipe_data: Any
    preset: str
    preset_options: dict[str, Any]
    stdlib_preflight_ms: float
    bind_ms: float
    plan: Any


def _load_recipe_raw(recipe_path: str | Path | None, meta_dict: Mapping[str, Any] | None) -> Any:
    if recipe_path is None:
        if meta_dict is not None and "recipe" in meta_dict:
            return meta_dict["recipe"]
        return []
    r_path = Path(recipe_path)
    if not r_path.is_file():
        raise CLIPreflightError(f"Recipe file does not exist: {r_path}")
    raw_txt = r_path.read_text(encoding="utf-8")
    if r_path.suffix.lower() == ".json":
        try:
            return json.loads(raw_txt)
        except json.JSONDecodeError as exc:
            raise CLIPreflightError(f"Invalid JSON syntax in recipe {r_path}: {exc}") from exc
    import yaml

    try:
        loaded = yaml.safe_load(raw_txt)
    except yaml.YAMLError as exc:
        raise CLIPreflightError(f"Invalid YAML syntax in recipe {r_path}: {exc}") from exc
    return [] if loaded is None else loaded


def _extract_method_entries(raw: Any) -> list[Mapping[str, Any]]:
    if raw is None or raw == []:
        return []
    if isinstance(raw, Mapping):
        sub = raw.get("compressors", raw.get("recipe"))
        if sub is not None:
            if not isinstance(sub, list):
                raise CLIPreflightError("Recipe 'compressors' / 'recipe' field must be a list.")
            return _extract_method_entries(sub)
        return [raw]
    if isinstance(raw, list):
        out: list[Mapping[str, Any]] = []
        for item in raw:
            if not isinstance(item, Mapping):
                raise CLIPreflightError(f"Recipe list item must be a mapping, got {type(item).__name__}.")
            out.append(item)
        return out
    raise CLIPreflightError(f"Unsupported recipe top-level type {type(raw).__name__}.")


def run_stdlib_preflight(
    *,
    model_path: str | Path,
    recipe_path: str | Path | None = None,
    preset: str = "full",
    workload: Literal["infer", "train", "rl"] = "infer",
    subcommand: str | None = None,
    require_probes_only: bool = False,
) -> tuple[Path, Path, dict[str, Any], dict[str, Any] | None, dict[str, Any] | None, Any, dict[str, Any], float]:
    """Tier-1 pure-stdlib preflight (`< 0.05s`, zero `torch` import)."""
    t0 = time.perf_counter()
    preset_table = PROFILE_PRESETS if subcommand == "profile" else BACKEND_PRESETS
    if preset not in preset_table:
        raise CLIPreflightError(
            f"Unknown --preset {preset!r}; expected one of {sorted(preset_table)}."
        )
    preset_opts = dict(preset_table[preset])
    if subcommand in ("train", "eval") and preset_opts.get("simulate"):
        raise CLIPreflightError(
            f"--preset {preset!r} is only valid for `omnispeed profile` (not `omnispeed {subcommand}`); use `--preset eager` or `--preset full`."
        )
    if workload in ("train", "rl") and preset_opts.get("fuse_projections"):
        raise CLIPreflightError(
            f"--preset {preset!r} enables fuse_projections=True, which is incompatible with workload={workload!r}; use `--preset eager`."
        )

    m_path = Path(model_path)
    if m_path.is_file() and m_path.name == "config.json":
        m_dir = m_path.parent
    elif m_path.is_dir():
        m_dir = m_path
    else:
        raise CLIPreflightError(f"Model directory or config.json not found: {m_path}")

    meta_dict: dict[str, Any] | None = None
    meta_file = m_dir / "omnispeed_meta.json"
    if meta_file.is_file():
        try:
            meta_dict = json.loads(meta_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise CLIPreflightError(f"Corrupted omnispeed_meta.json in {m_dir}: {exc}") from exc
        if int(meta_dict.get("schema_version", -1)) != 1:
            raise CLIPreflightError(
                f"Unsupported omnispeed_meta.json schema_version={meta_dict.get('schema_version')!r} in {m_dir}."
            )

    adapter_dict: dict[str, Any] | None = None
    adapter_file = m_dir / "adapter_config.json"
    cfg_file = m_dir / "config.json"
    if adapter_file.is_file():
        try:
            adapter_dict = json.loads(adapter_file.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise CLIPreflightError(f"Corrupted adapter_config.json in {m_dir}: {exc}") from exc
        if not cfg_file.is_file():
            base_ref = adapter_dict.get("base_model_name_or_path")
            if isinstance(base_ref, str) and Path(base_ref).is_dir() and (Path(base_ref) / "config.json").is_file():
                cfg_file = Path(base_ref) / "config.json"

    if not cfg_file.is_file():
        raise CLIPreflightError(
            f"Missing config.json in {m_dir} (and no valid base_model_name_or_path in adapter_config.json)."
        )
    try:
        config_dict = json.loads(cfg_file.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise CLIPreflightError(f"Corrupted config.json at {cfg_file}: {exc}") from exc

    import sys

    dyn_reg = getattr(sys.modules.get("omnispeed.recipe"), "_METHOD_REGISTRY", {})
    recipe_raw = [] if preset_opts.get("force_empty_recipe") else _load_recipe_raw(recipe_path, meta_dict)
    entries = _extract_method_entries(recipe_raw)
    for entry in entries:
        m_name = entry.get("method") or entry.get("type")
        raw_name = m_name.strip() if isinstance(m_name, str) else ""
        canonical = resolve_method_name(raw_name) if raw_name else ""
        if not raw_name or (canonical not in BUILTIN_COMPRESSOR_CATALOG and raw_name not in dyn_reg):
            raise CLIPreflightError(
                f"Unknown or missing compressor method {m_name!r}; built-in catalog: {sorted(BUILTIN_COMPRESSOR_CATALOG)}."
            )

    if require_probes_only and not entries:
        raise CLIPreflightError("`omnispeed analyze` requires at least one read-only probe in --recipe.")

    stdlib_ms = (time.perf_counter() - t0) * 1000.0
    return m_dir, cfg_file, config_dict, meta_dict, adapter_dict, recipe_raw, preset_opts, stdlib_ms


def run_preflight(
    *,
    model_path: str | Path,
    recipe_path: str | Path | None = None,
    preset: str = "full",
    workload: Literal["infer", "train", "rl"] = "infer",
    subcommand: str | None = None,
    require_probes_only: bool = False,
) -> PreflightResult:
    """Execute Tier-1 stdlib check (`< 0.05s`) followed by Tier-2 canonical `bind()` (`< 0.02s`)."""
    m_dir, cfg_file, cfg_dict, meta_d, adp_d, recipe_raw, preset_opts, stdlib_ms = run_stdlib_preflight(
        model_path=model_path,
        recipe_path=recipe_path,
        preset=preset,
        workload=workload,
        subcommand=subcommand,
        require_probes_only=require_probes_only,
    )
    import omnispeed

    if isinstance(meta_d, dict) and isinstance(meta_d.get("custom_modalities"), dict):
        for m_name, m_code in sorted(meta_d["custom_modalities"].items(), key=lambda kv: int(kv[1])):
            omnispeed.register_modality(str(m_name), code=int(m_code))

    compressors = omnispeed.parse_recipe(recipe_raw) if preset_opts["mount_omnispeed"] else []
    t_bind = time.perf_counter()
    plan = omnispeed.bind(cfg_dict, compressors, workload=workload)
    if require_probes_only:
        if not plan.entries:
            raise CLIPreflightError(
                "`omnispeed analyze` requires at least one read-only (`mode='read_only'`) binding in --recipe."
            )
        non_ro = [
            f"{type(compressors[e.compressor_idx]).__name__}@{e.binding.site} (mode={e.binding.mode!r})"
            for e in plan.entries
            if e.binding.mode != "read_only"
        ]
        if non_ro:
            raise CLIPreflightError(
                f"`omnispeed analyze` requires all recipe bindings to have mode='read_only'; "
                f"found non-read-only binding(s): {', '.join(non_ro)}."
            )
    if preset_opts.get("mount_omnispeed") and preset_opts.get("llm_layout") == "packed_1d":
        from omnispeed.backbones._packed_varlen import can_use_packed_1d_llm
        from omnispeed.core.types import BackendCapabilityError

        ok_pk, reason_pk = can_use_packed_1d_llm(plan)
        if not ok_pk:
            raise BackendCapabilityError(reason_pk)
    bind_ms = (time.perf_counter() - t_bind) * 1000.0
    return PreflightResult(
        model_dir=m_dir,
        config_path=cfg_file,
        config_dict=cfg_dict,
        meta_dict=meta_d,
        adapter_dict=adp_d,
        recipe_data=recipe_raw,
        preset=preset,
        preset_options=preset_opts,
        stdlib_preflight_ms=stdlib_ms,
        bind_ms=bind_ms,
        plan=plan,
    )


__all__ = [
    "BACKEND_PRESETS",
    "CLIPreflightError",
    "PROFILE_PRESETS",
    "PreflightResult",
    "run_preflight",
    "run_stdlib_preflight",
]
