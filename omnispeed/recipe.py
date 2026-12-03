# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Method registry (`@register`) and lazy YAML / Python recipe resolution.

Layer L4 (`omnispeed.recipe`): depends on `omnispeed.core` and `omnispeed.compressors._catalog`
(never imported by `core`, `backbones`, or `compressors`; never imports `runtime`).
`import omnispeed` loads zero concrete compressor modules until `parse_recipe` / `get_method_class` resolves them.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from dataclasses import fields, is_dataclass
from os import PathLike
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence, TypeVar

import yaml

from omnispeed.compressors._catalog import (
    BUILTIN_COMPRESSOR_CATALOG,
    resolve_catalog_class,
    resolve_method_name,
)
from omnispeed.core.compressor import Compressor
from omnispeed.core.types import ConfigValidationError

C = TypeVar("C", bound=type[Compressor])

_METHOD_REGISTRY: dict[str, type[Compressor]] = {}


def register(name: str) -> Callable[[C], C]:
    """Decorator registering a `Compressor` class under `name` for YAML/dict recipes."""
    key = name.strip()
    if not key:
        raise ConfigValidationError("Registered method name must be non-empty.")

    def _decorator(cls: C) -> C:
        if not isinstance(cls, type) or not issubclass(cls, Compressor):
            raise ConfigValidationError(f"@register({key!r}) target must subclass Compressor.")
        existing = _METHOD_REGISTRY.get(key)
        if existing is not None and existing is not cls:
            raise ConfigValidationError(
                f"Method name {key!r} is already registered to {existing.__qualname__}."
            )
        _METHOD_REGISTRY[key] = cls
        setattr(cls, "_omnispeed_method_name", key)
        return cls

    return _decorator


def list_methods() -> tuple[str, ...]:
    """Return sorted tuple of all built-in catalog + custom `@register`-ed `Compressor` method names."""
    return tuple(sorted(set(BUILTIN_COMPRESSOR_CATALOG) | set(_METHOD_REGISTRY)))


def get_method_class(method: str) -> type[Compressor]:
    """Lazily resolve and cache a registered or built-in catalog `Compressor` class (including aliases)."""
    key = method.strip()
    cls = _METHOD_REGISTRY.get(key)
    if cls is not None:
        return cls
    canonical = resolve_method_name(key)
    cls = _METHOD_REGISTRY.get(canonical)
    if cls is not None:
        return cls
    if canonical in BUILTIN_COMPRESSOR_CATALOG:
        resolved = resolve_catalog_class(canonical)
        return register(canonical)(resolved)
    raise ConfigValidationError(
        f"Unknown or missing compressor method {method!r}; available: {list_methods()}."
    )


def _instantiate_from_mapping(spec_map: Mapping[str, Any]) -> Compressor:
    data = dict(spec_map)
    data.pop("modalities", None)
    method = data.pop("method", None) or data.pop("type", None)
    if not isinstance(method, str) or not method.strip():
        raise ConfigValidationError(
            f"Unknown or missing compressor method {method!r}; available: {list_methods()}."
        )
    nested_params = data.pop("params", None)
    if isinstance(nested_params, Mapping):
        merged = dict(nested_params)
        merged.update(data)
        data = merged
    cls = get_method_class(method.strip())
    try:
        return cls(**data)
    except TypeError as exc:
        raise ConfigValidationError(f"Invalid parameters for method {method!r}: {exc}") from exc


def _register_recipe_modalities(raw_mods: Any) -> None:
    if raw_mods is None:
        return
    from omnispeed.core.modality import register_modality

    if isinstance(raw_mods, Mapping):
        for name, code in sorted(raw_mods.items(), key=lambda kv: (int(kv[1]) if kv[1] is not None else 10**9, str(kv[0]))):
            register_modality(str(name), code=None if code is None else int(code))
        return
    if isinstance(raw_mods, Sequence) and not isinstance(raw_mods, (str, bytes)):
        for item in raw_mods:
            if isinstance(item, str):
                register_modality(item)
            elif isinstance(item, Mapping) and "name" in item:
                code_v = item.get("code")
                register_modality(str(item["name"]), code=None if code_v is None else int(code_v))
            else:
                raise ConfigValidationError(f"Unsupported recipe 'modalities' entry: {item!r}.")
        return
    raise ConfigValidationError(f"Recipe 'modalities' field must be a list or mapping, got {type(raw_mods).__name__}.")


def parse_recipe(
    recipe: str | PathLike[str] | Compressor | Mapping[str, Any] | Sequence[Compressor | Mapping[str, Any]] | None,
) -> list[Compressor]:
    """Normalize YAML file path, single `Compressor`/dict, or sequence into `list[Compressor]`."""
    if recipe is None:
        return []
    if isinstance(recipe, Compressor):
        return [recipe]
    if isinstance(recipe, Mapping):
        _register_recipe_modalities(recipe.get("modalities"))
        items = recipe.get("compressors", recipe.get("recipe"))
        if items is not None:
            if not isinstance(items, Sequence) or isinstance(items, (str, bytes)):
                raise ConfigValidationError("'compressors' / 'recipe' field must be a sequence.")
            return parse_recipe(items)
        return [_instantiate_from_mapping(recipe)]
    if isinstance(recipe, (str, PathLike)):
        path = Path(recipe)
        if not path.is_file():
            raise ConfigValidationError(f"Recipe YAML file does not exist: {path}")
        try:
            loaded = yaml.safe_load(path.read_text(encoding="utf-8"))
        except yaml.YAMLError as exc:
            raise ConfigValidationError(f"Invalid YAML syntax in {path}: {exc}") from exc
        if loaded is None:
            return []
        if isinstance(loaded, Mapping):
            _register_recipe_modalities(loaded.get("modalities"))
            items = loaded.get("compressors", loaded.get("recipe"))
            if items is None:
                return [_instantiate_from_mapping(loaded)]
            if not isinstance(items, Sequence) or isinstance(items, (str, bytes)):
                raise ConfigValidationError("YAML 'compressors' field must be a list.")
            return parse_recipe(items)
        if isinstance(loaded, Sequence) and not isinstance(loaded, (str, bytes)):
            return parse_recipe(loaded)
        raise ConfigValidationError(f"Unsupported YAML top-level type {type(loaded).__name__}.")
    if isinstance(recipe, Sequence) and not isinstance(recipe, (str, bytes)):
        out: list[Compressor] = []
        for item in recipe:
            if isinstance(item, Compressor):
                out.append(item)
            elif isinstance(item, Mapping):
                out.append(_instantiate_from_mapping(item))
            else:
                raise ConfigValidationError(
                    f"Recipe sequence elements must be Compressor or Mapping, got {type(item).__name__}."
                )
        return out
    raise ConfigValidationError(f"Unsupported recipe input type: {type(recipe).__name__}.")


def _to_serializable(val: Any) -> Any:
    if isinstance(val, PathLike):
        return str(val)
    if isinstance(val, tuple):
        return [_to_serializable(v) for v in val]
    if isinstance(val, list):
        return [_to_serializable(v) for v in val]
    if isinstance(val, Mapping):
        return {str(k): _to_serializable(v) for k, v in val.items()}
    return val


def dump_recipe(
    compressors: Sequence[Compressor],
    *,
    include_modalities: bool = False,
) -> list[dict[str, Any]] | dict[str, Any]:
    """Serialize `Compressor` instances to reproducible JSON/YAML-compatible dictionaries."""
    import inspect

    dumped: list[dict[str, Any]] = []
    for comp in compressors:
        m_name = getattr(type(comp), "_omnispeed_method_name", None)
        if m_name is None:
            cls_name = type(comp).__name__
            m_name = next(
                (k for k, (_, cn) in BUILTIN_COMPRESSOR_CATALOG.items() if cn == cls_name),
                type(comp).__qualname__,
            )
        entry: dict[str, Any] = {"method": m_name}
        if is_dataclass(comp):
            for f in fields(comp):
                if f.init and not f.name.startswith("_"):
                    entry[f.name] = _to_serializable(getattr(comp, f.name))
        else:
            init_params = set(inspect.signature(type(comp).__init__).parameters) - {"self"}
            for k, v in vars(comp).items():
                if not k.startswith("_") and not callable(v) and (not init_params or k in init_params):
                    entry[str(k)] = _to_serializable(v)
            for k, v in comp.knobs().items():
                if not str(k).startswith("_") and not callable(v) and (not init_params or k in init_params):
                    entry[str(k)] = _to_serializable(v)
        dumped.append(entry)
    if include_modalities:
        from omnispeed.core.modality import registered_custom_modalities

        custom = registered_custom_modalities()
        if custom:
            return {"modalities": {name: int(code) for name, code in custom.items()}, "compressors": dumped}
    return dumped


__all__ = [
    "dump_recipe",
    "get_method_class",
    "list_methods",
    "parse_recipe",
    "register",
]
