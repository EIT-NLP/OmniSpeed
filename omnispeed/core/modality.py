# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Open modality registry, canonical `Modality` codes, and KV scope tag helpers.

Layer L1 (`omnispeed.core`): depends ONLY on Python standard library (zero `torch` import).
Built-in modality codes (`0..5`) and KV scope tags (`0..8`) are permanently frozen for
wire/checkpoint compatibility. Custom media modalities (e.g. `'pointcloud'`, `'timeseries'`)
are registered dynamically via `register_modality(...)` into `int8` codes `[16, 127]`, where
each custom modality code doubles directly as its KV scope tag with zero collision.

Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from contextlib import contextmanager
from enum import IntEnum
import re
import threading
from typing import Any, Iterator

from omnispeed.core._errors import ConfigValidationError


class Modality(IntEnum):
    """Canonical built-in token modality codes (`PAD == 0` excluded from compression pools)."""

    PAD = 0
    TEXT = 1
    VISION = 2
    VIDEO = 3
    AUDIO = 4
    SYSTEM = 5


class ModalityId(int):
    """Immutable, pickle/deepcopy-safe `int` subclass for dynamically registered media modalities (`16..127`)."""

    _name: str

    def __new__(cls, value: int, name: str) -> ModalityId:
        obj = super().__new__(cls, int(value))
        object.__setattr__(obj, "_name", str(name).strip().lower())
        return obj

    @property
    def name(self) -> str:
        return self._name.upper()

    @property
    def scope_name(self) -> str:
        return self._name

    @property
    def value(self) -> int:
        return int(self)

    def __setattr__(self, attr: str, val: object) -> None:
        raise AttributeError(f"ModalityId is immutable; cannot set attribute {attr!r}.")

    def __delattr__(self, attr: str) -> None:
        raise AttributeError(f"ModalityId is immutable; cannot delete attribute {attr!r}.")

    def __copy__(self) -> ModalityId:
        return self

    def __deepcopy__(self, memo: object) -> ModalityId:
        return self

    def __reduce__(self) -> tuple[object, tuple[int, str]]:
        return (_unpickle_modality_id, (int(self), self._name))

    def __repr__(self) -> str:
        return f"ModalityId({self.name!r}, {int(self)})"


def _unpickle_modality_id(value: int, name: str) -> ModalityCode:
    return register_modality(name, code=int(value))


ModalityCode = Modality | ModalityId

# Frozen KV scope tag space (`0..15` reserved for built-in tags; `16..127` == custom modality IDs):
TAG_PAD = 0
TAG_TEXT = 1
TAG_VISION = 2
TAG_POST_VIS_TEXT = 3
TAG_VIDEO = 4
TAG_AUDIO = 5
TAG_SYSTEM = 6
TAG_POST_AUDIO_TEXT = 7  # Post-media-only (non-vision) text tokens
TAG_POST_VIS_AND_MEDIA = 8
CUSTOM_MODALITY_START = 16
CUSTOM_MODALITY_MAX = 127

_VALID_MODALITY_NAME_RE = re.compile(r"^[a-z][a-z0-9_]*$")
_RESERVED_SCOPE_NAMES: frozenset[str] = frozenset(
    {
        "all",
        "media",
        "multimodal",
        "other",
        "pad",
        "text",
        "system",
        "post_vision_text",
        "post_media_text",
        "pre_vis_text",
        "post_vis_text",
    }
)
_BUILTIN_MEDIA_MAP: dict[str, Modality] = {
    "vision": Modality.VISION,
    "video": Modality.VIDEO,
    "audio": Modality.AUDIO,
}
_BUILTIN_ALL_MAP: dict[str, Modality] = {
    "text": Modality.TEXT,
    "system": Modality.SYSTEM,
    **_BUILTIN_MEDIA_MAP,
}
_BUILTIN_BY_CODE: dict[int, Modality] = {int(m): m for m in Modality}
_BUILTIN_KV_TAGS: dict[str, int] = {
    "vision": TAG_VISION,
    "video": TAG_VIDEO,
    "audio": TAG_AUDIO,
    "system": TAG_SYSTEM,
}

_REGISTRY_LOCK = threading.RLock()
_CUSTOM_NAME_TO_ID: dict[str, ModalityId] = {}
_CUSTOM_ID_TO_MOD: dict[int, ModalityId] = {}
_NEXT_CUSTOM_ID = CUSTOM_MODALITY_START
_REGISTRY_EPOCH = 0


def normalize_scope_name(name: str) -> str:
    """Normalize a modality or Region scope name to its canonical lowercase stripped form."""
    if not isinstance(name, str):
        raise ConfigValidationError(f"Scope/modality name must be a string, got {type(name).__name__}.")
    return name.strip().lower()


def modality_registry_epoch() -> int:
    """Monotonic generation counter incremented whenever a custom modality is registered or restored."""
    with _REGISTRY_LOCK:
        return _REGISTRY_EPOCH


def registered_custom_modalities() -> dict[str, int]:
    """Return a deterministic `{canonical_name: int8_code}` snapshot of all registered custom modalities."""
    with _REGISTRY_LOCK:
        return {k: int(v) for k, v in _CUSTOM_NAME_TO_ID.items()}


@contextmanager
def _modality_registry_scope() -> Iterator[None]:
    """Test-only context manager that snapshots and restores the process-wide custom modality registry."""
    global _NEXT_CUSTOM_ID, _REGISTRY_EPOCH
    with _REGISTRY_LOCK:
        snap_n2i = dict(_CUSTOM_NAME_TO_ID)
        snap_i2m = dict(_CUSTOM_ID_TO_MOD)
        snap_next = _NEXT_CUSTOM_ID
    try:
        yield
    finally:
        with _REGISTRY_LOCK:
            _CUSTOM_NAME_TO_ID.clear()
            _CUSTOM_NAME_TO_ID.update(snap_n2i)
            _CUSTOM_ID_TO_MOD.clear()
            _CUSTOM_ID_TO_MOD.update(snap_i2m)
            _NEXT_CUSTOM_ID = snap_next
            _REGISTRY_EPOCH += 1


def register_modality(name: str, *, code: int | None = None) -> ModalityCode:
    """Register a custom media modality (e.g. `'pointcloud'`, `'timeseries'`) into `int8` `[16, 127]`.

    Idempotent when called again with the same `name` (and matching or omitted `code`).
    Calling with a built-in media modality (`'vision'`, `'video'`, `'audio'`) returns its
    canonical `Modality` enum member unchanged.
    """
    global _NEXT_CUSTOM_ID, _REGISTRY_EPOCH
    if not isinstance(name, str) or not name.strip():
        raise ConfigValidationError("Modality name must be a non-empty string.")
    key = name.strip().lower()
    if key in _RESERVED_SCOPE_NAMES:
        raise ConfigValidationError(f"Modality name {name!r} is reserved for structural/composite scopes.")
    if not _VALID_MODALITY_NAME_RE.match(key):
        raise ConfigValidationError(
            f"Invalid modality name {name!r}; expected lowercase identifier matching ^[a-z][a-z0-9_]*$."
        )
    if code is not None and (isinstance(code, bool) or not isinstance(code, int)):
        raise ConfigValidationError(
            f"Modality code must be an int (not {type(code).__name__}), got {code!r}."
        )

    with _REGISTRY_LOCK:
        if key in _BUILTIN_MEDIA_MAP:
            builtin = _BUILTIN_MEDIA_MAP[key]
            if code is not None and code != int(builtin):
                raise ConfigValidationError(
                    f"Built-in modality {key!r} has fixed code {int(builtin)}, cannot re-register with code={code}."
                )
            return builtin
        if key in _CUSTOM_NAME_TO_ID:
            existing = _CUSTOM_NAME_TO_ID[key]
            if code is not None and code != int(existing):
                raise ConfigValidationError(
                    f"Modality {key!r} is already registered with code {int(existing)}, got code={code}."
                )
            return existing

        if code is not None:
            if not (CUSTOM_MODALITY_START <= code <= CUSTOM_MODALITY_MAX):
                raise ConfigValidationError(
                    f"Custom modality code {code} out of int8 range [{CUSTOM_MODALITY_START}, {CUSTOM_MODALITY_MAX}]."
                )
            if code in _CUSTOM_ID_TO_MOD:
                raise ConfigValidationError(
                    f"Modality code {code} is already assigned to {_CUSTOM_ID_TO_MOD[code].scope_name!r}."
                )
            alloc = code
        else:
            while _NEXT_CUSTOM_ID in _CUSTOM_ID_TO_MOD and _NEXT_CUSTOM_ID <= CUSTOM_MODALITY_MAX:
                _NEXT_CUSTOM_ID += 1
            if _NEXT_CUSTOM_ID > CUSTOM_MODALITY_MAX:
                raise ConfigValidationError(
                    f"Custom modality int8 registry exhausted (max {CUSTOM_MODALITY_MAX - CUSTOM_MODALITY_START + 1} custom modalities)."
                )
            alloc = _NEXT_CUSTOM_ID
            _NEXT_CUSTOM_ID += 1

        mod_id = ModalityId(alloc, key)
        _CUSTOM_NAME_TO_ID[key] = mod_id
        _CUSTOM_ID_TO_MOD[alloc] = mod_id
        _REGISTRY_EPOCH += 1
        return mod_id


def get_modality(name: str) -> ModalityCode | None:
    """Resolve any built-in or dynamically registered modality name to its `Modality | ModalityId`."""
    if not isinstance(name, str):
        return None
    key = name.strip().lower()
    if key in _BUILTIN_ALL_MAP:
        return _BUILTIN_ALL_MAP[key]
    with _REGISTRY_LOCK:
        return _CUSTOM_NAME_TO_ID.get(key)


def modality_from_code(code: int) -> ModalityCode:
    """Resolve a numeric `int8` modality code (`0..5` or registered `16..127`) to its `Modality | ModalityId`."""
    c = int(code)
    if c in _BUILTIN_BY_CODE:
        return _BUILTIN_BY_CODE[c]
    with _REGISTRY_LOCK:
        mod_id = _CUSTOM_ID_TO_MOD.get(c)
        if mod_id is not None:
            return mod_id
    raise ConfigValidationError(f"Unknown or unregistered modality code {c}.")


def modality_name(code: int) -> str | None:
    """Resolve a numeric modality code back to its canonical lowercase name."""
    c = int(code)
    if c in _BUILTIN_BY_CODE:
        return _BUILTIN_BY_CODE[c].name.lower()
    with _REGISTRY_LOCK:
        mod_id = _CUSTOM_ID_TO_MOD.get(c)
        return mod_id.scope_name if mod_id is not None else None


def is_media_modality(code: int) -> bool:
    """Return True iff `code` is a non-text media modality (built-in or dynamically registered)."""
    c = int(code)
    if c in (int(Modality.VISION), int(Modality.VIDEO), int(Modality.AUDIO)):
        return True
    if c >= CUSTOM_MODALITY_START:
        with _REGISTRY_LOCK:
            return c in _CUSTOM_ID_TO_MOD
    return False


def media_modality_names() -> tuple[str, ...]:
    """Return all registered non-text media modality names in deterministic order."""
    with _REGISTRY_LOCK:
        return ("vision", "video", "audio", *tuple(_CUSTOM_NAME_TO_ID.keys()))


def media_modalities() -> tuple[ModalityCode, ...]:
    """Return all registered non-text media modality codes in deterministic order."""
    with _REGISTRY_LOCK:
        return (Modality.VISION, Modality.VIDEO, Modality.AUDIO, *tuple(_CUSTOM_NAME_TO_ID.values()))


def list_modalities(*, include_text: bool = True) -> tuple[str, ...]:
    """Return canonical modality names (`text`, `system`, and all registered media modalities)."""
    meds = media_modality_names()
    return ("text", "system", *meds) if include_text else meds


def valid_scope_names() -> frozenset[str]:
    """Return all currently valid named `Region` scopes (including `'media'` and dynamically registered modalities)."""
    return frozenset({"all", "media", "text", "post_vision_text", "post_media_text", "system", *media_modality_names()})


def is_media_modality_name(name: str) -> bool:
    """Return True iff `name` is an atomic non-text media modality (built-in or dynamically registered)."""
    if not isinstance(name, str):
        return False
    key = name.strip().lower()
    if key in _BUILTIN_MEDIA_MAP:
        return True
    with _REGISTRY_LOCK:
        return key in _CUSTOM_NAME_TO_ID


def is_valid_scope_name(name: str) -> bool:
    if not isinstance(name, str):
        return False
    key = name.strip().lower()
    if key in ("all", "media", "text", "post_vision_text", "post_media_text", "system", "vision", "video", "audio"):
        return True
    with _REGISTRY_LOCK:
        return key in _CUSTOM_NAME_TO_ID


NamedScope = str | tuple[str, ...]


def _coerce_modality_item_name(item: Any) -> str:
    if isinstance(item, ModalityId):
        return item.scope_name
    if isinstance(item, Modality):
        return item.name.lower()
    if isinstance(item, str):
        return normalize_scope_name(item)
    raise ConfigValidationError(
        f"Modality subset items must be strings or Modality codes, got {type(item).__name__}."
    )


def canonical_scope(value: Any, *, allow_media_alias: bool = False) -> NamedScope:
    """Canonicalize a named `Region` scope or atomic media modality subset (`str` or sorted `tuple[str, ...]`)."""
    if isinstance(value, (Modality, ModalityId)):
        key = _coerce_modality_item_name(value)
        if not is_valid_scope_name(key):
            raise ConfigValidationError(f"Unsupported modality scope {value!r}.")
        return key
    if isinstance(value, str):
        key = normalize_scope_name(value)
        if allow_media_alias and key == "multimodal":
            key = "media"
        if not is_valid_scope_name(key):
            raise ConfigValidationError(
                f"Invalid scope={value!r}; expected one of {sorted(valid_scope_names())} or sequence of atomic media modalities."
            )
        return key
    if isinstance(value, (tuple, list, set, frozenset)):
        if len(value) == 0:
            raise ConfigValidationError("Modality scope subset must be non-empty.")
        seen: set[str] = set()
        for raw in value:
            if isinstance(raw, (tuple, list, set, frozenset)):
                raise ConfigValidationError(f"Nested sequences are not allowed in modality scope subset: {value!r}.")
            item = _coerce_modality_item_name(raw)
            if not is_media_modality_name(item):
                raise ConfigValidationError(
                    f"Modality subset element {raw!r} must be a registered atomic media modality "
                    f"(one of {media_modality_names()}); composite/text scopes are forbidden inside subsets."
                )
            seen.add(item)
        ordered = tuple(sorted(seen))
        return ordered[0] if len(ordered) == 1 else ordered
    raise ConfigValidationError(f"Unsupported scope type: {type(value).__name__}.")


def is_non_decode_scope(scope: Any) -> bool:
    """Return True if `scope` never matches single-token text Decode queries (`system`, `'media'`, or media subsets)."""
    if isinstance(scope, tuple):
        return bool(scope) and all(is_non_decode_scope(s) for s in scope)
    if not isinstance(scope, str):
        return False
    key = scope.strip().lower()
    if key in ("system", "media", "vision", "video", "audio"):
        return True
    with _REGISTRY_LOCK:
        return key in _CUSTOM_NAME_TO_ID


def scope_to_kv_tag(scope: str) -> int | None:
    """Return the exact `int8` KV scope tag for single-modality scopes (`vision/video/audio/system/<custom>`)."""
    if not isinstance(scope, str):
        return None
    key = scope.strip().lower()
    if key in _BUILTIN_KV_TAGS:
        return _BUILTIN_KV_TAGS[key]
    with _REGISTRY_LOCK:
        mod_id = _CUSTOM_NAME_TO_ID.get(key)
        return int(mod_id) if mod_id is not None else None


def scope_modality_codes(scope: NamedScope) -> tuple[int, ...] | None:
    """Resolve an atomic media scope, media subset tuple, `'system'`, or `'media'` to integer `Modality` codes."""
    if isinstance(scope, tuple):
        codes: list[int] = []
        for item in scope:
            m = get_modality(item)
            if m is None:
                raise ConfigValidationError(f"Unknown modality {item!r} in scope {scope!r}.")
            codes.append(int(m))
        return tuple(codes)
    if not isinstance(scope, str):
        return None
    key = scope.strip().lower()
    if key == "media":
        return tuple(int(m) for m in media_modalities())
    if key in ("all", "text", "post_vision_text", "post_media_text"):
        return None
    m = get_modality(key)
    return (int(m),) if m is not None else None


def scope_kv_tags(scope: NamedScope) -> tuple[int, ...] | None:
    """Resolve a named scope or atomic media subset to its exact `int8` KV scope tags (excluding wildcard `'media'`)."""
    if isinstance(scope, tuple):
        tags: list[int] = []
        for item in scope:
            t = scope_to_kv_tag(item)
            if t is None:
                raise ConfigValidationError(f"Unsupported KV tag element {item!r} in scope {scope!r}.")
            tags.append(t)
        return tuple(tags)
    if not isinstance(scope, str):
        return None
    t = scope_to_kv_tag(scope)
    return (t,) if t is not None else None


def ffn_bucket_scopes() -> tuple[str, ...]:
    """Return disjoint modality bucket scope names used for FFN channel/rank partitioning."""
    return (*media_modality_names(), "text")


def expand_scope_to_ffn_buckets(scope: NamedScope) -> tuple[str, ...]:
    """Expand a named scope or atomic media subset into disjoint FFN partition buckets (`media_modality_names() + ('text',)`)."""
    all_b = ffn_bucket_scopes()
    if isinstance(scope, tuple):
        return tuple(b for b in all_b if b in scope)
    key = normalize_scope_name(scope)
    if key == "all":
        return all_b
    if key == "media":
        return media_modality_names()
    if key in ("text", "system"):
        return ("text",)
    if key in all_b:
        return (key,)
    raise ConfigValidationError(f"Unsupported FFN partition scope={scope!r}; expected one of {all_b}, 'all', 'media', or media subset.")


def canonical_target_modality(target_modality: Any) -> NamedScope:
    """Normalize `target_modality` (`'all'`, `'media'`/`'multimodal'`, `'text'`, `'system'`, atomic modality, or media subset)."""
    if isinstance(target_modality, (Modality, ModalityId)):
        key = _coerce_modality_item_name(target_modality)
        if get_modality(key) is None:
            raise ConfigValidationError(f"Unsupported target_modality={target_modality!r}.")
        return key
    if isinstance(target_modality, str):
        key = normalize_scope_name(target_modality)
        if key == "all":
            return "all"
        if key in ("multimodal", "media"):
            return "media"
        if get_modality(key) is not None:
            return key
        raise ConfigValidationError(
            f"Unsupported target_modality={target_modality!r}; registered modalities: {list_modalities()}."
        )
    if isinstance(target_modality, (tuple, list, set, frozenset)):
        return canonical_scope(target_modality)
    raise ConfigValidationError(f"Unsupported target_modality type: {type(target_modality).__name__}.")


def resolve_target_modalities(target_modality: Any) -> tuple[ModalityCode, ...] | None:
    """Resolve `target_modality` (`'all'`, `'multimodal'`/`'media'`, `'text'`, single modality, or atomic media subset)."""
    canon = canonical_target_modality(target_modality)
    if canon == "all":
        return None
    if canon == "media":
        return media_modalities()
    if isinstance(canon, tuple):
        out: list[ModalityCode] = []
        for item in canon:
            mod = get_modality(item)
            if mod is None:
                raise ConfigValidationError(
                    f"Unsupported target_modality element {item!r}; registered modalities: {list_modalities()}."
                )
            out.append(mod)
        return tuple(out)
    mod = get_modality(canon)
    if mod is None:
        raise ConfigValidationError(
            f"Unsupported target_modality={target_modality!r}; registered modalities: {list_modalities()}."
        )
    return (mod,)


__all__ = [
    "CUSTOM_MODALITY_MAX",
    "CUSTOM_MODALITY_START",
    "Modality",
    "ModalityCode",
    "ModalityId",
    "NamedScope",
    "TAG_AUDIO",
    "TAG_PAD",
    "TAG_POST_AUDIO_TEXT",
    "TAG_POST_VIS_AND_MEDIA",
    "TAG_POST_VIS_TEXT",
    "TAG_SYSTEM",
    "TAG_TEXT",
    "TAG_VIDEO",
    "TAG_VISION",
    "canonical_scope",
    "canonical_target_modality",
    "expand_scope_to_ffn_buckets",
    "ffn_bucket_scopes",
    "get_modality",
    "is_media_modality",
    "is_media_modality_name",
    "is_non_decode_scope",
    "is_valid_scope_name",
    "list_modalities",
    "media_modalities",
    "media_modality_names",
    "modality_from_code",
    "modality_name",
    "modality_registry_epoch",
    "normalize_scope_name",
    "register_modality",
    "registered_custom_modalities",
    "resolve_target_modalities",
    "scope_kv_tags",
    "scope_modality_codes",
    "scope_to_kv_tag",
    "valid_scope_names",
]
