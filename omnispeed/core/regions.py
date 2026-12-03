# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Scope lattice, 3D/2D `Region` overlap algebra, and `WindowPattern` parser.

Layer L1 (`omnispeed.core`): depends ONLY on Python standard library and `torch`.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import reduce
import operator
from typing import Literal, Sequence
import weakref

import torch

from omnispeed.core.modality import (
    CUSTOM_MODALITY_START,
    TAG_AUDIO,
    TAG_PAD,
    TAG_POST_AUDIO_TEXT,
    TAG_POST_VIS_AND_MEDIA,
    TAG_POST_VIS_TEXT,
    TAG_SYSTEM,
    TAG_TEXT,
    TAG_VIDEO,
    TAG_VISION,
    is_valid_scope_name,
    media_modality_names,
    normalize_scope_name,
    scope_kv_tags,
    valid_scope_names,
)
from omnispeed.core.types import ConfigValidationError, IndexSelection, Region, Replace, ScopeSpec, SubunitSpec

CoordMode = Literal["source", "slot", "native_2d"]
SinkReferential = Literal["global", "kv_scope"]

# 5 disjoint text atoms isomorphic to KV tags (`SYSTEM`, `TEXT`, `POST_VIS_TEXT`, `POST_AUDIO_TEXT`, `POST_VIS_AND_MEDIA`):
_TEXT_ATOMS: frozenset[str] = frozenset(
    {
        "system",
        "pre_media_text",
        "post_vis_only_text",
        "post_nonvis_media_text",
        "post_vis_and_media_text",
    }
)


@dataclass(frozen=True)
class WindowPattern:
    """Typed sliding / sink-window rule parsed from `Replace(replace_kind='pattern_replace')`."""

    window_size: int
    window_right: int = 0
    sink_size: int = 0
    sink_referential: SinkReferential = "global"
    coord_mode: CoordMode = "source"
    log_mass_bias: bool = False


def scope_atoms(scope: ScopeSpec | None) -> frozenset[str] | None:
    """Map a named scope or atomic media subset to its disjoint atoms (`None` if dynamic `Tensor` or `IndexSelection`)."""
    eff = "all" if scope is None else scope
    if isinstance(eff, (torch.Tensor, IndexSelection)):
        return None
    if isinstance(eff, tuple):
        acc: set[str] = set()
        for item in eff:
            sub = scope_atoms(item)
            if sub is None:
                return None
            acc.update(sub)
        return frozenset(acc)
    canon = normalize_scope_name(eff) if isinstance(eff, str) else eff
    if canon == "all":
        return _TEXT_ATOMS | frozenset(media_modality_names())
    if canon == "media":
        return frozenset(media_modality_names())
    if canon == "text":
        return _TEXT_ATOMS
    if canon == "post_vision_text":
        return frozenset({"post_vis_only_text", "post_vis_and_media_text"})
    if canon == "post_media_text":
        return frozenset({"post_nonvis_media_text", "post_vis_and_media_text"})
    if canon == "system":
        return frozenset({"system"})
    if isinstance(canon, str) and is_valid_scope_name(canon):
        return frozenset({canon})
    raise ConfigValidationError(f"Unknown Region scope {eff!r}; expected one of {sorted(valid_scope_names())}.")


def modality_mask(
    code_tensor: torch.Tensor,
    codes: Sequence[int],
    *,
    include_custom_media: bool = False,
) -> torch.Tensor:
    """Zero-sync CUDA-Graph-safe boolean mask via Python int scalar `==` OR chain (zero H2D tensor allocation)."""
    terms = [code_tensor == int(c) for c in codes]
    if include_custom_media:
        terms.append(code_tensor >= CUSTOM_MODALITY_START)
    if not terms:
        return torch.zeros_like(code_tensor, dtype=torch.bool)
    return reduce(operator.or_, terms)


def kv_tags_to_scope_mask_2d(
    tags_2d: torch.Tensor,
    scope: ScopeSpec,
    *,
    strict: bool = True,
) -> torch.Tensor:
    """Single-source zero-sync mapping from `[B, K]` `int8` KV scope tags to boolean mask (supports `'media'` & subsets)."""
    if isinstance(scope, tuple):
        tags = scope_kv_tags(scope)
        if tags is None:
            if strict:
                raise ConfigValidationError(f"Unsupported KV scope subset {scope!r}.")
            return torch.zeros_like(tags_2d, dtype=torch.bool)
        return modality_mask(tags_2d, tags)
    if isinstance(scope, str):
        sc_norm = normalize_scope_name(scope)
        if sc_norm == "all":
            return tags_2d != TAG_PAD
        if sc_norm == "media":
            return modality_mask(tags_2d, (TAG_VISION, TAG_VIDEO, TAG_AUDIO), include_custom_media=True)
        if sc_norm == "post_vision_text":
            return (tags_2d == TAG_POST_VIS_TEXT) | (tags_2d == TAG_POST_VIS_AND_MEDIA)
        if sc_norm == "post_media_text":
            return (tags_2d == TAG_POST_AUDIO_TEXT) | (tags_2d == TAG_POST_VIS_AND_MEDIA)
        if sc_norm == "text":
            return (
                (tags_2d == TAG_TEXT)
                | (tags_2d == TAG_POST_VIS_TEXT)
                | (tags_2d == TAG_POST_AUDIO_TEXT)
                | (tags_2d == TAG_POST_VIS_AND_MEDIA)
                | (tags_2d == TAG_SYSTEM)
            )
        tags = scope_kv_tags(sc_norm)
        if tags is not None:
            return modality_mask(tags_2d, tags)
        if strict:
            raise ConfigValidationError(f"Unsupported KV scope {scope!r}.")
        return torch.zeros_like(tags_2d, dtype=torch.bool)
    return torch.zeros_like(tags_2d, dtype=torch.bool)


def decode_query_scope_matches(step_tag_2d: torch.Tensor, scope: ScopeSpec) -> torch.Tensor:
    """Return `[B, 1]` boolean mask indicating whether current single-token Decode query matches `scope`."""
    if isinstance(scope, tuple):
        # Atomic media subsets never match a generated text Decode token:
        return torch.zeros_like(step_tag_2d, dtype=torch.bool)
    if scope == "all":
        return torch.ones_like(step_tag_2d, dtype=torch.bool)
    if scope == "text":
        return (
            (step_tag_2d == TAG_TEXT)
            | (step_tag_2d == TAG_POST_VIS_TEXT)
            | (step_tag_2d == TAG_POST_AUDIO_TEXT)
            | (step_tag_2d == TAG_POST_VIS_AND_MEDIA)
            | (step_tag_2d == TAG_SYSTEM)
        )
    if scope == "post_vision_text":
        return (step_tag_2d == TAG_POST_VIS_TEXT) | (step_tag_2d == TAG_POST_VIS_AND_MEDIA)
    if scope == "post_media_text":
        return (step_tag_2d == TAG_POST_AUDIO_TEXT) | (step_tag_2d == TAG_POST_VIS_AND_MEDIA)
    if scope == "system":
        return step_tag_2d == TAG_SYSTEM
    return torch.zeros_like(step_tag_2d, dtype=torch.bool)


def scopes_overlap(a: ScopeSpec | None, b: ScopeSpec | None) -> bool:
    """Return True if scopes `a` and `b` may share at least one token."""
    atoms_a = scope_atoms(a)
    atoms_b = scope_atoms(b)
    if atoms_a is None or atoms_b is None:
        return True
    return bool(atoms_a & atoms_b)


def subunits_overlap(a: SubunitSpec, b: SubunitSpec, width: int) -> bool:
    """Return True if subunit selectors `a` and `b` intersect over `[0, width)`."""
    if isinstance(a, torch.Tensor) or isinstance(b, torch.Tensor):
        return True
    set_a = set(range(width)) if a == "all" else {int(x) for x in a if 0 <= int(x) < width}
    set_b = set(range(width)) if b == "all" else {int(x) for x in b if 0 <= int(x) < width}
    return bool(set_a & set_b)


def _eff_query_or_tok_scope(r: Region) -> ScopeSpec:
    return r.query_scope if r.query_scope is not None else (r.token_scope if r.token_scope is not None else "all")


def region_overlap_3d(r1: Region, r2: Region, num_heads: int) -> bool:
    """3D `(heads, query_scope, kv_scope)` overlap check for `pattern_replace`."""
    return (
        subunits_overlap(r1.heads, r2.heads, num_heads)
        and scopes_overlap(_eff_query_or_tok_scope(r1), _eff_query_or_tok_scope(r2))
        and scopes_overlap(r1.kv_scope, r2.kv_scope)
    )


def region_overlap_2d(
    r1: Region,
    r2: Region,
    width: int,
    *,
    is_attn: bool,
    num_experts: int = 0,
) -> bool:
    """2D `(heads|state_groups|channels|experts, query_scope|token_scope)` overlap check for `operator_replace`."""
    if is_attn and (r1.state_groups is not None or r2.state_groups is not None):
        sub_ok = subunits_overlap(
            "all" if r1.state_groups is None else r1.state_groups,
            "all" if r2.state_groups is None else r2.state_groups,
            width,
        )
    else:
        sub_ok = (
            subunits_overlap(r1.heads, r2.heads, width)
            if is_attn
            else subunits_overlap(r1.channels, r2.channels, width)
        )
        if not is_attn and (r1.experts is not None or r2.experts is not None):
            eff_e = num_experts if num_experts > 0 else max(
                (max(r1.experts) + 1) if isinstance(r1.experts, tuple) and r1.experts else 1,
                (max(r2.experts) + 1) if isinstance(r2.experts, tuple) and r2.experts else 1,
            )
            exp_ok = subunits_overlap(
                "all" if r1.experts is None else r1.experts,
                "all" if r2.experts is None else r2.experts,
                eff_e,
            )
            sub_ok = sub_ok and exp_ok
    return sub_ok and scopes_overlap(_eff_query_or_tok_scope(r1), _eff_query_or_tok_scope(r2))


def parse_window_pattern(rep: Replace) -> WindowPattern:
    """Validate and parse `Replace(replace_kind='pattern_replace')` into `WindowPattern`."""
    if rep.replace_kind != "pattern_replace":
        raise ConfigValidationError(f"parse_window_pattern requires pattern_replace, got {rep.replace_kind!r}.")
    if rep.variant not in ("window", "sink_window", "window_attn"):
        raise ConfigValidationError(f"Unsupported pattern_replace variant={rep.variant!r}.")
    if not rep.region.is_static():
        raise ConfigValidationError("pattern_replace requires static named scopes and static head tuples.")

    pdict = dict(rep.params)
    w_size = int(pdict.get("window_size", pdict.get("window", 0)))
    w_right = int(pdict.get("window_right", 0))
    s_size = int(pdict.get("sink_size", pdict.get("sink_tokens", pdict.get("sink", 0))))
    s_ref = str(pdict.get("sink_referential", "global"))
    c_raw = str(pdict.get("coord_mode", pdict.get("coord_space", "source")))
    if c_raw == "physical_slot":
        c_raw = "slot"
    elif c_raw == "native_1d":
        c_raw = "source"

    if w_size <= 0:
        raise ConfigValidationError(f"WindowAttention window_size must be >= 1, got {w_size}.")
    if w_right < 0:
        raise ConfigValidationError(f"WindowAttention window_right must be >= 0, got {w_right}.")
    if s_size < 0:
        raise ConfigValidationError(f"WindowAttention sink_size must be >= 0, got {s_size}.")
    if s_ref not in ("global", "kv_scope"):
        raise ConfigValidationError(f"Invalid sink_referential={s_ref!r}; expected 'global' or 'kv_scope'.")
    if c_raw not in ("source", "slot", "native_2d"):
        raise ConfigValidationError(f"Invalid coord_mode={c_raw!r}; expected 'source', 'slot', or 'native_2d'.")

    return WindowPattern(
        window_size=w_size,
        window_right=w_right,
        sink_size=s_size,
        sink_referential=s_ref,  # type: ignore[arg-type]
        coord_mode=c_raw,  # type: ignore[arg-type]
        log_mass_bias=bool(pdict.get("log_mass_bias", False)),
    )


_CONTIG_SPAN_MAP: dict[int, tuple[weakref.ref[torch.Tensor], int, int]] = {}


def register_contiguous_span(t: torch.Tensor, start: int, end: int) -> torch.Tensor:
    """Attach zero-sync host `[start, end)` bounds to a contiguous index tensor via identity weakref."""
    tid = id(t)
    try:
        ref = weakref.ref(
            t,
            lambda r, k=tid: _CONTIG_SPAN_MAP.pop(k, None) if (_CONTIG_SPAN_MAP.get(k) or (None,))[0] is r else None,
        )
        _CONTIG_SPAN_MAP[tid] = (ref, int(start), int(end))
    except TypeError:
        pass
    return t


def get_contiguous_span(t: torch.Tensor) -> tuple[int, int] | None:
    """Retrieve zero-sync host `[start, end)` bounds if `t` was registered or lives on CPU."""
    rec = _CONTIG_SPAN_MAP.get(id(t))
    if rec is not None and rec[0]() is t:
        return (rec[1], rec[2])
    if t.ndim != 1 or t.device.type != "cpu":
        return None
    n = int(t.shape[0])
    if n == 0:
        return (0, 0)
    vals = [int(v) for v in t.reshape(-1)]
    s0 = vals[0]
    if vals[-1] == s0 + n - 1 and vals == list(range(s0, s0 + n)):
        return (s0, s0 + n)
    return None


__all__ = [
    "CoordMode",
    "IndexSelection",
    "SinkReferential",
    "WindowPattern",
    "decode_query_scope_matches",
    "get_contiguous_span",
    "kv_tags_to_scope_mask_2d",
    "modality_mask",
    "parse_window_pattern",
    "region_overlap_2d",
    "region_overlap_3d",
    "register_contiguous_span",
    "scope_atoms",
    "scopes_overlap",
    "subunits_overlap",
]
