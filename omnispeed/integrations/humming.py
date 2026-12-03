# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Lazy-loaded collaborator `Humming (WINT4 + AFP8)` (`SM89/SM90+`) integration bridge.

Layer L5 (`omnispeed.integrations`): never imported at top-level `import omnispeed` or inside `compressors/`.
Implements:
1. `SM89/SM90+` + `humming-kernels >= 0.1.16` capability gate (`check_humming_available`).
2. Collaborator-aligned deterministic `(0, B_max]` tuning config table (`build_humming_deterministic_configs`,
   eliminating M-dependent `use_f16_accum` heuristic flips on H20).
3. `enable()` registering `humming_wint4_afp8` in `omnispeed.core.backend_registry`.
4. `adopt(model)` inspecting externally pre-fused/pre-quantized Humming models for non-destructive co-mounting.
5. Optional C++ `M=1` Decode runner registration hook (`register_cpp_decode_runner`).

Provenance: Original integration bridge for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

import torch
from torch import nn

from omnispeed.core.backend_registry import register_linear_backend
from omnispeed.core.quant_format import CanonicalInt4Weight
from omnispeed.core.types import BackendCapabilityError, ConfigValidationError

MIN_HUMMING_VERSION: tuple[int, int, int] = (0, 1, 16)
_CPP_DECODE_RUNNER_FACTORY: Callable[..., Any] | None = None


@dataclass(frozen=True)
class HummingKernelConfig:
    """Deterministic single-range `(0, b_max]` Humming kernel configuration (§4.2 of collaborator spec)."""

    m_min: int
    m_max: int
    block_m: int
    block_n: int
    block_k: int
    num_warps: int
    num_stages: int
    use_wgmma: bool = True
    use_tma: bool = True
    use_warp_spec: bool = True
    use_f16_accum: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "range": (self.m_min, self.m_max),
            "block_m": self.block_m,
            "block_n": self.block_n,
            "block_k": self.block_k,
            "num_warps": self.num_warps,
            "num_stages": self.num_stages,
            "use_wgmma": self.use_wgmma,
            "use_tma": self.use_tma,
            "use_warp_spec": self.use_warp_spec,
            "use_f16_accum": self.use_f16_accum,
        }


def build_humming_deterministic_configs(
    out_features: int,
    in_features: int,
    *,
    b_max: int = 48,
    sm_arch: tuple[int, int] = (9, 0),
) -> list[dict[str, Any]]:
    """Build single-bucket `(0, b_max]` deterministic H20/Hopper config list preventing `M` precision drift."""
    if b_max <= 0:
        raise ConfigValidationError(f"b_max must be positive, got {b_max}.")
    is_hopper = sm_arch >= (9, 0)
    block_n = 64 if out_features >= 30_000 else 32
    del in_features
    cfg = HummingKernelConfig(
        m_min=0,
        m_max=int(b_max),
        block_m=16,
        block_n=block_n,
        block_k=256,
        num_warps=4,
        num_stages=3,
        use_wgmma=is_hopper,
        use_tma=is_hopper,
        use_warp_spec=is_hopper,
        use_f16_accum=False,
    )
    return [cfg.to_dict()]


def _parse_ver_tuple(ver_str: str) -> tuple[int, ...]:
    nums: list[int] = []
    for part in ver_str.split(".")[:3]:
        digits = "".join(ch for ch in part if ch.isdigit())
        if digits:
            nums.append(int(digits))
    return tuple(nums)


def check_humming_available(device: torch.device | int | None = None) -> tuple[Any, tuple[int, int]]:
    """Verify `SM89/SM90+` GPU capability and `humming-kernels >= 0.1.16` availability."""
    if not torch.cuda.is_available():
        raise BackendCapabilityError("Humming WINT4+AFP8 requires a CUDA GPU (SM89/SM90+), but CUDA is unavailable.")
    cap = torch.cuda.get_device_capability(device)
    if cap < (8, 9):
        raise BackendCapabilityError(
            f"Humming WINT4+AFP8 requires SM89+ (Ada/Hopper, e.g. H20), got SM{cap[0]}{cap[1]}; "
            "use `scheme='rtn_int4_g128'` on SM80 (A800/A100) or `emulate_fp8=True` for reference checks."
        )
    try:
        import humming  # type: ignore[import-not-found]
    except Exception as exc:
        raise BackendCapabilityError(
            "Humming WINT4+AFP8 requires `humming-kernels >= 0.1.16` to be installed."
        ) from exc

    ver_raw = getattr(humming, "__version__", None)
    if isinstance(ver_raw, str):
        parsed = _parse_ver_tuple(ver_raw)
        if parsed and (parsed + (0, 0, 0))[:3] < MIN_HUMMING_VERSION:
            raise BackendCapabilityError(
                f"Humming WINT4+AFP8 requires humming-kernels >= 0.1.16, got {ver_raw!r}."
            )
    return humming, cap


class HummingLinearBackend:
    """`LinearBackend` wrapper over collaborator `HummingLayer` (`WINT4 + dynamic per-token AFP8`)."""

    def __init__(
        self,
        canon: CanonicalInt4Weight,
        *,
        b_max: int = 48,
        input_scale_inv: torch.Tensor | None = None,
    ) -> None:
        humming_mod, sm_cap = check_humming_available(canon.qweight.device if canon.qweight.is_cuda else None)
        if canon.in_features % 512 != 0:
            raise BackendCapabilityError(
                f"Humming WINT4+AFP8 requires K={canon.in_features} divisible by 512 (2*block_k)."
            )
        self._in_features = canon.in_features
        self._out_features = canon.out_features
        self._group_size = canon.group_size
        self._input_scale_inv = input_scale_inv
        self.configs = build_humming_deterministic_configs(
            canon.out_features, canon.in_features, b_max=b_max, sm_arch=sm_cap
        )

        layer_cls = getattr(humming_mod, "HummingLayer", None)
        if layer_cls is None:
            raise BackendCapabilityError("Installed `humming` module does not expose `HummingLayer`.")
        self._layer = layer_cls.from_canonical_int4(
            qweight=canon.qweight,
            scales=canon.scales,
            bias=canon.bias,
            group_size=canon.group_size,
            configs=self.configs,
        ) if hasattr(layer_cls, "from_canonical_int4") else layer_cls(
            canon.qweight, canon.scales, canon.bias, group_size=canon.group_size, configs=self.configs
        )

    @property
    def scheme(self) -> str:
        return "humming_wint4_afp8"

    @property
    def in_features(self) -> int:
        return self._in_features

    @property
    def out_features(self) -> int:
        return self._out_features

    @property
    def group_size(self) -> int:
        return self._group_size

    @property
    def supports_row_slice(self) -> bool:
        return False

    @property
    def supports_group_col_slice(self) -> bool:
        return False

    def __call__(
        self,
        x: torch.Tensor,
        *,
        in_sel: torch.Tensor | None = None,
        out_sel: torch.Tensor | None = None,
        x_is_compact: bool = False,
        prefer_ref: bool = False,
    ) -> torch.Tensor:
        del x_is_compact, prefer_ref
        if in_sel is not None or out_sel is not None:
            raise BackendCapabilityError(
                "Humming WINT4+AFP8 swizzled TMA/WGMMA weights do not support runtime row/column weight slicing; "
                "apply static fusion/permutation before Stage 40 transform."
            )
        x_eff = x * self._input_scale_inv.to(device=x.device, dtype=x.dtype) if self._input_scale_inv is not None else x
        return self._layer(x_eff)


def enable(*, b_max: int = 48) -> None:
    """Register `humming_wint4_afp8` in `omnispeed.core.backend_registry` (validates capability on instantiation)."""

    def _factory(canon: CanonicalInt4Weight, **kwargs: Any) -> HummingLinearBackend:
        return HummingLinearBackend(
            canon,
            b_max=int(kwargs.get("b_max", b_max)),
            input_scale_inv=kwargs.get("input_scale_inv"),
        )

    register_linear_backend("humming_wint4_afp8", _factory)
    register_linear_backend("humming", _factory)


class _AdoptedExternalBackend:
    """Thin `LinearBackend` adapter over an externally pre-fused/pre-quantized module (no runtime row/col slicing)."""

    def __init__(self, mod: nn.Module, in_features: int, out_features: int) -> None:
        self._mod = mod
        self._in_features = int(in_features)
        self._out_features = int(out_features)

    @property
    def scheme(self) -> str:
        return "adopted_external"

    @property
    def in_features(self) -> int:
        return self._in_features

    @property
    def out_features(self) -> int:
        return self._out_features

    @property
    def group_size(self) -> int:
        return int(getattr(self._mod, "group_size", 128))

    @property
    def supports_row_slice(self) -> bool:
        return False

    @property
    def supports_group_col_slice(self) -> bool:
        return False

    def __call__(
        self,
        x: torch.Tensor,
        *,
        in_sel: torch.Tensor | None = None,
        out_sel: torch.Tensor | None = None,
        x_is_compact: bool = False,
        prefer_ref: bool = False,
    ) -> torch.Tensor:
        del x_is_compact, prefer_ref
        if in_sel is not None or out_sel is not None:
            raise BackendCapabilityError(
                "Externally pre-fused/pre-quantized Humming module does not support runtime row/column weight slicing."
            )
        return self._mod(x)


def adopt(model: nn.Module) -> dict[str, Any]:
    """Inspect and bridge an externally pre-fused / pre-quantized Humming model for non-destructive `omnispeed.apply` mounting."""
    from omnispeed.backbones import get_model_spec, unwrap_model
    from omnispeed.backbones.projection import FusedProjection, SubProjectionView

    unwrapped = unwrap_model(model)
    bridged_views = 0
    try:
        spec = get_model_spec(unwrapped)
    except Exception:
        spec = None

    if spec is not None and spec.fusion_groups:
        for fg in spec.fusion_groups:
            cur: Any = unwrapped
            for part in fg.parent_attr_path.split("."):
                cur = getattr(cur, part, None)
                if cur is None:
                    break
            if not isinstance(cur, nn.Module):
                continue
            raw_fused = getattr(cur, fg.fused_attr_name, None)
            if not isinstance(raw_fused, nn.Module):
                continue
            if all(isinstance(getattr(cur, m_attr, None), nn.Module) for m_attr in fg.member_attrs):
                continue
            first_key = fg.member_Projection_keys[0]
            in_feat = (
                int(getattr(raw_fused, "in_features", 0))
                or (spec.projections[first_key].in_features if first_key in spec.projections and hasattr(spec.projections[first_key], "in_features") else 0)
            )
            if in_feat <= 0 and isinstance(getattr(raw_fused, "weight", None), torch.Tensor) and raw_fused.weight.ndim == 2:
                in_feat = int(raw_fused.weight.shape[1])
            if isinstance(raw_fused, FusedProjection):
                fused_wrap = raw_fused
            elif isinstance(getattr(raw_fused, "weight", None), torch.Tensor) and raw_fused.weight.ndim == 2 and raw_fused.weight.is_floating_point():
                fused_wrap = FusedProjection(
                    member_names=fg.member_attrs,
                    split_sizes=fg.split_sizes,
                    layout="concat",
                    weight=raw_fused.weight.detach(),
                    bias=raw_fused.bias.detach() if isinstance(getattr(raw_fused, "bias", None), torch.Tensor) else None,
                )
            else:
                ext_bk = _AdoptedExternalBackend(raw_fused, max(1, in_feat), sum(fg.split_sizes))
                fused_wrap = FusedProjection(
                    member_names=fg.member_attrs,
                    split_sizes=fg.split_sizes,
                    layout="concat",
                    backend=ext_bk,
                )
            for m_attr, out_sz in zip(fg.member_attrs, fg.split_sizes):
                if getattr(cur, m_attr, None) is None:
                    setattr(cur, m_attr, SubProjectionView(fused_wrap, m_attr, max(1, in_feat), out_sz))
                    bridged_views += 1

    fused_qkv = 0
    fused_gate_up = 0
    humming_layers: list[str] = []
    for name, mod in model.named_modules():
        cls_name = type(mod).__name__
        if "Humming" in cls_name or hasattr(mod, "qweight"):
            humming_layers.append(name)
        if name.endswith("qkv_proj"):
            fused_qkv += 1
        elif name.endswith("gate_up_proj"):
            fused_gate_up += 1
    info = {
        "adopted": True,
        "num_humming_modules": len(humming_layers),
        "fused_qkv_layers": fused_qkv,
        "fused_gate_up_layers": fused_gate_up,
        "bridged_subprojection_views": bridged_views,
        "humming_modules": tuple(humming_layers),
    }
    setattr(model, "_omnispeed_adopted_humming", info)
    return info


def register_cpp_decode_runner(factory: Callable[..., Any] | None) -> None:
    """Register optional collaborator C++ `M=1` Decode runner factory (`None` clears registration)."""
    global _CPP_DECODE_RUNNER_FACTORY
    _CPP_DECODE_RUNNER_FACTORY = factory


def get_cpp_decode_runner_factory() -> Callable[..., Any] | None:
    return _CPP_DECODE_RUNNER_FACTORY


__all__ = [
    "HummingKernelConfig",
    "HummingLinearBackend",
    "MIN_HUMMING_VERSION",
    "adopt",
    "build_humming_deterministic_configs",
    "check_humming_available",
    "enable",
    "get_cpp_decode_runner_factory",
    "register_cpp_decode_runner",
]
