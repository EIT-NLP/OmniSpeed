# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Lazy-loaded `Humming (WINT4 + AFP8)` (`humming-kernels >= 0.1.16`, `SM89+`) integration bridge.

Layer L5 (`omnispeed.integrations`): never imported at top-level `import omnispeed` or inside `compressors/`.
Implements the full `humming-kernels 0.1.16` Transformer adaptation pipeline:
1. `SM89+` (`Ada / Hopper / Blackwell`) + `humming-kernels >= 0.1.16` capability gate (`check_humming_available`).
2. Real `HummingLayer` loading from `CanonicalInt4Weight` (`WINT4 G128` symmetric + dynamic per-token `FP8 E4M3FN`)
   followed by device layout `transform()`, with arbitrary `(*batch, K) <-> [M, K]` reshaping.
3. Precomputed `HummingKernel.prepare_kernels` + `_prepare_process_input_op` dispatch metadata (§3.2) and
   4-aligned FP32 token scale storage to eliminate per-layer Python dispatch overhead.
4. Deterministic `(0, 1]` `M=1` kernel overrides (`use_batch_invariant=True`, `use_stream_k=False`,
   `use_f16_accum=False`, `use_tma=False`, `use_warp_spec=False`, `use_mbarrier=False`) preserving H20 SM90
   tuned parameters while cleanly deferring to official batch-invariant heuristics on other GPUs (e.g. SM120) (§3.4).
5. Built-in JIT C++ `M=1` host launcher caching `humming::launch_process_input` and `humming::launch_kernel.out`
   typed dispatcher handles with per-layer dedicated scratch buffers and independent outputs (§3.5).
6. Zero-sync dense-mask fallback for `in_sel / out_sel` so `MWOP` + `Humming` + `DecodeGraphRunner` co-mount cleanly (§4).

Provenance: Original integration bridge for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

import copy
from dataclasses import dataclass
from typing import Any, Callable, Mapping, Sequence

import torch
from torch import nn

from omnispeed.core.backend_registry import register_linear_backend
from omnispeed.core.quant_format import CanonicalInt4Weight
from omnispeed.core.types import BackendCapabilityError, ConfigValidationError
from omnispeed.integrations._humming_cpp import (
    build_default_cpp_m1_runner,
    ensure_build_toolchain_on_path,
)

MIN_HUMMING_VERSION: tuple[int, int, int] = (0, 1, 16)
_CPP_DECODE_RUNNER_FACTORY: Callable[..., Any] | None = None

# Verified H20 (SM90, 78 SM) deterministic M=1 winning shapes (§3.4 of Humming WINT4+AFP8 spec).
H20_M1_TUNING_TABLE: dict[tuple[int, int], tuple[tuple[int, int, int], tuple[int, int, int], int]] = {
    (4608, 3584): ((8, 128, 128), (8, 32, 128), 5),    # Qwen2.5-VL-7B fused QKV
    (37888, 3584): ((8, 256, 128), (8, 64, 128), 3),   # Qwen2.5-VL-7B fused gate/up
    (3584, 3584): ((8, 128, 128), (8, 32, 128), 5),    # Qwen2.5-VL-7B o_proj
    (3584, 18944): ((8, 128, 128), (8, 32, 128), 5),   # Qwen2.5-VL-7B down_proj
}


@dataclass(frozen=True)
class HummingKernelConfig:
    """Deterministic `M`-bucket Humming kernel configuration (§3.4)."""

    m_min: int
    m_max: int
    block_shape: tuple[int, int, int]
    warp_shape: tuple[int, int, int]
    num_stages: int
    use_batch_invariant: bool = True
    use_stream_k: bool = False
    use_f16_accum: bool = False
    use_tma: bool = False
    use_warp_spec: bool = False
    use_mbarrier: bool = False

    def to_humming_tuning_dict(self, base: Mapping[str, Any] | None = None) -> dict[str, Any]:
        """Convert to a `humming-kernels >= 0.1.16` `TuningConfig` dict overlaid on `base`."""
        out: dict[str, Any] = dict(base) if base is not None else {}
        out.update(
            {
                "block_shape": list(self.block_shape),
                "warp_shape": list(self.warp_shape),
                "num_stages": int(self.num_stages),
                "use_stream_k": bool(self.use_stream_k),
                "use_f16_accum": bool(self.use_f16_accum),
                "use_tma": bool(self.use_tma),
                "use_warp_spec": bool(self.use_warp_spec),
                "use_mbarrier": bool(self.use_mbarrier),
            }
        )
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "range": (self.m_min, self.m_max),
            "block_shape": self.block_shape,
            "warp_shape": self.warp_shape,
            "block_m": self.block_shape[0],
            "block_n": self.block_shape[1],
            "block_k": self.block_shape[2],
            "num_stages": self.num_stages,
            "use_batch_invariant": self.use_batch_invariant,
            "use_stream_k": self.use_stream_k,
            "use_f16_accum": self.use_f16_accum,
            "use_tma": self.use_tma,
            "use_warp_spec": self.use_warp_spec,
            "use_mbarrier": self.use_mbarrier,
        }


def _match_m1_override(
    out_features: int,
    in_features: int,
    *,
    sm_arch: tuple[int, int],
    num_sms: int | None = None,
    device_profile: str = "auto",
    tuning_overrides: Mapping[tuple[int, int], tuple[tuple[int, int, int], tuple[int, int, int], int]] | None = None,
) -> tuple[tuple[int, int, int], tuple[int, int, int], int] | None:
    shape_key = (int(out_features), int(in_features))
    if tuning_overrides is not None and shape_key in tuning_overrides:
        return tuning_overrides[shape_key]
    is_h20 = device_profile.lower() == "h20" or (
        device_profile.lower() == "auto" and sm_arch == (9, 0) and (num_sms is None or int(num_sms) == 78)
    )
    if is_h20 and shape_key in H20_M1_TUNING_TABLE:
        return H20_M1_TUNING_TABLE[shape_key]
    return None


def build_humming_deterministic_configs(
    out_features: int,
    in_features: int,
    *,
    b_max: int = 1,
    sm_arch: tuple[int, int] = (9, 0),
    num_sms: int | None = None,
    device_profile: str = "auto",
    tuning_overrides: Mapping[tuple[int, int], tuple[tuple[int, int, int], tuple[int, int, int], int]] | None = None,
) -> list[dict[str, Any]]:
    """Build deterministic `(0, b_max]` Humming `M=1` configuration descriptor (aligned with §3.4)."""
    if b_max <= 0:
        raise ConfigValidationError(f"b_max must be positive, got {b_max}.")
    matched = _match_m1_override(
        out_features,
        in_features,
        sm_arch=sm_arch,
        num_sms=num_sms,
        device_profile=device_profile,
        tuning_overrides=tuning_overrides,
    )
    if matched is not None:
        blk, wrp, stages = matched
    elif sm_arch >= (12, 0):
        # Safe SM120 (Blackwell) batch-invariant baseline (`block_k == warp_k`, `use_stream_k=False`).
        blk = (16, 64, 64)
        wrp = (16, 32, 64)
        stages = 3
    else:
        blk = (8, 256, 128) if int(out_features) >= 30_000 else (8, 128, 128)
        wrp = (8, 64, 128) if int(out_features) >= 30_000 else (8, 32, 128)
        stages = 3 if int(out_features) >= 30_000 else 5

    cfg = HummingKernelConfig(
        m_min=0,
        m_max=int(b_max),
        block_shape=blk,
        warp_shape=wrp,
        num_stages=stages,
        use_batch_invariant=True,
        use_stream_k=False,
        use_f16_accum=False,
        use_tma=False,
        use_warp_spec=False,
        use_mbarrier=False,
    )
    return [cfg.to_dict()]


def apply_m1_tuning_override_to_intervals(
    base_intervals: Sequence[Sequence[Any]],
    *,
    out_features: int,
    in_features: int,
    sm_arch: tuple[int, int],
    num_sms: int | None = None,
    device_profile: str = "auto",
    tuning_overrides: Mapping[tuple[int, int], tuple[tuple[int, int, int], tuple[int, int, int], int]] | None = None,
) -> list[list[Any]]:
    """Overlay a deterministic `(0, 1]` M=1 kernel config while keeping all `M > 1` dispatch intervals intact."""
    intervals = [[int(lo), int(hi), copy.deepcopy(dict(cfg))] for lo, hi, cfg in base_intervals]
    matched = _match_m1_override(
        out_features,
        in_features,
        sm_arch=sm_arch,
        num_sms=num_sms,
        device_profile=device_profile,
        tuning_overrides=tuning_overrides,
    )
    if matched is None or not intervals:
        return intervals

    blk, wrp, stages = matched
    override_cfg = HummingKernelConfig(
        m_min=0,
        m_max=1,
        block_shape=blk,
        warp_shape=wrp,
        num_stages=stages,
    )
    out: list[list[Any]] = []
    inserted = False
    for lo, hi, cfg in intervals:
        if not inserted and lo <= 0 and (hi <= 0 or hi >= 1):
            m1_dict = override_cfg.to_humming_tuning_dict(base=cfg)
            out.append([0, 1, m1_dict])
            inserted = True
            if hi <= 0 or hi > 1:
                out.append([1, hi, cfg])
        else:
            out.append([lo, hi, cfg])
    return out


def _parse_ver_tuple(ver_str: str) -> tuple[int, ...]:
    nums: list[int] = []
    for part in ver_str.split(".")[:3]:
        digits = "".join(ch for ch in part if ch.isdigit())
        if digits:
            nums.append(int(digits))
    return tuple(nums)


def check_humming_available(device: torch.device | int | None = None) -> tuple[Any, tuple[int, int]]:
    """Verify `SM89+` (`Ada / Hopper / Blackwell`) GPU capability and `humming-kernels >= 0.1.16`."""
    if not torch.cuda.is_available():
        raise BackendCapabilityError("Humming WINT4+AFP8 requires a CUDA GPU (SM89+), but CUDA is unavailable.")
    cap = torch.cuda.get_device_capability(device)
    if cap < (8, 9):
        raise BackendCapabilityError(
            f"Humming WINT4+AFP8 requires SM89+ (Ada/Hopper/Blackwell, e.g. H20 or RTX PRO 6000), got SM{cap[0]}{cap[1]}; "
            "use `scheme='rtn_int4_g128'` on SM80 (A800/A100) or `emulate_fp8=True` for reference checks."
        )
    ensure_build_toolchain_on_path()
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


def _apply_dense_mask_fallback(
    full_fn: Callable[[torch.Tensor], torch.Tensor],
    x: torch.Tensor,
    *,
    in_features: int,
    out_features: int,
    bias: torch.Tensor | None,
    in_sel: torch.Tensor | None,
    out_sel: torch.Tensor | None,
    x_is_compact: bool,
) -> torch.Tensor:
    """Zero-sync dense-mask fallback for swizzled backends that cannot slice weights at runtime (§4 MWOP)."""
    dev, dt = x.device, x.dtype
    if out_sel is not None and int(out_sel.shape[0]) == 0:
        return x.new_zeros((*x.shape[:-1], 0))
    if in_sel is not None and int(in_sel.shape[0]) == 0:
        n_out = out_features if out_sel is None else int(out_sel.shape[0])
        if bias is None:
            return x.new_zeros((*x.shape[:-1], n_out))
        b_cast = bias.to(device=dev, dtype=dt)
        b_sub = b_cast.index_select(0, out_sel.to(device=dev, dtype=torch.int64)) if out_sel is not None else b_cast
        return b_sub.view(*([1] * (x.ndim - 1)), n_out).expand(*x.shape[:-1], n_out).clone()

    if in_sel is not None:
        i_idx = in_sel.to(device=dev, dtype=torch.int64)
        if x_is_compact:
            x_full = x.new_zeros((*x.shape[:-1], in_features))
            x_full.index_copy_(-1, i_idx, x)
        else:
            col_m = x.new_zeros(in_features)
            col_m.index_fill_(0, i_idx, 1.0)
            x_full = x * col_m
    else:
        x_full = x

    y = full_fn(x_full)
    if out_sel is not None:
        y = y.index_select(-1, out_sel.to(device=dev, dtype=torch.int64))
    return y


class HummingLinearBackend:
    """`LinearBackend` over `humming-kernels >= 0.1.16` (`WINT4 G128 + dynamic per-token AFP8`).

    Precomputes GEMM & dynamic input quantization dispatch metadata at prepare time (§3.2),
    applies deterministic `(0, 1]` `M=1` kernel overrides (§3.4), optionally dispatches `M=1`
    through a single C++ typed-dispatcher host call (§3.5), and supports zero-sync dense-mask
    fallback for `MWOP` `in_sel / out_sel` subset calls (§4).
    """

    def __init__(
        self,
        canon: CanonicalInt4Weight,
        *,
        b_max: int = 1,
        input_scale_inv: torch.Tensor | None = None,
        use_cpp_m1: bool = True,
        device_profile: str = "auto",
        tuning_overrides: Mapping[tuple[int, int], tuple[tuple[int, int, int], tuple[int, int, int], int]] | None = None,
        should_check_tensor: bool = False,
    ) -> None:
        dev = canon.qweight.device if canon.qweight.is_cuda else torch.device("cuda", torch.cuda.current_device())
        _, sm_cap = check_humming_available(dev)
        min_k_align = max(128, int(canon.group_size))
        if canon.in_features % min_k_align != 0:
            raise BackendCapabilityError(
                f"Humming WINT4+AFP8 requires K={canon.in_features} divisible by {min_k_align}."
            )
        self._in_features = int(canon.in_features)
        self._out_features = int(canon.out_features)
        self._group_size = int(canon.group_size)
        self._out_dtype = torch.bfloat16
        self._input_scale_inv = input_scale_inv.to(device=dev, dtype=self._out_dtype) if input_scale_inv is not None else None
        self._orig_bias = canon.bias.detach().to(device=dev, dtype=self._out_dtype).contiguous() if canon.bias is not None else None
        self._should_check_tensor = bool(should_check_tensor)

        from humming.config import InputQuantizationMode  # type: ignore[import-not-found]
        from humming.forward import _resolve_use_pdl  # type: ignore[import-not-found]
        from humming.kernel.humming import HummingKernel  # type: ignore[import-not-found]
        from humming.layer import HummingLayer  # type: ignore[import-not-found]
        from humming.ops.input import _prepare_process_input_op  # type: ignore[import-not-found]
        from humming.ops.utils import init_humming_launcher  # type: ignore[import-not-found]
        from humming.schema import HummingInputSchema, HummingWeightSchema  # type: ignore[import-not-found]

        # Single-threaded launcher init prevents ThreadPoolExecutor races inside `compile_many`!
        init_humming_launcher()

        w_schema = HummingWeightSchema(
            b_dtype="uint4",
            bs_dtype="bfloat16",
            weight_scale_group_size=self._group_size,
            has_zero_point=False,
        )
        in_schema = HummingInputSchema(
            a_dtype="float8e4m3",
            input_scale_dtype="float32",
            input_quant_mode=InputQuantizationMode.DynamicToken,
        )

        pad_n = 1 if (self._out_features % 64 == 0) else 64
        pad_k = 1 if (self._in_features % 128 == 0) else 128

        with torch.cuda.device(dev):
            layer = HummingLayer(
                shape_n=self._out_features,
                shape_k=self._in_features,
                weight_config=w_schema,
                input_config=in_schema,
                pad_n_to_multiple=pad_n,
                pad_k_to_multiple=pad_k,
                has_bias=(self._orig_bias is not None),
                torch_dtype=self._out_dtype,
            ).to(dev)

            load_tensors: dict[str, torch.Tensor] = {
                "weight": canon.qweight.detach().to(device=dev, dtype=torch.int32).contiguous(),
                "weight_scale": canon.scales.detach().to(device=dev, dtype=self._out_dtype).contiguous(),
            }
            if self._orig_bias is not None:
                load_tensors["bias"] = self._orig_bias
            layer.load_from_tensors(load_tensors)
            layer.transform()

            assert layer.humming_config is not None
            lcfg = layer.humming_config
            num_sms = int(torch.cuda.get_device_properties(dev).multi_processor_count)
            compute_cfg: dict[str, Any] = {"use_batch_invariant": True, "use_f16_accum": False}
            _, _, base_intervals = HummingKernel._resolve_configs(lcfg.to_str(), compute_cfg, None, device=dev)
            tuned_intervals = apply_m1_tuning_override_to_intervals(
                base_intervals,
                out_features=self._out_features,
                in_features=self._in_features,
                sm_arch=sm_cap,
                num_sms=num_sms,
                device_profile=device_profile,
                tuning_overrides=tuning_overrides,
            )

            self._layer = layer
            self._layer_config = lcfg
            self._compute_config = compute_cfg
            self.configs = build_humming_deterministic_configs(
                self._out_features,
                self._in_features,
                b_max=b_max,
                sm_arch=sm_cap,
                num_sms=num_sms,
                device_profile=device_profile,
                tuning_overrides=tuning_overrides,
            )
            self._tuned_intervals = tuned_intervals

            # §3.2 Precompute GEMM & input-quantization dispatch metadata (CPU int64 tensors):
            self._gemm_configs: torch.Tensor = HummingKernel.prepare_kernels(
                lcfg.to_str(), compute_cfg, tuned_intervals, device=dev
            ).contiguous()

            dummy_m1 = torch.empty((1, self._in_features), dtype=self._out_dtype, device=dev)
            use_pdl_m1 = bool(_resolve_use_pdl(lcfg, dummy_m1, None))
            proc_m1, _, _, _ = _prepare_process_input_op(
                dummy_m1,
                quant_mode="dynamic_token",
                quant_dtype="float8e4m3",
                group_scale_dtype="float32",
                use_pdl=use_pdl_m1,
            )
            self._proc_configs_m1: torch.Tensor = proc_m1.contiguous()

            dummy_pf = torch.empty((64, self._in_features), dtype=self._out_dtype, device=dev)
            use_pdl_pf = bool(_resolve_use_pdl(lcfg, dummy_pf, None))
            if use_pdl_pf == use_pdl_m1:
                self._proc_configs_prefill = self._proc_configs_m1
            else:
                proc_pf, _, _, _ = _prepare_process_input_op(
                    dummy_pf,
                    quant_mode="dynamic_token",
                    quant_dtype="float8e4m3",
                    group_scale_dtype="float32",
                    use_pdl=use_pdl_pf,
                )
                self._proc_configs_prefill = proc_pf.contiguous()

            # Per-layer dedicated M=1 scratch buffers (FP32 token scale storage 4-aligned per §3.2):
            self._m1_fp8_buf = torch.empty((1, self._in_features), dtype=torch.float8_e4m3fn, device=dev)
            self._m1_token_scale_storage = torch.empty((4,), dtype=torch.float32, device=dev)
            self._m1_token_scale_view = self._m1_token_scale_storage[:1].view(1, 1)
            self._locks: torch.Tensor = layer.locks

            # §3.5 Optional C++ M=1 host runner caching typed dispatcher handles:
            self._cpp_m1_runner: Any | None = None
            custom_factory = get_cpp_decode_runner_factory()
            if custom_factory is not None:
                self._cpp_m1_runner = custom_factory(
                    proc_configs=self._proc_configs_m1,
                    gemm_configs=self._gemm_configs,
                    weight=self._layer.weight,
                    weight_scale=self._layer.weight_scale,
                    bias=getattr(self._layer, "bias", None),
                    locks=self._locks,
                    fp8_buf=self._m1_fp8_buf,
                    token_scale_view=self._m1_token_scale_view,
                    shape_n=self._out_features,
                    should_check_tensor=self._should_check_tensor,
                )
            elif use_cpp_m1:
                self._cpp_m1_runner = build_default_cpp_m1_runner(
                    proc_configs=self._proc_configs_m1,
                    gemm_configs=self._gemm_configs,
                    weight=self._layer.weight,
                    weight_scale=self._layer.weight_scale,
                    bias=getattr(self._layer, "bias", None),
                    locks=self._locks,
                    fp8_buf=self._m1_fp8_buf,
                    token_scale_view=self._m1_token_scale_view,
                    shape_n=self._out_features,
                    should_check_tensor=self._should_check_tensor,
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
    def qweight(self) -> torch.Tensor:
        """Transformed device weight buffer (exposed for `DecodeGraphRunner` fingerprinting)."""
        return self._layer.weight

    @property
    def uses_cpp_m1(self) -> bool:
        return self._cpp_m1_runner is not None

    @property
    def supports_row_slice(self) -> bool:
        return False

    @property
    def supports_group_col_slice(self) -> bool:
        return False

    def _run_full_2d(self, x_2d: torch.Tensor) -> torch.Tensor:
        m_rows = int(x_2d.shape[0])
        if m_rows == 0:
            return x_2d.new_empty((0, self._out_features), dtype=self._out_dtype)
        x_in = x_2d if (x_2d.dtype == self._out_dtype and x_2d.is_contiguous()) else x_2d.to(self._out_dtype).contiguous()
        bias = getattr(self._layer, "bias", None)

        if m_rows == 1:
            if self._cpp_m1_runner is not None:
                return self._cpp_m1_runner.run_m1(x_in)
            out = torch.empty((1, self._out_features), dtype=self._out_dtype, device=x_in.device)
            torch.ops.humming.launch_process_input.default(
                self._proc_configs_m1,
                x_in,
                self._m1_fp8_buf,
                None,
                self._m1_token_scale_view,
                None,
                None,
                None,
            )
            torch.ops.humming.launch_kernel.out(
                self._gemm_configs,
                self._m1_fp8_buf,
                self._layer.weight,
                self._layer.weight_scale,
                None,
                self._m1_token_scale_view,
                None,
                None,
                bias,
                out,
                None,
                None,
                None,
                None,
                self._locks,
                1,
                1,
                self._should_check_tensor,
            )
            return out

        dev = x_in.device
        fp8_in = torch.empty((m_rows, self._in_features), dtype=torch.float8_e4m3fn, device=dev)
        aligned_rows = ((m_rows + 3) // 4) * 4
        ts_view = torch.empty((aligned_rows,), dtype=torch.float32, device=dev)[:m_rows].view(m_rows, 1)
        out = torch.empty((m_rows, self._out_features), dtype=self._out_dtype, device=dev)
        torch.ops.humming.launch_process_input.default(
            self._proc_configs_prefill,
            x_in,
            fp8_in,
            None,
            ts_view,
            None,
            None,
            None,
        )
        torch.ops.humming.launch_kernel.out(
            self._gemm_configs,
            fp8_in,
            self._layer.weight,
            self._layer.weight_scale,
            None,
            ts_view,
            None,
            None,
            bias,
            out,
            None,
            None,
            None,
            None,
            self._locks,
            1,
            m_rows,
            self._should_check_tensor,
        )
        return out

    def _run_full_nd(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        batch_shape = x.shape[:-1]
        m_rows = int(x.numel() // max(1, self._in_features))
        x_2d = x.reshape(m_rows, self._in_features)
        y_2d = self._run_full_2d(x_2d)
        y = y_2d.view(*batch_shape, self._out_features)
        return y if y.dtype == orig_dtype else y.to(orig_dtype)

    def __call__(
        self,
        x: torch.Tensor,
        *,
        in_sel: torch.Tensor | None = None,
        out_sel: torch.Tensor | None = None,
        x_is_compact: bool = False,
        prefer_ref: bool = False,
    ) -> torch.Tensor:
        del prefer_ref
        if self._input_scale_inv is not None:
            sc = self._input_scale_inv.to(device=x.device, dtype=x.dtype)
            if in_sel is not None and x_is_compact:
                sc = sc.index_select(0, in_sel.to(device=x.device, dtype=torch.int64))
            x = x * sc
        if in_sel is None and out_sel is None:
            return self._run_full_nd(x)
        return _apply_dense_mask_fallback(
            self._run_full_nd,
            x,
            in_features=self._in_features,
            out_features=self._out_features,
            bias=self._orig_bias,
            in_sel=in_sel,
            out_sel=out_sel,
            x_is_compact=x_is_compact,
        )


def enable(
    *,
    b_max: int = 1,
    use_cpp_m1: bool = True,
    device_profile: str = "auto",
    tuning_overrides: Mapping[tuple[int, int], tuple[tuple[int, int, int], tuple[int, int, int], int]] | None = None,
) -> None:
    """Register `humming_wint4_afp8` in `omnispeed.core.backend_registry` (validates capability on instantiation)."""

    def _factory(canon: CanonicalInt4Weight, **kwargs: Any) -> HummingLinearBackend:
        return HummingLinearBackend(
            canon,
            b_max=int(kwargs.get("b_max", b_max)),
            input_scale_inv=kwargs.get("input_scale_inv"),
            use_cpp_m1=bool(kwargs.get("use_cpp_m1", use_cpp_m1)),
            device_profile=str(kwargs.get("device_profile", device_profile)),
            tuning_overrides=kwargs.get("tuning_overrides", tuning_overrides),
        )

    register_linear_backend("humming_wint4_afp8", _factory)
    register_linear_backend("humming", _factory)


class _AdoptedExternalBackend:
    """Thin `LinearBackend` adapter over an externally pre-fused/pre-quantized module with dense-mask fallback."""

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
        del prefer_ref
        if in_sel is None and out_sel is None:
            return self._mod(x)
        raw_bias = getattr(self._mod, "bias", None)
        bias_t = raw_bias if isinstance(raw_bias, torch.Tensor) else None
        return _apply_dense_mask_fallback(
            self._mod,
            x,
            in_features=self._in_features,
            out_features=self._out_features,
            bias=bias_t,
            in_sel=in_sel,
            out_sel=out_sel,
            x_is_compact=x_is_compact,
        )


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
                or (
                    spec.projections[first_key].in_features
                    if first_key in spec.projections and hasattr(spec.projections[first_key], "in_features")
                    else 0
                )
            )
            if in_feat <= 0 and isinstance(getattr(raw_fused, "weight", None), torch.Tensor) and raw_fused.weight.ndim == 2:
                in_feat = int(raw_fused.weight.shape[1])
            if isinstance(raw_fused, FusedProjection):
                fused_wrap = raw_fused
            elif (
                isinstance(getattr(raw_fused, "weight", None), torch.Tensor)
                and raw_fused.weight.ndim == 2
                and raw_fused.weight.is_floating_point()
            ):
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
    """Register optional custom C++ `M=1` Decode runner factory (`None` restores built-in extension)."""
    global _CPP_DECODE_RUNNER_FACTORY
    _CPP_DECODE_RUNNER_FACTORY = factory


def get_cpp_decode_runner_factory() -> Callable[..., Any] | None:
    return _CPP_DECODE_RUNNER_FACTORY


__all__ = [
    "H20_M1_TUNING_TABLE",
    "HummingKernelConfig",
    "HummingLinearBackend",
    "MIN_HUMMING_VERSION",
    "adopt",
    "apply_m1_tuning_override_to_intervals",
    "build_humming_deterministic_configs",
    "check_humming_available",
    "enable",
    "get_cpp_decode_runner_factory",
    "register_cpp_decode_runner",
]
