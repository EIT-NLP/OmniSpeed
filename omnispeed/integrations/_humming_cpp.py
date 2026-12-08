# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Optional C++ `M=1` host launcher caching `humming` typed dispatcher handles (§3.5).

Layer L5 (`omnispeed.integrations`): lazy-compiled via `torch.utils.cpp_extension.load_inline`
against the exact `humming-kernels >= 0.1.16` `TORCH_LIBRARY` schema:
  - `humming::launch_process_input`
  - `humming::launch_kernel.out`

Each layer owns dedicated FP8 input, 4-aligned FP32 token scale, and Stream-K lock buffers,
and allocates a fresh output tensor per call so callers retain independent output lifetimes.
Provenance: Original integration helper for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path
import sys
import threading
from typing import Any

import torch

_CPP_MOD_LOCK = threading.Lock()
_CPP_MOD_CACHE: Any | None = None
_CPP_MOD_ERROR: str | None = None

_CPP_SOURCE = r"""
#include <torch/extension.h>
#include <ATen/core/dispatch/Dispatcher.h>
#include <c10/core/SymInt.h>
#include <optional>
#include <string>

namespace {

using ProcessInputFn = void(
    at::Tensor,
    at::Tensor,
    at::Tensor,
    std::optional<at::Tensor>,
    std::optional<at::Tensor>,
    std::optional<at::Tensor>,
    std::optional<at::Tensor>,
    std::optional<at::Tensor>);

using LaunchKernelOutFn = void(
    at::Tensor,
    at::Tensor,
    at::Tensor,
    at::Tensor,
    std::optional<at::Tensor>,
    std::optional<at::Tensor>,
    std::optional<at::Tensor>,
    std::optional<at::Tensor>,
    std::optional<at::Tensor>,
    at::Tensor,
    std::optional<at::Tensor>,
    std::optional<at::Tensor>,
    std::optional<at::Tensor>,
    std::optional<at::Tensor>,
    at::Tensor,
    c10::SymInt,
    c10::SymInt,
    bool);

class HummingM1Runner {
 public:
  HummingM1Runner(
      at::Tensor proc_configs,
      at::Tensor gemm_configs,
      at::Tensor weight,
      at::Tensor weight_scale,
      std::optional<at::Tensor> bias,
      at::Tensor locks,
      at::Tensor fp8_buf,
      at::Tensor token_scale_view,
      int64_t shape_n,
      bool should_check_tensor)
      : proc_configs_(std::move(proc_configs)),
        gemm_configs_(std::move(gemm_configs)),
        weight_(std::move(weight)),
        weight_scale_(std::move(weight_scale)),
        bias_(std::move(bias)),
        locks_(std::move(locks)),
        fp8_buf_(std::move(fp8_buf)),
        token_scale_view_(std::move(token_scale_view)),
        shape_n_(shape_n),
        should_check_tensor_(should_check_tensor),
        proc_op_(c10::Dispatcher::singleton()
                     .findSchemaOrThrow("humming::launch_process_input", "")
                     .typed<ProcessInputFn>()),
        gemm_op_(c10::Dispatcher::singleton()
                     .findSchemaOrThrow("humming::launch_kernel", "out")
                     .typed<LaunchKernelOutFn>()) {
    TORCH_CHECK(proc_configs_.is_cpu() && proc_configs_.scalar_type() == at::kLong,
                "proc_configs must be a contiguous CPU int64 tensor.");
    TORCH_CHECK(gemm_configs_.is_cpu() && gemm_configs_.scalar_type() == at::kLong,
                "gemm_configs must be a contiguous CPU int64 tensor.");
    TORCH_CHECK(fp8_buf_.dim() == 2 && fp8_buf_.size(0) == 1,
                "fp8_buf must have shape [1, K].");
    TORCH_CHECK(token_scale_view_.dim() == 2 && token_scale_view_.size(0) == 1 && token_scale_view_.size(1) == 1,
                "token_scale_view must have shape [1, 1].");
  }

  at::Tensor run_m1(const at::Tensor& x_2d) const {
    TORCH_CHECK(x_2d.dim() == 2 && x_2d.size(0) == 1,
                "HummingM1Runner.run_m1 expects 2D input with M=1.");
    at::Tensor x_in = x_2d.is_contiguous() ? x_2d : x_2d.contiguous();
    at::Tensor out = at::empty({1, shape_n_}, x_in.options());

    proc_op_.call(
        proc_configs_,
        x_in,
        fp8_buf_,
        std::nullopt,
        token_scale_view_,
        std::nullopt,
        std::nullopt,
        std::nullopt);

    gemm_op_.call(
        gemm_configs_,
        fp8_buf_,
        weight_,
        weight_scale_,
        std::nullopt,
        token_scale_view_,
        std::nullopt,
        std::nullopt,
        bias_,
        out,
        std::nullopt,
        std::nullopt,
        std::nullopt,
        std::nullopt,
        locks_,
        c10::SymInt(1),
        c10::SymInt(1),
        should_check_tensor_);

    return out;
  }

 private:
  at::Tensor proc_configs_;
  at::Tensor gemm_configs_;
  at::Tensor weight_;
  at::Tensor weight_scale_;
  std::optional<at::Tensor> bias_;
  at::Tensor locks_;
  at::Tensor fp8_buf_;
  at::Tensor token_scale_view_;
  int64_t shape_n_;
  bool should_check_tensor_;
  c10::TypedOperatorHandle<ProcessInputFn> proc_op_;
  c10::TypedOperatorHandle<LaunchKernelOutFn> gemm_op_;
};

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  py::class_<HummingM1Runner>(m, "HummingM1Runner")
      .def(py::init<
           at::Tensor,
           at::Tensor,
           at::Tensor,
           at::Tensor,
           std::optional<at::Tensor>,
           at::Tensor,
           at::Tensor,
           at::Tensor,
           int64_t,
           bool>())
      .def("run_m1", &HummingM1Runner::run_m1);
}
"""


def ensure_build_toolchain_on_path() -> None:
    """Ensure active Python `bin/` (containing `ninja`) and CUDA toolkit `bin/` are discoverable on `PATH`."""
    py_bin = str(Path(sys.executable).resolve().parent)
    path_parts = os.environ.get("PATH", "").split(os.pathsep) if os.environ.get("PATH") else []
    additions: list[str] = []
    if py_bin and py_bin not in path_parts:
        additions.append(py_bin)

    cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if not cuda_home:
        cuda_ver = getattr(torch.version, "cuda", None)
        cands = ([f"/usr/local/cuda-{cuda_ver}"] if isinstance(cuda_ver, str) and cuda_ver else []) + [
            "/usr/local/cuda"
        ]
        for cand in cands:
            if os.path.isfile(os.path.join(cand, "bin", "nvcc")):
                cuda_home = cand
                os.environ["CUDA_HOME"] = cand
                break
    if cuda_home:
        cuda_bin = os.path.join(cuda_home, "bin")
        if os.path.isdir(cuda_bin) and cuda_bin not in path_parts:
            additions.append(cuda_bin)
    if additions:
        os.environ["PATH"] = os.pathsep.join([*additions, *path_parts])


def get_humming_m1_cpp_module(*, verbose: bool = False) -> Any | None:
    """Compile (once per PyTorch/source signature) and return the C++ `HummingM1Runner` extension module."""
    global _CPP_MOD_CACHE, _CPP_MOD_ERROR
    if _CPP_MOD_CACHE is not None:
        return _CPP_MOD_CACHE
    if _CPP_MOD_ERROR is not None:
        return None
    with _CPP_MOD_LOCK:
        if _CPP_MOD_CACHE is not None:
            return _CPP_MOD_CACHE
        if _CPP_MOD_ERROR is not None:
            return None
        try:
            ensure_build_toolchain_on_path()
            from torch.utils.cpp_extension import load_inline

            sig_str = f"{torch.__version__}|{torch.version.cuda}|{_CPP_SOURCE}"
            digest = hashlib.sha256(sig_str.encode("utf-8")).hexdigest()[:12]
            mod_name = f"omnispeed_humming_m1_{digest}"
            cache_root = Path(os.environ.get("OMNISPEED_CACHE_DIR", Path.home() / ".cache" / "omnispeed"))
            build_dir = cache_root / "humming_m1_ext" / mod_name
            build_dir.mkdir(parents=True, exist_ok=True)
            mod = load_inline(
                name=mod_name,
                cpp_sources=[_CPP_SOURCE],
                functions=None,
                build_directory=str(build_dir),
                extra_cflags=["-O3", "-std=c++17"],
                with_cuda=False,
                is_python_module=True,
                verbose=verbose,
            )
            _CPP_MOD_CACHE = mod
            return mod
        except Exception as exc:
            _CPP_MOD_ERROR = f"{type(exc).__name__}: {exc}"
            return None


def build_default_cpp_m1_runner(
    *,
    proc_configs: torch.Tensor,
    gemm_configs: torch.Tensor,
    weight: torch.Tensor,
    weight_scale: torch.Tensor,
    bias: torch.Tensor | None,
    locks: torch.Tensor,
    fp8_buf: torch.Tensor,
    token_scale_view: torch.Tensor,
    shape_n: int,
    should_check_tensor: bool = False,
) -> Any | None:
    """Instantiate the built-in C++ `HummingM1Runner` for one transformed Humming layer."""
    mod = get_humming_m1_cpp_module()
    if mod is None:
        return None
    return mod.HummingM1Runner(
        proc_configs.contiguous(),
        gemm_configs.contiguous(),
        weight,
        weight_scale,
        bias,
        locks,
        fp8_buf,
        token_scale_view,
        int(shape_n),
        bool(should_check_tensor),
    )


def get_cpp_m1_build_error() -> str | None:
    return _CPP_MOD_ERROR


__all__ = [
    "build_default_cpp_m1_runner",
    "ensure_build_toolchain_on_path",
    "get_cpp_m1_build_error",
    "get_humming_m1_cpp_module",
]
