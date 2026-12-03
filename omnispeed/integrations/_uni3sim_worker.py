# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Isolated child-process `Uni³Sim` worker (`stdin/stdout` line-delimited JSON-RPC).

Layer L5 (`omnispeed.integrations._uni3sim_worker`): ONLY executed inside a dedicated subprocess
spawned by `omnispeed.integrations.uni3sim` so `Uni³Sim`'s top-level `from src.kernel...` imports
NEVER pollute the host Python process's `sys.modules["src"]`.

Enforces honest 3-tier support reporting:
- `calibrated`: native `Uni³Sim` `HWSpec + select_launch_config + KernelPredictionMemo` (`midlayer`);
- `analytical_extrapolation`: `HWSpec` TensorCore / HBM / launch-floor Roofline for `W4G128` (`int4pack` /
  Humming W4A16 — NEVER mislabeled as `marlin` or `fp8`), `gather_scatter`, `fused_moe`, or non-64/128 FA2;
- `unsupported`: `Qwen3.5 GatedDeltaNet` (`gdn_linear_attn` — NEVER mislabeled as H200 `kimi_k3_kda`),
  explicitly listed in `unsupported_ops` while keeping `calibrated_ms` strictly uncontaminated.

Provenance: Clean-room subprocess bridge for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

import argparse
from collections import OrderedDict
import json
import math
import os
from pathlib import Path
import sys
from typing import Any, Mapping


def _extract_hw_roofline(hw: Any) -> tuple[float, float, int, float]:
    """Return `(tensor_flops_s, hbm_bw_bytes_s, hbm_size_bytes, launch_floor_s)` from `HWSpec`."""
    tensor_res = hw.resource_by_role("compute_tensor")
    dram_res = hw.resource_by_role("dram")
    tensor_flops = float(tensor_res.capacity)
    hbm_bw = float(dram_res.capacity)
    hbm_bytes = int(getattr(dram_res, "size_bytes", 0) or (80 * 1024**3))
    # Conservative standalone kernel launch span floor (~3.5 us eager, ~1.5 us CUDA-graph replayed):
    launch_floor_s = 3.5e-6
    return tensor_flops, hbm_bw, hbm_bytes, launch_floor_s


def _analytical_extrapolate_s(
    op: Mapping[str, Any],
    *,
    tensor_flops: float,
    hbm_bw: float,
    launch_floor_s: float,
) -> tuple[float, str]:
    flops = float(op.get("flops", 0))
    bytes_io = float(op.get("bytes_io", 0))
    cat = str(op.get("category", ""))
    graph_rep = bool(op.get("graph_replayed", False))
    floor_s = 1.5e-6 if graph_rep else launch_floor_s

    # Account for small-M TensorCore utilization & INT4 nibble unpack ALU overhead without inventing fake kernels:
    eff_compute = tensor_flops * (0.65 if cat == "w4g128_gemm" else 0.75)
    eff_bw = hbm_bw * 0.82
    t_comp = flops / max(1.0, eff_compute)
    t_mem = bytes_io / max(1.0, eff_bw)
    bottleneck = "compute_tensor" if t_comp >= t_mem else "dram"
    t_s = max(floor_s, max(t_comp, t_mem))
    return t_s, bottleneck


class _WorkerEngine:
    def __init__(self, uni3sim_root: Path) -> None:
        self.uni3sim_root = uni3sim_root.resolve()
        root_str = str(self.uni3sim_root)
        if root_str not in sys.path:
            sys.path.insert(0, root_str)

        from src.kernel.hardware_spec import HWSpec  # type: ignore[import-not-found]
        from src.kernel.kernel_base import predict  # type: ignore[import-not-found]
        from src.kernel.kernel_spec import KernelKind, KernelSpec  # type: ignore[import-not-found]
        from src.kernel.launch_config.select_launch_config import select_launch_config  # type: ignore[import-not-found]

        self._HWSpec = HWSpec
        self._predict = predict
        self._KernelKind = KernelKind
        self._KernelSpec = KernelSpec
        self._select_launch_config = select_launch_config
        self._hw_cache: dict[str, Any] = {}
        self._memo: OrderedDict[tuple[Any, ...], tuple[float, str, str]] = OrderedDict()
        self._memo_max = 4096
        self._memo_hits = 0
        self._memo_misses = 0

    def _get_hw(self, hardware_id: str) -> Any:
        if hardware_id not in self._hw_cache:
            yaml_path = self.uni3sim_root / "configs" / "hardware" / f"{hardware_id}.yaml"
            if not yaml_path.is_file():
                raise FileNotFoundError(f"Uni³Sim hardware config not found: {yaml_path}")
            self._hw_cache[hardware_id] = self._HWSpec(str(yaml_path))
        return self._hw_cache[hardware_id]

    def _memo_predict(self, memo_key: tuple[Any, ...], ks: Any, hw: Any, algo: str) -> tuple[float, str, str]:
        if memo_key in self._memo:
            self._memo.move_to_end(memo_key)
            self._memo_hits += 1
            return self._memo[memo_key]
        self._memo_misses += 1
        pred = self._predict(ks, hw, method="midlayer")
        res = (float(pred.t_total_s), str(pred.bottleneck_group), algo)
        self._memo[memo_key] = res
        if len(self._memo) > self._memo_max:
            self._memo.popitem(last=False)
        return res

    def _predict_calibrated_op(self, hw: Any, hw_id: str, op: Mapping[str, Any]) -> tuple[float, str, str] | None:
        """Attempt exact calibrated `Uni³Sim` `midlayer` prediction; return `None` when outside calibrated domain."""
        cat = str(op["category"])
        dt = str(op.get("dtype", "bf16"))
        if dt not in ("bf16", "fp16"):
            dt = "bf16"
        sh = dict(op["shape"])
        sh_key = tuple(sorted((str(k), int(v)) for k, v in sh.items()))
        KK = self._KernelKind

        try:
            if cat == "gemm":
                sel_attrs = {
                    "launch_policy": "analytical_launch",
                    "a_layout": "row_major",
                    "b_layout": "row_major",
                    "c_layout": "row_major",
                    "trans_a": False,
                    "trans_b": True,
                    "has_bias": False,
                    "epilogue": "none",
                }
                launch = self._select_launch_config(hw_id, KK.GEMM, sh, dt, "gemm", sel_attrs, hw)
                ks = self._KernelSpec(kind=KK.GEMM, hardware_id=hw_id, shape=sh, dtype=dt, variant="gemm", launch=launch, attributes={})
                return self._memo_predict((hw_id, cat, dt, sh_key), ks, hw, str(launch.algorithm))

            if cat == "flash_attn":
                hdim = int(sh["head_dim"])
                hq = int(sh["num_query_heads"])
                hkv = int(sh["num_kv_heads"])
                bsz_fa = int(sh["batch"])
                q_len_fa = int(sh["q_len"])
                kv_len_fa = int(sh["kv_len"])
                if hdim not in (64, 128) or hkv <= 0 or (hq % hkv) != 0 or dt != "bf16":
                    return None
                is_dec = str(op["phase"]) == "decode"
                variant = "decode" if is_dec else "prefill"
                sel_attrs = {
                    "kv_layout": "paged_varlen",
                    "is_decode": is_dec,
                    "split_policy": "serving",
                    "causal": True,
                }
                ks_attrs = {
                    "causal": True,
                    "kv_layout": "paged_varlen",
                    "kv_dist": "uniform",
                    "fa_ksteps": None,
                    "fa_eff_mfrac": 1.0,
                    "q_lens": (q_len_fa,) * bsz_fa,
                    "kv_lens": (kv_len_fa,) * bsz_fa,
                }
                launch = self._select_launch_config(hw_id, KK.FLASH_ATTN, sh, "bf16", variant, sel_attrs, hw)
                ks = self._KernelSpec(
                    kind=KK.FLASH_ATTN, hardware_id=hw_id, shape=sh, dtype="bf16", variant=variant, launch=launch, attributes=ks_attrs
                )
                t_main, b_grp, algo = self._memo_predict((hw_id, cat, variant, sh_key), ks, hw, str(launch.algorithm))
                splits = int(getattr(getattr(launch, "tiling", None), "num_kv_splits", 1) or 1)
                if splits > 1:
                    comb_sel = {**sel_attrs, "num_kv_splits": splits}
                    comb_launch = self._select_launch_config(hw_id, KK.FLASH_ATTN, sh, "bf16", "combine", comb_sel, hw)
                    comb_ks = self._KernelSpec(
                        kind=KK.FLASH_ATTN, hardware_id=hw_id, shape=sh, dtype="bf16", variant="combine", launch=comb_launch, attributes=ks_attrs
                    )
                    t_comb, _, _ = self._memo_predict((hw_id, cat, "combine", splits, sh_key), comb_ks, hw, str(comb_launch.algorithm))
                    t_main += t_comb
                return t_main, b_grp, algo

            if cat == "rmsnorm":
                launch = self._select_launch_config(hw_id, KK.VECTOR, sh, dt, "rmsnorm", {}, hw)
                ks = self._KernelSpec(kind=KK.VECTOR, hardware_id=hw_id, shape=sh, dtype=dt, variant="rmsnorm", launch=launch, attributes={})
                return self._memo_predict((hw_id, cat, dt, sh_key), ks, hw, str(launch.algorithm))

            if cat == "rope":
                hq = int(sh["num_query_heads"])
                hkv = int(sh["num_kv_heads"])
                hdim = int(sh["head_dim"])
                rdim = int(sh["rotary_dim"])
                if hkv <= 0 or (hq % hkv) != 0 or rdim != hdim or (rdim % 2) != 0:
                    return None
                attrs = {"is_neox": True, "key_present": True}
                launch = self._select_launch_config(hw_id, KK.VECTOR, sh, dt, "rope", attrs, hw)
                ks = self._KernelSpec(kind=KK.VECTOR, hardware_id=hw_id, shape=sh, dtype=dt, variant="rope", launch=launch, attributes=attrs)
                return self._memo_predict((hw_id, cat, dt, sh_key), ks, hw, str(launch.algorithm))

            if cat == "swiglu":
                launch = self._select_launch_config(hw_id, KK.VECTOR, sh, dt, "silu", {}, hw)
                ks = self._KernelSpec(kind=KK.VECTOR, hardware_id=hw_id, shape=sh, dtype=dt, variant="silu", launch=launch, attributes={})
                return self._memo_predict((hw_id, cat, dt, sh_key), ks, hw, str(launch.algorithm))
        except (ValueError, NotImplementedError):
            return None

        return None

    def simulate(self, hardware_id: str, profile_spec: Mapping[str, Any]) -> dict[str, Any]:
        hw = self._get_hw(hardware_id)
        canon_hw_id = str(hw.hardware_id)
        tensor_flops, hbm_bw, hbm_bytes, launch_floor_s = _extract_hw_roofline(hw)

        calibrated_ms = 0.0
        extrapolated_ms = 0.0
        unsupported_extrap_ms = 0.0
        prefill_ms = 0.0
        decode_ms = 0.0
        gather_scatter_ms = 0.0
        has_w4g128 = False

        op_reports: list[dict[str, Any]] = []
        unsupported_ops: list[dict[str, Any]] = []

        for op in profile_spec.get("ops", ()):
            op_id = str(op["op_id"])
            cat = str(op["category"])
            phase = str(op["phase"])
            calls = max(1, int(op.get("call_count", 1)))

            if cat == "w4g128_gemm":
                has_w4g128 = True

            if cat == "gdn_linear_attn":
                # Honest `unsupported` boundary: NEVER mislabel Qwen3.5 GatedDeltaNet as H200 `kimi_k3_kda`!
                per_s, b_grp = _analytical_extrapolate_s(
                    op, tensor_flops=tensor_flops, hbm_bw=hbm_bw, launch_floor_s=launch_floor_s
                )
                tot_op_ms = per_s * calls * 1000.0
                unsupported_extrap_ms += tot_op_ms
                reason = "no_calibrated_gated_deltanet_kernel_in_uni3sim"
                unsupported_ops.append({"op_id": op_id, "category": cat, "reason": reason, "fallback_estimated_ms": round(tot_op_ms, 5)})
                op_reports.append(
                    {
                        "op_id": op_id,
                        "phase": phase,
                        "category": cat,
                        "call_count": calls,
                        "support_level": "unsupported",
                        "unsupported_reason": reason,
                        "calibrated_ms": None,
                        "estimated_ms": round(tot_op_ms, 5),
                        "bottleneck": b_grp,
                    }
                )
            elif cat in ("gemm", "flash_attn", "rmsnorm", "rope", "swiglu"):
                cal_res = self._predict_calibrated_op(hw, canon_hw_id, op)
                if cal_res is not None:
                    per_s, b_grp, algo = cal_res
                    tot_op_ms = per_s * calls * 1000.0
                    calibrated_ms += tot_op_ms
                    op_reports.append(
                        {
                            "op_id": op_id,
                            "phase": phase,
                            "category": cat,
                            "call_count": calls,
                            "support_level": "calibrated",
                            "algorithm": algo,
                            "calibrated_ms": round(tot_op_ms, 5),
                            "estimated_ms": round(tot_op_ms, 5),
                            "bottleneck": b_grp,
                        }
                    )
                else:
                    per_s, b_grp = _analytical_extrapolate_s(
                        op, tensor_flops=tensor_flops, hbm_bw=hbm_bw, launch_floor_s=launch_floor_s
                    )
                    tot_op_ms = per_s * calls * 1000.0
                    extrapolated_ms += tot_op_ms
                    op_reports.append(
                        {
                            "op_id": op_id,
                            "phase": phase,
                            "category": cat,
                            "call_count": calls,
                            "support_level": "analytical_extrapolation",
                            "calibrated_ms": None,
                            "estimated_ms": round(tot_op_ms, 5),
                            "bottleneck": b_grp,
                            "note": "shape_outside_calibrated_tile_table_hw_roofline_extrapolated",
                        }
                    )
            else:
                # `w4g128_gemm`, `gather_scatter`, `fused_moe` -> honest HWSpec Roofline extrapolation:
                per_s, b_grp = _analytical_extrapolate_s(
                    op, tensor_flops=tensor_flops, hbm_bw=hbm_bw, launch_floor_s=launch_floor_s
                )
                tot_op_ms = per_s * calls * 1000.0
                extrapolated_ms += tot_op_ms
                if cat == "gather_scatter":
                    gather_scatter_ms += tot_op_ms
                op_reports.append(
                    {
                        "op_id": op_id,
                        "phase": phase,
                        "category": cat,
                        "call_count": calls,
                        "support_level": "analytical_extrapolation",
                        "calibrated_ms": None,
                        "estimated_ms": round(tot_op_ms, 5),
                        "bottleneck": b_grp,
                        "note": f"{cat}_hwspec_roofline_extrapolation",
                    }
                )

            if phase == "prefill":
                prefill_ms += tot_op_ms
            else:
                decode_ms += tot_op_ms

        estimated_total_ms = calibrated_ms + extrapolated_ms + unsupported_extrap_ms
        coverage = (calibrated_ms / estimated_total_ms) if estimated_total_ms > 0.0 else 1.0
        if unsupported_ops:
            overall_support = "partial_unsupported"
        elif coverage < 0.8:
            overall_support = "analytical_extrapolation"
        else:
            overall_support = "calibrated"

        # Max-batch KV concurrency capacity extrapolation on target card HBM:
        weight_b = int(profile_spec.get("weight_bytes", 0))
        usable_kv_budget = max(0, int(hbm_bytes * 0.85) - weight_b)
        kv_base = max(1, int(profile_spec.get("kv_bytes_per_request_baseline", 1)))
        kv_comp = max(1, int(profile_spec.get("kv_bytes_per_request_compressed", 1)))
        max_batch_base = max(1, usable_kv_budget // kv_base)
        max_batch_comp = max(1, usable_kv_budget // kv_comp)

        hw_note = (
            "Uni³Sim `nvidia_a800` is calibrated on NVIDIA A800-SXM4-80GB (2039 GB/s HBM2e); "
            "on A800-PCIe-80GB (1935 GB/s HBM2e), memory-bound kernels run ~5.4% slower."
            if canon_hw_id == "nvidia_a800"
            else f"Calibrated on Uni³Sim `{canon_hw_id}` hardware component tree."
        )

        return {
            "mode": "simulated",
            "simulator": "uni3sim",
            "hardware_id": canon_hw_id,
            "hardware_calibration_note": hw_note,
            "model_type": profile_spec.get("model_type"),
            "seq_len": profile_spec.get("seq_len"),
            "max_new_tokens": profile_spec.get("max_new_tokens"),
            "overall_support_level": overall_support,
            "calibrated_ms": None if unsupported_ops else round(calibrated_ms, 4),
            "covered_calibrated_ops_ms": round(calibrated_ms, 4),
            "analytical_extrapolation_ms": round(extrapolated_ms + unsupported_extrap_ms, 4),
            "estimated_total_ms": round(estimated_total_ms, 4),
            "total_ms": round(estimated_total_ms, 4),
            "prefill_ms": round(prefill_ms, 4),
            "decode_ms": round(decode_ms, 4),
            "gather_scatter_ms": round(gather_scatter_ms, 4),
            "calibrated_coverage_ratio": round(coverage, 4),
            "unsupported_ops": unsupported_ops,
            "has_w4g128": has_w4g128,
            "effective_token_retention": profile_spec.get("effective_token_retention", 1.0),
            "effective_kv_retention": profile_spec.get("effective_kv_retention", 1.0),
            "memo_stats": {
                "hits": int(self._memo_hits),
                "misses": int(self._memo_misses),
                "entries": len(self._memo),
            },
            "concurrency_extrapolation": {
                "hbm_capacity_gb": round(hbm_bytes / (1024.0**3), 2),
                "weight_footprint_mb": round(weight_b / (1024.0**2), 2),
                "max_concurrent_requests_baseline": int(max_batch_base),
                "max_concurrent_requests_compressed": int(max_batch_comp),
                "kv_concurrency_gain_ratio": round(max_batch_comp / float(max(1, max_batch_base)), 4),
            },
            "ops": op_reports,
        }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="OmniSpeed isolated Uni³Sim JSON-RPC worker")
    parser.add_argument("--uni3sim-root", required=True, help="Path to Uni³Sim repository root.")
    ns = parser.parse_args(argv)

    proto_fd = os.dup(sys.stdout.fileno())
    proto_out = os.fdopen(proto_fd, "w", encoding="utf-8", buffering=1)
    sys.stdout = sys.stderr

    engine = _WorkerEngine(Path(ns.uni3sim_root))
    proto_out.write(json.dumps({"status": "ready"}) + "\n")
    proto_out.flush()

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            cmd = req.get("cmd")
            if cmd == "ping":
                resp: dict[str, Any] = {"ok": True, "pong": True}
            elif cmd == "shutdown":
                proto_out.write(json.dumps({"ok": True, "bye": True}) + "\n")
                proto_out.flush()
                return 0
            elif cmd == "simulate":
                report = engine.simulate(str(req.get("hardware", "nvidia_a800")), req["profile_spec"])
                resp = {"ok": True, "report": report}
            else:
                resp = {"ok": False, "error": f"Unknown worker cmd: {cmd!r}"}
        except Exception as exc:  # noqa: BLE001
            resp = {"ok": False, "error": f"{type(exc).__name__}: {exc}"}
        proto_out.write(json.dumps(resp) + "\n")
        proto_out.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
