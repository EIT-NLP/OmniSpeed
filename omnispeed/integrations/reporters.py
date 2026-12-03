# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Opt-in multi-backend experiment reporting (`--report_to none|local|wandb|swanlab|wandb,swanlab`).

Layer L5 (`omnispeed.integrations`): lazy-imports optional `wandb` and/or `swanlab` ONLY when
explicitly enabled. Default `report_to="none"` performs zero disk writes, zero third-party imports,
and zero overhead. Multi-GPU environments automatically restrict emission to rank 0.
Per-backend runtime/network exceptions are isolated and downgraded to warnings so one failing
backend never blocks another backend or aborts training/evaluation/profiling.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import time
from typing import Any, Mapping, Sequence

from omnispeed.core.logging import get_logger

VALID_REPORT_BACKENDS: frozenset[str] = frozenset({"none", "local", "wandb", "swanlab", "all"})


def _is_rank_zero() -> bool:
    for k in ("RANK", "LOCAL_RANK", "SLURM_PROCID"):
        v = os.environ.get(k)
        if v is not None and v.strip() != "":
            try:
                return int(v) == 0
            except ValueError:
                return True
    return True


def parse_report_to(report_to: str | Sequence[str] | None = None) -> tuple[str, ...]:
    """Normalize `--report_to` / `OMNISPEED_REPORT_TO` into a deduplicated tuple of active backends (`()` for `none`)."""
    raw = report_to if report_to is not None else os.environ.get("OMNISPEED_REPORT_TO", "none")
    if isinstance(raw, str):
        parts = [p.strip().lower() for p in raw.split(",") if p.strip()]
    else:
        parts = [str(p).strip().lower() for p in raw if str(p).strip()]
    if not parts:
        return ()
    for p in parts:
        if p not in VALID_REPORT_BACKENDS:
            raise ValueError(
                f"Unsupported report_to backend {p!r}; expected comma-separated subset of {sorted(VALID_REPORT_BACKENDS)}."
            )
    if "none" in parts:
        if len(parts) > 1:
            raise ValueError(f"'none' cannot be combined with other report_to backends: {parts!r}.")
        return ()
    out: list[str] = []
    for p in parts:
        expanded = ("wandb", "swanlab") if p == "all" else (p,)
        for item in expanded:
            if item not in out:
                out.append(item)
    return tuple(out)


class ExperimentReporter:
    """Rank0-only fan-out reporter supporting zero, one, or multiple backends (`local`, `wandb`, `swanlab`)."""

    def __init__(
        self,
        report_to: str | Sequence[str] | None = None,
        *,
        project: str = "omnispeed",
        run_name: str | None = None,
        log_dir: str | Path | None = None,
        mode: str | None = None,
        config: Mapping[str, Any] | None = None,
    ) -> None:
        self.backends = parse_report_to(report_to)
        self.project = str(project or "omnispeed")
        self.run_name = run_name
        self.log_dir = Path(log_dir) if log_dir is not None else None
        self.mode = (mode or os.environ.get("OMNISPEED_REPORT_MODE") or "").strip().lower() or None
        self._init_config = dict(config) if config is not None else {}
        self._rank0 = _is_rank_zero()
        self._wandb_run: Any = None
        self._swanlab_run: Any = None
        self._local_path: Path | None = None
        self._started = False

    @property
    def enabled(self) -> bool:
        return bool(self.backends) and self._rank0

    def start(self) -> ExperimentReporter:
        if self._started or not self.enabled:
            self._started = True
            return self
        log = get_logger("reporters")
        # 1. Verify optional SDK imports BEFORE initializing any run so missing packages fail cleanly with zero leaks:
        wandb_mod: Any = None
        swanlab_mod: Any = None
        if "wandb" in self.backends:
            try:
                import wandb as wandb_mod  # type: ignore[import-not-found]
            except ImportError as exc:
                raise RuntimeError("--report_to wandb requires `wandb` installed (`pip install wandb`).") from exc
        if "swanlab" in self.backends:
            try:
                import swanlab as swanlab_mod  # type: ignore[import-not-found]
            except ImportError as exc:
                raise RuntimeError("--report_to swanlab requires `swanlab` installed (`pip install swanlab`).") from exc

        if "local" in self.backends:
            try:
                out_dir = self.log_dir or Path("omnispeed_logs")
                out_dir.mkdir(parents=True, exist_ok=True)
                self._local_path = out_dir / "metrics.jsonl"
                if self._init_config:
                    self._write_local({"event": "config", "ts": time.time(), "config": self._init_config})
            except Exception as exc:
                self._local_path = None
                log.warning("Local reporter init failed (degraded): %s", exc)
        if wandb_mod is not None:
            kw: dict[str, Any] = {"project": self.project, "config": self._init_config}
            if self.run_name:
                kw["name"] = self.run_name
            if self.log_dir is not None:
                kw["dir"] = str(self.log_dir)
            if self.mode in ("offline", "disabled", "online"):
                kw["mode"] = self.mode
            try:
                self._wandb_run = wandb_mod.init(**kw)
            except Exception as exc:
                self._wandb_run = None
                log.warning("wandb.init() failed (isolated; continuing other backends): %s", exc)
        if swanlab_mod is not None:
            kw_s: dict[str, Any] = {"project": self.project, "config": self._init_config}
            if self.run_name:
                kw_s["experiment_name"] = self.run_name
            if self.log_dir is not None:
                kw_s["logdir"] = str(self.log_dir)
            if self.mode == "offline":
                kw_s["mode"] = "local"
            elif self.mode in ("local", "cloud", "disabled"):
                kw_s["mode"] = self.mode
            try:
                self._swanlab_run = swanlab_mod.init(**kw_s)
            except Exception as exc:
                self._swanlab_run = None
                log.warning("swanlab.init() failed (isolated; continuing other backends): %s", exc)
        self._started = True
        return self

    def _write_local(self, payload: Mapping[str, Any]) -> None:
        if self._local_path is None:
            return
        try:
            with self._local_path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(payload, default=str, ensure_ascii=False) + "\n")
        except Exception as exc:
            get_logger("reporters").warning("Local reporter write failed (isolated): %s", exc)

    def log_config(self, config: Mapping[str, Any]) -> None:
        if not self.enabled:
            return
        if not self._started:
            self.start()
        cfg_d = dict(config)
        self._write_local({"event": "config", "ts": time.time(), "config": cfg_d})
        if self._wandb_run is not None and hasattr(self._wandb_run, "config"):
            try:
                self._wandb_run.config.update(cfg_d, allow_val_change=True)
            except Exception as exc:
                get_logger("reporters").warning("wandb log_config failed (isolated): %s", exc)
        if self._swanlab_run is not None and hasattr(self._swanlab_run, "config"):
            try:
                self._swanlab_run.config.update(cfg_d)
            except Exception as exc:
                get_logger("reporters").warning("swanlab log_config failed (isolated): %s", exc)

    def log_metrics(self, metrics: Mapping[str, Any], *, step: int | None = None) -> None:
        if not self.enabled:
            return
        if not self._started:
            self.start()
        clean = {str(k): v for k, v in metrics.items() if isinstance(v, (int, float, bool))}
        if not clean:
            return
        self._write_local({"event": "metrics", "ts": time.time(), "step": step, "metrics": clean})
        if self._wandb_run is not None:
            try:
                self._wandb_run.log(clean, step=step) if step is not None else self._wandb_run.log(clean)
            except Exception as exc:
                get_logger("reporters").warning("wandb log_metrics failed (isolated): %s", exc)
        if self._swanlab_run is not None:
            try:
                self._swanlab_run.log(clean, step=step) if step is not None else self._swanlab_run.log(clean)
            except Exception as exc:
                get_logger("reporters").warning("swanlab log_metrics failed (isolated): %s", exc)

    def log_text(self, key: str, text: str) -> None:
        if not self.enabled:
            return
        if not self._started:
            self.start()
        self._write_local({"event": "text", "ts": time.time(), "key": key, "text": text})
        if self._wandb_run is not None and hasattr(self._wandb_run, "summary"):
            try:
                self._wandb_run.summary[key] = text
            except Exception as exc:
                get_logger("reporters").warning("wandb log_text failed (isolated): %s", exc)
        if self._swanlab_run is not None:
            try:
                import swanlab  # type: ignore[import-not-found]

                if hasattr(swanlab, "Text"):
                    self._swanlab_run.log({key: swanlab.Text(text)})
            except Exception as exc:
                get_logger("reporters").warning("swanlab log_text failed (isolated): %s", exc)

    def log_trace(self, trace: Any) -> None:
        """Emit structured `ForwardTrace` summary metrics & explain text across enabled backends."""
        if not self.enabled or trace is None:
            return
        tr_dict = trace.to_dict(compact=True) if hasattr(trace, "to_dict") else dict(trace)
        self.log_metrics(
            {
                "trace/is_healthy": 1 if tr_dict.get("is_healthy", True) else 0,
                "trace/decode_steps": int(tr_dict.get("decode_steps", 0)),
                "trace/decode_graph_replays": int(tr_dict.get("decode_graph_replays", 0)),
                "trace/num_events": len(tr_dict.get("events", ())),
                "trace/num_warnings": len(tr_dict.get("warnings", ())),
            }
        )
        if hasattr(trace, "format_text"):
            self.log_text("omnispeed/explain", trace.format_text())

    def log_flops(self, report: Any) -> None:
        """Emit theoretical `FlopsReport` TFLOPs / HBM reduction metrics across enabled backends."""
        if not self.enabled or report is None:
            return
        fd = report.to_dict() if hasattr(report, "to_dict") else dict(report)
        self.log_metrics(
            {
                "flops/prefill_tflops": float(fd.get("prefill_tflops", 0.0)),
                "flops/decode_tflops": float(fd.get("decode_tflops", 0.0)),
                "flops/total_tflops": float(fd.get("total_tflops", 0.0)),
                "flops/total_hbm_gb": float(fd.get("total_hbm_gb", 0.0)),
                "flops/reduction_ratio": float(fd.get("flops_reduction_ratio", 0.0)),
                "flops/hbm_reduction_ratio": float(fd.get("hbm_reduction_ratio", 0.0)),
            }
        )

    def finish(self) -> None:
        if self._wandb_run is not None:
            try:
                self._wandb_run.finish()
            except Exception as exc:
                get_logger("reporters").warning("wandb.finish() failed (isolated): %s", exc)
            finally:
                self._wandb_run = None
        if self._swanlab_run is not None:
            try:
                self._swanlab_run.finish()
            except Exception as exc:
                get_logger("reporters").warning("swanlab.finish() failed (isolated): %s", exc)
            finally:
                self._swanlab_run = None
        self._started = False

    def __enter__(self) -> ExperimentReporter:
        return self.start()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        del exc_type, exc_val, exc_tb
        self.finish()


__all__ = [
    "ExperimentReporter",
    "VALID_REPORT_BACKENDS",
    "parse_report_to",
]
