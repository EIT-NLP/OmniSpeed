# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""`omnispeed train` (`ms-swift`) and `omnispeed eval` (`lmms-eval`) subcommand launchers.

Layer L5 (`omnispeed.cli`): performs `< 0.1s` preflight, passes `--` native arguments straight
through to `ms-swift` / `lmms-eval` without `swift` / `lmms_eval` top-level imports, and merges
per-rank atomic JSON shards after multi-GPU evaluation.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from typing import Any, Sequence

from omnispeed.cli._preflight import CLIPreflightError, PreflightResult, run_preflight
from omnispeed.integrations.reporters import ExperimentReporter, parse_report_to


def _validate_report_to(report_to: str | None, *, check_installed: bool = False) -> tuple[str, ...]:
    try:
        backends = parse_report_to(report_to)
    except ValueError as exc:
        raise CLIPreflightError(str(exc)) from exc
    if check_installed:
        import importlib.util

        for pkg in ("wandb", "swanlab"):
            if pkg in backends and importlib.util.find_spec(pkg) is None:
                raise CLIPreflightError(f"--report_to {pkg} requires `{pkg}` installed (`pip install {pkg}`).")
    return backends


def _has_flag(args: Sequence[str], flag: str) -> bool:
    return any(a == flag or a.startswith(f"{flag}=") for a in args)


def split_passthrough_args(argv: Sequence[str]) -> tuple[list[str], list[str]]:
    """Split CLI `argv` around literal `--` into `(omnispeed_args, native_passthrough_args)`."""
    raw = list(argv)
    if "--" in raw:
        idx = raw.index("--")
        return raw[:idx], raw[idx + 1 :]
    return raw, []


def _build_ms_swift_bootstrap(entry_fn: str) -> str:
    return (
        "import os, sys\n"
        "from omnispeed.integrations.ms_swift import install_ms_swift_omnispeed_autoload\n"
        "install_ms_swift_omnispeed_autoload()\n"
        "try:\n"
        f"    from swift.pipelines import {entry_fn}\n"
        "except ImportError:\n"
        f"    from swift.llm import {entry_fn}\n"
        f"{entry_fn}(sys.argv[1:])\n"
    )


def run_train_command(
    *,
    model: str,
    recipe: str | None,
    rl_type: str = "sft",
    preset: str = "eager",
    output_dir: str | None = None,
    report_to: str | None = None,
    project: str | None = None,
    run_name: str | None = None,
    log_dir: str | None = None,
    dry_run: bool = False,
    passthrough: Sequence[str] = (),
) -> dict[str, Any]:
    """Validate `train` / `rl` recipe via `run_preflight` and launch `ms-swift` (`sft` or `rlhf`)."""
    rep_backends = _validate_report_to(report_to, check_installed=not dry_run)
    workload = "rl" if rl_type.lower() in ("dpo", "grpo", "ppo", "rloo", "gkd", "cpo", "orpo", "kto") else "train"
    pf: PreflightResult = run_preflight(
        model_path=model,
        recipe_path=recipe,
        preset=preset,
        workload=workload,  # type: ignore[arg-type]
        subcommand="train",
    )
    if (pf.model_dir / "omnispeed_meta.json").is_file():
        from omnispeed.core.types import ConfigValidationError

        raise ConfigValidationError(
            f"omnispeed train requires an uncompressed HF model directory + --recipe (got compressed checkpoint {pf.model_dir})."
        )
    cmd_args: list[str] = ["--model", str(pf.model_dir)]
    if output_dir:
        cmd_args.extend(["--output_dir", str(output_dir)])
    if rl_type.lower() != "sft":
        cmd_args.extend(["--rlhf_type", rl_type.lower()])
    # Translate `--report_to` for ms-swift (explicit cloud list — never `all` which drags unrelated loggers):
    cloud_backends = [b for b in rep_backends if b in ("wandb", "swanlab")]
    if not _has_flag(passthrough, "--report_to"):
        if cloud_backends:
            cmd_args.extend(["--report_to", *cloud_backends])
        else:
            cmd_args.extend(["--report_to", "none"])
    if run_name and not _has_flag(passthrough, "--run_name"):
        cmd_args.extend(["--run_name", str(run_name)])
    cmd_args.extend(passthrough)

    summary = {
        "command": "train",
        "workload": workload,
        "rl_type": rl_type.lower(),
        "model_dir": str(pf.model_dir),
        "model_type": pf.plan.spec.model_type,
        "preset": preset,
        "report_to": list(rep_backends),
        "stdlib_preflight_ms": round(pf.stdlib_preflight_ms, 3),
        "bind_ms": round(pf.bind_ms, 3),
        "passthrough_args": cmd_args,
    }
    if dry_run:
        summary["plan"] = pf.plan.to_dict()
        return summary

    env = dict(os.environ)
    if recipe:
        env["OMNISPEED_RECIPE"] = str(Path(recipe).resolve())
    elif pf.meta_dict is not None:
        env["OMNISPEED_META_DIR"] = str(pf.model_dir.resolve())
    env["OMNISPEED_WORKLOAD"] = workload
    env["OMNISPEED_PRESET"] = preset
    env["OMNISPEED_REPORT_TO"] = ",".join(rep_backends) if rep_backends else "none"
    if project:
        env["OMNISPEED_PROJECT"] = str(project)
        env.setdefault("WANDB_PROJECT", str(project))
        env.setdefault("SWANLAB_PROJECT", str(project))
    if run_name:
        env["OMNISPEED_RUN_NAME"] = str(run_name)
    if log_dir:
        env["OMNISPEED_LOG_DIR"] = str(log_dir)
    entry_fn = "rlhf_main" if rl_type.lower() != "sft" else "sft_main"
    bootstrap = _build_ms_swift_bootstrap(entry_fn)
    proc = subprocess.run([sys.executable, "-c", bootstrap, *cmd_args], env=env, check=False)
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)
    return summary


def _snapshot_eval_results(out_dir: Path) -> dict[Path, int]:
    snap: dict[Path, int] = {}
    if not out_dir.is_dir():
        return snap
    for cand in out_dir.rglob("*results.json"):
        if not cand.is_file():
            continue
        try:
            snap[cand.resolve()] = cand.stat().st_mtime_ns
        except OSError:
            continue
    return snap


def _collect_latest_eval_results(out_dir: Path, pre_snapshot: dict[Path, int]) -> tuple[Path, Any] | None:
    if not out_dir.is_dir():
        return None
    updated: list[tuple[int, Path]] = []
    for cand in out_dir.rglob("*results.json"):
        if not cand.is_file():
            continue
        try:
            cur_mtime = cand.stat().st_mtime_ns
        except OSError:
            continue
        prev_mtime = pre_snapshot.get(cand.resolve())
        if prev_mtime is None or cur_mtime > prev_mtime:
            updated.append((cur_mtime, cand))
    if not updated:
        return None
    updated.sort(key=lambda item: (item[0], str(item[1])), reverse=True)
    for _, cand in updated:
        try:
            parsed = json.loads(cand.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        return cand, parsed
    return None


def _write_json_atomic(path: Path, payload: Any) -> None:
    tmp_path = path.parent / f".{path.name}.{os.getpid()}.tmp"
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp_path, path)


def run_eval_command(
    *,
    model: str,
    tasks: str,
    recipe: str | None = None,
    base_model: str = "qwen2_5_vl",
    preset: str = "full",
    num_processes: int = 1,
    stats_dir: str | None = None,
    output_path: str | None = None,
    report_to: str | None = None,
    project: str | None = None,
    run_name: str | None = None,
    log_dir: str | None = None,
    dry_run: bool = False,
    passthrough: Sequence[str] = (),
) -> dict[str, Any]:
    """Validate `eval` recipe, run `lmms-eval`, and atomically merge per-rank telemetry shards."""
    rep_backends = _validate_report_to(report_to, check_installed=not dry_run)
    pf: PreflightResult = run_preflight(
        model_path=model,
        recipe_path=recipe,
        preset=preset,
        workload="infer",
        subcommand="eval",
    )
    opts = pf.preset_options
    eff_stats_dir = Path(stats_dir) if stats_dir else Path(tempfile.mkdtemp(prefix="omnispeed_eval_shards_"))
    eff_stats_dir.mkdir(parents=True, exist_ok=True)

    model_args_parts = [
        f"pretrained={pf.model_dir}",
        f"base_model={base_model}",
        f"cache_mode={opts['cache_mode']}",
        f"decode_graph={opts['decode_graph']}",
        f"fuse_projections={opts['fuse_projections']}",
        f"llm_layout={opts['llm_layout']}",
        f"prefer_ref={opts['prefer_ref']}",
    ]
    if recipe and opts["mount_omnispeed"]:
        model_args_parts.append(f"recipe={Path(recipe).resolve()}")
    model_args_str = ",".join(model_args_parts)

    eval_argv = [
        "--model",
        "omnispeed" if opts["mount_omnispeed"] else base_model,
        "--model_args",
        model_args_str if opts["mount_omnispeed"] else f"pretrained={pf.model_dir}",
        "--tasks",
        tasks,
    ]
    if output_path:
        eval_argv.extend(["--output_path", str(output_path)])
    eval_argv.extend(passthrough)

    summary: dict[str, Any] = {
        "command": "eval",
        "model_dir": str(pf.model_dir),
        "model_type": pf.plan.spec.model_type,
        "tasks": tasks,
        "preset": preset,
        "report_to": list(rep_backends),
        "num_processes": int(num_processes),
        "stats_dir": str(eff_stats_dir),
        "stdlib_preflight_ms": round(pf.stdlib_preflight_ms, 3),
        "bind_ms": round(pf.bind_ms, 3),
        "lmms_eval_args": eval_argv,
    }
    if dry_run:
        summary["plan"] = pf.plan.to_dict()
        return summary

    env = dict(os.environ)
    env["OMNISPEED_STATS_DIR"] = str(eff_stats_dir)
    if recipe and opts["mount_omnispeed"]:
        env["OMNISPEED_RECIPE"] = str(Path(recipe).resolve())

    if int(num_processes) > 1:
        cmd = [sys.executable, "-m", "accelerate.commands.launch", "--num_processes", str(int(num_processes)), "-m", "lmms_eval", *eval_argv]
    else:
        cmd = [sys.executable, "-m", "lmms_eval", *eval_argv]

    out_p = Path(output_path) if output_path else None
    pre_results_snap = _snapshot_eval_results(out_p) if out_p is not None else {}

    proc = subprocess.run(cmd, env=env, check=False)
    if proc.returncode != 0:
        raise SystemExit(proc.returncode)

    from omnispeed.runtime import merge_stats_shards

    merged = merge_stats_shards(eff_stats_dir)
    summary["telemetry_summary"] = merged
    if out_p is not None and out_p.is_dir():
        latest_res = _collect_latest_eval_results(out_p, pre_results_snap)
        if latest_res is not None:
            latest_path, parsed = latest_res
            summary["eval_results_file"] = str(latest_path)
            summary["eval_results"] = parsed.get("results", parsed) if isinstance(parsed, dict) else parsed
        (out_p / "omnispeed_telemetry.json").write_text(json.dumps(merged, indent=2), encoding="utf-8")
        _write_json_atomic(out_p / "omnispeed_eval_summary.json", summary)
    if rep_backends:
        with ExperimentReporter(
            report_to=report_to,
            project=project or "omnispeed-eval",
            run_name=run_name or f"eval-{pf.plan.spec.model_type}-{preset}",
            log_dir=log_dir,
        ) as rep:
            rep.log_config({"model": str(pf.model_dir), "model_type": pf.plan.spec.model_type, "tasks": tasks, "preset": preset})
            flat_m = {f"eval/{k}": v for k, v in merged.items() if isinstance(v, (int, float))}
            rep.log_metrics(flat_m)
    return summary


__all__ = ["run_eval_command", "run_train_command", "split_passthrough_args"]
