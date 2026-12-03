# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Sole four-command CLI entry point: `omnispeed {train,eval,profile,analyze}`.

Layer L5 (`omnispeed.cli`): intentionally omits `discover` and `--plan_only` per OmniSpeed v1.0
design freeze; performs `< 0.05s` stdlib preflight prior to importing `torch`.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

import argparse
import json
import sys
from typing import Sequence

from omnispeed.cli._launch import run_eval_command, run_train_command, split_passthrough_args
from omnispeed.cli._preflight import BACKEND_PRESETS, CLIPreflightError, PROFILE_PRESETS


def _add_reporting_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--report_to", default=None, help="Experiment reporting backends: none|local|wandb|swanlab|wandb,swanlab|all.")
    p.add_argument("--project", default=None, help="Project name for wandb/swanlab reporting.")
    p.add_argument("--run_name", default=None, help="Run name for experiment reporting.")
    p.add_argument("--log_dir", default=None, help="Directory for --report_to local JSONL logs.")


def _add_error_format_arg(p: argparse.ArgumentParser, *, is_root: bool = False) -> None:
    p.add_argument(
        "--error_format",
        choices=("text", "json"),
        default="text" if is_root else argparse.SUPPRESS,
        help="Stderr format for caught CLI/OmniSpeed errors (`text` or single-line `json`).",
    )


def _wants_json_error(args: Sequence[str]) -> bool:
    for i, tok in enumerate(args):
        if tok == "--error_format=json":
            return True
        if tok == "--error_format" and i + 1 < len(args) and args[i + 1] == "json":
            return True
    return False


def _emit_cli_error(error_format: str, *, error_type: str, stage: str, message: str, text_line: str) -> None:
    if error_format == "json":
        payload = {"ok": False, "error_type": error_type, "stage": stage, "message": message}
        print(json.dumps(payload, ensure_ascii=False), file=sys.stderr)
    else:
        print(text_line, file=sys.stderr)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="omnispeed",
        description="OmniSpeed v1.0 Unified Multimodal Acceleration CLI (`train | eval | profile | analyze`).",
    )
    _add_error_format_arg(parser, is_root=True)
    sub = parser.add_subparsers(dest="subcommand", required=True)

    # 1. `omnispeed train`
    p_train = sub.add_parser("train", help="Launch SFT / KD / DPO / GRPO training via ms-swift.")
    _add_error_format_arg(p_train)
    p_train.add_argument("--model", required=True, help="Model or checkpoint directory.")
    p_train.add_argument("--recipe", default=None, help="Compression recipe YAML/JSON path.")
    p_train.add_argument("--rl_type", default="sft", choices=("sft", "dpo", "grpo", "gkd"), help="Training paradigm.")
    p_train.add_argument("--preset", default="eager", choices=tuple(BACKEND_PRESETS), help="Backend preset.")
    p_train.add_argument("--output_dir", default=None, help="Output checkpoint directory.")
    _add_reporting_args(p_train)
    p_train.add_argument("--dry_run", action="store_true", help="Run <0.1s preflight & bind check only.")

    # 2. `omnispeed eval`
    p_eval = sub.add_parser("eval", help="Launch multimodal benchmark evaluation via lmms-eval.")
    _add_error_format_arg(p_eval)
    p_eval.add_argument("--model", required=True, help="Model or checkpoint directory.")
    p_eval.add_argument("--tasks", required=True, help="Comma-separated lmms-eval task names.")
    p_eval.add_argument("--recipe", default=None, help="Compression recipe YAML/JSON path.")
    p_eval.add_argument("--base_model", default="qwen2_5_vl", help="Upstream lmms-eval model family id.")
    p_eval.add_argument("--preset", default="full", choices=tuple(BACKEND_PRESETS), help="Backend preset.")
    p_eval.add_argument("--num_processes", type=int, default=1, help="Number of ranks for multi-GPU eval.")
    p_eval.add_argument("--stats_dir", default=None, help="Directory for atomic per-rank telemetry shards.")
    p_eval.add_argument("--output_path", default=None, help="Output evaluation report path.")
    _add_reporting_args(p_eval)
    p_eval.add_argument("--dry_run", action="store_true", help="Run <0.1s preflight & bind check only.")

    # 3. `omnispeed profile`
    p_prof = sub.add_parser("profile", help="Measure or simulate (`--simulate`) latency, VRAM, & speedup attribution.")
    _add_error_format_arg(p_prof)
    p_prof.add_argument("--model", required=True, help="Model or checkpoint directory.")
    p_prof.add_argument("--recipe", default=None, help="Compression recipe YAML/JSON path.")
    p_prof.add_argument("--preset", default="full", choices=tuple(PROFILE_PRESETS), help="Backend preset.")
    p_prof.add_argument("--compare", default=None, help="Comma-separated presets to compare in isolated subprocesses.")
    p_prof.add_argument("--simulate", action="store_true", help="Run GPU-free hardware simulation via Uni³Sim.")
    p_prof.add_argument("--hardware", default="nvidia_a800", help="Target hardware config id for `--simulate`.")
    p_prof.add_argument("--device", default=None, help="Target device (`cuda` or `cpu`).")
    p_prof.add_argument("--batch_size", type=int, default=1, help="Batch size for profiling.")
    p_prof.add_argument("--seq_len", type=int, default=128, help="Input prefill sequence length.")
    p_prof.add_argument("--seq_lens", default=None, help="Comma-separated sequence lengths to sweep in one subprocess.")
    p_prof.add_argument("--max_new_tokens", type=int, default=8, help="Generated decode token count.")
    p_prof.add_argument("--warmup", type=int, default=1, help="Warmup iterations.")
    p_prof.add_argument("--iters", type=int, default=2, help="Measured iterations.")
    p_prof.add_argument("--num_images", type=int, default=0, help="Number of synthetic RGB images for multimodal profiling.")
    p_prof.add_argument("--image_size", default="448x448", help="Synthetic/resized image size (HxW).")
    p_prof.add_argument("--video_frames", type=int, default=0, help="Number of synthetic video frames.")
    p_prof.add_argument("--audio_sec", type=float, default=0.0, help="Synthetic audio duration in seconds.")
    p_prof.add_argument("--image", default=None, help="Optional local image path.")
    p_prof.add_argument("--video", default=None, help="Optional local video path.")
    p_prof.add_argument("--audio", default=None, help="Optional local audio path.")
    p_prof.add_argument("--prompt", default=None, help="Optional text prompt.")
    p_prof.add_argument("--attn_implementation", default="auto", help="Attention backend (`auto|flash_attention_2|sdpa|eager`).")
    p_prof.add_argument("--format", default="auto", choices=("auto", "markdown", "json"), help="Stdout output format.")
    p_prof.add_argument("--explain", action="store_true", help="Include runtime explain() & theoretical FLOPs report.")
    p_prof.add_argument("--trace_dir", default=None, help="Dump post-timing diagnostic ForwardTrace artifacts into this dir.")
    _add_reporting_args(p_prof)
    p_prof.add_argument("--output", default=None, help="JSON output report file path.")
    p_prof.add_argument("--dry_run", action="store_true", help="Run <0.1s preflight & bind check only.")

    # 4. `omnispeed analyze`
    p_ana = sub.add_parser("analyze", help="Run read-only diagnostic probes (`mode='read_only'`) and dump JSON.")
    _add_error_format_arg(p_ana)
    p_ana.add_argument("--model", required=True, help="Model or checkpoint directory.")
    p_ana.add_argument("--recipe", required=True, help="Read-only probe recipe YAML/JSON path.")
    p_ana.add_argument("--device", default=None, help="Target device (`cuda` or `cpu`).")
    p_ana.add_argument("--seq_len", type=int, default=64, help="Synthetic/diagnostic sequence length.")
    p_ana.add_argument("--num_images", type=int, default=0, help="Number of synthetic RGB images for multimodal analysis.")
    p_ana.add_argument("--image_size", default="448x448", help="Synthetic/resized image size (HxW).")
    p_ana.add_argument("--video_frames", type=int, default=0, help="Number of synthetic video frames.")
    p_ana.add_argument("--audio_sec", type=float, default=0.0, help="Synthetic audio duration in seconds.")
    p_ana.add_argument("--image", default=None, help="Optional local image path.")
    p_ana.add_argument("--video", default=None, help="Optional local video path.")
    p_ana.add_argument("--audio", default=None, help="Optional local audio path.")
    p_ana.add_argument("--prompt", default=None, help="Optional text prompt.")
    p_ana.add_argument("--output", default=None, help="JSON output report file path.")
    p_ana.add_argument("--dry_run", action="store_true", help="Run <0.1s preflight & bind check only.")

    return parser


def main(argv: Sequence[str] | None = None) -> int:
    raw_argv = list(sys.argv[1:] if argv is None else argv)
    own_args, passthrough = split_passthrough_args(raw_argv)
    if "--plan_only" in own_args or "--plan-only" in own_args:
        msg = "--plan_only is not supported in OmniSpeed v1.0; use train|eval|profile|analyze."
        _emit_cli_error(
            "json" if _wants_json_error(own_args) else "text",
            error_type="CLIPreflightError",
            stage="preflight",
            message=msg,
            text_line=f"error: {msg}",
        )
        return 2

    parser = build_parser()
    ns = parser.parse_args(own_args)
    error_format = str(getattr(ns, "error_format", "text"))

    try:
        if ns.subcommand == "train":
            res = run_train_command(
                model=ns.model,
                recipe=ns.recipe,
                rl_type=ns.rl_type,
                preset=ns.preset,
                output_dir=ns.output_dir,
                report_to=ns.report_to,
                project=ns.project,
                run_name=ns.run_name,
                log_dir=ns.log_dir,
                dry_run=ns.dry_run,
                passthrough=passthrough,
            )
        elif ns.subcommand == "eval":
            res = run_eval_command(
                model=ns.model,
                tasks=ns.tasks,
                recipe=ns.recipe,
                base_model=ns.base_model,
                preset=ns.preset,
                num_processes=ns.num_processes,
                stats_dir=ns.stats_dir,
                output_path=ns.output_path,
                report_to=ns.report_to,
                project=ns.project,
                run_name=ns.run_name,
                log_dir=ns.log_dir,
                dry_run=ns.dry_run,
                passthrough=passthrough,
            )
        elif ns.subcommand == "profile":
            if passthrough:
                msg = f"unexpected extra arguments for `profile`: {passthrough}"
                _emit_cli_error(
                    error_format,
                    error_type="CLIPreflightError",
                    stage="preflight",
                    message=msg,
                    text_line=f"error: {msg}",
                )
                return 2
            from omnispeed.cli._profile import format_profile_markdown, run_profile_command

            res = run_profile_command(
                model=ns.model,
                recipe=ns.recipe,
                preset=ns.preset,
                compare=ns.compare,
                simulate=ns.simulate,
                hardware=ns.hardware,
                device=ns.device,
                batch_size=ns.batch_size,
                seq_len=ns.seq_len,
                seq_lens=ns.seq_lens,
                max_new_tokens=ns.max_new_tokens,
                warmup=ns.warmup,
                iters=ns.iters,
                num_images=ns.num_images,
                image_size=ns.image_size,
                video_frames=ns.video_frames,
                audio_sec=ns.audio_sec,
                image=ns.image,
                video=ns.video,
                audio=ns.audio,
                prompt=ns.prompt,
                attn_implementation=ns.attn_implementation,
                explain=ns.explain,
                trace_dir=ns.trace_dir,
                report_to=ns.report_to,
                project=ns.project,
                run_name=ns.run_name,
                log_dir=ns.log_dir,
                output=ns.output,
                dry_run=ns.dry_run,
            )
            eff_fmt = ns.format
            if eff_fmt == "auto":
                eff_fmt = "markdown" if sys.stdout.isatty() else "json"
            if eff_fmt == "markdown" and not ns.dry_run:
                print(format_profile_markdown(res))
                return 0
        elif ns.subcommand == "analyze":
            if passthrough:
                msg = f"unexpected extra arguments for `analyze`: {passthrough}"
                _emit_cli_error(
                    error_format,
                    error_type="CLIPreflightError",
                    stage="preflight",
                    message=msg,
                    text_line=f"error: {msg}",
                )
                return 2
            from omnispeed.cli._analyze import run_analyze_command

            res = run_analyze_command(
                model=ns.model,
                recipe=ns.recipe,
                device=ns.device,
                seq_len=ns.seq_len,
                num_images=ns.num_images,
                image_size=ns.image_size,
                video_frames=ns.video_frames,
                audio_sec=ns.audio_sec,
                image=ns.image,
                video=ns.video,
                audio=ns.audio,
                prompt=ns.prompt,
                output=ns.output,
                dry_run=ns.dry_run,
            )
        else:
            parser.error(f"Unknown subcommand {ns.subcommand!r}")
            return 2
    except CLIPreflightError as exc:
        _emit_cli_error(
            error_format,
            error_type=type(exc).__name__,
            stage=getattr(exc, "stage", "preflight"),
            message=str(exc),
            text_line=f"[omnispeed preflight error] {exc}",
        )
        return 2
    except Exception as exc:
        # Surface OmniSpeedError (`ConfigValidationError`, `PlanConflictError`, `BackendCapabilityError`) cleanly:
        if type(exc).__module__.startswith("omnispeed."):
            _emit_cli_error(
                error_format,
                error_type=type(exc).__name__,
                stage=getattr(exc, "stage", "preflight"),
                message=str(exc),
                text_line=f"[omnispeed {type(exc).__name__}] {exc}",
            )
            return 2
        raise

    print(json.dumps(res, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
