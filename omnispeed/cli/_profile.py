# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""`omnispeed profile` subcommand (3-tier fair multimodal profiling, `--simulate`, `--compare`, `--trace_dir`, `--report_to`).

Layer L5 (`omnispeed.cli`): runs deterministic CUDA/CPU profiling across `native | baseline | ref | eager | full`
or GPU-free `Uni³Sim` simulation (`--simulate`), with isolated subprocesses for `--compare`, single-subprocess
`--seq_lens` sweeps, post-timing diagnostic `--trace_dir`, and optional `local|wandb|swanlab` reporting.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from dataclasses import dataclass
import gc
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
from typing import Any, Mapping, Sequence

from omnispeed.cli._preflight import BACKEND_PRESETS, CLIPreflightError, PROFILE_PRESETS, PreflightResult, run_preflight
from omnispeed.integrations.reporters import ExperimentReporter, parse_report_to


@dataclass(frozen=True)
class ProfileConfig:
    """Unified immutable profile parameters forwarded identically across `--compare` subprocesses."""

    model: str
    recipe: str | None = None
    hardware: str = "nvidia_a800"
    device: str | None = None
    batch_size: int = 1
    seq_lens: tuple[int, ...] = (128,)
    max_new_tokens: int = 8
    warmup: int = 1
    iters: int = 2
    num_images: int = 0
    image_size: str = "448x448"
    video_frames: int = 0
    audio_sec: float = 0.0
    image: str | None = None
    video: str | None = None
    audio: str | None = None
    prompt: str | None = None
    attn_implementation: str = "auto"
    explain: bool = False
    trace_dir: str | None = None

    def to_cli_args(self, *, preset: str, output_path: Path) -> list[str]:
        args = [
            sys.executable, "-m", "omnispeed.cli.main", "profile",
            "--model", str(self.model),
            "--preset", preset,
            "--hardware", self.hardware,
            "--batch_size", str(self.batch_size),
            "--seq_lens", ",".join(str(x) for x in self.seq_lens),
            "--max_new_tokens", str(self.max_new_tokens),
            "--warmup", str(self.warmup),
            "--iters", str(self.iters),
            "--attn_implementation", self.attn_implementation,
            "--format", "json",
            "--output", str(output_path),
        ]
        if self.recipe:
            args.extend(["--recipe", str(self.recipe)])
        if self.device:
            args.extend(["--device", self.device])
        if self.num_images > 0:
            args.extend(["--num_images", str(self.num_images), "--image_size", self.image_size])
        if self.video_frames > 0:
            args.extend(["--video_frames", str(self.video_frames)])
        if self.audio_sec > 0.0:
            args.extend(["--audio_sec", str(self.audio_sec)])
        if self.image:
            args.extend(["--image", str(self.image)])
        if self.video:
            args.extend(["--video", str(self.video)])
        if self.audio:
            args.extend(["--audio", str(self.audio)])
        if self.prompt:
            args.extend(["--prompt", self.prompt])
        if self.explain:
            args.append("--explain")
        if self.trace_dir:
            args.extend(["--trace_dir", str(self.trace_dir)])
        return args


def _resolve_attn_implementation(requested: str, device: str) -> str:
    if requested != "auto":
        return requested
    if device.startswith("cuda") and importlib.util.find_spec("flash_attn") is not None:
        return "flash_attention_2"
    return "sdpa"


def _load_model_for_cli(pf: PreflightResult, device: str) -> tuple[Any, Any]:
    mdl, rt, _ = _load_model_with_attn(pf, device, attn_impl="auto")
    return mdl, rt


def _load_model_with_attn(pf: PreflightResult, device: str, attn_impl: str = "auto") -> tuple[Any, Any, str]:
    import torch

    import omnispeed
    from omnispeed.core.types import ConfigValidationError

    opts = pf.preset_options
    eff_attn = _resolve_attn_implementation(attn_impl, device)
    is_uncompressed_tier = (not opts["mount_omnispeed"]) or bool(opts.get("force_empty_recipe"))

    if pf.meta_dict is not None:
        has_irrev = bool(pf.meta_dict.get("quantized_projections")) or any(
            v.get("is_full_replace") for v in (pf.meta_dict.get("low_rank_sites") or {}).values()
        )
        if is_uncompressed_tier and has_irrev:
            raise ConfigValidationError(
                f"--preset {pf.preset!r} cannot run against a checkpoint with irreversible W4G128 / full-LowRank weights."
            )
        ov = {k: opts[k] for k in ("cache_mode", "decode_graph", "fuse_projections", "llm_layout", "prefer_ref")}
        if pf.plan.spec.model_type == "tiny_llm":
            from omnispeed.backbones.tiny_llm import TinyLLM

            mdl, rt = omnispeed.load_compressed(pf.model_dir, model_or_cls=TinyLLM, device=device, **ov)
        elif pf.plan.spec.model_type in ("llava", "llava_qwen") or "LlavaQwenForCausalLM" in pf.plan.spec.architectures:
            from omnispeed.integrations.llava_next import instantiate_empty_llava_onevision

            empty_l = instantiate_empty_llava_onevision(pf.model_dir)
            mdl, rt = omnispeed.load_compressed(pf.model_dir, model_or_cls=empty_l, device=device, **ov)
        else:
            mdl, rt = omnispeed.load_compressed(pf.model_dir, device=device, **ov)
        if not opts["mount_omnispeed"]:
            rt.remove()
            return mdl, None, eff_attn
        if opts.get("force_empty_recipe"):
            rt.remove()
            rt = omnispeed.apply(mdl, [], workload="infer", **ov)
        return mdl, rt, eff_attn

    dt = torch.bfloat16 if device.startswith("cuda") else torch.float32
    if pf.plan.spec.model_type == "tiny_llm":
        from omnispeed.backbones.tiny_llm import TinyLLM, TinyLLMConfig

        valid_k = {k: v for k, v in pf.config_dict.items() if k in TinyLLMConfig.__dataclass_fields__}
        if "mlp_only_layers" in valid_k:
            valid_k["mlp_only_layers"] = tuple(valid_k["mlp_only_layers"])
        mdl = TinyLLM(TinyLLMConfig(**valid_k)).to(device).eval()
        eff_attn = "tiny_native"
    elif pf.plan.spec.model_type in ("llava", "llava_qwen") or "LlavaQwenForCausalLM" in pf.plan.spec.architectures:
        from omnispeed.integrations.llava_next import load_llava_onevision_model

        _, mdl, _ = load_llava_onevision_model(pf.model_dir, torch_dtype=dt, device=device)
    else:
        import transformers  # check_public: allow-lazy-hf

        archs = tuple(pf.config_dict.get("architectures") or pf.plan.spec.architectures or ())
        cls_hf = getattr(transformers, str(archs[0]), None) if archs else None
        if cls_hf is None:
            cls_hf = getattr(transformers, "AutoModelForImageTextToText", transformers.AutoModelForCausalLM)
        try:
            mdl = cls_hf.from_pretrained(
                str(pf.model_dir), torch_dtype=dt, low_cpu_mem_usage=True, attn_implementation=eff_attn
            ).to(device).eval()
        except Exception:
            eff_attn = "sdpa"
            mdl = cls_hf.from_pretrained(
                str(pf.model_dir), torch_dtype=dt, low_cpu_mem_usage=True, attn_implementation="sdpa"
            ).to(device).eval()

    if not opts["mount_omnispeed"]:
        return mdl, None, eff_attn
    rt = omnispeed.apply(
        mdl,
        [] if opts.get("force_empty_recipe") else pf.recipe_data,
        workload="infer",
        cache_mode=opts["cache_mode"],
        decode_graph=opts["decode_graph"],
        fuse_projections=opts["fuse_projections"],
        llm_layout=opts["llm_layout"],
        prefer_ref=opts["prefer_ref"],
    )
    return mdl, rt, eff_attn


def _run_timed_point(
    mdl: Any,
    rt: Any,
    pf: PreflightResult,
    cfg: ProfileConfig,
    *,
    device: str,
    seq_len: int,
    eff_attn: str,
) -> dict[str, Any]:
    import torch

    from omnispeed.cli._mm_inputs import prepare_profile_inputs

    prep = prepare_profile_inputs(
        model=mdl,
        model_dir=pf.model_dir,
        model_type=pf.plan.spec.model_type,
        device=device,
        seq_len=seq_len,
        batch_size=cfg.batch_size,
        num_images=cfg.num_images,
        image_size=cfg.image_size,
        video_frames=cfg.video_frames,
        audio_sec=cfg.audio_sec,
        image_path=cfg.image,
        video_path=cfg.video,
        audio_path=cfg.audio,
        prompt=cfg.prompt,
    )
    inputs = prep.model_kwargs
    actual_q = prep.actual_prefill_tokens
    bsz = prep.batch_size
    is_cuda = device.startswith("cuda") and torch.cuda.is_available()
    dec_steps = max(0, int(cfg.max_new_tokens) - 1)
    if is_cuda:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    def _one_step(*, trace_run: bool = False) -> tuple[float, float]:
        # Allocate cache OUTSIDE the TTFT timer so allocation latency never biases Prefill TTFT:
        pkv = (
            rt.create_cache(raw_q_len=actual_q, max_new_tokens=cfg.max_new_tokens, hf_compatible=True)
            if rt is not None
            else None
        )
        base_mask = inputs.get("attention_mask")
        if is_cuda:
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        with torch.no_grad():
            if rt is not None:
                rt.begin_generation_session()
                try:
                    out_p = mdl(**inputs, past_key_values=pkv, use_cache=True)
                    if is_cuda:
                        torch.cuda.synchronize()
                    t_pf = time.perf_counter()
                    nxt = out_p.logits[:, -1:, :].argmax(dim=-1)
                    cur_mask = base_mask
                    for _ in range(dec_steps):
                        dec_kw: dict[str, Any] = {"input_ids": nxt, "past_key_values": pkv, "use_cache": True}
                        if cur_mask is not None:
                            cur_mask = torch.cat([cur_mask, torch.ones((bsz, 1), dtype=cur_mask.dtype, device=cur_mask.device)], dim=1)
                            dec_kw["attention_mask"] = cur_mask
                        nxt = mdl(**dec_kw).logits[:, -1:, :].argmax(dim=-1)
                finally:
                    rt.end_generation_session(pkv)
            else:
                out_p = mdl(**inputs, use_cache=True)
                if is_cuda:
                    torch.cuda.synchronize()
                t_pf = time.perf_counter()
                pkv_n = getattr(out_p, "past_key_values", None)
                nxt = out_p.logits[:, -1:, :].argmax(dim=-1)
                cur_mask = base_mask
                for _ in range(dec_steps):
                    dec_kw = {"input_ids": nxt, "past_key_values": pkv_n, "use_cache": True}
                    if cur_mask is not None:
                        cur_mask = torch.cat([cur_mask, torch.ones((bsz, 1), dtype=cur_mask.dtype, device=cur_mask.device)], dim=1)
                        dec_kw["attention_mask"] = cur_mask
                    out_d = mdl(**dec_kw)
                    pkv_n = getattr(out_d, "past_key_values", pkv_n)
                    nxt = out_d.logits[:, -1:, :].argmax(dim=-1)
        if is_cuda:
            torch.cuda.synchronize()
        t1 = time.perf_counter()
        del trace_run
        return (t_pf - t0) * 1000.0, (t1 - t_pf) * 1000.0

    for _ in range(max(0, cfg.warmup)):
        _one_step()
    if rt is not None:
        rt._records_acc.reset()
        replays_before = int(rt.stats.get("decode_graph_replays", 0))
    else:
        replays_before = 0

    pf_times: list[float] = []
    dec_times: list[float] = []
    for _ in range(max(1, cfg.iters)):
        p_ms, d_ms = _one_step()
        pf_times.append(p_ms)
        dec_times.append(d_ms)

    peak_mb = (torch.cuda.max_memory_allocated() / (1024.0 * 1024.0)) if is_cuda else 0.0
    mean_pf = sum(pf_times) / len(pf_times)
    mean_dec = sum(dec_times) / len(dec_times)
    tpot_ms: float | None = round(mean_dec / dec_steps, 4) if dec_steps > 0 else None
    tok_per_s: float | None = round((bsz * dec_steps) / (mean_dec / 1000.0), 2) if (dec_steps > 0 and mean_dec > 0) else None
    online = rt.online_stats() if rt is not None else {"effective_token_retention": 1.0, "effective_kv_retention": 1.0}
    records = [r.to_dict() for r in rt.drain_records()] if rt is not None else []
    has_w4 = bool(
        rt is not None
        and any(isinstance(k, tuple) and len(k) == 2 and k[0] == "_canon_w4" for k in rt._prepared_state.artifacts)
    )
    dg = getattr(rt, "_decode_graph_runner", None) if rt is not None else None
    dg_enabled = bool(dg is not None and getattr(dg, "enabled", False))
    dg_reason = getattr(dg, "disable_reason", None) if dg is not None else (
        "unmounted" if rt is None else ("decode_graph=False" if rt.decode_graph is False else None)
    )
    replays_delta = max(0, int(rt.stats.get("decode_graph_replays", 0)) - replays_before) if rt is not None else 0

    point: dict[str, Any] = {
        "mode": "measured",
        "preset": pf.preset,
        "device": device,
        "model_type": pf.plan.spec.model_type,
        "batch_size": bsz,
        "seq_len": int(seq_len),
        "actual_prefill_tokens": int(actual_q),
        "max_new_tokens": int(cfg.max_new_tokens),
        "input_digest": prep.input_digest,
        "media_summary": prep.media_summary,
        "prefill_ms": round(mean_pf, 4),
        "decode_ms": round(mean_dec, 4),
        "tpot_ms": tpot_ms,
        "decode_tok_s": tok_per_s,
        "total_ms": round(mean_pf + mean_dec, 4),
        "peak_memory_mb": round(peak_mb, 2),
        "weight_accounting": rt.stats.get("weight_accounting", "1x_shared") if rt is not None else "1x_dense",
        "has_w4g128": has_w4,
        "decode_graph_replays": replays_delta,
        "requested_stack": {
            "attn_implementation": cfg.attn_implementation,
            **{k: pf.preset_options[k] for k in ("mount_omnispeed", "cache_mode", "decode_graph", "fuse_projections", "llm_layout", "prefer_ref")},
        },
        "effective_stack": {
            "attn_implementation": eff_attn,
            "mount_omnispeed": rt is not None,
            "cache_mode": rt.cache_mode if rt is not None else "dynamic",
            "decode_graph_enabled": dg_enabled,
            "decode_graph_fallback_reason": dg_reason,
            "fuse_projections": bool(rt.fuse_projections) if rt is not None else False,
            "llm_layout": rt.llm_layout if rt is not None else "padded_3d",
            "prefer_ref": bool(rt.prefer_ref) if rt is not None else False,
        },
        "online_stats": online,
        "records_sampled": len(records),
    }

    # Optional extra post-timing diagnostic iteration (NEVER biases measured latency):
    if cfg.explain or cfg.trace_dir:
        tr = None
        if rt is not None:
            with rt.trace_scope():
                _one_step(trace_run=True)
            tr = rt.last_trace()
        if cfg.explain:
            if rt is not None:
                point["explain"] = rt.explain()
            from omnispeed.runtime import estimate_flops

            f_rep = (
                estimate_flops(pf.plan, trace=tr, batch_size=bsz, num_crops=prep.media_summary.get("num_crops"))
                if tr is not None and any(ev.phase == "prefill" and ev.in_tokens is not None for ev in tr.events)
                else estimate_flops(
                    pf.plan,
                    batch_size=bsz,
                    seq_len=actual_q,
                    max_new_tokens=max(1, cfg.max_new_tokens),
                    num_crops=prep.media_summary.get("num_crops"),
                )
            )
            point["flops_report"] = f_rep.to_dict()
        if cfg.trace_dir:
            import gzip

            t_dir = Path(cfg.trace_dir)
            t_dir.mkdir(parents=True, exist_ok=True)
            stem = f"{pf.preset}_s{seq_len}"
            if tr is not None and rt is not None:
                (t_dir / f"{stem}_trace.json").write_text(json.dumps(tr.to_dict(compact=False), indent=2), encoding="utf-8")
                (t_dir / f"{stem}_explain.txt").write_text(rt.explain(), encoding="utf-8")
                point["trace_file"] = str(t_dir / f"{stem}_trace.json")
                point["trace_healthy"] = tr.is_healthy
            # Operator-level PyTorch Profiler Chrome trace (.json.gz), disabling CUDA Graph only during profiler capture:
            saved_dg = bool(dg is not None and getattr(dg, "enabled", False))
            if dg is not None and saved_dg:
                dg.enabled = False
            try:
                acts = [torch.profiler.ProfilerActivity.CPU]
                if is_cuda:
                    acts.append(torch.profiler.ProfilerActivity.CUDA)
                raw_json = t_dir / f"{stem}_profiler.json"
                gz_path = t_dir / f"{stem}_profiler.json.gz"
                with torch.profiler.profile(activities=acts, record_shapes=True) as prof:
                    _one_step(trace_run=True)
                prof.export_chrome_trace(str(raw_json))
                with raw_json.open("rb") as f_in, gzip.open(gz_path, "wb") as f_out:
                    f_out.write(f_in.read())
                raw_json.unlink(missing_ok=True)
                point["profiler_trace_file"] = str(gz_path)
            finally:
                if dg is not None and saved_dg:
                    dg.enabled = True
    return point


def _measure_preset_sweep(pf: PreflightResult, cfg: ProfileConfig, device: str) -> dict[str, Any]:
    mdl, rt, eff_attn = _load_model_with_attn(pf, device, attn_impl=cfg.attn_implementation)
    try:
        points = [
            _run_timed_point(mdl, rt, pf, cfg, device=device, seq_len=s_len, eff_attn=eff_attn)
            for s_len in cfg.seq_lens
        ]
        if len(points) == 1:
            return points[0]
        last = dict(points[-1])
        last["sweep"] = points
        return last
    finally:
        if rt is not None:
            rt.remove()


def format_profile_markdown(report: Mapping[str, Any]) -> str:
    """Format single-preset or `--compare` profile JSON as a clean GitHub Markdown table."""
    if report.get("command") == "profile_compare":
        presets = list(report.get("presets", ()))
        results = report.get("results", {})
        lines = [
            "### OmniSpeed Profile Comparison",
            "",
            "| Preset | Prefill (ms) | Decode (ms) | TPOT (ms) | Total (ms) | Peak VRAM (MB) | Tok Keep | KV Keep | Graph |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
        ]
        for p in presets:
            r = results.get(p, {})
            onl = r.get("online_stats") or {}
            eff = r.get("effective_stack") or {}
            dg_s = f"on ({r.get('decode_graph_replays', 0)})" if eff.get("decode_graph_enabled") else "off"
            tpot_v = r.get("tpot_ms")
            tpot_s = f"{tpot_v:.2f}" if isinstance(tpot_v, (int, float)) else "N/A"
            lines.append(
                f"| `{p}` | {r.get('prefill_ms', 0):.2f} | {r.get('decode_ms', 0):.2f} | {tpot_s} | "
                f"{r.get('total_ms', 0):.2f} | {r.get('peak_memory_mb', 0):.1f} | "
                f"{float(onl.get('effective_token_retention', 1.0)):.2f} | {float(onl.get('effective_kv_retention', 1.0)):.2f} | {dg_s} |"
            )
        return "\n".join(lines)
    onl = report.get("online_stats") or {}
    lines = [
        f"### OmniSpeed Profile (`{report.get('preset', '?')}` / `{report.get('model_type', '?')}`)",
        "",
        "| Seq Len | Prefill (ms) | Decode (ms) | Total (ms) | Peak VRAM (MB) | Tok Keep | KV Keep |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    rows = report.get("sweep") or [report]
    for r in rows:
        o_r = r.get("online_stats") or onl
        lines.append(
            f"| {r.get('actual_prefill_tokens', r.get('seq_len', 0))} | {r.get('prefill_ms', 0):.2f} | {r.get('decode_ms', 0):.2f} | "
            f"{r.get('total_ms', 0):.2f} | {r.get('peak_memory_mb', 0):.1f} | "
            f"{float(o_r.get('effective_token_retention', 1.0)):.2f} | {float(o_r.get('effective_kv_retention', 1.0)):.2f} |"
        )
    if report.get("explain"):
        lines.extend(["", "```text", str(report["explain"]), "```"])
    return "\n".join(lines)


def _log_profile_report(report: Mapping[str, Any], *, report_to: str | None, project: str | None, run_name: str | None, log_dir: str | None) -> None:
    backends = parse_report_to(report_to)
    if not backends:
        return
    with ExperimentReporter(
        report_to=report_to,
        project=project or "omnispeed-profile",
        run_name=run_name or f"profile-{report.get('model_type', 'compare')}",
        log_dir=log_dir,
    ) as rep:
        rep.log_config({"command": report.get("command", "profile"), "presets": report.get("presets", [report.get("preset")])})
        if report.get("command") == "profile_compare":
            for p_name, r_p in (report.get("results") or {}).items():
                rows = r_p.get("sweep") or [r_p]
                for row in rows:
                    s_step = int(row.get("actual_prefill_tokens") or row.get("seq_len") or 0)
                    flat = {f"{p_name}/{k}": v for k, v in row.items() if isinstance(v, (int, float))}
                    rep.log_metrics(flat, step=s_step if len(rows) > 1 else None)
                if r_p.get("flops_report"):
                    rep.log_flops(r_p["flops_report"])
                if r_p.get("explain"):
                    rep.log_text(f"{p_name}/explain", str(r_p["explain"]))
        else:
            rows = report.get("sweep") or [report]
            for row in rows:
                s_step = int(row.get("actual_prefill_tokens") or row.get("seq_len") or 0)
                flat = {f"profile/{k}": v for k, v in row.items() if isinstance(v, (int, float))}
                rep.log_metrics(flat, step=s_step if len(rows) > 1 else None)
            if report.get("flops_report"):
                rep.log_flops(report["flops_report"])
            if report.get("explain"):
                rep.log_text("profile/explain", str(report["explain"]))


def run_profile_command(
    *,
    model: str,
    recipe: str | None = None,
    preset: str = "full",
    compare: str | None = None,
    simulate: bool = False,
    hardware: str = "nvidia_a800",
    device: str | None = None,
    batch_size: int = 1,
    seq_len: int = 128,
    seq_lens: str | Sequence[int] | None = None,
    max_new_tokens: int = 8,
    warmup: int = 1,
    iters: int = 2,
    num_images: int = 0,
    image_size: str = "448x448",
    video_frames: int = 0,
    audio_sec: float = 0.0,
    image: str | None = None,
    video: str | None = None,
    audio: str | None = None,
    prompt: str | None = None,
    attn_implementation: str = "auto",
    explain: bool = False,
    trace_dir: str | None = None,
    report_to: str | None = None,
    project: str | None = None,
    run_name: str | None = None,
    log_dir: str | None = None,
    output: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Run `profile` (single preset, `--simulate`, or isolated subprocess `--compare`)."""
    try:
        parse_report_to(report_to)
    except ValueError as exc:
        raise CLIPreflightError(str(exc)) from exc

    if simulate and compare:
        raise CLIPreflightError(
            "`--simulate` cannot be combined with `--compare`; pass `simulated` inside `--compare` or run `--simulate` standalone."
        )

    if seq_lens is None:
        parsed_lens = (max(4, int(seq_len)),)
    elif isinstance(seq_lens, str):
        parsed_lens = tuple(max(4, int(x.strip())) for x in seq_lens.split(",") if x.strip())
    else:
        parsed_lens = tuple(max(4, int(x)) for x in seq_lens)
    if not parsed_lens:
        raise CLIPreflightError("--seq_lens must contain at least one positive integer.")

    cfg = ProfileConfig(
        model=model, recipe=recipe, hardware=hardware, device=device, batch_size=max(1, int(batch_size)),
        seq_lens=parsed_lens, max_new_tokens=max(0, int(max_new_tokens)), warmup=max(0, int(warmup)),
        iters=max(1, int(iters)), num_images=max(0, int(num_images)), image_size=image_size,
        video_frames=max(0, int(video_frames)), audio_sec=max(0.0, float(audio_sec)),
        image=image, video=video, audio=audio, prompt=prompt,
        attn_implementation=attn_implementation, explain=bool(explain), trace_dir=trace_dir,
    )
    eff_preset = "simulated" if simulate else preset

    if compare:
        presets = [p.strip() for p in compare.split(",") if p.strip()]
        if len(presets) < 2:
            raise CLIPreflightError("--compare requires at least two comma-separated presets (e.g. native,baseline,full).")
        pfs_by_preset = {
            p_name: run_preflight(model_path=model, recipe_path=recipe, preset=p_name, workload="infer", subcommand="profile")
            for p_name in presets
        }
        if dry_run:
            plans_dict = {p_name: pf_p.plan.to_dict() for p_name, pf_p in pfs_by_preset.items()}
            res_cmp: dict[str, Any] = {
                "command": "profile",
                "compare": presets,
                "seq_lens": list(parsed_lens),
                "dry_run": True,
                "plan": plans_dict[presets[0]],
                "plans": plans_dict,
            }
            if output:
                Path(output).parent.mkdir(parents=True, exist_ok=True)
                Path(output).write_text(json.dumps(res_cmp, indent=2, sort_keys=True), encoding="utf-8")
            return res_cmp

        results_by_preset: dict[str, dict[str, Any]] = {}
        for p_name in presets:
            with tempfile.NamedTemporaryFile(prefix=f"omni_prof_{p_name}_", suffix=".json", delete=False) as tmp:
                tmp_out = Path(tmp.name)
            try:
                sub_cmd = cfg.to_cli_args(preset=p_name, output_path=tmp_out)
                proc = subprocess.run(sub_cmd, check=False)
                if proc.returncode != 0:
                    raise SystemExit(proc.returncode)
                results_by_preset[p_name] = json.loads(tmp_out.read_text(encoding="utf-8"))
            finally:
                tmp_out.unlink(missing_ok=True)

        # Fair comparison contract: verify identical `input_digest` across all measured presets for every `seq_len`:
        measured_presets = [p for p in presets if results_by_preset[p].get("mode") == "measured"]
        for s_idx, s_val in enumerate(parsed_lens):
            digests: dict[str, str] = {}
            for p_name in measured_presets:
                rows = results_by_preset[p_name].get("sweep") or [results_by_preset[p_name]]
                if s_idx < len(rows) and rows[s_idx].get("input_digest"):
                    digests[p_name] = str(rows[s_idx]["input_digest"])
            if len(set(digests.values())) > 1:
                raise CLIPreflightError(
                    f"Fairness violation in --compare at seq_len={s_val}: input_digest mismatch across presets {digests!r}."
                )

        report: dict[str, Any] = {
            "command": "profile_compare",
            "presets": presets,
            "seq_lens": list(parsed_lens),
            "results": results_by_preset,
        }
        if "baseline" in results_by_preset and "full" in results_by_preset:
            b_r = results_by_preset["baseline"]
            f_r = results_by_preset["full"]
            b_tot = float(b_r.get("total_ms") or 0.0)
            f_tot = float(f_r.get("total_ms") or 0.0)
            sp = round(b_tot / f_tot, 4) if f_tot > 0 else 0.0
            same_stack = (b_r.get("effective_stack") == f_r.get("effective_stack"))
            report["speedup_summary"] = {
                "metric": "compression_speedup" if same_stack else "recipe_net_speedup",
                "same_effective_stack": same_stack,
                "baseline_vs_full_total_speedup": sp,
            }
        base_key = "baseline" if "baseline" in results_by_preset else ("native" if "native" in results_by_preset else None)
        if base_key is not None:
            from omnispeed.runtime import diagnose_no_speedup_attribution

            base_r = results_by_preset[base_key]
            attributions: dict[str, Any] = {}
            for k_p, cand_r in results_by_preset.items():
                if k_p != base_key:
                    attributions[k_p] = diagnose_no_speedup_attribution(base_r, cand_r)
            report["attributions"] = attributions
        _log_profile_report(report, report_to=report_to, project=project, run_name=run_name, log_dir=log_dir)
        if output:
            Path(output).parent.mkdir(parents=True, exist_ok=True)
            Path(output).write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
        return report

    pf = run_preflight(model_path=model, recipe_path=recipe, preset=eff_preset, workload="infer", subcommand="profile")
    if dry_run:
        res: dict[str, Any] = {
            "command": "profile",
            "mode": "simulated" if pf.preset_options["simulate"] else "measured",
            "preset": eff_preset,
            "model_type": pf.plan.spec.model_type,
            "seq_lens": list(parsed_lens),
            "batch_size": cfg.batch_size,
            "stdlib_preflight_ms": round(pf.stdlib_preflight_ms, 3),
            "bind_ms": round(pf.bind_ms, 3),
            "dry_run": True,
            "plan": pf.plan.to_dict(),
        }
        if output:
            Path(output).parent.mkdir(parents=True, exist_ok=True)
            Path(output).write_text(json.dumps(res, indent=2, sort_keys=True), encoding="utf-8")
        return res

    if pf.preset_options["simulate"]:
        from omnispeed.integrations.uni3sim import run_uni3sim_profile

        sim_pts = [
            run_uni3sim_profile(
                plan=pf.plan,
                config_dict=pf.config_dict,
                hardware=hardware,
                seq_len=s_len,
                max_new_tokens=max(1, cfg.max_new_tokens),
                batch_size=cfg.batch_size,
                fuse_projections=bool(pf.preset_options["fuse_projections"]),
                decode_graph=bool(pf.preset_options["decode_graph"]),
            )
            for s_len in parsed_lens
        ]
        if len(sim_pts) == 1:
            res = sim_pts[0]
        else:
            res = dict(sim_pts[-1])
            res["sweep"] = sim_pts
    else:
        import torch

        eff_dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
        res = _measure_preset_sweep(pf, cfg, eff_dev)

    res["stdlib_preflight_ms"] = round(pf.stdlib_preflight_ms, 3)
    res["bind_ms"] = round(pf.bind_ms, 3)
    _log_profile_report(res, report_to=report_to, project=project, run_name=run_name, log_dir=log_dir)
    if output:
        Path(output).parent.mkdir(parents=True, exist_ok=True)
        Path(output).write_text(json.dumps(res, indent=2, sort_keys=True), encoding="utf-8")
    return res


__all__ = [
    "BACKEND_PRESETS",
    "PROFILE_PRESETS",
    "ProfileConfig",
    "format_profile_markdown",
    "run_profile_command",
]
