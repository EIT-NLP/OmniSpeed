# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""`omnispeed analyze` subcommand executing read-only diagnostic probes (`mode='read_only'`).

Layer L5 (`omnispeed.cli`): runs two-tier preflight (`< 0.05s` pure-stdlib check + `bind()` true
`binding.mode == 'read_only'` validation), runs target model forward pass, and exports JSON-safe findings.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from omnispeed.cli._preflight import run_preflight
from omnispeed.cli._profile import _load_model_for_cli


def _make_json_safe(obj: Any) -> Any:
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj
    if isinstance(obj, dict):
        return {str(k): _make_json_safe(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_make_json_safe(v) for v in obj]
    if hasattr(obj, "detach") and hasattr(obj, "cpu") and hasattr(obj, "tolist"):
        return obj.detach().cpu().tolist()  # check_public: allow-cold-sync
    return str(obj)


def run_analyze_command(
    *,
    model: str,
    recipe: str,
    device: str | None = None,
    seq_len: int = 64,
    num_images: int = 0,
    image_size: str = "448x448",
    video_frames: int = 0,
    audio_sec: float = 0.0,
    image: str | None = None,
    video: str | None = None,
    audio: str | None = None,
    prompt: str | None = None,
    output: str | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Validate read-only probe recipe and harvest `rt.pop_results()`."""
    pf = run_preflight(
        model_path=model,
        recipe_path=recipe,
        preset="eager",
        workload="infer",
        require_probes_only=True,
    )
    if dry_run:
        res = {
            "command": "analyze",
            "model_type": pf.plan.spec.model_type,
            "stdlib_preflight_ms": round(pf.stdlib_preflight_ms, 3),
            "bind_ms": round(pf.bind_ms, 3),
            "dry_run": True,
            "plan": pf.plan.to_dict(),
        }
        if output:
            Path(output).parent.mkdir(parents=True, exist_ok=True)
            Path(output).write_text(json.dumps(res, indent=2, sort_keys=True), encoding="utf-8")
        return res

    import torch

    from omnispeed.cli._mm_inputs import prepare_profile_inputs

    eff_dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
    mdl, rt = _load_model_for_cli(pf, eff_dev)
    assert rt is not None
    try:
        prep = prepare_profile_inputs(
            model=mdl,
            model_dir=pf.model_dir,
            model_type=pf.plan.spec.model_type,
            device=eff_dev,
            seq_len=seq_len,
            batch_size=1,
            num_images=max(0, int(num_images)),
            image_size=image_size,
            video_frames=max(0, int(video_frames)),
            audio_sec=max(0.0, float(audio_sec)),
            image_path=image,
            video_path=video,
            audio_path=audio,
            prompt=prompt,
        )
        with torch.no_grad():
            _ = mdl(**prep.model_kwargs, use_cache=False)
        findings = _make_json_safe(rt.pop_results())
        report = {
            "command": "analyze",
            "model_dir": str(pf.model_dir),
            "model_type": pf.plan.spec.model_type,
            "stdlib_preflight_ms": round(pf.stdlib_preflight_ms, 3),
            "bind_ms": round(pf.bind_ms, 3),
            "media_summary": prep.media_summary,
            "actual_prefill_tokens": prep.actual_prefill_tokens,
            "results": findings,
        }
        if output:
            Path(output).parent.mkdir(parents=True, exist_ok=True)
            Path(output).write_text(json.dumps(report, indent=2, sort_keys=True), encoding="utf-8")
        return report
    finally:
        rt.remove()


__all__ = ["run_analyze_command"]
