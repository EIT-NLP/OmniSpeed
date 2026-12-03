# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Lazy `ms-swift` training template (`SFT / KD / DPO / GRPO`) & 4-beat TrainerCallback bridge.

Layer L5 (`omnispeed.integrations.ms_swift`): imported ONLY on explicit training integration demand.
Never imported by top-level `import omnispeed`.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from functools import wraps
from os import PathLike
from typing import Any, Literal, Mapping, Sequence

from torch import nn

from omnispeed.backbones import unwrap_model
from omnispeed.core.compressor import Compressor
from omnispeed.core.types import BackendCapabilityError, ConfigValidationError, UnsupportedGenerationModeError
from omnispeed.runtime import Runtime, apply

_SWIFT_TEMPLATE_PATCHED = "_omnispeed_post_encode_patched"
_SWIFT_POS_PATCHED = "_omnispeed_get_position_ids_patched"
_MEDIA_PASSTHROUGH_KEYS: frozenset[str] = frozenset(
    {
        "pixel_values",
        "pixel_values_videos",
        "image_grid_thw",
        "video_grid_thw",
        "second_per_grid_ts",
        "video_second_per_grid",
        "input_features",
        "feature_attention_mask",
        "audio_feature_lengths",
        "images",
        "image_sizes",
        "modalities",
        "mm_token_type_ids",
        "use_audio_in_video",
    }
)
_QWEN_TEMPLATE_NAMES: tuple[str, ...] = (
    "Qwen2VLTemplate",
    "Qwen2_5VLTemplate",
    "Qwen3VLTemplate",
    "Qwen3_5Template",
    "Qwen2_5OmniTemplate",
    "Qwen3OmniTemplate",
    "Qwen3VLMoeTemplate",
)
_LLAVA_TEMPLATE_NAMES: tuple[str, ...] = (
    "LlavaHfTemplate",
    "Llava1_6HfTemplate",
    "LlavaOneVisionHfTemplate",
    "LLavaTemplate",
    "LlavaOnevisionQwenTemplate",
    "LLavaOneVision1_5Template",
)


def _find_active_runtime(model: Any, template: Any = None) -> Runtime | None:
    base = template.get_base_model(model) if (template is not None and hasattr(template, "get_base_model") and model is not None) else None
    t_model = template._get_model() if (template is not None and hasattr(template, "_get_model")) else None
    for cand in (
        model,
        unwrap_model(model) if isinstance(model, nn.Module) else None,
        base,
        unwrap_model(base) if isinstance(base, nn.Module) else None,
        t_model,
        unwrap_model(t_model) if isinstance(t_model, nn.Module) else None,
    ):
        if cand is None:
            continue
        rt = getattr(cand, "__dict__", {}).get("_omnispeed_runtime")
        if isinstance(rt, Runtime) and not rt.is_disabled:
            return rt
    return None


def _patch_get_position_ids_nondestructive(t_cls: type[Any]) -> None:
    if "_get_position_ids" not in t_cls.__dict__:
        return
    cur_fn = t_cls.__dict__["_get_position_ids"]
    if getattr(cur_fn, _SWIFT_POS_PATCHED, False):
        return

    @wraps(cur_fn)
    def _omnispeed_get_position_ids(self: Any, inputs: dict[str, Any], _orig: Any = cur_fn) -> dict[str, Any]:
        had_vspg = "video_second_per_grid" in inputs
        saved_vspg = inputs.get("video_second_per_grid")
        res = _orig(self, inputs)
        if had_vspg and "video_second_per_grid" not in inputs and _find_active_runtime(None, self) is not None:
            inputs["video_second_per_grid"] = saved_vspg
        return res

    setattr(_omnispeed_get_position_ids, _SWIFT_POS_PATCHED, True)
    t_cls._get_position_ids = _omnispeed_get_position_ids  # type: ignore[attr-defined]


def patch_ms_swift_template(template_or_cls: Any = None) -> list[type[Any]]:
    """Idempotently patch `ms-swift` MLLM templates across `SFT / KD / DPO / GRPO` (including Rollout/`do_eval`).

    Whenever an active `omnispeed.Runtime` is mounted on the target `model` (regardless of `template.is_training`,
    preventing `GRPO` Rollout / `do_eval` silent bypass), `_post_encode` passes raw multimodal tensors through so
    `Template.pre_forward_hook` preserves `input_ids`, `attention_mask`, `labels`, and `logits_to_keep`.
    """
    targets: list[type[Any]] = []
    if template_or_cls is not None:
        cls = template_or_cls if isinstance(template_or_cls, type) else type(template_or_cls)
        targets.append(cls)
        for base_c in cls.__mro__[1:]:
            if base_c is not object and ("_post_encode" in base_c.__dict__ or "_get_position_ids" in base_c.__dict__):
                targets.append(base_c)
        if not isinstance(template_or_cls, type) and (
            getattr(template_or_cls, "padding_free", False) or getattr(template_or_cls, "packing", False)
        ):
            raise UnsupportedGenerationModeError(
                "ms-swift padding_free / packing mode is not supported with dynamic token compression; set packing=False."
            )
    else:
        from swift.template.templates import llava as swift_llava
        from swift.template.templates import qwen as swift_qwen

        for mod_obj, names in ((swift_qwen, _QWEN_TEMPLATE_NAMES), (swift_llava, _LLAVA_TEMPLATE_NAMES)):
            for cls_name in names:
                cls_obj = getattr(mod_obj, cls_name, None)
                if isinstance(cls_obj, type) and cls_obj not in targets:
                    targets.append(cls_obj)

    patched: list[type[Any]] = []
    for t_cls in targets:
        _patch_get_position_ids_nondestructive(t_cls)
        cur_fn = getattr(t_cls, "_post_encode", None)
        if cur_fn is None:
            continue
        if "_post_encode" in t_cls.__dict__ and getattr(t_cls.__dict__["_post_encode"], _SWIFT_TEMPLATE_PATCHED, False):
            patched.append(t_cls)
            continue
        orig_post_encode = cur_fn

        @wraps(orig_post_encode)
        def _omnispeed_post_encode(self: Any, model: Any, inputs: dict[str, Any], _orig: Any = orig_post_encode) -> dict[str, Any]:
            rt = _find_active_runtime(model, self)
            if rt is None:
                return _orig(self, model, inputs)
            if getattr(self, "padding_free", False) or getattr(self, "packing", False):
                raise UnsupportedGenerationModeError(
                    "ms-swift padding_free / packing is not supported with active omnispeed.Runtime."
                )
            return {k: v for k, v in inputs.items() if k in _MEDIA_PASSTHROUGH_KEYS}

        setattr(_omnispeed_post_encode, _SWIFT_TEMPLATE_PATCHED, True)
        t_cls._post_encode = _omnispeed_post_encode  # type: ignore[attr-defined]
        setattr(t_cls, _SWIFT_TEMPLATE_PATCHED, True)
        patched.append(t_cls)
    return patched


class OmniSpeedTrainerCallback:
    """HF `TrainerCallback`-compatible 4-beat outer-loop bridge driving `Runtime` training, RL, & reporting hooks."""

    def __init__(
        self,
        runtime: Runtime,
        *,
        report_to: str = "none",
        log_dir: str | None = None,
        project: str | None = None,
        run_name: str | None = None,
    ) -> None:
        self.runtime = runtime
        self._report_to = report_to
        self._log_dir = log_dir
        self._project = project
        self._run_name = run_name
        self._local_reporter: Any = None

    def on_train_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        del state, kwargs
        import sys

        from omnispeed.core.logging import get_logger
        from omnispeed.integrations.reporters import ExperimentReporter, parse_report_to

        if args is not None:
            if float(getattr(args, "label_smoothing_factor", 0.0) or 0.0) > 0.0:
                raise ConfigValidationError("label_smoothing_factor > 0 pops labels outside model.forward; set to 0.0.")
            for bad_flag in (
                "loss_scale",
                "enable_dft_loss",
                "enable_channel_loss",
                "use_liger_loss",
                "use_liger_gkd_loss",
            ):
                if getattr(args, bad_flag, None):
                    raise ConfigValidationError(
                        f"ms-swift {bad_flag!r} bypasses outer model.forward / lm_head alignment and is incompatible with OmniSpeed."
                    )

        cfg_payload = {
            "omnispeed_model_type": self.runtime.plan.spec.model_type,
            "omnispeed_workload": self.runtime.plan.workload,
            "omnispeed_recipe": list(self.runtime.plan.recipe_dump),
            "omnispeed_touched_sites": len(self.runtime.plan.touched_sites()),
        }
        get_logger("train").info(
            "OmniSpeed training started on %s (workload=%s, sites=%d).",
            cfg_payload["omnispeed_model_type"], cfg_payload["omnispeed_workload"], cfg_payload["omnispeed_touched_sites"],
        )
        # Attach recipe config to already-active wandb / swanlab run without creating duplicate runs:
        wb_mod = sys.modules.get("wandb")
        if wb_mod is not None and getattr(wb_mod, "run", None) is not None:
            try:
                wb_mod.config.update(cfg_payload, allow_val_change=True)
            except Exception:
                pass
        sl_mod = sys.modules.get("swanlab")
        if sl_mod is not None and callable(getattr(sl_mod, "get_run", None)) and sl_mod.get_run() is not None:
            try:
                sl_mod.config.update(cfg_payload)
            except Exception:
                pass
        backends = parse_report_to(self._report_to)
        if "local" in backends:
            self._local_reporter = ExperimentReporter(
                report_to="local",
                project=self._project or "omnispeed-train",
                run_name=self._run_name,
                log_dir=self._log_dir or getattr(args, "output_dir", None),
            )
            self._local_reporter.start()
            self._local_reporter.log_config(cfg_payload)
        return control

    def on_log(self, args: Any, state: Any, control: Any, logs: dict[str, Any] | None = None, **kwargs: Any) -> Any:
        del args, kwargs
        # Zero-sync: read only host-side accumulators (never invoke .item() on CUDA tensors).
        snap = self.runtime.online_stats()
        omni_metrics: dict[str, float] = {
            "omnispeed/token_keep_ratio": float(snap.get("effective_token_retention", 1.0)),
            "omnispeed/kv_keep_ratio": float(snap.get("effective_kv_retention", 1.0)),
            "omnispeed/requests_completed": float(snap.get("requests_completed", 0)),
        }
        if isinstance(logs, dict):
            logs.update(omni_metrics)
        if self._local_reporter is not None:
            step = int(getattr(state, "global_step", 0)) if state is not None else None
            payload = dict(logs) if isinstance(logs, dict) else dict(omni_metrics)
            self._local_reporter.log_metrics(payload, step=step)
        return control

    def on_train_end(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        del args, state, kwargs
        if self._local_reporter is not None:
            self._local_reporter.finish()
            self._local_reporter = None
        return control

    def on_step_begin(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        del args, kwargs
        step = int(getattr(state, "global_step", 0))
        self.runtime.train_step_start(step)
        return control

    def on_pre_optimizer_step(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        del args, state, kwargs
        self.runtime.finish_backward()
        self.runtime.before_optimizer_step()
        return control

    def on_optimizer_step(self, args: Any, state: Any, control: Any, **kwargs: Any) -> Any:
        del args, state, kwargs
        self.runtime.after_optimizer_step()
        return control

    def __getattr__(self, name: str) -> Any:
        if name.startswith("on_"):
            return lambda *args, **kwargs: kwargs.get("control")
        raise AttributeError(f"{type(self).__name__!r} has no attribute {name!r}")


def attach_ms_swift_training(
    model: nn.Module,
    recipe: str | PathLike[str] | Compressor | Mapping[str, Any] | Sequence[Compressor | Mapping[str, Any]] | None,
    *,
    template: Any = None,
    workload: Literal["train", "rl"] = "train",
    prefer_ref: bool = False,
    debug_checks: bool = False,
) -> tuple[Runtime, OmniSpeedTrainerCallback]:
    """One-line `ms-swift` model + template + 4-beat callback attachment (post-load, pre-optimizer)."""
    patch_ms_swift_template(template)
    rt = apply(model, recipe, workload=workload, prefer_ref=prefer_ref, debug_checks=debug_checks)
    return rt, OmniSpeedTrainerCallback(rt)


def install_ms_swift_omnispeed_autoload() -> None:
    """Install CLI hook so `omnispeed train` mounts `OMNISPEED_RECIPE` post-LoRA & attaches 4-beat/RL callbacks."""
    import json
    import os
    from pathlib import Path

    from omnispeed.integrations._backend_presets import BACKEND_PRESETS

    preset_name = os.environ.get("OMNISPEED_PRESET", "eager")
    opts = BACKEND_PRESETS.get(preset_name, BACKEND_PRESETS["eager"])
    if not opts["mount_omnispeed"]:
        return

    recipe_src: Any = os.environ.get("OMNISPEED_RECIPE")
    if not recipe_src:
        meta_dir = os.environ.get("OMNISPEED_META_DIR")
        if meta_dir:
            meta_file = Path(meta_dir) / "omnispeed_meta.json"
            if meta_file.is_file():
                recipe_src = json.loads(meta_file.read_text(encoding="utf-8")).get("recipe", [])
    if recipe_src is None:
        return

    patch_ms_swift_template()
    workload_env: Literal["train", "rl"] = "rl" if os.environ.get("OMNISPEED_WORKLOAD", "train") == "rl" else "train"

    swift_sft_cls: Any = None
    try:
        from swift.pipelines.train.sft import SwiftSft as _SwiftSft

        swift_sft_cls = _SwiftSft
    except ImportError:
        try:
            from swift.llm.train.sft import SwiftSft as _LegacySwiftSft  # type: ignore[import-not-found]

            swift_sft_cls = _LegacySwiftSft
        except ImportError as exc:
            raise BackendCapabilityError(
                "ms-swift (`swift.pipelines.train.sft.SwiftSft`) is not installed in the active Python environment."
            ) from exc

    if getattr(swift_sft_cls, "_omnispeed_autoload_patched", False):
        return

    import inspect

    orig_train = swift_sft_cls.train

    def _mount_onto_pipeline_instance(inst: Any, model_obj: Any) -> Runtime:
        eff_layout: Literal["padded_3d", "packed_1d", "auto"] = (
            "auto"
            if opts["llm_layout"] == "auto"
            else ("packed_1d" if opts["llm_layout"] == "packed_1d" else "padded_3d")
        )
        rt_new = apply(
            model_obj,
            recipe_src,
            workload=workload_env,
            fuse_projections=bool(opts["fuse_projections"]),
            llm_layout=eff_layout,
            prefer_ref=bool(opts["prefer_ref"]),
        )
        inst._omnispeed_rt = rt_new
        inst._omnispeed_mounted = True
        return rt_new

    def _make_prepare_descriptor(orig_static: Any) -> Any:
        class _OmniSpeedPrepareDescriptor:
            def __get__(self, obj: Any, objtype: type[Any] | None = None) -> Any:
                bound_orig = orig_static.__get__(obj, objtype) if hasattr(orig_static, "__get__") else orig_static
                if obj is None:
                    return bound_orig

                def _wrapped_prepare_model(args: Any, model: Any, *p_args: Any, **p_kw: Any) -> Any:
                    is_main_policy = model is getattr(obj, "model", None) and not getattr(obj, "_omnispeed_mounted", False)
                    prepared = bound_orig(args, model, *p_args, **p_kw)
                    if is_main_policy and isinstance(prepared, nn.Module):
                        _mount_onto_pipeline_instance(obj, prepared)
                    return prepared

                return _wrapped_prepare_model

        return _OmniSpeedPrepareDescriptor()

    @wraps(orig_train)
    def _wrapped_train(self: Any, trainer: Any, *t_args: Any, **t_kw: Any) -> Any:
        rt = getattr(self, "_omnispeed_rt", None)
        if rt is None and not getattr(self, "_omnispeed_mounted", False):
            cand_m = getattr(self, "model", None) or getattr(trainer, "model", None)
            if isinstance(cand_m, nn.Module):
                rt = _mount_onto_pipeline_instance(self, cand_m)
        if isinstance(rt, Runtime) and not getattr(trainer, "_omnispeed_cb_attached", False):
            rlhf_t = getattr(getattr(self, "args", None), "rlhf_type", None)
            if workload_env == "rl" or rlhf_t:
                from omnispeed.integrations.ms_swift_rl import attach_ms_swift_rl

                attach_ms_swift_rl(trainer, rt)
            else:
                cb = OmniSpeedTrainerCallback(
                    rt,
                    report_to=os.environ.get("OMNISPEED_REPORT_TO", "none"),
                    log_dir=os.environ.get("OMNISPEED_LOG_DIR"),
                    project=os.environ.get("OMNISPEED_PROJECT"),
                    run_name=os.environ.get("OMNISPEED_RUN_NAME"),
                )
                if hasattr(trainer, "add_callback"):
                    trainer.add_callback(cb)
            setattr(trainer, "_omnispeed_cb_attached", True)
        return orig_train(self, trainer, *t_args, **t_kw)

    swift_sft_cls.prepare_model = _make_prepare_descriptor(inspect.getattr_static(swift_sft_cls, "prepare_model"))  # type: ignore[assignment]
    swift_sft_cls.train = _wrapped_train
    setattr(swift_sft_cls, "_omnispeed_autoload_patched", True)

    rlhf_cls: Any = None
    try:
        from swift.pipelines.train.rlhf import SwiftRLHF as _SwiftRLHF

        rlhf_cls = _SwiftRLHF
    except ImportError:
        try:
            from swift.llm.train.rlhf import SwiftRLHF as _LegacySwiftRLHF  # type: ignore[import-not-found]

            rlhf_cls = _LegacySwiftRLHF
        except ImportError:
            rlhf_cls = None
    if rlhf_cls is not None and "prepare_model" in rlhf_cls.__dict__ and not getattr(rlhf_cls, "_omnispeed_rlhf_patched", False):
        rlhf_cls.prepare_model = _make_prepare_descriptor(inspect.getattr_static(rlhf_cls, "prepare_model"))
        setattr(rlhf_cls, "_omnispeed_rlhf_patched", True)


__all__ = [
    "OmniSpeedTrainerCallback",
    "attach_ms_swift_training",
    "install_ms_swift_omnispeed_autoload",
    "patch_ms_swift_template",
]
