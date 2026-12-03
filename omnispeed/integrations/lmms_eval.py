# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Thin `< 250L` `lmms-eval` integration (`Simple + Chat` dual manifest, universal `loglikelihood`, & dedup).

Layer L5 (`omnispeed.integrations.lmms_eval`): lazy-loaded ONLY when `lmms-eval` discovers entry-points
or `omnispeed eval` executes (`0` top-level `lmms_eval` imports when importing `omnispeed`).
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

import atexit
import os
from typing import Any, Sequence

import torch
from torch import nn

import omnispeed
from omnispeed.core.types import ConfigValidationError

try:
    from lmms_eval.api.model import lmms as _LMMSBase  # type: ignore[import-not-found]
except ImportError:
    _LMMSBase = object


def _parse_bool(val: Any) -> bool:
    return val if isinstance(val, bool) else str(val).strip().lower() in ("1", "true", "yes", "on")


def get_lmms_eval_manifest() -> Any:
    """Entry-point factory registered under `[project.entry-points."lmms_eval.models"]`."""
    from lmms_eval.models.registry_v2 import ModelManifest

    return ModelManifest(
        model_id="omnispeed",
        simple_class_path="omnispeed.integrations.lmms_eval.OmniSpeedSimpleLM",
        chat_class_path="omnispeed.integrations.lmms_eval.OmniSpeedChatLM",
        aliases=("omnispeed_vlm",),
    )


def extract_instance_dedup_key(instance: Any) -> tuple[Any, ...] | None:
    """Extract `(task_name, doc_id, idx)` key to strip `lmms-eval` multi-GPU tail Rank Padding duplicates."""
    t, d, i = getattr(instance, "task_name", None), getattr(instance, "doc_id", None), getattr(instance, "idx", None)
    return None if (t is None and d is None and i is None) else (str(t or ""), d, i)


def compute_universal_loglikelihood(
    model: nn.Module,
    tokenizer: Any,
    requests: Sequence[Any],
    *,
    runtime: omnispeed.Runtime | None = None,
    build_inputs_fn: Any = None,
) -> list[tuple[float, bool]]:
    """Universal `labels + logits_to_keep` `loglikelihood` across all MLLM backbones (including `LLaVA -200`)."""
    dev = next(model.parameters()).device
    results: list[tuple[float, bool]] = []
    for req in requests:
        if runtime is not None:
            runtime.set_next_sample_key(extract_instance_dedup_key(req))
        args = getattr(req, "args", req)
        context_str = str(args[0])
        raw_cont = args[1](getattr(req, "doc", {})) if callable(args[1]) else args[1]
        continuation_str = str(raw_cont)
        if not continuation_str:
            results.append((0.0, True))
            continue
        ctx_ids = list(tokenizer.encode(context_str, add_special_tokens=True)) if context_str else []
        if callable(build_inputs_fn):
            model_inputs = dict(build_inputs_fn(req, context_str + continuation_str))
        else:
            full_ids = tokenizer.encode(context_str + continuation_str, return_tensors="pt").to(dev)
            model_inputs = {"input_ids": full_ids}
        in_ids: torch.Tensor = model_inputs["input_ids"].to(dev)
        delta_len = int(in_ids.shape[1]) - len(ctx_ids)
        if delta_len <= 0:
            delta_len = len(tokenizer.encode(continuation_str, add_special_tokens=False))
        k_cont = min(max(0, delta_len), max(1, int(in_ids.shape[1]) - 1))
        if k_cont <= 0:
            results.append((0.0, True))
            continue
        labels = torch.full_like(in_ids, -100)
        labels[:, -k_cont:] = in_ids[:, -k_cont:]
        with torch.no_grad():
            out = model(**model_inputs, labels=labels, logits_to_keep=k_cont + 1, use_cache=False)
            pred_logits = out.logits[:, :-1, :]
            tgt_ids = in_ids[:, -k_cont:]
            log_probs = torch.log_softmax(pred_logits.to(torch.float32), dim=-1)
            tok_lp = log_probs.gather(-1, tgt_ids.unsqueeze(-1)).squeeze(-1)
            is_greedy = bool((pred_logits.argmax(dim=-1) == tgt_ids).all().detach().cpu())  # check_public: allow-cold-sync
            total_ll = float(tok_lp.sum().detach().cpu())  # check_public: allow-cold-sync
        results.append((total_ll, is_greedy))
    return results


class _OmniSpeedLMWrapperBase(_LMMSBase):  # type: ignore[misc]
    """Shared `lmms` subclass wrapper mounting `omnispeed.apply` onto any upstream `lmms-eval` model."""

    is_simple: bool = True

    def __init__(
        self,
        base_model: str = "qwen2_5_vl",
        recipe: str | None = None,
        cache_mode: str = "dynamic",
        decode_graph: bool | str = False,
        fuse_projections: bool | str = False,
        llm_layout: str = "padded_3d",
        prefer_ref: bool | str = False,
        stats_dir: str | None = None,
        **base_kwargs: Any,
    ) -> None:
        if _LMMSBase is not object:
            super().__init__()
        from lmms_eval.models import get_model

        eff_recipe = recipe if recipe is not None else os.environ.get("OMNISPEED_RECIPE")
        eff_stats = stats_dir or os.environ.get("OMNISPEED_STATS_DIR")
        base_cls = get_model(base_model, force_simple=self.is_simple)
        self._inner = base_cls(**base_kwargs)
        self.task_dict = self._inner.task_dict
        if hasattr(self._inner, "cache_hook"):
            self.cache_hook = self._inner.cache_hook
        nn_mod = getattr(self._inner, "_model", None) or getattr(self._inner, "model", None)
        if not isinstance(nn_mod, nn.Module):
            raise ConfigValidationError(f"Base lmms-eval model {base_model!r} ({type(self._inner).__name__}) exposes no nn.Module `.model`.")
        dg_val = decode_graph if isinstance(decode_graph, bool) else ("auto" if str(decode_graph).strip().lower() == "auto" else _parse_bool(decode_graph))
        lay_val = "auto" if llm_layout == "auto" else ("packed_1d" if llm_layout == "packed_1d" else "padded_3d")
        self._omni_runtime = omnispeed.apply(
            nn_mod, eff_recipe, workload="infer", cache_mode="static" if cache_mode == "static" else "dynamic",
            decode_graph=dg_val, fuse_projections=_parse_bool(fuse_projections), llm_layout=lay_val, prefer_ref=_parse_bool(prefer_ref),  # type: ignore[arg-type]
        )
        self._stats_dir = eff_stats
        self._dedup_out_cache: dict[Any, Any] = {}
        if self._stats_dir:
            atexit.register(self._flush_rank_shard)

    @classmethod
    def create_from_arg_string(cls, arg_string: str, additional_config: dict[str, Any] | None = None) -> Any:
        if _LMMSBase is not object and hasattr(_LMMSBase, "create_from_arg_string"):
            return super().create_from_arg_string(arg_string, additional_config)
        parsed: dict[str, Any] = {}
        for part in (arg_string or "").split(","):
            if "=" in part:
                k, v = part.split("=", 1)
                parsed[k.strip()] = v.strip()
        for k, v in (additional_config or {}).items():
            if v is not None:
                parsed[k] = v
        return cls(**parsed)

    def _flush_rank_shard(self) -> None:
        if self._stats_dir:
            self._omni_runtime.write_stats_shard(self._stats_dir)

    @property
    def model(self) -> nn.Module:
        return getattr(self._inner, "_model", None) or getattr(self._inner, "model")

    @property
    def tokenizer(self) -> Any:
        return getattr(self._inner, "_tokenizer", None) or getattr(self._inner, "tokenizer", None)

    @property
    def rank(self) -> int:
        return int(getattr(self._inner, "rank", getattr(self, "_rank", 0)))

    @property
    def world_size(self) -> int:
        return int(getattr(self._inner, "world_size", getattr(self, "_world_size", 1)))

    def _run_deduped(self, requests: list[Any], runner_fn: Any) -> list[Any]:
        bsz = max(1, int(getattr(self._inner, "batch_size_per_gpu", 1) or 1))
        if bsz == 1 or len(requests) <= 1:
            out_1: list[Any] = []
            for req in requests:
                self._omni_runtime.set_next_sample_key(extract_instance_dedup_key(req))
                out_1.extend(runner_fn([req]))
            return out_1
        acc = self._omni_runtime._records_acc
        uniq_reqs, uniq_keys, slot_map, batch_seen = [], [], [], {}
        for req in requests:
            k = extract_instance_dedup_key(req)
            if k is not None and k in batch_seen:
                acc.skipped_padding_requests += 1
                slot_map.append((False, batch_seen[k]))
            elif k is not None and k in self._dedup_out_cache:
                acc.check_and_mark_sample_key(k)
                acc.skipped_padding_requests += 1
                slot_map.append((True, self._dedup_out_cache[k]))
            else:
                if k is not None and acc.check_and_mark_sample_key(k):
                    acc.skipped_padding_requests += 1
                idx_u = len(uniq_reqs)
                if k is not None:
                    batch_seen[k] = idx_u
                uniq_reqs.append(req)
                uniq_keys.append(k)
                slot_map.append((False, idx_u))
        uniq_out = runner_fn(uniq_reqs) if uniq_reqs else []
        for k_u, val_u in zip(uniq_keys, uniq_out):
            if k_u is not None:
                self._dedup_out_cache[k_u] = val_u
        return [val if cached else uniq_out[val] for cached, val in slot_map]

    def generate_until(self, requests: list[Any]) -> list[str]:
        return self._run_deduped(requests, self._inner.generate_until)

    def loglikelihood(self, requests: list[Any]) -> list[tuple[float, bool]]:
        try:
            return self._run_deduped(requests, self._inner.loglikelihood)
        except (NotImplementedError, AttributeError, ValueError):
            tok = self.tokenizer
            if tok is None:
                raise ConfigValidationError("Tokenizer is required for universal fallback loglikelihood.") from None
            return compute_universal_loglikelihood(self.model, tok, requests, runtime=self._omni_runtime)

    def generate_until_multi_round(self, requests: list[Any]) -> list[str]:
        return self._run_deduped(requests, self._inner.generate_until_multi_round)

    def clean(self) -> None:
        self._flush_rank_shard()
        self._omni_runtime.remove()
        if hasattr(self._inner, "clean"):
            self._inner.clean()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._inner, name)


class OmniSpeedSimpleLM(_OmniSpeedLMWrapperBase):
    is_simple = True


class OmniSpeedChatLM(_OmniSpeedLMWrapperBase):
    is_simple = False


__all__ = ["OmniSpeedChatLM", "OmniSpeedSimpleLM", "compute_universal_loglikelihood", "extract_instance_dedup_key", "get_lmms_eval_manifest"]
