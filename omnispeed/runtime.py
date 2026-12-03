# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""`bind() -> ExecutionPlan` preflight planner and `Runtime` controller (`omnispeed.apply`).

Layer L4 (`omnispeed.runtime`): orchestrates `core`, `backbones`, `compressors`, and `recipe`.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from contextlib import contextmanager
from os import PathLike
from typing import Any, Callable, Hashable, Iterator, Literal, Mapping, Sequence

import torch
from torch import nn

from omnispeed._runtime.attn import run_attn_site_impl
from omnispeed._runtime.attn_keep_kv import run_keep_kv_decoder_block
from omnispeed._runtime.ffn import run_ffn_site_impl
from omnispeed._runtime.flops import estimate_flops
from omnispeed._runtime.grad import (
    attach_site_grad_observer,
    finish_backward_impl,
    retain_site_and_signal_grads,
)
from omnispeed._runtime.lifecycle import (
    _detach_nested,
    _offload_to_cpu,
    abort_forward_impl,
    enter_forward_impl,
    finish_forward_impl,
)
from omnispeed._runtime.op_ctx import extract_round_idx
from omnispeed._runtime.ops import resolve_block_skip_active_indices
from omnispeed._runtime.patch import _AppliedPatch, apply_patch_impl, rollback_patches_impl
from omnispeed._runtime.plan import BoundSiteEntry, ExecutionPlan, bind
from omnispeed._runtime.profile import diagnose_no_speedup_attribution, to_profile_spec
from omnispeed._runtime.records import (
    ExecutionRecord,
    OnlineStatsAccumulator,
    merge_stats_shards,
    write_stats_shard_atomic,
)
from omnispeed._runtime.resources import run_staged_prepare, run_staged_teardown
from omnispeed._runtime.scopes import (
    align_to_output_impl,
    auxiliary_scope_impl,
    can_use_teacher_scope_impl,
    compute_readout_logprobs_impl,
    compute_readout_topk_impl,
    export_recipe_impl,
    output_scope_impl,
    project_to_layout_impl,
    resolve_aux_model_impl,
    run_speculative_layers_impl,
    streaming_session_impl,
    teacher_scope_impl,
    update_knobs_impl,
)
from omnispeed._runtime.signals import populate_llm_signals, populate_vit_signals
from omnispeed._runtime.stream import (
    align_shift_labels_impl,
    build_replay_record,
    commit_token_prune_impl,
    eval_or_replay_actions_impl,
    execute_block_site_impl,
)
from omnispeed.backbones import ManagedProjection, load_backbone_module, unwrap_model
from omnispeed.core._alignment import OutputAlignment
from omnispeed.core.compressor import Compressor
from omnispeed.core.layout import LayoutGraph, ModalityMap
from omnispeed.core.logging import get_logger
from omnispeed.core.state import (
    LayeredCache,
    LossContext,
    PreparedState,
    RequestContext,
    RequestState,
    SiteContext,
    TrainContext,
)
from omnispeed.core.types import (
    Action,
    AuxModelSpec,
    BackendCapabilityError,
    ConfigValidationError,
    KVPrune,
    OpExecutionCount,
    PatchConflictError,
    PatchSpec,
    Phase,
    PlanConflictError,
    Quant,
    ReadoutSpec,
    Replace,
    Skip,
    TokenPrune,
)
from omnispeed.recipe import parse_recipe


class Runtime:
    """In-place reversible runtime controller mounted on a target `model` instance."""

    def __init__(
        self,
        *,
        model: nn.Module,
        unwrapped_model: nn.Module,
        plan: ExecutionPlan,
        compressors: list[Compressor],
        cache_mode: Literal["dynamic", "static"] = "dynamic",
        max_cache_len: int | None = None,
        decode_graph: bool | Literal["auto"] = False,
        fuse_projections: bool = False,
        llm_layout: Literal["padded_3d", "packed_1d", "auto"] = "padded_3d",
        debug_checks: bool = False,
        prefer_ref: bool = False,
        trace: bool = False,
    ) -> None:
        if decode_graph not in (False, True, "auto"):
            raise ConfigValidationError(f"decode_graph must be False, True, or 'auto', got {decode_graph!r}.")
        if llm_layout not in ("padded_3d", "packed_1d", "auto"):
            raise ConfigValidationError(f"llm_layout must be 'padded_3d', 'packed_1d', or 'auto', got {llm_layout!r}.")
        if plan.workload in ("train", "rl") and fuse_projections:
            raise ConfigValidationError(
                f"fuse_projections=True is an inference weight-residency optimization and is forbidden when workload={plan.workload!r} "
                "(FusedProjection stores detached buffers that do not propagate parameter gradients)."
            )
        if llm_layout in ("packed_1d", "auto"):
            from omnispeed.backbones._packed_varlen import can_use_packed_1d_llm

            ok_pk1d, pk1d_reason = can_use_packed_1d_llm(plan)
            if llm_layout == "packed_1d" and not ok_pk1d:
                raise BackendCapabilityError(pk1d_reason)
            eff_llm_layout: Literal["padded_3d", "packed_1d"] = "packed_1d" if ok_pk1d else "padded_3d"
        else:
            eff_llm_layout = "padded_3d"
        eff_decode_graph: bool | Literal["auto"] = decode_graph
        if eff_decode_graph in (True, "auto"):
            has_ml_moe_gt16 = any(
                getattr(fs, "is_moe", False) and int(getattr(fs, "num_experts", 0)) > 16
                for fs in plan.spec.ffn_schemas
            ) and any(
                isinstance(getattr(mod, "experts", None), nn.ModuleList)
                for mod in unwrapped_model.modules()
            )
            if has_ml_moe_gt16:
                if eff_decode_graph is True:
                    raise BackendCapabilityError(
                        "Sparse-MoE ModuleList with num_experts > 16 uses host-synchronized sparse dispatch "
                        "and is incompatible with decode_graph=True; use decode_graph='auto' or False."
                    )
                eff_decode_graph = False
        self._model = model
        self._unwrapped = unwrapped_model
        self._plan = plan
        self._compressors = compressors
        self._cache_mode = cache_mode
        self._max_cache_len = max_cache_len
        self._decode_graph = eff_decode_graph
        self._fuse_projections = bool(fuse_projections)
        self._llm_layout: Literal["padded_3d", "packed_1d"] = eff_llm_layout
        self._debug_checks = debug_checks
        self._prefer_ref = prefer_ref
        self._trace_enabled: bool = bool(trace)
        self._trace_recorder: Any = None
        self._last_trace: Any = None
        self._trace_suspended: bool = False
        self._trace_in_scope: bool = False

        self._prepared_state = PreparedState()
        self._applied_patches: list[_AppliedPatch] = []
        self._prepared_order: list[int] = []
        self._stage40_offloaded: list[Any] = []
        self._decode_graph_runner: Any = None
        self._removed: bool = False
        self._disabled_depth: int = 0
        self._hooks_suspended_depth: int = 0
        self._aux_read_only_depth: int = 0
        self._teacher_depth: int = 0
        self._knob_epoch: int = 0
        self._backbone_mod: Any = None
        self._aux_model_specs: dict[str, AuxModelSpec] = {}
        self._loaded_aux_models: dict[str, Any] = {}
        self._output_scope_stack: list[dict[str, Any]] = []
        self._trainable_outputs: dict[str, torch.Tensor] = {}
        self._pending_grad_requests: list[RequestState] = []
        self._last_layout_graph: LayoutGraph | None = None
        self._last_output_sliced: bool = False
        self._active_req: RequestState | None = None

        self._explicit_phase: Phase | None = None
        self._gen_prev_phase: Phase | None = None
        self._in_generation: bool = False
        self._gen_step_idx: int = 0
        self._train_step: int = 0
        self._in_streaming_session: bool = False
        self._streaming_cache: LayeredCache | None = None
        self._stats: dict[str, Any] = {
            "logical_clock": 0,
            "layer_kv_lengths": (),
            "op_counts": [],
            "requests_completed": 0,
            "weight_accounting": "1x_shared",
        }
        self._results: dict[str, Any] = {}
        self._last_aux_losses: list[torch.Tensor] = []
        self._pending_cuda_checks: list[tuple[torch.Tensor, str]] = []
        self._on_hot_path_enter: Callable[[], None] | None = None
        self._records_acc = OnlineStatsAccumulator()
        self._next_sample_key: tuple[Any, ...] | None = None
        self._allow_raw_save_pretrained: bool = False

    def __copy__(self) -> Runtime:
        raise PatchConflictError("Cannot copy a model with an active omnispeed.Runtime.")

    def __deepcopy__(self, memo: dict[int, Any]) -> Runtime:
        del memo
        raise PatchConflictError("Cannot deepcopy a model with an active omnispeed.Runtime.")

    plan = property(lambda self: self._plan)
    stats = property(lambda self: self._stats)
    is_disabled = property(lambda self: self._disabled_depth > 0 or self._hooks_suspended_depth > 0 or self._removed)
    is_bypassed = property(lambda self: self._disabled_depth > 0 or self._teacher_depth > 0 or self._removed)
    prepared_state = property(lambda self: self._prepared_state)
    in_generation = property(lambda self: self._in_generation)
    decode_graph_runner = property(lambda self: self._decode_graph_runner)
    cache_mode = property(lambda self: self._cache_mode)
    max_cache_len = property(lambda self: self._max_cache_len)
    decode_graph = property(lambda self: self._decode_graph)
    fuse_projections = property(lambda self: self._fuse_projections)
    llm_layout = property(lambda self: self._llm_layout)
    prefer_ref = property(lambda self: self._prefer_ref)
    active_request = property(lambda self: self._active_req)
    trainable_outputs = property(lambda self: dict(self._trainable_outputs))

    def notify_hot_path_enter(self) -> None:
        if self._on_hot_path_enter is not None:
            self._on_hot_path_enter()

    def mark_prefill_step_done(self) -> None:
        self._gen_step_idx = 1

    def compressor_type_at(self, idx: int) -> type[Compressor]:
        return type(self._compressors[idx])

    def register_decode_graph_runner(self, runner: Any, component: str = "llm") -> None:
        self._decode_graph_runner = runner
        self._prepared_state.artifacts[("_decode_graph_runner", component)] = runner

    def record_decode_graph_stats(self, captures: int, replays: int) -> None:
        self._stats["decode_graph_captures"] = int(captures)
        self._stats["decode_graph_replays"] = int(replays)

    @property
    def results(self) -> dict[str, Any]:
        if self._results:
            self._results = _offload_to_cpu(self._results)
        return self._results

    @contextmanager
    def bind_active_request(self, req_state: RequestState | None) -> Iterator[None]:
        prev = self._active_req
        self._active_req = req_state
        try:
            yield
        finally:
            self._active_req = prev

    def pop_results(self) -> dict[str, Any]:
        out = _offload_to_cpu(dict(self._results))
        self._results.clear()
        return out

    def aux_loss(self) -> torch.Tensor | None:
        if not self._last_aux_losses:
            return None
        total = self._last_aux_losses[0]
        for item in self._last_aux_losses[1:]:
            total = total + item
        return total

    def begin_prefill(self) -> None:
        self._explicit_phase = "prefill"

    def begin_decode(self) -> None:
        self._explicit_phase = "decode"

    def begin_generation_session(self) -> None:
        if not self._in_generation:
            self._gen_prev_phase = self._explicit_phase
        self._in_generation = True
        self._gen_step_idx = 0
        self._explicit_phase = None

    def _finalize_request_hooks(self, req_state: RequestState) -> None:
        if req_state.cache is not None and req_state.cache.loop_cache is not None:
            req_state.cache.loop_cache.flush_integrity_checks()
        eph_lc = req_state.metadata.pop("_ephemeral_loop_cache", None)
        if eph_lc is not None:
            eph_lc.flush_integrity_checks()
        req_ctx = RequestContext(phase=req_state.phase, request_state=req_state, raw_inputs={})
        for comp in self._compressors:
            comp.on_request_end(req_ctx)
        if req_state.custom_results:
            self._results.update(_detach_nested(req_state.custom_results))
        if self._aux_read_only_depth > 0:
            return
        dedup_k = self._next_sample_key
        self._next_sample_key = None
        rec = self._records_acc.record_request(req_state, dedup_key=dedup_k)
        if not rec.is_duplicate_padding:
            self._stats["requests_completed"] = int(self._stats["requests_completed"]) + 1

    def set_next_sample_key(self, sample_key: tuple[Any, ...] | None) -> None:
        self._next_sample_key = sample_key

    def drain_records(self) -> list[ExecutionRecord]:
        return self._records_acc.drain_records()

    def online_stats(self) -> dict[str, Any]:
        return self._records_acc.snapshot()

    def write_stats_shard(self, stats_dir: str | PathLike[str], *, rank: int | None = None) -> Any:
        return write_stats_shard_atomic(stats_dir, rank=rank, payload=self._records_acc.snapshot())

    def last_trace(self) -> Any:
        return self._last_trace

    def explain(self) -> str:
        from omnispeed._runtime.trace import explain_runtime_impl

        return explain_runtime_impl(self)

    def trace_scope(self) -> Any:
        from omnispeed._runtime.trace import trace_scope_impl

        return trace_scope_impl(self)

    def estimate_flops(
        self,
        *,
        seq_len: int | None = None,
        max_new_tokens: int | None = None,
        batch_size: int = 1,
        vision_tokens: int = 0,
        audio_tokens: int = 0,
        num_crops: int | None = None,
        dtype_bytes: int = 2,
    ) -> Any:
        from omnispeed._runtime.flops import estimate_flops as _est_flops

        return _est_flops(
            self._plan,
            seq_len=seq_len,
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
            vision_tokens=vision_tokens,
            audio_tokens=audio_tokens,
            num_crops=num_crops,
            dtype_bytes=dtype_bytes,
            trace=(self._last_trace if seq_len is None else None),
        )

    def end_generation_session(self, cache: LayeredCache | None = None) -> None:
        was_in_gen = self._in_generation
        self._in_generation = False
        self._gen_step_idx = 0
        self._explicit_phase = self._gen_prev_phase
        self._gen_prev_phase = None
        if cache is not None:
            self._stats["logical_clock"] = cache.logical_clock
            self._stats["layer_kv_lengths"] = cache.layer_lengths_snapshot()
            if self._in_streaming_session:
                return
            req_ref = cache.request_state
            try:
                if was_in_gen and req_ref is not None and not cache.corrupted:
                    self._finalize_request_hooks(req_ref)
            finally:
                if self._trace_recorder is not None and not self._trace_in_scope:
                    self._last_trace = self._trace_recorder.finalize(req_ref)
                    self._trace_recorder = None
                cache.request_state = None
        elif self._trace_recorder is not None and not self._trace_in_scope and not self._in_streaming_session:
            self._last_trace = self._trace_recorder.finalize(None)
            self._trace_recorder = None

    @contextmanager
    def streaming_session(self, cache: LayeredCache | None = None, *, max_cache_len: int | None = None) -> Iterator[LayeredCache]:
        """Keep `compressor_states`, stats, and global `chunk_id`/`media_id` offsets alive across incremental chunks."""
        with streaming_session_impl(self, cache=cache, max_cache_len=max_cache_len) as sess_cache:
            yield sess_cache

    @contextmanager
    def phase_scope(self, phase: Phase) -> Iterator[None]:
        prev = self._explicit_phase
        self._explicit_phase = phase
        try:
            yield
        finally:
            self._explicit_phase = prev

    @contextmanager
    def disabled(self) -> Iterator[None]:
        if self._prepared_state.has_weight_inequivalent_mutations():
            raise PatchConflictError(
                "Runtime.disabled() is not supported while in-place quantization, low-rank replacement, or channel permutation is mounted; "
                "use rt.teacher_scope() for 2x_resident dense teacher evaluation or call rt.remove()."
            )
        self._disabled_depth += 1
        try:
            yield
        finally:
            self._disabled_depth -= 1

    def auxiliary_scope(self, *, hooks: Literal["suspend", "read_only"] = "suspend") -> Any:
        return auxiliary_scope_impl(self, hooks=hooks)

    def run_auxiliary_forward(self, *args: Any, hooks: Literal["suspend", "read_only"] = "suspend", **kwargs: Any) -> Any:
        with self.auxiliary_scope(hooks=hooks):
            return self._model(*args, **kwargs)

    def teacher_scope(self) -> Any:
        return teacher_scope_impl(self)

    def output_scope(
        self,
        labels: torch.Tensor | None = None,
        *,
        logits_to_keep: int | torch.Tensor | None = None,
        positions: torch.Tensor | None = None,
        require_intact: bool = True,
    ) -> Any:
        return output_scope_impl(
            self, labels=labels, logits_to_keep=logits_to_keep, positions=positions, require_intact=require_intact
        )

    supervised_scope = output_scope

    def _ensure_backbone_mod(self) -> Any:
        if self._backbone_mod is None:
            self._backbone_mod = load_backbone_module(self._plan.spec.model_type, self._plan.spec.architectures)
        return self._backbone_mod

    def locate_site_module(self, site: str, role: str = "site") -> nn.Module:
        bmod = self._ensure_backbone_mod()
        if not hasattr(bmod, "locate_module"):
            raise BackendCapabilityError(f"Backbone {self._plan.spec.model_type!r} does not implement locate_module().")
        return bmod.locate_module(self._unwrapped, self._plan.spec, site, role)

    def get_backbone_readout(self) -> ReadoutSpec:
        bmod = self._ensure_backbone_mod()
        if not hasattr(bmod, "get_readout"):
            raise BackendCapabilityError(f"Backbone {self._plan.spec.model_type!r} does not implement get_readout().")
        return bmod.get_readout(self._unwrapped, self._plan.spec)

    def apply_managed_submodule_patch(
        self, owner: nn.Module, attr_name: str, new_module: nn.Module, *, attach_only: bool = False
    ) -> None:
        del attach_only
        self._apply_patch(PatchSpec(owner=owner, attr=attr_name, attr_value=new_module, kind="submodule"))

    def register_managed_projection(self, key: str, module: nn.Module, axis_specs: Mapping[str, Any]) -> ManagedProjection:
        mp = ManagedProjection(key, module, dict(axis_specs))
        self._prepared_state.projections[key] = mp
        return mp

    def resolve_aux_model(self, name: str) -> Any:
        return resolve_aux_model_impl(self, name)

    def run_speculative_layers(self, site_ctx: SiteContext, hidden: torch.Tensor, **kwargs: Any) -> torch.Tensor:
        return run_speculative_layers_impl(self, site_ctx, hidden, **kwargs)

    def compute_readout_logprobs(
        self,
        hidden: torch.Tensor,
        positions: torch.Tensor | None = None,
        *,
        token_ids: torch.Tensor | None = None,
        temperature: float = 1.0,
    ) -> torch.Tensor:
        return compute_readout_logprobs_impl(
            self, hidden, positions, token_ids=token_ids, temperature=temperature
        )

    def compute_readout_topk(
        self, hidden: torch.Tensor, k: int = 10, positions: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return compute_readout_topk_impl(self, hidden, k=k, positions=positions)

    def finish_backward(self) -> None:
        finish_backward_impl(self)

    def align_to_output(
        self,
        tensor: torch.Tensor,
        *,
        origin_positions: torch.Tensor | int | None = None,
        src_domain: str | None = None,
        dst_domain: str = "llm",
        require_intact: bool = True,
    ) -> OutputAlignment:
        return align_to_output_impl(
            self, tensor, origin_positions=origin_positions, src_domain=src_domain,
            dst_domain=dst_domain, require_intact=require_intact,
        )

    def project_to_layout(
        self,
        origin_tensor: torch.Tensor,
        *,
        src_domain: str | None = None,
        dst_domain: str = "llm",
        dst_version: int | None = None,
        pad_value: int | float = -100,
        reduce: Literal["intact_only", "weighted_mean", "sum", "first"] = "weighted_mean",
    ) -> torch.Tensor:
        return project_to_layout_impl(
            self, origin_tensor, src_domain=src_domain, dst_domain=dst_domain,
            dst_version=dst_version, pad_value=pad_value, reduce=reduce,
        )

    def update_knobs(self, updates: Mapping[Any, Any], *, compressor_idx: int | None = None) -> None:
        update_knobs_impl(self, updates, compressor_idx=compressor_idx)

    def export_recipe(self) -> list[dict[str, Any]]:
        return export_recipe_impl(self)

    def resolve_forward_phase(self, *, training: bool, cache: LayeredCache | None = None) -> Phase:
        del cache
        if self._explicit_phase is not None:
            return self._explicit_phase
        if self._in_generation:
            return "decode" if self._gen_step_idx > 0 else "prefill"
        return "train" if training else "prefill"

    def create_cache(
        self, *, raw_q_len: int = 0, max_new_tokens: int = 64, max_cache_len: int | None = None, hf_compatible: bool = False
    ) -> LayeredCache:
        base_max = max_cache_len if max_cache_len is not None else self._max_cache_len
        eff_max_len = (
            max(128, raw_q_len + max_new_tokens + 16)
            if (self._cache_mode == "static" and base_max is None)
            else base_max
        )
        kv_q_specs = self._plan.kv_quant_specs()
        if hf_compatible:
            from omnispeed.backbones._hf_cache import _HFLayeredCache

            return _HFLayeredCache(
                layer_state_types=self._plan.effective_layer_state_types,
                mode=self._cache_mode,
                max_cache_len=eff_max_len,
                kv_quant_specs=kv_q_specs,
            )
        return LayeredCache(
            layer_state_types=self._plan.effective_layer_state_types,
            mode=self._cache_mode,
            max_cache_len=eff_max_len,
            kv_quant_specs=kv_q_specs,
        )

    def enter_forward(
        self,
        *,
        phase: Phase,
        cache: LayeredCache | None,
        raw_inputs: Mapping[str, Any],
        embed_tokens_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
    ) -> RequestState:
        return enter_forward_impl(self, phase=phase, cache=cache, raw_inputs=raw_inputs, embed_tokens_fn=embed_tokens_fn)

    def finish_forward(self, req_state: RequestState, *, is_grad_enabled: bool) -> None:
        finish_forward_impl(self, req_state, is_grad_enabled=is_grad_enabled)

    def abort_forward(self, req_state: RequestState) -> None:
        abort_forward_impl(self, req_state)

    def train_step_start(self, step: int) -> None:
        self._train_step = int(step)
        ctx = TrainContext(step=self._train_step)
        for comp in self._compressors:
            comp.on_train_step_start(ctx)

    def apply_loss_hooks(self, req_state: RequestState, loss: torch.Tensor, outputs: Mapping[str, Any]) -> torch.Tensor:
        cur_loss = loss
        for extra in req_state.aux_losses:
            cur_loss = cur_loss + extra
        ctx = LossContext(step=self._train_step, outputs=outputs)
        for comp in self._compressors:
            modified = comp.on_loss(ctx, cur_loss)
            if modified is not None:
                cur_loss = modified
        return cur_loss

    def flush_pending_cuda_checks(self) -> None:
        if not self._pending_cuda_checks or torch.compiler.is_compiling():
            return
        checks = list(self._pending_cuda_checks)
        self._pending_cuda_checks.clear()
        ref_dev = checks[0][0].device
        stacked = torch.stack([t.detach().to(device=ref_dev, dtype=torch.bool).reshape(()) for t, _ in checks])
        if torch.cuda.get_sync_debug_mode() != 0:
            torch._assert_async(stacked.all())
            return
        if not bool(stacked.all()):  # check_public: allow-cold-sync
            for ok_t, msg in checks:
                if not bool(ok_t):  # check_public: allow-cold-sync
                    raise ConfigValidationError(msg)

    def before_optimizer_step(self) -> None:
        self.flush_pending_cuda_checks()
        ctx = TrainContext(step=self._train_step)
        for comp in self._compressors:
            comp.on_before_optimizer_step(ctx)

    def after_optimizer_step(self) -> None:
        ctx = TrainContext(step=self._train_step)
        for comp in self._compressors:
            comp.on_after_optimizer_step(ctx)

    def record_static_skip(self, req_state: RequestState, site: str, hidden: torch.Tensor) -> None:
        n_tok = int(hidden.numel() // hidden.shape[-1])
        req_state.op_counts.append(OpExecutionCount(f"static_block_skip:{site}", "accel", n_tok, n_tok, 0))

    def get_projection_or_module(self, key: str, fallback: Any) -> Any:
        return self._prepared_state.projections.get(key, fallback)

    def run_keep_kv_decoder_block(self, **kwargs: Any) -> tuple[torch.Tensor, ...]:
        return run_keep_kv_decoder_block(self, **kwargs)

    def populate_encoder_signals(self, req_state: RequestState, **kwargs: Any) -> None:
        subs = kwargs.get("sites_and_signals", ())
        ret_g = bool(kwargs.pop("retain_grad", False)) or bool(kwargs.pop("enable_grad", False))
        en_g = ret_g or any(self._plan.site_needs_autograd(s_n, req_state.phase) for s_n, _ in subs)
        populate_vit_signals(req_state, enable_grad=en_g, **kwargs)

    populate_vit_signals = populate_encoder_signals

    def populate_llm_signals(self, req_state: RequestState, **kwargs: Any) -> None:
        subs = kwargs.get("sites_and_signals", ())
        ret_g = bool(kwargs.pop("retain_grad", False)) or bool(kwargs.pop("enable_grad", False))
        en_g = ret_g or any(self._plan.site_needs_autograd(s_n, req_state.phase) for s_n, _ in subs)
        populate_llm_signals(req_state, enable_grad=en_g, **kwargs)

    def _normalize_actions(self, raw: Action | Sequence[Action] | None) -> tuple[Action, ...]:
        if raw is None:
            return ()
        if isinstance(raw, (TokenPrune, KVPrune, Skip, Replace, Quant)):
            return (raw,)
        return tuple(raw) if isinstance(raw, Sequence) else (raw,)

    def _run_read_only_hooks(
        self,
        entries: tuple[BoundSiteEntry, ...],
        *,
        site: str,
        timing: Literal["pre", "post"],
        call_key: Hashable,
        cur_h: torch.Tensor,
        domain: str,
        req_state: RequestState,
        in_map_override: ModalityMap | None = None,
    ) -> tuple[bool, torch.Tensor]:
        ro_seen: set[Any] = req_state.step_cache.setdefault("_ro_seen", set())
        ro_grad_seen: set[Any] = req_state.step_cache.setdefault("_ro_grad_seen", set())
        ro_slot = (call_key, site, timing)
        any_replay = ro_slot in ro_seen or any(
            (call_key, site, timing, e.compressor_idx) in req_state.replay_cache
            for e in entries
            if e.binding.mode != "read_only"
        )
        eff_m = (in_map_override if in_map_override is not None else req_state.current_map(domain)).to_device(cur_h.device)
        has_plain_ro = False
        for entry in entries:
            if entry.binding.mode != "read_only":
                continue
            comp = self._compressors[entry.compressor_idx]
            ag_mode = entry.binding.autograd
            if ag_mode == "none":
                if any_replay:
                    continue
                has_plain_ro = True
                ctx = SiteContext(
                    site=site, timing=timing, phase=req_state.phase, call_key=call_key,
                    hidden=cur_h, modality_map=eff_m, request_state=req_state, compressor_id=id(comp),
                )
                hook_fn = comp.on_pre_site if timing == "pre" else comp.on_post_site
                with torch.no_grad():
                    ro_ret = hook_fn(ctx)
                if self._trace_enabled and self._trace_recorder is not None and not self._trace_suspended:
                    self._trace_recorder.mark_fired(entry.compressor_idx)
                if ro_ret is not None:
                    raise ConfigValidationError(f"read_only Compressor {type(comp).__name__} at {site!r} must return None.")
            else:
                g_slot = (call_key, site, timing, entry.compressor_idx)
                outer_g = bool(req_state.step_cache.get("_outer_grad_enabled", False))
                cur_g = torch.is_grad_enabled()
                should_run_hook = (cur_g if outer_g else (g_slot not in ro_grad_seen)) and (
                    g_slot not in ro_grad_seen
                )
                if should_run_hook:
                    if ag_mode == "retain":
                        retain_site_and_signal_grads(
                            rt=self, req_state=req_state, site=site, call_key=call_key, hidden=cur_h
                        )
                    ctx = SiteContext(
                        site=site, timing=timing, phase=req_state.phase, call_key=call_key,
                        hidden=cur_h, modality_map=eff_m, request_state=req_state, compressor_id=id(comp),
                    )
                    ro_ret = (comp.on_pre_site if timing == "pre" else comp.on_post_site)(ctx)
                    if self._trace_enabled and self._trace_recorder is not None and not self._trace_suspended:
                        self._trace_recorder.mark_fired(entry.compressor_idx)
                    if ro_ret is not None:
                        raise ConfigValidationError(f"read_only Compressor {type(comp).__name__} at {site!r} must return None.")
                    if cur_g or not outer_g:
                        ro_grad_seen.add(g_slot)
                if ag_mode == "observe":
                    cur_h = attach_site_grad_observer(
                        rt=self, comp=comp, req_state=req_state, site=site, timing=timing,
                        call_key=call_key, hidden=cur_h, modality_map=eff_m,
                    )
        if has_plain_ro and not any_replay and (torch.is_grad_enabled() or req_state.phase == "train"):
            ro_seen.add(ro_slot)
        return any_replay, cur_h

    def run_read_only_hooks(self, *args: Any, **kwargs: Any) -> tuple[bool, torch.Tensor]:
        return self._run_read_only_hooks(*args, **kwargs)

    def eval_or_replay_actions(self, **kwargs: Any) -> tuple[tuple[Action, ...], bool, ModalityMap]:
        return self._eval_or_replay_actions(**kwargs)

    def _eval_or_replay_actions(
        self, **kwargs: Any
    ) -> tuple[tuple[Action, ...], bool, ModalityMap]:
        return eval_or_replay_actions_impl(self, **kwargs)

    def execute_stream_site(
        self,
        *,
        req_state: RequestState,
        site: str,
        timing: Literal["pre", "post"],
        call_key: Hashable,
        hidden: torch.Tensor,
        domain: str,
        seq_dim: int,
        in_map_override: ModalityMap | None = None,
    ) -> torch.Tensor:
        """Execute `read_only` then `composable/exclusive` hooks on a stream boundary."""
        r_idx = extract_round_idx(self._plan, site, call_key)
        entries = self._plan.bindings_at(site, timing, req_state.phase, round_idx=r_idx)
        if not entries:
            if site in self._plan.restore_anchor_sites():
                anc_key = ("_restore_anchor", domain, site)
                if anc_key not in req_state.step_cache:
                    req_state.step_cache[anc_key] = (in_map_override or req_state.current_map(domain)).to_device(hidden.device)
            return hidden
        cur_h = hidden
        cur_override = in_map_override
        _, cur_h = self._run_read_only_hooks(
            entries, site=site, timing=timing, call_key=call_key, cur_h=cur_h, domain=domain, req_state=req_state, in_map_override=cur_override
        )
        for entry in entries:
            if entry.binding.mode == "read_only":
                continue
            actions, is_replay, in_map = self._eval_or_replay_actions(
                entry=entry, site=site, timing=timing, call_key=call_key, cur_h=cur_h, domain=domain, req_state=req_state, in_map_override=cur_override
            )
            step_in_map = in_map
            for act in actions:
                if isinstance(act, KVPrune):
                    l_idx = self._plan.spec.sites[site].layer_idx
                    if l_idx is None:
                        raise ConfigValidationError(f"KVPrune requires a layered site, got {site!r}.")
                    if req_state.cache is not None and not is_replay:
                        eff_act = (
                            KVPrune(
                                kind=act.kind, keep_indices=act.keep_indices, src_to_dst=act.src_to_dst,
                                weights=act.weights, num_out=act.num_out, layer_indices=act.layer_indices,
                                heads=act.heads, timing=act.timing, call_key=call_key,
                                batch_aligned=act.batch_aligned, sample_counts=act.sample_counts,
                                visibility=act.visibility,
                            )
                            if (r_idx is not None and act.call_key is None)
                            else act
                        )
                        kv_op_cnt = req_state.cache.apply_kv_prune(l_idx, eff_act)
                        req_state.op_counts.append(kv_op_cnt)
                        if self._trace_enabled and self._trace_recorder is not None and not self._trace_suspended:
                            self._trace_recorder.record_action(
                                phase=req_state.phase, domain=domain, site=site, timing=timing,
                                compressor_idx=entry.compressor_idx, compressor=self._compressors[entry.compressor_idx],
                                action=eff_act, in_map=step_in_map, out_map=step_in_map, backend=kv_op_cnt.backend,
                                in_tokens_override=kv_op_cnt.input_tokens, out_tokens_override=kv_op_cnt.output_tokens,
                            )
                    continue
                if not isinstance(act, TokenPrune):
                    raise ConfigValidationError(f"Action {type(act).__name__} is invalid at stream site ({site!r}, {timing!r}).")
                if timing not in self._plan.spec.sites[site].allow_token_prune_timings:
                    raise PlanConflictError(f"Runtime TokenPrune forbidden at ({site!r}, {timing!r}).")
                cur_h, cur_override = commit_token_prune_impl(
                    self, req_state, domain, cur_h, act, site=site, call_key=call_key, seq_dim=seq_dim, is_replay=is_replay, in_map=step_in_map,
                    compressor_idx=entry.compressor_idx, timing=timing,
                )
                step_in_map = cur_override
        return cur_h

    def execute_ffn_site(self, **kwargs: Any) -> torch.Tensor:
        return run_ffn_site_impl(self, **kwargs)

    def execute_attn_site(self, **kwargs: Any) -> tuple[torch.Tensor, Any]:
        return run_attn_site_impl(self, **kwargs)

    def execute_linear_attn_site(self, **kwargs: Any) -> torch.Tensor:
        from omnispeed._runtime.linear_attn import run_linear_attn_site_impl

        return run_linear_attn_site_impl(self, **kwargs)

    def _resolve_block_skip_active_indices(
        self, mmap: ModalityMap, skip_action: Skip, seq_len: int, device: torch.device
    ) -> tuple[int, torch.Tensor | None, bool]:
        return resolve_block_skip_active_indices(mmap, skip_action, seq_len, device)

    def execute_block_site(self, **kwargs: Any) -> Any:
        return execute_block_site_impl(self, **kwargs)

    def align_shift_labels(self, **kwargs: Any) -> torch.Tensor:
        return align_shift_labels_impl(**kwargs)

    def _apply_patch(self, spec: PatchSpec) -> None:
        apply_patch_impl(id(self), self._applied_patches, spec)

    @torch.inference_mode(False)
    def remove(self) -> None:
        """Idempotently restore all patched methods/submodules/attributes and invoke `on_teardown` in LIFO order."""
        if self._removed:
            return
        conflict_err = rollback_patches_impl(self._applied_patches)
        teardown_err = run_staged_teardown(self)
        self._pending_grad_requests.clear()
        self._trainable_outputs.clear()
        self._last_layout_graph = None
        self._unwrapped.__dict__.pop("_omnispeed_runtime", None)
        self._removed = True
        get_logger("runtime").info("Removed OmniSpeed runtime from %s.", self._plan.spec.model_type)
        if conflict_err is not None:
            raise conflict_err
        if teardown_err is not None:
            raise teardown_err

    def __enter__(self) -> Runtime:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        del exc_type, exc_val, exc_tb
        self.remove()


def apply(
    model: nn.Module,
    recipe: str | PathLike[str] | Compressor | Mapping[str, Any] | Sequence[Compressor | Mapping[str, Any]] | None,
    *,
    workload: Literal["infer", "train", "rl"] = "infer",
    cache_mode: Literal["dynamic", "static"] = "dynamic",
    max_cache_len: int | None = None,
    decode_graph: bool | Literal["auto"] = False,
    fuse_projections: bool = False,
    llm_layout: Literal["padded_3d", "packed_1d", "auto"] = "padded_3d",
    debug_checks: bool = False,
    prefer_ref: bool = False,
    trace: bool = False,
    _calibration_artifacts: dict[Any, Any] | None = None,
) -> Runtime:
    """Sole public entry point mounting `recipe` in-place onto `model` instance."""
    if isinstance(model, nn.DataParallel):
        raise PatchConflictError("nn.DataParallel is not supported; use DDP/FSDP or single-process execution.")
    unwrapped = unwrap_model(model)
    if "_omnispeed_runtime" in unwrapped.__dict__:
        raise PatchConflictError("Model already has an active omnispeed.Runtime mounted; call rt.remove() first.")

    compressors = parse_recipe(recipe)
    plan = bind(unwrapped, compressors, workload=workload)
    rt = Runtime(
        model=model, unwrapped_model=unwrapped, plan=plan, compressors=compressors,
        cache_mode=cache_mode, max_cache_len=max_cache_len, decode_graph=decode_graph,
        fuse_projections=fuse_projections, llm_layout=llm_layout,
        debug_checks=debug_checks, prefer_ref=prefer_ref, trace=trace,
    )
    unwrapped.__dict__["_omnispeed_runtime"] = rt
    if (
        plan.is_noop
        and not fuse_projections
        and not decode_graph
        and rt._llm_layout == "padded_3d"
        and plan.spec.loop_spec is None
    ):
        if trace:
            from omnispeed._runtime.trace import TraceRecorder

            rt._last_trace = TraceRecorder(rt).finalize(None)
        get_logger("runtime").info("Applied no-op recipe on %s (workload=%s).", plan.spec.model_type, workload)
        return rt

    try:
        with torch.inference_mode(False):
            backbone_mod = load_backbone_module(plan.spec.model_type, plan.spec.architectures)
            rt._backbone_mod = backbone_mod
            run_staged_prepare(rt, backbone_mod, calibration_artifacts=_calibration_artifacts)
        get_logger("runtime").info(
            "Applied %d compressor(s) on %s (workload=%s, sites=%d, decode_graph=%r).",
            len(compressors), plan.spec.model_type, workload, len(plan.touched_sites()), decode_graph,
        )
        return rt
    except Exception:
        rt.remove()
        raise


__all__ = [
    "BoundSiteEntry",
    "ExecutionPlan",
    "Runtime",
    "apply",
    "bind",
]
