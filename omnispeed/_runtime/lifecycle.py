# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Request forward-step lifecycle helpers (`enter_forward`, `finish_forward`, `abort_forward`).

Layer L4 (`omnispeed._runtime.lifecycle`): internal companion to `omnispeed.runtime`.
Extracted from `omnispeed.runtime` to keep `runtime.py` well below the 950-line budget.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from typing import Any, Callable, Mapping

import torch

from omnispeed.core.state import LayeredCache, RequestContext, RequestState
from omnispeed.core.types import Phase


def _detach_nested(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach()
    if isinstance(value, Mapping):
        return {k: _detach_nested(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_detach_nested(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_detach_nested(v) for v in value)
    return value


def _offload_to_cpu(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu() if value.device.type != "cpu" else value.detach()  # check_public: allow-cold-sync
    if isinstance(value, Mapping):
        return {k: _offload_to_cpu(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_offload_to_cpu(v) for v in value]
    if isinstance(value, tuple):
        return tuple(_offload_to_cpu(v) for v in value)
    return value


def enter_forward_impl(
    rt: Any,
    *,
    phase: Phase,
    cache: LayeredCache | None,
    raw_inputs: Mapping[str, Any],
    embed_tokens_fn: Callable[[torch.Tensor], torch.Tensor] | None = None,
) -> RequestState:
    rt._last_aux_losses = []
    rt._trainable_outputs.clear()
    rt._last_layout_graph = None
    if rt._in_generation:
        rt._gen_step_idx += 1
    if cache is not None and cache.request_state is not None:
        req_state = cache.request_state
        req_state.phase = phase
        req_state.layout_graph.reset()
        req_state.signals.clear()
        req_state.replay_cache.clear()
        req_state.aux_losses.clear()
        req_state.trainable_outputs.clear()
        req_state.query_weights.clear()
        req_state.media_geometry = None
        req_state.step_cache.clear()
        req_state.kv4_step_k.clear()
        req_state.kv4_step_len.clear()
        req_state.kv4_step_val.clear()
        req_state.kv4_step_sc.clear()
        req_state.coindexed_streams.clear()
        for stale_m in (
            "_norm_logits_to_keep",
            "_last_output_alignment",
            "_output_scope_labels",
            "_output_scope_logits_to_keep",
            "_output_scope_positions",
            "_output_origin_align",
            "_output_require_intact",
            "_step_media_added",
            "_step_chunks_added",
        ):
            req_state.metadata.pop(stale_m, None)
        if phase == "prefill" and not rt._in_streaming_session:
            req_state.op_counts.clear()
            req_state.custom_results.clear()
    else:
        req_state = RequestState(phase=phase, cache=cache, debug_checks=rt._debug_checks)
        if cache is not None:
            cache.request_state = req_state

    req_state._runtime_ref = rt
    req_state.metadata.pop("_last_output_alignment", None)
    if cache is not None and rt._in_streaming_session:
        req_state.stream_chunk_idx = int(cache._stream_chunk_idx)
        req_state.metadata["_stream_media_offset"] = int(cache._stream_media_offset)
        req_state.metadata["_stream_chunk_offset"] = int(cache._stream_chunk_offset)
    else:
        req_state.stream_chunk_idx = 0
        req_state.metadata.pop("_stream_media_offset", None)
        req_state.metadata.pop("_stream_chunk_offset", None)
    rt._last_output_sliced = False
    outer_grad = torch.is_grad_enabled()
    req_state.step_cache["_outer_grad_enabled"] = outer_grad
    if outer_grad and any(e.binding.autograd != "none" and phase in e.binding.phases for e in rt._plan.entries):
        req_state.step_cache["_has_grad_hooks"] = True
        if not any(r is req_state for r in rt._pending_grad_requests):
            rt._pending_grad_requests.append(req_state)
    if rt._output_scope_stack:
        top_sc = rt._output_scope_stack[-1]
        req_state.metadata["_output_origin_align"] = True
        req_state.metadata["_output_require_intact"] = bool(top_sc["require_intact"])
        for mk in ("labels", "logits_to_keep", "positions"):
            if top_sc[mk] is not None:
                req_state.metadata[f"_output_scope_{mk}"] = top_sc[mk]

    should_start = (
        (not req_state.metadata.get("_stream_started", False))
        if rt._in_streaming_session
        else (phase == "prefill" or cache is None or cache.logical_clock == 0)
    )
    if should_start:
        if rt._in_streaming_session:
            req_state.metadata["_stream_started"] = True
        req_ctx = RequestContext(
            phase=phase, request_state=req_state, raw_inputs=raw_inputs, embed_tokens_fn=embed_tokens_fn
        )
        for comp in rt._compressors:
            comp.on_request_start(req_ctx)
    rt._active_req = req_state
    if getattr(rt, "_trace_enabled", False) and not getattr(rt, "_trace_suspended", False):
        if rt._trace_recorder is None:
            from omnispeed._runtime.trace import TraceRecorder

            rt._trace_recorder = TraceRecorder(rt)
        rt._trace_recorder.on_forward_enter(phase)
    return req_state


def finish_forward_impl(rt: Any, req_state: RequestState, *, is_grad_enabled: bool) -> None:
    cache = req_state.cache
    if (
        cache is not None
        and not req_state.step_cache.get("_decode_graph_advanced_clock", False)
        and "_src_clk_updated_in_step" not in req_state.step_cache
    ):
        r_dom = (
            "input_ids"
            if ("input_ids", 0) in req_state.layout_graph._maps
            else ("llm" if ("llm", 0) in req_state.layout_graph._maps else None)
        )
        if r_dom is not None:
            r_map = req_state.layout_graph.get_map(r_dom, 0)
            bsz_r = r_map.batch_size
            r_len = r_map.seq_len if r_map.seq_len is not None else max(1, r_map.num_tokens // max(1, bsz_r))
            r_cnts = r_map.host_sample_valid_counts or ((r_len,) * bsz_r)
            prev_c = cache._src_clk_samples
            base_c = prev_c if (isinstance(prev_c, tuple) and len(prev_c) == bsz_r) else ((0,) * bsz_r)
            next_c = tuple(a + b for a, b in zip(base_c, r_cnts))
            cache._src_clk_samples = next_c
            req_state.metadata["_src_clk_samples"] = next_c
    if getattr(rt, "_trace_recorder", None) is not None and not getattr(rt, "_trace_suspended", False):
        rt._trace_recorder.record_forward_exit(req_state)
    rt._active_req = None
    if req_state.phase == "prefill" and ("llm", 0) in req_state.layout_graph._maps:
        m_pf0 = req_state.layout_graph.get_map("llm", 0)
        req_state.metadata["_prefill_batch_size"] = m_pf0.batch_size
        cur_fin_cnt = req_state.current_map("llm").host_valid_count
        if rt._in_streaming_session and req_state.cache is rt._streaming_cache:
            req_state.metadata["_prefill_llm_in"] = int(req_state.metadata.get("_prefill_llm_in", 0)) + m_pf0.host_valid_count
            req_state.metadata["_prefill_llm_fin"] = int(req_state.metadata.get("_prefill_llm_fin", 0)) + cur_fin_cnt
        else:
            req_state.metadata["_prefill_llm_in"] = m_pf0.host_valid_count
            req_state.metadata["_prefill_llm_fin"] = cur_fin_cnt
    rt._last_aux_losses = list(req_state.aux_losses)
    rt._trainable_outputs = dict(req_state.trainable_outputs)
    rt._last_layout_graph = req_state.layout_graph
    rt._last_output_sliced = req_state.metadata.get("_last_output_alignment") is not None
    pend = req_state.metadata.pop("_pending_cuda_checks", None)
    if pend:
        rt._pending_cuda_checks.extend(pend)
    cache = req_state.cache
    if cache is not None:
        rt._stats["logical_clock"] = cache.logical_clock
        rt._stats["layer_kv_lengths"] = cache.layer_lengths_snapshot()
    rt._stats["op_counts"] = list(req_state.op_counts)
    if "loop_round_query_lengths" in req_state.metadata:
        rt._stats["loop_round_query_lengths"] = list(req_state.metadata["loop_round_query_lengths"])
    if "loop_fastpath_rounds" in req_state.metadata:
        rt._stats["loop_fastpath_rounds"] = sorted(req_state.metadata["loop_fastpath_rounds"])

    if cache is not None and rt._in_streaming_session and cache is rt._streaming_cache and req_state.phase == "prefill":
        cache._stream_chunk_idx += 1
        cache._stream_media_offset += int(req_state.metadata.pop("_step_media_added", 0))
        cache._stream_chunk_offset += int(req_state.metadata.pop("_step_chunks_added", 1))
        rt._stats["stream_chunks_processed"] = cache._stream_chunk_idx

    if not rt._in_generation and not rt._in_streaming_session and not (cache is not None and req_state.phase == "decode"):
        if is_grad_enabled and req_state.step_cache.get("_has_grad_hooks", False):
            req_state.step_cache["_defer_request_end"] = True
        else:
            rt._finalize_request_hooks(req_state)
            if not is_grad_enabled and cache is None:
                req_state.compressor_states.clear()
            if not is_grad_enabled and rt._pending_cuda_checks:
                rt.flush_pending_cuda_checks()
        if (
            getattr(rt, "_trace_recorder", None) is not None
            and not getattr(rt, "_trace_in_scope", False)
            and not getattr(rt, "_trace_suspended", False)
        ):
            rt._last_trace = rt._trace_recorder.finalize(req_state)
            rt._trace_recorder = None


def abort_forward_impl(rt: Any, req_state: RequestState) -> None:
    if any(r is req_state for r in rt._pending_grad_requests):
        rt._pending_grad_requests = [r for r in rt._pending_grad_requests if r is not req_state]
    req_state.signals.clear()
    req_state.replay_cache.clear()
    req_state.step_cache.clear()
    req_state.coindexed_streams.clear()
    req_state.trainable_outputs.clear()
    rt._active_req = None
    if not rt._in_generation:
        rt._explicit_phase = None
    if (
        getattr(rt, "_trace_recorder", None) is not None
        and not getattr(rt, "_trace_in_scope", False)
        and not rt._in_generation
        and not getattr(rt, "_in_streaming_session", False)
    ):
        rt._trace_recorder = None


__all__ = [
    "_detach_nested",
    "_offload_to_cpu",
    "abort_forward_impl",
    "enter_forward_impl",
    "finish_forward_impl",
]
