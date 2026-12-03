# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Zero-overhead opt-in forward tracing, human/agent `explain()`, and 6 zero-false-positive health checks.

Layer L4 (`omnispeed._runtime.trace`): internal companion to `omnispeed.runtime`.
When `omnispeed.apply(..., trace=False)` (default), hot-path code only checks a single Python bool
and performs zero allocations, zero tensor operations, and zero GPU->CPU syncs.
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any, Iterator, Literal, Mapping, Sequence

from omnispeed.core.modality import modality_name

Provenance = Literal["observed", "declared", "estimated", "unknown"]
Severity = Literal["error", "warn", "info"]


@dataclass(frozen=True)
class TraceEvent:
    """Single site-level compression or static-backend event captured during a logical request."""

    phase: str
    domain: str
    site: str
    timing: str
    compressor: str
    compressor_idx: int
    action_kind: str
    in_tokens: int | None = None
    out_tokens: int | None = None
    in_modalities: Mapping[str, int] | None = None
    out_modalities: Mapping[str, int] | None = None
    backend: str = "accel"
    provenance: Provenance = "observed"
    detail: str = ""
    count: int = 1

    def to_dict(self, *, compact: bool = True) -> dict[str, Any]:
        base: dict[str, Any] = {
            "phase": self.phase,
            "domain": self.domain,
            "site": self.site,
            "timing": self.timing,
            "compressor": self.compressor,
            "action_kind": self.action_kind,
            "in_tokens": self.in_tokens,
            "out_tokens": self.out_tokens,
        }
        if not compact:
            base.update(
                {
                    "compressor_idx": self.compressor_idx,
                    "in_modalities": dict(self.in_modalities) if self.in_modalities is not None else None,
                    "out_modalities": dict(self.out_modalities) if self.out_modalities is not None else None,
                    "backend": self.backend,
                    "provenance": self.provenance,
                    "detail": self.detail,
                    "count": self.count,
                }
            )
        return base


@dataclass(frozen=True)
class TraceWarning:
    """Health-check finding emitted during `ForwardTrace` finalization."""

    code: str
    severity: Severity
    message: str
    site: str | None = None
    compressor: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "code": self.code,
            "severity": self.severity,
            "message": self.message,
            "site": self.site,
            "compressor": self.compressor,
        }


@dataclass(frozen=True)
class ForwardTrace:
    """Immutable snapshot of a logical request (single forward, `generate()`, or `streaming_session()`)."""

    model_type: str
    workload: str
    is_noop: bool
    phases: tuple[str, ...]
    events: tuple[TraceEvent, ...]
    warnings: tuple[TraceWarning, ...]
    decode_steps: int = 0
    decode_graph_replays: int = 0
    decode_graph_enabled: bool = False
    decode_graph_fallback_reason: str | None = None
    binding_notes: tuple[tuple[str, str], ...] = ()
    tower_execution_order: tuple[str, ...] = ()
    kv_quant_layers: tuple[int, ...] = ()
    effective_stack: Mapping[str, Any] = field(default_factory=dict)
    moe_native_sync: bool = False

    @property
    def is_healthy(self) -> bool:
        return not any(w.severity == "error" for w in self.warnings)

    def assert_healthy(
        self,
        *,
        strict_warn: bool = False,
        baseline: ForwardTrace | None = None,
    ) -> None:
        """Raise `AssertionError` if any health-check `error` (or `warn` when `strict_warn=True`) fired."""
        base_sigs = {(w.code, w.site, w.compressor) for w in baseline.warnings} if baseline is not None else set()
        bad_levels = ("error", "warn") if strict_warn else ("error",)
        failing = [
            w
            for w in self.warnings
            if w.severity in bad_levels and (w.code, w.site, w.compressor) not in base_sigs
        ]
        if failing:
            joined = "; ".join(f"[{w.severity}:{w.code}] {w.message}" for w in failing)
            raise AssertionError(f"ForwardTrace health check failed ({len(failing)} issue(s)): {joined}")

    def to_dict(self, *, compact: bool = True) -> dict[str, Any]:
        return {
            "model_type": self.model_type,
            "workload": self.workload,
            "is_noop": self.is_noop,
            "phases": list(self.phases),
            "decode_steps": self.decode_steps,
            "decode_graph_enabled": self.decode_graph_enabled,
            "decode_graph_replays": self.decode_graph_replays,
            "decode_graph_fallback_reason": self.decode_graph_fallback_reason,
            "tower_execution_order": list(self.tower_execution_order),
            "binding_notes": [list(x) for x in self.binding_notes],
            "kv_quant_layers": list(self.kv_quant_layers),
            "effective_stack": dict(self.effective_stack),
            "moe_native_sync": self.moe_native_sync,
            "is_healthy": self.is_healthy,
            "events": [e.to_dict(compact=compact) for e in self.events],
            "warnings": [w.to_dict() for w in self.warnings],
        }

    def format_text(self) -> str:
        lines = [
            f"=== OmniSpeed ForwardTrace ({self.model_type}, workload={self.workload}, phases={list(self.phases)}) ===",
            f"Stack: {dict(self.effective_stack)}",
        ]
        if self.tower_execution_order:
            lines.append(f"Tower order: {' -> '.join(self.tower_execution_order)}")
        if self.binding_notes:
            lines.append("Plan notes: " + "; ".join(f"{k}: {v}" for k, v in self.binding_notes))
        if self.kv_quant_layers:
            lines.append(f"KV-4bit layers: {list(self.kv_quant_layers)}")
        if self.moe_native_sync:
            lines.append("MoE dispatch: moe_native_sync=True (sparse hit-expert sync exemption active)")
        if self.is_noop:
            lines.append("Status: NO-OP (empty recipe)")
        elif not self.events:
            lines.append("Events: (none recorded)")
        else:
            lines.append(f"Events ({len(self.events)}):")
            for ev in self.events:
                tok_s = f"{ev.in_tokens} -> {ev.out_tokens}" if (ev.in_tokens is not None and ev.out_tokens is not None) else "-"
                mod_s = ""
                if ev.in_modalities is not None and ev.out_modalities is not None:
                    mod_s = f" | mods: {dict(ev.in_modalities)} -> {dict(ev.out_modalities)}"
                cnt_s = f" (x{ev.count})" if ev.count > 1 else ""
                det_s = f" [{ev.detail}]" if ev.detail else ""
                lines.append(
                    f"  - [{ev.phase}:{ev.timing}] {ev.site} | {ev.compressor} -> {ev.action_kind} ({ev.backend}) "
                    f"tokens={tok_s}{mod_s}{cnt_s}{det_s}"
                )
        if self.decode_steps > 0:
            lines.append(
                f"Decode: steps={self.decode_steps}, graph_enabled={self.decode_graph_enabled}, "
                f"graph_replays={self.decode_graph_replays}"
                + (f", fallback={self.decode_graph_fallback_reason}" if self.decode_graph_fallback_reason else "")
            )
        if self.warnings:
            lines.append(f"Health ({'OK' if self.is_healthy else 'FAILED'}):")
            for w in self.warnings:
                lines.append(f"  [{w.severity.upper()}] {w.code}: {w.message}")
        else:
            lines.append("Health: OK (0 warnings)")
        return "\n".join(lines)


def _mod_counts_dict(mmap: Any) -> dict[str, int] | None:
    if mmap is None or getattr(mmap, "host_modality_counts", None) is None:
        return None
    return {modality_name(int(k)): int(v) for k, v in mmap.host_modality_counts.items()}


class TraceRecorder:
    """Mutable session-scoped trace builder owned by `Runtime` ONLY while tracing is enabled."""

    def __init__(self, rt: Any) -> None:
        self._rt = rt
        self.phases_seen: list[str] = []
        self.events: list[TraceEvent] = []
        self.fired_compressors: set[int] = set()
        self.decode_steps: int = 0
        self.start_replays: int = int(rt._stats.get("decode_graph_replays", 0))
        self.in_modalities_seen: set[str] = set()
        self.seen_text_drop: list[tuple[str, str, int, int]] = []
        self.seen_mod_degraded: list[tuple[str, str]] = []
        self.seen_noop_select: list[tuple[str, str, int]] = []
        self.session_op_counts: list[Any] = []
        self._decode_sample_recorded: bool = False
        self._first_op_count_idx: int = 0

    def record_forward_exit(self, req_state: Any) -> None:
        """Capture per-forward input modalities & `op_counts` before `rt._active_req` is cleared."""
        if req_state is None:
            return
        if ("llm", 0) in req_state.layout_graph._maps:
            mc0 = _mod_counts_dict(req_state.layout_graph.get_map("llm", 0))
            if mc0:
                for mk, mv in mc0.items():
                    if mv > 0:
                        self.in_modalities_seen.add(mk)
        if req_state.op_counts:
            self.session_op_counts.extend(req_state.op_counts)

    def on_forward_enter(self, phase: str, mmap_hint: Any = None) -> None:
        if phase not in self.phases_seen:
            self.phases_seen.append(phase)
        if phase == "decode":
            if self.decode_steps >= 1:
                self._decode_sample_recorded = True
            self.decode_steps += 1
        if mmap_hint is not None:
            mc = _mod_counts_dict(mmap_hint)
            if mc:
                for k, v in mc.items():
                    if v > 0:
                        self.in_modalities_seen.add(k)

    def mark_fired(self, compressor_idx: int) -> None:
        self.fired_compressors.add(int(compressor_idx))

    def record_action(
        self,
        *,
        phase: str,
        domain: str,
        site: str,
        timing: str,
        compressor_idx: int,
        compressor: Any,
        action: Any,
        in_map: Any,
        out_map: Any = None,
        backend: str = "accel",
        detail: str = "",
        in_tokens_override: int | None = None,
        out_tokens_override: int | None = None,
    ) -> None:
        self.fired_compressors.add(int(compressor_idx))
        c_name = type(compressor).__name__
        a_kind = type(action).__name__
        in_tok = (
            int(in_tokens_override)
            if in_tokens_override is not None
            else (int(in_map.host_valid_count) if in_map is not None else None)
        )
        out_tok = (
            int(out_tokens_override)
            if out_tokens_override is not None
            else (int(out_map.host_valid_count) if out_map is not None else in_tok)
        )
        in_mods = _mod_counts_dict(in_map)
        out_mods = _mod_counts_dict(out_map) if out_map is not None else in_mods
        if in_mods:
            for mk, mv in in_mods.items():
                if mv > 0:
                    self.in_modalities_seen.add(mk)

        # Track per-action health signals BEFORE decode folding so subsequent decode steps never bypass checks:
        if a_kind == "TokenPrune":
            kind = getattr(action, "kind", "select")
            tgt_mod = getattr(compressor, "target_modality", None)
            if kind == "select" and in_tok is not None and out_tok is not None and out_tok == in_tok:
                min_k = int(getattr(compressor, "min_keep", 1) or 0)
                tgt_cnt = in_tok
                if in_mods is not None:
                    if tgt_mod == "media":
                        tgt_cnt = sum(int(v) for k, v in in_mods.items() if k not in ("text", "system", "pad"))
                    elif isinstance(tgt_mod, str) and tgt_mod != "all":
                        tgt_cnt = int(in_mods.get(tgt_mod, 0))
                    elif isinstance(tgt_mod, (tuple, list, set, frozenset)):
                        tgt_cnt = sum(int(in_mods.get(str(m), 0)) for m in tgt_mod)
                if tgt_cnt > max(0, min_k):
                    self.seen_noop_select.append((site, c_name, in_tok))
            if in_mods is not None and out_mods is not None:
                in_txt = int(in_mods.get("text", 0))
                out_txt = int(out_mods.get("text", 0))
                tgt_allows_text = tgt_mod in ("all", "text") or (
                    isinstance(tgt_mod, (tuple, list, set, frozenset)) and ("text" in tgt_mod or "all" in tgt_mod)
                )
                if out_txt < in_txt and not tgt_allows_text:
                    self.seen_text_drop.append((site, c_name, in_txt, out_txt))
            if in_mods is not None and out_mods is None and kind in ("select", "merge"):
                if getattr(action, "modality_counts", None) is None and len(in_mods) > 1:
                    self.seen_mod_degraded.append((site, c_name))

        # Keep decode traces bounded: record first decode step details, aggregate subsequent identical events:
        if phase == "decode" and self._decode_sample_recorded:
            for idx_e in range(len(self.events) - 1, -1, -1):
                prev = self.events[idx_e]
                if prev.phase == "decode" and prev.site == site and prev.compressor_idx == compressor_idx and prev.action_kind == a_kind:
                    self.events[idx_e] = TraceEvent(
                        phase=prev.phase, domain=prev.domain, site=prev.site, timing=prev.timing,
                        compressor=prev.compressor, compressor_idx=prev.compressor_idx,
                        action_kind=prev.action_kind, in_tokens=prev.in_tokens, out_tokens=prev.out_tokens,
                        in_modalities=prev.in_modalities, out_modalities=prev.out_modalities,
                        backend=prev.backend, provenance=prev.provenance, detail=prev.detail, count=prev.count + 1,
                    )
                    return

        self.events.append(
            TraceEvent(
                phase=phase,
                domain=domain,
                site=site,
                timing=timing,
                compressor=c_name,
                compressor_idx=int(compressor_idx),
                action_kind=a_kind,
                in_tokens=in_tok,
                out_tokens=out_tok,
                in_modalities=in_mods,
                out_modalities=out_mods,
                backend=backend,
                provenance="observed",
                detail=detail,
            )
        )

    def finalize(self, req_state: Any | None = None) -> ForwardTrace:
        rt = self._rt
        plan = rt._plan
        dg = getattr(rt, "_decode_graph_runner", None)
        dg_enabled = bool(dg is not None and getattr(dg, "enabled", False))
        dg_reason = getattr(dg, "disable_reason", None) if dg is not None else (
            "decode_graph=False" if rt._decode_graph is False else None
        )
        replays_now = int(rt._stats.get("decode_graph_replays", 0))
        replays_delta = max(0, replays_now - self.start_replays)
        phases_tup = tuple(self.phases_seen) or ("prefill",)
        phases_set = set(phases_tup)

        # Record input modalities from final layout_graph if available:
        if req_state is not None and ("llm", 0) in req_state.layout_graph._maps:
            mc0 = _mod_counts_dict(req_state.layout_graph.get_map("llm", 0))
            if mc0:
                for mk, mv in mc0.items():
                    if mv > 0:
                        self.in_modalities_seen.add(mk)

        # Synthesize static/prepare-time & compiled-graph events so they never false-alarm COMPRESSOR_NEVER_FIRED:
        static_comps: set[int] = set()
        static_blk_by_comp = {cn: plan.static_whole_block_skips(cn) for cn in plan.spec.components}
        for c_idx, comp in enumerate(rt._compressors):
            c_entries = [e for e in plan.entries if e.compressor_idx == c_idx]
            if not c_entries:
                continue
            active_e = [e for e in c_entries if set(e.binding.phases) & phases_set]
            is_prepare_quant = bool(active_e) and all(
                e.binding.static_actions and all(type(a).__name__ == "Quant" for a in e.binding.static_actions)
                for e in active_e
            )
            is_full_lr = any(
                (rt._prepared_state.get_operator(e.binding.site, compressor_idx=c_idx) is not None
                 and rt._prepared_state.get_operator(e.binding.site, compressor_idx=c_idx).is_full_replace)
                for e in c_entries
            )
            is_static_blk = all(
                plan.spec.sites[e.binding.site].layer_idx in static_blk_by_comp.get(plan.spec.sites[e.binding.site].component, {})
                for e in c_entries
            )
            if is_prepare_quant or is_full_lr or is_static_blk:
                static_comps.add(c_idx)
                if c_idx not in self.fired_compressors:
                    first_e = c_entries[0]
                    a_name = type(first_e.binding.static_actions[0]).__name__ if first_e.binding.static_actions else "StaticPrepared"
                    self.events.append(
                        TraceEvent(
                            phase="prepare",
                            domain=plan.spec.sites[first_e.binding.site].component,
                            site=first_e.binding.site,
                            timing="static",
                            compressor=type(comp).__name__,
                            compressor_idx=c_idx,
                            action_kind=a_name,
                            backend="accel",
                            provenance="declared",
                            detail=f"applied_sites={len(c_entries)}",
                        )
                    )
                    self.fired_compressors.add(c_idx)
            elif replays_delta > 0 and any("decode" in e.binding.phases and e.binding.static_actions for e in c_entries):
                if c_idx not in self.fired_compressors:
                    first_e = c_entries[0]
                    self.events.append(
                        TraceEvent(
                            phase="decode",
                            domain="llm",
                            site=first_e.binding.site,
                            timing="graph",
                            compressor=type(comp).__name__,
                            compressor_idx=c_idx,
                            action_kind=type(first_e.binding.static_actions[0]).__name__,
                            backend="accel",
                            provenance="declared",
                            detail=f"compiled_graph_replays={replays_delta}",
                            count=replays_delta,
                        )
                    )
                    self.fired_compressors.add(c_idx)

        warnings: list[TraceWarning] = []
        # 1. COMPRESSOR_NEVER_FIRED (with phase / prepare / missing-modality exemptions):
        if not plan.is_noop:
            for c_idx, comp in enumerate(rt._compressors):
                if c_idx in self.fired_compressors or c_idx in static_comps:
                    continue
                c_entries = [e for e in plan.entries if e.compressor_idx == c_idx]
                if not c_entries:
                    continue
                if not any(bool(set(e.binding.phases) & phases_set) for e in c_entries):
                    continue
                # Exempt when target modality is absent in this request:
                tgt_mod = getattr(comp, "target_modality", None)
                if self.in_modalities_seen:
                    if tgt_mod == "media" and self.in_modalities_seen.issubset({"text", "system", "pad"}):
                        continue
                    if isinstance(tgt_mod, str) and tgt_mod not in ("all", "media", "text") and tgt_mod not in self.in_modalities_seen:
                        continue
                    if isinstance(tgt_mod, (tuple, list, set, frozenset)) and not (set(str(m) for m in tgt_mod) & self.in_modalities_seen):
                        continue
                # Exempt frontend tower compressors when request was text-only:
                if all(plan.spec.components[plan.spec.sites[e.binding.site].component].is_frontend for e in c_entries):
                    if self.in_modalities_seen and self.in_modalities_seen.issubset({"text", "system", "pad"}):
                        continue
                warnings.append(
                    TraceWarning(
                        code="COMPRESSOR_NEVER_FIRED",
                        severity="error",
                        message=f"Compressor {type(comp).__name__} (idx={c_idx}) bound to active phases {sorted(phases_set)} fired 0 times.",
                        site=c_entries[0].binding.site,
                        compressor=type(comp).__name__,
                    )
                )

        # 2. ACTION_NOOP:
        for s_n, c_n, n_tok in self.seen_noop_select:
            warnings.append(
                TraceWarning(
                    code="ACTION_NOOP",
                    severity="warn",
                    message=f"{c_n} at {s_n!r} kept all {n_tok} tokens unchanged despite select target > min_keep.",
                    site=s_n,
                    compressor=c_n,
                )
            )

        # 3. UNEXPECTED_TEXT_DROP:
        for s_n, c_n, t_in, t_out in self.seen_text_drop:
            warnings.append(
                TraceWarning(
                    code="UNEXPECTED_TEXT_DROP",
                    severity="error",
                    message=f"{c_n} at {s_n!r} reduced TEXT tokens {t_in} -> {t_out} without targeting text/all.",
                    site=s_n,
                    compressor=c_n,
                )
            )

        # 4. REF_BACKEND_FALLBACK (only on CUDA when prefer_ref=False on session-scoped op_counts):
        on_cuda = any(p.is_cuda for p in rt._unwrapped.parameters()) if hasattr(rt._unwrapped, "parameters") else False
        if on_cuda and not rt._prefer_ref:
            ops_check = self.session_op_counts or list(rt._stats.get("op_counts", ()))
            for op in ops_check:
                if getattr(op, "backend", "accel") == "ref":
                    warnings.append(
                        TraceWarning(
                            code="REF_BACKEND_FALLBACK",
                            severity="warn",
                            message=f"Operator {op.op_name!r} executed on 'ref' backend on CUDA while prefer_ref=False.",
                        )
                    )
                    break

        # 5. DECODE_GRAPH_MISSED:
        if self.decode_steps > 0:
            if dg_enabled and replays_delta == 0:
                warnings.append(
                    TraceWarning(
                        code="DECODE_GRAPH_MISSED",
                        severity="error",
                        message=f"DecodeGraphRunner was enabled across {self.decode_steps} decode step(s) but recorded 0 replays.",
                    )
                )
            elif rt._decode_graph and not dg_enabled:
                warnings.append(
                    TraceWarning(
                        code="DECODE_GRAPH_MISSED",
                        severity="info",
                        message=f"DecodeGraph disabled under decode_graph={rt._decode_graph!r}: {dg_reason or 'ineligible plan'}.",
                    )
                )

        # 6. MODALITY_COUNTS_DEGRADED:
        for s_n, c_n in self.seen_mod_degraded:
            warnings.append(
                TraceWarning(
                    code="MODALITY_COUNTS_DEGRADED",
                    severity="warn",
                    message=f"{c_n} at {s_n!r} dropped host_modality_counts to None on a multi-modality stream.",
                    site=s_n,
                    compressor=c_n,
                )
            )

        kv_q_layers = tuple(sorted(getattr(plan, "kv_quant_layers", lambda: ())()))
        moe_sync = bool(
            not rt._prefer_ref
            and any(getattr(fs, "is_moe", False) and int(getattr(fs, "num_experts", 0)) > 16 for fs in plan.spec.ffn_schemas)
        )
        eff_stack = {
            "cache_mode": rt._cache_mode,
            "decode_graph_requested": rt._decode_graph,
            "decode_graph_enabled": dg_enabled,
            "fuse_projections": rt._fuse_projections,
            "llm_layout": rt._llm_layout,
            "prefer_ref": rt._prefer_ref,
            "moe_native_sync": moe_sync,
        }
        return ForwardTrace(
            model_type=plan.spec.model_type,
            workload=plan.workload,
            is_noop=plan.is_noop,
            phases=phases_tup,
            events=tuple(self.events),
            warnings=tuple(warnings),
            decode_steps=self.decode_steps,
            decode_graph_replays=replays_delta,
            decode_graph_enabled=dg_enabled,
            decode_graph_fallback_reason=dg_reason,
            binding_notes=getattr(plan, "binding_notes", ()),
            tower_execution_order=plan.tower_execution_order(),
            kv_quant_layers=kv_q_layers,
            effective_stack=eff_stack,
            moe_native_sync=moe_sync,
        )


def explain_runtime_impl(rt: Any) -> str:
    """Render static `ExecutionPlan` summary + dynamic `last_trace()` (if available)."""
    last = getattr(rt, "_last_trace", None)
    if last is not None:
        return last.format_text()
    plan = rt._plan
    dg = getattr(rt, "_decode_graph_runner", None)
    dg_enabled = bool(dg is not None and getattr(dg, "enabled", False))
    dg_reason = getattr(dg, "disable_reason", None) if dg is not None else (
        "decode_graph=False" if rt._decode_graph is False else None
    )
    lines = [
        f"=== OmniSpeed Static Plan ({plan.spec.model_type}, workload={plan.workload}, is_noop={plan.is_noop}) ===",
        f"Stack: cache_mode={rt._cache_mode}, decode_graph={rt._decode_graph} (enabled={dg_enabled}"
        + (f", reason={dg_reason}" if dg_reason else "")
        + f"), fuse_projections={rt._fuse_projections}, llm_layout={rt._llm_layout}, prefer_ref={rt._prefer_ref}",
        f"Touched sites ({len(plan.touched_sites())}): {list(plan.touched_sites())}",
    ]
    if not rt._prefer_ref and any(getattr(fs, "is_moe", False) and int(getattr(fs, "num_experts", 0)) > 16 for fs in plan.spec.ffn_schemas):
        lines.append("MoE dispatch: moe_native_sync=True (sparse hit-expert sync exemption active)")
    t_ord = plan.tower_execution_order()
    if t_ord:
        lines.append(f"Tower order: {' -> '.join(t_ord)}")
    if getattr(plan, "binding_notes", ()):
        lines.append("Plan notes: " + "; ".join(f"{k}: {v}" for k, v in plan.binding_notes))
    lines.append("Tip: run with `omnispeed.apply(..., trace=True)` or `with rt.trace_scope():` to capture per-site forward trace.")
    return "\n".join(lines)


@contextmanager
def trace_scope_impl(rt: Any) -> Iterator[None]:
    """Temporarily enable zero-sync forward tracing and publish an immutable `ForwardTrace` on exit."""
    prev_enabled = bool(getattr(rt, "_trace_enabled", False))
    prev_rec = getattr(rt, "_trace_recorder", None)
    prev_in_scope = bool(getattr(rt, "_trace_in_scope", False))
    rt._trace_enabled = True
    rt._trace_in_scope = True
    rec = TraceRecorder(rt)
    rt._trace_recorder = rec
    try:
        yield
    finally:
        if rt._plan.is_noop:
            rt._last_trace = rec.finalize(None)
        elif rt._trace_recorder is rec:
            rt._last_trace = rec.finalize(rt._active_req)
        rt._trace_enabled = prev_enabled
        rt._trace_in_scope = prev_in_scope
        rt._trace_recorder = prev_rec


__all__ = [
    "ForwardTrace",
    "TraceEvent",
    "TraceRecorder",
    "TraceWarning",
    "explain_runtime_impl",
    "trace_scope_impl",
]
