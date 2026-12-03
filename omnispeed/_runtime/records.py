# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Bounded `ExecutionRecord` ring buffer, `OnlineStatsAccumulator`, and atomic multi-rank JSON shards.

Layer L4 (`omnispeed._runtime.records`): constant-memory online runtime statistics with:
- `(task_name, doc_id, idx, repeats)` Rank Padding sample deduplication (`lmms-eval` multi-GPU);
- Bounded `drain_records()` queue (`maxlen=256`) preventing unbounded memory growth over 100K+ steps;
- Deadlock-free `os.replace` per-rank atomic JSON shard writing & parent numerator/denominator reduction
  (zero `dist.all_gather` / `dist.barrier` during process teardown).
Provenance: Original implementation for OmniSpeed v1.0 (Apache-2.0).
"""

from __future__ import annotations

from collections import deque
from dataclasses import asdict, dataclass
import json
import os
from pathlib import Path
from typing import Any, Hashable, Mapping

from omnispeed.core.state import RequestState
from omnispeed.core.types import OpExecutionCount


@dataclass(frozen=True)
class ExecutionRecord:
    """Compact per-request execution telemetry record (consumed by `profile`, `eval`, & `Uni³Sim`)."""

    request_id: int
    phase: str
    batch_size: int
    raw_input_tokens: int
    final_llm_tokens: int
    logical_clock: int
    layer_kv_lengths: tuple[int, ...]
    op_counts: tuple[dict[str, Any], ...]
    latency_ms: float | None = None
    dedup_key: tuple[Any, ...] | None = None
    is_duplicate_padding: bool = False

    def to_dict(self) -> dict[str, Any]:
        out = asdict(self)
        out["layer_kv_lengths"] = list(self.layer_kv_lengths)
        out["op_counts"] = list(self.op_counts)
        if self.dedup_key is not None:
            out["dedup_key"] = list(self.dedup_key)
        return out


class OnlineStatsAccumulator:
    """Constant-memory numerator/denominator accumulator + bounded `ExecutionRecord` ring buffer."""

    def __init__(self, *, max_records: int = 256) -> None:
        self._max_records = max(1, int(max_records))
        self._records: deque[ExecutionRecord] = deque(maxlen=self._max_records)
        self._seen_sample_keys: set[Hashable] = set()
        self._next_request_id: int = 0
        self.total_requests: int = 0
        self.counted_requests: int = 0
        self.skipped_padding_requests: int = 0
        self.token_in_sum: int = 0
        self.token_out_sum: int = 0
        self.kv_actual_sum: int = 0
        self.kv_full_sum: int = 0
        self.latency_ms_sum: float = 0.0
        self.latency_count: int = 0
        self.op_totals: dict[str, list[int]] = {}

    def reset(self) -> None:
        self._records.clear()
        self._seen_sample_keys.clear()
        self._next_request_id = 0
        self.total_requests = 0
        self.counted_requests = 0
        self.skipped_padding_requests = 0
        self.token_in_sum = 0
        self.token_out_sum = 0
        self.kv_actual_sum = 0
        self.kv_full_sum = 0
        self.latency_ms_sum = 0.0
        self.latency_count = 0
        self.op_totals.clear()

    def check_and_mark_sample_key(self, sample_key: Hashable | None) -> bool:
        """Return `True` if `sample_key` was ALREADY seen on this rank (Rank Padding duplicate)."""
        if sample_key is None:
            return False
        if sample_key in self._seen_sample_keys:
            return True
        self._seen_sample_keys.add(sample_key)
        return False

    def record_request(
        self,
        req_state: RequestState,
        *,
        latency_ms: float | None = None,
        dedup_key: tuple[Any, ...] | None = None,
    ) -> ExecutionRecord:
        req_id = self._next_request_id
        self._next_request_id += 1
        self.total_requests += 1

        is_dup = self.check_and_mark_sample_key(dedup_key)
        lg = req_state.layout_graph
        src_dom = "input_ids" if ("input_ids", 0) in lg._maps else ("llm" if ("llm", 0) in lg._maps else None)
        if src_dom is not None:
            m0 = lg.get_map(src_dom, 0)
            bsz = m0.batch_size
            raw_toks = m0.host_valid_count
        else:
            bsz = 1
            raw_toks = 0

        if "_prefill_llm_in" in req_state.metadata:
            bsz = int(req_state.metadata.get("_prefill_batch_size", bsz))
            llm_in = int(req_state.metadata["_prefill_llm_in"])
            llm_fin = int(req_state.metadata["_prefill_llm_fin"])
        elif ("llm", 0) in lg._maps:
            llm_in = lg.get_map("llm", 0).host_valid_count
            llm_fin = req_state.current_map("llm").host_valid_count
        else:
            llm_in = raw_toks
            llm_fin = raw_toks

        cache = req_state.cache
        clk = int(cache.logical_clock) if cache is not None else 0
        kv_lens = tuple(int(x) for x in cache.layer_lengths_snapshot()) if cache is not None else ()
        op_dicts = tuple(_op_count_to_dict(op) for op in req_state.op_counts)

        rec = ExecutionRecord(
            request_id=req_id,
            phase=req_state.phase,
            batch_size=bsz,
            raw_input_tokens=llm_in,
            final_llm_tokens=llm_fin,
            logical_clock=clk,
            layer_kv_lengths=kv_lens,
            op_counts=op_dicts,
            latency_ms=latency_ms,
            dedup_key=dedup_key,
            is_duplicate_padding=is_dup,
        )
        self._records.append(rec)

        if is_dup:
            self.skipped_padding_requests += 1
            return rec

        self.counted_requests += 1
        self.token_in_sum += int(llm_in)
        self.token_out_sum += int(llm_fin)
        if kv_lens and clk > 0:
            st_types = getattr(req_state.cache, "_layer_state_types", None)
            tok_kv_lens = (
                [kv_lens[i] for i in range(len(kv_lens)) if i >= len(st_types) or st_types[i] == "token_kv_cache"]
                if st_types is not None
                else list(kv_lens)
            )
            if tok_kv_lens:
                self.kv_actual_sum += sum(tok_kv_lens)
                self.kv_full_sum += clk * len(tok_kv_lens)
        if latency_ms is not None and latency_ms >= 0.0:
            self.latency_ms_sum += float(latency_ms)
            self.latency_count += 1
        for op in req_state.op_counts:
            slot = self.op_totals.setdefault(op.op_name, [0, 0, 0, 0])
            slot[0] += 1
            slot[1] += int(op.input_tokens)
            slot[2] += int(op.output_tokens)
            slot[3] += int(op.active_tokens or 0)
        return rec

    def drain_records(self) -> list[ExecutionRecord]:
        """Atomically pop and return all buffered `ExecutionRecord`s."""
        items = list(self._records)
        self._records.clear()
        return items

    def snapshot(self) -> dict[str, Any]:
        """Export serializable numerator/denominator statistics for shard persistence or inspection."""
        tok_ret = (self.token_out_sum / self.token_in_sum) if self.token_in_sum > 0 else 1.0
        kv_ret = (self.kv_actual_sum / self.kv_full_sum) if self.kv_full_sum > 0 else 1.0
        mean_lat = (self.latency_ms_sum / self.latency_count) if self.latency_count > 0 else None
        return {
            "schema_version": 1,
            "total_requests": self.total_requests,
            "counted_requests": self.counted_requests,
            "skipped_padding_requests": self.skipped_padding_requests,
            "token_in_sum": self.token_in_sum,
            "token_out_sum": self.token_out_sum,
            "effective_token_retention": tok_ret,
            "kv_actual_sum": self.kv_actual_sum,
            "kv_full_sum": self.kv_full_sum,
            "effective_kv_retention": kv_ret,
            "latency_ms_sum": self.latency_ms_sum,
            "latency_count": self.latency_count,
            "mean_latency_ms": mean_lat,
            "op_totals": {
                k: {
                    "calls": v[0],
                    "in_tokens": v[1],
                    "out_tokens": v[2],
                    "active_equiv_tokens": v[3],
                }
                for k, v in sorted(self.op_totals.items())
            },
        }


def _op_count_to_dict(op: OpExecutionCount) -> dict[str, Any]:
    return {
        "op_name": op.op_name,
        "backend": op.backend,
        "path": op.backend,
        "in_tokens": int(op.input_tokens),
        "out_tokens": int(op.output_tokens),
        "active_equiv_tokens": int(op.active_tokens) if op.active_tokens is not None else None,
    }


def write_stats_shard_atomic(
    stats_dir: str | os.PathLike[str],
    rank: int | None = None,
    payload: Mapping[str, Any] | None = None,
) -> Path:
    """Atomically write per-rank JSON telemetry shard via `os.replace` (zero NCCL synchronization)."""
    eff_rank = int(os.environ.get("RANK", "0")) if rank is None else int(rank)
    out_dir = Path(stats_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    final_path = out_dir / f"rank_{eff_rank:04d}.json"
    tmp_path = out_dir / f".rank_{eff_rank:04d}.{os.getpid()}.tmp"
    body = dict(payload or {})
    body["rank"] = eff_rank
    body["pid"] = os.getpid()
    tmp_path.write_text(json.dumps(body, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp_path, final_path)
    return final_path


def merge_stats_shards(
    stats_dir: str | os.PathLike[str],
    output_path: str | os.PathLike[str] | None = None,
) -> dict[str, Any]:
    """Reduce all `rank_*.json` shards by exact numerator/denominator summation."""
    in_dir = Path(stats_dir)
    shard_files = sorted(in_dir.glob("rank_*.json"))
    tot_req = 0
    cnt_req = 0
    skip_req = 0
    tok_in = 0
    tok_out = 0
    kv_act = 0
    kv_full = 0
    lat_sum = 0.0
    lat_cnt = 0
    op_merged: dict[str, dict[str, int]] = {}
    ranks_seen: list[int] = []

    for sf in shard_files:
        data = json.loads(sf.read_text(encoding="utf-8"))
        ranks_seen.append(int(data.get("rank", len(ranks_seen))))
        tot_req += int(data.get("total_requests", 0))
        cnt_req += int(data.get("counted_requests", 0))
        skip_req += int(data.get("skipped_padding_requests", 0))
        tok_in += int(data.get("token_in_sum", 0))
        tok_out += int(data.get("token_out_sum", 0))
        kv_act += int(data.get("kv_actual_sum", 0))
        kv_full += int(data.get("kv_full_sum", 0))
        lat_sum += float(data.get("latency_ms_sum", 0.0))
        lat_cnt += int(data.get("latency_count", 0))
        for op_name, vals in (data.get("op_totals") or {}).items():
            dst = op_merged.setdefault(
                op_name,
                {"calls": 0, "in_tokens": 0, "out_tokens": 0, "active_equiv_tokens": 0},
            )
            dst["calls"] += int(vals.get("calls", 0))
            dst["in_tokens"] += int(vals.get("in_tokens", 0))
            dst["out_tokens"] += int(vals.get("out_tokens", 0))
            dst["active_equiv_tokens"] += int(vals.get("active_equiv_tokens", 0))

    summary: dict[str, Any] = {
        "schema_version": 1,
        "num_shards": len(shard_files),
        "ranks": sorted(ranks_seen),
        "total_requests": tot_req,
        "counted_requests": cnt_req,
        "skipped_padding_requests": skip_req,
        "token_in_sum": tok_in,
        "token_out_sum": tok_out,
        "effective_token_retention": (tok_out / tok_in) if tok_in > 0 else 1.0,
        "kv_actual_sum": kv_act,
        "kv_full_sum": kv_full,
        "effective_kv_retention": (kv_act / kv_full) if kv_full > 0 else 1.0,
        "latency_ms_sum": lat_sum,
        "latency_count": lat_cnt,
        "mean_latency_ms": (lat_sum / lat_cnt) if lat_cnt > 0 else None,
        "op_totals": dict(sorted(op_merged.items())),
    }
    if output_path is not None:
        out_p = Path(output_path)
    else:
        out_p = in_dir / "summary.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    tmp_out = out_p.parent / f".{out_p.name}.{os.getpid()}.tmp"
    tmp_out.write_text(json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8")
    os.replace(tmp_out, out_p)
    return summary


__all__ = [
    "ExecutionRecord",
    "OnlineStatsAccumulator",
    "merge_stats_shards",
    "write_stats_shard_atomic",
]
