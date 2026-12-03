# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""CPU contract suite for ForwardTrace, Single-Source FLOPs, 3-Tier Profile, & Logging/Reporters."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import types
from typing import Any

import pytest
import torch

import omnispeed
from omnispeed._runtime.profile import to_profile_spec
from omnispeed.backbones.tiny_llm import TinyLLM, TinyLLMConfig
from omnispeed.cli._preflight import BACKEND_PRESETS, CLIPreflightError, PROFILE_PRESETS
from omnispeed.cli._profile import format_profile_markdown, run_profile_command
from omnispeed.cli.main import main as cli_main
from omnispeed.compressors.prune.attn_pruners import FastVPruner, SnapKVPruner
from omnispeed.compressors.quant.weight_quant import WeightQuantCompressor
from omnispeed.compressors.replace.low_rank_ffn import LowRankFFNReplace
from omnispeed.compressors.skip.block_drop import BlockDropSkip
from omnispeed.compressors.skip.mwop import MWOPCompressor
from omnispeed.core import (
    Compressor,
    INFER_ALL,
    PREFILL_ONLY,
    Region,
    SiteBinding,
    SiteContext,
    Skip,
    TokenPrune,
)
from omnispeed._runtime.flop_ops import expected_hit_experts, kv_quant_bytes_per_elem
from omnispeed.core.layout import Modality
from omnispeed.core.logging import configure_cli_logging, get_logger
from omnispeed.core.types import ConfigValidationError
from omnispeed.integrations.ms_swift import OmniSpeedTrainerCallback
from omnispeed.integrations.reporters import ExperimentReporter, parse_report_to


def _make_tiny(*, moe: bool = False) -> TinyLLM:
    torch.manual_seed(0)
    if moe:
        cfg = TinyLLMConfig(
            vocab_size=64, hidden_size=64, intermediate_size=128,
            num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
            num_experts=4, num_experts_per_tok=2, moe_intermediate_size=64,
            mlp_only_layers=(0,), shared_expert_intermediate_size=32,
        )
    else:
        cfg = TinyLLMConfig(
            vocab_size=64, hidden_size=64, intermediate_size=128,
            num_hidden_layers=4, num_attention_heads=4, num_key_value_heads=2,
        )
    return TinyLLM(cfg).eval()


def _mm_ids(bsz: int = 1, n_vis: int = 8, n_txt: int = 8) -> tuple[torch.Tensor, torch.Tensor]:
    vis = torch.full((bsz, n_vis), 50, dtype=torch.long)
    txt = torch.arange(1, n_txt + 1, dtype=torch.long).unsqueeze(0).expand(bsz, -1)
    ids = torch.cat([vis, txt], dim=1)
    mod = torch.cat(
        [
            torch.full((bsz, n_vis), int(Modality.VISION), dtype=torch.int8),
            torch.full((bsz, n_txt), int(Modality.TEXT), dtype=torch.int8),
        ],
        dim=1,
    )
    return ids, mod


# ---------------------------------------------------------------------------
# 1. ForwardTrace zero-overhead, session aggregation, isolation & health checks
# ---------------------------------------------------------------------------


def test_trace_default_off_zero_allocation_and_explain_static() -> None:
    mdl = _make_tiny()
    ids, _ = _mm_ids()
    with omnispeed.apply(mdl, [FastVPruner(prune_layer=1, keep_ratio=0.5, target_modality="all")]) as rt:
        assert rt.last_trace() is None
        _ = mdl(ids)
        assert rt.last_trace() is None
        txt = rt.explain()
        assert "Static Plan" in txt
        assert "llm.layer.1.block" in txt


def test_trace_generate_session_and_auxiliary_scope_isolation() -> None:
    mdl = _make_tiny()
    ids, _ = _mm_ids()
    with omnispeed.apply(mdl, [FastVPruner(prune_layer=1, keep_ratio=0.5, target_modality="all")], trace=True) as rt:
        pkv = rt.create_cache(raw_q_len=16, max_new_tokens=4)
        rt.begin_generation_session()
        try:
            out_p = mdl(ids, past_key_values=pkv, use_cache=True)
            with rt.auxiliary_scope(hooks="suspend"):
                _ = mdl(ids[:, :4])
            nxt = out_p.logits[:, -1:, :].argmax(dim=-1)
            for _ in range(2):
                nxt = mdl(nxt, past_key_values=pkv, use_cache=True).logits[:, -1:, :].argmax(dim=-1)
        finally:
            rt.end_generation_session(pkv)

        tr = rt.last_trace()
        assert tr is not None
        assert tr.phases == ("prefill", "decode")
        assert tr.decode_steps == 2
        assert len(tr.events) == 1
        assert tr.events[0].in_tokens == 16 and tr.events[0].out_tokens < 16
        tr.assert_healthy()
        assert "ForwardTrace" in rt.explain()


def test_trace_zero_false_positive_matrix_six_compressors_and_moe() -> None:
    ids, _ = _mm_ids(n_vis=8, n_txt=8)
    dense_recipes = [
        [BlockDropSkip(site="llm.layer.2.block", token_scope="all", kv_mode="drop")],
        [FastVPruner(prune_layer=1, keep_ratio=0.5, target_modality="all")],
        [SnapKVPruner(max_capacity_prompt=8, window_size=4, min_keep=4)],
        [MWOPCompressor(ffn_vision={1: (0, 1, 2, 3)})],
        [LowRankFFNReplace(layers=(1,), rank=16)],
        [WeightQuantCompressor(layers=(1,), group_size=32)],
    ]
    for rec in dense_recipes:
        mdl = _make_tiny()
        with omnispeed.apply(mdl, rec, trace=True) as rt:
            pkv = rt.create_cache(raw_q_len=16, max_new_tokens=3)
            rt.begin_generation_session()
            try:
                out = mdl(ids, past_key_values=pkv, use_cache=True)
                nxt = out.logits[:, -1:, :].argmax(dim=-1)
                _ = mdl(nxt, past_key_values=pkv, use_cache=True)
            finally:
                rt.end_generation_session(pkv)
            tr = rt.last_trace()
            assert tr is not None
            tr.assert_healthy()

    # MoE compressor zero-false-positive:
    class _MoESkip(Compressor):
        def bindings(self, spec: Any) -> list[SiteBinding]:
            return [
                SiteBinding(
                    site="llm.layer.1.ffn",
                    timing="pre",
                    phases=INFER_ALL,
                    static_actions=(Skip(Region(target="ffn", token_scope="all", experts=(0,))),),
                )
            ]

    mdl_moe = _make_tiny(moe=True)
    with omnispeed.apply(mdl_moe, [_MoESkip()], trace=True) as rt_m:
        _ = mdl_moe(ids)
        tr_m = rt_m.last_trace()
        assert tr_m is not None
        tr_m.assert_healthy()


def test_trace_positive_health_check_triggers() -> None:
    ids, _ = _mm_ids(n_vis=8, n_txt=8)

    # 1. COMPRESSOR_NEVER_FIRED:
    class _SilentPruner(Compressor):
        def bindings(self, spec: Any) -> list[SiteBinding]:
            return [SiteBinding(site="llm.layer.1.block", timing="post", phases=PREFILL_ONLY)]

        def on_post_site(self, ctx: SiteContext) -> Any:
            del ctx
            return None

    mdl1 = _make_tiny()
    with omnispeed.apply(mdl1, [_SilentPruner()], trace=True) as rt1:
        _ = mdl1(ids)
        tr1 = rt1.last_trace()
        assert tr1 is not None and not tr1.is_healthy
        assert any(w.code == "COMPRESSOR_NEVER_FIRED" and w.severity == "error" for w in tr1.warnings)
        with pytest.raises(AssertionError, match="COMPRESSOR_NEVER_FIRED"):
            tr1.assert_healthy()

    # 2. UNEXPECTED_TEXT_DROP:
    class _BadTextDrop(Compressor):
        target_modality = "vision"

        def bindings(self, spec: Any) -> list[SiteBinding]:
            return [SiteBinding(site="llm.layer.1.block", timing="post", phases=PREFILL_ONLY)]

        def on_post_site(self, ctx: SiteContext) -> Any:
            keep = torch.arange(0, ctx.modality_map.num_tokens - 4, device=ctx.hidden.device, dtype=torch.long)
            return TokenPrune.select(keep, modality_counts={Modality.TEXT: ctx.modality_map.num_tokens - 4})

    mdl2 = _make_tiny()
    with omnispeed.apply(mdl2, [_BadTextDrop()], trace=True) as rt2:
        _ = mdl2(ids)
        tr2 = rt2.last_trace()
        assert tr2 is not None and any(w.code == "UNEXPECTED_TEXT_DROP" and w.severity == "error" for w in tr2.warnings)

    # 3. ACTION_NOOP + MODALITY_COUNTS_DEGRADED (multi-modality stream):
    class _NoopSelect(Compressor):
        target_modality = "all"
        min_keep = 1

        def bindings(self, spec: Any) -> list[SiteBinding]:
            return [SiteBinding(site="llm.layer.1.block", timing="post", phases=PREFILL_ONLY)]

        def on_post_site(self, ctx: SiteContext) -> Any:
            keep = torch.arange(0, ctx.modality_map.num_tokens, device=ctx.hidden.device, dtype=torch.long)
            return TokenPrune.select(keep)

    mdl3 = _make_tiny()
    with omnispeed.apply(mdl3, [_NoopSelect()], trace=True) as rt3:
        _ = mdl3(ids)
        tr3 = rt3.last_trace()
        assert tr3 is not None
        assert any(w.code == "ACTION_NOOP" and w.severity == "warn" for w in tr3.warnings)
        with pytest.raises(AssertionError):
            tr3.assert_healthy(strict_warn=True)

    # 4. MODALITY_COUNTS_DEGRADED (multi-modality stream drops host_modality_counts to None):
    from dataclasses import replace as dc_replace
    from omnispeed._runtime.trace import TraceRecorder

    mdl4 = _make_tiny()
    with omnispeed.apply(mdl4, [_NoopSelect()], trace=True) as rt4:
        rec4 = TraceRecorder(rt4)
        base_m = omnispeed.ModalityMap.for_text_only(domain="llm", version=0, batch_size=1, seq_len=16, device=torch.device("cpu"))
        in_mm = dc_replace(base_m, host_modality_counts={Modality.VISION: 8, Modality.TEXT: 8})
        out_mm = dc_replace(base_m, host_modality_counts=None, host_valid_count=14)
        rec4.record_action(
            phase="prefill", domain="llm", site="llm.layer.1.block", timing="post",
            compressor_idx=0, compressor=_NoopSelect(),
            action=TokenPrune.select(torch.arange(14)), in_map=in_mm, out_map=out_mm,
        )
        tr4 = rec4.finalize(None)
        assert any(w.code == "MODALITY_COUNTS_DEGRADED" and w.severity == "warn" for w in tr4.warnings)


# ---------------------------------------------------------------------------
# 2. Single-source FLOPs + parity with to_profile_spec + frontend + MoE/KV4
# ---------------------------------------------------------------------------


def test_estimate_flops_parity_frontend_and_moe() -> None:
    mdl = _make_tiny()
    plan = omnispeed.bind(mdl, [FastVPruner(prune_layer=1, keep_ratio=0.5)])
    rep = omnispeed.estimate_flops(plan, seq_len=128, max_new_tokens=16, batch_size=2, dtype_bytes=2)
    pspec = to_profile_spec(plan, mdl.config.to_dict(), seq_len=128, max_new_tokens=16, batch_size=2, dtype="bf16")
    expected_tflops = sum(int(o["flops"]) * max(1, int(o.get("call_count", 1))) for o in pspec["ops"]) / 1e12
    expected_gb = sum(int(o["bytes_io"]) * max(1, int(o.get("call_count", 1))) for o in pspec["ops"]) / 1e9
    assert abs(rep.total_tflops - expected_tflops) < 1e-9
    assert abs(rep.total_hbm_gb - expected_gb) < 1e-9
    assert rep.flops_reduction_ratio > 0.0
    assert "Theoretical FLOPs" in rep.format_markdown()

    # Frontend declarative coverage on Qwen2.5-VL config dict (no model weights needed):
    qwen_cfg = {
        "model_type": "qwen2_5_vl",
        "text_config": {
            "num_hidden_layers": 4, "hidden_size": 256, "intermediate_size": 512,
            "num_attention_heads": 4, "num_key_value_heads": 2, "vocab_size": 1024,
        },
        "vision_config": {
            "depth": 4, "hidden_size": 128, "intermediate_size": 256,
            "num_heads": 4, "spatial_merge_size": 2, "fullatt_block_indexes": [1, 3],
        },
    }
    q_rep = omnispeed.estimate_flops(qwen_cfg, [], seq_len=512, max_new_tokens=16, vision_tokens=256)
    assert q_rep.completeness == "full"
    assert "vision" in q_rep.by_component and "projector" in q_rep.by_component
    assert q_rep.by_component["vision"]["tflops"] > 0.0

    # MoE expectation & KV4 bytes_per_elem formulas:
    assert abs(expected_hit_experts(8, 2, 1) - 2.0) < 1e-9
    assert 2.0 < expected_hit_experts(8, 2, 4) < 8.0
    assert abs(kv_quant_bytes_per_elem(4, 32, 2) - 0.625) < 1e-9

    # Reject passing both trace and seq_len:
    with pytest.raises(ConfigValidationError):
        omnispeed.estimate_flops(plan, trace=object(), seq_len=64)


# ---------------------------------------------------------------------------
# 3. 3-tier fair profile & PROFILE_PRESETS isolation
# ---------------------------------------------------------------------------


def test_profile_presets_isolation_and_tiny_compare_sweep(tmp_path: Path) -> None:
    assert set(BACKEND_PRESETS) == {"native", "ref", "eager", "full", "simulated"}
    assert "baseline" in PROFILE_PRESETS and PROFILE_PRESETS["baseline"]["force_empty_recipe"] is True

    mdl_dir = tmp_path / "tiny_model"
    mdl_dir.mkdir()
    (mdl_dir / "config.json").write_text(
        json.dumps(
            {
                "model_type": "tiny_llm", "vocab_size": 64, "hidden_size": 64,
                "intermediate_size": 128, "num_hidden_layers": 4,
                "num_attention_heads": 4, "num_key_value_heads": 2,
            }
        ),
        encoding="utf-8",
    )
    rec_file = tmp_path / "fastv.json"
    rec_file.write_text(json.dumps([{"method": "block_drop", "site": "llm.layer.2.block", "token_scope": "all", "kv_mode": "drop"}]), encoding="utf-8")

    # --simulate + --compare rejected cleanly:
    with pytest.raises(CLIPreflightError, match="--simulate"):
        run_profile_command(model=str(mdl_dir), recipe=str(rec_file), simulate=True, compare="native,full")

    # TinyLLM rejects multimodal flags:
    with pytest.raises(CLIPreflightError, match="TinyLLM"):
        run_profile_command(model=str(mdl_dir), recipe=str(rec_file), preset="full", device="cpu", num_images=1)

    # Full 3-tier compare with --seq_lens sweep + --explain + --trace_dir:
    t_dir = tmp_path / "traces"
    rep = run_profile_command(
        model=str(mdl_dir),
        recipe=str(rec_file),
        compare="native,baseline,full",
        device="cpu",
        seq_lens="16,24",
        max_new_tokens=3,
        warmup=0,
        iters=1,
        explain=True,
        trace_dir=str(t_dir),
    )
    assert rep["command"] == "profile_compare"
    assert set(rep["results"]) == {"native", "baseline", "full"}
    # Deterministic input digest matches across all 3 tiers:
    digests = {rep["results"][p]["input_digest"] for p in ("native", "baseline", "full")}
    assert len(digests) == 1
    assert len(rep["results"]["full"]["sweep"]) == 2
    assert "explain" in rep["results"]["full"]
    assert "flops_report" in rep["results"]["full"]
    assert (t_dir / "full_s24_trace.json").is_file()
    assert (t_dir / "baseline_s24_trace.json").is_file()
    md = format_profile_markdown(rep)
    assert "| `baseline` |" in md and "| `full` |" in md


# ---------------------------------------------------------------------------
# 4. Cold-path logging & --report_to (none / local / wandb,swanlab / TrainerCallback)
# ---------------------------------------------------------------------------


def test_cold_logging_and_multi_backend_reporters(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assert parse_report_to("none") == ()
    assert parse_report_to("local") == ("local",)
    assert parse_report_to("wandb,swanlab") == ("wandb", "swanlab")
    assert parse_report_to("all") == ("wandb", "swanlab")
    with pytest.raises(ValueError, match="Unsupported report_to"):
        parse_report_to("tensorboard_invalid")

    # Cold stdlib logging:
    lg = get_logger("test_m46")
    configure_cli_logging("INFO")
    lg.info("cold message")

    # --report_to none creates ZERO files:
    none_dir = tmp_path / "should_not_exist"
    with ExperimentReporter(report_to="none", log_dir=str(none_dir)) as r_none:
        r_none.log_config({"a": 1})
        r_none.log_metrics({"x": 1.0}, step=0)
    assert not none_dir.exists()

    # --report_to local writes JSONL:
    loc_dir = tmp_path / "local_logs"
    with ExperimentReporter(report_to="local", run_name="unit", log_dir=str(loc_dir)) as r_loc:
        r_loc.log_config({"model": "tiny"})
        r_loc.log_metrics({"prefill_ms": 1.23}, step=1)
    jsonl_files = list(loc_dir.glob("*.jsonl"))
    assert len(jsonl_files) == 1
    lines = [json.loads(ln) for ln in jsonl_files[0].read_text(encoding="utf-8").splitlines()]
    assert lines[0]["event"] == "config" and lines[1]["metrics"]["prefill_ms"] == 1.23

    # Dual wandb,swanlab fan-out via mocked modules:
    wb_calls: dict[str, list[Any]] = {"init": [], "config": [], "log": [], "finish": []}
    sl_calls: dict[str, list[Any]] = {"init": [], "config": [], "log": [], "finish": []}

    class _MockCfg:
        def __init__(self, sink: list[Any]) -> None:
            self._sink = sink

        def update(self, data: Any, **_kw: Any) -> None:
            self._sink.append(dict(data))

    class _MockRun:
        def __init__(self, calls: dict[str, list[Any]]) -> None:
            self._calls = calls
            self.config = _MockCfg(calls["config"])
            self.summary: dict[str, Any] = {}

        def log(self, d: Any, step: Any = None) -> None:
            self._calls["log"].append((dict(d), step))

        def finish(self) -> None:
            self._calls["finish"].append(True)

    fake_wb = types.ModuleType("wandb")
    fake_wb.run = None  # type: ignore[attr-defined]
    fake_wb.config = _MockCfg(wb_calls["config"])  # type: ignore[attr-defined]

    def _wb_init(**kw: Any) -> Any:
        wb_calls["init"].append(kw)
        fake_wb.run = _MockRun(wb_calls)  # type: ignore[attr-defined]
        return fake_wb.run

    fake_wb.init = _wb_init  # type: ignore[attr-defined]

    fake_sl = types.ModuleType("swanlab")
    _sl_active: list[Any] = [None]
    fake_sl.config = _MockCfg(sl_calls["config"])  # type: ignore[attr-defined]
    fake_sl.get_run = lambda: _sl_active[0]  # type: ignore[attr-defined]

    def _sl_init(**kw: Any) -> Any:
        sl_calls["init"].append(kw)
        _sl_active[0] = _MockRun(sl_calls)
        return _sl_active[0]

    fake_sl.init = _sl_init  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "wandb", fake_wb)
    monkeypatch.setitem(sys.modules, "swanlab", fake_sl)

    with ExperimentReporter(report_to="wandb,swanlab", project="omni-test", run_name="dual") as r_dual:
        r_dual.log_config({"lr": 1e-4})
        r_dual.log_metrics({"loss": 0.42}, step=5)
    assert len(wb_calls["init"]) == 1 and len(sl_calls["init"]) == 1
    assert wb_calls["log"] == [({"loss": 0.42}, 5)]
    assert sl_calls["log"] == [({"loss": 0.42}, 5)]
    assert len(wb_calls["finish"]) == 1 and len(sl_calls["finish"]) == 1

    # TrainerCallback attaches config to active runs & injects zero-sync metrics in on_log:
    mdl = _make_tiny()
    with omnispeed.apply(mdl, [BlockDropSkip(site="llm.layer.1.block", token_scope="all", kv_mode="drop")]) as rt:
        cb = OmniSpeedTrainerCallback(rt, report_to="local", log_dir=str(tmp_path / "cb_logs"))
        cb.on_train_begin(args=None, state=None, control="ctrl")
        logs_d: dict[str, Any] = {"loss": 1.5}
        cb.on_log(args=None, state=types.SimpleNamespace(global_step=3), control="ctrl", logs=logs_d)
        cb.on_train_end(args=None, state=None, control="ctrl")
        assert "omnispeed/token_keep_ratio" in logs_d
        assert "omnispeed/kv_keep_ratio" in logs_d
        assert len(wb_calls["config"]) >= 2 and len(sl_calls["config"]) >= 2

    # Non-zero rank is a strict no-op:
    monkeypatch.setenv("RANK", "1")
    r_rank1_dir = tmp_path / "rank1_logs"
    with ExperimentReporter(report_to="local", log_dir=str(r_rank1_dir)) as r_r1:
        r_r1.log_metrics({"loss": 1.0}, step=0)
    assert not r_rank1_dir.exists()
    monkeypatch.delenv("RANK", raising=False)

    # CLI train --dry_run forwards --report_to properly:
    mdl_dir = tmp_path / "cli_tiny"
    mdl_dir.mkdir()
    (mdl_dir / "config.json").write_text(
        json.dumps({"model_type": "tiny_llm", "vocab_size": 64, "hidden_size": 64, "intermediate_size": 128, "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2}),
        encoding="utf-8",
    )
    rc = cli_main(["train", "--model", str(mdl_dir), "--report_to", "wandb,swanlab", "--dry_run"])
    assert rc == 0

    # OMNISPEED_REPORT_TO env var is honored when CLI --report_to is omitted (default None):
    monkeypatch.setenv("OMNISPEED_REPORT_TO", "local")
    from omnispeed.cli._launch import run_train_command

    train_env_res = run_train_command(model=str(mdl_dir), recipe=None, report_to=None, dry_run=True)
    assert train_env_res["report_to"] == ["local"]
    monkeypatch.delenv("OMNISPEED_REPORT_TO", raising=False)

    # Single-backend runtime exception isolation: failing wandb does NOT block swanlab or local!
    class _BrokenWandbRun:
        config = types.SimpleNamespace(update=lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("net down")))

        def log(self, *a: Any, **kw: Any) -> None:
            raise RuntimeError("net down")

        def finish(self) -> None:
            raise RuntimeError("net down")

    monkeypatch.setitem(sys.modules, "wandb", types.SimpleNamespace(init=lambda **kw: _BrokenWandbRun()))
    iso_dir = tmp_path / "iso_logs"
    with ExperimentReporter(report_to="local,wandb,swanlab", log_dir=str(iso_dir)) as iso_r:
        iso_r.log_config({"k": 1})
        iso_r.log_metrics({"loss": 0.25}, step=1)
        iso_r.log_flops({"total_tflops": 1.2, "flops_reduction_ratio": 0.3})
    assert (iso_dir / "metrics.jsonl").is_file()
    assert any(m == {"loss": 0.25} for m, _ in sl_calls["log"])
