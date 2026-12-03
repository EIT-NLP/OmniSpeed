# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""CPU & subprocess contract suite for `to_profile_spec`, 3-way attribution, and isolated `Uni³Sim` bridge."""

from __future__ import annotations

import importlib.util
import json
import os
from pathlib import Path
import sys
from typing import Any

import pytest

import omnispeed
from omnispeed._runtime.profile import diagnose_no_speedup_attribution, to_profile_spec
from omnispeed.cli.main import main as cli_main
from omnispeed.compressors import BlockDropSkip, LowRankFFNReplace, MWOPCompressor, TokenSelectPruner, WeightQuantCompressor
from omnispeed.core.types import BackendCapabilityError
from omnispeed.integrations.uni3sim import (
    Uni3SimSession,
    resolve_uni3sim_root,
    run_uni3sim_profile,
    validate_uni3sim_installation,
)


def _load_check_source_ast() -> Any:
    script_p = Path(__file__).resolve().parents[1] / "scripts" / "check_public.py"
    spec = importlib.util.spec_from_file_location("_check_public_mod", script_p)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.check_source_ast


def _qwen25_vl_3b_cfg() -> dict[str, Any]:
    return {
        "model_type": "qwen2_5_vl",
        "architectures": ["Qwen2_5_VLForConditionalGeneration"],
        "hidden_size": 2048,
        "intermediate_size": 11008,
        "num_hidden_layers": 4,
        "num_attention_heads": 16,
        "num_key_value_heads": 2,
        "vocab_size": 151936,
        "vision_config": {"depth": 4, "hidden_size": 1280, "num_heads": 16, "spatial_merge_size": 2},
    }


def _qwen35_hybrid_cfg() -> dict[str, Any]:
    return {
        "model_type": "qwen3_5",
        "architectures": ["Qwen3_5ForConditionalGeneration"],
        "text_config": {
            "hidden_size": 2048,
            "intermediate_size": 6144,
            "num_hidden_layers": 4,
            "num_attention_heads": 16,
            "num_key_value_heads": 2,
            "head_dim": 128,
            "vocab_size": 151936,
            "layer_types": ["linear_attention", "linear_attention", "linear_attention", "full_attention"],
            "linear_conv_kernel_dim": 4,
            "linear_key_head_dim": 128,
            "linear_value_head_dim": 128,
            "linear_num_key_heads": 16,
            "linear_num_value_heads": 16,
        },
    }


def test_uni3sim_ast_isolation_and_missing_root_zero_impact(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """`check_public` blocks `src` imports in host modules, and missing `uni3sim` never affects non-simulated CLI."""
    check_source_ast = _load_check_source_ast()
    errs_bad = check_source_ast(
        "omnispeed/integrations/uni3sim.py",
        ("integrations", "uni3sim.py"),
        "from src.kernel.hardware_spec import HWSpec\n",
    )
    assert any("forbidden `src`" in e for e in errs_bad)

    errs_worker = check_source_ast(
        "omnispeed/integrations/_uni3sim_worker.py",
        ("integrations", "_uni3sim_worker.py"),
        "def f():\n    from src.kernel.hardware_spec import HWSpec\n    return HWSpec\n",
    )
    assert errs_worker == []

    # Point `OMNISPEED_UNI3SIM_ROOT` to an uninitialized directory:
    missing_dir = tmp_path / "missing_uni3sim"
    monkeypatch.setenv("OMNISPEED_UNI3SIM_ROOT", str(missing_dir))

    # Non-simulated CLI commands (`train`, `eval`, `profile`, `analyze`) remain 100% unaffected:
    m_dir = tmp_path / "qwen_cfg_dir"
    m_dir.mkdir()
    (m_dir / "config.json").write_text(json.dumps(_qwen25_vl_3b_cfg()), encoding="utf-8")
    assert cli_main(["profile", "--model", str(m_dir), "--preset", "full", "--dry_run"]) == 0
    assert cli_main(["train", "--model", str(m_dir), "--dry_run"]) == 0

    # Requesting `validate_uni3sim_installation` / `--simulate` gives clear submodule instructions:
    with pytest.raises(BackendCapabilityError, match="git submodule update --init"):
        validate_uni3sim_installation(hardware="nvidia_a800")
    assert cli_main(["profile", "--model", str(m_dir), "--simulate"]) == 2

    # Unpulled Git LFS pointer detection & missing `lru_sim.so` build instruction check:
    fake_u = tmp_path / "fake_uni3sim"
    (fake_u / "src" / "kernel").mkdir(parents=True)
    (fake_u / "src" / "kernel" / "hardware_spec.py").write_text("# stub\n", encoding="utf-8")
    (fake_u / "configs" / "hardware").mkdir(parents=True)
    lfs_yaml = fake_u / "configs" / "hardware" / "nvidia_a800.yaml"
    lfs_yaml.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:00\nsize 123\n", encoding="utf-8")
    with pytest.raises(BackendCapabilityError, match="lfs pull"):
        validate_uni3sim_installation(fake_u, hardware="nvidia_a800", require_lru_so=True)

    lfs_yaml.write_text("hardware_id: nvidia_a800\n", encoding="utf-8")
    with pytest.raises(BackendCapabilityError, match="lru_sim.so"):
        validate_uni3sim_installation(fake_u, hardware="nvidia_a800", require_lru_so=True)


def test_to_profile_spec_and_three_way_no_speedup_attribution() -> None:
    """`to_profile_spec` lowers structural/dynamic recipes cleanly, and 3-way attribution diagnoses all 3 causes."""
    cfg = _qwen25_vl_3b_cfg()
    recipe = [
        TokenSelectPruner(site="llm.layer.0.block", keep_ratio=0.5, phases=("prefill",)),
        LowRankFFNReplace(rank=512, site="llm.layer.1.ffn"),
        MWOPCompressor(ffn_vision={2: list(range(2048))}, phases=("prefill", "decode")),
        BlockDropSkip(site="llm.layer.3.block", token_scope="all", phases=("prefill", "decode")),
        WeightQuantCompressor(layers=(0, 2), scheme="rtn_int4_g128"),
    ]
    plan = omnispeed.bind(cfg, recipe)
    pspec = to_profile_spec(plan, cfg, seq_len=256, max_new_tokens=8)
    assert pspec["num_layers"] == 4
    assert pspec["effective_token_retention"] < 0.75
    assert pspec["kv_bytes_per_request_compressed"] < pspec["kv_bytes_per_request_baseline"]
    cats = {op["category"] for op in pspec["ops"]}
    assert {"w4g128_gemm", "gemm", "flash_attn", "rmsnorm", "rope", "swiglu", "gather_scatter"} <= cats
    # Layer 3 was whole-block skipped -> zero ops emitted for layer_idx == 3:
    assert all(op["layer_idx"] != 3 for op in pspec["ops"])

    # `WeightQuantCompressor(layers=None, projections=('q_proj',))` quantizes ONLY `q_proj` across all layers:
    plan_q_only = omnispeed.bind(cfg, [WeightQuantCompressor(layers=None, projections=("q_proj",), scheme="rtn_int4_g128")])
    pspec_q_only = to_profile_spec(plan_q_only, cfg, seq_len=128, max_new_tokens=4)
    w4_ops = [op for op in pspec_q_only["ops"] if op["category"] == "w4g128_gemm"]
    assert len(w4_ops) == 4 * 2 and all(op["op_id"].endswith(".q_proj") for op in w4_ops)

    # `C-17`: Phase-specific `MWOP(phases=('decode',))` & `LowRankFFN(factor_mode='shared_in')` reflect exact phase/factor dims:
    plan_ph = omnispeed.bind(
        cfg,
        [
            MWOPCompressor(ffn_all={0: list(range(5504))}, phases=("decode",), permute_channels="never"),
            LowRankFFNReplace(rank=256, factor_mode="shared_in", site="llm.layer.1.ffn"),
        ],
    )
    pspec_ph = to_profile_spec(plan_ph, cfg, seq_len=128, max_new_tokens=4, fuse_projections=False)
    op_by_id = {op["op_id"]: op for op in pspec_ph["ops"]}
    assert op_by_id["L0.prefill.gate_proj"]["shape"]["n"] == 11008
    assert op_by_id["L0.decode.gate_proj"]["shape"]["n"] == 5504
    assert op_by_id["L1.prefill.lr_gu_v"]["shape"]["n"] == 256

    # 3-way no-speedup attribution verification across all 3 canonical root causes:
    base = {"total_ms": 100.0, "prefill_ms": 40.0, "decode_ms": 60.0}
    c_work = {
        "total_ms": 98.0,
        "prefill_ms": 70.0,
        "decode_ms": 28.0,
        "seq_len": 512,
        "preset": "full",
        "decode_graph_replays": 16,
        "online_stats": {"effective_token_retention": 0.96, "effective_kv_retention": 0.98},
    }
    a_work = diagnose_no_speedup_attribution(base, c_work)
    assert a_work["needs_attribution"] is True
    assert a_work["primary_bottleneck"] == "insufficient_work_reduction"

    c_roof = {
        "total_ms": 99.0,
        "prefill_ms": 35.0,
        "decode_ms": 64.0,
        "gather_scatter_ms": 18.0,
        "seq_len": 48,
        "preset": "full",
        "decode_graph_replays": 16,
        "online_stats": {"effective_token_retention": 0.35, "effective_kv_retention": 0.35},
    }
    a_roof = diagnose_no_speedup_attribution(base, c_roof)
    assert a_roof["primary_bottleneck"] == "roofline_small_m_or_gather_overhead"

    c_fall = {
        "mode": "measured",
        "total_ms": 115.0,
        "prefill_ms": 30.0,
        "decode_ms": 85.0,
        "seq_len": 256,
        "preset": "ref",
        "decode_graph_replays": 0,
        "weight_accounting": "2x_resident",
        "online_stats": {"effective_token_retention": 0.4, "effective_kv_retention": 0.4},
    }
    a_fall = diagnose_no_speedup_attribution(base, c_fall)
    assert a_fall["primary_bottleneck"] == "op_fallback_or_graph_invalidation"


def test_uni3sim_isolated_worker_honest_support_tiers_and_cli_simulate(tmp_path: Path) -> None:
    """Verify isolated `_uni3sim_worker` subprocess (`"src" not in sys.modules`), memo reuse, & 3-tier honesty."""
    root = resolve_uni3sim_root()
    if not (root / "src" / "kernel" / "hardware_spec.py").is_file():
        with pytest.raises(BackendCapabilityError, match="Uni³Sim optional simulator not initialized"):
            validate_uni3sim_installation(root)
        pytest.skip("Optional Uni³Sim submodule is not initialized.")
    lru_so = root / "build" / "lru_sim.so"
    if sys.platform != "linux" and not lru_so.is_file():
        with pytest.raises(BackendCapabilityError, match="lru_sim.so"):
            validate_uni3sim_installation(root, require_lru_so=True)
        pytest.skip("Linux `lru_sim.so` is required for isolated Uni3Sim worker execution.")

    assert "src" not in sys.modules
    qwen_cfg = _qwen25_vl_3b_cfg()
    dense_plan = omnispeed.bind(qwen_cfg, None)
    pruned_quant_plan = omnispeed.bind(
        qwen_cfg,
        [
            TokenSelectPruner(site="llm.layer.0.block", keep_ratio=0.5, phases=("prefill",)),
            WeightQuantCompressor(layers=(0, 1, 2, 3), scheme="rtn_int4_g128"),
        ],
    )
    gdn_cfg = _qwen35_hybrid_cfg()
    gdn_plan = omnispeed.bind(gdn_cfg, None)

    with Uni3SimSession(root, hardware="nvidia_a800") as sess:
        rep_dense_1 = run_uni3sim_profile(
            plan=dense_plan, config_dict=qwen_cfg, hardware="nvidia_a800", seq_len=256, max_new_tokens=8, session=sess
        )
        rep_dense_2 = run_uni3sim_profile(
            plan=dense_plan, config_dict=qwen_cfg, hardware="nvidia_a800", seq_len=256, max_new_tokens=8, session=sess
        )
        rep_pq = run_uni3sim_profile(
            plan=pruned_quant_plan,
            config_dict=qwen_cfg,
            hardware="nvidia_a800",
            seq_len=256,
            max_new_tokens=8,
            session=sess,
        )
        rep_gdn = run_uni3sim_profile(
            plan=gdn_plan, config_dict=gdn_cfg, hardware="nvidia_a800", seq_len=256, max_new_tokens=8, session=sess
        )

    # 1. Host Python process NEVER polluted by `Uni³Sim`'s `src.*` package!
    assert "src" not in sys.modules

    # 2. Dense Qwen2.5-VL is 100% calibrated on `nvidia_a800`, with memo hits & SXM4 vs PCIe note:
    assert rep_dense_1["mode"] == "simulated"
    assert rep_dense_1["overall_support_level"] == "calibrated"
    assert rep_dense_1["calibrated_coverage_ratio"] >= 0.99
    assert rep_dense_1["unsupported_ops"] == []
    assert rep_dense_1["calibrated_ms"] is not None and rep_dense_1["calibrated_ms"] > 0.0
    assert "A800-SXM4-80GB" in rep_dense_1["hardware_calibration_note"]
    assert "A800-PCIe-80GB" in rep_dense_1["hardware_calibration_note"]
    assert rep_dense_2["memo_stats"]["hits"] > rep_dense_1["memo_stats"]["hits"]

    # 3. `TokenSelect + W4G128` reduces total simulated latency & boosts KV concurrency, while honestly
    #    labeling `w4g128_gemm` as `analytical_extrapolation` (never `calibrated` / `marlin` / `fp8`):
    assert rep_pq["estimated_total_ms"] < rep_dense_1["estimated_total_ms"]
    assert (
        rep_pq["concurrency_extrapolation"]["max_concurrent_requests_compressed"]
        > rep_pq["concurrency_extrapolation"]["max_concurrent_requests_baseline"]
    )
    w4_ops = [op for op in rep_pq["ops"] if op["category"] == "w4g128_gemm"]
    assert len(w4_ops) > 0 and all(op["support_level"] == "analytical_extrapolation" for op in w4_ops)

    # 4. `Qwen3.5` `GatedDeltaNet` honestly flags `gdn_linear_attn` as `unsupported` and sets `calibrated_ms=None`:
    assert rep_gdn["overall_support_level"] == "partial_unsupported"
    assert rep_gdn["calibrated_ms"] is None
    assert len(rep_gdn["unsupported_ops"]) > 0
    assert all(u["category"] == "gdn_linear_attn" for u in rep_gdn["unsupported_ops"])

    # 5. End-to-end `omnispeed profile --simulate` CLI command:
    m_dir = tmp_path / "qwen_sim_cli"
    m_dir.mkdir()
    (m_dir / "config.json").write_text(json.dumps(qwen_cfg), encoding="utf-8")
    out_json = tmp_path / "sim_report.json"
    assert (
        cli_main(
            [
                "profile",
                "--model",
                str(m_dir),
                "--simulate",
                "--hardware",
                "nvidia_a800",
                "--seq_len",
                "128",
                "--max_new_tokens",
                "4",
                "--output",
                str(out_json),
            ]
        )
        == 0
    )
    cli_rep = json.loads(out_json.read_text(encoding="utf-8"))
    assert cli_rep["mode"] == "simulated" and cli_rep["overall_support_level"] == "calibrated"
    assert "src" not in sys.modules
