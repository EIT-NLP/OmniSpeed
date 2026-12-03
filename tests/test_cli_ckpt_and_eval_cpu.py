# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""CPU contract suite for lazy `_catalog`, 4-Command CLI, `lmms_eval`, 2-Rank Shards, & `checkpoint.py`."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import pytest
import torch

import omnispeed
from omnispeed._runtime.records import merge_stats_shards
from omnispeed.backbones.tiny_llm import TinyLLM, TinyLLMConfig
from omnispeed.cli import BACKEND_PRESETS, main as cli_main, run_preflight
from omnispeed.cli._preflight import CLIPreflightError, run_stdlib_preflight
from omnispeed.compressors import (
    HiddenStatsProbe,
    LowRankFFNReplace,
    MWOPCompressor,
    TokenSelectPruner,
    WeightQuantCompressor,
)
from omnispeed.core.types import ConfigValidationError, PatchConflictError
from omnispeed.integrations.lmms_eval import (
    OmniSpeedChatLM,
    OmniSpeedSimpleLM,
    compute_universal_loglikelihood,
    get_lmms_eval_manifest,
)


def _write_tiny_model_dir(tmp_path: Path, *, hidden_size: int = 128, inter_size: int = 256, num_layers: int = 3) -> Path:
    m_dir = tmp_path / "tiny_ckpt"
    m_dir.mkdir(parents=True, exist_ok=True)
    cfg = {
        "model_type": "tiny_llm",
        "vocab_size": 96,
        "hidden_size": hidden_size,
        "intermediate_size": inter_size,
        "num_hidden_layers": num_layers,
        "num_attention_heads": 4,
        "num_key_value_heads": 2,
    }
    (m_dir / "config.json").write_text(json.dumps(cfg), encoding="utf-8")
    return m_dir


def test_lazy_catalog_zero_compressor_module_import_and_fast_bind(tmp_path: Path) -> None:
    """`import omnispeed` loads 0 concrete compressor modules, and `bind()` runs in `< 0.02s`."""
    code = (
        "import json, sys; import omnispeed; "
        "loaded = [m for m in sys.modules if m.startswith(('omnispeed.compressors.prune', "
        "'omnispeed.compressors.skip', 'omnispeed.compressors.replace', "
        "'omnispeed.compressors.quant', 'omnispeed.compressors.probes'))]; "
        "print(json.dumps({'loaded': loaded, 'methods': list(omnispeed.list_methods())}))"
    )
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    info = json.loads(proc.stdout.strip())
    assert info["loaded"] == [], f"Unexpected eagerly loaded compressor modules: {info['loaded']}"
    assert "token_select" in info["methods"] and "weight_quant" in info["methods"]

    m_dir = _write_tiny_model_dir(tmp_path)
    cfg_dict = json.loads((m_dir / "config.json").read_text(encoding="utf-8"))
    comps = omnispeed.parse_recipe(
        [
            {"method": "token_select", "site": "llm.layer.0.block", "keep_ratio": 0.75},
            {"method": "mwop", "heads": {1: [0, 1]}},
        ]
    )
    # Warm once, then assert `< 0.02s` (`20ms`):
    _ = omnispeed.bind(cfg_dict, comps)
    t0 = time.perf_counter()
    plan = omnispeed.bind(cfg_dict, comps)
    elapsed = time.perf_counter() - t0
    assert not plan.is_noop
    assert elapsed < 0.02, f"bind() took {elapsed:.4f}s >= 0.02s budget"


def test_four_command_cli_preflight_presets_passthrough_and_compare(tmp_path: Path) -> None:
    """Sole 4 CLI subcommands, `< 0.05s` stdlib preflight, PEFT adapter resolution, `--` passthrough, & `--compare`."""
    assert set(BACKEND_PRESETS) == {"native", "ref", "eager", "full", "simulated"}
    m_dir = _write_tiny_model_dir(tmp_path)

    # Reject forbidden legacy subcommand / flag:
    with pytest.raises(SystemExit) as exc_disc:
        cli_main(["discover", "--model", str(m_dir)])
    assert exc_disc.value.code == 2
    assert cli_main(["profile", "--model", str(m_dir), "--plan_only"]) == 2

    # `< 0.05s` stdlib preflight error checks:
    bad_recipe = tmp_path / "bad.yaml"
    bad_recipe.write_text("- method: nonexistent_algo\n", encoding="utf-8")
    t0 = time.perf_counter()
    with pytest.raises(CLIPreflightError, match="nonexistent_algo"):
        run_stdlib_preflight(model_path=m_dir, recipe_path=bad_recipe)
    assert (time.perf_counter() - t0) < 0.05

    # PEFT `adapter_config.json` -> `base_model_name_or_path` resolution:
    peft_dir = tmp_path / "lora_adapter"
    peft_dir.mkdir()
    (peft_dir / "adapter_config.json").write_text(
        json.dumps({"base_model_name_or_path": str(m_dir), "r": 8}), encoding="utf-8"
    )
    pf_peft = run_preflight(model_path=peft_dir, preset="eager", workload="rl")
    assert pf_peft.config_path == m_dir / "config.json"
    assert pf_peft.bind_ms < 20.0

    # `train` & `eval` `--` native passthrough (`--dry_run`):
    prune_yaml = tmp_path / "prune.yaml"
    prune_yaml.write_text("- method: token_select\n  site: llm.layer.0.block\n  keep_ratio: 0.75\n", encoding="utf-8")
    assert (
        cli_main(
            [
                "train",
                "--model",
                str(m_dir),
                "--recipe",
                str(prune_yaml),
                "--rl_type",
                "grpo",
                "--dry_run",
                "--",
                "--num_generations",
                "4",
                "--learning_rate",
                "1e-5",
            ]
        )
        == 0
    )
    assert (
        cli_main(
            [
                "eval",
                "--model",
                str(m_dir),
                "--tasks",
                "mme,seedbench",
                "--recipe",
                str(prune_yaml),
                "--dry_run",
                "--",
                "--limit",
                "16",
            ]
        )
        == 0
    )

    # `analyze` rejects mutating recipes and executes read-only probes end-to-end:
    assert cli_main(["analyze", "--model", str(m_dir), "--recipe", str(prune_yaml), "--dry_run"]) == 2
    probe_yaml = tmp_path / "probe.yaml"
    probe_yaml.write_text("- method: hidden_stats_probe\n  site: llm.layer.1.block\n", encoding="utf-8")
    ana_out = tmp_path / "analyze_out.json"
    assert (
        cli_main(
            [
                "analyze",
                "--model",
                str(m_dir),
                "--recipe",
                str(probe_yaml),
                "--device",
                "cpu",
                "--seq_len",
                "16",
                "--output",
                str(ana_out),
            ]
        )
        == 0
    )
    ana_data = json.loads(ana_out.read_text(encoding="utf-8"))
    assert ana_data["command"] == "analyze" and len(ana_data["results"]) > 0

    # `profile --compare native,eager` runs isolated subprocesses per preset:
    cmp_out = tmp_path / "compare_out.json"
    assert (
        cli_main(
            [
                "profile",
                "--model",
                str(m_dir),
                "--recipe",
                str(prune_yaml),
                "--compare",
                "native,eager",
                "--device",
                "cpu",
                "--seq_len",
                "16",
                "--max_new_tokens",
                "3",
                "--warmup",
                "0",
                "--iters",
                "1",
                "--output",
                str(cmp_out),
            ]
        )
        == 0
    )
    cmp_data = json.loads(cmp_out.read_text(encoding="utf-8"))
    assert set(cmp_data["results"]) == {"native", "eager"}
    assert cmp_data["results"]["native"]["mode"] == "measured"
    assert cmp_data["results"]["eager"]["online_stats"]["effective_token_retention"] < 1.0


def test_lmms_eval_manifest_universal_loglikelihood_dedup_and_2rank_shards(tmp_path: Path) -> None:
    """`Simple + Chat` `ModelManifest`, universal `loglikelihood`, and 2-process atomic JSON shard merge."""
    pytest.importorskip("lmms_eval")
    manifest = get_lmms_eval_manifest()
    assert manifest.model_id == "omnispeed"
    assert OmniSpeedSimpleLM.is_simple is True
    assert OmniSpeedChatLM.is_simple is False

    class _CharTok:
        def encode(self, text: str, add_special_tokens: bool = True, return_tensors: str | None = None) -> Any:
            del add_special_tokens
            ids = [(ord(ch) % 80) + 4 for ch in text]
            if return_tensors == "pt":
                return torch.tensor([ids], dtype=torch.int64)
            return ids

    class _MockInstance:
        def __init__(self, ctx_s: str, cont_s: str, doc_id: int, idx: int = 0) -> None:
            self.args = (ctx_s, cont_s)
            self.task_name = "mock_mc"
            self.doc_id = doc_id
            self.idx = idx

    torch.manual_seed(7)
    mdl = TinyLLM(TinyLLMConfig(vocab_size=96, hidden_size=32, intermediate_size=64, num_hidden_layers=2)).eval()
    tok = _CharTok()
    pruner = TokenSelectPruner(site="llm.layer.0.block", keep_ratio=0.5, phases=("prefill",))
    with omnispeed.apply(mdl, [pruner]) as rt:
        # Include a duplicate tail instance (`doc_id=1, idx=0` repeated by Rank Padding!):
        insts = [
            _MockInstance("Question: color?", " blue", doc_id=0, idx=0),
            _MockInstance("Question: shape?", " circle", doc_id=1, idx=0),
            _MockInstance("Question: shape?", " circle", doc_id=1, idx=0),
        ]
        lls = compute_universal_loglikelihood(mdl, tok, insts, runtime=rt)
        assert len(lls) == 3
        assert abs(lls[1][0] - lls[2][0]) < 1e-6
        snap = rt.online_stats()
        assert snap["total_requests"] == 3
        assert snap["counted_requests"] == 2
        assert snap["skipped_padding_requests"] == 1

    # Spawn 2 real child processes writing `rank_0000.json` and `rank_0001.json` via `os.replace`:
    shard_dir = tmp_path / "shards_2rank"
    worker_code = (
        "import os, sys, torch, omnispeed\n"
        "from omnispeed.backbones.tiny_llm import TinyLLM, TinyLLMConfig\n"
        "from omnispeed.compressors import TokenSelectPruner\n"
        "rank = int(sys.argv[1]); sdir = sys.argv[2]\n"
        "m = TinyLLM(TinyLLMConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2)).eval()\n"
        "with omnispeed.apply(m, [TokenSelectPruner(site='llm.layer.0.block', keep_ratio=0.5)]) as rt:\n"
        "    samples = [('t', 0, 0), ('t', 1, 0)] if rank == 0 else [('t', 2, 0), ('t', 0, 0)]\n"
        "    for i, sk in enumerate(samples):\n"
        "        if rank == 1 and i == 1:\n"
        "            rt._records_acc._seen_sample_keys.add(sk)\n"
        "        rt.set_next_sample_key(sk)\n"
        "        with torch.no_grad():\n"
        "            m(input_ids=torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]]))\n"
        "    rt.write_stats_shard(sdir, rank=rank)\n"
    )
    p0 = subprocess.Popen([sys.executable, "-c", worker_code, "0", str(shard_dir)])
    p1 = subprocess.Popen([sys.executable, "-c", worker_code, "1", str(shard_dir)])
    assert p0.wait() == 0 and p1.wait() == 0
    merged = merge_stats_shards(shard_dir)
    assert merged["num_shards"] == 2
    assert merged["ranks"] == [0, 1]
    assert merged["total_requests"] == 4
    assert merged["counted_requests"] == 3
    assert merged["skipped_padding_requests"] == 1
    assert abs(merged["effective_token_retention"] - (15 / 24)) < 1e-6


def test_checkpoint_canonical_w4g128_mwop_idempotency_svd_sign_and_vllm_export(tmp_path: Path) -> None:
    """`save_compressed` / `load_compressed` (`LowRank + MWOP + W4G128 + Fusion`), `save_pretrained` guard, & `compressed-tensors`."""
    torch.manual_seed(42)
    cfg = TinyLLMConfig(
        vocab_size=96,
        hidden_size=128,
        intermediate_size=256,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
    )
    model = TinyLLM(cfg).to(dtype=torch.bfloat16).eval()
    # Attach a mock `save_pretrained` on `TinyLLM` to verify mounted guard blocks raw `save_pretrained`:
    setattr(model, "save_pretrained", lambda save_directory: Path(save_directory).mkdir(exist_ok=True))

    recipe = [
        LowRankFFNReplace(rank=128, site="llm.layer.0.ffn", factor_mode="per_proj", orig_weight_policy="cpu_offload"),
        MWOPCompressor(ffn_vision={1: list(range(32))}, phases=("prefill", "decode")),
        WeightQuantCompressor(layers=(0, 1, 2), scheme="rtn_int4_g128", orig_weight_policy="cpu_offload"),
    ]
    ids = torch.tensor([[5, 10, 15, 20, 25, 30, 35, 40]], dtype=torch.int64)

    ckpt_dir_1 = tmp_path / "ckpt_round1"
    ckpt_dir_2 = tmp_path / "ckpt_round2"
    with omnispeed.apply(model, recipe, fuse_projections=True) as rt1:
        with pytest.raises(PatchConflictError, match="save_compressed"):
            model.save_pretrained(str(tmp_path / "blocked_raw"))  # type: ignore[attr-defined]
        with torch.no_grad():
            ref_logits = model(input_ids=ids, use_cache=False).logits.clone()
        omnispeed.save_compressed(model, rt1, ckpt_dir_1)

    meta1 = json.loads((ckpt_dir_1 / "omnispeed_meta.json").read_text(encoding="utf-8"))
    assert meta1["schema_version"] == 1
    assert "llm.layer.1.ffn" in meta1["mwop_permutations"]
    assert meta1["recipe"][0]["init_mode"] == "empty"

    # Cold-reload into a `meta`-initialized `TinyLLM` (0 SVD, idempotent `MWOP` + `W4G128` + `FusedProjection`):
    reloaded_1, rt_rel_1 = omnispeed.load_compressed(ckpt_dir_1, model_or_cls=TinyLLM, device="cpu", dtype=torch.bfloat16)
    try:
        with torch.no_grad():
            rel_logits_1 = reloaded_1(input_ids=ids, use_cache=False).logits
        assert torch.allclose(rel_logits_1.float(), ref_logits.float(), atol=1e-4)

        # Second round-trip (`save_compressed` -> `load_compressed` again) proves 0 double-permutation drift!
        omnispeed.save_compressed(reloaded_1, rt_rel_1, ckpt_dir_2)
    finally:
        rt_rel_1.remove()

    reloaded_2, rt_rel_2 = omnispeed.load_compressed(ckpt_dir_2, model_or_cls=TinyLLM, device="cpu", dtype=torch.bfloat16)
    try:
        with torch.no_grad():
            rel_logits_2 = reloaded_2(input_ids=ids, use_cache=False).logits
        assert torch.equal(rel_logits_1, rel_logits_2)
    finally:
        rt_rel_2.remove()

    # Tampered `perm_sha256` must fail-fast on `load_compressed`:
    bad_meta = dict(meta1)
    bad_meta["mwop_permutations"] = {
        k: {**v, "perm_sha256": "0" * 64} for k, v in meta1["mwop_permutations"].items()
    }
    (ckpt_dir_2 / "omnispeed_meta.json").write_text(json.dumps(bad_meta), encoding="utf-8")
    with pytest.raises(ConfigValidationError, match="checksum"):
        omnispeed.load_compressed(ckpt_dir_2, model_or_cls=TinyLLM, device="cpu")

    # Standard `vLLM / SGLang` `compressed-tensors` `pack-quantized` export (`MWOP + W4G128` dense arch):
    vllm_dir = tmp_path / "vllm_export"
    model_dense = TinyLLM(cfg).to(dtype=torch.bfloat16).eval()
    with omnispeed.apply(
        model_dense,
        [
            MWOPCompressor(ffn_all={1: list(range(32))}, phases=("prefill", "decode")),
            WeightQuantCompressor(layers=(0, 1), scheme="rtn_int4_g128"),
        ],
        fuse_projections=True,
    ) as rt_vllm:
        with torch.no_grad():
            rt_vllm_logits = model_dense(input_ids=ids, use_cache=False).logits.clone()
        omnispeed.export_compressed_tensors(model_dense, rt_vllm, vllm_dir)

    vllm_cfg = json.loads((vllm_dir / "config.json").read_text(encoding="utf-8"))
    assert vllm_cfg["quantization_config"]["quant_method"] == "compressed-tensors"
    assert vllm_cfg["quantization_config"]["format"] == "pack-quantized"
    assert (vllm_dir / "model.safetensors").is_file() or (vllm_dir / "model.pt").is_file()
    # Verify exported `compressed-tensors` weights (running ALL channels as in vLLM) match runtime MWOP compressed logits!
    from omnispeed.checkpoint import _load_tensor_dict
    from omnispeed.core.quant_format import CanonicalInt4Weight, dequantize_canonical_int4

    exp_file = "model.safetensors" if (vllm_dir / "model.safetensors").is_file() else "model.pt"
    exp_sd = _load_tensor_dict(vllm_dir, exp_file, device=torch.device("cpu"))
    vllm_sim = TinyLLM(cfg).to(dtype=torch.bfloat16).eval()
    sim_sd: dict[str, torch.Tensor] = {}
    for k_e, v_e in exp_sd.items():
        if k_e.endswith(".weight_packed"):
            pfx = k_e[: -len(".weight_packed")]
            sh = exp_sd[f"{pfx}.weight_shape"].tolist()
            canon_e = CanonicalInt4Weight(
                qweight=v_e, scales=exp_sd[f"{pfx}.weight_scale"], bias=exp_sd.get(f"{pfx}.bias"),
                out_features=int(sh[0]), in_features=int(sh[1]), group_size=128,
            )
            sim_sd[f"{pfx}.weight"] = dequantize_canonical_int4(canon_e, dtype=torch.bfloat16)
        elif not k_e.endswith((".weight_scale", ".weight_shape")):
            sim_sd[k_e] = v_e
    vllm_sim.load_state_dict(sim_sd, strict=True)
    with torch.no_grad():
        vllm_sim_logits = vllm_sim(input_ids=ids, use_cache=False).logits
    assert torch.allclose(vllm_sim_logits.float(), rt_vllm_logits.float(), atol=1e-4)

    # 1. Cold CLI startup must import ZERO `torch` modules before preflight:
    repo_root = str(Path(__file__).resolve().parents[1])
    cold_proc = subprocess.run(
        [sys.executable, "-c", "import sys, omnispeed.cli.main; assert 'torch' not in sys.modules"],
        env={**dict(__import__("os").environ), "PYTHONPATH": repo_root},
        check=False,
    )
    assert cold_proc.returncode == 0

    # 2. `save_compressed(save_base_weights=False)` + `load_compressed(base_model_path=...)` with MWOP permutation & `rt.remove()` restore:
    base_dir = tmp_path / "base_tiny"
    base_dir.mkdir()
    (base_dir / "config.json").write_text(json.dumps(cfg.__dict__), encoding="utf-8")
    base_m = TinyLLM(cfg).to(dtype=torch.bfloat16).eval()
    torch.save(base_m.state_dict(), base_dir / "omnispeed_base.pt")
    side_only_dir = tmp_path / "ckpt_sidecar_only"
    mwop_sb_recipe = [
        MWOPCompressor(ffn_vision={1: [0, 2, 4, 6, 8, 10, 12, 14]}, ffn_text={1: [1, 3, 5, 7]}, phases=("prefill", "decode")),
        WeightQuantCompressor(layers=(0,), projections=("q_proj",), scheme="rtn_int4_g128", orig_weight_policy="cpu_offload"),
    ]
    with omnispeed.apply(base_m, mwop_sb_recipe, fuse_projections=True) as rt_sb:
        with torch.no_grad():
            sb_ref = base_m(input_ids=ids, use_cache=False).logits.clone()
        omnispeed.save_compressed(base_m, rt_sb, side_only_dir, save_base_weights=False)
    dense_for_reload = TinyLLM(cfg).to(dtype=torch.bfloat16).eval()
    dense_for_reload.load_state_dict(torch.load(base_dir / "omnispeed_base.pt", weights_only=True))
    with torch.no_grad():
        orig_dense_logits = dense_for_reload(input_ids=ids, use_cache=False).logits.clone()
    rel_sb, rt_rel_sb = omnispeed.load_compressed(
        side_only_dir, model_or_cls=dense_for_reload, device="cpu", dtype=torch.bfloat16
    )
    try:
        with torch.no_grad():
            sb_out = rel_sb(input_ids=ids, use_cache=False).logits
        assert torch.allclose(sb_out.float(), sb_ref.float(), atol=1e-4)
    finally:
        rt_rel_sb.remove()
    # After `rt_rel_sb.remove()`, `dense_for_reload` must cleanly restore its original unquantized & unpermuted weights:
    with torch.no_grad():
        restored_logits = dense_for_reload(input_ids=ids, use_cache=False).logits
    assert torch.allclose(restored_logits.float(), orig_dense_logits.float(), atol=1e-5)


def test_dpo_concat_gkd_self_kd_llava_expand_and_classmethod_autoload() -> None:
    """Contract suite for `SwiftSft.prepare_model` `@classmethod`, DPO `concatenated_forward`, & expanded Self-KD."""
    from omnispeed.integrations.ms_swift_rl import attach_ms_swift_rl, compute_self_kd_loss

    torch.manual_seed(19)
    cfg = TinyLLMConfig(vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=2)
    mdl = TinyLLM(cfg).train()

    # 1. `attach_ms_swift_rl` wires `DPOTrainer.concatenated_forward` (`is_ref_model` param) across B=2 unequal pruning:
    class _MockDPOTrainer:
        label_pad_token_id = -100
        loss_type = ["sigmoid"]
        aux_loss_enabled = False
        args = type("_A", (), {"ld_alpha": None})()
        template = None

        def concatenated_forward(self, model: Any, batch: dict[str, Any], is_ref_model: bool = False) -> dict[str, Any]:
            # Uncompressed reference path (invoked under `rt.teacher_scope()` when `is_ref_model=True`):
            lbl = batch["labels"]
            out = model(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"], use_cache=False)
            lp = torch.log_softmax(out.logits[:, :-1, :].float(), dim=-1)
            sh = lbl[:, 1:]
            m = sh != -100
            tok_lp = lp.gather(-1, sh.clamp(min=0).unsqueeze(-1)).squeeze(-1) * m.float()
            s = tok_lp.sum(-1)
            return {"chosen_logps": s[:1], "rejected_logps": s[1:]}

        def add_callback(self, cb: Any) -> None:
            self.cb = cb

    batch_dpo = {
        "input_ids": torch.tensor([[4, 5, 6, 7, 8, 0], [9, 10, 11, 12, 13, 14]], dtype=torch.int64),
        "attention_mask": torch.tensor([[1, 1, 1, 1, 1, 0], [1, 1, 1, 1, 1, 1]], dtype=torch.int64),
        "labels": torch.tensor([[-100, -100, -100, 7, 8, -100], [-100, -100, -100, -100, 13, 14]], dtype=torch.int64),
    }
    pruner = TokenSelectPruner(site="llm.layer.0.block", keep_ratio=0.5, phases=("train", "prefill"))
    with omnispeed.apply(mdl, [pruner], workload="rl") as rt:
        dpo_tr = _MockDPOTrainer()
        attach_ms_swift_rl(dpo_tr, rt)
        pol_out = dpo_tr.concatenated_forward(mdl, batch_dpo, is_ref_model=False)
        ref_out = dpo_tr.concatenated_forward(mdl, batch_dpo, is_ref_model=True)
        assert pol_out["chosen_logps"].shape == (1,) and pol_out["rejected_logps"].shape == (1,)
        assert ref_out["chosen_logps"].shape == (1,) and not torch.equal(pol_out["chosen_logps"], ref_out["chosen_logps"])

    # 2. `compute_self_kd_loss` aligns LLaVA-style `dpo_forward=True` expanded teacher coordinates (prefix inserted):
    class _ExpandedTeacherWrapper(torch.nn.Module):
        def __init__(self, inner: TinyLLM) -> None:
            super().__init__()
            self.inner = inner

        def forward(
            self,
            input_ids: torch.Tensor,
            labels: torch.Tensor | None = None,
            dpo_forward: bool = False,
            logits_to_keep: Any = 0,
            use_cache: bool = False,
        ) -> Any:
            if dpo_forward and labels is not None:
                # Simulate `-200` expanding col 1 into 4 visual tokens (`-100` labels):
                pad_ids = torch.full((input_ids.shape[0], 3), 2, dtype=input_ids.dtype)
                exp_ids = torch.cat([input_ids[:, :1], pad_ids, input_ids[:, 1:]], dim=1)
                exp_lbl = torch.cat([labels[:, :1], torch.full_like(pad_ids, -100), labels[:, 1:]], dim=1)
                raw = self.inner(input_ids=exp_ids, use_cache=use_cache)
                return raw.logits, exp_lbl
            return self.inner(input_ids=input_ids, labels=labels, logits_to_keep=logits_to_keep, use_cache=use_cache)

    # Verify on `TinyLLM` directly + wrapper with `dpo_forward` signature:
    with omnispeed.apply(mdl, [pruner], workload="train") as rt_kd:
        wrap_m = _ExpandedTeacherWrapper(mdl)
        kd_loss = compute_self_kd_loss(
            wrap_m,
            rt_kd,
            {
                "input_ids": torch.tensor([[3, 4, 5, 6, 7, 8]], dtype=torch.int64),
                "labels": torch.tensor([[-100, -100, 5, 6, 7, 8]], dtype=torch.int64),
            },
        )
        assert kd_loss.ndim == 0 and torch.isfinite(kd_loss) and kd_loss.requires_grad


def test_cli_rlhf_lmms_dedup_and_sharded_ckpt(tmp_path: Path) -> None:
    """Contract suite for CLI bootstrap/preflight, `SwiftRLHF`, `lmms-eval` >512 dedup, & sharded ckpt."""
    from omnispeed.cli._launch import _build_ms_swift_bootstrap
    from omnispeed.cli._preflight import CLIPreflightError, run_preflight
    from omnispeed.core.types import ConfigValidationError
    from omnispeed.integrations.ms_swift_rl import _can_use_teacher_scope, _teacher_full_logits_for_labels

    # 1. `C-01`: Non-dry-run train bootstrap compiles cleanly for both `sft_main` and `rlhf_main`:
    for fn_name in ("sft_main", "rlhf_main"):
        compile(_build_ms_swift_bootstrap(fn_name), "<bootstrap>", "exec")

    # 2. `C-06`: CLI preflight rejects `train + full` (`fuse_projections`) and `eval + simulated`, while `full` (`llm_layout='auto'`) passes on MWOP:
    cfg_dir = tmp_path / "m_cfg"
    cfg_dir.mkdir()
    cfg = TinyLLMConfig(vocab_size=64, hidden_size=128, intermediate_size=256, num_hidden_layers=2)
    (cfg_dir / "config.json").write_text(json.dumps({**cfg.__dict__, "model_type": "tiny_llm"}), encoding="utf-8")
    rec_mwop = tmp_path / "mwop.json"
    rec_mwop.write_text(json.dumps([{"method": "mwop", "ffn_all": {"0": [0, 1]}}]), encoding="utf-8")
    with pytest.raises(CLIPreflightError, match="fuse_projections"):
        run_preflight(model_path=cfg_dir, recipe_path=rec_mwop, preset="full", workload="train", subcommand="train")
    with pytest.raises(CLIPreflightError, match="only valid for `omnispeed profile`"):
        run_preflight(model_path=cfg_dir, recipe_path=rec_mwop, preset="simulated", workload="infer", subcommand="eval")
    pf_ok = run_preflight(model_path=cfg_dir, recipe_path=rec_mwop, preset="full", workload="infer", subcommand="eval")
    assert pf_ok.preset_options["llm_layout"] == "auto"

    # 3. `C-03 & C-12`: LLaVA-style model without `logits_to_keep` kwarg avoids double alignment, & offloaded W4 rejects `_can_use_teacher_scope`:
    class _NoLTKWarp(torch.nn.Module):
        def __init__(self, inner: TinyLLM) -> None:
            super().__init__()
            self.inner = inner

        def forward(self, input_ids: torch.Tensor, labels: torch.Tensor | None = None, dpo_forward: bool = False, use_cache: bool = False) -> Any:
            if dpo_forward and labels is not None:
                pad_ids = torch.full((input_ids.shape[0], 2), 2, dtype=input_ids.dtype)
                exp_ids = torch.cat([input_ids[:, :1], pad_ids, input_ids[:, 1:]], dim=1)
                exp_lbl = torch.cat([labels[:, :1], torch.full_like(pad_ids, -100), labels[:, 1:]], dim=1)
                return self.inner(input_ids=exp_ids, use_cache=use_cache).logits, exp_lbl
            return self.inner(input_ids=input_ids, labels=labels, use_cache=use_cache)

    base_m = TinyLLM(cfg).eval()
    for p in base_m.parameters():
        p.requires_grad_(False)
    with omnispeed.apply(base_m, [WeightQuantCompressor(layers=(0,), projections=("q_proj",), orig_weight_policy="cpu_offload")], workload="rl") as rt_wq:
        assert _can_use_teacher_scope(rt_wq) is False
        no_ltk = _NoLTKWarp(base_m)
        t_lbl = torch.tensor([[-100, -100, 4, 5]], dtype=torch.int64)
        t_aligned = _teacher_full_logits_for_labels(no_ltk, {"input_ids": torch.tensor([[2, 3, 4, 5]], dtype=torch.int64)}, t_lbl)
        assert t_aligned.shape == (1, 4, 64)
        seq_lp, _, _ = omnispeed.integrations.ms_swift_rl.compute_compressed_dpo_logps(
            no_ltk, rt_wq, {"input_ids": torch.tensor([[2, 3, 4, 5]], dtype=torch.int64), "labels": t_lbl}
        )
        assert seq_lp.shape == (1,) and torch.isfinite(seq_lp).all()

    # 4. `C-17`: `export_compressed_tensors` rejects phase-specific (`prefill`-only) static FFN channel drops:
    with omnispeed.apply(base_m, [MWOPCompressor(ffn_all={0: [0, 1]}, phases=("prefill",), permute_channels="never")]) as rt_asym:
        with pytest.raises(ConfigValidationError, match="identical static FFN channel skips"):
            omnispeed.export_compressed_tensors(base_m, rt_asym, tmp_path / "bad_export")

    # 5. `C-21`: `load_compressed(save_base_weights=False)` streams cleanly from sharded `pytorch_model.bin.index.json`:
    sh_base = tmp_path / "sharded_base"
    sh_base.mkdir()
    sd_all = base_m.state_dict()
    keys_all = list(sd_all.keys())
    half = len(keys_all) // 2
    torch.save({k: sd_all[k] for k in keys_all[:half]}, sh_base / "shard1.bin")
    torch.save({k: sd_all[k] for k in keys_all[half:]}, sh_base / "shard2.bin")
    w_map = {k: ("shard1.bin" if i < half else "shard2.bin") for i, k in enumerate(keys_all)}
    (sh_base / "pytorch_model.bin.index.json").write_text(json.dumps({"weight_map": w_map}), encoding="utf-8")
    (sh_base / "config.json").write_text(json.dumps(cfg.__dict__), encoding="utf-8")
    ckpt_sh = tmp_path / "ckpt_sh"
    with omnispeed.apply(base_m, [WeightQuantCompressor(layers=(0,), projections=("q_proj",), orig_weight_policy="cpu_offload")]) as rt_sh:
        omnispeed.save_compressed(base_m, rt_sh, ckpt_sh, save_base_weights=False)
    rel_sh, rt_rel_sh = omnispeed.load_compressed(ckpt_sh, model_or_cls=TinyLLM, base_model_path=sh_base, device="cpu")
    try:
        with torch.no_grad():
            assert rel_sh(input_ids=torch.tensor([[1, 2, 3]], dtype=torch.int64), use_cache=False).logits.shape == (1, 3, 64)
    finally:
        rt_rel_sh.remove()

    # 6. `C-04 & C-05`: `lmms_eval` shares `task_dict` and preserves exact cached outputs past 512 unique requests:
    from omnispeed.integrations.lmms_eval import _OmniSpeedLMWrapperBase

    dummy_lm = object.__new__(_OmniSpeedLMWrapperBase)
    dummy_lm._inner = type("_In", (), {"batch_size_per_gpu": 2, "task_dict": {"mme": [1]}})()
    dummy_lm.task_dict = dummy_lm._inner.task_dict
    dummy_lm._omni_runtime = omnispeed.apply(base_m, None)
    dummy_lm._dedup_out_cache = {}
    try:
        assert dummy_lm.task_dict is dummy_lm._inner.task_dict
        reqs_520 = [type("_R", (), {"doc_id": i, "task_name": "t", "args": (f"q{i}",)})() for i in range(520)]
        outs_1 = dummy_lm._run_deduped(reqs_520, lambda rs: [f"ans_{r.doc_id}" for r in rs])
        outs_2 = dummy_lm._run_deduped([reqs_520[518], reqs_520[519]], lambda rs: [f"ans_{r.doc_id}" for r in rs])
        assert len(outs_1) == 520 and outs_2 == ["ans_518", "ans_519"]
    finally:
        dummy_lm._omni_runtime.remove()

    # 7. `C-02`: `SwiftRLHF(SwiftSft)` overriding `@classmethod prepare_model` with `super().prepare_model` still mounts `Runtime`:
    import types as _py_types

    from omnispeed.integrations.ms_swift import install_ms_swift_omnispeed_autoload

    class _FakeSft:
        @classmethod
        def prepare_model(cls, args: Any, model: Any, **_kw: Any) -> Any:
            del cls, args
            return model

        def train(self, trainer: Any) -> Any:
            return trainer

    class _FakeRLHF(_FakeSft):
        @classmethod
        def prepare_model(cls, args: Any, model: Any, **kw: Any) -> Any:
            return super().prepare_model(args, model, **kw)

    mock_keys = (
        "swift",
        "swift.pipelines",
        "swift.pipelines.train",
        "swift.pipelines.train.sft",
        "swift.pipelines.train.rlhf",
        "swift.template",
        "swift.template.templates",
        "swift.template.templates.llava",
        "swift.template.templates.qwen",
    )
    saved_mods = {k: sys.modules.get(k) for k in mock_keys}
    try:
        for k in mock_keys:
            m_k = _py_types.ModuleType(k)
            m_k.__path__ = []  # type: ignore[attr-defined]
            sys.modules[k] = m_k
        sys.modules["swift.pipelines.train.sft"].SwiftSft = _FakeSft  # type: ignore[attr-defined]
        sys.modules["swift.pipelines.train.rlhf"].SwiftRLHF = _FakeRLHF  # type: ignore[attr-defined]
        sys.modules["swift.template.templates"].llava = sys.modules["swift.template.templates.llava"]  # type: ignore[attr-defined]
        sys.modules["swift.template.templates"].qwen = sys.modules["swift.template.templates.qwen"]  # type: ignore[attr-defined]
        rec_rl = tmp_path / "rl_fastv.json"
        rec_rl.write_text(json.dumps([{"method": "token_select", "site": "llm.layer.0.block", "keep_ratio": 0.5, "phases": ["train", "prefill"]}]), encoding="utf-8")
        prev_env_r = os.environ.get("OMNISPEED_RECIPE")
        prev_env_w = os.environ.get("OMNISPEED_WORKLOAD")
        os.environ["OMNISPEED_RECIPE"] = str(rec_rl)
        os.environ["OMNISPEED_WORKLOAD"] = "rl"
        try:
            rl_inst = _FakeRLHF()
            rl_inst.args = type("_A", (), {"rlhf_type": "grpo"})()  # type: ignore[attr-defined]
            rl_inst.model = TinyLLM(cfg)  # type: ignore[attr-defined]
            install_ms_swift_omnispeed_autoload()
            rl_inst.model = rl_inst.prepare_model(rl_inst.args, rl_inst.model)  # type: ignore[attr-defined]
            assert getattr(rl_inst, "_omnispeed_mounted", False) is True and getattr(rl_inst, "_omnispeed_rt", None) is not None
            rl_inst._omnispeed_rt.remove()  # type: ignore[attr-defined]
        finally:
            if prev_env_r is None:
                os.environ.pop("OMNISPEED_RECIPE", None)
            else:
                os.environ["OMNISPEED_RECIPE"] = prev_env_r
            if prev_env_w is None:
                os.environ.pop("OMNISPEED_WORKLOAD", None)
            else:
                os.environ["OMNISPEED_WORKLOAD"] = prev_env_w
    finally:
        for k, prev_m in saved_mods.items():
            if prev_m is None:
                sys.modules.pop(k, None)
            else:
                sys.modules[k] = prev_m


def test_cli_structured_errors_dry_run_plan_analyze_mm_eval_summary_and_spec_catalog(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Contract suite for L5 preset decoupling, `--error_format`, `--dry_run` plan, `analyze` MM/semantic check, `eval` summary, & `ModelSpec.to_dict()`."""
    from omnispeed.cli import _launch as cli_launch
    from omnispeed.cli import _mm_inputs as cli_mm_inputs
    from omnispeed.integrations._backend_presets import BACKEND_PRESETS as SHARED_PRESETS
    import omnispeed.recipe as recipe_mod

    # 1. L5 decoupling: `_backend_presets` has zero `torch`/`yaml`/`omnispeed.cli` imports and is identical to CLI export:
    assert BACKEND_PRESETS is SHARED_PRESETS
    repo_root = str(Path(__file__).resolve().parents[1])
    decouple_proc = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, omnispeed.integrations._backend_presets; "
            "assert 'torch' not in sys.modules and 'yaml' not in sys.modules and 'omnispeed.cli' not in sys.modules",
        ],
        env={**dict(os.environ), "PYTHONPATH": repo_root},
        check=False,
    )
    assert decouple_proc.returncode == 0

    m_dir = _write_tiny_model_dir(tmp_path)
    prune_yaml = tmp_path / "prune.yaml"
    prune_yaml.write_text("- method: token_select\n  site: llm.layer.0.block\n  keep_ratio: 0.75\n", encoding="utf-8")
    probe_yaml = tmp_path / "probe.yaml"
    probe_yaml.write_text("- method: hidden_stats_probe\n  site: llm.layer.1.block\n", encoding="utf-8")

    # 2. P0-2: `--error_format json` works before AND after subcommand for `CLIPreflightError` and `OmniSpeedError`:
    bad_method_yaml = tmp_path / "bad_method.yaml"
    bad_method_yaml.write_text("- method: no_such_method\n", encoding="utf-8")
    for argv in (
        ["--error_format", "json", "profile", "--model", str(m_dir), "--recipe", str(bad_method_yaml), "--dry_run"],
        ["profile", "--error_format", "json", "--model", str(m_dir), "--recipe", str(bad_method_yaml), "--dry_run"],
    ):
        assert cli_main(argv) == 2
        err_lines = [ln for ln in capsys.readouterr().err.splitlines() if ln.strip()]
        assert len(err_lines) == 1
        err_obj = json.loads(err_lines[0])
        assert err_obj["ok"] is False
        assert err_obj["error_type"] == "CLIPreflightError"
        assert err_obj["stage"] == "preflight"
        assert "no_such_method" in err_obj["message"]

    bad_site_yaml = tmp_path / "bad_site.yaml"
    bad_site_yaml.write_text("- method: token_select\n  site: llm.layer.99.block\n  keep_ratio: 0.5\n", encoding="utf-8")
    assert cli_main(["profile", "--error_format", "json", "--model", str(m_dir), "--recipe", str(bad_site_yaml), "--dry_run"]) == 2
    err_cfg = json.loads(capsys.readouterr().err.strip())
    assert err_cfg["ok"] is False and err_cfg["error_type"] == "ConfigValidationError" and err_cfg["stage"] == "config"

    assert cli_main(["profile", "--model", str(m_dir), "--recipe", str(bad_method_yaml), "--dry_run"]) == 2
    assert "[omnispeed preflight error]" in capsys.readouterr().err

    # 3. P0-2: `--dry_run` emits JSON-serializable `ExecutionPlan` summary across all 4 subcommands + `--compare`:
    for dry_argv, expect_plans in (
        (["train", "--model", str(m_dir), "--recipe", str(prune_yaml), "--dry_run"], False),
        (["eval", "--model", str(m_dir), "--tasks", "mme", "--recipe", str(prune_yaml), "--dry_run"], False),
        (["profile", "--model", str(m_dir), "--recipe", str(prune_yaml), "--dry_run"], False),
        (["profile", "--model", str(m_dir), "--recipe", str(prune_yaml), "--compare", "native,eager", "--dry_run"], True),
        (["analyze", "--model", str(m_dir), "--recipe", str(probe_yaml), "--dry_run"], False),
    ):
        assert cli_main(dry_argv) == 0
        payload = json.loads(capsys.readouterr().out)
        assert isinstance(payload["plan"], dict) and payload["plan"]["model_type"] == "tiny_llm"
        if expect_plans:
            assert set(payload["plans"]) == {"native", "eager"}
            assert payload["plans"]["native"]["is_noop"] is True
            assert payload["plans"]["eager"]["is_noop"] is False

    # 4. P0-1: `analyze` supports multimodal CLI flags and returns `media_summary` + `actual_prefill_tokens`:
    ana_text_out = tmp_path / "ana_text.json"
    assert cli_main(["analyze", "--model", str(m_dir), "--recipe", str(probe_yaml), "--device", "cpu", "--seq_len", "14", "--output", str(ana_text_out)]) == 0
    _ = capsys.readouterr()
    ana_text = json.loads(ana_text_out.read_text(encoding="utf-8"))
    assert ana_text["actual_prefill_tokens"] == 14
    assert ana_text["media_summary"] == {"mode": "text_only", "seq_len": 14}

    assert cli_main(["analyze", "--model", str(m_dir), "--recipe", str(probe_yaml), "--device", "cpu", "--num_images", "1", "--error_format", "json"]) == 2
    mm_err = json.loads(capsys.readouterr().err.strip())
    assert mm_err["error_type"] == "CLIPreflightError" and "TinyLLM" in mm_err["message"]

    captured_mm_kw: dict[str, Any] = {}
    orig_prep = cli_mm_inputs.prepare_profile_inputs

    def _spy_prepare(**kw: Any) -> Any:
        captured_mm_kw.update(kw)
        out_p = orig_prep(model=kw["model"], model_dir=kw["model_dir"], model_type=kw["model_type"], device=kw["device"], seq_len=kw["seq_len"])
        return cli_mm_inputs.PreparedProfileInputs(
            model_kwargs=out_p.model_kwargs,
            actual_prefill_tokens=out_p.actual_prefill_tokens,
            batch_size=1,
            input_digest=out_p.input_digest,
            media_summary={"mode": "multimodal", "num_images": kw["num_images"], "video_frames": kw["video_frames"]},
        )

    monkeypatch.setattr(cli_mm_inputs, "prepare_profile_inputs", _spy_prepare)
    assert cli_main([
        "analyze", "--model", str(m_dir), "--recipe", str(probe_yaml), "--device", "cpu", "--seq_len", "12",
        "--num_images", "2", "--image_size", "224x224", "--video_frames", "4", "--audio_sec", "1.5", "--prompt", "hi",
    ]) == 0
    ana_mm = json.loads(capsys.readouterr().out)
    assert captured_mm_kw["num_images"] == 2 and captured_mm_kw["image_size"] == "224x224"
    assert captured_mm_kw["video_frames"] == 4 and captured_mm_kw["audio_sec"] == 1.5 and captured_mm_kw["prompt"] == "hi"
    assert ana_mm["media_summary"] == {"mode": "multimodal", "num_images": 2, "video_frames": 4}
    assert ana_mm["actual_prefill_tokens"] == 12
    monkeypatch.undo()

    # 5. P0-4: `analyze` checks true `binding.mode == 'read_only'` semantics (not `_probe` suffix):
    class _SemanticReadOnlyDiag(omnispeed.Compressor):
        def bindings(self, spec: Any) -> list[omnispeed.SiteBinding]:
            del spec
            return [omnispeed.SiteBinding(site="llm.layer.0.block", timing="post", phases=("prefill",), mode="read_only")]

        def on_post_site(self, ctx: Any) -> None:
            ctx.publish_result("custom_diag", {"tokens": int(ctx.modality_map.num_tokens)})

    class _FakeMutatingProbe(omnispeed.Compressor):
        def bindings(self, spec: Any) -> list[omnispeed.SiteBinding]:
            del spec
            return [omnispeed.SiteBinding(site="llm.layer.0.block", timing="post", phases=("prefill",), mode="composable")]

    omnispeed.register("semantic_diag_custom")(_SemanticReadOnlyDiag)
    omnispeed.register("sneaky_mutator_probe")(_FakeMutatingProbe)
    try:
        ro_yaml = tmp_path / "semantic_ro.yaml"
        ro_yaml.write_text("- method: semantic_diag_custom\n", encoding="utf-8")
        assert cli_main(["analyze", "--model", str(m_dir), "--recipe", str(ro_yaml), "--device", "cpu", "--seq_len", "10"]) == 0
        ro_res = json.loads(capsys.readouterr().out)
        assert ro_res["results"]["custom_diag"]["tokens"] == 10

        mut_yaml = tmp_path / "sneaky_mut.yaml"
        mut_yaml.write_text("- method: sneaky_mutator_probe\n", encoding="utf-8")
        assert cli_main(["analyze", "--model", str(m_dir), "--recipe", str(mut_yaml), "--dry_run", "--error_format", "json"]) == 2
        mut_err = json.loads(capsys.readouterr().err.strip())
        assert mut_err["error_type"] == "CLIPreflightError" and "read_only" in mut_err["message"] and "composable" in mut_err["message"]
    finally:
        recipe_mod._METHOD_REGISTRY.pop("semantic_diag_custom", None)
        recipe_mod._METHOD_REGISTRY.pop("sneaky_mutator_probe", None)

    # 6. P0-3: `eval` harvests newest updated/created `*results.json` and atomically writes `omnispeed_eval_summary.json`:
    eval_out = tmp_path / "eval_out"
    eval_out.mkdir()
    stale_file = eval_out / "stale_results.json"
    stale_file.write_text(json.dumps({"results": {"old": {"acc": 0.1}}}), encoding="utf-8")
    os.utime(stale_file, (1000.0, 1000.0))

    def _mock_eval_run(cmd: list[str], env: dict[str, str], check: bool = False) -> Any:
        del cmd, env, check
        sub_dir = eval_out / "tiny_run"
        sub_dir.mkdir(parents=True, exist_ok=True)
        fresh = sub_dir / "20261202_results.json"
        fresh.write_text(json.dumps({"results": {"mme": {"perception,none": 1650.5}}}), encoding="utf-8")
        return subprocess.CompletedProcess(args=["lmms_eval"], returncode=0)

    monkeypatch.setattr(cli_launch.subprocess, "run", _mock_eval_run)
    eval_summary = cli_launch.run_eval_command(model=str(m_dir), tasks="mme", recipe=str(prune_yaml), output_path=str(eval_out))
    assert eval_summary["eval_results"] == {"mme": {"perception,none": 1650.5}}
    assert Path(eval_summary["eval_results_file"]).name == "20261202_results.json"
    assert (eval_out / "omnispeed_telemetry.json").is_file()
    summary_file = eval_out / "omnispeed_eval_summary.json"
    assert summary_file.is_file()
    assert json.loads(summary_file.read_text(encoding="utf-8"))["eval_results"] == {"mme": {"perception,none": 1650.5}}
    assert not list(eval_out.glob("*.tmp"))

    # Also verify graceful behavior when no new `*results.json` is produced:
    monkeypatch.setattr(cli_launch.subprocess, "run", lambda cmd, env, check=False: subprocess.CompletedProcess(args=cmd, returncode=0))
    eval_no_res = cli_launch.run_eval_command(model=str(m_dir), tasks="mme", output_path=str(eval_out))
    assert "eval_results" not in eval_no_res and (eval_out / "omnispeed_eval_summary.json").is_file()
    monkeypatch.undo()

    # 7. P1-5: `ModelSpec.to_dict()` exports pure JSON capability catalog + `omnispeed.list_methods()`:
    omni_cfg = {
        "model_type": "qwen2_5_omni",
        "thinker_config": {
            "vision_config": {"depth": 2, "hidden_size": 64, "intermediate_size": 128, "num_heads": 4, "fullatt_block_indexes": [1]},
            "audio_config": {"encoder_layers": 2, "d_model": 64, "encoder_attention_heads": 4, "encoder_ffn_dim": 128},
            "text_config": {"num_hidden_layers": 2, "hidden_size": 64, "intermediate_size": 128, "num_attention_heads": 4},
        },
    }
    for cfg_obj in (json.loads((m_dir / "config.json").read_text(encoding="utf-8")), omni_cfg):
        spec_dict = omnispeed.get_model_spec(cfg_obj).to_dict()
        dumped = json.loads(json.dumps(spec_dict))
        assert dumped["model_type"] == cfg_obj["model_type"]
        for key in ("architectures", "components", "sites", "layer_state_types", "towers", "projections"):
            assert key in dumped
        llm_comp = dumped["components"]["llm"]
        assert llm_comp["num_layers"] >= 2 and "is_frontend" in llm_comp and "max_rounds" in llm_comp
        blk0 = dumped["sites"]["llm.layer.0.block"]
        assert blk0["component"] == "llm" and blk0["kind"] == "block" and blk0["layer_idx"] == 0
        assert "state_kind" in blk0 and isinstance(blk0["allow_token_prune_timings"], list)
        q0 = dumped["projections"]["llm.layer.0.attn.q_proj"]
        assert q0["num_units"] >= 1
    assert {"token_select", "hidden_stats_probe"}.issubset(set(omnispeed.list_methods()))
