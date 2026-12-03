# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Category 1 Moat Test: 4-layer AST architecture gate, public `__all__`, lazy-import, & test hygiene."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import re
import subprocess
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parent.parent


def _load_check_public():
    spec = importlib.util.spec_from_file_location("check_public", REPO_ROOT / "scripts" / "check_public.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_check_public_script_passes_and_catches_violations() -> None:
    script = REPO_ROOT / "scripts" / "check_public.py"
    res = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"check_public.py failed:\n{res.stdout}\n{res.stderr}"

    cp = _load_check_public()
    # Negative checks: L1 third-party import, ImportFrom member upward leak, L2<->L3 cross import, Uni3Sim `src`, and tensor syncs.
    assert cp.check_source_ast("omnispeed/core/bad.py", ("core", "bad.py"), "import numpy\n")
    assert cp.check_source_ast("omnispeed/presets/bad.py", ("presets", "bad.py"), "import torch\n")
    assert cp.check_source_ast("omnispeed/presets/bad.py", ("presets", "bad.py"), "from omnispeed import runtime\n")
    assert cp.check_source_ast("omnispeed/runtime.py", ("runtime.py",), "from omnispeed import integrations\n")
    assert cp.check_source_ast("omnispeed/recipe.py", ("recipe.py",), "from omnispeed import runtime\n")
    assert cp.check_source_ast("omnispeed/integrations/uni3sim.py", ("integrations", "uni3sim.py"), "from src.kernel import x\n")
    assert cp.check_source_ast(
        "omnispeed/backbones/bad.py",
        ("backbones", "bad.py"),
        "import importlib\nimportlib.import_module('omnispeed.compressors')\n",
    )
    assert cp.check_source_ast(
        "omnispeed/core/bad.py",
        ("core", "bad.py"),
        "from importlib import import_module as load\nload('omnispeed.compressors')\n",
    )
    assert cp.check_source_ast("omnispeed/recipe.py", ("recipe.py",), "from omnispeed._runtime import ops\n")
    assert cp.check_source_ast("omnispeed/backbones/bad.py", ("backbones", "bad.py"), "import transformers\n")
    assert cp.check_source_ast("omnispeed/backbones/bad.py", ("backbones", "bad.py"), "import numpy\n")
    assert cp.check_source_ast("omnispeed/compressors/bad.py", ("compressors", "bad.py"), "x.nonzero()\n")
    assert cp.check_source_ast("omnispeed/compressors/bad.py", ("compressors", "bad.py"), "from torch import nonzero\nnonzero(x)\n")
    assert cp.check_source_ast(
        "omnispeed/core/bad.py", ("core", "bad.py"), "import torch\ntorch.tensor([1], device='cuda')\n"
    )
    # `if TYPE_CHECKING:` must NOT trigger false positives.
    assert not cp.check_source_ast(
        "omnispeed/backbones/ok.py",
        ("backbones", "ok.py"),
        "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import transformers\n",
    )


def test_public_facade_lazy_imports_and_symbols() -> None:
    code = """
import sys
import omnispeed

qwen_cfg = {
    "model_type": "qwen2_5_vl",
    "text_config": {"num_hidden_layers": 2, "hidden_size": 64, "intermediate_size": 128, "num_attention_heads": 4},
}
q3vl_cfg = {
    "model_type": "qwen3_vl",
    "vision_config": {"depth": 8, "hidden_size": 64, "intermediate_size": 128, "num_heads": 4, "deepstack_visual_indexes": [1, 3, 5]},
    "text_config": {"num_hidden_layers": 4, "hidden_size": 64, "intermediate_size": 128, "num_attention_heads": 4, "head_dim": 16},
}
omni_cfg = {
    "model_type": "qwen2_5_omni",
    "thinker_config": {
        "vision_config": {"depth": 4, "hidden_size": 64, "intermediate_size": 128, "num_heads": 4, "fullatt_block_indexes": [3]},
        "audio_config": {"encoder_layers": 4, "d_model": 64, "encoder_attention_heads": 4, "encoder_ffn_dim": 128},
        "text_config": {"num_hidden_layers": 4, "hidden_size": 64, "intermediate_size": 128, "num_attention_heads": 4},
    },
}
llava_cfg = {
    "model_type": "llava",
    "architectures": ["LlavaQwenForCausalLM"],
    "num_hidden_layers": 4, "hidden_size": 64, "intermediate_size": 128, "num_attention_heads": 4,
}
for cfg in (qwen_cfg, q3vl_cfg, omni_cfg, llava_cfg):
    plan = omnispeed.bind(cfg, [])
    assert plan.is_noop

for forbidden in ("swift", "lmms_eval", "llava", "transformers", "humming", "triton", "flash_attn"):
    loaded = [m for m in sys.modules if m == forbidden or m.startswith(forbidden + ".")]
    assert not loaded, f"Top-level import or bind() eagerly imported {loaded}"

required = {
    "apply", "bind", "calibrate", "Runtime", "ExecutionPlan", "list_methods", "get_model_spec",
    "register", "Compressor", "SingleSitePruner", "SiteBinding", "SiteContext",
    "ManagedProjection", "OmniSpeedError",
    "Region", "TokenPrune", "KVPrune", "Skip", "Replace", "Quant", "OpImpl", "LayeredCache",
}
assert required.issubset(set(omnispeed.__all__))
assert {
    "token_select", "token_merge", "block_drop",
    "mwop", "bifocal", "shortv", "fastv", "snapkv",
    "window_attention", "low_rank_ffn", "weight_quant",
    "hidden_stats_probe", "attn_mass_probe",
}.issubset(set(omnispeed.list_methods()))
"""
    res = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"Public facade check failed:\n{res.stdout}\n{res.stderr}"


def test_single_file_line_count_policy_and_boundaries(tmp_path: Path) -> None:
    """Use `scripts/check_public.py` as single source of truth for line limits and verify 949/950 + SPDX deduction."""
    cp = _load_check_public()
    # 1. Whole real repository passes the single-source AST + line-count + `llava` import policy:
    assert cp.check_ast_layers_and_sync(REPO_ROOT) == []

    # 2. Boundary checks on an isolated synthetic repo: 949 body lines pass, 950 body lines fail, 2-line SPDX deducted:
    pkg = tmp_path / "omnispeed" / "core"
    pkg.mkdir(parents=True)
    spdx = "# SPDX-License-Identifier: Apache-2.0\n# Copyright 2026 The OmniSpeed Authors\n"
    f_ok = pkg / "edge_ok.py"
    f_ok.write_text(spdx + "x = 1\n" * 949, encoding="utf-8")
    assert cp._count_body_lines(f_ok.read_text(encoding="utf-8")) == 949
    assert cp.check_ast_layers_and_sync(tmp_path) == []

    f_ok.write_text(spdx + "x = 1\n" * 950, encoding="utf-8")
    errs = cp.check_ast_layers_and_sync(tmp_path)
    assert any("single-file limit (950)" in e for e in errs), errs


def test_tests_hygiene_no_process_names_and_no_implicit_cuda() -> None:
    """Prevent slice/review process naming and implicit `.cuda()` calls from returning to CPU test files."""
    bad_file_pat = re.compile(r"^test_m\d+[a-z0-9_]*\.py$", re.I)
    bad_func_pat = re.compile(r"(^test_m\d|blind_review|post_freeze|stage1|stage2|wave3)", re.I)
    tests_dir = REPO_ROOT / "tests"
    violations: list[str] = []

    for py_file in sorted(tests_dir.glob("*.py")):
        if bad_file_pat.match(py_file.name):
            violations.append(f"process-named test file: {py_file.name}")
        src = py_file.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=py_file.name)
        is_gpu_file = py_file.name.endswith("_gpu.py") or py_file.name == "conftest.py" or "pytest.mark.gpu" in src

        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef) and node.name.startswith("test_"):
                if bad_func_pat.search(node.name):
                    violations.append(f"process-named test function: {py_file.name}::{node.name}")
            if not is_gpu_file and py_file.name != "test_architecture_gate.py":
                if isinstance(node, ast.Call):
                    if isinstance(node.func, ast.Attribute) and node.func.attr == "cuda":
                        violations.append(f"implicit .cuda() in CPU test: {py_file.name}:{node.lineno}")
                    for kw in node.keywords:
                        if kw.arg == "device" and isinstance(kw.value, ast.Constant) and isinstance(kw.value.value, str):
                            if kw.value.value.startswith("cuda"):
                                violations.append(f"implicit device='cuda' in CPU test: {py_file.name}:{node.lineno}")
    assert not violations, "Test hygiene violations:\n" + "\n".join(violations)


@pytest.fixture
def compliance_repo(tmp_path):
    """Exercise the target-repository loader without mutating the real worktree."""
    catalog = tmp_path / "omnispeed/compressors/_catalog.py"
    catalog.parent.mkdir(parents=True)
    catalog.write_text((REPO_ROOT / catalog.relative_to(tmp_path)).read_text(encoding="utf-8"), encoding="utf-8")
    (tmp_path / "NOTICE").write_text((REPO_ROOT / "NOTICE").read_text(encoding="utf-8"), encoding="utf-8")
    return _load_check_public(), tmp_path, catalog


@pytest.mark.parametrize(("expression", "copyright", "expected"), [
    ("GPL-3.0-only", True, "GPL-3.0-only"),
    ("Apache-2.0 OR (MIT AND GPL-3.0-only)", True, "GPL-3.0-only"),
    ("Apache-2.0 WITH LLVM-exception", True, "LLVM-exception"),
    ("Apache-2.0", False, "Copyright"),
    ("Apache-2.0 AND", True, "SPDX expression"),
    ("(Apache-2.0 OR MIT) AND (BSD-2-Clause OR BSD-3-Clause)", True, None),
])
def test_license_headers_reject_bad_atoms_without_scanning_comments(compliance_repo, expression, copyright, expected):
    cp, root, _ = compliance_repo
    source = root / "scripts/example.py"
    source.parent.mkdir()
    good = "# SPDX-License-Identifier: Apache-2.0\n# Copyright 2026 The OmniSpeed Authors\n# not GPL\n"
    source.write_text(good, encoding="utf-8")
    assert cp.check_license_and_provenance(root) == []
    source.write_text(
        f"# SPDX-License-Identifier: {expression}\n"
        + (good.splitlines(keepends=True)[1] if copyright else "")
        + "# not GPL\n",
        encoding="utf-8",
    )
    errors = cp.check_license_and_provenance(root)
    if expected:
        assert any(expected in error for error in errors), errors
    else:
        assert errors == []
    source.write_text(good, encoding="utf-8")
    assert cp.check_license_and_provenance(root) == []


@pytest.mark.parametrize(("mutation", "expected"), [
    ("del BUILTIN_METHOD_PROVENANCE", "missing catalog"),
    ('BUILTIN_METHOD_PROVENANCE.pop("tome")', "keys differ"),
    ('BUILTIN_METHOD_PROVENANCE["tome"] = replace(BUILTIN_METHOD_PROVENANCE["tome"], paper="arXiv:xxxxx")', "xxxxx placeholder"),
    ('BUILTIN_METHOD_PROVENANCE["tome"] = replace(BUILTIN_METHOD_PROVENANCE["tome"], paper=" ")', "paper must be nonempty"),
    ('BUILTIN_METHOD_PROVENANCE["tome"] = replace(BUILTIN_METHOD_PROVENANCE["tome"], kind="unknown")', "invalid provenance kind"),
])
def test_method_provenance_rejects_missing_and_placeholder_records(compliance_repo, mutation, expected):
    cp, root, catalog = compliance_repo
    original = catalog.read_text(encoding="utf-8")
    assert cp.check_license_and_provenance(root) == []
    catalog.write_text(original + "\nfrom dataclasses import replace\n" + mutation + "\n", encoding="utf-8")
    errors = cp.check_license_and_provenance(root)
    assert any(expected in error for error in errors), errors
    catalog.write_text(original, encoding="utf-8")
    assert cp.check_license_and_provenance(root) == []


def test_adapted_provenance_requires_upstream_fields_in_notice(compliance_repo):
    cp, root, catalog = compliance_repo
    original = catalog.read_text(encoding="utf-8")
    adapted = '\nfrom dataclasses import replace\nBUILTIN_METHOD_PROVENANCE["tome"] = replace(BUILTIN_METHOD_PROVENANCE["tome"], kind="adapted", upstream_license="MIT", upstream_repo="https://example.org/upstream", upstream_commit="abc123def456")\n'
    catalog.write_text(original + adapted, encoding="utf-8")
    errors = cp.check_license_and_provenance(root)
    assert any("upstream_repo" in error for error in errors)
    assert any("upstream_commit" in error for error in errors)
    (root / "NOTICE").write_text("tome MIT https://example.org/upstream abc123def456\n", encoding="utf-8")
    assert cp.check_license_and_provenance(root) == []
    for old, new, expected in [('"MIT"', '"GPL-3.0-only"', "license whitelist"), ('"abc123def456"', '""', "upstream_commit")]:
        catalog.write_text(original + adapted.replace(old, new), encoding="utf-8")
        assert any(expected in error for error in cp.check_license_and_provenance(root))


@pytest.mark.parametrize("relative", ["_catalog.py", "functional/__init__.py"])
@pytest.mark.parametrize(
    "forbidden",
    [
        "import torch",
        "from torch import Tensor",
        "from omnispeed import core",
        "from .. import core",
        "def lazy():\n    import omnispeed.core",
        "from typing import TYPE_CHECKING\nif TYPE_CHECKING:\n    import torch",
    ],
)
def test_metadata_ast_rejects_heavy_imports(compliance_repo, relative, forbidden):
    cp, root, catalog = compliance_repo
    if relative.startswith("functional/") and forbidden == "from .. import core":
        forbidden = "from ... import core"
    target = catalog.parent / relative
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("# SPDX-License-Identifier: Apache-2.0\n# Copyright 2026 The OmniSpeed Authors\n" + forbidden + "\n", encoding="utf-8")
    assert any("metadata must not import" in error for error in cp.check_license_and_provenance(root))


def test_repository_license_and_provenance_passes() -> None:
    assert _load_check_public().check_license_and_provenance(REPO_ROOT) == []


def test_check_public_hardened_gates(tmp_path: Path) -> None:
    cp = _load_check_public()
    # 1. Legacy root _runtime_*.py rejected
    assert cp._classify_layer(("_runtime_legacy.py",)).startswith("l4_unknown:")
    # 2. `from pkg import submod` cycle caught in L4 DFS
    pkg = tmp_path / "omnispeed" / "_runtime"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("", encoding="utf-8")
    (pkg / "a.py").write_text("from omnispeed._runtime import b\n", encoding="utf-8")
    (pkg / "b.py").write_text("from omnispeed._runtime import a\n", encoding="utf-8")
    errs = cp.check_cycles_and_hooks(tmp_path)
    assert any("L4 cycle forbidden" in e for e in errs), errs
    # 3. Legacy hook arg name (`on_loss(self, loss, outputs)`) rejected even with 3 args
    (pkg / "a.py").write_text("class C:\n    def on_loss(self, loss, outputs):\n        return loss\n", encoding="utf-8")
    (pkg / "b.py").write_text("", encoding="utf-8")
    errs_h = cp.check_cycles_and_hooks(tmp_path)
    assert any("legacy arg name `loss`" in e for e in errs_h), errs_h
    # 4. Broken link in `third_party/README.md` caught
    tp = tmp_path / "third_party"
    tp.mkdir(parents=True)
    (tp / "README.md").write_text("See [dead](../missing_file.md).\n", encoding="utf-8")
    errs_l = cp.check_links_and_hygiene(tmp_path)
    assert any("third_party/README.md" in e and "broken relative link" in e for e in errs_l), errs_l


def test_release_configs_parse_and_bind() -> None:
    """Every YAML recipe under top-level `configs/` must parse and bind against its target backbone."""
    import omnispeed
    from _factories import qwen25_omni_spec, qwen25_vl_spec, qwen35_hybrid_spec

    spec_by_dir = {
        "image": qwen25_vl_spec(num_layers=6),
        "video": qwen25_vl_spec(num_layers=6),
        "audio": qwen25_omni_spec(num_layers=6),
        "omni": qwen25_omni_spec(num_layers=6),
        "hybrid_and_quant": qwen35_hybrid_spec(num_layers=4, hidden_size=256, intermediate_size=512),
    }
    yamls = sorted((REPO_ROOT / "configs").rglob("*.yaml"))
    assert len(yamls) == 8, f"Expected 8 release YAML recipes, found {len(yamls)}: {yamls}"
    for ypath in yamls:
        category = ypath.parent.name
        assert category in spec_by_dir, f"Unexpected configs subdir: {category}"
        recipe = omnispeed.parse_recipe(ypath)
        assert recipe, f"Empty recipe in {ypath}"
        plan = omnispeed.bind(spec_by_dir[category], recipe)
        assert not plan.is_noop, f"Recipe {ypath} bound to noop plan!"


@pytest.mark.parametrize(
    "script_name",
    [
        "05_custom_compressor.py",
        "06_custom_probe_and_operator.py",
        "07_custom_modality_and_backbone.py",
    ],
)
def test_cpu_extensibility_examples_run(script_name: str) -> None:
    """Pure-CPU extensibility example templates (`05-07`) must execute cleanly end-to-end."""
    script_path = REPO_ROOT / "examples" / script_name
    assert script_path.is_file(), f"Missing example script: {script_path}"
    proc = subprocess.run(
        [sys.executable, str(script_path)],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, (
        f"{script_name} failed (rc={proc.returncode}):\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )
