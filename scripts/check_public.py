#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""GPU-free pre-sync architecture, hot-path sync, link, and path-hygiene gate.

Runs in <0.2s using only the Python standard library:
1. AST L0-L5 one-way dependency & cycle check:
   `L0 _kernels <- L1 core <- {L2 backbones, L3 compressors} <- L4 {runtime, _runtime, checkpoint, recipe} <- L5 {cli, integrations}`
   - `L0 _kernels` has zero `omnispeed.*` imports; `L4 _runtime` graph is strictly 0-cycle (DFS).
   - `core` and `compressors` depend ONLY on stdlib, `torch`, and allowed `omnispeed` layers.
   - `backbones` and `compressors` MUST NOT import each other.
   - `backbones` MUST NOT import `transformers` at module top-level (except lazy `_hf_cache.py`).
   - `recipe` MUST NOT import `runtime` or root `omnispeed`.
   - `swift`, `lmms_eval`, `llava` MUST NOT be imported outside `omnispeed/integrations/`.
   - `Compressor` training/calibration hook signatures match the v1.0 contract.
2. AST hot-path GPU->CPU sync check across `omnispeed/`:
   - Forbids `.item()`, `.tolist()`, `.cpu()`, `.numpy()`, `.masked_select()`,
     `.nonzero()`, `.unique()`, `.unique_consecutive()`, `.bincount()`,
     `torch.bincount`, `torch.unique`, `torch.unique_consecutive`, `torch.nonzero`,
     and `torch.tensor(..., device=...)` unless annotated with `# check_public: allow-cold-sync`.
3. Markdown relative link verification across tracked repository documentation.
4. Personal/cluster absolute path & outer-workspace artifact leak scan.
5. SPDX license expressions, method provenance, and zero-torch metadata imports.
"""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import re
import sys

REPO_ROOT = Path(__file__).resolve().parent.parent
PKG_ROOT = REPO_ROOT / "omnispeed"

ALLOWED_STRICT_PKGS = frozenset(sys.stdlib_module_names) | {"torch", "omnispeed", "__future__"}
FORBIDDEN_THIRD_PARTY_OUTSIDE_INTEGRATIONS = frozenset({"swift", "lmms_eval", "llava"})
FORBIDDEN_SYNC_METHODS = frozenset(
    {
        "item",
        "tolist",
        "cpu",
        "numpy",
        "masked_select",
        "nonzero",
        "unique",
        "unique_consecutive",
        "bincount",
    }
)
FORBIDDEN_TORCH_SYNC_FUNCS = frozenset({"bincount", "unique", "unique_consecutive", "nonzero"})

LEAK_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("windows_drive_path", re.compile(r"\b[A-Za-z]:[/\\](?:Users|Workspace|Software|Research|Doc|Tools)\b")),
    ("cluster_comp_path", re.compile(r"/comp/code/")),
    ("cluster_host", re.compile(r"eias-member\.eitech\.edu\.cn|bitahub-[a-z0-9]+")),
    ("outer_workspace_note", re.compile(r"\bAgent-Notes\b|\.dev-vibe\.toml|\.ssh-targets\.toml")),
)

MD_LINK_RE = re.compile(r"\[[^\]]*\]\(([^)]+)\)")


def _classify_layer(rel_parts: tuple[str, ...]) -> str:
    if len(rel_parts) == 1:
        stem = Path(rel_parts[0]).stem
        if stem in ("runtime", "checkpoint"):
            return "l4_runtime"
        if stem in ("recipe", "__init__"):
            return f"l4_{stem}"
        return f"l4_unknown:{stem}"
    sub = rel_parts[0]
    if sub == "_kernels":
        return "l0_kernels"
    if sub == "_runtime":
        return "l4_runtime"
    if sub == "core":
        return "l1_core"
    if sub == "presets":
        return "l1_presets"
    if sub == "backbones":
        return "l2_backbones"
    if sub == "compressors":
        return "l3_compressors"
    if sub in ("cli", "integrations"):
        return f"l5_{sub}"
    return f"unknown:{sub}"


def _is_type_checking_guard(node: ast.If) -> bool:
    test = node.test
    return (isinstance(test, ast.Name) and test.id == "TYPE_CHECKING") or (
        isinstance(test, ast.Attribute) and test.attr == "TYPE_CHECKING"
    )


def _extract_imports(tree: ast.AST, lines: list[str]) -> tuple[list[tuple[int, str, bool]], list[tuple[int, str]]]:
    """Return `(static_or_literal_imports, unresolvable_dynamic_imports)`."""
    results: list[tuple[int, str, bool]] = []
    dyn_errors: list[tuple[int, str]] = []
    importlib_aliases: set[str] = {"importlib"}
    import_module_aliases: set[str] = set()

    def _visit(node: ast.AST, top_level: bool) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, ast.If) and _is_type_checking_guard(child):
                continue
            is_func = isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
            next_top = top_level and (not is_func)
            if isinstance(child, ast.Import):
                for alias in child.names:
                    results.append((child.lineno, alias.name, top_level))
                    if alias.name == "importlib":
                        importlib_aliases.add(alias.asname or "importlib")
            elif isinstance(child, ast.ImportFrom):
                if child.level and child.level > 0:
                    results.append((child.lineno, f"<relative:{child.module or ''}>", top_level))
                elif child.module:
                    results.append((child.lineno, child.module, top_level))
                    for alias in child.names:
                        if alias.name != "*":
                            results.append((child.lineno, f"{child.module}.{alias.name}", top_level))
                        if child.module == "importlib" and alias.name == "import_module":
                            import_module_aliases.add(alias.asname or "import_module")
            elif isinstance(child, ast.Call):
                raw_line = lines[child.lineno - 1] if 0 < child.lineno <= len(lines) else ""
                if "check_public: allow-dynamic-import" not in raw_line:
                    is_dyn = (
                        isinstance(child.func, ast.Name)
                        and (child.func.id == "__import__" or child.func.id in import_module_aliases)
                    ) or (
                        isinstance(child.func, ast.Attribute)
                        and child.func.attr == "import_module"
                        and isinstance(child.func.value, ast.Name)
                        and child.func.value.id in importlib_aliases
                    )
                    if is_dyn:
                        if child.args and isinstance(child.args[0], ast.Constant) and isinstance(child.args[0].value, str):
                            results.append((child.lineno, child.args[0].value, top_level))
                        else:
                            dyn_errors.append((child.lineno, "non-literal dynamic import"))
            _visit(child, next_top)

    _visit(tree, True)
    return results, dyn_errors


def check_source_ast(rel_repo: str, rel_pkg: tuple[str, ...], source: str) -> list[str]:
    """Validate a single module's source text against layer and zero-sync AST rules."""
    errors: list[str] = []
    layer = _classify_layer(rel_pkg)
    if "unknown:" in layer:
        errors.append(f"{rel_repo}:1: unrecognized package layer `{layer}`.")
        return errors

    lines = source.splitlines()
    tree = ast.parse(source, filename=rel_repo)
    imports, dyn_errs = _extract_imports(tree, lines)
    for lineno, desc in dyn_errs:
        errors.append(f"{rel_repo}:{lineno}: forbidden {desc} without `# check_public: allow-dynamic-import`.")

    is_hf_cache_bridge = rel_pkg == ("backbones", "_hf_cache.py")

    for lineno, mod, is_top in imports:
        if mod.startswith("<relative:"):
            errors.append(f"{rel_repo}:{lineno}: relative import forbidden; use absolute `omnispeed.*`.")
            continue

        root_pkg = mod.split(".")[0]
        if root_pkg == "src" and rel_repo != "omnispeed/integrations/_uni3sim_worker.py":
            errors.append(
                f"{rel_repo}:{lineno}: forbidden `src` (`Uni³Sim`) import in host package; `from src.*` is strictly confined to isolated subprocess `omnispeed/integrations/_uni3sim_worker.py`."
            )
        if root_pkg in FORBIDDEN_THIRD_PARTY_OUTSIDE_INTEGRATIONS and layer != "l5_integrations":
            errors.append(
                f"{rel_repo}:{lineno}: `{mod}` may only be imported lazily inside `omnispeed/integrations/`."
            )

        if layer == "l0_kernels":
            if root_pkg == "omnispeed":
                errors.append(f"{rel_repo}:{lineno}: L0 `_kernels/` must not import `omnispeed.*` (`{mod}`).")
            elif is_top and root_pkg not in (ALLOWED_STRICT_PKGS - {"omnispeed"}):
                errors.append(f"{rel_repo}:{lineno}: L0 `_kernels/` must not import external package `{root_pkg}` at top-level.")
            elif not is_top and root_pkg not in ((ALLOWED_STRICT_PKGS - {"omnispeed"}) | {"triton"}):
                errors.append(f"{rel_repo}:{lineno}: L0 `_kernels/` may only lazy-import `triton`, not `{root_pkg}`.")
        elif layer == "l1_core":
            if root_pkg not in ALLOWED_STRICT_PKGS:
                errors.append(f"{rel_repo}:{lineno}: L1 `core/` must not import external package `{root_pkg}`.")
            elif root_pkg == "omnispeed" and not (
                mod in ("omnispeed.core", "omnispeed._kernels")
                or mod.startswith("omnispeed.core.")
                or mod.startswith("omnispeed._kernels.")
            ):
                errors.append(f"{rel_repo}:{lineno}: L1 `core/` cannot import higher layer `{mod}`.")
        elif layer == "l1_presets":
            if root_pkg not in ((ALLOWED_STRICT_PKGS - {"torch"}) | {"yaml"}):
                errors.append(f"{rel_repo}:{lineno}: `presets/` must not import external package `{root_pkg}`.")
            elif root_pkg == "omnispeed" and not (
                mod in ("omnispeed.core", "omnispeed.presets")
                or mod.startswith("omnispeed.core.")
                or mod.startswith("omnispeed.presets.")
            ):
                errors.append(f"{rel_repo}:{lineno}: `presets/` cannot import `{mod}`.")
        elif layer == "l2_backbones":
            if is_top and not is_hf_cache_bridge and root_pkg not in ALLOWED_STRICT_PKGS:
                errors.append(
                    f"{rel_repo}:{lineno}: L2 `backbones/` must not import external package `{root_pkg}` at module top-level."
                )
            if root_pkg == "omnispeed" and not (
                mod in ("omnispeed.core", "omnispeed.backbones", "omnispeed._kernels")
                or mod.startswith("omnispeed.core.")
                or mod.startswith("omnispeed.backbones.")
                or mod.startswith("omnispeed._kernels.")
            ):
                errors.append(
                    f"{rel_repo}:{lineno}: L2 `backbones/` cannot import `{mod}` (backbones _|_ compressors, no L4/L5)."
                )
        elif layer == "l3_compressors":
            if root_pkg not in ALLOWED_STRICT_PKGS:
                errors.append(
                    f"{rel_repo}:{lineno}: L3 `compressors/` must not import external package `{root_pkg}`."
                )
            elif root_pkg == "omnispeed" and not (
                mod in ("omnispeed.core", "omnispeed.presets", "omnispeed.compressors", "omnispeed._kernels")
                or mod.startswith("omnispeed.core.")
                or mod.startswith("omnispeed.presets.")
                or mod.startswith("omnispeed.compressors.")
                or mod.startswith("omnispeed._kernels.")
            ):
                errors.append(
                    f"{rel_repo}:{lineno}: L3 `compressors/` cannot import `{mod}` (backbones _|_ compressors, no L4/L5)."
                )
        elif layer == "l4_recipe":
            if is_top and root_pkg not in (ALLOWED_STRICT_PKGS | {"yaml"}):
                errors.append(f"{rel_repo}:{lineno}: `recipe.py` must not import external package `{root_pkg}` at module top-level.")
            if (
                mod == "omnispeed"
                or mod.startswith("omnispeed.runtime")
                or mod.startswith("omnispeed._runtime")
                or mod.startswith("omnispeed.backbones")
                or mod.startswith("omnispeed.cli")
                or mod.startswith("omnispeed.integrations")
            ):
                errors.append(f"{rel_repo}:{lineno}: `recipe.py` cannot import `{mod}`.")
        elif layer == "l4_runtime":
            if is_top and root_pkg not in ALLOWED_STRICT_PKGS:
                errors.append(f"{rel_repo}:{lineno}: L4 `runtime` must not import external package `{root_pkg}` at module top-level.")
            if mod == "omnispeed" or mod.startswith("omnispeed.cli") or mod.startswith("omnispeed.integrations"):
                errors.append(f"{rel_repo}:{lineno}: `runtime.py` cannot import `{mod}`.")
        elif layer == "l4___init__":
            if is_top and root_pkg not in ALLOWED_STRICT_PKGS:
                errors.append(f"{rel_repo}:{lineno}: `omnispeed/__init__.py` must not import external package `{root_pkg}` at module top-level.")
            if mod.startswith("omnispeed.cli") or mod.startswith("omnispeed.integrations"):
                errors.append(f"{rel_repo}:{lineno}: `omnispeed/__init__.py` cannot import L5 `{mod}`.")
        elif layer == "l5_integrations":
            if mod == "omnispeed.cli" or mod.startswith("omnispeed.cli."):
                errors.append(f"{rel_repo}:{lineno}: L5 `integrations/` must not import `omnispeed.cli` (`{mod}`).")
            if mod == "omnispeed._runtime" or mod.startswith("omnispeed._runtime."):
                errors.append(f"{rel_repo}:{lineno}: L5 `integrations/` must not import internal `omnispeed._runtime.*` (`{mod}`).")
        elif layer == "l5_cli":
            if mod == "omnispeed._runtime" or mod.startswith("omnispeed._runtime."):
                errors.append(f"{rel_repo}:{lineno}: L5 `cli/` must not import internal `omnispeed._runtime.*` (`{mod}`).")

    if layer == "l2_backbones":
        for node in ast.walk(tree):
            if not isinstance(node, ast.Attribute):
                continue
            attr = node.attr
            if not (attr.startswith("_") and not attr.startswith("__")):
                continue
            val = node.value
            if (isinstance(val, ast.Name) and val.id in ("rt", "runtime", "active_rt")) or (
                isinstance(val, ast.Attribute) and val.attr in ("_rt", "_runtime")
            ):
                errors.append(
                    f"{rel_repo}:{node.lineno}: forbidden private runtime access `{ast.unparse(val)}.{attr}` inside `omnispeed/backbones/`; use explicit `Runtime` methods."
                )

    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "set_sync_debug_mode":
            errors.append(
                f"{rel_repo}:{node.lineno}: forbidden `set_sync_debug_mode()` call in production code."
            )

    if layer == "l3_compressors":
        for node in ast.walk(tree):
            if not isinstance(node, ast.Attribute):
                continue
            attr = node.attr
            if not (attr.startswith("_") and not attr.startswith("__")):
                continue
            if isinstance(node.value, ast.Name) and node.value.id in ("self", "cls"):
                continue
            if isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name) and node.value.func.id == "super":
                continue
            val_src = ast.unparse(node.value)
            if val_src.startswith("torch.ops.") or (
                val_src == "torch" and attr in ("_weight_int4pack_mm", "_convert_weight_to_int4pack", "_assert_async")
            ):
                continue
            errors.append(
                f"{rel_repo}:{node.lineno}: forbidden private attribute access `{val_src}.{attr}` inside `omnispeed/compressors/`; use public `PrepareContext / SiteContext` contracts."
            )

    if layer != "l5_cli":
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            lineno = node.lineno
            raw_line = lines[lineno - 1] if 0 < lineno <= len(lines) else ""
            if "check_public: allow-cold-sync" in raw_line:
                continue
            if isinstance(node.func, ast.Name) and node.func.id in FORBIDDEN_TORCH_SYNC_FUNCS:
                errors.append(
                    f"{rel_repo}:{lineno}: forbidden implicit-sync call `{node.func.id}()` in hot-path package."
                )
                continue
            if not isinstance(node.func, ast.Attribute):
                continue
            attr = node.func.attr
            if attr in FORBIDDEN_SYNC_METHODS:
                errors.append(
                    f"{rel_repo}:{lineno}: forbidden GPU->CPU sync call `.{attr}()` in hot-path package."
                )
            elif (
                attr in FORBIDDEN_TORCH_SYNC_FUNCS
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "torch"
            ):
                errors.append(
                    f"{rel_repo}:{lineno}: forbidden implicit-sync op `torch.{attr}()` in hot-path package."
                )
            elif (
                attr in ("tensor", "as_tensor")
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "torch"
                and any(kw.arg == "device" for kw in node.keywords)
            ):
                errors.append(
                    f"{rel_repo}:{lineno}: `torch.{attr}(..., device=...)` triggers H2D sync on CUDA; "
                    "use `torch.full` / `torch.zeros` / `torch.ones` or `# check_public: allow-cold-sync`."
                )
            elif (
                attr == "get"
                and rel_repo != "omnispeed/core/layout.py"
                and any(
                    k in ast.unparse(node.func.value)
                    for k in (
                        "host_modality_counts",
                        "host_unprotected_modality_counts",
                        "host_sample_modality_counts",
                        "host_sample_unprotected_modality_counts",
                    )
                )
            ):
                errors.append(
                    f"{rel_repo}:{lineno}: direct `.get()` on `host_*modality_counts` is forbidden outside `core/layout.py`; "
                    "use `ModalityMap.count(...)` or `ModalityMap.any_present(...)`."
                )
    return errors


def _count_body_lines(src_txt: str) -> int:
    """Count source lines excluding up to 2 leading SPDX/Copyright legal header lines."""
    source_lines = src_txt.splitlines()
    offset = int(bool(source_lines and source_lines[0].startswith("#!")))
    deduct = 0
    for line in source_lines[offset : offset + 2]:
        if line.startswith("# SPDX-License-Identifier:") or re.match(r"#\s*Copyright\b", line):
            deduct += 1
        else:
            break
    return len(source_lines) - deduct


def check_ast_layers_and_sync(repo_root: Path = REPO_ROOT) -> list[str]:
    errors: list[str] = []
    pkg_root = repo_root / "omnispeed"
    for py_file in sorted(pkg_root.rglob("*.py")):
        rel_pkg = py_file.relative_to(pkg_root).parts
        rel_repo = py_file.relative_to(repo_root).as_posix()
        source = py_file.read_text(encoding="utf-8")
        errors.extend(check_source_ast(rel_repo, rel_pkg, source))
    m3b_adapters = {
        "omnispeed/backbones/qwen3_vl.py",
        "omnispeed/backbones/qwen25_omni.py",
        "omnispeed/backbones/llava_ov.py",
        "omnispeed/backbones/qwen3_vl_moe.py",
        "omnispeed/backbones/qwen3_omni_moe.py",
    }
    for py_file in sorted(repo_root.rglob("*.py")):
        rel_parts = py_file.relative_to(repo_root).parts
        if any(p in (".git", "third_party", "__pycache__", ".pytest_cache", "outputs") or p.endswith(".egg-info") for p in rel_parts):
            continue
        rel_repo = py_file.relative_to(repo_root).as_posix()
        src_txt = py_file.read_text(encoding="utf-8")
        n_lines = _count_body_lines(src_txt)
        limit = (
            250
            if rel_repo == "omnispeed/integrations/lmms_eval.py"
            else (550 if rel_repo in m3b_adapters else (900 if rel_repo == "omnispeed/backbones/qwen25_vl.py" else 950))
        )
        if n_lines >= limit:
            errors.append(f"{rel_repo}: {n_lines} lines >= single-file limit ({limit}).")
        if rel_repo.startswith("omnispeed/backbones/"):
            for node in ast.walk(ast.parse(src_txt, filename=rel_repo)):
                if isinstance(node, ast.Import) and any(a.name == "llava" or a.name.startswith("llava.") for a in node.names):
                    errors.append(f"{rel_repo}:{node.lineno}: forbidden `llava` import inside `omnispeed/backbones/`.")
                elif isinstance(node, ast.ImportFrom) and node.module and (node.module == "llava" or node.module.startswith("llava.")):
                    errors.append(f"{rel_repo}:{node.lineno}: forbidden `llava` import inside `omnispeed/backbones/`.")
    return errors


def _iter_repo_files(repo_root: Path) -> list[Path]:
    out: list[Path] = []
    for p in sorted(repo_root.rglob("*")):
        rel_parts = p.relative_to(repo_root).parts
        if rel_parts and rel_parts[0] == "third_party":
            if len(rel_parts) == 2 and p.is_file() and p.suffix.lower() == ".md":
                out.append(p)
            continue
        if any(
            part in (".git", "__pycache__", ".pytest_cache", "outputs")
            or part.endswith(".egg-info")
            for part in rel_parts
        ):
            continue
        if p.name == ".env":
            continue
        if p.is_file():
            out.append(p)
    return out


def check_links_and_hygiene(repo_root: Path = REPO_ROOT) -> list[str]:
    errors: list[str] = []
    self_rel = (
        Path(__file__).resolve().relative_to(repo_root).as_posix()
        if Path(__file__).resolve().is_relative_to(repo_root)
        else "scripts/check_public.py"
    )

    for fpath in _iter_repo_files(repo_root):
        rel = fpath.relative_to(repo_root).as_posix()
        try:
            text = fpath.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue

        if rel != self_rel:
            for label, pat in LEAK_PATTERNS:
                m = pat.search(text)
                if m is not None:
                    errors.append(f"{rel}: leaked {label} pattern {m.group(0)!r}.")

        if fpath.suffix.lower() == ".md":
            stripped = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
            for m in MD_LINK_RE.finditer(stripped):
                target = m.group(1).strip().split()[0]
                if not target or target.startswith(("#", "http://", "https://", "mailto:")):
                    continue
                clean_target = target.split("#")[0]
                if not clean_target:
                    continue
                resolved = (fpath.parent / clean_target).resolve()
                if not resolved.exists():
                    errors.append(f"{rel}: broken relative link `{target}`.")

    forbidden_repo_dirs = ("Agent-Notes", "Design", ".tmp")
    for dname in forbidden_repo_dirs:
        if (repo_root / dname).exists():
            errors.append(f"Outer-workspace directory `{dname}/` must not exist inside project repository.")

    return errors


ALLOWED_SOURCE_LICENSES = frozenset({"Apache-2.0", "MIT", "BSD-2-Clause", "BSD-3-Clause"})


def _spdx_license_ids(expression: str) -> set[str]:
    """Tokenize a parenthesized SPDX expression; reject missing atoms/operators and WITH exceptions."""
    atoms: set[str] = set()
    depth = 0
    expect_atom = True
    for token in re.findall(r"[()]|[^\s()]+", expression):
        if token == "(" and expect_atom:
            depth += 1
        elif token == ")" and not expect_atom and depth:
            depth -= 1
        elif token == "WITH":
            raise ValueError(f"SPDX WITH exception not allowed: {expression!r}")
        elif token in {"AND", "OR"} and not expect_atom:
            expect_atom = True
        elif token not in {"(", ")", "AND", "OR", "WITH"} and expect_atom:
            atoms.add(token)
            expect_atom = False
        else:
            raise ValueError("malformed SPDX expression")
    if expect_atom or depth:
        raise ValueError("incomplete SPDX expression")
    return atoms


def _check_metadata_imports(rel: str, source: str) -> list[str]:
    """Check every static import, including function bodies and TYPE_CHECKING."""
    errors: list[str] = []
    package = rel.removesuffix(".py").replace("/", ".").rsplit(".", 1)[0]
    for node in ast.walk(ast.parse(source, filename=rel)):
        modules: list[str] = []
        if isinstance(node, ast.Import):
            modules = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            module = node.module or ""
            if node.level:
                module = importlib.util.resolve_name("." * node.level + module, package)
            modules = [module, *(f"{module}.{alias.name}" for alias in node.names)]
        if any(m == "torch" or m.startswith("torch.") or m == "omnispeed.core" or m.startswith("omnispeed.core.") for m in modules):
            errors.append(f"{rel}:{node.lineno}: metadata must not import torch or omnispeed.core.")
    return errors


def check_license_and_provenance(repo_root: Path = REPO_ROOT) -> list[str]:
    """Validate source headers and load the target repository's stdlib-only catalog."""
    errors: list[str] = []
    for path in _iter_repo_files(repo_root):
        rel = path.relative_to(repo_root)
        if path.suffix != ".py" or rel.parts[0] not in {"omnispeed", "scripts", "tests"}:
            continue
        header = path.read_text(encoding="utf-8").splitlines()[:5]
        expressions = [m.group(1) for line in header if (m := re.fullmatch(r"# SPDX-License-Identifier:\s*(.*)", line))]
        if not expressions:
            errors.append(f"{rel.as_posix()}: missing SPDX-License-Identifier in first 5 lines.")
        elif len(expressions) > 1:
            errors.append(f"{rel.as_posix()}: multiple SPDX-License-Identifier lines in header.")
        for expression in expressions:
            try:
                unsupported = _spdx_license_ids(expression) - ALLOWED_SOURCE_LICENSES
            except ValueError as exc:
                errors.append(f"{rel.as_posix()}: {exc}: {expression!r}.")
            else:
                if unsupported:
                    errors.append(f"{rel.as_posix()}: SPDX license(s) not allowed: {sorted(unsupported)}.")
        if not any(re.match(r"#\s*Copyright\b", line) for line in header):
            errors.append(f"{rel.as_posix()}: missing Copyright in first 5 lines.")

    catalog_rel = "omnispeed/compressors/_catalog.py"
    catalog_source = None
    for rel in (catalog_rel, "omnispeed/compressors/functional/__init__.py"):
        path = repo_root / rel
        if not path.is_file():
            if rel == catalog_rel:
                errors.append(f"{rel}: missing provenance catalog.")
            continue
        source = path.read_text(encoding="utf-8")
        try:
            import_errors = _check_metadata_imports(rel, source)
        except (SyntaxError, ImportError, ValueError) as exc:
            errors.append(f"{rel}: invalid metadata module: {exc}.")
            continue
        errors.extend(import_errors)
        if rel == catalog_rel and not import_errors:
            catalog_source = source
    if catalog_source is None:
        return errors

    # Execute fresh source, not a cached pyc or the caller's installed catalog.
    module_name = "_omnispeed_provenance_gate"
    previous = sys.modules.get(module_name)
    try:
        spec = importlib.util.spec_from_file_location(module_name, repo_root / catalog_rel)
        assert spec is not None and spec.loader is not None
        catalog = importlib.util.module_from_spec(spec)
        sys.modules[module_name] = catalog  # dataclasses resolves postponed annotations here.
        exec(compile(catalog_source, str(repo_root / catalog_rel), "exec"), catalog.__dict__)
    except Exception as exc:
        errors.append(f"{catalog_rel}: cannot load provenance catalog: {exc}.")
        return errors
    finally:
        if previous is None:
            sys.modules.pop(module_name, None)
        else:
            sys.modules[module_name] = previous

    methods = getattr(catalog, "BUILTIN_COMPRESSOR_CATALOG", None)
    provenance = getattr(catalog, "BUILTIN_METHOD_PROVENANCE", None)
    record_type = getattr(catalog, "MethodProvenance", None)
    if not isinstance(methods, dict) or not isinstance(provenance, dict) or not isinstance(record_type, type):
        errors.append(f"{catalog_rel}: missing catalog, BUILTIN_METHOD_PROVENANCE or MethodProvenance.")
        return errors
    if methods.keys() != provenance.keys():
        errors.append(f"{catalog_rel}: catalog/provenance keys differ: missing={sorted(methods.keys() - provenance.keys())}, extra={sorted(provenance.keys() - methods.keys())}.")
    notice_path = repo_root / "NOTICE"
    notice = notice_path.read_text(encoding="utf-8") if notice_path.is_file() else ""
    for key, entry in provenance.items():
        label = f"{catalog_rel}:{key}"
        if not isinstance(entry, record_type):
            errors.append(f"{label}: expected MethodProvenance record.")
            continue
        if entry.method_key != key:
            errors.append(f"{label}: method_key does not match registry key.")
        if entry.kind not in {"original", "clean_room", "adapted"}:
            errors.append(f"{label}: invalid provenance kind {entry.kind!r}.")
        if entry.kind in {"clean_room", "adapted"}:
            if not isinstance(entry.paper, str) or not entry.paper.strip() or "xxxxx" in entry.paper.lower():
                errors.append(f"{label}: paper must be nonempty and contain no xxxxx placeholder.")
        if entry.kind == "adapted":
            if entry.upstream_license not in ALLOWED_SOURCE_LICENSES:
                errors.append(f"{label}: adapted upstream_license must be in the license whitelist.")
            for field, value in (("method_key", key), ("upstream_license", entry.upstream_license), ("upstream_repo", entry.upstream_repo), ("upstream_commit", entry.upstream_commit)):
                if not isinstance(value, str) or not value.strip() or value not in notice:
                    errors.append(f"{label}: adapted {field} must be nonempty and recorded in NOTICE.")
    return errors


FROZEN_FACADE_EXPORTS: frozenset[str] = frozenset({
    "ALL_ACTIVE", "Action", "AttnScoreQuery", "AuxModelSpec", "Compressor", "DECODE_ONLY",
    "ExecutionPlan", "INFER_ALL", "IndexSelection", "KVPrune", "LayeredCache", "LossContext",
    "ManagedProjection", "MediaGeometry", "Modality", "ModalityId", "ModalityMap", "ModelSpec",
    "OmniSpeedError", "OpImpl", "OutputAlignment", "PREFILL_AND_TRAIN", "PREFILL_ONLY",
    "PrepareContext", "Quant", "Region", "Replace", "RequestContext", "Runtime", "SignalKey",
    "SingleSitePruner", "SiteBinding", "SiteContext", "Skip", "TRAIN_ONLY", "TokenPrune",
    "TrainContext", "apply", "bind", "calibrate", "dump_recipe", "export_compressed_tensors",
    "get_modality", "get_model_spec", "list_methods", "list_modalities", "load_compressed",
    "parse_recipe", "register", "register_modality", "save_compressed",
})

FROZEN_CLASS_PUBLIC_METHODS: dict[tuple[str, str], tuple[str, ...]] = {
    ("omnispeed/core/compressor.py", "Compressor"): (
        "bindings", "on_prepare", "on_teardown", "on_calibrate_start", "on_calibrate_end",
        "on_train_step_start", "on_loss", "on_before_optimizer_step", "on_after_optimizer_step",
        "on_request_start", "on_request_end", "on_pre_site", "on_post_site", "on_site_grad",
        "aux_models", "knobs", "set_knobs",
    ),
    ("omnispeed/core/_prepare.py", "PrepareContext"): (
        "get_module", "has_projection", "get_projection", "replace_submodule", "attach_submodule",
        "register_operator", "get_operator", "unregister_operator", "register_factor_projection",
        "unregister_projection", "aux_model",
    ),
    ("omnispeed/core/state.py", "RequestContext"): (
        "state_for", "publish_result", "publish_query_weights", "aux_model", "run_auxiliary",
    ),
    ("omnispeed/core/state.py", "SiteContext"): (
        "has_signal", "signal", "layer_kv_length", "publish_result", "publish_query_weights",
        "record_trainable", "add_aux_loss", "run_layers", "readout_logprobs", "readout_topk",
        "set_step_artifact", "get_step_artifact",
    ),
    ("omnispeed/core/types.py", "TokenPrune"): ("select", "merge", "mix", "restore"),
    ("omnispeed/backbones/spec.py", "ModelSpec"): ("to_dict",),
    ("omnispeed/runtime.py", "Runtime"): (
        "remove", "disabled", "teacher_scope", "auxiliary_scope", "output_scope",
        "align_to_output", "project_to_layout", "finish_backward", "update_knobs",
        "export_recipe", "online_stats", "drain_records", "write_stats_shard",
    ),
}

FROZEN_DATACLASS_FIELDS: dict[tuple[str, str], tuple[str, ...]] = {
    ("omnispeed/core/compressor.py", "SiteBinding"): (
        "site", "phases", "timing", "mode", "signals", "static_actions", "declared_effects", "rounds", "autograd",
    ),
    ("omnispeed/core/_prepare.py", "PrepareContext"): ("spec", "prepared_state", "layer_scope", "compressor_idx"),
    ("omnispeed/core/types.py", "Region"): (
        "target", "token_scope", "query_scope", "kv_scope", "heads", "state_groups", "channels", "channel_axis", "experts",
    ),
    ("omnispeed/core/types.py", "TokenPrune"): (
        "kind", "keep_indices", "src_to_dst", "weights", "rep_indices", "num_out", "restore_from_site",
        "position_policy", "repack_merger_unit", "normalize_weights", "row_idx", "col_idx",
        "sample_counts", "media_counts", "chunk_counts", "modality_counts", "sample_modality_counts",
    ),
    ("omnispeed/core/types.py", "KVPrune"): (
        "kind", "keep_indices", "src_to_dst", "weights", "num_out", "layer_indices",
        "heads", "timing", "call_key", "batch_aligned", "sample_counts", "visibility",
    ),
    ("omnispeed/core/types.py", "Skip"): ("region", "kv_mode"),
    ("omnispeed/core/types.py", "Replace"): ("region", "replace_kind", "variant", "params", "effective_state"),
    ("omnispeed/core/types.py", "Quant"): (
        "target_kind", "bits", "group_size", "symmetric", "region", "projections", "scheme", "params",
    ),
}


def _extract_dunder_all(tree: ast.AST) -> set[str] | None:
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "__all__" and isinstance(node.value, (ast.List, ast.Tuple)):
                    return {elt.value for elt in node.value.elts if isinstance(elt, ast.Constant) and isinstance(elt.value, str)}
    return None


def check_public_api_snapshot(repo_root: Path = REPO_ROOT) -> list[str]:
    """Candidate-Freeze public API export & method-contract gate."""
    errors: list[str] = []
    init_path = repo_root / "omnispeed" / "__init__.py"
    if init_path.is_file():
        all_set = _extract_dunder_all(ast.parse(init_path.read_text(encoding="utf-8"), filename="omnispeed/__init__.py"))
        if all_set is None:
            errors.append("omnispeed/__init__.py: missing `__all__` tuple/list.")
        else:
            missing = sorted(FROZEN_FACADE_EXPORTS - all_set)
            if missing:
                errors.append(f"omnispeed/__init__.py: broke frozen public API exports (missing {missing}).")

    for (rel_file, cls_name), req_methods in FROZEN_CLASS_PUBLIC_METHODS.items():
        fpath = repo_root / rel_file
        if not fpath.is_file():
            errors.append(f"{rel_file}: frozen contract file missing.")
            continue
        tree = ast.parse(fpath.read_text(encoding="utf-8"), filename=rel_file)
        cls_node = next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls_name), None)
        if cls_node is None:
            errors.append(f"{rel_file}: frozen public class `{cls_name}` missing.")
            continue
        defined = {
            n.name for n in cls_node.body if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))
        } | {
            t.id
            for n in cls_node.body
            if isinstance(n, ast.Assign)
            for t in n.targets
            if isinstance(t, ast.Name)
        }
        missing_m = [m for m in req_methods if m not in defined]
        if missing_m:
            errors.append(f"{rel_file}:{cls_name}: missing frozen public method(s) {missing_m}.")

    for (rel_file, cls_name), req_fields in FROZEN_DATACLASS_FIELDS.items():
        fpath = repo_root / rel_file
        if not fpath.is_file():
            continue
        tree = ast.parse(fpath.read_text(encoding="utf-8"), filename=rel_file)
        cls_node = next((n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls_name), None)
        if cls_node is None:
            continue
        ann_fields = {
            n.target.id
            for n in cls_node.body
            if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name)
        }
        missing_f = [f for f in req_fields if f not in ann_fields]
        if missing_f:
            errors.append(f"{rel_file}:{cls_name}: missing frozen public dataclass field(s) {missing_f}.")
    return errors


_ALLOWED_INTRA_CYCLE_EDGES: frozenset[tuple[str, str]] = frozenset({
    ("omnispeed.core._layout_ops", "omnispeed.core.layout"),
    ("omnispeed.core.layout", "omnispeed.core._layout_ops"),
    ("omnispeed.core._layout_ops", "omnispeed.core.types"),
    ("omnispeed.core.layout", "omnispeed.core.types"),
    ("omnispeed.core.types", "omnispeed.core._layout_ops"),
    ("omnispeed.core.cache", "omnispeed.core.state"),
    ("omnispeed.core.state", "omnispeed.core.cache"),
    ("omnispeed.backbones._mm_streams", "omnispeed.backbones._qwen_mm_common"),
    ("omnispeed.backbones._qwen_mm_common", "omnispeed.backbones._mm_streams"),
    ("omnispeed.integrations.ms_swift", "omnispeed.integrations.ms_swift_rl"),
    ("omnispeed.integrations.ms_swift_rl", "omnispeed.integrations.ms_swift"),
})

_EXPECTED_HOOK_ARITY: dict[str, int] = {
    "on_train_step_start": 2,
    "on_loss": 3,
    "on_before_optimizer_step": 2,
    "on_after_optimizer_step": 2,
    "on_site_grad": 3,
    "on_calibrate_start": 2,
    "on_calibrate_end": 2,
}


_FORBIDDEN_HOOK_ARG1: dict[str, frozenset[str]] = {
    "on_train_step_start": frozenset({"step"}),
    "on_loss": frozenset({"loss"}),
    "on_before_optimizer_step": frozenset({"step"}),
    "on_after_optimizer_step": frozenset({"step"}),
    "on_calibrate_start": frozenset({"model"}),
    "on_calibrate_end": frozenset({"model"}),
}


def check_cycles_and_hooks(repo_root: Path = REPO_ROOT) -> list[str]:
    """Enforce L4 0-cycle DFS, exact-edge intra-package cycle baseline, and Compressor hook signatures."""
    errors: list[str] = []
    pkg_root = repo_root / "omnispeed"
    edges: dict[str, set[str]] = {}
    for py_f in sorted(pkg_root.rglob("*.py")):
        rel = py_f.relative_to(pkg_root).with_suffix("").parts
        is_init = rel[-1] == "__init__"
        mod = "omnispeed" if rel == ("__init__",) else "omnispeed." + ".".join(rel[:-1] if is_init else rel)
        pkg_ctx = mod if is_init else mod.rsplit(".", 1)[0]
        tree = ast.parse(py_f.read_text(encoding="utf-8"), filename=str(py_f))
        deps: set[str] = set()
        for n in ast.walk(tree):
            if isinstance(n, ast.ImportFrom):
                base = n.module or ""
                if n.level:
                    try:
                        base = importlib.util.resolve_name("." * n.level + base, pkg_ctx)
                    except ValueError:
                        continue
                if base.startswith("omnispeed"):
                    deps.add(base)
                    for a in n.names:
                        if a.name != "*":
                            deps.add(f"{base}.{a.name}")
            elif isinstance(n, ast.Import):
                for a in n.names:
                    if a.name.startswith("omnispeed"):
                        deps.add(a.name)
        edges[mod] = deps

    def _sccs(nodes: set[str]) -> list[list[str]]:
        idx_c = 0
        stk: list[str] = []
        on_s: set[str] = set()
        ind: dict[str, int] = {}
        low: dict[str, int] = {}
        out: list[list[str]] = []

        def _dfs(v: str) -> None:
            nonlocal idx_c
            ind[v] = low[v] = idx_c
            idx_c += 1
            stk.append(v)
            on_s.add(v)
            for w in edges.get(v, ()):
                if w not in nodes:
                    continue
                if w not in ind:
                    _dfs(w)
                    low[v] = min(low[v], low[w])
                elif w in on_s:
                    low[v] = min(low[v], ind[w])
            if low[v] == ind[v]:
                comp: list[str] = []
                while True:
                    w = stk.pop()
                    on_s.remove(w)
                    comp.append(w)
                    if w == v:
                        break
                if len(comp) > 1:
                    out.append(sorted(comp))

        for v in sorted(nodes):
            if v not in ind:
                _dfs(v)
        return out

    l4_nodes = {m for m in edges if m.startswith("omnispeed._runtime") or m in ("omnispeed.runtime", "omnispeed.checkpoint")}
    for comp in _sccs(l4_nodes):
        errors.append(f"L4 cycle forbidden (0-cycle DFS gate): {' <-> '.join(comp)}.")

    for grp, pfx in (("core", "omnispeed.core"), ("backbones", "omnispeed.backbones"), ("compressors", "omnispeed.compressors"), ("cli", "omnispeed.cli"), ("integrations", "omnispeed.integrations")):
        g_nodes = {m for m in edges if m == pfx or m.startswith(pfx + ".")}
        for comp in _sccs(g_nodes):
            c_set = set(comp)
            bad = [(u, v) for u in comp for v in sorted(edges[u] & c_set) if (u, v) not in _ALLOWED_INTRA_CYCLE_EDGES]
            if bad:
                errors.append(f"New intra-package cycle in `{grp}` outside exact-edge whitelist: {bad}.")

    for scan_dir in (pkg_root, repo_root / "tests"):
        if not scan_dir.is_dir():
            continue
        for py_f in sorted(scan_dir.rglob("*.py")):
            rel_s = py_f.relative_to(repo_root).as_posix()
            tree = ast.parse(py_f.read_text(encoding="utf-8"), filename=rel_s)
            for cls_n in ast.walk(tree):
                if not isinstance(cls_n, ast.ClassDef):
                    continue
                for stmt in cls_n.body:
                    if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and stmt.name in _EXPECTED_HOOK_ARITY:
                        if stmt.args.vararg is not None:
                            continue
                        pos_args = [*stmt.args.posonlyargs, *stmt.args.args]
                        n_pos = len(pos_args)
                        exp = _EXPECTED_HOOK_ARITY[stmt.name]
                        if n_pos != exp:
                            errors.append(
                                f"{rel_s}:{stmt.lineno}: `{cls_n.name}.{stmt.name}` has {n_pos} positional arg(s), expected {exp}."
                            )
                        elif n_pos >= 2 and pos_args[1].arg in _FORBIDDEN_HOOK_ARG1.get(stmt.name, frozenset()):
                            errors.append(
                                f"{rel_s}:{stmt.lineno}: `{cls_n.name}.{stmt.name}` uses legacy arg name `{pos_args[1].arg}`; expected context object."
                            )
    return errors


def _run_release_checks(repo_root: Path) -> list[str]:
    helper = Path(__file__).resolve().parent / "_check_release.py"
    if not helper.is_file():
        return []
    spec = importlib.util.spec_from_file_location("_omnispeed_check_release", helper)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return list(mod.check_release_hygiene(repo_root, _iter_repo_files(repo_root)))


def run_all_checks(repo_root: Path = REPO_ROOT) -> list[str]:
    return [
        *check_ast_layers_and_sync(repo_root),
        *check_cycles_and_hooks(repo_root),
        *check_links_and_hygiene(repo_root),
        *check_public_api_snapshot(repo_root),
        *check_license_and_provenance(repo_root),
        *_run_release_checks(repo_root),
    ]


def main() -> int:
    violations = run_all_checks(REPO_ROOT)
    if violations:
        print(f"[check_public] FAILED with {len(violations)} violation(s):", file=sys.stderr)
        for v in violations:
            print(f"  - {v}", file=sys.stderr)
        return 1
    print("[check_public] OK: L0-L5 AST imports, 0-cycle L4, hook signatures, hot-path zero-sync, links, hygiene, SPDX, and provenance passed.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
