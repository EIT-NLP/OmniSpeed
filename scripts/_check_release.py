# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 The OmniSpeed Authors
"""Release-readiness gates invoked by `scripts/check_public.py` (pure stdlib, Python 3.10+).

Enforces:
1. Single-source version parity between `pyproject.toml` and `omnispeed/__init__.py`.
2. Zero private development repository URL leaks (`HarrisonWu42/OmniSpeed-Next`).
3. HTML relative resource link integrity (`src`, `srcset`, `href`) in Markdown docs.
4. Strict bilingual symmetry (`.md` <-> `.zh.md`) across root, `docs/`, `configs/`, `examples/`, `third_party/`.
5. Zero drift between `omnispeed/compressors/_catalog.py` and `docs/support/methods.{md,zh.md}`.
6. AST cleanliness of `examples/*.py` (valid syntax, zero private `_` imports or private attribute access).
"""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path
import re
import sys

_PRIVATE_REPO_RE = re.compile(r"HarrisonWu42/OmniSpeed-Next\b")
_HTML_ATTR_RE = re.compile(
    r"""<(?:img|source|a)\b[^>]*?\b(?:src|srcset|href)\s*=\s*["']([^"']+)["']""",
    flags=re.IGNORECASE,
)
_BILINGUAL_ROOT_STEMS = ("README", "CHANGELOG", "CONTRIBUTING")
_BILINGUAL_SUBDIRS = ("docs", "configs", "examples")
_PY_FENCE_RE = re.compile(r"^```python[ \t]*\r?\n(.*?)^```[ \t]*$", flags=re.MULTILINE | re.DOTALL)
_H2_HEADING_RE = re.compile(r"^##\s+", flags=re.MULTILINE)
_EXT_DOC_BANNED_PATTERNS: tuple[tuple[str, str], ...] = (
    (r"\bregister_w4_backend\b", "non-existent symbol `register_w4_backend` (use `register_linear_backend`)"),
    (r"""state_kind\s*[:=]\s*["']kv_cache["']""", "invalid LayerStateKind `kv_cache` (use `token_kv_cache`)"),
    (r"""`state_kind`[^`\n]{0,20}`"kv_cache"`""", "invalid LayerStateKind `kv_cache` (use `token_kv_cache`)"),
    (r"\bLossContext\.(?:get|set)_step_artifact\b", "non-existent `LossContext.{get,set}_step_artifact`"),
)


def _parse_pyproject_version(pyproject_text: str) -> str | None:
    in_project = False
    for raw in pyproject_text.splitlines():
        line = raw.strip()
        if line.startswith("["):
            in_project = line == "[project]"
            continue
        if in_project:
            m = re.match(r'^version\s*=\s*["\']([^"\']+)["\']', line)
            if m:
                return m.group(1)
    return None


def _parse_init_version(init_text: str) -> str | None:
    tree = ast.parse(init_text, filename="omnispeed/__init__.py")
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for tgt in node.targets:
                if isinstance(tgt, ast.Name) and tgt.id == "__version__" and isinstance(node.value, ast.Constant):
                    if isinstance(node.value.value, str):
                        return node.value.value
    return None


def check_version_parity(repo_root: Path) -> list[str]:
    pyproj = repo_root / "pyproject.toml"
    init_py = repo_root / "omnispeed" / "__init__.py"
    if not pyproj.is_file() or not init_py.is_file():
        return []
    v_pyproj = _parse_pyproject_version(pyproj.read_text(encoding="utf-8"))
    v_init = _parse_init_version(init_py.read_text(encoding="utf-8"))
    if not v_pyproj or not v_init:
        return [f"version_parity: missing version (pyproject={v_pyproj!r}, __init__={v_init!r})."]
    if v_pyproj != v_init:
        return [f"version_parity: pyproject.toml ({v_pyproj!r}) != omnispeed/__init__.py ({v_init!r})."]
    return []


def check_html_links_and_private_leaks(repo_root: Path, repo_files: list[Path]) -> list[str]:
    errors: list[str] = []
    self_rels = {"scripts/check_public.py", "scripts/_check_release.py"}
    for fpath in repo_files:
        rel = fpath.relative_to(repo_root).as_posix()
        try:
            text = fpath.read_text(encoding="utf-8")
        except UnicodeDecodeError:
            continue
        if rel not in self_rels and _PRIVATE_REPO_RE.search(text):
            errors.append(f"{rel}: leaked private repository URL `HarrisonWu42/OmniSpeed-Next`.")
        if fpath.suffix.lower() != ".md":
            continue
        stripped = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
        for m in _HTML_ATTR_RE.finditer(stripped):
            raw_val = m.group(1).strip()
            for candidate in (tok.strip().split()[0] for tok in raw_val.split(",") if tok.strip()):
                if not candidate or candidate.startswith(("#", "http://", "https://", "mailto:")):
                    continue
                clean = candidate.split("#")[0].split("?")[0]
                if not clean:
                    continue
                resolved = (fpath.parent / clean).resolve()
                if not resolved.exists():
                    errors.append(f"{rel}: broken HTML relative link `{candidate}`.")
    return errors


def check_bilingual_symmetry(repo_root: Path) -> list[str]:
    errors: list[str] = []
    for stem in _BILINGUAL_ROOT_STEMS:
        en = repo_root / f"{stem}.md"
        zh = repo_root / f"{stem}.zh.md"
        if en.is_file() != zh.is_file():
            errors.append(f"bilingual_symmetry: root pair mismatch ({en.name} exists={en.is_file()}, {zh.name} exists={zh.is_file()}).")

    tp_dir = repo_root / "third_party"
    if tp_dir.is_dir():
        tp_mds = [p for p in sorted(tp_dir.glob("*.md")) if p.is_file()]
        errors.extend(_check_dir_md_pairs(repo_root, tp_mds))

    for dname in _BILINGUAL_SUBDIRS:
        sub = repo_root / dname
        if not sub.is_dir():
            continue
        mds = [p for p in sorted(sub.rglob("*.md")) if p.is_file()]
        errors.extend(_check_dir_md_pairs(repo_root, mds))
    return errors


def _check_dir_md_pairs(repo_root: Path, md_files: list[Path]) -> list[str]:
    errors: list[str] = []
    rel_set = {p.relative_to(repo_root).as_posix() for p in md_files}
    for rel in sorted(rel_set):
        if rel.endswith(".zh.md"):
            peer = rel[:-6] + ".md"
            if peer not in rel_set:
                errors.append(f"bilingual_symmetry: {rel} is missing English peer `{peer}`.")
        elif rel.endswith(".md"):
            peer = rel[:-3] + ".zh.md"
            if peer not in rel_set:
                errors.append(f"bilingual_symmetry: {rel} is missing Chinese peer `{peer}`.")
    return errors


def _is_private_ident(name: str) -> bool:
    return name.startswith("_") and not (name.startswith("__") and name.endswith("__"))


def check_examples_ast(repo_root: Path) -> list[str]:
    ex_dir = repo_root / "examples"
    if not ex_dir.is_dir():
        return []
    errors: list[str] = []
    for py_file in sorted(ex_dir.rglob("*.py")):
        rel = py_file.relative_to(repo_root).as_posix()
        try:
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=rel)
        except SyntaxError as exc:
            errors.append(f"{rel}:{exc.lineno}: syntax error: {exc.msg}.")
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if any(_is_private_ident(seg) for seg in alias.name.split(".")):
                        errors.append(f"{rel}:{node.lineno}: example must not import private module `{alias.name}`.")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                if any(_is_private_ident(seg) for seg in mod.split(".") if seg):
                    errors.append(f"{rel}:{node.lineno}: example must not import from private module `{mod}`.")
                for alias in node.names:
                    if _is_private_ident(alias.name):
                        errors.append(f"{rel}:{node.lineno}: example must not import private symbol `{alias.name}`.")
            elif isinstance(node, ast.Attribute):
                if _is_private_ident(node.attr):
                    errors.append(f"{rel}:{node.lineno}: example must not access private attribute `.{node.attr}`.")
    return errors


def check_generated_methods_docs(repo_root: Path) -> list[str]:
    gen_path = repo_root / "scripts" / "generate_support_docs.py"
    if not gen_path.is_file() or not (repo_root / "omnispeed" / "compressors" / "_catalog.py").is_file():
        return []
    mod_name = "_omnispeed_release_docgen"
    prev = sys.modules.get(mod_name)
    try:
        spec = importlib.util.spec_from_file_location(mod_name, gen_path)
        if spec is None or spec.loader is None:
            return [f"generate_support_docs: unable to load {gen_path}."]
        mod = importlib.util.module_from_spec(spec)
        sys.modules[mod_name] = mod
        spec.loader.exec_module(mod)
        return list(mod.check_methods_docs(repo_root))
    finally:
        if prev is None:
            sys.modules.pop(mod_name, None)
        else:
            sys.modules[mod_name] = prev


def check_extensibility_docs_hygiene(repo_root: Path) -> list[str]:
    """Validate `docs/guides/custom_*.{md,zh.md}` Python fences, `##` heading symmetry, and banned stale symbols."""
    guides_dir = repo_root / "docs" / "guides"
    if not guides_dir.is_dir():
        return []
    errors: list[str] = []
    en_docs = sorted(p for p in guides_dir.glob("custom_*.md") if not p.name.endswith(".zh.md"))
    for en_path in en_docs:
        zh_path = en_path.with_name(en_path.stem + ".zh.md")
        pair: list[tuple[Path, str]] = []
        for path in (en_path, zh_path):
            if not path.is_file():
                continue
            rel = path.relative_to(repo_root).as_posix()
            text = path.read_text(encoding="utf-8")
            pair.append((path, text))
            for idx, m in enumerate(_PY_FENCE_RE.finditer(text), start=1):
                code = m.group(1)
                start_line = text[: m.start(1)].count("\n") + 1
                try:
                    ast.parse(code, filename=f"{rel}#block{idx}")
                except SyntaxError as exc:
                    err_line = start_line + (exc.lineno or 1) - 1
                    errors.append(f"{rel}:{err_line}: invalid Python syntax in ```python block #{idx}: {exc.msg}.")
            for pat, reason in _EXT_DOC_BANNED_PATTERNS:
                if re.search(pat, text):
                    errors.append(f"{rel}: contains banned/stale documentation symbol: {reason}.")
        if len(pair) == 2:
            en_stripped = re.sub(r"```.*?```", "", pair[0][1], flags=re.DOTALL)
            zh_stripped = re.sub(r"```.*?```", "", pair[1][1], flags=re.DOTALL)
            en_h2 = len(_H2_HEADING_RE.findall(en_stripped))
            zh_h2 = len(_H2_HEADING_RE.findall(zh_stripped))
            if en_h2 != zh_h2:
                errors.append(
                    f"extensibility_docs_symmetry: {en_path.name} has {en_h2} `##` headings "
                    f"but {zh_path.name} has {zh_h2}."
                )
    return errors


def check_release_hygiene(repo_root: Path, repo_files: list[Path]) -> list[str]:
    """Run all M6 release-readiness checks."""
    return [
        *check_version_parity(repo_root),
        *check_html_links_and_private_leaks(repo_root, repo_files),
        *check_bilingual_symmetry(repo_root),
        *check_generated_methods_docs(repo_root),
        *check_examples_ast(repo_root),
        *check_extensibility_docs_hygiene(repo_root),
    ]
