"""Contracts for independent MMAR task variants and variable option counts."""
import ast
from pathlib import Path

import pytest
from lmms_eval.tasks.mmar import utils as upstream
from lmms_eval.tasks.mmar_omnispeed import utils as omni


def document(n=4):
    options = [f"sound {i}" for i in range(n)]
    return {"id": "sample", "question_text": "Which sound?", "multi_choice": options,
            "answer": options[-1], "question_type": "Perception Layer", "audio_path": "sample.wav"}


@pytest.mark.parametrize("module", [upstream, omni])
def test_no_cross_version_imports(module):
    for node in ast.walk(ast.parse(Path(module.__file__).read_text())):
        names = [node.module or ""] if isinstance(node, ast.ImportFrom) else [a.name for a in node.names] if isinstance(node, ast.Import) else []
        assert not any(name.startswith("lmms_eval.tasks.mmar") for name in names)


@pytest.mark.parametrize("n,expected", [(2, "A or B"), (3, "A, B, or C"), (4, "A, B, C, or D"), (6, "A, B, C, D, E, or F")])
def test_prompt_lists_actual_options(n, expected):
    doc = document(n)
    assert f"letter ({expected})" in omni.mmar_omnispeed_doc_to_text(doc)
    letter = chr(64 + n)
    assert omni.mmar_omnispeed_process_results(doc, [letter])["mmar_accuracy"]["score"] == 1
    assert omni.mmar_omnispeed_process_results(doc, [""])["mmar_accuracy"]["score"] == 0


def test_upstream_keeps_original_prompt_and_random_fallback(monkeypatch):
    doc = omni._legacy_doc(document(6))
    assert "letter (A, B, C, or D)" in upstream.mmar_doc_to_text(doc)
    monkeypatch.setattr(upstream.random, "choice", lambda choices: "F")
    assert upstream.mmar_process_results(doc, [""])["mmar_accuracy"]["score"] == 1
    assert omni.mmar_omnispeed_process_results(document(6), [""])["mmar_accuracy"]["score"] == 0


def test_word_order_is_distinguished_by_letter_protocol():
    doc = document(2)
    doc.update(multi_choice=["From far to near", "From near to far"], answer="From far to near")
    assert omni.mmar_omnispeed_process_results(doc, ["B"])["mmar_accuracy"]["score"] == 0
