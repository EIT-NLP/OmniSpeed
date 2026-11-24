"""Behavioral contracts for upstream and OmniSpeed MMSU."""
import ast
import io
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

pytest.importorskip("loguru")

from lmms_eval.tasks.mmsu import utils as upstream
from lmms_eval.tasks.mmsu_omnispeed import utils as omni


def document(choices=None, answer=None):
    choices = choices or ["alpha", "bravo", "charlie", "delta"]
    return {"id": "sample", "question_text": "Which?", "multi_choice": choices,
            "answer": answer or choices[1], "question_type": "reasoning", "audio_path": "nested/sample.flac"}


@pytest.mark.parametrize("module", [upstream, omni])
def test_no_cross_version_imports(module):
    for node in ast.walk(ast.parse(Path(module.__file__).read_text())):
        names = [node.module or ""] if isinstance(node, ast.ImportFrom) else [a.name for a in node.names] if isinstance(node, ast.Import) else []
        assert not any(name.startswith("lmms_eval.tasks.mmsu") for name in names)


@pytest.mark.parametrize("response,score", [("B", 1), ("(B)", 1), ("The answer is B.", 1), ("", 0), (None, 0), ("I cannot tell.", 0)])
def test_omnispeed_preserves_letter_scoring(response, score):
    assert omni.mmsu_omnispeed_process_results(document(), [response])["accuracy"]["score"] == score


def test_fifth_option_and_repeated_answer():
    doc = document(["alpha", "bravo", "charlie", "delta", "echo"], "echo")
    assert omni.mmsu_omnispeed_doc_to_target(doc) == "E"
    assert "E. echo" in omni.mmsu_omnispeed_doc_to_text(doc)
    assert omni.mmsu_omnispeed_process_results(doc, ["E"])["accuracy"]["score"] == 1
    duplicate = document(["blow", "bow", "bow", "bough"], "bow")
    assert omni.mmsu_omnispeed_process_results(duplicate, ["B"])["accuracy"]["score"] == 1
    assert omni.mmsu_omnispeed_process_results(duplicate, ["C"])["accuracy"]["score"] == 0


def test_omnispeed_preserves_four_option_prompt():
    doc = document()
    kwargs = {"pre_prompt": "prefix ", "post_prompt": " suffix"}
    assert omni.mmsu_omnispeed_doc_to_text(doc, kwargs) == (
        "prefix Listen to the audio and answer the following question.\n\n"
        "Question: Which?\n\nA. alpha\nB. bravo\nC. charlie\nD. delta\n\n"
        "Answer with the letter (A, B, C, or D) only. suffix"
    )


def test_upstream_random_fallback_is_not_omnispeed_policy(monkeypatch):
    monkeypatch.setattr(upstream.random, "choice", lambda choices: "B")
    old = omni._legacy_doc(document())
    assert upstream.mmsu_process_results(old, [""])["accuracy"]["score"] == 1
    assert omni.mmsu_omnispeed_process_results(document(), [""])["accuracy"]["score"] == 0


def test_omnispeed_materializes_missing_audio_and_metadata(tmp_path, monkeypatch):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from datasets import Dataset

    encoded = io.BytesIO()
    sf.write(encoded, np.zeros(800), 8000, format="WAV")
    dataset_dir = tmp_path / "mmsu"
    (dataset_dir / "data").mkdir(parents=True)
    pq.write_table(pa.Table.from_pylist([{"id": "sample", "sub_category": "test", "task_name": "fixture",
                                       "audio": {"bytes": encoded.getvalue(), "path": "sample.flac"}}]), dataset_dir / "data/test.parquet")
    monkeypatch.setenv("MMSU_OMNISPEED_DATASET_DIR", str(tmp_path / "stale"))
    dataset_kwargs = {"data_dir": str(dataset_dir)}
    doc = document()
    enriched = omni.mmsu_omnispeed_process_docs(Dataset.from_list([doc]), dataset_kwargs=dataset_kwargs)[0]
    assert enriched["sub_category"] == "test" and enriched["answer"] == "bravo"
    audio = omni.mmsu_omnispeed_doc_to_audio(enriched, dataset_kwargs=dataset_kwargs)[0]
    cached = Path(audio["url"])
    waveform, rate = sf.read(cached)
    assert cached == dataset_dir / "_audio_cache/sample.wav"
    assert rate == 16000 and len(waveform) == 1600
    modified = cached.stat().st_mtime_ns
    assert omni.mmsu_omnispeed_doc_to_audio(enriched, dataset_kwargs=dataset_kwargs)[0] == audio
    assert cached.stat().st_mtime_ns == modified
