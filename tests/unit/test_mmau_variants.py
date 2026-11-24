"""Check the retained MMAU protocols and MMAU-Pro's independent adapters."""

import json
from pathlib import Path

import pytest

pytest.importorskip("loguru")

from lmms_eval.tasks.mmau import utils as upstream
from lmms_eval.tasks.mmau_omnispeed import utils as omni
from lmms_eval.tasks.mmau_pro import utils as pro


CHOICES = ["Watching TV.", "Reading a book.", "Listening to music.", "Cooking dinner."]


@pytest.mark.parametrize(
    "response,expected",
    [
        ("A", (0, 0, 0)),
        ("Watching TV.", (1, 1, 1)),
        ("A. Watching TV.", (1, 0, 1)),
        ("B. Watching TV.", (1, 1, 1)),
        ("I considered reading a book. <answer>Watching TV.</answer>", (1, 0, 1)),
        ("<answer>Reading a book.</answer><answer>Watching TV.</answer>", (1, 0, 1)),
        ("", (0, 0, 0)),
    ],
)
def test_bowen_scores_remain_distinct(response, expected):
    result = omni.evaluate_mmau_omnispeed_prediction(CHOICES[0], response, CHOICES)
    assert tuple(result[key] for key in ("score", "official_raw_score", "submission_score")) == expected


def test_order_correction_does_not_change_official_metric():
    choices = ["dog then cat", "cat then dog", "bird"]
    result = omni.evaluate_mmau_omnispeed_prediction(choices[0], choices[1], choices)
    assert (result["score"], result["official_raw_score"], result["submission_score"]) == (0, 1, 1)


def test_literal_initials_are_not_removed():
    result = omni.prepare_prediction("<answer>F. Scott Fitzgerald</answer>", ["F. Scott Fitzgerald", "James Joyce"])
    assert result["model_output"] == "F. Scott Fitzgerald"
    assert result["removed_prefix"] == ""


def test_omnispeed_prompt_and_submission(tmp_path):
    doc = {"id": "sample", "question": "Who?", "choices": CHOICES, "answer": CHOICES[0], "split": "test-mini", "task": "speech"}
    assert omni.mmau_omnispeed_doc_to_text(doc) == "Who? Please choose the answer from the following options: ['Watching TV.', 'Reading a book.', 'Listening to music.', 'Cooking dinner.']. Output the final answer in <answer> </answer>."
    result = omni.mmau_omnispeed_process_results(doc, ["<answer>Watching TV.</answer>"])
    assert result["mmau_omnispeed_submission"]["model_prediction"] == CHOICES[0]
    assert result["mmau_omnispeed_accuracy"]["raw_model_output"] == "<answer>Watching TV.</answer>"
    from types import SimpleNamespace
    omni.mmau_omnispeed_aggregate_submission([result["mmau_omnispeed_submission"]], SimpleNamespace(output_path=str(tmp_path)))
    saved = json.loads((tmp_path / "submissions/mmau_omnispeed_test_mini_results.json").read_text())
    assert saved[0]["id"] == "sample"
    assert saved[0]["model_prediction"] == CHOICES[0]


def test_pro_prompt_supports_five_options_without_sibling_adapters():
    choices = ["zero", "one", "two", "three", "four"]
    doc = {"id": "sample", "question": "Which?", "choices": json.dumps(choices), "answer": "four", "task": "sound"}
    kwargs = {"pre_prompt": "", "post_prompt": ""}
    assert pro.mmau_pro_doc_to_text({**doc, "choices": choices, "category": "sound"}, kwargs) == (
        "Which?\nA. zero\nB. one\nC. two\nD. three\nE. four"
    )


@pytest.mark.parametrize("choice_count", [2, 5, 10])
def test_pro_default_mcq_prompt(choice_count):
    choices = [f"option {index}" for index in range(choice_count)]
    prompt = pro.mmau_pro_doc_to_text({"question": "Which?", "choices": choices, "category": "sound"})
    assert prompt == "Which?\n" + "\n".join(
        f"{chr(65 + index)}. {choice}" for index, choice in enumerate(choices)
    ) + "\nAnswer with the option's letter from the given choices directly."


@pytest.mark.parametrize("cache_location", ["explicit", "dataset", "default"])
def test_pro_embedded_audio_still_materializes(tmp_path, monkeypatch, cache_location):
    import numpy as np
    import soundfile as sf
    monkeypatch.setattr(pro, "DEFAULT_AUDIO_CACHE_DIR", tmp_path / "default")
    kwargs = {
        "explicit": {"audio_cache_dir": str(tmp_path / "explicit"), "dataset_path": str(tmp_path / "dataset")},
        "dataset": {"dataset_path": str(tmp_path / "dataset"), "audio_cache_subdir": "wav"},
        "default": {},
    }[cache_location]
    expected_dir = {"explicit": tmp_path / "explicit", "dataset": tmp_path / "dataset/wav", "default": tmp_path / "default"}[cache_location]
    doc = {"id": "audio", "audio": {"array": np.zeros(1600), "sampling_rate": 16000, "path": "nested/clip.flac"}}
    items = pro.mmau_pro_doc_to_audio(doc, kwargs)
    assert len(items) == 1 and items[0]["type"] == "audio"
    cached = Path(items[0]["audio"])
    assert cached == expected_dir / "clip.wav"
    waveform, sample_rate = sf.read(cached)
    assert sample_rate == 16000 and len(waveform) == 1600
    modified = cached.stat().st_mtime_ns
    assert pro.mmau_pro_doc_to_audio(doc, kwargs) == items
    assert cached.stat().st_mtime_ns == modified


def test_upstream_parser_dependency_is_available():
    assert upstream.parse_multi_choice_response("<answer>B</answer>", list("ABCD")) == "B"
    assert upstream.letter_to_ans("B", CHOICES) == CHOICES[1]
