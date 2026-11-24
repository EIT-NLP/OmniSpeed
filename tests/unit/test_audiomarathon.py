"""Regression checks for the canonical all-sample AudioMarathon protocol."""

import importlib.util
from pathlib import Path

import pytest
import yaml


TASK_DIR = (
    Path(__file__).resolve().parents[2]
    / "third_party/frameworks/lmms-eval/lmms_eval/tasks/audiomarathon_omnispeed"
)


@pytest.fixture(scope="module")
def task_utils():
    pytest.importorskip("loguru")
    spec = importlib.util.spec_from_file_location("audiomarathon_utils", TASK_DIR / "utils.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_classification_counts_empty_and_unparsed_answers(task_utils):
    doc = {
        "component": "TAU",
        "question": "Which scene?",
        "choices": ["A. airport", "B. park"],
        "answer": "A",
    }
    results = [
        task_utils.audiomarathon_process_results_mcq(doc, [response])
        for response in ("A", "", "unknown")
    ]
    assert all(set(result) == {"audiomarathon_acc", "audiomarathon_score"} for result in results)
    items = [result["audiomarathon_score"] for result in results]
    assert task_utils.audiomarathon_aggregate_acc(items) == pytest.approx(1 / 3)
    assert task_utils.audiomarathon_aggregate_score_mcq(items) == pytest.approx(100 / 3)


@pytest.mark.parametrize("response", ["B) happy, not option A", "My answer: b)"])
def test_vesus_explicit_choice_parsing(task_utils, response):
    assert task_utils.parse_multi_choice_response(
        response, ["A. angry", "B. happy", "C. sad", "D. neutral"], "VESUS"
    ) == "B"


def test_asr_includes_empty_transcripts_and_averages_per_record(task_utils):
    pairs = [("one two three four", "Spoken Content: one two three four"), ("one", "")]
    items = [
        task_utils.audiomarathon_process_results_asr({"transcript": gold}, [pred])["audiomarathon_acc"]
        for gold, pred in pairs
    ]
    assert task_utils.audiomarathon_aggregate_wer(items) == pytest.approx(50)
    assert task_utils.audiomarathon_aggregate_acc_asr(items) == pytest.approx(0.5)
    assert task_utils.audiomarathon_aggregate_score_asr(items) == pytest.approx(50)


def test_asr_preserves_insertion_penalties(task_utils):
    items = [{"gt": "one", "pred": "one two three"}]
    assert task_utils.audiomarathon_aggregate_acc_asr(items) == pytest.approx(-1)


def test_group_resolves_all_ten_renamed_tasks():
    class TaskLoader(yaml.SafeLoader):
        pass

    # Resolve names without importing the GPU evaluation runtime or loading data.
    TaskLoader.add_constructor("!function", lambda loader, node: loader.construct_scalar(node))
    group = yaml.load((TASK_DIR / "audiomarathon_omnispeed.yaml").read_text(encoding="utf-8"), Loader=TaskLoader)
    tasks = {}
    for path in TASK_DIR.glob("audiomarathon_omnispeed_*.yaml"):
        config = yaml.load(path.read_text(encoding="utf-8"), Loader=TaskLoader)
        tasks[config["task"]] = config
        assert (TASK_DIR / config["include"]).is_file()
        assert config["dataset_kwargs"]["data_dir"] == config["lmms_eval_specific_kwargs"]["data_dir"]
        manifest = config["dataset_kwargs"]["data_files"]["test"]
        assert manifest.startswith("manifests/")
        if config["task"].endswith("_tau"):
            assert manifest == "manifests/tau_corrected.jsonl"
    assert group["group"] == "audiomarathon_omnispeed"
    assert len(tasks) == len(group["task"]) == 10
    assert set(group["task"]) == set(tasks)
    assert all(metric["weight_by_size"] for metric in group["aggregate_metric_list"])
    assert group["metadata"]["version"] == 2.0


@pytest.mark.parametrize("asr", [False, True])
def test_messages_resolve_audio_from_configured_directory(task_utils, tmp_path, asr):
    doc = {"component": "TAU", "audio_path": "TAU/clip.wav", "question": "Which scene?",
           "choices": ["A. airport", "B. park"], "answer": "A", "transcript": "hello"}
    kwargs = {"data_dir": str(tmp_path)}
    fn = task_utils.audiomarathon_doc_to_messages_asr if asr else task_utils.audiomarathon_doc_to_messages
    messages = fn(doc, kwargs)
    assert messages[1]["content"][0]["url"] == str((tmp_path / "TAU/clip.wav").resolve())
    assert messages[1]["content"][1]["text"]


def test_simple_model_decodes_audio_from_configured_directory(task_utils, tmp_path):
    import wave

    pytest.importorskip("soundfile")
    audio = tmp_path / "clip.wav"
    with wave.open(str(audio), "wb") as stream:
        stream.setnchannels(2)
        stream.setsampwidth(2)
        stream.setframerate(16000)
        stream.writeframes(b"\x00\x00\x00\x00" * 160)
    decoded = task_utils.audiomarathon_doc_to_audio(
        {"audio_path": "clip.wav", "component": "HAD"}, {"data_dir": str(tmp_path)}
    )[0]
    assert decoded["sampling_rate"] == 16000
    assert decoded["array"].shape == (160,)
    assert decoded["system_prompt"] == task_utils.official_qwen_system_prompt({"component": "HAD"})
