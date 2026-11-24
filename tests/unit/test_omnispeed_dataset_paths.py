"""Portable dataset paths must resolve together without expanding prompt text."""
from pathlib import Path
import shutil
import json
import subprocess
import sys

import pytest

from lmms_eval.utils import load_yaml_config


TASKS = Path(__file__).resolve().parents[2] / "third_party/frameworks/lmms-eval/lmms_eval/tasks"


def test_dataset_paths_expand_but_prompts_do_not(tmp_path, monkeypatch):
    monkeypatch.setenv("BENCH_ROOT", str(tmp_path / "data with spaces"))
    config_path = tmp_path / "task.yaml"
    config_path.write_text(
        "task: fixture\ndataset_path: json\n"
        "dataset_kwargs:\n  data_dir: ${BENCH_ROOT}\n  data_files:\n    test:\n      - ${BENCH_ROOT}/labels.jsonl\n"
        "lmms_eval_specific_kwargs:\n  default:\n"
        "    audio_root: ${BENCH_ROOT}/audio\n"
        "    post_prompt: 'Keep ${UNSET_PROMPT_TEXT} literally.'\n"
    )
    config = load_yaml_config(str(config_path))
    assert config["dataset_kwargs"]["data_dir"] == str(tmp_path / "data with spaces")
    assert config["dataset_kwargs"]["data_files"]["test"] == [f"{tmp_path / 'data with spaces'}/labels.jsonl"]
    assert config["lmms_eval_specific_kwargs"]["default"]["audio_root"] == f"{tmp_path / 'data with spaces'}/audio"
    assert config["lmms_eval_specific_kwargs"]["default"]["post_prompt"] == "Keep ${UNSET_PROMPT_TEXT} literally."


def test_explicit_environment_reference_requires_the_variable(tmp_path, monkeypatch):
    monkeypatch.delenv("OMNISPEED_DATA_ROOT", raising=False)
    path = tmp_path / "task.yaml"
    path.write_text("task: fixture\ndataset_path: json\ndataset_kwargs:\n  data_dir: ${OMNISPEED_DATA_ROOT}/mmar\n")
    assert load_yaml_config(str(path), mode="simple")["task"] == "fixture"
    with pytest.raises(ValueError, match="Set OMNISPEED_DATA_ROOT"):
        load_yaml_config(str(path))


def relocated_config(tmp_path, task, dataset_dir):
    """Change only the directory field in a copy of the real task."""
    family = "mmau_omnispeed" if task.startswith("mmau_") else task
    copied = tmp_path / "tasks" / family
    shutil.copytree(TASKS / family, copied)
    path = copied / f"{task}.yaml"
    text = path.read_text()
    lines = text.splitlines(keepends=True)
    field = "dataset_path: &dataset_path " if task == "mmau_omnispeed_test" else "  data_dir: "
    for index, line in enumerate(lines):
        if line.startswith(field):
            anchor = "&data_dir " if "&data_dir " in line else ""
            lines[index] = f"{field}{anchor}{dataset_dir.as_posix()}\n"
            break
    else:
        raise AssertionError(f"No editable data directory in {path}")
    path.write_text("".join(lines))
    return load_yaml_config(str(path))


@pytest.mark.parametrize("name", ["mmar", "mmsu"])
def test_json_and_metadata_share_root(tmp_path, monkeypatch, name):
    from datasets import load_dataset

    monkeypatch.delenv("OMNISPEED_DATA_ROOT", raising=False)
    monkeypatch.delenv("MMSU_OMNISPEED_DATASET_DIR", raising=False)
    directory = tmp_path / "custom data"
    directory.mkdir()
    (directory / f"{name.upper()}.jsonl").write_text('{"id":"fixture"}\n')
    config = relocated_config(tmp_path, f"{name}_omnispeed", directory)
    dataset = load_dataset(config["dataset_path"], **config["dataset_kwargs"])
    assert dataset["test"][0]["id"] == "fixture"
    assert config["process_docs"].__globals__["_dataset_dir"](config["dataset_kwargs"]) == directory
    assert config["doc_to_visual"].__globals__["_dataset_dir"](config["dataset_kwargs"]) == directory


def test_mmau_mini_preparation_loads_mixed_categories_with_builtin_parquet(tmp_path, monkeypatch):
    from datasets import load_dataset

    monkeypatch.delenv("OMNISPEED_DATA_ROOT", raising=False)
    monkeypatch.chdir(tmp_path)
    directory = tmp_path / "mini data"
    directory.mkdir()
    record = {
        "id": "fixture", "audio_id": "test-mini-audios/fixture.wav",
        "question": "Which?", "choices": ["one", "two"], "answer": "one",
        "dataset": "fixture", "task": "sound", "split": "test-mini",
        "category": ["sound"], "sub-category": "fixture", "difficulty": "easy",
    }
    source = directory / "mmau-test-mini.json"
    original = json.dumps([record, {**record, "id": "second", "category": "speech"}])
    source.write_text(original)
    subprocess.run([sys.executable, str(TASKS / "mmau_omnispeed/prepare_test_mini.py"), str(source)], check=True)
    assert source.read_text() == original
    config = relocated_config(tmp_path, "mmau_omnispeed_test_mini", directory)
    assert config["dataset_path"] == "parquet"
    assert "trust_remote_code" not in config["dataset_kwargs"]
    assert config["dataset_kwargs"]["data_files"]["test"] == "mmau-test-mini.parquet"
    assert Path(config["dataset_kwargs"]["data_dir"]) == directory
    assert Path(config["lmms_eval_specific_kwargs"]["default"]["audio_root"]) == directory
    dataset = load_dataset(config["dataset_path"], **config["dataset_kwargs"])
    assert dataset["test"][0]["id"] == "fixture"
    assert dataset["test"][0] == {**record, "category": "sound"}
    assert dataset["test"][1] == {**record, "id": "second", "category": "speech"}


def test_mmau_test_keeps_parquet_and_audio_under_same_root(tmp_path, monkeypatch):
    monkeypatch.delenv("OMNISPEED_DATA_ROOT", raising=False)
    directory = tmp_path / "full data"
    config = relocated_config(tmp_path, "mmau_omnispeed_test", directory)
    assert Path(config["dataset_path"]) == directory
    assert config["dataset_path"] == config["lmms_eval_specific_kwargs"]["default"]["dataset_path"]
    assert config["dataset_name"] == "test"
    assert config["test_split"] == "test.parquet"


@pytest.mark.parametrize("records,message", [
    ([{"id": "x", "category": "sound"}, {"id": "x", "category": "speech"}], "Duplicate"),
    ([{"id": "x", "category": ["sound", "speech"]}], "invalid category"),
    ([{"category": "sound"}], "has no id"),
])
def test_mini_preparation_rejects_invalid_records_before_writing(tmp_path, records, message):
    source = tmp_path / "mmau-test-mini.json"
    source.write_text(json.dumps(records))
    result = subprocess.run([sys.executable, str(TASKS / "mmau_omnispeed/prepare_test_mini.py"), str(source)], capture_output=True, text=True)
    assert result.returncode != 0
    assert message in result.stderr
    assert not source.with_suffix(".parquet").exists()
