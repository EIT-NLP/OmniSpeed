"""Capability discovery and run comparison expose consistent CLI results."""

from __future__ import annotations

import json

import pytest

from omnispeed.cli import compare, discover
from omnispeed.core.errors import ConfigError


def test_main_discovery_reports_the_same_facts_as_the_public_api(capsys) -> None:
    from omnispeed.cli.main import main
    from omnispeed.experiment_tools import discover_capabilities

    expected = discover_capabilities(modality="audio", phase="generate", name="segmentwise_topk_audio")
    assert expected["items"]
    assert main([
        "discover", "--details", "--modality", "audio", "--phase", "generate", "--name", "segmentwise_topk_audio",
    ]) == 0
    assert json.loads(capsys.readouterr().out) == expected


@pytest.mark.parametrize(
    ("backbone", "modality"),
    [("qwen3_vl", "video"), ("qwen3_vl", "image"), ("qwen25_omni", "audio")],
)
def test_discover_details_serializes_registered_defaults(backbone, modality, capsys) -> None:
    from omnispeed.cli.main import main

    assert main([
        "discover", "--backbone", backbone, "--modality", modality, "--details",
    ]) == 0
    output = capsys.readouterr()
    assert output.err == ""
    items = json.loads(output.out)["items"]
    assert items
    assert all(item["backbone"] == backbone for item in items)
    if modality == "video":
        dytok = [item for item in items if item["algorithm"] == "dytok"]
        assert {item["phase"] for item in dytok} == {"forward", "generate"}
        for item in dytok:
            assert isinstance(item["config_defaults"]["base_config"], dict)
            assert isinstance(item["config_defaults"]["llm_config"], dict)


def test_discover_forwards_filters_and_extensions(monkeypatch, capsys) -> None:
    captured = {}
    result = {"kind": "compressor", "capabilities": [{"name": "研究算法"}]}

    def inspect(**kwargs):
        captured.update(kwargs)
        return result

    monkeypatch.setattr(discover, "discover_capabilities", inspect)
    assert discover.main([
        "--details", "--kind", "compressor", "--name", "my_algorithm",
        "--method", "token_compression", "--variant", "my_variant",
        "--binding", "my_binding", "--backbone", "qwen25_omni",
        "--modality", "audio", "--phase", "forward",
        "--extension", "research.first", "--extension", "research.second",
    ]) == 0
    assert captured == {
        "kind": "compressor", "name": "my_algorithm",
        "method": "token_compression", "variant": "my_variant",
        "binding": "my_binding", "backbone": "qwen25_omni",
        "modality": "audio", "phase": "forward",
        "extensions": ("research.first", "research.second"),
    }
    output = capsys.readouterr()
    assert json.loads(output.out) == result
    assert output.err == ""


def test_discover_defaults_to_compressors(monkeypatch, capsys) -> None:
    captured = {}

    def inspect(**kwargs):
        captured.update(kwargs)
        return {"kind": "compressor", "items": [], "catalog_only": []}

    monkeypatch.setattr(discover, "discover_capabilities", inspect)
    assert discover.main([]) == 0
    assert captured == {
        "kind": "compressor", "name": None, "method": None,
        "variant": None, "binding": None, "backbone": None,
        "modality": None, "phase": None, "extensions": (),
    }
    assert json.loads(capsys.readouterr().out)["items"] == []


@pytest.mark.parametrize("option", ["--kind", "--method", "--modality", "--phase"])
def test_discover_rejects_unknown_enum_values(option, monkeypatch, capsys) -> None:
    def unexpected_call(**kwargs):
        pytest.fail("Invalid CLI choices must not reach discovery.")

    monkeypatch.setattr(discover, "discover_capabilities", unexpected_call)
    with pytest.raises(SystemExit) as exc_info:
        discover.main([option, "unknown"])
    assert exc_info.value.code == 2
    assert "invalid choice" in capsys.readouterr().err


def test_compare_forwards_paths_and_writes_json(monkeypatch, tmp_path, capsys) -> None:
    captured = []
    result = {"metrics": [{"metric": "accuracy", "delta": 0.1}], "note": "比较"}
    output_path = tmp_path / "reports" / "comparison.json"

    def inspect(left, right):
        captured.append((left, right))
        return result

    monkeypatch.setattr(compare, "compare_runs", inspect)
    assert compare.main(["runs/left", "runs/right", "--output", str(output_path)]) == 0
    assert captured == [("runs/left", "runs/right")]
    assert json.loads(output_path.read_text(encoding="utf-8")) == result
    output = capsys.readouterr()
    assert json.loads(output.out) == result
    assert output.err == ""


def test_compare_without_output_does_not_write(monkeypatch, capsys) -> None:
    monkeypatch.setattr(compare, "compare_runs", lambda left, right: {"metrics": []})

    def unexpected_write(*args, **kwargs):
        pytest.fail("Writing comparison output requires --output.")

    monkeypatch.setattr(compare, "atomic_write_json", unexpected_write)
    assert compare.main(["runs/left", "runs/right"]) == 0
    assert json.loads(capsys.readouterr().out) == {"metrics": []}


@pytest.mark.parametrize(
    ("command", "api_name", "argv"),
    [(discover, "discover_capabilities", []), (compare, "compare_runs", ["left", "right"])],
)
@pytest.mark.parametrize("error_type", [ConfigError, OSError, ValueError])
def test_expected_failures_are_structured(
    command, api_name, argv, error_type, monkeypatch, capsys,
) -> None:
    def fail(*args, **kwargs):
        raise error_type("Cannot inspect this input.")

    monkeypatch.setattr(command, api_name, fail)
    assert command.main(argv) == 2
    output = capsys.readouterr()
    assert json.loads(output.out) == {
        "status": "failed",
        "error": {"type": error_type.__name__, "message": "Cannot inspect this input."},
    }
    assert output.err.strip() == "Cannot inspect this input."


def test_compare_output_failure_is_reported(monkeypatch, capsys) -> None:
    monkeypatch.setattr(compare, "compare_runs", lambda left, right: {"metrics": []})

    def fail(*args, **kwargs):
        raise OSError("Cannot write comparison.json.")

    monkeypatch.setattr(compare, "atomic_write_json", fail)
    assert compare.main(["left", "right", "--output", "comparison.json"]) == 2
    output = capsys.readouterr()
    assert json.loads(output.out)["error"] == {
        "type": "OSError", "message": "Cannot write comparison.json.",
    }
    assert "Cannot write comparison.json." in output.err


@pytest.mark.parametrize(
    ("command", "api_name", "argv"),
    [(discover, "discover_capabilities", []), (compare, "compare_runs", ["left", "right"])],
)
def test_unexpected_failures_keep_the_traceback(
    command, api_name, argv, monkeypatch, capsys,
) -> None:
    def fail(*args, **kwargs):
        raise RuntimeError("Implementation bug.")

    monkeypatch.setattr(command, api_name, fail)
    with pytest.raises(RuntimeError, match="Implementation bug"):
        command.main(argv)
    output = capsys.readouterr()
    assert output.out == ""
    assert output.err == ""


def test_discover_summary_does_not_treat_unregistered_checks_as_failures(capsys) -> None:
    assert discover.main(["--name", "cdpruner", "--backbone", "qwen25_vl", "--phase", "generate"]) == 0
    payload = json.loads(capsys.readouterr().out)
    item, = payload["items"]
    assert item["executor_available"] is True
    assert item["binding"] == "cdpruner.image.qwen25_vl"
    assert item["phase"] == "generate"
    validation, = item["validation"]
    assert validation["target_modality"] == "image"
    assert set(validation["checks"].values()) == {"not_recorded"}
    assert "support" not in item
    assert "status" not in item
    assert "not a failed check" in payload["validation_note"]


def test_discover_non_compressor_view_is_unchanged(capsys) -> None:
    from omnispeed.experiment_tools import discover_capabilities
    assert discover.main(["--kind", "analysis"]) == 0
    assert json.loads(capsys.readouterr().out) == discover_capabilities(kind="analysis")


def test_discover_unregistered_research_binding_is_still_visible() -> None:
    item = dict(algorithm="research", variant="research.image", binding="research.image.test",
                backbone="test", phase="forward", target_modalities=["image"],
                executor_available=False, support=[])
    result = discover._summary({"kind": "compressor", "items": [item], "catalog_only": []})
    assert result["items"][0]["validation"] == []
    assert result["items"][0]["executor_available"] is False
