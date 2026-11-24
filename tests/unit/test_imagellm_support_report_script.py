from __future__ import annotations

import json

from scripts.diagnostics.report_imagellm_support import main


def test_report_script_supports_human_and_machine_views(capsys) -> None:
    assert main(["--format", "markdown"]) == 0
    markdown = capsys.readouterr().out
    assert markdown.startswith("| Algorithm | Backbone |")
    markdown_bindings = [line.split("|")[-2].strip() for line in markdown.splitlines()[2:] if line.startswith("|")]

    assert main(["--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert markdown_bindings == [item["binding"] for item in payload]
    assert {item["phase"] for item in payload} == {"generate"}
    assert {item["status"] for item in payload} == {"active", "declared"}


def test_report_script_fails_closed_on_unmet_status(capsys) -> None:
    assert main(["--require_status", "active"]) == 2
    assert "not recorded" in capsys.readouterr().out

    assert main(["--phase", "forward", "--format", "json"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert {item["phase"] for item in payload} == {"forward"}
    assert {item["status"] for item in payload} == {"active", "declared"}
