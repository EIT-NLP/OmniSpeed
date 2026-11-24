from __future__ import annotations

from omnispeed.compressors.support_report import (
    builtin_imagellm_rows,
    render_support_matrix_markdown,
)


def _assert_comparison_cells_remain_declared(rows) -> None:
    # The seven comparison Token methods support both phases on all three backbones.
    methods = {"cdpruner", "dppruner", "eadp", "hiprune", "vlm_pruner", "twigvlm", "core_matching"}
    expected = {
        (method, backbone)
        for method in methods
        for backbone in ("llava_onevision", "qwen25_vl", "qwen3_vl")
    }
    comparison = [row for row in rows if row.algorithm in methods]
    assert len(comparison) == len(expected)
    assert {(row.algorithm, row.backbone) for row in comparison} == expected
    assert all(row.status == "declared" for row in comparison)
    assert all("real_checkpoint" in row.missing_evidence for row in comparison)


def test_builtin_report_contains_every_generate_cell() -> None:
    rows = builtin_imagellm_rows()

    # 63 historical cells + Bifocal + 21 comparison Token cells.
    assert len(rows) == 85
    assert len({(row.algorithm, row.backbone) for row in rows}) == len(rows)
    _assert_comparison_cells_remain_declared(rows)
    assert {row.target_modality for row in rows} == {"image"}
    assert {row.phase for row in rows} == {"generate"}
    assert {row.status for row in rows} == {"declared", "active"}
    assert sum(row.status == "active" for row in rows) == 42
    assert all(
        row.missing_evidence == ()
        if row.status == "active"
        else "real_checkpoint" in row.missing_evidence
        for row in rows
    )


def test_forward_report_marks_only_evidence_backed_cells_active() -> None:
    rows = builtin_imagellm_rows(phase="forward")

    # 72 historical cells + Bifocal + 21 comparison Token cells.
    assert len(rows) == 94
    assert len({(row.algorithm, row.backbone) for row in rows}) == len(rows)
    _assert_comparison_cells_remain_declared(rows)
    assert {row.phase for row in rows} == {"forward"}
    assert {row.status for row in rows} == {"declared", "active"}
    assert sum(row.status == "active" for row in rows) == 36
    active = tuple(row for row in rows if row.status == "active")
    assert all(row.missing_evidence == () for row in active)
    assert all(
        row.passing_evidence
        == ("kernel", "cpu_contract", "real_checkpoint", "train_step")
        for row in active
    )


def test_markdown_report_is_stable_and_names_bindings() -> None:
    rows = builtin_imagellm_rows()
    rendered = render_support_matrix_markdown(rows)

    assert rendered.startswith("| Algorithm | Backbone |")
    assert rendered.count("\n|") == len(rows) + 1
    assert "bifocal.image.qwen25_vl" in rendered
    assert "visionzip.image.qwen3_vl" in rendered
    assert "pyramid_drop.image.llava_onevision" in rendered


def test_validation_summary_distinguishes_absent_failed_and_conflicting_records() -> None:
    from omnispeed.compressors.support_report import recorded_validation
    result = recorded_validation([
        {"kind": "kernel", "passed": True},
        {"kind": "cpu_contract", "passed": False},
        {"kind": "train_step", "passed": True},
        {"kind": "train_step", "passed": False},
    ])
    assert result["kernel"] == "passed"
    assert result["cpu_contract"] == "failed"
    assert result["real_checkpoint"] == "not_recorded"
    assert result["train_step"] == "passed_and_failed"


def test_markdown_shows_implementation_and_records_without_promoting_support() -> None:
    from dataclasses import replace
    rows = builtin_imagellm_rows()
    row = next(row for row in rows if row.algorithm == "cdpruner")
    assert row.executor_available is True
    assert row.status == "declared"
    text = render_support_matrix_markdown((row,))
    assert "| Executor | Recorded validation |" in text
    assert "| available | not recorded |" in text
    assert "declared" not in text
    assert "no record, not failure" in text
    failed = replace(row, executor_available=False, validation={"cpu_contract": "failed"})
    assert "| not available | cpu_contract: failed |" in render_support_matrix_markdown((failed,))
    # Existing detailed JSON remains stable for machine readers.
    assert "validation" not in row.to_dict()
    assert "executor_available" not in row.to_dict()
    assert row.to_dict()["status"] == "declared"
