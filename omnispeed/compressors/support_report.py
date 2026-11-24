"""Human- and machine-readable projections of exact compression support."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Iterable, Mapping

from omnispeed.core.support import EvidenceKind, SupportUnit
from omnispeed.core.vocabulary import ExecutionPhase, Modality


@dataclass(frozen=True)
class SupportMatrixRow:
    """One exact matrix cell; never a backbone/modality set product."""

    algorithm: str
    variant: str
    backbone: str
    target_modality: str
    phase: str
    binding: str
    status: str
    passing_evidence: tuple[str, ...]
    missing_evidence: tuple[str, ...]
    target_sites: tuple[str, ...]
    legalizer: str
    executor_available: bool
    validation: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        # Keep the existing detailed JSON contract; summary fields serve the UI.
        result = asdict(self)
        result.pop("executor_available")
        result.pop("validation")
        return result


def recorded_validation(records: Iterable[Mapping[str, Any]]) -> dict[str, str]:
    """Summarize registered results only; absence is not a failed check."""
    records = tuple(records)
    result = {}
    for kind in EvidenceKind:
        outcomes = {record["passed"] for record in records if record["kind"] == kind.value}
        result[kind.value] = (
            "passed_and_failed" if len(outcomes) == 2
            else "passed" if True in outcomes
            else "failed" if False in outcomes
            else "not_recorded"
        )
    return result


def support_matrix_rows(
    registry: Any,
    *,
    target_modality: Modality | str | None = None,
    phase: ExecutionPhase | str | None = None,
) -> tuple[SupportMatrixRow, ...]:
    """Return deterministic rows from registered exact support units."""

    units = registry.support.find(
        target_modality=target_modality,
        phase=phase,
    )
    rows = [_support_matrix_row(unit, registry.binding(unit.binding)) for unit in units]
    return tuple(
        sorted(
            rows,
            key=lambda row: (
                row.algorithm,
                row.backbone,
                row.target_modality,
                row.phase,
            ),
        )
    )


def _support_matrix_row(unit: SupportUnit, binding: Any) -> SupportMatrixRow:
    """Project one exact support unit for both matrix reports and discovery."""
    return SupportMatrixRow(
        algorithm=unit.identity.algorithm,
        variant=unit.identity.variant,
        backbone=unit.identity.backbone,
        target_modality=unit.identity.target_modality.value,
        phase=unit.identity.phase.value,
        binding=binding.name,
        status=unit.status.value,
        passing_evidence=tuple(
            kind.value for kind in EvidenceKind if kind in unit.passing_evidence
        ),
        missing_evidence=tuple(
            kind.value for kind in EvidenceKind if kind in unit.missing_activation_evidence
        ),
        target_sites=tuple(target.target_site for target in binding.ordered_targets()),
        legalizer=binding.legalizer,
        executor_available=callable(binding.executor_factory),
        validation=recorded_validation(
            {"kind": record.kind.value, "passed": record.passed} for record in unit.evidence
        ),
    )


def render_support_matrix_markdown(rows: tuple[SupportMatrixRow, ...]) -> str:
    """Render a compact table suitable for a validation report."""

    header = (
        "| Algorithm | Backbone | Modality | Phase | Executor | Recorded validation | Binding |\n"
        "|---|---|---|---|---|---|---|"
    )
    body = []
    for row in rows:
        evidence = "; ".join(
            f"{kind}: {outcome}"
            for kind, outcome in row.validation.items()
            if outcome != "not_recorded"
        ) or "not recorded"
        body.append(
            "| "
            + " | ".join(
                (
                    row.algorithm,
                    row.backbone,
                    row.target_modality,
                    row.phase,
                    "available" if row.executor_available else "not available",
                    evidence,
                    row.binding,
                )
            )
            + " |"
        )
    return header + ("\n" + "\n".join(body) if body else "") + (
        "\n\nOnly registered checks are shown. Unlisted checks / not recorded mean "
        "no record, not failure. passed_and_failed preserves conflicting records. "
        "Executor availability does not guarantee a successful model run. "
        "Use --format json for record categories and internal support fields; "
        "discover --details includes full evidence sources.\n"
    )


def builtin_imagellm_rows(
    *,
    phase: ExecutionPhase | str = ExecutionPhase.GENERATE,
) -> tuple[SupportMatrixRow, ...]:
    from omnispeed.compressors.multimodal_registry import (
        builtin_multimodal_compression_contracts,
    )

    return support_matrix_rows(
        builtin_multimodal_compression_contracts(),
        target_modality=Modality.IMAGE,
        phase=phase,
    )


__all__ = [
    "SupportMatrixRow",
    "builtin_imagellm_rows",
    "render_support_matrix_markdown",
    "support_matrix_rows",
    "recorded_validation",
]
