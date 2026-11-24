"""Discover declared capabilities and their verification evidence."""

from __future__ import annotations

import argparse
import json
import sys

from omnispeed.compressors.support_report import recorded_validation
from omnispeed.core.errors import OmniSpeedError
from omnispeed.core.vocabulary import (
    CompressionMethod,
    ExecutionPhase,
    Modality,
    enum_values,
)
from omnispeed.experiment_tools import discover_capabilities
from omnispeed.registry.catalog import CapabilityKind


def _summary(result: dict) -> dict:
    """Keep exact identities, implementation availability and recorded checks."""
    if result["kind"] != "compressor":
        return result
    return {
        **result,
        "items": [
            {
                **{key: item[key] for key in (
                    "algorithm", "variant", "binding", "backbone", "phase",
                    "target_modalities", "executor_available",
                )},
                "validation": [
                    {"target_modality": row["target_modality"],
                     "checks": recorded_validation(row["evidence"])}
                    for row in item["support"]
                ],
            }
            for item in result["items"]
        ],
        "validation_note": (
            "Results describe registered checks for each exact binding/modality/phase. "
            "not_recorded means no record, not a failed check; an empty validation list "
            "means no support unit is registered. passed_and_failed preserves conflicting "
            "records. Executor availability does not guarantee a successful model run. "
            "Use --details for record sources and internal support fields."
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="omnispeed discover")
    parser.add_argument(
        "--kind", choices=enum_values(CapabilityKind), default="compressor",
        help="Capability kind to inspect. Defaults to compressor.",
    )
    parser.add_argument("--name", help="Capability name; algorithm name for compressors.")
    parser.add_argument("--method", choices=enum_values(CompressionMethod))
    parser.add_argument("--variant", help="Compression variant name.")
    parser.add_argument("--binding", help="Compression binding name.")
    parser.add_argument("--backbone", help="Backbone name.")
    parser.add_argument("--modality", choices=enum_values(Modality))
    parser.add_argument("--phase", choices=enum_values(ExecutionPhase))
    parser.add_argument(
        "--extension", action="append", default=[],
        help="Call an explicit module:register compression extension; repeat for multiple extensions.",
    )
    parser.add_argument(
        "--details", action="store_true",
        help="Show full records, configuration and internal support fields (original JSON view).",
    )
    args = parser.parse_args(argv)
    try:
        result = discover_capabilities(
            kind=args.kind,
            name=args.name,
            method=args.method,
            variant=args.variant,
            binding=args.binding,
            backbone=args.backbone,
            modality=args.modality,
            phase=args.phase,
            extensions=tuple(args.extension),
        )
    except (OmniSpeedError, OSError, ValueError) as exc:
        print(str(exc), file=sys.stderr)
        print(json.dumps({
            "status": "failed",
            "error": {"type": type(exc).__name__, "message": str(exc)},
        }, ensure_ascii=False, indent=2))
        return 2
    print(json.dumps(result if args.details else _summary(result), ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
