"""Evidence integrity and discovery independent of historical numeric snapshots."""

from pathlib import Path
import subprocess
import sys
import zipfile

import pytest

from omnispeed.compressors.video import evidence as evidence_module
from omnispeed.compressors.video.registry import video_bindings, video_support_units
from omnispeed.core.errors import RegistryError
from omnispeed.core.support import EvidenceKind, SupportStatus


def test_exact_evidence_has_passed_kinds_and_dates_for_each_registered_cell() -> None:
    for unit in video_support_units():
        key = (unit.identity.algorithm, unit.identity.backbone, unit.identity.phase.value)
        expected = evidence_module.VIDEO_EVIDENCE[key]
        assert tuple((record.kind, record.passed, record.recorded_at) for record in unit.evidence) == expected
        assert unit.status is SupportStatus.ACTIVE
        assert not unit.missing_activation_evidence
        assert all(record.passed and record.recorded_at for record in unit.evidence)
        assert all(not record.metadata for record in unit.evidence)


def test_missing_cell_cannot_borrow_another_phase_or_backbones_evidence(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entries = dict(evidence_module.VIDEO_EVIDENCE)
    entries.pop(("longvu", "qwen3_vl", "forward"))
    monkeypatch.setattr(evidence_module, "VIDEO_EVIDENCE", entries)
    units = video_support_units()
    missing = next(unit for unit in units if unit.identity.key == "longvu:longvu.video:qwen3_vl:video:forward")
    assert missing.status is SupportStatus.DECLARED
    assert not missing.inference_active
    assert not missing.train_step_verified and not missing.train_verified
    assert len([unit for unit in units if unit.status is SupportStatus.ACTIVE]) == 53
    binding = next(binding for binding in video_bindings() if binding.name == missing.binding)
    assert binding.metadata["verified_phases"] == ("generate",)
    assert not missing.evidence


def test_incomplete_training_evidence_cannot_claim_active_support(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    entries = dict(evidence_module.VIDEO_EVIDENCE)
    key = ("longvu", "qwen3_vl", "forward")
    entries[key] = tuple(
        record for record in entries[key] if record[0] is not EvidenceKind.TRAIN_BACKWARD
    )
    monkeypatch.setattr(evidence_module, "VIDEO_EVIDENCE", entries)
    with pytest.raises(RegistryError, match="train_backward"):
        video_support_units()


def test_package_only_discovery_needs_no_checkout_artifacts(tmp_path: Path) -> None:
    root = Path(__file__).resolve().parents[2]
    archive = tmp_path / "platform.zip"
    with zipfile.ZipFile(archive, "w") as package:
        for path in (root / "omnispeed").rglob("*.py"):
            package.write(path, path.relative_to(root).as_posix())
    code = "\n".join([
        "import sys",
        f"sys.path.insert(0, {str(archive)!r})",
        "from omnispeed.compressors.multimodal_registry import builtin_multimodal_compression_contracts",
        "registry = builtin_multimodal_compression_contracts()",
        "units = registry.support.find(target_modality='video', status='active')",
        "assert len(units) == 54",
        "assert sum(unit.train_verified for unit in units) == 27",
        "assert all(not unit.missing_activation_evidence for unit in units)",
        "print('54 active video cells discovered from packaged Python only')",
    ])
    result = subprocess.run([sys.executable, "-I", "-c", code], cwd=tmp_path, capture_output=True, text=True)
    assert result.returncode == 0, result.stderr
    assert "54 active video cells" in result.stdout
