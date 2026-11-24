"""Release boundary and CPU loading of user-provided YOPO masks.

All matrices below are tiny synthetic test fixtures, not calibration assets.
"""

import json
from importlib.resources import files

import pytest


def test_release_does_not_bundle_yopo_masks():
    assets = files("omnispeed.compressors.comparison").joinpath("assets")
    if assets.is_dir():
        assert not [p for p in assets.iterdir() if p.name.startswith("yopo")]


@pytest.mark.parametrize("payload", [
    {"active_heads": [[0, 3], [1]]},
    [[True, False, False, True], [False, True, False, False]],
])
def test_load_user_file(tmp_path, payload):
    torch = pytest.importorskip("torch")
    from omnispeed.compressors.comparison.yopo import (
        load_yopo_head_mask,
        normalize_yopo_config,
    )

    path = tmp_path / "calibration.json"
    path.write_text(json.dumps(payload), encoding="utf-8")
    supplied = load_yopo_head_mask(
        normalize_yopo_config({"head_mask_source": "file", "head_mask_path": str(path)}),
        layer_count=2, head_count=4,
    )
    assert supplied.dtype == torch.bool
    assert supplied.tolist() == [[True, False, False, True], [False, True, False, False]]


@pytest.mark.parametrize("shape", [(1, 4), (2, 3)])
def test_file_rejects_mismatched_decoder_geometry(tmp_path, shape):
    pytest.importorskip("torch")
    from omnispeed.compressors.comparison.yopo import (
        load_yopo_head_mask,
        normalize_yopo_config,
    )

    path = tmp_path / "calibration.json"
    path.write_text(json.dumps({"active_heads": [[0, 3], [1]]}), encoding="utf-8")
    with pytest.raises(ValueError, match="must contain|outside"):
        load_yopo_head_mask(
            normalize_yopo_config({"head_mask_source": "file", "head_mask_path": str(path)}),
            layer_count=shape[0], head_count=shape[1],
        )


def test_none_preserves_all_heads():
    torch = pytest.importorskip("torch")
    from omnispeed.compressors.comparison.yopo import (
        load_yopo_head_mask,
        normalize_yopo_config,
    )

    mask = load_yopo_head_mask(
        normalize_yopo_config({"head_mask_source": "none"}),
        layer_count=2, head_count=4,
    )
    assert torch.equal(mask, torch.ones(2, 4, dtype=torch.bool))


def test_default_requires_explicit_file_path():
    pytest.importorskip("torch")
    from omnispeed.compressors.comparison.yopo import normalize_yopo_config

    with pytest.raises(ValueError, match="requires head_mask_path"):
        normalize_yopo_config(None)


@pytest.mark.parametrize("source", ["qwen25_vl_ov", "official_qwen2vl_mask14"])
def test_obsolete_builtin_selectors_are_rejected(source):
    pytest.importorskip("torch")
    from omnispeed.compressors.comparison.yopo import normalize_yopo_config

    with pytest.raises(ValueError, match="head_mask_source must be"):
        normalize_yopo_config({"head_mask_source": source})
