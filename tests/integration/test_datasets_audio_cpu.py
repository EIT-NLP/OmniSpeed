"""Exercise the actual Datasets 4 audio value returned by lmms-eval tasks."""
from __future__ import annotations

import numpy as np
import pytest

from omnispeed.integrations.lmms_eval.model_bridge import _media_content_item


def test_datasets_audio_decoder_is_resampled_to_processor_rate(tmp_path):
    datasets = pytest.importorskip("datasets")
    soundfile = pytest.importorskip("soundfile")
    path = tmp_path / "stereo.wav"
    stereo = np.stack([np.full(800, 0.25), np.full(800, 0.75)], axis=1)
    soundfile.write(path, stereo, 8000, subtype="FLOAT")
    dataset = datasets.Dataset.from_dict({"audio": [str(path)]}).cast_column(
        "audio", datasets.Audio()
    )
    item = _media_content_item(dataset[0]["audio"], audio_sample_rate=16000)
    assert item["type"] == "audio"
    assert item["audio"].shape == (1600,)
    # Allow the small ringing from the band-limited sample-rate conversion.
    np.testing.assert_allclose(item["audio"][100:-100], 0.5, atol=5e-4)
