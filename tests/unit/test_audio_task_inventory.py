"""The supported audio task inventory must not expose retired variants."""

import pytest

from lmms_eval.tasks import TaskManager


@pytest.fixture(scope="module")
def task_names():
    return set(TaskManager().all_tasks)


@pytest.mark.parametrize("family", ["mmau", "mmar", "mmsu"])
def test_only_upstream_and_omnispeed_variants_remain(task_names, family):
    expected = {family, f"{family}_omnispeed"}
    if family == "mmau":
        expected.update({"mmau_test", "mmau_test_mini", "mmau_omnispeed_test", "mmau_omnispeed_test_mini"})
    actual = {name for name in task_names if name == family or name.startswith(f"{family}_")}
    if family == "mmau":
        # MMAU-Pro is an independent benchmark.
        actual -= {"mmau_pro", "mmau_pro_test_mini"}
    assert actual == expected


def test_other_production_audio_tasks_remain(task_names):
    assert {"audiomarathon_omnispeed", "mmau_pro", "mmau_pro_test_mini"} <= task_names
    audio_marathon = {name for name in task_names if name.startswith("audiomarathon")}
    assert len(audio_marathon) == 11
    assert all(name == "audiomarathon_omnispeed" or name.startswith("audiomarathon_omnispeed_")
               for name in audio_marathon)
