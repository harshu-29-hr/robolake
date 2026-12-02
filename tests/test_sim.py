from pathlib import Path

import pytest

from robolake.align.timeline import align
from robolake.ingest.mcap_reader import read_mcap
from robolake.schema import RobotConfig
from robolake.sim import SimConfig, simulate
from robolake.validate.quality import Status, validate

CONFIG = Path(__file__).parent.parent / "examples" / "configs" / "sim_arm.yaml"
CAMERA = "observation.images.front"


@pytest.fixture(scope="module")
def sim_run(tmp_path_factory):
    path = simulate(tmp_path_factory.mktemp("sim") / "sim.mcap", SimConfig(seconds=4.0))
    config = RobotConfig.from_yaml(CONFIG)
    result = read_mcap(path, config)
    return config, result


def test_simulation_has_expected_message_counts(sim_run):
    _, result = sim_run
    assert result.messages_read["observation.state"] == 800  # 100 Hz x 4 s, published twice
    assert result.messages_read["action"] == 200  # 50 Hz x 4 s
    assert result.messages_read[CAMERA] == 59  # 15 Hz x 4 s, one frame dropped


def test_simulation_reproduces_real_world_problems(sim_run):
    config, result = sim_run
    assert result.duplicates_dropped["observation.state"] == 400
    assert result.stamp_fallbacks["action"] == 200

    report = validate(result, align(result, config, reference=CAMERA), config)
    statuses = {(c.check, c.stream): c.status for c in report.checks}
    assert statuses[("duplicates", "observation.state")] is Status.WARN
    assert statuses[("sensor_clock", "action")] is Status.WARN
    assert statuses[("idle_start", "observation.state")] is Status.WARN
    assert report.status is Status.WARN  # usable, with warnings — never FAIL


def test_clean_simulation_passes(tmp_path):
    cfg = SimConfig(seconds=4.0, idle_seconds=0.0, duplicate_states=False, stamp_commands=True,
                    dropped_camera_frames=())
    config = RobotConfig.from_yaml(CONFIG)
    result = read_mcap(simulate(tmp_path / "clean.mcap", cfg), config)
    report = validate(result, align(result, config, reference=CAMERA), config)
    assert report.status is Status.PASS, [c for c in report.checks if c.status is not Status.PASS]


def test_simulation_is_deterministic(tmp_path):
    a = simulate(tmp_path / "a.mcap", SimConfig(seconds=1.0)).read_bytes()
    b = simulate(tmp_path / "b.mcap", SimConfig(seconds=1.0)).read_bytes()
    assert a == b



def test_dropped_camera_frame_is_flagged(sim_run):
    config, result = sim_run
    report = validate(result, align(result, config, reference=CAMERA), config)
    gaps = next(c for c in report.checks if c.check == "frame_gaps" and c.stream == CAMERA)
    assert gaps.status is Status.WARN
    assert gaps.message.startswith("1 of ") and "~1 missing" in gaps.message