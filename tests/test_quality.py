import json
import math

import pyarrow as pa
import pytest

from robolake.align.timeline import align
from robolake.ingest.mcap_reader import IngestResult
from robolake.schema import CAMERA_FRAMES, NUMERIC_SAMPLES, RobotConfig
from robolake.validate.quality import Status, validate

MS = 1_000_000
T0 = 1_700_000_000_000_000_000
CAM = "observation.images.cam"
STATE = "observation.state"


def make_result(state: dict[int, float], camera_ms: list[int], **counts) -> IngestResult:
    numeric = [
        {"episode_id": "ep", "stream": STATE, "t_ns": T0 + t * MS, "log_ns": T0 + t * MS, "values": [v]}
        for t, v in state.items()
    ]
    frames = [
        {"episode_id": "ep", "stream": CAM, "t_ns": T0 + t * MS, "log_ns": T0 + t * MS, "format": "jpeg",
         "data": b"img"}
        for t in camera_ms
    ]
    return IngestResult(
        numeric=pa.Table.from_pylist(numeric, schema=NUMERIC_SAMPLES),
        cameras=pa.Table.from_pylist(frames, schema=CAMERA_FRAMES),
        messages_read={STATE: len(state), CAM: len(camera_ms)},
        **counts,
    )


@pytest.fixture
def config() -> RobotConfig:
    return RobotConfig.model_validate(
        {
            "robot_type": "test_bot",
            "streams": [
                {"name": STATE, "role": "state", "topic": "/js", "msg_field": "position", "unit": "rad"},
                {"name": CAM, "role": "camera", "topic": "/cam"},
            ],
        }
    )


def moving_state() -> dict[int, float]:
    return {t: float(t) for t in range(0, 1001, 10)}  # changes every 10 ms


def check(report, name: str, stream: str):
    return next(c for c in report.checks if c.check == name and c.stream == stream)


def test_clean_episode_passes(config):
    result = make_result(moving_state(), list(range(0, 1001, 100)))
    report = validate(result, align(result, config, reference=CAM), config)
    assert report.status is Status.PASS


def test_stale_camera_warns(config):
    # camera frames 50 ms before each 10 fps grid frame -> images 50 ms old
    result = make_result(moving_state(), [0, *range(50, 1001, 100)])
    report = validate(result, align(result, config, fps=10), config)
    assert check(report, "camera_staleness", CAM).status is Status.WARN


def test_nan_values_fail(config):
    state = moving_state()
    state[500] = math.nan
    result = make_result(state, list(range(0, 1001, 100)))
    report = validate(result, align(result, config, reference=CAM), config)
    assert check(report, "finite_values", STATE).status is Status.FAIL
    assert report.status is Status.FAIL


def test_duplicates_and_clock_fallbacks_warn(config):
    result = make_result(
        moving_state(),
        list(range(0, 1001, 100)),
        duplicates_dropped={STATE: 50},
        stamp_fallbacks={CAM: 11},
    )
    report = validate(result, align(result, config, reference=CAM), config)
    assert check(report, "duplicates", STATE).status is Status.WARN
    assert check(report, "sensor_clock", CAM).status is Status.WARN


def test_idle_start_warns(config):
    state = {t: (0.0 if t < 500 else float(t)) for t in range(0, 1001, 10)}  # still for the first half
    result = make_result(state, list(range(0, 1001, 100)))
    report = validate(result, align(result, config, reference=CAM), config)
    assert check(report, "idle_start", STATE).status is Status.WARN


def test_report_writes_json_and_markdown(config, tmp_path):
    result = make_result(moving_state(), list(range(0, 1001, 100)))
    report = validate(result, align(result, config, reference=CAM), config)
    paths = report.write(tmp_path)
    data = json.loads(paths["json"].read_text())
    assert data["status"] == "pass"
    assert "Quality report" in paths["markdown"].read_text()