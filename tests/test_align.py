import pyarrow as pa
import pytest

from robolake.align.timeline import align
from robolake.ingest.mcap_reader import IngestResult
from robolake.schema import CAMERA_FRAMES, NUMERIC_SAMPLES, RobotConfig

MS = 1_000_000
T0 = 1_700_000_000_000_000_000


def make_result(state_ms: list[int], camera_ms: list[int]) -> IngestResult:
    numeric = [
        {"episode_id": "ep", "stream": "observation.state", "t_ns": T0 + t * MS, "log_ns": T0 + t * MS,
         "values": [float(t)]}
        for t in state_ms
    ]
    frames = [
        {"episode_id": "ep", "stream": "observation.images.cam", "t_ns": T0 + t * MS, "log_ns": T0 + t * MS,
         "format": "jpeg", "data": b"img"}
        for t in camera_ms
    ]
    return IngestResult(
        numeric=pa.Table.from_pylist(numeric, schema=NUMERIC_SAMPLES),
        cameras=pa.Table.from_pylist(frames, schema=CAMERA_FRAMES),
    )


@pytest.fixture
def config() -> RobotConfig:
    return RobotConfig.model_validate(
        {
            "robot_type": "test_bot",
            "streams": [
                {"name": "observation.state", "role": "state", "topic": "/js", "msg_field": "position",
                 "unit": "rad"},
                {"name": "observation.images.cam", "role": "camera", "topic": "/cam"},
            ],
        }
    )


def test_grid_covers_overlap_window(config):
    # state 0..1000 ms every 10 ms; camera 0..1000 ms every 100 ms -> 10 fps grid gives 11 frames
    result = make_result(list(range(0, 1001, 10)), list(range(0, 1001, 100)))
    aligned = align(result, config, fps=10)
    assert aligned.frames.height == 11
    assert aligned.frames["timestamp"].to_list()[:3] == [0.0, 0.1, 0.2]


def test_never_uses_future_samples(config):
    # state at 0, 95, 210 ms; frames at 0, 100, 200 ms -> frame 200 must use 95, not 210
    result = make_result([0, 95, 210], [0, 100, 200, 300])
    aligned = align(result, config, fps=10, tolerance_ms=150)
    states = aligned.frames["observation.state"].to_list()
    assert states[:3] == [[0.0], [95.0], [95.0]]
    assert aligned.frames["observation.state.age_ms"].to_list()[2] == 105.0


def test_gap_beyond_tolerance_is_null_and_lowers_coverage(config):
    # camera has a 400 ms hole between 100 and 500 ms
    result = make_result(list(range(0, 601, 10)), [0, 100, 500, 600])
    aligned = align(result, config, fps=10, tolerance_ms=100)
    cam = aligned.frames["observation.images.cam.src_t_ns"].to_list()
    assert cam.count(None) == 2  # frames at 300 and 400 ms
    assert aligned.coverage["observation.images.cam"] < 1.0
    assert aligned.coverage["observation.state"] == 1.0


def test_camera_columns_hold_pointers_not_bytes(config):
    result = make_result(list(range(0, 201, 10)), [0, 100, 200])
    aligned = align(result, config, fps=10)
    assert "data" not in aligned.frames.columns
    assert aligned.frames["observation.images.cam.src_t_ns"].to_list() == [T0, T0 + 100 * MS, T0 + 200 * MS]


def test_empty_stream_is_rejected(config):
    result = make_result(list(range(0, 201, 10)), [])
    with pytest.raises(ValueError, match="no samples"):
        align(result, config)



def test_reference_stream_sets_frame_times(config):
    # camera frames at uneven times; using it as reference gives zero camera staleness
    result = make_result(list(range(0, 401, 10)), [0, 70, 130, 210, 270, 340, 400])
    aligned = align(result, config, reference="observation.images.cam")
    assert aligned.frames.height == 7
    assert aligned.frames["observation.images.cam.age_ms"].to_list() == [0.0] * 7
    assert aligned.frames["timestamp"].to_list()[:2] == [0.0, 0.07]


def test_unknown_reference_is_rejected(config):
    result = make_result(list(range(0, 201, 10)), [0, 100, 200])
    with pytest.raises(ValueError, match="unknown reference"):
        align(result, config, reference="observation.images.nope")