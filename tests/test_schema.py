from pathlib import Path

import pyarrow as pa
import pytest
from pydantic import ValidationError

from robolake.schema import NUMERIC_SAMPLES, RobotConfig, Role, StreamSpec

EXAMPLE = Path(__file__).parent.parent / "examples" / "configs" / "robotis_ai_worker.yaml"


def test_example_config_loads():
    cfg = RobotConfig.from_yaml(EXAMPLE)
    assert cfg.time_source == "header"
    assert len(cfg.by_role(Role.STATE)) == 1
    assert len(cfg.by_role(Role.CAMERA)) == 3


def test_duplicate_stream_names_rejected():
    s = StreamSpec(name="observation.state", role="state", topic="/a", unit="rad")
    with pytest.raises(ValidationError, match="duplicate"):
        RobotConfig(robot_type="x", streams=[s, s])


def test_config_requires_state_stream():
    cam = StreamSpec(name="observation.images.head", role="camera", topic="/cam")
    with pytest.raises(ValidationError, match="state"):
        RobotConfig(robot_type="x", streams=[cam])


def test_state_stream_requires_unit():
    with pytest.raises(ValidationError, match="unit"):
        StreamSpec(name="observation.state", role="state", topic="/joint_states")


def test_camera_stream_rejects_unit():
    with pytest.raises(ValidationError, match="camera"):
        StreamSpec(name="observation.images.head", role="camera", topic="/cam", unit="rad")


def test_time_is_integer_nanoseconds():
    assert NUMERIC_SAMPLES.field("t_ns").type == pa.int64()