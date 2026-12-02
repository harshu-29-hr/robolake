from pathlib import Path

import pyarrow.parquet as pq
import pytest
from mcap_ros2.writer import Writer

from robolake.ingest.mcap_reader import read_mcap, write_parquet
from robolake.schema import RobotConfig

SEP = "=" * 80
TIME_DEF = "MSG: builtin_interfaces/Time\nint32 sec\nuint32 nanosec"
HEADER_DEF = "MSG: std_msgs/Header\nbuiltin_interfaces/Time stamp\nstring frame_id"


def msgdef(main: str, *deps: str) -> str:
    """Build a ROS 2 message definition: the main type, then each dependency after a separator."""
    parts = [main]
    for dep in deps:
        parts += [SEP, dep]
    return "\n".join(parts)


JOINT_STATE_DEF = msgdef(
    "std_msgs/Header header\nstring[] name\nfloat64[] position\nfloat64[] velocity\nfloat64[] effort",
    HEADER_DEF,
    TIME_DEF,
)
IMAGE_DEF = msgdef("std_msgs/Header header\nstring format\nuint8[] data", HEADER_DEF, TIME_DEF)

BASE_NS = 1_700_000_000_000_000_000


def header(t_ns: int) -> dict:
    return {"stamp": {"sec": t_ns // 1_000_000_000, "nanosec": t_ns % 1_000_000_000}, "frame_id": ""}


@pytest.fixture
def tiny_mcap(tmp_path: Path) -> Path:
    """3 joint states (one duplicated) + 2 camera frames, with log_time lagging the stamp."""
    path = tmp_path / "tiny.mcap"
    with open(path, "wb") as f:
        writer = Writer(f)
        js = writer.register_msgdef("sensor_msgs/msg/JointState", JOINT_STATE_DEF)
        img = writer.register_msgdef("sensor_msgs/msg/CompressedImage", IMAGE_DEF)
        for i, t in enumerate([0, 10, 10, 20]):  # t=10 ms appears twice
            t_ns = BASE_NS + t * 1_000_000
            writer.write_message(
                topic="/joint_states",
                schema=js,
                message={"header": header(t_ns), "name": ["j1", "j2"], "position": [0.1 * i, 0.2],
                         "velocity": [], "effort": []},
                log_time=t_ns + 2_000_000,
                publish_time=t_ns + 2_000_000,
            )
        for t in [0, 33]:
            t_ns = BASE_NS + t * 1_000_000
            writer.write_message(
                topic="/cam",
                schema=img,
                message={"header": header(t_ns), "format": "jpeg", "data": b"\xff\xd8fake"},
                log_time=t_ns + 5_000_000,
                publish_time=t_ns + 5_000_000,
            )
        writer.finish()
    return path


@pytest.fixture
def config() -> RobotConfig:
    return RobotConfig.model_validate(
        {
            "robot_type": "test_bot",
            "streams": [
                {"name": "observation.state", "role": "state", "topic": "/joint_states",
                 "msg_field": "position", "unit": "rad"},
                {"name": "observation.images.cam", "role": "camera", "topic": "/cam"},
            ],
        }
    )


def test_reads_numeric_and_camera_streams(tiny_mcap, config):
    result = read_mcap(tiny_mcap, config)
    assert result.numeric.num_rows == 3
    assert result.cameras.num_rows == 2
    assert result.cameras.column("format").to_pylist() == ["jpeg", "jpeg"]


def test_drops_duplicate_timestamps(tiny_mcap, config):
    result = read_mcap(tiny_mcap, config)
    assert result.messages_read["observation.state"] == 4
    assert result.duplicates_dropped == {"observation.state": 1}


def test_uses_sensor_time_not_log_time(tiny_mcap, config):
    result = read_mcap(tiny_mcap, config)
    t_ns = result.numeric.column("t_ns").to_pylist()
    log_ns = result.numeric.column("log_ns").to_pylist()
    assert t_ns[0] == BASE_NS
    assert all(log - t == 2_000_000 for t, log in zip(t_ns, log_ns))


def test_ignores_topics_not_in_config(tiny_mcap):
    cfg = RobotConfig.model_validate(
        {"robot_type": "x", "streams": [{"name": "observation.state", "role": "state",
                                         "topic": "/joint_states", "msg_field": "position", "unit": "rad"}]}
    )
    result = read_mcap(tiny_mcap, cfg)
    assert result.cameras.num_rows == 0


def test_writes_parquet(tiny_mcap, config, tmp_path):
    paths = write_parquet(read_mcap(tiny_mcap, config), tmp_path / "out")
    assert pq.read_table(paths["numeric"]).num_rows == 3
    assert pq.read_table(paths["cameras"]).num_rows == 2



@pytest.fixture
def echo_mcap(tmp_path: Path) -> Path:
    """Like the ROBOTIS leader arm: commands without a sensor stamp, each published twice 0.2 ms apart.

    The arm holds still, so every command is byte-identical; only the timing tells copies from real messages.
    """
    from robolake.sim import TRAJECTORY_DEF

    point = {"positions": [0.5, 0.1], "velocities": [], "accelerations": [], "effort": [],
             "time_from_start": {"sec": 0, "nanosec": 0}}
    command = {"header": header(0), "joint_names": ["j1", "j2"], "points": [point]}
    path = tmp_path / "echo.mcap"
    with open(path, "wb") as f:
        writer = Writer(f)
        js = writer.register_msgdef("sensor_msgs/msg/JointState", JOINT_STATE_DEF)
        traj = writer.register_msgdef("trajectory_msgs/msg/JointTrajectory", TRAJECTORY_DEF)
        for i in range(100):  # 1 second at 100 Hz
            t_ns = BASE_NS + i * 10_000_000
            writer.write_message("/joint_states", js, {"header": header(t_ns), "name": ["j1", "j2"],
                                 "position": [0.5, 0.1], "velocity": [], "effort": []},
                                 log_time=t_ns, publish_time=t_ns)
            for echo_ns in (0, 200_000):
                writer.write_message("/leader", traj, command, log_time=t_ns + echo_ns, publish_time=t_ns + echo_ns)
        writer.finish()
    return path


def test_unstamped_echoes_are_dropped_but_still_robot_is_kept(echo_mcap):
    config = RobotConfig.model_validate({"robot_type": "test_bot", "streams": [
        {"name": "observation.state", "role": "state", "topic": "/joint_states", "msg_field": "position", "unit": "rad"},
        {"name": "action", "role": "action", "topic": "/leader", "msg_field": "points.0.positions", "unit": "rad"},
    ]})
    result = read_mcap(echo_mcap, config)
    assert result.messages_read["action"] == 200
    assert result.duplicates_dropped["action"] == 100  # the 0.2 ms copies
    assert result.stamp_fallbacks["action"] == 200


def test_autoconfig_rate_ignores_unstamped_echoes(echo_mcap):
    from robolake.autoconfig import suggest_config

    by_topic = {s.topic: s for s in suggest_config(echo_mcap).config.streams}
    assert by_topic["/leader"].nominal_hz == 100  # not 200