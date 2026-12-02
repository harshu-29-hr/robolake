from pathlib import Path

import numpy as np
import pytest
from mcap_ros2.writer import Writer

from robolake.autoconfig import suggest_config, to_yaml
from robolake.schema import RobotConfig, Role
from robolake.sim import IMAGE_DEF, JOINT_STATE_DEF, SimConfig, _render, simulate

T0 = 1_767_225_600_000_000_000
TWIST_DEF = (
    "geometry_msgs/Vector3 linear\ngeometry_msgs/Vector3 angular\n" + "=" * 80
    + "\nMSG: geometry_msgs/Vector3\nfloat64 x\nfloat64 y\nfloat64 z"
)


def header(t: int) -> dict:
    return {"stamp": {"sec": t // 1_000_000_000, "nanosec": t % 1_000_000_000}, "frame_id": ""}


@pytest.fixture
def franka_like(tmp_path: Path) -> Path:
    """Topic layout of a real bimanual Franka recording, with tiny synthetic payloads."""
    joints = [
        "/garmi/left/franka_robot_state_broadcaster/measured_joint_states",
        "/garmi/right/franka_robot_state_broadcaster/measured_joint_states",
        "/garmi/left/franka_robot_state_broadcaster/desired_joint_states",
        "/garmi/left/franka_gripper/joint_states",
        "/garmi/left/franka_robot_state_broadcaster/external_joint_torques",
    ]
    path = tmp_path / "franka_like.mcap"
    image = _render(np.zeros(6), (64, 48))
    with open(path, "wb") as f:
        w = Writer(f)
        js = w.register_msgdef("sensor_msgs/msg/JointState", JOINT_STATE_DEF)
        img = w.register_msgdef("sensor_msgs/msg/CompressedImage", IMAGE_DEF)
        tw = w.register_msgdef("geometry_msgs/msg/Twist", TWIST_DEF)
        for i in range(200):
            t = T0 + i * 10_000_000
            for topic in joints:
                w.write_message(topic, js, {"header": header(t), "name": ["j1", "j2"], "position": [0.1, 0.2],
                                            "velocity": [], "effort": [1.0, 2.0]}, log_time=t, publish_time=t)
            w.write_message("/cmd_vel", tw, {"linear": {"x": 0, "y": 0, "z": 0}, "angular": {"x": 0, "y": 0, "z": 0}},
                            log_time=t, publish_time=t)
            if i % 4 == 0:
                for topic in ["/cam_left/color/image_raw/compressed", "/cam_left/depth/compressedDepth"]:
                    w.write_message(topic, img, {"header": header(t), "format": "jpeg", "data": image},
                                    log_time=t, publish_time=t)
        w.finish()
    return path


def roles(config: RobotConfig) -> dict[str, str]:
    return {s.topic: s.role.value for s in config.streams}


def test_simulated_recording_is_fully_detected(tmp_path):
    suggestion = suggest_config(simulate(tmp_path / "sim.mcap", SimConfig(seconds=4)))
    by_name = {s.name: s for s in suggestion.config.streams}
    assert set(by_name) == {"observation.state", "action", "observation.images.camera"}
    assert by_name["observation.state"].nominal_hz == 100  # duplicates are not counted as extra rate
    assert by_name["action"].msg_field == "points.0.positions"
    assert by_name["observation.state"].names[0] == "shoulder_pan"


def test_roles_follow_topic_names(franka_like):
    r = roles(suggest_config(franka_like).config)
    assert r["/garmi/left/franka_robot_state_broadcaster/desired_joint_states"] == "action"
    assert r["/garmi/left/franka_gripper/joint_states"] == "other"
    assert r["/garmi/left/franka_robot_state_broadcaster/external_joint_torques"] == "other"
    assert r["/cam_left/color/image_raw/compressed"] == "camera"


def test_exactly_one_state_stream(franka_like):
    config = suggest_config(franka_like).config
    states = config.by_role(Role.STATE)
    assert len(states) == 1 and states[0].name == "observation.state"
    assert sum("measured" in s.topic for s in config.by_role(Role.OTHER)) == 1  # the other arm is kept as 'other'


def test_unsupported_topics_are_reported_not_guessed(franka_like):
    skipped = suggest_config(franka_like).skipped
    assert "/cmd_vel" in skipped
    assert "depth" in skipped["/cam_left/depth/compressedDepth"]


def test_yaml_round_trip(tmp_path):
    config = suggest_config(simulate(tmp_path / "sim.mcap", SimConfig(seconds=2))).config
    path = tmp_path / "robot.yaml"
    path.write_text(to_yaml(config))
    assert RobotConfig.from_yaml(path) == config


def test_protobuf_recording_like_abc130k(abc_like):
    """Foxglove/Protobuf messages: RobotState arms, GripperState, CompressedVideo cameras."""
    from robolake.pipeline import run_pipeline

    suggestion = suggest_config(abc_like)
    r = roles(suggestion.config)
    assert r["/left-arm-state"] == "state" and r["/right-arm-state"] == "other"
    assert r["/left-arm-action"] == "action" and r["/left-ee-state"] == "other"
    assert r["/top-camera"] == "camera"
    assert "not supported" in suggestion.skipped["/instruction"]
    assert "json encoding" in suggestion.skipped["/left-arm-state.plot"]

    result = run_pipeline(abc_like, suggestion.config, build=False)
    assert result.report.status == "pass"
    assert result.fps == 30 and result.ingest.stamp_fallbacks == {}  # Protobuf 'timestamp' is the sensor clock