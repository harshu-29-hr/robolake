"""Generate a simulated robot-arm recording as a ROS 2 MCAP file.

The output looks like a real teleoperation log (joint states, operator commands and a camera)
and includes the same problems found in real data, so the whole pipeline can be demoed and
tested on data anyone can share.
"""

from dataclasses import dataclass
from io import BytesIO
from math import cos, pi, sin
from pathlib import Path

import numpy as np
from mcap_ros2.writer import Writer
from PIL import Image, ImageDraw

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]

_SEP = "=" * 80
_TIME = "MSG: builtin_interfaces/Time\nint32 sec\nuint32 nanosec"
_DURATION = "MSG: builtin_interfaces/Duration\nint32 sec\nuint32 nanosec"
_HEADER = "MSG: std_msgs/Header\nbuiltin_interfaces/Time stamp\nstring frame_id"
_POINT = (
    "MSG: trajectory_msgs/JointTrajectoryPoint\nfloat64[] positions\nfloat64[] velocities\n"
    "float64[] accelerations\nfloat64[] effort\nbuiltin_interfaces/Duration time_from_start"
)


def _msgdef(main: str, *deps: str) -> str:
    parts = [main]
    for dep in deps:
        parts += [_SEP, dep]
    return "\n".join(parts)


JOINT_STATE_DEF = _msgdef(
    "std_msgs/Header header\nstring[] name\nfloat64[] position\nfloat64[] velocity\nfloat64[] effort", _HEADER, _TIME
)
TRAJECTORY_DEF = _msgdef(
    "std_msgs/Header header\nstring[] joint_names\nJointTrajectoryPoint[] points", _HEADER, _TIME, _POINT, _DURATION
)
IMAGE_DEF = _msgdef("std_msgs/Header header\nstring format\nuint8[] data", _HEADER, _TIME)


@dataclass
class SimConfig:
    seconds: float = 8.0
    idle_seconds: float = 1.0  # robot still at the start, like real recordings
    state_hz: float = 100.0
    command_hz: float = 50.0
    camera_hz: float = 15.0
    response_lag_s: float = 0.1  # how far the measured joints trail the commands
    sensor_noise_rad: float = 0.0001  # encoder noise; must stay below the idle-detection threshold (1e-3)
    duplicate_states: bool = True  # every joint state published twice (seen in real data)
    stamp_commands: bool = False  # real operator commands had no sensor timestamp
    dropped_camera_frames: tuple[int, ...] = (40,)  # frame indexes that never arrive
    image_size: tuple[int, int] = (320, 240)
    seed: int = 0
    start_ns: int = 1_767_225_600_000_000_000  # 2026-01-01 00:00:00 UTC


def commanded_positions(t: float, cfg: SimConfig) -> np.ndarray:
    """Operator command at time t: still during the idle period, then a smooth reach-and-grasp loop."""
    t = max(t, cfg.idle_seconds)
    phase = 2 * pi * (t - cfg.idle_seconds) / 4.0  # one reach cycle every 4 s
    return np.array(
        [
            0.6 * sin(phase / 2),  # shoulder_pan
            0.3 - 0.4 * (1 - cos(phase)) / 2,  # shoulder_lift
            0.8 + 0.5 * (1 - cos(phase)) / 2,  # elbow_flex
            -0.3 * sin(phase),  # wrist_flex
            0.2 * sin(phase / 2),  # wrist_roll
            1.0 if sin(phase) > 0 else 0.1,  # gripper: open, then closed
        ]
    )


def simulate(path: str | Path, cfg: SimConfig | None = None) -> Path:
    """Write a simulated recording to `path` and return it."""
    cfg = cfg or SimConfig()
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(cfg.seed)

    with open(path, "wb") as f:
        writer = Writer(f)
        js = writer.register_msgdef("sensor_msgs/msg/JointState", JOINT_STATE_DEF)
        traj = writer.register_msgdef("trajectory_msgs/msg/JointTrajectory", TRAJECTORY_DEF)
        img = writer.register_msgdef("sensor_msgs/msg/CompressedImage", IMAGE_DEF)

        events = []  # (log_time_ns, kind, t_seconds, index)
        for kind, hz in (("state", cfg.state_hz), ("command", cfg.command_hz), ("camera", cfg.camera_hz)):
            for i in range(int(cfg.seconds * hz)):
                t = i / hz
                events.append((cfg.start_ns + int((t + rng.uniform(0.001, 0.004)) * 1e9), kind, t, i))
        events.sort()

        for log_ns, kind, t, i in events:
            stamp_ns = cfg.start_ns + int(t * 1e9)
            if kind == "state":
                measured = commanded_positions(t - cfg.response_lag_s, cfg) + rng.normal(0, cfg.sensor_noise_rad, len(JOINTS))
                msg = {"header": _header(stamp_ns), "name": JOINTS, "position": measured.tolist(),
                       "velocity": [], "effort": []}
                for _ in range(2 if cfg.duplicate_states else 1):
                    writer.write_message("/joint_states", js, msg, log_time=log_ns, publish_time=log_ns)
            elif kind == "command":
                point = {"positions": commanded_positions(t, cfg).tolist(), "velocities": [], "accelerations": [],
                         "effort": [], "time_from_start": {"sec": 0, "nanosec": 0}}
                msg = {"header": _header(stamp_ns if cfg.stamp_commands else 0), "joint_names": JOINTS,
                       "points": [point]}
                writer.write_message("/leader/joint_trajectory", traj, msg, log_time=log_ns, publish_time=log_ns)
            elif i not in cfg.dropped_camera_frames:
                measured = commanded_positions(t - cfg.response_lag_s, cfg)
                msg = {"header": _header(stamp_ns), "format": "jpeg",
                       "data": _render(measured, cfg.image_size)}
                writer.write_message("/camera/image/compressed", img, msg, log_time=log_ns, publish_time=log_ns)
        writer.finish()
    return path


def _header(t_ns: int) -> dict:
    return {"stamp": {"sec": t_ns // 1_000_000_000, "nanosec": t_ns % 1_000_000_000}, "frame_id": ""}


def _render(q: np.ndarray, size: tuple[int, int]) -> bytes:
    """Draw a simple 2-link arm seen from the side, so the video visibly matches the joint data."""
    w, h = size
    image = Image.new("RGB", size, (235, 235, 230))
    draw = ImageDraw.Draw(image)
    draw.rectangle([0, int(h * 0.85), w, h], fill=(120, 120, 120))  # table
    base = (w / 2 + q[0] * w * 0.25, h * 0.85)
    a1 = -pi / 2 + q[1]
    elbow = (base[0] + 0.3 * h * cos(a1), base[1] + 0.3 * h * sin(a1))
    a2 = a1 + q[2]
    wrist = (elbow[0] + 0.25 * h * cos(a2), elbow[1] + 0.25 * h * sin(a2))
    draw.line([base, elbow, wrist], fill=(40, 90, 200), width=8)
    gap = 4 + 10 * q[5]
    draw.ellipse([wrist[0] - gap, wrist[1] - gap, wrist[0] + gap, wrist[1] + gap], outline=(200, 60, 40), width=3)
    buf = BytesIO()
    image.save(buf, format="JPEG", quality=85)
    return buf.getvalue()