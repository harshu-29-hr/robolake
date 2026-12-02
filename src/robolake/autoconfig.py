"""Draft a robot config automatically by looking at a recording's topics.

Rules are deliberately simple and explainable:
- CompressedImage / CompressedVideo      -> camera  (ROS 2 or Foxglove)
- JointTrajectory                        -> action  (points.0.positions)
- JointState / RobotState                -> state or action, by topic name; grippers and torques -> other
- GripperState                           -> other   (position)
- Float32/64MultiArray                   -> other   (data)
Both ROS 2 (CDR) and Protobuf messages are read. Everything else is skipped and reported, never guessed.
"""

import re
from dataclasses import dataclass, field
from pathlib import Path

import yaml
from mcap.reader import make_reader

from robolake.ingest.mcap_reader import (
    SUPPORTED_ENCODINGS,
    _stamp_ns,
    decoders,
    is_echo,
)
from robolake.schema import RobotConfig, Role, StreamSpec

ACTION_WORDS = ("command", "cmd", "desired", "target", "goal", "leader", "action", "reference", "setpoint")
STATE_WORDS = ("measured", "follower", "actual", "current")
NOISE_TOKENS = {
    "compressed", "image", "image_raw", "image_rect_raw", "image_rect_color", "color",
    "joint_states", "joint_state", "joint_trajectory",
}


@dataclass
class Suggestion:
    config: RobotConfig
    skipped: dict[str, str] = field(default_factory=dict)  # topic -> reason


def suggest_config(path: str | Path, robot_type: str = "auto", sample_seconds: float = 5.0) -> Suggestion:
    path = Path(path)
    with open(path, "rb") as f:
        summary = make_reader(f).get_summary()
    if summary is None or summary.statistics is None:
        raise ValueError("recording has no summary section; cannot auto-configure")
    stats = summary.statistics

    candidates: list[tuple[str, str, str]] = []  # (topic, schema, kind)
    skipped: dict[str, str] = {}
    for channel_id, channel in summary.channels.items():
        schema = summary.schemas[channel.schema_id].name
        count = stats.channel_message_counts.get(channel_id, 0)
        kind = _kind(channel.topic, schema)
        if count == 0:
            skipped[channel.topic] = "no messages"
        elif channel.message_encoding not in SUPPORTED_ENCODINGS:
            skipped[channel.topic] = f"{channel.message_encoding} encoding is not supported yet"
        elif kind == "depth":
            skipped[channel.topic] = "depth images are not supported yet"
        elif kind is None:
            skipped[channel.topic] = f"message type {schema} is not supported yet"
        else:
            candidates.append((channel.topic, schema, kind))

    observed = _observe(path, [c[0] for c in candidates], stats.message_start_time, sample_seconds)
    duration_s = max((stats.message_end_time - stats.message_start_time) / 1e9, 1e-9)
    counts = {c.topic: stats.channel_message_counts.get(i, 0) for i, c in summary.channels.items()}

    specs: list[StreamSpec] = []
    used: set[str] = set()
    for topic, _schema, kind in sorted(candidates):
        info = observed.get(topic, {})
        hz = info.get("hz") or counts[topic] / duration_s
        names = info.get("names")
        if kind == "camera":
            specs.append(StreamSpec(name=_unique(f"observation.images.{_slug(topic)}", used), role=Role.CAMERA,
                                    topic=topic, nominal_hz=_round_hz(hz)))
        elif kind == "trajectory":
            specs.append(StreamSpec(name=_unique(f"action.{_slug(topic)}", used), role=Role.ACTION, topic=topic,
                                    msg_field="points.0.positions", names=names, unit="rad",
                                    nominal_hz=_round_hz(hz)))
        elif kind == "array":
            specs.append(StreamSpec(name=_unique(f"other.{_slug(topic)}", used), role=Role.OTHER, topic=topic,
                                    msg_field="data", nominal_hz=_round_hz(hz)))
        elif kind == "gripper":
            specs.append(StreamSpec(name=_unique(f"other.{_slug(topic)}", used), role=Role.OTHER, topic=topic,
                                    msg_field="position", names=names, nominal_hz=_round_hz(hz)))
        else:  # joint state
            role, msg_field, unit = _joint_state_role(topic)
            prefix = {"state": "observation.state", "action": "action", "other": "other"}[role.value]
            specs.append(StreamSpec(name=_unique(f"{prefix}.{_slug(topic)}", used), role=role, topic=topic,
                                    msg_field=msg_field, names=names, unit=unit, nominal_hz=_round_hz(hz)))

    specs = _pick_one_state(specs)
    specs = _simplify_names(specs)
    return Suggestion(config=RobotConfig(robot_type=robot_type, streams=specs), skipped=skipped)

def with_measured_rates(config: RobotConfig, path: str | Path, sample_seconds: float = 5.0) -> RobotConfig:
    """The same streams, with each stream's rate measured in this recording (recordings can differ)."""
    path = Path(path)
    with open(path, "rb") as f:
        summary = make_reader(f).get_summary()
    stats = summary.statistics
    topics = [s.topic for s in config.streams]
    observed = _observe(path, topics, stats.message_start_time, sample_seconds)
    duration_s = max((stats.message_end_time - stats.message_start_time) / 1e9, 1e-9)
    counts = {c.topic: stats.channel_message_counts.get(i, 0) for i, c in summary.channels.items()}
    streams = []
    for spec in config.streams:
        hz = observed.get(spec.topic, {}).get("hz") or counts.get(spec.topic, 0) / duration_s
        streams.append(spec.model_copy(update={"nominal_hz": _round_hz(hz)}) if hz else spec)
    return config.model_copy(update={"streams": streams})

def to_yaml(config: RobotConfig) -> str:
    data = config.model_dump(mode="json", exclude_none=True)
    return yaml.safe_dump(data, sort_keys=False, width=120)


KINDS = {  # last part of the message type name -> kind
    "CompressedImage": "camera",
    "CompressedVideo": "camera",
    "JointTrajectory": "trajectory",
    "JointState": "joint_state",
    "RobotState": "joint_state",
    "GripperState": "gripper",
    "Float64MultiArray": "array",
    "Float32MultiArray": "array",
}


def _kind(topic: str, schema: str) -> str | None:
    """Kind of stream from its message type, e.g. 'sensor_msgs/msg/JointState' or 'foxglove.CompressedVideo'."""
    kind = KINDS.get(re.split(r"[/.]", schema)[-1])
    if kind == "camera" and "depth" in topic.lower():
        return "depth"
    return kind


def _joint_state_role(topic: str) -> tuple[Role, str, str | None]:
    t = topic.lower()
    if "torque" in t or "effort" in t:
        return Role.OTHER, "effort", "N*m"
    if "gripper" in t:
        return Role.OTHER, "position", "m"
    if any(w in t for w in ACTION_WORDS):
        return Role.ACTION, "position", "rad"
    return Role.STATE, "position", "rad"


def _pick_one_state(specs: list[StreamSpec]) -> list[StreamSpec]:
    """Exactly one state stream: prefer 'measured'-like names, then the fastest. Demote the rest to 'other'."""
    states = [s for s in specs if s.role is Role.STATE]
    if not states:
        joints = [s for s in specs if s.role in (Role.OTHER, Role.ACTION) and s.msg_field == "position"]
        if not joints:
            raise ValueError("no robot joint data found (JointState, RobotState or JointTrajectory topics)")
        specs = [s.model_copy(update={"role": Role.STATE, "unit": s.unit or "rad"}) if s is joints[0] else s
                 for s in specs]
        states = [s for s in specs if s.role is Role.STATE]

    def score(s: StreamSpec) -> tuple:
        return (any(w in s.topic.lower() for w in STATE_WORDS), s.nominal_hz or 0)

    keep = max(states, key=score)
    return [s if s.role is not Role.STATE or s is keep else s.model_copy(update={"role": Role.OTHER}) for s in specs]


def _simplify_names(specs: list[StreamSpec]) -> list[StreamSpec]:
    """Use the plain LeRobot names when there is only one stream of a kind."""
    out = []
    actions = [s for s in specs if s.role is Role.ACTION]
    for s in specs:
        if s.role is Role.STATE:
            s = s.model_copy(update={"name": "observation.state"})
        elif s.role is Role.ACTION and len(actions) == 1:
            s = s.model_copy(update={"name": "action"})
        elif s.role is Role.OTHER and not s.name.startswith("other."):  # a demoted state stream
            s = s.model_copy(update={"name": "other." + s.name.rsplit(".", 1)[-1]})
        out.append(s)
    return out


def _observe(path: Path, topics: list[str], start_ns: int, seconds: float) -> dict[str, dict]:
    """Decode the first few seconds: the real rate (duplicates removed) and the joint names."""
    stamps: dict[str, set[int]] = {t: set() for t in topics}
    log_times: dict[str, list[int]] = {t: [] for t in topics}  # for messages without a sensor stamp
    last: dict[str, tuple[int, bytes]] = {}
    names: dict[str, list[str]] = {}
    end_ns = start_ns + int(seconds * 1e9)
    with open(path, "rb") as f:
        reader = make_reader(f, decoder_factories=decoders())
        for _s, channel, message, msg in reader.iter_decoded_messages(topics=topics, ending_before=end_ns):
            topic = channel.topic
            stamp = _stamp_ns(msg)
            if stamp:
                stamps[topic].add(stamp)
            elif not is_echo(last.get(topic), message):
                log_times[topic].append(message.log_time)
                last[topic] = (message.log_time, bytes(message.data))
            if topic not in names:
                labels = list(getattr(msg, "name", None) or getattr(msg, "joint_names", None) or [])
                values = getattr(msg, "position", None)
                if values is None and getattr(msg, "points", None):
                    values = msg.points[0].positions
                if labels and values is not None and len(labels) == len(values):
                    names[topic] = labels
    return {t: {"hz": _rate(sorted(stamps[t]) or log_times[t]), "names": names.get(t)} for t in topics}


def _rate(times: list[int]) -> float | None:
    if len(times) < 3 or times[-1] <= times[0]:
        return None
    return (len(times) - 1) / ((times[-1] - times[0]) / 1e9)


def _round_hz(hz: float) -> float:
    return float(max(1, round(hz)))


def _slug(topic: str) -> str:
    parts = [
        p for p in topic.strip("/").split("/")
        if p and p.lower() not in NOISE_TOKENS and not p.lower().endswith(("_broadcaster", "_node", "_controller"))
    ]
    deduped = [p for i, p in enumerate(parts) if i == 0 or p != parts[i - 1]]
    return re.sub(r"[^A-Za-z0-9_]+", "_", "_".join(deduped) or "stream")


def _unique(name: str, used: set[str]) -> str:
    candidate, i = name, 2
    while candidate in used:
        candidate, i = f"{name}_{i}", i + 1
    used.add(candidate)
    return candidate