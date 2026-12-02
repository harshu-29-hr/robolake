"""Shared test helpers."""

from pathlib import Path

import numpy as np
import pytest
from google.protobuf import (
    descriptor_pb2,
    descriptor_pool,
    message_factory,
    timestamp_pb2,
)
from mcap.writer import Writer
from mcap_protobuf.schema import register_schema

T0 = 1_767_225_600_000_000_000
F = descriptor_pb2.FieldDescriptorProto


def _protobuf_classes() -> dict:
    """Build Protobuf message classes at runtime, shaped like the ABC-130k / Foxglove schemas."""
    pool = descriptor_pool.DescriptorPool()
    timestamp_file = descriptor_pb2.FileDescriptorProto()
    timestamp_pb2.DESCRIPTOR.CopyToProto(timestamp_file)
    pool.Add(timestamp_file)

    def message(file, name, fields):
        msg = file.message_type.add(name=name)
        msg.field.add(name="timestamp", number=1, type=F.TYPE_MESSAGE, type_name=".google.protobuf.Timestamp",
                      label=F.LABEL_OPTIONAL)
        for number, (field_name, field_type, label) in enumerate(fields, start=2):
            msg.field.add(name=field_name, number=number, type=field_type, label=label)

    robot = descriptor_pb2.FileDescriptorProto(name="robot.proto", syntax="proto3",
                                               dependency=["google/protobuf/timestamp.proto"])
    message(robot, "RobotState", [("position", F.TYPE_DOUBLE, F.LABEL_REPEATED)])
    message(robot, "GripperState", [("position", F.TYPE_DOUBLE, F.LABEL_REPEATED)])
    message(robot, "Instructions", [("data", F.TYPE_STRING, F.LABEL_OPTIONAL)])
    pool.Add(robot)

    foxglove = descriptor_pb2.FileDescriptorProto(name="foxglove/CompressedVideo.proto", package="foxglove",
                                                  syntax="proto3", dependency=["google/protobuf/timestamp.proto"])
    message(foxglove, "CompressedVideo", [("frame_id", F.TYPE_STRING, F.LABEL_OPTIONAL),
                                          ("data", F.TYPE_BYTES, F.LABEL_OPTIONAL),
                                          ("format", F.TYPE_STRING, F.LABEL_OPTIONAL)])
    pool.Add(foxglove)
    names = ["RobotState", "GripperState", "Instructions", "foxglove.CompressedVideo"]
    return {n.split(".")[-1]: message_factory.GetMessageClass(pool.FindMessageTypeByName(n)) for n in names}


def write_abc_like(
    path: Path, seconds: float = 3.0, seed: int = 0, dropped_frames: tuple[int, ...] = (), arm_hz: int = 50
) -> Path:
    """A bimanual recording in Protobuf, laid out like Voxel51/ABC-130k: arms and grippers at arm_hz, cameras at 30 Hz."""
    classes = _protobuf_classes()
    rng = np.random.default_rng(seed)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        writer = Writer(f)
        writer.start(profile="", library="robolake-tests")
        channels = {}
        for topic, cls in [
            ("/left-arm-state", "RobotState"), ("/right-arm-state", "RobotState"),
            ("/left-arm-action", "RobotState"), ("/right-arm-action", "RobotState"),
            ("/left-ee-state", "GripperState"), ("/right-ee-state", "GripperState"),
            ("/left-wrist-camera", "CompressedVideo"), ("/right-wrist-camera", "CompressedVideo"),
            ("/top-camera", "CompressedVideo"), ("/instruction", "Instructions"),
        ]:
            schema_id = register_schema(writer, classes[cls])
            channels[topic] = (writer.register_channel(topic=topic, message_encoding="protobuf", schema_id=schema_id),
                               classes[cls])
        plot_schema = writer.register_schema(name="abc130k.PlotScalars", encoding="jsonschema", data=b"{}")
        plot = writer.register_channel(topic="/left-arm-state.plot", message_encoding="json", schema_id=plot_schema)

        def write(topic: str, t_ns: int, **fields) -> None:
            channel_id, cls = channels[topic]
            msg = cls(**fields)
            msg.timestamp.FromNanoseconds(t_ns)
            writer.add_message(channel_id, log_time=t_ns, publish_time=t_ns, data=msg.SerializeToString())

        write("/instruction", T0, data="clear the kitchen counter")
        phase = rng.uniform(0, 3, 6)
        for i in range(int(seconds * arm_hz)):
            t = T0 + round(i * 1e9 / arm_hz)
            joints = list(np.sin(phase + 2 * i / arm_hz))
            for side in ("left", "right"):
                write(f"/{side}-arm-state", t, position=joints)
                write(f"/{side}-arm-action", t, position=joints)
                write(f"/{side}-ee-state", t, position=[0.5])
            writer.add_message(plot, log_time=t, publish_time=t, data=b'{"value": 0}')
        for i in range(int(seconds * 30)):
            if i in dropped_frames:
                continue
            t = T0 + round(i * 1e9 / 30)
            for camera in ("/left-wrist-camera", "/right-wrist-camera", "/top-camera"):
                write(camera, t, frame_id=camera, data=bytes(64), format="h264")
        writer.finish()
    return path


@pytest.fixture
def abc_like(tmp_path) -> Path:
    return write_abc_like(tmp_path / "abc_like" / "episode.fo.mcap")