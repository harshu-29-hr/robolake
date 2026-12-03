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



def write_lerobot_like(
    root: Path,
    lengths: tuple[int, ...] = (40, 60, 50),
    fps: float = 30,
    version: str = "v3.0",
    episodes_per_file: int = 2,
    nan_episode: int | None = None,
    drift_episode: int | None = None,
    total_frames_offset: int = 0,
    video_fps: float | None = None,
) -> Path:
    """A small LeRobot dataset (v3.0 or v2.1 layout) with optional planted problems. Videos are placeholder bytes."""
    import json

    import pyarrow as pa
    import pyarrow.parquet as pq

    joints = [f"joint_{i}" for i in range(6)]
    vector = pa.list_(pa.float32(), 6)
    features = {
        "observation.state": {"dtype": "float32", "shape": [6], "names": joints},
        "action": {"dtype": "float32", "shape": [6], "names": joints},
        "observation.images.top": {"dtype": "video", "shape": [240, 320, 3], "names": ["height", "width", "channels"],
                                   "info": {"video.fps": video_fps or fps, "video.codec": "av1",
                                            "video.width": 320, "video.height": 240}},
        **{c: {"dtype": "float32" if c == "timestamp" else "int64", "shape": [1], "names": None}
           for c in ("timestamp", "frame_index", "episode_index", "index", "task_index")},
    }
    v3 = version.startswith("v3")
    data_path = ("data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet" if v3
                 else "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet")

    def episode_table(index: int, length: int, first_row: int) -> pa.Table:
        scale = 1.05 if index == drift_episode else 1.0  # timestamps run 5% fast
        state = [[float(np.sin(f / 10 + j)) for j in range(6)] for f in range(length)]
        action = [[v + 0.01 for v in row] for row in state]
        if index == nan_episode:
            action[length // 2][0] = float("nan")
        return pa.table({
            "observation.state": pa.array(state, vector), "action": pa.array(action, vector),
            "timestamp": pa.array([f / fps * scale for f in range(length)], pa.float32()),
            "frame_index": pa.array(range(length), pa.int64()),
            "episode_index": pa.array([index] * length, pa.int64()),
            "index": pa.array(range(first_row, first_row + length), pa.int64()),
            "task_index": pa.array([0] * length, pa.int64()),
        })

    (root / "meta").mkdir(parents=True, exist_ok=True)
    rows, first_row, episode_rows, files = [], 0, [], {}
    for index, length in enumerate(lengths):
        file_index = index // episodes_per_file
        table = episode_table(index, length, first_row)
        if v3:
            files.setdefault(file_index, []).append(table)
            episode_rows.append({"episode_index": index, "tasks": ["pick up the cube"], "length": length,
                                 "data/chunk_index": 0, "data/file_index": file_index,
                                 "dataset_from_index": first_row, "dataset_to_index": first_row + length})
        else:
            path = root / data_path.format(episode_chunk=0, episode_index=index)
            path.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(table, path)
            rows.append(json.dumps({"episode_index": index, "tasks": ["pick up the cube"], "length": length}))
        first_row += length
    if v3:
        for file_index, tables in files.items():
            path = root / data_path.format(chunk_index=0, file_index=file_index)
            path.parent.mkdir(parents=True, exist_ok=True)
            pq.write_table(pa.concat_tables(tables), path)
        (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True, exist_ok=True)
        pq.write_table(pa.Table.from_pylist(episode_rows), root / "meta" / "episodes" / "chunk-000" / "file-000.parquet")
    else:
        (root / "meta" / "episodes.jsonl").write_text("\n".join(rows) + "\n")

    info = {"codebase_version": version, "robot_type": "so100_like", "fps": fps, "total_episodes": len(lengths),
            "total_frames": sum(lengths) + total_frames_offset, "chunks_size": 1000, "features": features,
            "data_path": data_path, "video_path": "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"}
    (root / "meta" / "info.json").write_text(json.dumps(info, indent=2))
    video = root / "videos" / "observation.images.top" / "chunk-000" / "file-000.mp4"
    video.parent.mkdir(parents=True, exist_ok=True)
    video.write_bytes(b"placeholder video: robolake must never read this")
    return root