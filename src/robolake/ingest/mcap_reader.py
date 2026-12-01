"""Read a ROS 2 MCAP log into robolake's canonical tables."""

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from mcap.reader import make_reader
from mcap_ros2.decoder import DecoderFactory

from robolake.schema import CAMERA_FRAMES, NUMERIC_SAMPLES, RobotConfig, Role


@dataclass
class IngestResult:
    """The canonical tables plus counts of everything the reader fixed or skipped."""

    numeric: pa.Table
    cameras: pa.Table
    messages_read: dict[str, int] = field(default_factory=dict)
    duplicates_dropped: dict[str, int] = field(default_factory=dict)
    stamp_fallbacks: dict[str, int] = field(default_factory=dict)
    skipped_empty: dict[str, int] = field(default_factory=dict)


def read_mcap(path: str | Path, config: RobotConfig, episode_id: str | None = None) -> IngestResult:
    path = Path(path)
    episode_id = episode_id or path.stem
    by_topic = {s.topic: s for s in config.streams}

    numeric_rows: list[dict[str, Any]] = []
    camera_rows: list[dict[str, Any]] = []
    seen: set[tuple[str, int]] = set()
    messages_read: dict[str, int] = defaultdict(int)
    duplicates: dict[str, int] = defaultdict(int)
    fallbacks: dict[str, int] = defaultdict(int)
    skipped: dict[str, int] = defaultdict(int)

    with open(path, "rb") as f:
        reader = make_reader(f, decoder_factories=[DecoderFactory()])
        for _schema, channel, message, ros_msg in reader.iter_decoded_messages(topics=list(by_topic)):
            spec = by_topic[channel.topic]
            messages_read[spec.name] += 1

            # Sensor time first; fall back to recorder time if the stamp is missing or zero.
            t_ns = _stamp_ns(ros_msg) if config.time_source == "header" else None
            if not t_ns:
                if config.time_source == "header":
                    fallbacks[spec.name] += 1
                t_ns = message.log_time

            # Same stream + same timestamp = duplicate (Step 1B: all were identical copies).
            key = (spec.name, t_ns)
            if key in seen:
                duplicates[spec.name] += 1
                continue
            seen.add(key)

            base = {"episode_id": episode_id, "stream": spec.name, "t_ns": t_ns, "log_ns": message.log_time}
            if spec.role is Role.CAMERA:
                camera_rows.append({**base, "format": _image_format(ros_msg.format), "data": bytes(ros_msg.data)})
            else:
                values = _resolve(ros_msg, spec.msg_field)
                if values is None:
                    skipped[spec.name] += 1
                    continue
                numeric_rows.append({**base, "values": [float(v) for v in values]})

    return IngestResult(
        numeric=pa.Table.from_pylist(numeric_rows, schema=NUMERIC_SAMPLES),
        cameras=pa.Table.from_pylist(camera_rows, schema=CAMERA_FRAMES),
        messages_read=dict(messages_read),
        duplicates_dropped=dict(duplicates),
        stamp_fallbacks=dict(fallbacks),
        skipped_empty=dict(skipped),
    )


def write_parquet(result: IngestResult, out_dir: str | Path) -> dict[str, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    paths = {"numeric": out / "numeric.parquet", "cameras": out / "cameras.parquet"}
    pq.write_table(result.numeric, paths["numeric"], compression="zstd")
    pq.write_table(result.cameras, paths["cameras"], compression="zstd")
    return paths


def _stamp_ns(ros_msg: Any) -> int | None:
    header = getattr(ros_msg, "header", None)
    if header is None:
        return None
    return header.stamp.sec * 1_000_000_000 + header.stamp.nanosec


def _resolve(msg: Any, field_path: str | None) -> Any:
    """Follow a path like 'position' or 'points.0.positions' into a message."""
    if field_path is None:
        raise ValueError("numeric streams need msg_field in the config")
    value = msg
    for part in field_path.split("."):
        if part.isdigit():
            index = int(part)
            if index >= len(value):
                return None  # e.g. a trajectory with no points
            value = value[index]
        else:
            value = getattr(value, part)
    return value


def _image_format(fmt: str) -> str:
    fmt = fmt.lower()
    if "jpeg" in fmt or "jpg" in fmt:
        return "jpeg"
    if "png" in fmt:
        return "png"
    return fmt or "unknown"