"""Read a ROS 2 or Protobuf MCAP recording into robolake's canonical tables."""

from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.parquet as pq
from mcap.reader import make_reader
from mcap_protobuf.decoder import DecoderFactory as ProtobufDecoderFactory
from mcap_ros2.decoder import DecoderFactory as Ros2DecoderFactory

from robolake.schema import CAMERA_FRAMES, NUMERIC_SAMPLES, RobotConfig, Role

ECHO_WINDOW_NS = 1_000_000  # 1 ms, see is_echo()
SUPPORTED_ENCODINGS = ("cdr", "protobuf")  # ROS 2 and Protobuf (e.g. Foxglove schemas)


def decoders() -> list:
    """Message decoders for every supported encoding; MCAP picks the right one per channel."""
    return [Ros2DecoderFactory(), ProtobufDecoderFactory()]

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
    last_unstamped: dict[str, tuple[int, bytes]] = {}  # stream -> (log_time, payload) of the last kept message

    with open(path, "rb") as f:
        reader = make_reader(f, decoder_factories=decoders())
        for _schema, channel, message, ros_msg in reader.iter_decoded_messages(topics=list(by_topic)):
            spec = by_topic[channel.topic]
            messages_read[spec.name] += 1

            # Sensor time first; fall back to recorder time if the stamp is missing or zero.
            stamp = _stamp_ns(ros_msg) if config.time_source == "header" else None
            if not stamp and config.time_source == "header":
                fallbacks[spec.name] += 1
            t_ns = stamp or message.log_time

            # Same stream + same timestamp = duplicate (Step 1B: all were identical copies).
            key = (spec.name, t_ns)
            if key in seen:
                duplicates[spec.name] += 1
                continue
            # No sensor stamp: a re-published copy gets a slightly later recorder time,
            # so it is matched by content instead (Step 10.11).
            if not stamp:
                if is_echo(last_unstamped.get(spec.name), message):
                    duplicates[spec.name] += 1
                    continue
                last_unstamped[spec.name] = (message.log_time, bytes(message.data))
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


def is_echo(previous: tuple[int, bytes] | None, message: Any) -> bool:
    """A re-published copy: byte-identical to the previous kept message AND less than 1 ms after it.

    Only used for messages without a sensor stamp, where copies can't be matched by timestamp.
    A still robot repeating the same values at its normal rate is not an echo: it arrives a full period later.
    """
    return (
        previous is not None
        and message.log_time - previous[0] < ECHO_WINDOW_NS
        and bytes(message.data) == previous[1]
    )


def _stamp_ns(msg: Any) -> int | None:
    """Sensor time: ROS 2 'header.stamp' (sec/nanosec) or a Protobuf 'timestamp' (seconds/nanos)."""
    header = getattr(msg, "header", None)
    if header is not None:
        return header.stamp.sec * 1_000_000_000 + header.stamp.nanosec
    stamp = getattr(msg, "timestamp", None)
    if stamp is not None and hasattr(stamp, "seconds"):
        return stamp.seconds * 1_000_000_000 + stamp.nanos
    return None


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