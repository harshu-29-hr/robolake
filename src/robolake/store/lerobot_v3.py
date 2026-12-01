"""Export an aligned episode in Hugging Face LeRobot v3 format."""

from collections.abc import Iterator
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

import numpy as np
import polars as pl
from PIL import Image

from robolake.align.timeline import AlignResult
from robolake.ingest.mcap_reader import IngestResult
from robolake.schema import RobotConfig, Role, StreamSpec


@dataclass
class EpisodeData:
    features: dict
    frames: list[dict]
    idle_frames_trimmed: int


def trim_idle_start(frames: pl.DataFrame, state: str, epsilon: float = 1e-3) -> tuple[pl.DataFrame, int]:
    """Drop leading frames where the robot state has not changed from the first frame."""
    rows = frames[state].to_list()
    first = rows[0]
    idle = 0
    for row in rows:
        if row is None or max(abs(a - b) for a, b in zip(row, first)) > epsilon:
            break
        idle += 1
    keep_from = max(idle - 1, 0)  # keep the last still frame so the episode starts at rest
    return frames.slice(keep_from), keep_from


def build_episode(
    ingest: IngestResult,
    aligned: AlignResult,
    config: RobotConfig,
    trim_idle: bool = True,
) -> EpisodeData:
    """Turn aligned frames into LeRobot feature specs and per-frame dicts (numpy + PIL)."""
    states = config.by_role(Role.STATE)
    actions = config.by_role(Role.ACTION)
    cameras = config.by_role(Role.CAMERA)
    if len(states) != 1:
        raise ValueError("LeRobot export needs exactly one state stream")

    frames = aligned.frames.drop_nulls([s.name for s in states + actions] + [f"{c.name}.src_t_ns" for c in cameras])
    trimmed = 0
    if trim_idle:
        frames, trimmed = trim_idle_start(frames, states[0].name)

    images = _image_lookup(ingest)
    first = frames.row(0, named=True)
    features = {
        "observation.state": _vector_feature(states[0], len(first[states[0].name])),
        "action": {
            "dtype": "float32",
            "shape": (sum(len(first[a.name]) for a in actions),),
            "names": [n for a in actions for n in _names(a, len(first[a.name]))],
        },
    }
    for cam in cameras:
        height, width = _decode(images[(cam.name, first[f"{cam.name}.src_t_ns"])]).shape[:2]
        features[cam.name] = {"dtype": "video", "shape": (height, width, 3), "names": ["height", "width", "channels"]}

    out = list(_frames(frames, states[0], actions, cameras, images))
    return EpisodeData(features=features, frames=out, idle_frames_trimmed=trimmed)


def export_lerobot(
    episode: EpisodeData,
    repo_id: str,
    root: str | Path,
    fps: int,
    task: str,
    robot_type: str | None = None,
):
    """Write the episode with the official LeRobot writer (optional dependency)."""
    try:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset
    except ImportError as e:  
        raise ImportError("LeRobot export needs the optional extra: uv sync --extra lerobot") from e

    dataset = LeRobotDataset.create(
        repo_id=repo_id, fps=fps, features=episode.features, root=root, robot_type=robot_type, use_videos=True
    )
    for frame in episode.frames:
        dataset.add_frame({**frame, "task": task})
    dataset.save_episode(parallel_encoding=False)  
    dataset.finalize()
    return dataset


def _frames(
    frames: pl.DataFrame,
    state: StreamSpec,
    actions: list[StreamSpec],
    cameras: list[StreamSpec],
    images: dict[tuple[str, int], bytes],
) -> Iterator[dict]:
    for row in frames.iter_rows(named=True):
        frame = {
            "observation.state": np.asarray(row[state.name], dtype=np.float32),
            "action": np.concatenate([np.asarray(row[a.name], dtype=np.float32) for a in actions]),
        }
        for cam in cameras:
            frame[cam.name] = _decode(images[(cam.name, row[f"{cam.name}.src_t_ns"])])
        yield frame


def _image_lookup(ingest: IngestResult) -> dict[tuple[str, int], bytes]:
    cams = ingest.cameras
    return dict(
        zip(
            zip(cams.column("stream").to_pylist(), cams.column("t_ns").to_pylist()),
            cams.column("data").to_pylist(),
        )
    )


def _decode(data: bytes) -> np.ndarray:
    return np.asarray(Image.open(BytesIO(data)).convert("RGB"))


def _names(spec: StreamSpec, size: int) -> list[str]:
    return spec.names or [f"{spec.name}.{i}" for i in range(size)]


def _vector_feature(spec: StreamSpec, size: int) -> dict:
    return {"dtype": "float32", "shape": (size,), "names": _names(spec, size)}