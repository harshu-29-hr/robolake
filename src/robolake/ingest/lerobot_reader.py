"""Read LeRobot datasets (v3.0 and v2.x) into robolake's canonical tables, so the same quality checks apply.

A LeRobot dataset is already aligned: one row per frame at a fixed fps, with `timestamp`, `frame_index` and
`episode_index` columns. robolake reads the numeric features (state, action, ...) and checks them; camera
features are stored as video and are listed but not decoded.
"""

import json
from dataclasses import dataclass, field
from typing import Any

import pyarrow as pa
import pyarrow.compute as pc

from robolake.align.timeline import AlignResult, align
from robolake.ingest.mcap_reader import IngestResult
from robolake.schema import (
    CAMERA_FRAMES,
    NUMERIC_SAMPLES,
    RobotConfig,
    Role,
    StreamSpec,
)
from robolake.validate.quality import CheckResult, QualityReport, Status, validate

INDEX_COLUMNS = {"timestamp", "frame_index", "episode_index", "index", "task_index"}
NUMERIC_DTYPES = {"float32", "float64", "float16", "int32", "int64"}
EPISODE_COLUMNS = ["episode_index", "tasks", "length", "data/chunk_index", "data/file_index",
                   "dataset_from_index", "dataset_to_index"]


@dataclass
class LeRobotInfo:
    """The parts of meta/info.json that robolake uses."""

    version: str
    fps: float
    robot_type: str
    total_episodes: int
    total_frames: int
    features: dict[str, dict]
    data_path: str
    chunks_size: int = 1000

    @classmethod
    def from_json(cls, text: str | bytes) -> "LeRobotInfo":
        raw = json.loads(text)
        return cls(
            version=str(raw.get("codebase_version", "unknown")),
            fps=float(raw["fps"]),
            robot_type=str(raw.get("robot_type") or "unknown"),
            total_episodes=int(raw.get("total_episodes", 0)),
            total_frames=int(raw.get("total_frames", 0)),
            features=raw.get("features", {}),
            data_path=raw["data_path"],
            chunks_size=int(raw.get("chunks_size", 1000)),
        )

    @property
    def is_v3(self) -> bool:
        return self.version.startswith("v3")

    @property
    def numeric_features(self) -> list[str]:
        return [name for name, f in self.features.items()
                if name not in INDEX_COLUMNS and f.get("dtype") in NUMERIC_DTYPES]

    @property
    def camera_features(self) -> list[str]:
        return [name for name, f in self.features.items() if f.get("dtype") in ("video", "image")]


@dataclass
class LeRobotEpisode:
    index: int
    length: int
    tasks: list[str]
    data_path: str  # the Parquet file (inside the dataset) that holds this episode's rows
    size: int = 0  # this episode's share of that file, for download budgets

    @property
    def path(self) -> str:
        return f"episode_{self.index:06d}"

    @property
    def name(self) -> str:
        task = f" · {self.tasks[0]}" if self.tasks else ""
        return f"episode {self.index}{task}"


@dataclass
class LeRobotSuggestion:
    config: RobotConfig
    skipped: dict[str, str] = field(default_factory=dict)


def episodes_from_v3(table: pa.Table, info: LeRobotInfo) -> list[LeRobotEpisode]:
    """Episodes from the meta/episodes/*.parquet files of a v3.0 dataset."""
    episodes = []
    for row in table.select([c for c in EPISODE_COLUMNS if c in table.column_names]).to_pylist():
        path = info.data_path.format(chunk_index=row["data/chunk_index"], file_index=row["data/file_index"])
        episodes.append(LeRobotEpisode(row["episode_index"], row["length"], list(row.get("tasks") or []), path))
    return sorted(episodes, key=lambda e: e.index)


def episodes_from_jsonl(text: str, info: LeRobotInfo) -> list[LeRobotEpisode]:
    """Episodes from meta/episodes.jsonl of a v2.x dataset (one Parquet file per episode)."""
    episodes = []
    for line in text.splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        index = int(row["episode_index"])
        path = info.data_path.format(episode_chunk=index // info.chunks_size, episode_index=index)
        episodes.append(LeRobotEpisode(index, int(row["length"]), list(row.get("tasks") or []), path))
    return sorted(episodes, key=lambda e: e.index)


def config_from_info(info: LeRobotInfo) -> LeRobotSuggestion:
    """Streams from the dataset's own feature list: state, action and other numeric features. Cameras are skipped."""
    numeric = info.numeric_features
    state = "observation.state" if "observation.state" in numeric else next(
        (n for n in numeric if n.startswith("observation.")), None)
    if state is None:
        raise ValueError("no numeric observation feature (e.g. observation.state) in this dataset")

    streams = []
    for name in numeric:
        role = Role.STATE if name == state else Role.ACTION if name == "action" else Role.OTHER
        names = info.features[name].get("names")
        streams.append(StreamSpec(
            name=name, role=role, topic=name, msg_field=name, nominal_hz=info.fps,
            names=names if isinstance(names, list) and all(isinstance(n, str) for n in names) else None,
            unit="unknown" if role in (Role.STATE, Role.ACTION) else None,  # LeRobot does not record units
        ))
    skipped = {name: f"{info.features[name]['dtype']} frames are not decoded (timestamps come from the data rows)"
               for name in info.camera_features}
    return LeRobotSuggestion(RobotConfig(robot_type=info.robot_type, time_source="header", streams=streams), skipped)


def episode_rows(table: pa.Table, episode_index: int) -> pa.Table:
    """The rows of one episode (a v3 data file holds many episodes)."""
    return table.filter(pc.equal(table["episode_index"], episode_index))


def episode_to_ingest(rows: pa.Table, config: RobotConfig, episode_id: str) -> IngestResult:
    """One episode's rows as robolake's numeric table; repeated timestamps are dropped and counted as duplicates."""
    t_ns = [round(t * 1e9) for t in rows["timestamp"].to_pylist()]
    numeric_rows: list[dict[str, Any]] = []
    messages_read, duplicates = {}, {}
    for spec in config.streams:
        values = rows[spec.msg_field].to_pylist()
        seen: set[int] = set()
        messages_read[spec.name] = len(values)
        duplicates[spec.name] = 0
        for t, v in zip(t_ns, values):
            if t in seen:
                duplicates[spec.name] += 1
                continue
            seen.add(t)
            vector = v if isinstance(v, list) else [v]
            numeric_rows.append({"episode_id": episode_id, "stream": spec.name, "t_ns": t, "log_ns": t,
                                 "values": [float("nan") if x is None else float(x) for x in vector]})
    return IngestResult(
        numeric=pa.Table.from_pylist(numeric_rows, schema=NUMERIC_SAMPLES),
        cameras=CAMERA_FRAMES.empty_table(),
        messages_read=messages_read,
        duplicates_dropped=duplicates,
    )


def lerobot_checks(rows: pa.Table, episode: LeRobotEpisode, info: LeRobotInfo) -> list[CheckResult]:
    """Checks only a LeRobot dataset can fail: the episode index agrees with the data, timestamps follow fps."""
    results = []
    n = rows.num_rows
    status = Status.PASS if n == episode.length else Status.FAIL
    results.append(CheckResult("episode_length", "episode", status, n,
                               f"{n} rows in the data, {episode.length} in the episode index"))

    frame_index = rows["frame_index"].to_pylist()
    timestamps = rows["timestamp"].to_pylist()
    expected = list(range(n))
    status = Status.PASS if frame_index == expected else Status.FAIL
    broken = sum(a != b for a, b in zip(frame_index, expected))
    results.append(CheckResult("frame_index", "episode", status, broken,
                               f"{broken} of {n} rows out of order or missing (frame_index should count 0, 1, 2, ...)"))

    # LeRobot itself rejects a dataset whose timestamps drift from frame_index / fps by more than 1e-4 s.
    drift = max((abs(t - i / info.fps) for t, i in zip(timestamps, frame_index)), default=0.0)
    status = Status.PASS if drift <= 1e-4 else Status.WARN if drift < 0.5 / info.fps else Status.FAIL
    results.append(CheckResult("timestamp_drift", "episode", status, drift,
                               f"timestamps are at most {drift * 1000:.3f} ms away from frame_index / fps"))
    return results


def check_episode(
    rows: pa.Table, episode: LeRobotEpisode, info: LeRobotInfo, config: RobotConfig, episode_id: str
) -> tuple[QualityReport, AlignResult]:
    """Run robolake's quality checks on one LeRobot episode, plus the LeRobot-specific ones."""
    ingest = episode_to_ingest(rows, config, episode_id)
    aligned = align(ingest, config, fps=info.fps, tolerance_ms=max(100.0, 2000 / info.fps))
    report = validate(ingest, aligned, config)
    report.checks.extend(lerobot_checks(rows, episode, info))
    return report, aligned


def metadata_issues(info: LeRobotInfo, episodes: list[LeRobotEpisode]) -> list[str]:
    """Contradictions between meta/info.json and the episode index (cheap to check: metadata only)."""
    issues = []
    if info.total_episodes and len(episodes) != info.total_episodes:
        issues.append(f"info.json says {info.total_episodes} episodes; the episode index lists {len(episodes)}")
    frames = sum(e.length for e in episodes)
    if info.total_frames and frames != info.total_frames:
        issues.append(f"info.json says {info.total_frames} frames; the episodes add up to {frames}")
    for name in info.camera_features:
        video_fps = info.features[name].get("info", {}).get("video.fps")
        if video_fps and abs(float(video_fps) - info.fps) > 1e-6:
            issues.append(f"{name} video is {video_fps:g} fps; the dataset is {info.fps:g} fps")
    return issues