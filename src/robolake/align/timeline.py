"""Align multi-rate streams onto one shared timeline (one row per training frame)."""

from dataclasses import dataclass

import polars as pl

from robolake.ingest.mcap_reader import IngestResult
from robolake.schema import RobotConfig, Role


@dataclass
class AlignResult:
    frames: pl.DataFrame
    fps: float
    tolerance_ms: float
    coverage: dict[str, float]


def align(
    result: IngestResult,
    config: RobotConfig,
    fps: float = 15.0,
    tolerance_ms: float = 100.0,
    reference: str | None = None,
) -> AlignResult:
    """Match every stream to a fixed-rate frame grid.

    For each frame time t, each stream contributes its latest sample at or before t
    (never a future one), as long as it is no older than `tolerance_ms`.
    Otherwise the value is null and the frame is flagged by the coverage numbers.

    Frame times come from a fixed `fps` grid, or, if `reference` names a stream,
    from that stream's own timestamps (e.g. a camera, so its images are never stale).
    """
    numeric = pl.from_arrow(result.numeric)
    cameras = pl.from_arrow(result.cameras).drop("data")  # keep pointers, not image bytes

    sources: dict[str, pl.DataFrame] = {}
    for spec in config.streams:
        table = cameras if spec.role is Role.CAMERA else numeric
        rows = table.filter(pl.col("stream") == spec.name).sort("t_ns")
        if rows.is_empty():
            raise ValueError(f"stream '{spec.name}' has no samples to align")
        sources[spec.name] = rows

    # Only the time window where every stream has started and none has ended.
    start_ns = max(df["t_ns"].min() for df in sources.values())
    end_ns = min(df["t_ns"].max() for df in sources.values())
    if start_ns >= end_ns:
        raise ValueError("streams do not overlap in time")

    if reference is None:
        step_ns = round(1e9 / fps)
        grid = pl.int_range(start_ns, end_ns + 1, step_ns, dtype=pl.Int64, eager=True)
    elif reference in sources:
        ref = sources[reference]["t_ns"]
        grid = ref.filter((ref >= start_ns) & (ref <= end_ns))
    else:
        raise ValueError(f"unknown reference stream '{reference}'")

    frames = pl.DataFrame({"t_ns": grid})
    frames = frames.with_row_index("frame_index").with_columns(
        ((pl.col("t_ns") - pl.col("t_ns").first()) / 1e9).alias("timestamp")
    )

    tolerance_ns = int(tolerance_ms * 1e6)
    coverage: dict[str, float] = {}
    for spec in config.streams:
        name = spec.name
        src = sources[name].select(pl.col("t_ns").alias(f"{name}.src_t_ns"), *_payload(spec.role, name))
        frames = frames.join_asof(
            src,
            left_on="t_ns",
            right_on=f"{name}.src_t_ns",
            strategy="backward",
            tolerance=tolerance_ns,
        ).with_columns(((pl.col("t_ns") - pl.col(f"{name}.src_t_ns")) / 1e6).alias(f"{name}.age_ms"))
        coverage[name] = 1 - frames[f"{name}.src_t_ns"].null_count() / frames.height

    return AlignResult(frames=frames, fps=fps, tolerance_ms=tolerance_ms, coverage=coverage)


def _payload(role: Role, name: str) -> list[pl.Expr]:
    if role is Role.CAMERA:
        return []  # the matched src_t_ns is the pointer into the camera table
    return [pl.col("values").alias(name)]