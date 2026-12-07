"""Quality checks and reports for an ingested, aligned episode."""

import json
from dataclasses import asdict, dataclass, field
from enum import StrEnum
from pathlib import Path

import polars as pl
from pydantic import BaseModel

from robolake.align.timeline import AlignResult
from robolake.ingest.mcap_reader import IngestResult
from robolake.schema import RobotConfig, Role, StreamSpec


class Status(StrEnum):
    PASS = "pass"
    WARN = "warn"
    FAIL = "fail"


SEVERITY = {Status.PASS: 0, Status.WARN: 1, Status.FAIL: 2}
ICON = {Status.PASS: "✅", Status.WARN: "⚠️", Status.FAIL: "❌"}


class Thresholds(BaseModel):
    """Limits for each check. Defaults suit a 15 fps camera robot; override per project."""

    warn_coverage: float = 0.99
    fail_coverage: float = 0.90
    warn_camera_age_ms: float = 33.0
    fail_camera_age_ms: float = 66.0
    warn_duplicate_ratio: float = 0.05
    warn_idle_fraction: float = 0.20
    idle_epsilon: float = 1e-3
    gap_factor: float = 1.5  # a gap longer than 1.5x the expected period counts as a late/dropped message
    warn_gap_ratio: float = 0.005  # warn when more than 0.5% of gaps are late


@dataclass
class CheckResult:
    check: str
    stream: str
    status: Status
    value: float
    message: str


@dataclass
class QualityReport:
    episode_id: str
    checks: list[CheckResult] = field(default_factory=list)

    @property
    def status(self) -> Status:
        """Overall status = the worst status of any check."""
        return max((c.status for c in self.checks), key=SEVERITY.__getitem__, default=Status.PASS)

    def to_dict(self) -> dict:
        return {"episode_id": self.episode_id, "status": self.status, "checks": [asdict(c) for c in self.checks]}

    def to_markdown(self, charts: list[str] | None = None) -> str:
        lines = [
            f"# Quality report — {self.episode_id}",
            "",
            f"**Overall: {ICON[self.status]} {self.status.upper()}**",
            "",
            *[f"![{Path(name).stem}]({name})\n" for name in charts or []],
            "| Check | Stream | Status | Value | Details |",
            "|---|---|---|---|---|",
        ]
        for c in self.checks:
            lines.append(f"| {c.check} | {c.stream} | {ICON[c.status]} {c.status} | {c.value:.3g} | {c.message} |")
        return "\n".join(lines) + "\n"

    def write(self, out_dir: str | Path, charts: dict[str, str] | None = None) -> dict[str, Path]:
        """Write quality.json and quality.md, plus any charts ({file name: SVG}), which the markdown embeds."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        paths = {"json": out / "quality.json", "markdown": out / "quality.md"}
        for name, svg in (charts or {}).items():
            paths[name] = out / name
            paths[name].write_text(svg)
        paths["json"].write_text(json.dumps(self.to_dict(), indent=2))
        paths["markdown"].write_text(self.to_markdown(list(charts or {})))
        return paths


def validate(
    ingest: IngestResult,
    aligned: AlignResult,
    config: RobotConfig,
    thresholds: Thresholds | None = None,
) -> QualityReport:
    t = thresholds or Thresholds()
    episode_ids = ingest.numeric.column("episode_id").to_pylist()
    report = QualityReport(episode_id=episode_ids[0] if episode_ids else "unknown")

    for spec in config.streams:
        report.checks.append(_coverage(spec.name, aligned.coverage[spec.name], t))
        if spec.role is Role.CAMERA:
            report.checks.append(_camera_age(spec.name, aligned.frames, t))
        report.checks.append(_duplicates(spec.name, ingest, t))
        report.checks.append(_clock(spec.name, ingest))
        if spec.nominal_hz:
            report.checks.append(_frame_gaps(spec, ingest, t))

    report.checks.extend(_non_finite(ingest, config))
    report.checks.append(_idle_start(config.by_role(Role.STATE)[0].name, aligned.frames, t))
    return report


def _grade(value: float, warn: float, fail: float = float("inf"), higher_is_bad: bool = True) -> Status:
    if not higher_is_bad:
        value, warn, fail = -value, -warn, -fail
    if value > fail:
        return Status.FAIL
    if value > warn:
        return Status.WARN
    return Status.PASS


def _coverage(name: str, coverage: float, t: Thresholds) -> CheckResult:
    status = _grade(coverage, t.warn_coverage, t.fail_coverage, higher_is_bad=False)
    return CheckResult("coverage", name, status, coverage, f"{coverage:.1%} of frames have a recent sample")


def _camera_age(name: str, frames: pl.DataFrame, t: Thresholds) -> CheckResult:
    mean_age = frames[f"{name}.age_ms"].mean()
    if mean_age is None:
        return CheckResult("camera_staleness", name, Status.FAIL, float("nan"), "no camera frame matched any frame")
    status = _grade(mean_age, t.warn_camera_age_ms, t.fail_camera_age_ms)
    return CheckResult("camera_staleness", name, status, mean_age, f"images are {mean_age:.1f} ms old on average")


def _duplicates(name: str, ingest: IngestResult, t: Thresholds) -> CheckResult:
    read = ingest.messages_read.get(name, 0)
    dropped = ingest.duplicates_dropped.get(name, 0)
    ratio = dropped / read if read else 0.0
    status = _grade(ratio, t.warn_duplicate_ratio)
    return CheckResult("duplicates", name, status, ratio, f"{dropped} of {read} messages were duplicates (dropped)")


def _clock(name: str, ingest: IngestResult) -> CheckResult:
    read = ingest.messages_read.get(name, 0)
    fallbacks = ingest.stamp_fallbacks.get(name, 0)
    ratio = fallbacks / read if read else 0.0
    status = Status.WARN if fallbacks else Status.PASS
    return CheckResult("sensor_clock", name, status, ratio, f"{fallbacks} of {read} messages had no sensor timestamp")


def _frame_gaps(spec: StreamSpec, ingest: IngestResult, t: Thresholds) -> CheckResult:
    table = ingest.cameras if spec.role is Role.CAMERA else ingest.numeric
    times = pl.from_arrow(table.select(["stream", "t_ns"])).filter(pl.col("stream") == spec.name)["t_ns"].sort()
    gaps_ms = (times.diff().drop_nulls() / 1e6).to_list()
    period_ms = 1000 / spec.nominal_hz
    limit_ms = t.gap_factor * period_ms
    late = [g for g in gaps_ms if g > limit_ms]
    ratio = len(late) / len(gaps_ms) if gaps_ms else 0.0
    longest = max(gaps_ms, default=0.0)
    # A gap of ~2 periods means one message is missing; a gap of 1.5 periods is only late.
    missing = sum(max(0, int(g / period_ms + 0.25) - 1) for g in gaps_ms)
    status = _grade(ratio, t.warn_gap_ratio)
    message = (
        f"{len(late)} of {len(gaps_ms)} gaps ({ratio:.2%}) > {limit_ms:.1f} ms "
        f"(expected {spec.nominal_hz:g} Hz); ~{missing} missing; longest {longest:.1f} ms"
    )
    return CheckResult("frame_gaps", spec.name, status, ratio, message)


def _non_finite(ingest: IngestResult, config: RobotConfig) -> list[CheckResult]:
    bad = (
        pl.from_arrow(ingest.numeric)
        .explode("values")
        .filter(~pl.col("values").is_finite())
        .group_by("stream")
        .len()
    )
    counts = dict(zip(bad["stream"].to_list(), bad["len"].to_list()))
    results = []
    for spec in config.streams:
        if spec.role is Role.CAMERA:
            continue
        n = counts.get(spec.name, 0)
        status = Status.FAIL if n else Status.PASS
        results.append(CheckResult("finite_values", spec.name, status, n, f"{n} NaN/inf values"))
    return results


def _idle_start(state: str, frames: pl.DataFrame, t: Thresholds) -> CheckResult:
    rows = frames[state].to_list()
    first = rows[0]
    idle = 0
    for row in rows:
        if row is None or first is None or max(abs(a - b) for a, b in zip(row, first)) > t.idle_epsilon:
            break
        idle += 1
    fraction = idle / len(rows)
    status = _grade(fraction, t.warn_idle_fraction)
    return CheckResult("idle_start", state, status, fraction, f"robot idle for the first {idle} of {len(rows)} frames")