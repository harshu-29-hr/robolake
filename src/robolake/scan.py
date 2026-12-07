"""Scan a public Hugging Face dataset: download a few sampled episodes, validate each, report on the whole sample.

MCAP episodes are processed one at a time and deleted right after validation, so disk use stays at one episode.
LeRobot episodes are read straight from their Parquet data files (numeric columns only); videos are never read.
"""

import json
import tempfile
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

from robolake.autoconfig import suggest_config, with_measured_rates
from robolake.ingest.lerobot_reader import (
    INDEX_COLUMNS,
    check_episode,
    config_from_info,
    episode_rows,
    episode_to_ingest,
    metadata_issues,
)
from robolake.pipeline import run_pipeline
from robolake.remote import (
    Hub,
    HubSource,
    RemoteAccessError,
    RemoteDataset,
    RemoteFile,
    open_dataset,
    read_parquet,
    sample_episodes,
    short_names,
)
from robolake.remote import format_size as _size
from robolake.schema import RobotConfig
from robolake.validate.quality import ICON, SEVERITY, CheckResult, Status
from robolake.viz import check_cells, checks_svg, episode_charts


@dataclass
class EpisodeOutcome:
    name: str
    path: str
    size: int
    status: Status | None = None  # None if the episode could not be read
    frames: int = 0
    duration_s: float = 0.0
    download_s: float = 0.0
    problems: list[CheckResult] = field(default_factory=list)  # every check that did not pass
    rates: dict[str, float] = field(default_factory=dict)  # stream -> rate measured in this episode
    error: str | None = None
    cells: dict[str, tuple[Status, str]] = field(default_factory=dict)  # check -> (worst status, detail)
    charts: dict[str, str] = field(default_factory=dict, repr=False)  # file name -> SVG (not in the JSON)


@dataclass
class DatasetReport:
    dataset: str
    license: str | None
    episodes_total: int
    bytes_total: int
    config: RobotConfig | None
    outcomes: list[EpisodeOutcome]
    not_sampled: dict[str, str] = field(default_factory=dict)  # picked, but over the download budget
    too_large: int = 0  # episodes larger than the per-episode limit, left out before sampling
    kind: str = "mcap"  # or "lerobot"
    bytes_read: int | None = None  # LeRobot: bytes of tabular data actually read (videos are never read)
    not_checked: dict[str, str] = field(default_factory=dict)  # streams listed but not checked, with the reason
    metadata_issues: list[str] = field(default_factory=list)  # contradictions in the dataset's own metadata

    @property
    def status(self) -> Status:
        """The worst episode status; an unreadable episode counts as a failure, a metadata issue as a warning."""
        statuses = [Status.FAIL if o.error else o.status for o in self.outcomes]
        statuses += [Status.WARN] if self.metadata_issues else []
        return max(statuses, key=SEVERITY.__getitem__, default=Status.PASS)

    @property
    def bytes_downloaded(self) -> int:
        return self.bytes_read if self.bytes_read is not None else sum(o.size for o in self.outcomes)

    @property
    def transfer_note(self) -> str:
        if self.kind == "lerobot":
            return f"LeRobot dataset; {_size(self.bytes_downloaded)} of tabular data read, videos not downloaded"
        return f"{_size(self.bytes_downloaded)} downloaded, then deleted"

    def problem_counts(self) -> list[tuple[str, str, int, int]]:
        """(check, stream, episodes that warned, episodes that failed), most frequent first."""
        counts: dict[tuple[str, str], list[int]] = {}
        for outcome in self.outcomes:
            for c in outcome.problems:
                entry = counts.setdefault((c.check, c.stream), [0, 0])
                entry[c.status is Status.FAIL] += 1
        rows = [(check, stream, warn, fail) for (check, stream), (warn, fail) in counts.items()]
        return sorted(rows, key=lambda r: (-r[3], -r[2], r[0], r[1]))

    def rate_differences(self) -> dict[str, dict[float, int]]:
        """Streams recorded at clearly different rates in different episodes: stream -> {rate: episodes}."""
        per_stream: dict[str, Counter] = {}
        for outcome in self.outcomes:
            for name, hz in outcome.rates.items():
                per_stream.setdefault(name, Counter())[hz] += 1
        return {
            name: dict(counts.most_common())
            for name, counts in per_stream.items()
            if max(counts) / min(counts) > 1.2  # small differences (30 vs 31 Hz) are jitter, not a different rate
        }

    def to_dict(self) -> dict:
        return {
            "dataset": self.dataset,
            "kind": self.kind,
            "license": self.license,
            "status": self.status,
            "episodes_total": self.episodes_total,
            "episodes_sampled": len(self.outcomes),
            "bytes_downloaded": self.bytes_downloaded,
            "config": self.config.model_dump(mode="json") if self.config else None,
            "episodes": [{k: v for k, v in asdict(o).items() if k != "charts"} for o in self.outcomes],
            "problems": [{"check": c, "stream": s, "episodes_warned": w, "episodes_failed": f}
                         for c, s, w, f in self.problem_counts()],
            "rate_differences": self.rate_differences(),
            "not_sampled": self.not_sampled,
            "too_large": self.too_large,
            "not_checked": self.not_checked,
            "metadata_issues": self.metadata_issues,
        }

    def to_markdown(self) -> str:
        sampled = len(self.outcomes)
        lines = [
            f"# robolake dataset report — {self.dataset}",
            "",
            (
                f"**Overall: {ICON[self.status]} {self.status.upper()}** · license {self.license or 'none'} · "
                f"{sampled} of {self.episodes_total} episodes sampled ({self.transfer_note})"
            ),
            "",
            *([f"![checks across the sample]({self.CHECKS_CHART})", ""] if self.has_checks_chart else []),
            "## Episodes",
            "",
            "| Episode | Size | Duration | Frames | Status | Issues | Charts |",
            "|---|---|---|---|---|---|---|",
        ]
        for o in self.outcomes:
            if o.error:
                lines.append(f"| {o.name} | {_size(o.size)} | | | ❌ error | {o.error} | |")
                continue
            issues = ", ".join(f"{c.check} ({c.stream})" for c in o.problems) or "none"
            links = " · ".join(f"[{Path(f).stem.split('-', 1)[-1]}](episodes/{f})" for f in o.charts)
            lines.append(f"| {o.name} | {_size(o.size)} | {o.duration_s:.1f} s | {o.frames} | "
                         f"{ICON[o.status]} {o.status} | {issues} | {links} |")

        if self.metadata_issues:
            lines += ["", "## Metadata issues", ""]
            lines += [f"- ⚠️ {issue}" for issue in self.metadata_issues]

        problems = self.problem_counts()
        lines += ["", "## Issues across the sample", ""]
        if problems:
            lines += ["| Check | Stream | Episodes warned | Episodes failed |", "|---|---|---|---|"]
            lines += [f"| {c} | {s} | {w} of {sampled} | {f} of {sampled} |" for c, s, w, f in problems]
        else:
            lines.append("No check warned or failed on any sampled episode.")

        differences = self.rate_differences()
        if differences:
            lines += ["", "## Recording rates that differ between episodes", "",
                      "Each episode is checked against its own measured rate; resample before mixing them for training.",
                      "", "| Stream | Rates (episodes) |", "|---|---|"]
            lines += [f"| {name} | " + ", ".join(f"{hz:g} Hz ({n})" for hz, n in rates.items()) + " |"
                      for name, rates in differences.items()]

        if self.config:
            lines += ["", "## Streams checked", "", "| Role | Name | Topic | Rate (first episode) |", "|---|---|---|---|"]
            lines += [f"| {s.role.value} | {s.name} | `{s.topic}` | {s.nominal_hz or 0:g} Hz |"
                      for s in self.config.streams]
        if self.not_checked:
            lines += ["", "## Not checked", ""]
            lines += [f"- `{name}`: {reason}" for name, reason in self.not_checked.items()]
        if self.not_sampled or self.too_large:
            lines += ["", "## Left out by the size limits", ""]
            if self.too_large:
                lines.append(f"- {self.too_large} episodes larger than the per-episode limit")
            lines += [f"- `{path}`: {reason}" for path, reason in self.not_sampled.items()]
        return "\n".join(lines) + "\n"

    CHECKS_CHART = "checks.svg"

    @property
    def has_checks_chart(self) -> bool:
        return any(o.cells for o in self.outcomes)

    def checks_chart(self) -> str:
        rows = [(o.name, None if o.error else o.cells) for o in self.outcomes]
        return checks_svg(rows, f"Checks across {len(self.outcomes)} sampled episodes — {self.dataset}")

    def write(self, out_dir: str | Path) -> dict[str, Path]:
        """Write dataset_report.json and .md, the checks grid, and each episode's charts under episodes/."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        paths = {"json": out / "dataset_report.json", "markdown": out / "dataset_report.md"}
        if self.has_checks_chart:
            paths["checks"] = out / self.CHECKS_CHART
            paths["checks"].write_text(self.checks_chart())
        for outcome in self.outcomes:
            for name, svg in outcome.charts.items():
                (out / "episodes").mkdir(exist_ok=True)
                (out / "episodes" / name).write_text(svg)
        paths["json"].write_text(json.dumps(self.to_dict(), indent=2, default=str))
        paths["markdown"].write_text(self.to_markdown())
        return paths


TIME_LIMIT = "time limit reached before this episode"


def _out_of_time(deadline: float | None, i: int) -> bool:
    """True once the deadline has passed; the first episode is always checked."""
    return deadline is not None and i > 1 and time.monotonic() > deadline


def scan_dataset(
    text: str,
    *,
    n: int = 10,
    max_bytes: int = 1_000_000_000,
    max_file_bytes: int = 300_000_000,
    config: RobotConfig | None = None,
    hub: Hub | None = None,
    allow_any_license: bool = False,
    on_start: Callable[[int, int, str, RemoteFile], None] | None = None,
    on_done: Callable[[EpisodeOutcome], None] | None = None,
    charts: bool = True,
    time_limit_s: float | None = None,
) -> DatasetReport:
    """Sample up to n episodes within the size limits, then download, validate and delete them one at a time.

    time_limit_s: stop starting new episodes after this many seconds (the first episode is always checked);
    episodes left over are listed as not sampled. The web app uses it so one slow dataset cannot hold the server.

    Without a config, streams are auto-detected from the first episode and reused for the rest, so every episode
    is checked for the same streams; each stream's rate is measured per episode, because recordings in one dataset
    can use different rates. A config you pass is used exactly as written, rates included.
    """
    measure = config is None
    hub = hub or HubSource()
    deadline = None if time_limit_s is None else time.monotonic() + time_limit_s
    ds = open_dataset(text, hub, allow_any_license=allow_any_license)
    if ds.lerobot:
        if config is not None:
            raise ValueError("--config is for MCAP datasets; a LeRobot dataset describes its own features")
        return _scan_lerobot(ds, hub, n, max_bytes, on_start, on_done, charts, deadline)
    sample = sample_episodes(ds.episodes, n, max_bytes=max_bytes, max_file_bytes=max_file_bytes)
    if not sample.chosen:
        raise RemoteAccessError(f"no episode fits the size limits ({_size(max_file_bytes)} per episode)")
    names = short_names([e.path for e in sample.chosen])

    outcomes: list[EpisodeOutcome] = []
    with tempfile.TemporaryDirectory(prefix="robolake-scan-") as tmp:
        for i, episode in enumerate(sample.chosen, start=1):
            if _out_of_time(deadline, i):
                sample.skipped.update({e.path: TIME_LIMIT for e in sample.chosen[i - 1:]})
                break
            if on_start:
                on_start(i, len(sample.chosen), names[episode.path], episode)
            outcome = EpisodeOutcome(names[episode.path], episode.path, episode.size)
            local: Path | None = None
            try:
                started = time.monotonic()
                local = hub.download(ds.ref, episode.path, Path(tmp))
                outcome.download_s = time.monotonic() - started
                if config is None:
                    config = suggest_config(local).config
                episode_config = with_measured_rates(config, local) if measure else config
                outcome.rates = {s.name: s.nominal_hz for s in episode_config.streams if s.nominal_hz}
                result = run_pipeline(local, episode_config, build=False, episode_id=outcome.name)
                outcome.status = result.report.status
                outcome.frames = len(result.aligned.frames)
                outcome.duration_s = float(result.aligned.frames["timestamp"].max() or 0.0)
                outcome.problems = [c for c in result.report.checks if c.status is not Status.PASS]
                outcome.cells = check_cells(result.report)
                if charts:
                    outcome.charts = episode_charts(result.ingest, episode_config, outcome.name, f"{i:02d}-",
                                                    report=result.report)
            except Exception as e:  # noqa: BLE001 (one unreadable episode must not stop the whole scan)
                outcome.error = f"{type(e).__name__}: {e}"
            finally:
                if local is not None:
                    local.unlink(missing_ok=True)
            outcomes.append(outcome)
            if on_done:
                on_done(outcome)

    where = f"{ds.ref.repo_id}/{ds.ref.subfolder}".rstrip("/")
    return DatasetReport(
        where, ds.license, len(ds.episodes), ds.total_bytes, config, outcomes, sample.skipped, sample.too_large
    )


def _scan_lerobot(
    ds: RemoteDataset,
    hub: Hub,
    n: int,
    max_bytes: int,
    on_start: Callable[[int, int, str, RemoteFile], None] | None,
    on_done: Callable[[EpisodeOutcome], None] | None,
    charts: bool = True,
    deadline: float | None = None,
) -> DatasetReport:
    """LeRobot: read only the numeric columns of the sampled episodes' data files; videos are never touched."""
    remote = ds.lerobot
    info = remote.info
    suggestion = config_from_info(info)
    columns = [s.msg_field for s in suggestion.config.streams] + sorted(INDEX_COLUMNS - {"index", "task_index"})
    sample = sample_episodes(remote.episodes, n, max_bytes=max_bytes)

    outcomes: list[EpisodeOutcome] = []
    current_path, current_table, bytes_read = None, None, remote.bytes_fetched
    for i, episode in enumerate(sample.chosen, start=1):
        if _out_of_time(deadline, i):
            sample.skipped.update({e.path: TIME_LIMIT for e in sample.chosen[i - 1:]})
            break
        name = episode.name if len(episode.name) <= 44 else episode.name[:43] + "…"
        if on_start:
            on_start(i, len(sample.chosen), name, episode)
        outcome = EpisodeOutcome(name, episode.data_path, episode.size)
        try:
            if episode.data_path != current_path:  # v3 files hold many episodes: read each file once
                started = time.monotonic()
                current_table, fetched = read_parquet(hub, ds.ref, episode.data_path, columns)
                current_path = episode.data_path
                bytes_read += fetched
                outcome.download_s = time.monotonic() - started
            rows = episode_rows(current_table, episode.index)
            report, _ = check_episode(rows, episode, info, suggestion.config, name)
            outcome.status = report.status
            outcome.frames = rows.num_rows
            outcome.duration_s = rows.num_rows / info.fps
            outcome.problems = [c for c in report.checks if c.status is not Status.PASS]
            outcome.cells = check_cells(report)
            if charts:
                ingest = episode_to_ingest(rows, suggestion.config, name)
                outcome.charts = episode_charts(ingest, suggestion.config, name, f"{i:02d}-", report=report)
        except Exception as e:  # noqa: BLE001 (one unreadable episode must not stop the whole scan)
            outcome.error = f"{type(e).__name__}: {e}"
        outcomes.append(outcome)
        if on_done:
            on_done(outcome)

    where = f"{ds.ref.repo_id}/{ds.ref.subfolder}".rstrip("/")
    return DatasetReport(
        where, ds.license, len(remote.episodes), remote.data_bytes, suggestion.config, outcomes, sample.skipped,
        kind="lerobot", bytes_read=bytes_read, not_checked=suggestion.skipped,
        metadata_issues=metadata_issues(info, remote.episodes),
    )