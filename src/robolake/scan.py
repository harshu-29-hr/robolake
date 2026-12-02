"""Scan a public Hugging Face dataset: download a few sampled episodes, validate each, report on the whole sample.

Episodes are processed one at a time and deleted right after validation, so disk use stays at one episode.
"""

import json
import tempfile
import time
from collections import Counter
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

from robolake.autoconfig import suggest_config, with_measured_rates
from robolake.pipeline import run_pipeline
from robolake.remote import (
    Hub,
    HubSource,
    RemoteAccessError,
    RemoteFile,
    open_dataset,
    sample_episodes,
    short_names,
)
from robolake.remote import format_size as _size
from robolake.schema import RobotConfig
from robolake.validate.quality import ICON, SEVERITY, CheckResult, Status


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

    @property
    def status(self) -> Status:
        """The worst episode status; an episode that could not be read counts as a failure."""
        statuses = [Status.FAIL if o.error else o.status for o in self.outcomes]
        return max(statuses, key=SEVERITY.__getitem__, default=Status.PASS)

    @property
    def bytes_downloaded(self) -> int:
        return sum(o.size for o in self.outcomes)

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
            "license": self.license,
            "status": self.status,
            "episodes_total": self.episodes_total,
            "episodes_sampled": len(self.outcomes),
            "bytes_downloaded": self.bytes_downloaded,
            "config": self.config.model_dump(mode="json") if self.config else None,
            "episodes": [asdict(o) for o in self.outcomes],
            "problems": [{"check": c, "stream": s, "episodes_warned": w, "episodes_failed": f}
                         for c, s, w, f in self.problem_counts()],
            "rate_differences": self.rate_differences(),
            "not_sampled": self.not_sampled,
            "too_large": self.too_large,
        }

    def to_markdown(self) -> str:
        sampled = len(self.outcomes)
        lines = [
            f"# robolake dataset report — {self.dataset}",
            "",
            (
                f"**Overall: {ICON[self.status]} {self.status.upper()}** · license {self.license or 'none'} · "
                f"{sampled} of {self.episodes_total} episodes sampled "
                f"({_size(self.bytes_downloaded)} downloaded, then deleted)"
            ),
            "",
            "## Episodes",
            "",
            "| Episode | Size | Duration | Frames | Status | Issues |",
            "|---|---|---|---|---|---|",
        ]
        for o in self.outcomes:
            if o.error:
                lines.append(f"| {o.name} | {_size(o.size)} | | | ❌ error | {o.error} |")
                continue
            issues = ", ".join(f"{c.check} ({c.stream})" for c in o.problems) or "none"
            lines.append(f"| {o.name} | {_size(o.size)} | {o.duration_s:.1f} s | {o.frames} | "
                         f"{ICON[o.status]} {o.status} | {issues} |")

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
        if self.not_sampled or self.too_large:
            lines += ["", "## Left out by the size limits", ""]
            if self.too_large:
                lines.append(f"- {self.too_large} episodes larger than the per-episode limit")
            lines += [f"- `{path}`: {reason}" for path, reason in self.not_sampled.items()]
        return "\n".join(lines) + "\n"

    def write(self, out_dir: str | Path) -> dict[str, Path]:
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        paths = {"json": out / "dataset_report.json", "markdown": out / "dataset_report.md"}
        paths["json"].write_text(json.dumps(self.to_dict(), indent=2, default=str))
        paths["markdown"].write_text(self.to_markdown())
        return paths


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
) -> DatasetReport:
    """Sample up to n episodes within the size limits, then download, validate and delete them one at a time.

    Without a config, streams are auto-detected from the first episode and reused for the rest, so every episode
    is checked for the same streams; each stream's rate is measured per episode, because recordings in one dataset
    can use different rates. A config you pass is used exactly as written, rates included.
    """
    measure = config is None
    hub = hub or HubSource()
    ds = open_dataset(text, hub, allow_any_license=allow_any_license)
    sample = sample_episodes(ds.episodes, n, max_bytes=max_bytes, max_file_bytes=max_file_bytes)
    if not sample.chosen:
        raise RemoteAccessError(f"no episode fits the size limits ({_size(max_file_bytes)} per episode)")
    names = short_names([e.path for e in sample.chosen])

    outcomes: list[EpisodeOutcome] = []
    with tempfile.TemporaryDirectory(prefix="robolake-scan-") as tmp:
        for i, episode in enumerate(sample.chosen, start=1):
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