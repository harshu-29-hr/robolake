"""robolake command-line interface."""

from pathlib import Path
from typing import Annotated

import typer
from mcap.reader import make_reader

from robolake.autoconfig import suggest_config, to_yaml
from robolake.pipeline import run_pipeline
from robolake.schema import RobotConfig
from robolake.sim import SimConfig, simulate
from robolake.validate.quality import ICON, Status

app = typer.Typer(help="Ingest, align, validate and export multimodal robot data.", no_args_is_help=True)

ConfigOpt = Annotated[
    Path | None,
    typer.Option("--config", "-c", exists=True, dir_okay=False, help="Robot topic-map YAML (default: auto-detect)"),
]
InputArg = Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="ROS 2 MCAP recording")]
ReferenceOpt = Annotated[str | None, typer.Option(help="Stream whose timestamps define the frames (default: first camera)")]
FpsOpt = Annotated[float | None, typer.Option(help="Frame rate (default: the reference camera's rate)")]


@app.command()
def inspect(mcap: InputArg) -> None:
    """List the topics in a recording, with message counts and rates."""
    with open(mcap, "rb") as f:
        summary = make_reader(f).get_summary()
    stats = summary.statistics
    duration_s = (stats.message_end_time - stats.message_start_time) / 1e9
    typer.echo(f"{mcap.name}: {stats.message_count} messages, {len(summary.channels)} topics, {duration_s:.2f} s\n")
    typer.echo(f"{'topic':60s} {'type':40s} {'count':>7s} {'Hz':>7s}")
    for channel_id, channel in sorted(summary.channels.items(), key=lambda kv: kv[1].topic):
        count = stats.channel_message_counts.get(channel_id, 0)
        hz = count / duration_s if duration_s else 0.0
        schema = summary.schemas[channel.schema_id].name
        typer.echo(f"{channel.topic:60s} {schema:40s} {count:7d} {hz:7.1f}")


@app.command(name="init-config")
def init_config(
    mcap: InputArg,
    out: Annotated[Path, typer.Option("--out", "-o", help="Where to write the config")] = Path("robot.yaml"),
    robot_type: Annotated[str, typer.Option(help="A name for your robot")] = "auto",
) -> None:
    """Draft a topic-map config automatically from a recording. Review it, then edit if needed."""
    suggestion = suggest_config(mcap, robot_type=robot_type)
    out.write_text(to_yaml(suggestion.config))
    _print_streams(suggestion)
    typer.echo(f"\nconfig written to {out} (review the roles before relying on it)")


@app.command()
def validate(
    mcap: InputArg,
    config: ConfigOpt = None,
    report_dir: Annotated[Path | None, typer.Option(help="Write quality.json and quality.md here")] = None,
    fps: FpsOpt = None,
    tolerance_ms: float = 100.0,
    reference: ReferenceOpt = None,
) -> None:
    """Check a recording's quality. Exits with code 1 if any check fails (useful in CI)."""
    robot = _load_config(mcap, config)
    result = run_pipeline(mcap, robot, fps=fps, tolerance_ms=tolerance_ms, reference=reference, build=False)
    _print_report(result.report)
    if report_dir:
        paths = result.report.write(report_dir)
        typer.echo(f"\nreport written to {paths['markdown']}")
    if result.report.status is Status.FAIL:
        raise typer.Exit(code=1)


@app.command()
def convert(
    mcap: InputArg,
    out: Annotated[Path, typer.Option("--out", "-o", help="Output folder for the LeRobot dataset (must not exist)")],
    config: ConfigOpt = None,
    repo_id: Annotated[str, typer.Option(help="Dataset id, e.g. your-name/my-robot-data")] = "local/robolake-dataset",
    task: Annotated[str, typer.Option(help="Natural-language task description")] = "robot demonstration",
    fps: FpsOpt = None,
    tolerance_ms: float = 100.0,
    reference: ReferenceOpt = None,
    force: Annotated[bool, typer.Option(help="Export even if a quality check fails")] = False,
    push: Annotated[bool, typer.Option(help="Upload the dataset to the Hugging Face Hub after export")] = False,
    private: Annotated[bool, typer.Option(help="With --push: make the Hub dataset private")] = True,
    dataset_license: Annotated[
        str, typer.Option("--license", help="With --push: license of YOUR data, e.g. apache-2.0")
    ] = "other",
) -> None:
    """Convert a recording into a LeRobot v3 dataset (requires the 'lerobot' extra)."""
    if push and repo_id.startswith("local/"):
        typer.echo("error: --push needs a real --repo-id, e.g. your-hf-name/my-robot-data", err=True)
        raise typer.Exit(code=2)
    if out.exists():
        typer.echo(f"error: {out} already exists", err=True)
        raise typer.Exit(code=2)

    robot = _load_config(mcap, config)
    result = run_pipeline(mcap, robot, fps=fps, tolerance_ms=tolerance_ms, reference=reference)
    _print_report(result.report)
    if result.report.status is Status.FAIL and not force:
        typer.echo("\nnot exported: fix the failing checks or pass --force", err=True)
        raise typer.Exit(code=1)

    from robolake.store.lerobot_v3 import export_lerobot

    export_lerobot(
        result.episode, repo_id=repo_id, root=out, fps=round(result.fps), task=task, robot_type=robot.robot_type
    )
    result.report.write(out)  # the quality report travels with the dataset
    typer.echo(f"\nexported {len(result.episode.frames)} frames at {result.fps:g} fps to {out}")

    if push:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        LeRobotDataset(repo_id, root=out).push_to_hub(
            private=private, license=dataset_license, tags=["robolake", "ros2", "mcap"]
        )
        typer.echo(f"pushed to https://huggingface.co/datasets/{repo_id}")

@app.command()
def peek(
    dataset: Annotated[str, typer.Argument(help="Hugging Face dataset: owner/name or its huggingface.co URL")],
    episodes: Annotated[int, typer.Option("--episodes", "-n", help="How many episodes to sample")] = 10,
    any_license: Annotated[
        bool, typer.Option(help="Also read datasets without an open license (for personal inspection only)")
    ] = False,
) -> None:
    """Look inside a public Hugging Face dataset without downloading it: sample episodes, read only their summaries."""
    from robolake import remote

    hub = remote.HubSource()
    try:
        ds = remote.open_dataset(dataset, hub, allow_any_license=any_license)
    except (remote.RemoteAccessError, ValueError) as e:
        typer.echo(f"error: {e}", err=True)
        raise typer.Exit(code=2) from e

    sample = remote.sample_episodes(ds.episodes, episodes)
    where = f"{ds.ref.repo_id}/{ds.ref.subfolder}".rstrip("/")
    typer.echo(f"{where}  (license: {ds.license or 'none'}, public, not gated)")
    typer.echo(f"{len(ds.episodes)} MCAP episodes, {_size(ds.total_bytes)} in total; sampled {len(sample.chosen)}\n")
    typer.echo(f"{'episode':44s} {'size':>9s} {'duration':>9s} {'topics':>6s} {'messages':>9s} {'fetched':>9s}")

    names = _short_names([e.path for e in sample.chosen])
    fetched = 0
    for episode in sample.chosen:
        name = names[episode.path]
        s = remote.remote_summary(ds, episode, hub)
        if s is None:
            typer.echo(f"{name:44s} {_size(episode.size):>9s}   no summary section (needs a full download)")
            continue
        fetched += s.bytes_fetched
        typer.echo(
            f"{name:44s} {_size(s.size):>9s} {s.duration_s:8.1f}s {len(s.topics):6d} "
            f"{s.messages:9d} {_size(s.bytes_fetched):>9s}"
        )
    for path, reason in sample.skipped.items():
        typer.echo(f"  skipped {path}: {reason}")
    typer.echo(f"\nread {_size(fetched)} of {_size(sample.total_bytes)} with range requests; nothing was downloaded")

@app.command(name="simulate")
def simulate_cmd(
    out: Annotated[Path, typer.Argument(help="Path of the .mcap file to write")],
    seconds: float = 8.0,
    seed: int = 0,
) -> None:
    """Write a simulated robot-arm recording (realistic problems included) for demos and tests."""
    path = simulate(out, SimConfig(seconds=seconds, seed=seed))
    typer.echo(f"wrote {path} ({path.stat().st_size / 1e6:.2f} MB)")

def _short_names(paths: list[str], width: int = 44) -> dict[str, str]:
    """Drop the folders and file name that all paths share, keep what tells episodes apart, fit it to width."""
    parts = [p.split("/") for p in paths]
    if len(parts) > 1:
        while all(len(p) > 1 for p in parts) and len({p[0] for p in parts}) == 1:
            parts = [p[1:] for p in parts]
        while all(len(p) > 1 for p in parts) and len({p[-1] for p in parts}) == 1:
            parts = [p[:-1] for p in parts]
    names = ["/".join(p) for p in parts]
    return {path: name if len(name) <= width else name[: width - 1] + "…" for path, name in zip(paths, names)}

def _size(n: int) -> str:
    if n < 1e6:
        return f"{n / 1e3:.0f} KB"
    return f"{n / 1e6:.1f} MB" if n < 1e9 else f"{n / 1e9:.2f} GB"

def _load_config(mcap: Path, config: Path | None) -> RobotConfig:
    if config is not None:
        return RobotConfig.from_yaml(config)
    suggestion = suggest_config(mcap)
    typer.echo("no --config given: auto-detected streams (save them with `robolake init-config`)")
    _print_streams(suggestion)
    typer.echo("")
    return suggestion.config


def _print_streams(suggestion) -> None:
    for s in suggestion.config.streams:
        typer.echo(f"  {s.role.value:7s} {s.name:40s} {s.topic}  (~{s.nominal_hz:g} Hz)")
    for topic, reason in suggestion.skipped.items():
        typer.echo(f"  skipped {topic}: {reason}")


def _print_report(report) -> None:
    typer.echo(f"Quality: {ICON[report.status]} {report.status.upper()}  ({report.episode_id})")
    for c in report.checks:
        if c.status is not Status.PASS:
            typer.echo(f"  {ICON[c.status]} {c.check:17s} {c.stream:32s} {c.message}")
    passed = sum(c.status is Status.PASS for c in report.checks)
    typer.echo(f"  {passed} of {len(report.checks)} checks passed")