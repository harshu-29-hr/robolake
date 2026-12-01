"""robolake command-line interface."""

from pathlib import Path
from typing import Annotated

import typer
from mcap.reader import make_reader

from robolake.pipeline import run_pipeline
from robolake.schema import RobotConfig
from robolake.sim import SimConfig, simulate
from robolake.validate.quality import ICON, Status

app = typer.Typer(help="Ingest, align, validate and export multimodal robot data.", no_args_is_help=True)

ConfigOpt = Annotated[Path, typer.Option("--config", "-c", exists=True, dir_okay=False, help="Robot topic-map YAML")]
InputArg = Annotated[Path, typer.Argument(exists=True, dir_okay=False, help="ROS 2 MCAP recording")]
ReferenceOpt = Annotated[str | None, typer.Option(help="Stream whose timestamps define the frames (default: first camera)")]


@app.command()
def inspect(mcap: InputArg) -> None:
    """List the topics in a recording, with message counts and rates (use it to write a config)."""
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


@app.command()
def validate(
    mcap: InputArg,
    config: ConfigOpt,
    report_dir: Annotated[Path | None, typer.Option(help="Write quality.json and quality.md here")] = None,
    fps: float = 15.0,
    tolerance_ms: float = 100.0,
    reference: ReferenceOpt = None,
) -> None:
    """Check a recording's quality. Exits with code 1 if any check fails (useful in CI)."""
    result = run_pipeline(
        mcap, RobotConfig.from_yaml(config), fps=fps, tolerance_ms=tolerance_ms, reference=reference, build=False
    )
    _print_report(result.report)
    if report_dir:
        paths = result.report.write(report_dir)
        typer.echo(f"\nreport written to {paths['markdown']}")
    if result.report.status is Status.FAIL:
        raise typer.Exit(code=1)


@app.command()
def convert(
    mcap: InputArg,
    config: ConfigOpt,
    out: Annotated[Path, typer.Option("--out", "-o", help="Output folder for the LeRobot dataset (must not exist)")],
    repo_id: Annotated[str, typer.Option(help="Dataset id, e.g. your-name/my-robot-data")] = "local/robolake-dataset",
    task: Annotated[str, typer.Option(help="Natural-language task description")] = "robot demonstration",
    fps: float = 15.0,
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

    robot = RobotConfig.from_yaml(config)
    result = run_pipeline(mcap, robot, fps=fps, tolerance_ms=tolerance_ms, reference=reference)
    _print_report(result.report)
    if result.report.status is Status.FAIL and not force:
        typer.echo("\nnot exported: fix the failing checks or pass --force", err=True)
        raise typer.Exit(code=1)

    from robolake.store.lerobot_v3 import export_lerobot

    export_lerobot(result.episode, repo_id=repo_id, root=out, fps=round(fps), task=task, robot_type=robot.robot_type)
    result.report.write(out)  # the quality report travels with the dataset
    typer.echo(f"\nexported {len(result.episode.frames)} frames to {out}")

    if push:
        from lerobot.datasets.lerobot_dataset import LeRobotDataset

        LeRobotDataset(repo_id, root=out).push_to_hub(
            private=private, license=dataset_license, tags=["robolake", "ros2", "mcap"]
        )
        typer.echo(f"pushed to https://huggingface.co/datasets/{repo_id}")


@app.command(name="simulate")
def simulate_cmd(
    out: Annotated[Path, typer.Argument(help="Path of the .mcap file to write")],
    seconds: float = 8.0,
    seed: int = 0,
) -> None:
    """Write a simulated robot-arm recording (realistic problems included) for demos and tests."""
    path = simulate(out, SimConfig(seconds=seconds, seed=seed))
    typer.echo(f"wrote {path} ({path.stat().st_size / 1e6:.2f} MB)")


def _print_report(report) -> None:
    typer.echo(f"Quality: {ICON[report.status]} {report.status.upper()}  ({report.episode_id})")
    for c in report.checks:
        if c.status is not Status.PASS:
            typer.echo(f"  {ICON[c.status]} {c.check:17s} {c.stream:32s} {c.message}")
    passed = sum(c.status is Status.PASS for c in report.checks)
    typer.echo(f"  {passed} of {len(report.checks)} checks passed")