from pathlib import Path

import pyarrow.parquet as pq
import pytest
from conftest import write_lerobot_like
from typer.testing import CliRunner

from robolake.cli import app
from robolake.ingest.lerobot_reader import (
    LeRobotInfo,
    check_episode,
    config_from_info,
    episode_rows,
    episodes_from_jsonl,
    episodes_from_v3,
    metadata_issues,
)
from robolake.schema import Role
from robolake.sim import SimConfig, simulate


def load(root: Path):
    """Read a local LeRobot dataset the way robolake reads a remote one."""
    info = LeRobotInfo.from_json((root / "meta" / "info.json").read_text())
    if info.is_v3:
        episodes = episodes_from_v3(pq.read_table(root / "meta/episodes/chunk-000/file-000.parquet"), info)
    else:
        episodes = episodes_from_jsonl((root / "meta" / "episodes.jsonl").read_text(), info)
    return info, episodes


def check_all(root: Path) -> dict[int, dict[str, str]]:
    """episode index -> {check (stream): status}"""
    info, episodes = load(root)
    config = config_from_info(info).config
    results = {}
    for e in episodes:
        report, _ = check_episode(episode_rows(pq.read_table(root / e.data_path), e.index), e, info, config, e.name)
        results[e.index] = {f"{c.check} ({c.stream})": c.status for c in report.checks}
    return results


def test_config_comes_from_the_dataset_features(tmp_path):
    info, _ = load(write_lerobot_like(tmp_path))
    suggestion = config_from_info(info)
    roles = {s.name: s.role for s in suggestion.config.streams}
    assert roles == {"observation.state": Role.STATE, "action": Role.ACTION}
    assert suggestion.config.streams[0].names[0] == "joint_0"
    assert "observation.images.top" in suggestion.skipped  # video is listed, not decoded


@pytest.mark.parametrize("version", ["v3.0", "v2.1"])
def test_both_layouts_are_read(tmp_path, version):
    _, episodes = load(write_lerobot_like(tmp_path, lengths=(40, 60, 50), version=version))
    assert [e.length for e in episodes] == [40, 60, 50]
    assert (tmp_path / episodes[2].data_path).exists()
    assert all(status == "pass" for checks in check_all(tmp_path).values() for status in checks.values())


def test_planted_problems_are_found(tmp_path):
    root = write_lerobot_like(tmp_path, lengths=(40, 60, 50), nan_episode=1, drift_episode=2)
    results = check_all(root)
    assert results[1]["finite_values (action)"] == "fail"
    assert results[2]["timestamp_drift (episode)"] == "fail"  # 5% fast: 82 ms off by the last frame
    assert all(status == "pass" for status in results[0].values())


def test_metadata_contradictions(tmp_path):
    info, episodes = load(write_lerobot_like(tmp_path, total_frames_offset=7, video_fps=25))
    issues = metadata_issues(info, episodes)
    assert any("frames" in i for i in issues) and any("25 fps" in i for i in issues)


def test_reads_what_lerobot_itself_writes(tmp_path):
    """Round trip: robolake exports with the real LeRobot library, then reads that dataset back and checks it."""
    pytest.importorskip("lerobot")  # CI installs the core only; this test runs with: uv run --extra lerobot pytest
    recording = simulate(tmp_path / "sim.mcap", SimConfig(seconds=3))
    out = tmp_path / "dataset"
    result = CliRunner().invoke(app, ["convert", str(recording), "-o", str(out), "--force"])
    assert result.exit_code == 0, result.output
    info, episodes = load(out)
    assert info.is_v3 and len(episodes) == 1 and info.camera_features
    checks = check_all(out)[0]
    assert checks["episode_length (episode)"] == "pass" and checks["timestamp_drift (episode)"] == "pass"