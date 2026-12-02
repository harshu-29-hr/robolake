from pathlib import Path

import pytest
from typer.testing import CliRunner

from robolake.cli import app
from robolake.sim import SimConfig, simulate

CONFIG = str(Path(__file__).parent.parent / "examples" / "configs" / "sim_arm.yaml")
runner = CliRunner()


@pytest.fixture(scope="module")
def recording(tmp_path_factory) -> str:
    return str(simulate(tmp_path_factory.mktemp("cli") / "sim.mcap", SimConfig(seconds=4.0)))


def test_inspect_lists_topics(recording):
    result = runner.invoke(app, ["inspect", recording])
    assert result.exit_code == 0
    assert "/joint_states" in result.output
    assert "sensor_msgs/msg/CompressedImage" in result.output


def test_validate_warns_and_writes_report(recording, tmp_path):
    result = runner.invoke(app, ["validate", recording, "--config", CONFIG, "--report-dir", str(tmp_path)])
    assert result.exit_code == 0  # warnings don't fail
    assert "WARN" in result.output
    assert "frame_gaps" in result.output  # the dropped camera frame is now caught
    assert (tmp_path / "quality.json").exists()


def test_simulate_writes_file(tmp_path):
    out = tmp_path / "demo.mcap"
    result = runner.invoke(app, ["simulate", str(out), "--seconds", "1"])
    assert result.exit_code == 0
    assert out.exists()


def test_convert_refuses_existing_folder(recording, tmp_path):
    result = runner.invoke(app, ["convert", recording, "--config", CONFIG, "--out", str(tmp_path)])
    assert result.exit_code == 2


def test_convert_exports_lerobot_dataset(recording, tmp_path):
    pytest.importorskip("lerobot")
    out = tmp_path / "ds"
    result = runner.invoke(app, ["convert", recording, "--config", CONFIG, "--out", str(out), "--task", "reach"])
    assert result.exit_code == 0, result.output
    assert (out / "meta" / "info.json").exists()
    assert (out / "quality.md").exists()



def test_push_requires_real_repo_id(recording, tmp_path):
    result = runner.invoke(app, ["convert", recording, "--config", CONFIG, "--out", str(tmp_path / "ds"), "--push"])
    assert result.exit_code == 2
    assert "repo-id" in result.output



def test_init_config_writes_usable_yaml(recording, tmp_path):
    out = tmp_path / "robot.yaml"
    result = runner.invoke(app, ["init-config", recording, "--out", str(out)])
    assert result.exit_code == 0, result.output
    assert runner.invoke(app, ["validate", recording, "--config", str(out)]).exit_code == 0


def test_validate_without_config_auto_detects(recording):
    result = runner.invoke(app, ["validate", recording])
    assert result.exit_code == 0, result.output
    assert "auto-detected" in result.output
    assert "frame_gaps" in result.output