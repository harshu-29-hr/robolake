import shutil
from pathlib import Path
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from robolake import remote
from robolake.cli import app
from robolake.remote import (
    DatasetRef,
    RemoteAccessError,
    RemoteFile,
    open_dataset,
    parse_dataset_ref,
    remote_summary,
    sample_episodes,
    short_names,
)
from robolake.sim import SimConfig, simulate


class FakeHub:
    """Stands in for the Hugging Face Hub: serves files from a local folder."""

    def __init__(self, root: Path, *, license_tag="license:apache-2.0", private=False, gated=False):
        self.root = root
        self.downloaded: list[Path] = []
        self.opened: list[str] = []
        self.dataset_info = SimpleNamespace(tags=[license_tag] if license_tag else [], private=private, gated=gated,
                                            card_data=None)

    def info(self, ref: DatasetRef):
        return self.dataset_info

    def list_files(self, ref: DatasetRef):
        base = self.root / ref.subfolder
        for path in sorted(base.rglob("*")):
            if path.is_file():
                yield RemoteFile(path.relative_to(self.root).as_posix(), path.stat().st_size)

    def open(self, ref: DatasetRef, path: str):
        self.opened.append(path)
        return open(self.root / path, "rb")

    def download(self, ref: DatasetRef, path: str, dest_dir: Path) -> Path:
        local = dest_dir / path
        local.parent.mkdir(parents=True, exist_ok=True)
        self.downloaded.append(local)
        return Path(shutil.copy(self.root / path, local))


@pytest.fixture(scope="module")
def hub_root(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("hub")
    for i in range(12):
        simulate(root / "episodes" / f"ep_{i:02d}.mcap", SimConfig(seconds=2, seed=i))
    (root / "README.md").write_text("# a dataset card")
    return root


@pytest.mark.parametrize(
    ("text", "expected"),
    [
        ("owner/name", DatasetRef("owner/name")),
        ("hf://datasets/owner/name", DatasetRef("owner/name")),
        ("https://huggingface.co/datasets/owner/name", DatasetRef("owner/name")),
        ("https://huggingface.co/datasets/owner/name/tree/main/grasp_bottle",
         DatasetRef("owner/name", revision="main", subfolder="grasp_bottle")),
    ],
)
def test_parse_dataset_ref(text, expected):
    assert parse_dataset_ref(text) == expected


def test_parse_rejects_non_dataset_text():
    with pytest.raises(ValueError):
        parse_dataset_ref("https://example.com/not-a-dataset")


def test_open_dataset_lists_only_episodes(hub_root):
    ds = open_dataset("owner/name", FakeHub(hub_root))
    assert len(ds.episodes) == 12 and all(e.path.endswith(".mcap") for e in ds.episodes)
    assert ds.license == "apache-2.0"


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"private": True}, "private"),
        ({"gated": "auto"}, "gated"),
        ({"license_tag": "license:cc-by-nc-4.0"}, "not an open license"),
        ({"license_tag": None}, "not an open license"),
    ],
)
def test_closed_datasets_are_refused(hub_root, kwargs, message):
    with pytest.raises(RemoteAccessError, match=message):
        open_dataset("owner/name", FakeHub(hub_root, **kwargs))


def test_any_license_override_still_refuses_gated(hub_root):
    assert open_dataset("owner/name", FakeHub(hub_root, license_tag=None), allow_any_license=True).episodes
    with pytest.raises(RemoteAccessError, match="gated"):
        open_dataset("owner/name", FakeHub(hub_root, gated="manual"), allow_any_license=True)


def test_sampling_spreads_across_the_dataset_within_budget():
    episodes = [RemoteFile(f"ep_{i:03d}.mcap", 100) for i in range(100)]
    sample = sample_episodes(episodes, 10)
    paths = [e.path for e in sample.chosen]
    assert len(paths) == 10 and paths[0] == "ep_000.mcap" and paths[-1] == "ep_099.mcap"

    small = sample_episodes(episodes, 10, max_bytes=350)
    assert len(small.chosen) == 3 and len(small.skipped) == 7


def test_oversized_files_are_left_out_before_picking():
    sample = sample_episodes([RemoteFile("big.mcap", 5_000), RemoteFile("ok.mcap", 10)], 5, max_file_bytes=1_000)
    assert [e.path for e in sample.chosen] == ["ok.mcap"] and sample.too_large == 1


def test_large_episodes_do_not_shrink_the_sample():
    """Every other episode is too large: the 6 picks still come from the ones that fit, spread across them."""
    episodes = [RemoteFile(f"ep_{i:02d}.mcap", 500 if i % 2 else 10) for i in range(40)]
    sample = sample_episodes(episodes, 6, max_file_bytes=100)
    assert len(sample.chosen) == 6 and sample.too_large == 20
    assert sample.chosen[0].path == "ep_00.mcap" and sample.chosen[-1].path == "ep_38.mcap"

def test_summary_reads_only_the_end_of_the_file(hub_root):
    hub = FakeHub(hub_root)
    ds = open_dataset("owner/name", hub)
    summary = remote_summary(ds, ds.episodes[0], hub)
    assert summary is not None and summary.duration_s == pytest.approx(2, abs=0.1)
    assert "/joint_states" in summary.topics
    assert summary.bytes_fetched < summary.size / 5  # the images were never read


def test_peek_command(hub_root, monkeypatch):
    monkeypatch.setattr(remote, "HubSource", lambda: FakeHub(hub_root))
    result = CliRunner().invoke(app, ["peek", "owner/name", "-n", "4"])
    assert result.exit_code == 0, result.output
    assert "12 MCAP episodes" in result.output and "sampled 4" in result.output
    assert "nothing was downloaded" in result.output


def test_peek_refuses_closed_dataset(hub_root, monkeypatch):
    monkeypatch.setattr(remote, "HubSource", lambda: FakeHub(hub_root, gated="auto"))
    result = CliRunner().invoke(app, ["peek", "owner/name"])
    assert result.exit_code == 2 and "gated" in result.output


def test_short_names_keep_what_tells_episodes_apart():
    kitchen = "data/val/clear_the_kitchen_counter/episode_9b2f49d7-515a-44b4-8c96-23715a796b09/episode.fo.mcap"
    umbrella = "data/val/open_the_umbrella/episode_ebcbf9d1-d42b-4ef1-b3be-cad29b11edf8/episode.fo.mcap"
    names = short_names([kitchen, umbrella])
    assert names[kitchen].startswith("clear_the_kitchen_counter/")
    assert names[umbrella].startswith("open_the_umbrella/")
    assert all(len(n) <= 44 for n in names.values())
    assert short_names(["a/ep_1.mcap"]) == {"a/ep_1.mcap": "a/ep_1.mcap"}


# --- scan: download a sample, validate each episode, report on the whole --------------------------------------

TASKS = ["clear_the_counter", "fold_the_towel", "open_the_umbrella", "stack_the_cups", "wrap_the_cables", "zip_the_bag"]


@pytest.fixture(scope="module")
def abc_hub_root(tmp_path_factory) -> Path:
    """A Protobuf dataset laid out like Voxel51/ABC-130k.

    Like the real one, the first episode records its arms at a different rate (100 Hz, the rest 50 Hz).
    One episode dropped camera frames, and one file is corrupt.
    """    
    from conftest import write_abc_like

    root = tmp_path_factory.mktemp("abc_hub")
    for i, task in enumerate(TASKS):
        path = root / "data" / "val" / task / f"episode_{i:04d}" / "episode.fo.mcap"
        write_abc_like(path, seconds=2, seed=i, dropped_frames=(20, 21) if task == "fold_the_towel" else (),
                       arm_hz=100 if i == 0 else 50)
    corrupt = root / "data" / "val" / "zz_corrupt" / "episode_9999" / "episode.fo.mcap"
    corrupt.parent.mkdir(parents=True)
    corrupt.write_bytes(b"not an mcap file")
    return root


def test_scan_validates_each_sampled_episode(abc_hub_root):
    from robolake.scan import scan_dataset

    hub = FakeHub(abc_hub_root)
    report = scan_dataset("owner/abc", n=7, hub=hub)
    assert len(report.outcomes) == 7 and report.episodes_total == 7
    by_task = {o.name.split("/")[0]: o for o in report.outcomes}
    assert by_task["clear_the_counter"].status == "pass" and by_task["clear_the_counter"].frames > 50
    assert by_task["fold_the_towel"].status == "warn"  # the dropped camera frames
    assert by_task["zz_corrupt"].error is not None  # unreadable, but the scan carried on
    assert report.status == "fail"
    assert ("frame_gaps", "observation.images.left_wrist_camera", 1, 0) in report.problem_counts()
    assert len(report.problem_counts()) == 3  # only the 3 cameras of the episode with dropped frames: no false alarms
    assert report.rate_differences()["observation.state"] == {50.0: 5, 100.0: 1}
    assert all(not p.exists() for p in hub.downloaded)  # every episode was deleted after validation


def test_scan_respects_the_size_limits(abc_hub_root):
    from robolake.scan import scan_dataset

    with pytest.raises(RemoteAccessError, match="size limits"):
        scan_dataset("owner/abc", hub=FakeHub(abc_hub_root), max_file_bytes=10)


def test_scan_command_writes_a_dataset_report(abc_hub_root, tmp_path, monkeypatch):
    monkeypatch.setattr(remote, "HubSource", lambda: FakeHub(abc_hub_root))
    result = CliRunner().invoke(app, ["scan", "owner/abc", "-n", "3", "--report-dir", str(tmp_path / "report")])
    assert result.exit_code == 1, result.output  # the last episode is the corrupt one: the dataset fails
    assert "[3/3]" in result.output and "could not read" in result.output
    markdown = (tmp_path / "report" / "dataset_report.md").read_text()
    assert "3 of 7 episodes sampled" in markdown and "## Streams checked" in markdown
    assert "## Recording rates that differ between episodes" in markdown  # 100 Hz first episode vs 50 Hz
    assert (tmp_path / "report" / "checks.svg").exists() and "![checks across the sample](checks.svg)" in markdown
    assert (tmp_path / "report" / "episodes" / "01-timeline.svg").exists()  # one set of charts per readable episode



# --- LeRobot datasets: metadata for peek, numeric columns for scan, never the videos ---------------------------


@pytest.mark.parametrize("version", ["v3.0", "v2.1"])
def test_peek_lerobot_reads_only_metadata(tmp_path, monkeypatch, version):
    from conftest import write_lerobot_like

    hub = FakeHub(write_lerobot_like(tmp_path, lengths=(40, 60, 50, 45), version=version))
    monkeypatch.setattr(remote, "HubSource", lambda: hub)
    result = CliRunner().invoke(app, ["peek", "owner/so100", "-n", "3"])
    assert result.exit_code == 0, result.output
    assert f"LeRobot {version}" in result.output and "4 episodes, 195 frames" in result.output
    assert "pick up the cube" in result.output and "no data or video was downloaded" in result.output
    assert all(path.startswith("meta/") for path in hub.opened)


def test_scan_lerobot_checks_episodes_without_touching_videos(tmp_path):
    from conftest import write_lerobot_like

    from robolake.scan import scan_dataset

    root = write_lerobot_like(tmp_path, lengths=(40, 60, 50, 45, 55), nan_episode=1, total_frames_offset=3)
    hub = FakeHub(root)
    report = scan_dataset("owner/so100", n=5, hub=hub)
    assert report.kind == "lerobot" and len(report.outcomes) == 5
    by_index = {o.name.split(" ·")[0]: o for o in report.outcomes}
    assert by_index["episode 0"].status == "pass" and by_index["episode 0"].frames == 40
    assert by_index["episode 1"].status == "fail"  # the NaN in its action
    assert any("frames" in issue for issue in report.metadata_issues)  # info.json total_frames is off by 3
    assert "observation.images.top" in report.not_checked
    assert not any(path.startswith("videos/") for path in hub.opened)
    assert [p for p in hub.opened if p.startswith("data/")] == [  # 5 episodes in 3 files: each file read once
        "data/chunk-000/file-000.parquet", "data/chunk-000/file-001.parquet", "data/chunk-000/file-002.parquet"]
    assert "LeRobot dataset" in report.to_markdown()



def test_hub_source_is_anonymous_unless_a_server_token_is_set(monkeypatch):
    from robolake.remote import HubSource

    monkeypatch.delenv("ROBOLAKE_HF_TOKEN", raising=False)
    assert HubSource().token is False  # never picks up a personal login by accident
    monkeypatch.setenv("ROBOLAKE_HF_TOKEN", "hf_example")
    assert HubSource().token == "hf_example"