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
)
from robolake.sim import SimConfig, simulate


class FakeHub:
    """Stands in for the Hugging Face Hub: serves files from a local folder."""

    def __init__(self, root: Path, *, license_tag="license:apache-2.0", private=False, gated=False):
        self.root = root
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
        return open(self.root / path, "rb")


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


def test_oversized_files_are_skipped():
    sample = sample_episodes([RemoteFile("big.mcap", 5_000), RemoteFile("ok.mcap", 10)], 5, max_file_bytes=1_000)
    assert [e.path for e in sample.chosen] == ["ok.mcap"] and "big.mcap" in sample.skipped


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
    from robolake.cli import _short_names

    kitchen = "data/val/clear_the_kitchen_counter/episode_9b2f49d7-515a-44b4-8c96-23715a796b09/episode.fo.mcap"
    umbrella = "data/val/open_the_umbrella/episode_ebcbf9d1-d42b-4ef1-b3be-cad29b11edf8/episode.fo.mcap"
    names = _short_names([kitchen, umbrella])
    assert names[kitchen].startswith("clear_the_kitchen_counter/")
    assert names[umbrella].startswith("open_the_umbrella/")
    assert all(len(n) <= 44 for n in names.values())
    assert _short_names(["a/ep_1.mcap"]) == {"a/ep_1.mcap": "a/ep_1.mcap"}