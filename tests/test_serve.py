"""The web app: dataset scans stream progress then a report; uploads are checked; limits hold."""

import json
import threading
from pathlib import Path

import pytest

pytest.importorskip("fastapi")  # the web app is an optional extra: pip install "robolake[web]"

from fastapi.testclient import TestClient
from test_remote import FakeHub

from robolake.scan import TIME_LIMIT, DatasetReport, EpisodeOutcome, scan_dataset
from robolake.serve.app import Limits, create_app
from robolake.serve.render import dataset_html
from robolake.sim import SimConfig, simulate


@pytest.fixture(scope="module")
def hub_root(tmp_path_factory) -> Path:
    root = tmp_path_factory.mktemp("web-hub")
    for i in range(4):
        simulate(root / "episodes" / f"ep_{i:02d}.mcap", SimConfig(seconds=2, seed=i))
    return root


@pytest.fixture(scope="module")
def recording(tmp_path_factory) -> Path:
    return simulate(tmp_path_factory.mktemp("upload") / "my_robot_run.mcap", SimConfig(seconds=3))


def events(text: str) -> list[tuple[str, dict]]:
    """Parse a server-sent event stream into (event, data) pairs."""
    out = []
    for block in text.strip().split("\n\n"):
        fields = dict(line.split(": ", 1) for line in block.splitlines())
        out.append((fields["event"], json.loads(fields["data"])))
    return out


def client(root: Path, limits: Limits | None = None, **hub_kwargs) -> TestClient:
    return TestClient(create_app(limits, hub_factory=lambda: FakeHub(root, **hub_kwargs)))


def test_page_and_health(hub_root):
    c = client(hub_root)
    assert c.get("/").status_code == 200 and "robolake" in c.get("/").text
    assert c.get("/healthz").json() == {"ok": True}
    assert c.get("/api/limits").json()["max_episodes"] == 15


def test_scan_streams_progress_then_the_report(hub_root):
    r = client(hub_root).get("/api/scan", params={"dataset": "owner/robots", "episodes": 3})
    assert r.status_code == 200 and r.headers["content-type"].startswith("text/event-stream")
    stream = events(r.text)
    kinds = [kind for kind, _ in stream]
    assert kinds == ["status", "start", "done", "start", "done", "start", "done", "report"]
    report = stream[-1][1]
    assert "owner/robots" in report["html"] and report["html"].count("<svg") >= 1 + 3  # checks grid + episodes
    assert report["json"]["episodes_sampled"] == 3


def test_the_sample_is_capped(hub_root):
    stream = events(client(hub_root, Limits(max_episodes=2)).get(
        "/api/scan", params={"dataset": "owner/robots", "episodes": 99}).text)
    assert [kind for kind, _ in stream].count("start") == 2


def test_closed_datasets_get_a_clear_message(hub_root):
    stream = events(client(hub_root, license_tag=None).get("/api/scan", params={"dataset": "owner/robots"}).text)
    assert stream[-1][0] == "problem" and "not an open license" in stream[-1][1]["message"]


def test_one_check_at_a_time(hub_root, recording):
    """While a scan runs, a second check is turned away instead of overloading a one-CPU server."""
    entered, release = threading.Event(), threading.Event()

    class SlowHub(FakeHub):
        def info(self, ref):
            entered.set()
            release.wait(10)
            return super().info(ref)

    c = TestClient(create_app(hub_factory=lambda: SlowHub(hub_root)))
    first = threading.Thread(target=lambda: c.get("/api/scan", params={"dataset": "owner/robots", "episodes": 1}))
    first.start()
    assert entered.wait(10)
    try:
        assert c.get("/api/scan", params={"dataset": "owner/robots"}).status_code == 429
        upload = {"file": (recording.name, recording.read_bytes())}
        assert c.post("/api/validate", files=upload).status_code == 429
    finally:
        release.set()
        first.join(10)
    assert c.get("/api/scan", params={"dataset": "owner/robots", "episodes": 1}).status_code == 200  # free again


def test_uploaded_recording_is_checked(hub_root, recording):
    r = client(hub_root).post("/api/validate", files={"file": (recording.name, recording.read_bytes())})
    assert r.status_code == 200, r.text
    html = r.json()["html"]
    assert "my_robot_run" in html and "checks passed" in html and html.count("<svg") == 2


@pytest.mark.parametrize(("name", "body", "message"), [
    ("notes.txt", b"hello", "Please upload an .mcap"),
    ("fake.mcap", b"not really an mcap file", "not an MCAP recording"),
])
def test_uploads_must_be_mcap(hub_root, name, body, message):
    r = client(hub_root).post("/api/validate", files={"file": (name, body)})
    assert r.status_code == 400 and message in r.json()["detail"]


def test_uploads_over_the_limit_are_refused(hub_root, recording):
    c = client(hub_root, Limits(upload_mb=0.01))
    r = c.post("/api/validate", files={"file": (recording.name, recording.read_bytes())})
    assert r.status_code == 413 and "too large" in r.json()["detail"]


def test_dataset_text_cannot_inject_markup():
    bad = '<script>alert("x")</script>'
    outcome = EpisodeOutcome(bad, "episodes/x.mcap", 10, error=f"could not read {bad}")
    html = dataset_html(DatasetReport(f"owner/{bad}", bad, 1, 10, None, [outcome]))
    assert "<script>" not in html and "&lt;script&gt;" in html


def test_scan_stops_starting_episodes_at_the_time_limit(hub_root):
    report = scan_dataset("owner/robots", n=4, hub=FakeHub(hub_root), time_limit_s=0, charts=False)
    assert len(report.outcomes) == 1  # the first episode is always checked
    assert list(report.not_sampled.values()) == [TIME_LIMIT] * 3