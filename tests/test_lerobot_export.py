from io import BytesIO

import numpy as np
import pyarrow as pa
import pytest
from PIL import Image

from robolake.align.timeline import align
from robolake.ingest.mcap_reader import IngestResult
from robolake.schema import CAMERA_FRAMES, NUMERIC_SAMPLES, RobotConfig
from robolake.store.lerobot_v3 import build_episode, export_lerobot

MS = 1_000_000
T0 = 1_700_000_000_000_000_000
CAM = "observation.images.cam"


def jpeg(width: int = 128, height: int = 96) -> bytes:
    buf = BytesIO()
    Image.new("RGB", (width, height), (200, 30, 30)).save(buf, format="JPEG")
    return buf.getvalue()


def make_result(idle_until_ms: int = 0) -> IngestResult:
    numeric = []
    for t in range(0, 1001, 10):
        pos = 0.0 if t < idle_until_ms else float(t)
        numeric.append({"episode_id": "ep", "stream": "observation.state", "t_ns": T0 + t * MS,
                        "log_ns": T0 + t * MS, "values": [pos, 1.0]})
        numeric.append({"episode_id": "ep", "stream": "action.left", "t_ns": T0 + t * MS,
                        "log_ns": T0 + t * MS, "values": [pos]})
        numeric.append({"episode_id": "ep", "stream": "action.right", "t_ns": T0 + t * MS,
                        "log_ns": T0 + t * MS, "values": [-pos, 0.5]})
    frames = [
        {"episode_id": "ep", "stream": CAM, "t_ns": T0 + t * MS, "log_ns": T0 + t * MS, "format": "jpeg",
         "data": jpeg()}
        for t in range(0, 1001, 100)
    ]
    return IngestResult(
        numeric=pa.Table.from_pylist(numeric, schema=NUMERIC_SAMPLES),
        cameras=pa.Table.from_pylist(frames, schema=CAMERA_FRAMES),
    )


@pytest.fixture
def config() -> RobotConfig:
    return RobotConfig.model_validate(
        {
            "robot_type": "test_bot",
            "streams": [
                {"name": "observation.state", "role": "state", "topic": "/js", "msg_field": "position",
                 "unit": "rad"},
                {"name": "action.left", "role": "action", "topic": "/l", "msg_field": "p", "unit": "rad"},
                {"name": "action.right", "role": "action", "topic": "/r", "msg_field": "p", "unit": "rad"},
                {"name": CAM, "role": "camera", "topic": "/cam"},
            ],
        }
    )


def test_features_match_lerobot_spec(config):
    result = make_result()
    episode = build_episode(result, align(result, config, reference=CAM), config)
    assert episode.features["observation.state"]["shape"] == (2,)
    assert episode.features["action"]["shape"] == (3,)  # left (1) + right (2), concatenated
    assert episode.features[CAM] == {"dtype": "video", "shape": (96, 128, 3), "names": ["height", "width", "channels"]}


def test_frames_have_numpy_vectors_and_decoded_images(config):
    result = make_result()
    episode = build_episode(result, align(result, config, reference=CAM), config)
    frame = episode.frames[3]
    assert frame["observation.state"].dtype == np.float32
    assert frame["action"].tolist() == [300.0, -300.0, 0.5]
    assert frame[CAM].shape == (96, 128, 3)


def test_idle_start_is_trimmed(config):
    result = make_result(idle_until_ms=500)  # still for frames at 0..400 ms
    aligned = align(result, config, reference=CAM)
    trimmed = build_episode(result, aligned, config)
    untrimmed = build_episode(result, aligned, config, trim_idle=False)
    assert trimmed.idle_frames_trimmed == 4  # keeps one still frame (400 ms) as the start
    assert len(untrimmed.frames) - len(trimmed.frames) == 4


def test_export_roundtrip_with_lerobot(config, tmp_path):
    pytest.importorskip("lerobot")
    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    result = make_result()
    episode = build_episode(result, align(result, config, reference=CAM), config)
    export_lerobot(episode, repo_id="local/robolake-test", root=tmp_path / "ds", fps=10, task="test task")

    loaded = LeRobotDataset("local/robolake-test", root=tmp_path / "ds")
    assert loaded.num_episodes == 1
    assert loaded.num_frames == len(episode.frames)