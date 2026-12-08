# robolake

[![Showcase](https://img.shields.io/badge/🤗%20Space-showcase-blue)](https://huggingface.co/spaces/Harshith29hr/robolake)
[![Dataset](https://img.shields.io/badge/🤗%20Dataset-robolake--sim--demo-yellow)](https://huggingface.co/datasets/Harshith29hr/robolake-sim-demo)
[![CI](https://github.com/harshu-29-hr/robolake/actions/workflows/ci.yml/badge.svg)](https://github.com/harshu-29-hr/robolake/actions/workflows/ci.yml)
[![PyPI](https://img.shields.io/pypi/v/robolake)](https://pypi.org/project/robolake/)

**Open-source pipelines to ingest, time-align, validate and serve multimodal robot data for training and fleet operations.**

**Try it in your browser: [robolake-594756710231.us-central1.run.app](https://robolake-594756710231.us-central1.run.app/?dataset=lerobot/pusht)** (paste a public Hugging Face robot dataset or upload an MCAP recording; nothing to install)

## The problem

Robots log camera feeds, joint telemetry and action commands at different rates, on different clocks, in different formats (MCAP / ROS 2 bags, HDF5). Before any of it can train a policy, someone has to align it, catch bad episodes and convert it. `robolake` does that step.

## What it does

- **Ingest** ROS 2 and Protobuf (Foxglove) MCAP recordings, and read LeRobot datasets (v3.0 and v2.1): de-duplicates messages, uses sensor timestamps *(HDF5 reader planned)*
- **Time-align** multi-rate streams onto one timeline, with no future-data leakage
- **Validate** episodes with robot-specific quality checks: duplicates, missing timestamps, dropped frames, coverage, camera staleness, NaN values, idle time *(joint limits and action-lag checks planned)*
- **Chart** every report: a stream timeline (late vs missing messages), joint trajectories (state vs command) and, for a dataset scan, a grid of episodes × checks; plain SVG that renders on GitHub
- **Check in the browser** with `robolake serve`: paste a Hugging Face dataset or upload a recording, watch each sampled episode get checked, and share the result as a link
- **Store** clean telemetry as compressed Parquet *(Apache Iceberg + DuckDB fleet store planned)*
- **Export** training-ready LeRobot v3 datasets and publish them to the Hugging Face Hub
- **Check public datasets on Hugging Face** without downloading them all: `peek` reads only each file's summary; `scan` validates a sample of episodes and writes one dataset report
- **Serve** through a CLI (`inspect`, `validate`, `convert`, `peek`, `scan`, `simulate`, `init-config`) and a local demo app *(REST API planned)*

## Quickstart

```bash
pip install robolake            # or: uv tool install robolake
robolake simulate demo.mcap
robolake inspect demo.mcap
robolake validate demo.mcap --report-dir report   # no config needed; writes quality.md with charts
```

Check a public robot dataset on Hugging Face:

```bash
robolake peek Voxel51/ABC-130k                       # what's inside: reads ~300 KB per episode
robolake scan Voxel51/ABC-130k -n 10 --report-dir report   # validate a sample, with charts
robolake scan lerobot/pusht -n 10                    # LeRobot datasets too: reads numeric columns, never videos
```

Example reports: [ABC-130k (MCAP)](docs/reports/abc130k/dataset_report.md), [Push-T (LeRobot)](docs/reports/pusht/dataset_report.md), and [how to read the charts](docs/13-charts.md)

![Checks across 10 sampled ABC-130k episodes](docs/reports/abc130k/checks.svg)

Or in the browser:

```bash
pip install "robolake[web]"
robolake serve                  # http://127.0.0.1:8000
```

To convert to LeRobot datasets: `pip install "robolake[lerobot]"`.

### From source (to develop or run the demo app)

```bash
git clone https://github.com/harshu-29-hr/robolake.git
cd robolake
uv sync --extra lerobot --extra demo

# make a simulated robot recording (no robot needed)
uv run robolake simulate data/raw/sim/demo.mcap

# see what's inside a recording
uv run robolake inspect data/raw/sim/demo.mcap

# check its quality (exits with code 1 if any check fails, so it can gate CI)
uv run robolake validate data/raw/sim/demo.mcap -c examples/configs/sim_arm.yaml

# convert it into a LeRobot v3 dataset
uv run robolake convert data/raw/sim/demo.mcap -c examples/configs/sim_arm.yaml -o data/lerobot/sim-demo

# interactive demo app at http://127.0.0.1:7860
uv run --extra demo python space/app.py
```

For your own robot, just run `robolake validate your_recording.mcap`. robolake works out which topics are cameras, joint states and commands from their message types and topic names, and lists anything it skipped. To review or adjust that guess, save it with `robolake init-config your_recording.mcap -o robot.yaml`, edit it, and pass it back with `-c robot.yaml` (example: [`robotis_ai_worker.yaml`](https://github.com/harshu-29-hr/robolake/blob/main/examples/configs/robotis_ai_worker.yaml)).

## Roadmap

Done:

- [x] Project setup
- [x] Explore real robot data
- [x] Canonical data model
- [x] Ingestion: MCAP (ROS 2 and Protobuf) and LeRobot datasets (v3.0 and v2.1)
- [x] Time-alignment engine
- [x] Validation and quality reports
- [x] Storage and LeRobot export
- [x] CLI and Hugging Face showcase
- [x] CI and PyPI release
- [x] Remote checks of public Hugging Face datasets (`peek`, `scan`)
- [x] Charts in quality and dataset reports
- [x] Web app (`robolake serve`)
- [x] Public website on Google Cloud Run: paste a dataset URL or upload a recording

Next:

- HDF5 reader
- Joint-limit and action-lag checks
- REST API
- Apache Iceberg + DuckDB fleet store
- Streaming fleet ingestion

## License

Apache 2.0