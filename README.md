# robolake

[![Showcase](https://img.shields.io/badge/🤗%20Space-showcase-blue)](https://huggingface.co/spaces/Harshith29hr/robolake)
[![Dataset](https://img.shields.io/badge/🤗%20Dataset-robolake--sim--demo-yellow)](https://huggingface.co/datasets/Harshith29hr/robolake-sim-demo)

**Open-source pipelines to ingest, time-align, validate and serve multimodal robot data for training and fleet operations.**

> 🚧 Under active development

## The problem

Robots log camera feeds, joint telemetry and action commands at different rates, on different clocks, in different formats (MCAP / ROS 2 bags, HDF5). Before any of it can train a policy, someone has to align it, catch bad episodes and convert it. `robolake` does that step.

## What it will do

- **Ingest** MCAP / ROS 2 bags, HDF5 and LeRobot datasets
- **Time-align** multi-rate streams onto a common timeline
- **Validate** episodes with robot-specific quality checks (frame drops, timestamp gaps, joint limits, action lag)
- **Store** telemetry in Parquet / Apache Iceberg, queryable with DuckDB
- **Export** training-ready LeRobot v3 datasets to the Hugging Face Hub
- **Serve** data through a CLI, a REST API and a live demo

## Quickstart

```bash
git clone https://github.com/harshu-29-hr/robolake.git
cd robolake
uv sync --extra lerobot

# make a simulated robot recording (no robot needed)
uv run robolake simulate data/raw/sim/demo.mcap

# see what's inside a recording
uv run robolake inspect data/raw/sim/demo.mcap

# check its quality (exit code 1 if any check fails — handy in CI)
uv run robolake validate data/raw/sim/demo.mcap -c examples/configs/sim_arm.yaml

# convert it into a LeRobot v3 dataset
uv run robolake convert data/raw/sim/demo.mcap -c examples/configs/sim_arm.yaml -o data/lerobot/sim-demo
```

For your own robot, run `robolake inspect` on a recording and write a topic-map config like [`examples/configs/robotis_ai_worker.yaml`](examples/configs/robotis_ai_worker.yaml).

## Roadmap

- [x] Project setup
- [x] Explore real robot data
- [x] Canonical data model
- [x] Ingestion connectors (MCAP ✅ · HDF5 · LeRobot)
- [x] Time-alignment engine
- [x] Validation and quality reports
- [x] Storage and LeRobot export
- [x] CLI, API and Hugging Face Space demo  (CLI ✅ · showcase Space ✅ · REST API later)
- [ ] Streaming fleet ingestion
- [ ] PyPI release and docs

## License

Apache 2.0