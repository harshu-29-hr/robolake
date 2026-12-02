# 08 — Simulator, pipeline and CLI

## Simulator (`robolake simulate`)
Writes a deterministic ROS 2 MCAP recording of a 6-joint arm, with the same problems found in real data: duplicated joint states, operator commands without sensor timestamps, a dropped camera frame, an idle start and command-to-response lag. Public, reproducible demo and test data.

Fault injection exposed a blind spot: with the camera as the reference clock, a dropped camera frame never becomes a training frame, so `coverage` stayed at 100%. Fixed with a new `frame_gaps` check (gap > 1.5× the expected period from `nominal_hz`).

Known limitation: `idle_start` uses a fixed 0.001 rad threshold, so realistic encoder noise (±0.002 rad) can hide an idle period.

## Pipeline
`run_pipeline()` runs ingest → align → validate → build episode in one call. Default reference clock: the first camera.

## CLI
| Command | Purpose |
|---|---|
| `inspect` | Topics, types, counts and rates (the first step to writing a config) |
| `validate` | Quality report; **exit code 1 on FAIL**, so CI can block bad data |
| `convert` | Full pipeline to LeRobot v3; refuses failing data unless `--force`; writes the quality report into the dataset folder |
| `simulate` | Generate demo recordings |

## ROBOTIS recording: `robolake validate` result
⚠️ WARN, 23 of 31 checks passed. New with `frame_gaps`: the arm commands (expected 200 Hz) had ~43% irregular gaps (longest 25 ms), because they only have the bursty recorder clock. The head camera's 101 ms gap seen in Step 1B did **not** appear on the sensor clock, so it happened in transport and recording, not at capture.

## Publishing
- `robolake convert --push` uploads to the Hub; **private by default**, license `other` unless the user declares one.
- Public demo dataset (simulated, Apache-2.0): https://huggingface.co/datasets/Harshith29hr/robolake-sim-demo
- Showcase Space: https://huggingface.co/spaces/Harshith29hr/robolake
- Gradio Spaces now require a paid Hugging Face plan, so the public Space is a static showcase page. The interactive app (`space/app.py`) runs locally with `uv run --extra demo python space/app.py`, and can be deployed as-is if the account is upgraded later.
- Spaces render pages inside an iframe, and huggingface.co and github.com refuse to load inside frames, so the showcase's external links open in a new tab (`target="_blank"`).

## CI and releases
- **CI** (`.github/workflows/ci.yml`): every push and pull request runs lint, tests, and a build + smoke test of the installed package on Python 3.12 and 3.13. LeRobot round-trip tests skip in CI (PyTorch is too large) and run locally.
- **Release** (`.github/workflows/release.yml`): pushing a `v*` tag builds, tests and smoke-tests the package, then waits for manual approval (GitHub `pypi` environment) before publishing.
- **Trusted Publishing**: PyPI trusts this specific workflow, so no API token is stored anywhere.
- Dependency floors were tested by installing the oldest allowed versions; `typer>=0.13` and `pyyaml>=6.0.1` were raised after failing on older versions.
- v0.1.0 published 2026-12-01: https://pypi.org/project/robolake/