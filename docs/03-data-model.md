# 03 — Canonical data model

## Why a canonical model
Every input (MCAP, LeRobot, HDF5) is converted **into** one internal format, and every output (LeRobot v3, Parquet/Iceberg, API) reads **from** it. Adding a new format means writing one reader, not a new pipeline: the same idea as a lakehouse silver layer.

## Components (`src/robolake/schema.py`)
| Piece | Purpose | Driven by (Step 1 finding) |
|---|---|---|
| `RobotConfig` (YAML) | Maps raw topics → canonical streams | Every robot names topics differently |
| `StreamSpec` | Name, role, topic, field, joint names, unit, expected rate | Units vary per format; rates vary per stream |
| `Role` | `state` / `action` / `camera` / `other` | Training needs to know what each stream means |
| `time_source` | Which clock to align on (default `header`) | `log_time` was bursty, with up to 99 ms delay |
| `NUMERIC_SAMPLES` | One row per numeric message: `t_ns`, `log_ns`, `values` | Streams run at 15–200 Hz, so no shared timeline yet |
| `CAMERA_FRAMES` | One row per image, original encoding kept | Decode only when needed; keeps ingestion fast |

## Design decisions
- **Time is int64 nanoseconds.** LeRobot's float32 seconds lose precision on long recordings.
- **Both clocks are kept** (`t_ns` and `log_ns`), so clock delay can be measured, not just ignored.
- **Long format** (one row per message), not wide: streams have different rates and are aligned later, in a separate step.
- **Validate early:** bad configs (missing units, duplicate names, no state stream) fail at load time with a clear message.
- **Stream names follow LeRobot conventions** (`observation.state`, `observation.images.*`) to make export straightforward.

## Example
`examples/configs/robotis_ai_worker.yaml` maps the ROBOTIS recording from Step 1B: 1 state stream (100 Hz), 2 arm action streams (200 Hz), 3 cameras (head 15 Hz, wrists 30 Hz).