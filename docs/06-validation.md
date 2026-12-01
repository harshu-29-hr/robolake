# 06 — Validation and quality reports

`src/robolake/validate/quality.py` runs automatic checks on every ingested, aligned episode and writes a report with an overall **pass / warn / fail**.

## Checks
| Check | Rule (default) | Why |
|---|---|---|
| `coverage` | warn < 99%, fail < 90% of frames with a recent sample | Dropped frames / gaps |
| `camera_staleness` | warn > 33 ms, fail > 66 ms mean image age | Images out of step with joint data |
| `duplicates` | warn > 5% of messages | Double-published topics |
| `sensor_clock` | warn if any message lacked a sensor timestamp | Those messages fell back to the bursty recorder clock |
| `finite_values` | **fail** on any NaN / inf | Would corrupt training |
| `idle_start` | warn if still for > 20% of the episode | Dead time at the start of a recording |

## Design
- **Warn vs. fail:** issues the reader already fixed (duplicates, clock fallbacks) only **warn**, because the data is usable but a human should know. Issues that would corrupt training (NaN) **fail**.
- **Overall status = worst check**, like a CI run: one fail fails the episode.
- **Thresholds are configuration** (`Thresholds`), not code, so each robot or team sets its own limits.
- **Two outputs:** `quality.json` for pipelines/CI, `quality.md` for people.

## Result on the ROBOTIS recording
Overall: **⚠️ WARN** ([full report](reports/robotis_ep0_quality.md))
- Warnings: duplicates on `observation.state` (50%) and both wrist cameras (~50%); no sensor clock on both arm command streams (100%).
- Passes: coverage 100% on every stream; camera staleness 0.0 ms (head) and ~15 ms (wrists) with head-camera alignment; no NaN/inf values.
- Idle start: 0.24 (e.g. "robot idle for the first 3 of 125 frames, pass").

Every warning matches a problem first found by hand in Steps 1B–3. Those manual findings are now automatic checks.