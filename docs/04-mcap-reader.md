# 04 — MCAP reader

`src/robolake/ingest/mcap_reader.py` converts a ROS 2 MCAP log into the canonical `NUMERIC_SAMPLES` and `CAMERA_FRAMES` tables, using a robot topic-map config.

## What it does
1. Reads only the topics listed in the config.
2. Uses sensor time (`header.stamp`); falls back to recorder time (`log_time`) when the stamp is missing or zero, and counts every fallback.
3. Drops duplicate messages (same stream + same timestamp) and counts them.
4. Extracts values with `msg_field`, including nested paths such as `points.0.positions`.
5. Writes zstd-compressed Parquet.

Every correction is counted in `IngestResult`, so nothing is fixed silently.

## Results on the ROBOTIS recording (8.5 s)
| Stream | Messages read | Duplicates dropped | Kept | Clock |
|---|---|---|---|---|
| observation.state | 1,713 | 856 | 857 (~101 Hz) | sensor |
| action.arm_left | 1,712 | 0 | 1,712 | **recorder (fallback)** |
| action.arm_right | 1,713 | 0 | 1,713 | **recorder (fallback)** |
| observation.images.head | 129 | 0 | 129 (15 Hz) | sensor |
| observation.images.wrist_left | 257 | 128 | 129 (15 Hz) | sensor |
| observation.images.wrist_right | 257 | 128 | 129 (15 Hz) | sensor |

- Output: 4,282 numeric rows + 387 camera frames; **59.6 MB** Parquet vs 85.8 MB raw MCAP (−31%), mostly from dropping duplicate frames and unused topics (JPEG images are already compressed).

## Findings
- **Duplicates are everywhere:** joints and both wrist cameras publish every message twice. All 128 duplicate wrist frames were verified byte-identical, so dropping them is safe.
- **This corrected Step 1B:** the wrist cameras are 15 Hz, not 30 Hz. Message rate ≠ real data rate.
- **Arm commands carry no sensor timestamp** (stamp = 0), so they use the bursty recorder clock. Alignment and quality checks must treat action timing as less precise than state timing.

## Tests
`tests/test_mcap_reader.py` generates a tiny synthetic MCAP (with a deliberate duplicate and a known 2 ms clock delay), so tests run anywhere, including CI, without the 86 MB file.