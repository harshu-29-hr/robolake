# 11 — Scan: validate a sample of a Hugging Face dataset

```bash
robolake scan Voxel51/ABC-130k -n 10 --max-file-mb 100 --max-mb 800 --report-dir docs/reports/abc130k
```

## What it does
1. Applies the same rules as `peek`: public, not gated, open license, anonymous access.
2. Leaves out episodes over the per-episode limit, then picks up to `n` from the rest, **spread evenly**
   from first to last, within a total download budget.
3. For each episode, one at a time: **download → validate → delete**. Disk use never exceeds one episode, and
   one unreadable episode is recorded as an error without stopping the scan.
4. Writes one **dataset report** (`dataset_report.md` and `.json`): per-episode results, issues counted across
   the sample, recording rates that differ between episodes, the streams checked, and what was left out.

Streams are auto-detected from the first episode and reused for every episode, so all episodes are checked for
the same data. **Rates are measured per episode**, because one dataset can mix recording rates. A config passed
with `--config` is used exactly as written.

## Protobuf / Foxglove support
ABC-130k is not ROS 2: its messages are Protobuf (`RobotState`, `GripperState`, `foxglove.CompressedVideo`).
robolake now decodes both ROS 2 (CDR) and Protobuf MCAP files, reads Protobuf `timestamp` fields as the sensor
clock, and maps the new types: `RobotState` → joint data, `GripperState` → other, `CompressedVideo` → camera.
Camera checks only need timestamps, so H.264 video is validated without decoding it.

## Results: Voxel51/ABC-130k (apache-2.0)
10 of 40 episodes across 10 tasks, 583 MB downloaded at about 2 s per episode, every file deleted afterwards.
10 episodes over 100 MB were left out by the size limit.

| Finding | Detail |
|---|---|
| Mixed recording rates | Arm and gripper streams: **~283 / 200 Hz in 1 episode, 30 Hz in 9**. Resample before mixing for training. |
| Camera timestamp jitter | 9 of 10 episodes: ~5–6% of camera gaps are just over 1.5 periods (longest 50.1 ms at 30 Hz), **~0 frames missing**. |
| Clean episode | `fold_a_paper_plane…` passes every check. |

## Bugs the real data found (and the tests that now guard them)
- **One rate for every episode.** The first version reused the first episode's rates, so 9 episodes at 30 Hz
  showed 100% "late" gaps on 11 streams. Rates are now measured per episode; the test dataset reproduces the
  mixed rates and asserts there are no false alarms.
- **Large episodes shrank the sample.** Picking first and filtering by size second dropped 4 of 6 picks; size
  limits now apply before picking.
- **Late vs lost.** `frame_gaps` now estimates missing messages (a gap of ~2 periods = one missing), so jitter
  and data loss are no longer confused.

## Known limitations
- Idle detection looks at the one state arm; on two-armed robots the other arm may be doing the task.
- MCAP only (LeRobot datasets come next); JSON-encoded topics and depth images are skipped.