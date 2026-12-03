# 12 — LeRobot datasets

Most robot-learning data on Hugging Face is in the LeRobot format, not MCAP. `peek` and `scan` now read it:

```bash
robolake peek lerobot/pusht
robolake scan lerobot/pusht -n 10 --report-dir docs/reports/pusht
```

## The format (v3.0; v2.1 is also supported)
```
meta/info.json                            fps, robot type, features (dtype, shape, names), totals
meta/episodes/chunk-000/file-000.parquet  one row per episode: length, task, which data file holds it
data/chunk-000/file-000.parquet           one row per frame: observation.state, action, timestamp, frame_index, ...
videos/<camera>/chunk-000/file-000.mp4    camera frames as video
```
In v3 one data file holds many episodes; v2.1 used one Parquet file per episode and `meta/episodes.jsonl`.

## How robolake reads it
- **peek** reads only `meta/info.json` and the episode index (a few KB to a few hundred KB).
- **scan** reads only the **numeric columns** of the sampled episodes' data files (Parquet stores columns
  separately, so other columns are never transferred), and reads each data file once. **Videos are never
  downloaded.** Tests use a fake Hub that records every file opened, and assert that nothing under `videos/` is.
- The streams come from the dataset's own feature list: `observation.state` → state, `action` → action, other
  numeric features (e.g. `next.reward`) → other. Units are "unknown", because LeRobot does not record them.

## Checks
Each episode's rows become robolake's usual tables, so every MCAP check applies (coverage, duplicates, frame
gaps, NaN values, idle start). Three checks are specific to LeRobot:

| Check | Fails when |
|---|---|
| `episode_length` | the episode index and the data disagree on the number of frames |
| `frame_index` | frames are missing or out of order |
| `timestamp_drift` | timestamps drift from `frame_index / fps` (LeRobot itself rejects more than 0.1 ms) |

Metadata contradictions are reported too: `info.json` totals that don't match the episode index, or a video
fps that differs from the dataset fps.

## Results
| Dataset | Read | Result |
|---|---|---|
| Harshith29hr/robolake-sim-demo (exported by robolake) | 47 KB of metadata | 1 episode, 103 frames at 15 fps |
| lerobot/pusht (MIT; 206 episodes, 25,650 frames) | 174 KB of metadata; 914 KB of tabular data for 10 episodes | all 10 sampled episodes pass; metadata consistent |

A round-trip test exports a recording with the real LeRobot library, then reads and checks it with robolake,
so the reader is tested against the genuine format, not only against hand-written test data.

## Limitations
- Video frames are not decoded; camera checks for LeRobot datasets are on the roadmap.
- Boolean features (`next.done`, `next.success`) are not checked.