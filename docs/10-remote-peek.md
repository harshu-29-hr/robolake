# 10 — Peek: look inside Hugging Face datasets without downloading them

## Why
Robot datasets are big (a single ROS 2 recording can be over 1 GB), and the question "is this data any good for
me?" should not cost a full download. `robolake peek` answers the first part of it: what is in the dataset, how long
the episodes are, which sensors were recorded.

```bash
robolake peek Voxel51/ABC-130k
robolake peek https://huggingface.co/datasets/owner/name/tree/main/some_folder
```

## Rules before reading anything
- **Public and not gated.** robolake connects anonymously (`token=False`), so private data can't be read even by accident.
- **Open license only** (apache-2.0, mit, cc-by-4.0, cc0-1.0, ...). Non-commercial, "other", "unknown" and missing
  licenses are refused. `--any-license` exists on the command line for personal inspection; the public website never uses it.

## How it reads so little
1. List the dataset's `.mcap` files (one API call; no file content).
2. Sample up to 10 episodes **spread evenly** from first to last, so the sample represents the whole dataset.
3. MCAP stores a **summary section at the end of the file** (topics, message counts, start and end time).
   robolake opens each file through `HfFileSystem` and reads only that part with **HTTP range requests**
   (256 KB blocks), counting exactly how many bytes were transferred.

## Results on real datasets
| Dataset | License | Sampled | Sample size | Transferred | Share |
|---|---|---|---|---|---|
| Voxel51/ABC-130k (bimanual manipulation) | apache-2.0 | 10 of 40 episodes | 915.6 MB | 3.0 MB | 0.33% |
| xrkong/nuway_rosbag (autonomous shuttle) | mit | 2 of 2 | 1.39 GB | 1.1 MB | 0.08% |

Refused, correctly: RobotisSW/latched_test4 (no license), danielkha/VLA_pick_and_place (license "unknown").

## Design notes
- The Hub is behind a small `Hub` interface (`info`, `list_files`, `open`). Tests plug in a `FakeHub` that serves
  local files, so all remote logic is tested offline, in under a second.
- Episode names drop the folders and file name that all paths share, so a row shows `clear_the_kitchen_counter/…`
  instead of a UUID fragment.

## Limitations and next steps
- MCAP only for now; LeRobot datasets (Parquet + MP4) come in Phase 12.
- A recording without a summary section can't be peeked; robolake says so instead of downloading it.
- Next (Phase 11B): `robolake scan` downloads only the sampled episodes, validates each one, and builds one
  dataset-level quality report.