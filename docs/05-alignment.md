# 05 — Time alignment

`src/robolake/align/timeline.py` puts every stream on one shared timeline: one row per training frame.

## How it works
- **Frame times:** either a fixed `fps` grid, or a reference stream's own timestamps (e.g. a camera).
- **Window:** only where every stream has started and none has ended.
- **Matching:** Polars `join_asof` with `strategy="backward"`. Each frame takes each stream's latest sample **at or before** the frame time, never a future one, so training data can't leak information from the future.
- **Tolerance:** a sample older than `tolerance_ms` becomes null; `coverage` reports the share of frames each stream filled.
- **Age:** every match records `<stream>.age_ms` (how stale it is), so timing quality is measurable.
- **Cameras:** matched as pointers (`<stream>.src_t_ns`) into the camera table; image bytes are never copied during alignment.

## Results on the ROBOTIS recording (125 frames, coverage 1.0 for every stream)
Mean age of each stream at the frame time:

| Stream | Fixed 15 fps grid | Head camera as reference |
|---|---|---|
| observation.state | 5.8 ms | 5.4 ms |
| action.arm_left | 5.4 ms | 5.4 ms |
| observation.images.head | 46.4 ms | **0.0 ms** |
| observation.images.wrist_left | 54.9 ms | **15.5 ms** |
| observation.images.wrist_right | 59.9 ms | **13.6 ms** |

## Findings
- With a fixed grid, the head camera was **always ~46 ms stale**: same rate as the grid, but out of phase.
- Using the head camera's timestamps as frames cut worst-case camera staleness **about 4×** (~60 → ~15 ms).
- The three cameras are **not hardware-synchronized**: the wrist cameras capture ~14–15 ms before the head camera. That residual is the physical limit of this setup.
- At 0.5 m/s arm speed, 50 ms of image staleness ≈ 2.5 cm of mismatch between what the image shows and the recorded joint state, which is why this matters for training.

## Decision
For this robot, align on `observation.images.head`. Keep the fixed grid for robots whose cameras are hardware-synced or when a fixed fps is required.