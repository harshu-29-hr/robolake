# 13 — Charts in reports

A table says *that* a check warned. A chart shows *where* and *how* — whether gaps are spread out or clustered, whether
one sensor dropped out or the whole recorder paused, and whether the robot actually followed its commands.

```bash
robolake validate recording.mcap --report-dir report       # quality.md + timeline.svg + joints.svg
robolake scan lerobot/pusht -n 10 --report-dir report      # dataset_report.md + checks.svg + episodes/NN-*.svg
```

The charts are plain **SVG**: no JavaScript and no dependencies. They render inside markdown on GitHub, open in any
browser, and follow the viewer's light/dark setting. Every mark has hover text with the exact numbers.

## The three charts

**Stream timeline** (`timeline.svg`): one lane per stream, from its first message to its last. Gaps longer than 1.5×
the expected period are marked:
- amber **!** — *late*: the next message came after 1.5–2 periods, nothing was lost
- red **✕** — *missing*: at least one message was lost (`~N missing` in the hover text)
- a plain **break** in the bar — a gap in a stream whose `frame_gaps` check **passed**. A 1 kHz arm drops a message
  now and then; painting that red would contradict the report, so it is drawn as a break instead.

Gaps that touch on screen are merged into one mark ("14 gaps from 3.20 to 4.10 s, longest 107.9 ms").

**Joint trajectories** (`joints.svg`): one small panel per joint, the measured state (blue) against the commanded
action (orange) on one time axis.
- With many joints (25 on ROBOTIS AI Worker), the 6 that **move most** are shown, and the subtitle says so.
- Each joint is paired with its command **by joint name** when both sides have names, so a robot with one
  `/joint_states` and one command topic per arm gets the right arm's command on every panel.
- The y-axis spans at least 0.02 rad (about 1°). Encoder flicker of 0.000005 rad is drawn as the flat line it is,
  not stretched into a solid block. When nothing moves more than that, the subtitle says so.

**Checks grid** (`checks.svg`, `scan` only): sampled episodes × checks, each cell the worst result of that check across
the episode's streams. Warn cells carry **!**, fail cells **✕**, and an episode that could not be read is one red bar —
status is never shown by color alone.

## What the charts showed on real data

- **ABC-130k** ([report](reports/abc130k/dataset_report.md)): every sampled episode warns on `frame_gaps`, always
  for the cameras. In the episode timelines, the 8 arm streams all stop at the **same two moments** while the cameras
  lose frames there too: the whole recorder paused, not a single sensor.
- **Push-T** ([report](reports/pusht/dataset_report.md)): an all-grey grid, and state and action track each other
  closely — a clean dataset looks clean.
- **Franka (GARMI demo)**: the arms pass, and only the two grippers warn. The joints chart showed something no check
  catches yet: `desired_joint_states` is **constant for the whole 29 s** while the arm moves ~0.4 rad, which
  suggests the demo was recorded by hand-guiding the arm. A policy trained on that "action" would learn nothing.
- **ROBOTIS AI Worker** (`1_0`): no joint moves more than ~1° in 8.5 s, which matches the `idle_start` warning.

## Design notes

- Colors: blue for data and state, orange for action; amber and red are reserved for status and always come with a
  glyph and a label. Dark mode uses its own palette, picked through `prefers-color-scheme` inside the SVG.
- Long lines are reduced to the min and max of each pixel column, so a one-sample spike still shows; `NaN` breaks
  the line instead of drawing it to zero.
- Long stream names are cut at the end, or in the middle only when two names would otherwise look the same
  (`action.…command_broadcaster_left` / `…_right`). Hover a label for the full name and topic.