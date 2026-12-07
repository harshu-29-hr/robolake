# robolake dataset report — lerobot/pusht

**Overall: ✅ PASS** · license mit · 10 of 206 episodes sampled (LeRobot dataset; 914 KB of tabular data read, videos not downloaded)

![checks across the sample](checks.svg)

## Episodes

| Episode | Size | Duration | Frames | Status | Issues | Charts |
|---|---|---|---|---|---|---|
| episode 0 · Push the T-shaped block onto th… | 4 KB | 16.1 s | 161 | ✅ pass | none | [timeline](episodes/01-timeline.svg) · [joints](episodes/01-joints.svg) |
| episode 23 · Push the T-shaped block onto t… | 3 KB | 11.0 s | 110 | ✅ pass | none | [timeline](episodes/02-timeline.svg) · [joints](episodes/02-joints.svg) |
| episode 46 · Push the T-shaped block onto t… | 2 KB | 8.3 s | 83 | ✅ pass | none | [timeline](episodes/03-timeline.svg) · [joints](episodes/03-joints.svg) |
| episode 68 · Push the T-shaped block onto t… | 2 KB | 9.0 s | 90 | ✅ pass | none | [timeline](episodes/04-timeline.svg) · [joints](episodes/04-joints.svg) |
| episode 91 · Push the T-shaped block onto t… | 3 KB | 10.1 s | 101 | ✅ pass | none | [timeline](episodes/05-timeline.svg) · [joints](episodes/05-joints.svg) |
| episode 114 · Push the T-shaped block onto … | 4 KB | 16.5 s | 165 | ✅ pass | none | [timeline](episodes/06-timeline.svg) · [joints](episodes/06-joints.svg) |
| episode 137 · Push the T-shaped block onto … | 2 KB | 9.2 s | 92 | ✅ pass | none | [timeline](episodes/07-timeline.svg) · [joints](episodes/07-joints.svg) |
| episode 159 · Push the T-shaped block onto … | 2 KB | 9.4 s | 94 | ✅ pass | none | [timeline](episodes/08-timeline.svg) · [joints](episodes/08-joints.svg) |
| episode 182 · Push the T-shaped block onto … | 1 KB | 5.6 s | 56 | ✅ pass | none | [timeline](episodes/09-timeline.svg) · [joints](episodes/09-joints.svg) |
| episode 205 · Push the T-shaped block onto … | 1 KB | 4.9 s | 49 | ✅ pass | none | [timeline](episodes/10-timeline.svg) · [joints](episodes/10-joints.svg) |

## Issues across the sample

No check warned or failed on any sampled episode.

## Streams checked

| Role | Name | Topic | Rate (first episode) |
|---|---|---|---|
| state | observation.state | `observation.state` | 10 Hz |
| action | action | `action` | 10 Hz |
| other | next.reward | `next.reward` | 10 Hz |

## Not checked

- `observation.image`: video frames are not decoded (timestamps come from the data rows)
