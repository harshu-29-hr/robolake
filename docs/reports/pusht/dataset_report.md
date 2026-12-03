# robolake dataset report — lerobot/pusht

**Overall: ✅ PASS** · license mit · 10 of 206 episodes sampled (LeRobot dataset; 914 KB of tabular data read, videos not downloaded)

## Episodes

| Episode | Size | Duration | Frames | Status | Issues |
|---|---|---|---|---|---|
| episode 0 · Push the T-shaped block onto th… | 4 KB | 16.1 s | 161 | ✅ pass | none |
| episode 23 · Push the T-shaped block onto t… | 3 KB | 11.0 s | 110 | ✅ pass | none |
| episode 46 · Push the T-shaped block onto t… | 2 KB | 8.3 s | 83 | ✅ pass | none |
| episode 68 · Push the T-shaped block onto t… | 2 KB | 9.0 s | 90 | ✅ pass | none |
| episode 91 · Push the T-shaped block onto t… | 3 KB | 10.1 s | 101 | ✅ pass | none |
| episode 114 · Push the T-shaped block onto … | 4 KB | 16.5 s | 165 | ✅ pass | none |
| episode 137 · Push the T-shaped block onto … | 2 KB | 9.2 s | 92 | ✅ pass | none |
| episode 159 · Push the T-shaped block onto … | 2 KB | 9.4 s | 94 | ✅ pass | none |
| episode 182 · Push the T-shaped block onto … | 1 KB | 5.6 s | 56 | ✅ pass | none |
| episode 205 · Push the T-shaped block onto … | 1 KB | 4.9 s | 49 | ✅ pass | none |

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
