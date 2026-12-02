# 09 — Auto-config: validation with zero setup

## Why
Until v0.2 every recording needed a hand-written topic map (YAML). That works for a team's own robot, but someone
with a single MCAP file gives up before writing one. Auto-config drafts the map from the recording itself:

```bash
robolake validate recording.mcap                    # detects the streams automatically
robolake init-config recording.mcap -o robot.yaml   # saves the guess so you can review and reuse it
```

## How roles are decided
| Message type | Role | Field |
|---|---|---|
| `CompressedImage` | camera (depth skipped) | none |
| `JointTrajectory` | action | `points.0.positions` |
| `JointState`, topic contains command/desired/target/leader/... | action | `position` |
| `JointState`, topic contains gripper | other | `position` |
| `JointState`, topic contains torque/effort | other | `effort` |
| any other `JointState` | state | `position` |
| `Float32/64MultiArray` | other | `data` |
| anything else | skipped, reported with a reason | none |

There is exactly one state stream. robolake prefers names like *measured / follower / actual*, then the fastest stream;
extra arms are kept as `other`, so their data is still validated. Nothing is guessed silently.

## Measuring real rates
`inspect` divides message count by duration, so topics published twice look twice as fast
(ROBOTIS `/joint_states` shows 202 Hz). Auto-config decodes the first 5 seconds and counts **unique non-zero sensor
timestamps** instead, giving the true rate of about 100 Hz. It also reads joint names straight from the messages.

## Other changes in this phase
- **`frame_gaps` grades a ratio.** A gap is "late" if it is longer than 1.5x the expected period. The check warns when
  more than 0.5% of gaps are late (before: when any gap was late). One dropped frame in an 8 s clip (0.85%) still warns;
  12 late messages out of 28,790 at 1 kHz (0.04%) passes.
- **fps follows the reference camera.** Before, a 30 Hz camera was exported at 15 fps.

## Duplicates without timestamps (found on ROBOTIS)
Zero-config and the hand-written config agreed that the leader actions ran at 200 Hz, and both showed about 43%
of gaps as "late". A byte-level check showed why: every command is **published twice, about 0.01 ms apart**, and
the messages carry no sensor timestamp, so duplicates could not be matched by time. The real rate is about 100 Hz.

robolake now drops a message without a sensor stamp only if it is **byte-identical to the previous kept message AND
arrives less than 1 ms after it**. A still robot repeating the same values arrives a full period later and is kept.
Result: 860 duplicates dropped on the right leader arm, and late gaps fell from 43% to 2.7%.
The hand-written config was corrected from 200 Hz to 100 Hz.

## Results on real recordings
| Recording | Detected | Quality |
|---|---|---|
| Franka GARMI (bimanual, 1 kHz arms) | 3 cameras, 1 state, 2 actions, 5 other; 12 topics skipped | WARN, 54 of 56 checks |
| ROBOTIS AI Worker | 3 cameras at 15 Hz, `/joint_states` at about 100 Hz, 4 leader actions; 8 topics skipped | see validate run |

On Franka the arm `frame_gaps` warnings disappeared. The gripper warnings remain and are real: the left gripper
publishes unevenly (35% of gaps over 100 ms, longest 108 ms) and the right gripper stalls for up to 188 ms.

## Limitations
- Roles come from topic names. Unusual names can give the wrong role, which is why `init-config` writes a file to review.
- Only the first 5 s are decoded for rates and joint names.
- Not supported yet: raw `Image`, depth, Pose, Twist, Wrench and Imu messages.
- Without sensor timestamps, duplicates are matched by content and timing (identical bytes within 1 ms);
  a copy delayed by more than 1 ms is counted as a real message.