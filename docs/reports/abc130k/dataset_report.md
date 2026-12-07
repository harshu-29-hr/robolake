# robolake dataset report — Voxel51/ABC-130k

**Overall: ⚠️ WARN** · license apache-2.0 · 10 of 40 episodes sampled (676.0 MB downloaded, then deleted)

![checks across the sample](checks.svg)

## Episodes

| Episode | Size | Duration | Frames | Status | Issues | Charts |
|---|---|---|---|---|---|---|
| clear_the_kitchen_counter/episode_9b2f49d7-… | 228.9 MB | 215.0 s | 6402 | ⚠️ warn | frame_gaps (observation.images.left_wrist_camera), frame_gaps (observation.images.right_wrist_camera), frame_gaps (observation.images.top_camera) | [timeline](episodes/01-timeline.svg) · [joints](episodes/01-joints.svg) |
| fold_the_inside_out_t_shirt/episode_c7fbe5d… | 82.9 MB | 129.6 s | 3888 | ⚠️ warn | frame_gaps (action.left_arm_action), frame_gaps (observation.state), frame_gaps (other.left_ee_action), frame_gaps (other.left_ee_state), frame_gaps (action.right_arm_action), frame_gaps (other.right_arm_state), frame_gaps (other.right_ee_action), frame_gaps (other.right_ee_state) | [timeline](episodes/02-timeline.svg) · [joints](episodes/02-joints.svg) |
| open_the_umbrella/episode_ebcbf9d1-d42b-4ef… | 87.0 MB | 80.4 s | 2414 | ⚠️ warn | frame_gaps (observation.images.left_wrist_camera), frame_gaps (observation.images.right_wrist_camera), frame_gaps (observation.images.top_camera) | [timeline](episodes/03-timeline.svg) · [joints](episodes/03-joints.svg) |
| place_and_organize_the_chips_bags_onto_the_… | 56.4 MB | 65.4 s | 1948 | ⚠️ warn | frame_gaps (observation.images.left_wrist_camera), frame_gaps (observation.images.right_wrist_camera), frame_gaps (observation.images.top_camera) | [timeline](episodes/04-timeline.svg) · [joints](episodes/04-joints.svg) |
| place_the_coffee_filter_in_the_dripper/epis… | 32.4 MB | 46.1 s | 1373 | ⚠️ warn | frame_gaps (observation.images.left_wrist_camera), frame_gaps (observation.images.right_wrist_camera), frame_gaps (observation.images.top_camera) | [timeline](episodes/05-timeline.svg) · [joints](episodes/05-joints.svg) |
| place_the_t_shirt_on_the_hanger/episode_bcd… | 16.8 MB | 21.3 s | 639 | ⚠️ warn | frame_gaps (observation.images.right_wrist_camera) | [timeline](episodes/06-timeline.svg) · [joints](episodes/06-joints.svg) |
| put_the_screwdriver_in_the_bin/episode_02eb… | 3.4 MB | 4.4 s | 131 | ⚠️ warn | frame_gaps (observation.images.left_wrist_camera), frame_gaps (observation.images.right_wrist_camera), frame_gaps (observation.images.top_camera), idle_start (observation.state) | [timeline](episodes/07-timeline.svg) · [joints](episodes/07-joints.svg) |
| set_the_dinner_table_for_one_person/episode… | 26.9 MB | 36.9 s | 1090 | ⚠️ warn | frame_gaps (observation.images.left_wrist_camera), frame_gaps (observation.images.right_wrist_camera), frame_gaps (observation.images.top_camera) | [timeline](episodes/08-timeline.svg) · [joints](episodes/08-joints.svg) |
| take_the_phone_out_of_the_phone_case/episod… | 80.3 MB | 105.3 s | 3138 | ⚠️ warn | frame_gaps (observation.images.left_wrist_camera), frame_gaps (observation.images.right_wrist_camera), frame_gaps (observation.images.top_camera) | [timeline](episodes/09-timeline.svg) · [joints](episodes/09-joints.svg) |
| wrap_the_cables/episode_dea0b2c4-20bd-4dd9-… | 61.1 MB | 68.0 s | 2039 | ⚠️ warn | frame_gaps (observation.images.left_wrist_camera), frame_gaps (observation.images.right_wrist_camera), frame_gaps (observation.images.top_camera) | [timeline](episodes/10-timeline.svg) · [joints](episodes/10-joints.svg) |

## Issues across the sample

| Check | Stream | Episodes warned | Episodes failed |
|---|---|---|---|
| frame_gaps | observation.images.right_wrist_camera | 9 of 10 | 0 of 10 |
| frame_gaps | observation.images.left_wrist_camera | 8 of 10 | 0 of 10 |
| frame_gaps | observation.images.top_camera | 8 of 10 | 0 of 10 |
| frame_gaps | action.left_arm_action | 1 of 10 | 0 of 10 |
| frame_gaps | action.right_arm_action | 1 of 10 | 0 of 10 |
| frame_gaps | observation.state | 1 of 10 | 0 of 10 |
| frame_gaps | other.left_ee_action | 1 of 10 | 0 of 10 |
| frame_gaps | other.left_ee_state | 1 of 10 | 0 of 10 |
| frame_gaps | other.right_arm_state | 1 of 10 | 0 of 10 |
| frame_gaps | other.right_ee_action | 1 of 10 | 0 of 10 |
| frame_gaps | other.right_ee_state | 1 of 10 | 0 of 10 |
| idle_start | observation.state | 1 of 10 | 0 of 10 |

## Recording rates that differ between episodes

Each episode is checked against its own measured rate; resample before mixing them for training.

| Stream | Rates (episodes) |
|---|---|
| action.left_arm_action | 30 Hz (9), 200 Hz (1) |
| observation.state | 30 Hz (9), 282 Hz (1) |
| other.left_ee_action | 30 Hz (9), 200 Hz (1) |
| other.left_ee_state | 30 Hz (9), 282 Hz (1) |
| action.right_arm_action | 30 Hz (9), 200 Hz (1) |
| other.right_arm_state | 30 Hz (9), 281 Hz (1) |
| other.right_ee_action | 30 Hz (9), 200 Hz (1) |
| other.right_ee_state | 30 Hz (9), 281 Hz (1) |

## Streams checked

| Role | Name | Topic | Rate (first episode) |
|---|---|---|---|
| action | action.left_arm_action | `/left-arm-action` | 30 Hz |
| state | observation.state | `/left-arm-state` | 30 Hz |
| other | other.left_ee_action | `/left-ee-action` | 30 Hz |
| other | other.left_ee_state | `/left-ee-state` | 30 Hz |
| camera | observation.images.left_wrist_camera | `/left-wrist-camera` | 30 Hz |
| action | action.right_arm_action | `/right-arm-action` | 30 Hz |
| other | other.right_arm_state | `/right-arm-state` | 30 Hz |
| other | other.right_ee_action | `/right-ee-action` | 30 Hz |
| other | other.right_ee_state | `/right-ee-state` | 30 Hz |
| camera | observation.images.right_wrist_camera | `/right-wrist-camera` | 30 Hz |
| camera | observation.images.top_camera | `/top-camera` | 30 Hz |

## Left out by the size limits

- 1 episodes larger than the per-episode limit
