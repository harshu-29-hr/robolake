# robolake dataset report — Voxel51/ABC-130k

**Overall: ⚠️ WARN** · license apache-2.0 · 10 of 40 episodes sampled (583.3 MB downloaded, then deleted)

## Episodes

| Episode | Size | Duration | Frames | Status | Issues |
|---|---|---|---|---|---|
| fold_a_paper_plane_with_a_square_sheet_of_p… | 74.1 MB | 134.5 s | 4035 | ✅ pass | none |
| insert_the_plug/episode_fffa456e-057a-4898-… | 55.3 MB | 93.2 s | 2776 | ⚠️ warn | frame_gaps (observation.images.left_wrist_camera), frame_gaps (observation.images.right_wrist_camera), frame_gaps (observation.images.top_camera) |
| open_the_umbrella/episode_ebcbf9d1-d42b-4ef… | 87.0 MB | 80.4 s | 2414 | ⚠️ warn | frame_gaps (observation.images.left_wrist_camera), frame_gaps (observation.images.right_wrist_camera), frame_gaps (observation.images.top_camera) |
| place_and_organize_the_chips_bags_onto_the_… | 56.4 MB | 65.4 s | 1948 | ⚠️ warn | frame_gaps (observation.images.left_wrist_camera), frame_gaps (observation.images.right_wrist_camera), frame_gaps (observation.images.top_camera) |
| place_and_organize_the_stuffed_toys_onto_th… | 29.1 MB | 43.6 s | 1301 | ⚠️ warn | frame_gaps (observation.images.left_wrist_camera), frame_gaps (observation.images.right_wrist_camera), frame_gaps (observation.images.top_camera) |
| place_the_plates_into_the_plastic_bin_on_th… | 21.4 MB | 22.4 s | 667 | ⚠️ warn | frame_gaps (observation.images.left_wrist_camera), frame_gaps (observation.images.right_wrist_camera), frame_gaps (observation.images.top_camera) |
| put_away_the_umbrella/episode_50fca024-3e12… | 88.1 MB | 92.5 s | 2758 | ⚠️ warn | frame_gaps (observation.images.left_wrist_camera), frame_gaps (observation.images.right_wrist_camera), frame_gaps (observation.images.top_camera) |
| remove_the_socks_clipped_to_the_hanger/epis… | 38.6 MB | 43.5 s | 1299 | ⚠️ warn | frame_gaps (observation.images.left_wrist_camera), frame_gaps (observation.images.right_wrist_camera), frame_gaps (observation.images.top_camera) |
| take_the_beverage_out_of_the_canvas_bag/epi… | 72.3 MB | 55.8 s | 1663 | ⚠️ warn | frame_gaps (observation.images.left_wrist_camera), frame_gaps (observation.images.right_wrist_camera), frame_gaps (observation.images.top_camera) |
| wrap_the_cables/episode_dea0b2c4-20bd-4dd9-… | 61.1 MB | 68.0 s | 2039 | ⚠️ warn | frame_gaps (observation.images.left_wrist_camera), frame_gaps (observation.images.right_wrist_camera), frame_gaps (observation.images.top_camera) |

## Issues across the sample

| Check | Stream | Episodes warned | Episodes failed |
|---|---|---|---|
| frame_gaps | observation.images.left_wrist_camera | 9 of 10 | 0 of 10 |
| frame_gaps | observation.images.right_wrist_camera | 9 of 10 | 0 of 10 |
| frame_gaps | observation.images.top_camera | 9 of 10 | 0 of 10 |

## Recording rates that differ between episodes

Each episode is checked against its own measured rate; resample before mixing them for training.

| Stream | Rates (episodes) |
|---|---|
| action.left_arm_action | 30 Hz (9), 200 Hz (1) |
| other.left_arm_state | 30 Hz (9), 281 Hz (1) |
| other.left_ee_action | 30 Hz (9), 200 Hz (1) |
| other.left_ee_state | 30 Hz (9), 281 Hz (1) |
| action.right_arm_action | 30 Hz (9), 200 Hz (1) |
| observation.state | 30 Hz (9), 283 Hz (1) |
| other.right_ee_action | 30 Hz (9), 200 Hz (1) |
| other.right_ee_state | 30 Hz (9), 283 Hz (1) |

## Streams checked

| Role | Name | Topic | Rate (first episode) |
|---|---|---|---|
| action | action.left_arm_action | `/left-arm-action` | 200 Hz |
| other | other.left_arm_state | `/left-arm-state` | 281 Hz |
| other | other.left_ee_action | `/left-ee-action` | 200 Hz |
| other | other.left_ee_state | `/left-ee-state` | 281 Hz |
| camera | observation.images.left_wrist_camera | `/left-wrist-camera` | 30 Hz |
| action | action.right_arm_action | `/right-arm-action` | 200 Hz |
| state | observation.state | `/right-arm-state` | 283 Hz |
| other | other.right_ee_action | `/right-ee-action` | 200 Hz |
| other | other.right_ee_state | `/right-ee-state` | 283 Hz |
| camera | observation.images.right_wrist_camera | `/right-wrist-camera` | 30 Hz |
| camera | observation.images.top_camera | `/top-camera` | 30 Hz |

## Left out by the size limits

- 10 episodes larger than the per-episode limit
