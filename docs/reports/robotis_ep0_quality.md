# Quality report — robotis_ep0

**Overall: ⚠️ WARN**

| Check | Stream | Status | Value | Details |
|---|---|---|---|---|
| coverage | observation.state | ✅ pass | 1 | 100.0% of frames have a recent sample |
| duplicates | observation.state | ⚠️ warn | 0.5 | 856 of 1713 messages were duplicates (dropped) |
| sensor_clock | observation.state | ✅ pass | 0 | 0 of 1713 messages had no sensor timestamp |
| coverage | action.arm_left | ✅ pass | 1 | 100.0% of frames have a recent sample |
| duplicates | action.arm_left | ✅ pass | 0 | 0 of 1712 messages were duplicates (dropped) |
| sensor_clock | action.arm_left | ⚠️ warn | 1 | 1712 of 1712 messages had no sensor timestamp |
| coverage | action.arm_right | ✅ pass | 1 | 100.0% of frames have a recent sample |
| duplicates | action.arm_right | ✅ pass | 0 | 0 of 1713 messages were duplicates (dropped) |
| sensor_clock | action.arm_right | ⚠️ warn | 1 | 1713 of 1713 messages had no sensor timestamp |
| coverage | observation.images.head | ✅ pass | 1 | 100.0% of frames have a recent sample |
| camera_staleness | observation.images.head | ✅ pass | 0 | images are 0.0 ms old on average |
| duplicates | observation.images.head | ✅ pass | 0 | 0 of 129 messages were duplicates (dropped) |
| sensor_clock | observation.images.head | ✅ pass | 0 | 0 of 129 messages had no sensor timestamp |
| coverage | observation.images.wrist_left | ✅ pass | 1 | 100.0% of frames have a recent sample |
| camera_staleness | observation.images.wrist_left | ✅ pass | 15.5 | images are 15.5 ms old on average |
| duplicates | observation.images.wrist_left | ⚠️ warn | 0.498 | 128 of 257 messages were duplicates (dropped) |
| sensor_clock | observation.images.wrist_left | ✅ pass | 0 | 0 of 257 messages had no sensor timestamp |
| coverage | observation.images.wrist_right | ✅ pass | 1 | 100.0% of frames have a recent sample |
| camera_staleness | observation.images.wrist_right | ✅ pass | 13.6 | images are 13.6 ms old on average |
| duplicates | observation.images.wrist_right | ⚠️ warn | 0.498 | 128 of 257 messages were duplicates (dropped) |
| sensor_clock | observation.images.wrist_right | ✅ pass | 0 | 0 of 257 messages had no sensor timestamp |
| finite_values | observation.state | ✅ pass | 0 | 0 NaN/inf values |
| finite_values | action.arm_left | ✅ pass | 0 | 0 NaN/inf values |
| finite_values | action.arm_right | ✅ pass | 0 | 0 NaN/inf values |
| idle_start | observation.state | ⚠️ warn | 0.24 | robot idle for the first 30 of 125 frames |
