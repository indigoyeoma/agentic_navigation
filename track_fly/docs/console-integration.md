# Reading the lab console

On the drone the lab console (`~/console`, a separate repository) owns the hardware:
its Jazzy container runs the RealSense D435i, the Livox MID-360 and, when started from
its page, MAVROS for the CubeOrange+. Everything is published under one namespace,
`/mavros`, on ROS domain 0. Track Fly runs natively beside it (Humble) and **only
subscribes**. Nothing here writes to the console repository, calls a console service,
or publishes into `/mavros`.

```text
console container (Jazzy, domain 0)                 Track Fly (Humble, native)
  realsense2_camera  /mavros/realsense/color/...  ──► detector, mono ranging, dashboard
                     /mavros/realsense/imu        ──► estimate_mounts, console_check
                     /mavros/realsense/depth/...  ──► estimate_mounts
  livox_ros_driver2  /mavros/livox/lidar          ──► livox_adapter ──► map, follower
  MAVROS             /mavros/local_position/odom  ──► ardupilot_adapter (telemetry only)
  sensors_state_publisher /mavros/tf_static       ──► console_link (mount check)
  recorder           ~/console/data/bags/<name>   ──► console_replay ──► /console_replay/...
```

## Commands

```bash
source /opt/ros/humble/setup.bash && source ~/track_fly_ws/native/install/setup.bash
export ROS_DOMAIN_ID=0; unset ROS_LOCALHOST_ONLY

ros2 run track_fly console_check                  # 5 s: what the console publishes, what is missing (exit 1 = missing)
ros2 run track_fly console_check --require camera # indoor: only the camera is required

ros2 launch track_fly shadow.launch.py console:=live                               # on the drone
ros2 launch track_fly shadow.launch.py console:=live vehicle:=bench bench_z:=1.0 lidar:=none   # indoor bench

ros2 run track_fly estimate_mounts --live --out ~/track_fly_ws/field/mounts_measured.yaml   # tilt and height
ros2 run track_fly estimate_mounts --bag ~/console/data/bags/<recording>

# A console recording through the whole stack; use a free domain so it cannot meet live data
ROS_DOMAIN_ID=77 ros2 launch track_fly shadow.launch.py console:=replay console_bag:=~/console/data/bags/test_1
```

The tools are package executables, so they run through `ros2 run track_fly <name>`.
The dashboard (`http://<jetson>:8097/`) gains a **Lab console** panel: the same verdicts
as `console_check`, refreshed every second, and the replay position in replay mode.

## What each piece does

| Piece | Purpose |
| --- | --- |
| `shadow.launch.py console:=live` | Sets camera, vehicle and LiDAR to the console's topics and frames (`realsense_color_optical_frame`, `livox_frame`) and starts the `console_link` monitor. Arguments given explicitly keep their values. |
| `shadow.launch.py console:=replay` | Plays `console_bag` with `console_replay` under `/console_replay`, uses the bench vehicle (or the recorded autopilot pose if the recording has `local_position/odom`), and the recording's measured mounts when known. |
| `console_link` | Continuous monitor for the dashboard (`/track_fly/console/status`). Watches only low-rate topics (camera_info, MAVROS state/odometry/battery, the static TF tree) and takes the LiDAR stream from `livox_adapter`'s status; under 1 % of a core. |
| `console_check` | One-shot pre-flight check. Also samples images, clouds and IMUs; checks image size against the calibration, LiDAR layout and clock, the Livox network link (from the console's `device_config.json`, read only), MAVROS link and pose rate, command publishers on the graph, unmeasured mounts. `--save-calibration DIR` stores the D435i colour `camera_info` and the static TF tree. |
| `console_replay` | Reads the console's MCAP recordings, which Humble's `ros2 bag` cannot open (`track_fly/mcap_bag.py`, no extra packages). Republishes the recorded bytes on the wall clock, moving header stamps that were in the recorder's clock and keeping sensor-clock stamps. Adds the captured CameraInfo and static TF when the recording lacks them. Refuses a target namespace containing `mavros`, refuses if another node already publishes a target topic, never replays command-type topics. |
| `estimate_mounts` | Camera pitch/roll and height from the D435i depth ground plane and IMU; LiDAR roll/pitch and height from its ground plane (and IMU when published). Removes the autopilot attitude when available. Prints both measurements; `--out` writes a copy of the mounts file, never the original. Yaw and horizontal positions are not observable this way. |
| `config/console_d435i_color_camera_info.yaml`, `config/console_tf_static.yaml` | Captured from the live console on 5 November 2026 with `console_check --save-calibration`. |
| `config/console_test_1_mounts.yaml` | Mounts measured from the recording `test_1`, used only for its replay. |

## Verified on 5 November 2026 (Jetson AGX Orin, console `x6_aurelia` at `0ae4630`)

- **Live console** (`console_check`, and `console:=live vehicle:=bench lidar:=none` with the
  dashboard): D435i colour 14.6–15.0 Hz, stamps about 100 ms behind arrival on the host
  clock, intrinsics fx 603.8 / fy 603.2 at 640×480; D435i IMU 200 Hz; the detector saw the
  person in front of the camera. The MID-360 was not reachable (no interface on
  192.168.1.0/24) and MAVROS was not running, both reported as such.
- **Recording `test_1`** (7.8 s, outdoors, sensors near the pavement) through the full stack on
  domain 77: camera 15.2 Hz, TensorRT detector 15.8 Hz, range estimates 15.5 Hz, LiDAR
  10.1 Hz with **0 rejected clouds** and the sensor clock accepted (the first real MID-360
  data through `livox_adapter`), map 2 Hz, follower NO_TARGET (nobody in the recording).
  Replay timing lag under 1 ms; all nodes shut down cleanly.
- **Mounts from `test_1`**: camera 0.77° down, roll −0.70°, 0.163 m above the ground (12 depth
  frames agree to 0.08°, 7 mm rms). The D435i IMU said 2.71° / +2.12°: its accelerometer has
  no factory bias calibration (it reads 9.75 m/s² at rest), so the ground plane is used.
  **The MID-360 was upside down** (roll −179.5°, 0.115 m above the ground, 12 frames within
  0.29°).
- Tests: `test/test_console_integration.py` (MCAP reading incl. zstd, header restamping,
  presets, verdicts, solvers, ground planes, the replay node on a private domain, the real
  recording read-only) and the console cases in `test_shadow_launch.py`.

## Verified on 10 November 2026, with the MID-360 connected

The live sensor through the whole stack, standing still: `console:=live vehicle:=bench bench_z:=0.943`.
`console_check` and the dashboard panel report 10 Hz, about 108 ms behind arrival on the host clock and
about 20,000 points of which 8,400 are returns. It is upside down on the airframe too, and turned about
88 degrees; `vehicle_mounts.yaml` now says so. Details: `docs/verification-2026-11.md`, "Live sensor".

## Things to know

- **Humble and Jazzy.** Humble prints `sequence size exceeds remaining buffer` while
  discovering the console's Jazzy participants. It is harmless: data arrives (verified above).
  For the same reason node names in the console container show as unknown.
- **The console publishes `Twist` on its velocity setpoint topic** (its drive pad). Track Fly
  never publishes there; `console_check` flags it. Fly shadow tests in Loiter/PosHold/AltHold.
- **The console's mount editor is still empty**: `base_link -> realsense_link` and
  `base_link -> livox_frame` are identity. `console_link` reports it; Track Fly keeps using
  `vehicle_mounts.yaml`.
- **Ground-level recordings fill the map near the vehicle**: the obstacle slice is vehicle
  height ±0.5 m, so with the sensors 0.1–0.2 m above the pavement the ground is inside it.
  In flight at 1.7 m it is not.
- **Load.** On 5 November the Jetson ran `hybrid_nav`, a vLLM server and Gazebo runs at load
  10–13. Under that load the live detector got about 6 Hz of the console's 15 Hz. Check
  `uptime` before reading rates.

## Undoing this integration

Everything added is listed in `scripts/revert_console_integration.sh`, with the hash of the
version left on 5 November. The repository as it was before is in
`~/track_fly_ws/baseline/repo_2026-11-05_pre_console/`.

```bash
scripts/revert_console_integration.sh            # shows what would be restored or removed
scripts/revert_console_integration.sh --apply    # does it; files edited since are left alone
cd ~/track_fly_ws/native && colcon build --packages-select track_fly --symlink-install
```
