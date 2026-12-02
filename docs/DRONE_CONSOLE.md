# hybrid_nav and the drone console

The lab's drone console (`~/console`, docker `console-console-1`) runs **on this Jetson** (ROS 2 Jazzy, host
network, ROS domain 0, namespace `/mavros`) and owns the drone's hardware. hybrid_nav only reads from it:
nothing here writes to `~/console`, calls its services, or publishes on its topics.

| The console owns | Topic(s) | hybrid_nav uses it for |
|---|---|---|
| the CubeOrange+ on this Jetson's USB, through **its** MAVROS ("Start MAVROS" on http://127.0.0.1:8080/) | `/mavros/state`, `/mavros/local_position/pose`, ... | poses and vehicle state (`--link mavros`) |
| the RealSense D435i | `/mavros/realsense/color/...`, `aligned_depth_to_color/...`, `imu` | the camera (`--source ros`) |
| the Livox MID-360 | `/mavros/livox/lidar`, `/mavros/livox/imu` | **new:** the 3D map (`--lidar`); its IMU verifies the mount |
| its recorder | `~/console/data/bags/<name>` (MCAP) | **new:** offline runs (`--source console_bag`) |

## What this changes for hybrid_nav

**The flight controller is not on a NUC.** On the X6 the CubeOrange+ is plugged into this Jetson
(`/dev/serial/by-id/usb-CubePilot_CubeOrange+_…`) and the console's MAVROS opens it. When MAVROS is not started
from the console page, no `/mavros/*` topic has a publisher, which is what the 2026-11-05 ~12:20 check saw.
The console's MAVROS loads only the plugins in its allowlist
(`components/CPSL_ROS2_ArduPilot/src/aurelia_x6_mavlink/config/mavros_params.yaml`):

* **no `setpoint_position`, but `setpoint_velocity`**: nothing subscribes to `/mavros/setpoint_position/local`. Since
  14 November 2026 agentic_nav's live link finds that and sends **velocities** on
  `/mavros/setpoint_velocity/cmd_vel_unstamped`, the topic the console's own velocity pad uses (README, "Live
  commanding"; verified in docs/RESULTS.md section 8). Before that, live setpoints would have reached nobody.
* **no `gps_status`**: `/mavros/gpsstatus/gps1/raw` is never published, so the satellite count is unknown; the
  GPS check falls back to the NavSatFix status.
* the console publishes **velocity setpoints** itself (its drive pad, `/mavros/setpoint_velocity/cmd_vel_unstamped`).
  In GUIDED that can move the drone too, and its "forward" goes **east** whatever the heading (MAVROS reads the
  message in its LOCAL_NED world frame; tested with the console's own node in SITL). agentic_nav stops commanding for
  good when it sees the pad's messages; never use the pad while agentic_nav is live.

hybrid_nav now checks all of this from the live ROS graph and the process list (`hybrid_nav/drone_console.py`),
so a changed console configuration shows up by itself. The rows appear in the console's **Preflight** card, in
`scripts/preflight.py`, and in a "drone console" pill in the header.

**Depth "smoothing" (TODO 10) is not a filter.** The console's RealSense launch enables no post-processing
filter (no spatial, temporal, hole-filling or decimation; read from
`components/CPSL_ROS2_Sensors/src/cpsl_ros2_sensors_bringup/launch/console_generated_bringup.launch.py`). Its
aligned depth is blocky because the depth camera (fx 391) is resampled onto the colour camera (fx 604): each depth
pixel covers ~1.5 colour pixels.

## Commands

```bash
# what the console provides right now, as hybrid_nav would receive it (read-only, ~6 s)
bash scripts/ros_env.sh venv/bin/python scripts/check_drone_console.py           # --lidar: the MID-360 is required too

# the stack with the MID-360 in the map (shadow, as always); the defaults are the X6's measured mount
bash flight_test.sh --lidar
bash start_nav.sh --source ros --lidar                                             # bench

# measure the LiDAR mount: drone standing still and level on open ground
bash scripts/ros_env.sh venv/bin/python scripts/calibrate_lidar.py --base-height-m <body origin height>   # roll, pitch, height
bash scripts/ros_env.sh venv/bin/python scripts/calibrate_lidar_camera.py                                 # yaw, against the depth camera

# a console recording through the whole stack (no ROS needed)
venv/bin/python scripts/run_nav.py --source console_bag --bag ~/console/data/bags/test_1 --lidar \
    --config config/console_test_1.yaml --no-vlm --port 8095
```

## The MID-360 in the map (`--lidar`, `hybrid_nav/lidar.py`)

LiDAR rays go into the same log-odds voxel map as the depth camera (`VoxelMap.integrate`), posed at mid-scan from
the pose history, at `lidar.integrate_hz` (5 Hz), thinned to `lidar.max_points` (8000) and cut at
`lidar.max_range_m` (20 m, farther returns become free-space rays). The flight-band projection, the costmap, A\*
and the safety filter are unchanged, and ground returns stay out of the band as the camera's do.

**Mount.** `lidar.mount_xyz` and `lidar.mount_{roll,pitch,yaw}_deg` (Rz Ry Rx on `livox_frame`; upside down =
roll 180). The defaults are the X6's, measured on the bench on 2026-11-10 (below): the MID-360 hangs upside down and
turned about 90 deg. `scripts/calibrate_lidar.py` measures roll, pitch and the height above the ground;
`scripts/calibrate_lidar_camera.py` measures yaw against the depth camera; the horizontal offset needs a tape.

**Mount guard.** A wrong mount would put the ground overhead or tilt every obstacle. LiDAR rays are not integrated
until the mount is verified (`lidar.require_level_ground`), and a clearly wrong mount turns integration off again. The
Preflight card shows why ("LiDAR mount"). The MID-360's IMU decides whenever it is steady (`lidar.gravity_tol_deg`, 15
deg); while the drone accelerates or turns the last verdict is kept. Without an IMU (a recording that has none) the
ground plane decides (`lidar.ground_tol_deg`, 8 deg), and the ground is the lowest surface with nothing below it.
Neither can check yaw.

The defaults live in `hybrid_nav/config.py` (`LidarCfg`), not in `config/default.yaml`, because a running stack
that re-reads its YAML must never meet a new key.

## Console recordings (`--source console_bag`, `hybrid_nav/console_bag.py`)

ROS 2 Humble cannot open the console's recordings (MCAP, metadata version 9). `console_bag.py` reads them directly
and decodes the needed messages from their CDR bytes, in the venv, read only. Colour (raw or compressed), depth
(aligned if recorded, otherwise aligned here from `depth/image_rect_raw`, numba, ~18 ms per frame), MAVROS poses
when recorded (else the bench pose), and the LiDAR. Recorded times are moved onto the wall clock, and camera frames
are dropped when the stack falls behind, as with a live camera. The depth-alignment calibration (D435i intrinsics
and factory extrinsics) is in `config/drone_console/`, captured with `check_drone_console.py --save-calibration`.

## Measured on 2026-11-10, with the MID-360 connected (X6 parked on the lab bench)

Everything below is the live sensor (`eno1` 192.168.1.89 to the MID-360 at .189, 100 Mb/s). MAVROS was not started,
so the pose was the fixed bench pose: **nothing here has seen the LiDAR moving.**

* **Stream**: the 26-byte Livox layout `parse_cloud` expects, 19,776-20,256 points per scan. About 58% of them are
  no-return shots at exactly (0, 0, 0), so a scan on the bench has about 8,400 real returns (the console now counts
  those). The header stamp is on the host clock and marks the start of the scan: arrival minus stamp is 0.103-0.108 s,
  and the scan lasts 99.5 ms. The IMU runs at 200 Hz in g (|a| = 1.002 g at rest).
* **Transport**: 296 of 300 scans arrived in 30 s with the 208 KB socket buffers (4 lost), 9-10 Hz in the stack, 0
  rejected.
* **Mount**:

  | | value | how | confidence |
  |---|---|---|---|
  | roll, pitch | -178.9, -0.08 deg (upside down) | the LiDAR's IMU; floor plane agrees within 0.43 deg | assumes the bench is level |
  | yaw | 90 deg (sideways) | LiDAR against the depth camera: 3% of points match at yaw 0, 61% at 90 | range 85-93 deg |
  | x, y | 0.10, -0.10 m | same | about +-0.1 m, relative to `camera.mount_xyz` (itself a guess) |
  | z | -0.04 m | same | about +-0.05 m |

  The LiDAR is 0.84 m above the lab floor and 0.11 m above the bench it stands on. From this spot the camera and the
  LiDAR mostly share floor, which leaves yaw and sideways offset trading off against each other: see the ranges.
* **The bug this found.** On real clouds the old ground guard passed the wrong mount (roll 0, the old default) on
  113 of 113 scans, and the stack integrated the LiDAR with "LiDAR mount OK": a horizontal slice through the walls looks
  like level ground. With the right mount it failed on 10 of 113. Synthetic clouds cannot show this; `tests/data/` now
  holds real scans. With the IMU the verdicts are right on every sample (wrong way up 50/50 fail, measured mount 50/50 ok,
  20 deg off 50/50 fail). Without it (lowest-surface rule, 200-inlier minimum) a real floor is found and the wrong way up
  is not accepted; the outdoor recording `test_1` still gives right 77/77, wrong 0/77.
* **Rate**: real scans are 99.98 ms apart, which made the 5 Hz gate take every third scan (3.9 Hz measured). Fixed: 5.0 Hz,
  about 11-16 ms per cloud with YOLO running.

## Measured on 2026-11-05

* **Live console**: camera 15.0/15.0 Hz (compressed colour/depth); RealSense and Livox drivers running; MAVROS not
  started; CubeOrange+ on USB; console drive-pad publisher present; MID-360 unreachable (no interface on
  192.168.1.0/24, the console expects host 192.168.1.89 and the LiDAR at .189). `run_nav.py --source ros --lidar`
  showed these rows in the Preflight card and held LiDAR integration with the reason.
* **Recording `test_1`** (7.8 s outdoors, sensors 0.1–0.2 m above pavement): the MID-360 lay **upside down**
  (`calibrate_lidar.py`: roll −179.5°, pitch −0.3°, 0.116 m above the ground, 12/12 clouds within 0.24°); the guard
  accepted the measured mount (ground level within 0.1°). Over 20 s, same recording:

  | | camera only | camera + MID-360 |
  |---|---|---|
  | map area observed | 35 m² | **577 m²** |
  | obstacles in the flight band | 0 m² (the walls are beyond 8 m) | 24.5 m² (both walls, the gate) |
  | observed out to | 8.9 m | 19.2 m |
  | directions covered | 70° | 330° |

  LiDAR integration: 35 ms per 8000-ray cloud at 5 Hz, at the lowest CPU priority on a loaded Jetson.
* **Transport**: 0.5 MB clouds at 10 Hz over UDP-only DDS (like the console container's) with this host's 208 KB
  socket buffers arrived complete: 244 clouds, 10.1 Hz, none lost (raw 0.9 MB images at 15 Hz do not survive).
* **Tests**: `tests/test_drone_console.py` and `tests/test_ros_drone_console.py` (isolated domain), in
  `scripts/run_tests.sh`.

## Undo

The sources as they were before this work are in `~/drone_vla_baseline/hybrid_nav_2026-11-05_pre_console/`.
`bash scripts/revert_drone_console.sh` shows what it would restore or remove; `--apply` does it, leaving alone any
file edited since.
