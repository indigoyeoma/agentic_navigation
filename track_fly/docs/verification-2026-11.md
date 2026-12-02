> **30 November 2026:** planning and following are now SUPER, on the drone and in Gazebo alike: [super.md](super.md).
> Anything here about the 2-D map, the viewpoint planner, `shadow_follow`, `gazebo_follow` or the `run_gazebo_jetson.sh` /
> `run_gazebo_shadow_drive.sh` scripts is history; that code was removed.

# Verification record, 4-6 November 2026

The 6 November work (people seen only in part, following and searching after
they leave the view, the "what the drone would do" display) is verified in
`docs/following-beyond-view.md`, section "Measured".

What was tested on the Jetson AGX Orin, against what, and with which result.
Every number here was measured on that machine (JetPack 6.2, 50 W mode, CPU
capped at 1.5 GHz). The machine was shared throughout with another heavy job
(a navigation stack at 600-700 % CPU and a vLLM server holding 12 GB), so
timings are under load, not best case.

## Summary

| Item | Status | Evidence |
| --- | --- | --- |
| Nothing can command the vehicle | Verified | static test over all sources and launch files; live graph audit |
| ArduPilot telemetry interface | Verified | ArduCopter 4.5.4 SITL flight; the real CubeOrange+ over USB, read-only |
| RealSense D435i interface | Verified on the device through the console's driver | live 15 Hz stream, latency below |
| Own RealSense driver node | Verified with recorded D435i frames and a USB webcam | the D435i itself was held by the console's driver |
| Livox MID-360 interface | Verified on the live sensor through the console's driver, standing still | 10 November; see below. Not yet: in motion, native driver |
| TensorRT detector | Verified | 7.9 / 11.8 ms p50 / p95; parity with ONNX Runtime CPU |
| Dashboard and operator selection | Verified | live camera; click-to-select in Gazebo |
| Shadow follower | Verified on bench and simulated sensors | |
| Closed-loop Gazebo following | Whole route in 6 of 12 runs; 2 of 4 with the final code | first-turn losses remain when the machine is heavily loaded |
| Whole stack in simulated flight | Verified in ArduPilot SITL with simulated camera and MID-360 (12 November) | "Simulated flight" below: tilt, yaw sweeps, following, two in-flight EKF jumps |
| LiDAR-inertial odometry (FAST-LIO2) | Verified in simulation against an exact truth and on the recorded real scan (12 November); not on the live sensor | "LiDAR-inertial odometry" below, `docs/lio.md` |
| Unit and integration tests | 1,838 passed, 2 skipped (12 November) | `python3 -m pytest` now also runs the repository-level `tests/` (script checks); plus the C++ rebase checker |

## No command path to the autopilot

- `src/track_fly/test/test_no_actuation.py` parses every module and launch
  file: no service or action clients, no publisher on a MAVROS topic, no
  MAVLink library, velocity-typed messages published only by the Gazebo-only
  follower (simulated rig) and the shadow follower (display topic), and a
  MAVROS plugin allow-list limited to telemetry plugins.
- Live audit, shadow stack running beside the lab console on ROS domain 0:
  the only topics Track Fly nodes published outside `/track_fly/*` were the
  standard `/rosout` and `/parameter_events`. TF is published on
  `/track_fly/tf` so it cannot mix with other stacks' trees.
- Telemetry-only MAVROS on the real CubeOrange+: the graph had no setpoint,
  RC-override, arming, takeoff, landing, parameter or mission interface. The
  one exception is MAVROS's own `/mavros/set_mode` service, which the
  `sys_status` plugin always offers; nothing in Track Fly calls it.

## ArduPilot

**SITL flight** (`scripts/verify_ardupilot_sitl.py`, ArduCopter 4.5.4 hexa,
`ardupilot_telemetry.launch.py` with the telemetry-only MAVROS): the copter was
armed, took off to 3 m, flew 9 m north and 9 m east in GUIDED and landed. The
adapter's `/track_fly/vehicle/odometry` was compared with the autopilot's own
`LOCAL_POSITION_NED` and `ATTITUDE` read on a second MAVLink port:

| Quantity | Result |
| --- | --- |
| Rate | 20.0 Hz (SR0_POSITION / SR0_EXTRA1 = 20) |
| Frames | `track_fly_world` -> `base_link` |
| Position error (ENU vs NED converted) | median 0.8 mm, p95 5.2 mm, max 10.7 mm |
| Yaw error | p95 0.0024 rad |
| Body-frame velocity error | median 0.004 m/s, p95 0.099 m/s (level-flight approximation in the check) |
| Stamp to receive | median 2.9 ms |
| Extent flown, adapter vs autopilot | north 9.367 / 9.368 m, east 9.034 / 9.035 m, up 3.058 / 3.058 m |
| Status | armed and disarmed, GUIDED and LAND reported; healthy throughout; no estimator reset |

**Real CubeOrange+** (USB, bench, no propellers, no battery, indoors): MAVROS
connected; the adapter reported mode LOITER, disarmed, battery present
(USB-powered, 0.0 V), GPS without fix, and "no local position received": the
EKF has no origin indoors without GPS, so ArduPilot sends no local position.
`/mavros/imu/data` arrived at 4 Hz, the autopilot's default stream rate, which
the adapter flags until `SR0_EXTRA1` is raised. The serial port was released
after each session.

## Simulated flight (12 November 2026)

Question: does the stack still work once the drone is flying, i.e. tilting,
yawing, moving, with ArduPilot's estimator doing what it does in flight? Nothing
was flown and the real autopilot was not touched. `scripts/sitl_flight/` (README
there) flies ArduCopter SITL like a person-following pilot and runs the stack
exactly as on the drone (`shadow.launch.py vehicle:=ardupilot`, Track Fly's
telemetry-only MAVROS) except for the sensor drivers. Camera images (D435i
calibration, 15 Hz, about 115 ms latency, real pedestrian photographs) and
MID-360 scans (lab-driver layout, per-point time, the measured upside-down
mount, each point cast from the sensor pose at its own time) are generated from
the simulator's TRUE pose, so the EKF's own error is in the loop. The pilot takes
off to 1.7 m, sweeps the heading +-34 degrees and strafes while the person
stands, then follows them around pillars for 85 s. The ground is 0.35 m below
the EKF's zero (SITL's 0.1 m landed height plus 0.25 m, as base_link's landed
height and barometer offset on the X6). Runs `~/track_fly_ws/runs/sf5..sf9`
with `.analysis.json` beside each; every run kept the simulator real-time
(no skipped frames except four camera frames in sf7).

Before (sf5: `lidar_deskew:=false lidar_ground:=false`, the earlier behaviour)
against the final code (sf6 and sf8, identical scenario):

| Measured against the truth | Before (sf5) | After (sf6 / sf8) |
| --- | --- | --- |
| Detection recall, target fully visible | 100 % | 100 % / 100 % |
| Range error, LiDAR in the box (p50 / p95) | 0.066 / 0.086 m | 0.065 / 0.089 m |
| Range error, LiDAR and feet fused (p50 / p95), bias | 0.35 / 0.47 m, -5.9 % | 0.10 / 0.17 m, -1.7 % (sf8: 0.11 / 0.18 m) |
| Floor height used by ranging, error | 0.29 m (fixed `ground_z_m` 0) | 0.000 m (LiDAR ground, 1,720 of 1,720 batches) |
| Tracker error while tracking (p50 / p95 / max) | 0.32 / 0.41 / 0.61 m | 0.11 / 0.23 / 0.43 m (sf8: 0.12 / 0.24 / 0.45 m) |
| Time tracking / predicted, identity swaps to the look-alike | 96.9 / 3.0 %, 0 | 96.6 / 3.3 %, 0 |
| LiDAR points from the pillar surface while yawing >= 0.4 rad/s (p50 / p95 / p99) | 0.036 / 0.28 / 0.56 m | 0.028 / 0.14 / 0.24 m |
| Same while still (p95; mostly the EKF's own 0.6 deg yaw error) | 0.11 m | 0.11 m |
| False obstacles in the follower's map during the heading sweeps | 4.6 % of occupied cells | 0.0 % / 0.1 % |
| Follower proposal closes the gap when the person is > 6.5 m away | 98.6 % | 100 % |
| Yaw proposal turns towards the person (off by > 10 deg) | 100 % | 100 % |
| Estimator resets reported in a normal flight (false alarms) | 0 | 0 |
| Camera capture to range estimate (p50) | 155 ms | 153 ms |

With a 13 m GPS glitch from 50 s to 85 s (sf7 and sf9): ArduPilot rejected the
glitched GPS, and about 10 s later its EKF switched lanes and jumped 13.0 m in one
step, both when the glitch started and when it ended. Both jumps were detected
(`kind: position`, 13.00 / 13.01 m); the LiDAR adapter dropped its pose history,
the tracker moved its belief by the jump, the follower held INHIBIT for 2 s, cleared
and rebuilt its map, moved its home with the frame and resumed following. In the
5 s after each jump the person stayed tracked (47-48 of 50 estimates; error p50
0.08-0.13 m, max 0.32 m). In sf7 one estimate was 13 m off: the tracker learned of
the reset from the 5 Hz vehicle status, up to 200 ms late. The adapter now publishes
the status as soon as it detects a reset, before the first pose in the new frame;
in sf9 the tracker moved its belief 5-49 ms after the jump and the worst tracking
error of the whole flight was 0.41 m.

Problems this found, and what changed:

- **LiDAR smear while turning.** One pose per 100 ms scan put returns up to
  0.56 m (p99) from the surface at the pilot's yaw rates. `livox_adapter` now
  moves each point with the pose at its own time (driver `timestamp`, 5 ms
  segments; it waits for the pose at the end of the scan, about 50 ms, and falls
  back to one pose if it never comes). `lidar_deskew:=false` restores the old way.
- **The ground is not at z = 0 of the autopilot frame.** Feet ranging and the
  LiDAR person shapes assumed it was; the follower's 1.7 m was measured from it
  too. The LiDAR adapter now measures the ground in every scan (lowest dense
  height band within 1-15 m, median of the last second; `/track_fly/lidar/ground`),
  ranging, tracker and follower use it while fresh (2 s), the dashboard shows the
  height above ground. On the real 10 November bench scan it puts the floor
  0.803 m below the MID-360 (0.835 m measured that day). `lidar_ground:=false`
  restores `ground_z_m`.
- **Yaw resets were not detected** (only position jumps were). A heading change
  the gyro does not explain (> 0.15 rad plus half the measured rate) is now a
  reset; the status carries the frame motion (`last_reset`).
- **Resets left the tracker in the old frame and re-centred the geofence.** The
  person belief, the people known not to be them, the search region and the
  follower's home now move with the frame; the LiDAR pose history is cleared.
- **Repository-level tests were not part of the default run** (`pyproject.toml`
  collected only the package tests); `tests/` now runs too, including a new check
  that only the two reviewed SITL tools speak MAVLink and only to 127.0.0.1.

Not covered by this simulation: real camera images in flight (motion blur,
exposure, vibration), a real MID-360's pattern and returns from grass, trees or
people, uneven ground, wind, the real airframe's tilt dynamics and an EKF yaw
reset end to end (its detection and handling are unit-tested; SITL produced
only position resets). The simulated sensors are perfectly calibrated, so the
camera and LiDAR mounts of the real X6 still need measuring (`field-test.md`).

Regression on the other paths after these changes: a Gazebo closed-loop run of the
shadow follower on the evasion course (`~/track_fly_ws/runs/g12a`) tracked 99.4 %
of the time, never lost the person, held a 5.18 m median gap and 0.35 m pillar
margin with 1.3 % HOLD, in line with the best earlier runs of the same code
generation (f5: 99.5 %). Live through the lab console (real D435i, bench pose, no
LiDAR, domain 0): detections 14.9 Hz, range estimates 14.6 Hz at 134 / 143 ms
(p50 / p95) after the camera stamp with the Molmo vLLM server sharing the GPU, no
Track Fly node publishing outside `/track_fly/*`, clean shutdown.

## LiDAR-inertial odometry (12 November 2026, afternoon)

FAST-LIO2 on the MID-360 and its IMU, added as an optional pose (`lio:=shadow`, `vehicle:=lio`). The
LiDAR was not powered, so nothing here used the live sensor. Everything, with every number and the
limits: `docs/lio.md`. In short:

| Checked | How | Result |
| --- | --- | --- |
| The simulation itself | `tests/test_lio_sim_world.py` | integrating the simulated IMU reproduces the motion (30 s: under 15 cm, 0.1 deg); every simulated return lies on a scene surface |
| The real sensor's data through the whole path | the 10 November scan and IMU replayed 40 s, standing still (`v1b`, `v1`) | 8,399 returns read, IMU in g handled, upside-down start levelled; pose holds within 0.3 cm (0.2 m voxels), 3.4 cm (0.5 m) |
| Accuracy in a room | simulated lab, 37 m with turns (`v2`) | 1.9 cm rms, 3.2 cm at most; heading 0.06 deg (p95) |
| Accuracy in flight | simulated field, 125 m at up to 3.4 m/s (`v3`) | 4.2 cm rms, 9.2 cm at most (0.07 % of the path); heading 0.14 deg (p95) |
| The pose as the stack uses it | `vehicle:=lio`: Track Fly's world-frame LiDAR points against the true surfaces | 1.3-1.6 cm median, 4-8 cm p95; 50 Hz, 6 ms behind the sensor |
| Beside the autopilot | `lio:=shadow` with a stand-in autopilot of known error (`v4`) | the reported difference matches the true one within 0.6 cm (p95) |
| Sensor clock not synchronised | `--unsynced` (`v5`) | same accuracy |
| More IMU noise | five times the bench level (`v6`) | 6.3 cm rms, 18.6 cm at most |
| Too little structure | twelve thin pillars (`v7`); open ground (`v8`) | pillars: 18 cm rms, used for 71 s then withheld; open ground: refused from the first second (it would have slid hundreds of metres) |
| No command path | `test_no_actuation.py`, `tests/test_fast_lio_patch.py` | the adapter publishes poses and status on Track Fly topics only; the FAST-LIO patch adds one status publisher |

Tests: 1,875 passed, 2 skipped. Not covered: the live MID-360 (its real scan pattern, real surfaces,
motor vibration), anything real in motion, and feeding the odometry to the autopilot (not built).

## RealSense D435i

**Through the lab console's `realsense2_camera`** (the D435i was held by it,
`camera:=external camera_ns:=/mavros/realsense`), shadow stack on ROS domain 0
for about 60 s, nobody in front of the camera:

| Stage | Rate | Camera stamp to here (p50 / p95 / max) |
| --- | --- | --- |
| Colour image received | 15.0 Hz | 102 / 105 / 116 ms |
| Person detections (TensorRT) | 14.5 Hz | 120 / 128 / 204 ms |
| Range estimates (flat ground) | 14.5 Hz | 121 / 129 / 138 ms |
| Tracker heartbeat | 10 Hz | |
| Proposed command | 20 Hz | |

About 100 ms elapse between the driver's stamp and the frame reaching any
subscriber; detection and ranging add about 18 ms. The detector discards
results older than 200 ms.

**Own driver node** (`camera_publisher`): recorded D435i frames replayed at
25 Hz with aligned depth; the NexiGo USB webcam at 15 Hz; on the D435i itself
the node reports "the camera is open in another program" and retries without
blocking.

## Livox MID-360

### Live sensor, 10 November 2026

The X6 was parked on the lab bench with the MID-360 on `eno1` (192.168.1.89 to
.189) and the lab console's driver running. MAVROS was connected, but ArduPilot
sends no local position indoors, so the stack used the fixed bench pose.
**Nothing here has seen the LiDAR moving.** The raw results and logs are in
`~/track_fly_ws/field/2026-11-10-live-lidar/`.

| Quantity | Measured |
| --- | --- |
| Scans through `livox_adapter` (shipped config) | 850 of 850 published, 0 rejected, 0 waiting for a pose |
| Rate | 10.0 Hz (9.6 Hz at a separate subscriber on the world cloud) |
| Processing | 1.8-2.1 ms per scan |
| Points per scan | about 20,000, of which about 8,400 are real returns; 2,150-2,300 remain after the range and airframe filters on the bench |
| Stamp | host clock; arrives 103-110 ms after the header, which is the time of the scan's first point; a scan lasts 100.4 ms |
| Map on the bench | about 3,100 free and 770 occupied cells |
| Floor in the world cloud (`bench_z` 0.943) | within about 5 cm of 0 |
| Live graph audit | no Track Fly node published outside `/track_fly/*`, `/rosout`, `/parameter_events` |

What the real sensor showed that the synthetic clouds could not:

- **It is mounted upside down and turned about 90 degrees**, while
  `vehicle_mounts.yaml` declared it upright and straight. That put the floor above
  the sensor and rotated every obstacle. `vehicle_mounts.yaml` now holds the
  measured LiDAR mount.
- About 58 % of the points in a scan are "no return" shots at exactly (0, 0, 0).
  They are now dropped whatever the minimum range is, and the status counts
  `returns` separately.
- The header stamp is the first point, so a pose taken at that stamp is
  half a scan early on average. Clouds now use the middle of the scan
  (`scan_midpoint_ns`). This is arithmetic from the measured stamps; it has not been
  checked with the vehicle moving.
- `config/mid360_config.json` held example addresses; it now matches the console's
  (`host` .89, MID-360 .189).

The measured LiDAR mount:

| | Value | How | Confidence |
| --- | --- | --- | --- |
| roll, pitch | -179.4, -0.55 deg | MID-360 IMU with the autopilot attitude removed | about 1 deg; assuming the bench is level instead gives -178.9, -0.16 deg |
| yaw | 88 deg | LiDAR points on near, low objects against the D435i depth | 85-89 deg here, 85-93 deg in `hybrid_nav`'s independent fit |
| x, y | 0.10, 0.0 m | same fit, relative to the camera's placeholder translation | x 0.05-0.10 m, y -0.05-0.10 m; trades off against yaw |
| z | -0.11 m | floor 0.835 m below the LiDAR, 0.89 m below the camera | about 2 cm, relative to the camera's placeholder translation |

Yaw needs care. Scoring against every surface, or against walls, gave a false
optimum near -55 deg: the floor does not depend on yaw, and a far wall can match a
different wall. Restricting the score to near, low objects and fixing the height
from the two floor measurements removed it, and overlaying the points on the camera
image confirmed it. Where the LiDAR and the depth camera see the same surface the
remaining bias was about 2 cm.

Still not verified:

- **Ranging a real person.** Real people were in view during one capture: the
  detector found 181 people boxes and LiDAR ranging returned a range for 96.
  The only independent check available was the foot ray, usable for one person (LiDAR
  4.9 m, foot ray 4.2 m, neither of them ground truth), because the others stood behind
  a table. The accuracy on people is unknown until someone walks in front of the
  drone with the depth camera recording.
- **Motion**: pose interpolation, the mid-scan stamp, distortion within a scan.
- **Airframe returns in flight**: on the bench they cannot be separated from the bench
  itself.
- **Free space outdoors**: upside down the view is -52..+7 degrees, so at 1.7 m most
  rays end on the ground. Only an outdoor flight can say how much of the follower's
  slice that observes.
- **The native driver (`lidar:=livox`)**: the console's driver owns the sensor.

### Before the sensor was connected (5 November)

No MID-360 was connected (the Jetson's Ethernet ports were down), so the
adapter was verified against the message the driver sends, not the sensor:

- The lab's driver fork (`CPSL_ROS_livox_ros_driver2`, `xfer_format 0`)
  publishes packed 26-byte points `x y z intensity tag line timestamp`; the
  parser tests use exactly that layout, and `bench_lidar` emits it.
- `bench_lidar` -> `livox_adapter`: 10 Hz, 20,000 points per frame, 5.7 ms per
  frame including the transform into the world frame; clouds whose pose has
  not arrived wait for it instead of using a stale one.
- Both clock cases are handled: a PTP-synchronised stamp is used as is; a stamp
  from the sensor's own clock is detected and replaced by arrival time.
- No native driver was installed here. The lab console image already contains
  Livox-SDK2 and `livox_ros_driver2`; use `console:=live` or `lidar:=external`
  with it.

## Detector

TensorRT FP16 engine built on this machine from YOLOv8n (640x640):
`detect()` on a 640x480 frame 7.9 / 11.8 ms p50 / p95 (quietest run) and
12.3 / 24.6 ms with the GPU at 99 % from other jobs. Through the latest-frame
worker: 15.0 and 30.0 results/s at 15 and 30 Hz input with no drops. Parity
with ONNX Runtime CPU at confidence 0.4 on 149 frames: same detection count on
every frame, worst IoU 0.987, worst confidence difference 0.007. Before this
work the detector ran on the CPU at 110-225 ms and every result was discarded
as stale.

## Transport

ROS 2 Humble's default Fast DDS transports lose megabyte-sized best-effort
messages on this machine under load: one VGA image does not fit the 512 kB
shared-memory segment, and UDP receive buffers are capped at 212 kB. Measured
with 922 kB images at 15 Hz: 39 % delivered native-to-native with the
defaults, 100 % (four runs) with `config/fastdds_local_large.xml`. In Gazebo
the camera stream arrived at 3 Hz of 13 Hz before the change and with no gaps
after it (987 consecutive frames).

## Gazebo

Runs h18-h29 below ran the simulator in a container (Gazebo Harmonic with a
ROS 2 Humble bridge built for arm64) and every Track Fly node natively. Since
runs h30-h33 everything is native and no container is used; see "Native
Gazebo" below.

- Perception: with the GPU detector and the transport profile, 963 range
  estimates from 987 frames in a 100 s run (before: 0 detections).
- Operator selection through the dashboard: clicking the person's box in the
  camera view selected them; the tracker reported `tracking` on 53 of the next
  54 heartbeats.
### Closed-loop following

Configuration: `scripts/run_gazebo_jetson.sh` (150 s, the spacious 25-pillar
course, person walking the 51 m inward spiral at up to 0.702 m/s, drone speed
cap 1.2 m/s, 5 m stand-off, RGB-only flat-ground ranging, TensorRT detector,
5 ms physics step). Distances and clearances come from the repository's own
audit (`scripts/audit_gazebo_evaluation.py`) on simulator truth, which the
follower never sees. "Load" is the machine's 1-minute load average when the
run started; another job (a navigation stack plus a vLLM server) shared the
Jetson throughout.

Before this work the drone did not move in any run (0 m in four runs: every
detection was stale and the follower latched a fault at start-up).

| Run | Code | Load | Person lost for good | Lost, then reacquired | Drone path | Gap median / min / max | Tracked or predicted | Closest pillar clearance |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| h18 | A | 5.3 | never | 1 | 66.9 m | 5.2 / 4.0 / 6.5 m | 100 % | 0.21 m |
| h19 | A | 19.0 | 67.8 s | 1 | 20.7 m | 6.8 / 1.9 / 12.6 m | 37 % | 0.48 m |
| h20 | A | 6.4 | never | 0 | 61.4 m | 5.2 / 4.4 / 6.6 m | 100 % | 0.47 m |
| h21 | A | 12.3 | never | 1 | 56.9 m | 5.2 / 4.4 / 6.6 m | 100 % | 0.44 m |
| h22 | A | 13.1 | 58.9 s | 0 | 22.5 m | 6.7 / 2.5 / 12.8 m | 34 % | 0.54 m |
| h23 | B | 3.4 | never (drone stuck) | 2 | 6.4 m | 6.4 / 2.3 / 11.2 m | 95 % | 1.09 m |
| h24 | B | 12.9 | never | 0 | 57.3 m | 5.2 / 3.8 / 6.8 m | 100 % | 0.27 m |
| h25 | B | 16.2 | 134.7 s | 1 | 51.6 m | 5.1 / 0.8 / 6.3 m | 81 % | 0.27 m |
| h26 | C | 7.2 | never | 0 | 56.1 m | 5.3 / 3.9 / 6.4 m | 100 % | 0.31 m |
| h27 | C | 16.5 | never | 1 | 60.1 m | 5.2 / 4.3 / 6.6 m | 100 % | 0.23 m |
| h28 | C | 24.2 | 38.5 s | 0 | 14.0 m | 6.3 / 3.8 / 12.0 m | 20 % | 0.81 m |
| h29 | C | 13.3 | 39.1 s | 0 | 15.2 m | 6.2 / 2.8 / 12.2 m | 21 % | 1.09 m |

Code A: all gate, tracker, detector and CPU fixes, planner in a child process.
B: A plus the person kept out of SUPER's map. C: B plus the SUPER rebase-start
recovery (the final code). Pillar clearance is between the drone's 0.55 m
collision envelope and the pillar surface; it was positive in every run. The
audit refused h27 because of one duplicated tracker heartbeat at 8.3 s, before
the selection (two timer callbacks within one 5 ms simulation step); h27 was
audited on a copy with that heartbeat removed.

What the successful runs show (h18, h20, h21, h24, h26, h27): the drone
follows the whole spiral, holds 5.2 m median from the person (never closer than
3.8 m, never farther than 6.8 m), bridges pillar occlusions with prediction,
and reacquires the same person after a full loss without a restart (h18: lost
at 90.5 s, tracking again at 90.8 s). `docs/recordings/gazebo_jetson_full_route.mp4`
is h18 (drone camera and overview side by side); its manifest, audit and
summary are in `docs/recordings/gazebo_jetson_full_route_h18/`.

Why the others failed:

- **h22, h23: fixed since.** The person's own LiDAR returns stayed in SUPER's
  3-D map along their path. Once the drone hovered above that path, voxels
  inside ROG-Map's 0.5 m raycast blind zone could never be cleared, and SUPER
  could not plan from the drone's position until the person was lost. Fixed by
  keeping the followed person out of SUPER's map (code B) and by starting from
  the nearest usable cell within 0.6 m (code C). Neither failure recurred in
  the eight runs after those fixes.
- **h19, h28, h29: still open.** At the route's first turn the drone lagged in
  planning and SUPER holds while a pillar cut the line of sight, 2-4 s before
  the loss. These runs started under the heaviest outside load (load 19, 24 and
  13-15; h28 and h29 had planning times of 100-120 ms median and up to
  300 ms in the last six seconds). With less contention the same turn was
  passed. A drone in flight would not share its computer with a second
  navigation stack, but the margin is thin.
- **h25:** the person was lost behind a pillar near the end of the route; the
  drone then held position near the spiral's centre, and the scripted person
  walked to within 0.8 m of it. The gate cannot retreat from a person it no
  longer tracks; the simulated person has no collision and ignores the drone.

### Native Gazebo (no container)

On 5 November the container was removed at the user's request. Gazebo
Harmonic 8.15 is now installed from the OSRF apt repository, the ROS 2 bridge
(`ros_gz`, Humble branch, commit 856e319) is compiled in the native workspace
(5 min 48 s), and `scripts/run_gazebo_jetson.sh` compiles the ray relay and the
actor pose plugin on first use. The camera renders on the Orin GPU through
EGL (`NVIDIA Tegra Orin (nvgpu)` in Gazebo's renderer log). Gazebo's server
used 0.6 of a core and the bridge under 0.1 during the runs below. A run now
takes about 3 minutes from start to finish, against about 6 with the container.

Same configuration and code as C above, plus the operator change below.

| Run | Load | Person lost for good | Lost, then reacquired | Drone path | Gap median / min / max | Tracked or predicted | Closest pillar clearance |
| --- | --- | --- | --- | --- | --- | --- | --- |
| h30 | 2.0 | not selected (see below) | - | 0 m | - | - | - |
| h31 | 4.1, rising to 8 | 82.9 s | 0 | 28.6 m | 5.7 / 1.0 / 10.9 m | 53 % | 0.55 m |
| h32 | 5.6 (7.7 median) | never | 0 | 61.0 m | 5.2 / 4.4 / 5.9 m | 100 % | 0.25 m |
| h33 | 8.8 (10.2 median) | never | 0 | 65.7 m | 5.2 / 4.1 / 5.8 m | 100 % | 0.39 m |

- **h30:** natively the simulation starts about 5 s sooner, and the scripted
  operator clicked at 3.1 s, before the tracker had received that batch of
  detections. The tracker rejected the click ("selection must identify an
  item in the latest batch") and the script never clicked again. The scripted
  operator (`scripts/record_gazebo_perception.py`) now clicks again when no
  target has appeared 1 s after an unconfirmed click, and stops retrying once
  the tracker has reported a target. In h32 the first click was rejected and
  the second accepted 1.4 s later.
- **h31** is the open first-turn failure: from 52 s SUPER's trajectory
  optimisation kept failing and the required visibility snapshot was stale,
  so the drone held at (15.2, -1.5) while the person walked on. The person was
  lost at 82.9 s. The other project on this Jetson started during the run.
  The 1.0 m gap came at 111 s, 28 s after the loss: the scripted person walked
  past the held drone, as in h25.

| Problem | Measurement | Fix |
| --- | --- | --- |
| numpy's OpenBLAS starts a busy-waiting thread per core in every node | tracker replay: 507 % CPU with 12 threads, 100 % with 1, same wall time | `OPENBLAS_NUM_THREADS=1` in the runner and launch files |
| Gazebo's `/clock` at the 1 ms physics step | about 1,000 Python callbacks per second in every simulated-time node | 5 ms physics step (200 Hz); the rig has no dynamics |
| Viewpoint planner sharing the interpreter lock with mapping and the watchdog | same scene: 2-60 ms offline, 300-800 ms live; plans expired and map updates timed out | planner in a child process: live planning p90 88-178 ms -> 24 ms, maximum 530-790 ms -> 153 ms |
| Pure-Python 2-D map and planner | scan update 185 ms -> 11 ms; planning behind a pillar 645 ms -> 90 ms (p95) | vectorised, outputs identical to the original code on randomized tests |
