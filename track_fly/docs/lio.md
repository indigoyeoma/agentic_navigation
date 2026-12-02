# LiDAR-inertial odometry (FAST-LIO2)

Added on 12 November 2026. The MID-360 was not powered that day, so everything below was verified
in simulation and on the recorded sensor data; what the live sensor still has to show is listed under
"When the LiDAR is on".

## What it is for

Until now the only vehicle pose was the autopilot's (GPS, compass, barometer, through MAVROS): no
position indoors, metres of wander near buildings, a jump whenever the EKF resets. FAST-LIO2
estimates the motion of the MID-360 from its own points and its own IMU and needs none of those.
Two ways to run it:

```bash
# Beside the autopilot pose, which the stack keeps using. The dashboard shows how far the two are apart.
ros2 launch track_fly shadow.launch.py console:=live lio:=shadow

# As the vehicle pose: no GPS, no autopilot position needed (indoors, or a hand-carried test).
ros2 launch track_fly shadow.launch.py console:=live vehicle:=lio lio_voxel_m:=0.2
```

**Keep the vehicle still for the first two seconds after the launch**: FAST-LIO takes gravity, the
gyro bias and the accelerometer scale from the first samples.

Nothing changes when neither argument is given, and nothing here can command the vehicle
(`test_no_actuation.py` covers the new node and the way FAST-LIO is started).

| Argument | Meaning |
| --- | --- |
| `lio:=shadow` | FAST-LIO2 runs beside the vehicle pose (autopilot or bench); nothing consumes it. Its frame is placed once on the autopilot's pose, and the dashboard's "LiDAR odometry" panel shows the difference since |
| `vehicle:=lio` | FAST-LIO2 is the vehicle pose: `/track_fly/vehicle/odometry`, the vehicle status and the TF come from it. Needs a real LiDAR (`lidar:=livox` or `external`) |
| `lio_start:=x,y,z,yaw_deg` | where `base_link` is when FAST-LIO starts, for `vehicle:=lio` (default `0,0,0,0`: the start is the origin, x points where the vehicle faces). Also used with `lio:=shadow` when no autopilot pose arrives within 3 s |
| `lio_voxel_m` | voxel size of FAST-LIO's scan and map thinning. `0.5` (default) is its outdoor setting; use `0.2` in a room (see the measurements) |
| `lio_imu_topic`, `lio_config` | the IMU topic (default: the LiDAR topic with `/lidar` replaced by `/imu`) and the parameter file (default `config/fast_lio_mid360.yaml`) |

## Why FAST-LIO2 and not FAST-LIVO2

The repository's name suggests FAST-LIVO, which adds the camera to the estimator. It is the wrong
tool for this airframe:

* FAST-LIVO2 is built around a global-shutter camera triggered together with the LiDAR by hardware
  (the authors' rig: a Livox Avia and an industrial camera synchronised by a microcontroller). Its
  authors say a measured time offset can stand in for the trigger; nobody has shown that with this
  camera. The D435i's colour sensor is a rolling shutter with no trigger line to the MID-360, and its
  images reach Track Fly 100-150 ms after capture through the console's driver.
* The one public attempt at FAST-LIVO2 with a MID-360 and a D435i (October 2026) describes itself as
  unvalidated, with 25 cm of height fluctuation standing still.
* It is ROS 1 only; the stack is ROS 2 Humble.
* The published MID-360 flight stacks read for this decision localise with FAST-LIO2-class
  LiDAR-inertial odometry, without the camera: SUPER, HKU's slope-inspection flights, DynIPC,
  Eva-Tracker, USS-Nav, fr-lio.

FAST-LIO2 has an official ROS 2 branch and a MID-360 configuration. The camera stays what it is
good at here: detection and identity.

## What was added

| Piece | Where |
| --- | --- |
| FAST-LIO2, pinned commit `cc3c9e8` of the `ROS2` branch, with one patch | `~/track_fly_ws/native/src/FAST_LIO`; patch `patches/fast-lio-cc3c9e8-track-fly.patch`; build: `docs/jetson-setup.md`, step 3b |
| Its parameters for this sensor | `src/track_fly/config/fast_lio_mid360.yaml` |
| `lio_adapter`: FAST-LIO's answer as the stack's pose | `track_fly/ros_lio.py` (node), `track_fly/lio_odometry.py` (the mathematics, no ROS) |
| Launch arguments, dashboard panel | `launch/shadow.launch.py`, `track_fly/dashboard_page.py` |
| Tests | `test/test_lio_odometry.py`, `test/test_shadow_launch.py`, `test/test_no_actuation.py`, `tests/test_fast_lio_patch.py`, `tests/test_lio_sim_world.py` |
| Simulation against an exact truth | `scripts/lio_sim/` (README there) |

### The patch to FAST-LIO

It changes how data gets in and out, not the estimator (`tests/test_fast_lio_patch.py` pins that the
IMU processing, the filter and the map are untouched):

1. **The driver's point format, with its real point times.** The lab's driver publishes
   PointCloud2 (`xfer_format 0`): 26-byte points with a per-point `timestamp`. Upstream offers two
   inputs: Livox's own message type (which needs `livox_ros_driver2` and the Livox SDK installed on
   the host; they are only in the console's container) or a PointCloud2 handler for the MID-360 that
   ignores the timestamps and guesses each point's time from its azimuth, as if the sensor swept a
   circle. A MID-360 does not. The new input (`preprocess.lidar_type: 5`) reads the fields by their
   offsets, uses the sensor's times, sorts the points (the driver does not send them in time order)
   and drops the "no return" shots the driver sends as (0, 0, 0): 58 % of a real scan.
2. **No dependency on packages this Jetson does not have**: `pcl_ros` was required but unused;
   `livox_ros_driver2` is now optional.
3. **The IMU queue**: 10 samples deep upstream, which a 200 Hz IMU overflows whenever one scan takes
   longer than 50 ms. Now 400 (2 s).
4. **Outputs the adapter needs**: one JSON line per scan (`/lio_status`: pose, velocity, the gravity
   estimate, biases, how many points matched, how many of them constrain the position along its
   weakest direction, time per scan), the velocity in the odometry message, the pose covariance
   published with its own scan (it lagged by one), TF switchable off.
5. **Multi-threaded matching on ARM**: upstream enables its three-thread nearest-neighbour search
   on x86 only. On this Jetson it cuts the time per scan from 45 to 25 ms (outdoor scene).
6. Housekeeping: a debug file that grew without bound in the source tree is written only on request;
   a 20-hour array overrun in the timing log is closed.

FAST-LIO is GPL-2.0. It runs as its own process and talks to Track Fly over ROS topics; no Track
Fly code links against it.

### What the adapter does

FAST-LIO reports where the MID-360's IMU is, in a frame it fixes when it starts. Between that and
`track_fly_world -> base_link`:

* **The frame.** FAST-LIO's world is the IMU's frame at start-up: upside down for this mount, and
  ignorant of north. The adapter levels it with the filter's gravity estimate and places it once: on
  the autopilot's pose (`lio:=shadow`) or at `lio_start` (`vehicle:=lio`). The anchor's position and
  heading never change afterwards, so the pose is continuous through GPS glitches and EKF resets.
* **Levelling follows the filter.** Standing still, an accelerometer bias cannot be told from a
  tilt, so the first "up" is off by the bias (about half a degree in the simulations; the real
  sensor's is not measured yet). FAST-LIO separates the two once the vehicle moves, and the adapter
  turns the frame towards the better estimate at no more than 0.2 degree per second, about the anchor
  point. Without this the height error grew by about 1 cm per metre flown from the start.
* **The body.** The mount in `vehicle_mounts.yaml` and the IMU's place inside the sensor (11, 23,
  -44 mm in the LiDAR frame) carry the pose to `base_link`, lever arm included in the velocity.
* **Rate and delay.** FAST-LIO answers once per scan, 30-60 ms after the scan ended. The adapter
  carries the newest answer forward with the gyro and the estimated velocity to each IMU sample and
  publishes at 50 Hz, a few milliseconds behind the sensor.
* **The clock.** Stamps in the host clock (the lab driver's) are used as they are; a sensor that
  counts from its own power-up gets the offset of its least-delayed message.
* **Health** (`/track_fly/lio/status`, the dashboard panel, and the vehicle status when it is the
  pose): no answers or stale ones, a low rate, too few matched points for several scans (a scene the
  LiDAR cannot localise in), a large residual, an implausible speed, a gravity estimate that has
  moved by degrees. An unhealthy LiDAR odometry stops being published as the vehicle pose, and the
  follower holds (INHIBIT) as for a stale autopilot pose.
* **Against the autopilot** (`lio:=shadow`): level, vertical and heading difference, the largest of
  each, the distance flown. When the autopilot's estimator resets, the difference just before is
  recorded as the size of the jump (which the LiDAR odometry did not make) and the comparison starts
  again.

Topics: `/track_fly/lio/odometry` (`track_fly_world -> base_link`, 50 Hz), `/track_fly/lio/status`,
and FAST-LIO's own under `/track_fly/lio/fast_lio/`.

## Measured (12 November 2026)

No flight, no live sensor. `scripts/lio_sim/` plays a simulated MID-360 (points and IMU in the lab
driver's formats, the measured upside-down mount, IMU bias and noise at the level of the real
sensor on the bench) into the real shadow stack and measures every published pose against the
analytic trajectory the sensors were generated from; `tests/test_lio_sim_world.py` checks the
simulation against itself first. Runs `~/track_fly_ws/runs/lio/v1..v9`, each with `.analysis.json`.
Errors are after registering the first second of poses to the truth (one heading offset, one shift),
as odometry is judged by its drift. With `vehicle:=lio` and the true start pose that registration was
under 0.03 degree and 3 mm in the lab and field runs (9 mm in the lab at 0.5 m voxels, 8 mm with five
times the IMU noise, 0.4 degree and 2 cm in the pillar run).

| Run (`vehicle:=lio` unless noted) | Position error rms / p95 / max | Heading p95 | Height p95 | Track Fly's world-frame LiDAR points from the true surfaces, p50 / p95 | FAST-LIO per scan, p50 / p95 |
| --- | --- | --- | --- | --- | --- |
| **The real recorded scan and IMU** (X6 on the bench, replayed 40 s), `lio_voxel_m:=0.2` | 0.2 / 0.3 / 0.3 cm | 0.01 deg | 0.1 cm | (room unknown) | 4 / 5 ms |
| The same at the default 0.5 m | 0.8 / 1.4 / 3.4 cm | 0.13 deg | 1.1 cm | (room unknown) | 2 / 3 ms |
| **Lab**: 37 m carried around a 12 x 9 m room, turns to 1.2 rad/s, `lio_voxel_m:=0.2` | 1.9 / 2.7 / 3.2 cm | 0.06 deg | 2.5 cm | 1.6 / 4.0 cm | 28 / 35 ms |
| Lab at the default 0.5 m | 4.5 / 5.4 / 6.3 cm | 0.16 deg | 4.1 cm | 3.2 / 6.0 cm | 10 / 13 ms |
| **Field**: 125 m at 1.7-3 m and up to 3.4 m/s over a field with a building, containers, cars, trees | 4.2 / 8.3 / 9.2 cm (0.07 % of the path) | 0.14 deg | 7.3 cm | 1.3 / 7.6 cm | 25 / 32 ms |
| Field, sensor clock not synchronised to the host | 4.2 / 8.3 / 9.2 cm | 0.14 deg | 7.3 cm | 1.3 / 7.6 cm | 23 / 32 ms |
| Field, IMU noise five times the bench level | 6.3 / 15.1 / 18.6 cm | 0.21 deg | 14.8 cm | 1.9 / 15.1 cm | 25 / 33 ms |
| Field, `lio:=shadow` beside a stand-in autopilot (pose wandering up to 0.7 m and 3 deg) | 4.2 / 8.3 / 9.3 cm | 0.15 deg | 7.3 cm | 18 / 32 cm: built with the stand-in autopilot's pose, not the LIO's | 24 / 32 ms |
| **Twelve thin pillars** on flat ground, nothing else | 18 / 27 / 32 cm | 0.84 deg | 5.3 cm | 2.0 / 7.9 cm | 26 / 33 ms |
| **Open flat ground**, nothing on it | hundreds of metres (it slides) | - | - | - | 26 / 34 ms |

In every run FAST-LIO answered all scans but the first three (which initialise it), the pose was
published at 50 Hz without a gap over 20 ms, and it reached the recorder 6 ms (p50) and 8 ms (p95)
after its own stamp. FAST-LIO's own answers arrive 21-48 ms after the moment they describe; the
adapter's propagation hides that.

What the runs show beyond the table:

* **The comparison with the autopilot is right.** In the shadow run the adapter anchored on the
  stand-in autopilot (its 2 degrees of heading error included) and the difference it reported, up to
  1.76 m level, matched the true difference between the two poses within 0.6 cm (p95; 1.2 cm at most).
* **An autopilot-grade pose error costs the map more than the LIO's.** The same world cloud, built
  with the stand-in autopilot's pose instead of the LIO's: 18 cm median from the true surfaces
  instead of 1.3 cm. (That says how good the stand-in was made, 0.7 m and 3 degrees, not how good
  the real EKF is.)
* **Open ground is refused.** Matched-point counts and residuals look perfect on a plane while the
  position slides away, so the patched FAST-LIO reports how many matched points constrain its
  weakest direction (the smallest eigenvalue of the sum of n n^T over their plane normals): 0-1 over
  open ground, 2-16 with twelve thin pillars, 26 or more in the field scene, 80 or more in the
  simulated room; the real bench scan gives 75 at 0.2 m voxels and only 10-13 at 0.5 m (a warning).
  Under 3 for half a second the pose is not usable: `vehicle:=lio` never published a vehicle pose in
  the open-ground run (the follower holds, as with a stale autopilot pose). In the pillar run it
  published for the first 71 s (within 0.20 m) and then withheld the pose. It is trusted again only
  after a full second at 20 or more, and that return is announced as an estimator reset, because the
  position slid by an unknown amount in between.
* **Levelling.** The first "up" was 0.5-0.9 degree off in every run (the simulated accelerometer
  bias, 4-8 mg) and 0.02-0.12 degree after 40 s of motion. With the frame frozen at the anchor the
  lab's position error was 2.6 cm rms and its height error 4.2 cm (p95); following the filter it is
  1.9 cm and 2.5 cm.
* **Voxel size.** FAST-LIO thins scans and map to `lio_voxel_m`. Its 0.5 m suits ranges of tens of
  metres; in a room the estimate picks up a few centimetres and half a degree in the first seconds
  and keeps them. FAST-LIO alone, same data:

  | Scene | 0.5 m | 0.3 m | 0.2 m |
  | --- | --- | --- | --- |
  | Lab, position error rms | 8.0 cm | 6.8 cm | 2.2 cm |
  | Lab, time per scan (one thread / three) | 14 ms / 10 ms | 28 ms / - | 45 ms / 28 ms |
  | Field, position error rms | 4.0 cm | 2.2 cm | 2.5 cm |
  | Field, time per scan (one thread / three) | 45 ms / 25 ms | 63 ms / 37 ms | 76 ms / - |

  (FAST-LIO's raw error in its own frame, before the adapter's levelling.) The defaults follow from
  it: 0.5 m outdoors, `lio_voxel_m:=0.2` in a room, and the three-thread build.

## Live on the real MID-360 (13 November 2026)

Run from the combined project (`Agentic_Navigation`, `bash start_agentic_nav.sh lio`, i.e. this launch with
`console:=live vehicle:=lio lio_voxel_m:=0.2`), the drone standing on the bench, the camera, detector,
tracker, follower and the navigation core all running, and a GPU evaluation loading the Jetson at the same
time. The lab console's LiDAR driver was not publishing (it had started while the LiDAR was unpowered and
does not recover by itself), so the sensor's own UDP stream was read by a listener that sends nothing to the
LiDAR (`Agentic_Navigation/scripts/livox_passive_bridge.py`) and published in the driver's message layout.

| | Measured |
| --- | --- |
| Sensor stream | 200,179 points/s in scans of 19,968-20,064 points at 10.0 Hz, 43% of shots with a return; IMU 200.4 Hz, 1.000 g on -z (mounted upside down); 0 bad or late packets |
| Clock | the LiDAR is not synchronised (stamps count from its power-on): "arrival" clock, as designed |
| Start | healthy from the first status the core read; gravity 9.809 m/s2 |
| Standing still, 240 s | healthy in 468 of 468 samples, 0 restarts, 0 IMU gaps. Position: largest excursion 2.0 cm horizontally and 1.4 cm in height, end minus start (0.06, -0.07, 0.31) cm, standard deviation 0.3 cm per axis. Heading: range 0.45 degrees, end minus start 0.008 degrees |
| Scan matching | 468 matched points (median; 66 to 579), residual 1.9 cm (1.6 to 2.3), weakest direction 116 (median; 6.7 at its lowest, above the 3 at which the pose is withheld) |
| Time | 5.1 ms per scan (median; 18 ms worst) with everything else running; pose at 50.0 Hz, 0.14 s behind the scan's start |
| Downstream | world-frame scans at 10.0 Hz with per-point poses; ground measured at -0.93 m (+-6 mm) below the start; the core's map took the scans at 4.3 Hz |

Nine single scans, spread over the four minutes, matched far fewer points than their neighbours (66 to
182 instead of about 470); in three of them the weakest direction fell below 20 (never below 3). The pose
did not move with them (the six samples more than 1 cm from the start were at other times). Their cause was
not established: the Jetson was heavily loaded and the lab was in use. Not done, because they need a person at the drone: carrying it around the room and putting
it back, the tape-measured move, and a recording that includes the LiDAR's IMU. Also not checked: the same
through the lab console's own driver topics (`/mavros/livox/imu` at 200 Hz reaching `fast_lio`), which needs
the console's sensors restarted with the LiDAR powered.

## Limits

* **Run on the live MID-360 standing still only** (13 November, below). Nothing real has moved yet: the
  carry-around and tape-measure checks are still to do.
* **The simulated LiDAR is not the MID-360**: shots are uniformly random in direction, not the
  sensor's rosette; surfaces are planes and cylinders, not grass or foliage; there is no motor
  vibration beyond white noise. Published real-flight accuracy for this class of odometry on a
  MID-360 is 5-12 cm against motion capture (fr-lio, 2026), the same range as above.
* **Open ground.** The upside-down MID-360 sees from 52 degrees below the horizon to 7 above.
  Over flat grass with nothing standing within its 40 m range it cannot localise; outdoors the
  autopilot's GPS pose stays the vehicle pose and the LIO runs beside it.
* **No absolute heading or position.** `vehicle:=lio` starts where and facing how `lio_start` says.
* **Start standing still**, and FAST-LIO does not re-initialise in flight. A restart is detected
  and announced as an estimator reset.
* **Height over distance** depends on the levelling: 0.1 degree is 2 mm per metre from the start.
  The LiDAR ground estimate (`lidar_ground`) is what the stack uses for height above ground.
* **Not fed to the autopilot.** ArduPilot keeps flying on its own EKF. Giving it this odometry as
  external navigation is a separate step (ODOMETRY messages, `EK3_SRC` switching; ArduCopter 4.7
  fixed several external-navigation bugs, the X6 runs 4.5.4) and would need a command path this
  package does not have.

## What is still to do on the real sensor

The first-run checklist is in `docs/field-test.md` ("LiDAR odometry: first run on the real sensor"):
stand still, then carry the drone around the room and put it back, then a tape-measured move. Record
a console bag that includes `/mavros/livox/imu` (the existing `test_1` has no LiDAR IMU), so the run
can be replayed at the desk.

## Reproduce

```bash
scripts/lio_sim/run_lio_sim.sh ~/track_fly_ws/runs/lio/<name> field primary          # about 3.5 minutes
LAUNCH_ARGS="lio_voxel_m:=0.2" scripts/lio_sim/run_lio_sim.sh ~/track_fly_ws/runs/lio/<name> lab primary
scripts/lio_sim/run_lio_sim.sh ~/track_fly_ws/runs/lio/<name> field shadow           # beside a stand-in autopilot
scripts/lio_sim/analyze_lio_sim.py ~/track_fly_ws/runs/lio/<name>
```
