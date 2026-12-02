# Track Fly

**YOLO picks and tracks the person, [SUPER](https://github.com/hku-mars/SUPER) plans the flight** (3-D voxel map, A\*,
continuous trajectory with a backup), with the same launch file on the drone and in Gazebo. What it does, how to run it
and what is measured: [docs/super.md](docs/super.md) (30 November 2026). Where the text below describes the 2-D follower
or its Gazebo scripts, it is history; that code was removed.

```bash
ros2 launch track_fly shadow.launch.py console:=live       # on the drone: computed and displayed, never sent
scripts/run_gazebo.sh ~/track_fly_ws/runs/<new-name>       # the same launch file flown in Gazebo
scripts/analyze_gazebo.py ~/track_fly_ws/runs/<new-name>
```

## Shadow mode on the Jetson AGX Orin (November 2026)

The stack now runs natively on the Jetson AGX Orin (JetPack 6.2, ROS 2 Humble)
against the real vehicle's sensors and shows everything live in a browser:
YOLO person detection (TensorRT FP16, about 8 ms per frame), the tracked
person, the LiDAR obstacle map, the planned route and the velocity command the
follower would send. **The command is displayed, never sent**: nothing in the
package can publish to the autopilot, and a test enforces that.

```bash
source /opt/ros/humble/setup.bash && source ~/track_fly_ws/native/install/setup.bash
# On the drone, reading the lab console's camera, MAVROS and Livox driver:
ros2 run track_fly console_check                # what the console publishes, what is missing
ros2 launch track_fly shadow.launch.py console:=live
# A console recording at the desk (own namespace; use a free ROS domain):
ROS_DOMAIN_ID=77 ros2 launch track_fly shadow.launch.py console:=replay console_bag:=~/console/data/bags/test_1
# On a desk with no hardware:
ros2 launch track_fly shadow.launch.py camera:=webcam vehicle:=bench lidar:=bench
```

Open `http://<jetson-address>:8097/` and click the person to follow.

Since 6 November the follower keeps people seen only in part (range from the
LiDAR inside their box, their head height or size when the feet are out of
view), follows and then searches for them after they leave the camera view
(SEARCH: turn, fly slowly to look, sweep), and the dashboard always says what
the drone would do to reach the person, even when nothing may move. Details
and measured results: [following beyond the view](docs/following-beyond-view.md).
Closed-loop simulation of the shadow follower: `scripts/run_gazebo_shadow_drive.sh`.

Since 12 November the whole stack has also been flown in simulation through the drone's own
interfaces (ArduPilot SITL, Track Fly's telemetry-only MAVROS, simulated D435i images and MID-360
scans from the true pose): `scripts/sitl_flight/`. That work added LiDAR motion compensation, the
ground height measured by the LiDAR, and handling of the autopilot's estimator resets; results in
[verification](docs/verification-2026-11.md#simulated-flight-12-november-2026).

Since 12 November (afternoon) the stack can also take its pose from **LiDAR-inertial odometry**:
FAST-LIO2 on the MID-360 and its own IMU, with no GPS, compass or camera (`lio:=shadow` runs it beside
the autopilot's pose and shows the difference; `vehicle:=lio` makes it the pose, for indoors). FAST-LIO2
was chosen over FAST-LIVO2 because the D435i has neither the hardware trigger nor the global shutter
FAST-LIVO2 is built around. The MID-360 was not powered that day, so this is verified in simulation
against an exact truth (2 cm in a room, 4 cm over a 125 m flight across a field with buildings and
cars, heading within 0.2 degree) and on the recorded sensor data, not yet on the live sensor:
[LiDAR odometry](docs/lio.md).

| Interface | Node | Verified against |
| --- | --- | --- |
| ArduPilot (MAVROS, telemetry only) | `ardupilot_adapter` | ArduCopter 4.5.4 SITL flight; the real CubeOrange+ over USB (read-only) |
| RealSense D435i | `camera_publisher`, or the console's `realsense2_camera` | the real D435i through the console's driver; recorded D435i frames |
| Livox MID-360 | `livox_adapter` | the live MID-360 through the console's driver, on the bench (no real pose yet, so never in motion) |
| Native C++ drivers (`drivers:=native`) | `track_fly_drivers`: `realsense_driver` (librealsense2), `mid360_driver` (Livox SDK2 or passive UDP) | unit and contract tests, the real `livox_adapter` on an emulated MID-360 over loopback; not yet the devices ([native drivers](docs/native-drivers.md)) |
| LiDAR-inertial odometry | `fast_lio` (patched FAST-LIO2), `lio_adapter` | a simulated MID-360 and IMU against the exact trajectory; the recorded real scan and IMU (standing still); not yet the live sensor |

Guides: [shadow mode](docs/shadow-mode.md) · [following beyond the view](docs/following-beyond-view.md) ·
[Jetson setup](docs/jetson-setup.md) ·
[field test on the drone](docs/field-test.md) · [reading the lab console](docs/console-integration.md) ·
[LiDAR odometry](docs/lio.md) · [native drivers](docs/native-drivers.md) ·
[verification results](docs/verification-2026-11.md) · [where to resume](docs/RESUME.md). The Gazebo experiment
below runs on the Jetson with `scripts/run_gazebo_jetson.sh`.

## Original prototype notes

Track Fly is a standalone person-following prototype targeting Jetson Orin
Nano and PX4. Its current Gazebo experiment connects a real image detector,
RGB-only target tracker, observed LiDAR map and SUPER planner to a simulated drone
beside a walking person and simulated pillars. The spacious course has 25
pillars, a 50 × 36 m field and a faster walking route. In the earlier run 22,
the drone moved 8.61 m and reached a measured speed of 1.20 m/s before a
planning hold and later target loss. That recording used the previous starting
positions.

[Watch the larger, faster course](docs/recordings/gazebo_spacious_fast.mp4) ·
[Earlier prototype](docs/recordings/gazebo_prototype.mp4) ·
[Run it in Gazebo](gazebo/README.md) · [Current goal](GOAL.md)

The latest [RGB-only RViz recording](docs/recordings/gazebo_rgb_only_rviz.mp4)
shows the front tracking image and colored 3-D LiDAR together. Run 39 tracked
continuously for about 50 seconds and reached 9.59 m body displacement;
it lost the person at the first turn and did not recover within the search
window. This is a partial following prototype, with corner recovery unfinished.

The [spacious fast profile](docs/gazebo-follow-controller.md#run-the-prototype)
configures a 1.2 m/s drone speed cap and a person route with a 0.702 m/s designed
peak. The person now starts in the left interior aisle at (7.0, 3.6) m, with
the drone at (2.0, 3.6) m looking east from 5 m behind the person.
The person follows a [clockwise inward spiral](docs/recordings/gazebo_spiral_route.png)
to the center. The earlier
[run 22 audit](docs/recordings/gazebo_spacious_fast22/audit.json) describes its
previous 15.8 m leg, not the current approach.
The pillars now have wider unequal gaps in a loose grid, with individual
offsets and a reproducible seed. The closest centers are about 3.16 m apart.
They are 5 m tall; the drone may use 1–3 m altitude, preferring 1.7 m.
The requested following distance is 5 m horizontally, shown as an estimated
gap on the front image.

The prototype works through four stages:

1. Detect the person in the front RGB image and estimate position from the
   calibrated foot ray and an explicit flat-floor assumption.
2. Maintain the selected person's position, velocity and short-loss prediction.
3. Choose a viewing position and generate a path with obstacle and visibility
   costs, including a target-facing camera heading.
4. Move the simulated drone, pause when a view/path is unavailable, and resume
   when a new plan is ready.

Continuous following around pillar occlusions is still being tuned. The current
demo uses Gazebo localization and an ideal velocity actuator; PX4 flight dynamics
and actual Nano measurements remain later stages of [GOAL.md](GOAL.md).
The [RGB-only person-input contract](docs/rgb-only-person-tracking.md) describes
range uncertainty and foot-visibility limits. Depth is an explicitly selected
comparison mode, not a dependency of the default person pipeline. LiDAR remains
the obstacle input; actor ground truth is reserved for evaluation.

The existing components cover calibrated depth projection, a bounded person
belief, an experimental 2-D occupancy/viewpoint planner, vector basis changes,
and a command authorization gate. An opt-in, read-only ROS RGB-D adapter accepts
configured inputs, but its sensor calibration has not been verified and it does
not command an autopilot. The planner cannot validate 3-D flight trajectories and depth alone
cannot always distinguish a person from background. A deterministic 2-D
experiment is available; one occlusion scenario reacquires the target, while
another ends in loss. See
[the recordings and their limitations](docs/recordings/README.md),
[integration notes](docs/integration-notes.md) and
[ROS build instructions](docs/ros-build.md). Generic ONNX validation and a
target-local engine build path are described in
[inference tooling](docs/inference-tooling.md). An optional ONNX Runtime backend
supports a specific decoded detector tensor contract. A limited
[workstation compatibility probe](docs/benchmarks/workstation-candidates.md)
compares two trained models' PyTorch and ONNX outputs on one image; no model,
representative accuracy evaluation, or deployed TensorRT backend is included.

The [read-only perception launch](docs/ros-build.md) starts disabled. Separate
isolated SUPER experiments now include kinematic following and a wall with
visual occlusion, with both successes and failures preserved in the recordings.
An [offline polynomial inspector](docs/trajectory-enclosure.md) checks supplied
free-space enclosures. [PX4 frame registration](docs/px4-frame-contract.md) and
the [state reset guard](docs/px4-state-guard.md) have mathematical and message
compatibility tests; they are not a flight-command bridge. A pinned
[PX4 SITL build](docs/px4-sitl-build.md) has compiled but has not been run.

For local development, use Python 3.10 or newer:

```sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -e '.[test]'
python -m pytest
```

The dependency ranges above are development requirements, not a pinned
deployment environment. The Jetson software matrix, sensor configuration,
calibration, offboard failsafe and performance must be verified on the actual
hardware before deployment. Tests on a workstation do not establish flight
safety or Nano performance.
# yolo_fast_livo_UAV
