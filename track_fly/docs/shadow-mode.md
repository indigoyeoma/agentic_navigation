> **30 November 2026:** planning and following are now SUPER, on the drone and in Gazebo alike: [super.md](super.md).
> Anything here about the 2-D map, the viewpoint planner, `shadow_follow`, `gazebo_follow` or the `run_gazebo_jetson.sh` /
> `run_gazebo_shadow_drive.sh` scripts is history; that code was removed.

# Shadow mode: watch the whole pipeline live, command nothing

Shadow mode runs detection, tracking, mapping, viewpoint planning and the
command gate on the vehicle's real sensors and shows the result in a browser.
The velocity command is computed at 20 Hz and published on
`/track_fly/shadow/cmd_vel` for display. **It is never sent to the autopilot.**
A pilot flies the vehicle; the dashboard shows what the follower would do.

## What guarantees that nothing is sent

- MAVROS is started with `config/mavros_apm_telemetry.yaml`: a plugin
  allow-list of `sys_status`, `sys_time`, `imu`, `local_position` and
  `global_position`. The plugins that arm, change mode, send setpoints,
  override RC, write parameters or upload missions are not loaded, so those
  topics and services do not exist.
- No Track Fly node creates a service client or publishes to a MAVROS topic.
  `src/track_fly/test/test_no_actuation.py` fails the test suite if a source
  file gains one, if a new module publishes a velocity-typed message, or if
  the MAVROS allow-list grows beyond telemetry plugins.
- One caveat: MAVROS's `sys_status` plugin, needed for the heartbeat and
  battery, itself offers a `/mavros/set_mode` service. Nothing in this package
  calls it; anything else on the same ROS graph could.
- If the lab console's own MAVROS (which does load command plugins) is using
  the flight controller's USB port, do not start a second MAVROS on that port.
  Use `vehicle:=mavros_external` to read the existing one instead.

## Run it

Everything runs natively on the Jetson with ROS 2 Humble:

```bash
source /opt/ros/humble/setup.bash
source ~/track_fly_ws/native/install/setup.bash
ros2 launch track_fly shadow.launch.py            # RealSense + Livox + CubeOrange+ on USB
```

Open `http://<jetson-address>:8097/` from any device that can reach the Jetson
(the Wi-Fi address or its Tailscale address), then click the person to follow.

| Situation | Command |
| --- | --- |
| On the drone, sensors started by this launch | `ros2 launch track_fly shadow.launch.py` |
| On the drone, the lab console owns the sensors and MAVROS | `console:=live` (sets every topic and frame below; see `docs/console-integration.md`) |
| A lab-console recording at the desk | `console:=replay console_bag:=~/console/data/bags/<name>` on a free `ROS_DOMAIN_ID` |
| RealSense already published by another driver | add `camera:=external camera_ns:=/mavros/realsense` and set the camera `frame` in the mounts file to that driver's optical frame |
| MAVROS already running elsewhere | add `vehicle:=mavros_external mavros_ns:=/mavros` |
| Livox driver started elsewhere | add `lidar:=external` |
| Desk, no hardware | `camera:=replay replay_dir:=<recording> vehicle:=bench lidar:=bench` |
| Desk, USB webcam | `camera:=webcam vehicle:=bench lidar:=bench` (ranges are indicative only) |
| Gazebo, with a simulated person | see "In simulation" below |

Useful arguments: `standoff_m` (5), `max_speed_m_s` (1.2), `vehicle_radius_m`
(0.75), `person_keepout_m` (2), `nominal_height_m` (1.7), `geofence_radius_m`
(30), `person_input` (`rgb` flat-ground ranging, or `rgbd`), `ground_z_m`,
`detector_backend` (`tensorrt` or `onnxruntime`), `mounts_file`,
`partial_views` (`true`: people seen only in part are ranged and tracked; see
`docs/following-beyond-view.md`), `search_window_s` (20) and `search_speed_m_s`
(0.6) for the search after the person is lost, `lidar_deskew` (`true`: each
LiDAR point is moved with the vehicle pose at its own time) and `lidar_ground`
(`true`: the ground height the LiDAR measures replaces `ground_z_m`); `false`
restores the earlier behaviour of either for a comparison.

## Before the numbers mean anything

1. **Measure the mounts.** `config/vehicle_mounts.yaml` ships placeholders.
   The camera pitch in particular moves the RGB-only range estimate by metres.
2. **Raise the autopilot's USB stream rates** with Mission Planner or
   QGroundControl: `SR0_POSITION` and `SR0_EXTRA1` to 20, as in
   `config/ardupilot_sitl.parm`. At the defaults the CubeOrange+ sends attitude
   at 4 Hz, and the adapter reports the pose as unhealthy below 8 Hz. The stack
   deliberately does not request stream rates itself, because that is a command
   to the autopilot.
3. **The pose needs an EKF origin.** Indoors with no GPS fix ArduPilot sends no
   local position; the adapter then reports "no local position received" and
   the follower stays in INHIBIT.
4. **Flat ground.** RGB-only ranging intersects the person's feet with a
   level floor. With a real LiDAR its height is measured around the vehicle in
   every scan (`/track_fly/lidar/ground`; the dashboard shows "Height above
   ground"); without one it is the plane `z = ground_z_m` of the autopilot's
   local frame, whose origin is where the EKF initialised, which is not the
   ground: base_link stands some 0.1-0.3 m above it when landed and the
   barometer drifts in flight.
5. **LiDAR clock.** A MID-360 stamps points with its own clock unless PTP is
   set up. The adapter detects that and falls back to arrival time; the
   dashboard shows which clock is in use.

## What the follower does each cycle

`shadow_gate.propose` starts from the measured vehicle state every 50 ms, so
it never assumes an earlier proposal was followed:

1. No fresh, healthy vehicle pose: `INHIBIT`, zero.
2. No selected person, or the belief is stale or too uncertain: `NO_TARGET`,
   zero. A **lost** person the tracker is searching for gives `SEARCH`: turn
   towards where they most likely are (a person-sized LiDAR shape, the exit
   point, or the prediction), fly at most 0.6 m/s to a spot that sees it,
   sweep +-60 degrees, turn a full circle, and hover with "click the person
   again" when the search time is up. Every limit of step 6 applies.
3. Person closer than the keep-out (plus twice the position uncertainty):
   `RETREAT`, straight away from the person.
4. The person should be in view but was not detected and was standing still:
   `HOLD` and wait, yaw only. (Why the person is not seen is worked out each
   cycle: out of view, behind an obstacle, too far, or undetected.)
5. No fresh obstacle map or no reachable viewpoint: `HOLD`, yaw only.
6. Otherwise `FOLLOW` the planner's checked route to the viewpoint, facing the
   person; `AT_VIEWPOINT` when there.
7. Limits, in order: turn first (less translation while the person is off the
   camera axis), speed, acceleration ramp, person keep-out, geofence, then
   the step check: the next stretch of motion must be observed free for the
   vehicle radius plus a braking margin sized for the faster of the proposed
   and the measured speed. A blocked step zeroes the translation.

The heading aims the camera 0.3 s ahead of the person, plus the rate at which
their bearing turns. The dashboard panel "What the drone would do" explains
every cycle in words (turn, fly, climb, search step) with a drone-centred
compass of the wanted and the allowed motion, even when the proposal is zero;
see `docs/following-beyond-view.md`.

The status message lists which limits changed the command and, separately,
why a live system would stay passive (not armed, not in GUIDED).

## Known limits of what you will see

- **Open ground looks "not observed".** The map is a horizontal slice at
  vehicle height built from LiDAR returns. A MID-360 reports no return for
  empty space, so space is known free only along rays that hit something at
  vehicle height, plus the first few metres of rays that hit the ground. In an
  open field the follower will often hold with "no reachable viewpoint". It
  never treats unobserved space as free.
- LiDAR motion compensation needs the driver's per-point `timestamp` field
  (the lab driver sends it). Without it a scan is placed with one pose, and a
  yawing vehicle smears it: up to 0.4 m at 10 m at 0.8 rad/s. The LiDAR row of
  the dashboard says when compensation is not active.
- After an autopilot estimator reset (position or yaw step) the map and routes
  are rebuilt from scratch; the person's belief and the geofence move with the
  frame. The follower is in INHIBIT for 2 s after each reset.
- In `rgb` mode the person's range comes from the LiDAR inside their box when
  the MID-360 sees them, otherwise from the feet on a flat floor, otherwise from
  their head height or apparent size (population priors: 1.70 m tall, 0.50 m
  wide). The dashboard shows which. Image-only ranges are wrong on slopes and
  for unusual body sizes; detections with no usable cue are direction-only.
- A person who was never seen next to the target, looks similar and appears
  inside the association gate while the target is undetected can still be
  accepted. Watch the highlighted box.

## In simulation

Gazebo Harmonic, its ROS 2 bridge and every Track Fly node run natively on the
Jetson, the detector on the GPU (one-time setup: `docs/jetson-setup.md`,
step 4):

```bash
scripts/run_gazebo_jetson.sh ~/track_fly_ws/runs/my_run            # 150 s, following + shadow + dashboard
```

The simulated rig is moved by the Gazebo-only follower; the shadow follower
runs beside it on the same sensors and only displays.

## Verified, and how

See `docs/verification-2026-11.md` for the measured results and exactly what
each interface was tested against.
