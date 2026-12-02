# Field test: running shadow mode on the drone

Track Fly never commands the drone. The pilot flies by hand; the Jetson shows
what the follower would do, live, on a web page.

On the drone, the lab console container (ROS 2 Jazzy, domain 0, host network)
owns the hardware and publishes:

| Data | Topic | Notes |
| --- | --- | --- |
| Camera (D435i colour) | `/mavros/realsense/color/image_raw`, `.../camera_info` | frame `realsense_color_optical_frame`, about 15 Hz |
| Autopilot state | `/mavros/state`, `/mavros/battery` | |
| Vehicle pose | `/mavros/local_position/odom` | only once ArduPilot has a GPS fix and an EKF origin; nothing indoors |
| LiDAR (MID-360) | `/mavros/livox/lidar` (PointCloud2) | frame name: check outdoors, see step 4 |

Track Fly runs natively beside it and only reads those topics.

## Once, before the first field day

1. **Measure the mounts** and edit
   `~/drone_vla/yolo_fast_livo_UAV/src/track_fly/config/vehicle_mounts.yaml`.
   `base_link` is the drone's centre: x forward, y left, z up. For the camera,
   enter the D435i colour lens position and how far it is pitched down. The
   MID-360's mount was measured on the bench and is already there (upside down, yaw
   about 88 degrees), but its x, y and z are relative to the camera's placeholder
   position, so tape-measure both. The camera pitch matters most: RGB-only ranging uses
   it to turn the person's feet into a distance.
   With the drone standing on flat ground and open ground in view,
   `ros2 run track_fly estimate_mounts --live --out ~/track_fly_ws/field/mounts_measured.yaml`
   measures the camera pitch, roll and height and the LiDAR tilt (it detects an
   upside-down MID-360) from the console's own sensor data; see
   `docs/console-integration.md`. Yaw and horizontal positions still need a tape.
2. **Set the autopilot stream rates** (Mission Planner or QGroundControl, USB
   port): `SR0_POSITION = 20`, `SR0_EXTRA1 = 20`. At the defaults the pose
   arrives at about 4 Hz and the follower stays in INHIBIT.
3. **Bench test indoors** with the real camera and a stand-in pose, since there
   is no GPS indoors; see "Bench test" below. Walk in front of the camera and
   click yourself on the dashboard.
4. **Stop heavy jobs on the Jetson before flying.** The `hybrid_nav` stack and
   the Molmo vLLM server used up to 7 cores and 12 GB in tests, and Gazebo
   results got worse whenever they ran. Check with `uptime` and `tegrastats`.

## On the field

1. Power up and wait for **GPS lock**: ArduPilot sets its position origin only
   after a 3-D fix.
2. Make sure the Jetson and your laptop or phone are on the same network: a
   field router or hotspot, or Tailscale if there is internet. Get the
   Jetson's address with `hostname -I`.
3. In a terminal on the Jetson, check what the console publishes:

   ```bash
   source /opt/ros/humble/setup.bash
   source ~/track_fly_ws/native/install/setup.bash
   export ROS_DOMAIN_ID=0; unset ROS_LOCALHOST_ONLY
   ros2 run track_fly console_check   # camera ~15 Hz, LiDAR ~10 Hz, MAVROS connected, pose ~20 Hz after GPS lock
   ```

   It prints one line per input with the reason when something is missing (no
   MID-360 link, MAVROS not started, pose rate too low) and exits non-zero if a
   required input is absent. `ros2 topic hz /mavros/...` still works by hand.

4. The LiDAR frame is `livox_frame`: the console's Livox launch sets it, and
   `console_check` warns if a cloud arrives with another frame.

5. Start Track Fly. `console:=live` sets every topic and frame of the console:

   ```bash
   ros2 launch track_fly shadow.launch.py console:=live \
     mounts_file:=$HOME/drone_vla/yolo_fast_livo_UAV/src/track_fly/config/vehicle_mounts.yaml
   ```

   The equivalent explicit form is `camera:=external camera_ns:=/mavros/realsense
   camera_frame:=realsense_color_optical_frame vehicle:=mavros_external
   lidar:=external lidar_topic:=/mavros/livox/lidar lidar_frame:=livox_frame`.
   The dashboard's **Lab console** panel keeps showing the `console_check` verdicts.

   Without the LiDAR, use `lidar:=none`. Detection, tracking and the turn
   command still work, but the follower can only HOLD: it never proposes
   motion without an obstacle map.
6. Open `http://<jetson-address>:8097/` on the laptop or phone.
7. **Optional, recommended: record** in a second terminal (same `source` and
   `export` lines as step 5):

   ```bash
   ros2 bag record -o ~/track_fly_ws/field/$(date +%Y%m%d_%H%M%S) \
     /track_fly/shadow/status /track_fly/shadow/cmd_vel /track_fly/shadow/path \
     /track_fly/tracker/target /track_fly/detector/detections /track_fly/mono/measurements \
     /track_fly/vehicle/status /track_fly/vehicle/odometry /track_fly/lidar/status \
     /track_fly/camera/status /track_fly/console/status /mavros/state /mavros/battery \
     /mavros/realsense/color/image_raw/compressed
   ```

8. **Fly.** The pilot takes off in Loiter or PosHold and hovers at about 1.5-2 m
   (the follower's nominal height is 1.7 m). The person stands about 5 m in
   front of the camera. The whole body is best, but a person seen only in part
   can be selected too once their box shows a range.
9. **Select the person**: click their box in the camera view. The page should
   say "selected person #N (range from ...)" and the Person panel "tracking".
   If it says the range is too uncertain, they are too far or too little of
   them is visible; click again when more of them is in view.
10. The person walks; the pilot follows by hand. The dashboard shows the
    **proposed command** (forward, left, up, yaw rate), the state and its
    reason. The banner "SHADOW MODE: nothing is sent to the autopilot" is
    always on.
11. **Stop**: Ctrl-C in the launch terminal (every node shuts down cleanly),
    then Ctrl-C the recording.

## Reading the dashboard

| State | Meaning |
| --- | --- |
| INHIBIT | No trustworthy vehicle pose (no GPS origin yet, rate too low, estimator jump) |
| NO_TARGET | Nobody selected, or the person is lost, stale or too uncertain |
| HOLD | No obstacle map, or no reachable viewpoint with a clear route; yaw only |
| FOLLOW | Moving along the checked route to the viewpoint 5 m from the person |
| AT_VIEWPOINT | Already at the viewpoint; holding and facing the person |
| RETREAT | The person is inside the 2 m keep-out; backing straight away |
| SEARCH | The person was lost; turning, flying slowly to look, sweeping; "click the person again" when the time is up |

"What the drone would do" always says, in words, what the follower wants to do
next (turn, fly, climb, search) and, in red, what stops it. "Limited by ..."
chips show which safety limit reduced the command. "A live system would wait:
not armed / not GUIDED" lines are information only. To compare with the pilot,
record `/track_fly/shadow/status` (step 7): its `intent` field holds the same
wanted motion.

## Safety

- Nothing Track Fly starts can arm, change mode or send a setpoint; the pilot
  keeps full control.
- **Fly in a pilot mode (Loiter, PosHold, AltHold), not GUIDED.** Other
  software on the same ROS graph (the lab console has a publisher on
  `/mavros/setpoint_velocity/cmd_vel_unstamped`) could move the drone in
  GUIDED. Track Fly never publishes there.
- Without a LiDAR range the distance to the person assumes **flat ground** at
  the take-off height and, with the feet hidden, a typical body size. The
  target's box says where its range came from (LiDAR, feet, head, size).

## If something looks wrong

| Symptom | Likely cause |
| --- | --- |
| INHIBIT "no local position received" | No GPS fix or EKF origin yet; check `ros2 topic hz /mavros/local_position/odom` |
| INHIBIT "local position rate ... below 8 Hz" | Raise `SR0_POSITION` / `SR0_EXTRA1` |
| "odometry stamp is +X s from the receive time" in the log | MAVROS runs on another computer with a different clock; synchronise clocks |
| Camera panel "no camera image" | Console camera not publishing; `ros2 topic hz /mavros/realsense/color/image_raw` |
| LiDAR "no data", or "cloud frame ... is not ..." in the log | Wrong `lidar_topic` or `lidar_frame` |
| HOLD "no reachable viewpoint" in an open field | Expected: the LiDAR sees nothing at flight height, so space is unknown, and unknown is never treated as free. Near trees, poles or buildings it fills in |
| Detector rate well below 15 Hz | The Jetson is overloaded; stop other jobs |
| INHIBIT "local position jumped (estimator reset)" for 2 s | ArduPilot's EKF moved its solution in one step (GPS glitch, yaw re-alignment after take-off, lane switch). Expected now and then: the map is rebuilt and the person's position and the geofence move with the new frame (the tracker log says "person belief moved with it"). Many in a row mean a GPS or compass problem |
| "Height above ground: unknown" on the Vehicle panel | No fresh LiDAR ground estimate: ranging assumes the ground at z = 0 of the autopilot frame (`ground_z_m`), which is off by base_link's landed height and the barometer drift |
| LiDAR row says "motion compensation: no per-point times" | The LiDAR driver does not send per-point `timestamp`: scans are placed with one pose, smeared by up to 0.4 m at 10 m while yawing |
| "sequence size exceeds remaining buffer" lines when a node starts | Harmless: ROS 2 Humble's DDS reading the Jazzy console's discovery data (5 lines per process, whatever it subscribes to; all data topics arrive) |
| MAVROS "VER: autopilot version service timeout" (Track Fly's own MAVROS only) | Harmless: the telemetry-only MAVROS has no command plugin by design; it gives up after a few tries |

## Bench test (indoors, no GPS)

Uses the real camera and a fixed stand-in pose; `bench_z` is the camera's
height above the floor in metres:

```bash
source /opt/ros/humble/setup.bash
source ~/track_fly_ws/native/install/setup.bash
export ROS_DOMAIN_ID=0; unset ROS_LOCALHOST_ONLY
ros2 launch track_fly shadow.launch.py console:=live vehicle:=bench bench_z:=1.0 lidar:=none \
  mounts_file:=$HOME/drone_vla/yolo_fast_livo_UAV/src/track_fly/config/vehicle_mounts.yaml
```

A recording made with the console's recorder can be run through the same stack
at the desk, under its own namespace and on a free ROS domain:
`ROS_DOMAIN_ID=77 ros2 launch track_fly shadow.launch.py console:=replay console_bag:=~/console/data/bags/<name>`.

## LiDAR odometry: first run on the real sensor (bench, indoors)

FAST-LIO2 (`docs/lio.md`) was added while the MID-360 was off. With the LiDAR powered and the
console's driver running, the drone standing still on the bench:

```bash
cat /sys/class/net/eno1/carrier                      # 1: the MID-360's Ethernet is up
ros2 topic hz /mavros/livox/lidar                    # 10 Hz
ros2 topic hz /mavros/livox/imu                      # 200 Hz (FAST-LIO needs it; the test_1 recording has none)
ros2 launch track_fly shadow.launch.py console:=live vehicle:=lio lio_voxel_m:=0.2 \
  mounts_file:=$HOME/drone_vla/yolo_fast_livo_UAV/src/track_fly/config/vehicle_mounts.yaml
```

Do not touch the drone for the first two seconds. On the dashboard (port 8097), "LiDAR odometry":

1. **State** turns healthy within about 2 s: 10 scans/s, pose at 50 Hz. "Clock" should read "LiDAR
   stamps are in the host clock".
2. **Standing still for a minute**, the position stays within a few centimetres (it held 1.4 cm in
   the replay of the recorded scan) and the heading within a few tenths of a degree.
3. **Scan matching**: several hundred matched points at `lio_voxel_m:=0.2` (the recorded bench scan
   gave only 97 at the default 0.5), residual around 2-3 cm, well under 100 ms per scan. "Weakest
   direction" well above 20.
4. **Lift the drone and carry it around the room** at walking pace, turning it, and put it back on
   its marks. Position and heading should come back to within about 5 cm and 1 degree. Move it a
   tape-measured 2.00 m along the floor: the position should change by 2.00 m within a few centimetres.
5. **The Vehicle panel** reads "LiDAR odometry is the vehicle pose"; the map shows the room's walls
   where they are and stays put while you turn the drone (no smearing).
6. Record it with the console's recorder, **including `/mavros/livox/imu`**, so that the run can be
   replayed (`console:=replay`).

Outdoors, with GPS: add `lio:=shadow` to the usual `console:=live` launch, keep the drone still for
two seconds after the launch (before take-off is fine), and read "Against the autopilot" during the
flight: a few decimetres is GPS wander; a difference that grows steadily with distance flown along
one direction is a heading offset between the compass and the LiDAR's start heading; a sudden step is
an estimator reset (listed under "Autopilot jumps seen"). Over open grass with nothing standing within
about 40 m the panel will say that nothing holds the position: that is the sensor's limit, not a fault.

## What has and has not been verified

This exact path was run live with the console's camera: detection ran at
14.5 Hz, and the range estimate arrived about 129 ms (p95) after the camera's
timestamp. The pose path was verified against ArduPilot SITL with MAVROS, but
not yet against the console's MAVROS outdoors. The LiDAR path was run live on
the real MID-360 on the bench, standing still, with a stand-in pose. The first
outdoor session is therefore the first time the LiDAR and a real pose run together
and the first time the LiDAR moves; watch the Vehicle and Sensors panels. In the
air, look for a ring of obstacles around the drone (airframe returns the self box
misses) and for how much of the slice the upside-down LiDAR actually observes.

Before the first flight, the whole stack was flown in simulation
(`scripts/sitl_flight/`, 12 November): ArduPilot SITL with this MAVROS
configuration, the real detector, ranging, tracker and follower, and simulated
camera images and MID-360 scans generated from the simulator's true pose with
the measured upside-down mount, while a scripted pilot took off, swept the
heading, strafed and followed a walking person; once with a 13 m GPS glitch that
made the EKF jump in flight. Results are in `docs/verification-2026-11.md`,
"Simulated flight". Rerun it after any change:
`scripts/sitl_flight/run_sitl_flight.sh <dir>` then
`scripts/sitl_flight/analyze_sitl_flight.py <dir>` (about 4 minutes, ROS domain
91, dashboard on 8099; nothing touches the real autopilot).

Observed in the lab console's configuration (not Track Fly's, and not changed):
its MAVROS uses `system_id: 255`, the ID ArduPilot's GCS failsafe watches by
default (`SYSID_MYGCS`). If `FS_GCS_ENABLE` is set, the console's heartbeats
count as the ground station's, and the console's MAVROS stopping in flight could
trigger that failsafe. Check `FS_GCS_ENABLE` and `SYSID_MYGCS` before flying
with the console attached.
