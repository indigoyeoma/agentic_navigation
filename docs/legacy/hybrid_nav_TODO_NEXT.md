# hybrid_nav: what is not done yet

Written 2026-11-05, when the session was stopped before the first field test. Everything listed in
README.md works and is tested (109/109 tests on 2026-11-06; real-Molmo2 simulator suites 9/9, 10/10, 11/11 in
`results/sim_missions/final5_*.json`). These items are still open, roughly in order of importance.

## Update 2026-11-12: the outdoor field test failed with "no RGB-D frames" (fixed in hybrid_nav; causes outside it open)

What happened (syslog, kernel, run logs; the boot's journal was volatile): `flight_test.sh --remote --lidar` died four
times at ~10:31 with `no RGB-D frames ... (color 0, depth 0, camera_info no)`, then worked at 10:47.
- Cause: the drone console's RealSense **RGB USB stream stalled**. Kernel at 10:30:46: `realsense2_camera called
  USBDEVFS_CLEAR_HALT for active endpoint 0x84` (EP 0x84 = the D435i's RGB interface). The colour publisher left the
  ROS graph, so colour, depth aligned to it and camera_info all stopped; the process kept running. It came back by
  itself by 10:47 (same PID). Last night on the bench the same reset happened 5 times (00:29-00:34) and recovered in
  ~6 s each (the 003106_probe run has a 6.4 s blackout at 00:31:12). Never seen in syslog before 2026-11-12.
- Not the network: DDS between this Humble host and the console's Jazzy container worked (LiDAR, MAVROS seen at the
  same time). The flood of `sequence size exceeds remaining buffer` is harmless: Humble cannot decode Jazzy's
  `ros_discovery_info` (rmw_dds_common Gid 24 vs 16 bytes); only node names are lost.
- Trigger not proven. Candidates: load (the second Molmo2 start was loading at 10:30), the console's RealSense
  settings (640x480@15 colour+depth, point cloud on, D435i IMU on, librealsense 2.58.4 RSUSB), USB cabling/power
  on the drone. `molmo_console.py` opened the RealSense (RSUSB, the same USB device) for 2 s at 10:29:22 whenever
  the Molmo2 server was started; 7 of its 8 such starts caused no stall, but nothing in hybrid_nav starts it now.
- Bench, same day: 5 more resets 12:51:55-12:56:27 (blackouts 2.7-4.7 s, all recovered by themselves), then none
  from 12:57 to at least 16:58, although another session kept the CPU busy from about 14:45 to 17:00 (FAST-LIO
  simulations). So CPU load alone does not cause it. Resets come in clusters over a few minutes and then stop for
  hours. Kernel uptime at each cluster: 2983 s (00:29), 1153 s (10:30 outdoors), 2968 s (12:51). This is a clue, not
  proof. The run log (`ticks.jsonl` `frame_age` > 2 s) and syslog `CLEAR_HALT` lines matched one for one.

Done in hybrid_nav (`tests/test_ros_camera.py`, 13 tests; full suite green):
- `camera.py` RosCameraSource says why frames are missing: no publisher under the namespace (domain/network), no
  RealSense driver, colour publisher gone with depth still there (the outdoor case), publishers but no frames,
  no depth, no pairing, no camera_info. Printed every 5 s while starting (`camera: waiting for frames ...`).
- Mid-run stalls: state `stalled`, fps 0, the reason in the Preflight card's Camera hint, `camera: no frames for N s:
  ...` and `camera: frames again after N s` in logs/hybrid-nav.log; `stalls`/`longest_stall_s` in the status.
- `flight_test.sh` waits 180 s for the camera (`--camera-wait`): restart the console's sensors (port 8080: Stop
  sensors, then Start sensors) and the stack carries on by itself. `start_nav.sh` shows those lines, hides the
  Humble/Jazzy noise in its failure tail, and picks `--source ros` by itself when the console owns the camera.
- A camera failure no longer aborts the process (`terminate called without an active exception`, exit 134: the
  MAVROS link's ROS threads were left running); it exits 1 with the diagnosis.
- `--source realsense` refuses while the console's realsense2_camera node runs (it would probe the same USB device).
- `scripts/start_molmo.sh` / `start_nav.sh` start only the Molmo2 model server (`scripts/molmo_vllm.sh`), never
  the Molmo camera console.
- Clock steps: outdoors NTP re-synced 5 times in 22 min (router/hotspot internet coming and going); afterwards the
  driver's stamps ran up to 0.6 s in the future (negative frame_age in 142/861 ticks of 104744_console). Stamps in
  the future are now replaced by arrival time minus the measured latency (106 +- 1 ms); steps are logged.

Open (your call, outside hybrid_nav):
- **Pose at 2 Hz** outdoors (`pose_age` up to 0.5 s; FC IMU 4 Hz): the CubeOrange+ streams slowly to the console's
  MAVROS (9.8 Hz at 10:34, 2 Hz from 10:47). Needs SR0_POSITION/SR0_EXTRA1 raised or `/mavros/set_stream_rate`.
  It also limited LiDAR integration to 2 Hz ("no pose for the cloud").
- NTP steps during flights: e.g. `sudo timedatectl set-ntp false` once the clock is right, `true` afterwards.
- `sudo bash sudo_setup.sh --udp-buffers` (251k UDP receive-buffer errors outdoors; the console asks for 64 MB).
- If RGB stalls repeat: turn off what the console's RealSense does not need (point cloud), check the USB cable/hub.

## Update 2026-11-12: Ask Molmo2 checked on the live camera; "can't reach" fixed (README, "Changes of 2026-11-12")

- Done: hover points must be reachable (the cause of "no collision-free path" with reachable spots, 2026-11-10 20:18);
  seen-free hover points first; a farther reachable one when the rings are cut off; missions choose the same way.
- Done: the bench pose levels itself from the floor (the drone had been moved: tilted 7 deg, then put on the floor);
  the surface a parked drone stands on is left out of the band (the 2026-11-10 `--lidar` bench failures); bench missions
  plan at the flight altitude like the answers.
- Done: parser 51 % -> 94 % on a blind set (rules + Molmo2 text-only reading with a validator); follow-ups reuse the
  previous sighting; existence check for free questions; routes through unseen space are labelled a guess.
- Open: the MID-360 part (support surface) is tested on recorded bench scans and in unit tests only: `eno1` had no
  carrier on 2026-11-12 (LiDAR unplugged or unpowered). Re-run questions on the bench with `--lidar` once it is back.
- Open, your decision: `map.band_below_m` stays 1.0 (at 1.5 m the band starts at 0.5 m, so chair seats and tables are
  obstacles). In the cluttered lab the drone's 0.90 m keep-out closes most gaps the camera sees; answers then say "a
  guess through unseen space". 0.5 (band from 1.0 m) or a higher flight altitude opens them up.
- Open: questions whose destination is not a visible thing ("Dr. Patel's office") are still read as go-to; the
  yes/no check then stops them ("not trusted" / "not seen") before any route.

## Update 2026-11-10: the MID-360 is connected and tested live (DRONE_CONSOLE.md, "Measured on 2026-11-10")

- Done: its Ethernet works; live stream, timestamps and transport verified; mount measured (upside down, turned 90 deg) and
  now the default; the mount guard fixed (it accepted a wrong mount on real clouds) and backed by the LiDAR's IMU.
- Open: **the LiDAR has only been seen standing still.** MAVROS was not started, so real poses with the LiDAR, the mid-scan
  pose timing in motion, and `flight_test.sh --lidar` are untested. Run them when MAVROS is up.
- Open: tape-measure `lidar.mount_xyz`, and re-run `calibrate_lidar.py` + `calibrate_lidar_camera.py` level, with walls or
  posts in view: yaw is known only to 85-93 deg from the bench (at 15 m, 4 deg is about 1 m).
- Open: self-returns. On the bench the airframe's returns beyond `lidar.min_range_m` (0.6 m) cannot be told from the bench;
  check for a ring of obstacles around the drone once it is in the air.
- Open: outdoor ground (grass, slopes) with the plane-based height display; the IMU decides the mount, so it only affects
  what the card shows.
- New: Ask Molmo2 answers open with Molmo2's description of the target (image only, about 3.5 s more per answer) and, when
  there is no route, the reason from the map.
- Fixed 2026-11-12 (support surface left out while landed). Was: with `--lidar` every route fails on the bench. At 1.5 m the band is 0.5-2.3 m, so the bench under the
  parked drone (0.78 m, seen by the LiDAR, not the camera) puts the start inside a keep-out zone with 0.5 m² reachable.
  `--set map.band_below_m=0.5` lifts the band above it for bench questions; flight keeps the default 1.0 until you decide.
- Fixed 2026-11-12 (seen-free hover points first; unseen routes labelled a guess). Was: `planner.choose_standoff_goal` accepts hover points behind the target, in unseen space (the second monitor got one
  2 m past it): such a route can read as "ok" and end somewhere the camera never saw.
- Note: the console's `/mavros/tf_static` still says `base_link -> livox_frame` is identity. hybrid_nav does not read
  it, but anything in the console that does is wrong by this mount.

## Update 2026-11-06: Ask Molmo2 answers navigation questions with the exact commands

- New: README "Ask Molmo2". A navigation question ("how do I get to the person farthest from me?") is answered by
  Molmo2's point + yes/no, the depth map and A\*, as the drone's command sequence with its GUIDED setpoints; **Fly
  this route** starts the mission on that sighting. Console: questions and answers below the image (not on it), the
  Ask box right under the view, one action-log row per phase, map legend with the real colours, phone card order.
- Open: not yet tried on the drone (shadow flight test): check the routes against real outdoor objects.
- Open: on the camera view a route is drawn at flight altitude; with the camera at that altitude a leg flown
  straight away from it shrinks to a point. The map and the numbered commands are the reference.
- Improved 2026-11-12 (rules + validated Molmo2 reading, 94 % blind). Was: the question parser is rule-based English (about 60 phrasings tested); others fall back to asking Molmo2
  which object is meant (used only if the question names it) or to a plain Molmo2 answer.

## Update 2026-11-05 afternoon: the drone console (DRONE_CONSOLE.md)

- Items 1-2 below: on the X6 there is no NUC MAVROS to find. The CubeOrange+ is on **this Jetson's USB**
  (`/dev/serial/by-id/usb-CubePilot_CubeOrange+_…`) and the drone console's own MAVROS ("Start MAVROS" on
  http://127.0.0.1:8080/) opens it. At ~12:20 it simply had not been started.
- New blocker for live flight: that MAVROS loads no `setpoint_position` plugin (nor `gps_status`), so live setpoints
  would reach nobody. Adding it to the console's ArduPilot allowlist is a change in `~/console` (your call).
- Item 10: the console's RealSense has no post-processing filters; the blockiness is depth (fx 391) aligned onto
  colour (fx 604).
- New: the MID-360 in the map (`--lidar`), console recordings (`--source console_bag`), `check_drone_console.py`,
  `calibrate_lidar.py`. (The MID-360's Ethernet and mount: done 2026-11-10, see above.)

## Needs the drone outdoors (could not be done on the bench)

1. **The real drone link is untested.**
   - The Jetson (ROS 2 Humble) has never received `/mavros/*` from the drone's NUC (Jazzy) over the drone's
     network.
   - Run `bash scripts/check_drone_link.sh` first; it is read-only.
   - Things to check:
     - topics visible on domain 0
     - `/mavros/local_position/pose` at 20 Hz or more
     - `/mavros/state` connected
     - GPS fix
   - If the NUC uses a DDS profile or discovery server, the same variables must be exported before
     `flight_test.sh`.
2. **A MAVROS appeared inside the drone console container** (`/opt/ros/jazzy/.../mavros_node`, seen
   2026-11-05 ~10:30). It was not checked whether it is connected to the flight controller, or whether it
   duplicates the NUC's MAVROS. Two MAVROS nodes in `/mavros` on one graph would conflict; find out which one
   the drone uses.
3. **The shadow flight test has not been run** (`bash flight_test.sh --remote`), so none of these has been seen
   on real data:
   - real flight poses
   - the map outdoors
   - goals on real objects
   - the bearing approach to far targets
   - the stand-off from an object's edge
4. **Camera mount on the airframe**:
   - Measured only with the drone parked on the bench, assuming it stood level: 0.88 m above the floor, 0.8° down,
     -1.2° roll. These values are in `config/default.yaml`.
   - The offset from the flight controller (`camera.mount_xyz`, currently a guess) is still unmeasured.
   - Re-run `scripts/calibrate_floor.py --source ros` with the drone on level ground.
5. **Drone size**: `planner.robot_radius_m` = 0.55 m is an estimate of the X6 half-span including the props.
   Measure it.
6. **Telemetry rates on the NUC's MAVROS port**: if the pose arrives below 20 Hz, raise `SRn_POSITION` /
   `SRn_EXTRA1` (the live gate refuses anything below 10 Hz).
7. **ArduPilot's own fence and speeds**: `FENCE_RADIUS` must be at least the profile's geofence (25 m outdoors),
   otherwise its RTL ends missions. Match `WPNAV_*` to `config/sitl_extra.parm`.

   **2026-11-05 ~12:20**: the Jetson (WiFi `CPSL_tp_link_24`, 192.168.0.227) saw no MAVROS publisher. The
   `/mavros/*` topics existed only because the drone console subscribes to them, and the NUC did not show up on
   that network. `flight_test.sh --remote` was left running in shadow mode; it picks up MAVROS by itself once
   the NUC publishes.

## Left as your decision (needs sudo or your systems)

8. `sudo bash sudo_setup.sh --udp-buffers` is not applied. Socket buffers are back at 208 KB after the reboot,
   and the drone console's own profile expects 128 MB. hybrid_nav works anyway (compressed camera topics);
   raw images and the console's radar stream would benefit.
9. `--maxn` / `--clocks` are not applied (MODE_50W). They would speed up Molmo2 and YOLO, at a cost in power
   and heat.
10. **The console's RealSense depth looks smoothed** (blobby, probably post-processing filters in the console's
    realsense config). `docker exec` into the container was denied, so its settings were not read or changed.
    Crisper depth would sharpen the map and the object edges.
11. **Nothing starts automatically after a reboot**: the Molmo2 server and the stack run as transient user
    services. Start them by hand (`start_molmo_server.sh`, `start_nav.sh` / `flight_test.sh`). A persistent
    systemd unit needs `loginctl enable-linger` (sudo) if you want that.
12. **Another Claude session (track_fly)** shares the GPU. Its TensorRT builds can make the Molmo2 server fail
    to start (NvMap ENOMEM); wait for them to finish, then start Molmo2.

## Tuned on simulation only

13. The stand-off edge (depth-continuous surface, merged over views, 2.5 m radius) is on the conservative side.
    On the bench it put a chair's edge 0.86-0.94 m in front of Molmo2's point, so the drone would stop a bit
    farther away than asked. Check it against real outdoor objects.
14. The far-target step rules (4 m steps, only along a line the camera has seen free) are tested only in the
    simulated `far_field` world. Outdoors, check how far the "seen free" space reaches at 3 m altitude.
15. The YOLO handoff window (±5 frames) and the 20 s hold watchdog are reasoned values, not field-tuned.

## Not built (next features)

16. **Live commanding on the aircraft** (`--link mavros --live` + `HYBRID_NAV_ALLOW_LIVE=1`): tested only in
    ArduCopter SITL through MAVROS. Do it after the shadow test and the replays, tethered or netted, at 0.3 m/s.
17. **Indoor flight** needs visual-inertial odometry (no GPS indoors), e.g. Isaac ROS Visual SLAM fed to
    ArduPilot as external navigation.
18. **Exploration**: a target hidden from the start point is reported "not found"; the search only turns in
    place (apart from the bearing approach for far targets).
19. **A landing skill**: "open floor where a drone could land" plus a depth flatness check worked in the lab
    eval, but is not wired into a mission.

## Where things are

- Field procedure: README.md, "Shadow flight test".
- Results: `results/sim_missions/final5_*.json`, `results/calibration/`, `results/console_screens/`.
- Session notes for Claude: `~/.claude/projects/-home-cpsl-drone-vla/memory/project-hybrid-nav.md`.
