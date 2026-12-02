> **30 November 2026:** planning and following are now SUPER, on the drone and in Gazebo alike: [super.md](super.md).
> Anything here about the 2-D map, the viewpoint planner, `shadow_follow`, `gazebo_follow` or the `run_gazebo_jetson.sh` /
> `run_gazebo_shadow_drive.sh` scripts is history; that code was removed.

# Resume here (state at end of session, 12 November 2026)

## Native C++ sensor drivers (19 November 2026)

The user asked for the lower sensor layer "more low level, with C++, for better control" and chose native
drivers (not ports of the adapters), with the Python path kept and switchable. Everything is in
`docs/native-drivers.md`; snapshot `~/track_fly_ws/baseline/repo_2026-11-19_pre_native_drivers/`.

* New package `src/track_fly_drivers` (symlinked in `~/track_fly_ws/native/src`). `realsense_driver`
  (librealsense2 RSUSB build) and `mid360_driver` (Livox SDK2 or passive UDP) are selected with
  `shadow.launch.py drivers:=native`; the default stays `python`. The MID-360 driver maps the sensor clock
  onto the host clock instead of using arrival times: on an emulated sensor, stamps were within 0.35 ms
  of the truth against up to 33 ms for arrival stamps.
* Verified without devices only: the D435i was held by the console's realsense2_camera and the MID-360
  was unplugged. **Owed:** the five live checks at the end of `docs/native-drivers.md` (console sensors
  stopped), and the latency comparison before `drivers:=native` can become the default.

Read this first when continuing. To fly the shadow mode on the drone, follow
`docs/field-test.md`. Details and measurements are in
`docs/verification-2026-11.md`; the user-facing guides are
`docs/shadow-mode.md` and `docs/jetson-setup.md`; the contract the work
followed is `docs/jetson-shadow-plan.md`.

## Standing rule from the user

**Never send any command to the drone.** The stack computes and displays the
command (`/track_fly/shadow/cmd_vel`, dashboard on port 8097) and nothing else.
`src/track_fly/test/test_no_actuation.py` enforces this; MAVROS is launched with
a telemetry-only plugin allow-list. Keep it that way until the user explicitly
asks for live commanding.

## LiDAR-inertial odometry added (12 November 2026, afternoon)

The user asked for FAST-LIVO or FAST-LIO, whichever suits, added and verified, with the MID-360
unpowered that day ("I can turn it on later and you can continue working on it then").
Everything: `docs/lio.md`. Snapshot from before: `~/track_fly_ws/baseline/repo_2026-11-12_pre_lio/`.

* **FAST-LIO2** (not FAST-LIVO2: the D435i has no hardware trigger and a rolling shutter), pinned
  commit plus `patches/fast-lio-cc3c9e8-track-fly.patch`, built in `~/track_fly_ws/native`
  (`docs/jetson-setup.md`, step 3b). `shadow.launch.py lio:=shadow` runs it beside the vehicle pose;
  `vehicle:=lio` makes it the vehicle pose (no GPS needed). New: `track_fly/lio_odometry.py`,
  `track_fly/ros_lio.py` (`lio_adapter`), `config/fast_lio_mid360.yaml`, the dashboard's "LiDAR
  odometry" panel, `scripts/lio_sim/`.
* **Verified in simulation and on the recorded real scan**, not on the live sensor: 1.9 cm rms in a
  room, 4.2 cm over a 125 m flight, open ground refused. Runs `~/track_fly_ws/runs/lio/v1..v9`.
* Tests: 1,875 passed, 2 skipped.

**13 November:** FAST-LIO2 was run on the live MID-360 from the combined project
(`~/drone_vla/Agentic_Navigation/track_fly/docs/lio.md`, "Live on the real MID-360"): standing still for
240 s it stayed healthy, within 2.0 cm and 0.45 degrees. Items 1 (through the console's own driver), the
moving half of 2, and 3 below are still owed.

**Owed as soon as the LiDAR is powered** (`docs/field-test.md`, "LiDAR odometry: first run on the
real sensor"):

1. `ros2 topic hz /mavros/livox/imu` (200 Hz) and that `fast_lio` receives it from the console's
   Jazzy driver (the QoS could not be checked with the sensor off: the driver had no publishers).
2. `console:=live vehicle:=lio lio_voxel_m:=0.2` on the bench: healthy within 2 s, holds still, then
   the carry-around-and-put-back test and a tape-measured move.
3. A console bag that includes `/mavros/livox/imu`, for replay.
4. The real accelerometer bias (how far "up" is off at start) and the airframe's returns: `blind` is
   1.0 m in `config/fast_lio_mid360.yaml`; check that nothing of the airframe lies beyond it.
5. Outdoors: `lio:=shadow` during the first shadow flight, and how often "Weakest direction" drops
   over the real field.

Open: feeding this odometry to ArduPilot as external navigation is not built (and would need a
command path, which this package does not have by rule); FAST-LIO is GPL-2.0 and runs as its own
process.

## Flight-readiness review and simulated flight (12 November 2026)

The user asked for a thorough test that the stack still works once the drone is flying, fixing
and improving what turned up. Details and every number: `docs/verification-2026-11.md`,
"Simulated flight". Snapshot from before: `~/track_fly_ws/baseline/repo_2026-11-12_pre_flight_review/`.
Tests: 1,838 passed, 2 skipped (`python3 -m pytest` now also runs `tests/`).

* New simulated-flight test, `scripts/sitl_flight/` (README there): ArduCopter SITL + Track Fly's
  telemetry-only MAVROS + the real stack (domain 91, dashboard 8099), camera images and MID-360 scans
  generated from the true pose, a truth-driven pilot and operator, `--gps-glitch` for in-flight EKF
  jumps, `analyze_sitl_flight.py`. pymavlink lives in `~/track_fly_ws/pydeps/pymavlink`, photos in
  `~/track_fly_ws/sitl_flight/assets`. Valid runs: sf5 (before), sf6/sf8 (after), sf7/sf9 (GPS glitch).
* Fixed: per-point LiDAR motion compensation (`lidar_deskew`), LiDAR ground height for ranging, person
  shapes and the follower's height (`ground_estimate.py`, `/track_fly/lidar/ground`, `lidar_ground`),
  yaw-reset detection with the frame motion in the vehicle status (`last_reset`, announced at once),
  belief / home re-registration and LiDAR history clearing on resets, `tests/` in the default run,
  a guard test for the scripts that speak MAVLink (`tests/test_script_mavlink_guards.py`).
* Regression: Gazebo shadow-drive g12a 99.4 % tracking; live console camera 14.9 Hz, 134 ms p50.

Open after this review:
* Fly it: the first outdoor session is still the first real test of everything in motion
  (`field-test.md`). Measure the camera mount first.
* Lab console (not Track Fly): its MAVROS uses `system_id: 255`; check `FS_GCS_ENABLE` /
  `SYSID_MYGCS` before flying with it attached (`field-test.md`).
* Remaining LiDAR error while turning (p95 0.14 m) is mostly MAVROS pairing the latest ATTITUDE with
  each LOCAL_POSITION_NED; pose interpolation from `/mavros/imu/data` stamps could reduce it.
* The ranging node's TF buffer can interpolate one image's pose across an estimator jump; the
  tracker's gate rejects it, so it was left.

## MID-360 connected and tested live (10 November 2026)

Details and every number: `docs/verification-2026-11.md`, "Live sensor". In short:
`livox_adapter` ran on the real sensor through the console's driver, standing still
(850 of 850 scans, 0 rejected, 1.8 ms each). The LiDAR's mount was measured and is
now in `vehicle_mounts.yaml`: **upside down, yaw about 88 degrees**. The camera section
there is still a placeholder. A copy from before this work is in
`~/track_fly_ws/baseline/repo_2026-11-10_pre_livox/`. Tests: 1,771 passed, 2 skipped.
Open: a person walking in front of the drone (real-person LiDAR range against the D435i
depth), everything in motion (needs a real pose, so outdoors with GPS), airframe
returns in flight, and free space outdoors with the inverted view.

## Research review and on-device experiments (8 November 2026, afternoon)

Report: `reports/Drone person following research.md` (2024-2026 literature on re-ID, detectors and
trackers, ranging, aerial following and planning, VLA/VLMs and latency, mapped onto this stack, with a
prioritized roadmap); notes per topic in `research_notes/Drone person following research/`, including
`experiments_on_device.md` (what was measured here). Scripts `scripts/experiments/`, raw results
`~/track_fly_ws/bench/2026-11-08-research/`, Gazebo runs `~/track_fly_ws/runs/e1..e8`, downloaded
models and Market-1501 in `~/track_fly_ws/research_assets/` (README there lists sources and licences). Headlines:
* Hidden legs: YOLOv8n's box ends at the occluder (>99.5 %), so the feet cue reads hips/knees as feet.
  RTMPose-m (Apache-2.0, 2.2 ms TensorRT FP16) "no ankle >= 0.3 in the box" catches 95-99 % and wrongly
  refuses 1.5 % of walking pedestrians. Not implemented yet (highest value per effort).
* Identity: on Market-1501 look-alikes (histogram <= 0.25) the stack's histogram is worse than chance
  (AUC 0.20); a cross-domain OSNet x0.25 gets AUC 0.88, Market-trained models 0.98-0.99 in-domain.
  Cross-domain on MSMT17 NVIDIA ReIdentificationNet collapses (80 % mAP on Market, 4.6 % on MSMT17,
  look-alike AUC 0.45) and CLIP-ReID drops to AUC 0.74: pick re-ID on cross-domain and own-footage tests.
  Costs (TensorRT FP16, batch 1): CNN re-ID 1.4-4 ms, CLIP-ReID 10 ms. Molmo2-ER (lab vLLM) as
  verifier: 90 % look-alikes rejected, 78 % true matches accepted, 0.8 s.
* Latency: new opt-in `publish_on_measurement` (ros_tracker) and `control_on_target` (ros_shadow_follow),
  `run_gazebo_perception.py --event-driven`: camera->command 96 / 127 ms (p50 / p90) vs 160-170 / 216 ms
  with timers in Gazebo under load. Defaults unchanged; not yet in `shadow.launch.py`.
* Far people: a second detector pass on a 2x crop around the predicted position raises recall at the
  0.6 confirmation score from 44 % to 72 % (~17 m) and 10 % to 47 % (~29 m), +15 ms.

## Benchmark rundown (8 November 2026)

`docs/benchmarks/rundown-2026-11-08.md`: latency per stage, detector recall on 1,975 real
photos (incl. simulated partial views and distance), range accuracy under realistic
errors, a randomized identity stress test, closed-loop response quality (Gazebo runs
`b1`, `b2`, `b3` added), resources and software quality, with a prioritized list of what to
improve. Scripts in `scripts/benchmarks/`, raw results in `~/track_fly_ws/bench/2026-11-08/`.
New findings beyond the open items below: similarly dressed people (colour distance
0.25 or less) can take over the track or be adopted by the lost-person search; legs hidden
behind an object are read as feet (+24 to +52 % range); the follower's proposals stop
instantly on arrival and blip to zero for single cycles; capture-to-proposal latency is
about 190 ms median (100 ms of it in the camera driver path).

## Partial views, following beyond the view, intent display (6 November 2026)

The user asked for: following the person after they leave the camera's view
(the plan in `docs/following-beyond-view.md`), a dashboard that always shows
what the drone would do to reach the person, and tracking that does not need
the whole person (feet) in view. All of it is shadow-only; everything is in
`docs/following-beyond-view.md` (design, identity rules, tests, measured
results). In short:

* `monocular.py` partial-view ranging (LiDAR in the box, feet, apparent height,
  head height, width; full covariance) and body-part appearance;
  `lidar_ranging.py` (range inside a box), `lidar_person.py` (person-sized
  LiDAR shapes), `search_policy.py` (why lost, map-aware prediction, exit
  point, the search procedure).
* `belief.py` extensions, all off by default and on in `shadow.launch.py`
  (`partial_views:=true`): covariance-aware association, 0.45 confidence while
  tracking, direction-only updates, LiDAR position support up to 10 s (never
  identity), growing 20 s search, anchor match in the lost search.
* `shadow_gate.py`: SEARCH state, yaw lead and feed-forward, turn-first,
  hold-and-wait for an undetected standing person, `describe_intent()`;
  status v2 (`intent`, `search`, `loss`, `lidar_shapes`, `camera`).
* `planner.py`: the sight check counts the person's own cells up to
  0.3 + 0.15 m + 2 sigma (`terminal_margin_m`, `terminal_sigma_scale`; off by
  default). This was the main cause of the shadow follower's "no candidate
  satisfies route and visibility checks" HOLDs (25-35 % of the time before).
* Closed-loop simulation of the shadow follower: `scripts/run_gazebo_shadow_drive.sh`
  (Gazebo-only relay `ros_gazebo_shadow_drive.py`, guarded like the Gazebo
  follower; `test_no_actuation.py` updated to allow exactly that simulator
  topic), the `evasion` course, `scripts/analyze_shadow_drive.py`.
  `--legacy-shadow` reproduces the earlier behaviour for comparisons.
* Tests: 1,764 passed, 2 skipped on 6 November (108 new); new test files are
  listed in the doc, including the adversarial identity scenarios re-run with
  the shadow profile's belief options on (`test_belief_identity_shadow_profile.py`).

## Lab console integration (5 November 2026, afternoon)

Track Fly now reads the lab console (`~/console`, never modified) as a first-class
source: `shadow.launch.py console:=live` (or `console:=replay` for its recordings),
the `ros2 run track_fly console_check` pre-flight command, the `console_link`
dashboard panel and `ros2 run track_fly estimate_mounts`. Details, measurements and how to undo it:
`docs/console-integration.md`. The console recording `test_1` was the first real
MID-360 data through `livox_adapter` (10 Hz, 0 rejected); in it the MID-360 was
**upside down**, which `vehicle_mounts.yaml` does not declare.

## Where things are

| What | Where |
| --- | --- |
| Repository (not a git repository yet) | `~/drone_vla/yolo_fast_livo_UAV` |
| Pristine copy from before this work | `~/track_fly_ws/baseline/repo_2026-11-04/` (`diff -ru` against it) |
| Copy from before the 6 November changes | `~/track_fly_ws/baseline/repo_2026-11-06_before_search/` |
| Native ROS 2 Humble workspace | `~/track_fly_ws/native` (vision_msgs, ros_gz bridge for Harmonic, patched SUPER in `src/SUPER`, `track_fly` symlink-installed) |
| Detector model and engines | `~/track_fly_ws/models/` (yolov8n.onnx, FP16/FP32 TensorRT engines with sidecars) |
| Simulator | Gazebo Harmonic installed natively from the OSRF apt repository (`docs/jetson-setup.md`, step 4); no container anywhere |
| Gazebo-side helpers (ray relay, actor pose plugin) | `~/track_fly_ws/gz-helpers/`, compiled by `scripts/run_gazebo_jetson.sh` on first use |
| Gazebo runs | `~/track_fly_ws/runs/` (h18 archived in `docs/recordings/gazebo_jetson_full_route_h18/`; h1-h29 used the earlier container arrangement, later runs are native) |
| ArduPilot SITL verification result | `~/track_fly_ws/verify/ardupilot_sitl.json` |

## How to pick up

```bash
source /opt/ros/humble/setup.bash && source ~/track_fly_ws/native/install/setup.bash
cd ~/drone_vla/yolo_fast_livo_UAV
# tests (about 3 minutes): 1,875 passed, 2 skipped on 12 November (afternoon, with the LiDAR odometry)
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src/track_fly:$PYTHONPATH PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  python3 -m pytest -q -p no:cacheprovider
# one closed-loop Gazebo run (about 3 minutes, all native), dashboard on http://127.0.0.1:8097/
scripts/run_gazebo_jetson.sh ~/track_fly_ws/runs/<new-name>
# shadow mode on the bench, no hardware
ros2 launch track_fly shadow.launch.py camera:=webcam vehicle:=bench lidar:=bench
# closed loop of the SHADOW follower in Gazebo (simulator only; about 3.5 minutes),
# earlier behaviour with --legacy-shadow, then measure and tabulate
scripts/run_gazebo_shadow_drive.sh ~/track_fly_ws/runs/<new-name> --dashboard-port 8099
scripts/analyze_shadow_drive.py ~/track_fly_ws/runs/<new-name> > ~/track_fly_ws/runs/<new-name>.analysis.json
scripts/summarize_shadow_drive.py ~/track_fly_ws/runs/*.analysis.json
# simulated FLIGHT of the whole stack (ArduPilot SITL, about 4 minutes), then measure it
scripts/sitl_flight/run_sitl_flight.sh ~/track_fly_ws/runs/<new-name> --ground-offset-m -0.25
scripts/sitl_flight/analyze_sitl_flight.py ~/track_fly_ws/runs/<new-name> --json ~/track_fly_ws/runs/<new-name>.analysis.json
```

Runs of 6 November: `~/track_fly_ws/runs/s1..s6, f1..f9` (with `.analysis.json`
beside each); results in `docs/following-beyond-view.md`. Another session kept
two shadow stacks running on this machine (live console on domain 0, dashboard
8097; `test_1` replay on domain 77, dashboard 8098). They were started before
the 6 November changes and run the old code until restarted; leave them to
their owner and use other ports and domains.

Before trusting a Gazebo timing, check `uptime`: another project on this
Jetson (`~/drone_vla/hybrid_nav`, plus a vLLM server) often loads 6-24 cores,
and the first-turn failures correlate with it. After any run,
`pgrep -af 'gz sim|parameter_bridge|track_fly'` should list nothing.

After changing SUPER's source, rebuild with
`colcon build --packages-select super_planner` in `~/track_fly_ws/native`,
then regenerate the matching patch in `patches/` and re-check that the series
in `docs/gazebo-follow-controller.md` applies to a clean checkout and reproduces
the tree (the last two patches were produced this way).

## Open items, most useful first

0. **New since 6 November** (details in `docs/following-beyond-view.md`):
   * **Record a console bag with a person walking out of view** (camera, MID-360,
     MAVROS) and replay it with `console:=replay`: `test_1` has nobody in it, so
     LiDAR ranging of a real person (`lidar_ranging.py`) and the LiDAR person
     shapes are verified only on synthetic clouds and in Gazebo so far.
   * **Open space**: on the spiral the shadow follower still held 17-39 % of the
     time ("no candidate satisfies route and visibility checks") because the
     returns-only map has no observed-free route towards a far person (item 7);
     check how much free space the real MID-360 provides before changing this.
   * **Hover while given up**: in NO_TARGET the proposal is zero; it does not
     move away from someone walking up (the simulated person walked through the
     hovering rig twice). Consider a keep-out retreat from LiDAR person shapes in
     every state for an autonomous future.
   * Person-size priors (1.70 m, 0.50 m) are population values; check image-cue
     ranges against the LiDAR range on real people.
   * The plan's explicit "route leaves the camera view" planner penalty was not
     added: yaw is independent of the route, and the yaw lead, feed-forward and
     turn-first cover it; revisit if live logs show the person leaving the frame
     during route changes.

1. **First-turn occlusion under load** (runs h19, h28, h29, and native h31). The drone lags in
   planning and SUPER holds at the first right turn and a pillar hides the
   person. Ideas: make the viewpoint planner prefer viewpoints that keep the
   sight line clear through the predicted turn; shorten SUPER
   acknowledgement holds; measure with the other project stopped to separate
   load from algorithm.
2. **Rebase-start recovery not yet exercised live.** The SUPER patch that
   starts from the nearest usable cell within 0.6 m
   (`patches/super-2ad3419-rebase-start-recovery-follow-on.patch`) is built and
   reproducible, but the condition did not occur in the four runs after it.
   Search new runs' `super.log` for "starting ... m away".
3. **Livox on real hardware.** Live standing-still operation is done (section above). What is left
   needs a moving vehicle with a real pose or a person in view; see that section. The console's
   driver owns the sensor, and no native driver is installed on the host.
4. **Measure the airframe.** The camera section of `src/track_fly/config/vehicle_mounts.yaml` holds
   placeholders (camera pitch especially affects RGB-only range). With the drone on
   flat ground, `ros2 run track_fly estimate_mounts --live --out <file>` measures camera and LiDAR tilt
   and height. Tape-measure both translations; the LiDAR's x, y and z in that file are relative to the
   camera's placeholder translation, so they must be redone together. Re-check the LiDAR yaw level,
   with walls or posts in view. Also set `vehicle_radius_m` and `known_free_radius_m` from the real
   Aurelia X6.
5. **Real vehicle telemetry.** Raise `SR0_POSITION` and `SR0_EXTRA1` to 20 on
   the CubeOrange+. If MAVROS runs on another computer (the drone's NUC),
   synchronise clocks. The console's MAVROS usage on domain 0 has
   `/mavros/local_position/pose` subscribers; the adapter needs
   `/mavros/local_position/odom` (standard MAVROS publishes it).
6. **Own RealSense node on the device**: verified only with recordings and a
   webcam, because the console's `realsense2_camera` held the D435i.
7. **Shadow follower in open spaces**: with a returns-only LiDAR, space is
   known free only along rays that hit something, so it often holds with "no
   reachable viewpoint" far from structures. This is deliberate (unknown is
   never free); revisit if it limits what the user sees in flight.
8. Housekeeping: the repository has no git history yet; earlier docs still
   describe the Orin Nano/PX4/Jazzy plan in places (`GOAL.md` starts with the
   current steering).
