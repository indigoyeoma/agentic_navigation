# hybrid_nav: Molmo2 picks the goal, classical layers fly there

A navigation stack for the Aurelia X6 with a Jetson AGX Orin, built around one rule:
**the VLM decides *what* and *where*; mapping, A\*, the safety filter and ArduPilot decide *how*.**

```
 Mission logic   on events   state machine: SEARCH -> CONFIRM -> [operator approval] -> APPROACH -> HOLD -> [RETURN -> LAND]
 Molmo2-ER       ~1 Hz       points at the target in the image; pixel + depth + pose AT CAPTURE -> 3D goal in the world
 YOLO + track    30 Hz       YOLO26 (TensorRT FP16) + ByteTrack; keeps hold of a detectable target between Molmo2 calls
 Depth -> map    10 Hz       3D log-odds voxels from the RealSense, collapsed to the drone's flight band
 A* planner      2-10 Hz     8-connected A* on an inflated costmap + line-of-sight smoothing + corner-safe carrot
 Safety filter   10 Hz       geofence, leash, stale pose/camera/map -> brake, segment clearance -> brake
 ArduPilot       400 Hz      GUIDED position + yaw setpoints (MAVROS on the drone's NUC, or MAVLink to SITL)
```

Nothing in this project commands the real drone by default. The bench and on-drone (MAVROS) modes only compute,
display and log what they would do; the simulator modes command only a simulated vehicle; live commanding through
MAVROS is locked behind three separate switches (see [Live flight](#live-flight-not-done-yet)).

**Open items** (what is not done yet, and why): see [TODO_NEXT.md](TODO_NEXT.md).

**The drone console** (the lab's `~/console`, on this Jetson) owns the flight controller, the RealSense and the
MID-360; hybrid_nav reads them. Its MAVROS (not a NUC's) is the drone's, and it cannot take live position
setpoints yet. See [DRONE_CONSOLE.md](DRONE_CONSOLE.md): `scripts/check_drone_console.py`, the MID-360 in the map
(`--lidar`), and console recordings (`--source console_bag`).

## Shadow flight test (the first field test)

The drone flies under the pilot's control as usual. On the Jetson, the stack follows the flight (MAVROS poses from
the NUC + the RealSense), runs the missions you start in the console, and shows and logs every action it **would**
command. Nothing is sent: in shadow mode no publisher on `/mavros/setpoint_position/local` even exists.

**At the desk, before going out** (everything below has been run here):

1. `bash scripts/run_tests.sh`: all 119 tests pass (~5 min).
2. Rehearse the whole field procedure against a simulated drone. ArduCopter SITL and the same MAVROS the NUC runs
   are on an isolated ROS domain, and a scripted pilot flies whatever the console proposes:
   ```bash
   bash scripts/sitl_mavros_env.sh venv/bin/python scripts/sim_drone.py --fly follow      # terminal 1
   bash flight_test.sh --rehearsal --source sim --world config/worlds/far_field.yaml      # terminal 2
   ```
   Open http://127.0.0.1:8094/ and start *Go to an object* with target `red box`. The box is ~21 m away, beyond
   depth range. The drone advances along the bearing Molmo2 gives, gets depth at ~8 m, and hovers 3 m from the
   box, while the console counts 0 setpoints sent. Stop with `bash stop_nav.sh`, then Ctrl-C in terminal 1
   (the pilot lands).

**In the field:**

1. Power up, press **Start MAVROS** on the drone console page (http://127.0.0.1:8080/: on the X6 its MAVROS, on this
   Jetson, owns the CubeOrange+), then check that the stack sees it: `bash scripts/check_drone_link.sh` (and
   `bash scripts/ros_env.sh venv/bin/python scripts/check_drone_console.py` for the console side). It is
   read-only and reports, for each MAVROS topic, whether something actually publishes it (the drone console
   subscribes to them, so they exist even when MAVROS is off), `/mavros/state`, the pose rate (needs ≥ 20 Hz) and the setpoint
   topic's publisher count (0). If the NUC uses a DDS profile, discovery server or another `ROS_DOMAIN_ID`,
   export the same variables in the shell first; `start_nav.sh` passes them to the service.
2. Start the stack: `bash flight_test.sh` (outdoor profile, recording on). It first starts the Molmo2 server and
   waits for it (`scripts/start_molmo.sh`; right after a boot the first start can fail its memory check, so it
   retries). Add `--remote` to watch from a laptop
   or phone on the same network. It prints a `http://<jetson-ip>:8094/?token=...` link; open that once.
   Alternatively use an SSH tunnel: `ssh -L 8094:127.0.0.1:8094 cpsl@<jetson-ip>`, then http://127.0.0.1:8094/.

   **Camera**: after a boot, the drone console (docker `console-console-1`) runs its own RealSense node, and only
   one program can open the camera. `flight_test.sh` notices that and reads the console's topics instead
   (`--source ros`, `/mavros/realsense/...`, JPEG colour + PNG depth). Measured on 2026-11-05: 15 fps, 0 frames
   dropped, 9 ms decode, 0.16 s from capture. If no RealSense node is running, it opens the camera itself (USB,
   30 fps); `--camera ros|realsense` forces one or the other. Uncompressed ROS images lose most frames over UDP
   with this host's current 208 KB socket buffers (2.6 fps measured). `sudo bash sudo_setup.sh --udp-buffers`
   raises the limit to 128 MB, which the console's own Fast DDS profile also expects.
   **If the camera does not come up** (`camera: waiting for frames ...` lines): they say why. The usual one
   outdoors (2026-11-12) is "the RealSense colour stream has stopped": the D435i's RGB USB stream stalled inside
   the drone console's driver. Restart the sensors on the drone console page (port 8080: **Stop sensors**, then
   **Start sensors**); `flight_test.sh` waits 180 s for the camera and carries on by itself. A stall during the
   flight shows in the Preflight card (Camera, `stalled`) and in logs/hybrid-nav.log. The many `sequence size
   exceeds remaining buffer` lines are harmless (Humble cannot read the Jazzy console's node names).
   To see for yourself that Molmo2 works: use **Ask Molmo2** in the console (it works before the drone's pose
   arrives) and the *What Molmo2 saw* tab, or run `bash scripts/ros_env.sh venv/bin/python scripts/molmo_check.py
   --targets "orange cone,car"`.
3. Check the **Preflight** card (or run `venv/bin/python scripts/preflight.py`):
   * the banner must read **SHADOW**
   * the flight controller must show as connected
   * pose at ≥ 20 Hz
   * GPS 3D fix and ≥ 8 satellites
   * camera at 30 fps, Molmo2 ready
4. Fly. Missions worth trying, while the pilot keeps control:
   * *Survey*: answers at each heading (the pilot can yaw slowly).
   * *Go to a point* (no VLM): e.g. 8 m north. The path and setpoints show where it would fly.
   * *Go to an object* on something distinctive placed in the field (an orange cone, a box, a car). Approve
     the goal when the green cross is on the right object.
   * The pilot may fly the proposed actions by hand (in LOITER/POSHOLD) to see the mission progress through
     APPROACH → HOLD → DONE.

   Watch **Action now** (what it wants this instant, with a direction dial), the **Action log** (everything it
   would have commanded), the map (path, setpoint and heading, geofence), and *What Molmo2 saw*.
5. Afterwards: `bash stop_nav.sh`. For each run, `venv/bin/python scripts/flight_report.py` (the newest run, or
   pass its folder) writes `report.html` next to the run's logs: the track flown vs. the proposals, goals, Molmo2
   answers, clearance and the action log. Replay the recording through the console on the bench:
   `bash start_nav.sh --source replay --replay results/runs/<day>/<run>/recording`.

`flight_test.sh` refuses `--live` and other links. It unsets `HYBRID_NAV_ALLOW_LIVE` and runs MAVROS in shadow
mode, so nothing it starts can command the drone.

## The console (http://127.0.0.1:8094/)

| Panel | Shows |
|---|---|
| banner | **SHADOW** (nothing is sent), **SIMULATOR**, or **LIVE** (flashing red) |
| header pills | flight controller (connected, mode, armed), camera fps, Molmo2 busy/idle, YOLO rate, GPS fix and satellites, battery, Jetson power mode / memory / temperature |
| View | camera with YOLO tracks, the latest Molmo2 point re-projected into the current view, the goal, the planned path (magenta), the route of your last question (cyan) and the current action. *Depth* shows the depth image. *What Molmo2 saw* shows the exact frame Molmo2 last answered about, with its points (yellow = the one used) and an answer's route with its command numbers; what was asked and answered is written in the caption and the Ask card right below the image, not on it |
| Map | top-down, north up, 10/20/40/70 m: obstacles, keep-out zone, unseen space, A\* path, the setpoint it wants with a heading arrow, the flown track, a dashed bearing to a target beyond depth range, the geofence, and the route of your last question (dashed, numbered by command; hidden while a mission flies). The legend under it shows the real colours |
| Action now | the current action in words ("Follow path: fly 1.1 m forward; turn right 4 deg ..."), forward/left/up/turn numbers, a direction dial, and its status: SHADOW (not sent) / SENT / BLOCKED / DISENGAGED. In shadow mode it also says whether the drone *would* have accepted it if live (connected, armed, GUIDED, pose fresh and ≥ 10 Hz) |
| Mission | state strip (SEARCH → CONFIRM → APPROVE → APPROACH → HOLD ...), goal, the far-target bearing, Start/Stop, **Approve / Reject** |
| Action log | what it would command, one row per phase: consecutive ticks with the same mission state, verb and status are merged into one row with its duration ("Fly to target: 6.4 → 0.4 m to go", "Search: turn left, up to 40°", "Wait for approval", "Stopped, holding"); the newest row shows the live action, every row the setpoint |
| Live charts | last 2 min: distance to goal, obstacle clearance, how far the proposed setpoint is ahead of the drone, speed |
| Preflight | the checklist above, with hints for anything not green |
| Ask Molmo2 | right below the view. Navigation questions ("how do I get to the person farthest from me?", "where is the exit sign?", "fly 2 m left", "is the path ahead clear?") are answered with the exact commands the drone would fly, each with its GUIDED setpoint, and **Fly this route** starts the mission that flies it; other questions get a short Molmo2 answer, with any points it makes drawn and measured. Example chips, the earlier answers, and a transcript of exactly what Molmo2 was asked and answered. See [Ask Molmo2](#ask-molmo2-navigation-questions-get-the-exact-commands) |
| Details | pose, rates, plan, safety filter, setpoints sent / not sent, the run folder, flight controller messages (STATUSTEXT), and **Report (this run)**: the post-flight report so far, built on demand (~2 s) |

Screenshots of the bench console (shadow, camera via ROS, a goal waiting for approval):
`results/console_screens/console_bench_desktop.png` and `console_bench_phone.png`; with an answered navigation question:
`console_ask_desktop.png` and `console_ask_phone.png`. On a phone the cards come in the order Action now, Mission,
View, Ask Molmo2, Map, Action log, then the rest. `http://127.0.0.1:8094/#ask=<id>` opens one answer and its frame.

## Ask Molmo2: navigation questions get the exact commands

Asked "how to get to the person farthest from me", Molmo2 on its own answers in words ("navigate through the room ...
moving around the table") and, asked for commands, guesses them: on 2026-11-06 it answered "1. turn left 30 degrees
2. fly forward 5 meters ..." for a person on the **right** of the frame. Its pointing is what it does well. So the
console answers a navigation question the way a mission flies, each layer doing its own job (`hybrid_nav/ask.py`):

1. **Read the question** (rules, no model): the intent and the target, "me" read as the camera ("the person farthest
   from me" -> "the person farthest from the camera").
2. **Molmo2 points** at the target, then answers "Is there a ... in this image? Answer yes or no." A target it
   marks but then denies is not routed (pointing invents ~1 in 24 absent objects).
3. **Depth and the pose at capture** lift the point to 3D.
4. **The map and A\*** (the mission's planner, margins and stand-off from the object's near edge) give the shortest safe
   route at the flight altitude.
5. **The route as commands**, in the order the drone flies them (yaw first: it faces where it flies): climb, turn,
   fly forward, ..., face the target, hold. Each has the GUIDED setpoint at its end (local ENU, what
   `/mavros/setpoint_position/local` takes) and a time at the configured speeds.

| You ask | You get |
|---|---|
| how do I get to X / best route to X / fly to X / take me to X / what commands get me to X | the route as commands; **Fly this route** starts a `goto_object` mission that begins on this very sighting (it re-confirms it, asks for approval, re-plans as the map grows) |
| where is X / how far is X / find X / can you see X | distance, side, height, and the route there |
| fly 3 m forward / move 2 m left / climb 1 m / turn left 90 / fly home | the move checked against the map (blocked moves end at the nearest safe point, and say so) |
| is the path ahead clear? / any obstacles ahead? | the depth map's measurement (how far the drone can fly straight ahead) and Molmo2's view |
| how far is it? / how do I get there? (right after a question about X) | the same about X ("it" taken as X, shown) |
| anything else | a short Molmo2 answer; points it makes (e.g. counting) are drawn and given distances |

Navigation wording without a destination the rules can read ("what is the optimal route?") asks Molmo2 which
object is meant, and uses the reply only if the question names it (it answered "Office"); otherwise the console asks
which object. Questions run before the mission's next Molmo2 request (never "busy"). Every answer is logged to the
run's `asks.jsonl` and listed in the post-flight report.

**Changes of 2026-11-12** (after "it says it can't reach things it can"):

* **Reachable hover points.** The hover point next to a target used to be the free spot nearest the drone, reachable or
  not; one in a pocket (between a desk and a chair) made A\* answer "no collision-free path" although other spots were
  reachable. Now only spots A\* can reach count (`planner.reachable_mask`, `approach_goal`), seen-free ones before
  unseen ones (no more hover points behind the target), and if none of the 2.0-3.5 m rings is reachable the nearest
  reachable spot up to 3 m farther is used and said so. Missions choose the same way. "Why there is no route" counts
  reachable spots instead of implying there are none.
* **The bench pose levels itself** (`hybrid_nav/bench.py`, `link.bench_autolevel`, on by default with `--source ros` /
  `realsense` and no flight controller): every 2 s the floor plane is fitted in the depth image and, once three fits
  agree, the parked drone's roll, pitch and height are set from it and the map is rebuilt. Measured: the drone tilted
  7 deg at 1.02 m (configured: level, 0.88 m) had put floor into the obstacle band; later it stood on the floor, 0.15 m.
  The Preflight card's **Bench pose** row shows the measurement, or that the camera is being moved.
* **The surface a parked drone stands on** (the bench under it, seen by the MID-360) is left out of the flight band while
  the drone is on the ground (`VoxelMap.support_mask`): taller things on it, and everything not connected to it, stay
  obstacles. On the bench, missions and answers both plan at the flight altitude.
* **Routes through unseen space are a guess and say so**: status *guess: unseen space*, "No way to the X through space
  the camera has seen. A guess through unseen space: ...". With the camera alone the drone often sees only a narrow
  cone; a mission turns to look before each leg.
* **Reading the question.** Rules first (now 100 % on moves, home, go-to and locate questions of two labelled sets); what
  they read as no command is read once more by Molmo2's language model, text only, constrained to one slot line, and
  kept only if the question supports it (an amount the operator wrote, a target made of its words). Parser accuracy on
  a blind set of 90 questions: 51 % -> 94 %; on the 165-question review set 62 % -> 95 %; about 0.6 s per reading, only
  for those questions. A move without an amount ("fly forward", "go higher") asks for it instead of getting prose.
* **Follow-ups** ("how do I get there?") reuse the previous answer's checked sighting (re-pointing had picked a different
  orange object), and an extracted destination keeps the question's qualifier ("second monitor *on the left side of the
  room*").
* **Free questions about something absent** ("what is the person doing?" in an empty room: Molmo2 described a person)
  are checked first with the yes/no question; "not seen" if the answer is no.

Tools: `results/ask_probe_20261112/probe.py` runs the stack in-process on the live sensors and saves, per answer, the
record, the frame with points, the map and the exact costmap (stop `hybrid-nav` first: it builds its own stack).

**Measured live on the bench, 2026-11-06** (real Molmo2-ER, camera via the drone console, shadow): route questions
3.3-3.9 s (point ~1.9 s + yes/no ~1.3 s); free questions ~3.4 s with the brevity instruction instead of ~7 s; "how
many chairs" 4.3 s with 4 points measured in 3D; "is the path ahead clear?" said blocked after 1.2 m (the table),
Molmo2 agreeing. A backpack that had been moved was rejected by the yes/no check instead of routed. **Fly this
route** on the chair answer went INIT -> CONFIRM (on the question's sighting, no search) -> WAIT_APPROVAL, 0 setpoints
sent. `tests/test_ask.py` (21 tests) covers the parser, the commands' geometry, the priority slot, the console API and,
in the simulator, the route to the red box around the wall and **Fly this route** reaching APPROACH.

## Quick start

```bash
cd ~/drone_vla/hybrid_nav
bash start_nav.sh                       # bench: RealSense + Molmo2 + YOLO, shadow mode -> http://127.0.0.1:8094/
bash stop_nav.sh
```

Open the console in Firefox on the Jetson. Pick a mission (e.g. *Go to an object*, target `chair`), press **Start**.
Molmo2 finds the target, confirms it with a second sighting, the goal and the A\* path appear on the camera view
and the map, and the mission waits for **Approve goal**. On the bench nothing moves; the console shows the setpoints
the drone *would* get.

Other ways to run it (all take `--mission goto_object --target "red box" --no-approval` to start right away):

| Command | What it is |
|---|---|
| `bash start_nav.sh` | bench, parked drone, RealSense, nothing commanded |
| `bash start_nav.sh --source ros` | the same, reading the camera from the drone console's RealSense topics (when the console owns the camera, as it does after a boot) |
| `bash flight_test.sh [--remote]` | shadow flight test on the drone (see above): MAVROS link in shadow mode, outdoor profile, recording |
| `bash start_nav.sh --link mavros` | on the drone: poses from MAVROS on the NUC, proposals published on `/hybrid_nav/setpoint_proposed` and `/hybrid_nav/path` (shadow) |
| `bash start_nav.sh --source sim --world config/worlds/open_field.yaml --link kinematic` | simulated world + built-in test vehicle; Molmo2 looks at rendered frames |
| `bash start_nav.sh --source sim --world config/worlds/open_field.yaml --link mavlink` | the same with ArduPilot SITL flying (`bash scripts/sitl.sh` in another terminal) |
| `bash start_nav.sh --record` | also saves RGB-D + poses (lossless) for replay |
| `bash start_nav.sh --source replay --replay results/runs/<day>/<run>/recording` | re-run the stack on a recording |
| `bash start_nav.sh --source ros --lidar` (or `flight_test.sh --lidar`) | also map with the drone console's MID-360 ([DRONE_CONSOLE.md](DRONE_CONSOLE.md); its mount was measured on the bench) |
| `venv/bin/python scripts/run_nav.py --source console_bag --bag ~/console/data/bags/test_1 --lidar --config config/console_test_1.yaml` | a drone-console recording (colour, depth, LiDAR, MAVROS poses if recorded), no ROS needed |

`start_nav.sh` stops the Molmo console (only one program can open the RealSense) and starts the Molmo2 model
server if it is not running. Logs: `logs/hybrid-nav.log`; every run writes `results/runs/<day>/<time>_<tag>/`
(`events.jsonl`, `sightings.jsonl`, `ticks.jsonl` at 2 Hz, `summary.json`, `config.json`), all power-cut safe.

## Layout

| Path | What |
|---|---|
| `hybrid_nav/geometry.py` | frames (ENU world, FLU body, optical camera), pose buffer with interpolation, camera mount |
| `hybrid_nav/camera.py` | RealSense source (auto-restart if it drops off USB), ROS source (the console's RealSense topics), replay source |
| `hybrid_nav/detector.py` | TensorRT YOLO runner, ByteTrack, Molmo2-to-track handoff |
| `hybrid_nav/mapping.py` | 3D voxel map (numba DDA ray casting), rolling window, flight-band projection |
| `hybrid_nav/planner.py` | costmap, A\* (numba + Python reference), smoothing, stand-off goal, carrot follower |
| `hybrid_nav/vlm.py` | Molmo2 skills (async worker with a priority slot for operator questions), lifting points to 3D at capture time |
| `hybrid_nav/ask.py` | operator questions ("Ask Molmo2"): the question parser, Molmo2 pointing + yes/no, route from the map and A\*, the route as commands; answers logged to `asks.jsonl` |
| `hybrid_nav/mission.py` | mission state machine (incl. the bearing approach for targets beyond depth range) |
| `hybrid_nav/safety.py` | final setpoint filter |
| `hybrid_nav/fc_link.py` | links: bench (none), kinematic, MAVLink (SITL only), MAVROS (shadow / live), replay |
| `hybrid_nav/stack.py` | threads and rates, logging, pilot-takeover detection, preflight checks |
| `hybrid_nav/actions.py` | every setpoint as an action in words + numbers, with SHADOW / SENT / BLOCKED status |
| `hybrid_nav/console.py` + `console.html` | web console and JSON API (localhost, or token-protected on the network) |
| `hybrid_nav/drone_console.py` | the lab's drone console, read-only: who owns MAVROS, which plugins it loads, what it publishes; Preflight rows |
| `hybrid_nav/lidar.py` | the MID-360 as a second map sensor: parsing, mount, rays, mount guard from its IMU or the ground (`--lidar`) |
| `hybrid_nav/console_bag.py` | drone-console recordings (MCAP) without ROS: colour, aligned depth, LiDAR, poses |
| `scripts/check_drone_console.py`, `scripts/calibrate_lidar.py`, `scripts/calibrate_lidar_camera.py` | read-only console check (+ D435i calibration capture); LiDAR roll, pitch and height from its IMU and the ground; LiDAR yaw against the depth camera |
| `hybrid_nav/sim/world.py` | GPU-rendered RGB-D test worlds, exact-geometry Molmo2 stand-in |
| `hybrid_nav/sim/sitl.py`, `sim/vehicle.py` | ArduCopter SITL + MAVROS as child processes; scripted pilot |
| `flight_test.sh`, `scripts/preflight.py`, `scripts/flight_report.py` | shadow flight test, checklist, post-flight report |
| `scripts/sim_drone.py`, `scripts/sitl_mavros_env.sh` | simulated drone for rehearsals; isolated ROS domain wrapper |
| `scripts/molmo_check.py` | evidence that Molmo2 works on the live camera: points (with an absent-object control), yes/no, a question; annotated image in `results/molmo_checks/` |
| `scripts/start_molmo.sh` | start the Molmo2 server and wait until it answers (retries after a fresh boot) |
| `scripts/check_drone_link.sh` | read-only check that the Jetson sees the NUC's MAVROS (topics, state, pose rate) |
| `scripts/run_all_suites.sh` | the real-Molmo2 scenario suite on all three vehicles (~45 min) |
| `config/default.yaml` | every parameter, with units and reasons |
| `config/worlds/*.yaml` | simulator worlds (`open_field`, `lab_room`, `far_field`) |
| `scripts/` | run, benchmarks, evaluations, calibration, export, SITL |
| `tests/` | unit, flight-feature, closed-loop simulation, MAVLink and MAVROS tests (`bash scripts/run_tests.sh`) |

## Measured on this Jetson

AGX Orin, JetPack 6.2, MODE_50W (816 MHz GPU), Molmo2-ER FP8 on vLLM (from `../Molmo_testing/server`).

**Loop rates, live on the bench** (RealSense 640x480 @ 30 fps, Molmo2 + YOLO26s + map + planner in one process,
`bash start_nav.sh`): camera 30 fps; perception thread 30 Hz (~20 ms per frame, of which YOLO26s + ByteTrack ~15 ms
at the low GPU clock the governor picks for this load); 3D map 10 Hz (12-18 ms per update, ~18k rays); control loop
10 Hz (~10 ms incl. the costmap rebuild). CPU/GPU ~50 °C, 12 GiB RAM free with Molmo2 loaded.

**CPU**: the whole stack (camera via ROS at 15 fps, YOLO, map, planner, console) uses ~60% of one core.
Until 2026-11-05 it used ~650%: numpy's OpenBLAS thread pool busy-waits when several threads call it. The
entry scripts and `start_nav.sh` now set `OPENBLAS_NUM_THREADS=1` (same loop rates).

**Detector** (`scripts/bench_detector.py`, 60 recorded lab frames, 200 timed frames per case after a 2 s warm-up,
`results/bench_detector.json`; GPU clock recorded per case, see the note):

| Model | our TensorRT runner | Ultralytics on the same engine | Ultralytics PyTorch FP16 | detections / lab frame |
|---|---|---|---|---|
| YOLO26n | **4.2 ms** (714 MHz) | 11.3 ms (306 MHz) | 36.8 ms (306 MHz) | 0.02 |
| YOLO26s (default) | **5.5 ms** (816 MHz) | 12.3 ms (408 MHz) | 38.8 ms (306 MHz) | 0.68 (finds the chairs) |
| YOLO11n | **10.0 ms** (306 MHz) | 12.4 ms (306 MHz) | 33.5 ms (306 MHz) | 0.55 |
| YOLO11s | **10.2 ms** (510 MHz) | 15.7 ms (306 MHz) | 32.7 ms (306 MHz) | 0.52 |

Our runner returns exactly the same boxes as Ultralytics' predictor (precision = recall = 1.0 on all 4 models).
Note on the clocks: the Jetson's GPU governor sets the clock from the load. Our runner keeps the GPU busy, so it
runs at a higher clock; Ultralytics' predictor spends most of each frame in Python, so the GPU idles at 306-408 MHz.
At the same clock (YOLO11n, 306 MHz) our runner is 19% faster; end to end it is 2-3x faster for YOLO26.
Pinning the clocks (`sudo bash sudo_setup.sh --clocks`) would make every number the full-clock one; in the running
stack (30 Hz, light load) the governor holds ~306 MHz and a YOLO26s frame takes 13.6 ms (5.6 ms at 816 MHz).
YOLO26s is the default: slightly slower than YOLO26n (5.5 vs 4.2 ms here; 9.9 vs 8.6 ms in a first, shorter
run) but it actually detects objects in the lab, where YOLO26n found almost nothing.
YOLO and Molmo2 share the GPU: with YOLO26n at 30 Hz, a Molmo2 point request goes from 1.33 s to 1.54 s (+15%)
and a YOLO frame from 3.9 ms to 8.8 ms (still far inside the 33 ms frame budget).

**Mapping and planning** (`scripts/bench_nav.py`, rendered lab-room depth, `results/bench_nav.json`):

| Step | numba (used) | alternative |
|---|---|---|
| map update, 13.9k rays (stride 4) | **5.3 ms** | 2549 ms vectorised numpy |
| map update, 3.5k rays (stride 8) | 1.4 ms | 524 ms numpy |
| A\* around the table | **1.1 ms** | 106 ms pure Python (identical path cost) |
| plan incl. smoothing | 1.3 ms | |
| plan 18 m across an unseen map | 11 ms | |
| flight-band projection 400x400 | 6.5 ms | 16.6 ms numpy |
| costmap (distance transform) | 3.7 ms | |

**Molmo2 as the "what/where" layer, live lab camera** (`scripts/molmo_skills_eval.py`,
`results/molmo_skills/lab_20261104.json`, images in `results/molmo_skills/lab_20261104/`):

| Test | Result |
|---|---|
| Asked for 24 things that are not there (giraffe, car, skateboard, ...) | 23/24 correctly no point; 1 false point ("skateboard" on a shelf) |
| Yes/no "Is there a X?" on 8 absent + 6 present objects | 14/14 correct (~1.1 s); now a final check before a goal is accepted |
| Same object, 20 consecutive frames (chair, table, drone) | 100% found, median jitter 0-6 px, no jumps > 25 px |
| "open floor where a drone could land" | 3/3 on flat floor (checked with depth: height 1-7 cm, tilt < 5°) |
| "a flat clear spot on the floor" | 0/3 (pointed at a cable bundle; the depth check rejected it): wording matters |
| Next action as JSON (5 instructions x 4) | 20/20 valid JSON, 1.8 s; actions plausible but not reliable enough to drive the drone |
| Referring expressions ("second drone from the left on the table", ...) | 6/6 pointed; all 6 look right on my visual check of the saved images |
| Crops: 1 / 2 / 4 / 8 | 0.98 / 1.15 / 1.44 / 1.44 s; same point as 8 crops 78 / 83 / 100 / 100% |

Camera mount from the floor (`scripts/calibrate_floor.py`): 0.879 m above the floor, 0.8° down, -1.2° roll
(2026-11-05, through the console's camera topics, `--source ros`; now in `config/default.yaml`). A repeat at
93% valid depth gave 0.875 m, 0.9° and -1.1°. On 2026-11-04,
opening the camera directly, it measured 0.871 m, 0.85° and +0.99°; that roll used the old, inverted sign, so the
two agree. The fit allows more error for distant floor (the floor is only seen beyond ~2.3 m) and only accepts
near-level planes. Before those changes it fitted a 49° plane through the console's smoothed depth.

**Closed loop in simulation** (`scripts/run_sim_missions.py`; kinematic vehicle; `results/sim_missions/`):

| Scenario | Outcome | Time | Closest approach to any object | Molmo2 per answer |
|---|---|---|---|---|
| go to the red box; a wall blocks the straight line | PASS: hover 1.98 m from the box (stand-off 2.0) | 20 s | 0.99 m | 1.61 s |
| go to the blue barrel, which is behind the drone | PASS: turned twice to find it; hover 1.79 m (stand-off 1.8) | 26 s | 1.79 m | 1.58 s |
| go to a purple car that does not exist | PASS: full turn, no point, mission aborted, drone did not move | 35 s | 4.05 m | 1.43 s |
| lab room: orange box past the table, near a wall | PASS: hover 1.53 m (stand-off 1.6) | 50 s | 0.86 m | 1.49 s |
| fly to a point behind the wall (no VLM) | PASS: arrived 0.00 m from the point | 16 s | 0.92 m | - |
| red box, then return home | PASS: back 0.28 m from home | 33 s | 0.97 m | 1.61 s |
| survey: turn and describe at 9 headings | PASS: answers match the world (e.g. 'I see a blue cylinder' facing the barrel) | 45 s | 4.05 m | - |

7/7 with the real Molmo2 on rendered frames (1.4-1.6 s per point, YOLO26s running alongside); the same suite
with the exact-geometry stand-in also passes (`results/sim_missions/oracle_kinematic_final.json`). The drone's
keep-out radius is 0.9 m from mapped obstacles; the closest real approach was 0.86 m (map cells are 0.1 m and
the hidden back side of a wall is only mapped once seen). Plots: `results/sim_missions/molmo_kinematic_*.png`.
Fault tests (`tests/test_sim.py`): Molmo2 server down -> the mission aborts after 3 failed requests without
turning or moving; target absent -> aborts after a full turn without moving.

**Scenario suite with the real Molmo2 on three vehicles** (`scripts/run_sim_missions.py`, all 11 scenarios;
`bash scripts/run_all_suites.sh` runs everything; results in `results/sim_missions/`):

| Scenario | kinematic | ArduCopter SITL (MAVLink) | SITL + MAVROS (the drone's path) |
|---|---|---|---|
| red box behind a wall (stand-off 2 m) | PASS 2.10 m | PASS 2.06 m | PASS 2.11 m |
| barrel behind the drone (needs search, 1.8 m) | PASS 1.93 m | PASS 1.89 m | PASS 1.91 m |
| absent target | PASS: aborted, no motion | PASS | PASS |
| lab: orange box past the table (1.6 m) | PASS 1.69 m | PASS 1.65 m | PASS 1.66 m |
| waypoint behind the wall | PASS 0.00 m | PASS 0.03 m | PASS 0.04 m |
| red box, return home, land | PASS 0.29 m from home | PASS 0.04 m | PASS 0.02 m |
| survey (9 headings) | PASS | PASS | PASS |
| pilot takeover (LOITER mid-flight) | PASS: 0.12 s, 0 sent after | PASS: 0.33 s, 0 sent, 0.12 m drift | PASS: 0.35 s, 0 sent, 0.11 m drift |
| far red box, 21 m, tree on the line (3 m) | PASS 2.95 m | PASS 2.82 m | PASS 2.89 m |
| waypoint in 5 m/s wind + gusts | - | PASS 0.05 m | PASS 0.02 m |
| shadow: pilot flies the proposals | - | - | PASS: DONE at 2.05 m; stack sent 0 setpoints (197 shown, not sent), 0 publishers on the setpoint topic |
| **total** | **9/9** | **10/10** | **11/11** |

One run on the final code (2026-11-05 ~10:00, `results/sim_missions/final5_*.json`). Hover distances are measured
from the box surface; drift is how far the drone moved in the 6 s after the pilot selected GUIDED again. Earlier
runs are kept for reference: `molmo_*` (before the edge-based stand-off), `final*_*` (re-checks along the way;
`final4` caught the near-edge problem fixed by merging views). Molmo2 took 1.5-2.5 s per answer (median per
scenario). The GPU was shared with YOLO, rendering and another session's jobs.

**Bench mission, live** (shadow, `results/runs/20261104/021712_console/` and `.../025326_console/`): "black office
chair on the right" -> seen at 4.24 m, confirmed by a second sighting and a "Yes" to the yes/no check, goal on the
right chair (checked on the camera overlay), A\* path 5.1 m around the table, waited for approval; after approval it
turned toward the path (yaw first) and stayed there because nothing moves on the bench. Nothing was sent to the
drone ("not commanding" throughout). YOLO26s tracked a different chair in front, so the goal stayed VLM-only (the
handoff only locks a track whose box contains Molmo2's point in the frame Molmo2 saw).

**Bench mission again, 2026-11-05** (camera through the console's ROS topics, depth fixed), 3 runs:
- seen at 3.9 m, confirmed by two sightings and "Yes", goal on the chair at seat height (0.5 m)
- the chair's near edge 0.41 m in front of the point, hover point 2.0 m from it, A\* path 2.4 m. That edge came
  from an intermediate version of the surface method; with the final one, two runs on a different chair (the
  camera had been turned) gave 0.86-0.94 m
- YOLO track locked in 3/3 runs. YOLO sees this chair at the image edge in only ~23% of frames, so the handoff now
  also uses the nearest frame within +-5 frames (1/3 s) of the one Molmo2 saw; before that it locked 0/2.

## Configuration you should set before flying

* **Camera mount** (`camera.mount_xyz`, `mount_pitch_down_deg`, `mount_roll_deg`): measure the offset from the
  CubeOrange+ to the RealSense. `scripts/calibrate_floor.py` measures pitch, roll and height from the floor with the
  drone standing level (today on the bench: camera 0.87 m above the floor, 0.8° down, 1.0° roll).
* **Drone size** (`planner.robot_radius_m`, default 0.55 m = X6 half-span incl. props, estimated): the planner
  keeps `robot_radius + safety_margin` (0.9 m) from every mapped obstacle.
* **Speeds / fence**: indoor default `flight.max_speed_m_s` 0.5, `geofence.radius_m` 12, `geofence.max_alt_m` 4;
  the outdoor profile (`config/outdoor_field.yaml`) uses 1.0 m/s, 25 m, 2-6 m, 3 m altitude and a 3 m stand-off.
  Also set ArduPilot's own `WPNAV_SPEED` and fence (`config/sitl_extra.parm` has the SITL values). ArduPilot's
  `FENCE_RADIUS` must be at least as large as hybrid_nav's geofence. Otherwise the autopilot's fence triggers
  RTL first, and the stack then stops commanding, because RTL is a mode change it treats as the pilot taking over.
* **Telemetry rates on the NUC's MAVROS port**: `/mavros/local_position/pose` should arrive at ≥ 20 Hz (the
  preflight shows the rate). The live gate refuses anything below 10 Hz. If it is low, raise `SRn_POSITION` and
  `SRn_EXTRA1` on the serial port the NUC uses (the SITL tests use 30 Hz, `MAVROS_STREAMS` in
  `hybrid_nav/sim/vehicle.py`). This is a telemetry setting on the flight controller, not a flight command.
* **ROS 2 network**: the Jetson (Humble) must see the drone console's graph (Jazzy, domain 0; on the X6 its MAVROS runs
  in the console container on this Jetson, not on a NUC). `mavros_msgs/State`,
  `ExtendedState`, `GPSRAW` and `geometry_msgs/PoseStamped` have the same definitions in both. Check with
  `ros2 topic echo /mavros/state --once` on the Jetson host before the first flight.

## Simulation, SITL and MAVROS

`hybrid_nav/sim/world.py` renders colour + depth for simple worlds (boxes, cylinders, spheres on a checkered
ground) on the GPU in a few ms, so the *whole* stack runs closed loop: Molmo2 really looks at the rendered frame
and points at "the red box". Worlds:
* `open_field`: a target behind a wall, a target behind the drone, an absent target
* `lab_room`: walls, a table, a cabinet
* `far_field`: a target 21 m away, beyond depth range, with a tree on the straight line

The scenario suite runs the same missions on three vehicles (`scripts/run_sim_missions.py`):

| `--link` | Vehicle | How it is commanded |
|---|---|---|
| `kinematic` | built-in point mass | directly (fast logic tests) |
| `mavlink` | **ArduCopter 4.5.4 SITL** (hexa), fresh instance per scenario | the stack arms, takes off and lands the simulator itself over MAVLink |
| `mavros` | ArduCopter SITL + **the same MAVROS the NUC runs**, on an isolated ROS domain | a scripted pilot takes off in GUIDED, then the stack flies through `/mavros/setpoint_position/local` with the live gates open, then the pilot lands: the drone's exact path |

```bash
venv/bin/python scripts/run_sim_missions.py --link mavlink --tag sitl
bash scripts/sitl_mavros_env.sh venv/bin/python scripts/run_sim_missions.py --link mavros --tag mavros
bash scripts/sitl.sh        # a SITL of your own on tcp 5760 (QGC / MAVProxy on 5762); the suites use instance 1 (5770+)
```

The MAVLink link only arms, takes off or commands an autopilot that proves it is a simulator (it has the
`SIM_SPEEDUP` parameter); anything else is refused. The simulated MAVROS refuses to start unless `ROS_DOMAIN_ID`
is non-zero and `ROS_LOCALHOST_ONLY=1` (`scripts/sitl_mavros_env.sh` sets 77), so test traffic can never reach the
drone's graph. SITL, MAVROS and the pilot die with the script that started them.

## Live flight (not done yet)

Live commanding goes through MAVROS only. It needs all of these:
* `--link mavros --live`
* the environment variable `HYBRID_NAV_ALLOW_LIVE=1`
* on every setpoint:
  * fresh `/mavros/state`
  * FCU connected
  * **armed by the pilot**
  * mode **GUIDED**
  * a fresh pose arriving at ≥ 10 Hz

The stack never arms, never takes off and never changes modes on a real vehicle.

**Pilot takeover.** Once a mission's setpoint has reached the autopilot, a mode other than GUIDED or a disarm
counts as the pilot (or an autopilot failsafe: RTL, LAND, fence) taking over. The mission aborts, and nothing more
is sent until the operator starts a new mission. Switching back to GUIDED therefore never resumes the mission and
never pulls the drone back to an old point. Measured in SITL through MAVROS: the stack reacted 0.34 s after the
pilot's LOITER switch (the mode arrives with the 1 Hz heartbeat), sent 0 setpoints afterwards, and the drone moved
0.14 m in the 6 s after GUIDED was selected again.

This path has run against ArduCopter SITL through a real MAVROS (`--link mavros` suite), never on the aircraft.
Suggested order:
1. the shadow flight test
2. replay the recordings
3. tethered or netted flights at 0.3 m/s, with approval on and the pilot on the sticks

## What is not done / known limits

* **Not flown.** Everything ran on the bench (parked drone, shadow), in simulation (kinematic vehicle, ArduCopter
  SITL, SITL + MAVROS), or against fake autopilots. No setpoint has reached the X6.
* **The MAVROS link is untested in flight**: Humble (hybrid_nav) ↔ Jazzy (the drone console's MAVROS on this Jetson),
  and the CubeOrange+ telemetry rates. The console's MAVROS loads no `setpoint_position` plugin, so live setpoints
  would reach nobody until that is added to its allowlist (DRONE_CONSOLE.md). The preflight card shows it all.
* **Pose source**: outdoors the stack uses the CubeOrange+ EKF pose from MAVROS (GPS). Indoors without GPS,
  ArduPilot has no position, so indoor flight would need visual-inertial odometry (e.g. NVIDIA Isaac ROS Visual
  SLAM on the D435i stereo + IMU, fed to ArduPilot as external navigation). That is not built yet.
* **Search turns in place**, and moves only along a confirmed bearing for a target beyond depth range. A target
  hidden behind an obstacle from the start point is reported as not found; the mission does not explore.
* **Stand-off** is measured from the object's edge nearest the drone, not from Molmo2's point. From 3 m altitude
  Molmo2 often points at the middle of a box's top; measured from that point, the drone hovered 1.3 m from a box
  instead of 3 m (SITL, 2026-11-04). The edge is the nearest of the object's surface points, collected over all
  sightings:
  * each view contributes the depth-continuous region around the point, ground excluded, within 2.5 m of it
  * the views are combined because, close up, a level camera at 3 m does not see a box's near edge below it
  * errors lean toward stopping farther away, never closer

  The 3D map footprint is the fallback. A flat target with no footprint (a landing pad) uses the point itself.
  On the bench the chair's edge came out 0.86-0.94 m in front of the point.
* **Far targets** (bearing approach; outdoor profile only, `mission.far_targets`): each step is capped:
  * at 4 m
  * by the geofence
  * by where the camera ray meets flat ground (`map.ground_z_m`), which is only approximate on a slope
  * by **space the depth camera has seen free**: the straight line to the step target must run through observed
    cells away from obstacles

  A target the depth camera cannot see (no depth on it: a dark or shiny object, or a blocked lens) leaves unseen
  space behind it, so the drone stops short of it instead of flying into it. Found on the bench on 2026-11-05: with
  the depth mostly invalid, a chair 4 m away would otherwise have been treated as "beyond depth range". Indoors the
  feature is off, because a target without depth there means bad depth, not distance. The approach re-checks the
  bearing every 2 s and stops to look again if the bearing is not re-confirmed for 8 s.
* **Molmo2 sometimes points at something that is not there** (1 of 24 absent objects in the lab test; the same
  query on a later frame gave no point). A goal needs two consistent sightings plus a "yes" to "Is there a X?",
  and the operator approval is the last guard. Keep `mission.require_goal_approval: true` until there is flight data.
* **Near obstacles the follower slides instead of freezing.** On 2026-11-05 a heavily loaded test run left the
  simulated drone hovering for good at a wall's end. Every move the follower proposed came 1 cm under the clearance,
  and the safety filter refused each one, which was reproduced at 70 of 468 positions near that corner. When no
  step along the path keeps the clearance, the follower now steps toward a nearby point whose straight line does
  (0/468 refused). Its corridor is never narrower than the safety filter's minimum. As a last resort, if the
  filter holds the drone for 20 s during a flight leg, the mission ends with the reason instead of hovering silently.
* **The map only knows what the camera saw.** Back sides of obstacles appear when the drone turns toward its
  direction of travel (yaw-first rule). Thin things (wires, branches) are often missing from stereo depth; the
  D435i's minimum range is ~0.3 m and depth beyond 8 m is not used for 3D points. Unseen space is allowed (at a
  higher cost) because the forward camera sees where the drone flies. The 0.9 m keep-out radius makes the
  cluttered lab mostly no-fly space on the map, which is correct for the X6.
* **Camera mount and drone size are estimates** (`camera.mount_xyz`, `planner.robot_radius_m`): measure them.
  With a level camera at 3 m altitude, the ground closer than ~7.8 m is below the field of view. Obstacles at
  flight height are seen.
* **USB 2**: the RealSense is on a USB 2.1 hub port (640x480 max). A direct USB 3 port would allow 848x480/1280x720
  depth and steadier streaming.
* **The Molmo2 server does not survive a reboot**: start it with `bash scripts/start_molmo.sh` (waits and retries)
  (`start_nav.sh` does this if it is not running). On 2026-11-05 it failed twice right after a boot, with "No
  available memory for the cache blocks" and NvMap allocation errors, while another job was building a TensorRT
  engine. It started normally once that build had finished. The console's Molmo2 pill and the preflight show it.
* **Bench depth through the drone console's camera node** on 2026-11-05: ~20% valid in the morning (cables in
  front of the lens), 68% after you moved them, 93% later. That depth looks smoothed (the console's RealSense
  filters). The preflight "Depth" row shows it live.
* **Free-text answers can loop** (greedy decoding: "A computer tower power supply case" x 7). The stack drops
  repeated lines and cuts the answer at the second repeat. Do not send vLLM's `repetition_penalty` to Molmo2:
  on 2026-11-05 a single request with 1.1 killed the engine (CUDA device-side assert in the penalty kernel).
* **Molmo2 is ~1.0-1.6 s per answer** (MODE_50W; up to ~2 s while other GPU work runs). This latency never blocks
  the 30 Hz/10 Hz loops, but the target must be re-confirmed every few seconds (`vlm.goal_ttl_s`) to keep flying.
* **Console on the network** (`--remote`): anyone with the printed token link can start missions and approve goals,
  so share it only with the operator. Without `--remote` the console is reachable from the Jetson only.

## Next steps (in order)

1. Measure the camera mount on the X6 (`scripts/calibrate_floor.py` on level ground + tape for the offset) and
   the drone's half-span.
2. Desk rehearsal (`scripts/sim_drone.py` + `flight_test.sh --rehearsal`), then the shadow flight test outdoors
   (`bash flight_test.sh --remote`) with a pilot flying. Check that poses arrive at ≥ 20 Hz, the map matches the
   field, the goals land on the right objects, and the proposed actions are sensible. Review with
   `scripts/flight_report.py` and replay the recordings on the bench.
3. Match ArduPilot's `WPNAV_*` and `FENCE_*` on the CubeOrange+ to the values used in SITL and the profile.
4. First live flights: outdoors, tethered or netted, `max_speed_m_s` 0.3, small fence, approval on, pilot on the
   sticks (a mode switch hands control back instantly and ends the mission), `--link mavros --live` with
   `HYBRID_NAV_ALLOW_LIVE=1`.
5. Then: visual-inertial odometry for indoor flight; a landing skill using "open floor where a drone could land"
   + the depth flatness check; an exploration step when the target is not visible from the start point.
