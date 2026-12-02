# Agentic Navigation

Autonomous navigation for the Aurelia X6 (Jetson AGX Orin, RealSense D435i, Livox MID-360, CubeOrange+ with
ArduCopter 4.5): tell the drone what to do in a sentence, and it works out where to fly, shows you every
action it would take, and passes each one through a single safety gate before anything could reach the
autopilot.

It is the combination of two earlier projects, kept whole:

* `hybrid_nav` (now the **core**, `agentic_nav/`): Molmo2 finds things, a 3D map checks the way, the gate guards it.
* `yolo_fast_livo_UAV` (**Track Fly**, `track_fly/`, a full copy: this folder needs nothing beside it): a validated
  vehicle pose (the autopilot's, or FAST-LIO2's without GPS), LiDAR points placed one by one, a person followed
  through occlusion and look-alikes, and **SUPER**, the planner: a 3-D voxel map, A* and a smooth trajectory.

and one new part, the **agent** (`agentic_nav/agent/`): Molmo2 follows a route given in words by calling
tools, after *AgenticNav: Zero-Shot Vision-and-Language Navigation as a Tool-Calling Harness* (arXiv 2606.10577).

**The model is Qwen3.8-27B since 24 November 2026** (llama.cpp, `bash scripts/qwen_server.sh`), and **the vehicle
looks after itself while the model thinks**: see [Qwen and the reflex](#qwen-and-the-reflex-24-november-2026). Where
this README says Molmo2, the same requests now go to Qwen unless `vlm.backend=molmo` is set.

**Shadow only.** Every launcher runs in shadow mode: actions are computed, checked and displayed; none is sent.
**Live commanding is unavailable since 30 November 2026:** every route is planned by SUPER, which plans through
space its map has not seen, and commanding with SUPER has not been approved; there is no other planner, so
`--live` is refused (`start_agentic_nav.sh`, `run_nav.py`, and the stack itself for every flying mission). The live
code paths are kept, unused ([Live commanding](#live-commanding), historical).

**No YOLO here, and what that means for people (1 December 2026).** Agentic Navigation is the agent's control only;
YOLO belongs to `yolo_fast_livo_UAV`. `start_agentic_nav.sh` and the Gazebo runner start Track Fly with
`goal_source:=external person_pipeline:=false`: no person detector, person ranging or person tracker
(`shadow.launch.py`'s new `person_pipeline` argument; its default, `true`, leaves yolo_fast_livo_UAV as it was).
`follow_person` is no longer offered (the stack refuses it with that reason; its code, `agentic_nav/follow.py`, is
kept). **Consequence, for you to decide about before the real drone flies:** the gate's 2 m keep-out around people
(`safety.person_keepout_m`, and the 4 m zone `person_zone_m`) acts on people that Track Fly's person measurements or
the core's own YOLO26s detector report. With neither running (the Gazebo runner also passes `--no-detector`), **no
person is ever measured: a person is only an obstacle in the LiDAR/camera voxel map, kept at the ordinary 0.75 m
obstacle clearance**, and an instruction such as "stop three metres from the person" depends on the model alone for
that distance. The keep-out code and the core's detector code are in place, off in Agentic's simulation.
(`start_agentic_nav.sh` still runs the core's own detector as `config/default.yaml` sets it; only Track Fly's
person pipeline is off there.)

Measured results, with how each was obtained: [docs/RESULTS.md](docs/RESULTS.md) (the numbers before 30 November
2026 come from the 2-D planner and the Python simulator, both removed; they are kept as a record).

## Check in Gazebo before flying

Gazebo is this project's only simulator, and this is the check before every flight: the drone's own chain, run
unchanged against simulated sensors, with the simulated rig flying exactly what the core's link puts out after its
reflex and gate.

```bash
bash scripts/run_gazebo.sh results/gazebo/<new-name> --mission goto_point --point 7.0 1.9          # no model needed
bash scripts/run_gazebo.sh results/gazebo/<new-name> --mission instruction \
    --instruction "fly to the pillar on your left"                                                  # needs Qwen running
venv/bin/python scripts/analyze_gazebo.py results/gazebo/<name>          # printed at the end of a run anyway
```

What runs: Gazebo (Track Fly's pillar course; the rig starts at (2, 3.6) at 1.5 m, facing east; `--point` is east,
north from there; or `--course hidden_person`, the box-and-person reference scene below), the ROS bridge and pose adapter, Track Fly's `shadow.launch.py` with the arguments
`start_agentic_nav.sh` gives it (`goal_source:=external person_pipeline:=false max_speed_m_s:=0.5` and this stack's
altitude band: no YOLO, no person tracker; the simulator is the camera, the LiDAR and the vehicle), the core (`run_nav.py --link spine --source ros --config
config/gazebo.yaml`), the guarded relay (`agentic_nav/gazebo_relay.py`: the rig flies the link's gated setpoint
with the live link's velocity law; simulated time, a private ROS domain and a `track_fly_*` Gazebo partition or it
refuses to start) and a recorder. 90 s of recording by default (`--duration`), about 2.5 minutes in all.

How to read the result (`analysis.json` in the run's folder): `mission_state` DONE and `reached` true with the
`time_to_reach_s`, the `final_distance_m` to the goal, `closest_pillar_clearance_m` (the rig's radius subtracted:
above 0 is clear), `gate` (setpoints held by this stack's gate and why), `track_fly` (its states and why it held),
`super` (trajectories and setpoint jumps), `max_speed_m_s` and `height_range_m`. The core's own log (events, every
setpoint and why it was held) is in `core/`. Limitations: the rig's pose is Gazebo's truth and the rig is an ideal
velocity actuator; nothing of the real sensors' noise, the autopilot or the airframe is in it.

Measured on 30 November 2026: [docs/RESULTS.md](docs/RESULTS.md), section 0.

## The pilot mission: the model flies, like a game (1 December 2026)

`--mission pilot` (`agentic_nav/pilot.py`), after PEAR (arXiv 2611.18562), which uses a robot "the way a
computer-use agent uses a computer": one model, no tools, no pointing step, no planner of its own. Each round it
**observes** (two pictures and a few numbers), **reasons** (its thought comes first), and **writes the next pose**
as JSON; SUPER flies it, through the reflex and the gate like every other mission. PEAR's performance comes from RL
training in simulation; nothing here is trained, so expect weak task success. It sits beside the tool-calling
`instruction` mission, which is unchanged.

```bash
bash scripts/qwen_server.sh                       # the model (Qwen3.8-27B), if it is not running; see "Memory" below
bash scripts/run_gazebo.sh results/gazebo/<new-name> --course hidden_person --mission pilot \
    --instruction "fly to the black box and stop in front of it" --duration 360
bash scripts/run_gazebo.sh results/gazebo/<new-name> --course hidden_person --mission pilot --duration 360 \
    --instruction "there is a person behind the box: fly around the box to the person and stop about three metres from them"
# add --gui to see the Gazebo window, from the reference's viewpoint (see "Memory": with the 27B loaded the GUI ran
# out of GPU memory on 1 December)
# watch it live: http://127.0.0.1:18096/  (the runner's console port; the "Pilot" card shows every round)
venv/bin/python scripts/analyze_gazebo.py results/gazebo/<name>          # rounds, seconds per round, how it ended
```

**The test scene, `--course hidden_person`: the box and the person behind it.** It is the user's reference scene
(`simulation/`, an x86 / ROS Jazzy project kept unchanged as the reference), rebuilt for this project's rig, bridges
and launch in `scripts/gazebo_scenes.py`, with the reference's coordinates and sizes:

* a dark block, x 1.65..4.15 m, y -2.5..2.5 m, 2.2 m high (2.5 m deep, 5 m wide), from
  `simulation/hidden_person_shell_world.py` (`square_block=True`);
* a person standing still at (5.5, 0) behind it: the standing-person mesh (Marina Kollmitz, Open Robotics
  gazebo_models, CC BY 3.0), copied with its LICENSE to `sim_assets/models/person_standing/`, with the reference's
  1.0 x 1.0 x 2.2 m collider;
* the green arena of `simulation/research_green_arena.py` (interior x -13..17, y -15..15 m, walls 5 m high);
* the drone at the origin facing +x, hovering at 1.5 m: the block's near face is 1.65 m ahead, and **from the start
  the block fills the whole camera image**; the person is hidden and becomes visible after going round the block's
  side (the reference's geometry proxy: from about (3.7, 4.0));
* the Gazebo window's viewpoint (`--gui`) is the reference's `rea_super_sim/gui/hidden_wall_focus.config`
  (`sim_assets/gui/`).

What came from the reference and what did not: `sim_assets/README.md` (the reference folder itself is left as the
user put it, including the nested `.git` in `simulation/gazebo_models_person/`). Results of the four runs on this
scene: docs/RESULTS.md, section 0b (none did the task; the loop, refusals, SUPER and the gate worked). Not taken: the reference's provisional
hexarotor with rotor dynamics and its controllers (`simulation/rea_super_sim`; a later option: the rig here is an
ideal velocity actuator), its scenario tools and launches (ROS Jazzy, `/rea/...` topics), its patched Gazebo
OdometryPublisher (`simulation/odometry_hemisphere_fix`: not needed here, see docs/RESULTS.md 0b) and its YOLOv4-tiny
weights (deleted on the user's word). The flight band is this stack's (0.8..4.0 m), so SUPER may plan **over** the
2.2 m block (it needs about 2.8 m) instead of round it: legitimate 3-D planning, not forbidden. The positions go
into `run.json` (`scene_truth`) and `analyze_gazebo.py` scores from them (`scene`: clearance to the block, distance
to the person); none of it reaches the model, the map or the controller.

Without Gazebo it is started like any mission: console form ("Pilot"), or `run_nav.py --mission pilot --instruction
"..."` (it flies only with Track Fly: `--link spine`).

**What the model sees** each round (taken when the vehicle is still, after the last move ended):

* `CAMERA`: the front camera image (640 x 480, JPEG), as it is;
* `MAP`: a 448 x 448 top view of this stack's voxel map around the drone, **heading-up** (the drone's forward is up,
  its left is left, so "x forward / y left" reads straight off it), 16 m across: obstacles black, seen-free white,
  unseen grey, rings every 2 m with x labelled on the left edge and y on the bottom edge, the geofence (red circle),
  where the drone has been (blue). Nothing about where to go;
* text: the task, round n of at most N and the seconds left, height above ground, speed, heading relative to the
  start, distance and direction back to the start, metres flown, the geofence, **the result of the last move in
  words** (`reached: flew 2.9 m`, `refused (not flown): the goal would be ... outside the geofence`, `blocked: flew
  0.5 m of 2.0 m, then stopped: ...`, `timeout: ...`, `turned in place, turned 90 deg left`, with "shortened from
  9.0 m to 3.0 m" and the gate's holds added), and the last 6 rounds as one line each (thought cut to 160
  characters, the pose written, the outcome). No earlier images: the map carries what was seen, and each image costs
  prefill time (about 7.5 s for the 1258-token prompt on the 27B).

The system text (`pilot.system_text`) explains the pictures, the frame and the answer format; the exact prompt of
every round is kept (below).

**What the model writes**, constrained by the server (`pilot.reply_schema`, a JSON schema llama.cpp turns into a
grammar), the thought first and capped at `pilot.thought_chars` (300):

```json
{"thought": "...", "drone": {"x": 2.0, "y": -0.5, "z": 0.0, "yaw": 15.0}}     x m forward, y m left, z m up, yaw deg left
{"thought": "...", "done": true, "why": "..."}
```

**How it is flown.** The pose is relative to the drone **when the image was taken**: it is turned into a world goal
with the vehicle pose at the image's time (`pose_for(frame)`), not where the vehicle is when the answer arrives
(`pose_to_move`). A move longer than `pilot.max_step_m` (3 m) is shortened and the model told; a pose with less than
`pilot.min_move_m` (0.25 m) of horizontal motion is a turn in place (`HoldTurn`); after a move the vehicle turns to
the yaw written. A goal outside the geofence (minus `pilot.fence_margin_m`), outside the altitude band (with z on) or
inside an obstacle of this stack's map is not flown, and the reason is the next round's "last move". SUPER flies the
rest (`SuperGoalFlier`); a move SUPER holds on for `super.blocked_s` or that takes longer than 3 x length / speed +
30 s ends, with why. The model is never the safety layer: every setpoint passes the reflex and the gate.

**How it ends.** The model writes done (then a hold of `mission.hold_s` and DONE); the round budget
(`pilot.max_rounds`, 12) or the time budget (`pilot.mission_timeout_s`, 300 s) is spent (ABORTED, with that
reason); a reply that cannot be used after one retry, which is sent the parse error (ABORTED, hold); the model server
unreachable (ABORTED, hold); the operator's stop (ABORTED; the goal is cancelled at once).

**Height, and what 3-D needs.** One switch, `pilot.use_z` (default false): off, z is parsed, recorded and ignored
(the goal height is the mission altitude, and the model is told to write 0); on (`--set pilot.use_z=true`), the goal
height is the image-time height plus z, clamped to `pilot.max_climb_m` per move and refused outside
`geofence.min_alt_m..max_alt_m`, and holds keep the height reached. Before relying on it: the map image is the
flight band at the current height only (a climb over something needs a side view or the band above and below), the
gate and SUPER's band must agree (`super_band.py`), the arrival check is 3-D already (`super.arrive_tol_m`), and it
has not been run in Gazebo.

**What is kept** for every round in `<run>/pilot/` (`results/gazebo/<name>/pilot` links to it): the two JPEGs exactly
as sent (`round_NNN_camera.jpg`, `round_NNN_map.jpg`), the prompt (`round_NNN_prompt.txt`), the raw reply (and the
retry's), the map with the pose written drawn on it (`round_NNN_pose_on_map.jpg`, for people, never sent), and
`round_NNN.json` / `trace.jsonl`: the image-time pose, the state lines, the parsed pose, the world goal, the outcome,
seconds in the model and the token counts. The console's "Pilot" card shows the same, live, newest first
(`/api/pilot.jpg?round=N&img=camera|map|pose`).

**Speed and model choice** (`scripts/bench_pilot.py`, `scripts/compare_pilot_models.py`; docs/RESULTS.md, section
0b): see the numbers there. The 27B answers in about 22-29 s a round on this Jetson alone (prefill 7.5 s, decoding
5.5 tokens/s) and 24-34 s with Gazebo running; the 9B in about 9 s, but it failed 3 of 5 simple fixed cases that the
27B passed (it wrote "the drone should stop now" and then a zero pose instead of done, misread which side a pillar
was on, did nothing on an open way), so the 27B flew the Gazebo runs. A 6-minute run therefore holds about 8 rounds.
`bash scripts/qwen_server.sh 9b` switches; nothing else changes.

**Memory.** The 27B needs a 17.4 GB GPU buffer, and on this Jetson `cudaMalloc` does not take memory from the page
cache: with 16 GB free and 10 GB of cache the server failed to start (1 December 2026). Free memory, not "available",
must exceed about 18 GB when it loads. What worked without root: touching about 22 GB in a throw-away process (which
pushes the cache out) and starting the server right after. With the 27B loaded, the Gazebo check (headless, no YOLO)
left 2.7 GB available at its lowest; with the Gazebo window and Track Fly's YOLO (the pillar run of 1 December) 1.2 GB,
and the window's GPU allocations failed (NvMap error 12) near the end of the run. `scripts/qwen_server.sh` also needed its library path fixed (the llama.cpp
build's RUNPATH still named `../qwen_test`, moved to `../backup/qwen_test` on 24 November).

## What you can ask for

| You say (console, "Tell the drone") | Skill | What does the work |
| --- | --- | --- |
| "fly to the red car" | `goto_object` | Molmo2 points at it, several agreeing sightings and a yes/no check confirm it, the map chooses a hover point at a stand-off from its edge, SUPER flies there, re-checking on the way |
| "follow the person in the yellow vest" | `follow_person` | **not offered since 1 December 2026** (refused with the reason): following people needs YOLO and the person tracker, which belong to `yolo_fast_livo_UAV` |
| "go through the gate, then to the shed" | `instruction` | the agent: look, choose a tool, one checked move (its goal flown by SUPER), look again, until it calls stop and a check agrees |
| "look around and tell me what you see" | `survey` | turn in steps, Molmo2 describes each view |
| "come back" | `return_home` | SUPER flies to where the geofence is anchored |
| "stop" | `hold` | ends the mission; the vehicle holds |

A sentence becomes exactly one of these (rules first; `agentic_nav/agent/router.py`), and each is a mission
with its own approval step, budgets and end conditions. Missions can also be started from the form on the
console, or with `scripts/run_nav.py --mission ...`. "Ask Molmo2" (questions about what the camera sees,
with routes drawn but not flown) is unchanged from hybrid_nav.

## How it fits together

```
 D435i colour+depth ─────────────────────────────┐
 MID-360 points + IMU ──► Track Fly (ROS 2 nodes) │
 autopilot (MAVROS) ────►   pose adapter / FAST-LIO2 + lio_adapter ─► /track_fly/vehicle/odometry, status
                            livox_adapter ─► /track_fly/lidar/world_cloud, ground
                            detector ─► ranging ─► person_tracker ─► /track_fly/tracker/target
                            SUPER (fsm_node: 3-D voxel map, A*, trajectory) ◄─► super_follow
                            super_follow ─► /track_fly/shadow/cmd_vel, status   (a proposal, never sent)
                                   │  ▲ /track_fly/goal (mission and agent goals, x y z, repeated every 0.5 s)
                                   │  │  agentic_nav/spine.py: these topics, and nothing else of ROS
                                   ▼  │
 the core (one Python process, agentic_nav/)
   camera ─► YOLO26s + ByteTrack ─► 3D voxel map ◄─ world-frame LiDAR scans
   Molmo2 (vLLM server :8092) ◄─► missions: goto_object · goto_point · survey · instruction · pilot
                                        │ one setpoint per tick
                                        ▼
                                  the gate (safety.py) ─► the link (shadow: shown, not sent) ─► console :8096
```

One of everything that must not exist twice:

* **one pose**: `/track_fly/vehicle/odometry`, which says when it jumped (an estimator reset) or cannot be
  trusted. On a jump the core clears its map, carries the geofence and the running mission's goal into the new
  frame when the jump was measured, and ends the mission when it was not.
* **one map** for this stack's checks (the gate, the reflex, the agent's move checks, hover points): the core's 3D
  voxel map, fed by the depth camera and by Track Fly's
  LiDAR scans (already in the world frame, each point moved with the vehicle's pose at its own time). The
  ground height the LiDAR measures sets the map's flight band. People Track Fly measures are kept out of it:
  the map has no notion of time, and a walking person would leave a trail of "obstacles" on the very route a
  follower takes; the gate keeps away from people instead.
* **one gate** (`agentic_nav/safety.py`): whatever asked for a setpoint, it is held when pose, camera or map
  are stale or the pose is unhealthy, when the step, lengthened by the distance needed to stop from the
  present speed, would pass closer than 0.75 m to an obstacle or closer than 2 m to a person, or would bring
  the vehicle any closer to a person who is within 4 m. It is first clamped to the geofence (anchored once), the
  leash and the altitude band, and the checks judge the clamped setpoint, so a clamp never sends an unchecked
  step. Every step is checked against obstacles and people however short it is. A step under 0.15 m (a hold that
  drifted, a turn in place) does not need a fresh camera and map, but on stale data it holds exactly where the
  vehicle is, so small steps cannot add up to an unchecked creep.
* **one link** to the autopilot, shadow unless explicitly made live.
* **one console** (port 8096) with everything; Track Fly's own dashboard (8097) stays for its details.

SUPER keeps its own 3-D map (ROG-Map, from the LiDAR) and Track Fly's follower its own checks (limits, the
LiDAR-point step check); every proposal is then checked again by the gate on the core's map, an independent check. Two detectors run (YOLOv8n for people in Track Fly, YOLO26s for objects in the core),
each verified in its own pipeline; merging them is a listed next step, not something done silently.

## SUPER is the planner (30 November 2026)

Every way to a place is planned and flown by SUPER in Track Fly; this stack's 2-D A* route planner and its path
follower were removed. The agent (and every mission) still decides only WHERE:

1. **The goal.** The model names a pixel; `agent/tools.py:resolve_move` turns it into a 3-D point and checks one
   bounded move on this stack's map (step at most 3 m, the stopping margin, the geofence, people; the goal must lie in
   the free region connected to the drone: a straight line that keeps clear, or `reachable_mask`). goto_point,
   goto_object's hover point and return_home give their goal the same way. The goal is (x, y, **mission altitude**).
2. **To Track Fly.** `agentic_nav/super_goal.py` sends it on `/track_fly/goal` (`track_fly.goal.v1`: id, stamp,
   frame `track_fly_world`, xyz, optional yaw), repeated every 0.5 s. Track Fly (started with `goal_source:=external`)
   holds by itself 2 s after the last repetition, so a stack that stops or hangs cannot leave the vehicle flying; a
   finished, aborted or replaced goal is cancelled at once; after an estimator reset Track Fly drops the goal (old
   frame) and this stack sends it again, moved with the frame. A goal outside Track Fly's fence is refused.
3. **SUPER plans in 3-D** over the whole altitude band (here the same band as this stack's gate,
   `geofence.min_alt_m..max_alt_m`, 0.8-4.0 m by default; `scripts/super_band.py` gives it to Track Fly), over or
   under what is in the way, and Track Fly's follower turns its trajectory into a proposal (velocity and yaw rate,
   all three axes, its limits and its LiDAR-point step check applied).
4. **Back here**, the proposal becomes a position setpoint one second ahead (`super.carrot_s`): its height is the
   vehicle's own height plus the proposed vertical velocity, never flattened to the mission altitude. It goes through
   the reflex, **the gate on this stack's own map** (independent of SUPER's map) and the link, like every setpoint.
   The gate clamps heights into the same band SUPER was given; if Track Fly's band is not inside it, the goal is
   held and the move fails with that reason rather than flying a climb the gate would cut.
5. **Arrival** is judged on this stack's own pose (within 0.35 m horizontally and vertically); a move held for 10 s
   (`super.blocked_s`) or never taken by Track Fly ends early with the reason, which the model reads as a Reselect;
   a goto_point that SUPER cannot fly aborts.

What changed with it: the agent's move check no longer measures the way round (a blocked straight line to a
connected goal is accepted and SUPER finds the way; it used to refuse ways round longer than 1.6 x the move + 1 m);
the reflex flies back to the point it left along the straight line it dodged on (no route planner); the console's
"Ask" answers give the straight line when it keeps clear and otherwise say that SUPER plans the way round; the
console shows SUPER's committed trajectory as the route. goto_object, return_home and instruction moves need
Track Fly running (start with `start_agentic_nav.sh`); survey and Ask do not.

**For 3-D goals** (left for later): pass the pointed point's height (`resolve_move` already has it, `target_w`, with
a stopping margin) instead of the mission altitude in `_super_move` / `_super_approach`; Track Fly already takes
and clamps z, SUPER already plans it, the setpoint already carries it. Missing: the check that the height itself
is free in this stack's map (the gate's map is a 2-D flight band around the vehicle's height), a stand-off rule in
3-D, and a Gazebo check with a goal above or below the start.

**Removed with it** (all recorded in `docs/RESULTS.md`): the Python simulator (rendered worlds, the kinematic
vehicle, the geometry stand-in for the model, `config/worlds/`, `--source sim`, `--link kinematic`, `--oracle`), the
ArduPilot SITL harness (`setup_sitl.sh`, `scripts/sitl.sh`, `sim_drone.py`, `verify_live_sitl.py`,
`crosscheck_console_sitl.py`, `run_follow_sitl.py`, `flight_test.sh --rehearsal`) and the scenario and evaluation
runners built on them. Gazebo is the only simulator. Left on disk, no longer used: `third_party/ardupilot*` and
`sitl_state/` (delete by hand if the space is wanted).

## Quick start

First time on a machine: the venv (`bash setup_env.sh`), the ROS workspace (below) and the external
prerequisites ([below](#external-prerequisites)); the repository's [../SETUP.md](../SETUP.md) has the whole list.

```bash
cd ~/drone_vla/Agentic_Navigation
bash setup_ros_ws.sh --with-gazebo   # once: ros_ws/ (track_fly, its drivers, SUPER, FAST_LIO, vision_msgs, the
                                     # Gazebo bridge), everything fetched and patched from this folder, ~10 min
bash scripts/qwen_server.sh          # the model server (Qwen3.8-27B, about 20 GB, 1 min to load), if it is not running

bash start_agentic_nav.sh flight     # on the drone: autopilot pose, FAST-LIO2 beside it for comparison
bash start_agentic_nav.sh lio        # no GPS / no autopilot position: FAST-LIO2 is the pose (shown, not flown)
bash start_agentic_nav.sh bench      # parked on the bench: a fixed pose
bash stop_agentic_nav.sh
```

Open `http://127.0.0.1:8096/`. Keep the vehicle still for the first two seconds in the `flight` and `lio`
profiles (FAST-LIO2 takes gravity and the gyroscope bias from them). The lab console (`~/console`) must be
running: it owns the camera, the LiDAR driver and MAVROS; this project only reads its topics.

If the LiDAR was unpowered or unplugged when the lab console started, its driver publishes nothing afterwards
(seen 2026-11-13): press "Stop sensors", then "Start sensors" on the lab console page. For a test without
doing that, `python3 scripts/livox_passive_bridge.py` listens to what the LiDAR already sends (it never sends
anything to it) and publishes `/agentic_nav/livox/lidar` and `.../imu`; start the stack with
`TRACK_FLY_ARGS="lidar_topic:=/agentic_nav/livox/lidar" bash start_agentic_nav.sh lio`.

The LiDAR adapter (filter, deskew, world transform, ground height) runs in C++ on the GPU by default
(`track_fly_drivers`' `livox_adapter_native`, about 1/30 of the Python node's time per scan, same cloud).
`TRACK_FLY_ARGS="lidar_backend:=auto"` picks the faster of GPU and CPU while running (the GPU loses while the
VLM servers keep it busy), `lidar_backend:=cpu` the CPU only, `lidar_adapter:=python` the previous Python node.
Details and measurements: `track_fly/docs/native-drivers.md`.

With the LiDAR unpowered: `TRACK_FLY_ARGS="lidar:=none" bash start_agentic_nav.sh bench`, or on the drone
`TRACK_FLY_ARGS="lidar:=none lio:=off" bash start_agentic_nav.sh flight` (arguments in `TRACK_FLY_ARGS` come last
and override the profile's). The console then lists the LiDAR as off for the session (information, not a fault);
the map has the depth camera only, and Track Fly's follower has no LiDAR obstacle map.

Without hardware: Gazebo only ([Check in Gazebo before flying](#check-in-gazebo-before-flying)).

## Qwen and the reflex (24 November 2026)

**What changed.** The agent's model is Qwen3.8-27B (Q4_K_M) on a llama.cpp server (`scripts/qwen_server.sh`; the
build and the model files are external, see [External prerequisites](#external-prerequisites))
(`agentic_nav/qwen.py`, port 8082). The map forgets what it no longer sees when a LiDAR feeds it. And a new layer,
the reflex (`agentic_nav/reflex.py`), moves the vehicle out of the way of things that come closer while the mission
stands still.

```
 LiDAR scans (Track Fly, world frame) + depth camera ─► 3D voxel map (forgets what is not seen again)
                                                              │ flight-height slice: obstacles, unseen, unconfirmed
 Qwen (seconds per answer, its own thread)                     ▼
   choose a tool ─► point at the target ─► pixel ─► 3D point ─► goal ─► SUPER ─► setpoint ─────┐
                                                                                              ▼
                              every control tick (10 Hz), model or no model:        the reflex ─► the gate ─► the link
```

**The model never blocks the vehicle.** A request to Qwen runs on its own thread; the control loop, the map, the
planner and the gate run at their own rates meanwhile. Until now the vehicle only held its point during that time.
Now, at every control tick while the mission's setpoint stands still (thinking, looking around, waiting for
approval, the end of a mission):

| State | When | What the vehicle does |
| --- | --- | --- |
| `IDLE` | nothing came closer | the mission's setpoint, untouched |
| `DODGE` | the free space around it fell under 1.2 m, and by at least 0.25 m since the hold began (or under 0.6 m) | flies to a point within 1 m that has more free space |
| `AWAY` | safe where it is, the held point still taken | waits there |
| `RETURN` | the held point has been free for 1.5 s | back to it along the straight line, when that keeps clear and the map has seen it (the A* route of the time was removed on 30 November), then `IDLE` |

What it will not do: move closer to anything than it is, cross space the map has not seen or has not confirmed
free, leave the fence, or go farther than 3 m from the held point (`reflex.max_excursion_m`). If no such point
exists it holds and says so. Every setpoint it proposes goes through the gate like the mission's. People are not
in the map, so they are taken from Track Fly's tracker and backed away from at the gate's 2 m keep-out. When the
mission moves its setpoint (the model answered, a move starts), the reflex lets go at once and the planner routes
from where the vehicle is. Standing 0.9 m from the thing the agent flew to is not a threat: the trigger is free
space that *shrank*. Settings: the `reflex` section (`agentic_nav/config.py`); `reflex.enabled=false` turns it off.
The console's action line reads "Dodge (something is coming closer)", "Wait clear of it", "Fly back to the held
point", and the mission log has a `reflex` line for each change.

**The map forgets** (`map.forget_after_s`, 8 s; only when a LiDAR feeds the map). The voxel map had no notion of
time. In the first test a cart drove through the hover point and the vehicle never came back: the depth camera had
marked the cart's upper part, then looked elsewhere, and the LiDAR, which sees no higher than 7 degrees above the
horizon, could not reach those cells to clear them. An occupied cell that no ray has hit for 8 s now becomes
*unconfirmed*: no obstacle any more, but marked, and the reflex will not dodge through it until rays have passed
through it. What stands still at flight height is hit by the LiDAR on every scan and is never forgotten. With the
forward camera alone nothing is forgotten (a wall behind the vehicle would be).

**Qwen: how it is asked, and what it costs** (measured on this Jetson, rendered views with known object positions):

| Request | How | Time on the 27B |
| --- | --- | --- |
| point at a target | "x,y" from 0 to 1000 across the image, or "none"; the reply is held to that by a grammar (8 tokens) | 3.5 s seen, 2.6 s not seen (2.5 s of it is reading the image) |
| the same as JSON `{found, x, y}` | 22 tokens, the same points | 5.6 s (not used) |
| choose a tool | JSON held to the tool schema; decision image shrunk from 1938 to 1120 px, thought at most 90 characters | 11-14 s alone at 1120 px (measured with a 140-character thought; 19-20 s at full size, the same choice in 2 of 3 scenes), 15-17 s in the simulator runs |
| stop check | yes / no by a grammar | 3.4-4.4 s; right on 5 of 5 labelled positions |

Pointing: 6 of 6 visible targets within a few percent of the true pixel, 5 of 6 targets that were not in view
answered "none" (one table was "seen" that was out of view). A full decision point is about 45 s in the simulator:
12 s to look around (six views), 15-20 s to choose and point, the flight. Each output token costs 0.13 s, so every
reply is constrained and short.

**Memory.** The 27B takes 20 GB of the Jetson's 30. llama.cpp also keeps finished prompts in RAM, up to 8 GB by
default: with the simulator beside it the kernel killed the server in the sixth step of an instruction (out of
memory, 24 November). `scripts/qwen_server.sh` starts the same server with that cache off (`--cache-ram 0`); use
it, not qwen_test's `serve_llamacpp.sh`, beside this stack. About 7 GB stay free with the simulator running; on
the drone the detector, Track Fly, FAST-LIO2 and the lab console's containers have to fit in that, which is not
measured yet. `bash scripts/qwen_server.sh 9b` runs the 9B (7 GB) through the same code.

**Checked in simulation** (historical: `scripts/run_qwen_sim.py` in the Python simulator with the 2-D planner, both
removed on 30 November 2026; real Qwen3.8-27B, simulated LiDAR, one run each: not a success rate):

| World, instruction | Outcome |
| --- | --- |
| `moving_obstacle`: "Fly to the yellow box." A cart drives through the start point while the model thinks | DONE in 157 s, 3 moves, 1.4 m from the box; one dodge, never closer than 0.95 m to the cart; 0 invalid replies |
| `two_rooms`: "Go through the doorway and fly to the yellow box." | reached the box (1.1 m, 6 moves, 15.4 m flown, no collision, clearance never under 0.82 m) but the mission ended ABORTED: the model called stop, the stop check said no, and the harness then had no way on. That dead end is fixed (a stop is now taken when the model asks again for the thing the drone has measurably reached); the instruction has not been re-run since |
| the same cart with a model that takes 45-100 s (test) | dodged, waited, flew back to within 0.3 m of the hover point, then flew the move; never closer than 1.0 m |

In `two_rooms` Qwen flew past the doorway, back through it and forward again before going to the box. The line
the harness writes after a move toward something beyond the camera's range ("... so it is not reached yet") was
written for Molmo2; Qwen repeats it as a fact ("the doorway is still ahead and not yet reached"). Changing that
wording needs its own measurement with both models and is open.

**Not done.** The instruction evaluation (14 episodes twice, 71% with Molmo2) has not been run with Qwen. Nothing
here has run on the real sensors or flown. The console still says "Molmo2" in its labels. Live commanding still
needs the autopilot's own position (GPS, outdoors): with FAST-LIO2 as the pose nothing is commanded (see
[Live commanding](#live-commanding)); indoor flight on the LiDAR pose means feeding that pose to ArduPilot, a
change on the autopilot that has not been made.

```bash
bash scripts/qwen_server.sh                                   # the model
bash scripts/run_gazebo.sh results/gazebo/<new-name> --mission instruction --instruction "..."   # the whole loop
```

## The agent (instruction following)

AgenticNav's idea: the vision-language model never outputs a motion. It calls tools; deterministic code
turns a pixel into metric facts or into one validated move, and tells the model why when it refuses. What
was taken over, and what was changed for a pointing model on a drone:

| AgenticNav | Here | Why it differs |
| --- | --- | --- |
| N heading-aligned views per decision point | 6 views 60° apart (config: 1, 4 or 6), taken by turning in place | the D435i's colour image is 56° wide: four views leave 34° gaps, six leave 4° |
| a map image with visited places, every step | the same: top view, heading up, obstacles, numbered places | |
| `recall(place, view)`: a cached past view on request | the same, cache bounded (24 views) | |
| all images in one prompt | one composite image (views + map + recalled view) | the Molmo2 server takes one image per prompt |
| `move_to(view, u, v)` in one reply | `move_to(view, "what")`, then Molmo2's own pointing finds the pixel | Molmo2 points at full resolution in its native format; coordinates inside JSON are not what it was trained for |
| | pointing searches the other views when the named one shows nothing, and only then asks for "the place to fly to in order to reach it" | the tool choice is made on small tiles and names the wrong view often; a thing right in front of the camera is often not recognised |
| stopping margin, largest step, step quantum | the same formula: ρ = Δ·⌊min(ρmax, max(0, d − m))/Δ⌋, m = 0.9 m, ρmax = 3 m, Δ = 0.25 m | |
| forward corridor check in the depth image → Execute / Reselect | check on the 3D map (camera + LiDAR): clearance of the straight line, else a goal in the free region connected to the drone (SUPER flies the way round), else a shorter step; geofence and people too → Execute / Reselect with the reason; a move SUPER cannot fly ends early with the reason | the map knows what the single depth image does not; a drone can go around |
| invalid depth is refused | a pixel beyond the depth range is a bearing, flown one step | outdoors most of the image is beyond 8 m |
| `query_depth`: depth at pixels and an action preview | the same (5×5 min/mean/median, and what `move_to` would do) | |
| `stop()` | `stop`, accepted when a separate yes/no check of the views agrees | small models stop early; the check has a veto |
| (not specified) | budgets owned by the mission: 14 steps, 6 turns and 4 refused moves per step, 10 min | long missions are where language models lose track |
| (not specified) | the tool list itself changes: no measurement twice in a row, no recall twice, no stop again where the check said no; a move to the thing the drone already reached is answered without pointing | this is what stopped the loops the model fell into |
| (not specified) | the first move (or every move) waits for the operator's approval | |

Each turn is two requests (about 4 s to choose, 1.5 s to point, on this Jetson). Every thought, call and
result is on the console ("Agent" card, and the "Agent's view" tab shows the image the model saw) and in
the run's log.

## Following a person

**Not offered in Agentic Navigation since 1 December 2026** (YOLO and the person tracker belong to
`yolo_fast_livo_UAV`; see "No YOLO here" at the top). The stack refuses it; the code and its tests are kept, and what
follows describes it as it was.

`follow_person` with a description asks Molmo2 to point once, finds the person box under that point in the
image it was asked about, follows that box through the images since (Molmo2 takes seconds; people move),
and hands the newest box to Track Fly's tracker (`/track_fly/select`, the same message its dashboard click
sends). With an empty description, click the person on the console's camera view. Then, 10 times a second,
the follower's proposed velocity (Track Fly's follower plans with SUPER since 30 November 2026; all three axes)
becomes a position setpoint one second ahead of the vehicle, and that goes through the gate like every other
setpoint. Track Fly runs `goal_source:=both`: it follows the person while no mission or agent goal is held, and the
mission cancels any goal left over when it starts. No fresh proposal for 0.6 s: hold. Person lost for 60 s: the
mission ends.

The mission also backs away, facing the person, where Track Fly's follower would not: from a person walking
toward the vehicle inside 4 m (a little faster than they come), and from a person inside the keep-out whom the
tracker has lost or only predicts (someone who walks up to the drone is lost first, when they no longer fit in
the image). Two changes were made to Track Fly's follower for the combination, both found in the simulated
flights (docs/RESULTS.md, section 2) to the 2-D follower of the time; that follower was replaced by Track Fly's
SUPER follower on 30 November 2026 and the changes went with it.

## Live commanding

**Unavailable since 30 November 2026** (see the top of this README): `--live` is refused everywhere. What follows
describes the live path as it was built and verified before, with the 2-D planner and the ArduPilot SITL harness
(both removed); the code is kept for when commanding is approved again.

Not flown yet. What was verified without arming, on the real flight controller and in ArduPilot SITL running the
X6's firmware with its own parameters behind the lab console's own MAVROS, and side by side with the lab console's
own flight commands (its ArduPilot node, unmodified: GUIDED, arm, take-off, velocity pad, go-to, land):
[docs/RESULTS.md](docs/RESULTS.md), section 8. agentic_nav's commands are the same MAVLink message as the console's
velocity pad (same topic, same MAVROS, same frame and type mask), with the direction computed in the world frame.

| | Start | What reaches the drone |
| --- | --- | --- |
| **Shadow** | `bash start_agentic_nav.sh flight` | Nothing that can move it. Every action is computed, gated and shown (console; `/agentic_nav/setpoint_proposed`, `/agentic_nav/cmd_vel_proposed`), with "would send: velocity ...". The one message: a telemetry request (position and attitude at 30 Hz, forgotten when the flight controller reboots; `--set link.request_rates_hz=0` turns it off) |
| **Live** | `bash start_agentic_nav.sh flight --live`, then type `LIVE` | Velocity commands through the lab console's MAVROS, only while all of these hold: the console's **Commanding** switch is ON (it starts OFF), the drone is **armed**, in **GUIDED** and **in the air** by the autopilot's own report (not on the ground, not taking off, not landing), the autopilot's pose arrives fresh at 10 Hz or more, Track Fly reports it healthy and it is the autopilot's own (not FAST-LIO2's, not the bench profile's fixed pose: the gate itself refuses both), the gate passes, and no other node is commanding |

Switching: stop (`bash stop_agentic_nav.sh`) and start again with or without `--live`. Within a live run, the
Commanding switch toggles between sending and only showing.

**A live flight, step by step**

1. Lab console: sensors and MAVROS started (its ArduPilot page). Then `bash start_agentic_nav.sh flight --live`
   and type `LIVE`. The banner reads "LIVE · commanding OFF · showing what would be sent".
2. Get the drone into the air in GUIDED, either way:
   * the lab's procedure: on the lab console, GUIDED, arm, take off (to the mission altitude, `flight.altitude_m`,
     1.5 m by default; above `geofence.max_alt_m`, 4 m, the stack would bring it down); or
   * the pilot arms and takes off by hand (LOITER, ALT_HOLD or POSHOLD), then GUIDED on the lab console's mode
     selector. (GUIDED is not on the X6's RC mode switch: positions 1-6 are RTL, POSHOLD, ALT_HOLD, LOITER,
     LOITER, ALT_HOLD.)
   Either way the pilot keeps the throttle stick centred from then on, so that a switch to LOITER holds altitude.
3. Start the mission in the agentic_nav console and watch what it would send.
4. Press "Commanding OFF · press to send to the drone". From now on the stack flies while the gate is open. It
   waits by itself until the autopilot reports the vehicle in the air: a velocity sent during a GUIDED take-off
   would end the take-off half way (ArduPilot 4.5.7 has no guard against that; tested).
5. To stop: press the switch again (zero velocity at once; the drone holds in GUIDED), or select LOITER on the
   transmitter (the lab's takeover; the mission ends for good, and GUIDED again does not resume it), or LAND/RTL
   on the lab console (the same).
6. While agentic_nav commands, leave the lab console's velocity pad and go-to alone: the pad makes agentic_nav stop
   for good (it yields); a go-to it cannot see, and its next command, 0.1 s later, would replace it. Switch
   Commanding OFF first.

**How a command reaches the autopilot.** The gated position setpoint becomes a world-frame velocity toward it
(1 m/s per metre, at most 1.5 m/s horizontally, 0.5 m/s vertically, yaw rate 2/s per radian up to 45 deg/s),
published on `/mavros/setpoint_velocity/cmd_vel_unstamped`; MAVROS (system id 255, the X6's ground-station id)
sends SET_POSITION_TARGET_LOCAL_NED (LOCAL_NED, velocity and yaw rate) over USB. The lab console's MAVROS loads
no `setpoint_position` plugin, so the velocity interface is the only one available; if a MAVROS with
`setpoint_position` is found instead, the stack sends positions (`link.setpoint_interface`). Measured in SITL:
2 ms from publishing to the wire (p95 4 ms), 3 ms from the autopilot's position report to the stack.

**When something goes wrong** (each measured in SITL with the X6's parameters, section 8):

* Commanding switched off, the gate closing, no setpoint, the control loop silent for 0.5 s, or the stack shutting
  down: a zero velocity is sent; from 1 m/s the drone stands still within 1.4-1.9 s.
* MAVROS or the Jetson dies: ArduPilot keeps the last velocity for `GUID_TIMEOUT` (3 s on the X6), then stops, and
  the ground-station failsafe (`FS_GCS_ENABLE` 1, 5 s) switches to RTL. From 1 m/s it coasted 3.6 m. The stack
  caps its speed so that such a coast, plus braking, still stops 0.75 m short of every mapped obstacle, 2 m from
  every person it tracks, and above the floor margin (`safety.coast_speed`); near obstacles that means slower
  flight (0.3 m/s at 1 m of free space ahead, 0.84 m/s at 3 m).
* The pilot moves the mode switch, or the drone disarms: the stack stops commanding for good.
* Someone uses the lab console's drive pad: the stack stops commanding for good and does not fight it.
* The vehicle is on the ground, taking off or landing (the autopilot's landed state, requested at 5 Hz): nothing is
  sent; a console take-off to 4 m went to 4.03 m untouched, and the stack's first command followed 0.03 s after
  the autopilot reported "in the air".
* The setpoint interface the graph offers changes while Commanding is on (MAVROS restarted with other plugins, a new
  subscriber): zero velocity on the interface the commands went out on, and nothing more is sent until Commanding is
  switched off and on again. A `ros2 topic echo` or a bag recorder on a setpoint topic is not taken for MAVROS (they
  used to switch a velocity link to positions nobody read). MAVROS itself cannot be recognised by name: the console's
  runs ROS 2 Jazzy in Docker, and this Humble host sees its subscription as `_NODE_NAME_UNKNOWN_`.
* Commanding switched off while a command is being sent: the switch waits for that send and brakes it. Nothing but
  zero velocities goes out once it returns (a command could follow the switch until 20 November).
* Track Fly's poses arrive more than 0.5 s late for 2 s (they are then stamped with their arrival time, which is right
  for a recording): nothing is commanded with them.
* The drone moves more than 60 degrees away from the commanded direction for 1.5 s (a MAVROS velocity frame other
  than LOCAL_NED, any mapping error): commanding is refused until the stack is restarted.

**Before the first live flight** (decisions for you; nothing was changed on the drone):

1. `GUID_TIMEOUT` 3 to 1 s, then `--set link.guided_timeout_s=1.0`: the coast after a crash drops from 3.6 m to
   about 1.6 m at 1 m/s, and the speed cap allows more speed near obstacles.
2. `SR0_POSITION` and `SR0_EXTRA1` to 30 (now 2 and 4 Hz). Not required: the stack requests 30 Hz itself and
   repeats the request every 10 s while the pose is slow. With the parameters set, the pose is fast from boot.
3. An autopilot fence as an independent backstop (`FENCE_ENABLE` is 0; agentic_nav's own is a 12 m circle).
4. Optionally GUIDED on an RC switch position (e.g. `FLTMODE5` = 4, GUIDED; position 4 stays LOITER), so the pilot
   can hand over and take back with the switch alone.
5. The lab console's drive pad: its "forward" moves the drone **east, whatever the heading** (MAVROS
   `setpoint_velocity` frame LOCAL_NED; measured in SITL: heading north, "forward" 0.3 m/s went east). Making it
   body-relative needs `setpoint_velocity.mav_frame: BODY_NED` in the console's MAVROS parameters (the console's
   repository; not changed here), and that would make every world-frame velocity, agentic_nav's included, go the
   wrong way: the direction check above would then stop agentic_nav within about 3 s (tested). The right fix for
   the pad is to rotate its forward command into the world frame in the console's own node.
6. Fly shadow first: a pilot flies the shown actions by hand (`docs/legacy/hybrid_nav_README.md`, "Flight test").
7. The lab console's own records (its `docs/RESULTS.md`) list only communication checks on the X6: no arm, take-off
   or velocity command has been recorded there. Its commands worked in SITL with the X6's parameters (section 8);
   its go-to flies at the X6's `WPNAV_SPEED`, 8 m/s (3.7 m/s reached over 10 m).

GUIDED needs the autopilot's position (GPS on the X6): outdoors only. With FAST-LIO2 as the pose (`lio` profile)
nothing can be commanded: its frame is not the autopilot's, so `--live` is refused there.

The X6 at 6.7 kg may not be flown over or close to people under the rules that apply to it (see
`track_fly/reports/`); person following near people needs the corresponding authorisation.

## Sensor and compute setup (decided 20 November 2026, not built yet)

Where the stack is going. Nothing below is the default yet; today the stack runs as described above, with
the lab console's `realsense2_camera` (colour + aligned depth) and the two detectors.

**Camera: the C++ driver, colour only.** Use Track Fly's `realsense_driver` (librealsense2, C++;
`TRACK_FLY_ARGS="drivers:=native"`) instead of the console's `realsense2_camera`, which used 94 % of a core,
mostly for streams nothing here reads. For now with **no depth stream and no depth-to-colour alignment**: the
driver publishes depth only with `person_input:=rgbd`, and `rgb` is the default. The driver needs the camera to
itself: press "Stop sensors" on the lab console first; its MAVROS keeps running. Not run on the camera yet
(`../yolo_fast_livo_UAV/docs/native-drivers.md`, "Not yet verified").

What has to change in the core first. Today `--source ros` (`agentic_nav/camera.py`) takes colour + depth
aligned to colour from the console's `/mavros/realsense/...` topics, and refuses frames whose depth is not
aligned. With colour only it gets no frames at all. Needed:

1. Read the driver's topics: `<camera_ns>/color/image_raw` and `.../camera_info` (`/camera/camera` by
   default), set with `--set camera.ros_color_topic=... camera.ros_info_topic=...`.
2. A colour-only camera mode, where the LiDAR provides what depth did:
   * the 3D map comes from LiDAR scans alone;
   * a pixel becomes a 3D point from the LiDAR points projected into the image, not from a depth image. Track
     Fly's `lidar_ranging.py` already does this for person boxes, and it is needed by `query_depth`, `move_to`
     and the followed target's 3D position;
   * the gate's "camera fresh" check is on colour.
   Without the LiDAR, a pointed pixel is a bearing only (as a pixel beyond depth range is today).

**LiDAR: C++ driver + C++ adapter in one process.** `drivers:=native` runs `mid360_driver` and
`livox_adapter_native` in one process: each scan is handed over in memory, without serialisation. The adapter
publishes one point per occupied 0.2 m cube (the mean of its points; `lidar_voxel_m:=0` for every point): live,
3,214 kept points became 775. The ground height is still measured on every point. While a VLM runs,
use the CPU backend (`lidar_backend:=cpu`, or `auto`). On an idle GPU, CUDA takes 0.26-0.44 ms per real-sized scan.
Behind another process that keeps the GPU busy, it waits about 5 ms per scan. The CPU path takes 0.3-1 ms and
does not depend on the GPU. The default is still `cuda`.

**Detectors: one YOLO26s for people and objects.** Run only the core's YOLO26s engine (TensorRT FP16,
`models/yolo26s_480x640_fp16.engine`, the exact 480x640 camera size, normalised on the GPU, no NMS), and drop
Track Fly's YOLOv8n. That is one network per frame instead of two on the same images. It is not a drop-in:
YOLO26 is end-to-end (its output is the final boxes), while Track Fly's detector (`onnx_detector.py` /
`trt_detector.py`) decodes YOLOv8's `[1, 4+classes, N]` output and runs NMS itself. Track Fly needs a YOLO26
decode path, or one detector node that publishes for both. Keep detection on the GPU with TensorRT. Measured on
20 November (Track Fly's YOLOv8n, 640x480):

* 11.3 ms a frame on an idle GPU: 8.2 ms inference, 1.5 ms numpy pre-processing, 1.6 ms decode + NMS;
* 10.1 ms behind a process that keeps the GPU busy: one long network holds its own, unlike the LiDAR's short
  kernels.

Later, each measured before it is adopted:

* pre- and post-processing in C++/CUDA, worth about 3 ms of CPU a frame on the YOLOv8n path; the core's
  YOLO26s path already normalises on the GPU;
* the detector on one of the Orin's DLA cores, to keep the GPU for the VLM. Some layers may fall back to the
  GPU.

**VLM: Qwen.** Wired in on 24 November 2026 with Qwen3.8-27B (see
[Qwen and the reflex](#qwen-and-the-reflex-24-november-2026)); the 9B runs through the same code
(`bash scripts/qwen_server.sh 9b`). llama.cpp was measured faster than TensorRT for it, on the same input.
Molmo2's server (port 8092) is still selectable with `--set vlm.backend=molmo vlm.url=http://127.0.0.1:8092`.

* **Decide:** a JSON tool choice; the reply is constrained to the tool schema. This fits Qwen as is.
* **Point:** "Point to the ...", read in Molmo2's own pointing notation. With Qwen alone, the point has to come
  from Qwen's own grounding output (pixel coordinates or a box in JSON), with its own parser and a check that it
  lands on the target.

Keep one VLM loaded during a flight. Two VLMs compete for memory, memory bandwidth and GPU time with each other,
the detector and the LiDAR. Speed comes from memory bandwidth and output length, not from custom kernels:

* short fixed-format answers (generation reads the whole model once per output token, at 7.5 tokens/s for the
  27B);
* small images (the console's 560 px "quick" mode; 336 px was not faster and missed a person);
* the fixed system prompt and tool list first, so the server can reuse them.

**Measured with Qwen loaded** (20 November, `scripts/bench_gpu_share.py`, results in
`results/gpu_share/2026-11-20_qwen9b.json`). The inputs were identical recorded ones: the RealSense frame, the real
MID-360 scan and a 20,000-point outdoor scan. Qwen3.5-9B received random short prompts with a 560 px image and
answered in 2-10 tokens. Medians:

| | Qwen idle | Qwen answering back to back |
| --- | --- | --- |
| LiDAR adapter, C++ on the CPU (real scan / 20k) | 0.29 / 0.99 ms | 0.31 / 0.99 ms |
| LiDAR adapter, CUDA (real scan / 20k) | 0.25 / 0.44 ms | 5.06 ms / 0.33 ms (p90 5.1 ms) |
| Track Fly's YOLOv8n (numpy pre-processing, one TensorRT call) | 10.9 ms | 10.1 ms |
| the core's YOLO26s (pre-processing in several small torch GPU steps, then TensorRT) | 7.6 ms | 14.8 ms |
| Qwen, one answer | 1.30 s | 1.52 s (p90 2.3 s) |

What it means:

* **While Qwen runs, the LiDAR adapter belongs on the CPU** (`lidar_backend:=cpu` or `auto`). Each of its short
  GPU steps waits for a time slice behind Qwen.
* **The same holds for small GPU steps around a detector.** YOLO26s doubled because its pre-processing is several
  small GPU operations; YOLOv8n, with CPU pre-processing and one TensorRT call, did not slow down. When YOLO26s
  becomes the only detector, do its pre-processing on the CPU or in one fused GPU step, then measure again. 14.8 ms
  still fits a 30 Hz camera.
* **Qwen loses about 17 % (median)** with the detectors and the LiDAR running beside it.

Still to measure: Qwen's image size (560 px against larger), free-text answers against fixed-format ones, and all
of this on live sensors.

## Layout

```
agentic_nav/        the core: stack.py (threads), mission.py, follow.py, agent/, safety.py (the gate), spine.py,
                    super_goal.py (goals to SUPER, its proposal back as setpoints), fc_link.py, mapping.py,
                    planner.py (the costmap and map queries; no route planner), reflex.py, vlm.py, qwen.py, ask.py,
                    console.py + console.html, gazebo_relay.py (Gazebo only), molmo/ (the Molmo2 server's client),
                    console_mavros.py + mavrelay.py (the real flight controller's read-only check)
agentic_nav/agent/  tools.py (query_depth, move_to), memory.py, policy.py, mission.py (the state machine), router.py
track_fly/          Track Fly, a full copy of yolo_fast_livo_UAV (src/track_fly and src/track_fly_drivers identical;
                    its ArduPilot SITL harness and LiDAR-odometry simulator left out), docs, tests, scripts, patches
ros_ws/             colcon workspace: track_fly, track_fly_drivers (symlinks), SUPER (pinned + track_fly/patches),
                    FAST_LIO (pinned + patch), vision_msgs, ros_gz (with --with-gazebo)
config/             default.yaml, indoor_lab.yaml, outdoor_field.yaml, gazebo.yaml (the Gazebo check)
scripts/            run_nav.py, run_gazebo.sh/.py + analyze_gazebo.py (the check before flying), super_band.py,
                    qwen_server.sh, molmo_vllm.sh, eval_router.py, verify_live_fcu.py, fcu_readonly_probe.py,
                    livox_passive_bridge.py, run_tests.sh, run_all_tests.sh, ...
tests/              the core's tests (fakes.py: a point-mass link, ray-cast boxes, stand-in models; no simulator);
                    track_fly/run_tests.sh runs Track Fly's
docs/               RESULTS.md, DRONE_CONSOLE.md, legacy/ (hybrid_nav's README and notes)
```

Settings: `config/default.yaml`; the sections added by the combination are `spine` (Track Fly topics, LiDAR
into the map, ground), `follow`, `super` (goals to SUPER: heartbeat, carrot, arrival, timeouts), `agent` (views,
budgets, step sizes, approval), five keys of `safety` (`still_radius_m`, `latency_s`, `max_decel_m_s2`,
`person_keepout_m`, `person_zone_m`) and the live-commanding keys of `link`. Their defaults and meanings are in
`agentic_nav/config.py`.

## Tests

```bash
bash scripts/run_all_tests.sh                 # the core's and Track Fly's suites (about 8 min)
bash scripts/run_gazebo.sh results/gazebo/<new-name> --mission goto_point --point 7.0 1.9   # the check before flying
venv/bin/python scripts/eval_router.py        # the command router on 60 labelled sentences (needs the model)
ROS_DOMAIN_ID=82 PYTHONPATH=/opt/ros/humble/lib/python3.10/site-packages:/opt/ros/humble/local/lib/python3.10/dist-packages \
    LD_LIBRARY_PATH=/opt/ros/humble/lib AMENT_PREFIX_PATH=/opt/ros/humble venv/bin/python scripts/verify_live_fcu.py
                                              # the real flight controller, disarmed: console MAVROS behind a relay
                                              # that forwards only read requests and telemetry rates (~1.5 min)
```

The one way to check the whole chain before flying is the Gazebo run. ROS tests run on an isolated ROS domain;
nothing in any test can reach the drone's ROS graph or the autopilot. What each test covers and what came out:
[docs/RESULTS.md](docs/RESULTS.md).

## External prerequisites

Not in this folder (too large, or system packages), and where they are expected:

| What | Where | Used by |
| --- | --- | --- |
| ROS 2 Humble, MAVROS (apt) | `/opt/ros/humble` | everything ROS |
| Gazebo Harmonic (apt, osrfoundation) | `/usr/bin/gz` | the Gazebo check |
| the venv | `venv/` (`bash setup_env.sh`) | the core |
| model weights and engines | `models/` (YOLO26s/YOLO11 engines, `models/track_fly/yolov8n.onnx` and its TensorRT engine) | detectors |
| Qwen (llama.cpp build + GGUF files, ~90 GB) | `QWEN_DIR`, else `../qwen_test`, else `../backup/qwen_test` | `scripts/qwen_server.sh` |
| Molmo2 vLLM server (venv-vllm, weights, serve script) | `MOLMO_DIR`, else `../Molmo_testing`, else `../backup/Molmo_testing` | `scripts/molmo_vllm.sh` (only with `vlm.backend=molmo`) |
| pyrealsense2 (RSUSB build) | `../venv`'s copy, or `~/opt/librealsense-rsusb` (`scripts/build_librealsense_rsusb.sh`) | `setup_env.sh`, `--source realsense` |
| third-party sources | fetched into `ros_ws/src` by `setup_ros_ws.sh` at pinned commits (SUPER 2ad3419, FAST_LIO cc3c9e8, vision_msgs 5f35e55, ros_gz 856e319) | the workspace |
| the drone console (console v2) and the lab console | `../console_v2`, `~/console`: separate systems this stack reads from | on the drone |

## Where the parts are documented

* The core's inherited features (object missions, far targets, Ask Molmo2, the bench mode, the shadow flight test;
  its SITL suites, historical): `docs/legacy/hybrid_nav_README.md`; open items: `docs/legacy/hybrid_nav_TODO_NEXT.md`.
* Track Fly (tracker, SUPER and its follower, the external goal, LiDAR adapter, FAST-LIO2, field test procedure):
  `track_fly/README.md`, `track_fly/docs/` (`super.md`, `lio.md`, `field-test.md`, `verification-2026-11.md`).
* The lab console and what is read from it: `docs/DRONE_CONSOLE.md`.
