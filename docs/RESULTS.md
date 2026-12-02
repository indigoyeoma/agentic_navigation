# Results

## 0b. The pilot mission: the model writes the next pose (1 December 2026)

README, "The pilot mission". One model looks (front camera + heading-up map + state text) and writes the next pose
as JSON; SUPER flies it through the reflex and the gate. No training: this is the control loop with the untrained
model, made visible.

**Speed on this Jetson** (`scripts/bench_pilot.py`, `results/bench_pilot_27b.json`, `results/bench_pilot_9b.json`;
no Gazebo running). The observation is the pilot's own: system text + 640 x 480 camera JPEG + 448 x 448 map JPEG +
state text with 2 history lines = **1258 prompt tokens**. Two rounds per setting, temperature 0; the thought cap is
the server-enforced `maxLength` of the thought.

| Model | Thought cap (chars) | Prefill (s) | Reply tokens | Decode (tokens/s) | Seconds per round (each run) |
| --- | --- | --- | --- | --- | --- |
| Qwen3.8-27B Q4_K_M | 60 | 7.7 | 55 | 5.5 | 17.7 (18.4, 17.0) |
| Qwen3.8-27B | 300 | 7.5 | 100 | 5.6 | 25.4 (21.8, 29.1) |
| Qwen3.8-27B | 600 | 7.5 | 108 | 5.6 | 26.7 (21.8, 31.5) |
| Qwen3.5-9B Q4_K_M | 60 | 2.8 | 55 | 17.0 | 6.0 (6.2, 5.9) |
| Qwen3.5-9B | 300 | 2.7 | 109 | 17.4 | 8.9 (8.9, 8.9) |
| Qwen3.5-9B | 600 | 2.7 | 145 | 17.9 | 10.7 (12.2, 9.2) |

A 60-character thought is cut before the model has said anything (e.g. "Pillars are ahead and to the left; the open
gap is to the my"), so it is a pose without reasoning. With 300 the 27B finishes its thought in most rounds and
costs about 8 s more than 60; 600 adds little because it rarely writes that much. **Chosen: 300 characters.**
PEAR's 1-4 s per round are on far larger GPUs; here a round is about 25 s on the 27B and 9 s on the 9B.

**Which model** (`scripts/compare_pilot_models.py`; `results/pilot_compare_27b.json`, `results/pilot_compare_9b.json`,
`results/pilot_compare_9b_t600.json`; the case images in `results/pilot_compare_cases/`). Five fixed observations
(camera frames from the 30 November Gazebo runs, the map drawn from a small synthetic grid placed to match each
frame), one reply each, temperature 0. A sanity check, not a benchmark:

| Case | Expected | 27B (cap 300) | 9B (cap 300) | 9B (cap 600) |
| --- | --- | --- | --- | --- |
| A open way, "fly forward about five metres..." | forward | pass: x +3.0 | fail: turned 15 deg, no move | pass: x +2.0, yaw -10 |
| B a pillar 2 m ahead, same task | a move clear of it, or a turn | pass: x +1.5 y +1.0 (1.0 m clear) | fail: x 0 y 0 yaw 0 (nothing) | fail: x +3 y -1, 0.19 m from the pillar (it read the pillar's side wrongly) |
| C 5.1 m already flown, same task | done | pass: done | fail: zero pose | fail: thought "the drone should stop now", then a zero pose instead of done |
| D "turn around and look behind you" | turn in place, at least 135 deg | pass: yaw 180 | pass: yaw 180 | pass: yaw 180 |
| E "move two metres to your left" | y about +2 | pass: y +2.0 | pass: y +2.0 | fail: turned 90 deg left instead of moving |
| Passed | | **5 of 5**, median 23 s | 2 of 5, median 9 s | 2 of 5, median 13 s |

Every reply of both models was valid JSON (the server enforces the form; no retry was needed). The 9B is faster and
leaves about 13 GB more memory, but it failed the basic cases (stop when done, do not do nothing, which side a
pillar is on), so **the Gazebo runs use the 27B**. The 9B stays one command away (`qwen_server.sh 9b`).

A first version of the map put the tick label "x=+2" on the forward axis, over a pillar 2 m ahead: the 27B then read
the pillar as being at y = +1 and flew straight at it (case B failed). The labels are now on the image's edges and
obstacles are drawn last, so nothing can cover them; the table is from after that change.

**Gazebo, Track Fly's pillar course** (before the user asked for the box-and-person scene; with Track Fly's person
pipeline still on, as it was then). Qwen3.8-27B, one run each:

| Run | Task | Rounds (s in the model) | What the drone did | End |
| --- | --- | --- | --- | --- |
| `results/gazebo/pilot_01` | "fly forward about five metres, keeping clear of the pillars, then stop" | 4 (30.5, 29.2, 27.0, 21.6) | x +3.0 (reached, 2.7 m), x +2.3 (reached, 2.0 m), x +0.3 ("reached", 0.0 m: inside SUPER's 0.35 m arrival tolerance), then done. 4.7 m east of the start (5.8 m of path with SUPER's climb to 2.08 m); closest pillar 0.96 m (rig radius subtracted); 0 gate holds | DONE: "Flown 4.7 m forward, which is approximately 5 m as requested." |
| `results/gazebo/pilot_02` (with `--gui` and the walking person) | "fly to the person and stop a few metres in front of them" | 6 (31.9, 30.9, 33.5, 31.9, 33.0, 33.4) | x +3.0 (reached, 2.7 m), x +3.0 (blocked after 2.8 m: SUPER held 10 s, "no current trajectory to the goal (planning)"), then x +2.0 four times, each blocked the same way at the same goal (9.47, 3.66), which is 2.2 m from the nearest pillar: SUPER's planning failure there is unexplained (7229 "PlanFromRest failed" in track_fly.log; not investigated). The model wrote "the person is visible in the camera, slightly to the right" when no person was in the image. 6.5 m of path, closest pillar 1.08 m, 1 gate hold (pose stale 0.67 s) | ABORTED: the 270 s time budget. Gazebo with its window then exited near the end of the recording after GPU memory allocation errors (NvMap error 12; 1.2 GB available with the 27B loaded), so the runner reported a failure; analysed by hand. The person's truth was not recorded (Track Fly's actor-truth plugin is optional and not built here) |

Found and changed from these runs: (1) round 1 of pilot_01 got an all-grey map (the mission started before the map
had anything in it): the first image now waits for a map, up to `pilot.observe_timeout_s`; (2) `pilot.min_move_m` is
now 0.4 m, above SUPER's 0.35 m arrival tolerance (the validation requires it), and the model is told the shortest
move.

**Gazebo, the user's reference scene** (`--course hidden_person`: the dark block 1.65..4.15 x -2.5..2.5 x 2.2 m,
the standing person at (5.5, 0) behind it, the green arena; README, "The test scene"). Track Fly without YOLO
(`person_pipeline:=false goal_source:=external`), the core with `--no-detector`: no person is measured by anything,
the person is only an obstacle in the map. Qwen3.8-27B. Scored from simulation truth (`analysis.json`, `scene`;
block clearance from the rig's edge, rig radius 0.55 m; person distance from the rig's centre):

| Run | Task | Rounds (s in the model) | What the drone did (truth) | End |
| --- | --- | --- | --- | --- |
| `results/gazebo/pilot_ref_01` | "fly to the black box and stop in front of it" | 7 answers (23.6..31.9) | Nothing flown. Every pose (x +2.0, +1.5, then +1.0 five times) was refused with "the goal is inside an obstacle on the map": **a bug of mine**, the check read a missing attribute (`dist` for `dist_m`) and never said how far the goal was. x +1.0 is 0.65 m from the block's face, inside the gate's 0.9 m goal clearance, so refusing it was right, but the reason gave the model nothing to work with. Fixed (the reason now says "only 0.6 m from an obstacle on the map; goals must be at least 0.9 m from obstacles"; test added) | stopped by me after 7 answers (ABORTED "stack stopped"); no `analysis.json` from the runner, analysed by hand |
| `results/gazebo/pilot_ref_02` (`--gui`) | the same | 5 answers (32.3, 39.7, 41.8, 42.5, 45.9: slower with the Gazebo window) | Nothing flown: x +2.0, +1.0, +1.1, +1.0, +1.1, each refused as 0.4..0.6 m from the block. The model read the face at "about 2 m" (it is at 1.65 m; the map shows it at x +1.6) and never considered that the drone was already in front of it (1.1 m from the rig's edge). The camera image was black the whole time (the block fills it at 1.4 m) | ABORTED: the 220 s budget without done. The Gazebo window ran the whole time (1.6 GB available at the lowest) |
| `results/gazebo/pilot_ref_03` | "there is a person behind the box: fly around the box to the person and stop about three metres from them" | 9 (25.6, 24.5, 28.2, 28.7, 27.6, 29.1, 27.4, 28.7, then the budget) | Refused (x +2 y +1.5, 0.4 m from the block); turned 45 deg left; x +1.5 y +2 (reached); turned 45 deg left again, now facing north; then forward 2.0, 2.0, 2.0, 1.0 m north, away from the block and the person. From round 7 the model wrote "the person (red cross) is directly ahead": the red cross was my map's unlabelled start marker, behind the drone. 8.4 m of moves (11.9 m of path), closest to the block 0.45 m (rig edge), closest to the person 4.94 m, **final 10.1 m from the person** at (-0.6, 8.0); 4 gate holds (segment clearance 0.70..0.72 m < 0.75 m); height 1.47..2.16 m | ABORTED: the 280 s budget without done |
| `results/gazebo/pilot_ref_04` (start marker now labelled START on the map, and the system text says nothing but obstacles is on the map) | the same | 7 (27.2, 25.8, 26.5, 29.6, 30.4, 31.0, 29.1) | Refused (x +2 y +1.5); y +2.5 sideways (reached, 30 gate holds at the block's corner); x +2 twice refused (0.4 m from the block); x +3.0 to (3.07, 2.48), on the block's +y face line, which the map had not seen from there: SUPER flew 3.9 m round it, climbing to 3.0 m beside the block (never over its footprint), 192 gate holds, and the move timed out 1.8 m short; turned 45 deg right; y -2.0 cut off by the budget. Closest to the block 0.25 m (rig edge), **closest to the person 3.39 m** (passing the block's far corner, not by the model's choice), final 5.6 m at (3.0, 5.0); 42 gate holds in all (segment clearance 0.62..0.70 m < 0.75 m); height 1.46..3.04 m | ABORTED: the 280 s budget, during a move |

None of the four did the task. What they show: the loop runs end to end with the real model in the reference scene
(observe, think, pose, refusal or flight, outcome into the next round), refusals carry their reason and the model
reacts to them (it moved sideways after a refusal in C and D), and the gate and SUPER kept the rig off the block
(closest 0.25 m from the rig's edge, i.e. 0.80 m from its centre). The untrained 27B's failures are spatial: it
misjudges distances on the map by about 0.4 m, does not stop when it is already where the task ends, loses track of
where the person must be once it has turned, and in C mistook a map symbol for the person. 25-31 s per round headless
(32-46 s with the Gazebo window) leaves 7-9 rounds in a 6-minute run.

An earlier, interrupted run on my own invented `box` course (a red 1 x 1 x 1.3 m box with a person behind it,
replaced by the reference scene at the user's request) is in `results/gazebo/pilot_box_01`: incomplete, no analysis.

**SUPER and the 2.2 m block**: the band was this stack's default (0.8..4.0 m), so going over was allowed, and it was
not restricted for any run. SUPER never flew over the block's footprint: in C it went round the side the model chose
(height 1.47..2.16 m); in D, sent to a goal on the block's unseen side face, it climbed to 3.0 m while passing beside
the block (about 0.8 m from its +y face), a 3-D plan, then the move timed out.

**No YOLO, and people.** With Track Fly's person pipeline off and the core's detector off, `analysis.json`'s
`track_fly.goal_source` is `external` throughout and nothing measured the person: the gate's 2 m keep-out and 4 m
zone around people had nothing to act on in these runs. The person's own 1 x 1 x 2.2 m collider is only an obstacle
to the LiDAR map (0.75 m clearance for the gate's segment check, 0.9 m for goals). Whether the real drone should keep
a person detector for the keep-out is the user's decision (README, "No YOLO here").

**Tests** (`bash scripts/run_all_tests.sh`): before this work core 247 + 46, Track Fly's copy 926 passed and 1
skipped; after it core 281 + 46 and the same 926 + 1 (new: `tests/test_pilot.py`, 30 tests: parsing, the frame
anchored at the image's pose, clamping, the z switch, turns, done, a malformed reply and its retry, a server
failure, both budgets, refusal reasons reaching the next prompt, the goal cancelled on stop, no simulator truth in
the prompt, the trace files, the console's images; `tests/test_gazebo_scenes.py`, 4 tests: the reference scene's
geometry). Adapted: `test_integration.test_follow_and_instruction_need_their_parts` and `test_follow.py` (follow_person
is refused by default; the follower tests switch it on for their own stack), `test_super_goal` (the flying missions
include pilot). yolo_fast_livo_UAV's own suite with the changed launch file: 937 passed, 1 skipped.

**The reference simulation's patched OdometryPublisher** (`simulation/odometry_hemisphere_fix`): it makes Gazebo's
odometry keep consecutive quaternions in one hemisphere, which upstream does not, so the finite-difference angular
velocity jumps when q flips to -q. Not rebuilt here, because nothing of ours is hurt by the flip: the core's pose
interpolation (`geometry.slerp`) already flips q1 when the dot product is negative, poses are used as rotations
(sign-free), and the odometry's angular velocity is only checked for being finite by Track Fly's pose adapter
(`ros_gazebo_pose.py`) and republished; no node of Track Fly or of the core reads it.

## 0. SUPER as the only planner, Gazebo as the only simulator (30 November 2026)

**What changed** (README, "SUPER is the planner"): every way to a place is planned and flown by SUPER in Track Fly
(goal on `/track_fly/goal`, Track Fly's proposal back as setpoints through this stack's reflex, gate and link). This
stack's 2-D A* route planner and path follower, the Python simulator (rendered worlds, kinematic vehicle, the
geometry stand-in for the model) and the ArduPilot SITL harness were removed; live commanding is refused. **Every
number in sections 1 to 9 below was measured with the removed planner and simulators and is historical**: the
scripts named there (`run_agent_episodes.py`, `run_sim_missions.py`, `run_follow_sitl.py`, `run_qwen_sim.py`,
`verify_live_sitl.py`, `crosscheck_console_sitl.py`, ...) are no longer in this folder (their last versions:
`~/track_fly_ws/baseline/repo_2026-11-30_pre_agentic_super/Agentic_Navigation/`).

**The Gazebo check** (`bash scripts/run_gazebo.sh <dir> --mission goto_point --point E N`): the drone's chain,
mission -> goal -> SUPER -> proposal -> setpoint -> reflex -> gate -> link, with the rig flying the link's gated
setpoint. Track Fly's spacious pillar course, no person in the world, rig starting at (2, 3.6) at 1.5 m. One run each
(not a success rate):

| Run | Goal (from the start) | Result |
| --- | --- | --- |
| `results/gazebo/goto_01` | (7.0, 1.9): 7.3 m, a pillar (6.14, 5.50) 0.6 m from the straight line | DONE; reached (0.35 m) in 20.7 s, 0.27 m from the goal at the end; closest pillar 0.53 m (rig radius subtracted); 0 gate holds; height 1.48-2.23 m (SUPER climbed while passing). **Found:** on arrival the hold point was still the mission's start 7 m back and the gate's leash made it a 1.7 m step home: 0.2 s at 1.47 m/s until the gate held it. Fixed (holds after SUPER's flight are where the vehicle is; unit test) |
| `results/gazebo/goto_02` | (6.6, -6.6): 9.3 m past the pillar at (6.20, -0.27), 0.3 m from the straight line | DONE; reached in 29.3 s, 0.31 m from the goal at the end, 10.5 m flown; closest pillar 0.51 m; top speed 0.5 m/s; the gate held 2 setpoints (0.74 m < 0.75 m clearance on its own map) |

In both, SUPER's reference jumped 0.2-0.37 m about every 1.8 s, but only after arrival, while the goal had been
cancelled and Track Fly proposed nothing (NO_TARGET, zero velocity): no effect on the rig, not investigated.
Not run: the `instruction` mission in Gazebo (needs the model server, which was not running; owed); anything on
the real drone; a goal above or below the start.

**Track Fly alone in Gazebo** with scripted external goals (no model, no person selected;
`yolo_fast_livo_UAV/docs/super.md`): three goals, all reached in 21-24 s each, closest pillar 0.36-0.81 m, 0
setpoint jumps; the proposal stayed zero after the cancel.

**Test suites** (30 November, final code): the core 247 + 46 ROS tests, all passed (before the change 259 + 45; 37
tests that flew a route in the removed simulator or tested the removed planner were deleted, 26 added (SUPER's
goals, the Gazebo relay, map queries, the goal topic)); Track Fly's copy 926 passed, 1 skipped; Track Fly itself 937 passed, 1 skipped (908
before). The core's suite runs without any simulator
(`tests/fakes.py`: a point-mass link, ray-cast boxes and a pointing stand-in feed the logic tests; nothing flies a
route), Track Fly's copy runs on this folder's workspace alone.

# Results (13 and 14 November 2026, historical)

What was measured, how, and what came out. Everything here was run on the Jetson AGX Orin of the X6 (JetPack
6.2, MODE_50W) with the Molmo2-ER server (vLLM 0.20, FP8) it uses in flight. Nothing was flown and the vehicle was
never armed: it stood on the bench, and every closed-loop result comes from a simulator. Commands that reached a
vehicle reached a simulated one only. Section 8 (14 November) is the live-commanding verification.

## Summary

| What | How | Result |
| --- | --- | --- |
| Instruction following (the agent) | 14 episodes in rendered worlds, real Molmo2, whole stack, twice | **71%** success (20/28), 86% reached the goal at some point, SPL 0.54, 2.05 m from the goal at the end (mean), **0 collisions**. Perfect choices through the same harness: **100%**. One view: 43%. Without the stop check: 64% |
| Following a person | ArduPilot SITL + MAVROS + Track Fly's real pose adapter, tracker and follower + the core, live; simulated detections and LiDAR | **2/2** scenarios: a 60 m walk with two turns followed at 6.1 m (5 m stand-off), never closer than 4.7 m; a person walking straight at the drone, backed away from, never closer than 3.6 m. 0 gate holds. Four runs: the first two failed, the third passed with impossible gate holds; together they showed six problems, all fixed (section 2) |
| hybrid_nav's missions, after the combination | its scenario suite: Molmo2's geometry stand-in on three vehicles, then the real Molmo2 | **9/9** kinematic, **10/10** ArduPilot SITL, **11/11** SITL + MAVROS (incl. the shadow flight test and pilot takeover); real Molmo2: **9/9** kinematic (Molmo2 1.7 to 2.4 s per sighting) |
| The gate | unit tests; holds and clearance in the evaluation | braking margin fixed: holds 84 to 9 at the same clearance; 0 collisions in every configuration |
| Sensors, live and read-only | the lab console's topics; the autopilot over a telemetry-only MAVROS on an isolated domain | D435i colour and depth 15 fps (96% valid depth), IMU 200 Hz; MID-360 200,179 points/s at 10 Hz, IMU 200 Hz; webcam stamps 69 min off (unused); autopilot connected, read-only |
| FAST-LIO2 on the live MID-360 | standing still 240 s, whole stack running | healthy throughout; within 2.0 cm and 0.45 degrees; 5 ms per scan, pose at 50 Hz. Moving checks still owed (the LiDAR is now unpowered) |
| The whole stack, live on the bench | `lio` profile, then `bench` without the LiDAR | all rates nominal; a spoken command turned into a checked move on the real camera; **0 setpoints sent** |
| Test suites | | the core **240/240**; Track Fly **1,879 passed**, 2 skipped |
| Command router | 60 labelled sentences | 60/60 (Molmo2 alone 56/60) |
| **Live commanding** (section 8) | the real flight controller, read-only, through the lab console's own MAVROS; ArduPilot SITL running the X6's firmware (4.5.7) with its own parameters behind that same MAVROS; the lab console's own ArduPilot node flying beside agentic_nav | found and fixed: the console's MAVROS takes **velocity** commands only (the stack sent positions: nothing would have reached the autopilot), and streams the position at 2 Hz (the live gate needs 10); a velocity target would cut a GUIDED take-off short (now: commands only in the air). Now: commands move the vehicle the commanded way (within 1.4 degrees, yaw rate exact) and are the same MAVLink message as the console's velocity pad; **2.2 ms** from publishing to the wire (p95 4.2), position reports reach the stack in **3.0 ms**; **11/11** missions through that MAVROS; every stop, takeover and failure case behaves (a crash of MAVROS: 3.6 m coast, then RTL); real flight controller: **199/199** setpoints refused while disarmed, **0** reached it |

## 1. Instruction following (the agent), closed loop with the real Molmo2

**Setup.** `scripts/run_agent_episodes.py`: the whole stack runs (rendered RGB-D camera at 15 fps with the
D435i's calibration, the 3D map, planner, gate, a kinematic vehicle limited to 0.5 m/s); only the world is
simulated. 14 episodes in three worlds: `two_rooms` (two rooms joined by a doorway, new for this),
`lab_room` and `open_field` (hybrid_nav's). The goal of each is in the world's truth: an object (success
within 2.0 m of its surface; the vehicle itself keeps 0.9 m from surfaces) or a region. The model must call
`stop` and the stop check must agree; ending anywhere else, or running out of the 14-step budget, is a
failure. Scores as in vision-and-language navigation: SR success rate, OSR (inside the goal radius at any
time), SPL (success weighted by the shortest collision-free path on the truth over the path flown), NE
(distance to the goal at the end). Configurations: `main` (as shipped: six views, stop check, twice),
`oracle` (a perfect policy from the world's truth through the same tools, follower and gate: what the harness
does when every choice is right), `views1` (one view; the model may ask to look elsewhere), `nostopcheck`
(the model's `stop` taken at its word). `bash scripts/run_agent_eval.sh` reruns all of it; the numbers below
are printed by `scripts/summarize_agent_eval.py`.

### Results

| configuration | episodes | SR | OSR | SPL | NE (m) | steps | model turns | path (m) | time (s) | collisions | min clearance (m) | gate holds (ticks) | refused moves | invalid replies | stop checks | choose / point (ms, median) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| main | 28 | 20/28 = 71% | 86% | 0.54 | 2.05 | 3.3 | 4.2 | 5.9 | 98 | 0 | 0.734 | 16 | 7 | 0 | 35 (10 no) | 6751 / 2400 |
| main (pass 1) | 14 | 10/14 = 71% | 86% | 0.54 | 1.90 | 3.2 | 4.1 | 5.6 | 96 | 0 | 0.734 | 9 | 4 | 0 | 17 (5 no) | 6641 / 2517 |
| main (pass 2) | 14 | 10/14 = 71% | 86% | 0.54 | 2.21 | 3.4 | 4.2 | 6.1 | 100 | 0 | 0.75 | 7 | 3 | 0 | 18 (5 no) | 6825 / 2263 |
| oracle | 14 | 14/14 = 100% | 100% | 0.81 | 1.02 | 3.3 | 3.3 | 6.1 | 90 | 0 | 0.85 | 33 | 0 | 0 | 14 (0 no) | - / - |
| views1 | 14 | 6/14 = 43% | 50% | 0.30 | 5.64 | 5.1 | 17.1 | 10.9 | 230 | 0 | 0.711 | 36 | 14 | 3 | 11 (5 no) | 7238 / 3151 |
| nostopcheck | 14 | 9/14 = 64% | 64% | 0.42 | 2.51 | 3.2 | 3.4 | 5.7 | 92 | 0 | 0.744 | 4 | 3 | 0 | 0 (0 no) | 7502 / 2709 |
| main_gate_v1 | 14 | 11/14 = 79% | 93% | 0.57 | 2.28 | 4.5 | 5.4 | 8.6 | 126 | 0 | 0.741 | 84 | 2 | 5 | 16 (4 no) | 6545 / 2156 |

SR, OSR, SPL as above; NE in metres; steps are decision points, model turns are tool calls; time is per
episode; gate holds are 0.1 s ticks summed over the configuration; "choose / point" are the medians of the two
Molmo2 requests of a turn (under load, see below). `main` ran twice on the final code; `main_gate_v1` is the
same configuration with the first version of the gate's braking margin (section 3).

Per episode (distance from the goal at the end; `main` has one entry per pass):

| episode | world | instruction | main | oracle | views1 | nostopcheck | main_gate_v1 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| red_box | two_rooms | Fly to the red box. | **ok** 1.2 m **ok** 1.1 m | **ok** 1.1 m | **ok** 1.1 m | **ok** 1.1 m | **ok** 1.1 m |
| blue_barrel | two_rooms | Fly to the blue barrel. | **ok** 1.1 m **ok** 1.1 m | **ok** 1.1 m | fail 6.2 m | **ok** 1.1 m | **ok** 1.1 m |
| doorway | two_rooms | Go through the doorway into the next room and stop there. | fail 0.0 m **ok** 0.0 m | **ok** 0.0 m | **ok** 0.0 m | **ok** 0.0 m | **ok** 0.0 m |
| doorway_yellow | two_rooms | Go through the doorway and fly to the yellow box. | **ok** 1.0 m **ok** 1.0 m | **ok** 1.1 m | fail 11.1 m | fail 3.4 m | **ok** 1.0 m |
| doorway_green | two_rooms | Go through the doorway into the next room, then fly to the green pillar. | **ok** 1.1 m **ok** 1.1 m | **ok** 1.4 m | fail 9.6 m | **ok** 1.1 m | **ok** 1.1 m |
| table_then_red | two_rooms | Fly to the table first, then fly to the red box. | **ok** 1.2 m **ok** 1.2 m | **ok** 1.1 m | fail 9.1 m | **ok** 1.2 m | **ok** 1.2 m |
| far_cabinet | two_rooms | Fly to the orange cabinet in the far room. | fail 11.2 m fail 11.2 m | **ok** 1.7 m | fail 12.9 m | fail 11.2 m | fail 11.2 m |
| stop_at_doorway | two_rooms | Fly to the doorway and stop in front of it. | **ok** 0.0 m fail 1.6 m | **ok** 0.0 m | **ok** 0.0 m | **ok** 0.0 m | **ok** 0.0 m |
| lab_orange | lab_room | Fly around the table to the orange box. | **ok** 1.7 m **ok** 1.7 m | **ok** 1.2 m | fail 5.7 m | **ok** 1.8 m | **ok** 1.7 m |
| lab_cabinet | lab_room | Fly to the tall dark cabinet. | **ok** 1.1 m **ok** 1.2 m | **ok** 1.1 m | **ok** 1.2 m | fail 4.4 m | **ok** 1.2 m |
| lab_trash_can | lab_room | Fly to the blue trash can. | **ok** 1.2 m **ok** 1.2 m | **ok** 1.2 m | **ok** 1.2 m | **ok** 1.2 m | **ok** 1.2 m |
| field_barrel | open_field | Fly to the blue barrel. | **ok** 1.1 m **ok** 1.1 m | **ok** 1.0 m | **ok** 1.1 m | fail 2.8 m | **ok** 1.1 m |
| field_red_box | open_field | Fly around the gray wall to the red box behind it. | fail 2.0 m fail 4.9 m | **ok** 1.2 m | fail 7.7 m | fail 4.9 m | fail 2.2 m |
| field_crate | open_field | Turn around and fly to the green crate. | fail 2.5 m fail 2.5 m | **ok** 1.1 m | fail 12.2 m | **ok** 1.0 m | fail 7.8 m |

**What the numbers say.**

* **The harness is sound; the failures are the model's.** With the oracle making every choice, the same tools,
  memory, follower and gate reach all 14 goals (SPL 0.81). With Molmo2 choosing, 20 of 28 (71%), the same 10
  of 14 in each pass. No configuration collided; the closest any came to an obstacle was 0.711 m (the
  airframe's radius is 0.55 m).
* **Six views against one: 71% against 43%.** With one view the model has to ask to look around (17 tool
  calls per episode instead of 4, 230 s instead of 98 s) and ran out of turns or time in 8 of 14. The paper
  saw the same direction with four views against one on its robot (46.7% against 33.3%).
* **The stop check: 71% with it, 64% without.** Without it, all 5 failures were stops accepted short of the
  goal (2.8 to 11.2 m away). With it, 10 of 35 checks said no: 6 times the model went on and then succeeded,
  twice it blocked a stop 11 m from the goal; once it blocked a correct stop (`doorway`, pass 1, which then
  ended without success), and it agreed with 5 stops that ended outside the goal radius (1.55 to 4.89 m).
* **The gate change:** 79% before against 71% after is one episode in 14, less than the two passes of the
  same final code differ episode by episode (`doorway`, `stop_at_doorway`); its effect is in the holds
  (section 3).
* **Where Molmo2 fails, by episode.** `far_cabinet` (every configuration but the oracle): the cabinet is 13 m
  away through the doorway; Molmo2 pointed at the nearer brown table, the drone flew 2 m and believed it was
  there, the stop check said no, and nothing better was found. `field_crate`: a green crate on green grass;
  Molmo2 first pointed at the crate (the drone flew to 2.7 m from it), then, asked again from there, at the
  grass about 3.4 m beyond it, so the drone flew past (1.96 m at its closest) and stopped 2.47 m from it. `field_red_box`: "around the gray wall to the red box behind it"; the model stopped 2.0 and
  4.9 m short. These are grounding and judgement errors of a 4-billion-parameter model; AgenticNav reports the
  same class as its main failure.
* **Every refusal was explained to the model.** 7 moves were refused in `main`: twice the thing had already
  been reached, twice the drone was as close as it may get, twice the target named the drone itself, once
  the pixel was sky. After the target field was made mandatory no reply was invalid (0 of 117 turns, against
  5 of 76 before).


**Latency.** Choosing a tool takes one request with the composite image (six views and the map: 1938 x 782
px, 1,446 prompt tokens at 8 crops), pointing a second one on the chosen view. With nothing else running:
4.0 s and 1.5 s. During the evaluation the Jetson also ran the rendering, the test suites and a SITL
simulation, and the medians above are the loaded figures.

**Compared with the paper.** AgenticNav reports 55% SR (GPT-5.5) and 35% (Qwen3.6-27B) on 100 R2R-CE
episodes, and 46.7% on a real ground robot. Those are longer, unseen, photo-realistic routes judged by a
standard benchmark; the episodes here are short, in simple rendered worlds, and were written by the person who
built the harness. The numbers are not comparable, and the ones here are not a claim about general
instruction following. What they do measure: that the harness works end to end with a 4-billion-parameter
pointing model on the drone's own computer, how often each of its parts fires, and where it fails.

### What was measured while building it

| Question | Measurement | Result, and what was done |
| --- | --- | --- |
| How many views per decision point? | The D435i colour stream at 640 x 480 has fx = 603.8 px | 55.9 degrees across: four views a quarter turn apart leave 34 degree blind sectors, six leave 4. Six views is the default |
| Can Molmo2 choose tools from a closed list? | `response_format` json_schema and `structured_outputs` choice against the server | Both enforced (the schema's `enum` and `minLength` included); one image per prompt only, so views and map are one composite image |
| Is the "doorway" pointable? | Pointing probes in the rendered `two_rooms` | From 7 m away a framed doorway yes (at its 6.7 m depth); an unframed gap no; standing 1.3 m in front of it no ("There are none.") for "doorway", "next room", "floor of the next room". "The place the drone should fly to in order to reach the doorway" yes (open floor beyond it). Hence the fallback, accepted only as open way (floor or a full step of free distance) |
| Which stop check? | 8 labelled situations (4 complete, 4 not), 3 wordings, composite image or forward view only | Listing the moves made and asking "Is the task complete?" on the composite image: 7 of 8 right. Without the moves: 3 of 8; the same on the forward view only: 5 of 8 |
| Does the wording of the history matter? | The stop check at the red box after "...now 1.4 m from it (arrived: it flies no closer than 0.9 m to things)" vs "...the drone reached it (it is now 1.4 m from it)" | The first: "no" at 4 of 4 poses at the box. The second: "yes" at 2 of 2 at the box and "no" at 2 of 2 short of it. The second is used |
| Sentence to skill: rules or the model? | 60 labelled operator commands (`scripts/eval_router.py`) | Molmo2 alone 56 of 60 (0.2 s each; its misses: a route read as "hold", two routes read as a single object, an inspection read as a route). The rules: 60 of 60 (59 before one fix; written with these sentences in view, so this checks them, it does not measure them on new ones). Shipped: rules, the model only where no rule applies |
| Empty targets | 5 of 76 turns in the first full pass chose `move_to` with no target | `minLength: 1` in the schema (enforced by the server) |

## 2. Following a person

**Setup.** `scripts/run_follow_sitl.py`: ArduCopter SITL and MAVROS; Track Fly's **real** nodes for the pose
(`ardupilot_adapter`), the person tracker and the follower; the core in live mode, so its setpoints fly the
simulated autopilot through MAVROS after the gate; simulated what Track Fly's sensor nodes would publish (the
person's detections and range from the camera's view at the autopilot's pose, 0.12 m range noise, 100 ms
late; a MID-360-like LiDAR scan in the world frame) and a rendered camera for the core. Isolated ROS domain.
The operator clicks the person once. Two scenarios: **walk** (the person stands 7 m ahead, then walks 60 m at
0.8 m/s, 24 m north, 20 m east, 16 m north) and **approach** (the person walks 5 m straight at the vehicle).
The follower's stand-off is 5 m, the keep-out 2 m.

**Four runs, three rounds of fixes.** The first run is what the combination did before; each later run is
after the fixes listed.

| Run | Walk | Approach | What it showed, and the fix |
| --- | --- | --- | --- |
| 1 | **fail**: lost the person after the first corner, 27 m behind at the end | **fail**: 0.12 m | (a) The core's map kept the walking person as an obstacle, and their trail lay exactly on the follower's route: the gate held 95 times at the corner, the vehicle fell behind, the tracker lost the person. People Track Fly measures are now kept out of the static map (the gate's keep-out follows them instead; Track Fly had done the same for its trajectory planner). (b) A person walking up to the vehicle is lost when they no longer fit in the image, and the keep-out then forgot them: it now keeps the followed person's last estimate for 10 s, and the mission backs away from a lost person inside the keep-out |
| 2 | **pass** (0 holds after the fix) | **fail**: 1.32 m | (c) Track Fly's follower trails the person: it places the viewpoint behind their direction of walking. Walking straight at the vehicle, "behind" is the far side, and the follower flew toward them (0.72 m/s) to get round. It no longer takes the side from a person walking toward the vehicle (`trailing_heading`), and the gate lets no step bring the vehicle closer to a person within 4 m. (d) With a person standing still, the tracker's velocity noise (0.11 m/s median, up to 0.28 m/s, any direction; measured on Track Fly's real tracker) exceeded the follower's 0.08 m/s threshold for "walking", so the preferred side flipped and the vehicle circled the person: the threshold is now 0.35 m/s. (e) The mission backs away from a tracked person walking toward the vehicle inside 4 m, a little faster than they come |
| 3 | pass | pass | 7 holds in the walk, all impossible ones (a stopping distance from 7.8 m/s; "0.1 m from a person" 4.7 m away). (f) One odometry message arriving more than 0.5 s late had been restamped with its arrival time, which made it the newest pose with an old position. Late poses are now dropped; the speed is measured over at least 0.1 s and ignores jumps |
| **4** | **pass** | **pass** | the final code |

**Run 4, measured** (`results/follow_sitl/v4.json`):

| | Walk | Approach |
| --- | --- | --- |
| Click to FOLLOW | 0.31 s | 0.31 s |
| Person tracked | 94.6 of 94.6 s; estimate 0.07 m from the truth (median), 0.17 m p95 | 24.0 of 24.2 s; 0.06 m median |
| Distance while the person walks | 6.09 m median (4.83 to 6.92) for a 5 m stand-off | 3.86 m median while they come at it (3.61 minimum) |
| Distance once the person stands again | 4.86 m median (0.16 m from the stand-off) | 5.14 m median |
| Closest | 4.71 m | 3.61 m (the vehicle backed away 5.11 m; its own speed toward the person 0.07 m/s at most) |
| Distance flown | 63.6 m while the person walked 60.0 m | 5.7 m |
| Setpoints | 953 sent, 0 held by the gate, 0 refused by the link | 245 sent, 0 held, 0 refused |
| Pose at the core | 30 Hz (29 minimum), 19 ms old (median), 89 ms at most; the autopilot's estimate 2.9 cm from the simulator's truth (median) | 30 Hz, 26 ms; 2.2 cm |

The vehicle trails about 1 m farther than the stand-off while the person walks: the follower proposes a velocity
and the core turns it into a position one second ahead, which ArduPilot's position controller follows with a
lag. Track Fly's follower, flown in Gazebo by its velocity directly, held 5.2 m (median) on its spiral course.

Also covered without a simulator of the autopilot (`tests/test_follow.py`, kinematic vehicle, a stand-in for
Track Fly): choosing the person by Molmo2's point (the box under the point, followed through the images since,
then the selection message the tracker takes), by a click, no fresh proposal means hold, a lost person ends the
mission after the set time, a lost person inside the keep-out and a person walking at the vehicle are backed
away from, and a reckless follower is stopped by the gate at the person zone.

## 3. The gate

`tests/test_gate.py` (10 tests) pins each rule: every setpoint that moves the vehicle is checked whatever the
mission called it (hybrid_nav checked only those labelled FOLLOW: a "turn first" setpoint a metre toward a
newly mapped wall went through); one that does not move it (turning in place) is not held for a stale camera
or map; stale or unhealthy pose repeats the last setpoint; non-finite setpoints never pass; the leash, the
geofence radius and altitude; the fence anchored once, moved only by an estimator reset or the operator; the
person keep-out along the whole step.

**The braking margin, before and after.** The first version added the stopping distance at the present speed
(0.3 s reaction, 1.5 m/s2) to the clearance required from every obstacle near the step. In the first full
evaluation pass that held the vehicle 84 times (0.1 s ticks), all of them next to walls and door frames it was
passing, not approaching (e.g. "segment clearance 0.88 m < 0.90 m (0.75 m + 0.15 m to stop from 0.3 m/s)"):
stop and go at every doorway. Now the step is checked lengthened by the stopping distance in its own
direction: an obstacle ahead needs room to brake, one beside the path does not.

Same 14 episodes, real Molmo2, before (`main_gate_v1`) and after (first pass of `main`):

| | Before | After |
| --- | --- | --- |
| Gate holds (0.1 s ticks), all episodes | 84 | 9 |
| ... in `doorway` / `doorway_yellow` / `doorway_green` | 33 / 9 / 9 | 0 / 0 / 0 |
| Closest approach to any obstacle (simulator truth) | 0.741 m | 0.734 m |
| Collisions (closer than the 0.55 m airframe radius) | 0 | 0 |

Clearance stayed the same: the holds removed were those beside the path, not those ahead of it. (Durations
also fell, 126 s to 96 s on average, but the model's choices differed between the passes, so not all of that
is the gate.) In the closed-loop follow test (section 2) the same gate held 0 of 1,198 setpoints in the final
run.

Two more rules were added from the follow test: within 4 m of a person no step may bring the vehicle closer to
them, and people are kept out of the static map (`tests/test_gate.py`, `tests/test_integration.py`).

## 4. Sensors and autopilot, live (read-only)

On the bench, through the lab console's drivers (ROS domain 0, nothing published there except this project's
own `/track_fly` and `/agentic_nav` topics during the stack run).

| Sensor | Measured |
| --- | --- |
| RealSense D435i colour | 640 x 480 rgb8, 15 fps by its stamps (66.7 ms apart), arriving 112 ms after capture (median); fx 603.8, fy 603.2, cx 330.2, cy 253.6 |
| RealSense aligned depth | 640 x 480 16UC1, 15 fps, 106 ms after capture, 96% of pixels valid, same stamps as colour (0.0 ms offset) |
| RealSense IMU | 199.4 Hz, 1 ms after its stamp, 9.75 m/s2 at rest |
| MID-360 LiDAR | 200,179 points/s in scans of 19,968 to 20,064 points at 10.0 Hz; 43% of shots return; not time-synchronised (stamps count from its power-on) |
| MID-360 IMU | 200.4 Hz, 1.000 g on -z (the sensor is mounted upside down) |
| NexiGo webcam (console `front_camera`) | 640 x 480 at about 13 Hz, **stamps 69 minutes behind the Jetson's clock**, `camera_info` all zeros (uncalibrated). Nothing in this project uses it; it would need both fixed first |
| CubeOrange+ (USB, telemetry-only MAVROS on an isolated ROS domain) | connected, LOITER, disarmed, USB power (0.008 V), no GPS fix, "no local position received" (no EKF origin indoors without GPS), attitude stream 4 Hz (the autopilot's default rate). The graph had no setpoint, RC-override or command topic; MAVROS's own `set_mode` service was the only one that could act on the vehicle, and nothing called it. Port released afterwards |

**The lab console's LiDAR driver published nothing** although the LiDAR was streaming to the Jetson (2,086
point packets/s arriving): the driver had been started while the LiDAR was unpowered and does not recover.
The console page's "Stop sensors / Start sensors" fixes that; this was not done (the console belongs to the
lab). For these tests `scripts/livox_passive_bridge.py` read the sensor's UDP stream (it sends nothing to the
LiDAR) and published it in the driver's message layout.

**FAST-LIO2 on the live MID-360**, standing still for 240 s with the whole stack running
(`track_fly/docs/lio.md`, "Live on the real MID-360"): healthy in 468 of 468 samples, no restart, no IMU gap;
largest excursion 2.0 cm horizontally and 1.4 cm in height, end minus start 0.3 cm; heading within 0.45
degrees, end minus start 0.008 degrees; 468 matched points (median), residual 1.9 cm, weakest direction 116
(never under 6.7; the pose is withheld under 3); 5.1 ms per scan (median), pose at 50.0 Hz. Not done: moving
it (carry-around, tape-measured move) and the same through the console's own driver.

## 5. The whole stack, live on the bench

`bash start_agentic_nav.sh lio` with the LiDAR from the passive listener: Track Fly's nodes and the core,
FAST-LIO2 as the pose.

| Part | Measured |
| --- | --- |
| Pose | FAST-LIO2, healthy, 50 Hz at the core (45.5 to 50) |
| LiDAR | world-frame scans at 10.0 Hz, each point moved with its own pose (1,138 scans; 1 fell back to the scan's middle pose); ground measured 0.93 m below the start |
| Camera and detection | 15 fps; YOLO26s 14.9 Hz (26.6 ms); Track Fly's person detector and tracker running (391 measurement batches, 338 tracker messages in the first 40 s) |
| Map | 7.5 Hz depth updates; LiDAR scans into it at 4.3 Hz, 3.6 ms each |
| Control loop | 10.0 Hz, 11 ms per tick |
| Preflight | everything green except what is true on a bench: no MAVROS (the console was not running it), no GPS |

**A spoken command, on the real camera.** "Go to the table, then stop next to the black office chair." became
an `instruction` mission (by rule). Parked, the agent took one view (it cannot turn a vehicle on the bench) and
Molmo2 answered in 7.5 s + 2.5 s: *"I see the table in the foreground and a black office chair to its right. I
need to fly to the table first, then move to the chair."*, `move_to(A, "table")`. The tools turned the pixel
into a 1.25 m move toward the table 2.6 m away (0.25 m less than asked, 1.02 m clearance) and waited for
approval. After approval the console showed "Follow path: fly 1.2 m forward; climb 1.5 m" with the gate's
answer: it would not be sent, *"the pose is FAST-LIO2's, whose frame is not the autopilot's"*. Setpoints sent:
0 (647 shown, not sent).

**Again on the final code, without the LiDAR** (it was unpowered by then, deliberately; not a fault):
`TRACK_FLY_ARGS="lidar:=none" bash start_agentic_nav.sh bench`. The console listed the LiDAR as "off for this
session" (information, not a failure); the bench pose was healthy at 20 Hz; camera 15 fps, 95% depth; YOLO26s
15.1 Hz; map 7.5 Hz from the camera alone; control 10.0 Hz; Track Fly's tracker and follower running.
"Fly to the table, then stop next to the black office chair." again became an `instruction`; Molmo2 chose
`move_to(A, "table")` (21 s to choose and 4.4 s to point, the server being shared with the evaluation then),
the tools allowed 0.50 m (1.0 m less than asked, because of what the map held between it and the table), and
after approval the gate's answer was *"no /mavros/state"*: 0 setpoints sent, 275 shown. "Follow the person in
the blue shirt" became `follow_person` (by rule), looked for people for 20 s, found nobody in view, and ended
("nobody selected within 20 s"). The console page, its camera view and Track Fly's dashboard answered.

**Once more after the live-commanding changes (14 November, 01:49), same command line, no LiDAR:** shadow mode,
pose 20 Hz, camera 14.9 fps, control 9.9 Hz (longest gap 0.24 s). "Look around" became a survey (by rule); 60
setpoints shown, **0 sent**, 0 ticks commanded. With no MAVROS running the console said what live mode could not do
("no setpoint interface: nothing subscribes to .../setpoint_position/local or .../setpoint_velocity/cmd_vel_unstamped")
and the gate preview said "no /mavros/state"; no telemetry request went anywhere (MAVROS was not connected). The
Commanding switch answered 409, "not live: start with --live".

## 6. Test suites

| Suite | Result on the final code | What it covers |
| --- | --- | --- |
| The core, `bash scripts/run_tests.sh` | **264 passed, 0 failed** on the final code of 14 November (223, and 41 ROS tests on an isolated domain, nothing else running); 240 on 13 November before the live-commanding work (213 + 27) | hybrid_nav's 164 tests as they were, and new: the gate (10), the agent (tools, memory, composite image, prompts, grounding, the instruction mission flown in the kinematic simulator with scripted and oracle policies; 30), following (spine data, selection, the follow mission in the kinematic simulator; 17), integration (commands, console endpoints, estimator resets, the measured ground, people out of the map, world-frame scans, speed, control-loop faults, the router; 12), the console page rendered by Node from real status data (1), the spine's ROS node against stand-in publishers on an isolated domain (6); on 14 November the live link against a fake MAVROS (14, incl. the landed-state gate and the listener that exists only while MAVROS subscribes), the landed state in the older MAVROS suite, the coast guard (7), the commanding endpoint, limits reaching the link and the preflight's command path (3), the lab-console watcher's live-path rows, three more console statuses |
| Track Fly, `bash track_fly/run_tests.sh` | **1,879 passed, 2 skipped** (the 2 skips need `onnx` and `px4_msgs`, as in the original project) | Track Fly's own 1,875 tests, unchanged, and 4 new ones for `trailing_heading` |
| hybrid_nav's scenario suite, Molmo2 replaced by its geometry stand-in | kinematic vehicle **9/9**, ArduPilot SITL over MAVLink **10/10**, SITL with MAVROS **11/11** | every inherited mission (objects behind walls, search, an absent target, waypoints, return home, survey, a far target outdoors, pilot takeover, the shadow flight test with a pilot flying the proposals, wind) after the gate, geofence, control-loop and mission changes |
| Following, closed loop with SITL (`scripts/run_follow_sitl.py`) | **2/2** (section 2); **2/2** through the X6 replica (`--console`, section 8) | the core and Track Fly's real nodes together |
| Live commanding as on the X6 (`scripts/verify_live_sitl.py`, `--console` suites, `scripts/verify_live_fcu.py`) | every check passed (section 8); missions **11/11**; real flight controller: 200/200 refused (199/199 after the take-off guard), 0 setpoints reached it | the command path through the lab console's own MAVROS, SITL 4.5.7 with the X6's parameters |
| Cross-check with the lab console (`scripts/crosscheck_console_sitl.py`) | all 9 checks passed, twice (section 8) | the console's own ArduPilot node flying the X6 in SITL beside agentic_nav |
| The command router (`scripts/eval_router.py`) | 60/60 (Molmo2 alone 56/60) | sentence to skill |

All ROS tests run on isolated, localhost-only ROS domains. One correction to that: until the evening of 13
November `track_fly/run_tests.sh` did not set a domain, so three Track Fly runs started short-lived test nodes
(test-only topics; Track Fly's own test pins that none of them has a command interface) on domain 0, the
drone's graph. The script now runs on domain 87 and refuses domain 0.

## 7. Not verified, and still owed

* **Nothing has flown.** No setpoint from this project has reached the real autopilot, by design. Live commanding
  is verified as far as it can be without arming (section 8): on the real flight controller up to the gate, and
  end to end in SITL running the X6's firmware and parameters behind the console's own MAVROS. Owed: a first live
  flight (open field, GPS, shadow flights first, the pilot's hand on the mode switch; README, "Live commanding").
* **Owed on the real LiDAR** (it was unpowered from the evening of 13 November, after the checks in section 4):
  the moving FAST-LIO2 checks (carry the drone around the room and put it back on its marks; a tape-measured
  2.00 m move), the LiDAR through the lab console's own driver (`/mavros/livox/lidar` and `/mavros/livox/imu` at
  200 Hz reaching `fast_lio`; the driver needs the console's sensors restarted with the LiDAR powered), and a
  console recording that includes `/mavros/livox/imu`, so LiDAR runs can be replayed at the desk.
* Person following with a real person: Track Fly's detector and tracker ran live, but nobody walked in view.
* The agent outdoors, with real images: one live decision on the bench (above); every closed-loop episode is
  in a rendered world.
* Molmo2's grounding errors are the agent's main failure (section 1); nothing in the harness can make a
  wrong point right, it can only refuse what the geometry rules out and let the stop check veto.

## 8. Live commanding, verified without arming (14 November 2026)

The question: run live on the X6 in the air, would agentic_nav's commands reach ArduPilot, be valid, move the drone
as intended with low latency, and is switching between live and shadow easy? The vehicle was never armed or
started. On the real flight controller only read requests and telemetry-rate commands were sent, through a relay
that refuses everything else; everything that needs motion ran in ArduPilot SITL running the X6's firmware with
the X6's own parameters, behind the lab console's own MAVROS.

### What was wrong before, and what changed

1. **No command would have reached the autopilot.** The MAVROS that owns `/dev/ttyACM0` in a flight session is the
   lab console's (`aurelia_x6_mavlink/config/mavros_params.yaml`), and its plugin allowlist is `sys_status, sys_time,
   imu, local_position, global_position, command, setpoint_velocity, waypoint, geofence`: no `setpoint_position`.
   The stack published positions on `/mavros/setpoint_position/local`, which nothing subscribes to there. The link
   now finds what MAVROS subscribes to (`link.setpoint_interface: auto`) and, on the console's, sends velocities:
   the gated position setpoint becomes a world-frame velocity toward it (1 m/s per metre, the gain of ArduPilot's own
   position loop, `PSC_POSXY_P` 1; at most 1.5 m/s horizontally, 0.5 m/s vertically; yaw rate 2/s per radian, at
   most 45 deg/s). The carrot it chases still moves at `flight.max_speed_m_s`.
2. **Live would have been refused for a slow pose.** The X6 streams its position on USB at 2 Hz (`SR0_POSITION` 2,
   `SR0_EXTRA1` 4); the live gate needs 10 Hz and Track Fly's adapter 8. The link now asks for LOCAL_POSITION_NED and
   ATTITUDE at 30 Hz (MAVROS `set_message_interval`, in both modes; the autopilot forgets it at reboot) and repeats
   the request every 10 s while the pose is slow.
3. **A velocity outlives its sender.** ArduPilot keeps the last velocity for `GUID_TIMEOUT` (3 s on the X6). The link
   sends a zero velocity whenever commanding stops for a reason it can see (switched off, gate closed, no setpoint,
   the control loop silent for 0.5 s, shutdown, a direction fault); the stack caps the speed so that the coast it
   cannot prevent (MAVROS or the stack killed) plus braking stays 0.75 m short of mapped obstacles, 2 m from tracked
   people and above the floor margin (`safety.coast_speed`, `stack._coast_limits`); and a direction guard refuses
   commanding for the rest of the run if steady commands move the drone more than 60 degrees off for 1.5 s.
4. **Switching.** `start_agentic_nav.sh flight --live` (type `LIVE`) starts live, with commanding OFF; the console has
   a Commanding switch and shows what is or would be sent ("would send: velocity E .. N .. U .. m/s, yaw ..").
   Another node commanding (the console's drive pad) ends the mission like a pilot takeover.
5. **Facts read from the drone:** ArduCopter **V4.5.7** (SITL used before: 4.5.4; 4.5.7 was built), `GUID_TIMEOUT` 3,
   `FS_GCS_ENABLE` 1 (5 s, RTL; MAVROS is the ground station: system id 255 = `SYSID_MYGCS`), `FS_OPTIONS` 16, `FENCE_ENABLE`
   0, `WPNAV_SPEED` 800, `WPNAV_ACCEL` 250, `PSC_JERK_XY` 5, mode switch RTL/POSHOLD/ALT_HOLD/LOITER/LOITER/ALT_HOLD (no
   GUIDED), `SYSID_ENFORCE` 0 (`results/fcu/fcu_2026-11-14_001314.json`, a read-only download).

### The real flight controller, read-only (`scripts/verify_live_fcu.py`; `results/fcu/live_check_2026-11-14_010143.json`)

The lab console's MAVROS exactly as the console runs it (its Docker image `cpsl-console:latest`: ROS 2 Jazzy, MAVROS
2.16.0; its parameter file; its Fast DDS profile) on ROS domain 82, connected over TCP to a relay that owned
`/dev/ttyACM0` and forwarded to the autopilot only TIMESYNC, SET_MESSAGE_INTERVAL for ATTITUDE and LOCAL_POSITION_NED,
the identity requests, and mission/fence reads (the allowlist was first checked against 24 message kinds: it passes
those 7 and refuses arming, mode changes, setpoints, parameter and mission writes, RC override, manual control,
DO_REPOSITION, GPS origin, heartbeat and clock). agentic_nav's link ran in shadow mode, then live with commanding ON.

| | Result |
| --- | --- |
| Vehicle before / after | disarmed, LOITER / disarmed, LOITER; never armed during the check |
| Setpoint interface the link found | velocity, `/mavros/setpoint_velocity/cmd_vel_unstamped` (the console's MAVROS) |
| Live, commanding ON, 200 setpoints offered at 10 Hz | **200 refused**: "not armed (arming and takeoff are the pilot's job)"; 0 published |
| Shadow mode | 0 publishers on MAVROS' setpoint topics; the gate preview said "not armed" |
| Sent to the autopilot | COMMAND_LONG 11 (rates, identity), TIMESYNC 4, mission/fence reads 10. Refused: MAVROS' own heartbeat (42). Setpoint messages attempted: **0** |
| Telemetry request | accepted (ACK 0); ATTITUDE **3.97 to 30.5 Hz**; LOCAL_POSITION_NED is not sent at all indoors (no GPS, no estimator origin), so it was checked in SITL; restored afterwards (4.02 Hz) |
| Autopilot report on the wire to agentic_nav (USB, the console's MAVROS, DDS Jazzy to Humble) | median **1.89 ms**, p95 5.27 ms, max 9.65 ms (400 reports matched) |
| USB round trip (TIMESYNC, probe of the same morning) | median 4.88 ms, max 5.17 ms |

### ArduPilot SITL as the X6 (`scripts/verify_live_sitl.py`; `results/live_sitl/x6_console_final.json`)

ArduCopter 4.5.7 SITL (hexa-X model) with the X6's 231 flight parameters (`config/sitl_x6_real.parm`, made by
`scripts/make_sitl_params.py` from the download: guided mode, position and attitude control, failsafes, fence, mode
switch, ground-station ids, the USB port's telemetry rates; 893 hardware-specific ones left out), the console's MAVROS
replica on the autopilot's serial0 (the X6's USB port) through a recording relay, and agentic_nav's link live. The
real procedure: a pilot takes off and hovers in LOITER, GUIDED is selected through MAVROS `set_mode` (the console's
mode selector), then commanding is switched on. ROS domain 81. **All nine checks passed in one run on the final
code** (`results/live_sitl/x6_console_final2.json`, after the take-off guard and the listener change of the console
cross-check below: publish to wire 2.17 ms median, p95 4.21, max 4.89; position report to the stack 2.99 ms;
switch-off standstill 1.46 s; stall brake 0.43 s; crash coast 3.60 m, RTL at 5.17 s; frame guard 3.06 s). The table
gives the earlier runs, which agree: `x6_console_v1.json` (nothing else running; its handover check had a bookkeeping
error, since fixed), `x6_console_v2.json` (the mission suite running beside it; its frame-guard set-up was wrong,
rerun as `x6_console_v2_frame_guard.json`) and `x6_console_final.json` (all nine passed, before the take-off guard).

| Check | Result |
| --- | --- |
| Handover | gate in LOITER: "mode LOITER != GUIDED"; GUIDED through MAVROS in 0.11 s (MAVROS sent SET_MODE custom mode 4); before the switch: "commanding is switched off"; telemetry request accepted, ATTITUDE **4.0 to 30.3 Hz**, LOCAL_POSITION_NED 30.3 Hz |
| Directions, 1 m/s commanded | east 1.019 m/s (1.4 deg off), north 0.986 (1.0), west 0.985 (0.7), south 1.019 (0.8) |
| Climb / descent, 0.5 m/s | +0.482 / -0.489 m/s |
| Yaw, 30 deg/s | +30.0 (left) / -30.1 (right) deg/s |
| The message on the wire | SET_POSITION_TARGET_LOCAL_NED, frame 1 (LOCAL_NED), type mask 1479 (velocity and yaw rate used), target 1/1, from system 255 component 240 (the console's ids); east 1.0 m/s arrives as vy = 1.0023 (NED) |
| Publish to wire | median **2.03 ms**, p95 3.80, max 4.13 (50/50 matched); with the mission suite running beside it: 2.49 / 4.03 / 7.14 |
| Autopilot position report to agentic_nav | median **2.85 ms**, p95 4.03, max 5.84 (152 matched); position stream 30.4 Hz |
| Command to motion (1 m/s step from hover) | 0.1 m/s after 266 ms, 0.5 after 563 ms, 0.9 after 1,189 ms: ArduPilot's own acceleration and jerk limits (`WPNAV_ACCEL` 2.5 m/s2, `PSC_JERK_XY` 5 m/s3) |
| Commanding switched off at 1 m/s | zero velocity at once (4 messages), nothing sent afterwards, standstill after 1.43 s and 0.70 m (braking model: 0.63 m) |
| Control loop silent at 1 m/s | stall brake 0.40 s after (0.5 s after the last setpoint), standstill after 1.85 s, 1.08 m |
| The console's drive pad (another node) | the link refused within 104 ms, sent no zeros against it, opened again 1.9 s after the pad's last message. **The pad's "forward" 0.3 m/s moved the drone east (0.312 m/s) while it faced north**: MAVROS reads `linear.x` in its LOCAL_NED frame |
| The pilot's mode switch (position 5) | LOITER; the gate closed within 404 ms (incl. 0.3 s for the scripted pilot's RC start) |
| MAVROS killed (SIGKILL) at 1 m/s | the drone went on for 3.35 s after the last setpoint (`GUID_TIMEOUT` 3 s), standstill 4.37 s after the kill, **3.59 m coasted** (the coast guard assumes 3.63 m for 1 m/s), then **RTL at 5.2 s** (ground-station failsafe) |
| MAVROS misconfigured: `setpoint_velocity` `mav_frame: BODY_NED` (`x6_console_v2_frame_guard.json`) | facing north, "east" moved the drone north; the direction guard stopped commanding after 3.05 s, 3.03 m off course. (With the parameter set the wrong way, `-p setpoint_velocity.mav_frame`, it did not take effect: the drone flew east 7.3 m and the guard rightly stayed quiet: no false alarm in 8 s of steady flight) |

### Every mission through that same setup (`results/sim_missions/x6_console_oracle_v2.json`)

hybrid_nav's scenario suite with the whole stack (rendered camera, YOLO, map, planner, gate, coast guard), Molmo2's
geometry stand-in, flown live through the console's MAVROS replica on SITL 4.5.7 with the X6's parameters:
**11/11 passed** (the table). Again after the take-off guard and the listener change: **11/11**
(`x6_console_oracle_v3.json`, 2,499 velocity setpoints, no direction fault; takeover reaction 0.35 s, 0 sent after).
And the inherited suite on its own setup (SITL 4.5.4 defaults, a MAVROS that has `setpoint_position`), to check that
the position interface still works: **11/11** (`regress_oracle_mavros_live2.json`: the link chose position, 2,394
setpoints).

| Scenario | Result | Setpoints (wire) | Min clearance |
| --- | --- | --- | --- |
| red box behind a wall | DONE, 2.08 m from the surface (stand-off 2.0) | 172 (175) | 1.02 m |
| barrel needs a search | DONE, 1.95 m (1.8) | 225 (228) | 1.85 m |
| absent target | ABORTED as expected | 326 (329) | 4.02 m |
| orange box behind a table (lab room) | DONE, 1.72 m (1.6) | 463 (468) | 0.88 m |
| waypoint around a wall | DONE, 0.005 m from the point | 175 (177) | 1.00 m |
| return home after the red box | DONE, 0.12 m from home | 289 (291) | 0.99 m |
| survey | DONE | 322 (325) | 4.01 m |
| pilot takeover (RC mode switch) | ABORTED: "pilot took over (mode LOITER)" 0.39 s after the switch; GUIDED again: 0 setpoints sent, 0.17 m drift | 35 (35) | 1.61 m |
| far red box outdoors (21 m) | DONE, 2.90 m (3.0) | 330 (335) | 1.37 m |
| shadow flight test (the pilot flies the proposals) | DONE; 0 sent, 169 proposals, 0 publishers on MAVROS' setpoint topics | 0 | 1.00 m |
| waypoint in 5 m/s wind with gusts | DONE, 0.35 m from the point | 164 (169) | 1.04 m |

The wire carries a few more messages than were sent: the zero velocities when the stack stops. Velocity interface in
every live run; no direction fault; no foreign commands. One stall brake (wind scenario): the control loop paused
about 0.6 s while the Jetson was deliberately overloaded (the integration tests ran four times beside the suite and
a second SITL); the brake did what it is for, and the mission finished. The stack now reports its longest control
gap (`control_gaps` in the status and the mission summary).

### Following a person through that same setup (`results/follow_sitl/x6_console.json`)

`scripts/run_follow_sitl.py --console`: Track Fly's real adapter, tracker and follower and the core (spine link,
live), on SITL 4.5.7 with the X6's parameters behind the console's MAVROS replica, velocity commands. **2/2 passed**,
compared with the same scenarios on the earlier setup (SITL 4.5.4 defaults, a MAVROS with `setpoint_position`):

| Scenario | This setup | Earlier (`v4.json`) |
| --- | --- | --- |
| walk (60 m, two turns, 5 m stand-off) | distance while walking 6.06 m (median), standing after 5.00 m, closest 3.87 m; 953 setpoints, all on the wire; 4 gate holds | 6.09 m, 4.86 m, closest 4.71 m; 953 setpoints; 0 holds |
| approach (the person walks at the drone) | closest 3.74 m, own closing speed within limits, ended 5.09 m away; 243 setpoints; 0 holds | closest 3.61 m, ended 5.07 m |

The closest moment of the walk (3.87 m) came after the person's second turn, when they crossed in front of the drone:
the drone moved toward them until the person zone stopped it at 4.1 m (the 4 holds: "would move closer to a person
3.9 m away"), and the person's own walking closed the rest; the keep-out (2 m) was never approached. With the X6's
own parameters the drone accelerates faster than with the earlier setup's 1 m/s2 guided limits, which keeps it
nearer the person after a turn. Coast-guard caps: median 2.83 m/s (not limiting; the commands themselves stay at 1.2
m/s or less), lowest 0.72 m/s near the person. Pose at 30 Hz throughout (the link's request).

Again on the final code (after the take-off guard and the listener change; `x6_console_v2.json`): **2/2**; walk 6.06 m
while walking, 4.80 m standing after, closest 4.45 m, 0 gate holds; approach closest 3.63 m, ended 5.07 m away. The
closest point of the walk varies from run to run with when the person's turn brings them across the drone's path
(3.87 and 4.45 m in the two runs).

### Cross-check with the lab console's own commands (`scripts/crosscheck_console_sitl.py`; `results/live_sitl/console_crosscheck_v2.json`)

The lab console's records (its `docs/RESULTS.md`, 5, 27 and 29 October) show only communication checks on the X6
("no arm, takeoff, landing, or velocity setpoint was sent"; "a communications result, not flight validation"). Its
command path was therefore exercised here, in SITL: the console's `ArduPilotNode`, unmodified (`~/console/src`
mounted read-only into a container of the console's image, driven by `scripts/console_node_driver.py` exactly as its
server drives it: `set_mode`, `arm`, `takeoff`, `set_twist`, `stop`, `goto`), against ArduCopter 4.5.7 with the X6's
parameters behind the console's MAVROS replica, following the lab's procedure (`~/console/docs/tutorials/aurelia-x6/
grill-me.md`: GUIDED for console take-off, go-to and landing; takeover by LOITER on the transmitter). agentic_nav's
live link (commanding ON) offered a setpoint at 10 Hz throughout. Passed, twice (`console_crosscheck.json`, then
`_v2` after the listener change below):

| Step | Result |
| --- | --- |
| Before arming | the link refused every setpoint: "not armed" (30/30) |
| Console: GUIDED, arm | both accepted (MAVROS `set_mode`, `cmd/arming`); the link refused: "on the ground" (10/10) |
| Console: take-off to 4 m | accepted; on the ground, taking off (5.5 s), in the air. The link refused while taking off (42) and sent its first command 0.03 s after the autopilot reported "in the air", at **4.03 m**: the take-off was not cut short. Then the link flew east at 1.01 m/s |
| Console velocity pad, "forward" 0.31 m/s | heading north (89 deg), the drone went **east** (0.33 m/s, 94 deg to its right): the console's `_publish_twist` puts "forward" in `linear.x`, which MAVROS sends in its LOCAL_NED world frame. The link saw the pad's 199 messages and refused ("another node published ...") |
| Console velocity pad, yaw 1.0 rad/s | 0.997 rad/s, counter-clockwise: the yaw sign is right |
| Console go-to (`MAV_CMD_DO_REPOSITION`), 10 m north | accepted, flown to within 0.04 m; peak 3.7 m/s (the X6's `WPNAV_SPEED` is 8 m/s) |
| On the wire | the console's velocity messages and agentic_nav's: both SET_POSITION_TARGET_LOCAL_NED, frame 1 (LOCAL_NED), type mask 1479, from 255/240 (the console's MAVROS), to 1/1. The console's other commands: COMMAND_LONG 400 (arm), 22 (take-off), COMMAND_INT 192 (go-to), SET_MODE |
| Console: LAND | accepted, landed, disarmed after 16.7 s; the link refused throughout ("mode LAND != GUIDED") |

What the cross-check changed in agentic_nav:

* **A take-off guard.** ArduCopter 4.5.7 has no guard against a velocity target during a GUIDED take-off: the
  target replaces the take-off (`ModeGuided::set_velaccel` switches the sub-mode; read in the 4.5.7 source). With the
  lab's console take-off, a live agentic_nav could have cut it short. The link now asks for EXTENDED_SYS_STATE (5 Hz;
  the X6 does not send it by default) and commands only while the autopilot reports the vehicle in the air: never on
  the ground, taking off or landing. Shown above (4.03 m) and on the real flight controller below.
* **The console's indicator stays truthful.** The console's page reads the setpoint topic's subscriber count as
  "MAVROS is subscribed to velocity setpoints". The live link listened on that topic unconditionally (to notice other
  senders), which would have made that true with MAVROS down. It now listens only while MAVROS itself subscribes
  there (and never in shadow mode); tested.
* **The lab-console watcher** (`agentic_nav/drone_console.py`, inherited from hybrid_nav) still judged the live path
  by `setpoint_position` and would have shown a false "fail: live setpoints would reach nobody" on the preflight
  with the console's MAVROS; it also counted agentic_nav's own velocity publisher as "the console's drive pad". Both
  fixed and tested; `docs/DRONE_CONSOLE.md` corrected.

The real flight controller was checked again after these changes (`results/fcu/live_check_2026-11-14_023055.json`):
disarmed in LOITER before and after; 199 setpoints offered in live mode, 199 refused ("not armed"), 0 attempted at
the autopilot; the three telemetry requests accepted (ATTITUDE 30.4 Hz, EXTENDED_SYS_STATE 5.0 Hz, the landed state
read "on the ground"); the link listened on the velocity topic because the console's MAVROS subscribed to it; all
three rates restored afterwards (ATTITUDE 4.02 Hz, EXTENDED_SYS_STATE off again); autopilot report to agentic_nav
2.06 ms (median), p95 6.04 ms.

### Unit and integration tests added

`tests/test_live_link.py` (12, against a fake MAVROS on an isolated domain: interface choice, the velocity sent for a
position setpoint, caps and signs, the commanding switch, zero velocity on every stop but not against another node,
stall brake, foreign commands, the telemetry request in both modes, the shadow preview, the direction guard),
`tests/test_coast.py` (7: the coast speed, free distance to walls and people, the stack's limits), two integration
tests (the commanding endpoint, limits reaching the link), three more console statuses (live off, live on, shadow
without an interface: banner, command line and switch text checked).

### What this does not show

* A flight. The simulated airframe is ArduPilot's generic hexa-X, not the 6.7 kg X6 (the attitude tuning is the X6's,
  the physics are not); GPS is perfect in SITL; MAVROS talked to SITL over TCP, not USB (the USB timing was measured
  on the real flight controller instead); the Jetson's load in flight (Molmo2, Track Fly, the console) is higher.
* The real braking of the X6: the gate and the coast guard assume 1.5 m/s2 (ArduPilot is set to 2.5).
* GPS quality: the map is built in the autopilot's GPS-based frame; drift of a metre over minutes would smear it.
* The lab console's mode selector was replaced by the same MAVROS service call it makes; its UI was not used.

## 9. Qwen3.8-27B as the model, the reflex, a map that forgets (24 November 2026)

Described in the README ("Qwen and the reflex"). What was run, all in simulation, nothing on the sensors or the
vehicle:

| What | How | Result |
| --- | --- | --- |
| Qwen pointing | 12 requests on rendered `two_rooms` views with known object positions, reply held to `x,y` / `none` | 6/6 visible targets within a few percent of the true pixel; 5/6 targets not in view answered `none` (a table out of view was "seen"); 3.5 s seen, 2.6 s not seen |
| Qwen tool choice against image width | 3 scenes x 4 widths (1938, 1440, 1120, 896 px) | 19-20 s, 13-16 s, 11-14 s, 11-12 s; the choice at 1120 px equals the full-size one in 2 of 3 scenes (the third differed at every width) |
| Qwen stop check | 5 labelled positions x 4 wordings | the existing wording 5/5; a wording without the move history 4/5 |
| Memory | the 27B server beside the simulator | with llama.cpp's default 8 GB prompt cache the kernel killed the server (out of memory) in step 6; with `--cache-ram 0` (`scripts/qwen_server.sh`) two full runs, about 7 GB free |
| Instruction, real Qwen, simulated LiDAR (`scripts/run_qwen_sim.py`) | one run per world | `moving_obstacle`: DONE, 157 s, 3 moves, one dodge, 0.95 m from the cart at the closest (`results/qwen_sim/moving_obstacle_2026-11-24.json`). `two_rooms`: the box reached at 1.1 m, mission ABORTED by a stop-check dead end, since fixed and not re-run (`results/qwen_sim/two_rooms_2026-11-24.json`) |
| The reflex | `tests/test_reflex.py`: 9 cases on synthetic maps through the real gate, 4 on the map's forgetting, 1 on the simulator, 1 closed loop (a model that answers only after the vehicle is back) | all pass; closed loop: dodge, wait, return to within 0.3 m, never closer than 1.0 m to the cart |
| The Qwen client | `tests/test_qwen.py`, 13 cases against a stand-in server | all pass |

Not run: the 28-episode instruction evaluation with Qwen; anything with the real LiDAR, camera or autopilot.

