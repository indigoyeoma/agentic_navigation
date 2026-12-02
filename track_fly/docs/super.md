# SUPER as the planner (30 November 2026)

`shadow.launch.py` starts YOLO, ranging, the person tracker, SUPER (`fsm_node`) and `super_follow`. Gazebo runs the same
launch file (`scripts/run_gazebo.sh`: camera, LiDAR and vehicle `external`, `use_sim_time:=true`). On the drone the command
is displayed and never sent (`test_no_actuation.py`).

| File | What |
| --- | --- |
| `track_fly/super_config.py`, `config/super_mid360.yaml` | SUPER's one configuration |
| `track_fly/super_follow.py` | goal choice, command law, limits, LiDAR-point step check (pure functions) |
| `track_fly/ros_super_follow.py` | the node: feeds SUPER, reads its setpoints, publishes `/track_fly/shadow/*` |
| `patches/super-2ad3419-real-time-follow-on.patch` | last of the SUPER series (order: `gazebo-follow-controller.md`); the series reproduces the built source exactly |

The patch lets SUPER run on wall time; restarts it when the vehicle's frame jumps; gives goals and the measured pose their own
threads (they were starved for up to 5.5 s by the replan timers); and compares the pose with a curve that starts after it was
measured (with replans at 15 Hz the normal case; the check silently answered nothing before). `Agentic_Navigation`'s Gazebo
follower uses the same binary; one run of it with this final build behaved normally.

## A goal from outside (`goal_source`, 30 November 2026)

`shadow.launch.py goal_source:=person|external|both` (default `person`: everything above is unchanged).

* `external`: SUPER flies to the point another program sends on `/track_fly/goal` (`std_msgs/String`, JSON
  `track_fly.goal.v1`: `stamp_ns`, `frame` `track_fly_world`, `id`, `xyz` = the vehicle's (base_link) position,
  optional `yaw_rad`; a cancel is `{..., "id": "<id or *>", "cancel": true}`). The sender must repeat it: a goal not
  repeated for `goal_timeout_s` (2 s) holds the vehicle (the proposal is braked to zero), so a dead sender cannot leave
  it flying. Messages with a stamp not newer than the last are ignored. An estimator reset drops the goal (it was in
  the old frame), and goals arriving in the 2 s after it are refused. A goal farther from the fence centre than the
  fence radius less the vehicle radius is refused (not moved to the edge); its height is clamped into the altitude
  band (0.1 m inside). SUPER gets the LiDAR's place when the vehicle stands at the goal (the mount offset at the
  present attitude); the follower flies SUPER's trajectory (`GOTO`) with every existing limit, the stale-input
  zeroing and the LiDAR-point step check, closes the last 0.5 m itself with the position gain (`AT_GOAL`), and says
  `arrived` within 0.3 m horizontally and vertically. A person the tracker follows is still kept out of; with nobody
  selected there is no keep-out. The detector, ranging and tracker still run but are not needed to move. Status:
  `goal_source` (in use now), `goal_source_setting`, `external_goal` {goal, age_s, note, counts, arrived}; the
  dashboard's intent shows the goal.
* `both`: external while a goal is held (until it is cancelled, refused or dropped on a reset; a goal no longer
  repeated holds the vehicle, it does not hand over to the person), the person otherwise. Agentic Navigation runs
  this way (its missions' and agent's goals, and its follow_person mission).
* Pure logic and tests: `super_follow.py` (`parse_goal`, `check_goal`, `GoalKeeper`, `active_source`,
  `_propose_external`), `test/test_super_follow.py` (stale goal, cancel, reset, fence, band clamp, arrival, zeroing,
  vertical motion kept, keep-out, limits); `test_no_actuation.py` checks the goal is an input only (a String
  subscription; nothing in the package publishes on `/track_fly/goal`; default `person`).
* Gazebo without any model: `scripts/run_gazebo.sh <dir> --goals "x,y[,z];..."` starts the launch with
  `goal_source:=external` and `scripts/gazebo_goals.py` (one goal after the other, repeated twice a second, the
  next when the status says arrived for 2 s or after `--goal-timeout-s`, then a cancel); `scripts/analyze_gazebo.py`
  reports each goal (reached, time, final distance, closest pillar, setpoint jumps, holds and their reasons).

Measured (one run, `~/track_fly_ws/runs/goals_01`, spacious pillar course, no person selected, `max_speed_m_s:=0.5`,
band 0.8-4.0 m, three goals of which the first and third pass a pillar on the straight line and the second is 0.5 m
higher): all three reached (within 0.3 m) in 21.1, 24.2 and 22.9 s over 7.3, 8.5 and 7.1 m; closest pillar 0.42,
0.81 and 0.36 m (the rig's radius subtracted); top speed 0.44-0.47 m/s; 0 setpoint jumps; holds only "planning"
(1-2 per goal, at its start) and one "no geofence yet" at start-up; after the cancel the proposal stayed zero. SUPER
climbed to 2.1 m on the way to the 1.5 m goals (it plans in 3-D over the whole band). The goal publisher of that run
sent at every status message instead of twice a second (15,000 messages; fixed afterwards, not re-run).

## Measured

* Tests: 908 passed, 1 skipped.
* Simulated ArduPilot flight (`scripts/sitl_flight`), pilot flying: distance from SUPER's curve at most 1.07 m (5.06 m before
  the thread fix). With a GPS glitch: two estimator resets, following again after 3.6 s and 2.4 s.
* Gazebo, spacious course (pillars): tracking 83-96 % in five runs, setpoint jumps 0. One run ended with the person lost; an
  earlier one lost them for good before the search carried the walking speed on. Evasion course: 93-96 %.
  With the soft lock, one run on the pillar course: 95.2 %, never declared lost, longest gap 1.9 s.

## Soft lock (`soft_lock:=true`, default; `false` = the strict rules)

For testing. Three matching views within 1 s instead of in a row; for 3 s a lone person where the hidden one should be counts
with a weaker match; the search lasts 2 minutes (was 20 s) over up to 25 m (was 8 m), growing at 0.8 m/s. The drone
therefore also searches (turns, flies slowly) for up to 2 minutes instead of 20 s. **The price:** a stranger who is alone in the image, on that spot, walking the same way and somewhat
similar in colour is taken for the person (`test_soft_lock.py` shows it). Use `false` with other people around.

## Open: the person is lost behind pillars

In the video of the long losses the person is hidden by one pillar and the drone flies towards it. Once visible they are
detected in 93 % of frames and locked on again within about 0.4 s. Tried and rejected on 30 November
(`~/track_fly_ws/bench/2026-11-30-relock/`):

* Softer lock rules (3 views within 1 s instead of 3 in a row; position lock). Replaying nine recordings: 87.7 % to 87.9 %. Kept on
  request as the soft lock above.
* Judging a goal by the whole trip to it. Two Gazebo runs: 10 % and 9 % tracking. "Stay" was always cheaper than catching up
  (4 s horizon, 1 s switching cost), so the drone stood still. The offline kinematic model did not predict this, nor does it
  reproduce the real losses: do not trust it for goal choice.

Other open points (external goals: goals in 3-D from a sender, i.e. a height other than the mission altitude, were
not tried beyond the one 0.5 m step above; nothing of it has run on the real drone): single speed steps of 15-18 m/s2 in some runs (cause not found); the rig's pose in Gazebo is the truth;
nothing of this has run on the real drone; unknown space is treated as free by the exploratory trajectory (as upstream), and
the step check sees only what the LiDAR returned.
