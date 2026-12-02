> **Status, 30 November 2026:** steps 1-5 and 7 are done, step 6 only in part (LiDAR view and native adapter; the rig's pose is
> still Gazebo's). What exists now and its measured results: [super.md](super.md). Corrections to this plan: SUPER is LGPL-3
> (source headers), not GPL-2.0; not everything was tracked in git, so a snapshot was taken first; and the old run's stops were
> not shown to come from SUPER's failures (the one at 89 s was the tracker losing the person).

# Plan: SUPER as Track Fly's planner, in simulation and on the drone

Written 30 November 2026 for whoever implements it next. Nothing in this plan has been
implemented yet. Every "verified" statement below was checked in the code or in a run on
that day; file paths are relative to `~/drone_vla/yolo_fast_livo_UAV` unless absolute.

## What the user decided

1. The following pipeline is **YOLO picks and tracks the person, SUPER plans**
   (<https://github.com/hku-mars/SUPER>: 3-D voxel map, A\*, continuous polynomial
   trajectory with a backup trajectory).
2. **Simulation is only a test of what runs on the real drone** (sim-to-real). The same
   nodes, parameters and launch path must run in both. Gazebo may supply sensors and
   physics, nothing else.
3. **Remove the 2-D follower** ("the weird 2d"): the 2-D slice map, the 2-D viewpoint
   planner and the velocity gate built on them.
4. The difference between this project and `Agentic_Navigation` is only who chooses the
   goal (YOLO person tracker here, the agent model there).

Standing rules that still apply:

* **Never send a command to the real autopilot.** On the drone the command is computed
  and displayed only (`/track_fly/shadow/cmd_vel`, dashboard :8097).
  `src/track_fly/test/test_no_actuation.py` enforces it; keep it passing and extend it to
  the new node.
* Do not stop the user's model servers (Qwen / llama.cpp, ollama) to free the GPU.
* The user declined installing `numba` into the system Python. Do not add Python
  dependencies to `/usr/bin/python3` without asking.

## Where things stand (verified)

* SUPER is checked out and built: `~/track_fly_ws/native/src/SUPER`, upstream
  `hku-mars/SUPER` at `2ad3419`, with the 23 patches in `patches/super-2ad3419-*.patch`
  applied. Binary: `~/track_fly_ws/native/install/super_planner/lib/super_planner/fsm_node`.
* SUPER runs **only** in the Gazebo runner (`scripts/run_gazebo_perception.py --following`,
  wrapped by `scripts/run_gazebo_jetson.sh`), driven by
  `src/track_fly/track_fly/ros_gazebo_follow.py` (1,697 lines, hard-locked to Gazebo topics
  and simulated time).
* The real-drone launch `src/track_fly/launch/shadow.launch.py` does **not** start SUPER
  (no reference to it). It starts `shadow_follow` (`ros_shadow_follow.py`): 2-D rolling
  slice map (`rolling_map.py`), 2-D viewpoint planner (`planner.py`), `shadow_gate.py`.
* Today's SUPER run in Gazebo (`~/track_fly_ws/runs/watch_2026_11_30a`, spacious course):
  tracking 97.7 %, distance 4.84-5.44 m (5th-95th percentile) for a 5 m target, 1,862
  trajectories with 0 rejected, setpoints 5 mm apart (median). While the person walked the
  drone was stopped 11.2 % of the time (28 stops, longest 3.4 s); `super.log` has 39
  optimisation failures and 13 corridor failures.
* Today's 2-D follower run (`~/track_fly_ws/runs/simonly_2026_11_30b`, evasion course):
  tracking 99.5 %, distance 5.2 m median. This is the baseline being replaced.
* The person's Gazebo ground truth is **not** in the control loop. Only
  `scripts/record_gazebo_perception.py` and the analysis scripts read
  `/track_fly/evaluation/actor_pose`.
* The **drone's** pose in Gazebo is ground truth
  (`/track_fly/ground_truth/odometry` -> `ros_gazebo_pose.py` ->
  `/track_fly_gazebo_pose/validated_odometry`). This is the largest remaining gap to the
  real world (see step 6).

### SUPER's input contract as patched (read from the source)

`super_planner/include/ros_interface/ros2/fsm_ros2.hpp` and
`rog_map/include/rog_map_ros/rog_map_ros2.hpp` in the checkout:

| Input | Requirement |
| --- | --- |
| Cloud (`/cloud_registered`) | `frame_id == "world"`, points already in the world frame, little-endian |
| Odometry (`/lidar_slam/odom`) | `frame_id == "world"`, `child_frame_id == "lidar"`, stamp at most 200 ms old, unit quaternion |
| Exact sync (`track_fly_rog_exact_sync`) | cloud and odometry paired by **identical** stamp, at most 250 ms old |
| Goal (`/goal_pose`, PoseStamped) | `frame_id == "world"`, stamp strictly increasing, not in the future, at most 1 s old |
| Output | `mars_quadrotor_msgs/PositionCommand` on `/planning/pos_cmd` (flag 1 nominal, 2 backup), `PolynomialTrajectory` on `/planning_cmd/poly_traj`, commit `[1, generation, goal_stamp_ns, commit_stamp_ns]` on `/planning_cmd/trajectory_commit` |

**Blocker for the real drone:** three patched features throw at start-up unless
`use_sim_time` is true (`fsm_ros2.hpp` lines 434, 443, 468):
`track_fly_gazebo_planar_enabled` (height slab), `track_fly_visibility_enabled`
(needs a visibility snapshot built from the 2-D map) and
`track_fly_measured_rebase_enabled` (replan from the measured position).

## Target architecture (identical in Gazebo and on the drone)

```
 camera ──► YOLOv8n (ros_detector) ──► ranging (ros_mono) ──► tracker (ros_tracker)
                                                                     │ /track_fly/tracker/target
 LiDAR ──► livox_adapter ──► /track_fly/lidar/world_cloud            │
 pose  ──► /track_fly/vehicle/odometry (autopilot or FAST-LIO2)      │
                 │                    │                              ▼
                 └────────────────────┴──────────► super_follow (NEW, ros_super_follow.py)
                                                     goal 5 m from the person, person's
                                                     points removed from the cloud, frames
                                                     and stamps made to SUPER's contract
                                                          │ cloud + odom + goal      ▲ setpoints,
                                                          ▼                          │ polynomial, commit
                                                   SUPER fsm_node (3-D voxel map, A*, trajectory)
                                                          
 super_follow ──► /track_fly/shadow/cmd_vel + /track_fly/shadow/status + /track_fly/shadow/path
                        │
        drone: displayed only (dashboard)        Gazebo: ros_gazebo_shadow_drive relays it to the rig
```

The only Gazebo-specific processes are the simulator, the bridge, the pose adapter and
the relay that lets the rig fly the displayed command.

## Steps, in order

### 1. Lift the simulated-time locks in the SUPER patch

In the SUPER checkout, make the height slab and the measured rebase usable with wall
time, and stop requiring the visibility snapshot.

* Remove the `use_sim_time` throws for the planar slab and the measured rebase. Check
  every time comparison in `fsm/track_fly_measured_rebase.hpp` and the odometry callback
  (`fsm_ros2.hpp` 88-98) uses one clock consistently; on the drone the node clock is wall
  time and the odometry stamp may be the sensor-mapped clock.
* Rename the parameters without "gazebo" (`track_fly_planar_*`), keeping the old names
  as aliases is not needed.
* Leave `track_fly_visibility_enabled` off; it depends on the 2-D map that is being removed.
* Rebuild: `cd ~/track_fly_ws/native && colcon build --packages-select super_planner`.
* Regenerate the patch as a new `patches/super-2ad3419-real-time-follow-on.patch` and
  confirm the whole series still applies to a clean checkout and reproduces the tree
  (procedure in `docs/RESUME.md`, "After changing SUPER's source").
* Re-run the existing SUPER checks: `scripts/check_super_*.py`.

Done when: `fsm_node` starts with the slab and rebase enabled and `use_sim_time:=false`.

### 2. One shared SUPER configuration

New module `src/track_fly/track_fly/super_config.py`: builds SUPER's YAML and command
line from the pinned upstream config, for both the launch file and the Gazebo runner, so
they cannot drift. Move the overrides that are now inline in
`scripts/run_gazebo_perception.py` lines 320-409 into it (`robot_r`, A\* pool
`[320, 320, 64]`, `replan_forward_dt`, velocity/acceleration/jerk bounds, backup
penalties, `inflation_step`, `virtual_ceil_height`, the topic remaps under
`/track_fly/super/...`).

Real-vehicle values come from launch arguments (`vehicle_radius_m` 0.75,
`max_speed_m_s` 1.2, altitude band). `track_fly_rog_free_rays` must be **false**: a
MID-360 reports returns only. Because `frontend_in_known_free` is true, check how much
of an open field SUPER then considers plannable (see risks).

Done when: a unit test shows the launch and the runner produce the same YAML for the
same arguments.

### 3. The new node `ros_super_follow.py`

Entry point `super_follow` in `setup.py`. No Gazebo guard, no 2-D map. Inputs and
outputs as in the diagram. Responsibilities:

* **To SUPER:**
  * Cloud: republish `/track_fly/lidar/world_cloud` with `frame_id = "world"`, the
    followed person's points removed (`person_mask.py`: `person_mask`,
    `filter_xyz_cloud_bytes`; logic in `ros_gazebo_follow.py` `_mask_person`).
  * Odometry: the LiDAR's pose in the world with `child_frame_id = "lidar"` and the
    **same stamp as the cloud** (exact sync). The adapter already publishes
    `/track_fly/lidar/sensor_origin` with the cloud's stamp; take the orientation from
    the vehicle odometry at that time and the mount from `mounts.py`.
  * Goal: the point `standoff_m` from the person on the line towards the vehicle, at
    `nominal_height_m` above the ground (`/track_fly/lidar/ground` when present), yaw
    facing the person, stamped with a strictly increasing current time, at about 3 Hz.
    Keep the side of the previous goal so it does not flip. SUPER moves a goal that is
    occupied to a nearby free cell itself (within 3 m).
* **From SUPER:** validate setpoints with `super_trace.SuperTraceValidator`; pair
  polynomial, commit and setpoint generations as `ros_gazebo_follow.py` does
  (`on_super`, `on_poly`, `on_commit`).
* **Command:** `v = v_ref + k (p_ref - p_measured)`, yaw rate from the setpoint's yaw,
  then speed and acceleration limits, the person keep-out and the geofence from
  `safety_limits.py`. Zero when the pose, the target, the cloud or SUPER's setpoints
  are stale, and for 2 s after an estimator reset (as `ros_shadow_follow.py` does on
  `reset_count` changes, including re-framing home and the geofence).
* **Person lost:** hold position, turn towards the predicted position, and keep sending
  the last goal for the tracker's search window. The earlier SEARCH behaviour
  (`search_policy.py`) used the 2-D planner and goes away; say so in the docs.
* **Status:** publish `track_fly.shadow.status.v2` on `/track_fly/shadow/status` with
  the fields the dashboard reads (`state`, `reason`, `command`, `pose`, `person`,
  `path`, `ages_s`, `intent`, `sent_to_autopilot: false`), plus SUPER's counters
  (trajectories, failures, generation, backup in use). `path` is the committed
  polynomial sampled every 0.1 s.

Note what this removes on purpose: the independent 2-D obstacle check of each step.
Obstacle safety is then SUPER's corridor and backup trajectory alone. State this in
`docs/shadow-mode.md`.

Done when: unit tests cover goal placement, stamp rules, stale-input zeroing, the
velocity law and the keep-out, and `test_no_actuation.py` covers the new file.

### 4. Launch and runner

* `shadow.launch.py`: replace the `shadow_follow` node (line 481) with `super_follow`
  plus SUPER's `fsm_node` (from `super_config.py`). No switch back to the 2-D follower.
* `scripts/run_gazebo_perception.py`: one following mode. Start the same nodes with the
  same parameters as the launch file (import them from one place), plus the simulator,
  bridge, pose adapter and `ros_gazebo_shadow_drive`. Remove `--following`'s old path
  (`ros_gazebo_follow`, the laser-scan relay `lidar_rays`, `--free-rays`,
  `--visibility-aware`, `--exact-map` as options) and `--shadow` / `--legacy-shadow`.
* Update `run_gazebo_jetson.sh` and `run_gazebo_shadow_drive.sh` (one script is enough).
* Update `record_gazebo_perception.py` and `analyze_shadow_drive.py` for the new status.

Done when: `test_shadow_launch.py` passes with the new wiring and a Gazebo run starts.

### 5. Verify in Gazebo, then fix what the runs show

* Run the spacious and the evasion course. Compare with the two baselines above:
  tracking fraction, distance to the person, closest pillar clearance, time stopped while
  the person walks, SUPER failure counts.
* Investigate the 52 replan failures in `watch_2026_11_30a/super.log` ("Opt failed, Omg or
  thr or Pos violation", "GeneratePolytopeFromLine failed"); they cause the stops.
* Check `uptime` before trusting timings (other projects load this Jetson).
* After each run `pgrep -af 'gz sim|parameter_bridge|track_fly|fsm_node'` must list nothing.

### 6. Make the simulated inputs honest

* **Pose:** add an IMU to `gazebo/models/track_fly_drone/model.sdf` and run FAST-LIO2 as
  the pose (`vehicle:=lio`, `docs/lio.md`), keeping Gazebo's truth for scoring only.
* **LiDAR:** give the simulated sensor the MID-360's view (mounted upside down, -52 to
  +7 degrees) and run the C++/CUDA adapter that the real launch uses by default
  (`lidar_adapter:=native`), not the Python one the runner starts today.
* Ask the user before doing this step if it grows; it is separable from steps 1-5.

### 7. Remove the 2-D code

Only after step 5 passes. Use `git rm` (everything is tracked, so it is recoverable).
Candidates, each to be confirmed with `grep -rn "<module>" src scripts tests` first:

`ros_shadow_follow.py`, `shadow_gate.py`, `search_policy.py`, `planner.py`,
`planner_process.py`, `rolling_map.py`, `ros_gazebo_follow.py`, `gazebo_scan_map.py`,
`gazebo_velocity.py`, `gazebo_visibility_snapshot.py`, `trajectory_visibility.py`,
`gazebo_ray_cloud.py`, the laser-scan relay `gazebo/laserscan_relay/`, their tests in
`src/track_fly/test/`, and the docs that describe them.

Keep: `occupancy.py` if anything else still imports it, `safety_limits.py`,
`person_mask.py`, `super_trace.py`, `super_polynomial.py`, the detector, ranging,
tracker, adapters, dashboard.

Then update `README.md`, `docs/shadow-mode.md`, `docs/RESUME.md`, `docs/field-test.md`.

### 8. Other copies

`~/drone_vla/Agentic_Navigation/track_fly/src/track_fly` is a separate, diverged copy of
this package (differs in `shadow.launch.py`, `ros_shadow_follow.py`,
`vehicle_mounts.yaml`; has an extra `test_trailing_heading.py`). Its `follow_person`
mission reads `/track_fly/shadow/cmd_vel` and the shadow status (`agentic_nav/spine.py`,
`agentic_nav/follow.py`). Do not change it in this work; tell the user it still runs the
2-D follower until they decide to sync it.

## Risks to check early

* **Open ground.** With returns only and `frontend_in_known_free: true`, SUPER may have
  no known-free space to plan in far from structures. Measure it in Gazebo with the
  free-ray relay off before anything else in step 5.
* **Clocks on the drone.** Cloud stamps can come from the sensor-mapped clock
  (`clock_mapper.hpp`) while SUPER compares against its node clock (200-250 ms limits).
* **Memory.** SUPER's A\* pool is allocated up front; `[320, 320, 64]` was sized for the
  Gazebo field. The VLM servers share this Jetson's memory.
* **Load.** SUPER's replans took 0.11-0.21 s in narrow corridors under load, which is
  what `replan_forward_dt: 0.3` allows for.
* **Licence.** SUPER is GPL-2.0; it runs as its own process, like FAST-LIO2.

## How to run and test today

```bash
source /opt/ros/humble/setup.bash && source ~/track_fly_ws/native/install/setup.bash
cd ~/drone_vla/yolo_fast_livo_UAV
# tests (about 3 minutes)
OPENBLAS_NUM_THREADS=1 PYTHONPATH=src/track_fly:$PYTHONPATH PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
  python3 -m pytest -q -p no:cacheprovider
# SUPER in Gazebo as it is now (old Gazebo-only follower), about 3 minutes
scripts/run_gazebo_jetson.sh ~/track_fly_ws/runs/<new-name>
# the 2-D follower in Gazebo (baseline being removed)
scripts/run_gazebo_shadow_drive.sh ~/track_fly_ws/runs/<new-name> --dashboard-port 8099
scripts/analyze_shadow_drive.py ~/track_fly_ws/runs/<new-name>
```
