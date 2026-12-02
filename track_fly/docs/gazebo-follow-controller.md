> **Historical (30 November 2026).** The Gazebo-only follower described here was removed; see [super.md](super.md).
> Only the list of SUPER patches and their order below is still current.

# Gazebo-only SUPER follower experiment

## Changes in November 2026 (read first)

Several statements further down describe the gate as it was before the safety
review. Where they conflict, this section is current.

- **Person keep-out.** The gate compares the vehicle with the person estimate
  (radius 0.85 m plus twice the position sigma, the planner's person
  clearance) and removes any velocity that would close inside it within the
  braking horizon. It never changes commands at the runner's stand-off
  distances. With `person_keepout_retreat`, a person who walks inside the
  disc makes the gate back away, subject to the same obstacle checks.
- **Step check with a braking margin.** The step is checked over
  `max(0.25 s, latency + speed / deceleration)` with clearance 0.55 m plus the
  braking distance, and the speed is reduced (75 %, 50 %, 25 %) before the gate
  holds. The runner sets the deceleration to SUPER's own `max_acc`.
- **Committed-trajectory look-ahead.** The next 1.5 s of the committed SUPER
  polynomial must stay observed free with 0.55 m plus 0.05 m, re-checked on
  every map update. A rejected curve and all older ones are never followed
  again; a newer committed curve that passes resumes without a new goal or
  stop, provided the way back onto it is observed free.
- **Map evidence height.** Horizontal motion needs the body within
  `map_height_tolerance_m` (runner default 0.3 m) of every scan height that
  built the current map, so free space seen at one altitude does not authorise
  motion at another.
- **Watchdog.** The command is published before any diagnostics; any exception
  gives zero and a latch; a dead or silent watchdog makes the node publish
  zero and exit with status 70. Ctrl-C and SIGTERM send the final zero on a
  live context. The runner stops the follower before sending its own zeros,
  handles SIGTERM/SIGHUP, and stops every process it started.
- **Start-up.** An input that has never arrived is a wait ("waiting for first
  target"), not a latch; reversed clocks, malformed data and identity changes
  still latch.
- **Acceleration** is limited in simulated time at any real-time factor.
- **Facing the person while held.** During recoverable planning holds the gate
  turns in place toward a fresh tracked person (bounded yaw rate, footprint
  observed free, translation measured stopped) instead of commanding all zero.
- **Planner in a child process** (`planner_process.py`, parameter
  `planner_process`). In-process planning competed with mapping and the
  watchdog for the interpreter lock; on a busy Jetson that turned 20 ms plans
  into 300-800 ms and expired the candidates.
- **Followed person kept out of SUPER's map** (`person_mask.py`, parameter
  `super_person_mask`). The person's returns otherwise leave occupied voxels
  along their path that ROG-Map cannot clear once the vehicle is above them
  (its raycasting starts 0.5 m from the sensor), and SUPER then cannot build a
  corridor from the vehicle's position. Only hits within 0.45 m + 2 sigma
  (at most 0.7 m) of a fresh, confident estimate and below 2.1 m are dropped;
  the person remains an obstacle in the gate's own 2-D map and keep-out.
- **SUPER measured rebase** no longer waits forever when the vehicle is already
  stopped at the trigger (two time bases were compared); see
  `docs/super-measured-rebase.md`.
- **Runner:** the selection waits for a confident, stable range (a first frame
  showing only the upper body once selected a point 14 m away); display and
  evidence processes run at lower CPU priority; numpy is limited to one BLAS
  thread per process; `--physics-step-ms 5` (the Jetson script's default)
  publishes `/clock` at 200 Hz instead of 1 kHz.

`scripts/run_gazebo_jetson.sh` runs the whole experiment natively on the
Jetson (Gazebo, the bridge and every Track Fly node); see
`docs/shadow-mode.md` and `docs/verification-2026-11.md`.

The default person input is now **RGB only** (`--person-input rgb`): the
detector and appearance matching use the rendered front image, and a calibrated
foot ray intersects an explicitly configured flat floor to estimate range.
The RGB mode does not consume depth for person measurements or motion freshness.
LiDAR supplies the obstacle map. Gazebo actor coordinates and route waypoints
are evaluation/scene inputs only. See [the image-only contract](rgb-only-person-tracking.md)
for assumptions and failure behavior. `--person-input rgbd` explicitly selects
the earlier aligned-depth experiment.

`gazebo_follow` is an opt-in ROS 2 adapter for the isolated Track Fly Gazebo
world. It is **not** a PX4 bridge or a flight controller. It consumes the
selected person belief from `/track_fly/gazebo_tracker/target`, validated
Gazebo ground-truth odometry, and the bridged simulated LiDAR point cloud.
It does not subscribe to person ground truth. Its detected-person selection
must be made separately using the tracker selection interface.

## Run the prototype

For a quick human-only world preview, use the scene launcher below. It needs
ROS, OpenCV and Gazebo but no detector model or SUPER build. At 10× speed the
human reaches the spiral's center in about 13 s; the drone remains at its
starting position while this preview shows the scripted person route.

```bash
source /opt/ros/jazzy/setup.bash
DISPLAY=:1 python scripts/preview_gazebo_human.py \
  --speed 10 --duration 40 --python /absolute/path/to/ros-python \
  --output /tmp/track-fly-human-preview
```

For the ordinary-speed following pipeline, continue below.

Build the pinned SUPER source with the local patches below. The ROS 2 selection
step must come after the first patch: it generates the ROS 2 CMake files used
by the target-yaw patch. Install the Jazzy, PCL, Eigen, yaml-cpp and libdw
development dependencies described in [the SUPER build notes](super-ros2-contract.md).

```bash
TRACK_FLY_ROOT="$PWD"
git clone https://github.com/hku-mars/SUPER.git /tmp/track-fly-super-build
cd /tmp/track-fly-super-build
git checkout 2ad3419c127a617c6d7df6925e81a14175a9c096
git apply "$TRACK_FLY_ROOT/patches/super-2ad3419-jazzy-gcc13.patch"
bash scripts/select_ros_version.sh ROS2
for track_fly_patch in \
  super-2ad3419-respect-sim-clock.patch \
  super-2ad3419-gazebo-trajectory-generation.patch \
  super-2ad3419-gazebo-goal-commit.patch \
  super-2ad3419-gazebo-visibility-follow-on.patch \
  super-2ad3419-gazebo-target-yaw-follow-on.patch \
  super-2ad3419-gazebo-command-stream-follow-on.patch \
  super-2ad3419-gazebo-visibility-weight-follow-on.patch \
  super-2ad3419-gazebo-yaw-acquisition-follow-on.patch \
  super-2ad3419-gazebo-backup-integrated-diagnostic.patch \
  super-2ad3419-gazebo-backup-remove-duplicate.patch \
  super-2ad3419-rog-exact-stamp-follow-on.patch \
  super-2ad3419-rog-exact-sync-diagnostics-follow-on.patch \
  super-2ad3419-rog-free-ray-follow-on.patch \
  super-2ad3419-gazebo-visibility-speed-follow-on.patch \
  super-2ad3419-goal-receipt-diagnostics-follow-on.patch \
  super-2ad3419-gazebo-planar-height-follow-on.patch \
  super-2ad3419-gazebo-measured-rebase-follow-on.patch \
  super-2ad3419-gazebo-planar-astar-follow-on.patch \
  super-2ad3419-rebase-start-recovery-follow-on.patch \
  super-2ad3419-real-time-follow-on.patch; do
  exclude=
  # This patch's CMake hunk refers to a test target no patch creates; it adds
  # only test executables, so it is skipped.
  [ "$track_fly_patch" = super-2ad3419-gazebo-planar-height-follow-on.patch ] && \
    exclude=--exclude=super_planner/CMakeLists.txt
  git apply $exclude "$TRACK_FLY_ROOT/patches/$track_fly_patch"
done
source /opt/ros/jazzy/setup.bash
MAKEFLAGS=-j2 colcon build --packages-select mars_quadrotor_msgs rog_map --parallel-workers 1
source install/mars_quadrotor_msgs/share/mars_quadrotor_msgs/local_setup.bash
source install/rog_map/share/rog_map/local_setup.bash
MAKEFLAGS=-j2 colcon build --packages-select super_planner --parallel-workers 1
```

The integrated backup patch already contains the constraint fix and diagnostic
capture. Do not also apply the older standalone backup diagnostic or constraint
patches. The patches above apply in the order shown to the pinned revision,
with ROS 2 selection immediately after the first patch.

From this repository, use a Python environment with Jazzy `rclpy`, `cv_bridge`,
OpenCV and ONNX Runtime, and a local compatible person-detection ONNX model.
The [inference notes](inference-tooling.md) cover model preparation. Choose a
new output directory; the runner creates an isolated ROS domain and Gazebo
partition, selects the first eligible simulated person, and records the run:

```bash
source /opt/ros/jazzy/setup.bash
source /tmp/track-fly-super-build/install/setup.bash
python scripts/run_gazebo_perception.py \
  --model /absolute/path/to/person-detector.onnx \
  --python /absolute/path/to/python \
  --super-source /tmp/track-fly-super-build \
  --output /tmp/track-fly-gazebo-preview \
  --duration 60 --select-index 0 --following --visibility-aware --exact-map --gui
```

Omit `--gui` for a headless run. `--visibility-aware` enables the experimental
observed-map visibility objective and target-facing yaw in patched SUPER.
`--exact-map` enables the patched ROG world-cloud/LiDAR-odometry timestamp
pairing described in [the exact-sync notes](super-rog-exact-sync.md).
Use `--course corridor --standoff-m 2.4` for a straight pass between the dense
pillar rows, with stationary turns at either end. Use `--course crossing` for
the original serpentine occlusion course; `spacious` is the default. Both use the same sensor and
controller pipeline; actor scripts supply only Gazebo scene motion.
The camera and overview videos show the prototype; following and occlusion
recovery remain experimental and depend on the run. The rig uses simulated
odometry and ideal body velocity control, not PX4 flight dynamics.

For the larger, faster course, first build the simulated raw LiDAR relay as
described in [its build instructions](../gazebo/laserscan_relay/README.md).
Then, from this repository and the same sourced ROS and SUPER environments,
run the following with a new output directory and the actual model and Python
paths. The example uses the SUPER build above; an existing compatible build can
be substituted for `/tmp/track-fly-super-build`.

```bash
python scripts/run_gazebo_perception.py \
  --model /absolute/path/to/person-detector.onnx \
  --python /absolute/path/to/python \
  --super-source /tmp/track-fly-super-build \
  --output /tmp/track-fly-gazebo-spacious \
  --duration 260 --select-index 0 --following --gui --rviz \
  --person-input rgb \
  --course spacious --human-speed .702 --drone-speed 1.2 --standoff-m 5 \
  --height 1.7 --min-height .5 --max-height 3 --planar-height --measured-state-replan \
  --visibility-aware --exact-map --free-rays \
  --ray-relay /tmp/track-fly-laserscan-relay-build/track_fly_gz_scan_relay \
  --rog-miss-probability .2
```

This scene has 25 pillars in a loose irregular grid on 50 × 36 m ground.
The pillars have matching 5 m visual/collision geometry; the drone's allowed
body height is 0.5–3 m with 1.7 m preferred.
Unequal row/column gaps and per-pillar offsets use the fixed seed 41; the
closest centers are about 3.16 m apart, compared with the former uniform
2.4 m. The person
starts in the left interior aisle at (7.0, 3.6) m and the drone at
(2.0, 3.6, 1.5) m, facing east 5 m behind the person. After a 4 s initial hold,
the person follows a clockwise rectangular
spiral with right turns toward the center at (9.4, 0) m. The
[route diagram](recordings/gazebo_spiral_route.png) shows the waypoints and
pillar footprints. Each turn takes 2 s in place; the person reaches the center
at about 128.256 s and then holds there for one hour. All 51.6 m of the path stay inside
the pillar grid. The designed smooth peak speed is 0.702 m/s, configurable with
`--human-speed`. The requested
drone speed cap is 1.2 m/s; the preferred standoff is 5 m. The spacious
profile configures the snapshot speed bound to 1.5 m/s for both producer and
SUPER.

The actor's SDF loop flag stays enabled because disabling it stalls this
Gazebo Sim 8 renderer. The long stationary tail prevents a return to the start
within the runner's supported maximum of 600 s; reset the scene for another
pass. Isolated probes confirmed that enabling the flag restores both clock
progress and camera frames without changing the path. Upstream
[actor sequencing and time calculation](https://github.com/gazebosim/gz-sim/blob/gz-sim8/src/rendering/SceneManager.cc)
explain the zero-duration end marker implicated in that failure.

The [earlier run 22 audit](recordings/gazebo_spacious_fast22/audit.json)
recorded 8.61 m of drone travel and 1.20 m/s peak speed before a planning hold
and later target loss. That run used the previous starting positions and a
15.8 m person leg; it does not measure the current open-approach configuration
or demonstrate sustained full-course following.

For the specific simulated rig, the caller must explicitly attest that SUPER's
`world` frame and `track_fly_world` use the same ENU origin and axes. The
adapter evaluates `track_fly_world`→`base_link` TF at each scan timestamp,
applies the configured `(0,0,0.1)` m base-to-LiDAR offset, transforms the
cloud into that registered world, and publishes LiDAR-origin odometry and a
world-frame cloud for SUPER. Goals use the same registered frame and LiDAR
origin. Accepted SUPER point samples are translated back to base position and
their desired world velocity is rotated into the simulated body's FLU axes.
This does not establish a frame registration on any physical system.

The current viewpoint map is a 0.1 m 2-D slice built from the simulated
horizontal LaserScan, matched by source timestamp with the point cloud sent
to SUPER. Finite returns mark hits; for this Gazebo sensor only, `+Inf`
no-return rays mark observed cells free up to the configured range without
inventing a hit. NaN and negative infinity add no evidence. Unobserved space remains UNKNOWN and both occupied and
free cell evidence expire after two seconds. Treating a ray as evidence for an
entire cell, the finite vertical slice, the lack of moving-object prediction,
and the lack of calibrated 3-D clearance make this unsuitable for flight.
The route stays in observed FREE space with 0.55 m clearance for the simulated
rotor collision envelope. A sight ray may terminate within 0.3 m of an occupied
target estimate; it cannot distinguish a nearby obstacle from the selected
person there. For a predicted target the selector may score UNKNOWN sight
space as a possible view while continuing to reject known intervening
obstacles. That is a recovery hypothesis, not confirmed visibility, and does
not change the occupancy map or allow the vehicle route through UNKNOWN.
The simulation-only selector also forecasts the current estimated velocity
for 1.25 seconds, capped at 0.5 m/s in the crossing and corridor profiles
and 1.5 m/s in the spacious profile, and checks several sight tubes with a
0.2 m margin. It may hypothesize future sight through UNKNOWN and, for current
sight, through UNKNOWN inside the target's terminal surface region. These
assumptions are reported in status and can conceal an actual occluder; they do
not make UNKNOWN free for vehicle motion. Constant velocity and a sampled tube
do not certify future visibility. With `--visibility-aware`, SUPER also uses an
experimental sampled visibility cost and target-facing yaw; these do not
guarantee continuous visibility. The horizontal simulated
laser has an idealized 0.01 m minimum
range and masked own visuals; this is not a model of Livox near-field behavior.
The Gazebo-only `standoff_m` parameter defaults to 3.0 m to give the level
640×480 camera a useful view of the rendered person; person height, camera
pitch and occlusion mean distance alone cannot guarantee the view.
SUPER remains the only trajectory generator. Before forwarding a **sample**,
the adapter checks only a short projected 2-D step. The spacious launch above
bounds linear speed to 1.2 m/s and yaw rate to 1.8 rad/s; the step check also
uses 0.55 m clearance. The lower-level adapter retains conservative defaults
of 0.4 m/s and 0.7 rad/s when launched without the runner's speed parameters.
This is not a full-trajectory check, proof
of clearance in 3-D, or a physical safety guarantee. Separate odometry and
cloud ROS topics are not atomically delivered. With `--exact-map`, ROG buffers
and pairs their identical source timestamps; without it, upstream ROG uses the
latest odometry. Exact pairing alone does not establish map correctness.

The node starts disabled. Enabling motion requires all three explicit startup
parameters `enabled:=true`, `allow_gazebo_motion:=true`, and
`sim_identity_registration:=true`, plus `use_sim_time:=true`, a nonzero
private `ROS_DOMAIN_ID`, and a `GZ_PARTITION` beginning with `track_fly_`.
Its only motion output is `/track_fly/drone/cmd_vel`, intended solely for the
isolated Gazebo VelocityControl plugin. A separate watchdog thread publishes
zero at 20 Hz while inputs, clock, map, target, goal, or SUPER samples are
missing or stale. With healthy sensors and target belief, an unavailable goal
causes a recoverable zero-command pause. Resumption requires a new goal, a
newer committed SUPER generation matched to the command and to a causal
goal-to-commit acknowledgement from the separately patched SUPER executable,
and fresh odometry showing speed no greater than 0.05 m/s. Valid temporary
sensor-age gaps and selected-person loss cause recoverable pauses: the affected
streams must supply two strictly newer fresh updates, and following needs the
same identity, a new plan and measured stop. Malformed data, changed identity,
invalid frames, clock faults and conflicting command metadata still latch.
Curve/sample
generation by itself does not prove which goal produced the trajectory.
The controller assumes SUPER is not restarted inside the session: generation
numbers alone do not establish identity across process restarts. The experiment
runner must treat SUPER exit as a stop and terminate the simulation session.
A newly proposed goal does not immediately discard the still-fresh active
trajectory: the follower can keep using samples that match its committed
generation and goal acknowledgment while SUPER plans. A rejected viewpoint
revokes the active goal and all pending proposals; a proposal does not extend
the old goal or trajectory's freshness window.
The gate caches up to eight command generations. While newer command metadata
is being paired, it may use the newest fully matched sample with its original
200 ms source and wall deadlines. It never rolls back the executed generation
or goal. Invalid latest commands still fault; cached commands must pass shape
validation, and every executed command retains the ordinary sensor, proof,
altitude and observed-map checks. If no fresh matched sample remains, the
normal stopped recovery applies. This addresses local callback/validation
ordering; recorder timing does not establish network DDS delay as the cause.
A thread cannot publish after its process is killed;
the experiment runner must independently monitor the process, publish zero on
exit, and stop the isolated simulator. A zero command is not proof of a hover.
Diagnostics appear on `/track_fly_gazebo_follow/status`.
The status includes candidate and sight-check diagnostics, the first latched
fault, and wall-clock mapping and planning durations. Planning is rate-limited
to four times per simulated second. Mapping and viewpoint planning use separate
workers with a single replaceable pending planning snapshot. This keeps the
search outside the mapping critical section, but both workers still share one
Python process and can contend for execution time. Original source timestamps and sensor
invalidation epochs are checked again before publishing a goal; old plans do
not acquire fresh timestamps to bypass those bounds. Sparse row indices now
skip free cells during collision and sight checks while retaining the same
geometric tests and unknown-space behavior. These measurements do not establish embedded performance.
When a fresh committed SUPER polynomial arrives, status can also include a
read-only sampled sight and target-center camera-FOV report using that curve,
the current belief, and the observed 2-D map. Missing yaw or out-of-range
samples are marked unavailable. This report does not check a complete person,
visibility between samples, or 3-D geometry, and does not authorize motion.

Observation freshness is source-specific, with a 0.5 s source- and wall-time
bound. RGB mode uses the exact RGB observation stamp and does not supervise a
depth stream. In explicit RGB-D mode the matched-depth stamp is independently
checked; an unmatched batch remains bearing-only and may cause bounded target
prediction. Stream freshness never establishes valid range, identity or
calibration by itself. A valid temporary stale stream stops motion until the
recovery conditions above are met.

For actual selected-person loss, the tracker can authorize a bounded yaw-only
search with its structured active flag, fixed center, radius and deadline.
The gate waits for measured translation to stop and requires fresh odometry,
velocity, camera observation stream and map, an observed-free rotor footprint,
and valid body height. It then sweeps the camera about the lost belief at no
more than 0.7 rad/s, within at most ±60 degrees, for at most eight seconds.
Translation stays zero. An inactive search (including ambiguity), expired
deadline or stale inputs stops scanning; repeated heartbeats cannot extend
the window. The existing same-person confirmation and fresh SUPER commitment
requirements control resumed translation. Camera rotation cannot guarantee a
view through a pillar; long or geometrically blocked occlusions can still end
in an expired search.

The runner's `--rgb-motion adaptive` option selects uncertainty-gated weighted
motion fits; `legacy` remains the default endpoint estimator. Both consume
accepted distinct RGB observations in the target callback, independently of
whether viewpoint planning succeeds. The mapper captures target and motion
state together for each planning snapshot, and an old planning result cannot
overwrite newer observations. A same-person observation gap clears the
adaptive velocity history while retaining the last heading. The 5 m following
profile and source freshness limits still apply.

RGB following also retains the previous viewpoint offset as a candidate at the
current target center, alongside two local angular alternatives (±2.8125° for
the default 32-position ring). Every candidate passes the same current route,
person-clearance and visibility checks. A continuity cost capped at 0.2 m
discourages unnecessary switches; it cannot veto a better turn or obstacle
avoidance route. Viewpoint memory is used only for the same identity and input
epoch with source ages no greater than 500 ms. This avoids post-validation
interpolation of a goal through unchecked space.

The upstream pinned SUPER ROS 2 executable forcibly resets `use_sim_time` to
false. For this simulator only, after applying the separate Jazzy compiler
patch, apply [the clock patch](../patches/super-2ad3419-respect-sim-clock.patch)
to the pinned SUPER source and rebuild `super_planner`. Set
`use_sim_time:=true` on SUPER, the tracker, the bridge consumers and this node;
all must receive the same isolated Gazebo `/clock`. A private synthetic ROS
test using a clock starting at 100 s observed 992 SUPER command samples in
the 104–114 s simulation-time range. SUPER publishes samples faster than the
clock updates and can repeat source stamps; the adapter ignores duplicates
without extending freshness. SUPER's execution timers are wall timers even
with simulated timestamps, so time scaling and pause behavior need further
validation. Never relabel epoch timestamps as simulation timestamps.

To launch within an already isolated simulation after building this repository
and the patched SUPER overlay:

```bash
ros2 run track_fly gazebo_follow --ros-args \
  -p use_sim_time:=true -p enabled:=true -p allow_gazebo_motion:=true \
  -p sim_identity_registration:=true
```

The default SUPER topics are `/track_fly/gazebo_super/goal`, `/command`,
`/cloud`, and `/odom` (each suffix is under `/track_fly/gazebo_super`). Remap
the pinned SUPER executable's configured goal, position-command, cloud and
odometry topics accordingly, leaving `/clock` connected to the isolated
simulator. This command alone does not launch or validate the complete stack.
