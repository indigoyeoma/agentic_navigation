# Synthetic 2-D recordings

## Separate upstream SUPER static probe

The [SUPER process log](super_static_probe_20261102.log) and its
[observation and provenance record](super_static_probe_20261102.json) preserve
an isolated ROS 2 smoke test run against the pinned, patched upstream planner.
Its inputs were a fixed synthetic odometry pose, a 5,986-point static room and
a fixed goal; no PX4 or physical drone was involved. The log shows successful
planning and a transition to `FOLLOW_TRAJ`. The subscriber reported 1,093
position-command messages in the run's console output, but the per-command
trace was not saved. The log later reports `No odom` as well as further replans;
it does not establish how a flight controller would respond to stale odometry.
The pose remained stationary even while SUPER produced commands. This is not a
moving-person simulation, obstacle-avoidance demonstration, or flight result.

An adapted reproduction script is available at
[`scripts/super_isolated_probe.py`](../../scripts/super_isolated_probe.py). It
uses a random ROS domain, localhost discovery and per-run topic remaps, keeps
the input pose stationary, and emits no PX4 commands. After adaptation it was
rerun successfully on this workstation: its [summary](super_static_probe_hardened_20261102.json)
reports 1,093 commands with no invalid sample, and the [SUPER log](super_static_probe_hardened_20261102.log)
records planning and `FOLLOW_TRAJ`. This remains a static I/O smoke test. After
building the pinned SUPER workspace as described
in [the SUPER contract](../super-ros2-contract.md), on an isolated simulator
host with Jazzy, `sensor_msgs_py`, `PyYAML`, and the ROS overlay available:

```bash
source /opt/ros/jazzy/setup.bash
source /path/to/super/workspace/install/setup.bash
python scripts/super_isolated_probe.py \
  --super-source /path/to/super/workspace \
  --log /tmp/track-fly-super-new-probe.log
```

The log must not already exist. The script creates and removes a temporary
configuration inside the separately built SUPER source tree; source that same
tree's install overlay, since upstream embeds its configuration path at build
time. The `room_points` and configuration checks run without starting ROS:
`python -m pytest -q src/track_fly/test/test_super_probe_config.py`.

## SUPER kinematic following experiment

A separate isolated-domain [trace](super_kinematic_follow_20261102.json),
[subscriber summary](super_kinematic_follow_20261102_summary.json), and
[SUPER log](super_kinematic_follow_20261102.log) record a real run of the
pinned, patched SUPER planner. An ideal RGB-D patch and oracle box produce a
person measurement; the belief tracker selects a stand-off goal, and SUPER is
the sole trajectory generator. Fresh world-frame SUPER position samples drive
only a speed-limited simulated point, whose position is fed back as synthetic
odometry. The trace stores ground truth separately from measurement and belief.

In this particular wall-clock run, the point moved about 0.95 m. Of 88 recorded
frames, the belief was tracking in 62, predicted in 10, and lost in 15, with
one acquiring frame; the target eventually left the fixed simulated camera
view. The final separation was approximately 1.70 m. The simulated point stops
accepting samples when tracking is lost. The subscriber reported 341 commands
and no malformed frame/position samples; this is not a trajectory safety
check. There were no interior obstacles, real camera images, real detector,
distractor, occlusion recovery, physical dynamics, PX4, or command supervisor.
The room cloud is an idealized complete static boundary, and odometry is exact.
Time and DDS scheduling affect the run, so its counts are not deterministic.

With the same isolated SUPER build and ROS setup as the static probe, rebuild or
install `track_fly`, then from the repository root run:

```bash
PYTHONPATH="$PWD/src/track_fly:$PYTHONPATH" python scripts/super_isolated_probe.py \
  --super-source /path/to/super/workspace --kinematic \
  --log /tmp/track-fly-super-kinematic.log --trace /tmp/track-fly-super-kinematic.json
```

Both output paths must be new. ROS must already be sourced; preserve its
`PYTHONPATH` as shown. Offline sensor, goal and kinematics checks use
`python -m pytest -q src/track_fly/test/test_super_sim.py`. A fresh-message
parser gates samples in this experiment, but it does not validate complete
trajectories, commands, collision clearance or vehicle safety.

## Full SUPER polynomial capture and offline enclosure inspection

The separate [full-polynomial capture](super_polynomial_capture_20261102.json)
records 87 committed curves from another empty-room kinematic run, with
individual receipt times, source stamps, coefficients and durations. Add
`--polynomial-trace /tmp/track-fly-polynomials.json` to the kinematic command
above to record this output; it rejects unsupported heartbeat-only messages
and malformed or stale committed curves. The accompanying
[process log](super_polynomial_capture_20261102.log) and
[motion trace](super_poly_motion_20261102.json) refer to that same run.

An [offline enclosure inspection](super_polynomial_capture_20261102_enclosures.json)
checks complete represented position curves against the experiment's oracle
empty-room box, with 0.3 m axis-wise clearance. It covers 71 curves and rejects
16 for exact represented piece-join discontinuity. Those 16 gaps are at most
`6.82e-17` m, arising at numerical precision; the strict checker does not
silently stitch them. Median/p95 inspection times in this particular workstation
run were 0.202/0.396 ms. This is oracle geometry evidence only: it does not
verify observed-map provenance, scheduling, dynamic feasibility, tracking error,
replacement/cancellation, PX4 or physical flight. Reproduce from the repository
root after installing the package:

```bash
python scripts/check_recorded_super_enclosures.py docs/recordings/super_polynomial_capture_20261102.json --output /tmp/track-fly-enclosures.json
```

## Isolated SUPER wall and occlusion experiments (point-step checks)

Two additional runs use the pinned, patched SUPER process in an isolated ROS
domain. A fixed full-height synthetic wall occupies x=[0.8,1.2], y=[-0.6,0.4],
z=[0.1,3.0] m. A sampled 2-D ray sensor builds an UNKNOWN/FREE/OCCUPIED map for
viewpoint selection and supplies SUPER with world-frame hit points extruded
vertically. The camera renderer checks wall line of sight; it still uses an
ideal RGB-D patch and synthetic detection box. The viewpoint selector may assess
a 2-D route but sends SUPER only an observation goal: SUPER is the sole source
of trajectory samples. Ground truth is used for sensor rendering and offline
evaluation, not sent directly to the viewpoint selector.

In [attempt 1](super_obstacle_attempt1_20261102.json), the target followed a
slower engineered path and no visual occlusion occurred. SUPER drove the point
approximately 0.83 m toward the wall, after which the selector could no longer
find a goal. The independent audit rejects its recorded path because it enters
the conservative square-inflated wall used by the 2-D clearance check. This
is a conservative AABB test, not proof that the point physically collided
with the wall. Attempt 1 did not have a point-step interlock; its saved log is
[here](super_obstacle_attempt1_20261102.log). The first target trajectory and
controller version are retained as evidence, but the current script defaults
to the revised scenario below.

[Attempt 2](super_obstacle_attempt2_20261102.json) uses an engineered target
path that moves at up to 0.6 m/s behind the wall and then reverses. Before a
SUPER sample moves the synthetic point, an interlock checks the proposed single
step against the latest estimated 2-D map at 0.3 m conservative clearance; it
blocked 26 steps. This check does not assess SUPER's complete proposed
trajectory and does not connect to a command supervisor or PX4. The first
brief visual occlusion was followed by visible observations and resumed
tracking around 5.0 s, with 23 total predicted-belief motion samples in the
run. A second, longer occlusion led to loss around 7.91 s; following did not
resume afterward. The single-color target has no moving distractor, so this is
not proof of real-world identity preservation. The [SUPER log](super_obstacle_attempt2_20261102.log),
[subscriber summary](super_obstacle_attempt2_20261102_summary.json), and
[offline audit](super_obstacle_attempt2_20261102_audit.json) are saved. The
[overhead recording](super_obstacle_attempt2_20261102.mp4) is an evaluation
diagram of ground truth, belief and candidate viewpoints, not camera footage;
the live trace has irregular sample times, displayed at a uniform 5 frames/s.

Reproduce a new wall run using the separately built, pinned SUPER workspace:

```bash
PYTHONPATH="$PWD/src/track_fly:$PYTHONPATH" python scripts/super_isolated_probe.py \
  --super-source /path/to/super/workspace --kinematic --obstacle \
  --log /tmp/track-fly-wall-new.log --trace /tmp/track-fly-wall-new.json
python scripts/check_super_obstacle_trace.py /tmp/track-fly-wall-new.json
python scripts/render_super_obstacle_trace.py /tmp/track-fly-wall-new.json /tmp/track-fly-wall-new.mp4
python -m pytest -q src/track_fly/test/test_super_obstacle_sim.py src/track_fly/test/test_super_obstacle_trace.py
```

Wall-clock scheduling changes the exact outcome; this is an isolated kinematic
experiment with perfect localization and idealized sensing, not a reproducible
flight-dynamics or detector benchmark. The offline audit independently checks
recorded point segments against a conservatively inflated truth box, source
age, line of sight, and a conservative synthetic point-person separation
bound (1.64 m in attempt 2). It does not prove the whole planned trajectory is safe,
certify ROS or map timing, or validate hardware motion, cancellation, or hover.

In a later yaw-following run, the [checked trace](super_kinematic_checked_20261102.json),
[subscriber summary](super_kinematic_checked_20261102_summary.json) and
[SUPER log](super_kinematic_checked_20261102.log) record 87 frames and 261
applied point updates. Of the frames, 86 show tracking and one shows acquisition.
The following offline audit checks this recording against the independently
specified empty-room dimensions and scripted point-person path:

```bash
python scripts/check_super_kinematic_trace.py docs/recordings/super_kinematic_checked_20261102.json
python -m pytest -q src/track_fly/test/test_super_kinematic_audit.py
```

It finds a maximum applied sample age of 194.70 ms, maximum applied step speed
of 0.80001 m/s, maximum yaw rate of 0.54105 rad/s, minimum room-wall clearance
of 1.4 m from the point center, and a conservative point-person center
separation bound of 1.406 m. These checks use each recorded step's `dt` and
reconstruct the frames from discrete event updates; they do not assume a
continuous speed bound between sparse frame timestamps. The separation bound
uses the known synthetic person's 0.1 m/s speed bound and sums recorded step
lengths. The trace records the applied positions, yaw and source timestamps,
but not the full raw SUPER commands or polynomial, so it cannot independently
establish that a particular source command produced each update or certify the
trajectory. This remains an idealized empty room with oracle boxes and no
physical dynamics, obstacle avoidance, PX4, or command supervisor.

## 2-D following experiments

These JSON traces are outputs from a deterministic kinematic experiment, not
video or physical flight. Reproduce from the repository root:

```sh
PYTHONPATH=src/track_fly python scripts/run_2d_demo.py --output docs/recordings/synthetic_follow.json
PYTHONPATH=src/track_fly python scripts/run_2d_demo.py --speed 0.5 --output docs/recordings/synthetic_loss.json
PYTHONPATH=src/track_fly python scripts/run_2d_demo.py --speed 0.5 --scenario return --output docs/recordings/synthetic_reacquisition.json
PYTHONPATH=src/track_fly python scripts/run_2d_demo.py --mapping scan --speed 0.5 --scenario return --output docs/recordings/synthetic_scan_reacquisition.json
PYTHONPATH=src/track_fly python scripts/run_2d_demo.py --mapping scan --speed 0.5 --scan-outage 20 40 --output docs/recordings/synthetic_scan_loss.json
PYTHONPATH=src/track_fly python scripts/run_2d_demo.py --mapping scan --speed 0.5 --distractor --output docs/recordings/synthetic_distractor.json
PYTHONPATH=src/track_fly python scripts/run_2d_demo.py --mapping scan --speed 0.5 --camera-outage 20 25 --output docs/recordings/synthetic_camera_loss.json
PYTHONPATH=src/track_fly python scripts/run_2d_demo.py --mapping scan --speed 0.5 --camera-outage 20 25 --supervised --output docs/recordings/synthetic_supervised_camera_loss.json
PYTHONPATH=src/track_fly python scripts/run_2d_demo.py --mapping scan --speed 0.5 --camera-outage 20 25 --supervised --operator-reset-tick 28 --output docs/recordings/synthetic_supervised_camera_reset.json
PYTHONPATH=src/track_fly python scripts/run_2d_demo.py --mapping scan --speed 0.5 --scenario return --supervised --pixel-detector --select-index 0 --output docs/recordings/synthetic_pixel_reacquisition.json
python scripts/render_2d_recording.py docs/recordings/synthetic_pixel_reacquisition.json docs/recordings/synthetic_pixel_reacquisition.mp4
python scripts/render_2d_recording.py docs/recordings/synthetic_scan_reacquisition.json docs/recordings/synthetic_scan_reacquisition.mp4
PYTHONPATH=src/track_fly python -m pytest -q src/track_fly/test/test_simulation.py
PYTHONPATH=src/track_fly python -m pytest -q src/track_fly/test/test_sim_scan.py
```

At 1 m/s, 98 of 100 frames have following plans; the person stays visible,
and the last separation is 1.44 m. At 0.5 m/s, the wall blocks line of sight
for 36 frames, nine recovery plans are produced, and the track ultimately
expires: 17 frames are lost. This case does **not** show reacquisition or
resumed following. In the separate `return` scenario, the person reverses
course behind the wall: the person is occluded from 6.4 to 6.8 seconds,
recovery motion moves the viewpoint, and three visible observations at 6.9,
7.0, and 7.1 seconds restore tracking and following. At 6.9 seconds the
pre-occlusion drone position would still have no line of sight. This is one
synthetic person with a fixed color descriptor, not a distractor test or proof
of robust identity in real images. Frames contain separate ground-truth position fields,
synthetic sensor observations, belief status and planner output. Ground truth
is used to generate sensor observations and evaluate the experiment, not
passed directly to the belief tracker or planner.

People are represented by synthetic pinhole depth patches and colors.
The first three recordings use perfect oracle occupancy and localization. There is no real detector,
sensor noise, 3-D geometry, vehicle dynamics, SUPER, PX4, or
hardware in these recordings. They do not establish the full goal's simulation
or flight validation requirements.

Separately, `test_synthetic_integration.py` creates two symmetric synthetic
RGB-D detections with identical color and verifies that ambiguous association
latches the belief as lost and the command gate requests hold. Subsequent
observations cannot silently reset loss, including one with a reused detector
ID; an explicit new selection is required. These are controlled synthetic
descriptors, not a moving multi-person image simulation or a demonstration of
real-world identity reliability. A gate hold is a request, not proof of hover.

Ground-truth positions in each record use the observation timestamp, before
the next control update. `previous_interval_closest_m` evaluates simultaneous
linear motion between consecutive recorded positions and catches crossing
paths that endpoint separation can miss. The minimum values are 1.40 m for
the nominal run, 2.00 m for the loss run, and 1.50 m for the return run.
These are ground-truth evaluation metrics for these synthetic trajectories;
the planner only excludes the current uncertain person position and does not
predict future person motion or provide a dynamic collision guarantee.

The additional `--mapping scan` runs supply the planner with a map assembled
from idealized 360-degree 2-D sampled ray observations, initialized UNKNOWN;
the complete truth grid is used only to generate sensor returns and evaluate
visibility, not supplied as the planner map. In the return run, the target is
occluded and then reacquired after recovery motion. In the scan-loss run, scan
updates stop for ticks 20 through 39; the experiment stops moving once the
latest scan is older than 0.4 seconds and resumes when scans return at tick 40.
This is a simulated zero-motion interlock, not an autopilot hold or verification
of PX4 failsafe. The mapper treats any sampled ray crossing a cell as evidence
that the whole cell is free and retains occupied evidence indefinitely. Rays
may miss grazing obstacles, and localization is perfect. These assumptions are
unsuitable for physical navigation and do not model an actual Livox, point cloud,
dynamic mapping, 3-D clearance, real perception, SUPER or PX4.

The `synthetic_distractor` case renders a second moving colored patch into the
same RGB-D frame, with synthetic person boxes and a reused detector ID. The
target belief remains within 0.3 m of the selected target while tracking, then
overlapping detections produce ambiguous identity at 4.6 seconds; the belief
latches loss and simulated motion stops. It does not demonstrate reacquisition
among distractors. The boxes are generated from truth even when patches overlap,
so they are adversarial synthetic detections, not a real detector evaluation.
For `synthetic_camera_loss`, the camera is unavailable during ticks 20–24 and
the experiment suppresses movement; on its return, the tracker confirms three
observations before returning to tracking. The experimental interlock permits
movement again when the camera returns; it is not wired to the production
supervisor, whose fault and ownership rules must be validated separately.

The `synthetic_supervised_camera_loss` and `synthetic_supervised_camera_reset`
traces exercise the actual in-process `CommandSupervisor`, using perfect
simulated odometry and an explicit synthetic operator enable at tick 2. The
simulator checks each 2-D polyline against its estimated grid and offers only
the first bounded waypoint to the gate. Camera failure at tick 20 produces a
latched hold decision; camera recovery and reacquisition alone do not re-enable
the gate. The reset trace includes a separate, explicitly scheduled simulated
hold acknowledgement and operator re-enable at tick 28. Only then can simulated
motion resume. This acknowledgement is generated by the experiment; it does
not verify a real cancellation, a hover, SUPER trajectory checks, PX4 behavior,
3-D clearance, or the current physical position of a drone.

The `synthetic_pixel_reacquisition` run uses the same rendered RGB frame as
input to a detector interface instead of giving the tracker ground-truth boxes.
Its simulated detector recognizes the scene's exact colored rectangles; it is
not a real person detector. The simulated operator chooses candidate index 0
at tick 0 only. A missing candidate at the selection event leaves the tracker
unselected; later detections do not silently select a person. This run shows
the same 2-D occlusion, viewpoint change and multi-observation reacquisition
through the pixel detector and the in-process supervisor. The MP4 is an
overhead evaluation view, not a camera video.

An optional `--onnx-model <path> --select-index 0` uses the actual ONNX Runtime
backend on the same rendered RGB pixels, with its default CPU provider and
the class count/index specified by `--onnx-class-count` and
`--onnx-person-class`. The five-frame `synthetic_yolov8n_probe.json` records a
workstation CPU probe with a YOLOv8n model whose SHA-256 and runtime version
are in the trace. It produced zero detections, so no target was selected and
no plan was issued. These cartoon patches are unlike the model's training
images; this result identifies the simulation's rendering gap and says nothing
about detector accuracy on real people. Use the candidate export instructions
in [inference tooling](../inference-tooling.md) to build an ONNX model and
provide its path; no weights are bundled or required for the other traces.
The experiment invokes the backend synchronously; it does not model inference
latency, dropped frames or concurrent control scheduling.

The optional renderer requires matplotlib and ffmpeg with libx264. Its MP4 is a
10-second overhead evaluation diagram, explicitly displaying ground-truth drone,
person, and obstacle locations alongside synthetic depth observations and the
estimated belief. It is not simulated camera footage or a 3-D flight recording.
