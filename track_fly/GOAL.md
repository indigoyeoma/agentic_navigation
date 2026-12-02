> **30 November 2026:** planning and following are now SUPER, on the drone and in Gazebo alike: [docs/super.md](docs/super.md).
> Anything here about the 2-D map, the viewpoint planner, `shadow_follow`, `gazebo_follow` or the `run_gazebo_jetson.sh` /
> `run_gazebo_shadow_drive.sh` scripts is history; that code was removed.

# Goal: standalone person-following drone with obstacle avoidance

Updated: 2026-11-04

## Current user steering

Latest request (2026-11-04/05), superseding the PX4 and Orin Nano targets
below where they conflict:

- **Shadow mode only. Do not send any action command to the drone yet.**
  Compute the follower's command continuously and show it live; nothing may
  publish to MAVROS setpoint, RC, arming, mode or parameter interfaces. See
  `docs/shadow-mode.md`; `src/track_fly/test/test_no_actuation.py` enforces it.
- The user wants to watch YOLO detection, tracking, the map and the proposed
  command in real time while a pilot flies the drone: web dashboard on port
  8097.
- Target computer: **Jetson AGX Orin** (JetPack 6.2, ROS 2 Humble native).
  Optimise for it: TensorRT FP16 detector, vectorised map and planner.
- Vehicle: Aurelia X6 with a CubePilot CubeOrange+ running **ArduPilot**
  (ArduCopter 4.5.4), not PX4. Interfaces required and tested: ArduPilot
  (MAVROS, telemetry only), Livox MID-360, RealSense D435i.
- Fix every safety concern found in the review: person keep-out in the gate,
  speed-dependent step margin, committed-trajectory look-ahead, map evidence
  height, watchdog robustness, start-up latching, identity hardening.
- The lab console container owns the flight controller, the RealSense and the
  Livox driver on the drone (ROS domain 0, topics under `/mavros/...`); the
  shadow stack reads them with `camera:=external`, `vehicle:=mavros_external`,
  `lidar:=external`.

State at the end of the 5 November 2026 session, open items and how to
continue: `docs/RESUME.md`.

Earlier steering follows.

Latest motion request: reduce visible wobble while retaining successful
following and reacquisition. Keep the 5 m following target and current speed
profile. Reduce discrete viewpoint switching and transport-induced stop/start
commands; fresh obstacle checks and real loss/fault stops still apply.

Latest scene/speed request: give the pillars more space with a loose, irregular
grid rather than equal spacing. The `spacious` scene now has **25 pillars, 5 m tall**, a
fixed reproducible layout seed (41), unequal row/column gaps and individual
offsets. The closest pillar centers are about **3.16 m** apart, versus the
previous uniform 2.4 m. The 50 × 36 m ground, interior starts and inward spiral
remain. The human's normal peak is now **0.702 m/s**, the latest requested
1.5× increase from 0.468 m/s (which followed a 1.3× increase from 0.36 m/s),
with arrival at the center around 128.256 s.
Keep the drone at a consistent **5 m horizontal following distance** using
sensor-derived target motion and obstacle-aware trajectories. Report achieved
gap variation rather than claiming the target distance is always maintained.
The allowed body-height range is now **0.5–3.0 m**, with 1.7 m preferred
and the accepted initial spawn still at 1.5 m. Both visual and collision
pillar cylinders extend from the ground to 5 m. The native map ceiling leaves
room for the 3 m body limit, LiDAR offset and obstacle inflation.
RGB following now requests a one-second motion lead from recent image
observations, capped to 0.6 m or 25% of the requested stand-off. Candidate
rings are 4.9/5.0/5.1 m for the 5 m profile, with stronger preference for
the nominal ring. Current/future person clearance and observed-map checks
still apply, and SUPER remains the translation trajectory source. The front
image displays the estimated horizontal BODY-to-person gap and target gap;
it uses image-time pose and belief, never the actor's evaluation coordinates.

Latest input constraint: **the person must be detected and tracked from the
front 2-D RGB image only**. Gazebo supplies the simulated world and sensors;
the actor's pose, route and waypoint script must never feed person tracking or
control. Do not research Purdue's internals or claim that our implementation is
identical. Reproduce the observable following and reacquisition behavior in
simulation first.

For the flat-floor prototype, derive target range by intersecting the visible
feet/bounding-box-bottom camera ray with an explicitly configured ground plane.
Use timestamped camera calibration and drone pose, carry pixel/plane/pose
uncertainty, and reject clipped feet or unreliable intersections. This is a
monocular geometric estimate with a flat-ground assumption, not measured depth.
The current RGB-only mode must not subscribe to depth for person measurements
or require depth freshness to move. Retain RGB-D as an explicitly selected
alternative experiment. LiDAR remains the obstacle-mapping input, including
the colored 3-D RViz view; simulated drone odometry remains the temporary
localization adapter. A ground-plane estimator requires a suitable real camera
mount and reliable ground/localization estimates before hardware deployment.

Latest steering: slow the human down and implement continuous drone following
in this simulation, including bounded prediction through brief occlusion,
same-person reacquisition and resumed following. The user has requested work
on following again after inspecting the human-only scene. Plan for later
deployment with the confirmed **Livox MID-360**, **RealSense D435i**, and
**Jetson Orin Nano**. The normal walking peak is **0.702 m/s**, the latest
1.5× increase from 0.468 m/s; keep the
10× human-only animation as a separate scene-inspection tool.

Start the drone **5 m directly behind the person**, looking along the first
walking direction. Prefer trailing viewing positions thereafter using the
person's measured motion, retaining the last heading through short stops and
occlusion. Show actual front camera, observed LiDAR occupancy, and human/drone
motion together in a synchronized video; distinguish simulator pose labels
from sensor-derived occupancy and the estimated person belief.
The live RViz view should show colored **3-D LiDAR points**, the drone trail
and front tracking image. Disable the 2-D occupancy floor and gray floor grid.
Use a 16-degree downward simulated camera mount, with matching optical TF and
visibility calibration. Nominal height is 1.7 m within the allowed 0.5–3 m band.
At low altitude, the RGB simulation explicitly accepts a top-cropped head
when the feet remain visible; side/bottom clipping, uncertainty and identity
checks remain. At higher altitude feet can leave the image, so range remains
bearing-only rather than fabricated until a reliable image view returns.
On loss, stop translation and rotate the camera through a bounded search for the selected identity:
up to 8 seconds in a 3 m region, requiring three consistent, confident,
appearance-matched observations before a fresh plan resumes following.
Ambiguity, expired search or invalid frames/clocks still require an explicit
new selection or fault reset.

Start inside the left aisle of the pillar grid, rather than
outside its left edge. The person
starts at (7.0, 3.6) m; the following run starts the drone at (2.0, 3.6, 1.5) m facing east
behind the person. Use
`scripts/preview_gazebo_human.py --speed 10` to show the whole inward spiral in
about 12 seconds without launching the detector or drone follower. This scales
the copied scene's actor times; the full following profile retains its own
speed settings.

The `spacious` profile follows a snail-shaped clockwise rectangular spiral
with right turns through the pillar gaps, finishing in the central aisle at
(9.4, 0) m. The complete 51.6 m route stays inside the pillar grid,
uses two-second stationary turns and reaches the center at about 128.256 s including
the initial hold. A one-hour stationary tail prevents the actor from wrapping
back to its start during the runner's supported maximum of 600 s. Looping must
remain enabled to avoid a Gazebo Sim 8 actor renderer stall.

This replaces the earlier open approach and 0.75 m/s normal walking peak.
The earlier request to pause broader work was followed by explicit requests
to implement drone following and brief-occlusion recovery in this course.

The preceding steering was to make both the human and drone faster, enlarge
the map, and reduce pillar density slightly. The `spacious` profile uses a 50 × 36 m ground
plane, now 25 irregularly spaced pillars (previously 35 at uniform 2.4 m
spacing), a human route now using a 0.702 m/s designed peak, and a 1.2 m/s
drone speed cap. Keep an understandable,
visible implementation prototype first. The user is comfortable with incomplete following behavior and wants to
see how the camera, tracker, planner and drone connect and work in Gazebo.
Run the prototype and provide a clear overview/camera recording; do not delay
that demonstration for complete validation, hardware measurements, or repeated
safety reviews. The later acceptance gates below remain engineering targets,
not prerequisites for showing the current prototype.

Implementation is authorized and must continue. The latest request is to
produce the **same observable person-following outcome** as the Purdue IDEAS
Lab demonstration, using our own implementation for a **real drone running on
the Jetson Orin Nano edge device**. Do not spend further work trying to discover
or copy Purdue's unpublished implementation. Detector/model choice is an
engineering decision; YOLO is not a required architecture.

Validate the system in **actual Gazebo first**, with a moving rendered human
alongside/through **pillars**, not trees, with the latest larger and slightly
less dense course as the current default demonstration. The user explicitly confirmed
the full person-following simulation, not merely a drone model or sensor scene.
A stationary sensor rig, a few metres followed by permanent target loss, a
working detector, or a green test suite does not meet this request.

The required behavior is continuous following, obstacle avoidance, retention
through brief occlusion, reacquisition of the same selected person, and resumed
following. Match that behavioral outcome; do not claim equivalence to unknown
Purdue speeds, success rates, sensors, or internal algorithms. Keep the original
standalone, no-LLM, SUPER/PX4, calibration and edge-measurement requirements.

## User request and authoritative scope

Build this project in **`~/research_uav/realworld_track_fly`**
(`/home/nvidiasims/research_uav/realworld_track_fly` on this workstation).
It must be a separate, standalone repository, independent of
`~/research_uav/realworld_drone`.

The user wants behavior similar to the recent Purdue IDEAS Lab news video:
a drone follows a selected person, navigates around obstacles, handles brief
occlusions, reacquires the same person, and continues following. Reproduce
the behavior using available components; Purdue's unpublished implementation
is not available to copy, and matching its demonstrated performance is not
established.

**No Qwen, LLM, VLM, cloud inference, or language-model search dependency.**
Use geometric planning, target-state prediction, and a lightweight person
detector. Do not carry the earlier Qwen architecture into this repository.

The earlier request to write a handoff and stop is historical and has been
superseded by explicit requests to implement, continue, update and run this goal.

## Hardware and software target

| Component | Current requirement |
| --- | --- |
| Companion computer | NVIDIA **Jetson Orin Nano developer kit**. This supersedes the earlier AGX Orin 64 GB plan. |
| Camera | Intel RealSense **D435i** RGB and CameraInfo for current image-only person tracking. Aligned depth is available for an explicitly selected alternative, not a hidden dependency of the RGB mode. |
| LiDAR | **Livox MID-360**, explicitly confirmed by the user. Earlier “260s/360s” wording is superseded; inspect the actual driver/network configuration during deployment. |
| Autopilot | **PX4**, retained from the user's earlier hardware answer. |
| ROS | User requested “the ROS that we have now”: **ROS 2 Jazzy** is installed and used in the existing workstation experiments. |
| Deployment acceleration | **ONNX and/or compiled TensorRT inference**, optimized and measured on the actual Orin Nano. |

Actual JetPack, Ubuntu, CUDA, TensorRT, camera firmware, LiDAR configuration,
sensor mounts, and PX4 version have not been inspected on the drone. Confirm
the board's software matrix before choosing its deployment image. Do not
claim that workstation Jazzy tests validate a particular JetPack image.
If the board's supported environment calls for a different ROS distribution,
document the compatibility choice instead of silently changing the user's
requested ROS target.

## Intended architecture

```text
D435i RGB -> lightweight person detector -> selected person's image region
                         + CameraInfo + observation-time camera pose
                         + explicit flat-ground foot-ray range estimate
                                      |
                                      v
                      persistent 3-D person belief
              position, velocity, uncertainty, appearance, identity
                                      |
Livox LiDAR + IMU -> localization -> occupancy map
                                      |
                                      v
                 geometric following / recovery planner
             stand-off distance, line of sight, field of view,
                  obstacle clearance, uncertainty bounds
                                      |
                                      v
                     SUPER trajectory planning
                                      |
                                      v
                 supervised PX4 setpoint interface
```

### Perception and target identity

- Default to **RGB-only person observations**. Infer ground contact from the
  calibrated image ray and declared floor plane, then estimate the person's
  torso location with uncertainty. Reject clipped feet, near-horizon rays and
  unreliable estimates; do not turn cropped box bottoms into confident range.
  Use intrinsics and the camera transform at the observation timestamp.
- The optional RGB-D path supports `16UC1` depth in millimetres and `32FC1`
  depth in metres, with
  explicit validation of encoding, alignment, dimensions, timestamps, and
  calibration.
- Reject background depth, ambiguous layers and invalid depth in RGB-D mode.
  Missing/invalid range in either mode is bearing-only, not a fabricated
  metric observation or a point at the origin.
- Retain a Kalman-style position/velocity belief through short occlusions,
  with increasing uncertainty and a bounded prediction lifetime.
- Reacquire using both spatial/motion consistency and appearance over
  several observations. A YOLO class label or reused detector ID does not
  by itself establish the selected person's identity.
- After ordinary loss, hold translation and attempt bounded same-person
  reacquisition automatically. After search expiry, excessive uncertainty,
  ambiguous identity or invalid clock/frame state, hold and request a new
  selection rather than silently selecting another person.

### Following, recovery, and obstacle avoidance

- Keep a configurable stand-off distance and useful camera view. Follow
  an observation position near the person, not the person's occupied location.
- Use actual LiDAR/localization data for the local obstacle representation;
  preserve UNKNOWN versus observed FREE versus OCCUPIED distinctions.
- Plan reachable positions and routes with vehicle clearance. Include
  visibility and camera heading in selection, and assess the proposed
  trajectory rather than only its final endpoint.
- On brief occlusion, use the retained target belief and evaluate geometric
  recovery viewpoints around occluder edges or the predicted target region.
  This recovery is deterministic/geometric and contains no model prompt.
- The previous drone-centred Qwen outer-shell restriction is not a requirement
  of this new project. Select a candidate representation suitable for following
  and recovery; document its bounds and assumptions.
- Use SUPER as the local trajectory planner with an explicit input/output
  contract. Do not run two independent planners as competing command sources.
- Couple target prediction and camera visibility to the proposed trajectory
  over a future horizon, including heading. A visible goal with a collision-free
  route is insufficient if the route loses the person. Our current external
  viewpoint selector plus generic SUPER navigation is not yet equivalent to
  perception-aware trajectory optimization.
- Evaluate a dedicated lightweight selected-person visual tracker and learned
  appearance/re-identification if they improve partial-occlusion retention.
  Keep detector reacquisition, depth fusion and world-frame motion prediction;
  no visual tracker can establish an observation through a fully opaque pillar.
  Choose measured edge-feasible components, not a large-model dependency.

### PX4 integration

- Define and validate the relationship between the localization world frame,
  camera optical frame, body frame, and PX4/MAVROS local frame. Do not relabel
  ENU/NED coordinates or quaternions without the required transformation.
- Provide configurable goal/setpoint routing and an explicit operator enable
  condition. Initial defaults should allow perception and simulation without
  starting hardware motion.
- Do not automatically arm, take off, or change flight mode during setup/tests.
- Require fresh odometry and fresh checked planner commands. Bound motion and
  define behavior on target loss, sensor loss, stale commands, and localization
  failure. Verify cancellation/hold before switching command ownership.
- Configure and test the corresponding PX4 offboard-loss behavior during
  deployment. Do not describe a software command timeout as a verified hover.

## Orin Nano performance requirements

Acceleration is an explicit user requirement, not a later cosmetic option.

1. Use a small detector appropriate for the Nano, with a stable backend
   interface and reproducible model export. Benchmark candidate models before
   selecting one; do not assume AGX Orin or desktop GPU performance applies.
2. Provide ONNX export/validation and a TensorRT engine build path. Prefer an
   FP16 TensorRT baseline; consider INT8 only with representative calibration
   data and measured accuracy. Keep preprocessing, decoding, NMS, and coordinate
   restoration consistent across reference and accelerated backends.
3. Build/cache TensorRT engines for the actual target software/device. Record
   model hashes, input shapes, precision, TensorRT/CUDA versions, and build
   settings. Do not commit a desktop engine as a portable Nano artifact.
4. Use bounded queues, asynchronous inference, and deliberate image/point-cloud
   processing rates. Navigation and command supervision must not wait for a
   slow detector. Avoid copying full-resolution RGB/depth/clouds unnecessarily.
5. Keep heavy mapping/planning in compiled implementations where appropriate;
   profile before porting small control/filter operations merely for appearance.
6. Report measured end-to-end latency, p50/p95 inference latency, throughput,
   CPU/GPU/RAM use, dropped frames, and sustained thermal behavior on the Nano.
   Initial profiling targets may be 15–30 Hz detection, 10–20 Hz target updates
   and planning, and a 20 Hz supervised setpoint stream. These are design
   targets, **not achieved measurements**.

## Current repository state — read before continuing

Latest successful full-route simulation: run 48
(`/tmp/track-fly-gazebo-clock48`) followed the 0.702 m/s human to the spiral
endpoint with no hard fault and no reported LOST state. The prior 2.4 m
target produced a 2.69 m median sampled horizontal actor-root gap and 3.23 m
p95; reported TRACKING occupied 97.96% and PREDICTED 1.93% of the selected
window under the audit's heartbeat assumptions. These are sampled simulator
metrics, not physical-drone validation or a continuous clearance certificate.
The observed post-route hold was consistent with being at the selected
viewpoint while the person stood still. Run 49
(`/tmp/track-fly-gazebo-standoff49`) retries the current **5 m** request,
starting the drone 5 m behind the person; it is a new configuration and its
completed recording must be assessed separately. The sensor-map domain is
now 32 × 24 m so a 5 m trailing position fits the outer turns; new cells
remain UNKNOWN until LiDAR evidence arrives.

This is an independent repository on `main`; inspect Git state rather than
assuming a commit or remote exists. Core RGB-D fusion, a bounded target belief,
observed occupancy and viewpoint planning, command gates, ROS perception,
frame/reset guards, ONNX tooling and offline SUPER polynomial diagnostics exist.
These components do not yet constitute a validated complete aircraft stack.
The latest work replaces the default person-range path with RGB/flat-ground
projection; the earlier RGB-D path is an explicit alternative. See
`docs/rgb-only-person-tracking.md` and inspect the selected input in each run
manifest rather than treating older RGB-D recordings as RGB-only evidence.

Gazebo Harmonic assets include the original 25-pillar course and the larger
35-pillar spacious course, a moving human mesh,
RGB-D and LiDAR sensors, a 0.55 m simulated vehicle envelope, and real-image
ONNX detection. `scripts/run_gazebo_perception.py` isolates and records the
simulation; `--following` connects a simulation-only SUPER/body-velocity adapter.
The rig has ideal body velocity control and simulated ground-truth localization;
it is not PX4 flight dynamics. Actor truth is evaluation-only. Source and
instructions are under `gazebo/`, `docs/gazebo-*.md`, and the scripts directory.

The first five recorded full Gazebo attempts under `docs/recordings/` do not
yet demonstrate sustained following:
attempt 1 generated no motion; attempt 2 stopped after about 0.06 m due to a
per-batch depth flag being misused as stream health; attempt 3 moved about
1.06 m, then lost the person behind a pillar and latched zero. Attempt 4 exposed
a permanent stale-goal latch after 0.32 m. Attempt 5 moved 1.59 m and resumed
after temporary planning holds, with several brief prediction/reconfirmation
periods, before losing the person at 17 s. Later work adds a compiled visibility
cost, target-facing yaw and multiple viewing distances for the next prototype.

An earlier implementation preview is run 7, recorded under
`docs/recordings/gazebo_follow_attempt7/`, with a camera/overview video at
`docs/recordings/gazebo_prototype.mp4`. It runs the observed-map visibility cost,
target-facing SUPER yaw, multiple viewing radii and independent command stream.
It moved 0.37 m before target loss at 14.7 s. Per the latest user steering,
present this working pipeline as an implementation preview; earlier lateral
positioning and sustained occlusion recovery remain follow-up tuning.

The recorded spacious fast preview is run 22, with its source trace and scene
under `docs/recordings/gazebo_spacious_fast22/` and a synchronized camera/overview
video at `docs/recordings/gazebo_spacious_fast.mp4`. It uses the expanded course,
faster speed configuration, exact-time map association and explicit no-hit
LiDAR rays. Recorded drone odometry reaches 1.20 m/s and travels 8.61 m;
motion pauses at 23.7 s awaiting a fresh goal acknowledgment, followed by
target loss at about 36.2 s. The human traverses each 15.8 m
leg in 31.6 s, with a 0.75 m/s designed smooth peak. Rendered actor pose updates
are uneven, so adjacent-sample differences overstate instantaneous speed.
Run 22 predates the latest open-approach starting positions. These results demonstrate the earlier scene/speed changes, while sustained
full-course following and occlusion recovery remain work to complete.

Later workstation run 37 (`/tmp/track-fly-gazebo-dense-rays37`) used the current
interior start, 0.36 m/s human and 33-layer simulated LiDAR, with the earlier
RGB-D person input. Recorded drone travel reached 14.29 m through 55 seconds,
including motion near the first human turn; a stale-map latch then stopped it
at about 57.8 seconds. The latest code hands the mapped scan to supervision
before cloud publication and treats valid temporary stream-age gaps as
recoverable pauses requiring newer inputs and a new plan. This improvement
and automatic post-loss recovery still need live verification together with
the new RGB-only input. Preserve the earlier failure as evidence.

RGB-only run 38 (`/tmp/track-fly-gazebo-rgb38`) used no depth subscribers and
recorded an automatic same-person reacquisition at 16.943 s after loss at
14.704 s. Following resumed briefly at about 25 s, then a second loss at
26.048 s expired its bounded search. It did not sustain following. The
planner interpreted noisy instantaneous image-derived velocity as heading,
including a near-180-degree reversal while the actor was stationary; the
drone detoured north and the camera sight line met a pillar. Use consistent
motion across actual observations to stabilize the trailing direction, rather
than treating every small velocity change as a turn. Evaluation-only actor
poses establish the failure analysis, never the runtime heading.

RGB-only run 39 (`/tmp/track-fly-gazebo-rgb39`) verified the source separation
in the live ROS graph: the person adapter subscribes to RGB, CameraInfo,
detections and TF, and the depth-image subscriber count is zero. With the
observation-history heading fix, tracking remained continuous from 3.1 to
53.3 s. Actual recorded body displacement reached 9.59 m and sampled path
length 16.85 m. The first turn still caused loss at 57.5 s; the bounded search
expired without recovery. There was no recorded hard control fault. This is
substantial straight-following progress, not complete spiral/occlusion success.
The real RViz window recording is
`docs/recordings/gazebo_rgb_only_rviz.mp4`; its 58-second excerpt includes
the later loss. Configuration, graph, summary and sampled evaluation are
under `docs/recordings/gazebo_rgb_only39/`. The complete local trace remains
in the temporary run directory. The heading fix does not yet smooth raw
target velocity forecasts or certify native trajectory visibility at turns.

Run 42 (`/tmp/track-fly-gazebo-irregular-fast42`) used the wider irregular
25-pillar scene, 0.468 m/s human, tighter following rings and bounded motion
lead. An early native corridor-planning hold preceded reference/vehicle
divergence: at 17.91 s the trajectory desired about (7.71, 3.67) m while actual
body odometry was about (5.77, 3.15) m, and the existing 2 m tracking-error
guard stopped motion. The person was still tracked then; later visual loss
was downstream. Configuration, summary and first fault are archived in
`docs/recordings/gazebo_irregular_fast42/`.
The latest Python gate keeps the unchanged 2 m guard as an opt-in recoverable
pause, requiring a new causal goal/curve and measured stop. A separate native
simulation-only measured-state replan patch is being validated to revoke a
divergent reference, wait for fresh stopped odometry and a later goal, and
start the next trajectory from the measured position instead of snapping the
start to another cell. Do not report this as live-validated until retried.
No native occupied-map TTL or deletion of person returns has been enabled.

Pinned patched SUPER and PX4 SITL/message packages have been built in separate
temporary checkouts. The project has run isolated SUPER/Gazebo experiments;
it has not run PX4 SITL or a physical drone. Read the corresponding docs and
check actual artifacts/processes before reuse. Desktop detector compatibility
and load probes are not Orin Nano measurements. Nano access, software matrix,
real sensor configuration/calibration and physical validation remain unverified.

## Suggested implementation sequence

1. Reinspect current code, records, live processes and test results. Reproduce
   the actual Gazebo failures; do not restart a still-live run after a poll timeout.
2. Address the causal gap: target retention/prediction and visibility-aware
   trajectory planning must keep the person framed before an occlusion develops.
   Evaluate temporal visual tracking where recorded images justify it. Keep
   SUPER as the sole local trajectory generator and assess the proposed route.
3. Demonstrate the complete behavior repeatedly in the dense-pillar Gazebo
   course with actual rendered camera and simulated LiDAR inputs. Record both
   camera and overview video, target identity/state, commands, and independent
   clearance/target-distance evaluation. Preserve failed runs as failed evidence.
4. Complete dynamics/control integration using PX4 SITL, configurable supervised
   routing and tested ownership, stale-input and offboard-loss behavior. Preserve
   the prohibition on automatic arming/takeoff/mode changes during setup/tests.
5. Export and accelerate the selected perception pipeline; profile the full
   workload and optimize compiled mapping/planning as needed for Orin Nano.
   Measure actual target-device inference, full-pipeline latency, CPU/GPU/RAM,
   drops and sustained thermals; do not replace those with desktop measurements.
6. Verify actual device software, mounts, calibration and sensor streams, then
   perform the separately authorized staged physical validation. Document the
   operational bounds and remaining limitations honestly.

## Behavioral acceptance gates

- One explicit initial person selection; no policy access to actor truth and no
  automatic identity replacement after loss. Use the same perception/belief/
  planning interfaces intended for deployment, with simulation adapters explicit.
- Repeated Gazebo runs must show sustained following along the moving human's
  pillar course, configurable stand-off/view, and avoidance using the full
  vehicle envelope. Report route completion, tracking/visible fraction and
  independently measured clearance, not merely motion or detection counts.
- Deliberately introduce brief occlusions within the declared bounded recovery
  window. Demonstrate same-person reacquisition and resumed following without
  manual restart for ordinary brief occlusion. Measure reacquisition delay and
  identity switches; prolonged loss/ambiguous identity still requires a hold and
  new selection. Do not extend blind motion or weaken identity gates to make a
  video look successful.
- Test camera/LiDAR/localization failure and depth failure in the explicit
  RGB-D mode, stale/reordered commands and
  clock/frame faults. Check the actual resulting simulated motion, not just the
  software's zero/hold decision. Simulation recovery flags cannot certify hover.
- The result must remain credible for a real edge-controlled drone: bounded
  computation/queues, ONNX/TensorRT model paths, fresh commands, measured Nano
  sustained performance, correct frames and supervised PX4 integration. Gazebo
  success alone does not prove those hardware-dependent requirements.

## Completion evidence required

- Fresh clone/build/run instructions with pinned external dependencies.
- No imports, absolute runtime paths, model paths, or build dependencies into
  `../realworld_drone`; it may be consulted as reference only.
- No Qwen/LLM runtime dependency or hidden requirement to run another project.
- Tests for depth units/projection, timestamp/frame errors, background rejection,
  target identity, uncertainty/loss, obstacle routing, and stale-input behavior.
- A recorded simulation demonstrating a moving person being followed while
  obstacles are avoided, with occlusion/reacquisition and resumed following.
  Distinguish ground-truth evaluation from actual perception inputs.
- Clear separation between tests, simulation results, Nano benchmarks, and
  physical-drone validation. Do not label a scaffold or a target-detection-and-stop
  test as a complete autonomous following system.

## References and predecessor material

- Purdue announcement: https://www.linkedin.com/posts/abera_purdue-embodiedai-edgeai-ugcPost-7519549199974219777-9AgH/
- SUPER: https://github.com/hku-mars/SUPER
- FAST-LIO: https://github.com/hku-mars/FAST_LIO
- ROG-Map: https://github.com/hku-mars/ROG-Map
- Livox driver: https://github.com/Livox-SDK/livox_ros_driver2
- RealSense ROS wrapper: https://github.com/realsenseai/realsense-ros
- Eva-Tracker, an independent public reference for visibility-aware tracking
  and short-loss recovery: https://github.com/Yue-0/Eva-Tracker
  and https://arxiv.org/abs/2602.12549 . It uses its own ROS 1 planner and is not
  a SUPER plug-in or evidence of Purdue's implementation.

The old workspace is `/home/nvidiasims/research_uav/realworld_drone`.
Its `docs/shell_search.md` and `work/host_qwen_shell_vehicle_probe/` contain
earlier bounded simulation evidence. That work used Qwen, ground-truth
localization and independent static-scene supervision; it demonstrated
inspection, person detection, and stopping. It is **not** proof of continuous
following or readiness of this new repository for hardware flight.

Old `rea_super_person_follow` work contains additional prototypes/tests, but
its policy/node depend on the old workspace and include a Qwen branch. Do not
copy them wholesale into this no-Qwen standalone project.

## Suggested first message in the new chat

> Read `~/research_uav/realworld_track_fly/GOAL.md`, inspect the current files,
> and continue implementing the standalone no-Qwen person-following and
> obstacle-avoidance system for my Livox MID-360, D435i, Orin Nano developer kit,
> and PX4. Include ONNX/TensorRT optimization and validate the complete behavior
> in simulation before claiming it is ready for the drone.
