# Failed Gazebo following attempt 5

This 60 s wall-clock trial used the Gazebo-only ideal velocity rig, rendered
actor and pillars, RGB-D person detection and SUPER. It does not satisfy the
sustained-following objective. One explicit selection was made at 2.904 s
simulation time. The recorder reports 1.585 m net displacement and 148 nonzero
velocity commands. The supervisor held at 5.411 s when the viewpoint planner
found no acceptable route/view, and resumed in the same session at 8.832 s;
it held and resumed again around 14.438–15.553 s. The tracker returned to
tracking after several short prediction intervals without another selection.
These events do not establish a successful deliberate occlusion-recovery trial.
The target became lost at 17.0 s and target invalidation latched the gate at
17.028 s; the vehicle did not resume following.

`evaluation_audit.json` reports 1,174 paired simulator drone/actor-root
samples. Minimum sampled horizontal pillar clearance was 1.382 m after the
0.55 m simulated collision radius, and minimum sampled horizontal actor-root
distance was 3.256 m. These are discrete samples, not continuous clearance or
human body distance; the actor root has unknown renderer lag. This experiment
used ideal simulated actuation and ground-truth localization, not PX4 or a
physical drone.

The archived world, vehicle model, config, recording, event stream, snapshot,
logs and run metadata are the original trial artifacts. Camera and overview
videos remain in `/tmp/track-fly-gazebo-pillars-follow5/` on the workstation
and are not durable repository evidence.
