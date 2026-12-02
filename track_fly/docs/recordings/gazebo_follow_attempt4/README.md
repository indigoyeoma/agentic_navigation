# Failed Gazebo following attempt 4

This 60 s wall-clock trial used the Gazebo-only ideal velocity rig, rendered
actor and pillars, RGB-D person detection and SUPER. It does not satisfy the
following objective. The single initial selection was at 2.904 s simulation
time. The recorder reports 0.317 m net vehicle displacement and 49 nonzero
velocity commands. At 5.978 s the supervisor reported `goal missing or stale`
after the viewpoint planner reported no candidate satisfying its route and
visibility checks; the gate latched and did not resume. The selected target's
last observation was 12.342 s and the tracker marked it lost at 14.402 s.
There was no automatic reselection.

`evaluation_audit.json` reports 1,159 paired simulated drone and rendered
actor-root samples. The minimum sampled horizontal pillar clearance was
1.918 m after subtracting the 0.55 m simulated vehicle collision radius; the
minimum sampled horizontal actor-root distance was 3.509 m. These are discrete
sample distances, not continuous clearance or a human body distance. The
renderer-provided actor root has unknown lag. This run is neither PX4 nor a
physical flight test.

The archived world, vehicle model, config, recording, event stream, snapshot,
logs and run metadata are the original trial artifacts. Camera and overview
videos remain in `/tmp/track-fly-gazebo-pillars-follow4/` on the workstation
and are not durable repository evidence.
