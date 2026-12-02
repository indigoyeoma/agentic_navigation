# Experimental SUPER visibility cost

`patches/super-2ad3419-gazebo-visibility-follow-on.patch` is a simulation-only
experiment against pinned SUPER `2ad3419c127a617c6d7df6925e81a14175a9c096`.
Apply it after this repository's Jazzy/GCC, simulation-clock, committed-trajectory
generation and goal-provenance patches, in that order. The separate
`super-2ad3419-gazebo-visibility-weight-follow-on.patch`, applied after the
target-yaw patch, adds the balanced initialization and weight 10000 described
below. Without it, the visibility follow-on uses weight 1. The optimizer remains
SUPER; these patches add a soft cost
and analytic derivatives to its existing MINCO position objective.

The objective samples eight fixed points on the first 80% of each horizontal
camera-to-predicted-target segment and sums Gaussian proximity to at most 128
observed obstacle points. The camera offset is frozen from the observation;
it is not a prediction of future yaw. The source map is a single lidar slice,
so height is ignored in this cost. Target velocity extrapolation is smoothly
bounded by `1.25 * tanh(elapsed / 1.25)` seconds. The fixed Gaussian sigma is
0.3 m and weight 10000. The cost and its gradients are integrated at nine nodes
per polynomial piece, using each segment's actual internal start time; duration
gradients include both local time and all previous piece durations. This is a
sparse, planar soft preference, not an occupancy constraint or proof of line
of sight. Sparse points, cost weights, truncation, the objective's local minima,
unknown cells, a moving or misidentified target, non-level attitudes, camera
orientation, vertical visibility, person size, and sampling gaps can all cause
visibility failures. Position optimization occurs before SUPER's separate yaw
optimization; this is not a camera-FOV or joint yaw-position objective.
When the optional objective is active and SUPER has only one safe corridor,
the optimizer reuses that same corridor for two polynomial pieces and seeds a
balanced midpoint. This creates an internal waypoint without enlarging the
permitted corridor.

Disabled by default, the consumer activates only with both ROS parameters
`track_fly_visibility_enabled:=true` and `use_sim_time:=true`. It subscribes to
`/planning_cmd/visibility_snapshot` (`std_msgs/Float64MultiArray`); for the
isolated Gazebo demo remap it under `/track_fly/gazebo_super/visibility_snapshot`.
The one-message v1 payload is:

```
[1, target_sec, target_nsec, map_sec, map_nsec,
 target_x, target_y, target_z, target_vx, target_vy, target_vz,
 camera_offset_world_x, camera_offset_world_y, camera_offset_world_z,
 count, truncated, obstacle_0_x, obstacle_0_y, obstacle_0_z, ...]
```

The layout must have no dimensions and offset zero. Timestamps are separate
integer seconds/nanoseconds, positive, nonfuture, no more than 0.5 seconds old,
and nondecreasing for each input stream. Target and obstacle positions are
finite and within 10 km of the origin, velocity magnitude at most 0.5 m/s,
offset magnitude at most 0.5 m, count an integer from 0 through 128, length
exactly `16+3*count`, and truncation exactly zero or one. Frame identity is a
producer contract: only the explicitly registered `track_fly_world`/SUPER
`world` simulation frame is supported. Producer must supply a validated selected
person belief and observed map evidence, never a goal or Gazebo person truth.
The producer must indicate obstacle selection truncation. Invalid, missing or
stale data prevent planning while the objective is enabled; truncation logs a
warning and is not proof of free space. An invalid or out-of-order received
message clears the current snapshot. Source timestamps, not receipt timestamps,
control freshness. Each plan captures its immutable snapshot at planning entry;
a newer callback applies to a later plan.

The consumer excludes obstacle points within 0.4 m horizontally of the current
selected-target belief only from this soft cost and logs the count. This can
also omit a pillar there; it is an explicit target-surface assumption, not
person segmentation. Hard map and collision checks are not erased or relaxed.
The payload should contain the sensor-derived occupied cells before this filter.

The separate standalone C++ checks can be run without ROS:

```sh
g++ -std=c++17 -O2 -Wall -Wextra -Werror scripts/check_super_visibility_cost.cpp -o /tmp/tf-cost && /tmp/tf-cost
g++ -std=c++17 -O2 -Wall -Wextra -Werror -I/usr/include/eigen3 scripts/check_super_visibility_quadrature.cpp -o /tmp/tf-quad && /tmp/tf-quad
g++ -std=c++17 -O2 -Wall -Wextra -Werror scripts/check_super_visibility_snapshot.cpp -o /tmp/tf-snapshot && /tmp/tf-snapshot
```

On this workstation the cost check passed 300 random cases with maximum partial
derivative error `3.3e-10`, and the actual two-piece quadrature coefficient and
period gradient check had maximum error `2.6e-10`. The snapshot decoder test
covers bad versions, future/stale timestamps, limits, malformed lengths and
terminal-point omission. In one synthetic one-corridor test of the actual SUPER
optimizer, increasing the cost weight from zero to 10000 shifted the midpoint
laterally by 0.288 m and reduced the mean sampled sight cost from 0.283 to 0.218;
the minimum sampled sight distance remained 0.247 m at an unchanged endpoint.
That is one synthetic result, not a visibility guarantee. These checks do not
test the real sensor producer, goal/curve association, closed-loop behavior,
or flight.
