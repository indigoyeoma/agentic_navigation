# Experimental target-facing SUPER yaw

`patches/super-2ad3419-gazebo-target-yaw-follow-on.patch` applies after the
Jazzy/GCC, simulation clock, generation, goal-commit and visibility follow-on
patches. It modifies SUPER's own yaw trajectory optimizer. The patch is for the
isolated Gazebo prototype; it has not been validated on a physical vehicle.

For a fresh enabled visibility snapshot, the optimizer uses the same immutable
registered-world target, velocity, target timestamp, trajectory start and
frozen world-frame camera offset as the position visibility objective. It
forecasts the target with the same capped smooth horizon, computes target-facing
angles from the sampled lidar position plus the camera offset, unwraps angles
across ±π, and interpolates yaw with waypoints at intervals of at most 0.5 s.
It preserves the initial yaw state and rejects the new yaw trajectory if its
calculated maximum yaw rate exceeds `super_planner/yaw_dot_max`. If the
snapshot ages beyond 0.5 s while the position optimization runs, the new
trajectory is rejected. When the visibility snapshot is disabled, the
original SUPER yaw behavior is retained.

Apply `super-2ad3419-gazebo-yaw-acquisition-follow-on.patch` after the other
prototype patches to ease from the initial heading and angular rate into the
target-facing reference. Requiring exact centering at the first half-second
waypoint had rejected feasible acquisition turns in the live scene. The native
regression now includes an initially off-centre target that can be centered
within the full maneuver, while the infeasible short-turn case still fails.
Gazebo run 8 started motion at 3.29 s rather than run 7's 10.56 s.

This is a sampled target-facing heuristic. Its interpolated yaw is not a proof
that a target stays in the camera FOV between waypoints; target movement is a
bounded constant-velocity forecast, and the camera offset is frozen in world
coordinates for one optimization. A future approach should use calibrated
body-relative camera extrinsics at each trajectory attitude and assess the
committed full position/yaw trajectory. The position objective and yaw cost do
not certify collision clearance or sight through unobserved space. Backup
trajectory yaw retains upstream behavior. Actor ground truth is never an input.

The patched source was built in `/tmp/track-fly-super-target-yaw` with ROS
Jazzy and the verified visibility checkout's message/ROG-Map overlay:

```bash
source /opt/ros/jazzy/setup.bash
source /tmp/track-fly-super-visibility-follow-on/install/setup.bash
cd /tmp/track-fly-super-target-yaw
MAKEFLAGS=-j2 colcon build --packages-select super_planner --parallel-workers 1 --cmake-args -DCMAKE_BUILD_TYPE=Release
./build/super_planner/track_fly_target_yaw_test
```

The native test executes the actual optimizer and checks angle wrapping, target
forecast timing, frozen camera offset, the resulting yaw polynomial, and an
infeasible yaw-rate case. The patched planner has also been exercised in
Gazebo, including run 8 above; those trials do not establish completed person
following. Paths above describe this workstation's build, not portable
dependencies. Recreate the pinned source and apply the documented patches for
a fresh build.
