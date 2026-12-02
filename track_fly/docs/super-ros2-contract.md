# SUPER ROS 2 integration evidence

This is a source-level contract and read-only trace check, not a bridge or
flight qualification. Inspected SUPER revision
[`2ad3419c127a617c6d7df6925e81a14175a9c096`](https://github.com/hku-mars/SUPER/tree/2ad3419c127a617c6d7df6925e81a14175a9c096).
Other revisions must be rechecked. Upstream describes its ROS 2 version as
under development and does not list Jazzy as a tested environment.

* The [ROS 2 FSM](https://github.com/hku-mars/SUPER/blob/2ad3419c127a617c6d7df6925e81a14175a9c096/super_planner/include/ros_interface/ros2/fsm_ros2.hpp)
  subscribes to `geometry_msgs/PoseStamped` on the configured
  `fsm/click_goal_topic` with best-effort, volatile, depth-one QoS, when
  `click_goal_en` is true. The callback reads position and quaternion; it
  does **not** validate or transform the header frame or stamp. Its example
  [configuration](https://github.com/hku-mars/SUPER/blob/2ad3419c127a617c6d7df6925e81a14175a9c096/super_planner/config/click_smooth_ros2.yaml)
  uses `/goal_pose`, but topics are configuration-dependent.
* In [`setGoalPosiAndYaw`](https://github.com/hku-mars/SUPER/blob/2ad3419c127a617c6d7df6925e81a14175a9c096/super_planner/src/super_core/fsm.cpp),
  `click_height > -5` overrides the requested altitude; the example forces
  1.5 m. The goal is replaced by a nearby cell that is **not occupied**, not
  necessarily observed free, within a 3 m search radius. An accepted message
  is therefore not evidence that SUPER planned to the requested safe pose.
  Yaw handling depends on `click_yaw_en` and planner configuration. The
  example also sets `frontend_in_known_free: false`.
* The FSM publishes `mars_quadrotor_msgs/PositionCommand` on `fsm/cmd_topic`
  (`/planning/pos_cmd` in the example), and `PolynomialTrajectory` on the
  configured MPC topic. Position commands are stamped with the node's ROS
  clock and labelled `world`. The publisher writes `trajectory_flag=1` for
  its nominal trajectory and `2` for its backup; this source behavior differs
  from the message's constant named `TRAJECTORY_STATUS_EMER=2`. Neither a
  single sampled command nor this flag certifies a complete safe trajectory.
* [ROG-Map's callbacks](https://github.com/hku-mars/SUPER/blob/2ad3419c127a617c6d7df6925e81a14175a9c096/rog_map/include/rog_map_ros/rog_map_ros2.hpp)
  use the latest received odometry pose for a cloud update and do not validate
  the incoming cloud or odometry frame IDs in those callbacks. The project
  README states point clouds must already be in the world frame. Time alignment,
  actual transformation, freshness, calibration and localization validity must
  be established outside these callbacks.

An isolated [static synthetic runtime probe](recordings/README.md) exercised
the patched planner's ROS input/output path, with important limits documented
alongside its log. It is not end-to-end person following.

`track_fly.super_trace.SuperTraceValidator` validates only source time,
`world` frame, finite fields, recognized flags and ordering for read-only
inspection of `PositionCommand` samples. It deliberately does not publish,
convert into an authorized planner command, certify the entire trajectory,
or initiate arm, mode change, takeoff, cancellation or hold. It cannot prove
the semantic correctness of a producer merely from a frame label.

On this x86-64 workstation, the following isolated test built the actual
upstream ROS 2 message package and passed the optional message compatibility
test against it. It does not install a project dependency or run SUPER:

```bash
git clone https://github.com/hku-mars/SUPER.git /tmp/track-fly-super-reference
cd /tmp/track-fly-super-reference
git checkout 2ad3419c127a617c6d7df6925e81a14175a9c096
bash scripts/select_ros_version.sh ROS2
source /opt/ros/jazzy/setup.bash
colcon build --packages-select mars_quadrotor_msgs
source install/mars_quadrotor_msgs/share/mars_quadrotor_msgs/local_setup.bash
cd /path/to/realworld_track_fly
python -m pytest -q src/track_fly/test/test_super_trace.py src/track_fly/test/test_super_ros_message.py
```

In this environment, the upstream `super_planner` package manifest omitted
its `mars_quadrotor_msgs` dependency, so `colcon build --packages-up-to
super_planner` did not include the message package automatically. After
building and sourcing the message package separately, the unmodified planner
failed to compile under GCC 13 due to missing `<cstdint>` and unqualified
`isnan` uses. The local compatibility patch is specific to this revision;
it adds `<cstdint>` and qualifies `std::isnan`. It is not an upstream patch,
a supported dependency lock, or flight validation. With the required ROS 2
Jazzy development packages, PCL, Eigen, yaml-cpp and libdw already installed,
the experimental build can be reproduced from this repository root:

```bash
TRACK_FLY_ROOT="$PWD"
git clone https://github.com/hku-mars/SUPER.git /tmp/track-fly-super-build
cd /tmp/track-fly-super-build
git checkout 2ad3419c127a617c6d7df6925e81a14175a9c096
git apply "$TRACK_FLY_ROOT/patches/super-2ad3419-jazzy-gcc13.patch"
bash scripts/select_ros_version.sh ROS2
source /opt/ros/jazzy/setup.bash
MAKEFLAGS=-j2 colcon build --packages-select mars_quadrotor_msgs rog_map --parallel-workers 1
source install/mars_quadrotor_msgs/share/mars_quadrotor_msgs/local_setup.bash
source install/rog_map/share/rog_map/local_setup.bash
MAKEFLAGS=-j2 colcon build --packages-select super_planner --parallel-workers 1
```

The local workstation has GCC 13, PCL 1.14, Eigen 3.4, yaml-cpp 0.8, and
libdw 0.190; a clean checkout with this patch built all three selected packages
on that workstation, with compiler warnings. This is not a verified JetPack or
Nano software matrix. A successful build does not establish runtime behavior. An end-to-end closed
loop, integration of live localization and mapping, trajectory assessment,
command ownership and cancellation all remain unverified.
