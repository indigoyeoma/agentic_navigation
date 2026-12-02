# SUPER committed polynomial trajectory contract

`track_fly.super_polynomial` snapshots and evaluates the complete committed
position polynomial, with optional yaw, published by pinned SUPER revision
`2ad3419c127a617c6d7df6925e81a14175a9c096`. This read-only library provides the
representation needed for later trajectory assessment. It does not authorize
a command, assess occupancy or dynamics, or establish that a trajectory is safe.

Source inspected:

* The [ROS 2 publisher](https://github.com/hku-mars/SUPER/blob/2ad3419c127a617c6d7df6925e81a14175a9c096/super_planner/include/ros_interface/ros2/fsm_ros2.hpp)
  copies each piece's coefficient row to `coef_pos_x/y/z` and `coef_yaw`, and
  publishes each duration in seconds. Position and yaw each have their own
  `start_wt_*` epoch-second value; the header stamp is publication time.
* [Piece evaluation](https://github.com/hku-mars/SUPER/blob/2ad3419c127a617c6d7df6925e81a14175a9c096/super_planner/src/utils/piece.cpp)
  uses descending coefficients for physical piece-local time: an order-seven
  row is `(t^7, t^6, ..., t, 1)`, not normalized time or ascending powers.
* [Piece selection](https://github.com/hku-mars/SUPER/blob/2ad3419c127a617c6d7df6925e81a14175a9c096/super_planner/src/utils/trajectory.cpp)
  selects the left piece at an exact join. The new evaluator matches that rule
  and computes analytic position, velocity, acceleration and jerk with optional
  yaw/yaw-rate. It rejects extrapolation, whereas the general upstream utility
  permits evaluation beyond its duration.

The parser accepts the pinned publisher's flags `3` (position plus heartbeat)
or `7` (plus yaw), a fresh `world` header, seventh-order arrays, positive finite
piece durations, and finite coefficients with exactly matching counts. Bounds
are at most 256 pieces and 120 seconds per position/yaw trajectory. Heartbeat
only, emergency-stop, yaw-command and unknown flags are rejected as new
trajectories. A consumer must handle heartbeat and stop semantics separately.
Upstream leaves the trajectory ID unset in this publisher, so it is not a usable
replay guard. The parser is stateless and does not implement replacement,
clock-reset handling or heartbeat liveness supervision.

`evaluate_elapsed` takes explicit relative seconds and avoids subtracting epoch
doubles. `evaluate_wall_time` subtracts the independent starts, so it inherits
the finite precision of those doubles and requires an established shared clock.
It does not use the header timestamp as the trajectory origin. Yaw can have a
different start or duration; evaluation fails if requested yaw is out of range,
or callers can explicitly evaluate position only. The parser does not check
join continuity, map clearance, future person motion, dynamic feasibility or
correspondence between a polynomial and a separately received PositionCommand.
Even dense sampling would not prove that the continuous curve avoids obstacles.

## Validation

The standalone test covers coefficients, local-time offsets, analytic
derivatives, left-piece joins, independent yaw starts, immutable snapshots,
malformed arrays and header rejection. An optional test uses the actual built
upstream ROS 2 `PolynomialTrajectory` type:

```bash
source /opt/ros/jazzy/setup.bash
source /path/to/SUPER/install/mars_quadrotor_msgs/share/mars_quadrotor_msgs/local_setup.bash
python -m pytest -q src/track_fly/test/test_super_polynomial.py
```

With the separately built pinned SUPER from `super-ros2-contract.md`, an optional
source comparison compiles a tiny diagnostic against its real static library:

```bash
PYTHONPATH=src/track_fly python scripts/compare_super_polynomial_source.py --super-source /path/to/SUPER
```

On this workstation, 120 scalar position/velocity/acceleration/jerk comparisons
over deterministic seventh-order pieces matched the upstream C++ evaluator to
maximum absolute error `1.14e-13`, including both sides of a join. The actual
ROS message test passed. This verifies those numerical semantics for the pinned
source; it is not a flight test or a complete trajectory-safety assessment.
