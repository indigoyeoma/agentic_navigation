# Gazebo goal and trajectory handoff

Apply `patches/super-2ad3419-gazebo-goal-commit.patch` after the Jazzy/GCC,
simulation-clock and committed-generation patches for the pinned SUPER source.
It connects a goal's source timestamp to the trajectory that actually processes
it, allowing the Gazebo controller to pause and resume on a new plan.

The ROS 2 goal, main FSM, replan and command callbacks share one mutually
exclusive callback group. Accepted finite `world` goals have strictly increasing,
fresh positive header timestamps. The timestamp is passed into planning and
stored with the curve, generation and exact sec/nanosec commit time under the
`CmdTraj` lock. Reusing an old curve cannot acknowledge a new goal. The private
commit topic publishes empty-layout `std_msgs/UInt64MultiArray`:

```text
[1, committed_generation, input_goal_stamp_ns, commit_stamp_ns]
```

The follower pairs this with the polynomial and sampled command generation.
An infeasible viewing goal immediately revokes the previous goal. Recovery uses
a later goal, a newer causally acknowledged curve, and measured stopping. A
normal new-goal handover waits for its acknowledgment without demanding another
goal. All processes belong to one isolated runner session; restarts end it.

The patched planner built on Jazzy. `scripts/check_super_goal_commit.py`
performs 20,001 concurrent commit/read associations. Gazebo attempt 5 exercised
live acknowledgments and resumed after two planning holds. That prototype still
lost the person later; the handoff does not itself preserve visibility. Sharing
the callback group can delay samples during optimization, which the external
command watchdog supervises.
