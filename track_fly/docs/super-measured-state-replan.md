# Measured-state recovery in the Gazebo follower

The isolated run-42 trace showed SUPER's reference continuing ahead while the
vehicle paused. At 17.91 s the desired body position was about (7.71, 3.67) m
and measured position about (5.77, 3.15) m. The 2 m position-error guard stopped
motion while the person was still tracked. Reusing that trajectory cannot
restore reliable following distance.

The additive patch
`patches/super-2ad3419-gazebo-measured-rebase-follow-on.patch` applies after the
current planar-height patch. It is disabled by default. The runner's
`--measured-state-replan` option enables:

```text
track_fly_measured_rebase_enabled = true
track_fly_measured_rebase_threshold_m = 0.75
```

The native adapter checks registered world/lidar odometry against its committed
curve at the odometry's source time. Excess deviation revokes further old-curve
command publication under the command-publication lock and enters a waiting
state. A previously received command can remain usable for the existing
0.2 s gate deadline; this is a bounded stop delay, not instantaneous revocation
at the receiver.

Recovery requires a goal token later than the trigger, at least 0.35 s elapsed,
fresh source-stamped odometry, and sustained measured translational speed no
greater than 0.05 m/s. Gaps reset the stop interval. The new start must be the
measured LiDAR position with observed-free probability-map evidence and no
inflated occupancy. The recovery path does not use the normal start snap that
can choose another cell up to 3 m away. It commits a new generation and the
actual new goal token; generation counters do not reset.

The Python gate retains the 2 m bound. In the explicit recoverable simulation
mode, exceeding it commands zero and requires a later acknowledged goal,
new committed curve and measured stop. Malformed data, clock/frame/identity
faults and invalid body altitude remain hard faults. The detector, image-only
range estimator and obstacle evidence are unchanged by this recovery patch.

Standalone checks in `scripts/check_super_measured_rebase.cpp` and the native
trajectory harness cover divergence, old goals, stale/moving odometry and
generation/token continuity. The live retry is still required to establish
whether the recovery resolves the recorded stop in the full simulation.
