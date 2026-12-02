# Gazebo measured-state replan experiment

The opt-in follow-on patch `patches/super-2ad3419-gazebo-measured-rebase-follow-on.patch` applies after the existing Gazebo planar-height patch. The normal upstream behavior is unchanged unless `track_fly_measured_rebase_enabled:=true`; the optional `track_fly_measured_rebase_threshold_m` defaults to 0.75 m. The mode requires simulation time and uses `/track_fly/gazebo_super/odom` (`world` / `lidar`) with its original observation stamp.

SUPER compares its committed curve at the odometry source time to the measured LiDAR position. If the difference exceeds the threshold, it stops publishing the old curve and waits for a later accepted goal, 350 ms of source time, and fresh measured speed at most 0.05 m/s for at least 100 ms. Odometry gaps over 200 ms restart the stop interval. A replan starts at the measured position only when that map cell is observed free and not inflated occupied; it retains the ordinary trajectory checks and publishes a new generation and goal acknowledgement. The separate downstream command gate still enforces its 200 ms sample freshness and zero-command recovery protocol. An already received old sample can remain eligible until that deadline; this mechanism does not claim instantaneous revocation or prove the complete 3-D vehicle envelope is observed free.

The helper regression `scripts/check_super_measured_rebase.cpp` checks timing, stopped-state and goal-token conditions, including the recorded RGB42 deviation. `scripts/check_super_rebase_trajectory.cpp` exercises an actual synthetic SUPER polynomial and committed-trajectory generations. These tests do not substitute for an end-to-end simulator run.

## Fix, 2026-11-05: rebase could wait forever

The first live runs on the Jetson showed SUPER triggering a measured rebase and
then never replanning again, although goals kept arriving and the rig was
stopped (run `h10_follow`: "Measured deviation 0.770 m", then no further
`ReplanOnce`).

Cause: `State::ready` required `stopped_since_ns >= trigger_ns`, comparing the
source stamp of the first stopped odometry sample with the node-clock time of
the trigger. LiDAR-origin odometry lags the node clock by the mapping latency
(about 0.1 s), so when the vehicle was already held still at the trigger (the
usual reason its reference ran ahead), the next stopped sample was stamped
before `trigger_ns`. The stop start then never changed while the vehicle stayed
still, and the condition could never be met.

Fix: `trigger(now_ns, odom_ns)` also records the stamp of the odometry sample
that revealed the deviation, and stop evidence must come from strictly later
samples (`stopped_since_ns > trigger_odom_ns`): a comparison within one time
base. The other conditions are unchanged. `scripts/check_super_measured_rebase.cpp`
adds the recorded case; under the old rule it never becomes ready in 9 s of
standing still, under the new one it is ready after the 350 ms minimum. The
patch file `patches/super-2ad3419-gazebo-measured-rebase-follow-on.patch` carries
the fix, and the full patch series was re-applied to a clean checkout to
confirm it reproduces the built source exactly.

## Recovery when the measured start is unusable (2026-11-05)

After the fix above, rebases resumed, and a second, rarer deadlock appeared:
SUPER refused to plan from the measured position on every attempt ("measured
rebase start is not observed free", over 10,000 times in runs h11, h13, h17 and
h23, until the person was lost). The diagnostic added in
`patches/super-2ad3419-rebase-start-recovery-follow-on.patch` reported the cause
in h23: "known free, inside inflated occupancy at (8.04, 3.55, 2.15)". The
vehicle hovered above the person's earlier path. Those returns (head height,
just below the vehicle) lie inside the 0.5 m around the sensor that ROG-Map
never raycasts and outside the LiDAR's vertical field of view, so nothing could
ever clear them. Run h22 shows the same through CIRI: "the min dis to
obstacle is only 0.537" from the measured start.

Two changes address it:

- `person_mask.py`: the follower drops the followed person's hits from the
  cloud sent to SUPER, so their path does not become occupancy in the first
  place (returns from before the operator's selection are still mapped).
- The same patch restores the spirit of upstream SUPER's start handling:
  if the measured start is unusable, the nearest known-free, non-inflated cell
  within 0.6 m (inside the planar height band) becomes the start; with no such
  cell the old failure stands. The gate only follows the new curve if the
  straight way from the vehicle onto it is observed free.
