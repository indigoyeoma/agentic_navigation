# Experimental ROG exact-stamp input

`patches/super-2ad3419-rog-exact-stamp-follow-on.patch` adds an opt-in ROS 2
ROG input mode to the pinned SUPER checkout. It defaults to `false`, retaining
upstream behavior. To enable it for the explicitly registered simulation,
pass `-p track_fly_rog_exact_sync:=true` to the patched SUPER node.

The mode accepts world-frame XYZ clouds and world-from-lidar odometry with
exactly equal source timestamps. It keeps at most 32 odometry snapshots and
one latest pending cloud; pairs are consumed once and old pairs are dropped.
The source and each receipt must be at most 250 ms old when the map update is
made. Up to 100 ms of future source-time skew can wait for the local clock;
a reversed clock faults the synchronizer until a new node session. The update
timer receives the paired cloud and that exact lidar-origin pose as one
transaction. It never substitutes the most recently received robot pose for a
missing match. Current valid odometry still updates the localization state.
The mode validates frames, finite unit-quaternion pose, and bounded little-endian
float32 XYZ layout; nonfinite points are removed and empty clouds are dropped.
It does not add free-only rays or change upstream default ray-casting behavior.

The patch applies after the existing Gazebo prototype patches; the complete
order is in [the Gazebo build instructions](gazebo-follow-controller.md#run-the-prototype).
A separate ROS Jazzy checkout at `/tmp/track-fly-super-rog-sync` was built with
`colcon build --packages-select rog_map super_planner`. Native synthetic tests
exercise both arrival orders, exact matching, replacement and timeout, bounded
cache and future stamps, and source/steady clock reversal. A second test uses
actual ROS 2 PointCloud2 and Odometry message payloads. These tests exercise
the pairing primitive. In Gazebo attempt 14 the opt-in mode logged timestamped
paired inputs passed to `updateProbMap`; those logs alone do not prove that
occupancy was committed or validate the map. The mode has not been validated
on physical sensors.

Run the native test from this repository:

```bash
g++ -std=c++17 -O2 -Wall -Wextra -Werror -pthread \
  tests/rog_exact_sync_test.cpp -o /tmp/track-fly-rog-exact-sync-test
/tmp/track-fly-rog-exact-sync-test
```
