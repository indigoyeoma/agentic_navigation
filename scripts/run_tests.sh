#!/usr/bin/env bash
# The core's automated tests, about 5 minutes (Track Fly's own suite: track_fly/run_tests.sh; everything:
# scripts/run_all_tests.sh). No simulator: Gazebo (scripts/run_gazebo.sh) is the end-to-end check before flying.
# The ROS tests use an isolated ROS domain (77, localhost only), so they can never publish onto the drone's ROS graph
# (domain 0).
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$here"
export YOLO_CONFIG_DIR="$here/models/.ultralytics" YOLO_AUTOINSTALL=False OPENBLAS_NUM_THREADS=1
# both groups always run (a failure in the first must not hide the second); the exit code is non-zero if either failed
plain=0; ros=0
env -u PYTHONPATH venv/bin/python -m unittest -v tests.test_core tests.test_flight tests.test_ask tests.test_mavlink_link \
    tests.test_drone_console tests.test_bench tests.test_gate tests.test_agent tests.test_follow tests.test_integration \
    tests.test_coast tests.test_reflex tests.test_qwen tests.test_super_goal tests.test_gazebo_relay tests.test_pilot tests.test_gazebo_scenes || plain=$?
ROS_DOMAIN_ID=77 ROS_LOCALHOST_ONLY=1 \
PYTHONPATH=/opt/ros/humble/lib/python3.10/site-packages:/opt/ros/humble/local/lib/python3.10/dist-packages \
LD_LIBRARY_PATH="/opt/ros/humble/lib:${LD_LIBRARY_PATH:-}" AMENT_PREFIX_PATH=/opt/ros/humble \
    venv/bin/python -m unittest -v tests.test_mavros_link tests.test_live_link tests.test_ros_camera tests.test_ros_drone_console tests.test_ros_spine \
    || ros=$?
exit $(( plain || ros ))
