#!/usr/bin/env bash
# Runs a command with ROS 2 Humble (rclpy) on the drone's ROS graph (ROS_DOMAIN_ID from this shell, default 0),
# e.g. to read the drone console's RealSense topics:
#   bash scripts/ros_env.sh venv/bin/python scripts/calibrate_floor.py --source ros
# (For simulated MAVROS / tests use scripts/sitl_mavros_env.sh, which isolates them on domain 77.)
set -euo pipefail
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
export PYTHONPATH=/opt/ros/humble/lib/python3.10/site-packages:/opt/ros/humble/local/lib/python3.10/dist-packages
export LD_LIBRARY_PATH="/opt/ros/humble/lib:${LD_LIBRARY_PATH:-}"
export AMENT_PREFIX_PATH=/opt/ros/humble
export OPENBLAS_NUM_THREADS=1
exec "$@"
