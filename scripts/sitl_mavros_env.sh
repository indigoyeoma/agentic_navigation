#!/usr/bin/env bash
# Runs a command with ROS 2 Humble (rclpy, mavros_msgs) on an ISOLATED ROS domain (77, localhost only),
# so a simulated MAVROS and the stack's live setpoints can never reach the drone's ROS graph (domain 0).
#   bash scripts/sitl_mavros_env.sh venv/bin/python scripts/run_sim_missions.py --link mavros
#   bash scripts/sitl_mavros_env.sh venv/bin/python -m unittest tests.test_mavros_link
set -euo pipefail
export ROS_DOMAIN_ID=${HN_SIM_ROS_DOMAIN:-77}
if [[ "$ROS_DOMAIN_ID" == "0" ]]; then
    echo "refusing ROS domain 0 (the drone's graph)" >&2; exit 2
fi
# HN_SIM_LOCALHOST=0: the lab console's MAVROS replica (Docker, Jazzy) runs without localhost-only, as on the drone,
# and Humble's localhost-only mode cannot discover it; the ROS domain (not 0) is then the isolation.
if [[ "${HN_SIM_LOCALHOST:-1}" == "1" ]]; then
    export ROS_LOCALHOST_ONLY=1
else
    unset ROS_LOCALHOST_ONLY
fi
export PYTHONPATH=/opt/ros/humble/lib/python3.10/site-packages:/opt/ros/humble/local/lib/python3.10/dist-packages
export LD_LIBRARY_PATH="/opt/ros/humble/lib:${LD_LIBRARY_PATH:-}"
export AMENT_PREFIX_PATH=/opt/ros/humble
export YOLO_CONFIG_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)/models/.ultralytics" YOLO_AUTOINSTALL=False
exec "$@"
