#!/usr/bin/env bash
# Track Fly's own test suite (about 3 minutes), with this project's ROS workspace only (ros_ws/: track_fly,
# track_fly_drivers, SUPER, FAST_LIO, vision_msgs; bash setup_ros_ws.sh builds it). Nothing from ~/track_fly_ws.
set -eo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
ws="$here/../ros_ws/install/setup.bash"
[[ -f "$ws" ]] || { echo "build the ROS workspace first: bash setup_ros_ws.sh" >&2; exit 1; }
source /opt/ros/humble/setup.bash
source "$ws"
cd "$here"
# Some tests start ROS nodes with the environment's domain: keep them off the drone's graph (domain 0) and on this
# computer. (Until 13 November evening this script left the domain unset, so three runs put short-lived test nodes,
# with test-only topics and no command interface, on domain 0.)
export ROS_DOMAIN_ID="${TRACK_FLY_TEST_DOMAIN:-87}" ROS_LOCALHOST_ONLY=1
if [[ "$ROS_DOMAIN_ID" == "0" ]]; then echo "refusing ROS domain 0 (the drone's graph)" >&2; exit 2; fi
OPENBLAS_NUM_THREADS=1 PYTHONPATH="src/track_fly:.:${PYTHONPATH:-}" PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 \
    python3 -m pytest -q -p no:cacheprovider "$@"
