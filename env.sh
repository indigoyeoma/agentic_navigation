# Source this (bash): the environment every Agentic Navigation program runs in.
#   source env.sh
# ROS 2 Humble, then this project's own workspace (track_fly, track_fly_drivers, SUPER, fast_lio, vision_msgs and,
# with setup_ros_ws.sh --with-gazebo, the Gazebo bridge). Nothing of ~/track_fly_ws.
_an_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
set +u
source /opt/ros/humble/setup.bash
[[ -f "$_an_root/ros_ws/install/setup.bash" ]] && source "$_an_root/ros_ws/install/setup.bash"
export AGENTIC_NAV_ROOT="$_an_root"
# numpy's OpenBLAS pool busy-waits when several threads call it: one thread each.
export OPENBLAS_NUM_THREADS=1
export YOLO_CONFIG_DIR="$_an_root/models/.ultralytics" YOLO_AUTOINSTALL=False
# The core (venv python) imports rclpy and the message packages from ROS, and Track Fly's pure modules.
export PYTHONPATH="$_an_root:$_an_root/track_fly/src/track_fly:${PYTHONPATH:-}"
unset _an_root
