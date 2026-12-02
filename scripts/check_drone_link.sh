#!/usr/bin/env bash
# Read-only check that this Jetson sees the drone's MAVROS over ROS 2, BEFORE starting the stack. On the X6 that MAVROS
# is console v2's own (user unit `mavros`, on this Jetson, CubeOrange+ on USB; http://127.0.0.1:8090/ shows it). The lab
# console is off by default. scripts/check_drone_console.py checks the console side in more detail.
# It only lists topics and listens; it publishes nothing.
#   bash scripts/check_drone_link.sh           # the drone's graph (ROS_DOMAIN_ID from this shell, default 0)
# If nothing shows up: same network as the NUC? same ROS_DOMAIN_ID / RMW_IMPLEMENTATION / DDS profile
# (FASTRTPS_DEFAULT_PROFILES_FILE, CYCLONEDDS_URI, ROS_DISCOVERY_SERVER) as the NUC? ROS_LOCALHOST_ONLY unset?
set -uo pipefail
set +u; source /opt/ros/humble/setup.bash; set -u
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"
echo "ROS_DOMAIN_ID=$ROS_DOMAIN_ID  RMW=${RMW_IMPLEMENTATION:-default}  ROS_LOCALHOST_ONLY=${ROS_LOCALHOST_ONLY:-unset}"
topics=$(timeout 15 ros2 topic list --no-daemon --spin-time 5 2>/dev/null)
need=(/mavros/state /mavros/local_position/pose /mavros/global_position/global /mavros/battery /mavros/extended_state)
missing=0
publishing=0
for t in "${need[@]}"; do
    if ! grep -qx "$t" <<<"$topics"; then echo "  MISSING     $t"; missing=1; continue; fi
    # a topic also exists when something only SUBSCRIBES to it (e.g. the drone console): count publishers
    n=$(timeout 12 ros2 topic info --no-daemon --spin-time 4 "$t" 2>/dev/null | sed -n 's/^Publisher count: //p')
    if [[ "${n:-0}" -ge 1 ]]; then echo "  publishing  $t ($n)"; publishing=1
    else echo "  NO PUBLISHER $t (only subscribers: MAVROS is not running on this network)"; missing=1; fi
done
if [[ $publishing == 1 ]]; then
    echo "-- /mavros/state (once):"
    out=$(timeout 12 ros2 topic echo --once --no-daemon --spin-time 4 /mavros/state mavros_msgs/msg/State 2>/dev/null | grep -E "connected|armed|mode")
    if [[ -n "$out" ]]; then echo "$out"; else echo "  no message in 6 s"; fi
    echo "-- /mavros/local_position/pose rate (needs >= 20 Hz):"
    out=$(timeout 6 ros2 topic hz --window 60 /mavros/local_position/pose 2>/dev/null | grep -m 2 "average rate")
    if [[ -n "$out" ]]; then echo "$out"; else echo "  no messages in 6 s"; fi
    echo "-- setpoint topic publishers (must be 0 before any live test):"
    out=""
    for _ in 1 2 3; do                     # discovery can take a moment: retry
        out=$(timeout 12 ros2 topic info --no-daemon --spin-time 4 /mavros/setpoint_position/local 2>/dev/null | grep -E "Publisher count|Subscription count")
        [[ -n "$out" ]] && break
        sleep 1
    done
    if [[ -n "$out" ]]; then echo "$out"; else echo "  could not query /mavros/setpoint_position/local"; fi
else
    if ls /dev/serial/by-id/ 2>/dev/null | grep -qi cubepilot; then
        echo "no MAVROS is publishing, and the CubeOrange+ is on THIS Jetson's USB: start console v2's MAVROS:"
        echo "  bash ~/drone_vla/console_v2/console_v2.sh start      (then http://127.0.0.1:8090/). Details: bash scripts/ros_env.sh venv/bin/python scripts/check_drone_console.py"
    else
        echo "no MAVROS is publishing on this ROS graph: is the computer running MAVROS on, on the same network"
        echo "(this Jetson: $(hostname -I | awk '{print $1}')) and ROS_DOMAIN_ID? (same RMW / DDS settings?)"
    fi
fi
exit $missing
