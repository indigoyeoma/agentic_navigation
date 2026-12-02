#!/usr/bin/env bash
# SHADOW flight test on the real drone. The stack follows the flight (MAVROS poses: the drone console's MAVROS on this
# Jetson, or a NUC's + the
# RealSense), runs the missions you start in the console, and shows + logs every action it WOULD command.
# Nothing is sent to the drone: the MAVROS link runs in shadow mode, so no publisher on MAVROS' setpoint topics
# (setpoint_position/local, setpoint_velocity/cmd_vel_unstamped) even exists. The pilot flies the drone as usual.
#
#   bash flight_test.sh                # outdoor profile, recording on, console on this Jetson
#   bash flight_test.sh --remote       # console also on the drone's network (laptop / phone; token URL printed)
#   bash flight_test.sh --indoor       # indoor profile (config/indoor_lab.yaml)
#   bash flight_test.sh --no-record    # decisions are logged, camera frames are not saved
#   bash flight_test.sh --lidar        # also map with the drone console's Livox MID-360 (measure its mount first:
#                                       # scripts/calibrate_lidar.py; see DRONE_CONSOLE.md)
#   bash flight_test.sh --camera ros   # camera from the drone console's realsense2_camera node (ROS topics);
#                                       # --camera realsense opens the device itself. Default: ros if a
#                                       # realsense2_camera_node is running (it owns the camera), else realsense
# (The desk rehearsal against a simulated ArduPilot, --rehearsal, was removed on 30 November 2026 with the project's
# ArduPilot SITL and Python simulator: Gazebo, scripts/run_gazebo.sh, is the one check before flying. Flying missions
# need Track Fly now (every route is SUPER's): use start_agentic_nav.sh; here survey and the console's questions run.)
# Other arguments go to scripts/run_nav.py (e.g. --set flight.altitude_m=4). --live is refused here.
# The camera gets 180 s to deliver its first frame (--camera-wait S to change): if the drone console's RealSense
# has stalled, the reason is printed every 5 s and the stack carries on by itself once you restart the sensors
# on the drone console page (port 8080: Stop sensors, then Start sensors).
# Stop with: bash stop_nav.sh        Review afterwards: venv/bin/python scripts/flight_report.py
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
profile="config/outdoor_field.yaml"
record=(--record)
extra=()
rehearsal=0
camera=auto
want_camera=0
for a in "$@"; do
    case "$a" in
        --live|--link|mavlink|kinematic) echo "flight_test.sh is shadow-only: '$a' is not allowed here" >&2; exit 2 ;;
        --remote) extra+=(--console-host 0.0.0.0) ;;
        --indoor) profile="config/indoor_lab.yaml" ;;
        --no-record) record=() ;;
        --rehearsal) echo "--rehearsal was removed (no ArduPilot SITL here any more): check in Gazebo, bash scripts/run_gazebo.sh" >&2; exit 2 ;;
        --camera) want_camera=1 ;;
        ros|realsense) if [[ $want_camera == 1 ]]; then camera=$a; want_camera=0; else extra+=("$a"); fi ;;
        *) extra+=("$a") ;;
    esac
done
unset AGENTIC_NAV_ALLOW_LIVE
if [[ $rehearsal == 1 ]]; then                       # the simulated drone of scripts/sim_drone.py
    export ROS_DOMAIN_ID="${HN_SIM_ROS_DOMAIN:-77}" ROS_LOCALHOST_ONLY=1
    [[ "$ROS_DOMAIN_ID" != "0" ]] || { echo "the rehearsal must not use ROS domain 0 (the drone's graph)" >&2; exit 2; }
else
    export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}"      # the drone's ROS 2 graph (the drone console's MAVROS, domain 0)
    if [[ "${ROS_LOCALHOST_ONLY:-0}" == "1" ]]; then
        echo "ROS_LOCALHOST_ONLY=1 in this shell: MAVROS on the NUC would be invisible; unset it" >&2; exit 2
    fi
fi
echo "Shadow flight test$([[ $rehearsal == 1 ]] && echo " REHEARSAL"): link mavros (shadow), profile $profile, ROS_DOMAIN_ID=$ROS_DOMAIN_ID${record:+, recording}"
source_args=()
if [[ " ${extra[*]:-} " != *" --source "* ]]; then          # an explicit --source (e.g. sim) wins
    if [[ $camera == auto ]]; then
        if pgrep -f realsense2_camera_node >/dev/null; then camera=ros; else camera=realsense; fi
    fi
    if [[ $camera == ros ]]; then
        source_args=(--source ros)
        echo "camera: the RealSense via ROS (a realsense2_camera node owns the device, e.g. the drone console's)"
    else
        echo "camera: the RealSense opened directly (USB)"
    fi
fi
camera_wait=(--camera-wait 180)
[[ " ${extra[*]:-} " == *" --camera-wait"* ]] && camera_wait=()
bash "$here/scripts/start_molmo.sh" || true            # waits until Molmo2 answers (retries after a fresh boot)
if systemctl --user is-active --quiet agentic-nav; then
    echo "agentic-nav is already running (e.g. the bench console); stopping it so the flight test starts fresh"
    bash "$here/stop_nav.sh"
fi
bash "$here/start_nav.sh" --link mavros --config "$profile" "${source_args[@]}" "${camera_wait[@]}" "${record[@]}" \
    "${extra[@]}"
sleep 3
"$here/venv/bin/python" "$here/scripts/preflight.py" || true
echo
echo "Console: http://127.0.0.1:8096/  (banner must read SHADOW). Start a mission there; the 'Action now'"
echo "panel and the action log show what it would command. Stop: bash stop_nav.sh"
