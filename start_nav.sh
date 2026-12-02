#!/usr/bin/env bash
# Starts the navigation stack as a background user service (logs: logs/agentic-nav.log) and its
# console on http://127.0.0.1:8096/. Arguments are passed to scripts/run_nav.py, e.g.
#   bash start_nav.sh                                    # bench, RealSense, shadow (nothing commanded)
#   bash start_nav.sh --link mavros                      # on the drone: MAVROS poses, shadow proposals
#   bash start_nav.sh --link spine --source ros              # with Track Fly (start_agentic_nav.sh does this)
# Camera: without --source, the drone console's realsense2_camera node, when it runs, owns the RealSense, so
# its ROS topics are read (--source ros); otherwise the RealSense is opened directly (USB). Only one program can
# open the camera: this also stops the Molmo console (molmo-console) if it runs. The model server (Qwen on
# llama.cpp, port 8082; scripts/qwen_server.sh) is started if nothing answers there, and is left running when the
# stack stops. With --set vlm.backend=molmo the Molmo2 server (molmo-vllm, port 8092) is started instead.
# While the stack starts, its "camera: ..." lines are shown (why frames are missing, e.g. a stalled RealSense).
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
unit=agentic-nav
if systemctl --user is-active --quiet "$unit"; then
    echo "$unit already running (bash stop_nav.sh first)"; exit 0
fi
systemctl --user reset-failed "$unit" 2>/dev/null || true
if systemctl --user is-active --quiet molmo-console; then
    echo "stopping molmo-console (it holds the RealSense)"; systemctl --user stop molmo-console
fi
args=("$@")
if [[ " ${args[*]} " != *" --source "* && " ${args[*]} " != *" --source="* ]] && pgrep -f realsense2_camera_node >/dev/null; then
    echo "camera: the drone console's realsense2_camera node owns the RealSense; reading its ROS topics (--source ros)"
    args+=(--source ros)
fi
all=" ${args[*]} "
mkdir -p "$here/logs"
if [[ "$all" == *" --no-vlm "* || "$all" == *" --oracle "* ]]; then
    :                                            # no model server needed
elif [[ "$all" == *"vlm.backend=molmo"* ]]; then
    # Molmo2 only when asked for. Never beside the 27B: the two do not fit in this Jetson's 30 GB.
    if ! systemctl --user is-active --quiet molmo-vllm; then
        echo "starting the Molmo2 server (about 2 min until ready)"
        bash "$here/scripts/molmo_vllm.sh" || true
    fi
else
    # The model server (Qwen on llama.cpp, port 8082): started here if nothing answers there, and left running by
    # stop_agentic_nav.sh (it takes a minute to load). AGENTIC_NAV_MODEL=9b for the smaller model, =none to skip this
    # (Molmo2, or no model). A server that already answers on 8082 is used as it is.
    model="${AGENTIC_NAV_MODEL:-27b}"
    if [[ "$model" != "none" ]]; then
        if curl -s -m 2 http://127.0.0.1:8082/health 2>/dev/null | grep -q ok; then
            echo "model server already on 8082: $(curl -s -m 2 http://127.0.0.1:8082/v1/models | grep -o '"id":"[^"]*"' | head -n 1)"
        else
            unit="qwen-llamacpp-$model"
            systemctl --user reset-failed "$unit" 2>/dev/null || true
            echo -n "starting the model server ($unit) "
            systemd-run --user --quiet --unit "$unit" --collect --working-directory="$here" \
                --property=StandardOutput=append:"$here/logs/$unit.log" --property=StandardError=append:"$here/logs/$unit.log" \
                bash "$here/scripts/qwen_server.sh" "$model" || { echo; echo "could not start $unit"; exit 1; }
            up=0
            for _ in $(seq 1 60); do
                if curl -s -m 2 http://127.0.0.1:8082/health 2>/dev/null | grep -q ok; then up=1; break; fi
                systemctl --user is-active --quiet "$unit" || break
                echo -n "."; sleep 3
            done
            echo
            [[ $up == 1 ]] || { echo "the model server did not come up; last lines of $here/logs/$unit.log:"; tail -n 12 "$here/logs/$unit.log"; exit 1; }
        fi
    fi
fi
ros_env=()
if [[ "$all" == *" mavros "* || "$all" == *" --link=mavros "* || "$all" == *" spine "* || "$all" == *" --link=spine "* || "$all" == *" --source ros "* || "$all" == *" --source=ros "* \
      || "$all" == *" --lidar "* ]]; then   # rclpy: MAVROS / ROS camera / LiDAR
    ros_env=(PYTHONPATH=/opt/ros/humble/lib/python3.10/site-packages:/opt/ros/humble/local/lib/python3.10/dist-packages
             LD_LIBRARY_PATH=/opt/ros/humble/lib AMENT_PREFIX_PATH=/opt/ros/humble
             ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-0}")
    # the service does not inherit this shell's environment: pass the ROS 2 network settings through
    for v in ROS_LOCALHOST_ONLY RMW_IMPLEMENTATION FASTRTPS_DEFAULT_PROFILES_FILE FASTDDS_DEFAULT_PROFILES_FILE \
             CYCLONEDDS_URI ROS_DISCOVERY_SERVER ROS_AUTOMATIC_DISCOVERY_RANGE; do
        [[ -n "${!v:-}" ]] && ros_env+=("$v=${!v}")
    done
    if [[ "$all" == *" --live "* && "${AGENTIC_NAV_ALLOW_LIVE:-}" == "1" ]]; then
        ros_env+=(AGENTIC_NAV_ALLOW_LIVE=1)        # only an explicit --live AND the variable set in this shell
    fi
fi
mkdir -p "$here/logs"
log="$here/logs/agentic-nav.log"
offset=$(( $(stat -c %s "$log" 2>/dev/null || echo 0) + 1 ))   # only look at what this run writes
systemd-run --user --unit "$unit" --collect --property=StandardOutput=append:"$log" \
    --property=StandardError=append:"$log" --working-directory="$here" \
    env -u AGENTIC_NAV_ALLOW_LIVE "${ros_env[@]}" OPENBLAS_NUM_THREADS=1 YOLO_CONFIG_DIR="$here/models/.ultralytics" YOLO_AUTOINSTALL=False \
    "$here/venv/bin/python" "$here/scripts/run_nav.py" "${args[@]}"
# Humble cannot decode the ros_discovery_info of the drone console's Jazzy nodes (rmw_dds_common Gid is 24 bytes
# in Humble, 16 in Jazzy) and prints this for each one; it is harmless, so it is left out of what is shown here.
noise='sequence size exceeds remaining buffer'
shown=0
for _ in $(seq 1 300); do                      # up to 5 min: --camera-wait (flight_test.sh: 180 s) + model loading
    run_log=$(tail -c +"$offset" "$log" 2>/dev/null || true)
    cam=$(grep -a '^camera: ' <<<"$run_log" || true)
    n=$(grep -c . <<<"$cam" || true)
    if (( n > shown )); then
        tail -n +"$((shown + 1))" <<<"$cam"; shown=$n
    fi
    if grep -aq "agentic_nav ready" <<<"$run_log"; then
        sleep 0.5
        tail -c +"$offset" "$log" | grep -aE "agentic_nav ready|console from another machine"; exit 0
    fi
    if ! systemctl --user is-active --quiet "$unit"; then
        echo "agentic-nav exited; its log (without the harmless '$noise' lines):"
        tail -c +"$offset" "$log" | grep -av "$noise" | tail -n 25; exit 1
    fi
    sleep 1
done
echo "still starting; follow logs/agentic-nav.log"
