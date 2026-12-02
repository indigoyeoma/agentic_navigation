#!/usr/bin/env bash
# The parts of the agentic_nav setup that need root. Run it yourself in a terminal:
#
#   sudo bash sudo_setup.sh              # ROS 2 MAVROS message/runtime packages (needed for the drone link)
#   sudo bash sudo_setup.sh --maxn       # ... and switch the Jetson to MAXN power mode (see below)
#   sudo bash sudo_setup.sh --clocks     # ... and pin CPU/GPU/EMC clocks at the mode's maximum (jetson_clocks)
#   sudo bash sudo_setup.sh --udp-buffers  # ... and allow 128 MB UDP socket buffers, persistently (see 4.)
#
# 1. ros-humble-mavros-msgs: lets agentic_nav read /mavros/state (connected / armed / mode) from the
#    drone's NUC. Without it the Jetson still gets poses, but the live-command gate stays closed
#    because it cannot see whether the pilot armed the drone and selected GUIDED.
#    ros-humble-mavros (+ extras, GeographicLib datasets): a local MAVROS, used to test the exact
#    MAVROS path against ArduPilot SITL on this Jetson (the drone itself runs MAVROS on its NUC).
# 2. --maxn: nvpmodel MAXN (GPU 1.3 GHz instead of 816 MHz in MODE_50W, all CPU cores at full clock).
#    Faster Molmo2/YOLO, but more power and heat: check the drone's power budget and cooling first.
#    Reversible any time with: sudo nvpmodel -m 3   (MODE_50W). Both modes keep all 12 CPU cores
#    online, so switching does not need a reboot.
# 3. --clocks: jetson_clocks pins the clocks at the current mode's maximum. The GPU governor
#    (nvhost_podgov) otherwise lowers the GPU clock when the load is light; measured here, a YOLO26s
#    frame takes 5.6 ms at 816 MHz but 13.6 ms at the 306-408 MHz the governor picks for the stack's
#    30 Hz load (MODE_50W). Costs idle power; undo with  sudo jetson_clocks --restore  (the script stores the old state) or a reboot.
# 4. --udp-buffers: net.core.rmem_max / wmem_max = 128 MB, kept across reboots (/etc/sysctl.d/60-udp-buffers.conf).
#    ROS 2 images between the drone console's container (UDP-only Fast DDS) and other programs are fragmented
#    UDP; with the default 208 KB limit most raw frames are lost. The console's own Fast DDS profile asks for
#    64 MB and notes this host used to allow 128 MB; after the 2026-11-05 reboot the limit was back at 208 KB.
#    agentic_nav reads the camera compressed (camera.ros_transport) and works either way.
set -euo pipefail
if [[ $EUID -ne 0 ]]; then
    echo "run with sudo: sudo bash $0 $*" >&2
    exit 1
fi
apt-get update
apt-get install -y ros-humble-mavros-msgs ros-humble-mavros ros-humble-mavros-extras
if [[ -x /opt/ros/humble/lib/mavros/install_geographiclib_datasets.sh ]]; then
    /opt/ros/humble/lib/mavros/install_geographiclib_datasets.sh
fi
for arg in "$@"; do
    case "$arg" in
        --maxn) nvpmodel -m 0; nvpmodel -q ;;
        --clocks) jetson_clocks --store; jetson_clocks; jetson_clocks --show | head -n 20 ;;   # undo: sudo jetson_clocks --restore
        --udp-buffers)
            printf 'net.core.rmem_max = 134217728\nnet.core.wmem_max = 134217728\n' > /etc/sysctl.d/60-udp-buffers.conf
            sysctl -p /etc/sysctl.d/60-udp-buffers.conf ;;
        *) echo "unknown option $arg" >&2; exit 2 ;;
    esac
done
echo "done. Check with:  source /opt/ros/humble/setup.bash && ros2 interface show mavros_msgs/msg/State"
