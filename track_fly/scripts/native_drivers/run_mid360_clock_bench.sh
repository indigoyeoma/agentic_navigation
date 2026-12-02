#!/usr/bin/env bash
# Stamp accuracy of the native MID-360 driver against an exact truth, on loopback, no hardware.
#
#   scripts/native_drivers/run_mid360_clock_bench.sh [out_dir] [duration_s] [clock policies...]
#
# For each clock policy (default: auto arrival) it starts mid360_driver in passive mode on 127.0.0.1,
# the scorer, and the emulator with the same seed, then writes <out_dir>/<policy>.json. `arrival` is
# livox_ros_driver2's method (host time of reception; here even the kernel's receive time, which is
# better than the console driver's callback time). Runs on ROS domain 87, localhost only: nothing
# reaches the lab console's graph (domain 0) or a real sensor.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
out="${1:-$HOME/track_fly_ws/bench/$(date +%F)-native-drivers/mid360_clock}"
duration="${2:-30}"
shift $(( $# > 2 ? 2 : $# )) || true
policies=("$@")
[ ${#policies[@]} -eq 0 ] && policies=(auto arrival)
mkdir -p "$out"

set +u
source /opt/ros/humble/setup.bash
source "$HOME/track_fly_ws/native/install/setup.bash"
set -u
export ROS_DOMAIN_ID=87 ROS_LOCALHOST_ONLY=1 OPENBLAS_NUM_THREADS=1
export FASTRTPS_DEFAULT_PROFILES_FILE="$HOME/track_fly_ws/native/install/track_fly/share/track_fly/config/fastdds_local_large.xml"

cpu_ticks() { awk '{print $14+$15}' "/proc/$1/stat" 2>/dev/null || echo 0; }

for policy in "${policies[@]}"; do
  echo "== clock:=$policy"
  ros2 run track_fly_drivers mid360_driver --ros-args -p mode:=passive -p host_ip:=127.0.0.1 \
      -p point_port:=57301 -p imu_port:=57401 -p clock:="$policy" > "$out/$policy.driver.log" 2>&1 &
  launcher=$!
  sleep 2
  driver=$(pgrep -P "$launcher" -f mid360_driver | head -1 || true)
  [ -z "$driver" ] && driver=$launcher
  rm -f "$out/$policy.truth.json"
  python3 "$here/score_mid360_stamps.py" --truth "$out/$policy.truth.json" --duration-s $((duration + 4)) \
      --out "$out/$policy.json" > /dev/null 2> "$out/$policy.score.log" &
  scorer=$!
  sleep 1
  before=$(cpu_ticks "$driver"); t0=$(date +%s.%N)
  python3 "$here/mid360_emulator.py" --duration-s "$duration" --truth "$out/$policy.truth.json" \
      > "$out/$policy.emulator.json"
  after=$(cpu_ticks "$driver"); t1=$(date +%s.%N)
  wait "$scorer" || true
  kill -INT "$driver" 2>/dev/null || true
  wait "$launcher" 2>/dev/null || true
  python3 - "$out/$policy.json" "$before" "$after" "$t0" "$t1" <<'EOF'
import json, os, sys
path, before, after, t0, t1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
r = json.load(open(path))
r['driver_cpu_percent_of_one_core'] = 100. * (after - before) / os.sysconf('SC_CLK_TCK') / (t1 - t0)
json.dump(r, open(path, 'w'), indent=1)
h, i = r['cloud_header_minus_truth_ms'], r['imu_minus_truth_ms']
print(f"   clouds {r['clouds']} imu {r['imu']} contract failures {r['contract_failures']} "
      f"cpu {r['driver_cpu_percent_of_one_core']:.1f} %")
for name, s in (('cloud stamp', h), ('IMU stamp', i)):
    if s:
        print(f"   {name} - truth [ms]: p1 {s['p1']:.3f}  p50 {s['p50']:.3f}  p95 {s['p95']:.3f}  "
              f"p99 {s['p99']:.3f}  max {s['max']:.3f}")
EOF
done
echo "results in $out"
