#!/usr/bin/env bash
# The whole LiDAR path on loopback, no hardware: mid360_emulator.py -> mid360_driver (passive) -> Livox adapter
# -> adapter_probe.py, for each variant, with the CPU the driver + adapter process(es) use.
#
#   scripts/native_drivers/run_adapter_loopback.sh [out_dir] [duration_s] [variants...]
#   variants: native:cuda native:cpu native:auto python        (default: all four)
#
# ROS domain 88, localhost only: nothing reaches the lab console's graph (domain 0) or a real sensor.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
out="${1:-$HOME/track_fly_ws/bench/$(date +%F)-native-adapter/loopback}"
duration="${2:-15}"
shift $(( $# > 2 ? 2 : $# )) || true
variants=("$@")
[ ${#variants[@]} -eq 0 ] && variants=(native:cuda native:cpu native:auto python)
mkdir -p "$out"
set +u
source /opt/ros/humble/setup.bash
source "$HOME/track_fly_ws/native/install/setup.bash"
set -u
export ROS_DOMAIN_ID=88 ROS_LOCALHOST_ONLY=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export FASTRTPS_DEFAULT_PROFILES_FILE="$HOME/track_fly_ws/native/install/track_fly/share/track_fly/config/fastdds_local_large.xml"

ticks() {   # CPU ticks of the processes below a PID, the PID included
  local total=0 p
  for p in $1 $(pgrep -P "$1" || true); do
    for q in $p $(pgrep -P "$p" || true); do total=$((total + $(awk '{print $14+$15}' "/proc/$q/stat" 2>/dev/null || echo 0))); done
  done
  echo $total
}

for variant in "${variants[@]}"; do
  adapter=${variant%%:*}; backend=${variant#*:}; [ "$backend" = "$variant" ] && backend=cpu
  name=${variant/:/_}
  echo "== $variant"
  ros2 launch "$here/adapter_loopback.launch.py" adapter:="$adapter" backend:="$backend" > "$out/$name.launch.log" 2>&1 &
  launcher=$!
  sleep 4
  python3 "$here/adapter_probe.py" --duration-s $((duration + 3)) --out "$out/$name.json" &
  probe=$!
  sleep 1
  before=$(ticks "$launcher"); t0=$(date +%s.%N)
  python3 "$here/mid360_emulator.py" --duration-s "$duration" --truth "$out/$name.truth.json" > /dev/null
  after=$(ticks "$launcher"); t1=$(date +%s.%N)
  wait "$probe" || true
  # Background jobs ignore SIGINT here: stop the launch and its nodes with SIGTERM, by PID.
  for p in $(pgrep -P "$launcher" || true) "$launcher"; do kill -TERM "$p" 2>/dev/null || true; done
  for _ in 1 2 3 4 5 6 7 8 9 10; do kill -0 "$launcher" 2>/dev/null || break; sleep 0.5; done
  kill -KILL "$launcher" 2>/dev/null || true
  wait "$launcher" 2>/dev/null || true
  python3 - "$out/$name.json" "$before" "$after" "$t0" "$t1" <<'PY'
import json, os, sys
path, before, after, t0, t1 = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]), float(sys.argv[4]), float(sys.argv[5])
r = json.load(open(path))
r['cpu_percent_of_one_core'] = 100.*(after-before)/os.sysconf('SC_CLK_TCK')/(t1-t0)
json.dump(r, open(path, 'w'), indent=1)
s = r['status'] or {}
print(f"   clouds {r['clouds']} at {r['rate_hz']:.2f} Hz, {r['points_p50']} points, stamp age p50 "
      f"{r['stamp_age_ms_p50']} ms, ground msgs {r['grounds']}; driver+adapter CPU {r['cpu_percent_of_one_core']:.1f} %")
print(f"   adapter: {s.get('implementation', 'python')} backend {s.get('backend')} device {s.get('device')} "
      f"processing p50 {s.get('processing_ms_p50', s.get('processing_ms'))} ms, deskew {s.get('deskew')} "
      f"deskewed {s.get('deskewed')} fallbacks {s.get('deskew_fallbacks')} dropped {s.get('dropped_no_pose')} "
      f"rejected {s.get('rejected')} {s.get('last_rejection') or ''}")
PY
done
