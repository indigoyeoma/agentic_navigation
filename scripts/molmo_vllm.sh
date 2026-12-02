#!/usr/bin/env bash
# Start ONLY the Molmo2 model server (vLLM, user unit molmo-vllm, 127.0.0.1:8092) and return at once (the model
# takes ~2 min to load; scripts/start_molmo.sh waits for it).
#   bash scripts/molmo_vllm.sh [Molmo2-ER]
# The Molmo2 server (its vLLM venv, weights and serve script) is an external prerequisite: MOLMO_DIR names the
# Molmo_testing folder; without it ../Molmo_testing, then ../backup/Molmo_testing are used.
# Same unit, command and log as Molmo_testing/server/start_molmo_server.sh, without that script's second
# service, the Molmo camera console (molmo-console): it opens the RealSense as soon as it starts, through the same
# userspace USB backend (librealsense RSUSB) the drone console's realsense2_camera node streams the camera with.
# agentic_nav never needs it. MOLMO_QUANT / MOLMO_GPU_UTIL / MOLMO_EAGER / MOLMO_PORT are passed on, as there.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
mt="${MOLMO_DIR:-}"
if [[ -z "$mt" ]]; then
    for d in "$here/../Molmo_testing" "$here/../backup/Molmo_testing"; do [[ -d "$d/server" ]] && { mt=$d; break; }; done
fi
[[ -n "$mt" ]] || { echo "the Molmo2 server is not found: set MOLMO_DIR (README, External prerequisites)" >&2; exit 1; }
mt=$(cd -- "$mt" && pwd)
model=${1:-Molmo2-ER}
systemctl --user stop molmo-vllm.service 2>/dev/null || true
systemctl --user reset-failed molmo-vllm.service 2>/dev/null || true
envs=()
for v in MOLMO_QUANT MOLMO_GPU_UTIL MOLMO_EAGER MOLMO_PORT; do
    [[ -n "${!v:-}" ]] && envs+=("--setenv=$v=${!v}")
done
mkdir -p "$mt/logs"
echo "== $(date '+%F %T') start ($model, agentic_nav/scripts/molmo_vllm.sh)" >> "$mt/logs/molmo-vllm.log"
systemd-run --user --unit=molmo-vllm --working-directory="$mt" "${envs[@]}" \
    --property=StandardOutput=append:"$mt/logs/molmo-vllm.log" --property=StandardError=append:"$mt/logs/molmo-vllm.log" \
    /usr/bin/env -u PYTHONPATH /bin/bash "$mt/server/serve_molmo_vllm.sh" "$model"
