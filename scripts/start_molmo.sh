#!/usr/bin/env bash
# Start the Molmo2 model server (vLLM, port 8092) and wait until it answers; retry if it fails.
# Right after a boot vLLM's start-up memory check can fail ("No available memory for the cache blocks": memory
# other programs take while they start is counted against it); a retry a minute later works (2026-11-05, twice).
#   bash scripts/start_molmo.sh        (flight_test.sh runs it first)
set -uo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
url=http://127.0.0.1:8092/v1/models
mt="${MOLMO_DIR:-}"
for d in "$here/../Molmo_testing" "$here/../backup/Molmo_testing"; do [[ -z "$mt" && -d "$d/server" ]] && mt=$d; done
log="${mt:-$here}/logs/molmo-vllm.log"
for attempt in 1 2 3; do
    if curl -sf -m 3 "$url" >/dev/null; then echo "Molmo2 server ready"; exit 0; fi
    if ! systemctl --user is-active --quiet molmo-vllm; then
        echo "starting the Molmo2 server (attempt $attempt of 3, ~2 min)"
        bash "$here/scripts/molmo_vllm.sh" >/dev/null 2>&1          # the model server only: no Molmo console,
        sleep 2                                                     # which would open the RealSense
    else
        echo "the Molmo2 server is starting; waiting"
    fi
    for _ in $(seq 1 72); do
        if curl -sf -m 3 "$url" >/dev/null; then echo "Molmo2 server ready"; exit 0; fi
        systemctl --user is-active --quiet molmo-vllm || break
        sleep 5
    done
    echo "the Molmo2 server did not start: $(grep -hE 'ValueError|RuntimeError|NvMapMem' "$log" 2>/dev/null | tail -n 1 | cut -c1-160)"
    [[ $attempt -lt 3 ]] && { echo "retrying in 30 s"; sleep 30; }
done
echo "Molmo2 is not running: missions that need it (go to object, survey) will refuse; waypoints still work" >&2
exit 1
