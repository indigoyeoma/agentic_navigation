#!/usr/bin/env bash
# The model server for agentic_nav: Qwen on llama.cpp, port 8082. The llama.cpp build and the GGUF model files are
# external prerequisites (about 90 GB, not part of this project): QWEN_DIR names the folder that holds llama.cpp/ and
# gguf/; without it ../qwen_test, then ../backup/qwen_test (this Jetson's layout since 24 November) are used.
#
#   bash scripts/qwen_server.sh            # Qwen3.8-27B (Q4_K_M), about 20 GB
#   bash scripts/qwen_server.sh 9b         # Qwen3.5-9B, about 7 GB
#
# The same server as qwen_test/serve_llamacpp.sh, with two differences that matter beside the navigation stack
# on a 30 GB Jetson:
#   --cache-ram 0         llama.cpp keeps finished prompts in RAM, up to 8 GB by default. With the 27B that is
#                         28 GB for the server alone: on 24 November 2026 the kernel killed it (out of memory) in
#                         the sixth step of an instruction. Every request here has a new image, so nothing in that
#                         cache is ever used again.
#   --ctx-checkpoints 0   the same kind of memory, per slot.
# Fully local (--offline). One request at a time (--parallel 1): the agent's requests are sequential.
#
# Overrides (environment; unset = the settings above, unchanged):
#   QWEN_CTX=8192         context size in tokens (default 4096). The pilot mission (agentic_nav/pilot.py) fits in
#                         4096; more context costs GPU memory for the KV cache.
#   QWEN_REASONING=on     llama.cpp's reasoning (the model's own <think> block; default off). Off is what every
#                         mission here was measured with; the pilot writes its thought in the reply instead.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
qt="${QWEN_DIR:-}"
if [[ -z "$qt" ]]; then
    for d in "$here/../qwen_test" "$here/../backup/qwen_test"; do [[ -d "$d/gguf" ]] && { qt=$d; break; }; done
fi
[[ -n "$qt" ]] || { echo "the Qwen model files are not found: set QWEN_DIR (README, External prerequisites)" >&2; exit 1; }
server="$qt/llama.cpp/build/bin/llama-server"
case "${1:-27b}" in
    27b) model="$qt/gguf/Qwen3.8-27B-Q4_K_M.gguf"; projector="$qt/gguf/mmproj-Qwen3.8-27B-BF16.gguf"; alias=qwen3.8-27b ;;
    9b)  model="$qt/gguf/qwen3.5-9b-Q4_K_M.gguf"; projector="$qt/gguf/mmproj-qwen3.5-9b-BF16.gguf"; alias=qwen3.5-9b ;;
    *)   echo "Usage: bash scripts/qwen_server.sh [27b|9b]" >&2; exit 2 ;;
esac
[[ -x "$server" ]] || { echo "llama-server is missing in $qt (its setup_llamacpp.sh builds it)." >&2; exit 1; }
[[ -f "$model" && -f "$projector" ]] || { echo "Model or projector missing in $qt/gguf (see its README.md)." >&2; exit 1; }
# The build's RUNPATH names the folder it was built in (../qwen_test, moved to ../backup/qwen_test on 24 November):
# its shared libraries are found next to the binary instead (found 1 December 2026: the server did not start).
export LD_LIBRARY_PATH="$(dirname -- "$server")${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
echo "Starting $alias on 127.0.0.1:${QWEN_PORT:-8082} (no prompt cache in RAM)."
exec "$server" --offline --host 127.0.0.1 --port "${QWEN_PORT:-8082}" \
    --model "$model" --mmproj "$projector" --alias "$alias" \
    --n-gpu-layers 99 --ctx-size "${QWEN_CTX:-4096}" --parallel 1 --batch-size 512 --ubatch-size 256 \
    --flash-attn auto --jinja --reasoning "${QWEN_REASONING:-off}" --cache-ram 0 --ctx-checkpoints 0
