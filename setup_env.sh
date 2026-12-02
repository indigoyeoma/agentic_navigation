#!/usr/bin/env bash
# Creates agentic_nav/venv: the Python environment for the hybrid VLM + classical navigation stack.
#
#   bash setup_env.sh            (~1.5 GB download the first time, ~5 min; safe to re-run)
#
# Contents and why:
#   torch 2.8.0 / torchvision 0.23.0   Jetson builds (sm_87, CUDA 12.6) from NVIDIA's Jetson AI Lab
#                                      index, installed --no-deps and pinned so pip can never swap in
#                                      PyPI's generic aarch64 wheels (no Orin GPU support). Same build
#                                      as ../venv, which already runs next to TensorRT 10.3 here.
#   tensorrt 10.3 (JetPack)            linked from the system dist-packages (not on PyPI for JetPack 6)
#   pyrealsense2 2.56.5                the local RSUSB build used by the rest of drone_vla (copied)
#   ultralytics                        YOLO weights download + TensorRT export + ByteTrack
#   numba                              compiled A* / ray casting (measured faster: see README)
#   pymavlink                          ArduPilot SITL link;  empy/pexpect/future: ArduPilot SITL build
# numpy stays < 2: the JetPack TensorRT and pyrealsense2 bindings in use here were built against 1.x.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
venv="$here/venv"
jetson_index="https://pypi.jetson-ai-lab.io/jp6/cu126/+simple"

if [[ "$(uname -m)" != aarch64 ]] || ! grep -q 'R36 ' /etc/nv_tegra_release 2>/dev/null; then
    echo "This setup targets Jetson Orin with JetPack 6 (aarch64, L4T R36)." >&2
    exit 1
fi
echo "== $(date '+%F %T') venv: $venv"
[[ -x "$venv/bin/python" ]] || /usr/bin/python3 -m venv "$venv"
pip=(env -u PYTHONPATH "$venv/bin/python" -m pip --disable-pip-version-check)
"${pip[@]}" install -q --upgrade "pip<26" wheel "setuptools<80"

"${pip[@]}" install --no-deps --index-url "$jetson_index" torch==2.8.0 torchvision==0.23.0
cat > "$here/constraints.txt" <<'EOF'
torch==2.8.0
torchvision==0.23.0
numpy<2
EOF
"${pip[@]}" install -c "$here/constraints.txt" -r "$here/requirements.txt"
# onnxruntime-gpu for Jetson (used only to compare runtimes in scripts/bench_detector.py)
"${pip[@]}" install --no-deps --index-url "$jetson_index" onnxruntime-gpu==1.23.0

site=$(env -u PYTHONPATH "$venv/bin/python" -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')
for pkg in tensorrt tensorrt-10.3.0.dist-info tensorrt_lean tensorrt_dispatch; do
    [[ -e "/usr/lib/python3.10/dist-packages/$pkg" && ! -e "$site/$pkg" ]] && \
        ln -s "/usr/lib/python3.10/dist-packages/$pkg" "$site/$pkg"
done
if [[ ! -e "$site/pyrealsense2" ]]; then
    # the RSUSB build (an external build output): ../venv's copy on the original Jetson, else
    # scripts/build_librealsense_rsusb.sh's output (~/opt/librealsense-rsusb, or PYREALSENSE2_DIR)
    rs_py="$here/../venv/lib/python3.10/site-packages/pyrealsense2"
    [[ -d "$rs_py" ]] || rs_py=${PYREALSENSE2_DIR:-$HOME/opt/librealsense-rsusb/python/pyrealsense2}
    [[ -d "$rs_py" ]] || { echo "pyrealsense2 missing: run  bash $here/scripts/build_librealsense_rsusb.sh  first" >&2; exit 1; }
    cp -a "$rs_py" "$site/"
fi
# Ultralytics: no telemetry, no automatic pip installs at runtime, weights kept in ./models.
env -u PYTHONPATH YOLO_CONFIG_DIR="$here/models/.ultralytics" HN_MODELS="$here/models" "$venv/bin/python" - <<'EOF'
import os
from ultralytics import settings
settings.update({"sync": False, "weights_dir": os.environ["HN_MODELS"]})
EOF

env -u PYTHONPATH "$venv/bin/python" - <<'EOF'
import cv2, numba, numpy, pymavlink, pyrealsense2, tensorrt, torch, torchvision, ultralytics
assert torch.cuda.is_available(), "torch cannot see the Orin GPU"
assert "sm_87" in torch.cuda.get_arch_list(), torch.cuda.get_arch_list()
print(f"torch {torch.__version__} (CUDA {torch.version.cuda}, {torch.cuda.get_device_name(0)}), "
      f"torchvision {torchvision.__version__}, TensorRT {tensorrt.__version__}, ultralytics {ultralytics.__version__}, "
      f"numba {numba.__version__}, numpy {numpy.__version__}, cv2 {cv2.__version__}, pyrealsense2 OK, pymavlink OK")
EOF
"${pip[@]}" freeze > "$here/requirements.lock.txt"
echo "== $(date '+%F %T') done (exact versions in requirements.lock.txt)"
