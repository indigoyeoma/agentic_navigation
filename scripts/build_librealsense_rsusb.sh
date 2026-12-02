#!/usr/bin/env bash
# Builds librealsense 2.56.5 with the userspace USB backend (RSUSB) and its Python bindings, the way the
# RealSense on this Jetson is used (JetPack's kernel lacks the RealSense UVC patches, so RSUSB is used).
#
#   bash tools/build_librealsense_rsusb.sh          (~20-30 min on an AGX Orin; safe to re-run)
#
# Installs to ~/opt/librealsense-rsusb (override: RS_PREFIX=...) and puts the Python package in
# $RS_PREFIX/python/pyrealsense2, which every setup_env.sh in this repo copies into its venv.
# Afterwards, once, for USB permissions:  sudo bash ~/src/librealsense/scripts/setup_udev_rules.sh
set -euo pipefail
version=v2.56.5
src=${RS_SRC:-$HOME/src/librealsense}
prefix=${RS_PREFIX:-$HOME/opt/librealsense-rsusb}
jobs=${RS_JOBS:-6}

if [[ ! -d "$src/.git" ]]; then
    git clone --branch "$version" --depth 1 https://github.com/IntelRealSense/librealsense.git "$src"
fi
git -C "$src" describe --tags | grep -qx "$version" || echo "WARNING: $src is not at $version" >&2
cmake -S "$src" -B "$src/build" \
    -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$prefix" \
    -DFORCE_RSUSB_BACKEND=ON -DBUILD_PYTHON_BINDINGS=ON -DPYTHON_EXECUTABLE=/usr/bin/python3 \
    -DBUILD_SHARED_LIBS=ON -DBUILD_WITH_CUDA=ON -DBUILD_TOOLS=ON \
    -DBUILD_EXAMPLES=OFF -DBUILD_GRAPHICAL_EXAMPLES=OFF -DBUILD_UNIT_TESTS=OFF -DCHECK_FOR_UPDATES=OFF
cmake --build "$src/build" -j"$jobs"
cmake --install "$src/build"

py="$prefix/python/pyrealsense2"
mkdir -p "$py"
cp -a "$src"/build/Release/pyrealsense2*.so* "$src"/build/Release/pyrsutils*.so* "$py/"
cp "$src/wrappers/python/pyrealsense2/__init__.py" "$py/"
PYTHONPATH="$prefix/python" /usr/bin/python3 -c 'import pyrealsense2 as rs; print("pyrealsense2 OK:", rs.__file__)'
echo "done: $prefix  (USB permissions, once: sudo bash $src/scripts/setup_udev_rules.sh)"
