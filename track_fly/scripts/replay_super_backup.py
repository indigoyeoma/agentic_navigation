#!/usr/bin/env python3
"""Compile and replay one captured backup problem against a built SUPER tree.

Run within a private ROS domain. This uses no simulator, vehicle or map input.
The captured problem and original run config are explicit required arguments.
"""
import argparse
from pathlib import Path
import shlex
import subprocess
import tempfile

parser = argparse.ArgumentParser()
parser.add_argument('--super-source', type=Path, required=True)
parser.add_argument('--capture', type=Path, required=True)
parser.add_argument('--config', type=Path, required=True)
args = parser.parse_args()
root = args.super_source.resolve(strict=True)
build = root / 'build/super_planner'
flags = (build / 'CMakeFiles/super.dir/flags.make').read_text().splitlines()
includes = shlex.split(next(x.split('=', 1)[1] for x in flags if x.startswith('CXX_INCLUDES')))
link = shlex.split((build / 'CMakeFiles/fsm_node.dir/link.txt').read_text())
output_index = link.index('-o')
source = Path(__file__).with_suffix('.cpp')
with tempfile.TemporaryDirectory(prefix='track-fly-backup-replay-') as directory:
    obj, binary = Path(directory)/'replay.o', Path(directory)/'replay'
    subprocess.run(['g++', '-std=c++17', '-O0', '-DUSE_ROS2', '-DFMT_HEADER_ONLY',
                    '-DORIGIN_AT_CORNER', '-DROOT_DIR="/tmp/"', *includes,
                    '-c', str(source), '-o', str(obj)], check=True, cwd=build)
    subprocess.run(['g++', str(obj), '-o', str(binary), *link[output_index+2:]], check=True, cwd=build)
    subprocess.run([str(binary), str(args.capture.resolve(strict=True)),
                    str(args.config.resolve(strict=True))], check=True, cwd=build)
