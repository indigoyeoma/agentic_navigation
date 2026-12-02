#!/usr/bin/env python3
"""Compile and run the goal-token and committed-trajectory lock harness against a built SUPER tree."""
import argparse
from pathlib import Path
import shlex
import subprocess
import tempfile

parser = argparse.ArgumentParser()
parser.add_argument('--super-source', type=Path, required=True)
args = parser.parse_args()
root = args.super_source.resolve(strict=True)
flags = (root / 'build/super_planner/CMakeFiles/super.dir/flags.make').read_text().splitlines()
includes = shlex.split(next(x.split('=', 1)[1] for x in flags if x.startswith('CXX_INCLUDES')))
source = Path(__file__).with_suffix('.cpp')
with tempfile.TemporaryDirectory(prefix='track-fly-goal-commit-test-') as directory:
    binary = str(Path(directory) / 'test')
    cmd = ['g++', '-std=c++17', '-O0', '-ffunction-sections', '-fdata-sections',
           '-Wl,--gc-sections', '-pthread', '-DUSE_ROS2', '-DFMT_HEADER_ONLY',
           '-DORIGIN_AT_CORNER', '-DROOT_DIR="/tmp/"', *includes, str(source), '-o', binary]
    subprocess.run(cmd, check=True)
    subprocess.run([binary], check=True)
