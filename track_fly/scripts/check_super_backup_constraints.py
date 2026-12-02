#!/usr/bin/env python3
"""Compile a native constraint regression against an independently built SUPER.

The test temporarily exposes one private static method in a copied header; it
never changes the checkout or the linked implementation.
"""
import argparse
from pathlib import Path
import shlex
import subprocess
import tempfile

parser = argparse.ArgumentParser()
parser.add_argument('--super-source', type=Path, required=True)
args = parser.parse_args()
root = args.super_source.resolve(strict=True)
build = root / 'build/super_planner'
flags = (build / 'CMakeFiles/super.dir/flags.make').read_text().splitlines()
includes = shlex.split(next(x.split('=', 1)[1] for x in flags if x.startswith('CXX_INCLUDES')))
link = shlex.split((build / 'CMakeFiles/fsm_node.dir/link.txt').read_text())
output_index = link.index('-o')
link_libraries = link[output_index+2:]
source_header = root / 'super_planner/include/traj_opt/backup_traj_optimizer_s4.h'
source = Path(__file__).with_suffix('.cpp')
with tempfile.TemporaryDirectory(prefix='track-fly-backup-constraint-test-') as directory:
    folder = Path(directory)
    overlay = folder / 'include/traj_opt'
    overlay.mkdir(parents=True)
    header = source_header.read_text()
    if 'static void constraintsFunctional(' not in header or 'bool processCorridor();' not in header:
        raise RuntimeError('unexpected SUPER header')
    header = header.replace('        static void constraintsFunctional(',
                            '    public:\n        static void constraintsFunctional(', 1)
    header = header.replace('        bool processCorridor();', '    private:\n        bool processCorridor();', 1)
    (overlay / 'backup_traj_optimizer_s4.h').write_text(header)
    obj, binary = folder / 'test.o', folder / 'test'
    subprocess.run(['g++', '-std=c++17', '-O0', '-DUSE_ROS2', '-DFMT_HEADER_ONLY',
                    '-DORIGIN_AT_CORNER', '-DROOT_DIR="/tmp/"', '-I'+str(folder/'include'),
                    *includes, '-c', str(source), '-o', str(obj)], check=True, cwd=build)
    subprocess.run(['g++', str(obj), '-o', str(binary), *link_libraries], check=True, cwd=build)
    subprocess.run([str(binary)], check=True, cwd=build)
