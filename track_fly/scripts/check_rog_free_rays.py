#!/usr/bin/env python3
"""Compile/run synthetic ROS+ROG free-only-ray regression against a built checkout."""
import argparse
from pathlib import Path
import shlex
import subprocess
import tempfile

import yaml

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--super-source', type=Path, required=True)
parser.add_argument('--link-reference', type=Path,
                    help='optional built compatible SUPER checkout providing its linker dependencies')
args = parser.parse_args()
root = args.super_source.resolve(strict=True)
reference = args.link_reference.resolve(strict=True) if args.link_reference else root
flags = (root / 'build/rog_map/CMakeFiles/rog_map.dir/flags.make').read_text().splitlines()
includes = shlex.split(next(x.split('=', 1)[1] for x in flags if x.startswith('CXX_INCLUDES')))
link_dir = reference / 'build/super_planner'
link = shlex.split((link_dir / 'CMakeFiles/fsm_node.dir/link.txt').read_text())
link_libraries = link[link.index('-o')+2:]
replaced = False
for i, value in enumerate(link_libraries):
    if value.endswith('/librog_map.a'):
        link_libraries[i] = str(root / 'install/rog_map/lib/librog_map.a')
        replaced = True
if not replaced:
    raise RuntimeError('reference executable does not link the expected ROG static library')
source = Path(__file__).resolve().parents[1] / 'tests/rog_free_ray_integration.cpp'
config = yaml.safe_load((root / 'super_planner/config/click_smooth_ros2.yaml').read_text())
rog = config['rog_map']
rog['resolution'] = .2
rog['inflation_resolution'] = .2
rog['inflation_step'] = 1
rog['fix_map_origin'] = [0., 0., 1.5]
rog['map_size'] = [12., 12., 6.]
rog['map_sliding'] = {'enable': False, 'threshold': .3}
rog['intensity_thresh'] = 0
rog['point_filt_num'] = 1
rog['virtual_ceil_height'] = 3.5
rog['virtual_ground_height'] = -.1
rog['raycasting'].update({'enable': True, 'batch_update_size': 1,
    'local_update_box': [10., 10., 5.], 'ray_range': [.1, 5.],
    'p_free': .499, 'p_hit': .9, 'p_max': .98, 'p_min': .12, 'p_miss': .49, 'p_occ': .85})
with tempfile.TemporaryDirectory(prefix='track-fly-rog-free-ray-test-') as directory:
    folder = Path(directory)
    config_path = folder / 'config.yaml'
    config_path.write_text(yaml.safe_dump(config))
    obj, binary = folder / 'test.o', folder / 'test'
    subprocess.run(['g++', '-std=c++17', '-O0', '-DUSE_ROS2', '-DFMT_HEADER_ONLY',
                    '-DORIGIN_AT_CORNER', '-DROOT_DIR="/tmp/"',
                    '-I'+str(root/'rog_map/include'), *includes,
                    '-c', str(source), '-o', str(obj)], check=True, cwd=link_dir)
    subprocess.run(['g++', str(obj), '-o', str(binary), *link_libraries], check=True, cwd=link_dir)
    subprocess.run([str(binary), str(config_path)], check=True, cwd=link_dir)
