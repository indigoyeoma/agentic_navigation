#!/usr/bin/env python3
"""Build and run the actual native A* and ROG map with synthetic input."""
import argparse
from pathlib import Path
import shlex
import subprocess
import tempfile
import yaml
p=argparse.ArgumentParser();p.add_argument('--super-source',type=Path,required=True);p.add_argument('--build-base',type=Path,required=True);p.add_argument('--config',type=Path,required=True);args=p.parse_args()
root=args.super_source.resolve(strict=True); build=(args.build_base/'super_planner').resolve(strict=True)
flags=(build/'CMakeFiles/super.dir/flags.make').read_text().splitlines(); includes=shlex.split(next(x.split('=',1)[1] for x in flags if x.startswith('CXX_INCLUDES')))
link=shlex.split((build/'CMakeFiles/fsm_node.dir/link.txt').read_text()); libs=link[link.index('-o')+2:]
config=yaml.safe_load(args.config.read_text()); config['astar']['map_voxel_num']=[81,81,41]
r=config['rog_map'];r['map_size']=[8.,8.,4.];r['map_sliding']['enable']=False;r['fix_map_origin']=[0.,0.,1.5];r['ros_callback']['enable']=False;r['visualization']['enable']=False
with tempfile.TemporaryDirectory(prefix='planar-astar-test-') as d:
 folder=Path(d); cfg=folder/'config.yaml';cfg.write_text(yaml.safe_dump(config)); obj=folder/'test.o';binary=folder/'test'
 cmd=['g++','-std=c++17','-O0','-DUSE_ROS2','-DFMT_HEADER_ONLY','-DORIGIN_AT_CORNER','-DROOT_DIR="/tmp/"',*includes,'-c',str(Path(__file__).resolve().parents[1]/'tests/super_planar_astar_integration.cpp'),'-o',str(obj)]
 subprocess.run(cmd,check=True,cwd=build);subprocess.run(['g++',str(obj),'-o',str(binary),*libs],check=True,cwd=build);subprocess.run([str(binary),str(cfg)],check=True,cwd=build)
