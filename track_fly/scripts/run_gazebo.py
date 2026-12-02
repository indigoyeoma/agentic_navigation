#!/usr/bin/env python3
"""Fly the drone's own launch file in Gazebo. SIMULATION ONLY.

    scripts/run_gazebo.sh <new-output-dir> [options]

Gazebo supplies what the vehicle supplies: camera, LiDAR, pose and something that moves. Everything else is
``shadow.launch.py``, the launch file of the real drone, unchanged (camera:=external lidar:=external
vehicle:=external use_sim_time:=true). Outside it run only the bridge, the pose adapter, the guarded relay that
lets the simulated rig fly the displayed command, and the recorder.

The person's true pose is recorded for scoring and reaches nothing else. The rig's pose is Gazebo's (no
estimator error): the largest remaining difference to the drone.

With --goals "x,y[,z];..." the follower runs with goal_source:=external and scripts/gazebo_goals.py sends those
goals one after the other (no person is selected; no model chooses anything): SUPER and the follower alone,
measured by scripts/analyze_gazebo.py (distance to each goal, pillar clearance, setpoint jumps, holds).
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import subprocess
import sys
import time
import uuid
import xml.etree.ElementTree as ET

sys.path.insert(0, str(Path(__file__).resolve().parent))
from gazebo_courses import COURSES, configure_course  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


def default_model():
    """The detector model: an enclosing project's models/track_fly/ (Agentic_Navigation), else Track Fly's workspace."""
    own = ROOT.parent/'models/track_fly/yolov8n.onnx'
    return own if own.is_file() else Path.home()/'track_fly_ws/models/yolov8n.onnx'


def private_domain_id(rng=random.SystemRandom()):
    """2..101 keeps Fast DDS ports below Linux's ephemeral range; 0 is the vehicle's graph, 77 the lab's SITL."""
    return rng.choice([d for d in range(2, 102) if d != 77])


def launch_arguments(args):
    """The drone's launch file with the simulator as its sensors; nothing about the follower is changed."""
    config = ROOT/'src/track_fly/config'
    values = {'camera': 'external', 'camera_ns': '/sim/camera', 'lidar': 'external',
              'lidar_topic': '/sim/livox/lidar', 'vehicle': 'external', 'use_sim_time': 'true',
              'mounts_file': str(config/'gazebo_mounts.yaml'), 'dds_profile': 'none',
              'model_path': str(args.model.resolve()), 'dashboard_port': str(args.dashboard_port)}
    if args.goals:
        values['goal_source'] = 'external'
    for item in args.launch_arg:
        name, separator, value = item.partition(':=')
        if not separator or name in ('camera', 'lidar', 'vehicle', 'use_sim_time'):
            raise ValueError(f'bad --launch-arg {item!r}')
        values[name] = value
    return [f'{name}:={value}' for name, value in values.items()]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('output', type=Path, help='new directory for logs and the recording')
    parser.add_argument('--course', choices=COURSES, default='spacious')
    parser.add_argument('--duration', type=float, default=150., help='recording time, wall-clock seconds')
    parser.add_argument('--human-speed', type=float, default=.702)
    parser.add_argument('--model', type=Path, default=default_model())
    parser.add_argument('--actor-truth-plugin-dir', type=Path, help='built person-pose plugin (scoring only)')
    parser.add_argument('--dashboard-port', type=int, default=8097)
    parser.add_argument('--physics-step-ms', type=int, choices=(1, 2, 5), default=5)
    parser.add_argument('--no-drive', action='store_true', help='display only, as on the drone: the rig stands still')
    parser.add_argument('--gui', action='store_true', help='show the Gazebo window (needs DISPLAY)')
    parser.add_argument('--launch-arg', action='append', default=[], metavar='NAME:=VALUE',
                        help='an extra shadow.launch.py argument, e.g. standoff_m:=4')
    parser.add_argument('--goals', help='"x,y[,z];x,y[,z]": fly to these points (goal_source external), no person')
    parser.add_argument('--goal-z', type=float, default=1.5, help='height of goals given as x,y (base_link, m)')
    parser.add_argument('--goal-timeout-s', type=float, default=60., help='move on to the next goal after this')
    args = parser.parse_args()
    if not args.model.is_file() or args.output.exists() or not 1 <= args.duration <= 600:
        parser.error('model must exist, output directory must be new, duration must be 1..600')
    if args.gui and not os.environ.get('DISPLAY'):
        parser.error('--gui requires a desktop DISPLAY')
    try:
        launch = launch_arguments(args)
    except ValueError as exc:
        parser.error(str(exc))
    args.output.mkdir(parents=True)
    output = args.output.resolve()
    env = os.environ.copy()
    env.update({'GZ_PARTITION': 'track_fly_'+uuid.uuid4().hex[:12], 'ROS_DOMAIN_ID': str(private_domain_id()),
                'GZ_SIM_RESOURCE_PATH': str(ROOT/'gazebo/models'), 'OPENBLAS_NUM_THREADS': '1',
                'OMP_NUM_THREADS': '1',
                'FASTRTPS_DEFAULT_PROFILES_FILE': str(ROOT/'src/track_fly/config/fastdds_local_large.xml'),
                'PYTHONPATH': str(ROOT/'src/track_fly')+os.pathsep+env.get('PYTHONPATH', '')})
    for name in ('ROS_LOCALHOST_ONLY', 'ROS_AUTOMATIC_DISCOVERY_RANGE'):
        env.pop(name, None)                       # the DDS profile is loopback-only already
    tree = ET.parse(ROOT/'gazebo/worlds/person_follow.sdf')
    standoff = next((float(a.split(':=')[1]) for a in launch if a.startswith('standoff_m:=')), 5.)
    configure_course(tree, args.course, human_speed_m_s=args.human_speed, standoff_m=standoff)
    world_element = tree.getroot().find('world')
    if args.actor_truth_plugin_dir:
        env['GZ_SIM_SYSTEM_PLUGIN_PATH'] = str(args.actor_truth_plugin_dir.resolve())
        ET.SubElement(world_element, 'plugin', filename='libtrack_fly_actor_truth.so', name='track_fly::ActorTruth')
    world_element.find('physics/max_step_size').text = str(args.physics_step_ms/1000.)
    world = output/'world.sdf'
    tree.write(world, encoding='utf-8', xml_declaration=True)
    (output/'drone_model.sdf').write_bytes((ROOT/'gazebo/models/track_fly_drone/model.sdf').read_bytes())
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = {'course': args.course, 'duration_wall_s': args.duration, 'human_speed_m_s': args.human_speed,
                'launch_arguments': launch, 'drive': not args.no_drive, 'goals': args.goals,
                'goal_z': args.goal_z if args.goals else None, 'model_sha256': digest(args.model),
                'world_sha256': digest(world), 'partition': env['GZ_PARTITION'],
                'ros_domain_id': env['ROS_DOMAIN_ID'], 'load_average_at_start': os.getloadavg(),
                'source_sha256': {str(p.relative_to(ROOT)): digest(p)
                                  for p in sorted((ROOT/'src/track_fly').rglob('*.py')) if '/test/' not in str(p)},
                'limitations': ['rig pose is simulation truth', 'ideal velocity actuator, no flight dynamics',
                                'one rendered person', 'uniform LiDAR pattern, no per-point times']}
    (output/'run.json').write_text(json.dumps(manifest, indent=1)+'\n')
    processes, streams = [], []

    def start(name, command, nice=0):
        stream = (output/(name+'.log')).open('x')
        streams.append(stream)
        process = subprocess.Popen(command, env=env, stdout=stream, stderr=subprocess.STDOUT, cwd=ROOT,
                                   start_new_session=True, preexec_fn=(lambda: os.nice(nice)) if nice else None)
        processes.append((name, process))
        return process

    def module(name, *parameters, node):
        return [sys.executable, '-c', f'from track_fly.{name} import main; main()', '--ros-args',
                '-r', '__node:='+node, '-r', '/tf:=/track_fly/tf', '-r', '/tf_static:=/track_fly/tf_static',
                '-p', 'enabled:=true', '-p', 'use_sim_time:=true', *sum((['-p', p] for p in parameters), [])]

    def interrupted(signum, _frame):
        raise KeyboardInterrupt(f'signal {signum}')
    for signum in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(signum, interrupted)
    try:
        gazebo = start('gazebo', ['gz', 'sim', '-r', *([] if args.gui else ['-s', '--headless-rendering']), str(world)])
        deadline = time.monotonic()+40
        while True:
            if gazebo.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError('Gazebo did not start; see gazebo.log')
            try:
                if '/track_fly/rgbd/image' in subprocess.run(['gz', 'topic', '-l'], env=env, capture_output=True,
                                                             text=True, timeout=4, check=True).stdout:
                    break
            except (subprocess.TimeoutExpired, subprocess.CalledProcessError):
                pass
        start('bridge', ['ros2', 'run', 'ros_gz_bridge', 'parameter_bridge', '--ros-args',
                         '-p', f'config_file:={ROOT/"src/track_fly/config/gazebo_bridges.yaml"}'])
        start('pose', module('ros_gazebo_pose', node='track_fly_gazebo_pose'))
        start('stack', ['ros2', 'launch', 'track_fly', 'shadow.launch.py', *launch])
        if not args.no_drive:
            start('drive', module('ros_gazebo_shadow_drive', 'allow_gazebo_motion:=true',
                                  node='track_fly_gazebo_shadow_drive'))
        if args.goals:
            start('goals', [sys.executable, str(ROOT/'scripts/gazebo_goals.py'), '--goals', args.goals,
                            '--z', str(args.goal_z), '--goal-timeout-s', str(args.goal_timeout_s),
                            '--output', str(output/'goals.json'), '--duration', str(args.duration+30)])
        recorder = start('recorder', [sys.executable, str(ROOT/'scripts/record_gazebo.py'), '--output',
                                      str(output/'perception.json'), '--duration', str(args.duration),
                                      *(['--no-select'] if args.goals else [])], nice=5)
        deadline = time.monotonic()+args.duration+60
        while recorder.poll() is None and time.monotonic() < deadline:
            failed = [name for name, p in processes if p is not recorder and p.poll() is not None and name != 'goals']
            if failed:
                raise RuntimeError('component exited: '+', '.join(failed))
            time.sleep(.2)
        if recorder.poll() != 0:
            raise RuntimeError('recording failed or timed out; see recorder.log')
    finally:
        for signum in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
            signal.signal(signum, signal.SIG_IGN)
        for _, process in reversed(processes):          # the drive sends its final zero before the bridge stops
            try:
                os.killpg(process.pid, signal.SIGINT)
            except ProcessLookupError:
                pass
        deadline = time.monotonic()+12
        for _, process in reversed(processes):
            try:
                process.wait(timeout=max(.01, deadline-time.monotonic()))
            except subprocess.TimeoutExpired:
                pass
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        for stream in streams:
            stream.close()


if __name__ == '__main__':
    main()
