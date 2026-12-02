#!/usr/bin/env python3
"""The pre-deployment check: this stack, unchanged, flying a mission in Gazebo. SIMULATION ONLY.

    bash scripts/run_gazebo.sh <new-output-dir> --mission goto_point --point EAST NORTH
    bash scripts/run_gazebo.sh <new-output-dir> --mission instruction --instruction "fly to the pillar on the left"
    bash scripts/run_gazebo.sh <new-output-dir> --course hidden_person --mission pilot \
        --instruction "fly to the black box and stop in front of it" [--gui]
    venv/bin/python scripts/analyze_gazebo.py <output-dir>          (the runner prints this at the end too)

Gazebo supplies what the drone supplies: camera (colour + aligned depth), the MID-360's points, the vehicle's pose,
and a rig that moves when given a velocity. Everything else runs as on the drone:

  Track Fly          track_fly/src/track_fly/launch/shadow.launch.py, with the arguments start_agentic_nav.sh gives it
                     (goal_source:=external person_pipeline:=false max_speed_m_s:=0.5 and this stack's altitude band)
                     apart from the simulator being the sensors (camera, LiDAR and vehicle external, simulated time):
                     the LiDAR adapter, SUPER (fsm_node) and its follower. No YOLO detector, person ranging or tracker
                     (since 1 December 2026: YOLO is yolo_fast_livo_UAV's), so no person is measured and the gate's
                     person keep-out has nothing to act on (README, "No YOLO")
  the core           scripts/run_nav.py --link spine --source ros --config config/gazebo.yaml: map, missions, the agent,
                     the reflex, the gate and the link (shadow: it publishes the setpoint it would send)
  the relay          agentic_nav/gazebo_relay.py: the rig flies the link's gated setpoint, with the live link's law

so the chain checked is the drone's: mission / agent -> goal -> SUPER -> proposal -> setpoint -> reflex -> gate -> link.
Outside it run only Gazebo, the ROS bridge, the pose adapter, the relay and the recorder. The rig's pose is Gazebo's
truth (no estimator error) and the rig is an ideal velocity actuator: the largest differences to the drone.

Isolation: a private ROS domain (never 0) and a track_fly_* Gazebo partition; the relay refuses to run without both.
Nothing here can reach the drone or an autopilot. Every process is stopped by its process group at the end.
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

ROOT = Path(__file__).resolve().parent.parent
TF = ROOT/'track_fly'
sys.path.insert(0, str(TF/'scripts'))
from gazebo_courses import COURSES, configure_course  # noqa: E402
sys.path.insert(0, str(ROOT/'scripts'))
import gazebo_scenes  # noqa: E402  (this project's own scenes: the reference scene, hidden_person)
from gazebo_scenes import SCENES, configure_scene  # noqa: E402


def private_domain_id(rng=random.SystemRandom()):
    """2..101 keeps Fast DDS ports below Linux's ephemeral range; 0 is the vehicle's graph, 77/87/88 the tests'."""
    return rng.choice([d for d in range(2, 102) if d not in (77, 87, 88)])


def model_server(url='http://127.0.0.1:8082'):
    """The model the Qwen server serves (recorded in run.json: which model flew the run), or None."""
    import urllib.request
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({})).open(url+'/v1/models', timeout=3) as r:
            data = json.loads(r.read()).get('data') or []
        return data[0]['id'] if data else None
    except Exception:
        return None


def mem_available_mb():
    with open('/proc/meminfo') as f:
        for line in f:
            if line.startswith('MemAvailable'):
                return int(line.split()[1])//1024
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('output', type=Path, help='new directory for the logs and the recording')
    ap.add_argument('--mission', choices=('goto_point', 'instruction', 'pilot'), default='goto_point')
    ap.add_argument('--point', nargs=2, type=float, metavar=('EAST', 'NORTH'), help='goto_point: metres from the start')
    ap.add_argument('--instruction', default='', help='instruction: what to do, in words (needs the model server)')
    ap.add_argument('--course', choices=COURSES+SCENES, default='spacious',
                    help="Track Fly's pillar course (default), or hidden_person: the user's reference scene, a dark block "
                         "with a standing person behind it in a green arena (scripts/gazebo_scenes.py)")
    ap.add_argument('--with-person', action='store_true', help='keep the walking person in the world')
    ap.add_argument('--duration', type=float, default=90., help='recording time, wall-clock seconds (at most 600)')
    ap.add_argument('--gui', action='store_true', help='show the Gazebo window (needs DISPLAY)')
    ap.add_argument('--port', type=int, default=18096, help="the core's console port")
    ap.add_argument('--set', action='append', default=[], metavar='SECTION.KEY=VALUE', help='run_nav.py override')
    args = ap.parse_args()
    if args.output.exists() or not 1 <= args.duration <= 600:
        ap.error('the output directory must be new and the duration 1..600 s')
    if args.mission == 'goto_point' and not args.point:
        ap.error('goto_point needs --point EAST NORTH')
    if args.mission in ('instruction', 'pilot') and not args.instruction.strip():
        ap.error(args.mission+' needs --instruction "..."')
    if args.gui and not os.environ.get('DISPLAY'):
        ap.error('--gui requires a desktop DISPLAY')
    args.output.mkdir(parents=True)
    out = args.output.resolve()
    env = os.environ.copy()
    env.update({'GZ_PARTITION': 'track_fly_'+uuid.uuid4().hex[:12], 'ROS_DOMAIN_ID': str(private_domain_id()),
                'GZ_SIM_RESOURCE_PATH': str(TF/'gazebo/models')+os.pathsep+str(gazebo_scenes.MODEL_PATH),
                'OPENBLAS_NUM_THREADS': '1', 'OMP_NUM_THREADS': '1',
                'FASTRTPS_DEFAULT_PROFILES_FILE': str(TF/'src/track_fly/config/fastdds_local_large.xml'),
                'PYTHONPATH': str(TF/'src/track_fly')+os.pathsep+env.get('PYTHONPATH', '')})
    for name in ('ROS_LOCALHOST_ONLY', 'ROS_AUTOMATIC_DISCOVERY_RANGE', 'AGENTIC_NAV_ALLOW_LIVE'):
        env.pop(name, None)
    assert env['ROS_DOMAIN_ID'] != '0'

    # ---- the world: Track Fly's course, the rig 5 m short of the course's start, facing east
    tree = ET.parse(TF/'gazebo/worlds/person_follow.sdf')
    scene = None
    if args.course in SCENES:
        scene = configure_scene(tree, args.course)          # simulation truth: run.json only, never the core
    else:
        configure_course(tree, args.course, human_speed_m_s=.702, standoff_m=5.)
    world_el = tree.getroot().find('world')
    if not args.with_person:
        actor = world_el.find("actor[@name='person']")
        if actor is not None:
            world_el.remove(actor)
    world_el.find('physics/max_step_size').text = '0.005'
    world = out/'world.sdf'
    tree.write(world, encoding='utf-8', xml_declaration=True)
    (out/'drone_model.sdf').write_bytes((TF/'gazebo/models/track_fly_drone/model.sdf').read_bytes())

    # ---- the launch arguments start_agentic_nav.sh uses, the simulator being the sensors
    configs = ['--config', str(ROOT/'config/gazebo.yaml')]
    band = subprocess.run([str(ROOT/'venv/bin/python'), str(ROOT/'scripts/super_band.py'), *configs,
                           *sum((['--set', s] for s in args.set), [])], capture_output=True, text=True, check=True,
                          env={k: v for k, v in env.items() if k != 'PYTHONPATH'}).stdout.split()
    launch = ['camera:=external', 'camera_ns:=/sim/camera', 'lidar:=external', 'lidar_topic:=/sim/livox/lidar',
              'vehicle:=external', 'use_sim_time:=true', 'dds_profile:=none',
              f"mounts_file:={TF/'src/track_fly/config/gazebo_mounts.yaml'}",
              'goal_source:=external', 'person_pipeline:=false', 'max_speed_m_s:=0.5', *band]
    core = [str(ROOT/'venv/bin/python'), str(ROOT/'scripts/run_nav.py'), '--link', 'spine', '--source', 'ros',
            *configs, '--mission', args.mission, '--no-approval', '--no-drone-console', '--no-detector',
            '--camera-wait', '60', '--port', str(args.port), '--run-root', str(out/'core'),
            *sum((['--set', s] for s in args.set), [])]
    if args.mission == 'goto_point':
        core += ['--point', str(args.point[0]), str(args.point[1]), '--no-vlm']
    else:
        core += ['--instruction', args.instruction]
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()       # noqa: E731
    manifest = {'mission': args.mission, 'point': args.point, 'instruction': args.instruction, 'course': args.course,
                'person': args.with_person or scene is not None, 'scene_truth': scene, 'core_overrides': args.set,
                'duration_wall_s': args.duration, 'launch_arguments': launch,
                'core_command': core[1:], 'partition': env['GZ_PARTITION'], 'ros_domain_id': env['ROS_DOMAIN_ID'],
                'load_average_at_start': os.getloadavg(), 'world_sha256': digest(world),
                'model_server': model_server(), 'mem_available_mb_at_start': mem_available_mb(),
                'limitations': ['rig pose is simulation truth', 'ideal velocity actuator, no flight dynamics',
                                'uniform LiDAR pattern, no per-point times', "the live link's coast limits not applied"]}
    (out/'run.json').write_text(json.dumps(manifest, indent=1)+'\n')

    # the core runs in the project's venv with ROS 2 Humble's rclpy, as start_nav.sh gives it
    core_env = dict(env, PYTHONPATH='/opt/ros/humble/lib/python3.10/site-packages:'
                                    '/opt/ros/humble/local/lib/python3.10/dist-packages',
                    AMENT_PREFIX_PATH='/opt/ros/humble', YOLO_CONFIG_DIR=str(ROOT/'models/.ultralytics'),
                    YOLO_AUTOINSTALL='False')
    processes, streams = [], []

    def start(name, command, environment=env, nice=0):
        stream = (out/(name+'.log')).open('x')
        streams.append(stream)
        p = subprocess.Popen(command, env=environment, stdout=stream, stderr=subprocess.STDOUT, cwd=ROOT,
                             start_new_session=True, preexec_fn=(lambda: os.nice(nice)) if nice else None)
        processes.append((name, p))
        return p

    def ros_ok(command, timeout):
        try:
            return subprocess.run(command, env=env, capture_output=True, text=True, timeout=timeout).returncode == 0
        except subprocess.TimeoutExpired:
            return False

    def interrupted(signum, _frame):
        raise KeyboardInterrupt(f'signal {signum}')
    for signum in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(signum, interrupted)
    result = 1
    try:
        gui = (['--gui-config', str(gazebo_scenes.GUI_CONFIG)] if args.course in SCENES else []) if args.gui else \
            ['-s', '--headless-rendering']
        gazebo = start('gazebo', ['gz', 'sim', '-r', *gui, str(world)])
        deadline = time.monotonic()+40
        while True:
            if gazebo.poll() is not None or time.monotonic() > deadline:
                raise RuntimeError('Gazebo did not start; see gazebo.log')
            try:
                if '/track_fly/rgbd/image' in subprocess.run(['gz', 'topic', '-l'], env=env, capture_output=True,
                                                             text=True, timeout=8).stdout:
                    break
            except subprocess.TimeoutExpired:
                pass
            time.sleep(1)
        start('bridge', ['ros2', 'run', 'ros_gz_bridge', 'parameter_bridge', '--ros-args',
                         '-p', f"config_file:={TF/'src/track_fly/config/gazebo_bridges.yaml'}"])
        start('pose', [sys.executable, '-c', 'from track_fly.ros_gazebo_pose import main; main()', '--ros-args',
                       '-r', '__node:=track_fly_gazebo_pose', '-r', '/tf:=/track_fly/tf',
                       '-r', '/tf_static:=/track_fly/tf_static', '-p', 'enabled:=true', '-p', 'use_sim_time:=true'])
        start('track_fly', ['ros2', 'launch', 'track_fly', 'shadow.launch.py', *launch])
        recorder = start('recorder', [sys.executable, str(TF/'scripts/record_gazebo.py'), '--output',
                                      str(out/'perception.json'), '--duration', str(args.duration), '--no-select'],
                         nice=5)
        deadline = time.monotonic()+60
        while not ros_ok(['ros2', 'topic', 'echo', '--once', '/track_fly/shadow/status', 'std_msgs/msg/String'], 6):
            if time.monotonic() > deadline or any(p.poll() is not None for n, p in processes if n != 'recorder'):
                raise RuntimeError("Track Fly's follower did not come up; see track_fly.log")
        lc = ['-p', 'velocity_gain:=1.0', '-p', 'max_speed_m_s:=1.5', '-p', 'max_climb_m_s:=0.5',
              '-p', 'yaw_gain:=2.0', '-p', 'max_yaw_rate_deg_s:=45.0']           # config/default.yaml's link section
        start('relay', [sys.executable, '-m', 'agentic_nav.gazebo_relay', '--ros-args', '-p', 'use_sim_time:=true',
                        '-p', 'allow_gazebo_motion:=true', *lc],
              environment=dict(env, PYTHONPATH=str(ROOT)+os.pathsep+env['PYTHONPATH']))
        start('core', core, environment=core_env)
        deadline = time.monotonic()+args.duration+60
        while recorder.poll() is None and time.monotonic() < deadline:
            failed = [n for n, p in processes if p is not recorder and p.poll() is not None]
            if failed:
                raise RuntimeError('component exited: '+', '.join(failed))
            time.sleep(.5)
        if recorder.poll() != 0:
            raise RuntimeError('recording failed or timed out; see recorder.log')
        result = 0
    finally:
        for signum in (signal.SIGTERM, signal.SIGHUP, signal.SIGINT):
            signal.signal(signum, signal.SIG_IGN)
        for _, p in reversed(processes):          # the relay sends its final zero before the bridge stops
            try:
                os.killpg(p.pid, signal.SIGINT)
            except ProcessLookupError:
                pass
        deadline = time.monotonic()+15
        for _, p in reversed(processes):
            try:
                p.wait(timeout=max(.01, deadline-time.monotonic()))
            except subprocess.TimeoutExpired:
                pass
            try:
                os.killpg(p.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        for stream in streams:
            stream.close()
    traces = sorted((out/'core').glob('*/*/pilot'))
    if traces and not (out/'pilot').exists():
        (out/'pilot').symlink_to(traces[-1].relative_to(out))     # the pilot's per-round trace, next to the videos
    if result == 0:
        subprocess.run([str(ROOT/'venv/bin/python'), str(ROOT/'scripts/analyze_gazebo.py'), str(out), '--output',
                        str(out/'analysis.json')], env={k: v for k, v in os.environ.items() if k != 'PYTHONPATH'})
    return result


if __name__ == '__main__':
    sys.exit(main())
