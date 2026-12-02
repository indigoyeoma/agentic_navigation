#!/usr/bin/env python3
"""Show the scripted human route quickly, without starting a drone follower."""
import argparse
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

import yaml

from gazebo_courses import configure_course



def private_domain_id(rng=random):
    """A ROS domain for an isolated session.

    On Linux, domain IDs above 101 can map their UDP ports into the ephemeral
    range and collide with unrelated sockets, so stay within 1..101. Domain 0
    is the vehicle's graph and 77 is used by the lab's SITL tooling.
    """
    return rng.choice([d for d in range(2, 102) if d != 77])

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--speed', type=float, default=10., help='human animation speed multiplier')
    parser.add_argument('--duration', type=float, default=40.)
    parser.add_argument('--python', default=sys.executable, help='Python with ROS, OpenCV and cv_bridge')
    parser.add_argument('--actor-truth-plugin-dir', type=Path)
    parser.add_argument('--headless', action='store_true')
    args = parser.parse_args()
    if args.output.exists() or not 1 <= args.speed <= 20 or not 5 <= args.duration <= 600:
        parser.error('use a new output directory, speed 1..20 and duration 5..600 s')
    if args.actor_truth_plugin_dir and not (args.actor_truth_plugin_dir/'libtrack_fly_actor_truth.so').is_file():
        parser.error('actor truth plugin is not built in that directory')
    root = Path(__file__).resolve().parents[1]
    args.output.mkdir(parents=True)
    env = os.environ.copy()
    env.update(GZ_PARTITION='track_fly_human_'+uuid.uuid4().hex[:12],
               GZ_SIM_RESOURCE_PATH=str(root/'gazebo/models'),
               ROS_DOMAIN_ID=str(private_domain_id()),
               ROS_LOCALHOST_ONLY='1', ROS_AUTOMATIC_DISCOVERY_RANGE='LOCALHOST')
    tree = ET.parse(root/'gazebo/worlds/person_follow.sdf')
    # Keep this fast scene-only preview independent of the slower follower's
    # walking profile; the explicit multiplier applies to a 0.75 m/s baseline.
    configure_course(tree, 'spacious', human_speed_m_s=.75)
    world = tree.getroot().find('world')
    for stamp in world.findall("actor[@name='person']/script/trajectory/waypoint/time"):
        stamp.text = f'{float(stamp.text)/args.speed:.9f}'
    if args.actor_truth_plugin_dir:
        env['GZ_SIM_SYSTEM_PLUGIN_PATH'] = str(args.actor_truth_plugin_dir.resolve())
        ET.SubElement(world, 'plugin', filename='libtrack_fly_actor_truth.so', name='track_fly::ActorTruth')
    scene = args.output.resolve()/'world.sdf'
    tree.write(scene, encoding='utf-8', xml_declaration=True)
    # A closer GUI view; the fixed recorded camera still covers the full route.
    gui = Path.home()/'.gz/sim/8/gui.config'
    gui_path = args.output.resolve()/'gui.config'
    if gui.exists():
        config = gui.read_text()
        import re
        config = re.sub(r'<camera_pose>.*?</camera_pose>',
                        '<camera_pose>9 -18 13 0 0.625 1.57079632679</camera_pose>', config)
        gui_path.write_text(config)
    bridges = yaml.safe_load((root/'src/track_fly/config/gazebo_bridges.yaml').read_text())
    topics = {'/clock', '/track_fly/overview/image', '/track_fly/evaluation/actor_pose',
              '/track_fly/ground_truth/odometry'}
    bridge_path = args.output.resolve()/'bridges.yaml'
    bridge_path.write_text(yaml.safe_dump([b for b in bridges if b['gz_topic_name'] in topics]))
    (args.output/'run.json').write_text(json.dumps(dict(kind='human-only Gazebo route preview',
        course='spacious', actor_speed_multiplier=args.speed, following=False,
        partition=env['GZ_PARTITION'], ros_domain_id=env['ROS_DOMAIN_ID']), indent=2))
    children, streams = [], []

    def start(name, command):
        stream = (args.output/(name+'.log')).open('x')
        streams.append(stream)
        child = subprocess.Popen(command, env=env, cwd=root, stdout=stream,
                                 stderr=subprocess.STDOUT, start_new_session=True)
        children.append(child)
        return child

    try:
        recorder = start('recorder', [args.python, str(root/'scripts/record_gazebo.py'),
            '--output', str(args.output.resolve()/'perception.json'), '--duration', str(args.duration)])
        start('bridge', ['ros2', 'run', 'ros_gz_bridge', 'parameter_bridge', '--ros-args',
                        '-p', 'config_file:='+str(bridge_path)])
        command = ['gz', 'sim', '-r', str(scene)]
        if args.headless:
            command += ['-s', '--headless-rendering']
        elif gui_path.exists():
            command += ['--gui-config', str(gui_path)]
        start('gazebo', command)
        while recorder.poll() is None:
            for child in children[1:]:
                if child.poll() is not None:
                    raise RuntimeError('preview process exited; inspect its log')
            time.sleep(.2)
        if recorder.returncode:
            raise RuntimeError('recording failed; inspect recorder.log')
        print(args.output)
    finally:
        for child in reversed(children):
            if child.poll() is None:
                os.killpg(child.pid, signal.SIGINT)
        for child in reversed(children):
            try:
                child.wait(timeout=3.)
            except subprocess.TimeoutExpired:
                os.killpg(child.pid, signal.SIGKILL)
                child.wait()
        for stream in streams:
            stream.close()


if __name__ == '__main__':
    main()
