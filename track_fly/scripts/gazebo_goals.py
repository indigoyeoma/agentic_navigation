#!/usr/bin/env python3
"""GAZEBO ONLY: scripted goals for the follower's external goal source (goal_source:=external).

Stands in for the program that names where to go (Agentic Navigation's agent): sends one goal after the other
on /track_fly/goal (track_fly.goal.v1), repeating the current one twice a second as its sender must, and moves
on when the follower's status says it arrived and has stayed there for --settle-s, or after --goal-timeout-s.
After the last goal it cancels it and keeps sending nothing (the follower must then hold).

    started by scripts/run_gazebo.py --goals "x,y[,z];x,y[,z];..."   (never by hand on the drone's graph)

Writes every goal it sent and how each ended to --output (JSON). Refuses ROS domain 0 and any Gazebo partition
that is not a runner's (track_fly_*).
"""
import argparse
import json
import math
import os
from pathlib import Path
import time

GOAL_SCHEMA = 'track_fly.goal.v1'


def parse_goals(text, default_z):
    """'x,y[,z];...' -> [(x, y, z)]."""
    goals = []
    for item in text.split(';'):
        values = [float(v) for v in item.split(',') if v.strip()]
        if len(values) not in (2, 3) or not all(math.isfinite(v) for v in values):
            raise ValueError(f'bad goal {item!r}: x,y or x,y,z')
        goals.append((values[0], values[1], values[2] if len(values) == 3 else default_z))
    if not goals:
        raise ValueError('no goals')
    return goals


def message(stamp_ns, goal_id, xyz=None, cancel=False):
    data = {'schema': GOAL_SCHEMA, 'stamp_ns': int(stamp_ns), 'frame': 'track_fly_world', 'id': goal_id}
    if cancel:
        data['cancel'] = True
    else:
        data.update(xyz=[float(v) for v in xyz], yaw_rad=None)
    return json.dumps(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--goals', required=True)
    parser.add_argument('--z', type=float, default=1.5, help='height of goals given as x,y')
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--rate-hz', type=float, default=2.)
    parser.add_argument('--settle-s', type=float, default=2.)
    parser.add_argument('--goal-timeout-s', type=float, default=60.)
    parser.add_argument('--duration', type=float, default=600., help='wall-clock seconds at most')
    args = parser.parse_args()
    goals = parse_goals(args.goals, args.z)
    domain, partition = os.environ.get('ROS_DOMAIN_ID', ''), os.environ.get('GZ_PARTITION', '')
    if not domain.isdigit() or int(domain) == 0 or not partition.startswith('track_fly_') or args.output.exists():
        parser.error('simulation only: a private ROS domain, a track_fly_* Gazebo partition and a new output')
    import rclpy
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from std_msgs.msg import String
    rclpy.init()
    node = Node('track_fly_gazebo_goals', parameter_overrides=[Parameter('use_sim_time', value=True)])
    pub = node.create_publisher(String, '/track_fly/goal', 5)
    status = {}

    def on_status(msg):
        try:
            status.update(data=json.loads(msg.data), received=time.monotonic())
        except ValueError:
            pass
    node.create_subscription(String, '/track_fly/shadow/status', on_status, 5)
    log = {'goals': [], 'sent': 0}
    index, started, arrived_since, last_stamp, last_sent = 0, None, None, 0, 0.
    wall_end = time.monotonic()+args.duration

    def sim_s():
        return node.get_clock().now().nanoseconds*1e-9

    def send(text_fn):
        nonlocal last_stamp
        stamp = max(node.get_clock().now().nanoseconds, last_stamp+1)
        last_stamp = stamp
        out = String()
        out.data = text_fn(stamp)
        pub.publish(out)
        log['sent'] += 1
    try:
        while rclpy.ok() and time.monotonic() < wall_end and index <= len(goals):
            rclpy.spin_once(node, timeout_sec=1./args.rate_hz)
            if node.get_clock().now().nanoseconds == 0:
                continue                                     # no /clock yet
            if index == len(goals):
                send(lambda stamp: message(stamp, '*', cancel=True))
                log['cancelled_at_sim_s'] = sim_s()
                index += 1
                break
            goal_id, xyz = f'g{index+1}', goals[index]
            if started is None:
                started = sim_s()
                log['goals'].append({'id': goal_id, 'xyz': list(xyz), 'sent_at_sim_s': started})
            if time.monotonic()-last_sent >= 1./args.rate_hz:      # the heartbeat, not every status message
                send(lambda stamp: message(stamp, goal_id, xyz))
                last_sent = time.monotonic()
            data = status.get('data') or {}
            ext = data.get('external_goal') or {}
            current = (ext.get('goal') or {}).get('id')
            if current == goal_id and ext.get('arrived'):
                arrived_since = arrived_since or sim_s()
            else:
                arrived_since = None
            entry = log['goals'][-1]
            entry['last_state'] = data.get('state')
            if arrived_since is not None and sim_s()-arrived_since >= args.settle_s:
                entry.update(result='arrived', arrived_at_sim_s=arrived_since, time_to_arrive_s=arrived_since-started)
            elif sim_s()-started > args.goal_timeout_s:
                entry.update(result='timeout', reason=data.get('reason'))
            else:
                continue
            index, started, arrived_since = index+1, None, None
    finally:
        if log['goals'] and 'result' not in log['goals'][-1]:
            log['goals'][-1]['result'] = 'not finished (recording ended)'
        args.output.write_text(json.dumps(log, indent=1)+'\n')
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
