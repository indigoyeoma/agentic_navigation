"""Passive wall-clock latency probe for a running Track Fly stack (subscribes only).

    ROS_DOMAIN_ID=<d> python3 latency_probe.py <seconds> <out.json> [--cpu-match <substring>] [--since <unix s>]

Records, for every message, the wall-clock arrival (monotonic) and its stamp, on:
camera_info (stands in for the image: same stamp, published with it), detections,
mono measurements, tracker target, shadow status and shadow cmd_vel. Optionally samples
/proc CPU time and RSS of processes whose command line contains --cpu-match and that
started after --since, plus tegrastats (GPU load, RAM).
"""
import json
import os
import subprocess
import sys
import threading
import time

import psutil
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy, DurabilityPolicy
from geometry_msgs.msg import TwistStamped
from sensor_msgs.msg import CameraInfo
from std_msgs.msg import String
from vision_msgs.msg import Detection2DArray

seconds, out = float(sys.argv[1]), sys.argv[2]
match = sys.argv[sys.argv.index('--cpu-match')+1] if '--cpu-match' in sys.argv else None
since = float(sys.argv[sys.argv.index('--since')+1]) if '--since' in sys.argv else 0.
skip_info = '--no-camera-info' in sys.argv

rclpy.init()
node = Node('track_fly_latency_probe')
qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=50,
                 durability=DurabilityPolicy.VOLATILE)
log = {'camera_info': [], 'detections': [], 'measurements': [], 'target': [], 'status': [], 'cmd': []}
subscribed = set()


def stamp_of(header):
    return header.stamp.sec*1_000_000_000 + header.stamp.nanosec


def add(kind, topic, msg_type, handler):
    if topic in subscribed:
        return
    subscribed.add(topic)
    node.create_subscription(msg_type, topic, handler, qos)
    print('subscribed', kind, topic, flush=True)


def discover():
    for topic, types in node.get_topic_names_and_types():
        t = types[0]
        if t == 'sensor_msgs/msg/CameraInfo' and not skip_info and 'track_fly' in topic:
            add('camera_info', topic, CameraInfo, lambda m, tp=topic: log['camera_info'].append(
                (time.monotonic_ns(), time.time_ns(), stamp_of(m.header), tp)))
        elif t == 'vision_msgs/msg/Detection2DArray' and topic.endswith('/detections'):
            add('detections', topic, Detection2DArray, lambda m: log['detections'].append(
                (time.monotonic_ns(), time.time_ns(), stamp_of(m.header), len(m.detections))))
        elif t == 'std_msgs/msg/String' and topic.endswith('/measurements'):
            def on_meas(m):
                now, wall = time.monotonic_ns(), time.time_ns()
                d = json.loads(m.data)
                log['measurements'].append((now, wall, d.get('stamp_ns'),
                                            sum(1 for x in d.get('measurements', []) if x.get('position'))))
            add('measurements', topic, String, on_meas)
        elif t == 'std_msgs/msg/String' and topic.endswith('/target') and 'track_fly' in topic:
            def on_target(m):
                now, wall = time.monotonic_ns(), time.time_ns()
                d = json.loads(m.data)
                tg = d.get('target') or {}
                log['target'].append((now, wall, d.get('stamp_ns'), d.get('last_measurement_stamp_ns'),
                                      tg.get('status'), tg.get('last_observed_ns')))
            add('target', topic, String, on_target)
        elif topic == '/track_fly/shadow/status':
            def on_status(m):
                now, wall = time.monotonic_ns(), time.time_ns()
                d = json.loads(m.data)
                log['status'].append((now, wall, d.get('stamp_ns'), d.get('state'), d.get('map_ms'), d.get('plan_ms'),
                                      len(m.data)))
            add('status', topic, String, on_status)
        elif topic == '/track_fly/shadow/cmd_vel':
            add('cmd', topic, TwistStamped, lambda m: log['cmd'].append(
                (time.monotonic_ns(), time.time_ns(), stamp_of(m.header), m.twist.linear.x, m.twist.linear.y,
                 m.twist.angular.z)))


resources = {'processes': {}, 'tegrastats': []}
stop = threading.Event()


def sample_processes():
    first = {}
    while not stop.is_set():
        for p in psutil.process_iter(['pid', 'cmdline', 'create_time']):
            try:
                cmd = ' '.join(p.info['cmdline'] or [])
                if not match or match not in cmd or p.info['create_time'] < since or p.pid == os.getpid():
                    continue
                t = p.cpu_times()
                rss = p.memory_info().rss
                key = str(p.pid)
                name = next((a.split('__node:=')[1] for a in p.info['cmdline'] if '__node:=' in a), None) or \
                    os.path.basename(p.info['cmdline'][1] if len(p.info['cmdline']) > 1 and
                                     p.info['cmdline'][0].endswith('python3') else p.info['cmdline'][0])
                entry = resources['processes'].setdefault(key, {'name': name, 'cmd': cmd[:200], 'rss_max_mb': 0})
                if key not in first:
                    first[key] = (time.monotonic(), t.user+t.system)
                entry['cpu_pct'] = 100*((t.user+t.system)-first[key][1])/max(1e-3, time.monotonic()-first[key][0])
                entry['rss_max_mb'] = max(entry['rss_max_mb'], rss/2**20)
                entry['threads'] = p.num_threads()
            except (psutil.Error, IndexError):
                continue
        stop.wait(2.)


def sample_tegra():
    proc = subprocess.Popen(['tegrastats', '--interval', '1000'], stdout=subprocess.PIPE, text=True)
    for line in proc.stdout:
        resources['tegrastats'].append(line.strip())
        if stop.is_set():
            break
    proc.terminate()


threads = [threading.Thread(target=sample_tegra, daemon=True)]
if match:
    threads.append(threading.Thread(target=sample_processes, daemon=True))
for t in threads:
    t.start()
start = time.monotonic()
last_discover = 0.
while time.monotonic()-start < seconds:
    if time.monotonic()-last_discover > 2.:
        discover()
        last_discover = time.monotonic()
    rclpy.spin_once(node, timeout_sec=.02)
stop.set()
json.dump({'log': log, 'resources': resources, 'topics': sorted(subscribed),
           'loadavg': os.getloadavg()}, open(out, 'w'))
print({k: len(v) for k, v in log.items()})
node.destroy_node()
rclpy.shutdown()
