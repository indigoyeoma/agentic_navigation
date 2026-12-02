#!/usr/bin/env python3
"""Score a MID-360 driver's stamps against mid360_emulator.py's truth (subscribe only).

Reads the clouds and IMU samples a driver publishes from emulator packets, recovers each point's true
capture time from what the emulator encoded into it (packet sequence in x, point index in y; IMU sequence
in acc_x), and reports how far the published times are from the truth:

  cloud header stamp   - true time of the cloud's first point
  point timestamp      - true time, for the first and last point of every cloud
  IMU header stamp     - true time of the sample

Also checks the contract livox_adapter relies on (livox_cloud.parse_points / parse_point_times /
point_offsets_ns accept every cloud) and where frames were cut (sensor-time multiples of 100 ms).

    python3 score_mid360_stamps.py --truth truth.json --duration-s 30 --out result.json
"""
import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / 'src' / 'track_fly'))


def stats_ms(values_ns):
    if not values_ns:
        return None
    v = np.asarray(values_ns, dtype=np.float64) * 1e-6
    return {'n': int(len(v)), 'p1': float(np.percentile(v, 1)), 'p50': float(np.percentile(v, 50)),
            'p95': float(np.percentile(v, 95)), 'p99': float(np.percentile(v, 99)), 'max': float(v.max()),
            'min': float(v.min()), 'spread_p1_p99': float(np.percentile(v, 99) - np.percentile(v, 1))}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--truth', required=True)
    parser.add_argument('--duration-s', type=float, default=30.)
    parser.add_argument('--cloud-topic', default='/livox/lidar')
    parser.add_argument('--imu-topic', default='/livox/imu')
    parser.add_argument('--status-topic', default='/track_fly/lidar_driver/status')
    parser.add_argument('--warmup-s', type=float, default=3., help='ignore the first seconds (estimate converging)')
    parser.add_argument('--out', default='')
    args = parser.parse_args()

    import rclpy
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Imu, PointCloud2
    from std_msgs.msg import String
    from track_fly.livox_cloud import CloudLayout, parse_point_times, parse_points, point_offsets_ns

    def truth_of():
        with open(args.truth) as stream:
            t = json.load(stream)
        return (lambda s: t['host_at_sensor_start_ns'] + round((s - t['sensor_start_ns']) * (1. + t['drift']))), t

    rclpy.init()
    node = Node('track_fly_mid360_stamp_score')
    result = {'clouds': 0, 'imu': 0, 'contract_failures': 0, 'contract_last_error': None,
              'frame_cut_offsets_us': []}
    header_err, first_err, last_err, imu_err, points = [], [], [], [], []
    status = {}
    started = time.monotonic()
    truth = {'f': None}

    def ready():
        if truth['f'] is None and Path(args.truth).exists():
            truth['f'], truth['t'] = truth_of()
        return truth['f'] is not None and time.monotonic() - started >= args.warmup_s

    def on_cloud(msg):
        if not ready():
            return
        f, t = truth['f'], truth['t']
        layout = CloudLayout(int(msg.width), int(msg.height), int(msg.point_step), int(msg.row_step),
                             bool(msg.is_bigendian),
                             tuple((x.name, int(x.offset), int(x.datatype), int(x.count)) for x in msg.fields))
        header_ns = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        try:
            xyz, _ = parse_points(msg.data, layout)
            times = parse_point_times(msg.data, layout)
            if times is None or point_offsets_ns(times, header_ns) is None:
                raise ValueError('per-point times missing or implausible')
        except ValueError as exc:
            result['contract_failures'] += 1
            result['contract_last_error'] = str(exc)
            return
        result['clouds'] += 1
        points.append(len(xyz))

        def sensor_of(k):
            seq = int(round(xyz[k, 0] * 1000.)) - 1000
            index = int(round(xyz[k, 1] * 1000.))
            return t['sensor_start_ns'] + seq * t['point_period_ns'] + index * t['point_interval_ns']

        s0, s1 = sensor_of(0), sensor_of(len(xyz) - 1)
        header_err.append(header_ns - f(s0))
        first_err.append(times[0] - f(s0))
        last_err.append(times[-1] - f(s1))
        if len(result['frame_cut_offsets_us']) < 2000:
            result['frame_cut_offsets_us'].append((s0 % 100_000_000) / 1e3)

    def on_imu(msg):
        if not ready():
            return
        f, t = truth['f'], truth['t']
        seq = int(round(msg.linear_acceleration.x))
        stamp = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        imu_err.append(stamp - f(t['sensor_start_ns'] + seq * t['imu_period_ns']))
        result['imu'] += 1

    def on_status(msg):
        status.update(json.loads(msg.data))

    node.create_subscription(PointCloud2, args.cloud_topic, on_cloud, qos_profile_sensor_data)
    node.create_subscription(Imu, args.imu_topic, on_imu, 200)
    node.create_subscription(String, args.status_topic, on_status, 5)
    deadline = time.monotonic() + args.duration_s
    while time.monotonic() < deadline and rclpy.ok():
        rclpy.spin_once(node, timeout_sec=.1)
    cuts = result.pop('frame_cut_offsets_us')
    result.update({
        'cloud_header_minus_truth_ms': stats_ms(header_err),
        'point_first_minus_truth_ms': stats_ms(first_err),
        'point_last_minus_truth_ms': stats_ms(last_err),
        'imu_minus_truth_ms': stats_ms(imu_err),
        'points_per_cloud_p50': float(np.median(points)) if points else None,
        'frame_cut_offset_us_max': float(max(cuts)) if cuts else None,
        'driver_status': status,
    })
    text = json.dumps(result, indent=1, default=str)
    if args.out:
        Path(args.out).write_text(text)
    print(text)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
