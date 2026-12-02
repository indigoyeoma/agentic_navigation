#!/usr/bin/env python3
"""Feeds the Livox adapter a vehicle pose and measures what it publishes (for run_adapter_loopback.sh).

Publishes world <- base_link odometry at 200 Hz (stamped now, turning at 0.8 rad/s), and records for
--duration-s: world clouds (rate, points, now - stamp), the adapter's status, and the ground messages.
"""
import argparse
import json
import math
import time

import rclpy
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2
from std_msgs.msg import String


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--duration-s', type=float, default=15.)
    parser.add_argument('--out', required=True)
    a = parser.parse_args()
    rclpy.init()
    node = rclpy.create_node('adapter_probe')
    odom = node.create_publisher(Odometry, '/track_fly/vehicle/odometry', qos_profile_sensor_data)
    clouds, statuses, grounds = [], [], []
    start = time.monotonic()

    def tick():
        now = node.get_clock().now()
        yaw = .8*(time.monotonic()-start)
        m = Odometry()
        m.header.stamp = now.to_msg()
        m.header.frame_id, m.child_frame_id = 'track_fly_world', 'base_link'
        m.pose.pose.position.z = 1.5
        m.pose.pose.orientation.z, m.pose.pose.orientation.w = math.sin(yaw/2), math.cos(yaw/2)
        odom.publish(m)

    def on_cloud(msg):
        now = node.get_clock().now().nanoseconds
        stamp = msg.header.stamp.sec*1_000_000_000 + msg.header.stamp.nanosec
        clouds.append(dict(t=time.monotonic()-start, points=msg.width, age_ms=(now-stamp)*1e-6))

    node.create_timer(.005, tick)
    node.create_subscription(PointCloud2, '/track_fly/lidar/world_cloud', on_cloud, qos_profile_sensor_data)
    node.create_subscription(String, '/track_fly/lidar/status', lambda m: statuses.append(json.loads(m.data)), 5)
    node.create_subscription(String, '/track_fly/lidar/ground', lambda m: grounds.append(json.loads(m.data)), 5)
    while time.monotonic()-start < a.duration_s:
        rclpy.spin_once(node, timeout_sec=.05)
    steady = [c for c in clouds if c['t'] > 2.]
    span = (steady[-1]['t']-steady[0]['t']) if len(steady) > 1 else 0.
    ages = sorted(c['age_ms'] for c in steady)
    result = dict(clouds=len(clouds), rate_hz=(len(steady)-1)/span if span else 0.,
                  points_p50=sorted(c['points'] for c in steady)[len(steady)//2] if steady else 0,
                  stamp_age_ms_p50=ages[len(ages)//2] if ages else None, grounds=len(grounds),
                  status=statuses[-1] if statuses else None)
    with open(a.out, 'w') as stream:
        json.dump(result, stream, indent=1)
    node.destroy_node()
    rclpy.shutdown()


if __name__ == '__main__':
    main()
