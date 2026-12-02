#!/usr/bin/env python3
"""A fixed vehicle pose for a LiDAR test on the bench: track_fly_world -> base_link at height --z, level, heading 0,
on /track_fly/vehicle/odometry at 50 Hz. The adapter needs a pose to place each scan in the world.

Run it on an ISOLATED domain only (ROS_DOMAIN_ID=96): on the drone's graph (0) a stack could take it for the
vehicle's pose. It refuses to start on domain 0.
"""
import argparse
import os

import rclpy
from nav_msgs.msg import Odometry
from rclpy.qos import qos_profile_sensor_data


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--z', type=float, default=0.95)
    a = ap.parse_args()
    if os.environ.get('ROS_DOMAIN_ID', '0') in ('', '0'):
        raise SystemExit('refusing to publish a bench pose on ROS domain 0 (the drone\'s graph): set ROS_DOMAIN_ID')
    rclpy.init()
    node = rclpy.create_node('bench_pose')
    pub = node.create_publisher(Odometry, '/track_fly/vehicle/odometry', qos_profile_sensor_data)

    def tick():
        m = Odometry()
        m.header.stamp = node.get_clock().now().to_msg()
        m.header.frame_id, m.child_frame_id = 'track_fly_world', 'base_link'
        m.pose.pose.position.z = float(a.z)
        m.pose.pose.orientation.w = 1.0
        pub.publish(m)

    node.create_timer(0.02, tick)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
