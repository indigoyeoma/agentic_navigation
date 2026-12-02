#!/usr/bin/env python3
"""Copy PointCloud2 topics from one ROS domain to another, one way, and nothing else.

    python3 scripts/native_drivers/cloud_relay.py --from-domain 96 --to-domain 0 \\
        [--pair /track_fly/lidar/world_cloud=/track_fly/lidar/voxel_cloud ...]

(by default the scan's voxel cloud, the voxel world, the 2D flight band and the vehicle position; all but the
first under the same names on the other side)

Used to show the live LiDAR test (live_lidar.launch.py on an isolated domain, with lidar_view.py's fixed bench pose)
on the lab console (Record > Live topics draws any PointCloud2 on the drone's graph, domain 0). Only the named clouds
cross: the bench pose and the statuses stay on the isolated domain, so nothing on the drone's
graph can take the test pose for the vehicle's. Messages are passed as serialised bytes (not decoded). Point clouds
only; an output name containing "mavros" is refused.
"""
import argparse

import rclpy
from rclpy.executors import SingleThreadedExecutor
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--from-domain', type=int, required=True)
    ap.add_argument('--to-domain', type=int, required=True)
    ap.add_argument('--pair', action='append', metavar='IN=OUT',
                    help='a PointCloud2 topic to copy and its name on the other side (repeatable)')
    a = ap.parse_args()
    pairs = [p.split('=', 1) for p in (a.pair or ['/track_fly/lidar/world_cloud=/track_fly/lidar/voxel_cloud',
                                                  '/track_fly/lidar/voxel_world=/track_fly/lidar/voxel_world',
                                                  '/track_fly/lidar/flight_band=/track_fly/lidar/flight_band',
                                                  '/track_fly/lidar/vehicle_position=/track_fly/lidar/vehicle_position'])]
    for src, out in pairs:
        if 'mavros' in out.lower() or not out.startswith('/') or not src.startswith('/'):
            raise SystemExit(f'refusing {src}={out}: absolute names only, and never under mavros')
    if a.from_domain == a.to_domain:
        raise SystemExit('the two domains must differ')
    ctx_in, ctx_out = rclpy.Context(), rclpy.Context()
    rclpy.init(context=ctx_in, domain_id=a.from_domain)
    rclpy.init(context=ctx_out, domain_id=a.to_domain)
    n_in = rclpy.create_node('cloud_relay_in', context=ctx_in)
    n_out = rclpy.create_node('cloud_relay_out', context=ctx_out)
    for src, out in pairs:
        pub = n_out.create_publisher(PointCloud2, out, qos_profile_sensor_data)
        n_in.create_subscription(PointCloud2, src, pub.publish, qos_profile_sensor_data, raw=True)
        print(f'relaying {src} (domain {a.from_domain}) -> {out} (domain {a.to_domain})', flush=True)
    ex = SingleThreadedExecutor(context=ctx_in)
    ex.add_node(n_in)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass
    finally:
        n_in.destroy_node()
        n_out.destroy_node()
        rclpy.shutdown(context=ctx_in)
        rclpy.shutdown(context=ctx_out)


if __name__ == '__main__':
    main()
