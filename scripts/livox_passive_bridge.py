#!/usr/bin/env python3
"""The MID-360 without the lab console's driver: listen to what the LiDAR already sends, publish it as ROS.

A powered MID-360 streams its points and IMU samples by UDP to the host address it was configured with
(here 192.168.1.89, ports 56301 and 56401) whether or not anything listens. The lab console's driver is the
normal listener. When that driver is not receiving (it does not recover if the LiDAR had no power or no link
when the console started; the console page's "Stop sensors / Start sensors" restarts it), this script takes
its place for a test:

    source env.sh
    python3 scripts/livox_passive_bridge.py                       # /agentic_nav/livox/lidar and .../imu
    python3 scripts/livox_passive_bridge.py --check 5             # no ROS: 5 s of statistics, then exit

It only listens. It never sends a packet to the LiDAR (no handshake, no mode or address change), and it
cannot run beside the console's driver: both need the same two ports, and this script exits if they are taken.
The messages have the layout and conventions of livox_ros_driver2's PointCloud2 output, which the rest of
the stack was written against: 26-byte points (x, y, z, intensity float32; tag, line uint8; timestamp float64
in ns), "no return" shots as (0, 0, 0), frame livox_frame, one cloud per 100 ms of LiDAR time, stamps in the
LiDAR's own clock (time since it was powered, when it is not synchronised), IMU acceleration in g.

Wire format (Livox SDK2, LivoxLidarEthernetPacket, little endian, packed): version u8, length u16,
time_interval u16 (0.1 us for the whole packet), dot_num u16, udp_cnt u16, frame_cnt u8, data_type u8
(0 IMU, 1 Cartesian 32-bit mm), time_type u8, 12 reserved, crc32 u32, timestamp u64 ns, then the data:
96 points of (x, y, z int32 mm, reflectivity u8, tag u8), or one IMU sample of 6 float32 (gyro rad/s, acc g).
Checked against the live sensor on 2026-11-13: 2,086 point packets/s of 1,380 bytes (200,256 points/s),
201 IMU packets/s of 60 bytes, acceleration 0.988 g on -z (the sensor is mounted upside down).
"""
from __future__ import annotations

import argparse
import socket
import struct
import threading
import time

import numpy as np

HEADER = struct.Struct("<BHHHHBBB12xIQ")          # 36 bytes
POINT = np.dtype([("x", "<i4"), ("y", "<i4"), ("z", "<i4"), ("reflectivity", "u1"), ("tag", "u1")])
CLOUD = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("intensity", "<f4"), ("tag", "u1"), ("line", "u1"),
                  ("timestamp", "<f8")])
SCAN_NS = 100_000_000
assert HEADER.size == 36 and POINT.itemsize == 14 and CLOUD.itemsize == 26


def parse_points(packet: bytes):
    """One point packet as (first point's time in ns, CLOUD array), or None when it is not one."""
    if len(packet) < HEADER.size:
        return None
    _ver, length, interval, dots, _cnt, _frame, dtype, _ttype, _crc, ts = HEADER.unpack_from(packet)
    if dtype != 1 or length != len(packet) or len(packet) != HEADER.size + dots * POINT.itemsize or dots == 0:
        return None
    raw = np.frombuffer(packet, POINT, count=dots, offset=HEADER.size)
    out = np.empty(dots, CLOUD)
    out["x"], out["y"], out["z"] = raw["x"] * 1e-3, raw["y"] * 1e-3, raw["z"] * 1e-3
    out["intensity"], out["tag"], out["line"] = raw["reflectivity"], raw["tag"], 0
    out["timestamp"] = ts + np.arange(dots) * (interval * 100.0 / dots)
    return ts, out


def parse_imu(packet: bytes):
    """One IMU packet as (time in ns, gyro rad/s (3), acceleration g (3)), or None."""
    if len(packet) != HEADER.size + 24:
        return None
    head = HEADER.unpack_from(packet)
    if head[6] != 0:
        return None
    v = struct.unpack_from("<6f", packet, HEADER.size)
    return head[9], v[:3], v[3:]


def open_port(host: str, port: int) -> socket.socket:
    s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_RCVBUF, 16 << 20)
    try:
        s.bind((host, port))
    except OSError as exc:
        raise SystemExit(f"cannot listen on {host}:{port} ({exc.strerror}). If the lab console's LiDAR driver is "
                         "running it holds this port: use its topics (/mavros/livox/...) instead.") from None
    s.settimeout(0.5)
    return s


class Bridge:
    def __init__(self, host, point_port, imu_port, on_cloud=None, on_imu=None):
        self.points, self.imu = open_port(host, point_port), open_port(host, imu_port)
        self.on_cloud, self.on_imu = on_cloud, on_imu
        self.stop = threading.Event()
        self.n = {"point_packets": 0, "points": 0, "returns": 0, "clouds": 0, "imu": 0, "bad": 0, "late": 0}
        self.last_imu = None
        self.cloud_sizes: list = []
        self.threads = [threading.Thread(target=self._points_loop, daemon=True),
                        threading.Thread(target=self._imu_loop, daemon=True)]

    def start(self):
        for t in self.threads:
            t.start()
        return self

    def close(self):
        self.stop.set()
        for t in self.threads:
            t.join(timeout=2)
        self.points.close()
        self.imu.close()

    def _points_loop(self):
        scan, parts = None, []
        while not self.stop.is_set():
            try:
                packet = self.points.recv(4096)
            except socket.timeout:
                continue
            except OSError:
                break
            got = parse_points(packet)
            if got is None:
                self.n["bad"] += 1
                continue
            ts, pts = got
            self.n["point_packets"] += 1
            self.n["points"] += len(pts)
            k = ts // SCAN_NS
            if scan is None:
                scan = k + 1                       # start at the next whole scan
            if k < scan:
                if parts:                          # a packet from before the scan being collected
                    self.n["late"] += 1
                continue
            if k > scan:                           # the scan is complete: publish it
                if parts:
                    cloud = np.concatenate(parts)
                    self.n["clouds"] += 1
                    self.n["returns"] += int(np.count_nonzero(cloud["x"]) or 0)
                    self.cloud_sizes.append(len(cloud))
                    del self.cloud_sizes[:-200]
                    if self.on_cloud is not None:
                        self.on_cloud(int(scan * SCAN_NS), cloud)
                scan, parts = k, []
            parts.append(pts)

    def _imu_loop(self):
        while not self.stop.is_set():
            try:
                packet = self.imu.recv(256)
            except socket.timeout:
                continue
            except OSError:
                break
            got = parse_imu(packet)
            if got is None:
                self.n["bad"] += 1
                continue
            self.n["imu"] += 1
            self.last_imu = got
            if self.on_imu is not None:
                self.on_imu(*got)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--host", default="192.168.1.89", help="this computer's address on the LiDAR's network")
    ap.add_argument("--point-port", type=int, default=56301)
    ap.add_argument("--imu-port", type=int, default=56401)
    ap.add_argument("--lidar-topic", default="/agentic_nav/livox/lidar")
    ap.add_argument("--imu-topic", default="/agentic_nav/livox/imu")
    ap.add_argument("--frame", default="livox_frame")
    ap.add_argument("--check", type=float, metavar="S", help="no ROS: listen this long, print statistics, exit")
    args = ap.parse_args()

    if args.check:
        b = Bridge(args.host, args.point_port, args.imu_port).start()
        time.sleep(args.check)
        b.close()
        n, s = b.n, args.check
        print(f"points: {n['point_packets'] / s:.0f} packets/s, {n['points'] / s:.0f} points/s, {n['clouds']} scans of "
              f"{min(b.cloud_sizes, default=0)}-{max(b.cloud_sizes, default=0)} points, "
              f"{100 * n['returns'] / max(1, sum(b.cloud_sizes)):.0f}% with a return; IMU {n['imu'] / s:.1f} Hz; "
              f"bad packets {n['bad']}, late {n['late']}")
        if b.last_imu is not None:
            ts, gyro, acc = b.last_imu
            print(f"IMU: LiDAR clock {ts * 1e-9:.1f} s, acceleration ({acc[0]:.3f}, {acc[1]:.3f}, {acc[2]:.3f}) g "
                  f"(norm {np.linalg.norm(acc):.3f}), gyro ({gyro[0]:.4f}, {gyro[1]:.4f}, {gyro[2]:.4f}) rad/s")
        return

    import rclpy
    from builtin_interfaces.msg import Time
    from rclpy.qos import QoSProfile, ReliabilityPolicy
    from sensor_msgs.msg import Imu, PointCloud2, PointField
    rclpy.init()
    node = rclpy.create_node("livox_passive_bridge")
    cloud_pub = node.create_publisher(PointCloud2, args.lidar_topic, QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE))
    imu_pub = node.create_publisher(Imu, args.imu_topic, QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE))
    fields = [PointField(name=k, offset=o, datatype=d, count=1) for k, o, d in (
        ("x", 0, PointField.FLOAT32), ("y", 4, PointField.FLOAT32), ("z", 8, PointField.FLOAT32),
        ("intensity", 12, PointField.FLOAT32), ("tag", 16, PointField.UINT8), ("line", 17, PointField.UINT8),
        ("timestamp", 18, PointField.FLOAT64))]

    def stamp(ns):
        return Time(sec=int(ns // 1_000_000_000), nanosec=int(ns % 1_000_000_000))

    def on_cloud(start_ns, cloud):
        m = PointCloud2()
        m.header.stamp, m.header.frame_id = stamp(start_ns), args.frame
        m.height, m.width, m.fields = 1, len(cloud), fields
        m.is_bigendian, m.point_step, m.row_step, m.is_dense = False, CLOUD.itemsize, CLOUD.itemsize * len(cloud), True
        m.data = cloud.tobytes()
        cloud_pub.publish(m)

    def on_imu(ns, gyro, acc):
        m = Imu()
        m.header.stamp, m.header.frame_id = stamp(ns), args.frame
        m.angular_velocity.x, m.angular_velocity.y, m.angular_velocity.z = (float(v) for v in gyro)
        m.linear_acceleration.x, m.linear_acceleration.y, m.linear_acceleration.z = (float(v) for v in acc)
        imu_pub.publish(m)

    b = Bridge(args.host, args.point_port, args.imu_port, on_cloud, on_imu).start()
    print(f"listening on {args.host}:{args.point_port} and :{args.imu_port}; publishing {args.lidar_topic} and "
          f"{args.imu_topic} (nothing is sent to the LiDAR)", flush=True)
    last, t0 = dict(b.n), time.time()
    try:
        while rclpy.ok():
            time.sleep(5.0)
            now, n = time.time(), dict(b.n)
            print(f"{(n['clouds'] - last['clouds']) / (now - t0):.1f} scans/s, {(n['imu'] - last['imu']) / (now - t0):.0f} "
                  f"IMU/s, bad packets {n['bad']}, late {n['late']}", flush=True)
            last, t0 = n, now
    except KeyboardInterrupt:
        pass
    finally:
        b.close()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
