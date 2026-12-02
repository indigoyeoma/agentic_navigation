"""Opt-in timestamped world-cloud adapter; not a mapping or flight bridge.

Input points must already be motion compensated. This node performs a single
rigid transform at cloud time and emits a time-matched odometry sample for
inspection. Separate DDS topics do not guarantee downstream pairing/order.
"""
from collections import deque
from copy import deepcopy
import math

import numpy as np
from nav_msgs.msg import Odometry
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import PointCloud2, PointField
from sensor_msgs_py import point_cloud2
from tf2_ros import Buffer, TransformException, TransformListener

from .types import RigidTransform, valid_frame, valid_ns


def stamp_ns(header):
    sec, ns = header.stamp.sec, header.stamp.nanosec
    stamp = sec * 1_000_000_000 + ns
    if not 0 <= ns < 1_000_000_000 or not valid_ns(stamp) or not valid_frame(header.frame_id):
        raise ValueError('invalid message header')
    return stamp


def check_odometry(msg, *, world_frame, body_frame):
    stamp = stamp_ns(msg.header)
    if msg.header.frame_id != world_frame or msg.child_frame_id != body_frame:
        raise ValueError('odometry frame or child frame mismatch')
    p, q, v = msg.pose.pose.position, msg.pose.pose.orientation, msg.twist.twist
    RigidTransform((p.x, p.y, p.z), (q.x, q.y, q.z, q.w))
    if not all(math.isfinite(x) for x in
               (v.linear.x, v.linear.y, v.linear.z, v.angular.x, v.angular.y, v.angular.z,
                *msg.pose.covariance, *msg.twist.covariance)):
        raise ValueError('nonfinite odometry')
    return stamp


def world_cloud(msg, transform, world_frame, *, max_points=100_000, max_bytes=32_000_000):
    """Validate a bounded XYZ cloud and return transformed float32 XYZ only.

    Supports big/little endian and row padding. Nonfinite returns are omitted;
    an entirely invalid/empty cloud is rejected. Extra fields are discarded.
    """
    stamp_ns(msg.header)
    if not valid_frame(world_frame) or not isinstance(transform, RigidTransform):
        raise ValueError('valid world frame and rigid transform required')
    w, h, step, row = msg.width, msg.height, msg.point_step, msg.row_step
    if (not 0 < w <= max_points or not 0 < h <= max_points or w*h > max_points or
            not 12 <= step <= 256 or row < w*step or row*h > max_bytes or len(msg.data) != row*h):
        raise ValueError('invalid or oversized cloud layout')
    offsets = []
    for name in ('x', 'y', 'z'):
        matches = [f for f in msg.fields if f.name == name]
        if (len(matches) != 1 or matches[0].datatype != PointField.FLOAT32 or
                matches[0].count != 1 or matches[0].offset + 4 > step):
            raise ValueError('expected unique float32 XYZ fields')
        offsets.append(matches[0].offset)
    if any(abs(a-b) < 4 for i, a in enumerate(offsets) for b in offsets[i+1:]):
        raise ValueError('overlapping XYZ fields')
    endian = '>f4' if msg.is_bigendian else '<f4'
    try:
        xyz = np.column_stack([np.ndarray((h, w), dtype=endian, buffer=msg.data,
                   offset=offset, strides=(row, step)).reshape(-1) for offset in offsets]).astype(np.float64)
    except (ValueError, TypeError, BufferError) as exc:
        raise ValueError('malformed point cloud buffer') from exc
    xyz = xyz[np.isfinite(xyz).all(axis=1)]
    if not len(xyz):
        raise ValueError('cloud has no finite returns')
    # Vectorized unit-quaternion rotation; input is sensor frame, output world.
    q = np.asarray(transform.rotation[:3])
    cross = 2 * np.cross(q, xyz)
    transformed = xyz + transform.rotation[3]*cross + np.cross(q, cross) + transform.translation
    if not np.isfinite(transformed).all() or np.max(np.abs(transformed)) > np.finfo(np.float32).max:
        raise ValueError('transformed cloud is not representable')
    header = deepcopy(msg.header)
    header.frame_id = world_frame
    return point_cloud2.create_cloud_xyz32(header, np.asarray(transformed, dtype=np.float32))


class CloudReadOnly(Node):
    def __init__(self):
        super().__init__('track_fly_cloud_read_only')
        self.declare_parameter('enabled', False)
        self.declare_parameter('registration_validated', False)
        self.declare_parameter('deskew_validated', False)
        for name in ('cloud_topic', 'odometry_topic', 'sensor_frame', 'body_frame', 'world_frame'):
            self.declare_parameter(name, '')
        self.declare_parameter('max_age_ms', 200)
        self.declare_parameter('max_odom_delta_ms', 25)
        self._active = self.get_parameter('enabled').value is True
        if not self._active:
            self.get_logger().info('cloud adapter disabled; no sensor interfaces created')
            return
        if not (self.get_parameter('registration_validated').value is True and
                self.get_parameter('deskew_validated').value is True):
            raise ValueError('explicit frame-registration and cloud deskew attestations required')
        values = {n: self.get_parameter(n).value for n in
                  ('cloud_topic', 'odometry_topic', 'sensor_frame', 'body_frame', 'world_frame')}
        if (not all(isinstance(x, str) and x for x in values.values()) or
                not all(valid_frame(values[n]) for n in ('sensor_frame', 'body_frame', 'world_frame'))):
            raise ValueError('input topics and frame names must be configured')
        self.sensor, self.body, self.world = values['sensor_frame'], values['body_frame'], values['world_frame']
        age, delta = self.get_parameter('max_age_ms').value, self.get_parameter('max_odom_delta_ms').value
        if type(age) is not int or not 1 <= age <= 1000 or type(delta) is not int or not 0 <= delta <= age:
            raise ValueError('invalid freshness bounds')
        self.max_age_ns, self.max_delta_ns = age*1_000_000, delta*1_000_000
        self.odometry = deque(maxlen=32)
        self.last_odom = self.last_cloud = 0
        self.buffer = Buffer(node=self)
        self.listener = TransformListener(self.buffer, self, spin_thread=False)
        self.cloud_pub = self.create_publisher(PointCloud2, '~/world_cloud', 1)
        self.odom_pub = self.create_publisher(Odometry, '~/paired_odometry', 1)
        self.create_subscription(Odometry, values['odometry_topic'], self.on_odom, qos_profile_sensor_data)
        self.create_subscription(PointCloud2, values['cloud_topic'], self.on_cloud, qos_profile_sensor_data)

    def reject(self, exc):
        self.get_logger().warning(f'cloud/odometry observation dropped: {exc}')

    def on_odom(self, msg):
        try:
            stamp = check_odometry(msg, world_frame=self.world, body_frame=self.body)
            now = self.get_clock().now().nanoseconds
            if stamp <= self.last_odom or not 0 <= now-stamp <= self.max_age_ns:
                raise ValueError('stale, future or out-of-order odometry')
            self.odometry.append(deepcopy(msg))
            self.last_odom = stamp
        except ValueError as exc:
            self.reject(exc)

    def on_cloud(self, msg):
        try:
            stamp = stamp_ns(msg.header)
            now = self.get_clock().now().nanoseconds
            if (msg.header.frame_id != self.sensor or stamp <= self.last_cloud or
                    not 0 <= now-stamp <= self.max_age_ns):
                raise ValueError('wrong frame, stale, future or out-of-order cloud')
            candidates = [o for o in self.odometry if 0 <= now-stamp_ns(o.header) <= self.max_age_ns and
                          abs(stamp_ns(o.header)-stamp) <= self.max_delta_ns]
            if not candidates:
                raise ValueError('no fresh time-matched odometry')
            odom = min(candidates, key=lambda o: (abs(stamp_ns(o.header)-stamp), stamp_ns(o.header)))
            tf = self.buffer.lookup_transform(self.world, self.sensor,
                    Time.from_msg(msg.header.stamp), timeout=Duration(seconds=0))
            t, q = tf.transform.translation, tf.transform.rotation
            rigid = RigidTransform((t.x, t.y, t.z), (q.x, q.y, q.z, q.w))
            output = world_cloud(msg, rigid, self.world)
            # These are separate topics, not an atomic mapping observation.
            self.odom_pub.publish(odom)
            self.cloud_pub.publish(output)
            self.last_cloud = stamp
        except (ValueError, TypeError, TransformException) as exc:
            self.reject(exc)


def main(args=None):
    from .ros_runtime import run_node
    run_node(CloudReadOnly, args=args)
