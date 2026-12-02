"""Livox MID-360 adapter: sensor-frame clouds -> filtered world-frame clouds.

Input   ``/livox/lidar``                    sensor_msgs/PointCloud2 from ``livox_ros_driver2``
        ``/track_fly/vehicle/odometry``     nav_msgs/Odometry (validated vehicle pose)
Output  ``/track_fly/lidar/world_cloud``    sensor_msgs/PointCloud2, float32 x y z in ``track_fly_world``
        ``/track_fly/lidar/sensor_origin``  geometry_msgs/PointStamped, LiDAR origin in the world at that stamp
        ``/track_fly/lidar/status``         std_msgs/String JSON
        ``/track_fly/lidar/ground``         std_msgs/String JSON (``track_fly.ground.v1``): ground height
                                            around the vehicle, from each scan (ground_estimate.py)

Each point is transformed with the vehicle pose interpolated at its own time
(the driver's per-point ``timestamp``, in 5 ms segments; ``deskew``), or, for a
cloud without per-point times, with the pose at the middle of its scan (the
driver stamps the first point), and the LiDAR mount from
``vehicle_mounts.yaml``. The published cloud keeps the scan's middle as its
stamp and ``sensor_origin`` is the LiDAR there. A cloud whose poses have not
arrived yet waits for the next odometry message; it is never transformed with
a stale or guessed pose. When the autopilot reports an estimator reset
(``reset_count`` in the vehicle status) the pose history is cleared, so no
scan is interpolated across the jump. Read-only: sensor data in, sensor data
out.
"""
import array
import json
import time

from geometry_msgs.msg import PointStamped
from nav_msgs.msg import Odometry
import numpy as np
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import String

from .livox_cloud import (CloudLayout, PoseBuffer, compose, deskew_transform, keep_mask, parse_point_times,
                          parse_points, point_offsets_ns, resolve_stamp, scan_midpoint_ns, transform_points)
from .mounts import load_mounts
from .ground_estimate import SCHEMA as GROUND_SCHEMA, GroundTracker, estimate_ground
from .types import RigidTransform

WORLD_FRAME = 'track_fly_world'
BODY_FRAME = 'base_link'


def cloud_layout(msg):
    return CloudLayout(int(msg.width), int(msg.height), int(msg.point_step), int(msg.row_step),
                       bool(msg.is_bigendian),
                       tuple((f.name, int(f.offset), int(f.datatype), int(f.count)) for f in msg.fields))


def xyz_cloud_message(xyz, stamp, frame_id):
    xyz = np.ascontiguousarray(xyz, dtype='<f4')
    out = PointCloud2()
    out.header.stamp = stamp
    out.header.frame_id = frame_id
    out.height, out.width = 1, int(xyz.shape[0])
    out.fields = [PointField(name=name, offset=4*i, datatype=PointField.FLOAT32, count=1)
                  for i, name in enumerate('xyz')]
    out.is_bigendian = False
    out.point_step, out.row_step = 12, 12*int(xyz.shape[0])
    out.is_dense = True
    out.data = array.array('B', xyz.tobytes())
    return out


def ns_to_stamp(stamp_ns):
    from builtin_interfaces.msg import Time
    return Time(sec=stamp_ns // 1_000_000_000, nanosec=stamp_ns % 1_000_000_000)


class LivoxAdapter(Node):
    def __init__(self):
        super().__init__('track_fly_livox')
        self.declare_parameter('enabled', False)
        self.declare_parameter('cloud_topic', '/livox/lidar')
        self.declare_parameter('odometry_topic', '/track_fly/vehicle/odometry')
        self.declare_parameter('status_topic', '/track_fly/vehicle/status')   # '' ignores estimator resets
        # Move each point with the pose at its own time when the cloud has per-point times.
        self.declare_parameter('deskew', True)
        # Measure the ground height around the vehicle in every scan (/track_fly/lidar/ground).
        self.declare_parameter('ground_estimate', True)
        self.declare_parameter('mounts_file', '')
        self.declare_parameter('lidar_frame', '')            # '' accepts the mount's frame name
        self.declare_parameter('min_range_m', .3)            # MID-360 blind zone is 0.1 m; airframe is larger
        self.declare_parameter('max_range_m', 40.)
        self.declare_parameter('self_box_m', [-.75, .75, -.75, .75, -.6, .35])
        self.declare_parameter('max_tag_level', -1)          # -1 keeps every return
        self.declare_parameter('stamp_policy', 'auto')       # auto | sensor | arrival
        self.declare_parameter('max_pose_wait_s', .3)
        self._active = self.get_parameter('enabled').value is True
        if not self._active:
            self.get_logger().info('Livox adapter disabled; no interfaces created')
            return
        value = lambda name: self.get_parameter(name).value
        mounts_file = value('mounts_file')
        if not mounts_file:
            raise ValueError('mounts_file is required: the LiDAR pose on the vehicle must be declared')
        import yaml
        with open(mounts_file) as stream:
            mount = load_mounts(yaml.safe_load(stream))['lidar']
        self.base_from_lidar = mount.base_from_sensor
        self.lidar_frame = value('lidar_frame') or mount.frame
        self.min_range, self.max_range = float(value('min_range_m')), float(value('max_range_m'))
        box = [float(v) for v in value('self_box_m')]
        self.self_box = tuple(box) if box else None
        level = value('max_tag_level')
        self.max_tag_level = None if level < 0 else int(level)
        self.stamp_policy = value('stamp_policy')
        self.max_pose_wait_ns = int(float(value('max_pose_wait_s'))*1e9)
        self.deskew = value('deskew') is True
        resolve_stamp(1, 1, policy=self.stamp_policy)        # validates the policy name
        self.poses = PoseBuffer()
        # (stamp_ns, arrival_ns, xyz_sensor, source, scan_start_ns, offsets_ns or None)
        self._pending = None
        self._stats = dict(clouds=0, published=0, dropped_no_pose=0, rejected=0, last_rejection=None,
                           points_in=0, returns=0, points_out=0, stamp_source=None, rate_hz=None,
                           last_arrival_s=None, processing_ms=None, stamp_offset_s=None,
                           pose_resets=0, deskew='on' if self.deskew else 'off', deskewed=0,
                           deskew_fallbacks=0, scan_span_ms=None)
        self._reset_count = None
        self.ground = GroundTracker() if value('ground_estimate') is True else None
        self._stats['ground'] = None
        self.cloud_pub = self.create_publisher(PointCloud2, '/track_fly/lidar/world_cloud',
                                               qos_profile_sensor_data)
        self.origin_pub = self.create_publisher(PointStamped, '/track_fly/lidar/sensor_origin',
                                                qos_profile_sensor_data)
        self.status_pub = self.create_publisher(String, '/track_fly/lidar/status', 5)
        self.ground_pub = self.create_publisher(String, '/track_fly/lidar/ground', 5)
        self.create_subscription(Odometry, value('odometry_topic'), self.on_odometry,
                                 qos_profile_sensor_data)
        self.create_subscription(PointCloud2, value('cloud_topic'), self.on_cloud,
                                 qos_profile_sensor_data)
        if value('status_topic'):
            self.create_subscription(String, value('status_topic'), self.on_vehicle_status, 5)
        self.create_timer(1., self.on_status)
        self.get_logger().info(f"Livox adapter listening on {value('cloud_topic')} "
                               f"(frame {self.lidar_frame}, stamp policy {self.stamp_policy})")

    def _reject(self, reason):
        self._stats['rejected'] += 1
        if reason != self._stats['last_rejection']:
            self.get_logger().warning(f'LiDAR input rejected: {reason}')
        self._stats['last_rejection'] = reason

    def on_odometry(self, msg):
        if msg.header.frame_id != WORLD_FRAME or msg.child_frame_id != BODY_FRAME:
            return self._reject('odometry is not track_fly_world -> base_link')
        stamp = msg.header.stamp.sec*1_000_000_000 + msg.header.stamp.nanosec
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        try:
            self.poses.add(stamp, RigidTransform((p.x, p.y, p.z), (q.x, q.y, q.z, q.w)))
        except ValueError as exc:
            return self._reject(f'odometry: {exc}')
        if self._pending is not None:
            self._process(*self._pending)

    def on_vehicle_status(self, msg):
        """Forget every pose from before an estimator reset: the frame jumped there."""
        try:
            resets = (json.loads(msg.data).get('odometry') or {}).get('reset_count')
        except (ValueError, AttributeError):
            return
        if type(resets) is not int:
            return
        if self._reset_count is not None and resets != self._reset_count:
            self.poses.clear()
            if self.ground is not None:
                self.ground.clear()                          # heights in the old frame
            self._pending = None
            self._stats['pose_resets'] += 1
            self.get_logger().warning('vehicle estimator reset: LiDAR pose history cleared')
        self._reset_count = resets

    def on_cloud(self, msg):
        arrival_ns = self.get_clock().now().nanoseconds
        stats = self._stats
        stats['clouds'] += 1
        wall = time.monotonic()
        if stats['last_arrival_s'] is not None and wall > stats['last_arrival_s']:
            rate = 1./(wall-stats['last_arrival_s'])
            stats['rate_hz'] = rate if stats['rate_hz'] is None else .8*stats['rate_hz'] + .2*rate
        stats['last_arrival_s'] = wall
        if msg.header.frame_id != self.lidar_frame:
            return self._reject(f'cloud frame {msg.header.frame_id!r} is not {self.lidar_frame!r}')
        try:
            header_ns = msg.header.stamp.sec*1_000_000_000 + msg.header.stamp.nanosec
            start_ns, source = resolve_stamp(header_ns, arrival_ns, policy=self.stamp_policy)
            stamp_ns = scan_midpoint_ns(start_ns, arrival_ns)
            layout = cloud_layout(msg)
            xyz, tag = parse_points(msg.data, layout)
            mask = keep_mask(xyz, min_range_m=self.min_range, max_range_m=self.max_range,
                             self_box_m=self.self_box, tag=tag, max_tag_level=self.max_tag_level)
            offsets = None
            if self.deskew:
                times = parse_point_times(msg.data, layout)
                offsets = None if times is None else point_offsets_ns(times[mask], header_ns)
                if offsets is not None and len(offsets):
                    stats['scan_span_ms'] = float(offsets.max()-offsets.min())*1e-6
                stats['deskew'] = ('no per-point times' if times is None else
                                   'per-point times implausible' if offsets is None else 'on')
        except ValueError as exc:
            return self._reject(str(exc))
        stats['points_in'] = int(len(xyz))
        stats['returns'] = int((xyz != 0).any(axis=1).sum())  # the rest are "no return" shots at the origin
        stats['stamp_source'] = source
        stats['stamp_offset_s'] = (arrival_ns-header_ns)*1e-9
        if self._pending is not None:
            stats['dropped_no_pose'] += 1                    # a newer cloud replaces the waiting one
        self._pending = None
        self._process(stamp_ns, arrival_ns, xyz[mask], source, start_ns, offsets)

    def _process(self, stamp_ns, arrival_ns, xyz_sensor, source, start_ns=None, offsets=None):
        started = time.perf_counter()
        waited_out = self.get_clock().now().nanoseconds-arrival_ns > self.max_pose_wait_ns
        try:
            world_from_base = self.poses.at(stamp_ns)
        except LookupError:
            if waited_out:
                self._pending = None
                self._stats['dropped_no_pose'] += 1
            else:
                self._pending = (stamp_ns, arrival_ns, xyz_sensor, source, start_ns, offsets)
            return
        except ValueError as exc:
            self._pending = None
            self._stats['dropped_no_pose'] += 1
            return self._reject(f'no pose for the cloud time: {exc}')
        world_from_lidar = compose(world_from_base, self.base_from_lidar)
        world = None
        if offsets is not None and start_ns is not None:
            try:
                world, _ = deskew_transform(xyz_sensor, offsets, start_ns, self.poses.at, self.base_from_lidar)
                self._stats['deskewed'] += 1
            except LookupError:
                if not waited_out:                    # the end of the scan has no pose yet: wait for it
                    self._pending = (stamp_ns, arrival_ns, xyz_sensor, source, start_ns, offsets)
                    return
                self._stats['deskew_fallbacks'] += 1
            except ValueError:
                self._stats['deskew_fallbacks'] += 1
        self._pending = None
        if world is None:
            world = transform_points(xyz_sensor, world_from_lidar)
        world = world.astype(np.float32)
        stamp = ns_to_stamp(stamp_ns)
        origin = PointStamped()
        origin.header.stamp = stamp
        origin.header.frame_id = WORLD_FRAME
        origin.point.x, origin.point.y, origin.point.z = world_from_lidar.translation
        self.origin_pub.publish(origin)                       # origin first: consumers pair by stamp
        self.cloud_pub.publish(xyz_cloud_message(world, stamp, WORLD_FRAME))
        self._stats['published'] += 1
        self._stats['points_out'] = int(len(world))
        self._update_ground(world, world_from_lidar.translation, stamp_ns)
        self._stats['processing_ms'] = (time.perf_counter()-started)*1e3

    def _update_ground(self, world, sensor_origin, stamp_ns):
        if self.ground is None:
            return
        try:
            estimate = estimate_ground(world, sensor_origin)
            if estimate is not None:
                self.ground.add(stamp_ns, estimate)
        except ValueError:
            return
        current = self.ground.current(stamp_ns)
        self._stats['ground'] = current
        if current is None:
            return
        out = String()
        out.data = json.dumps({'schema': GROUND_SCHEMA, 'frame': WORLD_FRAME, 'source': 'lidar',
                               'sensor_height_above_ground_m': float(sensor_origin[2])-current['z_m'],
                               'latest': None if estimate is None else estimate.as_dict(), **current})
        self.ground_pub.publish(out)

    def on_status(self):
        stats = dict(self._stats)
        age = None if stats['last_arrival_s'] is None else time.monotonic()-stats['last_arrival_s']
        stats.pop('last_arrival_s')
        out = String()
        out.data = json.dumps({'schema': 'track_fly.lidar_status.v1',
                               'streaming': age is not None and age < 1., 'age_s': age, **stats})
        self.status_pub.publish(out)


def main(args=None):
    from .ros_runtime import run_node
    run_node(LivoxAdapter, args=args)
