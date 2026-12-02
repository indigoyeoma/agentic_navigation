"""Bench stand-ins for hardware that is not connected. NOT for flight.

``bench_vehicle``  publishes the topics the ArduPilot adapter would publish
                   (odometry, TF, sensor mounts, status) for a vehicle that
                   hovers at a fixed pose or flies a slow circle.
``bench_lidar``    publishes ``/livox/lidar`` in exactly the PointCloud2 layout
                   of ``livox_ros_driver2`` (26-byte points: x, y, z, intensity,
                   tag, line, timestamp) by ray-casting a MID-360-like pattern
                   against a synthetic scene of pillars, walls and ground.

They exist so the whole pipeline (camera -> detector -> tracker -> map ->
planner -> shadow command -> dashboard) can run on a desk, and so the Livox
adapter is exercised with driver-format data. Every status message they
produce says ``"source": "bench"``. Neither node commands anything.
"""
import array
import json
import math

from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
import numpy as np
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import PointCloud2, PointField
from std_msgs.msg import String
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

from .livox_cloud import compose, transform_points
from .mounts import load_mounts
from .types import RigidTransform

WORLD_FRAME = 'track_fly_world'
BODY_FRAME = 'base_link'
LIVOX_DTYPE = np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('intensity', '<f4'),
                        ('tag', 'u1'), ('line', 'u1'), ('timestamp', '<f8')])


def _load_mounts(path):
    import yaml
    with open(path) as stream:
        return load_mounts(yaml.safe_load(stream))


def _transform(parent, child, transform, stamp):
    out = TransformStamped()
    out.header.stamp, out.header.frame_id, out.child_frame_id = stamp, parent, child
    t, q = out.transform.translation, out.transform.rotation
    t.x, t.y, t.z = transform.translation
    q.x, q.y, q.z, q.w = transform.rotation
    return out


class BenchVehicle(Node):
    def __init__(self):
        super().__init__('track_fly_bench_vehicle')
        defaults = dict(enabled=False, mounts_file='', x=0., y=0., z=1.7, yaw_deg=0.,
                        orbit_radius_m=0., orbit_period_s=60., rate_hz=20.)
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        if self.get_parameter('enabled').value is not True:
            self.get_logger().info('Bench vehicle disabled')
            return
        self.p = {name: self.get_parameter(name).value for name in defaults}
        if not 5 <= self.p['rate_hz'] <= 100 or self.p['orbit_period_s'] <= 0:
            raise ValueError('rate must be 5..100 Hz and the orbit period positive')
        self.tf = TransformBroadcaster(self)
        self.static_tf = StaticTransformBroadcaster(self)
        if self.p['mounts_file']:
            stamp = self.get_clock().now().to_msg()
            self.static_tf.sendTransform([_transform(BODY_FRAME, m.frame, m.base_from_sensor, stamp)
                                          for m in _load_mounts(self.p['mounts_file']).values()])
        self.odom_pub = self.create_publisher(Odometry, '/track_fly/vehicle/odometry',
                                              qos_profile_sensor_data)
        self.status_pub = self.create_publisher(String, '/track_fly/vehicle/status', 5)
        self.t0 = self.get_clock().now().nanoseconds
        self.count = 0
        self.create_timer(1./self.p['rate_hz'], self.on_timer)
        self.get_logger().warning('Bench vehicle: synthetic pose, not an autopilot')

    def pose(self, t):
        p = self.p
        radius = float(p['orbit_radius_m'])
        yaw = math.radians(p['yaw_deg'])
        if radius <= 0:
            return (p['x'], p['y'], p['z']), yaw, (0., 0., 0.)
        w = 2*math.pi/float(p['orbit_period_s'])
        a = w*t
        position = (p['x'] + radius*math.cos(a), p['y'] + radius*math.sin(a), p['z'])
        world_velocity = (-radius*w*math.sin(a), radius*w*math.cos(a), 0.)
        c, s = math.cos(yaw), math.sin(yaw)
        return position, yaw, (c*world_velocity[0] + s*world_velocity[1],
                               -s*world_velocity[0] + c*world_velocity[1], 0.)

    def on_timer(self):
        now = self.get_clock().now()
        position, yaw, body_velocity = self.pose((now.nanoseconds-self.t0)*1e-9)
        q = (0., 0., math.sin(yaw/2), math.cos(yaw/2))
        stamp = now.to_msg()
        odom = Odometry()
        odom.header.stamp, odom.header.frame_id, odom.child_frame_id = stamp, WORLD_FRAME, BODY_FRAME
        odom.pose.pose.position.x, odom.pose.pose.position.y, odom.pose.pose.position.z = position
        o = odom.pose.pose.orientation
        o.x, o.y, o.z, o.w = q
        odom.twist.twist.linear.x, odom.twist.twist.linear.y, odom.twist.twist.linear.z = body_velocity
        self.odom_pub.publish(odom)
        self.tf.sendTransform(_transform(WORLD_FRAME, BODY_FRAME, RigidTransform(position, q), stamp))
        self.count += 1
        if self.count % max(1, int(self.p['rate_hz']/5)) == 0:
            out = String()
            out.data = json.dumps({
                'schema': 'track_fly.vehicle_status.v1', 'source': 'bench',
                'stamp_ns': now.nanoseconds, 'ok': True, 'reasons': [],
                'link': {'connected': False, 'heartbeat_age_s': None},
                'armed': False, 'guided': False, 'mode': 'BENCH', 'system_status': None,
                'battery': None, 'gps': None,
                'odometry': {'fresh': True, 'healthy': True, 'age_s': 0., 'rate_hz': self.p['rate_hz'],
                             'reset_count': 0, 'position': list(position),
                             'speed_m_s': math.hypot(*body_velocity[:2]), 'tilt_rad': 0.},
                'rejected': 0, 'last_rejection': None})
            self.status_pub.publish(out)


def default_scene(seed=7, count=14, extent=10.):
    """Pillars as (x, y, radius) scattered around the origin, none within 2 m of it."""
    rng = np.random.default_rng(seed)
    pillars = []
    while len(pillars) < count:
        x, y = rng.uniform(-extent, extent, 2)
        if math.hypot(x, y) > 2.5 and all(math.hypot(x-px, y-py) > 2.2 for px, py, _ in pillars):
            pillars.append((float(x), float(y), .22))
    return pillars


def cast_rays(origin, directions, pillars, *, wall_half_m, pillar_height_m, max_range_m):
    """Range along each world-frame unit direction to the first surface; inf for no return."""
    ox, oy, oz = origin
    dx, dy, dz = directions[:, 0], directions[:, 1], directions[:, 2]
    best = np.full(len(directions), np.inf)
    with np.errstate(divide='ignore', invalid='ignore'):
        ground = np.where(dz < -1e-6, -oz/dz, np.inf)                       # z = 0
        best = np.minimum(best, np.where(ground > 0, ground, np.inf))
        for axis_o, axis_d in ((ox, dx), (oy, dy)):                          # four walls
            for wall in (-wall_half_m, wall_half_m):
                t = (wall-axis_o)/axis_d
                best = np.minimum(best, np.where(t > 0, t, np.inf))
        horizontal = dx*dx + dy*dy
        for px, py, radius in pillars:
            rx, ry = ox-px, oy-py
            b = rx*dx + ry*dy
            disc = b*b - horizontal*(rx*rx + ry*ry - radius*radius)
            t = (-b - np.sqrt(np.where(disc >= 0, disc, np.nan)))/horizontal
            z = oz + t*dz
            hit = (disc >= 0) & (t > 0) & (z >= 0) & (z <= pillar_height_m)
            best = np.minimum(best, np.where(hit, t, np.inf))
    return np.where(best <= max_range_m, best, np.inf)


class BenchLidar(Node):
    def __init__(self):
        super().__init__('track_fly_bench_lidar')
        defaults = dict(enabled=False, mounts_file='', points_per_frame=20000, rate_hz=10.,
                        clock='host', seed=7, pillar_count=14, wall_half_m=14., pillar_height_m=5.,
                        max_range_m=40., noise_m=.02, cloud_topic='/livox/lidar')
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        if self.get_parameter('enabled').value is not True:
            self.get_logger().info('Bench LiDAR disabled')
            return
        self.p = {name: self.get_parameter(name).value for name in defaults}
        if not self.p['mounts_file'] or self.p['clock'] not in ('host', 'boot') or \
                not 100 <= self.p['points_per_frame'] <= 100000:
            raise ValueError("mounts_file is required, clock is 'host' or 'boot', 100..100000 points")
        mount = _load_mounts(self.p['mounts_file'])['lidar']
        self.frame, self.base_from_lidar = mount.frame, mount.base_from_sensor
        self.pillars = default_scene(int(self.p['seed']), int(self.p['pillar_count']))
        self.rng = np.random.default_rng(int(self.p['seed']))
        self.pose = None
        self.boot_ns = self.get_clock().now().nanoseconds
        self.pub = self.create_publisher(PointCloud2, self.p['cloud_topic'], qos_profile_sensor_data)
        self.create_subscription(Odometry, '/track_fly/vehicle/odometry', self.on_odometry,
                                 qos_profile_sensor_data)
        self.create_timer(1./float(self.p['rate_hz']), self.on_timer)
        self.get_logger().warning('Bench LiDAR: synthetic MID-360-format clouds, not a sensor')

    def on_odometry(self, msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        self.pose = RigidTransform((p.x, p.y, p.z), (q.x, q.y, q.z, q.w))

    def on_timer(self):
        if self.pose is None:
            return
        n = int(self.p['points_per_frame'])
        azimuth = self.rng.uniform(0., 2*math.pi, n)
        elevation = self.rng.uniform(math.radians(-7.), math.radians(52.), n)   # MID-360 field of view
        cos_e = np.cos(elevation)
        sensor_dirs = np.stack([cos_e*np.cos(azimuth), cos_e*np.sin(azimuth), np.sin(elevation)], axis=1)
        world_from_lidar = compose(self.pose, self.base_from_lidar)
        rotation_only = RigidTransform((0., 0., 0.), world_from_lidar.rotation)
        ranges = cast_rays(world_from_lidar.translation, transform_points(sensor_dirs, rotation_only),
                           self.pillars, wall_half_m=float(self.p['wall_half_m']),
                           pillar_height_m=float(self.p['pillar_height_m']),
                           max_range_m=float(self.p['max_range_m']))
        keep = np.isfinite(ranges)
        ranges = ranges[keep] + self.rng.normal(0., float(self.p['noise_m']), int(keep.sum()))
        xyz = sensor_dirs[keep]*ranges[:, None]
        points = np.zeros(len(xyz), LIVOX_DTYPE)
        points['x'], points['y'], points['z'] = xyz[:, 0], xyz[:, 1], xyz[:, 2]
        points['intensity'] = 80.
        frame_ns = int(1e9/float(self.p['rate_hz']))
        now_ns = self.get_clock().now().nanoseconds
        first_ns = now_ns-frame_ns                      # the driver stamps a frame with its first point
        if self.p['clock'] == 'boot':                   # an unsynchronised sensor counts from power-up
            first_ns -= self.boot_ns-1_000_000_000
        points['timestamp'] = first_ns + np.linspace(0, frame_ns, len(xyz), endpoint=False)
        out = PointCloud2()
        out.header.stamp.sec, out.header.stamp.nanosec = first_ns // 10**9, first_ns % 10**9
        out.header.frame_id = self.frame
        out.height, out.width = 1, len(points)
        out.fields = [PointField(name='x', offset=0, datatype=PointField.FLOAT32, count=1),
                      PointField(name='y', offset=4, datatype=PointField.FLOAT32, count=1),
                      PointField(name='z', offset=8, datatype=PointField.FLOAT32, count=1),
                      PointField(name='intensity', offset=12, datatype=PointField.FLOAT32, count=1),
                      PointField(name='tag', offset=16, datatype=PointField.UINT8, count=1),
                      PointField(name='line', offset=17, datatype=PointField.UINT8, count=1),
                      PointField(name='timestamp', offset=18, datatype=PointField.FLOAT64, count=1)]
        out.is_bigendian = False
        out.point_step, out.row_step = LIVOX_DTYPE.itemsize, LIVOX_DTYPE.itemsize*len(points)
        out.is_dense = True
        out.data = array.array('B', points.tobytes())
        self.pub.publish(out)


def vehicle_main(args=None):
    from .ros_runtime import run_node
    run_node(BenchVehicle, args=args)


def lidar_main(args=None):
    from .ros_runtime import run_node
    run_node(BenchLidar, args=args)
