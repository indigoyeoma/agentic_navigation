"""Per-point motion compensation of MID-360 scans (livox_cloud.deskew_transform and livox_adapter).

A scan lasts about 100 ms. A drone yawing at 0.8 rad/s turns 4.6 degrees in that
time, so transforming the whole scan with one pose puts returns from 10 m away up
to 0.4 m from where they are. These tests build scans the way a scanning sensor
reports them on a moving vehicle (each point in the sensor frame at its own
time) and check that the adapter puts them back on the true surfaces.
"""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from track_fly.livox_cloud import (FLOAT32, FLOAT64, UINT8, CloudLayout, PoseBuffer, compose, deskew_transform,
                                   parse_point_times, parse_points, point_offsets_ns, transform_points)
from track_fly.mounts import load_mounts
from track_fly.types import RigidTransform

S = 1_000_000_000
PACKAGE = Path(__file__).resolve().parents[1]
LIVOX_DTYPE = np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('intensity', '<f4'),
                        ('tag', 'u1'), ('line', 'u1'), ('timestamp', '<f8')])
LIVOX_FIELDS = (('x', 0, FLOAT32, 1), ('y', 4, FLOAT32, 1), ('z', 8, FLOAT32, 1),
                ('intensity', 12, FLOAT32, 1), ('tag', 16, UINT8, 1), ('line', 17, UINT8, 1),
                ('timestamp', 18, FLOAT64, 1))
T0 = 1_794_000_000*S                          # a host-clock time like the real driver's


def yaw_pose(x, y, z, yaw):
    return RigidTransform((x, y, z), (0., 0., math.sin(yaw/2), math.cos(yaw/2)))


def upside_down_mount():
    yaml = pytest.importorskip('yaml')
    return load_mounts(yaml.safe_load((PACKAGE/'config/vehicle_mounts.yaml').read_text()))['lidar']


def turning_scan(base_from_lidar, *, yaw_rate=.8, speed=1.2, points=4000, period_ns=100_000_000, wall_x=10.):
    """A vehicle at 1.7 m flying along +y at ``speed`` and yawing at ``yaw_rate`` sees a wall at x = wall_x.

    Returns the sensor-frame points (each measured from the pose at its own time),
    their absolute times and a pose function for the whole history.
    """
    def pose(t_ns):
        t = (t_ns-T0)*1e-9
        return yaw_pose(0., speed*t, 1.7, yaw_rate*t)
    rng = np.random.default_rng(4)
    times = T0 + np.sort(rng.integers(0, period_ns, points))
    xyz = np.empty((points, 3))
    for i, t in enumerate(times):
        sensor = compose(pose(int(t)), base_from_lidar)
        # A point on the wall in front, at a random height and lateral offset.
        target = np.array((wall_x, rng.uniform(-6, 6) + speed*(t-T0)*1e-9, rng.uniform(.3, 3.)))
        inverse_rotation = RigidTransform((0., 0., 0.), tuple(-v for v in sensor.rotation[:3]) + (sensor.rotation[3],))
        xyz[i] = transform_points((target - np.asarray(sensor.translation))[None], inverse_rotation)[0]
    return xyz, times.astype(np.float64), pose


def livox_cloud_bytes(xyz, times):
    points = np.zeros(len(xyz), LIVOX_DTYPE)
    points['x'], points['y'], points['z'] = np.asarray(xyz, np.float32).T
    points['timestamp'] = times
    layout = CloudLayout(len(xyz), 1, LIVOX_DTYPE.itemsize, LIVOX_DTYPE.itemsize*len(xyz), False, LIVOX_FIELDS)
    return points.tobytes(), layout


def test_point_times_are_read_from_the_driver_layout_and_absent_without_the_field():
    xyz = np.ones((5, 3))
    times = T0 + np.arange(5)*1e6
    data, layout = livox_cloud_bytes(xyz, times)
    parse_points(data, layout)
    assert np.array_equal(parse_point_times(data, layout), times)
    plain = CloudLayout(5, 1, 26, 130, False, LIVOX_FIELDS[:-1])
    assert parse_point_times(data, plain) is None
    wrong_type = CloudLayout(5, 1, 26, 130, False, LIVOX_FIELDS[:-1] + (('timestamp', 18, FLOAT32, 1),))
    assert parse_point_times(data, wrong_type) is None
    big = np.zeros(2, np.dtype([('x', '>f4'), ('y', '>f4'), ('z', '>f4'), ('timestamp', '>f8')]))
    big['timestamp'] = (1.5, 2.5)
    layout = CloudLayout(2, 1, 20, 40, True, (('x', 0, FLOAT32, 1), ('y', 4, FLOAT32, 1), ('z', 8, FLOAT32, 1),
                                              ('timestamp', 12, FLOAT64, 1)))
    assert parse_point_times(big.tobytes(), layout).tolist() == [1.5, 2.5]
    with pytest.raises(ValueError):
        parse_point_times(data[:-1], CloudLayout(5, 1, 26, 130, False, LIVOX_FIELDS))


def test_offsets_accept_absolute_or_relative_times_and_refuse_nonsense():
    absolute = T0 + np.array((0., 50e6, 99e6, -.4e6))          # the real driver is not monotonic
    assert np.allclose(point_offsets_ns(absolute, T0), (0., 50e6, 99e6, -.4e6), atol=512)  # float64 at 1.8e18 ns
    relative = np.array((0., 1e6, 99.5e6))
    assert np.allclose(point_offsets_ns(relative, T0), relative)
    assert point_offsets_ns(T0 + np.array((0., 400e6)), T0) is None           # longer than a scan
    assert point_offsets_ns(np.array((5*S, 5*S+1e6)), T0) is None              # neither absolute nor relative
    assert point_offsets_ns(np.array((0., np.nan)), T0) is None
    assert point_offsets_ns(np.array(()), T0) is None
    assert point_offsets_ns(np.zeros((2, 2)), T0) is None


def test_real_mid360_scan_has_usable_point_times_and_a_static_deskew_changes_nothing():
    fixture = PACKAGE/'test/fixtures/mid360_real_scan_2026-11-10.npz'
    with np.load(fixture) as stored:
        fields = tuple((name, int(offset), int(datatype), int(count)) for name, offset, datatype, count in
                       (str(item).split(':') for item in stored['fields']))
        layout = CloudLayout(int(stored['width']), int(stored['height']), int(stored['point_step']),
                             int(stored['row_step']), bool(stored['is_bigendian']), fields)
        data, header = stored['data'].tobytes(), int(stored['header_ns'])
    xyz, _ = parse_points(data, layout)
    offsets = point_offsets_ns(parse_point_times(data, layout), header)
    assert offsets is not None and 95e6 < offsets.max()-offsets.min() < 105e6
    assert offsets.min() > -1e6                                   # the header is the first point
    still = yaw_pose(1., 2., .9, .3)
    mount = upside_down_mount()
    moved, segments = deskew_transform(xyz, offsets, header, lambda t: still, mount.base_from_sensor)
    assert segments == 20
    assert np.allclose(moved, transform_points(xyz, compose(still, mount.base_from_sensor)), atol=1e-9)


@pytest.mark.parametrize('yaw_rate,speed', [(.8, 0.), (.8, 1.2), (-1.5, .5), (0., 1.2)])
def test_deskew_puts_a_turning_scan_back_on_the_wall(yaw_rate, speed):
    mount = upside_down_mount().base_from_sensor
    xyz, times, pose = turning_scan(mount, yaw_rate=yaw_rate, speed=speed)
    offsets = point_offsets_ns(times, T0)
    moved, _ = deskew_transform(xyz, offsets, T0, pose, mount)
    single = transform_points(xyz, compose(pose(T0 + 50_000_000), mount))
    deskew_error = np.abs(moved[:, 0]-10.)
    single_error = np.abs(single[:, 0]-10.)
    # 5 ms segments: at most 2.5 ms from a point's own pose.
    assert deskew_error.max() < 12.*abs(yaw_rate)*.0026 + speed*.0026 + 1e-6
    if yaw_rate:
        # Only the error across the wall is measured here (along it is invisible), hence 0.1 m.
        assert np.percentile(single_error, 95) > .1 and np.percentile(deskew_error, 95) < .02


def test_deskew_asks_for_the_newest_pose_first_and_lets_lookup_errors_through():
    mount = upside_down_mount().base_from_sensor
    xyz, times, pose = turning_scan(mount, points=50)
    asked = []

    def partial(t_ns):
        asked.append(t_ns)
        if t_ns > T0 + 60_000_000:
            raise LookupError('pose for this time has not arrived yet')
        return pose(t_ns)
    with pytest.raises(LookupError):
        deskew_transform(xyz, point_offsets_ns(times, T0), T0, partial, mount)
    assert len(asked) == 1 and asked[0] > T0 + 90_000_000
    with pytest.raises(ValueError):
        deskew_transform(xyz, np.zeros(3), T0, pose, mount)
    assert deskew_transform(np.empty((0, 3)), np.empty(0), T0, pose, mount)[0].shape == (0, 3)


# ---- the adapter node ----------------------------------------------------------------------------------
@pytest.fixture
def adapter(tmp_path):
    rclpy = pytest.importorskip('rclpy')
    from track_fly.ros_livox import LivoxAdapter
    mounts = PACKAGE/'config/vehicle_mounts.yaml'
    rclpy.init(args=['--ros-args', '-p', 'enabled:=true', '-p', f'mounts_file:={mounts}',
                     '-p', 'cloud_topic:=/deskew_test/lidar', '-p', 'odometry_topic:=/deskew_test/odom',
                     '-p', 'status_topic:=/deskew_test/status'])
    node = LivoxAdapter()
    published = []
    node.cloud_pub.publish = published.append
    node.origin_pub.publish = lambda msg: None
    clock = {'now': T0}
    node.get_clock = lambda: type('Clock', (), {'now': lambda self: type('T', (), {'nanoseconds': clock['now']})()})()
    try:
        yield node, published, clock
    finally:
        node.destroy_node()
        rclpy.shutdown()


def odometry(stamp_ns, transform):
    from nav_msgs.msg import Odometry
    msg = Odometry()
    msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(int(stamp_ns), S)
    msg.header.frame_id, msg.child_frame_id = 'track_fly_world', 'base_link'
    p, q = msg.pose.pose.position, msg.pose.pose.orientation
    p.x, p.y, p.z = transform.translation
    q.x, q.y, q.z, q.w = transform.rotation
    return msg


def cloud_message(xyz, times, frame='livox_frame'):
    import array
    from sensor_msgs.msg import PointCloud2, PointField
    data, layout = livox_cloud_bytes(xyz, times)
    msg = PointCloud2()
    msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(T0, S)
    msg.header.frame_id = frame
    msg.height, msg.width, msg.point_step, msg.row_step = 1, layout.width, layout.point_step, layout.row_step
    msg.fields = [PointField(name=n, offset=o, datatype=d, count=c) for n, o, d, c in layout.fields]
    msg.is_bigendian, msg.is_dense = False, True
    msg.data = array.array('B', data)
    return msg


def world_points(msg):
    return np.frombuffer(bytes(msg.data), dtype='<f4').reshape(-1, 3)


def test_adapter_waits_for_the_pose_at_the_end_of_the_scan_then_deskews(adapter):
    node, published, clock = adapter
    mount = node.base_from_lidar
    xyz, times, pose = turning_scan(mount, points=600)
    for k in range(-5, 2):                              # poses up to T0 + 50 ms
        node.on_odometry(odometry(T0 + k*50_000_000, pose(T0 + k*50_000_000)))
    clock['now'] = T0 + 105_000_000
    node.on_cloud(cloud_message(xyz, times))
    assert not published and node._pending is not None   # the middle is known, the end is not yet
    node.on_odometry(odometry(T0 + 100_000_000, pose(T0 + 100_000_000)))
    assert len(published) == 1 and node._stats['deskewed'] == 1
    assert np.percentile(np.abs(world_points(published[0])[:, 0]-10.), 95) < .05
    status = node._stats
    assert status['deskew'] == 'on' and 95 < status['scan_span_ms'] < 101


def test_adapter_falls_back_to_one_pose_when_the_end_pose_never_comes(adapter):
    node, published, clock = adapter
    xyz, times, pose = turning_scan(node.base_from_lidar, points=200)
    for k in range(-5, 2):
        node.on_odometry(odometry(T0 + k*50_000_000, pose(T0 + k*50_000_000)))
    clock['now'] = T0 + 105_000_000
    node.on_cloud(cloud_message(xyz, times))
    clock['now'] = T0 + 500_000_000                       # longer than max_pose_wait_s
    node.on_odometry(odometry(T0 + 60_000_000, pose(T0 + 60_000_000)))
    assert len(published) == 1 and node._stats['deskew_fallbacks'] == 1 and node._stats['deskewed'] == 0


def test_adapter_without_point_times_uses_the_middle_of_the_scan(adapter):
    node, published, clock = adapter
    xyz, times, pose = turning_scan(node.base_from_lidar, points=200)
    for k in range(-5, 2):
        node.on_odometry(odometry(T0 + k*50_000_000, pose(T0 + k*50_000_000)))
    clock['now'] = T0 + 105_000_000
    node.on_cloud(cloud_message(xyz, np.full(len(xyz), 7e30)))       # nonsense times
    assert len(published) == 1 and node._stats['deskew'] == 'per-point times implausible'
    assert node._stats['deskewed'] == 0


def test_estimator_reset_clears_the_pose_history(adapter):
    from std_msgs.msg import String
    node, published, clock = adapter
    for k in range(5):
        node.on_odometry(odometry(T0 + k*50_000_000, yaw_pose(0., 0., 1.7, 0.)))
    status = lambda resets: String(data=json.dumps({'odometry': {'reset_count': resets}}))
    node.on_vehicle_status(status(0))
    assert len(node.poses) == 5 and node._stats['pose_resets'] == 0
    node.on_vehicle_status(status(1))
    assert len(node.poses) == 0 and node._stats['pose_resets'] == 1 and node._pending is None
    node.on_vehicle_status(String(data='not json'))
    assert node._stats['pose_resets'] == 1


def test_adapter_publishes_the_ground_height_it_sees(adapter):
    node, published, clock = adapter
    grounds = []
    node.ground_pub.publish = grounds.append
    # A level vehicle 1.7 m up; the ground 0.25 m below the EKF origin. Each return is
    # placed on the ground and expressed in the (upside-down) sensor frame.
    pose = yaw_pose(0., 0., 1.7, 0.)
    sensor = compose(pose, node.base_from_lidar)
    rng = np.random.default_rng(2)
    n = 3000
    azimuth, depression = rng.uniform(0, 2*math.pi, n), np.radians(rng.uniform(2, 50, n))
    height = sensor.translation[2] + .25
    distance = height/np.tan(depression)
    world = np.column_stack((sensor.translation[0] + distance*np.cos(azimuth),
                             sensor.translation[1] + distance*np.sin(azimuth), np.full(n, -.25)))
    inverse = RigidTransform((0., 0., 0.), tuple(-v for v in sensor.rotation[:3]) + (sensor.rotation[3],))
    xyz = transform_points(world - np.asarray(sensor.translation), inverse)
    for k in range(-5, 4):
        node.on_odometry(odometry(T0 + k*50_000_000, pose))
    clock['now'] = T0 + 105_000_000
    node.on_cloud(cloud_message(xyz, T0 + np.linspace(0, 99e6, n)))
    assert len(published) == 1 and len(grounds) == 1
    message = json.loads(grounds[0].data)
    assert message['schema'] == 'track_fly.ground.v1' and message['frame'] == 'track_fly_world'
    assert message['z_m'] == pytest.approx(-.25, abs=.01)
    assert message['sensor_height_above_ground_m'] == pytest.approx(height, abs=.01)
    assert node._stats['ground']['z_m'] == pytest.approx(-.25, abs=.01)
