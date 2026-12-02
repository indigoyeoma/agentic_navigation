"""Generated simulation odometry/TF messages; no Gazebo or flight process."""
from types import SimpleNamespace
import math
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
import pytest
pytest.importorskip('rclpy')
from builtin_interfaces.msg import Time
from nav_msgs.msg import Odometry

from track_fly.ros_gazebo_pose import (
    BODY_FRAME, LIDAR_FRAME, OPTICAL_FRAME, WORLD_FRAME, GazeboPoseAdapter,
    CAMERA_PITCH_RAD,
    dynamic_body_transform, static_camera_transform, static_lidar_transform,
)


def rotate(q, vec):
    xyz = np.array([q.x, q.y, q.z])
    t = 2 * np.cross(xyz, vec)
    return np.array(vec) + q.w*t + np.cross(xyz, t)


def odometry():
    msg = Odometry()
    msg.header.frame_id, msg.child_frame_id = WORLD_FRAME, BODY_FRAME
    msg.header.stamp.sec = 1
    msg.pose.pose.position.x, msg.pose.pose.position.y, msg.pose.pose.position.z = 2., 3., 1.5
    msg.pose.pose.orientation.z = msg.pose.pose.orientation.w = 2**-.5
    return msg


def test_static_camera_extrinsic_maps_optical_axes_into_body_flu():
    transform = static_camera_transform(Time(sec=1))
    assert transform.header.frame_id == BODY_FRAME and transform.child_frame_id == OPTICAL_FRAME
    assert transform.transform.translation.x == .22
    assert transform.transform.translation.y == transform.transform.translation.z == 0.
    q = transform.transform.rotation
    np.testing.assert_allclose(rotate(q, (1., 0., 0.)), (0., -1., 0.), atol=1e-15)
    np.testing.assert_allclose(rotate(q, (0., 1., 0.)),
                               (-math.sin(CAMERA_PITCH_RAD),0.,-math.cos(CAMERA_PITCH_RAD)),atol=1e-15)
    np.testing.assert_allclose(rotate(q, (0., 0., 1.)),
                               (math.cos(CAMERA_PITCH_RAD),0.,-math.sin(CAMERA_PITCH_RAD)),atol=1e-15)


def test_camera_transform_agrees_with_checked_in_gazebo_sensor_pose():
    root = Path(__file__).resolve().parents[3]
    sdf = ET.parse(root / 'gazebo/models/track_fly_drone/model.sdf')
    sensor = sdf.find(".//link[@name='base_link']/sensor[@name='rgbd']")
    assert sensor is not None and sensor.get('type') == 'rgbd_camera'
    pose = [float(v) for v in sensor.findtext('pose').split()]
    assert pose == pytest.approx((.22,0.,0.,0.,CAMERA_PITCH_RAD,0.))
    assert sensor.findtext('camera/optical_frame_id') == OPTICAL_FRAME
    transform = static_camera_transform(Time(sec=1))
    assert transform.transform.translation.x == .22
    # Compose independently from the rendered SDF sensor rotation. The optical
    # viewing axis must point down in both the renderer and the ROS projection.
    c,s = math.cos(pose[4]),math.sin(pose[4])
    sensor_from_optical = np.array(((0.,0.,1.),(-1.,0.,0.),(0.,-1.,0.)))
    body_from_sensor = np.array(((c,0.,s),(0.,1.,0.),(-s,0.,c)))
    actual = np.column_stack([rotate(transform.transform.rotation, axis)
        for axis in ((1.,0.,0.),(0.,1.,0.),(0.,0.,1.))])
    np.testing.assert_allclose(actual,body_from_sensor@sensor_from_optical,atol=1e-15)
    lidar = sdf.find(".//link[@name='base_link']/sensor[@name='lidar']")
    assert lidar is not None and lidar.get('type') == 'gpu_lidar'
    # One mount in three places: the model, the mounts file the stack reads, and this adapter's TF.
    import yaml
    from track_fly.mounts import load_mounts
    from track_fly.ros_gazebo_pose import LIDAR_RPY_DEG, LIDAR_XYZ
    pose = [float(v) for v in lidar.findtext('pose').split()]
    assert pose == pytest.approx([*LIDAR_XYZ, *(math.radians(v) for v in LIDAR_RPY_DEG)])
    config = yaml.safe_load((Path(__file__).parents[1]/'config/gazebo_mounts.yaml').read_text())
    mount = load_mounts(config)['lidar'].base_from_sensor
    lidar_tf = static_lidar_transform(Time(sec=1))
    assert lidar_tf.header.frame_id == BODY_FRAME and lidar_tf.child_frame_id == LIDAR_FRAME
    t, q = lidar_tf.transform.translation, lidar_tf.transform.rotation
    assert (t.x, t.y, t.z) == pytest.approx(mount.translation)
    assert abs(sum(a*b for a, b in zip((q.x, q.y, q.z, q.w), mount.rotation))) == pytest.approx(1.)
    vertical = lidar.find('lidar/scan/vertical')
    count = int(vertical.findtext('samples'))
    minimum, maximum = float(vertical.findtext('min_angle')), float(vertical.findtext('max_angle'))
    assert count == 56
    assert (math.degrees(minimum), math.degrees(maximum)) == pytest.approx((-7., 52.), abs=.01)


@pytest.mark.parametrize('camera_height',[1.5,1.7,1.85,2.0])
def test_downward_mount_full_person_framing_at_spawn_and_nominal_height(camera_height):
    # Pinhole geometry for an illustrative 1.9 m person, not a rendered mesh
    # claim. Use the actual asset FOV and the ROS optical transform together.
    root = Path(__file__).resolve().parents[3]
    sensor = ET.parse(root/'gazebo/models/track_fly_drone/model.sdf').find(
        ".//link[@name='base_link']/sensor[@name='rgbd']")
    width = int(sensor.findtext('camera/image/width'))
    height = int(sensor.findtext('camera/image/height'))
    focal = (width/2)/math.tan(float(sensor.findtext('camera/horizontal_fov'))/2)
    transform = static_camera_transform(Time(sec=1))
    rotation = np.column_stack([rotate(transform.transform.rotation, axis)
        for axis in ((1.,0.,0.),(0.,1.,0.),(0.,0.,1.))])
    def pixel(person_z, body_range):
        relative = np.array((body_range-transform.transform.translation.x,0.,person_z-camera_height))
        optical = rotation.T@relative
        assert optical[2] > 0
        return width/2+focal*optical[0]/optical[2], height/2+focal*optical[1]/optical[2]
    for person_z in (0.,.95,1.9):
        u,v = pixel(person_z,2.4)
        assert 0 <= u < width and 0 <= v < height
    for person_z in (0.,1.9):
        u,v = pixel(person_z,2.9)
        assert 0 <= u < width and 0 <= v < height


def test_nonidentity_ground_truth_odom_retains_actual_pose_and_stamp():
    msg = odometry()
    tf, stamp = dynamic_body_transform(msg, 1_100_000_000, 0)
    assert stamp == 1_000_000_000
    assert tf.header.frame_id == WORLD_FRAME and tf.child_frame_id == BODY_FRAME
    assert tf.header.stamp == msg.header.stamp
    assert (tf.transform.translation.x, tf.transform.translation.y, tf.transform.translation.z) == (2., 3., 1.5)
    assert tf.transform.rotation == msg.pose.pose.orientation


@pytest.mark.parametrize('failure', ['future', 'stale', 'replay', 'world', 'body', 'quaternion', 'velocity'])
def test_bad_odometry_is_rejected(failure):
    msg = odometry()
    now, last = 1_100_000_000, 0
    if failure == 'future': now = 999_000_000
    if failure == 'stale': now = 1_501_000_000
    if failure == 'replay': last = 1_000_000_000
    if failure == 'world': msg.header.frame_id = 'other'
    if failure == 'body': msg.child_frame_id = 'other'
    if failure == 'quaternion': msg.pose.pose.orientation.w = 0.
    if failure == 'velocity': msg.twist.twist.linear.x = float('nan')
    with pytest.raises(ValueError):
        dynamic_body_transform(msg, now, last)


def test_callback_relays_only_valid_odom_and_stops_on_replay():
    transforms, poses, errors = [], [], []
    obj = SimpleNamespace(last_stamp_ns=0, last_received_s=None, rate_hz=0.,
        get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=1_100_000_000)),
        get_logger=lambda: SimpleNamespace(warning=errors.append),
        tf=SimpleNamespace(sendTransform=transforms.append),
        odom_pub=SimpleNamespace(publish=poses.append))
    GazeboPoseAdapter.on_odom(obj, odometry())
    assert len(transforms) == len(poses) == 1 and not errors
    GazeboPoseAdapter.on_odom(obj, odometry())
    assert len(transforms) == len(poses) == 1 and len(errors) == 1


def test_disabled_by_default_creates_no_data_interfaces():
    import rclpy
    rclpy.init()
    node = GazeboPoseAdapter()
    try:
        assert not node._active and not hasattr(node, 'odom_pub') and not hasattr(node, 'tf')
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_enabled_without_sim_time_is_rejected():
    import rclpy
    rclpy.init(args=['--ros-args', '-p', 'enabled:=true'])
    try:
        with pytest.raises(ValueError, match='requires use_sim_time'):
            GazeboPoseAdapter()
    finally:
        rclpy.shutdown()
