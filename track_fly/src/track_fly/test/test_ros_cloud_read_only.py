"""Synthetic ROS cloud/odometry messages and an in-process TF buffer."""
from collections import deque
from types import SimpleNamespace
import struct

import numpy as np
import pytest
pytest.importorskip('rclpy')
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import PointCloud2, PointField
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header
from tf2_ros import Buffer

from track_fly.ros_cloud_read_only import CloudReadOnly, check_odometry, world_cloud
from track_fly.types import RigidTransform


def header(ns, frame):
    h = Header(frame_id=frame)
    h.stamp.sec, h.stamp.nanosec = divmod(ns, 1_000_000_000)
    return h


def odom(ns, frame='world', body='body'):
    o = Odometry(header=header(ns, frame), child_frame_id=body)
    o.pose.pose.orientation.w = 1.
    return o


def points(msg):
    data = point_cloud2.read_points(msg, field_names=['x', 'y', 'z'])
    return np.column_stack([data[name] for name in ('x', 'y', 'z')])


def test_padded_big_endian_cloud_transformed_and_nonfinite_filtered():
    h = header(1_000_000_000, 'lidar')
    fields = [PointField(name=n, offset=i*4, datatype=PointField.FLOAT32, count=1)
              for i, n in enumerate(('x', 'y', 'z'))]
    data = bytearray(64)
    for offset, xyz in ((0, (1., 0., 0.)), (12, (0., 1., 0.)),
                        (32, (0., 0., 1.)), (44, (float('nan'), 0., 0.))):
        struct.pack_into('>fff', data, offset, *xyz)
    cloud = PointCloud2(header=h, height=2, width=2, fields=fields, is_bigendian=True,
                        point_step=12, row_step=32, data=bytes(data))
    result = world_cloud(cloud, RigidTransform((1., 2., 3.), (0., 0., 2**-.5, 2**-.5)), 'world')
    assert result.header.frame_id == 'world' and result.header.stamp == h.stamp
    np.testing.assert_allclose(points(result), [[1., 3., 3.], [0., 2., 3.], [1., 2., 4.]], atol=1e-6)
    assert bytes(cloud.data) == bytes(data)


def test_rejects_malformed_cloud_and_odometry():
    cloud = point_cloud2.create_cloud_xyz32(header(1_000_000_000, 'lidar'), [(1., 2., 3.)])
    tf = RigidTransform((0., 0., 0.), (0., 0., 0., 1.))
    cloud.row_step = 1
    with pytest.raises(ValueError):
        world_cloud(cloud, tf, 'world')
    cloud.row_step = 12
    cloud.fields[1].offset = 0
    with pytest.raises(ValueError):
        world_cloud(cloud, tf, 'world')
    empty = point_cloud2.create_cloud_xyz32(header(1_000_000_000, 'lidar'), [(float('nan'), 0., 0.)])
    with pytest.raises(ValueError):
        world_cloud(empty, tf, 'world')
    oversized = point_cloud2.create_cloud_xyz32(header(1_000_000_000, 'lidar'), [(1., 2., 3.)])
    oversized.width = 100_001
    with pytest.raises(ValueError):
        world_cloud(oversized, tf, 'world')
    with pytest.raises(ValueError):
        check_odometry(odom(1_000_000_000, frame='other'), world_frame='world', body_frame='body')
    invalid = odom(1_000_000_000)
    invalid.pose.pose.orientation.w = 0.
    with pytest.raises(ValueError):
        check_odometry(invalid, world_frame='world', body_frame='body')


def test_disabled_node_has_no_data_interfaces():
    import rclpy
    rclpy.init()
    node = CloudReadOnly()
    try:
        assert not node._active and not hasattr(node, 'cloud_pub')
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_ros_callbacks_use_observation_time_tf_and_fresh_matched_odometry():
    import rclpy
    rclpy.init()
    try:
        buffer = Buffer()
        for sec, x in ((1, 1.), (2, 3.)):
            tf = TransformStamped(header=header(sec*1_000_000_000, 'world'), child_frame_id='lidar')
            tf.transform.translation.x = x
            tf.transform.rotation.z = tf.transform.rotation.w = 2**-.5
            buffer.set_transform(tf, 'test')
        clouds, odoms, errors = [], [], []
        now = [1_510_000_000]
        node = SimpleNamespace(world='world', body='body', sensor='lidar',
            max_age_ns=200_000_000, max_delta_ns=25_000_000, odometry=deque(maxlen=32),
            last_odom=0, last_cloud=0, buffer=buffer,
            cloud_pub=SimpleNamespace(publish=clouds.append),
            odom_pub=SimpleNamespace(publish=odoms.append),
            get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=now[0])),
            reject=errors.append)
        CloudReadOnly.on_odom(node, odom(1_490_000_000))
        cloud = point_cloud2.create_cloud_xyz32(header(1_500_000_000, 'lidar'), [(1., 0., 0.)])
        CloudReadOnly.on_cloud(node, cloud)
        assert not errors and len(clouds) == len(odoms) == 1
        np.testing.assert_allclose(points(clouds[0]), [[2., 1., 0.]], atol=1e-6)
        assert odoms[0].header.stamp.nanosec == 490_000_000
        CloudReadOnly.on_cloud(node, cloud)  # replay
        assert errors and len(clouds) == 1
        CloudReadOnly.on_cloud(node, point_cloud2.create_cloud_xyz32(header(1_520_000_000, 'other'), [(1., 0., 0.)]))
        CloudReadOnly.on_odom(node, odom(1_520_000_000))  # future odometry
        assert len(errors) == 3 and len(node.odometry) == 1
        # A fresh cloud with no sufficiently close odometry is withheld.
        now[0] = 1_610_000_000
        CloudReadOnly.on_cloud(node, point_cloud2.create_cloud_xyz32(header(1_600_000_000, 'lidar'), [(1., 0., 0.)]))
        assert len(errors) == 4 and len(clouds) == 1
        # Even with matching odometry, TF extrapolation is withheld.
        now[0] = 3_010_000_000
        CloudReadOnly.on_odom(node, odom(3_000_000_000))
        CloudReadOnly.on_cloud(node, point_cloud2.create_cloud_xyz32(header(3_000_000_000, 'lidar'), [(1., 0., 0.)]))
        assert len(errors) == 5 and len(clouds) == 1
    finally:
        rclpy.shutdown()
