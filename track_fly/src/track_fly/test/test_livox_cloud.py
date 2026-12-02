import math

import numpy as np
import pytest

from track_fly.livox_cloud import (FLOAT32, UINT8, CloudLayout, PoseBuffer, compose, keep_mask,
                                   parse_points, resolve_stamp, transform_points)
from track_fly.types import RigidTransform

S = 1_000_000_000
# livox_ros_driver2 PointCloud2 (xfer_format 0): packed 26-byte points.
LIVOX_DTYPE = np.dtype([('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('intensity', '<f4'),
                        ('tag', 'u1'), ('line', 'u1'), ('timestamp', '<f8')])
LIVOX_FIELDS = (('x', 0, FLOAT32, 1), ('y', 4, FLOAT32, 1), ('z', 8, FLOAT32, 1),
                ('intensity', 12, FLOAT32, 1), ('tag', 16, UINT8, 1), ('line', 17, UINT8, 1),
                ('timestamp', 18, 8, 1))


def livox_buffer(xyz, tags=None):
    points = np.zeros(len(xyz), LIVOX_DTYPE)
    points['x'], points['y'], points['z'] = np.asarray(xyz, np.float32).T
    points['intensity'] = 50.
    points['tag'] = 0 if tags is None else tags
    points['timestamp'] = np.arange(len(xyz))*1e4
    layout = CloudLayout(len(xyz), 1, LIVOX_DTYPE.itemsize, LIVOX_DTYPE.itemsize*len(xyz), False,
                         LIVOX_FIELDS)
    return points.tobytes(), layout


def yaw_pose(x, y, z, yaw):
    return RigidTransform((x, y, z), (0., 0., math.sin(yaw/2), math.cos(yaw/2)))


def test_livox_driver_layout_is_26_bytes_and_parses_without_copying_errors():
    assert LIVOX_DTYPE.itemsize == 26
    xyz = np.array([[1., 2., 3.], [-4., 5.5, .25], [0., 0., 0.]], np.float32)
    data, layout = livox_buffer(xyz, tags=[0, 0b00100100, 3])
    parsed, tag = parse_points(data, layout)
    assert parsed.dtype == np.float32 and np.array_equal(parsed, xyz)
    assert tag.tolist() == [0, 0b00100100, 3]


def test_parse_handles_empty_bigendian_row_padding_and_plain_xyz():
    data, layout = livox_buffer(np.empty((0, 3)))
    parsed, tag = parse_points(data, layout)
    assert parsed.shape == (0, 3) and tag.shape == (0,)
    xyz = np.array([[1., 2., 3.], [4., 5., 6.]], '>f4')
    layout = CloudLayout(2, 1, 12, 32, True, (('x', 0, FLOAT32, 1), ('y', 4, FLOAT32, 1),
                                              ('z', 8, FLOAT32, 1)))
    parsed, tag = parse_points(xyz.tobytes() + b'\0'*8, layout)
    assert tag is None and np.array_equal(parsed, xyz.astype(np.float32))


def test_parse_rejects_bad_layouts():
    data, layout = livox_buffer(np.ones((4, 3)))
    bad = [
        CloudLayout(4, 1, 26, 26*4, False, LIVOX_FIELDS[1:]),                       # no x
        CloudLayout(4, 1, 26, 26*4, False, (('x', 0, 8, 1),)+LIVOX_FIELDS[1:]),     # x is float64
        CloudLayout(5, 1, 26, 26*5, False, LIVOX_FIELDS),                           # size mismatch
        CloudLayout(4, 1, 8, 32, False, LIVOX_FIELDS),                              # step too small
        CloudLayout(4, 1, 26, 26*4, False, (('x', 0, FLOAT32, 1), ('y', 2, FLOAT32, 1),
                                            ('z', 8, FLOAT32, 1))),                 # overlap
    ]
    for layout in bad:
        with pytest.raises(ValueError):
            parse_points(data, layout)
    with pytest.raises(ValueError):
        parse_points(data, CloudLayout(4, 1, 26, 26*4, False, LIVOX_FIELDS), max_points=3)


def test_keep_mask_ranges_self_box_nonfinite_and_tags():
    xyz = np.array([[.1, 0., 0.],        # inside the blind zone
                    [.5, .2, -.3],       # airframe
                    [3., 0., 0.],        # good
                    [50., 0., 0.],       # too far
                    [math.nan, 1., 1.],  # invalid
                    [0., -6., 1.]])      # good
    box = (-.75, .75, -.75, .75, -.6, .35)
    mask = keep_mask(xyz, min_range_m=.3, max_range_m=40., self_box_m=box)
    assert mask.tolist() == [False, False, True, False, False, True]
    tags = np.array([0, 0, 0b00100000, 0, 0, 0b00000001], np.uint8)   # third is low confidence
    assert keep_mask(xyz, min_range_m=.3, max_range_m=40., self_box_m=box, tag=tags,
                     max_tag_level=1).tolist() == [False, False, False, False, False, True]
    assert keep_mask(xyz, min_range_m=.3, max_range_m=40., self_box_m=box, tag=tags,
                     max_tag_level=0).tolist() == [False]*6
    for kwargs in (dict(min_range_m=5., max_range_m=1.), dict(min_range_m=.3, max_range_m=40.,
                   self_box_m=(1, 0, 0, 1, 0, 1)), dict(min_range_m=.3, max_range_m=40.,
                   max_tag_level=1)):
        with pytest.raises(ValueError):
            keep_mask(xyz, **kwargs)


def test_stamp_policy_detects_an_unsynchronised_lidar_clock():
    arrival = 1_700_000_000*S
    synced = arrival-120_000_000
    assert resolve_stamp(synced, arrival) == (synced, 'sensor')
    boot_clock = 4321*S                                   # seconds since the LiDAR powered up
    assert resolve_stamp(boot_clock, arrival) == (arrival-100_000_000, 'arrival')
    assert resolve_stamp(synced, arrival, policy='arrival') == (arrival-100_000_000, 'arrival')
    with pytest.raises(ValueError, match='PTP'):
        resolve_stamp(boot_clock, arrival, policy='sensor')
    slightly_ahead = arrival+5_000_000                     # clock jitter, not the future
    assert resolve_stamp(slightly_ahead, arrival) == (arrival, 'sensor')
    assert resolve_stamp(arrival+S, arrival)[1] == 'arrival'
    with pytest.raises(ValueError):
        resolve_stamp(synced, arrival, policy='guess')


def test_pose_buffer_interpolates_and_refuses_to_guess():
    buffer = PoseBuffer(capacity=4)
    with pytest.raises(LookupError):
        buffer.at(10*S)
    buffer.add(10*S, yaw_pose(0., 0., 1., 0.))
    buffer.add(10*S+100_000_000, yaw_pose(1., 0., 1., math.pi/2))
    mid = buffer.at(10*S+50_000_000)
    assert mid.translation == pytest.approx((.5, 0., 1.))
    assert 2*math.atan2(mid.rotation[2], mid.rotation[3]) == pytest.approx(math.pi/4)
    assert buffer.at(10*S).translation == (0., 0., 1.)
    with pytest.raises(LookupError):                       # newer than anything received: wait
        buffer.at(10*S+150_000_000)
    held = buffer.at(10*S+150_000_000, max_extrapolation_ns=60_000_000)
    assert held.translation == (1., 0., 1.)
    with pytest.raises(ValueError):                        # older than the history: never guess
        buffer.at(9*S)
    with pytest.raises(ValueError):
        buffer.add(10*S+100_000_000, yaw_pose(0., 0., 0., 0.))
    buffer.add(11*S, yaw_pose(5., 0., 1., 0.))
    with pytest.raises(ValueError, match='gap'):
        buffer.at(10*S+500_000_000)
    for i in range(6):
        buffer.add(12*S+i, yaw_pose(0., 0., 0., 0.))
    assert len(buffer) == 4


def test_transform_and_compose_place_lidar_points_in_the_world():
    world_from_base = yaw_pose(10., 5., 2., math.pi/2)             # facing north
    base_from_lidar = RigidTransform((.1, 0., .2), (0., 0., 0., 1.))
    world_from_lidar = compose(world_from_base, base_from_lidar)
    assert world_from_lidar.translation == pytest.approx((10., 5.1, 2.2))
    points = np.array([[3., 0., 0.], [0., 1., -.5]], np.float32)   # ahead, and to the left and below
    world = transform_points(points, world_from_lidar)
    assert world[0] == pytest.approx((10., 8.1, 2.2))
    assert world[1] == pytest.approx((9., 5.1, 1.7))
    with pytest.raises(ValueError):
        transform_points(np.zeros((3, 2)), world_from_lidar)
