import math
from pathlib import Path

import pytest

from track_fly.mounts import (OPTICAL_IN_FLU, camera_mount, lidar_mount, load_mounts,
                              quaternion_from_rpy, quaternion_multiply, rotate)

PACKAGE = Path(__file__).resolve().parents[1]


def test_forward_camera_maps_optical_axes_to_flu():
    mount = camera_mount({'translation_m': [.2, 0., -.05]})
    q = mount.base_from_sensor.rotation
    assert q == pytest.approx(OPTICAL_IN_FLU)
    assert rotate(q, (0., 0., 1.)) == pytest.approx((1., 0., 0.))      # optical z looks forward
    assert rotate(q, (1., 0., 0.)) == pytest.approx((0., -1., 0.))     # optical x is to the right
    assert rotate(q, (0., 1., 0.)) == pytest.approx((0., 0., -1.))     # optical y is down
    assert mount.frame == 'camera_color_optical_frame'


def test_pitch_down_matches_the_simulated_camera_extrinsic():
    # ros_gazebo_pose.static_camera_transform hard-codes this quaternion for 16 degrees.
    pitch = math.radians(16.)
    c, s = math.cos(pitch/2), math.sin(pitch/2)
    expected = (-.5*(c+s), .5*(c+s), .5*(s-c), .5*(c-s))
    mount = camera_mount({'translation_m': [.22, 0., 0.], 'pitch_down_deg': 16.})
    assert mount.base_from_sensor.rotation == pytest.approx(expected)
    forward = rotate(mount.base_from_sensor.rotation, (0., 0., 1.))
    assert forward == pytest.approx((math.cos(pitch), 0., -math.sin(pitch)))   # looks down


def test_camera_yaw_turns_left_and_roll_spins_about_the_boresight():
    left = camera_mount({'translation_m': [0., 0., 0.], 'yaw_deg': 90.})
    assert rotate(left.base_from_sensor.rotation, (0., 0., 1.)) == pytest.approx((0., 1., 0.))
    rolled = camera_mount({'translation_m': [0., 0., 0.], 'roll_deg': 90.})
    assert rotate(rolled.base_from_sensor.rotation, (0., 0., 1.)) == pytest.approx((1., 0., 0.))
    assert rotate(rolled.base_from_sensor.rotation, (1., 0., 0.)) == pytest.approx((0., 0., -1.))


def test_lidar_mount_and_quaternion_helpers():
    mount = lidar_mount({'translation_m': [0., 0., .1], 'yaw_deg': 90.})
    assert rotate(mount.base_from_sensor.rotation, (1., 0., 0.)) == pytest.approx((0., 1., 0.))
    identity = quaternion_multiply(quaternion_from_rpy(.3, -.2, 1.1),
                                   tuple(-v if i < 3 else v
                                         for i, v in enumerate(quaternion_from_rpy(.3, -.2, 1.1))))
    assert identity == pytest.approx((0., 0., 0., 1.))


def test_invalid_mounts_are_rejected():
    for section in ({}, {'translation_m': [0., 0.]}, {'translation_m': [0., 0., 9.]},
                    {'translation_m': [0., 0., 0.], 'pitch_down_deg': math.nan},
                    {'translation_m': [0., 0., 0.], 'frame': 'bad frame'}):
        with pytest.raises(ValueError):
            camera_mount(section)
    with pytest.raises(ValueError):
        load_mounts({'camera': {'translation_m': [0., 0., 0.]}})


def test_shipped_mount_file_is_valid():
    yaml = pytest.importorskip('yaml')
    mounts = load_mounts(yaml.safe_load((PACKAGE/'config/vehicle_mounts.yaml').read_text()))
    assert set(mounts) == {'camera', 'lidar'}
    assert mounts['lidar'].frame == 'livox_frame'
