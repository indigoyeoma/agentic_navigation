import numpy as np
import pytest

from track_fly.depth import DepthConfig, fuse_depth
from track_fly.types import Camera, PersonMeasurement, RigidTransform

CAM = Camera(20, 20, 10., 10., 10., 10.)
TF = RigidTransform((1., 2., 3.), (0., 0., 0., 1.))
KW = dict(stamp_ns=1_000_000_000, depth_stamp_ns=1_000_000_000,
          transform_stamp_ns=1_000_000_000, now_ns=1_010_000_000,
          calibration_validated=True, alignment_validated=True)


def fuse(depth, **kwargs):
    return fuse_depth(depth, (0, 0, 20, 20), CAM, TF, **(KW | kwargs))


def test_units_projection_and_transform():
    a = fuse(np.full((20, 20), 2000, dtype=np.uint16))
    b = fuse(np.full((20, 20), 2, dtype=np.float32), encoding='32FC1')
    assert a.position == pytest.approx((0.9, 1.9, 5.0))
    assert b.position == pytest.approx(a.position)


def test_rotation():
    rot = RigidTransform((0., 0., 0.), (0., 0., 2**-.5, 2**-.5))
    a = fuse_depth(np.full((20, 20), 1000, np.uint16), (0, 0, 20, 20), CAM, rot, **KW)
    assert a.position == pytest.approx((0.05, -0.05, 1.))


def test_missing_and_ambiguous_depth_are_bearing_only():
    missing = fuse(np.zeros((20, 20), np.uint16))
    assert missing.position is None
    assert missing.bearing_origin == (1., 2., 3.)
    assert missing.bearing_direction == pytest.approx((0., 0., 1.))
    depth = np.full((20, 20), 4000, np.uint16)
    depth[5:15, 5:10] = 2000
    assert fuse(depth).position is None
    depth[5:15, 5:7] = 2000  # background majority must not be substituted
    depth[5:15, 7:15] = 4000
    assert fuse(depth).position is None


def test_missing_depth_bearing_rotates_into_world_frame():
    # A box centre to the optical right is turned toward world +y by yaw.
    rot = RigidTransform((1., 2., 3.), (0., 0., 2**-.5, 2**-.5))
    obs = fuse_depth(np.zeros((20, 20), np.uint16), (10, 5, 20, 15), CAM, rot, **KW)
    assert obs.position is None
    assert obs.bearing_origin == (1., 2., 3.)
    assert obs.bearing_direction == pytest.approx((0., 1/5**.5, 2/5**.5))


def test_bearing_requires_both_origin_and_unit_direction():
    common = dict(stamp_ns=1, frame='world', position=None,
                  position_variance=(1., 1., 1.), appearance=(), confidence=1., box=(0., 0., 1., 1.))
    with pytest.raises(ValueError):
        PersonMeasurement(**common, bearing_origin=(0., 0., 0.))
    with pytest.raises(ValueError):
        PersonMeasurement(**common, bearing_origin=(0., 0., 0.), bearing_direction=(2., 0., 0.))


def test_dominant_foreground_rejects_small_background_layer():
    depth = np.full((20, 20), 2000, np.uint16)
    depth[5:15, 13:15] = 4000
    assert fuse(depth).position[2] == pytest.approx(5.0)


@pytest.mark.parametrize('changes', [
    {'alignment_validated': False}, {'calibration_validated': False},
    {'depth_stamp_ns': 900_000_000}, {'transform_stamp_ns': 900_000_000},
    {'transform_stamp_ns': 999_999_999},
    {'now_ns': 1_300_000_000}, {'now_ns': 999_999_999}, {'frame': ''},
])
def test_invalid_metadata_fails_closed(changes):
    with pytest.raises(ValueError):
        fuse(np.ones((20, 20), np.uint16), **changes)


def test_invalid_data_and_rgb_appearance():
    with pytest.raises(ValueError):
        fuse(np.ones((20, 20), np.float32))
    with pytest.raises(ValueError):
        fuse(np.ones((19, 20), np.uint16))
    obs = fuse(np.full((20, 20), 1000, np.uint16), image=np.zeros((20, 20, 3), np.uint8))
    assert len(obs.appearance) == 24
    assert sum(obs.appearance) == pytest.approx(1)
