import math

import numpy as np
import pytest

from track_fly.person_mask import (PersonMaskConfig, filter_xyz_cloud_bytes, person_mask,
                                   xyz_from_cloud_bytes)
from track_fly.types import TargetEstimate

S = 1_000_000_000


def target(x=5., y=2., status='tracking', variance=.01, stamp=10*S):
    return TargetEstimate(stamp, stamp, 'world', (x, y, 1.), (0., 0., 0.), (variance, variance, .01), (), 1, status)


POINTS = np.array([[5., 2., 1.7],      # the person's head
                   [5.3, 2.2, .9],     # an arm
                   [5., 2., 2.3],      # above any person
                   [6.2, 2., 1.],      # 1.2 m away: a pillar surface or another object
                   [5.4, 2.4, 1.2],    # 0.57 m away: beyond the base radius at low sigma
                   [np.nan, 2., 1.]])


def test_masks_only_the_persons_returns():
    mask, radius = person_mask(POINTS, target(), cloud_stamp_ns=10*S)
    assert radius == pytest.approx(.45 + .2)
    assert mask.tolist() == [True, True, False, False, True, False]
    tight, radius = person_mask(POINTS, target(variance=1e-4), cloud_stamp_ns=10*S)
    assert radius == pytest.approx(.47) and tight.tolist() == [True, True, False, False, False, False]


def test_never_reaches_the_nearest_pillar_surface_on_the_course():
    # The route keeps the person at least 1 m from pillar centres (radius 0.22 m).
    assert PersonMaskConfig().max_radius_m < 1. - .22
    huge, radius = person_mask(POINTS, target(variance=.24), cloud_stamp_ns=10*S)
    assert radius == pytest.approx(.7) and not huge[3]


@pytest.mark.parametrize('kwargs, stamp', [
    (dict(status='lost'), 10*S), (dict(status='acquiring'), 10*S),
    (dict(variance=.3), 10*S),                          # sigma 0.55 m: not confident enough
    (dict(), 10*S + 600_000_000), (dict(), 10*S - 600_000_000),
])
def test_without_a_fresh_confident_estimate_nothing_is_removed(kwargs, stamp):
    mask, radius = person_mask(POINTS, target(**kwargs), cloud_stamp_ns=stamp)
    assert radius is None and not mask.any()


def test_no_target_and_bad_input():
    mask, radius = person_mask(POINTS, None, cloud_stamp_ns=10*S)
    assert radius is None and not mask.any()
    with pytest.raises(ValueError):
        person_mask(np.zeros((3, 2)), target(), cloud_stamp_ns=10*S)
    with pytest.raises(ValueError):
        PersonMaskConfig(base_radius_m=0.)
    with pytest.raises(ValueError):
        PersonMaskConfig(max_age_ns=0)


def test_cloud_bytes_round_trip_and_filtering():
    cloud = np.zeros(4, dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('i', '<f4')])
    cloud['x'], cloud['y'], cloud['z'], cloud['i'] = [1, 2, 3, 4], [5, 6, 7, 8], [.1, .2, .3, .4], [0, -1, 0, 0]
    data = cloud.tobytes()
    xyz = xyz_from_cloud_bytes(data, 16)
    assert xyz[:, 0].tolist() == [1, 2, 3, 4] and xyz.dtype == np.float64
    kept, count = filter_xyz_cloud_bytes(data, 16, np.array([False, True, True, False]))
    assert count == 2
    back = np.frombuffer(kept, dtype=cloud.dtype)
    assert back['x'].tolist() == [1, 4] and back['i'].tolist() == [0, 0]
    with pytest.raises(ValueError):
        filter_xyz_cloud_bytes(data, 16, np.array([True]))
    with pytest.raises(ValueError):
        xyz_from_cloud_bytes(data[:-1], 16)
    assert math.isclose(xyz_from_cloud_bytes(np.zeros(3, '<f4').tobytes(), 12)[0, 2], 0.)
