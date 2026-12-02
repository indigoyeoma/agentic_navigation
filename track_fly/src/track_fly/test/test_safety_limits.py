import math

import pytest

from track_fly.safety_limits import (Geofence, braking_margin, keepout_limited_velocity,
                                     retreat_velocity)


def test_braking_margin_is_latency_plus_stopping_distance():
    assert braking_margin(0., latency_s=.3, max_decel_m_s2=1.5) == 0.
    assert braking_margin(1.2, latency_s=.25, max_decel_m_s2=1.5) == pytest.approx(.3 + 1.44/3.)
    for bad in ((-1., .2, 1.), (1., -.1, 1.), (1., .2, 0.), (math.nan, .2, 1.)):
        with pytest.raises(ValueError):
            braking_margin(bad[0], latency_s=bad[1], max_decel_m_s2=bad[2])


def test_keepout_leaves_far_and_receding_motion_alone():
    far = keepout_limited_velocity((0, 0), (1., 0), (10., 0), keepout_m=2., horizon_s=1.)
    assert far.velocity_xy == (1., 0.) and not far.limited and not far.inside
    away = keepout_limited_velocity((0, 0), (-1., .3), (2.5, 0), keepout_m=2.)
    assert away.velocity_xy == (-1., .3) and not away.limited


def test_keepout_caps_approach_speed_to_remaining_slack():
    # 3 m from the person, 2 m keep-out: one metre of slack over a 2 s horizon.
    result = keepout_limited_velocity((0, 0), (1.2, .4), (3., 0), keepout_m=2., horizon_s=2.)
    assert result.limited and not result.inside
    assert result.velocity_xy[0] == pytest.approx(.5)
    assert result.velocity_xy[1] == pytest.approx(.4)       # tangential part untouched
    assert result.slack_m == pytest.approx(1.)


def test_keepout_position_uncertainty_enlarges_the_disc():
    certain = keepout_limited_velocity((0, 0), (1., 0), (3., 0), keepout_m=2., horizon_s=1.)
    uncertain = keepout_limited_velocity((0, 0), (1., 0), (3., 0), keepout_m=2., sigma_m=.4,
                                         horizon_s=1.)
    assert certain.velocity_xy[0] == pytest.approx(1.)
    assert uncertain.velocity_xy[0] == pytest.approx(.2)


def test_keepout_inside_removes_all_approach_but_allows_escape():
    inside = keepout_limited_velocity((0, 0), (1., 1.), (.5, 0), keepout_m=2.)
    assert inside.inside and inside.limited
    assert inside.velocity_xy == pytest.approx((0., 1.))
    escape = keepout_limited_velocity((0, 0), (-1., 0), (.5, 0), keepout_m=2.)
    assert escape.inside and not escape.limited and escape.velocity_xy == (-1., 0.)
    on_top = keepout_limited_velocity((1., 1.), (.5, 0), (1., 1.), keepout_m=2.)
    assert on_top.velocity_xy == (0., 0.) and on_top.limited


def test_keepout_never_increases_closing_speed():
    for angle in (i*math.pi/12 for i in range(24)):
        velocity = (1.5*math.cos(angle), 1.5*math.sin(angle))
        for distance in (.3, 1., 2., 2.2, 3., 6.):
            result = keepout_limited_velocity((0, 0), velocity, (distance, 0), keepout_m=2.,
                                              sigma_m=.1, horizon_s=1.)
            assert result.velocity_xy[0] <= max(velocity[0], 0.) + 1e-12
            end = (result.velocity_xy[0]*1., result.velocity_xy[1]*1.)
            if distance > 2.2:
                assert math.hypot(end[0]-distance, end[1]) >= 2.2-1e-9


def test_keepout_rejects_invalid_input():
    for kwargs in (dict(keepout_m=0.), dict(keepout_m=2., sigma_m=-1.),
                   dict(keepout_m=2., horizon_s=0.), dict(keepout_m=math.inf)):
        with pytest.raises(ValueError):
            keepout_limited_velocity((0, 0), (1, 0), (3, 0), **kwargs)
    with pytest.raises(ValueError):
        keepout_limited_velocity((0, math.nan), (1, 0), (3, 0), keepout_m=2.)


def test_retreat_backs_straight_away_and_is_bounded():
    assert retreat_velocity((0, 0), (5., 0), keepout_m=2., max_speed_m_s=1.) == (0., 0.)
    vx, vy = retreat_velocity((0, 0), (1.5, 0), keepout_m=2., gain_per_s=1., max_speed_m_s=1.)
    assert vx == pytest.approx(-.5) and vy == 0.
    vx, vy = retreat_velocity((0, 0), (0, .2), keepout_m=2., gain_per_s=4., max_speed_m_s=.6)
    assert vx == 0. and vy == pytest.approx(-.6)
    assert retreat_velocity((1, 1), (1, 1), keepout_m=2., max_speed_m_s=1.) == (0., 0.)


def test_geofence_violations_and_velocity_limits():
    fence = Geofence((0., 0.), 10., .5, 6.)
    assert fence.violations((3, 4, 2)) == ()
    assert fence.violations((8, 8, 7)) == ('radius', 'ceiling')
    assert fence.violations((0, 0, .2)) == ('floor',)
    velocity, limited = fence.limited_velocity((9., 0, 2.), (2., 1., 0.), horizon_s=1.)
    assert limited and velocity == pytest.approx((1., 1., 0.))
    velocity, limited = fence.limited_velocity((12., 0, 2.), (-1., 0., 0.), horizon_s=1.)
    assert not limited and velocity == (-1., 0., 0.)        # coming back in is always allowed
    velocity, limited = fence.limited_velocity((12., 0, 2.), (1., 0., 0.), horizon_s=1.)
    assert limited and velocity[0] == pytest.approx(0.)
    velocity, limited = fence.limited_velocity((0, 0, 5.8), (0, 0, 1.), horizon_s=1.)
    assert limited and velocity[2] == pytest.approx(.2)
    velocity, limited = fence.limited_velocity((0, 0, .6), (0, 0, -1.), horizon_s=1.)
    assert limited and velocity[2] == pytest.approx(-.1)
    with pytest.raises(ValueError):
        Geofence((0, 0), 0., 0., 1.)
    with pytest.raises(ValueError):
        Geofence((0, 0), 5., 2., 1.)
