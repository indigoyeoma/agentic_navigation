from types import SimpleNamespace

import pytest

from track_fly.super_polynomial import parse_super_polynomial


def polynomial_message():
    return SimpleNamespace(
        header=SimpleNamespace(frame_id='world', stamp=SimpleNamespace(sec=2, nanosec=100_000_000)),
        type=7, start_wt_pos=1., piece_num_pos=2, order_pos=7, time_pos=[1., 2.],
        coef_pos_x=[0., 0., 0., 0., 0., 1., 2., 3., 0., 0., 0., 0., 0., 0., 1., 100.],
        coef_pos_y=[0., 0., 0., 0., 0., 0., -1., 4.]*2,
        coef_pos_z=[0., 0., 0., 0., 0., 0., 0., 1.]*2,
        start_wt_yaw=1.5, piece_num_yaw=1, order_yaw=7,
        time_yaw=[2.], coef_yaw=[0., 0., 0., 0., 0., 0., 2., .25])


def test_coefficient_order_physical_seconds_derivatives_and_independent_yaw_start():
    traj = parse_super_polynomial(polynomial_message(), now_ns=2_150_000_000)
    state = traj.evaluate_wall_time(2.)
    assert state.position == (6., 3., 1.)  # position uses t=1, not header age
    assert state.velocity == (4., -1., 0.)
    assert state.acceleration == (2., 0., 0.)
    assert state.jerk == (0., 0., 0.)
    assert state.yaw == pytest.approx(1.25)  # yaw uses t=.5
    assert state.yaw_rate == 2.
    assert traj.evaluate_elapsed(2.).position[0] == 101.  # second piece local t=1
    assert traj.evaluate_elapsed(1.).position[0] == 6.  # joins use left piece
    assert traj.evaluate_elapsed(1.000001).position[0] == pytest.approx(100.000001)


def test_trajectory_is_snapshot_and_refuses_extrapolation():
    msg = polynomial_message()
    traj = parse_super_polynomial(msg, now_ns=2_150_000_000)
    msg.coef_pos_x[-1] = 999.
    msg.time_pos[0] = 99.
    assert traj.evaluate_elapsed(3.).position[0] == 102.
    for elapsed in (-.000001, 3.000001, float('nan')):
        with pytest.raises(ValueError):
            traj.evaluate_elapsed(elapsed)
    with pytest.raises(ValueError):
        traj.evaluate_wall_time(1.2)  # before independent yaw start
    assert traj.evaluate_wall_time(1.2, include_yaw=False).yaw is None


@pytest.mark.parametrize('field,value', [
    ('type', 1), ('type', 2), ('type', 19), ('type', 11), ('type', 15),
    ('order_pos', 5), ('piece_num_pos', 0), ('piece_num_pos', 257),
    ('time_pos', [0., 1.]), ('time_pos', [1.]), ('time_pos', [61., 60.]),
    ('coef_pos_x', [0.]*8), ('coef_pos_y', [float('nan')]*16),
    ('start_wt_pos', 0.), ('start_wt_pos', float('inf')),
    ('order_yaw', 5), ('time_yaw', [-1.]), ('coef_yaw', [0.]*7),
])
def test_malformed_or_unsupported_contract_rejected(field, value):
    msg = polynomial_message()
    setattr(msg, field, value)
    with pytest.raises(ValueError):
        parse_super_polynomial(msg, now_ns=2_150_000_000)


def test_position_only_is_distinct_from_zero_yaw():
    msg = polynomial_message()
    msg.type, msg.piece_num_yaw = 3, 0
    msg.coef_yaw, msg.time_yaw = [], []
    traj = parse_super_polynomial(msg, now_ns=2_150_000_000)
    assert traj.yaw is None
    assert traj.evaluate_wall_time(2.).yaw is None
    with pytest.raises(ValueError):
        traj.evaluate_elapsed(1., yaw_elapsed_s=.5)


@pytest.mark.parametrize('mutation', ['stale', 'future', 'frame', 'nanosec'])
def test_source_header_fails_closed(mutation):
    msg = polynomial_message()
    if mutation == 'stale':
        msg.header.stamp.sec = 1
    elif mutation == 'future':
        msg.header.stamp.sec = 3
    elif mutation == 'frame':
        msg.header.frame_id = 'camera'
    else:
        msg.header.stamp.nanosec = 1_000_000_000
    with pytest.raises(ValueError):
        parse_super_polynomial(msg, now_ns=2_150_000_000)


def test_actual_upstream_polynomial_message_contract():
    PolynomialTrajectory = pytest.importorskip('mars_quadrotor_msgs.msg').PolynomialTrajectory
    fixture, msg = polynomial_message(), PolynomialTrajectory()
    msg.header.frame_id = 'world'
    msg.header.stamp.sec, msg.header.stamp.nanosec = 2, 100_000_000
    for name, value in vars(fixture).items():
        if name != 'header':
            setattr(msg, name, value)
    assert msg.type == msg.POSITION_TRAJ | msg.HEART_BEAT | msg.YAW_TRAJ
    state = parse_super_polynomial(msg, now_ns=2_150_000_000).evaluate_wall_time(2.)
    assert state.position == (6., 3., 1.)
    assert state.yaw == 1.25
