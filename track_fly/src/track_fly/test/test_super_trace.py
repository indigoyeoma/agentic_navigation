"""Trace validation does not authorize motion or certify a trajectory."""
from types import SimpleNamespace as S

import pytest

from track_fly.super_trace import SuperTraceValidator


def command(stamp=1_000_000_000, flag=1):
    v = lambda x=0., y=0., z=0.: S(x=x, y=y, z=z)
    return S(header=S(frame_id='world', stamp=S(sec=stamp//1_000_000_000,
               nanosec=stamp%1_000_000_000)), trajectory_flag=flag,
             position=v(1., 2., 3.), velocity=v(.5), acceleration=v(), jerk=v(),
             yaw=.4, yaw_dot=.2)


def test_nominal_and_backup_are_diagnostic_snapshots():
    validator = SuperTraceValidator()
    msg = command()
    sample = validator.observe(msg, now_ns=1_010_000_000)
    msg.position.x = 9.
    assert sample.position == (1., 2., 3.) and not sample.backup
    sample = validator.observe(command(1_020_000_000, 2), now_ns=1_030_000_000)
    assert sample.backup


@pytest.mark.parametrize('mutate', [
    lambda m: setattr(m.header, 'frame_id', 'odom'),
    lambda m: setattr(m.header.stamp, 'nanosec', 1_000_000_000),
    lambda m: setattr(m.position, 'x', float('nan')),
    lambda m: setattr(m.jerk, 'z', float('inf')),
    lambda m: setattr(m, 'yaw_dot', float('nan')),
    lambda m: setattr(m, 'trajectory_flag', 3),
])
def test_bad_frame_stamp_or_payload_is_rejected(mutate):
    msg = command()
    mutate(msg)
    with pytest.raises(ValueError):
        SuperTraceValidator().observe(msg, now_ns=1_010_000_000)


def test_stale_future_replay_and_clock_reversal_are_rejected():
    validator = SuperTraceValidator(max_age_ns=200_000_000)
    with pytest.raises(ValueError):
        validator.observe(command(), now_ns=1_200_000_001)
    with pytest.raises(ValueError):
        validator.observe(command(1_300_000_000), now_ns=1_250_000_000)
    sample = command(1_260_000_000)
    validator.observe(sample, now_ns=1_270_000_000)
    with pytest.raises(ValueError):
        validator.observe(sample, now_ns=1_280_000_000)
    with pytest.raises(ValueError):
        validator.observe(command(1_290_000_000), now_ns=1_275_000_000)
    with pytest.raises(ValueError):
        validator.observe(command(1_290_000_000), now_ns=1_300_000_000)
