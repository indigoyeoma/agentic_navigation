import json
import math

import pytest

from track_fly.ardupilot_state import SCHEMA, MonitorConfig, VehicleStateMonitor

S = 1_000_000_000
T0 = 100*S


def odom(monitor, t_s, position=(0., 0., 1.), yaw=0., linear=(0., 0., 0.), frame='odom',
         child='base_link', latency_s=.02, quaternion=None):
    q = quaternion or (0., 0., math.sin(yaw/2), math.cos(yaw/2))
    stamp = T0 + int(t_s*S)
    return monitor.on_odometry(stamp_ns=stamp, frame_id=frame, child_frame_id=child,
                               position=position, orientation_xyzw=q, linear=linear,
                               angular=(0., 0., 0.), received_ns=stamp + int(latency_s*S))


def heartbeat(monitor, t_s, armed=False, mode='LOITER', connected=True):
    monitor.on_state(connected=connected, armed=armed, guided=mode == 'GUIDED', mode=mode,
                     system_status=3, received_ns=T0 + int(t_s*S))


def feed(monitor, seconds, rate=20., speed=0.):
    for i in range(int(seconds*rate)+1):
        t = i/rate
        odom(monitor, t, position=(speed*t, 0., 1.), linear=(speed, 0., 0.))
        if i % int(rate) == 0:
            heartbeat(monitor, t)
    return seconds


def test_healthy_stream_reports_ok_and_is_json_serialisable():
    monitor = VehicleStateMonitor()
    end = feed(monitor, 2., speed=1.)
    monitor.on_battery(voltage_v=23.9, fraction=.8, received_ns=T0 + int(end*S))
    monitor.on_gps(status=0, received_ns=T0 + int(end*S))
    status = monitor.status(T0 + int((end+.05)*S))
    assert status['schema'] == SCHEMA and status['ok'] and status['reasons'] == []
    assert status['link']['connected'] and status['mode'] == 'LOITER' and status['armed'] is False
    assert status['odometry']['fresh'] and status['odometry']['healthy']
    assert status['odometry']['rate_hz'] == pytest.approx(20., rel=.05)
    assert status['odometry']['position'] == pytest.approx([2., 0., 1.])
    assert status['odometry']['speed_m_s'] == pytest.approx(1.)
    assert status['battery']['fraction'] == .8
    json.dumps(status)


def test_nothing_received_is_not_ok_with_reasons():
    status = VehicleStateMonitor().status(T0)
    assert not status['ok']
    assert 'no autopilot heartbeat received' in status['reasons']
    assert 'no local position received' in status['reasons']
    assert status['armed'] is None and status['mode'] is None


def test_stale_odometry_and_heartbeat_are_reported():
    monitor = VehicleStateMonitor()
    end = feed(monitor, 1.)
    late = monitor.status(T0 + int((end+.8)*S))
    assert not late['odometry']['fresh'] and not late['ok']
    assert any('local position is' in r for r in late['reasons'])
    very_late = monitor.status(T0 + int((end+5.)*S))
    assert not very_late['link']['connected'] and very_late['mode'] is None
    assert any('heartbeat' in r for r in very_late['reasons'])


def test_wrong_frames_nonfinite_and_bad_quaternion_are_rejected_without_changing_state():
    monitor = VehicleStateMonitor()
    good = odom(monitor, 0.)
    for kwargs in (dict(frame='world'), dict(child='base_footprint'),
                   dict(position=(0., math.nan, 1.)), dict(quaternion=(0., 0., 0., .5)),
                   dict(linear=(math.inf, 0., 0.))):
        with pytest.raises(ValueError):
            odom(monitor, .05, **kwargs)
    assert monitor.odometry is good and monitor.rejected == 5


def test_replayed_or_reordered_stamp_is_rejected():
    monitor = VehicleStateMonitor()
    odom(monitor, .1)
    with pytest.raises(ValueError):
        odom(monitor, .1)
    with pytest.raises(ValueError):
        odom(monitor, .05)


def test_unsynchronised_clock_is_rejected_with_the_offset_in_the_reason():
    monitor = VehicleStateMonitor()
    with pytest.raises(ValueError, match=r'\+3\.000 s'):
        odom(monitor, 0., latency_s=3.)
    with pytest.raises(ValueError):
        odom(monitor, 0., latency_s=-.5)


def test_position_jump_marks_pose_unhealthy_and_bumps_reset_count():
    monitor = VehicleStateMonitor()
    end = feed(monitor, 1.)
    heartbeat(monitor, end)
    sample = odom(monitor, end+.05, position=(30., 0., 1.))
    assert sample.reset_count == 1 and monitor.reset_count == 1
    status = monitor.status(T0 + int((end+.1)*S))
    assert status['odometry']['fresh'] and not status['odometry']['healthy']
    assert any('jumped' in r for r in status['reasons'])
    # Continuous samples afterwards: healthy again once the hold time passed.
    t = end+.05
    while t < end+2.5:
        t += .05
        odom(monitor, t, position=(30., 0., 1.))
    heartbeat(monitor, t)
    assert monitor.status(T0 + int((t+.03)*S))['odometry']['healthy']
    assert monitor.reset_count == 1


def test_fast_but_continuous_flight_is_not_a_jump():
    monitor = VehicleStateMonitor()
    for i in range(40):
        odom(monitor, i*.05, position=(15.*i*.05, 0., 5.), linear=(15., 0., 0.))
    assert monitor.reset_count == 0


def test_low_rate_tilt_and_battery_limits():
    monitor = VehicleStateMonitor()
    for i in range(8):
        odom(monitor, i*.5, latency_s=.01)
        heartbeat(monitor, i*.5)
    status = monitor.status(T0 + int(3.6*S))
    assert any('SR0_POSITION' in r for r in status['reasons'])

    tilted = VehicleStateMonitor(MonitorConfig(max_tilt_rad=math.radians(30.)))
    half = math.radians(40.)/2
    for i in range(20):
        odom(tilted, i*.05, quaternion=(math.sin(half), 0., 0., math.cos(half)))
    heartbeat(tilted, .9)
    status = tilted.status(T0 + int(.97*S))
    assert status['odometry']['tilt_rad'] == pytest.approx(math.radians(40.))
    assert any('tilt' in r for r in status['reasons'])

    battery = VehicleStateMonitor(MonitorConfig(min_battery_voltage_v=21.))
    end = feed(battery, 1.)
    battery.on_battery(voltage_v=20.5, fraction=.1, received_ns=T0 + int(end*S))
    reasons = battery.status(T0 + int((end+.03)*S))['reasons']
    assert 'battery at 10%' in reasons and 'battery at 20.5 V' in reasons


def test_malformed_auxiliary_inputs_raise():
    monitor = VehicleStateMonitor()
    with pytest.raises(ValueError):
        monitor.on_state(connected=1, armed=False, guided=False, mode='LOITER', system_status=3,
                         received_ns=T0)
    with pytest.raises(ValueError):
        monitor.on_battery(voltage_v=math.nan, fraction=None, received_ns=T0)
    with pytest.raises(ValueError):
        monitor.on_battery(voltage_v=22., fraction=1.5, received_ns=T0)
    with pytest.raises(ValueError):
        monitor.on_gps(status=0, received_ns=-1)
    with pytest.raises(ValueError):
        MonitorConfig(max_odometry_age_s=0.)
    with pytest.raises(ValueError):
        VehicleStateMonitor(accepted_odometry_frames=())


# ---- yaw resets (EKF3 in-flight yaw alignment, compass / GSF resets, lane switches) ----------
def odom_turning(monitor, t_s, yaw, yaw_rate, position=(0., 0., 1.7), roll=0., linear=(0., 0., 0.)):
    """A sample whose gyro reports ``yaw_rate`` about the world vertical (body rates for a rolled body)."""
    from track_fly.mounts import quaternion_from_rpy
    q = quaternion_from_rpy(roll, 0., yaw)
    # Body rates whose world z component is yaw_rate: rotate (0, 0, r) into the body frame.
    x, y, z, w = q
    inverse = (-x, -y, -z, w)
    from track_fly.mounts import rotate
    angular = rotate(inverse, (0., 0., yaw_rate))
    stamp = T0 + int(t_s*S)
    return monitor.on_odometry(stamp_ns=stamp, frame_id='odom', child_frame_id='base_link', position=position,
                               orientation_xyzw=q, linear=linear, angular=angular, received_ns=stamp + 20_000_000)


@pytest.mark.parametrize('rate,roll', [(0., 0.), (.8, 0.), (3., 0.), (-2., math.radians(25.))])
def test_smooth_yawing_is_never_a_reset(rate, roll):
    monitor = VehicleStateMonitor()
    for i in range(200):
        t = i*.05
        odom_turning(monitor, t, yaw=rate*t, yaw_rate=rate, roll=roll)
    assert monitor.reset_count == 0 and monitor.last_reset is None


def test_heading_step_the_gyro_does_not_explain_is_a_yaw_reset():
    monitor = VehicleStateMonitor()
    for i in range(21):
        odom_turning(monitor, i*.05, yaw=.3*i*.05, yaw_rate=.3, position=(4., 2., 1.7))
    sample = odom_turning(monitor, 1.05, yaw=.3*1.05 + math.radians(12.), yaw_rate=.3, position=(4., 2., 1.7))
    assert sample.reset_count == monitor.reset_count == 1
    reset = monitor.last_reset
    assert reset['kind'] == 'yaw' and reset['yaw_rad'] == pytest.approx(math.radians(12.), abs=1e-3)
    assert reset['pivot'] == pytest.approx([4., 2., 1.7]) and reset['to'] == pytest.approx([4., 2., 1.7])
    status = monitor.status(T0 + int(1.1*S))
    assert not status['odometry']['healthy'] and 'jumped' in ' '.join(status['reasons'])
    assert status['odometry']['last_reset']['kind'] == 'yaw'
    json.dumps(status)


def test_small_heading_steps_and_long_gaps_are_not_judged_as_resets():
    monitor = VehicleStateMonitor()
    odom_turning(monitor, 0., yaw=0., yaw_rate=0.)
    odom_turning(monitor, .05, yaw=math.radians(5.), yaw_rate=0.)          # under the 8.6 deg threshold
    odom_turning(monitor, 1.05, yaw=math.radians(90.), yaw_rate=0.)        # a 1 s gap: rate unknown
    assert monitor.reset_count == 0


def test_position_reset_records_the_frame_shift_from_the_predicted_position():
    monitor = VehicleStateMonitor()
    for i in range(21):
        t = i*.05
        odom(monitor, t, position=(1.*t, 0., 1.7), linear=(1., 0., 0.))
    odom(monitor, 1.05, position=(1.05 + 6., -3., 1.7), linear=(1., 0., 0.))
    reset = monitor.last_reset
    assert monitor.reset_count == 1 and reset['kind'] == 'position' and reset['yaw_rad'] == 0.
    assert reset['pivot'] == pytest.approx([1.05, 0., 1.7]) and reset['to'] == pytest.approx([7.05, -3., 1.7])
    assert reset['position_jump_m'] == pytest.approx(math.hypot(6., 3.))


def test_yaw_reset_config_is_validated():
    for bad in (dict(yaw_jump_rad=0.), dict(yaw_rate_tolerance=-1.), dict(max_yaw_check_gap_s=float('nan'))):
        with pytest.raises(ValueError):
            MonitorConfig(**bad)
