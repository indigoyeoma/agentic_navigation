"""LiDAR-inertial odometry as a vehicle pose: frames, propagation, clock, health (lio_odometry.py)."""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from track_fly.lio_odometry import (MID360_IMU_IN_LIDAR, HealthConfig, LioFrame, LioHealth, LioPropagator, LioState,
                                    ReferenceComparison, SensorClock, base_from_imu, exp_so3, matrix_to_quat,
                                    parse_fast_lio_status, quat_to_matrix, rotation_from_rpy, state_from_status,
                                    tilt_of, wrap, yaw_of)
from track_fly.mounts import load_mounts, quaternion_from_rpy
from track_fly.types import RigidTransform

PACKAGE = Path(__file__).resolve().parents[1]
FIXTURE = PACKAGE/'test/fixtures/mid360_real_scan_2026-11-10.npz'
G = np.array((0., 0., -9.81))
NS = 1_700_000_000_000_000_000


def shipped_lidar_mount():
    yaml = pytest.importorskip('yaml')
    return load_mounts(yaml.safe_load((PACKAGE/'config/vehicle_mounts.yaml').read_text()))['lidar'].base_from_sensor


def inverted_mount():
    """Upside down and turned 88 degrees, like the X6's (exact numbers so the tests do not depend on the file)."""
    return RigidTransform((.10, 0., -.11), quaternion_from_rpy(math.radians(-179.4), math.radians(-.55),
                                                               math.radians(88.)))


def truth_base(t):
    """A base_link trajectory with every degree of freedom moving: ``(rotation, position)`` in the world."""
    rotation = rotation_from_rpy(math.radians(3.)+.2*math.sin(.7*t), math.radians(-2.)+.15*math.sin(.5*t+1.),
                                 math.radians(40.)+.6*t)
    return rotation, np.array((5.+1.2*t, -3.+.8*math.sin(.4*t), 1.5+.3*t))


def lio_world(mount, t0=0.):
    """What FAST-LIO would report for ``truth_base``: its world is the IMU frame at ``t0``."""
    r_bi, p_bi = base_from_imu(mount)

    def imu_in_world(t):
        r_wb, p_wb = truth_base(t)
        return r_wb @ r_bi, p_wb + r_wb @ p_bi
    r_w0, p_w0 = imu_in_world(t0)

    def lio_from_imu(t):
        r_wi, p_wi = imu_in_world(t)
        return r_w0.T @ r_wi, r_w0.T @ (p_wi - p_w0)
    return lio_from_imu, r_w0.T @ G, (r_bi, p_bi)


# ---- rotations ---------------------------------------------------------------------------------------
def test_rotation_helpers_agree_with_the_mount_conventions():
    for rpy in ((.1, -.2, .3), (math.radians(-179.4), math.radians(-.55), math.radians(88.)), (0., 0., 3.1)):
        matrix = rotation_from_rpy(*rpy)
        assert np.allclose(matrix, quat_to_matrix(quaternion_from_rpy(*rpy)), atol=1e-12)
        assert np.allclose(quat_to_matrix(matrix_to_quat(matrix)), matrix, atol=1e-12)
        assert matrix_to_quat(matrix)[3] >= 0
    assert yaw_of(rotation_from_rpy(.2, -.1, 1.1)) == pytest.approx(1.1)
    assert tilt_of(rotation_from_rpy(.2, 0., 2.)) == pytest.approx(.2)
    assert np.allclose(exp_so3((0., 0., .5)), rotation_from_rpy(0., 0., .5), atol=1e-12)
    assert np.allclose(exp_so3((1e-12, 0., 0.)), np.eye(3), atol=1e-9)
    assert wrap(3.5) == pytest.approx(3.5-2*math.pi)
    with pytest.raises(ValueError):
        quat_to_matrix((0., 0., 0., 2.))


def test_the_imu_sits_where_the_manual_says_inside_the_sensor():
    rotation, translation = base_from_imu(RigidTransform((0., 0., 0.), (0., 0., 0., 1.)))
    assert np.allclose(rotation, np.eye(3)) and np.allclose(translation, MID360_IMU_IN_LIDAR)
    # FAST-LIO's mid360.yaml states the inverse: the LiDAR origin in the IMU frame.
    assert np.allclose(-np.asarray(MID360_IMU_IN_LIDAR), (-.011, -.02329, .04412))
    # Upside down, the IMU (4.4 cm "below" the LiDAR origin in the sensor frame) is above it on the vehicle.
    rotation, translation = base_from_imu(inverted_mount())
    assert translation[2] > inverted_mount().translation[2] + .04
    with pytest.raises(ValueError):
        base_from_imu(((1, 0, 0), (0, 1, 0), (0, 0, 1)))


# ---- the frame -------------------------------------------------------------------------------------------
@pytest.mark.parametrize('mount', [RigidTransform((0., 0., 0.), (0., 0., 0., 1.)), inverted_mount()],
                         ids=['upright', 'upside-down'])
def test_anchored_frame_reproduces_the_vehicle_pose_everywhere(mount):
    lio_from_imu, gravity, imu_mount = lio_world(mount)
    frame = LioFrame(imu_mount)
    with pytest.raises(LookupError):
        frame.base_pose(lio_from_imu(0.))
    r0, p0 = truth_base(0.)
    anchor = frame.anchor(lio_from_imu(0.), gravity, position=p0, yaw_rad=yaw_of(r0), stamp_ns=NS, source='reference')
    # Roll and pitch were not given: they come from gravity, and match the truth.
    assert anchor.roll_rad == pytest.approx(math.radians(3.), abs=1e-9)
    assert anchor.pitch_rad == pytest.approx(math.radians(-2.)+.15*math.sin(1.), abs=1e-9)
    assert anchor.gravity_m_s2 == pytest.approx(9.81)
    for t in np.linspace(0., 20., 41):
        rotation, position = frame.base_pose(lio_from_imu(t))
        r_true, p_true = truth_base(t)
        assert np.allclose(rotation, r_true, atol=1e-9) and np.allclose(position, p_true, atol=1e-9)
    assert frame.gravity_tilt_rad(gravity) == pytest.approx(0., abs=1e-7)
    axis = np.cross(gravity, (1., 0., 0.))                 # any axis square to gravity
    tipped = exp_so3(axis/np.linalg.norm(axis)*math.radians(5.)) @ gravity
    assert frame.gravity_tilt_rad(tipped) == pytest.approx(math.radians(5.), abs=1e-6)
    # A velocity of the LIO frame turns with it into the world.
    assert np.allclose(frame.world_vector(lio_from_imu(0.)[0] @ np.array((1., 0., 0.))),
                       frame.imu_pose(lio_from_imu(0.))[0] @ np.array((1., 0., 0.)), atol=1e-9)


def test_anchor_at_a_configured_start_pose_is_level_and_faces_the_given_heading():
    lio_from_imu, gravity, imu_mount = lio_world(inverted_mount())
    frame = LioFrame(imu_mount)
    frame.anchor(lio_from_imu(0.), gravity, position=(2., 3., .2), yaw_rad=math.radians(90.), stamp_ns=NS, source='fixed')
    rotation, position = frame.base_pose(lio_from_imu(0.))
    assert np.allclose(position, (2., 3., .2), atol=1e-9)
    assert yaw_of(rotation) == pytest.approx(math.radians(90.), abs=1e-9)
    # The world's z is "up" whatever the heading: the body tilts by the truth's roll and pitch only.
    r_true, _ = truth_base(0.)
    assert tilt_of(rotation) == pytest.approx(tilt_of(r_true), abs=1e-9)
    # Later poses are the truth's, turned and shifted by the constant difference between the two anchors.
    r1, p1 = frame.base_pose(lio_from_imu(7.))
    rt1, pt1 = truth_base(7.)
    turn = rotation_from_rpy(0., 0., math.radians(90.) - yaw_of(r_true))
    assert np.allclose(r1, turn @ rt1, atol=1e-9)
    assert np.allclose(p1, turn @ (pt1 - truth_base(0.)[1]) + np.array((2., 3., .2)), atol=1e-9)


def test_levelling_follows_the_filter_slowly_and_turns_about_the_anchor_point():
    """At rest an accelerometer bias looks like a tilt: the first gravity estimate is off, later ones are not."""
    lio_from_imu, gravity, imu_mount = lio_world(inverted_mount())
    frame = LioFrame(imu_mount)
    axis = np.cross(gravity, (1., 0., 0.))
    early = exp_so3(axis/np.linalg.norm(axis)*math.radians(.6)) @ gravity          # 0.6 degree wrong
    r0, p0 = truth_base(0.)
    frame.anchor(lio_from_imu(0.), early, position=p0, yaw_rad=yaw_of(r0), stamp_ns=NS, source='fixed')
    with pytest.raises(ValueError):
        frame.relevel(gravity, max_step_rad=-1.)
    wrong = frame.base_pose(lio_from_imu(10.))
    truth = truth_base(10.)
    # Frozen there, the pose 12 m away is off by about 12 m * 0.6 degree.
    assert .05 < np.linalg.norm(wrong[1] - truth[1]) < .2
    assert frame.levelling_correction_rad == 0. and frame.gravity_drift_rad(gravity) == pytest.approx(math.radians(.6))
    step = math.radians(.02)
    remaining = frame.relevel(gravity, max_step_rad=step)
    assert remaining == pytest.approx(math.radians(.58), abs=1e-9)                # at most one step at a time
    assert frame.levelling_correction_rad == pytest.approx(step, abs=1e-9)
    for _ in range(40):
        previous = frame.base_pose(lio_from_imu(10.))[1]
        remaining = frame.relevel(gravity, max_step_rad=step)
        moved = np.linalg.norm(frame.base_pose(lio_from_imu(10.))[1] - previous)
        assert moved < 12.5*step + 1e-9                                          # 12 m from the anchor
        # The anchor itself does not move, and keeps its heading.
        rotation, position = frame.base_pose(lio_from_imu(0.))
        assert np.allclose(position, p0, atol=1e-9) and yaw_of(rotation) == pytest.approx(yaw_of(r0), abs=1e-9)
    assert remaining == pytest.approx(0., abs=1e-7)
    assert frame.relevel(gravity, max_step_rad=step) == pytest.approx(0., abs=1e-7)
    assert frame.levelling_correction_rad == pytest.approx(math.radians(.6), abs=1e-6)
    for t in (0., 3., 10., 20.):
        rotation, position = frame.base_pose(lio_from_imu(t))
        r_true, p_true = truth_base(t)
        assert np.allclose(rotation, r_true, atol=1e-6) and np.allclose(position, p_true, atol=1e-6)
    # A frozen frame (step 0) stays where the anchor put it.
    frozen = LioFrame(imu_mount)
    frozen.anchor(lio_from_imu(0.), early, position=p0, yaw_rad=yaw_of(r0), stamp_ns=NS, source='fixed')
    assert frozen.relevel(gravity, max_step_rad=0.) == pytest.approx(math.radians(.6))
    assert np.allclose(frozen.base_pose(lio_from_imu(10.))[1], wrong[1])
    with pytest.raises(LookupError):
        LioFrame(imu_mount).relevel(gravity, max_step_rad=step)


def test_anchor_rejects_nonsense():
    lio_from_imu, gravity, imu_mount = lio_world(inverted_mount())
    frame = LioFrame(imu_mount)
    good = dict(position=(0., 0., 0.), yaw_rad=0., stamp_ns=NS, source='fixed')
    for bad in (dict(good, yaw_rad=float('nan')), dict(good, source='gps'), dict(good, stamp_ns=0),
                dict(good, position=(0., 0.))):
        with pytest.raises(ValueError):
            frame.anchor(lio_from_imu(0.), gravity, **bad)
    with pytest.raises(ValueError):
        frame.anchor(lio_from_imu(0.), (0., 0., -1.), **good)            # 1 m/s^2 is not gravity
    with pytest.raises(ValueError):
        frame.anchor((np.eye(3)*2., np.zeros(3)), gravity, **good)       # not a rotation
    assert not frame.anchored
    frame.anchor(lio_from_imu(0.), gravity, **good)
    frame.clear()
    assert not frame.anchored and frame.anchor_info is None


def test_base_twist_accounts_for_the_lever_arm_and_the_inverted_imu():
    mount = inverted_mount()
    r_bi, p_bi = base_from_imu(mount)
    frame = LioFrame((r_bi, p_bi))
    # The vehicle turns on the spot at 0.8 rad/s about the world's z, base_link origin at rest, heading 30 deg.
    r_wb = rotation_from_rpy(0., 0., math.radians(30.))
    omega_world = np.array((0., 0., .8))
    r_wi = r_wb @ r_bi
    v_imu_world = np.cross(omega_world, r_wb @ p_bi)                      # the IMU swings around base_link
    gyro_imu = r_wi.T @ omega_world
    assert gyro_imu[2] == pytest.approx(-.8, abs=.02)                    # upside down: it reads the turn negative
    linear, angular = frame.base_twist(r_wi, v_imu_world, gyro_imu)
    assert np.allclose(linear, 0., atol=1e-12)
    assert np.allclose(angular, (0., 0., .8), atol=1e-12)
    # Flying forward at 2 m/s without turning: forward in base_link.
    linear, angular = frame.base_twist(r_wi, r_wb @ np.array((2., 0., 0.)), np.zeros(3))
    assert np.allclose(linear, (2., 0., 0.), atol=1e-12) and np.allclose(angular, 0.)


def test_real_imu_on_the_bench_levels_the_vehicle_with_the_shipped_mount():
    """2 s of the real MID-360 IMU (in g, upside down) with the X6 standing on the lab bench."""
    with np.load(FIXTURE) as stored:
        accel = np.asarray(stored['accel'], dtype=float)
    assert .98 < np.linalg.norm(accel.mean(axis=0)) < 1.03 and accel[:, 2].mean() < -.9     # g, z downwards
    # FAST-LIO at start-up: the world is the IMU frame, gravity is minus the mean specific force, scaled to 9.81.
    gravity = -accel.mean(axis=0)/np.linalg.norm(accel.mean(axis=0))*9.81
    frame = LioFrame(base_from_imu(shipped_lidar_mount()))
    anchor = frame.anchor((np.eye(3), np.zeros(3)), gravity, position=(0., 0., 0.), yaw_rad=0., stamp_ns=NS,
                          source='fixed')
    rotation, _ = frame.base_pose((np.eye(3), np.zeros(3)))
    # The vehicle stood (nearly) level: without the measured mount this would read about 180 degrees.
    assert math.degrees(tilt_of(rotation)) < 1.5
    assert abs(math.degrees(anchor.roll_rad)) < 1.5 and abs(math.degrees(anchor.pitch_rad)) < 1.5
    wrong = LioFrame(base_from_imu(RigidTransform((0., 0., 0.), (0., 0., 0., 1.))))
    wrong.anchor((np.eye(3), np.zeros(3)), gravity, position=(0., 0., 0.), yaw_rad=0., stamp_ns=NS, source='fixed')
    # With an upright mount declared, the same samples say the vehicle hangs upside down.
    assert math.degrees(tilt_of(wrong.base_pose((np.eye(3), np.zeros(3)))[0])) > 175.
    assert abs(math.degrees(wrong.anchor_info.roll_rad)) > 175.


# ---- the sensor's clock ------------------------------------------------------------------------------------
def test_synchronised_sensor_stamps_are_used_as_they_are():
    clock = SensorClock()
    with pytest.raises(LookupError):
        clock.to_host(NS)
    clock.observe(NS, NS + 3_000_000)
    assert clock.source == 'sensor' and clock.offset_ns == 0 and clock.to_host(NS + 5) == NS + 5
    clock.observe(NS + 10_000_000, NS + 10_000_000 + 900_000_000)       # one absurd delay does not switch clocks
    assert clock.source == 'sensor' and clock.to_host(NS) == NS
    with pytest.raises(ValueError):
        clock.observe(0, NS)


def test_unsynchronised_sensor_gets_the_offset_of_its_least_delayed_message():
    clock = SensorClock()
    boot = NS - 1234_000_000_000                                        # the sensor counts from its power-up
    delays = [2_000_000, 5_000_000, 1_000_000, 40_000_000, 3_000_000]
    outputs = []
    for i, delay in enumerate(delays):
        stamp = 1234_000_000_000 + i*5_000_000
        clock.observe(stamp, boot + stamp + delay)
        outputs.append(clock.to_host(stamp))
    assert clock.source == 'arrival'
    assert outputs == sorted(outputs) and len(set(outputs)) == len(outputs)       # never backwards
    # After the 1 ms message the offset is the true offset plus 1 ms (and may only creep up slowly).
    stamp = 1234_000_000_000 + 4*5_000_000
    assert 1_000_000 <= clock.to_host(stamp) - (boot + stamp) <= 1_100_000
    assert abs(clock.offset_ns*1e-9 - (boot*1e-9)) < 1e-2


# ---- propagation ---------------------------------------------------------------------------------------------
def test_propagation_carries_the_last_answer_to_each_imu_sample():
    bias = np.array((.01, -.02, .005))
    rate = np.array((.1, -.05, .7))                                       # constant body rate
    velocity = np.array((1.5, -.4, .2))

    def truth(t):
        return exp_so3(rate*t), velocity*t

    propagator = LioPropagator()
    assert propagator.propagate() is None
    assert propagator.add_imu(NS, rate + bias) is True
    assert propagator.propagate() is None                                 # no FAST-LIO answer yet
    with pytest.raises(ValueError):
        propagator.add_state('state')
    # IMU at 200 Hz; an answer for t = 0.1, 0.2, ... arrives 40 ms late.
    answers = {}
    for i in range(1, 141):
        t_ns = i*5_000_000
        for k in range(1, 8):
            if t_ns == k*100_000_000 + 40_000_000:
                rotation, position = truth(k*.1)
                propagator.add_state(LioState(NS + k*100_000_000, rotation, position, velocity, bias))
        assert propagator.add_imu(NS + t_ns, rate + bias) is True
        answers[i] = propagator.propagate()
    assert answers[10] is None and answers[27] is None                    # before the first answer arrived
    checked = 0
    for i, result in answers.items():
        if result is None:
            continue
        stamp, rotation, position, gyro = result
        r_true, p_true = truth((stamp - NS)*1e-9)
        assert stamp == NS + i*5_000_000
        assert np.allclose(rotation, r_true, atol=1e-9) and np.allclose(position, p_true, atol=1e-9)
        assert np.allclose(gyro, rate, atol=1e-12)                        # the bias is removed
        checked += 1
    assert checked > 100
    assert propagator.add_imu(NS + 140*5_000_000, rate) is False          # a stamp that did not advance
    with pytest.raises(ValueError):
        propagator.add_state(LioState(NS + 100_000_000, np.eye(3), np.zeros(3), velocity, bias))


def test_propagation_restarts_from_every_new_answer_and_stops_when_the_filter_stalls():
    propagator = LioPropagator(max_age_ns=300_000_000)
    zero = np.zeros(3)
    propagator.add_state(LioState(NS, np.eye(3), zero, np.array((1., 0., 0.)), zero))
    propagator.add_imu(NS + 50_000_000, (0., 0., 1.))
    _, rotation, position, _ = propagator.propagate()
    assert yaw_of(rotation) == pytest.approx(.05) and position[0] == pytest.approx(.05)
    # A new answer replaces what was integrated: the correction is applied at once.
    propagator.add_state(LioState(NS + 60_000_000, rotation_from_rpy(0., 0., 1.), np.array((9., 0., 0.)), zero, zero))
    propagator.add_imu(NS + 70_000_000, (0., 0., 0.))
    _, rotation, position, _ = propagator.propagate()
    assert yaw_of(rotation) == pytest.approx(1.) and np.allclose(position, (9., 0., 0.))
    for i in range(1, 80):
        propagator.add_imu(NS + 70_000_000 + i*5_000_000, (0., 0., 0.))
    assert propagator.propagate() is None                                 # 0.4 s without an answer: stale
    propagator.add_imu(NS + 2_000_000_000, (0., 0., 0.))
    assert propagator.gaps == 1
    propagator.clear()
    assert propagator.state is None and propagator.propagate() is None


# ---- health ----------------------------------------------------------------------------------------------------
def healthy_diag(**changes):
    return {'effective_points': 800, 'residual_mean': .03, 'imu_samples': 20, 'point_times': True, **changes}


def test_health_reports_what_is_wrong_in_words():
    health = LioHealth()
    report = health.report(NS)
    assert not report['healthy'] and 'no LiDAR odometry received' in report['reasons'][0]
    for i in range(12):
        health.on_state(NS + i*100_000_000, speed_m_s=1., gravity_tilt_rad=.01, diagnostics=healthy_diag())
    now = NS + 11*100_000_000 + 30_000_000
    report = health.report(now)
    assert report['healthy'] and report['fresh'] and report['rate_hz'] == pytest.approx(10.) and not report['notes']
    assert report['scans'] == 12
    report = health.report(now + 1_000_000_000)
    assert not report['healthy'] and 'old' in report['reasons'][0]

    def after(**kwargs):
        local = LioHealth(HealthConfig())
        for i in range(8):
            local.on_state(NS + i*100_000_000, **{'speed_m_s': 1., 'gravity_tilt_rad': .01,
                                                  'diagnostics': healthy_diag(), **kwargs})
        return local.report(NS + 7*100_000_000 + 10_000_000)
    assert 'not plausible' in after(speed_m_s=40.)['reasons'][0]
    assert 'gravity estimate moved' in after(gravity_tilt_rad=math.radians(12.))['reasons'][0]
    assert 'too little structure' in after(diagnostics=healthy_diag(effective_points=12))['reasons'][0]
    assert 'residual' in after(diagnostics=healthy_diag(residual_mean=.6))['reasons'][0]
    thin = after(diagnostics=healthy_diag(point_times=False, imu_samples=3))
    assert thin['healthy'] and len(thin['notes']) == 2
    # A single thin scan is not a failure.
    health.on_state(now + 50_000_000, speed_m_s=1., gravity_tilt_rad=.01, diagnostics=healthy_diag(effective_points=3))
    assert health.report(now + 60_000_000)['healthy']
    # Flat ground and nothing else: plenty of matched points and a small residual, but nothing holds the
    # position sideways. FAST-LIO reports how many points constrain its weakest direction.
    flat = LioHealth()
    for i in range(4):
        flat.on_state(NS + i*100_000_000, speed_m_s=1., diagnostics=healthy_diag(translation_constraint=[.8, 1.1, 1900.]))
    assert flat.report(NS + 3*100_000_000 + 1)['healthy'] and not flat.unconstrained          # not yet: 4 scans
    for i in range(4, 12):
        flat.on_state(NS + i*100_000_000, speed_m_s=1., diagnostics=healthy_diag(translation_constraint=[.8, 1.1, 1900.]))
    report = flat.report(NS + 11*100_000_000 + 1)
    assert flat.unconstrained and not report['healthy'] and 'nothing to hold its position' in report['reasons'][0]
    assert report['constraint_points'] == pytest.approx(.8) and report['unconstrained_scans'] == 8
    # A few points flickering past the threshold are not a recovery ...
    for i in range(12, 16):
        flat.on_state(NS + i*100_000_000, speed_m_s=1., diagnostics=healthy_diag(translation_constraint=[5., 300., 1900.]))
    assert flat.unconstrained and not flat.report(NS + 15*100_000_000 + 1)['healthy']
    # ... nor is one good second interrupted: only ten well-constrained scans in a row are.
    for i in range(16, 25):
        flat.on_state(NS + i*100_000_000, speed_m_s=1., diagnostics=healthy_diag(translation_constraint=[60., 300., 1900.]))
    assert flat.unconstrained
    flat.on_state(NS + 25*100_000_000, speed_m_s=1., diagnostics=healthy_diag(translation_constraint=[60., 300., 1900.]))
    report = flat.report(NS + 25*100_000_000 + 1)
    # Constrained again, and usable, but it says that it slid.
    assert report['healthy'] and not flat.unconstrained and 'may have slid' in report['notes'][0]
    assert after(diagnostics=healthy_diag(translation_constraint=[80., 200., 900.]))['notes'] == []
    # A few thin poles: usable, with a warning.
    weak = after(diagnostics=healthy_diag(translation_constraint=[8., 40., 900.]))
    assert weak['healthy'] and 'decimetres of drift' in weak['notes'][0]
    slow = LioHealth()
    for i in range(6):
        slow.on_state(NS + i*400_000_000, speed_m_s=0., diagnostics=healthy_diag())
    assert 'rate' in slow.report(NS + 5*400_000_000 + 1)['reasons'][0]
    with pytest.raises(ValueError):
        HealthConfig(max_age_s=0.)
    with pytest.raises(ValueError):
        LioHealth(config='strict')


# ---- against the autopilot ----------------------------------------------------------------------------------------
def test_comparison_with_the_autopilot_pose():
    comparison = ReferenceComparison()
    assert comparison.report() is None
    level = np.eye(3)
    comparison.add(level, (0., 0., 1.), level, (0., 0., 1.))
    comparison.add(rotation_from_rpy(0., 0., .1), (3.3, 4., 1.5), rotation_from_rpy(0., 0., .05), (3., 4.4, 1.3))
    last = comparison.add(level, (10., 4., 1.5), rotation_from_rpy(0., 0., -.02), (10., 4.1, 1.5))
    assert last['horizontal_m'] == pytest.approx(.1) and last['yaw_rad'] == pytest.approx(.02)
    report = comparison.report()
    assert report['samples'] == 3 and report['max_horizontal_m'] == pytest.approx(.5)
    assert report['max_vertical_m'] == pytest.approx(.2) and report['max_yaw_rad'] == pytest.approx(.05)
    assert report['path_m'] == pytest.approx(math.sqrt(3.3**2+4**2+.5**2) + 6.7)
    comparison.clear()
    assert comparison.report() is None


# ---- FAST-LIO's status line ------------------------------------------------------------------------------------------
STATUS = {'schema': 'fast_lio.status.v1', 'stamp': 1794357889.286550441, 'scan_begin': 1794357889.186,
          'position': [1., 2., 3.], 'orientation': [0., 0., math.sin(.25), math.cos(.25)],
          'position_variance': [1e-4, 1e-4, 1e-4], 'rotation_variance': [1e-5, 1e-5, 1e-5],
          'gravity': [.1, -.2, 9.8], 'velocity': [.5, 0., 0.], 'gyro_bias': [.001, .002, .003],
          'accel_bias': [0., 0., 0.], 'points_in': 19968, 'returns': 8400, 'point_times': True,
          'scan_points': 4100, 'down_points': 900, 'effective_points': 850, 'residual_mean': .021,
          'map_points': 30000, 'imu_samples': 20, 'process_ms': 6.5, 'scans': 42}


def test_fast_lio_status_line_is_parsed_or_refused():
    data = parse_fast_lio_status(json.dumps(STATUS))
    state = state_from_status(data)
    assert state.stamp_ns == 1794357889286550441 or abs(state.stamp_ns - 1794357889286550441) < 1000
    assert yaw_of(state.rotation) == pytest.approx(.5) and np.allclose(state.position, (1., 2., 3.))
    assert np.allclose(state.velocity, (.5, 0., 0.)) and np.allclose(state.gyro_bias, (.001, .002, .003))
    for broken in (dict(STATUS, schema='other'), dict(STATUS, gravity=[1., 2.]), dict(STATUS, stamp=0.),
                   dict(STATUS, orientation=[0., 0., 0., 2.]), {k: v for k, v in STATUS.items() if k != 'velocity'}):
        assert parse_fast_lio_status(json.dumps(broken)) is None
    assert parse_fast_lio_status('{"position": [NaN') is None and parse_fast_lio_status(None) is None
    assert parse_fast_lio_status(json.dumps(STATUS).replace('9.8]', 'NaN]')) is None
