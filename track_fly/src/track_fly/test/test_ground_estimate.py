"""Ground height from the LiDAR (ground_estimate.py)."""
import json
import math
from pathlib import Path

import numpy as np
import pytest

from track_fly.ground_estimate import (SCHEMA, GroundConfig, GroundEstimate, GroundTracker, estimate_ground,
                                       parse_ground_message)

S = 1_000_000_000
PACKAGE = Path(__file__).resolve().parents[1]


def flight_scan(ground_z=-.35, sensor=(0., 0., 1.6), *, noise=.02, seed=0, extra=()):
    """What an upside-down MID-360 sees from 1.95 m over flat ground: ground returns out to the horizon."""
    rng = np.random.default_rng(seed)
    n = 8000
    azimuth = rng.uniform(0, 2*math.pi, n)
    depression = np.radians(rng.uniform(1., 52., n))
    distance = (sensor[2]-ground_z)/np.tan(depression)
    keep = distance < 40
    points = np.stack((sensor[0] + distance*np.cos(azimuth), sensor[1] + distance*np.sin(azimuth),
                       ground_z + rng.normal(0, noise, n)), axis=1)[keep]
    return np.concatenate([points, *extra]) if extra else points


def test_flat_ground_is_found_to_a_centimetre():
    estimate = estimate_ground(flight_scan(), (0., 0., 1.6))
    assert estimate is not None and estimate.z_m == pytest.approx(-.35, abs=.01)
    assert estimate.spread_m < .04 and estimate.inlier_fraction > .9


def test_a_car_roof_and_tall_poles_do_not_lift_the_ground():
    rng = np.random.default_rng(3)
    roof = np.column_stack((rng.uniform(2, 4.5, 2500), rng.uniform(-1, 1, 2500), np.full(2500, .9)))
    poles = np.column_stack((np.full(1500, 6.), rng.uniform(-.2, .2, 1500), rng.uniform(-.35, 1.2, 1500)))
    estimate = estimate_ground(flight_scan(extra=(roof, poles)), (0., 0., 1.6))
    assert estimate.z_m == pytest.approx(-.35, abs=.015)


def test_a_few_stray_returns_below_the_ground_are_ignored():
    rng = np.random.default_rng(5)
    strays = np.column_stack((rng.uniform(-8, 8, 40), rng.uniform(-8, 8, 40), rng.uniform(-3., -1., 40)))
    assert estimate_ground(flight_scan(extra=(strays,)), (0., 0., 1.6)).z_m == pytest.approx(-.35, abs=.015)


def test_too_few_or_scattered_returns_give_no_estimate():
    assert estimate_ground(flight_scan()[:50], (0., 0., 1.6)) is None
    assert estimate_ground(np.empty((0, 3)), (0., 0., 1.6)) is None
    rng = np.random.default_rng(1)
    clutter = np.column_stack((rng.uniform(-10, 10, 3000), rng.uniform(-10, 10, 3000), rng.uniform(-3, 1, 3000)))
    assert estimate_ground(clutter, (0., 0., 1.6)) is None
    with pytest.raises(ValueError):
        estimate_ground(np.zeros((3, 2)), (0., 0., 1.))
    with pytest.raises(ValueError):
        estimate_ground(np.zeros((3, 3)), (0., float('nan'), 1.))


def test_configuration_is_validated():
    for bad in (dict(min_radius_m=5., max_radius_m=4.), dict(bin_m=0.), dict(min_points=3), dict(peak_fraction=0.)):
        with pytest.raises(ValueError):
            GroundConfig(**bad)


def test_real_mid360_bench_scan_finds_the_lab_floor():
    """10 November: the X6 on the bench, the floor 0.835 m below the upside-down LiDAR."""
    yaml = pytest.importorskip('yaml')
    from track_fly.livox_cloud import CloudLayout, compose, keep_mask, parse_points, transform_points
    from track_fly.mounts import load_mounts
    from track_fly.types import RigidTransform
    with np.load(PACKAGE/'test/fixtures/mid360_real_scan_2026-11-10.npz') as stored:
        fields = tuple((name, int(offset), int(datatype), int(count)) for name, offset, datatype, count in
                       (str(item).split(':') for item in stored['fields']))
        layout = CloudLayout(int(stored['width']), int(stored['height']), int(stored['point_step']),
                             int(stored['row_step']), bool(stored['is_bigendian']), fields)
        xyz, _ = parse_points(stored['data'].tobytes(), layout)
    mount = load_mounts(yaml.safe_load((PACKAGE/'config/vehicle_mounts.yaml').read_text()))['lidar']
    xyz = xyz[keep_mask(xyz, min_range_m=.3, max_range_m=40., self_box_m=(-.75, .75, -.75, .75, -.6, .35))]
    base_height = 1.
    world_from_lidar = compose(RigidTransform((0., 0., base_height), (0., 0., 0., 1.)), mount.base_from_sensor)
    world = transform_points(xyz, world_from_lidar)
    estimate = estimate_ground(world, world_from_lidar.translation, GroundConfig(min_points=100))
    lidar_z = world_from_lidar.translation[2]
    assert estimate is not None and lidar_z - estimate.z_m == pytest.approx(.835, abs=.05)


def test_tracker_takes_the_recent_median_and_goes_stale():
    tracker = GroundTracker(window_ns=S, max_age_ns=3*S)
    for i, z in enumerate((-.30, -.32, -.31, 5., -.31)):              # one outlier scan
        tracker.add(10*S + i*100_000_000, GroundEstimate(z, .02, 500, .9))
    current = tracker.current(10*S + 450_000_000)
    assert current['z_m'] == pytest.approx(-.31) and current['scans'] == 5
    assert tracker.current(10*S + 4*S) is None
    with pytest.raises(ValueError):
        tracker.add(10*S, GroundEstimate(0., .02, 500, .9))
    tracker.clear()
    assert tracker.current(10*S) is None


def test_ground_message_is_used_only_when_fresh_and_well_formed():
    message = lambda **changes: json.dumps({'schema': SCHEMA, 'stamp_ns': 10*S, 'z_m': -.3, **changes})
    assert parse_ground_message(message(), 10*S + 500_000_000) == -.3
    assert parse_ground_message(message(), 13*S) is None
    assert parse_ground_message(message(z_m=float('nan')).replace('NaN', 'NaN'), 10*S) is None
    assert parse_ground_message(message(schema='other'), 10*S) is None
    assert parse_ground_message('not json', 10*S) is None
    assert parse_ground_message(message(z_m=True), 10*S) is None
