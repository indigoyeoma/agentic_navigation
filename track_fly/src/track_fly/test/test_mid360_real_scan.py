"""What a real MID-360 sends, and the mount measured on the Aurelia X6.

The fixture is one scan and 2 s of the LiDAR's IMU captured on 10 November 2026
from the lab console's driver, with the X6 standing on the lab bench. Synthetic
clouds cannot show the things these tests pin: "no return" shots at the origin,
which way up the sensor really is, and where the floor lands.
"""
import json
from pathlib import Path

import numpy as np
import pytest

from track_fly.livox_cloud import (CloudLayout, keep_mask, parse_points, resolve_stamp, scan_midpoint_ns,
                                   transform_points)
from track_fly.mount_estimate import gravity_up, tilt_from_up
from track_fly.mounts import load_mounts
from track_fly.types import RigidTransform

PACKAGE = Path(__file__).resolve().parents[1]
FIXTURE = PACKAGE/'test/fixtures/mid360_real_scan_2026-11-10.npz'
FLOOR_BELOW_LIDAR_M = .835                     # measured on the bench that day


@pytest.fixture(scope='module')
def scan():
    with np.load(FIXTURE) as stored:
        fields = tuple((name, int(offset), int(datatype), int(count)) for name, offset, datatype, count in
                       (str(item).split(':') for item in stored['fields']))
        layout = CloudLayout(int(stored['width']), int(stored['height']), int(stored['point_step']),
                             int(stored['row_step']), bool(stored['is_bigendian']), fields)
        return dict(data=stored['data'].tobytes(), layout=layout, frame=str(stored['frame_id']),
                    header_ns=int(stored['header_ns']), arrival_ns=int(stored['arrival_ns']),
                    accel=stored['accel'], gyro=stored['gyro'])


def shipped_mounts():
    yaml = pytest.importorskip('yaml')
    return load_mounts(yaml.safe_load((PACKAGE/'config/vehicle_mounts.yaml').read_text()))


def points_above_lidar(xyz, base_from_lidar):
    """Height of each point above the sensor, with the vehicle level."""
    return transform_points(xyz, RigidTransform((0., 0., 0.), base_from_lidar.rotation))[:, 2]


def test_real_scan_has_the_layout_the_parser_expects(scan):
    assert scan['frame'] == 'livox_frame'
    layout = scan['layout']
    assert layout.point_step == 26 and layout.height == 1 and 19_000 < layout.width < 21_000
    assert [field[0] for field in layout.fields] == ['x', 'y', 'z', 'intensity', 'tag', 'line', 'timestamp']
    xyz, tag = parse_points(scan['data'], layout)
    assert len(xyz) == layout.width and len(tag) == layout.width and np.isfinite(xyz).all()


def test_no_return_shots_are_at_the_origin_and_never_kept(scan):
    xyz, _ = parse_points(scan['data'], scan['layout'])
    no_return = (xyz == 0).all(axis=1)
    assert .5 < no_return.mean() < .65
    assert not keep_mask(xyz, min_range_m=0., max_range_m=40.)[no_return].any()
    kept = keep_mask(xyz, min_range_m=.3, max_range_m=40., self_box_m=(-.75, .75, -.75, .75, -.6, .35))
    assert 1000 < kept.sum() < 8000


def test_real_stamps_are_the_first_point_on_the_host_clock(scan):
    field = {name: offset for name, offset, _, _ in scan['layout'].fields}['timestamp']
    times = np.ndarray((scan['layout'].width,), dtype='<f8', buffer=scan['data'], offset=field,
                       strides=(scan['layout'].point_step,))
    assert abs(times.min()-scan['header_ns']) < 1e6                    # the header is the first point
    assert times.max()-times.min() == pytest.approx(100e6, abs=2e6)    # and a scan lasts 100 ms
    assert 90e6 < scan['arrival_ns']-scan['header_ns'] < 150e6
    start, source = resolve_stamp(scan['header_ns'], scan['arrival_ns'])
    assert source == 'sensor' and start == scan['header_ns']
    assert scan_midpoint_ns(start, scan['arrival_ns']) == scan['header_ns']+50_000_000


def test_scan_midpoint_never_passes_the_arrival_time():
    assert scan_midpoint_ns(1_000, 1_000) == 1_000
    assert scan_midpoint_ns(1_000, 200_000_000) == 50_001_000
    assert scan_midpoint_ns(1_000, 20_000_000) == 20_000_000


def test_the_lidar_imu_says_upside_down_and_the_shipped_mount_agrees(scan):
    reading = gravity_up(scan['accel'], scan['gyro'])
    assert reading.up[2] < -.99 and reading.magnitude == pytest.approx(1., abs=.02)    # in g, not m/s^2
    pitch, roll = np.degrees(tilt_from_up(reading.up))
    yaml = pytest.importorskip('yaml')
    section = yaml.safe_load((PACKAGE/'config/vehicle_mounts.yaml').read_text())['lidar']
    assert roll == pytest.approx(section['roll_deg'], abs=1.) and pitch == pytest.approx(section['pitch_deg'], abs=1.)


def test_shipped_mount_puts_the_real_floor_below_the_lidar(scan):
    xyz, _ = parse_points(scan['data'], scan['layout'])
    points = xyz[keep_mask(xyz, min_range_m=1.2, max_range_m=15.)].astype(np.float64)
    heights = points_above_lidar(points, shipped_mounts()['lidar'].base_from_sensor)
    histogram, edges = np.histogram(heights, bins=np.arange(-1.2, .5, .02))
    assert edges[np.argmax(histogram)] == pytest.approx(-FLOOR_BELOW_LIDAR_M, abs=.04)
    # Upside down the view is -52..+7 degrees, so nothing may appear well above the horizon.
    elevation = np.degrees(np.arcsin(heights/np.linalg.norm(points, axis=1)))
    assert elevation.max() < 9.
    # Declaring the sensor upright (the old placeholder) puts that same floor above it.
    upright = points_above_lidar(points, RigidTransform((0., 0., 0.), (0., 0., 0., 1.)))
    histogram, edges = np.histogram(upright, bins=np.arange(-.5, 1.2, .02))
    assert edges[np.argmax(histogram)] > .5


def test_shipped_native_driver_config_matches_the_real_network():
    config = json.loads((PACKAGE/'config/mid360_config.json').read_text())
    assert config['lidar_configs'][0]['ip'] == '192.168.1.189'
    host = config['MID360']['host_net_info']
    assert {host['cmd_data_ip'], host['push_msg_ip'], host['point_data_ip'], host['imu_data_ip']} == {'192.168.1.89'}
