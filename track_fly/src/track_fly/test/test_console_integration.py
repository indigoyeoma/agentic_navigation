"""Reading the lab console: MCAP recordings, topic presets, health verdicts, mount estimation, replay.

The console itself (``~/console``) is never written: recordings are opened for
reading, and every ROS test here runs on a private DDS domain.
"""
import ctypes
import ctypes.util
import json
import math
import os
from pathlib import Path
import struct
import time

import numpy as np
import pytest

from track_fly import console
from track_fly.console_health import COMMAND_TYPES, StreamStats, evaluate, format_report, overall
from track_fly.mcap_bag import (MAGIC, McapError, bag_files, cdr_header, iter_messages, summary,
                                with_header_stamp)
from track_fly.mount_estimate import (NotStill, StaticTree, camera_tilt_from_up, combine_planes,
                                      fit_ground_plane, gravity_up, rotation_angle_deg, tilt_from_up,
                                      up_in_base, up_in_sensor_for_mount)
from track_fly.mounts import load_mounts, quaternion_from_rpy, rotate

CONFIG = Path(__file__).resolve().parents[1]/'config'
REAL_BAG = Path(console.DEFAULT_BAG)
S = 1_000_000_000


# ------------------------------------------------------------ MCAP fixtures ----

def _string(text):
    data = text.encode()
    return struct.pack('<I', len(data)) + data


def _record(op, body):
    return struct.pack('<BQ', op, len(body)) + body


def _zstd(data):
    lib = ctypes.CDLL(ctypes.util.find_library('zstd'))
    lib.ZSTD_compressBound.restype = ctypes.c_size_t
    lib.ZSTD_compress.restype = ctypes.c_size_t
    lib.ZSTD_compress.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p, ctypes.c_size_t, ctypes.c_int]
    bound = lib.ZSTD_compressBound(ctypes.c_size_t(len(data)))
    out = ctypes.create_string_buffer(bound)
    size = lib.ZSTD_compress(out, bound, data, len(data), 3)
    return out.raw[:size]


def write_mcap(path, messages, compression='', chunks=1):
    """``messages``: [(topic, type, log_time_ns, data)] -> an MCAP file like rosbag2 writes."""
    schemas, channels, records = {}, {}, []
    for topic, kind, _, _ in messages:
        if kind not in schemas:
            schemas[kind] = len(schemas) + 1
            records.append(_record(3, struct.pack('<H', schemas[kind]) + _string(kind) + _string('ros2msg')
                                   + struct.pack('<I', 0)))
        if topic not in channels:
            channels[topic] = len(channels) + 1
            records.append(_record(4, struct.pack('<HH', channels[topic], schemas[kind]) + _string(topic)
                                   + _string('cdr') + struct.pack('<I', 0)))
    message_records = [_record(5, struct.pack('<HIQQ', channels[topic], i, log, log) + data)
                       for i, (topic, _, log, data) in enumerate(messages)]
    groups = np.array_split(np.arange(len(message_records)), chunks)
    out = MAGIC + _record(1, _string('ros2') + _string('track_fly test'))
    for index, group in enumerate(groups):
        payload = b''.join((records if index == 0 else []) + [message_records[i] for i in group])
        stored = _zstd(payload) if compression == 'zstd' else payload
        chunk = (struct.pack('<QQQI', 0, 0, len(payload), 0) + _string(compression)
                 + struct.pack('<Q', len(stored)) + stored)
        out += _record(6, chunk)
    out += _record(15, struct.pack('<I', 0)) + _record(2, struct.pack('<QQI', 0, 0, 0)) + MAGIC
    Path(path).write_bytes(out)


def header_message(stamp_ns, frame, payload=b'\x07\x08\x09'):
    """A CDR std_msgs/Header followed by opaque bytes (the layout of every sensor message)."""
    frame_bytes = frame.encode() + b'\x00'
    data = b'\x00\x01\x00\x00' + struct.pack('<iII', stamp_ns // S, stamp_ns % S, len(frame_bytes)) + frame_bytes
    return data + payload


def write_bag_dir(directory, topics):
    """A rosbag2 directory: metadata.yaml (as the console's rosbag2 writes it) and one MCAP file."""
    import yaml
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    messages = [item for item in topics]
    write_mcap(directory/f'{directory.name}_0.mcap', messages)
    counts = {}
    for topic, kind, _, _ in messages:
        counts.setdefault(topic, [kind, 0])[1] += 1
    metadata = {'rosbag2_bagfile_information': {'version': 9, 'storage_identifier': 'mcap',
                'topics_with_message_count': [{'topic_metadata': {'name': topic, 'type': kind},
                                               'message_count': count}
                                              for topic, (kind, count) in counts.items()]}}
    (directory/'metadata.yaml').write_text(yaml.safe_dump(metadata))
    return directory


# --------------------------------------------------------------- mcap_bag ----

@pytest.mark.parametrize('compression', ['', 'zstd'])
def test_mcap_reader_returns_recorded_messages_in_order_and_filters_topics(tmp_path, compression):
    if compression == 'zstd' and not ctypes.util.find_library('zstd'):
        pytest.skip('no libzstd')
    messages = [('/mavros/livox/lidar', 'sensor_msgs/msg/PointCloud2', 10*S + i, header_message(10*S + i, 'livox_frame'))
                for i in range(3)] + [('/mavros/realsense/imu', 'sensor_msgs/msg/Imu', 11*S, b'\x00\x01\x00\x00abc')]
    path = tmp_path/'bag.mcap'
    write_mcap(path, messages, compression=compression, chunks=2)
    read = list(iter_messages(path))
    assert [(m.topic, m.log_time_ns, m.data) for m in read] == [(t, log, d) for t, _, log, d in messages]
    assert read[0].channel.schema == 'sensor_msgs/msg/PointCloud2' and read[0].channel.encoding == 'cdr'
    only = list(iter_messages(path, topics=['/mavros/realsense/imu']))
    assert [m.topic for m in only] == ['/mavros/realsense/imu']
    info = summary(path)
    assert info['/mavros/livox/lidar']['count'] == 3 and info['/mavros/livox/lidar']['last_ns'] == 10*S + 2


def test_bag_directory_files_are_read_in_split_order(tmp_path):
    for index in (10, 2, 0, 1):
        write_mcap(tmp_path/f'run_{index}.mcap', [('/t', 'std_msgs/msg/String', index, b'\x00\x01\x00\x00')])
    assert [Path(p).name for p in bag_files(tmp_path)] == ['run_0.mcap', 'run_1.mcap', 'run_2.mcap', 'run_10.mcap']
    assert [m.log_time_ns for m in iter_messages(tmp_path)] == [0, 1, 2, 10]


def test_truncated_or_foreign_files(tmp_path):
    path = tmp_path/'cut.mcap'
    write_mcap(path, [('/t', 'std_msgs/msg/String', i, b'\x00\x01\x00\x00') for i in range(5)])
    data = path.read_bytes()
    (tmp_path/'cut_short.mcap').write_bytes(data[:len(data)//2])
    assert list(iter_messages(tmp_path/'cut_short.mcap')) == []        # a recording cut short ends early
    (tmp_path/'other.mcap').write_bytes(b'not an mcap file')
    with pytest.raises(McapError):
        list(iter_messages(tmp_path/'other.mcap'))
    with pytest.raises(McapError):
        bag_files(tmp_path/'missing')


def test_header_stamp_is_read_and_replaced_without_touching_the_rest():
    data = header_message(1_793_896_463_213_301_751, 'realsense_color_optical_frame', b'payload')
    assert cdr_header(data) == (1_793_896_463_213_301_751, 'realsense_color_optical_frame')
    moved = with_header_stamp(data, 5*S + 7)
    assert cdr_header(moved) == (5*S + 7, 'realsense_color_optical_frame')
    assert moved[12:] == data[12:] and moved[:4] == data[:4]
    with pytest.raises(McapError):
        cdr_header(b'\x00\x00\x00\x00' + data[4:])                       # big-endian CDR
    with pytest.raises(McapError):
        with_header_stamp(data, -1)


def test_header_utilities_match_rclpy_serialization():
    rclpy_serialization = pytest.importorskip('rclpy.serialization')
    image_type = pytest.importorskip('sensor_msgs.msg').Image
    msg = image_type()
    msg.header.stamp.sec, msg.header.stamp.nanosec, msg.header.frame_id = 1700000000, 123, 'cam'
    msg.height, msg.width, msg.encoding, msg.step = 2, 2, 'rgb8', 6
    msg.data = bytes(range(12))
    data = rclpy_serialization.serialize_message(msg)
    assert cdr_header(data) == (1700000000*S + 123, 'cam')
    back = rclpy_serialization.deserialize_message(with_header_stamp(data, 42*S + 9), image_type)
    assert (back.header.stamp.sec, back.header.stamp.nanosec) == (42, 9)
    assert bytes(back.data) == bytes(range(12)) and back.encoding == 'rgb8'


# ---------------------------------------------------------------- console ----

def test_console_topics_presets_and_replay_namespace():
    assert console.topic('/mavros', 'color') == '/mavros/realsense/color/image_raw'
    assert console.topic('mavros/', 'odometry') == '/mavros/local_position/odom'
    with pytest.raises(KeyError):
        console.topic('/mavros', 'nothing')
    with pytest.raises(ValueError):
        console.normalized_ns('/bad ns')
    assert console.replay_topic('/mavros/livox/lidar') == '/console_replay/livox/lidar'
    assert console.replay_topic('/other/livox/lidar') is None
    for target in ('/mavros', '/x/mavros', '/MAVROS_copy'):
        with pytest.raises(ValueError):
            console.replay_topic('/mavros/livox/lidar', target_ns=target)
    live = console.launch_preset('live')
    assert live == {'camera': 'external', 'camera_ns': '/mavros/realsense',
                    'camera_frame': 'realsense_color_optical_frame', 'lidar': 'external',
                    'lidar_topic': '/mavros/livox/lidar', 'lidar_frame': 'livox_frame',
                    'vehicle': 'mavros_external', 'mavros_ns': '/mavros'}
    replay = console.launch_preset('replay')
    assert replay['vehicle'] == 'bench' and all(
        'mavros' not in str(v) for k, v in replay.items() if k in ('camera_ns', 'lidar_topic'))
    assert console.launch_preset('none') == {}
    with pytest.raises(ValueError):
        console.launch_preset('remote')


def test_preset_fills_only_arguments_left_at_their_defaults():
    defaults = {'camera': 'realsense', 'vehicle': 'ardupilot', 'lidar': 'livox', 'camera_ns': '/camera/camera',
                'camera_frame': '', 'lidar_topic': '/livox/lidar', 'lidar_frame': '', 'mavros_ns': '/mavros'}
    values = dict(defaults, vehicle='bench', lidar='none')
    out = console.apply_preset(values, defaults, 'live')
    assert out['vehicle'] == 'bench' and out['lidar'] == 'none'          # the indoor bench test
    assert out['camera'] == 'external' and out['camera_ns'] == '/mavros/realsense'


def test_bag_topics_and_replay_vehicle(tmp_path):
    bag = write_bag_dir(tmp_path/'rec', [('/mavros/livox/lidar', 'sensor_msgs/msg/PointCloud2', S, b'\x00\x01\x00\x00')])
    assert console.bag_topics(bag) == {'/mavros/livox/lidar': 'sensor_msgs/msg/PointCloud2'}
    assert console.replay_vehicle(console.bag_topics(bag)) == 'bench'
    assert console.replay_vehicle(['/mavros/local_position/odom']) == 'mavros_external'
    (bag/'metadata.yaml').unlink()                                        # falls back to reading the data
    assert console.bag_topics(bag) == {'/mavros/livox/lidar': 'sensor_msgs/msg/PointCloud2'}


def test_console_sensor_configuration_is_read_not_written(tmp_path):
    path = tmp_path/'components'/'CPSL_ROS2_Sensors'/'docker'
    path.mkdir(parents=True)
    config = {'active_robot': 'aurelia_x6', 'robots': {'aurelia_x6': {
        'lidars': [{'enabled': True, 'ip': '192.168.1.189', 'role': 'LIVOX'}],
        'platform': {'livox_host_ip': '192.168.1.89', 'lidar_enable': True, 'sensor_poses': {},
                     'realsense': {'realsense': {'imu': True, 'color_profile': '640x480x15'}}}}}}
    (path/'device_config.json').write_text(json.dumps(config))
    before = (path/'device_config.json').stat().st_mtime_ns
    found = console.sensor_config(tmp_path)
    assert found['lidar_ips'] == ['192.168.1.189'] and found['lidar_host_ip'] == '192.168.1.89'
    assert found['camera_imu'] and found['color_profile'] == '640x480x15'
    assert (path/'device_config.json').stat().st_mtime_ns == before
    assert console.sensor_config(tmp_path/'nowhere') is None
    assert console.lidar_network(found, {'192.168.1.89': 'eth0'}) == (True, 'host address 192.168.1.89 is up on eth0')
    assert console.lidar_network(found, {'192.168.1.20': 'eth1'})[0] is True
    ok, message = console.lidar_network(found, {'192.168.0.227': 'wlan0'})
    assert ok is False and '192.168.1.189' in message
    assert console.lidar_network(None, {})[0] is None


# --------------------------------------------------------- mount estimate ----

def test_tilt_solvers_invert_the_mount_conventions():
    rng = np.random.default_rng(3)
    for _ in range(300):
        roll, pitch, yaw = np.radians(rng.uniform(-170, 170)), np.radians(rng.uniform(-70, 70)), \
            np.radians(rng.uniform(-180, 180))
        up_base = up_in_base(roll_rad=np.radians(rng.uniform(-20, 20)), pitch_rad=np.radians(rng.uniform(-20, 20)))
        for optical, solver in ((False, tilt_from_up), (True, camera_tilt_from_up)):
            up = up_in_sensor_for_mount(roll, pitch, yaw, up_base, optical=optical)
            found = solver(up, up_base, yaw)
            assert found == pytest.approx((pitch, roll), abs=1e-9)


def test_camera_tilt_matches_mounts_py():
    from track_fly.mounts import camera_mount
    mount = camera_mount({'pitch_down_deg': 12., 'roll_deg': -4., 'yaw_deg': 30., 'translation_m': [0, 0, 0]})
    q = mount.base_from_sensor.rotation
    up_optical = rotate((-q[0], -q[1], -q[2], q[3]), (0., 0., 1.))
    pitch, roll = camera_tilt_from_up(up_optical, yaw_rad=math.radians(30.))
    assert (math.degrees(pitch), math.degrees(roll)) == pytest.approx((12., -4.), abs=1e-9)
    # A level camera measures up as -y in its optical frame (REP 145).
    assert camera_tilt_from_up((0., -1., 0.)) == pytest.approx((0., 0.), abs=1e-12)


def test_gravity_reading_needs_a_still_sensor():
    rng = np.random.default_rng(0)
    still = np.array([-.37, -9.73, -.43]) + rng.normal(0, .02, (400, 3))
    reading = gravity_up(still, rng.normal(0, .002, (400, 3)))
    assert reading.samples == 400 and reading.spread_deg < 1. and reading.magnitude == pytest.approx(9.747, abs=.01)
    assert np.dot(reading.up, (0., -1., 0.)) > .99
    with pytest.raises(NotStill):
        gravity_up(still + rng.normal(0, 3., (400, 3)))
    with pytest.raises(NotStill):
        gravity_up(still, np.tile([0., .5, 0.], (400, 1)))
    with pytest.raises(ValueError):
        gravity_up(still[:5])


def test_up_in_base_from_an_attitude_quaternion():
    assert up_in_base() == pytest.approx((0., 0., 1.))
    nose_up = quaternion_from_rpy(0., math.radians(-10.), math.radians(70.))   # FLU pitch -10 deg = nose up
    up = up_in_base(nose_up)
    # The nose points partly up, so world up has a positive body-x component; yaw is irrelevant.
    assert up == pytest.approx((math.sin(math.radians(10.)), 0., math.cos(math.radians(10.))), abs=1e-9)


def _plane_points(normal, height, count, rng, noise=.005):
    normal = np.asarray(normal, float)/np.linalg.norm(normal)
    a = np.cross(normal, [1., 0., 0.] if abs(normal[0]) < .9 else [0., 1., 0.])
    a /= np.linalg.norm(a)
    b = np.cross(normal, a)
    uv = rng.uniform(-6, 6, (count, 2))
    return -height*normal + uv[:, :1]*a + uv[:, 1:]*b + rng.normal(0, noise, (count, 1))*normal


def test_ground_plane_ignores_walls_and_clutter():
    rng = np.random.default_rng(5)
    normal = np.array([.05, -.03, 1.])
    ground = _plane_points(normal, .42, 4000, rng)
    wall = np.column_stack([np.full(1500, 3.), rng.uniform(-3, 3, 1500), rng.uniform(-.4, 2., 1500)])
    clutter = rng.uniform(-5, 5, (800, 3))
    plane = fit_ground_plane(np.vstack([ground, wall, clutter]), up_hint=(0., 0., 1.))
    assert np.degrees(np.arccos(np.dot(plane.normal, normal/np.linalg.norm(normal)))) < .3
    assert plane.height_m == pytest.approx(.42, abs=.01) and plane.rms_m < .01
    with pytest.raises(ValueError):
        fit_ground_plane(wall, up_hint=(0., 0., 1.))                        # no ground: refuse, never a wall
    combined = combine_planes([plane, plane])
    assert combined['frames'] == 2 and combined['height_m'] == pytest.approx(plane.height_m)


def test_inverted_lidar_is_found_from_both_hints():
    from track_fly.ros_mount_estimate import best_ground_plane
    rng = np.random.default_rng(9)
    points = _plane_points((0., 0., -1.), .115, 3000, rng)               # ground "above" an upside-down sensor
    plane = best_ground_plane(points, [(0., 0., 1.), (0., 0., -1.)], max_range_m=15.)
    pitch, roll = tilt_from_up(plane.normal)
    assert abs(math.degrees(roll)) == pytest.approx(180., abs=.5) and plane.height_m == pytest.approx(.115, abs=.01)


def test_static_tree_lookups_compose_and_invert():
    q1, q2 = quaternion_from_rpy(.1, -.2, .3), quaternion_from_rpy(-.5, .1, 1.2)
    tree = StaticTree([('base_link', 'a', (1., 2., 3.), q1), ('a', 'b', (.5, 0., -1.), q2),
                       ('base_link', 'c', (0., -1., 0.), (0., 0., 0., 1.))])
    t, q = tree.lookup('base_link', 'b')
    point = (.3, -.7, 2.)
    direct = np.add(rotate(q1, np.add(rotate(q2, point), (.5, 0., -1.))), (1., 2., 3.))
    assert np.add(rotate(q, point), t) == pytest.approx(direct)
    t_cb, q_cb = tree.lookup('c', 'b')
    assert np.add(rotate(q_cb, point), t_cb) == pytest.approx(direct - (0., -1., 0.))
    assert rotation_angle_deg(tree.lookup('b', 'b')[1]) == pytest.approx(0.)
    tree.add('other_root', 'z', (0., 0., 0.), (0., 0., 0., 1.))
    with pytest.raises(LookupError):
        tree.lookup('base_link', 'z')


# --------------------------------------------------------- health verdicts ----

def _snapshot(**changes):
    good = {'count': 30, 'age_s': .05, 'frame': None, 'latency_s': .1, 'publishers': 1}
    snapshot = {'mode': 'live', 'streams': {
        'color': dict(good, rate_hz=15., frame='realsense_color_optical_frame'),
        'color_info': dict(good, rate_hz=15.), 'lidar': dict(good, rate_hz=10., frame='livox_frame'),
        'state': dict(good, rate_hz=1.), 'odometry': dict(good, rate_hz=20.)},
        'camera_info': {'width': 640, 'height': 480, 'fx': 603.8, 'fy': 603.2, 'cx': 330., 'cy': 253.},
        'image': {'width': 640, 'height': 480, 'encoding': 'rgb8'},
        'lidar_layout': {'ok': True, 'detail': '', 'points': 19968, 'timestamp': True},
        'mavros_state': {'connected': True, 'armed': False, 'mode': 'LOITER'}, 'tf': {},
        'command_publishers': [], 'network': (True, 'up'), 'placeholder_mounts': False}
    snapshot.update(changes)
    return snapshot


def _levels(items):
    return {item['check']: item['level'] for item in items}


def test_a_complete_console_is_ok():
    items = evaluate(_snapshot())
    assert overall(items) == 'ok', format_report(items)
    assert _levels(items)['LiDAR'] == 'ok' and 'host clock' in format_report(items)


def test_missing_required_inputs_fail_and_optional_ones_do_not():
    streams = _snapshot()['streams']
    no_lidar = dict(streams, lidar={'count': 0, 'rate_hz': None, 'publishers': 1})
    items = evaluate(_snapshot(streams=no_lidar, network=(False, 'no interface on the Livox subnet')))
    assert _levels(items)['LiDAR'] == 'fail' and _levels(items)['LiDAR network'] == 'warn'
    items = evaluate(_snapshot(streams=no_lidar), require=('camera',))
    assert _levels(items)['LiDAR'] == 'warn' and overall(items) == 'warn'
    no_mavros = {k: v for k, v in streams.items() if k not in ('state', 'odometry')}
    items = evaluate(_snapshot(streams=no_mavros, mavros_state=None), require=('camera', 'lidar'))
    assert _levels(items)['MAVROS'] == 'info'
    assert _levels(evaluate(_snapshot(streams=no_mavros, mavros_state=None)))['MAVROS'] == 'fail'


def test_operator_warnings():
    streams = _snapshot()['streams']
    slow = dict(streams, odometry=dict(streams['odometry'], rate_hz=4.))
    text = format_report(evaluate(_snapshot(streams=slow)))
    assert 'SR0_POSITION' in text
    items = evaluate(_snapshot(mavros_state={'connected': True, 'armed': False, 'mode': 'GUIDED'}))
    assert _levels(items)['Flight mode'] == 'warn'
    items = evaluate(_snapshot(command_publishers=[('/mavros/x', 'geometry_msgs/msg/Twist',
                                                    ['_NODE_NAMESPACE_UNKNOWN_/_NODE_NAME_UNKNOWN_'])]))
    assert 'another ROS 2 distribution' in format_report(items) and overall(items) == 'warn'
    items = evaluate(_snapshot(image={'width': 1280, 'height': 720, 'encoding': 'rgb8'}))
    assert _levels(items)['Camera calibration'] == 'fail'
    items = evaluate(_snapshot(tf={'frames': ['base_link'], 'camera': {'translation': [0., 0., 0.], 'rotation_deg': 0.},
                                   'lidar': {'translation': [.1, 0., -.1], 'rotation_deg': 180.}}))
    text = format_report(items)
    assert 'not measured in the console' in text and '180.0 deg' in text
    assert _levels(evaluate(_snapshot(placeholder_mounts=True)))['Track Fly mounts'] == 'warn'
    sensor_clock = dict(streams, lidar=dict(streams['lidar'], latency_s=1.7e9))
    assert 'sensor clock' in format_report(evaluate(_snapshot(streams=sensor_clock)))


def test_stream_statistics():
    stats = StreamStats(window_s=3.)
    for i in range(31):
        stats.add(arrival_s=100. + i/10., latency_s=.1, frame='f')
    summary = stats.summary(now=103.05)
    assert summary['rate_hz'] == pytest.approx(10., rel=.01) and summary['frame'] == 'f'
    assert stats.summary(now=110.)['rate_hz'] is None                      # stale


# ----------------------------------------------------------- shipped files ----

def test_shipped_console_calibration_files():
    import yaml
    info = yaml.safe_load((CONFIG/console.CAMERA_INFO_FILE).read_text())
    assert (info['image_width'], info['image_height']) == (640, 480)
    assert info['frame_id'] == console.CAMERA_FRAME and 550 < info['camera_matrix']['data'][0] < 650
    from track_fly.ros_console_replay import load_tf_static
    tree = StaticTree(load_tf_static(CONFIG/console.TF_STATIC_FILE))
    for frame in (console.CAMERA_IMU_FRAME, console.DEPTH_FRAME, console.LIDAR_FRAME):
        t, q = tree.lookup(console.CAMERA_FRAME if frame != console.LIDAR_FRAME else 'base_link', frame)
        assert max(abs(v) for v in t) < .1
    # The factory IMU-to-colour rotation is small but not zero.
    assert 0. < rotation_angle_deg(tree.lookup(console.CAMERA_FRAME, console.CAMERA_IMU_FRAME)[1]) < 3.


def test_recording_mounts_are_valid_and_marked_inverted():
    import yaml
    config = yaml.safe_load((CONFIG/'console_test_1_mounts.yaml').read_text())
    mounts = load_mounts(config)
    assert mounts['camera'].frame == console.CAMERA_FRAME and abs(config['lidar']['roll_deg']) > 170.
    rclpy = pytest.importorskip('rclpy')  # noqa: F841 - ros_console_link imports rclpy
    from track_fly.ros_console_link import is_placeholder_mounts
    assert is_placeholder_mounts(yaml.safe_load((CONFIG/'vehicle_mounts.yaml').read_text()))
    assert not is_placeholder_mounts(config)
    # A measured LiDAR must not hide a camera that is still unmeasured, or the other way round.
    placeholder = {'camera': {'translation_m': [.2, 0., -.05]}, 'lidar': {'translation_m': [0., 0., .1]}}
    assert is_placeholder_mounts({**placeholder, 'lidar': {'translation_m': [.1, 0., -.11], 'roll_deg': -178.9}})
    assert is_placeholder_mounts({**placeholder, 'camera': {'translation_m': [.2, 0., -.05], 'pitch_down_deg': 2.}})
    assert not is_placeholder_mounts({'camera': {'translation_m': [.2, 0., -.05], 'pitch_down_deg': 2.},
                                      'lidar': {'translation_m': [.1, 0., -.11], 'roll_deg': -178.9}})


# ---------------------------------------------------------------- replay ----

def test_restamp_policy_keeps_sensor_clocks_and_scales_with_rate():
    pytest.importorskip('rclpy')
    from track_fly.ros_console_replay import NEVER_REPLAYED, restamp
    common = dict(bag_start_ns=100*S, replay_start_ns=5000*S, rate=2.)
    assert restamp(101*S, 101*S, 'auto', **common) == 5000*S + S//2
    assert restamp(3*S, 101*S, 'auto', **common) is None                   # MID-360 own clock
    assert restamp(3*S, 101*S, 'always', **common) is not None
    assert restamp(101*S, 101*S, 'never', **common) is None
    assert set(COMMAND_TYPES) <= NEVER_REPLAYED


def _replay_bag(tmp_path, name='rec'):
    rclpy_serialization = pytest.importorskip('rclpy.serialization')
    msgs = pytest.importorskip('sensor_msgs.msg')
    geometry = pytest.importorskip('geometry_msgs.msg')
    entries = []
    for i in range(3):
        image = msgs.Image()
        stamp = 1_793_896_463*S + i*66_000_000
        image.header.stamp.sec, image.header.stamp.nanosec = divmod(stamp, S)
        image.header.frame_id = console.CAMERA_FRAME
        image.height, image.width, image.encoding, image.step = 480, 640, 'rgb8', 1920
        image.data = bytes(480*1920)
        entries.append(('/mavros/realsense/color/image_raw', 'sensor_msgs/msg/Image', stamp + 100_000_000,
                        rclpy_serialization.serialize_message(image)))
        cloud = msgs.PointCloud2()
        cloud.header.stamp.sec, cloud.header.stamp.nanosec = 12, i       # the LiDAR's own clock
        cloud.header.frame_id = console.LIDAR_FRAME
        entries.append(('/mavros/livox/lidar', 'sensor_msgs/msg/PointCloud2', stamp + 120_000_000,
                        rclpy_serialization.serialize_message(cloud)))
    command = geometry.TwistStamped()
    entries.append(('/mavros/cmd_under_test', 'geometry_msgs/msg/TwistStamped', entries[-1][2] + 1,
                    rclpy_serialization.serialize_message(command)))
    return write_bag_dir(tmp_path/name, entries)


def _replay_args(bag, target, **extra):
    args = ['--ros-args', '-p', 'enabled:=true', '-p', f'bag:={bag}', '-p', f'target_ns:={target}',
            '-p', 'loop:=false', '-p', 'start_delay_s:=0.3', '-p', 'rate:=4.0',
            '-p', f'camera_info_file:={CONFIG/console.CAMERA_INFO_FILE}',
            '-p', 'topics:=["realsense/color/image_raw","livox/lidar","cmd_under_test"]']
    for name, value in extra.items():
        args += ['-p', f'{name}:={value}']
    return args


def _domain():
    return 150 + os.getpid() % 70


def test_replay_publishes_restamped_streams_with_camera_info_and_never_commands(tmp_path):
    rclpy = pytest.importorskip('rclpy')
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CameraInfo, Image, PointCloud2

    from track_fly.ros_console_replay import ConsoleReplay
    bag = _replay_bag(tmp_path)
    rclpy.init(args=_replay_args(bag, '/replay_under_test'), domain_id=_domain())
    replay = listener = None
    try:
        replay = ConsoleReplay()
        listener = rclpy.create_node('replay_listener')
        got = {'image': [], 'info': [], 'lidar': []}
        listener.create_subscription(Image, '/replay_under_test/realsense/color/image_raw',
                                     got['image'].append, qos_profile_sensor_data)
        listener.create_subscription(CameraInfo, '/replay_under_test/realsense/color/camera_info',
                                     got['info'].append, qos_profile_sensor_data)
        listener.create_subscription(PointCloud2, '/replay_under_test/livox/lidar',
                                     got['lidar'].append, qos_profile_sensor_data)
        executor = rclpy.executors.SingleThreadedExecutor()
        executor.add_node(replay)
        executor.add_node(listener)
        deadline = time.monotonic() + 15.
        while time.monotonic() < deadline and replay._status['state'] not in ('finished', 'error', 'refused'):
            executor.spin_once(timeout_sec=.05)
        for _ in range(20):
            executor.spin_once(timeout_sec=.05)
        assert replay._status['state'] == 'finished', replay._status
        assert len(got['image']) >= 2 and len(got['lidar']) >= 2
        now = listener.get_clock().now().nanoseconds
        image = got['image'][-1]
        stamp = image.header.stamp.sec*S + image.header.stamp.nanosec
        assert abs(now - stamp) < 10*S                                     # moved to the replay time
        assert image.width == 640 and image.encoding == 'rgb8'
        assert got['lidar'][0].header.stamp.sec == 12                       # sensor clock kept
        stamps = {(m.header.stamp.sec, m.header.stamp.nanosec) for m in got['image']}
        assert any((i.header.stamp.sec, i.header.stamp.nanosec) in stamps for i in got['info'])
        published = {name for name, _ in replay.get_publisher_names_and_types_by_node(replay.get_name(),
                                                                                       replay.get_namespace())}
        assert not any('cmd_under_test' in name or 'mavros' in name for name in published)
        assert replay._status['kept_stamp'] >= 2 and replay._status['restamped'] >= 2
    finally:
        for node in (replay, listener):
            if node is not None:
                node.destroy_node()
        rclpy.shutdown()


def test_replay_refuses_a_target_that_another_node_publishes(tmp_path):
    rclpy = pytest.importorskip('rclpy')
    from sensor_msgs.msg import Image

    from track_fly.ros_console_replay import ConsoleReplay
    bag = _replay_bag(tmp_path)
    rclpy.init(args=_replay_args(bag, '/replay_busy'), domain_id=_domain() + 1)
    other = replay = None
    try:
        other = rclpy.create_node('live_source_stand_in')
        other.create_publisher(Image, '/replay_busy/realsense/color/image_raw', 1)
        replay = ConsoleReplay()
        deadline = time.monotonic() + 8.
        while time.monotonic() < deadline and replay._status['state'] == 'starting':
            rclpy.spin_once(replay, timeout_sec=.05)
        assert replay._status['state'] == 'refused'
        assert sum(replay._status['published'].values()) == 0
    finally:
        for node in (replay, other):
            if node is not None:
                node.destroy_node()
        rclpy.shutdown()


def test_replay_rejects_a_mavros_target(tmp_path):
    rclpy = pytest.importorskip('rclpy')
    from track_fly.ros_console_replay import ConsoleReplay
    bag = _replay_bag(tmp_path)
    rclpy.init(args=_replay_args(bag, '/mavros'), domain_id=_domain() + 2)
    try:
        with pytest.raises(ValueError):
            ConsoleReplay()
    finally:
        rclpy.shutdown()


# ------------------------------------------------- the real console recording ----

@pytest.mark.skipif(not (REAL_BAG/'metadata.yaml').is_file(), reason='console recording test_1 not on this computer')
def test_real_console_recording_is_read_and_measured():
    pytest.importorskip('rclpy')
    before = {path.name: path.stat().st_mtime_ns for path in REAL_BAG.iterdir()}
    topics = console.bag_topics(REAL_BAG)
    assert topics['/mavros/livox/lidar'] == 'sensor_msgs/msg/PointCloud2'
    first = next(iter_messages(REAL_BAG, topics=['/mavros/livox/lidar']))
    stamp, frame = cdr_header(first.data)
    assert frame == console.LIDAR_FRAME and 0 < first.log_time_ns - stamp < 300_000_000   # host clock
    import yaml

    from track_fly.ros_console_replay import load_tf_static
    from track_fly.ros_mount_estimate import analyse, collect_bag
    mounts = yaml.safe_load((CONFIG/'vehicle_mounts.yaml').read_text())
    result = analyse(collect_bag(REAL_BAG), StaticTree(load_tf_static(CONFIG/console.TF_STATIC_FILE)), mounts)
    camera, lidar = result['camera']['ground'], result['lidar']['ground']
    assert camera['height_m'] == pytest.approx(.163, abs=.02) and abs(camera['pitch_deg']) < 3.
    assert abs(lidar['roll_deg']) > 170. and lidar['height_m'] == pytest.approx(.115, abs=.02)
    assert {path.name: path.stat().st_mtime_ns for path in REAL_BAG.iterdir()} == before   # read only
