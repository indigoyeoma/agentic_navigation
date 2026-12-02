"""The native C++ drivers (src/track_fly_drivers) against the Python side that consumes their output.

* A cloud assembled by the C++ frame assembler from synthetic MID-360 packets must be read by exactly the
  functions livox_adapter applies to a live cloud (livox_cloud.parse_points, parse_point_times,
  point_offsets_ns, keep_mask), with the same values: the console's livox_ros_driver2 layout.
* The driver sources must keep the no-command rule (see also test_no_actuation.py).

The contract test needs the built tool (colcon build --packages-select track_fly_drivers); it is skipped
when the workspace has not built it.
"""
import json
import os
from pathlib import Path
import shutil
import subprocess

import numpy as np
import pytest

from track_fly.livox_cloud import CloudLayout, keep_mask, parse_point_times, parse_points, point_offsets_ns

REPO_SRC = Path(__file__).resolve().parents[2]
DRIVERS = REPO_SRC / 'track_fly_drivers'


def contract_tool():
    candidates = [Path.home()/'track_fly_ws/native/install/track_fly_drivers/lib/track_fly_drivers/livox_cloud_contract',
                  Path.home()/'track_fly_ws/native/build/track_fly_drivers/livox_cloud_contract']
    prefix = os.environ.get('AMENT_PREFIX_PATH', '')
    # the sourced workspace first (Agentic_Navigation's own, or Track Fly's), then Track Fly's stand-alone one
    candidates = [Path(p)/'lib/track_fly_drivers/livox_cloud_contract' for p in prefix.split(':') if p] + candidates
    return next((p for p in candidates if p.is_file() and os.access(p, os.X_OK)), None)


@pytest.fixture(scope='module')
def contract(tmp_path_factory):
    tool = contract_tool()
    if tool is None:
        pytest.skip('track_fly_drivers is not built (colcon build --packages-select track_fly_drivers)')
    out = tmp_path_factory.mktemp('contract')
    subprocess.run([str(tool), str(out)], check=True, timeout=30)
    layout = json.loads((out/'layout.json').read_text())
    expected = json.loads((out/'expected.json').read_text())
    data = (out/'data.bin').read_bytes()
    cloud = CloudLayout(layout['width'], layout['height'], layout['point_step'], layout['row_step'],
                        layout['is_bigendian'], tuple(tuple(f) for f in layout['fields']))
    return cloud, data, layout, expected


def test_the_layout_is_livox_ros_driver2s(contract):
    cloud, _, _, _ = contract
    assert cloud.point_step == 26
    assert cloud.fields == (('x', 0, 7, 1), ('y', 4, 7, 1), ('z', 8, 7, 1), ('intensity', 12, 7, 1),
                            ('tag', 16, 2, 1), ('line', 17, 2, 1), ('timestamp', 18, 8, 1))


def test_livox_adapter_reads_the_points(contract):
    cloud, data, _, expected = contract
    xyz, tag = parse_points(data, cloud)
    assert len(xyz) == expected['points'] == 20_000              # 100 ms of a MID-360 at 200,000 points/s
    assert tag is not None
    assert xyz[0].tolist() == pytest.approx([expected['first_x'], expected['first_y'], expected['first_z']])
    assert xyz[-1, 0] == pytest.approx(expected['last_x'])
    # Every third point is a "no return" shot at exactly (0, 0, 0), as the real sensor sends them.
    returns = int((xyz != 0).any(axis=1).sum())
    assert returns == expected['returns']
    mask = keep_mask(xyz, min_range_m=.3, max_range_m=40., tag=tag)
    assert int(mask.sum()) == returns


def test_livox_adapter_reads_the_per_point_times_for_deskewing(contract):
    cloud, data, layout, expected = contract
    times = parse_point_times(data, cloud)
    assert times is not None
    assert times[0] == pytest.approx(expected['first_time_ns'], abs=256)   # float64 of ~1.8e18 ns
    offsets = point_offsets_ns(times, layout['stamp_ns'])
    assert offsets is not None, 'livox_adapter would fall back to one pose per scan'
    assert offsets[0] == pytest.approx(0., abs=256)
    # The frame covers 100 ms of sensor time, points 5 us apart, in order.
    assert offsets[-1] == pytest.approx(100e6 - 5e3, abs=1e3)
    assert np.all(np.diff(times) >= -256)


def test_the_frame_starts_on_a_period_boundary(contract):
    _, _, _, expected = contract
    assert expected['frame_index'] == 1          # sensor time 0.1-0.2 s


# ---- the no-command rule in the C++ sources ------------------------------------------------------------
CPP_SOURCES = sorted(p for p in DRIVERS.rglob('*') if p.suffix in ('.cpp', '.hpp', '.h', '.cu'))
COMMAND_TYPES = ('Twist', 'TwistStamped', 'PositionTarget', 'AttitudeTarget', 'GlobalPositionTarget',
                 'OverrideRCIn', 'ActuatorControl', 'ManualControl', 'Thrust', 'PoseStamped')
FORBIDDEN = ('mavros_msgs', 'CommandBool', 'CommandTOL', 'CommandLong', 'SetMode', 'setpoint_', 'rc/override',
             'cmd/arming', 'mavlink', 'px4_msgs', 'create_client', 'rclcpp_action', 'create_service')


def _code(path):
    """Source without comments and string literals' contents kept (so a topic literal is still seen)."""
    import re
    text = path.read_text()
    text = re.sub(r'//[^\n]*', '', text)
    return re.sub(r'/\*.*?\*/', '', text, flags=re.S)


def test_driver_sources_were_found():
    names = {p.name for p in CPP_SOURCES}
    assert {'mid360_driver.cpp', 'realsense_driver.cpp', 'livox_wire.hpp', 'clock_mapper.hpp',
            'livox_adapter.cpp', 'lidar_adapter_cuda.cu', 'lidar_adapter_pipeline.hpp'} <= names


@pytest.mark.parametrize('path', CPP_SOURCES, ids=lambda p: p.name)
def test_drivers_have_no_command_interface(path):
    import re
    code = _code(path)
    for word in FORBIDDEN:
        assert word.lower() not in code.lower(), f'{path.name} mentions {word!r}'
    for match in re.finditer(r'create_publisher<\s*([\w:]+)\s*>', code):
        assert match.group(1).split('::')[-1] not in COMMAND_TYPES, f'{path.name} publishes {match.group(1)}'
    # No topic-like literal names mavros (the word appears only in the refusal and its error text).
    for literal in re.findall(r'"([^"\n]*)"', code):
        if literal.startswith('/') or literal.startswith('~/'):
            assert 'mavros' not in literal.lower(), f'{path.name} names the topic {literal!r}'


def test_drivers_publish_only_sensor_data_and_status():
    published = set()
    import re
    for path in CPP_SOURCES:
        published |= {m.group(1).split('::')[-1] for m in re.finditer(r'create_publisher<\s*([\w:]+)\s*>', _code(path))}
    # PointStamped: the native Livox adapter's sensor origin (/track_fly/lidar/sensor_origin), as the Python one.
    assert published == {'PointCloud2', 'Imu', 'String', 'Image', 'CameraInfo', 'PointStamped',
                         'OccupancyGrid'}          # the flight-height picture the dashboard shows


def test_every_driver_topic_goes_through_the_mavros_refusal():
    for name in ('mid360_driver.cpp', 'realsense_driver.cpp', 'livox_adapter.cpp'):
        code = _code(DRIVERS/'src'/name)
        assert 'topic_is_allowed' in code


@pytest.mark.skipif(shutil.which('g++') is None, reason='no C++ compiler')
def test_the_mavros_refusal_refuses(tmp_path):
    source = tmp_path/'t.cpp'
    source.write_text('#include "track_fly_drivers/status.hpp"\nint main(){using track_fly_drivers::topic_is_allowed;'
                      'return (!topic_is_allowed("/mavros/livox/lidar") && !topic_is_allowed("/a/mavros_x") &&'
                      ' !topic_is_allowed("") && topic_is_allowed("/livox/lidar")) ? 0 : 1;}\n')
    subprocess.run(['g++', '-std=c++17', '-I', str(DRIVERS/'include'), str(source), '-o', str(tmp_path/'t')],
                   check=True, timeout=120)
    assert subprocess.run([str(tmp_path/'t')]).returncode == 0
