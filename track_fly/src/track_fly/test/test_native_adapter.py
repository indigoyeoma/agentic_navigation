"""The native Livox adapter (track_fly_drivers' livox_adapter_native: C++ on the CPU, or CUDA) gives the
Python adapter's world cloud.

``livox_adapter_replay`` runs the native node's own pipeline (lidar_adapter_pipeline.hpp) on one cloud and a
pose history; the reference below applies the functions ros_livox.LivoxAdapter applies (on_cloud, then
_process and _update_ground) to the same input. Inputs: the real MID-360 scan of 10 November 2026
(19,968 points, per-point times) with a vehicle turning at 0.8 rad/s and moving at 1.5 m/s, under several
parameter sets, plus synthetic edge cases.

Needs the built tool (colcon build --packages-select track_fly_drivers); skipped otherwise. The CUDA cases
are skipped when the tool reports no GPU.
"""
import json
import math
import os
from pathlib import Path
import subprocess

import numpy as np
import pytest

from track_fly.ground_estimate import GroundTracker, estimate_ground
from track_fly.livox_cloud import (CloudLayout, PoseBuffer, compose, deskew_transform, keep_mask,
                                   parse_point_times, parse_points, point_offsets_ns, resolve_stamp,
                                   scan_midpoint_ns, transform_points)
from track_fly.mounts import load_mounts
from track_fly.types import RigidTransform

PACKAGE = Path(__file__).resolve().parents[1]
FIXTURE = PACKAGE/'test/fixtures/mid360_real_scan_2026-11-10.npz'


def replay_tool():
    name = 'lib/track_fly_drivers/livox_adapter_replay'
    candidates = [Path.home()/'track_fly_ws/native/install/track_fly_drivers'/name,
                  Path.home()/'track_fly_ws/native/build/track_fly_drivers/livox_adapter_replay']
    prefix = os.environ.get('AMENT_PREFIX_PATH', '')
    candidates = [Path(p)/name for p in prefix.split(':') if p] + candidates
    for candidate in candidates:
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    return None


TOOL = replay_tool()
pytestmark = pytest.mark.skipif(TOOL is None, reason='track_fly_drivers is not built '
                                '(colcon build --packages-select track_fly_drivers)')


def real_scan():
    with np.load(FIXTURE) as stored:
        fields = tuple((name, int(offset), int(datatype), int(count)) for name, offset, datatype, count in
                       (str(item).split(':') for item in stored['fields']))
        layout = CloudLayout(int(stored['width']), int(stored['height']), int(stored['point_step']),
                             int(stored['row_step']), bool(stored['is_bigendian']), fields)
        return (stored['data'].tobytes(), layout, str(stored['frame_id']), int(stored['header_ns']),
                int(stored['arrival_ns']))


def lidar_mount():
    yaml = pytest.importorskip('yaml')
    return load_mounts(yaml.safe_load((PACKAGE/'config/vehicle_mounts.yaml').read_text()))['lidar']


def moving_poses(start_ns, end_ns, *, rate_hz=200, yaw_rate=.8, speed=1.5, z=1.5):
    """world <- base_link while turning and flying forward."""
    poses = []
    for k in range(int((end_ns-start_ns)*rate_hz/1e9) + 1):
        t = start_ns + k*int(1e9/rate_hz)
        s = (t-start_ns)*1e-9
        yaw = yaw_rate*s
        poses.append((t, RigidTransform((speed*s, .2*s, z), (0., 0., math.sin(yaw/2), math.cos(yaw/2)))))
    return poses


# ---- the Python reference: what LivoxAdapter.on_cloud / _process / _update_ground compute ------------------

def python_adapter(data, layout, frame, header_ns, arrival_ns, poses, mount, *, min_range=.3, max_range=40.,
                   self_box=(-.75, .75, -.75, .75, -.6, .35), max_tag_level=None, stamp_policy='auto',
                   deskew=True):
    buffer = PoseBuffer()
    for t, pose in poses:
        buffer.add(t, pose)
    start_ns, source = resolve_stamp(header_ns, arrival_ns, policy=stamp_policy)
    stamp_ns = scan_midpoint_ns(start_ns, arrival_ns)
    xyz, tag = parse_points(data, layout)
    mask = keep_mask(xyz, min_range_m=min_range, max_range_m=max_range, self_box_m=self_box, tag=tag,
                     max_tag_level=max_tag_level)
    offsets = None
    if deskew:
        times = parse_point_times(data, layout)
        offsets = None if times is None else point_offsets_ns(times[mask], header_ns)
    world_from_base = buffer.at(stamp_ns)
    world_from_lidar = compose(world_from_base, mount.base_from_sensor)
    world, segments = None, 0
    if offsets is not None:
        try:
            world, segments = deskew_transform(xyz[mask], offsets, start_ns, buffer.at, mount.base_from_sensor)
        except (LookupError, ValueError):
            world = None
    if world is None:
        world = transform_points(xyz[mask], world_from_lidar)
    world = world.astype(np.float32)
    estimate = estimate_ground(world, world_from_lidar.translation)
    tracker = GroundTracker()
    if estimate is not None:
        tracker.add(stamp_ns, estimate)
    return dict(world=world, stamp_ns=stamp_ns, origin=world_from_lidar.translation, segments=segments,
                source=source, ground=tracker.current(stamp_ns), estimate=estimate,
                returns=int((xyz != 0).any(axis=1).sum()), points_in=len(xyz))


def native_adapter(tmp_path, data, layout, frame, header_ns, arrival_ns, poses, mount, backend, *,
                   min_range=.3, max_range=40., self_box=(-.75, .75, -.75, .75, -.6, .35), max_tag_level=None,
                   stamp_policy='auto', deskew=True, repeat=1):
    (tmp_path/'layout.json').write_text(json.dumps(dict(
        width=layout.width, height=layout.height, point_step=layout.point_step, row_step=layout.row_step,
        is_bigendian=layout.is_bigendian, fields=[list(f) for f in layout.fields])))
    (tmp_path/'data.bin').write_bytes(data)
    (tmp_path/'config.json').write_text(json.dumps(dict(
        header_ns=header_ns, arrival_ns=arrival_ns, stamp_policy=stamp_policy, min_range_m=min_range,
        max_range_m=max_range, self_box_m=list(self_box or ()), max_tag_level=-1 if max_tag_level is None
        else max_tag_level, deskew=deskew, ground=True, lidar_frame=mount.frame, frame_id=frame,
        mount=dict(t=list(mount.base_from_sensor.translation), q=list(mount.base_from_sensor.rotation)))))
    (tmp_path/'poses.txt').write_text(''.join(
        f'{t} {" ".join(repr(float(v)) for v in (*p.translation, *p.rotation))}\n' for t, p in poses))
    run = subprocess.run([str(TOOL), str(tmp_path), '--backend', backend, '--repeat', str(repeat)],
                         capture_output=True, text=True, timeout=120)
    if run.returncode == 3:
        pytest.skip(f'no CUDA here: {run.stderr.strip()}')
    assert run.returncode == 0, run.stderr
    result = json.loads((tmp_path/f'result_{backend}.json').read_text())
    world = np.fromfile(tmp_path/f'world_{backend}.bin', dtype='<f4').reshape(-1, 3)
    return result, world


def assert_same(py, native_result, native_world):
    assert native_result['points_out'] == len(py['world'])
    # Same points in the same order. float32 output of the same float64 arithmetic: equal, or one float32
    # step apart where numpy and the C++ round a sum differently.
    np.testing.assert_allclose(native_world, py['world'], rtol=0, atol=2e-6)
    assert native_result['stamp_ns'] == py['stamp_ns']
    np.testing.assert_allclose([native_result[f'origin_{k}'] for k in 'xyz'], py['origin'], rtol=0, atol=1e-12)
    assert native_result['segments'] == py['segments']
    status = native_result['status']
    assert status['returns'] == py['returns'] and status['points_in'] == py['points_in']
    assert status['stamp_source'] == py['source']
    if py['ground'] is None:
        assert native_result['ground'] is None
    else:
        ground = native_result['ground']
        assert ground['z_m'] == pytest.approx(py['ground']['z_m'], abs=1e-9)
        assert ground['spread_m'] == pytest.approx(py['ground']['spread_m'], abs=1e-9)
        assert ground['latest']['points'] == py['estimate'].points


CASES = {
    'default': {},
    'no_deskew': dict(deskew=False),
    'arrival_clock': dict(stamp_policy='arrival'),
    'tags_no_box': dict(max_tag_level=1, self_box=None, min_range=.1),
    'every_return': dict(min_range=.01, max_range=100., self_box=None),
}


@pytest.fixture(scope='module')
def scene():
    data, layout, frame, header_ns, arrival_ns = real_scan()
    poses = moving_poses(header_ns-300_000_000, arrival_ns + 100_000_000)
    return data, layout, frame, header_ns, arrival_ns, poses, lidar_mount()


@pytest.mark.parametrize('backend', ['cpu', 'cuda'])
@pytest.mark.parametrize('case', sorted(CASES))
def test_native_adapter_gives_the_python_cloud_on_the_real_scan(tmp_path, scene, backend, case):
    data, layout, frame, header_ns, arrival_ns, poses, mount = scene
    py = python_adapter(data, layout, frame, header_ns, arrival_ns, poses, mount, **CASES[case])
    result, world = native_adapter(tmp_path, data, layout, frame, header_ns, arrival_ns, poses, mount, backend,
                                   **CASES[case])
    assert_same(py, result, world)
    if case == 'default':
        assert py['segments'] >= 10 and len(py['world']) > 1000      # deskewed (the kept returns span ~50 ms)


@pytest.mark.parametrize('backend', ['cpu', 'cuda'])
def test_a_scan_without_its_poses_is_held_not_guessed(tmp_path, scene, backend):
    data, layout, frame, header_ns, arrival_ns, poses, mount = scene
    early = [(t, p) for t, p in poses if t < header_ns]               # nothing for the scan itself
    result, world = native_adapter(tmp_path, data, layout, frame, header_ns, arrival_ns, early, mount, backend)
    assert result['points_out'] == 0 and result['status']['published'] == 0
    assert result['status']['dropped_no_pose'] == 0                     # waiting, not dropped (max_pose_wait)


@pytest.mark.parametrize('backend', ['cpu', 'cuda'])
def test_a_cloud_in_another_frame_is_rejected(tmp_path, scene, backend):
    data, layout, _, header_ns, arrival_ns, poses, mount = scene
    result, _ = native_adapter(tmp_path, data, layout, 'camera_link', header_ns, arrival_ns, poses, mount, backend)
    status = result['status']
    assert status['rejected'] == 1 and status['published'] == 0
    assert status['last_rejection'] == "cloud frame 'camera_link' is not 'livox_frame'"
