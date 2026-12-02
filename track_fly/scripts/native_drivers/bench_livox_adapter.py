#!/usr/bin/env python3
"""Time the Livox adapter's per-scan work: Python (ros_livox's functions) vs native CPU vs native CUDA.

Identical input for all: one cloud + a moving pose history, from on_cloud to the ground estimate (the
ROS message transport is not included; composed with mid360_driver the native node also skips
serialisation). Scenes: the real MID-360 scan of 10 November 2026 (indoors: 58 % no-return shots) with the
default filters and with every return kept, and synthetic outdoor-like scans where every shot returns.

    source /opt/ros/humble/setup.bash && source ~/track_fly_ws/native/install/setup.bash
    PYTHONPATH=src/track_fly:. python3 scripts/native_drivers/bench_livox_adapter.py [--repeat 200] [--out file.json]
"""
import argparse
import importlib.util
import json
from pathlib import Path
import statistics
import subprocess
import tempfile
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
spec = importlib.util.spec_from_file_location('nat', ROOT/'src/track_fly/test/test_native_adapter.py')
nat = importlib.util.module_from_spec(spec)
spec.loader.exec_module(nat)
from track_fly.livox_cloud import CloudLayout  # noqa: E402


def synthetic_scan(n, header_ns, seed=0):
    """n returns over 100 ms, livox_ros_driver2 layout, all hits 1-30 m away (an outdoor scan)."""
    rng = np.random.default_rng(seed)
    pts = np.zeros(n, dtype=[('x', '<f4'), ('y', '<f4'), ('z', '<f4'), ('intensity', '<f4'), ('tag', 'u1'),
                             ('line', 'u1'), ('timestamp', '<f8')])
    az = rng.uniform(0, 2*np.pi, n)
    el = rng.uniform(np.radians(-52), np.radians(7), n)
    r = rng.uniform(1., 30., n)
    pts['x'], pts['y'], pts['z'] = r*np.cos(el)*np.cos(az), r*np.cos(el)*np.sin(az), r*np.sin(el)
    pts['timestamp'] = header_ns + np.arange(n)*(1e8/n)
    fields = (('x', 0, 7, 1), ('y', 4, 7, 1), ('z', 8, 7, 1), ('intensity', 12, 7, 1), ('tag', 16, 2, 1),
              ('line', 17, 2, 1), ('timestamp', 18, 8, 1))
    return pts.tobytes(), CloudLayout(n, 1, 26, 26*n, False, fields)


def time_python(args, kwargs, repeat):
    times = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        nat.python_adapter(*args, **kwargs)
        times.append((time.perf_counter()-t0)*1e3)
    return times


def summary(times):
    return dict(p50=statistics.median(times), p90=float(np.percentile(times, 90)), min=min(times))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--repeat', type=int, default=200)
    parser.add_argument('--out', default='')
    a = parser.parse_args()
    data, layout, frame, header_ns, arrival_ns = nat.real_scan()
    poses = nat.moving_poses(header_ns-300_000_000, arrival_ns + 100_000_000)
    mount = nat.lidar_mount()
    scenes = [('real scan, default filters', data, layout, {}),
              ('real scan, every return', data, layout, dict(min_range=.01, max_range=100., self_box=None))]
    for n in (20_000, 50_000, 100_000):
        d, l = synthetic_scan(n, header_ns)
        scenes.append((f'synthetic outdoor, {n} returns', d, l, {}))
    rows = []
    for name, d, l, kw in scenes:
        args = (d, l, frame, header_ns, arrival_ns, poses, mount)
        # The Python reference also builds its pose buffer each call (~200 adds): time that alone and remove it.
        t0 = time.perf_counter()
        for _ in range(20):
            buffer = nat.PoseBuffer()
            for t, p in poses:
                buffer.add(t, p)
        pose_ms = (time.perf_counter()-t0)*1e3/20
        py = [t-pose_ms for t in time_python(args, kw, max(20, a.repeat//4))]
        row = dict(scene=name, points=l.width, python=summary(py))
        with tempfile.TemporaryDirectory() as tmp:
            for backend, zc in (('cpu', 'auto'), ('cuda', 'on'), ('cuda', 'off')):
                result, world = nat.native_adapter(Path(tmp), *args, backend, repeat=a.repeat, **kw)
                if backend == 'cuda':      # rerun with the chosen zero-copy mode
                    run = subprocess.run([str(nat.TOOL), tmp, '--backend', 'cuda', '--repeat', str(a.repeat),
                                          '--zero-copy', zc], capture_output=True, text=True, timeout=300)
                    assert run.returncode == 0, run.stderr
                    result = json.loads((Path(tmp)/'result_cuda.json').read_text())
                key = backend if backend == 'cpu' else f'cuda_{"zero_copy" if zc == "on" else "copies"}'
                row[key] = dict(p50=result['ms_p50'], p90=result['ms_p90'], min=result['ms_min'],
                                first=result['ms_first'])
                row['kept'] = result['points_out']
                row.setdefault('device', result['device'])
                if backend == 'cuda':
                    row['device'] = result['device']
        rows.append(row)
        print(f"{name:34s} kept {row['kept']:6d}  python {row['python']['p50']:7.2f}  cpu {row['cpu']['p50']:6.3f}  "
              f"cuda zero-copy {row['cuda_zero_copy']['p50']:6.3f}  cuda copies {row['cuda_copies']['p50']:6.3f} ms (p50)",
              flush=True)
    if a.out:
        Path(a.out).write_text(json.dumps(dict(repeat=a.repeat, rows=rows), indent=1))


if __name__ == '__main__':
    main()
