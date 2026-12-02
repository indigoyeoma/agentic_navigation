"""Monte Carlo of the monocular range estimate with realistic error sources.

    python3 ranging_mc.py <out.json>

Truth: a person of random height (N(1.70, 0.09) m, clipped 1.45-2.0) and box width
(U(0.35, 0.65) m) stands at a known horizontal distance from the camera (the
console camera: 640x480, fx 603.8, HFOV 55.9 deg). The stack's estimate is computed
from a noisy detector box (each edge N(0, 3 % of the box height)), with the camera
pose the stack believes in, which differs from the true one by a pitch calibration
error N(0, sigma_pitch) and an altitude error N(0, 5 cm). The stack's own
configuration is the shadow launch file's (`partial_views:=true`).
"""
from dataclasses import replace
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'src'/'track_fly'/'test'))
from test_partial_views import CAMERA, PARTIAL, pose, scene  # noqa: E402
from track_fly.monocular import LidarRange, monocular_measurement  # noqa: E402

rng = np.random.default_rng(7)
CONFIG = replace(PARTIAL, allow_top_crop=True)
VFOV_HALF = math.atan(240/603.2)


def trial(distance, cam_height, pitch_deg, *, pitch_sigma_deg=1., box_sigma=.03, visible_bottom=0.,
          lidar=False, true_height=None):
    h = true_height if true_height is not None else float(np.clip(rng.normal(1.70, .09), 1.45, 2.0))
    w = float(rng.uniform(.35, .65))
    bearing = rng.uniform(-.35, .35)            # inside the horizontal view
    xy = (distance*math.cos(bearing), distance*math.sin(bearing))
    truth_cam = pose(cam_height, pitch_deg)
    box, image = scene(truth_cam, xy, height=h, width=w, visible_bottom=visible_bottom)
    if box[2]-box[0] < 2 or box[3]-box[1] < 2:
        return None
    bh = box[3]-box[1]
    noisy = []
    for i, edge in enumerate(box):
        limit = 640. if i % 2 == 0 else 480.
        if edge <= 0. or edge >= limit:             # clipped edges stay exactly at the border
            noisy.append(edge)
        else:
            noisy.append(float(np.clip(edge + rng.normal(0, box_sigma*bh), 0., limit)))
    if not (noisy[0] < noisy[2] and noisy[1] < noisy[3]):
        return None
    believed = pose(cam_height + rng.normal(0, .05), pitch_deg + rng.normal(0, pitch_sigma_deg))
    lidar_range = LidarRange(distance + rng.normal(0, .03), .05, 30) if lidar else None
    result = monocular_measurement(tuple(noisy), CAMERA, believed, stamp_ns=10**9, now_ns=1_050_000_000,
                                   transform_stamp_ns=10**9, image=image, confidence=.8, frame='world',
                                   calibration_validated=True, flat_ground_assumed=True, config=CONFIG,
                                   lidar_range=lidar_range)
    m = result.measurement
    if m.position is None:
        return {'status': result.geometry_status, 'error': None, 'source': ''}
    o = believed.translation
    estimate = math.hypot(m.position[0]-o[0], m.position[1]-o[1])
    return {'status': result.geometry_status, 'error': (estimate - distance)/distance, 'source': m.range_source,
            'claimed_std': math.sqrt(max(m.position_variance[0], m.position_variance[1]))}


def summarize(name, trials):
    done = [t for t in trials if t is not None]
    ranged = [t for t in done if t['error'] is not None]
    errors = np.abs([t['error'] for t in ranged]) * 100
    sources = {}
    for t in ranged:
        sources[t['source']] = sources.get(t['source'], 0) + 1
    refused = {}
    for t in done:
        if t['error'] is None:
            refused[t['status']] = refused.get(t['status'], 0) + 1
    row = {'scenario': name, 'n': len(done), 'ranged_pct': 100*len(ranged)/max(1, len(done)),
           'median_abs_err_pct': float(np.median(errors)) if len(errors) else None,
           'p90_abs_err_pct': float(np.percentile(errors, 90)) if len(errors) else None,
           'over_25pct_err_pct': float(np.mean(errors > 25)*100) if len(errors) else None,
           'bias_pct': float(np.median([t['error'] for t in ranged])*100) if ranged else None,
           'sources': sources, 'refused': refused}
    print(f"{name:58s} ranged {row['ranged_pct']:5.1f}%  median {row['median_abs_err_pct'] or float('nan'):5.1f}%"
          f"  p90 {row['p90_abs_err_pct'] or float('nan'):5.1f}%  >25% {row['over_25pct_err_pct'] or float('nan'):4.1f}%"
          f"  bias {row['bias_pct'] or float('nan'):+5.1f}%  {sources}  refused {refused}")
    return row


def pitch_for_cut(distance, cam_height, z_cut):
    """Camera pitch (deg, down positive) whose lower image edge meets the person at z_cut."""
    return math.degrees(math.atan2(cam_height - z_cut, distance) - VFOV_HALF)


N = 400
rows = []
print('--- full view, feet visible (camera 2.5 m, pitch 15 deg down, pitch error 1 deg) ---')
for d in (4, 6, 8, 10, 12):
    rows.append(summarize(f'full view d={d} m', [trial(d, 2.5, 15.) for _ in range(N)]))
print('--- full view, launch defaults (camera 1.7 m = head height, level) ---')
for d in (5, 8, 11):
    rows.append(summarize(f'full view, 1.7 m level, d={d} m', [trial(d, 1.7, 0.) for _ in range(N)]))
print('--- pitch calibration error, full view, 8 m, camera 2.5 m pitch 15 deg ---')
for s in (0., .5, 1., 2., 3.):
    rows.append(summarize(f'pitch error sigma {s} deg, d=8 m', [trial(8, 2.5, 15., pitch_sigma_deg=s) for _ in range(N)]))
print('--- feet out of frame (image bottom cuts the person at z_cut), camera 2.5 m ---')
for z_cut in (.4, .9, 1.3):
    for d in (3, 5, 8):
        p = pitch_for_cut(d, 2.5, z_cut)
        rows.append(summarize(f'cut at {z_cut} m, d={d} m (pitch {p:.0f})', [trial(d, 2.5, p) for _ in range(N)]))
print('--- feet out of frame, camera 1.7 m (head height): head cue unavailable ---')
for d in (2.5, 3.5):
    p = pitch_for_cut(d, 1.7, .5)
    rows.append(summarize(f'1.7 m camera, cut at 0.5 m, d={d} m (pitch {p:.0f})', [trial(d, 1.7, p) for _ in range(N)]))
print('--- legs hidden behind an obstacle (box bottom inside the image, feet not visible) ---')
for vb in (.5, .9):
    for d in (5, 8):
        rows.append(summarize(f'legs hidden below {vb} m, d={d} m', [trial(d, 2.5, 15., visible_bottom=vb) for _ in range(N)]))
print('--- person height far from the 1.70 m prior (feet cut at 0.9 m, d=5 m) ---')
for h in (1.20, 1.55, 1.70, 1.85):
    p = pitch_for_cut(5, 2.5, .9)
    rows.append(summarize(f'true height {h} m, cut at 0.9 m, d=5 m', [trial(5, 2.5, p, true_height=h) for _ in range(N)]))
print('--- with LiDAR range in the box ---')
for d in (5, 10):
    rows.append(summarize(f'LiDAR + full view d={d} m', [trial(d, 2.5, 15., lidar=True) for _ in range(N)]))
    p = pitch_for_cut(d, 2.5, .9)
    rows.append(summarize(f'LiDAR + feet cut at 0.9 m d={d} m', [trial(d, 2.5, p, lidar=True) for _ in range(N)]))
json.dump(rows, open(sys.argv[1], 'w'), indent=1)
