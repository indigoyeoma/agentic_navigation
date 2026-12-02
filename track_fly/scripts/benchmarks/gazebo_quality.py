"""Quality measures from recorded closed-loop Gazebo shadow-follower runs (simulator truth).

    python3 gazebo_quality.py <out.json> <run dir> [<run dir> ...]

Per run: detector recall against the truth geometry (in view / partly or fully behind a
pillar), single-frame ranging error by cue, how well the person is kept in view and at
the stand-off, how smooth the proposed commands are, and the follower's own map/plan
computing times (wall clock, under load).
"""
from bisect import bisect_left
import collections
import json
import math
from pathlib import Path
import re
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from audit_gazebo_evaluation import read_pillars  # noqa: E402

STANDOFF = 5.


def nearest(samples, stamps, stamp, tolerance_ns=60_000_000):
    i = bisect_left(stamps, stamp)
    best = None
    for c in (i-1, i):
        if 0 <= c < len(samples):
            d = abs(stamps[c]-stamp)
            if d <= tolerance_ns and (best is None or d < best[0]):
                best = (d, samples[c])
    return None if best is None else best[1]


def yaw_of(q):
    x, y, z, w = q
    return math.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))


def wrap(a):
    return (a+math.pi) % (2*math.pi)-math.pi


def q(values, *ps):
    if not values:
        return None
    a = np.asarray(values, float)
    return {f'p{int(p)}' if p != 50 else 'median': float(np.percentile(a, p)) for p in ps} | {'n': len(values)}


def blocked_fraction(origin, person, pillars, half_width=.25, samples=7):
    """Fraction of the person's width hidden behind pillars, seen from origin (2-D)."""
    ox, oy = origin
    px, py = person
    dx, dy = px-ox, py-oy
    d = math.hypot(dx, dy)
    sx, sy = -dy/d*half_width, dx/d*half_width
    hidden = 0
    for k in range(samples):
        t = -1 + 2*k/(samples-1)
        tx, ty = px+t*sx, py+t*sy
        vx, vy = tx-ox, ty-oy
        L2 = vx*vx+vy*vy
        for _, cx, cy, r in pillars:
            u = max(0., min(1., ((cx-ox)*vx+(cy-oy)*vy)/L2))
            if math.hypot(ox+u*vx-cx, oy+u*vy-cy) < r and u < .98:
                hidden += 1
                break
    return hidden/samples


def analyze(run):
    run = Path(run)
    rec = json.loads((run/'perception.json').read_text())
    sdf = (run/'drone_model.sdf').read_text()
    hfov = float(re.search(r'<horizontal_fov>([\d.]+)', sdf).group(1))
    fx = 320/math.tan(hfov/2)
    pillars = read_pillars(run/'world.sdf')
    actors = rec['actor_pose_evaluation']
    a_st = [a['stamp_ns'] for a in actors]
    drones = rec['odometry_ground_truth']
    d_st = [d['stamp_ns'] for d in drones]
    sel = rec.get('selection')
    start = sel['stamp_ns'] if sel else 0
    out = {'run': run.name}

    # ---- detector recall against the truth geometry --------------------------------------
    recall = collections.defaultdict(lambda: [0, 0])     # (bin, occlusion) -> [detected, frames]
    false_pos, boxes_total = 0, 0
    for det in rec['detections']:
        st = det['stamp_ns']
        a, dr = nearest(actors, a_st, st), nearest(drones, d_st, st)
        if a is None or dr is None:
            continue
        yaw = yaw_of(dr['rotation_xyzw'])
        cam = (dr['position'][0]+.22*math.cos(yaw), dr['position'][1]+.22*math.sin(yaw))
        rel = (a['position'][0]-cam[0], a['position'][1]-cam[1])
        dist = math.hypot(*rel)
        bearing = wrap(math.atan2(rel[1], rel[0])-yaw)
        boxes = [b for b in det['boxes'] if max(b['scores']) >= .4]
        matched = False
        for b in boxes:
            boxes_total += 1
            bb = math.atan2(320-b['center_xy'][0], fx)
            if abs(wrap(bb-bearing)) < math.radians(6):
                matched = True
            else:
                false_pos += 1
        if abs(bearing) > hfov/2 - math.radians(4) or dist < 1.:
            continue
        hidden = blocked_fraction(cam, a['position'][:2], pillars)
        occl = 'clear' if hidden == 0 else ('fully hidden' if hidden == 1 else 'partly hidden')
        dbin = '<4 m' if dist < 4 else '4-6 m' if dist < 6 else '6-8 m' if dist < 8 else '8-12 m' if dist < 12 else '>12 m'
        recall[(dbin, occl)][1] += 1
        recall[(dbin, occl)][0] += matched
    out['detector'] = {f'{k[0]} {k[1]}': {'detected': v[0], 'frames': v[1], 'recall': v[0]/v[1] if v[1] else None}
                       for k, v in sorted(recall.items())}
    out['detector_unmatched_boxes'] = {'unmatched': false_pos, 'boxes': boxes_total}

    # ---- single-frame ranging error by cue ------------------------------------------------
    err = collections.defaultdict(list)
    rel_err = collections.defaultdict(list)
    for batch in rec['measurements']:
        for m in batch['measurements']:
            if m['position'] is None:
                continue
            a = nearest(actors, a_st, m['stamp_ns'])
            if a is None:
                continue
            o = m.get('bearing_origin') or None
            e = math.dist(m['position'][:2], a['position'][:2])
            src = m.get('range_source') or 'feet'
            err[src].append(e)
            if o:
                truth_range = math.dist(o[:2], a['position'][:2])
                est_range = math.dist(o[:2], m['position'][:2])
                rel_err[src].append(100*abs(est_range-truth_range)/truth_range)
    out['ranging_error_m'] = {k: q(v, 50, 90, 99) for k, v in err.items()}
    out['ranging_error_pct'] = {k: q(v, 50, 90, 99) for k, v in rel_err.items()}

    # ---- keeping the person in view and at the stand-off (after selection) -------------
    bearings, standoff_err, in_view = [], [], 0
    for dr in drones:
        st = dr['stamp_ns']
        if st < start:
            continue
        a = nearest(actors, a_st, st)
        if a is None:
            continue
        yaw = yaw_of(dr['rotation_xyzw'])
        rel = (a['position'][0]-dr['position'][0], a['position'][1]-dr['position'][1])
        b = abs(wrap(math.atan2(rel[1], rel[0])-yaw))
        bearings.append(math.degrees(b))
        in_view += b < hfov/2
        standoff_err.append(math.hypot(*rel)-STANDOFF)
    out['person_bearing_deg'] = q(bearings, 50, 90, 99)
    out['person_in_camera_view_pct'] = 100*in_view/max(1, len(bearings))
    abs_se = [abs(e) for e in standoff_err]
    out['standoff_abs_error_m'] = q(abs_se, 50, 90)
    out['within_1m_of_standoff_pct'] = 100*float(np.mean(np.asarray(abs_se) < 1.)) if abs_se else None
    # ---- command smoothness and limits ----------------------------------------------------
    cmds = [c for c in rec['actuator_commands'] if c['stamp_ns'] >= start]
    acc, yacc, speeds, yaw_rates = [], [], [], []
    for c0, c1 in zip(cmds, cmds[1:]):
        dt = (c1['stamp_ns']-c0['stamp_ns'])*1e-9
        if not 0 < dt < .2:
            continue
        acc.append(math.hypot(c1['linear_flu'][0]-c0['linear_flu'][0], c1['linear_flu'][1]-c0['linear_flu'][1])/dt)
        yacc.append(abs(c1['yaw_rate']-c0['yaw_rate'])/dt)
    for c in cmds:
        speeds.append(math.hypot(c['linear_flu'][0], c['linear_flu'][1]))
        yaw_rates.append(abs(c['yaw_rate']))
    out['command_speed_m_s'] = q(speeds, 50, 95, 100)
    out['command_yaw_rate_rad_s'] = q(yaw_rates, 50, 95, 100)
    out['command_accel_m_s2'] = q(acc, 50, 95, 100)
    out['command_yaw_accel_rad_s2'] = q(yacc, 50, 95, 100)

    # ---- displayed intent versus what the drone was allowed to do -----------------------
    shadow = [s for s in rec.get('shadow_status', []) if s['stamp_ns'] >= start]
    blocked, moving_wanted, agree, compared = 0, 0, 0, 0
    for s in shadow:
        w, c = s.get('wanted'), s.get('command')
        if not w or not c:
            continue
        wv = (w['forward_m_s'], w['left_m_s'])
        cv = (c['forward_m_s'], c['left_m_s'])
        if math.hypot(*wv) > .15:
            moving_wanted += 1
            if math.hypot(*cv) < .05:
                blocked += 1
            elif s['state'] in ('FOLLOW', 'RETREAT', 'SEARCH'):
                compared += 1
                ang = abs(wrap(math.atan2(cv[1], cv[0])-math.atan2(wv[1], wv[0])))
                agree += ang < math.radians(30)
    out['intent'] = {'statuses': len(shadow), 'wanted_motion': moving_wanted,
                     'wanted_but_stopped_pct': 100*blocked/max(1, moving_wanted),
                     'allowed_direction_within_30deg_of_shown_pct': 100*agree/max(1, compared)}
    out['map_ms'] = q([s['map_ms'] for s in shadow if s.get('map_ms') is not None], 50, 95, 100)
    out['plan_ms'] = q([s['plan_ms'] for s in shadow if s.get('plan_ms') is not None], 50, 95, 100)
    out['wall_duration_s'] = rec['summary'].get('wall_duration_s')
    last = max(d_st) if d_st else 0
    out['sim_duration_s'] = last*1e-9
    return out


results = [analyze(r) for r in sys.argv[2:]]
json.dump(results, open(sys.argv[1], 'w'), indent=1)
for r in results:
    print(r['run'], json.dumps({k: v for k, v in r.items() if k not in ('detector', 'run')}, default=str)[:1500])
    print('   detector', {k: (round(v['recall'], 2), v['frames']) for k, v in r['detector'].items()})
