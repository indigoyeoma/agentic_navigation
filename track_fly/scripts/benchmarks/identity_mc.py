"""Randomized identity stress test of the belief tracker with the shadow profile's options.

    python3 identity_mc.py <out.json>

Synthetic association only (positions and colour histograms), like the repository's
adversarial tests, but randomized: descriptor noise on every frame, position jitter,
bystanders of every similarity from identical clothes (0.0) to very different (0.6
Hellinger distance). Three situations:
  crossing   a bystander crosses the target's predicted position while the target is
             hidden for 1-30 frames (15 Hz), then the target reappears
  beside     a bystander walks 0.6-1.2 m beside the target; the target is hidden 1-30 frames
  replaced   the target leaves for good; 0.5-15 s later a stranger walks through the
             search region (where the target was predicted)
Outcomes: captured = the belief was updated from the bystander (wrong-person takeover);
lost = the target was declared lost although it came back; resumed = frames until the
target is 'tracking' again.
"""
import json
import math
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/'src'/'track_fly'/'test'))
from test_belief_identity_protection import BYSTANDER_SPEED_M_S, STRANGER, TARGET, Scene, look  # noqa: E402
from test_belief_identity_shadow_profile import PROFILE  # noqa: E402
from track_fly.belief import appearance_distance  # noqa: E402

rng = np.random.default_rng(11)
MONO_VAR = (.09, .09, .04)       # 0.3 m per horizontal axis: a monocular estimate at ~6 m


def noisy(desc, sigma=.25):
    a = np.asarray(desc)*np.exp(rng.normal(0, sigma, len(desc)))
    return tuple(map(float, a/a.sum()))


def bystander_look(d):
    return look(d) if d > 1e-3 else TARGET


def crossing(d, hidden, seen_before, jitter):
    s = Scene(config=PROFILE, variance=MONO_VAR, jitter_m=jitter)
    s.select()
    for _ in range(14):
        s.step(target=noisy(TARGET))
    if s.tracker.estimate.status != 'tracking':
        return None
    step_m = BYSTANDER_SPEED_M_S*s.period_ns*1e-9
    first = -(hidden-1)/2
    by = bystander_look(d)
    at = lambda k: [((0., (first+k)*step_m, 0.), noisy(by))]
    if seen_before:
        for k in range(-5, 0):
            s.step(target=noisy(TARGET), others=at(k))
    for k in range(hidden):
        s.step(target=None, others=at(k))
    resumed = None
    for c in range(1, 16):
        if s.step(target=noisy(TARGET), others=at(hidden+c)).status == 'tracking':
            resumed = c
            break
    return {'captured': bool(s.captured), 'lost': 'lost' in s.statuses, 'resumed': resumed,
            'final_error_m': math.dist(s.tracker.estimate.position[:2], s.truth()[:2])}


def beside(d, hidden, offset, jitter):
    s = Scene(config=PROFILE, variance=MONO_VAR, jitter_m=jitter)
    by = bystander_look(d)
    other = lambda: [((0., offset, 0.), noisy(by))]
    s.select()
    for _ in range(14):
        s.step(target=noisy(TARGET), others=other())
    if s.tracker.estimate.status != 'tracking':
        return None
    for _ in range(hidden):
        s.step(target=None, others=other())
    resumed = None
    for c in range(1, 16):
        if s.step(target=noisy(TARGET), others=other()).status == 'tracking':
            resumed = c
            break
    return {'captured': bool(s.captured), 'lost': 'lost' in s.statuses, 'resumed': resumed,
            'final_error_m': math.dist(s.tracker.estimate.position[:2], s.truth()[:2])}


def replaced(d, delay_s, offset, jitter):
    """Target gone for good; a stranger later walks through the predicted region for 4 s."""
    s = Scene(config=PROFILE, variance=MONO_VAR, jitter_m=jitter)
    s.select()
    for _ in range(14):
        s.step(target=noisy(TARGET))
    if s.tracker.estimate.status != 'tracking':
        return None
    by = bystander_look(d)
    for _ in range(int(delay_s*15)):
        s.step(target=None)
    status_before = s.tracker.estimate.status
    for _ in range(60):
        s.step(target=None, others=[((0., offset, 0.), noisy(by))])
    return {'captured': bool(s.captured), 'status_when_stranger_came': status_before,
            'final_status': s.tracker.estimate.status}


def run(name, fn, draws):
    rows = []
    for _ in range(draws):
        d = float(rng.choice([0., .05, .1, .15, .2, .25, .3, .4, .5, .6]))
        args = {'crossing': lambda: (d, int(rng.integers(1, 31)), bool(rng.integers(0, 2)), float(rng.uniform(0, .2))),
                'beside': lambda: (d, int(rng.integers(1, 31)), float(rng.uniform(.6, 1.2)), float(rng.uniform(0, .2))),
                'replaced': lambda: (d, float(rng.uniform(.5, 15.)), float(rng.uniform(-1.5, 1.5)),
                                     float(rng.uniform(0, .2)))}[name]()
        r = fn(*args)
        if r is not None:
            r['distance'] = d
            r['args'] = args
            rows.append(r)
    print(f'--- {name}: {len(rows)} trials')
    print('  look distance   n   captured   lost(target came back)   median frames to resume')
    for d in sorted(set(r['distance'] for r in rows)):
        sub = [r for r in rows if r['distance'] == d]
        cap = np.mean([r['captured'] for r in sub])
        if name == 'replaced':
            print(f'  {d:4.2f}        {len(sub):4d}   {cap:6.1%}    final tracking {np.mean([r["final_status"] == "tracking" for r in sub]):6.1%}')
        else:
            lost = np.mean([r['lost'] for r in sub])
            res = [r['resumed'] for r in sub if r['resumed'] is not None]
            print(f'  {d:4.2f}        {len(sub):4d}   {cap:6.1%}    {lost:6.1%}    {np.median(res) if res else None}'
                  f'   never resumed {sum(r["resumed"] is None for r in sub)}')
    return rows


print('noise: descriptor-to-itself Hellinger distance median',
      round(float(np.median([appearance_distance(TARGET, noisy(TARGET)) for _ in range(500)])), 3),
      '| TARGET-STRANGER', round(appearance_distance(TARGET, STRANGER), 3))
out = {'crossing': run('crossing', crossing, 1000), 'beside': run('beside', beside, 600),
       'replaced': run('replaced', replaced, 600)}
json.dump(out, open(sys.argv[1], 'w'))
