"""Summarize latency_probe.py output.

    python3 probe_analyze.py <probe.json> [--wall-stamps]

--wall-stamps: the stack's stamps are wall-clock (live sensors or a restamping replay),
so arrival minus stamp is the age of the data since capture.
"""
from bisect import bisect_left
import collections
import json
import re
import sys

import numpy as np

d = json.load(open(sys.argv[1]))
log = d['log']
wall_stamps = '--wall-stamps' in sys.argv


def q(values):
    if not values:
        return None
    a = np.asarray(values, float)
    return {'n': len(a), 'p50': round(float(np.percentile(a, 50)), 1), 'p90': round(float(np.percentile(a, 90)), 1),
            'p99': round(float(np.percentile(a, 99)), 1), 'max': round(float(a.max()), 1)}


def first_by_stamp(rows, idx=2):
    out = {}
    for r in rows:
        out.setdefault(r[idx], r)
    return out


cam = first_by_stamp(log['camera_info'])
det = first_by_stamp(log['detections'])
meas = first_by_stamp(log['measurements'])
targets = sorted(log['target'])
t_arr = [t[0] for t in targets]
cmds = sorted(log['cmd'])
c_arr = [c[0] for c in cmds]
ms = 1e-6

stage = collections.defaultdict(list)
for s, m in meas.items():
    if s in det:
        stage['detection -> range estimate (mono node)'].append((m[0]-det[s][0])*ms)
    if s in cam and s in det:
        stage['camera frame -> detections (transport + TensorRT + publish)'].append((det[s][0]-cam[s][0])*ms)
    if m[3] <= 0:
        continue
    # first tracker report that has taken this measurement batch in
    i = bisect_left(t_arr, m[0])
    while i < len(targets) and (targets[i][3] is None or targets[i][3] < s):
        i += 1
    if i >= len(targets):
        continue
    t = targets[i]
    stage['range estimate -> tracker output (incl. 10 Hz heartbeat wait)'].append((t[0]-m[0])*ms)
    j = bisect_left(c_arr, t[0])
    if j < len(cmds):
        stage['tracker output -> next proposed command (20 Hz control tick)'].append((cmds[j][0]-t[0])*ms)
        if s in cam:
            stage['TOTAL camera frame -> proposed command that can use it'].append((cmds[j][0]-cam[s][0])*ms)
result = {'stages_ms': {k: q(v) for k, v in stage.items()}}


def rate(rows):
    if len(rows) < 2:
        return None
    arr = sorted(r[0] for r in rows)
    gaps = np.diff(arr)*ms
    return {'hz': round(len(arr)/((arr[-1]-arr[0])*1e-9), 2), 'gap_p99_ms': round(float(np.percentile(gaps, 99)), 1),
            'gap_max_ms': round(float(gaps.max()), 1), 'gaps_over_200ms': int(np.sum(gaps > 200))}


result['rates'] = {k: rate(v) for k, v in log.items()}
if wall_stamps:
    result['age_since_capture_ms'] = {k: q([(r[1]-r[2])*ms for r in v if r[2]]) for k, v in log.items()
                                      if k in ('camera_info', 'detections', 'measurements', 'cmd')}
status = log['status']
result['status_payload_bytes'] = q([s[6] for s in status])
result['follower_map_ms'] = q([s[4] for s in status if s[4] is not None])
result['follower_plan_ms'] = q([s[5] for s in status if s[5] is not None])
result['states'] = dict(collections.Counter(s[3] for s in status))
# zero proposals while following (the gate itself stopping for a cycle)
zero_in_follow = 0
st_arr = sorted((s[0], s[3]) for s in status)
for c in cmds:
    k = bisect_left(st_arr, (c[0],)) - 1
    if k >= 0 and st_arr[k][1] == 'FOLLOW' and abs(c[3]) < 1e-9 and abs(c[4]) < 1e-9:
        zero_in_follow += 1
result['zero_cmds_while_status_follow'] = zero_in_follow
procs = d['resources']['processes']
rows = sorted(procs.values(), key=lambda p: -p.get('cpu_pct', 0))
result['processes'] = [{'name': p['name'], 'cpu_pct': round(p.get('cpu_pct', 0), 1), 'rss_mb': round(p['rss_max_mb']),
                        'threads': p.get('threads')} for p in rows if p.get('cpu_pct', 0) > .5 or p['rss_max_mb'] > 50]
gpu = [int(m.group(1)) for line in d['resources']['tegrastats'] if (m := re.search(r'GR3D_FREQ (\d+)%', line))]
ram = [int(m.group(1)) for line in d['resources']['tegrastats'] if (m := re.search(r'RAM (\d+)/', line))]
result['gpu_busy_pct'] = q(gpu)
result['ram_used_mb'] = q(ram)
result['loadavg_end'] = d['loadavg']
print(json.dumps(result, indent=1))
