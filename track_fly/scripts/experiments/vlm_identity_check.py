"""Experiment: can the lab's VLM server (Molmo2-ER on vLLM, 127.0.0.1:8092) tell whether two person
crops are the same person, for colour look-alikes where the stack's histograms fail?

    python3 vlm_identity_check.py <Market-1501 dir> <out.json> [pairs per class] [--url URL]

Pairs from the Market-1501 test split (research use only):
  same       one identity seen by two different cameras
  lookalike  two different identities whose stack histogram distance is <= 0.25
The two crops are shown side by side (each 128x256, grey gap) and the model is asked a closed
yes/no question. Requests are strictly sequential with at least 1 s between starts, so the
shared server sees at most about 1 request per second. Only answers are recorded, nothing is
sent anywhere else.
"""
import argparse
import base64
import json
from pathlib import Path
import re
import time
import urllib.request

import cv2
import numpy as np

from track_fly.belief import appearance_distance
from track_fly.monocular import part_appearance

parser = argparse.ArgumentParser()
parser.add_argument('market')
parser.add_argument('out')
parser.add_argument('pairs', nargs='?', type=int, default=60)
parser.add_argument('--url', default='http://127.0.0.1:8092/v1/chat/completions')
args = parser.parse_args()
NAME = re.compile(r'^(\d+)_c(\d)s\d_\d+_\d+\.jpg$')
items = []
for p in sorted((Path(args.market)/'bounding_box_test').glob('*.jpg')):
    m = NAME.match(p.name)
    if m and int(m.group(1)) > 0:
        items.append((p, int(m.group(1)), int(m.group(2))))
rng = np.random.default_rng(21)


def load(p):
    return cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)


def hist(rgb):
    h, w = rgb.shape[:2]
    return part_appearance(rgb, (0., 0., float(w), float(h)), top_clipped=False, bottom_clipped=False,
                           full_height_px=float(h))


by_id = {}
for it in items:
    by_id.setdefault(it[1], []).append(it)
ids = sorted(by_id)
same, look = [], []
while len(same) < args.pairs:
    pid = ids[rng.integers(len(ids))]
    group = by_id[pid]
    a = group[rng.integers(len(group))]
    others = [g for g in group if g[2] != a[2]]
    if others:
        same.append((a, others[rng.integers(len(others))]))
tries = 0
while len(look) < args.pairs and tries < 200000:
    tries += 1
    a, b = items[rng.integers(len(items))], items[rng.integers(len(items))]
    if a[1] == b[1]:
        continue
    if appearance_distance(hist(load(a[0])), hist(load(b[0]))) <= .25:
        look.append((a, b))


def ask(a, b):
    left, right = cv2.resize(load(a[0]), (128, 256)), cv2.resize(load(b[0]), (128, 256))
    pair = np.full((256, 128*2 + 16, 3), 128, np.uint8)
    pair[:, :128], pair[:, 144:] = left, right
    ok, jpg = cv2.imencode('.jpg', cv2.cvtColor(pair, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 92])
    body = {'model': 'Molmo2-ER', 'max_tokens': 3, 'temperature': 0,
            'messages': [{'role': 'user', 'content': [
                {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' + base64.b64encode(jpg).decode()}},
                {'type': 'text', 'text': 'The image shows two photos of people side by side. Are they the same '
                                         'person (same individual, not just similar clothes)? Answer yes or no.'}]}]}
    req = urllib.request.Request(args.url, data=json.dumps(body).encode(), headers={'Content-Type': 'application/json'})
    t = time.monotonic()
    with urllib.request.urlopen(req, timeout=30) as r:
        text = json.load(r)['choices'][0]['message']['content']
    return text.strip().lower(), time.monotonic() - t


rows = []
order = [('same', p) for p in same] + [('lookalike', p) for p in look]
rng.shuffle(order)
last = 0.
for kind, (a, b) in order:
    wait = 1. - (time.monotonic() - last)
    if wait > 0:
        time.sleep(wait)
    last = time.monotonic()
    try:
        answer, seconds = ask(a, b)
    except Exception as exc:             # server busy or restarted: record and go on
        answer, seconds = f'error: {exc}', None
    rows.append({'kind': kind, 'a': a[0].name, 'b': b[0].name, 'answer': answer, 'seconds': seconds})

summary = {}
for kind in ('same', 'lookalike'):
    rs = [r for r in rows if r['kind'] == kind]
    yes = [r['answer'].startswith('yes') for r in rs]
    no = [r['answer'].startswith('no') for r in rs]
    summary[kind] = {'n': len(rs), 'yes': float(np.mean(yes)), 'no': float(np.mean(no)),
                     'other': float(1 - np.mean(yes) - np.mean(no))}
lat = [r['seconds'] for r in rows if r['seconds'] is not None]
summary['latency_s'] = {'p50': float(np.median(lat)), 'p90': float(np.percentile(lat, 90))} if lat else None
json.dump({'summary': summary, 'rows': rows}, open(args.out, 'w'), indent=1)
print(json.dumps(summary, indent=1))
