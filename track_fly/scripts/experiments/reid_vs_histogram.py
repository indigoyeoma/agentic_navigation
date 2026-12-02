"""Experiment: learned person re-ID embeddings vs the stack's colour histograms on real people.

    python3 reid_vs_histogram.py <Market-1501 dir> <models dir> <out.json> [--limit-gallery N]

Data: Market-1501 (research use only; 1,501 identities, 6 cameras; crops 128x64, about the
size of a person 10-15 m from the D435i). The test split is used: 3,368 queries against
the 19,732-image gallery (junk -1 and distractor 0000 identities excluded from scoring,
as in the standard protocol).

Methods
  histogram   the stack's identity cue: monocular.part_appearance (upper/lower body RGB
              histograms, 8 bins per channel) compared with belief.appearance_distance
  <model>     L2-normalised embedding from an ONNX re-ID model; cosine distance

Measures
  1. Standard re-ID retrieval: Rank-1 and mAP (same identity seen by another camera).
  2. Look-alike pairs, the failure we measured in the stack: pairs of DIFFERENT people
     whose histogram distance is <= 0.25 ("similarly dressed") against pairs of the SAME
     person seen by another camera. For each method: ROC AUC and the share of look-alikes
     rejected when the threshold keeps 90 % / 95 % of same-person pairs.
  3. Rescue rate: triplets (anchor, same person other camera, look-alike) where the
     histogram prefers the look-alike; share the model gets right.
"""
import argparse
import json
from pathlib import Path
import re
import time

import cv2
import numpy as np
import onnxruntime as ort

from track_fly.belief import appearance_distance
from track_fly.monocular import part_appearance

parser = argparse.ArgumentParser()
parser.add_argument('market')
parser.add_argument('models')
parser.add_argument('out')
parser.add_argument('--nets', nargs='*', default=['osnet_x0_25_msmt17', 'youtu_reid', 'clip_reid_market'])
parser.add_argument('--provider', default='CUDAExecutionProvider')
parser.add_argument('--msmt17-ids', type=int, default=0,
                    help='the data directory is MSMT17_V1 (research use only; test split): use the query and '
                         'gallery images of this many randomly chosen test identities (cross-domain check for '
                         'models trained on Market-1501)')
args = parser.parse_args()

NAME = re.compile(r'^(-?\d+)_c(\d)s\d_\d+_\d+\.jpg$')


def load(folder):
    items = []
    for p in sorted(Path(folder).glob('*.jpg')):
        m = NAME.match(p.name)
        if m:
            items.append((p, int(m.group(1)), int(m.group(2))))
    return items


if args.msmt17_ids:
    root = Path(args.market)
    def listed(name):
        rows = []
        for line in (root/name).read_text().split('\n'):
            if line.strip():
                rel, pid = line.split()
                rows.append((root/'test'/rel, int(pid), int(Path(rel).name.split('_')[2])))
        return rows
    q_all, g_all = listed('list_query.txt'), listed('list_gallery.txt')
    chosen = set(np.random.default_rng(9).choice(sorted({r[1] for r in q_all}), size=args.msmt17_ids, replace=False))
    query = [r for r in q_all if r[1] in chosen]
    gallery = [r for r in g_all if r[1] in chosen]
else:
    query = load(Path(args.market)/'query')
    gallery = load(Path(args.market)/'bounding_box_test')
images = query + gallery
pids = np.array([i[1] for i in images])
cams = np.array([i[2] for i in images])
nq = len(query)
print(f'{nq} queries, {len(gallery)} gallery images')

# ---- colour histograms (the stack's descriptor) -------------------------------------------
t0 = time.monotonic()
rgb_images = []
hist = []
for path, _, _ in images:
    rgb = cv2.cvtColor(cv2.imread(str(path)), cv2.COLOR_BGR2RGB)
    rgb_images.append(rgb)
    h, w = rgb.shape[:2]
    hist.append(part_appearance(rgb, (0., 0., float(w), float(h)), top_clipped=False, bottom_clipped=False,
                                full_height_px=float(h)))
print(f'histograms in {time.monotonic()-t0:.0f} s')
# Hellinger distance as the stack computes it, vectorised (both parts always present here)
H = np.array([np.sqrt(np.asarray(d, float)) for d in hist])            # sqrt of the normalised bins
assert all(len(d) == len(hist[0]) for d in hist)
check = appearance_distance(hist[0], hist[1])


def hist_distance(i_idx, j_idx):
    # descriptor = two parts of 24 bins, each part sums to 0.5; coefficient per part = 2*sum(sqrt(a*b))
    a, b = H[i_idx], H[j_idx]
    n = a.shape[1] // 2
    c1 = 2 * a[:, :n] @ b[:, :n].T
    c2 = 2 * a[:, n:] @ b[:, n:].T
    return np.sqrt(np.clip(1 - (c1 + c2) / 2, 0, 1))


assert abs(hist_distance([0], [1])[0, 0] - check) < 1e-6, (hist_distance([0], [1]), check)

# ---- embeddings -----------------------------------------------------------------------------
MEAN = np.array([0.485, 0.456, 0.406], np.float32)
STD = np.array([0.229, 0.224, 0.225], np.float32)


def preprocess(rgb):
    x = cv2.resize(rgb, (128, 256), interpolation=cv2.INTER_LINEAR).astype(np.float32) / 255.
    return ((x - MEAN) / STD).transpose(2, 0, 1)


embeddings, timing = {}, {}
for name in args.nets:
    session = ort.InferenceSession(str(Path(args.models)/f'{name}.onnx'),
                                   providers=[args.provider, 'CPUExecutionProvider'])
    inp = session.get_inputs()[0]
    fixed = inp.shape[0] if isinstance(inp.shape[0], int) else None
    batch = fixed or 32
    out = []
    t0 = time.monotonic()
    for s in range(0, len(rgb_images), batch):
        x = np.stack([preprocess(r) for r in rgb_images[s:s+batch]])
        k = len(x)
        if fixed and k < fixed:
            x = np.concatenate([x, np.zeros((fixed-k,)+x.shape[1:], np.float32)])
        y = session.run(None, {inp.name: x})[0].reshape(len(x), -1)[:k]
        out.append(y)
    e = np.concatenate(out)
    e /= np.linalg.norm(e, axis=1, keepdims=True) + 1e-12
    embeddings[name] = e.astype(np.float32)
    timing[name] = time.monotonic() - t0
    print(f'{name}: dim {e.shape[1]}, {timing[name]:.0f} s for {len(e)} crops')

# ---- 1. standard retrieval ------------------------------------------------------------------
gpid, gcam = pids[nq:], cams[nq:]
valid_g = np.ones(len(gpid), bool) if args.msmt17_ids else (gpid != -1) & (gpid != 0)


def retrieval(dist_fn):
    aps, r1 = [], []
    for q in range(nq):
        d = dist_fn(q)
        keep = valid_g & ~((gpid == pids[q]) & (gcam == cams[q]))
        d, match = d[keep], (gpid[keep] == pids[q])
        if not match.any():
            continue
        order = np.argsort(d, kind='stable')
        m = match[order]
        r1.append(bool(m[0]))
        hits = np.flatnonzero(m)
        aps.append(np.mean((np.arange(len(hits)) + 1) / (hits + 1)))
    return {'rank1': float(np.mean(r1)), 'mAP': float(np.mean(aps)), 'queries': len(aps)}


results = {'retrieval': {}, 'lookalike': {}, 'rescue': {}, 'timing_s': timing}
gidx = np.arange(nq, len(images))
results['retrieval']['histogram'] = retrieval(lambda q: hist_distance([q], gidx)[0])
for name, e in embeddings.items():
    results['retrieval'][name] = retrieval(lambda q, e=e: 1 - e[nq:] @ e[q])
for k, v in results['retrieval'].items():
    print(f'retrieval {k:22s} rank1 {v["rank1"]:.3f}  mAP {v["mAP"]:.3f}')

# ---- 2/3. look-alike pairs -------------------------------------------------------------------
# anchors: every query; positives: same identity, other camera, in the gallery;
# look-alikes: other identities in the gallery with histogram distance <= 0.25 to the anchor.
pos_pairs, neg_pairs, triplets = [], [], []
rng = np.random.default_rng(3)
for q in range(nq):
    hd = hist_distance([q], gidx)[0]
    same = (gpid == pids[q]) & (gcam != cams[q])
    other = valid_g & (gpid != pids[q])
    pos = np.flatnonzero(same)
    neg = np.flatnonzero(other & (hd <= .25))
    if len(pos) == 0:
        continue
    pos_pairs += [(q, nq + j, hd[j]) for j in pos]
    if len(neg):
        pick = rng.choice(neg, size=min(len(neg), 20), replace=False)
        neg_pairs += [(q, nq + j, hd[j]) for j in pick]
        # triplets where the histogram prefers the look-alike over the true person
        for j in pos:
            worse = neg[hd[neg] < hd[j]]
            if len(worse):
                k = rng.choice(worse)
                triplets.append((q, nq + j, nq + k))
pos_pairs, neg_pairs = np.array(pos_pairs), np.array(neg_pairs)
print(f'{len(pos_pairs)} same-person pairs, {len(neg_pairs)} look-alike pairs (hist <= 0.25), '
      f'{len(triplets)} triplets the histogram gets wrong')


def auc(pos, neg):
    # probability a random same-person pair is closer than a random look-alike pair
    allv = np.concatenate([pos, neg])
    ranks = allv.argsort().argsort() + 1
    rp = ranks[:len(pos)].sum()
    return 1 - (rp - len(pos)*(len(pos)+1)/2) / (len(pos)*len(neg))


def pair_dist(name, pairs):
    a, b = pairs[:, 0].astype(int), pairs[:, 1].astype(int)
    if name == 'histogram':
        return pairs[:, 2]
    e = embeddings[name]
    return 1 - np.sum(e[a]*e[b], axis=1)


hp = pair_dist('histogram', pos_pairs)
results['same_person_hist'] = {'median': float(np.median(hp)), 'p90': float(np.percentile(hp, 90)),
                               'share_le_0.25': float(np.mean(hp <= .25))}
for name in ['histogram'] + list(embeddings):
    dp, dn = pair_dist(name, pos_pairs), pair_dist(name, neg_pairs)
    row = {'auc': float(auc(dp, dn))}
    for keep in (.90, .95):
        thr = np.quantile(dp, keep)
        row[f'reject_lookalike_at_{int(keep*100)}pct_same_kept'] = float(np.mean(dn > thr))
        row[f'threshold_{int(keep*100)}'] = float(thr)
    results['lookalike'][name] = row
    if name != 'histogram' and triplets:
        t = np.array(triplets)
        e = embeddings[name]
        dpos = 1 - np.sum(e[t[:, 0]]*e[t[:, 1]], axis=1)
        dneg = 1 - np.sum(e[t[:, 0]]*e[t[:, 2]], axis=1)
        results['rescue'][name] = float(np.mean(dpos < dneg))
    print(f'lookalike {name:22s} AUC {row["auc"]:.3f}  reject@90%kept {row["reject_lookalike_at_90pct_same_kept"]:.3f}'
          f'  @95% {row["reject_lookalike_at_95pct_same_kept"]:.3f}'
          + (f'  rescue {results["rescue"][name]:.3f}' if name in results['rescue'] else ''))
results['counts'] = {'queries': nq, 'gallery': len(gallery), 'same_pairs': len(pos_pairs),
                     'lookalike_pairs': len(neg_pairs), 'triplets': len(triplets)}
json.dump(results, open(args.out, 'w'), indent=1)
