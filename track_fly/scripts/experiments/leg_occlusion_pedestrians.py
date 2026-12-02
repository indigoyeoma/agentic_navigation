"""Experiment (companion to leg_occlusion.py): the pose "no ankle seen" check on walking
pedestrians, whose feet are visible, to measure how often it would wrongly drop the feet cue.

    python3 leg_occlusion_pedestrians.py <Market-1501 dir> <pose onnx dir> <out.json> [n]

Market-1501 gallery crops (research use only) are whole walking/standing people, 128x64 px
(the size of a person 10-15 m from the D435i). Each crop is placed on a grey canvas; the
box is the whole crop ('clear') or the crop's top f*height with an occluder block pasted over
the rest ('occ_f'), as the detector reports it when legs are hidden (leg_occlusion.py).
"""
import json
from pathlib import Path
import re
import sys

import cv2
import numpy as np
import onnxruntime as ort

market, pose_dir, out_path = sys.argv[1:4]
n = int(sys.argv[4]) if len(sys.argv) > 4 else 1500
NAME = re.compile(r'^(\d+)_c\d')
files = sorted(p for p in (Path(market)/'bounding_box_test').glob('*.jpg')
               if NAME.match(p.name) and int(NAME.match(p.name).group(1)) > 0)
rng = np.random.default_rng(5)
files = [files[i] for i in rng.choice(len(files), size=min(n, len(files)), replace=False)]
session = ort.InferenceSession(str(Path(pose_dir)/'rtmpose_m.onnx'), providers=['CUDAExecutionProvider', 'CPUExecutionProvider'])
MEAN = np.array([123.675, 116.28, 103.53], np.float32)
STD = np.array([58.395, 57.12, 57.375], np.float32)


def pose(rgb, box):
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1)/2, (y0 + y1)/2
    w, h = (x1 - x0)*1.25, (y1 - y0)*1.25
    if w*256 > h*192:
        h = w*256/192
    else:
        w = h*192/256
    M = cv2.getAffineTransform(np.float32([[cx - w/2, cy - h/2], [cx + w/2, cy - h/2], [cx - w/2, cy + h/2]]),
                               np.float32([[0, 0], [192, 0], [0, 256]]))
    crop = cv2.warpAffine(rgb, M, (192, 256), flags=cv2.INTER_LINEAR, borderValue=(114, 114, 114))
    sx, sy = session.run(None, {'input': ((crop.astype(np.float32) - MEAN)/STD).transpose(2, 0, 1)[None]})
    px, py = sx[0].argmax(1), sy[0].argmax(1)
    score = np.minimum(sx[0].max(1), sy[0].max(1))
    return np.stack([px/2/192*w + cx - w/2, py/2/256*h + cy - h/2], 1), score


rows = []
for p in files:
    person = cv2.cvtColor(cv2.imread(str(p)), cv2.COLOR_BGR2RGB)
    ph, pw = person.shape[:2]
    canvas = np.full((ph + 80, pw + 80, 3), 114, np.uint8)
    canvas[40:40+ph, 40:40+pw] = person
    row = {}
    for variant, f in (('clear', 1.), ('occ_0.55', .55), ('occ_0.75', .75)):
        img = canvas.copy()
        bottom = 40 + f*ph
        if f < 1:
            top = int(round(bottom))
            colour = np.median(canvas[top:40+ph, 40:40+pw].reshape(-1, 3), axis=0)*.6 + 40
            img[top:40+ph+10, 20:pw+60] = np.clip(colour + rng.normal(0, 6, (40+ph+10-top, pw+40, 3)), 0, 255)
        box = (40., 40., 40. + pw, bottom)
        k, s = pose(img, box)
        inside = k[:, 1] <= bottom + .02*(bottom - 40)
        r = {'ankle': float(max(s[15]*inside[15], s[16]*inside[16])), 'knee': float(max(s[13]*inside[13], s[14]*inside[14]))}
        if min(s[5], s[6], s[11], s[12]) >= .3:
            shoulder, hip = (k[5, 1] + k[6, 1])/2, (k[11, 1] + k[12, 1])/2
            r['extent'] = float((bottom - shoulder)/max(1., hip - shoulder))
        row[variant] = r
    rows.append(row)

summary = {'crops': len(rows)}
for variant in ('clear', 'occ_0.55', 'occ_0.75'):
    rs = [r[variant] for r in rows]
    s = {f'no_ankle@{t}': float(np.mean([r['ankle'] < t for r in rs])) for t in (.2, .3, .4)}
    s['no_ankle_or_knee@0.3'] = float(np.mean([max(r['ankle'], r['knee']) < .3 for r in rs]))
    e = np.array([r['extent'] for r in rs if 'extent' in r])
    s['extent_available'] = len(e)/len(rs)
    s['extent_p10_p50_p90'] = [float(np.percentile(e, q)) for q in (10, 50, 90)] if len(e) else None
    s['no_ankle@0.3_and_extent<2.2'] = float(np.mean([r['ankle'] < .3 and r.get('extent', 99) < 2.2 for r in rs]))
    summary[variant] = s
json.dump({'summary': summary, 'rows': rows}, open(out_path, 'w'), indent=1)
print(json.dumps(summary, indent=1))
