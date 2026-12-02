"""Experiment: does a second detector pass on a zoomed crop around the tracker's predicted
target position recover small (far) people?

    python3 roi_zoom.py <boxes.json> <image dir> <out.json> [max images]

Uses the same RefCOCO testA referents and the same far-person construction as
scripts/benchmarks/refcoco_detect.py (photo shrunk so the person is h px tall on a
640x480 grey canvas). For each far variant it runs
  full     the stack's detector on the whole 640x480 frame (today's behaviour)
  zoomZ    the detector on a (640/Z)x(480/Z) crop centred on the predicted position,
           upscaled to 640x480, boxes mapped back to the frame
The predicted position is the true box centre plus Gaussian noise of sigma
`err` x the person's height in each axis (tracker prediction error), several draws.
Recall is the share of referents found with IoU >= 0.5 at confidence 0.40 / 0.60.
"""
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

from track_fly.detector import create_backend

boxes_path, image_dir, out_path = sys.argv[1:4]
limit = int(sys.argv[4]) if len(sys.argv) > 4 else 10**9
annotations = json.load(open(boxes_path))
detector = create_backend(backend='tensorrt', model_path=str(Path.home()/'track_fly_ws/models/yolov8n.onnx'),
                          class_count=80, confidence=.05, resize_mode='ultralytics_linear',
                          precision='fp16', engine_path=str(Path.home()/'track_fly_ws/models/yolov8n.fp16.engine'),
                          allow_engine_build=False)
rng = np.random.default_rng(7)
ZOOMS = (2., 3.)
ERRORS = (0., .5, 1.)          # prediction error, in person heights (1-sigma per axis)
TARGETS = (60, 35, 24)


def iou(a, b):
    ix = max(0., min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0., min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / union if union > 0 else 0.


def score(detections, gt, offset=(0., 0.), scale=1.):
    best = 0.
    for d in detections:
        x0, y0, x1, y1 = d.box
        box = (x0/scale + offset[0], y0/scale + offset[1], x1/scale + offset[0], y1/scale + offset[1])
        if iou(box, gt) >= .5:
            best = max(best, d.confidence)
    return best


def far_canvas(rgb, x, y, w, h, target):
    H, W = rgb.shape[:2]
    scale = target / h
    small = cv2.resize(rgb, (max(1, int(W*scale)), max(1, int(H*scale))), interpolation=cv2.INTER_AREA)
    canvas = np.full((480, 640, 3), 114, np.uint8)
    sh, sw = small.shape[:2]
    cx, cy = (x + w/2)*scale, (y + h/2)*scale
    ox = int(min(max(cx - 320, 0), max(sw - 640, 0)))
    oy = int(min(max(cy - 240, 0), max(sh - 480, 0)))
    piece = small[oy:oy+480, ox:ox+640]
    px, py = (640 - piece.shape[1])//2, (480 - piece.shape[0])//2
    canvas[py:py+piece.shape[0], px:px+piece.shape[1]] = piece
    g = (x*scale - ox + px, y*scale - oy + py, (x+w)*scale - ox + px, (y+h)*scale - oy + py)
    return canvas, g


def zoom_pass(canvas, centre, zoom):
    cw, ch = 640/zoom, 480/zoom
    x0 = float(np.clip(centre[0] - cw/2, 0, 640 - cw))
    y0 = float(np.clip(centre[1] - ch/2, 0, 480 - ch))
    crop = canvas[int(round(y0)):int(round(y0 + ch)), int(round(x0)):int(round(x0 + cw))]
    up = cv2.resize(crop, (640, 480), interpolation=cv2.INTER_LINEAR)
    sx = 640 / crop.shape[1]
    return detector.detect(np.ascontiguousarray(up)), (round(x0), round(y0)), sx


rows, times = [], {'full': [], 'zoom': []}
start = time.monotonic()
for n, (name, referents) in enumerate(annotations.items()):
    if n >= limit:
        break
    image = cv2.imread(f'{image_dir}/{name}')
    if image is None:
        continue
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    x, y, w, h = referents[0]
    row = {'image': name}
    for target in TARGETS:
        if target / h >= 1:
            continue
        canvas, g = far_canvas(rgb, x, y, w, h, target)
        t = time.perf_counter()
        row[f'px_{target}/full'] = score(detector.detect(canvas), g)
        times['full'].append(time.perf_counter() - t)
        gh = g[3] - g[1]
        centre = ((g[0] + g[2])/2, (g[1] + g[3])/2)
        for zoom in ZOOMS:
            for err in ERRORS:
                draws = 1 if err == 0 else 3
                found = []
                for _ in range(draws):
                    c = (centre[0] + rng.normal(0, err*gh), centre[1] + rng.normal(0, err*gh))
                    t = time.perf_counter()
                    dets, off, sx = zoom_pass(canvas, c, zoom)
                    times['zoom'].append(time.perf_counter() - t)
                    found.append(score(dets, g, off, sx))
                row[f'px_{target}/zoom{zoom:g}_err{err:g}'] = found
    rows.append(row)
elapsed = time.monotonic() - start

summary = {}
keys = sorted({k for r in rows for k in r if k != 'image'})
for k in keys:
    vals = []
    for r in rows:
        if k in r:
            v = r[k]
            vals.extend(v if isinstance(v, list) else [v])
    s = np.array(vals)
    summary[k] = {'n': len(s), 'recall@.40': float(np.mean(s >= .4)), 'recall@.60': float(np.mean(s >= .6))}
lat = {k: {'p50_ms': 1e3*float(np.median(v)), 'p95_ms': 1e3*float(np.percentile(v, 95))} for k, v in times.items() if v}
json.dump({'images': len(rows), 'elapsed_s': elapsed, 'summary': summary, 'latency': lat, 'rows': rows},
          open(out_path, 'w'))
print(f'{len(rows)} images, {elapsed:.0f} s; latency {lat}')
for k, v in summary.items():
    print(f'{k:28s} n={v["n"]:5d}  @.40 {v["recall@.40"]:.3f}  @.60 {v["recall@.60"]:.3f}')
