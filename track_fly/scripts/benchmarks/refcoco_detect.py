"""Person detector accuracy on real photographs (RefCOCO testA referents), with simulated
partial views and distance.

    python3 refcoco_detect.py <boxes.json> <image dir> <out.json>

Each image has one annotated (referred-to) person. Other people in the image are not
annotated, so only recall of that person is measured, not precision. Variants:
  full           the photograph as is
  cut_<f>        rows below the person's top + f*height removed (feet / legs / torso out of frame)
  side_50        columns right of the person's horizontal middle removed (half out of the side)
  px_<h>         the photograph shrunk so the person is h pixels tall, centred on a 640x480
                 grey canvas (a far person; 1030/h metres for the console camera's 43 deg VFOV)
The detector is the stack's TensorRT FP16 YOLOv8n with the launch file's preprocessing,
run at confidence 0.05 so every score is visible; recall is then read at 0.40 (published),
0.45 (kept while tracking, partial-view profile) and 0.60 (acquire/confirm).
"""
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np

from track_fly.detector import create_backend

boxes_path, image_dir, out_path = sys.argv[1:4]
annotations = json.load(open(boxes_path))
detector = create_backend(backend='tensorrt', model_path=str(Path.home()/'track_fly_ws/models/yolov8n.onnx'),
                          class_count=80, confidence=.05, resize_mode='ultralytics_linear',
                          precision='fp16', engine_path=str(Path.home()/'track_fly_ws/models/yolov8n.fp16.engine'),
                          allow_engine_build=False)


def iou(a, b):
    ix = max(0., min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0., min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / union if union > 0 else 0.


def best(rgb, gt):
    detections = detector.detect(np.ascontiguousarray(rgb))
    score, overlap = 0., 0.
    for d in detections:
        o = iou(d.box, gt)
        if o >= .5 and d.confidence > score:
            score, overlap = d.confidence, o
    return score, overlap


results = []
start = time.monotonic()
for name, referents in annotations.items():
    image = cv2.imread(f'{image_dir}/{name}')
    if image is None:
        continue
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    H, W = rgb.shape[:2]
    x, y, w, h = referents[0]
    gt = (x, y, x+w, y+h)
    row = {'image': name, 'height_px': h, 'image_h': H, 'touches_bottom': y+h > H-4,
           'touches_side': x < 4 or x+w > W-4, 'touches_top': y < 4}
    row['full'] = best(rgb, gt)
    if not row['touches_bottom'] and h >= 80:
        for f in (.75, .5, .35, .25):
            bottom = int(round(y + f*h))
            if bottom - y >= 16:
                row[f'cut_{f}'] = best(rgb[:bottom], (x, y, x+w, min(y+f*h, bottom)))
    if not row['touches_side'] and w >= 40:
        right = int(round(x + .5*w))
        row['side_50'] = best(rgb[:, :right], (x, y, right, y+h))
    for target in (120, 60, 35):
        scale = target / h
        if scale >= 1:
            continue
        small = cv2.resize(rgb, (max(1, int(W*scale)), max(1, int(H*scale))), interpolation=cv2.INTER_AREA)
        canvas = np.full((480, 640, 3), 114, np.uint8)
        sh, sw = small.shape[:2]
        # keep the person inside the canvas: crop the shrunk photo around them if needed
        cx, cy = (x + w/2)*scale, (y + h/2)*scale
        ox = int(min(max(cx - 320, 0), max(sw - 640, 0)))
        oy = int(min(max(cy - 240, 0), max(sh - 480, 0)))
        piece = small[oy:oy+480, ox:ox+640]
        px, py = (640 - piece.shape[1])//2, (480 - piece.shape[0])//2
        canvas[py:py+piece.shape[0], px:px+piece.shape[1]] = piece
        g = (x*scale - ox + px, y*scale - oy + py, (x+w)*scale - ox + px, (y+h)*scale - oy + py)
        row[f'px_{target}'] = best(canvas, g)
    results.append(row)
elapsed = time.monotonic() - start
json.dump({'images': len(results), 'elapsed_s': elapsed, 'rows': results}, open(out_path, 'w'))

variants = ['full', 'cut_0.75', 'cut_0.5', 'cut_0.35', 'cut_0.25', 'side_50', 'px_120', 'px_60', 'px_35']
print(f'{len(results)} images in {elapsed:.0f} s')
print('variant      n     recall@.40  @.45   @.60   median score')
for v in variants:
    scores = [r[v][0] for r in results if v in r]
    if not scores:
        continue
    s = np.array(scores)
    print(f'{v:10s} {len(s):5d}   {np.mean(s >= .4):6.3f}   {np.mean(s >= .45):6.3f}  {np.mean(s >= .6):6.3f}   {np.median(s):.3f}')
