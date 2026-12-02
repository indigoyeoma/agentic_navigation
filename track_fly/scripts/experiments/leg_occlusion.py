"""Experiment: legs hidden behind an object. Where does the detector's box end, and can a
pose model (or a cheap box-shape check) tell that the feet are not visible?

    python3 leg_occlusion.py <boxes.json> <image dir> <pose onnx dir> <out.json> [max images]

RefCOCO testA referents that are fully in the photograph (not touching any edge, at
least 120 px tall). Variants per person:
  clear      the photograph as is (feet visible)
  occ_<f>    an occluder pasted over the person from top + f*height down to below the
             feet (f = 0.55: legs hidden from the hips, 0.75: from the knees). The occluder
             is 1.6x the person's width and is a flat-shaded block (a bench, car or wall)
             taking the median colour of the photo's lower edge, with mild texture noise.
For each the stack's detector (TensorRT FP16 YOLOv8n) is run; the best box with IoU >= 0.3
against the person's *visible* region is kept and we record:
  * box bottom relative to the true feet (the feet-contact cue reads the box bottom)
  * box aspect ratio h/w (a cheap occlusion hint)
  * RTMPose-s / -m (Apache-2.0, body7) keypoint scores on the detected box: the ankles
    (15, 16) and knees (13, 14); an ankle is 'seen' if its score >= 0.3 and it lies inside
    the box. A guard that refuses the feet cue when no ankle is seen is scored as a
    detector of the occluded case: true-refusal on occ_*, false-refusal on clear.
"""
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import onnxruntime as ort

from track_fly.detector import create_backend

boxes_path, image_dir, pose_dir, out_path = sys.argv[1:5]
limit = int(sys.argv[5]) if len(sys.argv) > 5 else 10**9
annotations = json.load(open(boxes_path))
detector = create_backend(backend='tensorrt', model_path=str(Path.home()/'track_fly_ws/models/yolov8n.onnx'),
                          class_count=80, confidence=.25, resize_mode='ultralytics_linear',
                          precision='fp16', engine_path=str(Path.home()/'track_fly_ws/models/yolov8n.fp16.engine'),
                          allow_engine_build=False)
poses = {m: ort.InferenceSession(str(Path(pose_dir)/f'rtmpose_{m}.onnx'),
                                 providers=['CUDAExecutionProvider', 'CPUExecutionProvider']) for m in ('s', 'm')}
MEAN = np.array([123.675, 116.28, 103.53], np.float32)
STD = np.array([58.395, 57.12, 57.375], np.float32)
rng = np.random.default_rng(11)


def iou(a, b):
    ix = max(0., min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0., min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - inter
    return inter / union if union > 0 else 0.


def pose(session, rgb, box):
    """Top-down RTMPose on one box (mmpose affine: centre, 1.25 padding, 192x256 aspect)."""
    x0, y0, x1, y1 = box
    cx, cy = (x0 + x1)/2, (y0 + y1)/2
    w, h = (x1 - x0)*1.25, (y1 - y0)*1.25
    if w*256 > h*192:
        h = w*256/192
    else:
        w = h*192/256
    src = np.float32([[cx - w/2, cy - h/2], [cx + w/2, cy - h/2], [cx - w/2, cy + h/2]])
    dst = np.float32([[0, 0], [192, 0], [0, 256]])
    M = cv2.getAffineTransform(src, dst)
    crop = cv2.warpAffine(rgb, M, (192, 256), flags=cv2.INTER_LINEAR)
    x = ((crop.astype(np.float32) - MEAN) / STD).transpose(2, 0, 1)[None]
    sx, sy = session.run(None, {'input': x})
    px, py = sx[0].argmax(1), sy[0].argmax(1)
    score = np.minimum(sx[0].max(1), sy[0].max(1))
    kx = px/2 / 192 * w + cx - w/2
    ky = py/2 / 256 * h + cy - h/2
    return np.stack([kx, ky], 1), score


def occlude(rgb, x, y, w, h, f):
    out = rgb.copy()
    H, W = rgb.shape[:2]
    top = int(round(y + f*h))
    bottom = min(H, int(round(y + h + .15*h)))
    left = max(0, int(round(x + w/2 - .8*w)))
    right = min(W, int(round(x + w/2 + .8*w)))
    colour = np.median(rgb[-max(4, H//10):].reshape(-1, 3), axis=0)
    block = np.empty((bottom - top, right - left, 3), np.float32)
    block[:] = colour
    shade = np.linspace(1.08, .85, bottom - top)[:, None, None]
    block = block*shade + rng.normal(0, 6, block.shape)
    out[top:bottom, left:right] = np.clip(block, 0, 255).astype(np.uint8)
    return out, top


rows = []
times = {'s': [], 'm': []}
start = time.monotonic()
for n, (name, referents) in enumerate(annotations.items()):
    if len(rows) >= limit:
        break
    image = cv2.imread(f'{image_dir}/{name}')
    if image is None:
        continue
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    H, W = rgb.shape[:2]
    x, y, w, h = referents[0]
    if h < 120 or x < 4 or y < 4 or x + w > W - 4 or y + h > H - 4 or h < 1.5*w:
        continue   # whole, upright-ish people only
    row = {'image': name, 'h': h, 'w': w}
    for variant in ('clear', 'occ_0.55', 'occ_0.75'):
        if variant == 'clear':
            img, visible_bottom = rgb, y + h
        else:
            img, visible_bottom = occlude(rgb, x, y, w, h, float(variant[4:]))
        visible = (x, y, x + w, visible_bottom)
        dets = detector.detect(np.ascontiguousarray(img))
        best, best_iou = None, .3
        for d in dets:
            o = iou(d.box, visible)
            if o > best_iou:
                best, best_iou = d, o
        if best is None:
            row[variant] = None
            continue
        bx0, by0, bx1, by1 = map(float, best.box)
        r = {'conf': float(best.confidence), 'bottom_vs_feet': (by1 - (y + h))/h,
             'aspect': (by1 - by0)/max(1., bx1 - bx0), 'height_ratio': (by1 - by0)/h}
        for m, session in poses.items():
            t = time.perf_counter()
            k, s = pose(session, img, (bx0, by0, bx1, by1))
            times[m].append(time.perf_counter() - t)
            inside = (k[:, 1] <= by1 + .02*(by1 - by0))
            r[f'{m}_ankle'] = float(max(s[15]*inside[15], s[16]*inside[16]))
            r[f'{m}_knee'] = float(max(s[13]*inside[13], s[14]*inside[14]))
            r[f'{m}_hip'] = float(max(s[11], s[12]))
            # body extent below the shoulders in torso lengths: (box bottom - shoulder) / (hip - shoulder);
            # about 2.6-3.2 for a whole standing person, about 1 when the box ends at the hips
            if min(s[5], s[6], s[11], s[12]) >= .3:
                shoulder, hip = (k[5, 1] + k[6, 1])/2, (k[11, 1] + k[12, 1])/2
                r[f'{m}_extent'] = float((by1 - shoulder)/max(1., hip - shoulder))
        row[variant] = r
    rows.append(row)
elapsed = time.monotonic() - start

summary = {'images': len(rows), 'elapsed_s': elapsed,
           'pose_ms': {m: {'p50': 1e3*float(np.median(v)), 'p95': 1e3*float(np.percentile(v, 95))}
                       for m, v in times.items() if v}}
for variant in ('clear', 'occ_0.55', 'occ_0.75'):
    rs = [r[variant] for r in rows if r.get(variant)]
    found = len(rs) / len(rows)
    bottom = np.array([r['bottom_vs_feet'] for r in rs])
    aspect = np.array([r['aspect'] for r in rs])
    s = {'detected': found, 'n': len(rs),
         'bottom_vs_feet_median': float(np.median(bottom)),
         'bottom_vs_feet_p10_p90': [float(np.percentile(bottom, 10)), float(np.percentile(bottom, 90))],
         'box_reaches_feet_share': float(np.mean(bottom > -.08)),
         'aspect_median': float(np.median(aspect))}
    for m in poses:
        for thr in (.2, .3, .4, .5):
            s[f'{m}_no_ankle@{thr}'] = float(np.mean([r[f'{m}_ankle'] < thr for r in rs]))
            s[f'{m}_no_ankle_or_knee@{thr}'] = float(np.mean([max(r[f'{m}_ankle'], r[f'{m}_knee']) < thr for r in rs]))
        ext = np.array([r.get(f'{m}_extent', np.nan) for r in rs])
        s[f'{m}_extent_available'] = float(np.mean(np.isfinite(ext)))
        e = ext[np.isfinite(ext)]
        if len(e):
            s[f'{m}_extent_p10_p50_p90'] = [float(np.percentile(e, q)) for q in (10, 50, 90)]
            for thr in (1.8, 2.0, 2.2):
                s[f'{m}_extent_below@{thr}'] = float(np.mean(e < thr))
    for thr in (1.4, 1.6, 1.8):
        s[f'aspect_below@{thr}'] = float(np.mean(aspect < thr))
    summary[variant] = s
json.dump({'summary': summary, 'rows': rows}, open(out_path, 'w'), indent=1)
print(json.dumps(summary, indent=1))
