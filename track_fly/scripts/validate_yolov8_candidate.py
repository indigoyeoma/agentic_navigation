#!/usr/bin/env python3
"""Compare one local YOLOv8 PyTorch checkpoint to its ONNX export on an image.

This is a reproducible workstation compatibility probe, not an accuracy or
target-hardware benchmark. Checkpoints are executable pickle files: use only
weights from a source you trust. The same repository preprocessing and decoder
are applied to both raw outputs.
"""
import argparse
import hashlib
import json
import platform
import time
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch
import ultralytics
from ultralytics import YOLO

from track_fly.onnx_detector import OnnxPersonDetector, decode_person, preprocess


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--weights', required=True, type=Path)
    parser.add_argument('--onnx', required=True, type=Path)
    parser.add_argument('--image', required=True, type=Path)
    parser.add_argument('--runs', type=int, default=30)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--resize-mode', choices=('nearest', 'ultralytics_linear'), default='nearest')
    args = parser.parse_args()
    if not 1 <= args.runs <= 10000 or args.output.exists():
        parser.error('runs must be 1..10000 and output must not already exist')
    if args.weights.suffix != '.pt' or not args.weights.is_file():
        parser.error('weights must be an existing local .pt checkpoint')
    if args.onnx.suffix != '.onnx' or not args.onnx.is_file():
        parser.error('onnx must be an existing local .onnx file')
    if not args.image.is_file():
        parser.error('image must be an existing local file')
    image = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if image is None:
        parser.error('image cannot be decoded')
    rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    tensor, geometry = preprocess(rgb, 640, 640, resize_mode=args.resize_mode)
    model = YOLO(str(args.weights)).model.cpu().eval()
    torch.set_num_threads(1)
    with torch.inference_mode():
        reference = model(torch.from_numpy(tensor))
    if isinstance(reference, (tuple, list)):
        reference = reference[0]
    reference = reference.detach().cpu().numpy()
    session_options = ort.SessionOptions()
    session_options.intra_op_num_threads = 1
    session_options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(args.onnx), sess_options=session_options,
                                   providers=['CPUExecutionProvider'])
    if session.get_providers()[0] != 'CPUExecutionProvider':
        raise RuntimeError('CPU execution provider not active')
    backend = OnnxPersonDetector(session=session, class_count=80, person_class=0, confidence=.25,
                                 resize_mode=args.resize_mode)
    name = session.get_inputs()[0].name
    onnx_output = session.run(None, {name: tensor})[0]
    if reference.shape != onnx_output.shape:
        raise RuntimeError('PyTorch and ONNX tensor shapes differ')
    if not np.isfinite(reference).all() or not np.isfinite(onnx_output).all():
        raise RuntimeError('PyTorch or ONNX tensor contains nonfinite values')
    reference_boxes = decode_person(reference, geometry, class_count=80, confidence=.25)
    detections = backend.detect(rgb)
    native_comparison = None
    if args.resize_mode == 'ultralytics_linear':
        from ultralytics.data.augment import LetterBox
        native = LetterBox(new_shape=(640, 640), auto=False)(image=image)
        native_tensor = np.ascontiguousarray(native[..., ::-1].transpose(2, 0, 1)[None], dtype=np.float32) / 255.
        if not np.array_equal(tensor, native_tensor):
            raise RuntimeError('preprocessing differs from pinned Ultralytics LetterBox')
        from ultralytics.utils import ops
        native_boxes = ops.non_max_suppression(torch.from_numpy(reference.copy()),
            conf_thres=.25, iou_thres=.45, classes=[0], max_det=100, max_nms=3000)[0]
        native_boxes[:, :4] = ops.scale_boxes((640, 640), native_boxes[:, :4], rgb.shape[:2])
        native_xyxy = native_boxes[:, :4].cpu().numpy()
        native_scores = native_boxes[:, 4].cpu().numpy()
        if len(detections) != len(native_scores) or any(
                not np.allclose(d.box, box, atol=.1, rtol=0) or abs(d.confidence-float(score)) > .001
                for d, box, score in zip(detections, native_xyxy, native_scores)):
            raise RuntimeError('ONNX detections differ from pinned Ultralytics NMS/scale_boxes')
        native_comparison = 'static LetterBox tensor exact equality; native NMS/scale_boxes on PyTorch output agree within absolute tolerances'
    raw_error = float(np.max(np.abs(reference - onnx_output)))
    if raw_error > .05 or len(reference_boxes) != len(detections) or any(
        not np.allclose(a.box, b.box, rtol=0, atol=.1) or abs(a.confidence-b.confidence) > .001
        for a, b in zip(reference_boxes, detections)
    ):
        raise RuntimeError(f'PyTorch/ONNX disagreement: max raw error {raw_error}')
    for _ in range(3):
        backend.detect(rgb)
    durations = []
    for _ in range(args.runs):
        start = time.perf_counter_ns()
        backend.detect(rgb)
        durations.append((time.perf_counter_ns() - start) / 1e6)
    result = {
        'scope': 'workstation CPU single-image compatibility probe; not Nano, accuracy, or flight validation',
        'platform': platform.platform(), 'processor': platform.processor(),
        'versions': {'ultralytics': ultralytics.__version__, 'torch': torch.__version__,
                     'onnx': onnx.__version__, 'onnxruntime': ort.__version__, 'opencv': cv2.__version__},
        'weights_sha256': digest(args.weights), 'onnx_sha256': digest(args.onnx), 'image_sha256': digest(args.image),
        'image_size_wh': [int(rgb.shape[1]), int(rgb.shape[0])], 'input_shape': list(tensor.shape),
        'providers': session.get_providers(), 'intra_op_threads': 1, 'warmup_runs': 3, 'timed_runs': args.runs,
        'resize_mode': args.resize_mode, 'native_ultralytics_comparison': native_comparison,
        'max_raw_absolute_difference': raw_error,
        'detections': [{'box': d.box, 'confidence': d.confidence} for d in detections],
        'end_to_end_ms': {'p50': float(np.percentile(durations, 50)), 'p95': float(np.percentile(durations, 95))},
    }
    with args.output.open('x') as stream:
        json.dump(result, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
