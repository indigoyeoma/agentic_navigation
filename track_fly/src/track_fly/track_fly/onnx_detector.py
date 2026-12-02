"""Optional ONNX Runtime detector for one explicit decoded-output contract.

Input: single float32 NCHW tensor [1,3,H,W], RGB divided by 255, resized
with configurable letterboxing and padding value 114. The default is the legacy
nearest-neighbour mode; `ultralytics_linear` uses OpenCV INTER_LINEAR and
static LetterBox/scale_boxes conventions. Output: one float32
[1,4+C,N] tensor, with cx,cy,w,h in input-image pixels and C class probabilities
in [0,1], no objectness term, no embedded NMS. This is one possible decoded
YOLOv8-style export, not a claim about arbitrary ONNX models. Model export and
training must use equivalent preprocessing/decoding and be verified separately.
The selected person class is configurable. A missing or malformed runtime,
model, tensor or score fails explicitly, rather than inventing detections.

`preprocess` and `decode_person` are the single host-side implementation for
every inference backend (ONNX Runtime here, TensorRT in `trt_detector`), via
`PersonDetectorPipeline`. Scores may leave [0,1] by float32 rounding only
(`SCORE_TOLERANCE`): the aarch64 ONNX Runtime CPU sigmoid returns -2**-23 for
strongly negative logits. Anything further out is still rejected.
"""
from dataclasses import dataclass
import math
import os
import threading
import time

import numpy as np

from .detector import Detection

try:  # optional: only `ultralytics_linear` needs OpenCV; the rest is faster with it
    import cv2
except ImportError:
    cv2 = None

RESIZE_MODES = ('nearest', 'ultralytics_linear')
# Rounding slack for "probabilities in [0,1]"; not a tolerance for logits.
SCORE_TOLERANCE = 1e-6
# ONNX Runtime's CPU provider otherwise takes every core, starving the rest of
# the stack and itself: on the 12-core Orin (1.5 GHz cap, other nodes running)
# YOLOv8n took 146 ms with 4 threads, 209 ms with 6 and 244 ms with all cores.
DEFAULT_CPU_THREADS = 4
# Exactly float32(v)/float32(255) for every uint8 v, as the original division.
_UNIT_SCALE = np.arange(256, dtype=np.float32) / np.float32(255.)


@dataclass(frozen=True)
class Letterbox:
    width: int
    height: int
    scale_x: float
    scale_y: float
    left: int
    top: int


def preprocess(rgb, width, height, *, resize_mode='nearest', out=None):
    """Letterbox to a float32 [1,3,height,width] tensor and its geometry.

    `out` is an optional preallocated C-contiguous float32 tensor of exactly
    that shape (for example a page-locked TensorRT input buffer); it is
    overwritten and returned. Values are identical with and without it.
    """
    if (not isinstance(rgb, np.ndarray) or rgb.ndim != 3 or rgb.shape[2] != 3 or
            rgb.dtype != np.uint8 or min(rgb.shape[:2]) <= 0 or
            type(width) is not int or type(height) is not int or
            not 1 <= width <= 4096 or not 1 <= height <= 4096):
        raise ValueError('expected RGB uint8 image and positive bounded input size')
    if out is not None and (
            not isinstance(out, np.ndarray) or out.dtype != np.float32 or
            out.shape != (1, 3, height, width) or not out.flags.c_contiguous or
            not out.flags.writeable):
        raise ValueError('output buffer must be writable C-contiguous float32 [1,3,H,W]')
    src_h, src_w = rgb.shape[:2]
    scale = min(width/src_w, height/src_h)
    dst_w = max(1, min(width, round(src_w*scale)))
    dst_h = max(1, min(height, round(src_h*scale)))
    left, top = (width-dst_w)//2, (height-dst_h)//2
    if resize_mode == 'nearest':
        if (dst_w, dst_h) == (src_w, src_h):
            resized = rgb  # the index maps below are the identity
        else:
            xi = np.minimum((np.arange(dst_w)*src_w//dst_w), src_w-1)
            yi = np.minimum((np.arange(dst_h)*src_h//dst_h), src_h-1)
            # Same pixels as rgb[yi[:, None], xi], several times faster.
            resized = rgb.take(yi, axis=0).take(xi, axis=1)
        scale_x, scale_y = dst_w/src_w, dst_h/src_h
    elif resize_mode == 'ultralytics_linear':
        # Match a static square Ultralytics LetterBox(auto=False, scaleup=True)
        # and scale_boxes' single continuous gain for coordinate restoration.
        if cv2 is None:
            raise RuntimeError('install OpenCV (cv2) to use ultralytics_linear resizing')
        resized = cv2.resize(rgb, (dst_w, dst_h), interpolation=cv2.INTER_LINEAR)
        scale_x = scale_y = scale
    else:
        raise ValueError('unsupported detector resize mode')
    # Planar uint8 first, then one pass to float32: no HWC float intermediate.
    planes = np.full((3, height, width), 114, dtype=np.uint8)
    planes[:, top:top+dst_h, left:left+dst_w] = resized.transpose(2, 0, 1)
    if out is None:
        out = np.empty((1, 3, height, width), dtype=np.float32)
    if cv2 is not None:
        target = out.reshape(3*height, width)
        scaled = cv2.LUT(planes.reshape(3*height, width), _UNIT_SCALE, dst=target)
        if not np.shares_memory(scaled, target):  # OpenCV declined the buffer
            target[...] = scaled
    else:
        np.divide(planes, np.float32(255.), out=out[0], dtype=np.float32)
    return out, Letterbox(src_w, src_h, scale_x, scale_y, left, top)


def _score_range(scores):
    """(min, max) over every score, or NaNs if any score is not finite."""
    scores = np.ascontiguousarray(scores)
    flat = scores.reshape(-1)
    # A NaN or infinity anywhere makes the sum of squares non-finite. numpy 1.22
    # min/max are scalar loops on aarch64 (~1 ms each for 80x8400), so prove
    # finiteness with one BLAS pass and let OpenCV find the extrema; its
    # comparisons are exact on finite data.
    if not math.isfinite(float(np.dot(flat, flat))):
        return math.nan, math.nan
    if cv2 is not None:
        low, high, _, _ = cv2.minMaxLoc(scores if scores.ndim == 2 else flat)
        return low, high
    return float(flat.min()), float(flat.max())


def decode_person(output, geometry, *, class_count, person_class=0, confidence=.5,
                  iou_threshold=.45, max_detections=100, max_candidates=3000):
    if (not isinstance(geometry, Letterbox) or
            type(geometry.width) is not int or geometry.width <= 0 or
            type(geometry.height) is not int or geometry.height <= 0 or
            any(type(x) not in (int, float) or not math.isfinite(x) or x <= 0
                for x in (geometry.scale_x, geometry.scale_y)) or
            any(type(x) is not int or x < 0 for x in (geometry.left, geometry.top)) or
            not isinstance(output, np.ndarray) or
            output.dtype != np.float32 or output.ndim != 3 or output.shape[0] != 1 or
            type(class_count) is not int or not 1 <= class_count <= 1000 or
            output.shape[1] != 4+class_count or output.shape[2] > 100_000 or
            type(person_class) is not int or not 0 <= person_class < class_count or
            any(type(x) not in (int, float) or not math.isfinite(x) or not 0 <= x <= 1
                for x in (confidence, iou_threshold)) or
            type(max_detections) is not int or not 1 <= max_detections <= 256 or
            type(max_candidates) is not int or not max_detections <= max_candidates <= 100_000):
        raise ValueError('invalid decoded detector tensor or configuration')
    channels = output[0]  # [4+C, N]; rows are contiguous in the exported layout
    geometry_rows, scores = channels[:4], channels[4:]
    if not np.isfinite(geometry_rows).all():
        raise ValueError('invalid decoded detector tensor or configuration')
    if scores.size:
        # Every score of every class is still validated, NaN included.
        low, high = _score_range(scores)
        if not (low >= -SCORE_TOLERANCE and high <= 1 + SCORE_TOLERANCE):
            raise ValueError('expected decoded class probabilities in [0,1]')
    # Candidates are filtered on the person score first; only those few anchors
    # get the all-class comparison. Multi-class winners are then filtered to
    # the person class (first index wins ties, as argmax over all anchors did).
    # This avoids labeling a higher-scoring non-person class as a person.
    person = scores[person_class]
    selected = np.flatnonzero(person >= confidence)
    if selected.size:
        selected = selected[np.argmax(scores[:, selected], axis=0) == person_class]
    selected = selected[np.argsort(-person[selected], kind='stable')][:max_candidates]
    boxes = []
    for idx in selected:
        cx, cy, w, h = map(float, geometry_rows[:, idx])
        if w <= 0 or h <= 0:
            continue
        x1 = max(0., min(geometry.width, (cx-w/2-geometry.left)/geometry.scale_x))
        y1 = max(0., min(geometry.height, (cy-h/2-geometry.top)/geometry.scale_y))
        x2 = max(0., min(geometry.width, (cx+w/2-geometry.left)/geometry.scale_x))
        y2 = max(0., min(geometry.height, (cy+h/2-geometry.top)/geometry.scale_y))
        if x1 >= x2 or y1 >= y2:
            continue
        area = (x2-x1)*(y2-y1)
        duplicate = False
        for other, other_area in boxes:
            overlap = max(0., min(x2, other.box[2])-max(x1, other.box[0])) * max(0., min(y2, other.box[3])-max(y1, other.box[1]))
            if overlap/(area+other_area-overlap) > iou_threshold:
                duplicate = True
                break
        if not duplicate:
            score = min(1., max(0., float(person[idx])))
            boxes.append((Detection((x1, y1, x2, y2), score), area))
            if len(boxes) == max_detections:
                break
    return [item[0] for item in boxes]


class PersonDetectorPipeline:
    """`detect(rgb)` shared by all backends: preprocess, `_infer`, decode.

    A subclass calls `_configure` once and implements `_infer(tensor)`, which
    returns the decoded float32 [1,4+C,N] tensor. Calls are serialized because
    the input tensor is reused; `last_stage_ms` holds the most recent call's
    preprocess/inference/decode times for benchmarking.
    """
    def _configure(self, width, height, *, class_count, person_class, confidence,
                   iou_threshold, max_detections, resize_mode):
        if resize_mode not in RESIZE_MODES:
            raise ValueError('unsupported detector resize mode')
        if type(class_count) is not int or not 1 <= class_count <= 1000:
            raise ValueError('invalid class count')
        if any(type(x) is not int or not 1 <= x <= 4096 for x in (width, height)):
            raise ValueError('expected one static float32 [1,3,H,W] input and one output')
        self._width, self._height, self._resize_mode = width, height, resize_mode
        self._options = dict(class_count=class_count, person_class=person_class,
                             confidence=confidence, iou_threshold=iou_threshold,
                             max_detections=max_detections)
        # Validate configuration without running inference.
        decode_person(np.empty((1, 4+class_count, 0), dtype=np.float32),
                      Letterbox(1, 1, 1., 1., 0, 0), **self._options)
        self._detect_lock = threading.Lock()
        self._tensor = None
        self.last_stage_ms = None

    def _input_tensor(self):
        if self._tensor is None:
            self._tensor = np.empty((1, 3, self._height, self._width), dtype=np.float32)
        return self._tensor

    def _infer(self, tensor):
        raise NotImplementedError

    def detect(self, rgb):
        with self._detect_lock:
            start = time.perf_counter_ns()
            tensor, geometry = preprocess(rgb, self._width, self._height,
                                          resize_mode=self._resize_mode,
                                          out=self._input_tensor())
            preprocessed = time.perf_counter_ns()
            output = self._infer(tensor)
            inferred = time.perf_counter_ns()
            detections = decode_person(output, geometry, **self._options)
            decoded = time.perf_counter_ns()
            self.last_stage_ms = {'preprocess': (preprocessed-start)/1e6,
                                  'inference': (inferred-preprocessed)/1e6,
                                  'decode': (decoded-inferred)/1e6,
                                  'end_to_end': (decoded-start)/1e6}
            return detections

    def close(self, timeout=None):
        """Release backend resources; True when nothing is left running."""
        return True


def gpu_provider_options(provider, *, precision='fp16', cache_dir=None):
    """Provider options for the ONNX Runtime GPU providers.

    The TensorRT provider gets FP16 (unless `precision` is 'fp32') and an
    on-disk engine cache, without which it rebuilds its engine for minutes on
    every start. Other providers need no options.
    """
    if precision not in ('fp16', 'fp32'):
        raise ValueError('precision must be fp16 or fp32')
    if provider != 'TensorrtExecutionProvider':
        return {}
    if not isinstance(cache_dir, (str, os.PathLike)) or not str(cache_dir):
        raise ValueError('TensorrtExecutionProvider needs an engine cache directory')
    os.makedirs(cache_dir, exist_ok=True)
    return {'trt_fp16_enable': precision == 'fp16', 'trt_engine_cache_enable': True,
            'trt_engine_cache_path': str(cache_dir)}


class OnnxPersonDetector(PersonDetectorPipeline):
    """Synchronous backend suitable for LatestFrameWorker, with static shapes.

    `provider_options` is ONNX Runtime's list of option dicts, one per entry of
    `providers` (see `gpu_provider_options`). `intra_op_threads` caps the CPU
    provider's thread pool (0 leaves ONNX Runtime's all-cores default); a
    caller-supplied `session_options` is used unmodified instead. A requested
    provider that ONNX Runtime cannot start raises; it never falls back.
    """
    def __init__(self, model_path=None, *, class_count, person_class=0,
                 confidence=.5, iou_threshold=.45, max_detections=100,
                 providers=('CPUExecutionProvider',), session=None, resize_mode='nearest',
                 provider_options=None, intra_op_threads=DEFAULT_CPU_THREADS,
                 session_options=None):
        if resize_mode not in RESIZE_MODES:
            raise ValueError('unsupported detector resize mode')
        if session is None:
            if not isinstance(model_path, (str, bytes)) or not model_path:
                raise ValueError('ONNX model path required')
            try:
                import onnxruntime as ort
            except ImportError as exc:
                raise RuntimeError('install onnxruntime to use this backend') from exc
            if not providers or not all(isinstance(p, str) and p for p in providers):
                raise ValueError('explicit ONNX Runtime provider list required')
            providers = list(providers)
            if provider_options is not None and (
                    not isinstance(provider_options, (list, tuple)) or
                    len(provider_options) != len(providers) or
                    not all(isinstance(item, dict) for item in provider_options)):
                raise ValueError('provider options must be one dict per provider')
            if session_options is None:
                if type(intra_op_threads) is not int or not 0 <= intra_op_threads <= 256:
                    raise ValueError('invalid ONNX Runtime CPU thread count')
                session_options = ort.SessionOptions()
                session_options.intra_op_num_threads = intra_op_threads
            session = ort.InferenceSession(
                model_path, sess_options=session_options, providers=providers,
                provider_options=None if provider_options is None else list(provider_options))
            active = session.get_providers()
            missing = [provider for provider in providers if provider not in active]
            if missing:
                raise RuntimeError('requested ONNX Runtime provider unavailable: '
                                   f'{", ".join(missing)} (session has {", ".join(active)})')
        if type(class_count) is not int or not 1 <= class_count <= 1000:
            raise ValueError('invalid class count')
        inputs, outputs = session.get_inputs(), session.get_outputs()
        if (len(inputs) != 1 or len(outputs) != 1 or inputs[0].type != 'tensor(float)' or
                len(inputs[0].shape) != 4 or inputs[0].shape[:2] != [1, 3] or
                any(type(x) is not int or not 1 <= x <= 4096 for x in inputs[0].shape[2:])):
            raise ValueError('expected one static float32 [1,3,H,W] input and one output')
        self._session, self._input, self._output = session, inputs[0].name, outputs[0].name
        height, width = inputs[0].shape[2:]
        self._configure(width, height, class_count=class_count, person_class=person_class,
                        confidence=confidence, iou_threshold=iou_threshold,
                        max_detections=max_detections, resize_mode=resize_mode)

    def _infer(self, tensor):
        outputs = self._session.run([self._output], {self._input: tensor})
        if not isinstance(outputs, (list, tuple)) or len(outputs) != 1:
            raise ValueError('ONNX runtime did not return exactly one output tensor')
        return outputs[0]
