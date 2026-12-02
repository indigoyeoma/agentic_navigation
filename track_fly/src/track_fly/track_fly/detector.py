"""Detector contract and bounded latest-frame inference worker.

Backends implement ``detect(rgb)`` and return person detections in the
original RGB pixel coordinates. They own preprocessing, decoding, NMS, and
coordinate restoration. The optional ONNX Runtime (`onnx_detector`) and native
TensorRT (`trt_detector`) backends are separate modules that share one
preprocessing/decoding implementation; `create_backend` constructs either
without a fallback between them. A selected model, model-specific consistency
tests and target-device measurements are still required.
"""
from dataclasses import dataclass
import math
import os
import threading
from typing import Protocol

import numpy as np

from .types import finite_vector, valid_ns


@dataclass(frozen=True)
class Detection:
    box: tuple[float, float, float, float]
    confidence: float
    detector_id: str = ''

    def __post_init__(self):
        if (not finite_vector(self.box, 4) or
                not self.box[0] < self.box[2] or not self.box[1] < self.box[3] or
                type(self.confidence) not in (int, float) or
                not math.isfinite(self.confidence) or not 0 <= self.confidence <= 1 or
                not isinstance(self.detector_id, str) or len(self.detector_id) > 128):
            raise ValueError('invalid detection')
        object.__setattr__(self, 'box', tuple(self.box))


class DetectorBackend(Protocol):
    def detect(self, rgb: np.ndarray) -> list[Detection]:
        """Return only people, in original pixel coordinates, for RGB uint8 HxWx3."""
        ...


BACKENDS = ('onnxruntime', 'tensorrt')


def create_backend(*, backend, model_path, class_count, person_class=0, confidence=.5,
                   resize_mode='nearest', provider='CPUExecutionProvider', precision='fp16',
                   engine_path='', engine_cache_dir='', cpu_threads=None,
                   allow_engine_build=True, max_detections=100, log=None):
    """Construct exactly the requested backend, or raise why it cannot start.

    `engine_cache_dir` defaults to the model's directory. For 'tensorrt' the
    engine is `engine_path`, or `<model stem>.<precision>.engine` in the cache
    directory; `provider` and `cpu_threads` are unused. For 'onnxruntime',
    `precision` and the cache directory configure TensorrtExecutionProvider and
    `cpu_threads` caps the CPU provider (None: the backend's default; 0: every
    core); `engine_path` is unused.
    """
    if not isinstance(model_path, (str, os.PathLike)) or not str(model_path):
        raise ValueError('detector model path required')
    common = dict(class_count=class_count, person_class=person_class, confidence=confidence,
                  max_detections=max_detections, resize_mode=resize_mode)
    if backend == 'tensorrt':
        from .trt_detector import TrtPersonDetector
        return TrtPersonDetector(str(model_path), precision=precision,
                                 engine_path=engine_path or None,
                                 cache_dir=engine_cache_dir or None,
                                 allow_build=allow_engine_build, log=log, **common)
    if backend == 'onnxruntime':
        from .onnx_detector import DEFAULT_CPU_THREADS, OnnxPersonDetector, gpu_provider_options
        options = gpu_provider_options(
            provider, precision=precision,
            cache_dir=engine_cache_dir or os.path.dirname(os.path.abspath(model_path)))
        return OnnxPersonDetector(
            str(model_path), providers=(provider,),
            provider_options=[options] if options else None,
            intra_op_threads=DEFAULT_CPU_THREADS if cpu_threads is None else cpu_threads,
            **common)
    raise ValueError(f'detector backend must be one of {", ".join(BACKENDS)}')


@dataclass(frozen=True)
class DetectionResult:
    sequence: int
    stamp_ns: int
    detections: tuple[Detection, ...]
    error: str | None = None


@dataclass(frozen=True)
class WorkerStats:
    submitted: int
    dropped_pending: int
    completed: int
    failed: int
    discarded_results: int


class LatestFrameWorker:
    """One in-flight frame, one replaceable pending frame and one result.

    The latest completed result is returned at most once by `take`. Its source
    timestamp must be checked for freshness by the consumer. RGB is snapshotted once
    to prevent reused camera buffers from changing during inference. `close`
    requests stop and reports whether the backend call has actually returned;
    Python cannot safely interrupt a hung native inference call.
    """
    def __init__(self, backend: DetectorBackend):
        if not callable(getattr(backend, 'detect', None)):
            raise ValueError('detector backend must provide detect')
        self._backend = backend
        self._cv = threading.Condition()
        self._pending = self._result = None
        self._closed = False
        self._seq = self._last_stamp = 0
        self._submitted = self._dropped = self._completed = self._failed = self._discarded = 0
        self._thread = threading.Thread(target=self._run, name='detector-worker', daemon=True)
        self._thread.start()

    def submit(self, rgb, stamp_ns):
        if (not isinstance(rgb, np.ndarray) or rgb.dtype != np.uint8 or rgb.ndim != 3 or
                rgb.shape[2] != 3 or not 0 < rgb.shape[0] <= 8192 or not 0 < rgb.shape[1] <= 8192 or
                not valid_ns(stamp_ns)):
            raise ValueError('expected RGB uint8 HxWx3 and positive timestamp')
        with self._cv:
            if self._closed:
                raise RuntimeError('detector worker is closed')
            if stamp_ns <= self._last_stamp:
                raise ValueError('detector frame timestamp is replayed or out of order')
            # Copy under the lock to preserve submission order for multiple callers.
            frame = np.array(rgb, copy=True, order='C')
            frame.setflags(write=False)
            self._seq += 1
            self._last_stamp = stamp_ns
            self._submitted += 1
            if self._pending is not None:
                self._dropped += 1
            self._pending = (self._seq, stamp_ns, frame)
            self._cv.notify()
            return self._seq

    def take(self):
        with self._cv:
            result, self._result = self._result, None
            return result

    @property
    def stats(self):
        with self._cv:
            return WorkerStats(self._submitted, self._dropped, self._completed,
                               self._failed, self._discarded)

    def close(self, timeout=None):
        if timeout is not None and (type(timeout) not in (int, float) or
                                    not math.isfinite(timeout) or timeout < 0):
            raise ValueError('invalid shutdown timeout')
        with self._cv:
            self._closed = True
            if self._pending is not None:
                self._dropped += 1
                self._pending = None
            self._result = None
            self._cv.notify_all()
        self._thread.join(timeout)
        return not self._thread.is_alive()

    def _run(self):
        while True:
            with self._cv:
                while self._pending is None and not self._closed:
                    self._cv.wait()
                if self._closed:
                    return
                seq, stamp_ns, frame = self._pending
                self._pending = None
            error = None
            try:
                output = self._backend.detect(frame)
                if not isinstance(output, (list, tuple)) or len(output) > 256:
                    raise ValueError('backend must return a bounded list of detections')
                detections = tuple(output)
                if any(
                    not isinstance(d, Detection) or not
                    (0 <= d.box[0] < d.box[2] <= frame.shape[1] and
                     0 <= d.box[1] < d.box[3] <= frame.shape[0]) for d in detections
                ):
                    raise ValueError('backend returned invalid or out-of-bounds detections')
            except Exception as exc:
                detections = ()
                error = f'{type(exc).__name__}: {exc}'
            with self._cv:
                self._completed += 1
                self._failed += int(error is not None)
                if self._closed:
                    self._discarded += 1
                else:
                    if self._result is not None:
                        self._discarded += 1
                    self._result = DetectionResult(seq, stamp_ns, detections, error)
