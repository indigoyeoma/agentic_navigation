import threading
import time

import numpy as np
import pytest

from track_fly.detector import Detection, LatestFrameWorker


class BlockedBackend:
    def __init__(self):
        self.started = threading.Event()
        self.go = threading.Event()
        self.seen = []

    def detect(self, image):
        self.seen.append(int(image[0, 0, 0]))
        self.started.set()
        if not self.go.wait(2):
            raise RuntimeError('test timed out')
        return [Detection((0., 0., 2., 2.), .9)]


def wait_result(worker):
    deadline = time.monotonic() + 2
    while time.monotonic() < deadline:
        result = worker.take()
        if result is not None:
            return result
        time.sleep(.001)
    pytest.fail('detector did not return')


def image(value):
    return np.full((4, 4, 3), value, dtype=np.uint8)


def test_latest_frame_replaces_pending_and_snapshots_input():
    backend = BlockedBackend()
    worker = LatestFrameWorker(backend)
    try:
        worker.submit(image(1), 1)
        assert backend.started.wait(2)
        worker.submit(image(2), 2)
        last = image(3)
        assert worker.submit(last, 3) == 3
        last[:] = 99
        backend.go.set()
        deadline = time.monotonic() + 2
        while worker.stats.completed < 2 and time.monotonic() < deadline:
            time.sleep(.001)
        result = wait_result(worker)
        assert result.stamp_ns == 3 and result.sequence == 3 and result.error is None
        assert backend.seen == [1, 3]
        assert worker.take() is None
        stats = worker.stats
        assert (stats.submitted, stats.dropped_pending, stats.completed, stats.discarded_results) == (3, 1, 2, 1)
    finally:
        backend.go.set()
        assert worker.close(2)


def test_failure_is_reported_and_worker_continues():
    class Backend:
        def detect(self, frame):
            if frame[0, 0, 0] == 1:
                raise RuntimeError('inference failed')
            if frame[0, 0, 0] == 2:
                return [Detection((0., 0., 5., 2.), .9)]
            return []
    worker = LatestFrameWorker(Backend())
    try:
        for index in (1, 2):
            worker.submit(image(index), index)
            assert wait_result(worker).error is not None
        worker.submit(image(3), 3)
        result = wait_result(worker)
        assert result.detections == () and result.error is None
        assert worker.stats.failed == 2
    finally:
        assert worker.close(2)


def test_validation_and_shutdown_do_not_claim_to_interrupt_inference():
    backend = BlockedBackend()
    worker = LatestFrameWorker(backend)
    with pytest.raises(ValueError):
        worker.submit(np.zeros((4, 4), dtype=np.uint8), 1)
    worker.submit(image(1), 1)
    assert backend.started.wait(2)
    with pytest.raises(ValueError):
        worker.submit(image(2), 1)
    assert not worker.close(0)
    with pytest.raises(RuntimeError):
        worker.submit(image(2), 2)
    backend.go.set()
    assert worker.close(2)
    assert worker.take() is None


def test_unread_completed_result_is_replaced_on_next_completion():
    class Backend:
        def detect(self, frame):
            return []
    worker = LatestFrameWorker(Backend())
    try:
        worker.submit(image(1), 1)
        deadline = time.monotonic() + 2
        while worker.stats.completed == 0 and time.monotonic() < deadline:
            time.sleep(.001)
        assert worker.stats.completed == 1
        worker.submit(image(2), 2)
        while worker.stats.completed < 2 and time.monotonic() < deadline:
            time.sleep(.001)
        assert worker.stats.completed == 2
        result = wait_result(worker)
        assert result.stamp_ns == 2
        assert worker.stats.discarded_results == 1
    finally:
        assert worker.close(2)


def test_slow_backend_still_publishes_during_a_continuous_stream():
    class SlowBackend:
        def __init__(self):
            self.started = threading.Event()
            self.release = threading.Event()
            self.second_started = threading.Event()
            self.release_second = threading.Event()

        def detect(self, frame):
            self.started.set()
            if frame[0, 0, 0] == 2:
                self.second_started.set()
                if not self.release_second.wait(2):
                    raise RuntimeError('test timed out')
                return []
            if not self.release.wait(2):
                raise RuntimeError('test timed out')
            return []

    backend = SlowBackend()
    worker = LatestFrameWorker(backend)
    try:
        worker.submit(image(1), 1)
        assert backend.started.wait(2)
        worker.submit(image(2), 2)
        backend.release.set()
        assert backend.second_started.wait(2)
        assert wait_result(worker).stamp_ns == 1
    finally:
        backend.release.set()
        backend.release_second.set()
        assert worker.close(2)


def recording_backends(monkeypatch):
    """Replace both backend classes by recorders of their constructor arguments."""
    import track_fly.onnx_detector as onnx_module
    import track_fly.trt_detector as trt_module
    created = []

    def recorder(kind):
        def construct(*args, **kwargs):
            created.append((kind, args, kwargs))
            return kind
        return construct

    monkeypatch.setattr(onnx_module, 'OnnxPersonDetector', recorder('onnxruntime'))
    monkeypatch.setattr(trt_module, 'TrtPersonDetector', recorder('tensorrt'))
    return created


def test_create_backend_builds_exactly_the_requested_backend(monkeypatch, tmp_path):
    from track_fly.detector import BACKENDS, create_backend
    from track_fly.onnx_detector import DEFAULT_CPU_THREADS
    created = recording_backends(monkeypatch)
    model = tmp_path / 'person.onnx'
    common = dict(model_path=str(model), class_count=80, confidence=.4,
                  resize_mode='ultralytics_linear')
    assert BACKENDS == ('onnxruntime', 'tensorrt')

    assert create_backend(backend='onnxruntime', **common) == 'onnxruntime'
    kind, args, kwargs = created[-1]
    assert args == (str(model),) and kwargs['providers'] == ('CPUExecutionProvider',)
    assert kwargs['provider_options'] is None
    assert kwargs['intra_op_threads'] == DEFAULT_CPU_THREADS
    assert (kwargs['class_count'], kwargs['confidence'], kwargs['resize_mode'],
            kwargs['person_class'], kwargs['max_detections']) == (80, .4, 'ultralytics_linear', 0, 100)

    create_backend(backend='onnxruntime', provider='CUDAExecutionProvider', cpu_threads=2, **common)
    assert created[-1][2]['providers'] == ('CUDAExecutionProvider',)
    assert created[-1][2]['provider_options'] is None and created[-1][2]['intra_op_threads'] == 2

    # The ONNX Runtime TensorRT provider gets FP16 and an engine cache, by
    # default next to the model, so it does not rebuild for minutes per start.
    create_backend(backend='onnxruntime', provider='TensorrtExecutionProvider', **common)
    assert created[-1][2]['provider_options'] == [{
        'trt_fp16_enable': True, 'trt_engine_cache_enable': True,
        'trt_engine_cache_path': str(tmp_path)}]
    cache = tmp_path / 'cache'
    create_backend(backend='onnxruntime', provider='TensorrtExecutionProvider', precision='fp32',
                   engine_cache_dir=str(cache), **common)
    assert created[-1][2]['provider_options'] == [{
        'trt_fp16_enable': False, 'trt_engine_cache_enable': True,
        'trt_engine_cache_path': str(cache)}]

    log = []
    assert create_backend(backend='tensorrt', log=log.append, max_detections=64, **common) == 'tensorrt'
    kind, args, kwargs = created[-1]
    assert args == (str(model),)
    assert kwargs == dict(precision='fp16', engine_path=None, cache_dir=None, allow_build=True,
                          log=log.append, class_count=80, person_class=0, confidence=.4,
                          max_detections=64, resize_mode='ultralytics_linear')
    create_backend(backend='tensorrt', precision='fp32', engine_path='/e/p.engine',
                   engine_cache_dir='/e', allow_engine_build=False, **common)
    kwargs = created[-1][2]
    assert (kwargs['precision'], kwargs['engine_path'], kwargs['cache_dir'], kwargs['allow_build']) == (
        'fp32', '/e/p.engine', '/e', False)


@pytest.mark.parametrize('backend', ['', 'cuda', 'TensorRT', 'onnx', None])
def test_create_backend_rejects_unknown_backend_without_fallback(monkeypatch, backend):
    from track_fly.detector import create_backend
    created = recording_backends(monkeypatch)
    with pytest.raises(ValueError, match='onnxruntime, tensorrt'):
        create_backend(backend=backend, model_path='m.onnx', class_count=80)
    with pytest.raises(ValueError, match='model path'):
        create_backend(backend='tensorrt', model_path='', class_count=80)
    assert created == []


def test_backend_start_failure_propagates(monkeypatch):
    """A TensorRT failure must surface; it must not turn into another backend."""
    import track_fly.trt_detector as trt_module
    from track_fly.detector import create_backend
    created = recording_backends(monkeypatch)

    def broken(*args, **kwargs):
        raise RuntimeError('TensorRT could not deserialize engine')

    monkeypatch.setattr(trt_module, 'TrtPersonDetector', broken)
    with pytest.raises(RuntimeError, match='could not deserialize'):
        create_backend(backend='tensorrt', model_path='m.onnx', class_count=80)
    assert created == []
