"""TensorRT backend: engine cache, CUDA context discipline and detection parity.

Everything except the last section runs without a GPU, against a fake engine
runner or fake `tensorrt` / `pycuda.driver` modules. The GPU section needs
tensorrt, pycuda and the model named by TRACK_FLY_TEST_MODEL (default
~/track_fly_ws/models/yolov8n.onnx) and is skipped otherwise; on its first
run it builds the cached engine next to the model, which takes minutes.
"""
import gc
import json
import os
from pathlib import Path
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest

from track_fly import trt_detector
from track_fly.detector import LatestFrameWorker
from track_fly.onnx_detector import OnnxPersonDetector, preprocess
from track_fly.trt_detector import (CudaEngineRunner, TrtPersonDetector, cache_mismatch,
                                    default_engine_path, ensure_engine, sidecar_path)


# --------------------------------------------------------------------------
# Engine cache


class FakeBuilder:
    def __init__(self, payload=b'engine-bytes', error=None, version=None):
        self.calls, self.payload, self.error, self.version = [], payload, error, version

    def __call__(self, model_path, engine_path, *, precision):
        self.calls.append((Path(model_path), Path(engine_path), precision))
        if self.error:
            Path(engine_path).write_bytes(b'partial')
            raise self.error
        Path(engine_path).write_bytes(self.payload + precision.encode())
        return {'input_name': 'images', 'input_shape': [1, 3, 8, 8],
                'output_name': 'output0', 'output_shape': [1, 5, 4],
                'tensorrt_version': self.version}


@pytest.fixture
def model(tmp_path):
    path = tmp_path / 'models' / 'person.onnx'
    path.parent.mkdir()
    path.write_bytes(b'onnx model v1')
    return path


def ensure(model, builder, log=None, **options):
    options.setdefault('trt_version', '10.3.0')
    return ensure_engine(model, builder=builder, log=(log.append if log is not None else None),
                         **options)


def test_first_start_builds_next_to_the_model_and_says_it_takes_minutes(model):
    builder, log = FakeBuilder(), []
    engine, info, built = ensure(model, builder, log)
    assert built and engine == model.parent / 'person.fp16.engine'
    assert engine == default_engine_path(model, 'fp16')
    assert engine.read_bytes() == b'engine-bytesfp16'
    assert json.loads(sidecar_path(engine).read_text()) == info
    assert info['schema'] == 'track_fly.trt_engine.v1'
    assert info['model_sha256'] == trt_detector.file_sha256(model)
    assert info['engine_sha256'] == trt_detector.file_sha256(engine)
    assert (info['input_shape'], info['precision'], info['tensorrt_version']) == (
        [1, 3, 8, 8], 'fp16', '10.3.0')
    assert info['build_seconds'] >= 0 and info['built_utc']
    assert any('SEVERAL MINUTES' in line and str(engine) in line for line in log)
    # The builder wrote a temporary file in the same directory; none is left.
    assert builder.calls[0][1].parent == engine.parent and builder.calls[0][1] != engine
    assert sorted(p.name for p in model.parent.iterdir()) == [
        'person.fp16.engine', 'person.fp16.engine.json', 'person.fp16.engine.lock', 'person.onnx']


def test_matching_cache_is_never_rebuilt(model):
    builder, log = FakeBuilder(), []
    first = ensure(model, builder)
    stamp = first[0].stat().st_mtime_ns
    for _ in range(3):
        engine, info, built = ensure(model, builder, log)
        assert not built and info == first[1]
    assert len(builder.calls) == 1 and engine.stat().st_mtime_ns == stamp
    assert all('Using cached' in line for line in log) and len(log) == 3
    # Also when building is forbidden.
    assert ensure(model, builder, allow_build=False)[2] is False


@pytest.mark.parametrize('change,reason', [
    ('model', 'different model'), ('version', 'different TensorRT version'),
    ('precision', 'different precision'), ('engine', 'does not match its metadata'),
    ('sidecar_missing', 'no metadata sidecar'), ('sidecar_garbage', 'unreadable metadata'),
    ('sidecar_schema', 'unknown schema'), ('engine_missing', 'no cached engine')])
def test_stale_cache_is_detected_explained_and_rebuilt(model, change, reason):
    builder, log = FakeBuilder(), []
    engine, info, _ = ensure(model, builder)
    options = dict(engine_path=engine)
    if change == 'model':
        model.write_bytes(b'onnx model v2')
    elif change == 'version':
        options['trt_version'] = '10.4.0'
    elif change == 'precision':
        options['precision'] = 'fp32'  # same explicit file, other precision
    elif change == 'engine':
        engine.write_bytes(b'engine-bytesfp1X')  # same size, other content
    elif change == 'sidecar_missing':
        sidecar_path(engine).unlink()
    elif change == 'sidecar_garbage':
        sidecar_path(engine).write_text('{not json')
    elif change == 'sidecar_schema':
        sidecar_path(engine).write_text(json.dumps(dict(info, schema='other')))
    else:
        engine.unlink()
    expected = dict(model_sha256=trt_detector.file_sha256(model),
                    precision=options.get('precision', 'fp16'),
                    trt_version=options.get('trt_version', '10.3.0'))
    assert reason in cache_mismatch(engine, **expected)
    with pytest.raises(RuntimeError, match='building is disabled') as refused:
        ensure(model, builder, allow_build=False, **options)
    assert reason in str(refused.value) and len(builder.calls) == 1
    rebuilt_engine, rebuilt, built = ensure(model, builder, log, **options)
    assert built and len(builder.calls) == 2 and rebuilt_engine == engine
    assert any(reason in line for line in log)
    assert cache_mismatch(engine, **expected) is None
    assert ensure(model, builder, **options)[2] is False


def test_precisions_have_separate_default_engines_and_cache_dir_is_honoured(model, tmp_path):
    builder = FakeBuilder()
    fp16 = ensure(model, builder)[0]
    fp32 = ensure(model, builder, precision='fp32')[0]
    assert (fp16.name, fp32.name) == ('person.fp16.engine', 'person.fp32.engine')
    cache = tmp_path / 'cache' / 'nested'
    elsewhere = ensure(model, builder, cache_dir=cache)[0]
    assert elsewhere == cache / 'person.fp16.engine' and elsewhere.is_file()
    assert len(builder.calls) == 3
    assert ensure(model, builder)[2] is False and ensure(model, builder, precision='fp32')[2] is False


def test_failed_build_is_loud_and_leaves_the_previous_cache_untouched(model):
    engine, info, _ = ensure(model, FakeBuilder())
    before = engine.read_bytes()
    model.write_bytes(b'onnx model v2')
    failing = FakeBuilder(error=RuntimeError('out of GPU memory'))
    with pytest.raises(RuntimeError, match='out of GPU memory'):
        ensure(model, failing)
    assert engine.read_bytes() == before
    assert json.loads(sidecar_path(engine).read_text()) == info
    assert not list(model.parent.glob('*.tmp.*'))
    # A builder that returns without writing an engine is a failure too.
    with pytest.raises(RuntimeError, match='no engine file'):
        ensure(model, lambda model_path, engine_path, *, precision: {})
    with pytest.raises(RuntimeError, match='10.2.0'):
        ensure(model, FakeBuilder(version='10.2.0'))
    assert engine.read_bytes() == before


def test_debris_of_a_killed_build_is_removed_by_the_next_build(model):
    debris = [model.parent / 'person.fp16.engine.tmp.4242',
              model.parent / 'person.fp16.engine.tmp.4242.build.json']
    for path in debris:
        path.write_bytes(b'half an engine')
    unrelated = model.parent / 'person.fp32.engine.tmp.1'
    unrelated.write_bytes(b'someone else')
    engine, _, built = ensure(model, FakeBuilder())
    assert built and not any(path.exists() for path in debris) and unrelated.exists()
    assert engine.read_bytes() == b'engine-bytesfp16'


def test_lock_file_left_by_a_dead_builder_blocks_nothing(model):
    """After a kill or reboot only the empty .lock file remains; nobody holds it."""
    lock = model.parent / 'person.fp16.engine.lock'
    lock.write_bytes(b'')
    builder, log = FakeBuilder(), []
    done = in_thread(lambda: ensure(model, builder, log))
    assert done[2] is True and not any('waiting' in line for line in log)
    # A matching cache is used without touching the lock at all.
    os.chmod(lock, 0)
    try:
        assert ensure(model, builder)[2] is False
    finally:
        os.chmod(lock, 0o644)


def test_concurrent_start_waits_for_the_live_builder_and_reuses_its_engine(model):
    import fcntl
    engine = default_engine_path(model, 'fp16')
    other, log, finished = FakeBuilder(), [], threading.Event()
    result = []
    with open(str(engine) + '.lock', 'a') as held:       # "another process" is building
        fcntl.flock(held, fcntl.LOCK_EX)

        def start():
            result.append(ensure(model, other, log))
            finished.set()

        thread = threading.Thread(target=start)
        thread.start()
        deadline = time.monotonic() + 5
        while not any('waiting' in line for line in log) and time.monotonic() < deadline:
            time.sleep(.005)
        assert any('Another process is building' in line for line in log)
        assert not finished.is_set() and not other.calls
        # The lock holder finishes its build; a different fd, so use an explicit path.
        tmp = engine.with_name('by-other-process.engine')
        ensure(model, FakeBuilder(), engine_path=tmp)
        os.replace(tmp, engine)
        os.replace(sidecar_path(tmp), sidecar_path(engine))
        fcntl.flock(held, fcntl.LOCK_UN)
    thread.join(5)
    assert finished.is_set() and result[0][2] is False and not other.calls
    assert any('built by another process' in line for line in log)


def test_force_rebuilds_and_bad_arguments_are_rejected(model, tmp_path):
    builder = FakeBuilder()
    ensure(model, builder)
    assert ensure(model, builder, force=True)[2] is True and len(builder.calls) == 2
    with pytest.raises(FileNotFoundError, match='missing.onnx'):
        ensure(tmp_path / 'missing.onnx', builder)
    with pytest.raises(ValueError, match='precision'):
        ensure(model, builder, precision='int8')
    with pytest.raises(ValueError, match='model path'):
        ensure('', builder)


def test_isolated_builder_reports_the_child_failure(model):
    """A real child process: no TensorRT, no GPU or an unparsable model all fail loudly."""
    target = model.parent / 'out.engine'
    with pytest.raises(RuntimeError, match='TensorRT engine build failed'):
        trt_detector.build_engine_isolated(model, target, precision='fp16')
    assert not target.exists() and not list(model.parent.glob('*.build.json'))


# --------------------------------------------------------------------------
# Detector pipeline on a fake engine


class FakeRunner:
    """Stands in for CudaEngineRunner: an 8x8 one-class engine with fixed output."""
    def __init__(self, output=None, classes=1):
        self.input_shape, self.output_shape = (1, 3, 8, 8), (1, 4+classes, 1)
        self.lock = threading.RLock()
        self._buffer = np.full(self.input_shape, -1, dtype=np.float32)
        self.output = (np.array([[[4], [4], [2], [2], [.75]]], dtype=np.float32)
                       if output is None else output)
        self.seen, self.threads, self.closed = [], [], 0

    @property
    def input_buffer(self):
        return None if self.closed else self._buffer

    def infer(self):
        if self.closed:
            raise RuntimeError('TensorRT detector is closed')
        self.seen.append(self._buffer.copy())
        self.threads.append(threading.get_ident())
        return self.output

    def close(self, timeout=None):
        if not self.lock.acquire(timeout=-1 if timeout is None else timeout):
            return False
        self.closed += 1
        self.lock.release()
        return True


class OnnxSession:
    def __init__(self, output):
        self.output = output

    def get_inputs(self):
        return [SimpleNamespace(name='images', type='tensor(float)', shape=[1, 3, 8, 8])]

    def get_outputs(self):
        return [SimpleNamespace(name='output')]

    def run(self, outputs, inputs):
        return [self.output]


@pytest.mark.parametrize('mode', ['nearest', 'ultralytics_linear'])
def test_same_detections_as_the_onnx_backend_and_input_goes_through_the_engine_buffer(mode):
    if mode == 'ultralytics_linear':
        pytest.importorskip('cv2')
    output = np.array([[[4, 4, 2], [4, 4, 6], [2, 2, 3], [2, 3, 3], [.75, .6, .9], [.1, .7, .2]]],
                      dtype=np.float32)
    runner = FakeRunner(output, classes=2)
    options = dict(class_count=2, confidence=.3, resize_mode=mode)
    backend = TrtPersonDetector(runner=runner, **options)
    reference = OnnxPersonDetector(session=OnnxSession(output), **options)
    image = np.random.default_rng(1).integers(0, 256, (6, 8, 3), dtype=np.uint8)
    detections = backend.detect(image)
    assert detections == reference.detect(image) and len(detections) == 2
    # Construction ran one all-zero warm-up frame; then the real frame.
    assert len(runner.seen) == 2 and not runner.seen[0].any()
    assert np.array_equal(runner.seen[1], preprocess(image, 8, 8, resize_mode=mode)[0])
    assert set(backend.last_stage_ms) == {'preprocess', 'inference', 'decode', 'end_to_end'}


def test_runs_in_the_latest_frame_worker_thread_and_closes():
    runner = FakeRunner()
    backend = TrtPersonDetector(runner=runner, class_count=1)
    worker = LatestFrameWorker(backend)
    try:
        worker.submit(np.zeros((8, 8, 3), dtype=np.uint8), 1)
        deadline = time.monotonic() + 2
        result = None
        while result is None and time.monotonic() < deadline:
            result = worker.take()
            time.sleep(.001)
        assert result is not None and result.error is None
        assert result.detections[0].box == pytest.approx((3., 3., 5., 5.))
        assert runner.threads[-1] != threading.get_ident()
    finally:
        assert worker.close(2)
    assert backend.close(timeout=1.) is True and runner.closed == 1
    with pytest.raises(RuntimeError, match='closed'):
        backend.detect(np.zeros((8, 8, 3), dtype=np.uint8))


def test_close_waits_for_a_detection_in_progress():
    runner = FakeRunner()
    backend = TrtPersonDetector(runner=runner, class_count=1)
    entered, leave = threading.Event(), threading.Event()
    original = runner.infer

    def slow_infer():
        entered.set()
        assert leave.wait(2)
        return original()

    runner.infer = slow_infer
    thread = threading.Thread(target=backend.detect, args=(np.zeros((8, 8, 3), np.uint8),))
    thread.start()
    assert entered.wait(2)
    assert backend.close(timeout=.05) is False and runner.closed == 0
    leave.set()
    thread.join(2)
    assert backend.close(timeout=1.) is True and runner.closed == 1


def test_engine_that_does_not_fit_the_configuration_fails_and_is_released():
    for options, message in ((dict(class_count=80), r'not \[1,4\+80,N\]'),
                             (dict(class_count=1, resize_mode='cubic'), 'resize mode'),
                             (dict(class_count=1, confidence=2.), 'invalid decoded')):
        runner = FakeRunner()
        with pytest.raises(ValueError, match=message):
            TrtPersonDetector(runner=runner, **options)
        assert runner.closed == (0 if 'resize' in message else 1)
    # An engine whose output violates the decoder contract fails at start-up.
    runner = FakeRunner(np.array([[[4], [4], [2], [2], [7.5]]], dtype=np.float32))
    with pytest.raises(ValueError, match='probabilities'):
        TrtPersonDetector(runner=runner, class_count=1)
    assert runner.closed == 1


def test_missing_model_or_runtime_is_an_error_not_a_fallback(tmp_path, monkeypatch):
    with pytest.raises(FileNotFoundError):
        TrtPersonDetector(str(tmp_path / 'absent.onnx'), class_count=80)
    with pytest.raises(ValueError, match='model path'):
        TrtPersonDetector(class_count=80)
    model = tmp_path / 'm.onnx'
    model.write_bytes(b'x')
    monkeypatch.setitem(sys.modules, 'tensorrt', None)  # import tensorrt -> ImportError
    with pytest.raises(RuntimeError, match='tensorrt Python package'):
        TrtPersonDetector(str(model), class_count=80)


# --------------------------------------------------------------------------
# CUDA context ownership, against fake tensorrt / pycuda.driver modules


class FakeGpu:
    """Records what a real driver would enforce: per-thread context stacks."""
    def __init__(self):
        gpu = self
        self.stacks = {}          # thread id -> stack of contexts current there
        self.events = []
        self.live_allocations = set()
        self.contexts = []

        def stack():
            return gpu.stacks.setdefault(threading.get_ident(), [])

        def require_current(what):
            assert stack() and not stack()[-1].destroyed, f'{what} without a current context'

        class Context:
            destroyed = False

            def push(self):
                assert not self.destroyed, 'push of a destroyed context'
                assert all(self not in s for s in gpu.stacks.values()), 'context current elsewhere'
                stack().append(self)

            @staticmethod
            def pop():
                assert stack(), 'pop without a current context'
                stack().pop()

            def detach(self):
                assert stack() and stack()[-1] is self, 'detach while not current'
                assert not gpu.live_allocations, 'context destroyed before its allocations'
                stack().pop()
                self.destroyed = True
                gpu.events.append('detach')

        class Device:
            def __init__(self, index):
                self.index = index

            def make_context(self):
                context = Context()
                gpu.contexts.append(context)
                context.push()
                return context

        class Allocation(bytearray):
            def free(self):
                require_current('free')
                gpu.live_allocations.remove(id(self))

            def __int__(self):
                return id(self)

        def allocate(size):
            require_current('allocation')
            allocation = Allocation(size)
            gpu.live_allocations.add(id(allocation))
            return allocation

        def pagelocked_empty(shape, dtype):
            return np.ndarray(shape, dtype, buffer=allocate(int(np.prod(shape)) * 4))

        class Stream:
            handle = 7

            def __init__(self):
                require_current('stream')

            def synchronize(self):
                require_current('synchronize')

        def to_device(device, host, stream):
            require_current('upload')
            device[:] = host.tobytes()

        def to_host(host, device, stream):
            require_current('download')
            host[...] = np.frombuffer(bytes(device), dtype=host.dtype).reshape(host.shape)

        self.cuda = SimpleNamespace(init=lambda: None, Device=Device, Context=Context,
                                    Stream=Stream, mem_alloc=allocate,
                                    pagelocked_empty=pagelocked_empty,
                                    memcpy_htod_async=to_device, memcpy_dtoh_async=to_host)

        class Execution:
            def __init__(self):
                self.addresses = {}

            def set_tensor_address(self, name, address):
                self.addresses[name] = address

            def execute_async_v3(self, handle):
                require_current('execute')
                gpu.events.append(('execute', threading.get_ident()))
                # "Inference": the single output value is the mean of the input.
                source = next(a for a in gpu.allocations if id(a) == self.addresses['images'])
                target = next(a for a in gpu.allocations if id(a) == self.addresses['output0'])
                target[:] = np.full(len(target) // 4, np.frombuffer(bytes(source), np.float32).mean(),
                                    dtype=np.float32).tobytes()
                return gpu.execute_ok

        class Engine:
            num_io_tensors = 2
            shapes = {'images': (1, 3, 4, 4), 'output0': (1, 5, 2)}

            def get_tensor_name(self, index):
                return ('images', 'output0')[index]

            def get_tensor_mode(self, name):
                return 'in' if name == 'images' else 'out'

            def get_tensor_shape(self, name):
                return self.shapes[name]

            def get_tensor_dtype(self, name):
                return gpu.tensor_dtype

            def create_execution_context(self):
                require_current('execution context')
                return Execution()

        class Runtime:
            def __init__(self, logger):
                self.logger = logger

            def deserialize_cuda_engine(self, data):
                require_current('deserialize')
                for severity, message in gpu.deserialize_messages:
                    self.logger.log(severity, message)
                return Engine() if data == b'good engine' else None

        self.execute_ok = True
        self.tensor_dtype = 'float32'
        self.allocations = []
        real_allocate = allocate

        def tracked(size):
            allocation = real_allocate(size)
            gpu.allocations.append(allocation)
            return allocation

        self.cuda.mem_alloc = tracked
        class ILogger:
            Severity = SimpleNamespace(INTERNAL_ERROR=0, ERROR=1, WARNING=2, INFO=3, VERBOSE=4)

        self.deserialize_messages = []
        self.trt = SimpleNamespace(
            ILogger=ILogger, Runtime=Runtime, float32='float32',
            TensorIOMode=SimpleNamespace(INPUT='in', OUTPUT='out'), __version__='10.3.0')

    def current_anywhere(self):
        return [context for s in self.stacks.values() for context in s]


@pytest.fixture
def gpu(monkeypatch, tmp_path):
    fake = FakeGpu()
    monkeypatch.setitem(sys.modules, 'tensorrt', fake.trt)
    monkeypatch.setitem(sys.modules, 'pycuda', SimpleNamespace(driver=fake.cuda))
    monkeypatch.setitem(sys.modules, 'pycuda.driver', fake.cuda)
    fake.engine_file = tmp_path / 'good.engine'
    fake.engine_file.write_bytes(b'good engine')
    return fake


def in_thread(function):
    box = []
    thread = threading.Thread(target=lambda: box.append(function()))
    thread.start()
    thread.join(5)
    assert box, 'thread did not finish'
    return box[0]


def test_context_is_current_only_inside_calls_and_moves_between_threads(gpu):
    runner = CudaEngineRunner(gpu.engine_file)
    assert (runner.input_shape, runner.output_shape) == ((1, 3, 4, 4), (1, 5, 2))
    assert gpu.current_anywhere() == [] and len(gpu.contexts) == 1
    runner.input_buffer[...] = .25
    output = in_thread(runner.infer)              # another thread than the constructor
    assert output.shape == (1, 5, 2) and np.all(output == .25)
    runner.input_buffer[...] = .5
    assert np.all(runner.infer() == .5)           # and the constructing thread again
    assert gpu.current_anywhere() == []
    executed = [event[1] for event in gpu.events if event[0] == 'execute']
    assert len(executed) == 2 and executed[0] != executed[1]
    assert in_thread(lambda: runner.close(1.)) is True   # released from a third thread
    assert gpu.contexts[0].destroyed and gpu.events.count('detach') == 1
    assert not gpu.live_allocations and gpu.current_anywhere() == []
    assert runner.input_buffer is None
    with pytest.raises(RuntimeError, match='closed'):
        runner.infer()
    assert runner.close() is True and gpu.events.count('detach') == 1  # idempotent


def test_failed_inference_raises_and_still_pops_the_context(gpu):
    runner = CudaEngineRunner(gpu.engine_file)
    gpu.execute_ok = False
    with pytest.raises(RuntimeError, match='inference failed'):
        runner.infer()
    assert gpu.current_anywhere() == []
    assert runner.close() is True


@pytest.mark.parametrize('fault,error,message', [
    ('corrupt', RuntimeError, 'could not deserialize'),
    ('dtype', ValueError, 'one static float32 input'),
    ('missing', OSError, '')])
def test_engine_that_cannot_be_loaded_fails_loudly_and_releases_the_context(gpu, fault, error, message):
    path = gpu.engine_file
    if fault == 'corrupt':
        path.write_bytes(b'built elsewhere')
    elif fault == 'dtype':
        gpu.tensor_dtype = 'int8'
    else:
        path = path.with_name('absent.engine')
    with pytest.raises(error, match=message):
        CudaEngineRunner(path)
    assert len(gpu.contexts) == 1 and gpu.contexts[0].destroyed
    assert not gpu.live_allocations and gpu.current_anywhere() == []


def test_tensorrt_warnings_are_forwarded_and_a_foreign_engine_is_called_out(gpu, tmp_path, monkeypatch):
    severity = gpu.trt.ILogger.Severity
    gpu.deserialize_messages = [
        (severity.INFO, 'Loaded engine size: 9 MiB'),
        (severity.WARNING, 'Using an engine plan file across different models of devices is not '
                           'recommended and is likely to affect performance or even cause errors.'),
        (severity.ERROR, 'something TensorRT considers an error')]
    log = []
    runner = CudaEngineRunner(gpu.engine_file, log=log.append)
    assert len(runner.warnings) == 2 and len(log) == 2
    assert log[0].startswith('TensorRT: Using an engine plan file') and 'an error' in log[1]
    assert not any('Loaded engine size' in line for line in log)
    assert runner.close() is True
    model = tmp_path / 'person.onnx'
    model.write_bytes(b'onnx')

    def build(model_path, engine_path, *, precision):
        Path(engine_path).write_bytes(b'good engine')
        return {'input_name': 'images', 'input_shape': [1, 3, 4, 4],
                'output_name': 'output0', 'output_shape': [1, 5, 2]}

    monkeypatch.setattr(trt_detector, 'build_engine_isolated', build)
    log.clear()
    backend = TrtPersonDetector(str(model), class_count=1, log=log.append)
    hint, = [line for line in log if 'different device' in line and '--force' in line]
    assert str(backend.engine_path) in hint and '--precision fp16' in hint
    assert backend.close() is True
    gpu.deserialize_messages = []
    log.clear()
    TrtPersonDetector(str(model), class_count=1, log=log.append).close()
    assert len(log) == 1 and 'Using cached' in log[0]


def test_unreferenced_runner_releases_its_context(gpu):
    runner = CudaEngineRunner(gpu.engine_file)
    runner.infer()
    del runner
    gc.collect()
    assert gpu.contexts[0].destroyed and not gpu.live_allocations


def test_detector_on_the_fake_gpu_builds_once_then_loads_the_cache(gpu, tmp_path, monkeypatch):
    model = tmp_path / 'person.onnx'
    model.write_bytes(b'onnx')
    builds, log = [], []

    def build(model_path, engine_path, *, precision):
        builds.append(precision)
        Path(engine_path).write_bytes(b'good engine')
        return {'input_name': 'images', 'input_shape': [1, 3, 4, 4],
                'output_name': 'output0', 'output_shape': [1, 5, 2], 'tensorrt_version': '10.3.0'}

    monkeypatch.setattr(trt_detector, 'build_engine_isolated', build)
    first = TrtPersonDetector(str(model), class_count=1, confidence=.5, log=log.append)
    assert first.engine_built and builds == ['fp16']
    assert first.engine_path == tmp_path / 'person.fp16.engine'
    # Output rows are all the input mean: a white image gives score 1, box (1,1,1,1).
    assert first.detect(np.zeros((4, 4, 3), dtype=np.uint8)) == []
    detection, = first.detect(np.full((4, 4, 3), 255, dtype=np.uint8))
    assert detection.box == pytest.approx((.5, .5, 1.5, 1.5)) and detection.confidence == 1.
    assert first.close(1.) is True
    second = TrtPersonDetector(str(model), class_count=1, log=log.append)
    assert not second.engine_built and builds == ['fp16']
    assert second.engine_info['model_sha256'] == trt_detector.file_sha256(model)
    assert second.close(1.) is True
    assert all(context.destroyed for context in gpu.contexts) and len(gpu.contexts) == 2
    assert gpu.current_anywhere() == []
    with pytest.raises(ValueError, match=r'not \[1,4\+80,N\]'):
        TrtPersonDetector(str(model), class_count=80)
    assert gpu.contexts[-1].destroyed and not gpu.live_allocations


# --------------------------------------------------------------------------
# Real GPU


MODEL = Path(os.environ.get('TRACK_FLY_TEST_MODEL',
                            Path.home() / 'track_fly_ws/models/yolov8n.onnx'))
GAZEBO_FRAME = Path.home() / 'track_fly_ws/runs/follow1/perception.jpg'


def gpu_ready():
    if not MODEL.is_file():
        return False
    try:
        import pycuda.driver  # noqa: F401
        import tensorrt  # noqa: F401
    except ImportError:
        return False
    return True


needs_gpu = pytest.mark.skipif(not gpu_ready(), reason='needs tensorrt, pycuda and ' + str(MODEL))


def iou(a, b):
    width = max(0., min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0., min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - width*height
    return width*height/union


@needs_gpu
def test_gpu_engine_is_cached_runs_in_a_worker_thread_and_matches_onnxruntime_cpu():
    options = dict(class_count=80, confidence=.4, resize_mode='ultralytics_linear')
    log = []
    TrtPersonDetector(str(MODEL), log=log.append, **options).close(5.)  # builds on first ever run
    first = len(log)
    started = time.monotonic()
    backend = TrtPersonDetector(str(MODEL), log=log.append, **options)
    startup = time.monotonic() - started
    try:
        # After a reboot this Jetson's TensorRT can add a "different device
        # model" warning for its own engine; the cache hit must still be logged.
        assert not backend.engine_built and any('Using cached' in m for m in log[first:])
        assert startup < 30., f'cached start took {startup:.1f} s'
        assert backend.engine_info['model_sha256'] == trt_detector.file_sha256(MODEL)
        assert backend.engine_info['precision'] == 'fp16'
        blank = np.full((480, 640, 3), 114, dtype=np.uint8)
        assert backend.detect(blank) == []
        frame = blank
        if GAZEBO_FRAME.is_file():
            cv2 = pytest.importorskip('cv2')
            frame = cv2.cvtColor(cv2.imread(str(GAZEBO_FRAME)), cv2.COLOR_BGR2RGB)
        direct = backend.detect(frame)
        worker = LatestFrameWorker(backend)   # inference in a thread that never saw the context
        try:
            worker.submit(frame, 1)
            deadline = time.monotonic() + 10
            result = None
            while result is None and time.monotonic() < deadline:
                result = worker.take()
                time.sleep(.001)
        finally:
            assert worker.close(5)
        assert result is not None and result.error is None
        assert list(result.detections) == direct
        if GAZEBO_FRAME.is_file():
            pytest.importorskip('onnxruntime')
            reference = OnnxPersonDetector(str(MODEL), **options).detect(frame)
            assert len(reference) >= 1 and len(direct) == len(reference)
            for ours, theirs in zip(direct, reference):
                assert iou(ours.box, theirs.box) >= .9
                assert abs(ours.confidence - theirs.confidence) <= .05
    finally:
        assert in_thread(lambda: backend.close(5.)) is True
    with pytest.raises(RuntimeError, match='closed'):
        backend.detect(np.zeros((480, 640, 3), dtype=np.uint8))
