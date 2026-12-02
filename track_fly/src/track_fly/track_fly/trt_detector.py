"""Native TensorRT person detector with an on-disk engine cache.

Same `detect(rgb)` contract, preprocessing, decoding and NMS as
`onnx_detector.OnnxPersonDetector` (the code is shared through
`PersonDetectorPipeline`); only the forward pass differs. The model must be a
static float32 [1,3,H,W] -> [1,4+C,N] ONNX export.

Engine cache: a serialized engine is device and TensorRT-version specific, and
building one takes minutes on a Jetson. `ensure_engine` therefore keeps
`<model stem>.<precision>.engine` plus a `.json` sidecar (model SHA-256, input
shape, precision, TensorRT version, build time, engine SHA-256) next to the
model, reuses it whenever the sidecar matches, and rebuilds otherwise. The
build runs in a child process so that the multi-gigabyte builder never lives
in the detector process, and both files are written atomically.

CUDA context: `CudaEngineRunner` owns a private context that is current only
inside a call (push ... pop). It may therefore be constructed in one thread,
run from `LatestFrameWorker`'s thread and closed from a third. Nothing here
falls back to another backend: any failure to build, load or run raises.
"""
from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import logging
import os
from pathlib import Path
import platform
import subprocess
import sys
import threading
import time
import weakref

import numpy as np

from .onnx_detector import PersonDetectorPipeline, RESIZE_MODES

SIDECAR_SCHEMA = 'track_fly.trt_engine.v1'
PRECISIONS = ('fp16', 'fp32')
_LOG = logging.getLogger(__name__)


def file_sha256(path):
    digest = hashlib.sha256()
    with open(path, 'rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(block)
    return digest.hexdigest()


def tensorrt_version():
    try:
        import tensorrt
    except ImportError as exc:
        raise RuntimeError('the tensorrt Python package is required for the TensorRT backend') from exc
    return tensorrt.__version__


def default_engine_path(model_path, precision, cache_dir=None):
    """`<cache_dir or the model's directory>/<model stem>.<precision>.engine`."""
    model_path = Path(model_path)
    directory = Path(cache_dir) if cache_dir else model_path.parent
    return directory / f'{model_path.stem}.{precision}.engine'


def sidecar_path(engine_path):
    return Path(str(engine_path) + '.json')


def cache_mismatch(engine_path, *, model_sha256, precision, trt_version):
    """Why the cached engine cannot be used, or None when it matches."""
    engine_path = Path(engine_path)
    if not engine_path.is_file():
        return 'no cached engine'
    try:
        info = json.loads(sidecar_path(engine_path).read_text())
    except FileNotFoundError:
        return 'engine has no metadata sidecar'
    except (OSError, ValueError) as exc:
        return f'unreadable metadata sidecar ({exc})'
    if not isinstance(info, dict) or info.get('schema') != SIDECAR_SCHEMA:
        return 'metadata sidecar has an unknown schema'
    for key, expected, label in (('model_sha256', model_sha256, 'a different model'),
                                 ('precision', precision, 'a different precision'),
                                 ('tensorrt_version', trt_version, 'a different TensorRT version')):
        if info.get(key) != expected:
            return f'engine was built for {label} ({info.get(key)!r}, need {expected!r})'
    if (info.get('engine_bytes') != engine_path.stat().st_size or
            info.get('engine_sha256') != file_sha256(engine_path)):
        return 'engine file does not match its metadata sidecar'
    return None


def _atomic_write_text(path, text):
    temporary = Path(f'{path}.tmp.{os.getpid()}')
    try:
        with open(temporary, 'w') as stream:
            stream.write(text)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)


def build_engine(model_path, engine_path, *, precision='fp16'):
    """Build and serialize an engine in this process; returns its I/O contract.

    Writes `engine_path` directly: callers wanting an atomic cache update pass
    a temporary path (see `ensure_engine`). Takes minutes and gigabytes.
    """
    if precision not in PRECISIONS:
        raise ValueError('precision must be fp16 or fp32')
    try:
        import tensorrt as trt
    except ImportError as exc:
        raise RuntimeError('the tensorrt Python package is required to build an engine') from exc
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    network = builder.create_network(0)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(model_path)):
        errors = '; '.join(str(parser.get_error(i)) for i in range(parser.num_errors))
        raise RuntimeError(f'TensorRT could not parse {model_path}: {errors or "unknown error"}')
    if network.num_inputs != 1 or network.num_outputs != 1:
        raise ValueError('expected one static float32 [1,3,H,W] input and one output')
    source, result = network.get_input(0), network.get_output(0)
    input_shape, output_shape = list(source.shape), list(result.shape)
    if (source.dtype != trt.float32 or len(input_shape) != 4 or input_shape[:2] != [1, 3] or
            any(not 1 <= x <= 4096 for x in input_shape[2:]) or
            len(output_shape) != 3 or any(x <= 0 for x in output_shape)):
        raise ValueError('expected one static float32 [1,3,H,W] input and one static '
                         f'[1,4+C,N] output, got {input_shape} -> {output_shape}')
    config = builder.create_builder_config()
    if precision == 'fp16':
        if not getattr(builder, 'platform_has_fast_fp16', True):
            raise RuntimeError('this GPU has no fast FP16 support; request precision fp32')
        config.set_flag(trt.BuilderFlag.FP16)
    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError('TensorRT engine build failed; see the TensorRT messages above')
    with open(engine_path, 'wb') as stream:
        stream.write(serialized)
        stream.flush()
        os.fsync(stream.fileno())
    return {'input_name': source.name, 'input_shape': input_shape,
            'output_name': result.name, 'output_shape': output_shape,
            'tensorrt_version': trt.__version__}


def build_engine_isolated(model_path, engine_path, *, precision='fp16'):
    """`build_engine` in a child interpreter, keeping the builder out of this process."""
    report = Path(f'{engine_path}.build.json')
    environment = dict(os.environ)
    package_root = str(Path(__file__).resolve().parents[1])
    environment['PYTHONPATH'] = os.pathsep.join(
        filter(None, (package_root, environment.get('PYTHONPATH'))))
    try:
        # TensorRT's progress and warnings go straight to this process' stderr.
        completed = subprocess.run(
            [sys.executable, '-m', 'track_fly.trt_detector', str(model_path), str(engine_path),
             '--precision', precision, '--report', str(report)],
            env=environment, stdin=subprocess.DEVNULL, check=False)
        try:
            outcome = json.loads(report.read_text())
        except (OSError, ValueError):
            outcome = {'error': 'builder process left no report'}
        if completed.returncode != 0 or 'error' in outcome:
            raise RuntimeError(f'TensorRT engine build failed (exit {completed.returncode}): '
                               f'{outcome.get("error", "no engine written")}')
        return outcome
    finally:
        report.unlink(missing_ok=True)


@contextmanager
def _build_lock(engine_path, log):
    """One builder per engine path across processes (the build is minutes long).

    This is a kernel advisory lock on the open `.lock` file, not the file's
    existence: it vanishes with the process holding it, so a lock file left by
    a killed build or a reboot blocks nothing. The file itself is never removed.
    """
    with open(f'{engine_path}.lock', 'a') as handle:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            log(f'Another process is building {engine_path}; waiting for it to finish '
                '(this can take several minutes)')
            fcntl.flock(handle, fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle, fcntl.LOCK_UN)


def ensure_engine(model_path, *, precision='fp16', engine_path=None, cache_dir=None,
                  allow_build=True, force=False, log=None, builder=None, trt_version=None):
    """Return `(engine_path, sidecar, built)` for a cached or freshly built engine.

    The cached engine is used without rebuilding whenever its sidecar matches
    the model hash, precision and TensorRT version. `force` rebuilds anyway;
    `allow_build=False` turns a needed build into an error. `builder` and
    `trt_version` are injectable for tests.
    """
    log = log or _LOG.info
    if precision not in PRECISIONS:
        raise ValueError('precision must be fp16 or fp32')
    if not isinstance(model_path, (str, os.PathLike)) or not str(model_path):
        raise ValueError('ONNX model path required')
    model_path = Path(model_path)
    if not model_path.is_file():
        raise FileNotFoundError(f'detector model not found: {model_path}')
    engine_path = Path(engine_path) if engine_path else default_engine_path(
        model_path, precision, cache_dir)
    trt_version = trt_version or tensorrt_version()
    model_sha256 = file_sha256(model_path)
    expected = dict(model_sha256=model_sha256, precision=precision, trt_version=trt_version)

    def cached():
        return json.loads(sidecar_path(engine_path).read_text())

    reason = 'rebuild requested' if force else cache_mismatch(engine_path, **expected)
    if reason is None:
        info = cached()
        log(f'Using cached TensorRT {precision} engine {engine_path} '
            f'(built {info.get("built_utc")} in {info.get("build_seconds")} s)')
        return engine_path, info, False
    if not allow_build:
        raise RuntimeError(f'TensorRT engine {engine_path} cannot be used ({reason}) '
                           'and engine building is disabled')
    engine_path.parent.mkdir(parents=True, exist_ok=True)
    with _build_lock(engine_path, log):
        if not force and cache_mismatch(engine_path, **expected) is None:
            info = cached()  # another process finished the same build meanwhile
            log(f'Using TensorRT {precision} engine {engine_path} built by another process')
            return engine_path, info, False
        log(f'Building TensorRT {precision} engine for {model_path} ({reason}). '
            'THIS TAKES SEVERAL MINUTES on a Jetson and happens once per model, '
            f'precision and TensorRT version; the result is cached at {engine_path}')
        # Holding the lock, any temporary file here is debris of a killed build.
        for stale in engine_path.parent.glob(engine_path.name + '.tmp.*'):
            stale.unlink(missing_ok=True)
        temporary = Path(f'{engine_path}.tmp.{os.getpid()}')
        started = time.monotonic()
        try:
            contract = (builder or build_engine_isolated)(model_path, temporary,
                                                          precision=precision)
            if not temporary.is_file() or temporary.stat().st_size == 0:
                raise RuntimeError('TensorRT engine build produced no engine file')
            seconds = round(time.monotonic() - started, 1)
            info = {'schema': SIDECAR_SCHEMA, 'model_file': model_path.name,
                    'model_sha256': model_sha256, 'precision': precision,
                    'tensorrt_version': trt_version,
                    'input_name': contract['input_name'],
                    'input_shape': list(contract['input_shape']),
                    'output_name': contract['output_name'],
                    'output_shape': list(contract['output_shape']),
                    'engine_bytes': temporary.stat().st_size,
                    'engine_sha256': file_sha256(temporary),
                    'built_utc': datetime.now(timezone.utc).isoformat(timespec='seconds'),
                    'build_seconds': seconds, 'machine': platform.machine(),
                    'note': 'Engine is specific to this device and TensorRT version.'}
            if contract.get('tensorrt_version') not in (None, trt_version):
                raise RuntimeError('engine builder used TensorRT '
                                   f'{contract["tensorrt_version"]}, runtime has {trt_version}')
            # Engine first, sidecar last: an interrupted update leaves a sidecar
            # whose engine hash does not match, which forces a rebuild.
            os.replace(temporary, engine_path)
            _atomic_write_text(sidecar_path(engine_path), json.dumps(info, indent=2) + '\n')
        finally:
            temporary.unlink(missing_ok=True)
        log(f'Built TensorRT {precision} engine in {seconds} s: {engine_path}')
        return engine_path, info, True


DEVICE_MISMATCH = 'across different models of devices'


def _forwarding_logger(trt, log):
    """A TensorRT logger that passes warnings and errors to `log` and keeps them."""
    class ForwardingLogger(trt.ILogger):
        def __init__(self):
            trt.ILogger.__init__(self)
            self.messages = []

        def log(self, severity, message):
            if severity <= trt.ILogger.Severity.WARNING:  # errors sort below warnings
                self.messages.append(str(message))
                log(f'TensorRT: {message}')

    return ForwardingLogger()


class CudaEngineRunner:
    """One deserialized engine, its execution context and page-locked I/O.

    The private CUDA context is left floating (current in no thread) between
    calls and pushed for the duration of each one, so construction, inference
    and release may happen in different threads. `input_buffer` is the host
    tensor to fill before `infer()`; the returned output array is reused by the
    next call. Both live in memory owned by the context, so a user holds the
    re-entrant `lock` from filling the input until it has finished reading the
    output; release waits for that lock. Released by `close()`, on garbage
    collection, or at exit. TensorRT's own warnings and errors go to `log` and
    are kept in `warnings`.
    """
    def __init__(self, engine_path, *, device=0, log=None):
        try:
            import pycuda.driver as cuda
            import tensorrt as trt
        except ImportError as exc:
            raise RuntimeError('the TensorRT backend needs the tensorrt and pycuda '
                               f'Python packages: {exc}') from exc
        cuda.init()
        self.lock = threading.RLock()
        state = self._state = {'cuda': cuda, 'lock': self.lock, 'open': True}
        state['context'] = cuda.Device(device).make_context()  # current in this thread
        self._finalizer = weakref.finalize(self, CudaEngineRunner._release, state, 2.)
        try:
            state['logger'] = _forwarding_logger(trt, log or _LOG.warning)
            self.warnings = state['logger'].messages
            state['runtime'] = trt.Runtime(state['logger'])
            engine = state['engine'] = state['runtime'].deserialize_cuda_engine(
                Path(engine_path).read_bytes())
            if engine is None:
                raise RuntimeError(f'TensorRT could not deserialize {engine_path}; it was '
                                   'probably built on another device or TensorRT build. '
                                   'Delete it, or rebuild with scripts/prepare_tensorrt.py --force')
            names = [engine.get_tensor_name(i) for i in range(engine.num_io_tensors)]
            inputs = [n for n in names if engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
            outputs = [n for n in names if engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]
            shapes = {n: tuple(engine.get_tensor_shape(n)) for n in names}
            if (len(inputs) != 1 or len(outputs) != 1 or
                    any(engine.get_tensor_dtype(n) != trt.float32 for n in names) or
                    any(x <= 0 for shape in shapes.values() for x in shape)):
                raise ValueError('engine must have one static float32 input and one '
                                 f'static float32 output, got {shapes}')
            self.input_shape, self.output_shape = shapes[inputs[0]], shapes[outputs[0]]
            state['execution'] = engine.create_execution_context()
            if state['execution'] is None:
                raise RuntimeError('TensorRT could not create an execution context')
            state['stream'] = cuda.Stream()
            state['host_in'] = cuda.pagelocked_empty(self.input_shape, np.float32)
            state['host_out'] = cuda.pagelocked_empty(self.output_shape, np.float32)
            state['device_in'] = cuda.mem_alloc(state['host_in'].nbytes)
            state['device_out'] = cuda.mem_alloc(state['host_out'].nbytes)
            state['execution'].set_tensor_address(inputs[0], int(state['device_in']))
            state['execution'].set_tensor_address(outputs[0], int(state['device_out']))
        except BaseException:
            cuda.Context.pop()
            self._finalizer()
            raise
        cuda.Context.pop()

    @property
    def input_buffer(self):
        return self._state.get('host_in')

    def infer(self):
        state = self._state
        with state['lock']:
            if not state['open']:
                raise RuntimeError('TensorRT detector is closed')
            cuda = state['cuda']
            state['context'].push()
            try:
                cuda.memcpy_htod_async(state['device_in'], state['host_in'], state['stream'])
                if not state['execution'].execute_async_v3(state['stream'].handle):
                    raise RuntimeError('TensorRT inference failed')
                cuda.memcpy_dtoh_async(state['host_out'], state['device_out'], state['stream'])
                state['stream'].synchronize()
            finally:
                cuda.Context.pop()
            return state['host_out']

    @staticmethod
    def _release(state, timeout):
        # Not while another thread is inside a detection using these buffers.
        if not state['lock'].acquire(timeout=-1 if timeout is None else timeout):
            return False
        try:
            if not state['open']:
                return True
            state['open'] = False
            context = state['context']
            context.push()
            try:
                # TensorRT and CUDA objects must die while their context is current.
                for key in ('execution', 'engine', 'runtime', 'logger', 'stream'):
                    state.pop(key, None)
                for key in ('device_in', 'device_out'):
                    if key in state:
                        state.pop(key).free()
                for key in ('host_in', 'host_out'):
                    if key in state:
                        state.pop(key).base.free()
            finally:
                context.detach()  # current here, so this destroys it and pops it
                state.pop('context')
            return True
        finally:
            state['lock'].release()

    def close(self, timeout=None):
        """Release everything; False if an inference did not finish in `timeout` s."""
        if CudaEngineRunner._release(self._state, timeout):
            self._finalizer.detach()
            return True
        return False


class TrtPersonDetector(PersonDetectorPipeline):
    """TensorRT backend for LatestFrameWorker; see the module docstring.

    `engine_path` overrides the default cache location, `cache_dir` only its
    directory. `runner` injects an inference object (tests); it must provide
    `input_shape`, `output_shape`, `input_buffer`, `lock`, `infer()` and
    `close(timeout)`.
    """
    def __init__(self, model_path=None, *, class_count, person_class=0, confidence=.5,
                 iou_threshold=.45, max_detections=100, resize_mode='nearest',
                 precision='fp16', engine_path=None, cache_dir=None, allow_build=True,
                 device=0, log=None, runner=None):
        if resize_mode not in RESIZE_MODES:
            raise ValueError('unsupported detector resize mode')
        if type(class_count) is not int or not 1 <= class_count <= 1000:
            raise ValueError('invalid class count')
        self.engine_path = self.engine_info = None
        self.engine_built = False
        if runner is None:
            self.engine_path, self.engine_info, self.engine_built = ensure_engine(
                model_path, precision=precision, engine_path=engine_path,
                cache_dir=cache_dir, allow_build=allow_build, log=log)
            runner = CudaEngineRunner(self.engine_path, device=device, log=log)
            if any(DEVICE_MISMATCH in message for message in runner.warnings):
                (log or _LOG.warning)(
                    f'TensorRT says {self.engine_path} was built on a different device '
                    'model. It was accepted and still runs (this Jetson also reports it for '
                    'its own engine built before a reboot). If the hardware or JetPack did '
                    'change, rebuild: scripts/prepare_tensorrt.py <model> --shape N C H W '
                    f'--engine {self.engine_path} --precision {precision} --force')
        self._runner = runner
        try:
            shape, output_shape = tuple(runner.input_shape), tuple(runner.output_shape)
            if len(shape) != 4 or shape[:2] != (1, 3):
                raise ValueError('expected one static float32 [1,3,H,W] input and one output')
            if len(output_shape) != 3 or output_shape[:2] != (1, 4+class_count):
                raise ValueError(f'engine output {output_shape} is not [1,4+{class_count},N]; '
                                 'check class_count and the model export')
            self._configure(shape[3], shape[2], class_count=class_count,
                            person_class=person_class, confidence=confidence,
                            iou_threshold=iou_threshold, max_detections=max_detections,
                            resize_mode=resize_mode)
            # One real pass: pays lazy CUDA initialization before the first camera
            # frame and proves the engine output satisfies the decoder contract.
            self.detect(np.zeros((shape[2], shape[3], 3), dtype=np.uint8))
        except BaseException:
            runner.close()
            raise

    def _input_tensor(self):
        buffer = self._runner.input_buffer
        if buffer is None:
            raise RuntimeError('TensorRT detector is closed')
        return buffer

    def _infer(self, tensor):
        return self._runner.infer()

    def detect(self, rgb):
        # The input and output tensors are the runner's page-locked buffers:
        # keep them alive from preprocessing until decoding has finished.
        with self._runner.lock:
            return super().detect(rgb)

    def close(self, timeout=None):
        """Release the engine and CUDA context; False if a detection is still running."""
        return self._runner.close(timeout) is not False


def _main(argv=None):
    """Child-process entry point for `build_engine_isolated`."""
    import argparse
    parser = argparse.ArgumentParser(description='Build one TensorRT engine file.')
    parser.add_argument('model', type=Path)
    parser.add_argument('engine', type=Path)
    parser.add_argument('--precision', choices=PRECISIONS, default='fp16')
    parser.add_argument('--report', type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        outcome = build_engine(args.model, args.engine, precision=args.precision)
    except Exception as exc:  # reported to the parent, which raises
        outcome = {'error': f'{type(exc).__name__}: {exc}'}
    args.report.write_text(json.dumps(outcome))
    return 1 if 'error' in outcome else 0


if __name__ == '__main__':
    raise SystemExit(_main())
