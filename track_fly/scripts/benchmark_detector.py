#!/usr/bin/env python3
"""Measure a detector backend with a fixed image; no drone commands are issued.

Two measurements on one resident RGB image: back-to-back `detect()` calls
(p50/p95 of preprocessing, inference, decoding and the whole call), then the
bounded LatestFrameWorker fed at each `--rate` (results per second, dropped
frames, submit-to-poll latency). Backends: ONNX Runtime with any provider, or
the native TensorRT engine (`--backend tensorrt`).
"""
import argparse
import hashlib
import json
from pathlib import Path
import platform
import re
import shutil
import subprocess
import time

import cv2

from track_fly.detector import BACKENDS, create_backend
from track_fly.detector_benchmark import measure_stages, stress


def sha256(path):
    result = hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            result.update(chunk)
    return result.hexdigest()


def sample_resources():
    rss = None
    for line in Path('/proc/self/status').read_text().splitlines():
        if line.startswith('VmRSS:'):
            rss = int(line.split()[1])
    temps = {}
    for path in Path('/sys/class/thermal').glob('thermal_zone*'):
        try:
            label = (path / 'type').read_text().strip()
            temps[f'{path.name}:{label}'] = int((path / 'temp').read_text()) / 1000.
        except (OSError, ValueError, TypeError):
            # Jetson zones without a ready sensor return EAGAIN, which a
            # buffered text read turns into a TypeError.
            continue
    return {'rss_kib': rss, 'thermal_c': temps}


def software_versions():
    result = {'platform': platform.platform(), 'machine': platform.machine()}
    release = Path('/etc/nv_tegra_release')
    result['l4t_release'] = release.read_text().strip() if release.is_file() else None
    try:
        query = subprocess.run(['dpkg-query', '-W', '-f=${db:Status-Status} ${Package} ${Version}\n',
                                'cuda*', 'libnvinfer*'], capture_output=True,
                               text=True, timeout=10, check=False)
        result['cuda_tensorrt_packages'] = [' '.join(parts[1:]) for line in query.stdout.splitlines()
                                           if len(parts := line.split()) >= 3 and parts[0] == 'installed']
    except (OSError, subprocess.TimeoutExpired):
        result['cuda_tensorrt_packages'] = None
    return result


def backend_details(args, backend):
    """What actually ran, as far as the runtime reports it."""
    if args.backend == 'tensorrt':
        import tensorrt
        return {'tensorrt_version': tensorrt.__version__, 'precision': args.precision,
                'engine_path': str(backend.engine_path),
                'engine_built_in_this_run': backend.engine_built,
                'engine_metadata': backend.engine_info}
    import onnxruntime as ort
    session = backend._session
    return {'onnxruntime_version': ort.__version__, 'requested_provider': args.provider,
            'available_providers': ort.get_available_providers(),
            'session_providers': session.get_providers(),
            'cpu_threads': args.cpu_threads,
            'input_shape': session.get_inputs()[0].shape,
            'input_type': session.get_inputs()[0].type}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model', type=Path, required=True)
    parser.add_argument('--image', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--class-count', type=int, required=True)
    parser.add_argument('--person-class', type=int, default=0)
    parser.add_argument('--confidence', type=float, default=.5)
    parser.add_argument('--backend', choices=BACKENDS, default='onnxruntime')
    parser.add_argument('--provider', default='CPUExecutionProvider',
                        help='ONNX Runtime execution provider (onnxruntime backend)')
    parser.add_argument('--cpu-threads', type=int, default=None,
                        help='ONNX Runtime CPU threads; default is the detector default, 0 is every core')
    parser.add_argument('--precision', choices=('fp16', 'fp32'), default='fp16',
                        help='TensorRT precision (tensorrt backend and TensorrtExecutionProvider)')
    parser.add_argument('--engine', type=Path,
                        help='TensorRT engine file; default <model stem>.<precision>.engine in the cache directory')
    parser.add_argument('--cache-dir', type=Path,
                        help='engine cache directory; default is the model directory')
    parser.add_argument('--no-engine-build', action='store_true',
                        help='fail instead of building a missing or stale TensorRT engine')
    parser.add_argument('--resize-mode', choices=('nearest', 'ultralytics_linear'), default='nearest')
    parser.add_argument('--iterations', type=int, default=300,
                        help='back-to-back detect() calls for the stage breakdown')
    parser.add_argument('--duration', type=float, default=60., help='seconds per worker rate')
    parser.add_argument('--rate', type=float, nargs='+', default=[15., 30.],
                        help='worker input rates in Hz, one run each')
    parser.add_argument('--tegrastats-log', type=Path,
                        help='optional new file for target tegrastats output')
    args = parser.parse_args()
    if (not args.model.is_file() or not args.image.is_file() or args.output.exists() or
            (args.tegrastats_log is not None and args.tegrastats_log.exists())):
        parser.error('model/image must exist and output/log must be new paths')
    bgr = cv2.imread(str(args.image), cv2.IMREAD_COLOR)
    if bgr is None:
        parser.error('image cannot be decoded')
    image = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    started = time.monotonic()
    backend = create_backend(
        backend=args.backend, model_path=args.model, class_count=args.class_count,
        person_class=args.person_class, confidence=args.confidence,
        resize_mode=args.resize_mode, provider=args.provider, precision=args.precision,
        engine_path=str(args.engine or ''), engine_cache_dir=str(args.cache_dir or ''),
        cpu_threads=args.cpu_threads, allow_engine_build=not args.no_engine_build, log=print)
    startup_s = time.monotonic() - started
    samples = []
    process = log = None
    tegrastats_exited_early = None
    try:
        if args.tegrastats_log is not None:
            exe = shutil.which('tegrastats')
            if not exe:
                parser.error('tegrastats unavailable; omit the log or run on a supported Jetson')
            log = args.tegrastats_log.open('x')
            process = subprocess.Popen([exe, '--interval', '1000'], stdout=log, stderr=subprocess.STDOUT)
        sequential = measure_stages(backend, image, iterations=args.iterations, warmup=5)
        after_sequential = sample_resources()
        worker_runs = [stress(backend, image, duration_s=args.duration, rate_hz=rate,
                              sample=lambda: samples.append(sample_resources()))
                       for rate in args.rate]
        if process is not None:
            tegrastats_exited_early = process.poll() is not None
        details = backend_details(args, backend)
    finally:
        released = backend.close(timeout=5.)
        if process is not None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()
        if log is not None:
            log.close()
    gpu, memory = [], []
    if args.tegrastats_log is not None:
        for line in args.tegrastats_log.read_text(errors='replace').splitlines():
            match = re.search(r'\bGR3D_FREQ\s+(\d+)%', line)
            if match:
                gpu.append(int(match.group(1)))
            match = re.search(r'\bRAM\s+(\d+)/(\d+)MB', line)
            if match:
                memory.append({'used_mb': int(match.group(1)), 'total_mb': int(match.group(2))})
    report = {'scope': 'resident fixed-image detector measurement; excludes camera, ROS, tracking, planning and flight',
              'model_sha256': sha256(args.model), 'image_sha256': sha256(args.image),
              'software': software_versions(),
              'backend': args.backend, 'backend_details': details,
              'backend_startup_s': startup_s, 'backend_released': released,
              'image_size_wh': [image.shape[1], image.shape[0]],
              'resize_mode': args.resize_mode, 'confidence': args.confidence,
              'sequential_detect': sequential,
              'rss_kib_after_sequential': after_sequential['rss_kib'],
              'worker_runs': worker_runs,
              'resource_samples': samples,
              'tegrastats_log': str(args.tegrastats_log) if args.tegrastats_log else None,
              'tegrastats_gr3d_percent': gpu,
              'tegrastats_memory': memory,
              'tegrastats_exited_early': tegrastats_exited_early,
              'tegrastats_usable': bool(gpu and memory and not tegrastats_exited_early) if args.tegrastats_log else None,
              'note': 'backend_startup_s includes any engine build. GPU utilization is reported only when parsed '
                      'from tegrastats; an ONNX Runtime provider being present does not prove every node ran on it. '
                      'A usable log is not proof of sustained thermal coverage.'}
    with args.output.open('x') as stream:
        json.dump(report, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(report, indent=2, allow_nan=False))
    print('\nbackend %s, startup %.1f s, RSS %.0f MiB' % (
        args.backend, startup_s, (after_sequential['rss_kib'] or 0) / 1024))
    for name in ('preprocess_ms', 'inference_ms', 'decode_ms', 'end_to_end_ms'):
        value = sequential[name]
        print('  %-14s p50 %6.2f  p95 %6.2f ms' % (name[:-3], value['p50'], value['p95']))
    for run in worker_runs:
        print('  worker @ %g Hz: %.1f results/s, %d of %d frames dropped, submit-to-poll p95 %s ms' % (
            run['requested_rate_hz'], run['successful_results_per_second'], run['dropped_frames'],
            run['worker']['submitted'],
            'n/a' if run['successful_submit_to_poll_ms'] is None
            else '%.1f' % run['successful_submit_to_poll_ms']['p95']))
    return 0 if (all(run['worker_stopped'] and run['worker']['failed'] == 0 for run in worker_runs) and
                 (args.tegrastats_log is None or report['tegrastats_usable'])) else 1


if __name__ == '__main__':
    raise SystemExit(main())
