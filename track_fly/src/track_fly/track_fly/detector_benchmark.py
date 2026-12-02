"""Bounded-worker stress measurement, independent of ROS and drone control."""
from dataclasses import asdict
import math
import threading
import time

import numpy as np

from .detector import LatestFrameWorker


STAGES = ('preprocess', 'inference', 'decode')


def percentile(values):
    if not values:
        return None
    return {'p50': float(np.percentile(values, 50)),
            'p95': float(np.percentile(values, 95)),
            'max': float(np.max(values))}


class _TimedBackend:
    """Times whole calls, and the stages of backends exposing `last_stage_ms`."""
    def __init__(self, backend):
        self.backend = backend
        self.durations_ms = []
        self.stages_ms = {stage: [] for stage in STAGES}
        self.lock = threading.Lock()

    def detect(self, image):
        start = time.monotonic_ns()
        stages = None
        try:
            result = self.backend.detect(image)
            stages = getattr(self.backend, 'last_stage_ms', None)
            return result
        finally:
            with self.lock:
                self.durations_ms.append((time.monotonic_ns() - start) / 1e6)
                if isinstance(stages, dict):  # only after a successful call
                    for stage in STAGES:
                        self.stages_ms[stage].append(stages[stage])

    def summary(self):
        with self.lock:
            return {'end_to_end_ms': percentile(self.durations_ms),
                    **{stage + '_ms': percentile(values)
                       for stage, values in self.stages_ms.items()}}


def measure_stages(backend, image, *, iterations=200, warmup=5):
    """Back-to-back `detect(image)` calls in the calling thread, no worker.

    Returns p50/p95/max in ms for the whole call and, for backends built on
    `PersonDetectorPipeline`, for preprocessing, inference and decoding. This
    is the latency of one detection on a resident image, without queueing.
    """
    if (type(iterations) is not int or not 1 <= iterations <= 100_000 or
            type(warmup) is not int or not 0 <= warmup <= 1000):
        raise ValueError('invalid benchmark bounds')
    for _ in range(warmup):
        backend.detect(image)
    timed = _TimedBackend(backend)
    detections = None
    for _ in range(iterations):
        detections = timed.detect(image)
    return {'iterations': iterations, 'warmup_calls': warmup,
            'detections_in_last_call': len(detections), **timed.summary()}


def stress(backend, image, *, duration_s, rate_hz, shutdown_timeout_s=5., sample=None):
    """Submit one resident RGB image at a fixed rate to a bounded worker.

    Submit-to-poll latency includes frame copying, queueing, inference and
    polling delay; it excludes camera capture, ROS transport and navigation.
    `sample` is an optional callback invoked at most once per second.
    """
    for value, minimum, maximum in ((duration_s, .1, 3600.), (rate_hz, .1, 120.),
                                    (shutdown_timeout_s, 0., 60.)):
        if type(value) not in (float, int) or not math.isfinite(value) or not minimum <= value <= maximum:
            raise ValueError('invalid benchmark bounds')
    timed = _TimedBackend(backend)
    worker = LatestFrameWorker(timed)
    latencies, errors = [], 0
    cpu_start, start_ns = time.process_time_ns(), time.monotonic_ns()
    end_ns = start_ns + int(duration_s * 1e9)
    period_ns = int(1e9 / rate_hz)
    next_ns, next_sample_ns = start_ns, start_ns
    # Slots are anchored to the start and lie strictly before the end. Counting
    # all slots after the run includes deadlines missed near the end as well.
    schedule_slots = (end_ns - start_ns + period_ns - 1) // period_ns
    stop_deadline = None

    def consume():
        nonlocal errors
        result = worker.take()
        if result is not None:
            if result.error is not None:
                errors += 1
            else:
                latencies.append((time.monotonic_ns() - result.stamp_ns) / 1e6)

    try:
        while True:
            now = time.monotonic_ns()
            consume()
            if now >= end_ns:
                break
            if sample is not None and now >= next_sample_ns:
                sample()
                next_sample_ns = now + 1_000_000_000
                now = time.monotonic_ns()
                if now >= end_ns:
                    break
            if now >= next_ns:
                # Do not burst to catch up if the producer itself falls behind.
                skipped = (now - next_ns) // period_ns
                next_ns += (skipped + 1) * period_ns
                submit_ns = time.monotonic_ns()
                if submit_ns >= end_ns:
                    break
                worker.submit(image, submit_ns)
            else:
                time.sleep(min(.002, (next_ns-now)/1e9))
        # Give the final in-flight work time to complete, bounded by timeout.
        stop_deadline = time.monotonic() + shutdown_timeout_s
        while time.monotonic() < stop_deadline:
            consume()
            stats = worker.stats
            if stats.completed + stats.dropped_pending >= stats.submitted:
                break
            time.sleep(.002)
        consume()
    finally:
        remaining = (shutdown_timeout_s if stop_deadline is None else
                     max(0., stop_deadline - time.monotonic()))
        stopped = worker.close(timeout=remaining)
    elapsed_s = (time.monotonic_ns() - start_ns) / 1e9
    cpu_s = (time.process_time_ns() - cpu_start) / 1e9
    with timed.lock:
        durations = list(timed.durations_ms)
    stats = asdict(worker.stats)
    stage_ms = timed.summary()
    del stage_ms['end_to_end_ms']  # that is completed_backend_call_ms below
    return {'requested_duration_s': duration_s, 'elapsed_including_drain_s': elapsed_s,
            'requested_rate_hz': rate_hz,
            'scheduled_producer_slots': int(schedule_slots),
            'missed_producer_schedules': int(schedule_slots - stats['submitted']),
            'worker': stats, 'worker_stopped': stopped, 'observed_errors': errors,
            'snapshot_incomplete': not stopped,
            'completed_backend_call_ms': percentile(durations),
            'backend_stage_ms': stage_ms,
            'successful_submit_to_poll_ms': percentile(latencies),
            'successful_results_consumed': len(latencies),
            'successful_results_per_second': len(latencies) / elapsed_s,
            'dropped_frames': stats['dropped_pending'],
            'completed_per_elapsed_second': stats['completed'] / elapsed_s,
            'process_cpu_percent_of_one_core': 100 * cpu_s / elapsed_s}
