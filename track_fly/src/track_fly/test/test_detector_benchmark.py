import time

import numpy as np
import pytest

from track_fly.detector_benchmark import stress
from track_fly.detector import WorkerStats


def test_slow_backend_counts_drops_and_measures_successful_results():
    class SlowDetector:
        def detect(self, image):
            time.sleep(.03)
            return []
    result = stress(SlowDetector(), np.zeros((8, 8, 3), dtype=np.uint8),
                    duration_s=.18, rate_hz=100., shutdown_timeout_s=1.)
    assert result['worker_stopped']
    assert result['worker']['failed'] == 0
    assert result['worker']['dropped_pending'] > 0
    assert result['worker']['submitted'] == result['worker']['completed'] + result['worker']['dropped_pending']
    assert result['successful_results_consumed'] > 0
    assert result['completed_backend_call_ms']['p50'] >= 25.
    assert result['successful_submit_to_poll_ms']['p95'] >= 25.


def test_failed_backend_is_counted_not_recorded_as_success():
    class FailingDetector:
        def detect(self, image):
            raise RuntimeError('inference failed')
    result = stress(FailingDetector(), np.zeros((3, 3, 3), dtype=np.uint8),
                    duration_s=.1, rate_hz=30., shutdown_timeout_s=1.)
    assert result['worker']['failed'] > 0
    assert result['successful_results_consumed'] == 0
    assert result['successful_submit_to_poll_ms'] is None


class FakeTime:
    def __init__(self):
        self.ns = 1_000_000_000

    def monotonic_ns(self):
        return self.ns

    def monotonic(self):
        return self.ns / 1e9

    def process_time_ns(self):
        return self.ns

    def sleep(self, seconds):
        self.ns += max(1, round(seconds * 1e9))


class PendingWorker:
    def __init__(self, clock):
        self.clock = clock
        self.submitted = 0
        self.close_timeout = None

    def submit(self, image, stamp):
        self.submitted += 1

    def take(self):
        return None

    @property
    def stats(self):
        return WorkerStats(self.submitted, 0, 0, 0, 0)

    def close(self, timeout):
        self.close_timeout = timeout
        self.clock.sleep(timeout)
        return False


def test_shutdown_uses_one_shared_timeout_budget(monkeypatch):
    import track_fly.detector_benchmark as benchmark
    clock = FakeTime()
    worker = PendingWorker(clock)
    monkeypatch.setattr(benchmark, 'time', clock)
    monkeypatch.setattr(benchmark, 'LatestFrameWorker', lambda _: worker)
    result = benchmark.stress(object(), np.zeros((1, 1, 3), dtype=np.uint8),
                              duration_s=.1, rate_hz=10., shutdown_timeout_s=.1)
    assert result['elapsed_including_drain_s'] <= .203
    assert worker.close_timeout <= .002
    assert result['snapshot_incomplete'] and not result['worker_stopped']


def test_slow_resource_sampler_counts_unsubmitted_slots_and_does_not_submit_late(monkeypatch):
    import track_fly.detector_benchmark as benchmark
    clock = FakeTime()
    worker = PendingWorker(clock)
    monkeypatch.setattr(benchmark, 'time', clock)
    monkeypatch.setattr(benchmark, 'LatestFrameWorker', lambda _: worker)
    result = benchmark.stress(object(), np.zeros((1, 1, 3), dtype=np.uint8),
                              duration_s=.1, rate_hz=100., shutdown_timeout_s=0.,
                              sample=lambda: clock.sleep(.12))
    assert result['scheduled_producer_slots'] == 10
    assert result['worker']['submitted'] == 0
    assert result['missed_producer_schedules'] == 10


@pytest.mark.parametrize('duration,rate', [(0, 30), (1, 0), (1, float('nan')), (3601, 1)])
def test_invalid_benchmark_bounds(duration, rate):
    with pytest.raises(ValueError):
        stress(object(), np.zeros((1, 1, 3), dtype=np.uint8), duration_s=duration, rate_hz=rate)


class StagedBackend:
    """A backend exposing per-stage times the way PersonDetectorPipeline does."""
    def __init__(self, fail_on=()):
        self.calls, self.fail_on, self.last_stage_ms = 0, fail_on, None

    def detect(self, image):
        self.calls += 1
        if self.calls in self.fail_on:
            raise RuntimeError('inference failed')
        self.last_stage_ms = {'preprocess': 1., 'inference': 10. * self.calls,
                              'decode': 2., 'end_to_end': 3. + 10. * self.calls}
        return []


def test_sequential_measurement_reports_stage_and_end_to_end_percentiles():
    from track_fly.detector_benchmark import measure_stages
    backend = StagedBackend()
    report = measure_stages(backend, np.zeros((4, 4, 3), dtype=np.uint8), iterations=20, warmup=5)
    assert backend.calls == 25 and report['iterations'] == 20 and report['warmup_calls'] == 5
    assert report['detections_in_last_call'] == 0
    assert report['preprocess_ms'] == {'p50': 1., 'p95': 1., 'max': 1.}
    assert report['decode_ms']['p95'] == 2.
    # Calls 6..25 after the warm-up: 60..250 ms of "inference".
    assert report['inference_ms']['p50'] == pytest.approx(155.)
    assert report['inference_ms']['p95'] == pytest.approx(240.5)
    assert report['inference_ms']['max'] == 250.
    assert 0 <= report['end_to_end_ms']['p50'] <= report['end_to_end_ms']['p95'] <= report['end_to_end_ms']['max']
    # Backends without stage times still get the whole-call latency.
    plain = measure_stages(SimpleBackend(), np.zeros((4, 4, 3), dtype=np.uint8), iterations=3, warmup=0)
    assert plain['end_to_end_ms'] is not None and plain['inference_ms'] is None
    for bad in (dict(iterations=0), dict(iterations=2.5), dict(warmup=-1)):
        with pytest.raises(ValueError):
            measure_stages(backend, np.zeros((4, 4, 3), dtype=np.uint8), **bad)


class SimpleBackend:
    def detect(self, image):
        return []


def test_worker_run_reports_results_per_second_drops_and_successful_stage_times():
    backend = StagedBackend(fail_on=(2,))
    result = stress(backend, np.zeros((8, 8, 3), dtype=np.uint8),
                    duration_s=.3, rate_hz=50., shutdown_timeout_s=1.)
    worker = result['worker']
    assert worker['failed'] == 1 and result['observed_errors'] <= 1
    assert result['dropped_frames'] == worker['dropped_pending']
    assert result['successful_results_per_second'] == pytest.approx(
        result['successful_results_consumed'] / result['elapsed_including_drain_s'])
    assert 0 < result['successful_results_per_second'] <= 50.
    stages = result['backend_stage_ms']
    assert set(stages) == {'preprocess_ms', 'inference_ms', 'decode_ms'}
    assert stages['preprocess_ms']['p50'] == 1. and stages['decode_ms']['max'] == 2.
    assert stages['inference_ms']['max'] == 10. * backend.calls


def test_failed_call_is_timed_but_adds_no_stale_stage_times():
    from track_fly.detector_benchmark import _TimedBackend
    timed = _TimedBackend(StagedBackend(fail_on=(2,)))
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    timed.detect(image)
    with pytest.raises(RuntimeError):
        timed.detect(image)
    timed.detect(image)
    assert len(timed.durations_ms) == 3
    assert timed.stages_ms['inference'] == [10., 30.]
    assert timed.summary()['decode_ms'] == {'p50': 2., 'p95': 2., 'max': 2.}
