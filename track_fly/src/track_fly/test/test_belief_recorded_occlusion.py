"""Replay real rendered-camera observations with controlled visual dropouts.

This tests the belief, not a new Gazebo flight or the full sensor/control stack.
The recorded batch clock is used as the processing clock; transport scheduling
and detector accuracy during a real pillar occlusion need separate live tests.
"""
from dataclasses import replace
import json
from pathlib import Path

import pytest

from track_fly.belief import BeliefConfig, BeliefTracker
from track_fly.types import PersonMeasurement


FIXTURE = Path(__file__).with_name('fixtures') / 'gazebo_person_measurements_run22.json'
NS = 1_000_000_000


def replay(drop_start=7*NS, drop_end=8*NS, *, appearance=None):
    data = json.loads(FIXTURE.read_text())
    tracker = BeliefTracker(BeliefConfig(frame=data['frame']))
    results = []
    for batch in data['batches']:
        source = batch['stamp_ns']
        observations = tuple(PersonMeasurement(**m) for m in batch['measurements'])
        if source == data['selection']['stamp_ns']:
            tracker.initialize(observations[data['selection']['index']], source)
            continue
        if drop_start <= source < drop_end:
            observations = ()
        elif source >= drop_end:
            # Detector IDs change across reacquisition; they cannot be used as
            # identity evidence. Preserve the recorded appearance unless the
            # test deliberately substitutes a different person's descriptor.
            observations = tuple(replace(m, detector_id='after-occlusion',
                appearance=m.appearance if appearance is None else appearance) for m in observations)
        estimate = tracker.update(observations, source, stamp_ns=source)
        results.append(estimate)
    return tracker, results


@pytest.mark.parametrize('drop_end', [8*NS, 8_250_000_000, 8_500_000_000])
def test_recorded_observations_recover_same_person_after_short_occlusion(drop_end):
    tracker, results = replay(drop_end=drop_end)
    before = max((r for r in results if r.stamp_ns < 7*NS), key=lambda r: r.stamp_ns)
    hidden = [r for r in results if 7*NS <= r.stamp_ns < drop_end]
    returned = [r for r in results if r.stamp_ns >= drop_end]
    assert before.status == 'tracking'
    assert all(r.status == 'predicted' for r in hidden)
    assert all(r.last_observed_ns == before.last_observed_ns for r in hidden)
    assert hidden[-1].position[0] > before.position[0]
    assert hidden[-1].position_variance[0] > before.position_variance[0]
    assert [r.status for r in returned[:3]] == ['predicted', 'predicted', 'tracking']
    assert returned[2].stamp_ns - returned[0].stamp_ns <= 140_000_000
    assert {r.track_id for r in results} == {before.track_id}
    assert tracker.estimate.status == 'tracking'


def test_recorded_observations_after_prolonged_loss_do_not_silently_reselect():
    tracker, results = replay(drop_end=10_500_000_000)
    expired = next(r for r in results if r.status == 'lost')
    assert expired.stamp_ns < 10_500_000_000
    returned = [r for r in results if r.stamp_ns >= 10_500_000_000]
    assert returned and all(r.status == 'lost' for r in returned)
    assert all(r.last_observed_ns == expired.last_observed_ns for r in returned)
    assert {r.track_id for r in results} == {expired.track_id}
    assert tracker.estimate.status == 'lost'


def test_recorded_motion_cannot_reacquire_with_changed_appearance():
    # A substantially different 24-bin appearance cannot replace the selected person even
    # when the candidate follows exactly the recorded person's motion.
    wrong = (0.,)*23 + (1.,)
    tracker, results = replay(appearance=wrong)
    returned = [r for r in results if r.stamp_ns >= 8*NS]
    assert returned[0].status == 'predicted'
    assert all(r.status != 'tracking' for r in returned)
    assert tracker.estimate.status == 'lost'
