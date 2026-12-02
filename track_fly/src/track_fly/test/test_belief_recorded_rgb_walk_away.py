"""Replay a live RGB-only recording of one person walking away from the vehicle.

The box histogram of a correctly tracked, lone person changes gradually with
range and viewing angle (here 0.34 from the selection frame at 11.9 m). The
identity protections must follow that change instead of ending the track.
The first version of those protections stopped the template from learning
once the distance exceeded 0.15, refused the person's observations from
17.3 s and lost the track at 18.8 s.

As with the run-22 fixture, the batch clock is used as the processing clock.
The recording ends when the person leaves the 12 m monocular range, so no
tracker can continue beyond it; this test covers the part that has positions.
"""
import json
from pathlib import Path

from track_fly.belief import BeliefConfig, BeliefTracker
from track_fly.types import PersonMeasurement


FIXTURE = Path(__file__).with_name('fixtures') / 'gazebo_rgb_walk_away_h2.json'
LOST_BEFORE_NS = 18_800_000_000       # where the first protections lost the track
REFUSED_FROM_NS = 17_267_000_000      # first observation they refused


def replay():
    data = json.loads(FIXTURE.read_text())
    tracker = BeliefTracker(BeliefConfig(frame=data['frame'], auto_reacquire_lost=True))
    rows = []
    for batch in data['batches']:
        source = batch['stamp_ns']
        observations = tuple(PersonMeasurement(**m) for m in batch['measurements'])
        if source == data['selection']['stamp_ns']:
            index = data['selection']['index']
            tracker.initialize(observations[index], source,
                               others=tuple(m for i, m in enumerate(observations) if i != index))
            continue
        estimate = tracker.update(observations, source, stamp_ns=source)
        rows.append((source, estimate, tracker.association_state(), observations))
    return tracker, rows


def test_lone_person_walking_away_is_followed_through_gradual_appearance_change():
    tracker, rows = replay()
    assert rows[0][0] < REFUSED_FROM_NS < LOST_BEFORE_NS <= rows[-1][0]
    for source, estimate, state, observations in rows:
        if source <= LOST_BEFORE_NS:
            assert estimate.status in ('acquiring', 'tracking', 'predicted'), source
        assert estimate.track_id == 1
        assert state['association_competitors'] == 0
        if any(m.position is not None for m in observations):
            # The only person in view is never refused: each observation
            # either updates the belief or counts toward a confirmation run.
            assert state['association_outcome'] in ('updated', 'held'), source
            assert state['association_appearance_distance'] < state['association_appearance_limit']
            assert state['association_anchor_distance'] < tracker.config.anchor_appearance_threshold
    positioned = [row for row in rows if any(m.position is not None for m in row[3])]
    late = [row for row in positioned if row[0] >= REFUSED_FROM_NS]
    assert len(late) >= 5 and any(row[2]['association_outcome'] == 'updated' for row in late)
    # The belief is still fed by observations after the earlier cut-off ...
    assert tracker.estimate.last_observed_ns > 17_500_000_000
    # ... because the template followed the person: it moved most of the way
    # the appearance moved, so the distance to it stayed well inside the limit
    # even at the wide-gate floor (0.25).
    worst = max(row[2]['association_appearance_distance'] for row in positioned)
    farthest = max(row[2]['association_anchor_distance'] for row in positioned)
    assert .30 < farthest < .40 and worst < .16
    assert min(row[2]['association_appearance_limit'] for row in positioned) == 0.25
    drift = rows[-1][2]['association_template_drift']
    assert .15 < drift <= farthest
