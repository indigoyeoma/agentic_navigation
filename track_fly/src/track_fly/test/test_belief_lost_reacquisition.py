"""Opt-in same-identity recovery after LOST; no blind-motion lifetime change."""
from dataclasses import replace
import json
from pathlib import Path

import pytest

from track_fly.belief import BeliefConfig,BeliefTracker
from track_fly.types import PersonMeasurement


def measurement(stamp,position,appearance=(.8,.2)):
    return PersonMeasurement(stamp,'world',position,(.01,)*3,appearance,.9,(10.,10.,30.,60.))


def confirmed_lost():
    tracker=BeliefTracker(BeliefConfig(auto_reacquire_lost=True))
    for source,x in ((10**9,0.),(1_100_000_000,.05),(1_200_000_000,.1)):
        m=measurement(source,(x,0.,1.))
        if tracker.estimate is None:tracker.initialize(m,source)
        else:tracker.update([m],source)
    result=tracker.predict(3_500_000_000)
    assert result.status=='lost' and tracker.search_state(result.stamp_ns)['selected_person_search_active']
    return tracker


@pytest.mark.parametrize('gap_end',[10_000_000_000,11_000_000_000,12_000_000_000])
def test_recorded_three_to_five_second_gaps_reacquire_same_selected_person(gap_end):
    path=Path(__file__).with_name('fixtures')/'gazebo_person_measurements_run22.json'
    data=json.loads(path.read_text())
    tracker=BeliefTracker(BeliefConfig(frame=data['frame'],auto_reacquire_lost=True))
    saw_lost=False;returned=[];identities=set()
    for batch in data['batches']:
        source=batch['stamp_ns'];observations=tuple(PersonMeasurement(**m) for m in batch['measurements'])
        if tracker.estimate is None:
            tracker.initialize(observations[data['selection']['index']],source);continue
        if 7_000_000_000<=source<gap_end:observations=()
        estimate=tracker.update(observations,source,stamp_ns=source)
        identities.add(estimate.track_id)
        if source<gap_end and estimate.status=='lost':
            saw_lost=True
            assert tracker.search_state(source)['selected_person_search_active']
        if source>=gap_end and any(m.position is not None and m.confidence>=.7 for m in observations):
            returned.append(estimate)
    assert saw_lost and identities=={1}
    assert [r.status for r in returned[:3]]==['lost','lost','tracking']
    assert returned[2].last_observed_ns==returned[2].stamp_ns
    assert not tracker.search_state(tracker.estimate.stamp_ns)['selected_person_search_active']


def test_empty_batches_candidates_and_replays_cannot_extend_search_deadline():
    tracker=confirmed_lost();deadline=tracker.search_state(3_500_000_000)['selected_person_search_deadline_ns']
    for source in (3_600_000_000,4_000_000_000):
        tracker.update([],source,stamp_ns=source)
        assert tracker.search_state(source)['selected_person_search_deadline_ns']==deadline
    tracker.predict(deadline+1)
    assert not tracker.search_state(deadline+1)['selected_person_search_active']
    center=tracker._search_center
    for offset in (100_000_000,200_000_000,300_000_000):
        source=deadline+offset
        estimate=tracker.update([measurement(source,center)],source)
        assert estimate.status=='lost' and estimate.last_observed_ns==1_200_000_000


@pytest.mark.parametrize('failure',['appearance','outside-region','low-confidence','uncertain-depth'])
def test_lost_search_rejects_distractors_and_unreliable_measurements(failure):
    tracker=confirmed_lost();center=tracker._search_center
    for index in range(3):
        source=3_600_000_000+index*100_000_000
        m=measurement(source,center)
        if failure=='appearance':m=replace(m,appearance=(.1,.9))
        if failure=='outside-region':m=replace(m,position=(center[0]+3.1,center[1],center[2]))
        if failure=='low-confidence':m=replace(m,confidence=.65)
        if failure=='uncertain-depth':m=replace(m,position_variance=(1.,)*3)
        estimate=tracker.update([m],source)
        assert estimate.status=='lost' and estimate.track_id==1
        assert estimate.last_observed_ns==1_200_000_000


def test_ambiguous_lost_search_cannot_choose_a_different_person():
    tracker=confirmed_lost();center=tracker._search_center;source=3_600_000_000
    observations=[measurement(source,(center[0],center[1]-.1,center[2])),
                  measurement(source,(center[0],center[1]+.1,center[2]))]
    assert tracker.update(observations,source).status=='lost'
    assert not tracker.search_state(source)['selected_person_search_active']
    assert 'ambiguous' in tracker.reason


def test_lost_search_requires_three_real_consistent_observations_not_predictions():
    tracker=confirmed_lost();center=tracker._search_center
    for index in range(2):
        source=3_600_000_000+index*100_000_000
        assert tracker.update([measurement(source,center)],source).status=='lost'
    assert tracker.predict(3_750_000_000).status=='lost'
    with pytest.raises(ValueError,match='replayed'):
        tracker.update([measurement(3_700_000_000,center)],3_750_000_000)
    assert tracker.update([measurement(3_800_000_000,center)],3_800_000_000).status=='tracking'
    assert tracker.estimate.track_id==1


def test_legacy_default_off_and_invalid_search_bounds():
    assert BeliefConfig().auto_reacquire_lost is False
    for changes in ({'auto_reacquire_lost':1},{'lost_search_window_ns':True},
                    {'lost_search_window_ns':121_000_000_000},{'lost_search_radius_m':6.},
                    {'lost_search_radius_m':float('nan')},
                    {'lost_search_radius_m':4.,'lost_search_max_radius_m':3.},
                    {'lost_search_growth_m_s':-.1},{'lost_search_max_radius_m':26.}):
        with pytest.raises(ValueError):BeliefConfig(**changes)
    # The shadow profile may search for up to 20 s (it was 10 s).
    assert BeliefConfig(lost_search_window_ns=20_000_000_000).lost_search_window_ns==20_000_000_000
