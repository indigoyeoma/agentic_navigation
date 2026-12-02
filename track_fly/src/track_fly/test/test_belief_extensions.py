"""Belief extensions: full covariance, lower maintenance confidence, direction-only
updates, LiDAR position support during a visual gap, growing search, part descriptors.

Every extension is off by default; the identity rules of test_belief*.py hold.
"""
import math

import numpy as np
import pytest

from track_fly.belief import (PART_BINS, BeliefConfig, BeliefTracker, appearance_distance,
                              mix_appearance)
from track_fly.types import PersonMeasurement

NS = 1_000_000_000
MS = 1_000_000
LOOK = (.8, .2)
OTHER_LOOK = (.1, .9)
CAMERA = (0., 0., 1.7)


def ranged(stamp, position, *, look=LOOK, confidence=.9, variance=.01, covariance=None):
    return PersonMeasurement(stamp, 'world', position, (variance,)*3 if covariance is None else
                             tuple(max(covariance[4*i], 1e-4) for i in range(3)) if False else (variance,)*3,
                             look, confidence, (10., 10., 30., 60.), '1', position_covariance=covariance)


def bearing(stamp, toward, *, look=LOOK, confidence=.9, origin=CAMERA):
    d = np.array(toward, dtype=float)-np.array(origin)
    d /= np.linalg.norm(d)
    return PersonMeasurement(stamp, 'world', None, (2.25,)*3, look, confidence, (10., 10., 30., 60.), '1',
                             origin, tuple(map(float, d)))


def confirmed(config=BeliefConfig(), x=5., y=0., vy=0.):
    tracker = BeliefTracker(config)
    tracker.initialize(ranged(NS, (x, y, 1.)), NS)
    for i in (1, 2, 3, 4, 5):
        t = NS+i*100*MS
        tracker.update([ranged(t, (x, y+vy*i*.1, 1.))], t)
    assert tracker.estimate.status == 'tracking'
    return tracker, NS+500*MS


# ---- full covariance -------------------------------------------------------------------------
def test_an_elongated_measurement_moves_the_estimate_across_the_ray_not_along_it():
    tracker, t = confirmed()
    before = tracker.estimate.position
    t += 100*MS
    covariance = (1., 0., 0., 0., .0025, 0., 0., 0., .04)       # range along x unsure, bearing sure
    m = PersonMeasurement(t, 'world', (6., .3, 1.), (1., 1., .04), LOOK, .9, (10., 10., 30., 60.), '1',
                          position_covariance=covariance)
    after = tracker.update([m], t).position
    moved_x, moved_y = after[0]-before[0], after[1]-before[1]
    assert moved_y > .15 and moved_x < .2                       # trusts the bearing, barely the range
    # The same reading with only its per-axis bound (1 m everywhere) hardly moves it sideways.
    tracker, t = confirmed()
    t += 100*MS
    loose = tracker.update([PersonMeasurement(t, 'world', (6., .3, 1.), (1., 1., .04), LOOK, .9,
                                              (10., 10., 30., 60.), '1')], t).position
    assert loose[1]-before[1] < moved_y/5
    # Gate: far along the ray is plausible, the same distance across it is not.
    tracker, t = confirmed()
    t += 100*MS
    along = PersonMeasurement(t, 'world', (7.5, 0., 1.), (1., 1., .04), LOOK, .9, (10., 10., 30., 60.), '1',
                              position_covariance=covariance)
    assert tracker.update([along], t).status == 'tracking'
    tracker, t = confirmed()
    t += 100*MS
    across = PersonMeasurement(t, 'world', (5., 1.5, 1.), (1., 1., .04), LOOK, .9, (10., 10., 30., 60.), '1',
                               position_covariance=covariance)
    assert tracker.update([across], t).status == 'predicted'


def test_measurement_covariance_is_validated():
    with pytest.raises(ValueError):                              # not symmetric
        PersonMeasurement(NS, 'world', (1., 0., 1.), (1., 1., 1.), LOOK, .9, (0., 0., 1., 1.),
                          position_covariance=(1., .5, 0., 0., 1., 0., 0., 0., 1.))
    with pytest.raises(ValueError):                              # not positive semi-definite
        PersonMeasurement(NS, 'world', (1., 0., 1.), (1., 1., 1.), LOOK, .9, (0., 0., 1., 1.),
                          position_covariance=(1., 2., 0., 2., 1., 0., 0., 0., 1.))
    with pytest.raises(ValueError):                              # diagonal above the per-axis bound
        PersonMeasurement(NS, 'world', (1., 0., 1.), (1., 1., 1.), LOOK, .9, (0., 0., 1., 1.),
                          position_covariance=(2., 0., 0., 0., 1., 0., 0., 0., 1.))
    with pytest.raises(ValueError):                              # a covariance without a position
        PersonMeasurement(NS, 'world', None, (1., 1., 1.), LOOK, .9, (0., 0., 1., 1.),
                          position_covariance=(1., 0., 0., 0., 1., 0., 0., 0., 1.))
    with pytest.raises(ValueError):
        PersonMeasurement(NS, 'world', (1., 0., 1.), (1., 1., 1.), LOOK, .9, (0., 0., 1., 1.), range_source='guess')


# ---- lower confidence while tracking -----------------------------------------------------------
def test_a_confirmed_track_continues_on_weaker_detections_only_when_configured():
    for config, expected in ((BeliefConfig(), 'predicted'), (BeliefConfig(track_min_confidence=.45), 'tracking')):
        tracker, t = confirmed(config)
        t += 100*MS
        assert tracker.update([ranged(t, (5., 0., 1.), confidence=.5)], t).status == expected
    # Acquisition and recovery still need the full confidence.
    with pytest.raises(ValueError):
        BeliefTracker(BeliefConfig(track_min_confidence=.45)).initialize(ranged(NS, (5., 0., 1.), confidence=.5), NS)
    tracker, t = confirmed(BeliefConfig(track_min_confidence=.45))
    t += 400*MS
    tracker.update([], t, stamp_ns=t)                             # missed: recovery
    for i in range(1, 6):
        t += 100*MS
        assert tracker.update([ranged(t, (5., 0., 1.), confidence=.5)], t).status == 'predicted'
    with pytest.raises(ValueError):
        BeliefConfig(track_min_confidence=.7)                    # above min_confidence


# ---- direction-only updates --------------------------------------------------------------------
def test_direction_only_detections_keep_a_confirmed_track_and_correct_its_bearing():
    config = BeliefConfig(bearing_updates=True)
    tracker, t = confirmed(config)
    anchor_template = tracker._appearance
    for i in range(1, 11):
        t += 100*MS
        truth = (5., .1*i, 1.)                                   # walks sideways at 1 m/s
        estimate = tracker.update([bearing(t, truth)], t)
        assert estimate.status == 'tracking'
    angle = math.atan2(estimate.position[1], estimate.position[0])
    assert angle == pytest.approx(math.atan2(1., 5.), abs=.03)
    assert tracker._appearance == anchor_template              # never learns from a range-less view
    assert tracker.support_state()['bearing_updates'] == 10
    # Without the option the same images are missed observations.
    tracker, t = confirmed()
    t += 100*MS
    assert tracker.update([bearing(t, (5., .1, 1.))], t).status == 'predicted'


def test_direction_only_updates_are_capped_and_then_recovery_is_needed():
    tracker, t = confirmed(BeliefConfig(bearing_updates=True, bearing_max_streak=3))
    statuses = []
    for i in range(5):
        t += 100*MS
        statuses.append(tracker.update([bearing(t, (5., 0., 1.))], t).status)
    assert statuses == ['tracking']*3 + ['predicted']*2
    # A ranged observation resets the streak only after the normal recovery confirmation.
    for i in range(3):
        t += 100*MS
        status = tracker.update([ranged(t, (5., 0., 1.))], t).status
    assert status == 'tracking'


@pytest.mark.parametrize('case', ['other_look', 'two_on_the_line', 'ranged_on_the_line', 'off_the_line',
                                  'low_confidence'])
def test_direction_only_updates_refuse_anything_doubtful(case):
    tracker, t = confirmed(BeliefConfig(bearing_updates=True))
    t += 100*MS
    batch = {
        'other_look': [bearing(t, (5., 0., 1.), look=OTHER_LOOK)],
        'two_on_the_line': [bearing(t, (5., 0., 1.)), bearing(t, (5.2, .02, 1.))],
        'ranged_on_the_line': [bearing(t, (5., 0., 1.)), ranged(t, (8., 0., 1.), look=OTHER_LOOK)],
        'off_the_line': [bearing(t, (5., 3., 1.))],
        'low_confidence': [bearing(t, (5., 0., 1.), confidence=.5)],
    }[case]
    assert tracker.update(batch, t).status == 'predicted'
    assert tracker.support_state()['bearing_updates'] == 0


def test_direction_only_detections_never_confirm_a_selection():
    tracker = BeliefTracker(BeliefConfig(bearing_updates=True))
    tracker.initialize(ranged(NS, (5., 0., 1.)), NS)
    for i in range(1, 6):
        t = NS+i*100*MS
        assert tracker.update([bearing(t, (5., 0., 1.))], t).status == 'acquiring'


# ---- LiDAR position support during a visual gap -----------------------------------------------------
LIDAR = BeliefConfig(lidar_support_max_ns=10*NS)


def gap(tracker, t, seconds, *, shapes=lambda t: [(5., 0.)], step_ms=100):
    """Advance with empty camera batches and LiDAR shapes; returns (t, statuses)."""
    statuses = []
    for _ in range(int(round(seconds*1000/step_ms))):
        t += step_ms*MS
        tracker.update([], t, stamp_ns=t)
        statuses.append(tracker.update_lidar(shapes(t), t, stamp_ns=t).status)
    return t, statuses


def test_lidar_shapes_are_ignored_unless_enabled():
    tracker, t = confirmed()
    t, statuses = gap(tracker, t, 4.)
    assert statuses[-1] == 'lost' and tracker.support_state()['lidar_updates'] == 0


def test_one_lidar_shape_holds_the_position_out_of_view_but_never_identity():
    tracker, t = confirmed(LIDAR)
    t, statuses = gap(tracker, t, 6.)
    assert set(statuses) == {'predicted'}                        # longer than the 3 s camera-only limit
    assert max(tracker.estimate.position_variance[:2]) < .1
    assert tracker.estimate.position[:2] == pytest.approx((5., 0.), abs=.1)
    assert tracker.support_state()['lidar_updates'] > 50
    # Coming back into view still needs three appearance-matched camera views.
    results = []
    for _ in range(3):
        t += 100*MS
        results.append(tracker.update([ranged(t, (5., 0., 1.))], t).status)
    assert results == ['predicted', 'predicted', 'tracking']


def test_lidar_support_is_capped_and_ambiguous_shapes_are_not_used():
    tracker, t = confirmed(LIDAR)
    t, statuses = gap(tracker, t, 10.5)
    assert statuses[-1] == 'lost'                                 # 10 s at most
    tracker, t = confirmed(LIDAR)
    t, statuses = gap(tracker, t, .6, shapes=lambda t: [(5., 0.), (5.5, .4)])
    assert 'several' in tracker.support_state()['lidar_note']
    t, statuses = gap(tracker, t, 3.4, shapes=lambda t: [(5., 0.), (5.5, .4)])
    assert statuses[-1] == 'lost' and tracker.support_state()['lidar_updates'] == 0
    # Far from the prediction: not the person.
    tracker, t = confirmed(LIDAR)
    t, statuses = gap(tracker, t, 4., shapes=lambda t: [(9., 3.)])
    assert statuses[-1] == 'lost'


def test_lidar_is_not_used_while_the_camera_sees_the_person_or_for_older_clouds():
    tracker, t = confirmed(LIDAR)
    t += 100*MS
    tracker.update([ranged(t, (5., 0., 1.))], t)
    before = tracker.estimate.position
    assert tracker.update_lidar([(5.5, 0.)], t+MS, stamp_ns=t+MS).position == before
    assert tracker.support_state()['lidar_updates'] == 0
    t += 400*MS
    tracker.update([], t, stamp_ns=t)
    tracker.update_lidar([(5., 0.)], t, stamp_ns=t)
    count = tracker.support_state()['lidar_updates']
    tracker.update_lidar([(5., 0.)], t+MS, stamp_ns=t-50*MS)       # older than the filter
    assert tracker.support_state()['lidar_updates'] == count
    with pytest.raises(ValueError):
        tracker.update_lidar([(5., 0.)], t+2*MS, stamp_ns=t-2*NS)  # stale
    with pytest.raises(ValueError):
        tracker.update_lidar([(math.nan, 0.)], t+3*MS, stamp_ns=t+3*MS)


# ---- growing search region --------------------------------------------------------------------------
def test_the_search_region_grows_with_time_when_configured():
    config = BeliefConfig(auto_reacquire_lost=True, lost_search_window_ns=20*NS, lost_search_growth_m_s=.5,
                          lost_search_max_radius_m=8.)
    tracker, t = confirmed(config)
    t, _ = gap(tracker, t, 3.5, shapes=lambda t: [])
    assert tracker.estimate.status == 'lost'
    state = tracker.search_state(t)
    started = state['selected_person_search_started_ns']
    assert state['selected_person_search_active'] and started <= t
    assert tracker.search_state(started)['selected_person_search_radius_m'] == pytest.approx(3.)
    assert tracker.search_state(started+6*NS)['selected_person_search_radius_m'] == pytest.approx(6.)
    assert tracker.search_state(started+19*NS)['selected_person_search_radius_m'] == pytest.approx(8.)
    # Without growth the region stays at its radius (the original behaviour).
    fixed, t = confirmed(BeliefConfig(auto_reacquire_lost=True))
    t, _ = gap(fixed, t, 3.5, shapes=lambda t: [])
    assert fixed.search_state(t+5*NS)['selected_person_search_radius_m'] == pytest.approx(3.)
    with pytest.raises(ValueError):
        BeliefConfig(lost_search_window_ns=121*NS)


# ---- body-part descriptors ------------------------------------------------------------------------
def parts(upper, lower):
    """A part descriptor from two 24-bin histograms (None = part missing)."""
    present = [p for p in (upper, lower) if p is not None]
    values = []
    for part in (upper, lower):
        if part is None:
            values += [0.]*PART_BINS
        else:
            total = sum(part)
            values += [v/total/len(present) for v in part]
    return tuple(values)


def one_hot(index, spread=0.):
    values = [spread]*PART_BINS
    values[index] += 1.
    return values


def test_part_descriptors_compare_the_parts_both_have():
    full = parts(one_hot(3), one_hot(20))
    upper_only = parts(one_hot(3), None)
    assert appearance_distance(full, full) == pytest.approx(0., abs=1e-6)
    assert appearance_distance(full, upper_only) == pytest.approx(0., abs=1e-6)
    assert appearance_distance(parts(None, one_hot(20)), upper_only) is None      # nothing in common
    near = parts(one_hot(3, .05), None)
    single = appearance_distance(full, near)
    both = appearance_distance(full, parts(one_hot(3, .05), one_hot(20, .05)))
    assert single == pytest.approx(both*math.sqrt(2.), rel=1e-6)                 # half the evidence: stricter
    assert appearance_distance(full, parts(one_hot(9), one_hot(20))) > .5        # another shirt


def test_part_templates_learn_part_by_part():
    template = parts(one_hot(3), None)
    mixed = mix_appearance(template, parts(one_hot(4), one_hot(20)), .25)
    assert sum(mixed) == pytest.approx(1.)
    assert sum(mixed[PART_BINS:]) == pytest.approx(.5)                           # adopted the legs
    assert mixed[3] > mixed[4] > 0.                                              # moved a quarter of the way
    kept = mix_appearance(parts(one_hot(3), one_hot(20)), parts(one_hot(3), None), .25)
    assert kept[20+PART_BINS] == pytest.approx(.5)                               # legs not seen: unchanged


def test_a_lost_person_can_be_found_by_matching_the_selection_when_the_template_drifted():
    """Lighting and viewpoint change along a route: the template drifts; the selection does not."""
    selected, drifted = (.8, .2), (.38, .62)
    assert appearance_distance(selected, drifted) > .25
    def run(config):
        tracker = BeliefTracker(config)
        tracker.initialize(ranged(NS, (5., 0., 1.), look=selected), NS)
        t = NS
        for i in range(1, 60):                                   # 6 s of slowly changing looks
            t += 100*MS
            mix = min(1., i/40.)
            look = (selected[0]*(1-mix)+drifted[0]*mix, selected[1]*(1-mix)+drifted[1]*mix)
            tracker.update([ranged(t, (5., 0., 1.), look=look)], t)
        assert appearance_distance(tracker._anchor, tracker._appearance) > .2
        t, _ = gap(tracker, t, 3.5, shapes=lambda t: [])
        assert tracker.estimate.status == 'lost'
        statuses = []
        for i in range(4):                                       # seen again as at the selection
            t += 100*MS
            statuses.append(tracker.update([ranged(t, (5.3, 0., 1.), look=selected)], t).status)
        return tracker, statuses
    _, legacy = run(BeliefConfig(auto_reacquire_lost=True))
    assert legacy == ['lost']*4
    tracker, found = run(BeliefConfig(auto_reacquire_lost=True, lost_search_anchor_match=True))
    assert found[-1] == 'tracking' and 'lost' in found[:2]
    assert tracker._appearance == tracker._anchor                 # the template restarts from the selection
    # Someone matching neither reference is still refused.
    tracker = BeliefTracker(BeliefConfig(auto_reacquire_lost=True, lost_search_anchor_match=True))
    tracker.initialize(ranged(NS, (5., 0., 1.), look=selected), NS)
    t = NS
    for i in range(1, 6):
        t += 100*MS
        tracker.update([ranged(t, (5., 0., 1.), look=selected)], t)
    t, _ = gap(tracker, t, 3.5, shapes=lambda t: [])
    for i in range(5):
        t += 100*MS
        assert tracker.update([ranged(t, (5.3, 0., 1.), look=OTHER_LOOK)], t).status == 'lost'
