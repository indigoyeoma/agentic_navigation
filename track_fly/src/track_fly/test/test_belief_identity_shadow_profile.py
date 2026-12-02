"""The adversarial identity scenarios again, with the shadow profile's belief options on.

``shadow.launch.py`` (``partial_views:=true``) enables the belief extensions:
lower confidence while tracking, direction-only updates, LiDAR support, a
growing 20 s search and the anchor match in the lost search. None of them may
let a bystander capture the selected track. The scenarios and their helpers are
those of ``test_belief_identity_protection.py``.
"""
import math

import pytest

from track_fly.belief import BeliefConfig, appearance_distance
from track_fly.types import PersonMeasurement
from test_belief_identity_protection import STRANGER, TARGET, Scene, beside, crossing, look

PROFILE = BeliefConfig(auto_reacquire_lost=True, lost_search_window_ns=20_000_000_000,
                       lost_search_growth_m_s=.5, lost_search_max_radius_m=8., track_min_confidence=.45,
                       bearing_updates=True, lidar_support_max_ns=10_000_000_000, lost_search_anchor_match=True)


@pytest.mark.parametrize('hidden_frames', [1, 3, 10])
@pytest.mark.parametrize('seen_before', [False, True])
@pytest.mark.parametrize('distance', [.60, .40])
def test_crossing_bystander_cannot_capture_with_the_profile(distance, seen_before, hidden_frames):
    scene = crossing(hidden_frames, look(distance), seen_before=seen_before, config=PROFILE)
    assert scene.captured == [] and 'lost' not in scene.statuses
    assert scene.resumed_after == 3 and scene.worst_error_m < .1
    assert scene.tracker.estimate.track_id == 1


@pytest.mark.parametrize('hidden_frames', [1, 3, 10])
@pytest.mark.parametrize('distance', [.15, .05])
def test_similar_bystander_beside_cannot_capture_with_the_profile(hidden_frames, distance):
    scene = beside(hidden_frames, look(distance), config=PROFILE)
    assert scene.captured == [] and 'lost' not in scene.statuses
    assert scene.resumed_after == 3 and scene.worst_error_m < .1


@pytest.mark.parametrize('step', [.03, .01, .005])
def test_gradually_changing_impostor_cannot_drag_the_identity_away_with_the_profile(step):
    scene = Scene(config=PROFILE)
    scene.select()
    assert scene.track(14).status == 'tracking'
    bound = PROFILE.anchor_appearance_threshold
    full = appearance_distance(TARGET, STRANGER)
    accepted = 0.
    for k in range(1, 301):
        distance = min(k*step, full)
        before = scene.tracker.estimate.last_observed_ns
        estimate = scene.step(target=None, others=[((0., 0., 0.), look(distance) if distance < full else STRANGER)])
        if estimate.last_observed_ns != before:
            accepted = distance
    assert accepted <= bound and scene.tracker.estimate.status == 'lost'
    assert appearance_distance(TARGET, scene.tracker.estimate.appearance) <= bound


def test_weak_detections_of_a_stranger_beside_a_hidden_target_cannot_capture():
    """The 0.45 maintenance confidence does not let a weak stranger take over."""
    scene = Scene(config=PROFILE)
    scene.select()
    assert scene.track(14).status == 'tracking'
    for _ in range(10):
        scene.frame += 1
        x, y, z = scene.truth()
        weak = PersonMeasurement(scene.stamp, 'world', (x, y+.5, z), scene.variance, look(.40), .5,
                                 (10., 10., 30., 60.))
        before = scene.tracker.estimate.last_observed_ns
        estimate = scene.tracker.update([weak], scene.stamp, stamp_ns=scene.stamp)
        assert estimate.last_observed_ns == before
    assert scene.frames_until_tracking() == 3


def test_a_stranger_in_the_search_region_is_not_taken_for_the_lost_person():
    scene = Scene(config=PROFILE)
    scene.select()
    assert scene.track(14).status == 'tracking'
    for _ in range(60):                                        # 4 s unseen: lost, searching
        scene.step(target=None)
    assert scene.tracker.estimate.status == 'lost'
    for _ in range(30):                                        # a stranger walks through the region
        scene.frame += 1
        x, y, z = scene.truth()
        stranger = PersonMeasurement(scene.stamp, 'world', (x, y+1., z), scene.variance, look(.35), .95,
                                     (10., 10., 30., 60.))
        assert scene.tracker.update([stranger], scene.stamp, stamp_ns=scene.stamp).status == 'lost'
    assert math.isfinite(scene.tracker.estimate.position[0])
