"""Soft lock (shadow.launch.py soft_lock:=true): easier locking on again, and what it must still refuse."""
from dataclasses import replace

import pytest

from track_fly.belief import BeliefConfig
from test_belief_identity_protection import Scene, beside, crossing, look
from test_belief_identity_shadow_profile import PROFILE

SOFT = replace(PROFILE, reacquire_window_ns=1_000_000_000, position_lock_ns=3_000_000_000,
               lost_search_window_ns=120_000_000_000, lost_search_max_radius_m=25., lost_search_growth_m_s=.8)


def following(config=SOFT):
    scene = Scene(config=config)
    scene.select()
    assert scene.track(14).status == 'tracking'
    return scene


def flicker(config):
    """Hidden, then seen only every other frame (a pillar, a fence): frames until tracking, or None."""
    scene = following(config)
    for _ in range(8):
        scene.step(target=None)
    for count in range(1, 16):
        if scene.step(target=look(.1) if count % 2 else None).status == 'tracking' and count % 2:
            return count
    return None


def test_it_locks_on_through_flicker_where_the_strict_rules_do_not():
    assert flicker(SOFT) is not None and flicker(SOFT) <= 8
    assert flicker(PROFILE) is None


def test_a_half_hidden_person_where_they_should_be_is_taken_back():
    for config, expected in ((SOFT, True), (PROFILE, False)):
        scene = following(config)
        for _ in range(8):
            scene.step(target=None)
        states = [scene.step(target=look(.35)).status for _ in range(8)]
        assert ('tracking' in states) is expected


def test_they_are_taken_back_long_after_the_strict_search_gave_up():
    for config, expected in ((SOFT, True), (PROFILE, False)):
        scene = following(config)
        for _ in range(400):                                   # 26 s
            scene.frame += 1
            scene.tracker.update([], scene.stamp, stamp_ns=scene.stamp)
        scene.statuses.clear()
        states = [scene.step().status for _ in range(6)]
        assert ('tracking' in states) is expected


@pytest.mark.parametrize('hidden_frames', [1, 3, 10])
@pytest.mark.parametrize('seen_before', [False, True])
@pytest.mark.parametrize('distance', [.60, .40, .35])
def test_a_crossing_bystander_is_not_taken(distance, seen_before, hidden_frames):
    scene = crossing(hidden_frames, look(distance), seen_before=seen_before, config=SOFT)
    assert scene.captured == [] and scene.tracker.estimate.track_id == 1


@pytest.mark.parametrize('hidden_frames', [1, 3, 10])
@pytest.mark.parametrize('distance', [.15, .05])
def test_a_similar_bystander_seen_beside_them_is_not_taken(hidden_frames, distance):
    assert beside(hidden_frames, look(distance), config=SOFT).captured == []


def test_a_differently_dressed_stranger_on_the_spot_is_not_taken():
    scene = following()
    for _ in range(40):
        scene.step(target=None, others=[((0., 0., 0.), look(.45))])
    assert scene.captured == []


def test_two_people_on_the_spot_need_the_strict_rules():
    scene = following()
    for _ in range(10):
        scene.step(target=None, others=[((0., .3, 0.), look(.35)), ((0., -.3, 0.), look(.36))])
    assert scene.captured == []


def test_the_known_price_a_somewhat_similar_stranger_walking_exactly_like_them_is_taken():
    """What soft_lock:=false protects against: alone, on the spot, same pace, half similar."""
    soft, strict = following(), following(PROFILE)
    for _ in range(12):
        for scene in (soft, strict):
            scene.step(target=None, others=[((0., 0., 0.), look(.35))])
    assert soft.captured and not strict.captured


def test_the_strict_rules_stay_the_default_of_the_tracker():
    assert BeliefConfig().reacquire_window_ns == BeliefConfig().position_lock_ns == 0
    for bad in ({'reacquire_window_ns': -1}, {'position_lock_ns': 4_000_000_000}, {'position_lock_radius_m': 5.}):
        with pytest.raises(ValueError):
            BeliefConfig(**bad)
