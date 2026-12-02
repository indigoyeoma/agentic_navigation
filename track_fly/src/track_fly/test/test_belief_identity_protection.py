"""Adversarial identity regressions: a bystander must not capture the selected track.

Synthetic, deterministic belief replays. They exercise association rules only;
they say nothing about what a real detector or descriptor produces. Distances
are Hellinger distances between 24-bin RGB histograms, as in the pipelines.

A track counts as captured when the belief is updated from a frame in which the
selected person was not observed, or when it ends up following the bystander.
"""
import math

import numpy as np
import pytest

from track_fly.belief import BeliefConfig, BeliefTracker, appearance_distance
from track_fly.types import PersonMeasurement


NS = 1_000_000_000
PERIOD_NS = 66_000_000      # 15 Hz, the frame interval of the recorded fixture
TARGET_SPEED_M_S = .7       # the course's normal walking peak
BYSTANDER_SPEED_M_S = 1.4
RGBD = (.04, .04, .04)      # depth.py variance: 0.2 m per axis
FAR_RGB = (2.25, 2.25, .0425)   # flat-ground estimate at its 1.5 m planar limit
# Opt-in: observations between the confident bound (.30) and .45 may update the
# belief after three consecutive agreeing frames. Off by default.
MARGINAL_BAND = BeliefConfig(appearance_threshold=.45)


def histogram(*peaks):
    """Three 8-bin channel histograms with most mass in the given bins."""
    values = np.full(24, .004)
    for index, mass in peaks:
        values[index] += mass
    return tuple(map(float, values/values.sum()))


TARGET = histogram((1, .25), (2, .08), (10, .22), (11, .11), (18, .2), (19, .13))
STRANGER = histogram((5, .3), (6, .03), (14, .3), (15, .03), (21, .3), (22, .03))


def look(distance, start=TARGET, toward=STRANGER):
    """Descriptor at a chosen Hellinger distance from `start`, on the way to `toward`."""
    a, b = np.asarray(start), np.asarray(toward)
    mix = lambda w: tuple(map(float, ((1-w)*a+w*b)/((1-w)*a+w*b).sum()))
    low, high = 0., 1.
    assert appearance_distance(start, mix(1.)) >= distance
    for _ in range(60):
        middle = (low+high)/2
        if appearance_distance(start, mix(middle)) < distance:
            low = middle
        else:
            high = middle
    return mix(high)


class Scene:
    """The selected person walks in a straight line; tests add and hide detections."""
    def __init__(self, config=BeliefConfig(), variance=RGBD, period_ns=PERIOD_NS, jitter_m=0.):
        self.tracker = BeliefTracker(config)
        self.variance, self.period_ns, self.jitter_m = variance, period_ns, jitter_m
        self.frame = 0
        self.captured = []        # frames whose update did not come from the target
        self.worst_error_m = 0.
        self.statuses = []

    @property
    def stamp(self):
        return NS + self.frame*self.period_ns

    def truth(self):
        return (TARGET_SPEED_M_S*self.frame*self.period_ns*1e-9, 0., 1.)

    def person(self, offset=(0., 0., 0.), appearance=TARGET, phase=0.):
        x, y, z = self.truth()
        # Deterministic measurement error, different for each person.
        jx = self.jitter_m*math.sin(1.7*self.frame+phase)
        jy = self.jitter_m*math.cos(2.3*self.frame+2*phase)
        return PersonMeasurement(self.stamp, 'world', (x+offset[0]+jx, y+offset[1]+jy, z+offset[2]),
                                 self.variance, appearance, .9, (10., 10., 30., 60.))

    def select(self, others=None):
        if others is None:
            return self.tracker.initialize(self.person(), self.stamp)
        batch = [self.person(offset, appearance, phase=1.+i) for i, (offset, appearance) in enumerate(others)]
        return self.tracker.initialize(self.person(), self.stamp, others=batch)

    def step(self, target=TARGET, others=()):
        """One frame. `target` is the target's descriptor, or None when it is not detected.

        `others` are (offset from the target's true position, descriptor).
        """
        self.frame += 1
        before = self.tracker.estimate.last_observed_ns
        batch = [self.person(offset, appearance, phase=1.+i) for i, (offset, appearance) in enumerate(others)]
        if target is not None:
            batch.append(self.person(appearance=target))
        estimate = self.tracker.update(batch, self.stamp, stamp_ns=self.stamp)
        if target is None and estimate.last_observed_ns != before:
            self.captured.append(self.frame)
        self.worst_error_m = max(self.worst_error_m, math.dist(estimate.position[:2], self.truth()[:2]))
        self.statuses.append(estimate.status)
        return estimate

    def track(self, frames, others=()):
        for _ in range(frames):
            estimate = self.step(others=others)
        return estimate

    def frames_until_tracking(self, others=(), limit=8):
        """Frames with the target visible again until status returns to tracking."""
        for count in range(1, limit+1):
            if self.step(others=others).status == 'tracking':
                return count
        return None


def started(**scene_options):
    scene = Scene(**scene_options)
    scene.select()
    assert scene.track(14).status == 'tracking'
    return scene


def crossing(hidden_frames, bystander, *, seen_before, config=BeliefConfig()):
    """A bystander walks across the target's path while the target is undetected."""
    scene = started(config=config)
    step_m = BYSTANDER_SPEED_M_S*scene.period_ns*1e-9
    first = -(hidden_frames-1)/2      # centred on the predicted position
    at = lambda k: [((0., (first+k)*step_m, 0.), bystander)]
    if seen_before:
        for k in range(-5, 0):
            scene.step(others=at(k))
    for k in range(hidden_frames):
        scene.step(target=None, others=at(k))
    scene.resumed_after = scene.frames_until_tracking(others=at(hidden_frames+1))
    return scene


def beside(hidden_frames, bystander, *, offset_m=.6, known_at_selection=False, **scene_options):
    """A bystander walks next to the target, which then goes undetected."""
    other = [((0., offset_m, 0.), bystander)]
    scene = Scene(**scene_options)
    scene.select(others=other if known_at_selection else None)
    assert scene.track(14, others=other).status == 'tracking'
    for _ in range(hidden_frames):
        scene.step(target=None, others=other)
    scene.resumed_after = scene.frames_until_tracking(others=other)
    return scene


def poisoned(step, frames=300):
    """An impostor replaces the target and changes appearance a little every frame."""
    scene = started()
    scene.accepted_distance = 0.     # farthest impostor look that updated the belief
    scene.worst_drift = 0.
    full = appearance_distance(TARGET, STRANGER)
    for k in range(1, frames+1):
        distance = min(k*step, full)
        before = scene.tracker.estimate.last_observed_ns
        estimate = scene.step(target=None, others=[((0., 0., 0.), look(distance) if distance < full else STRANGER)])
        if estimate.last_observed_ns != before:
            scene.accepted_distance = distance
        scene.worst_drift = max(scene.worst_drift, appearance_distance(TARGET, estimate.appearance))
    return scene


# (a) Bystander crossing the predicted position while the target is undetected.

@pytest.mark.parametrize('hidden_frames', [1, 3, 10])
@pytest.mark.parametrize('seen_before', [False, True])
@pytest.mark.parametrize('distance', [.60, .40])
def test_differently_dressed_bystander_crossing_cannot_capture(distance, seen_before, hidden_frames):
    # Distance .40 passed the previous single-frame gate (.45); .60 did not.
    scene = crossing(hidden_frames, look(distance), seen_before=seen_before)
    assert scene.captured == [] and 'lost' not in scene.statuses
    assert scene.resumed_after == 3 and scene.worst_error_m < .1
    assert appearance_distance(TARGET, scene.tracker.estimate.appearance) < .01
    assert scene.tracker.estimate.track_id == 1


@pytest.mark.parametrize('hidden_frames', [1, 3, 10])
def test_marginal_band_bystander_seen_approaching_cannot_capture(hidden_frames):
    # Even with the marginal band enabled, a bystander that was observed next
    # to the target is a remembered other person, however long it stays.
    scene = crossing(hidden_frames, look(.40), seen_before=True, config=MARGINAL_BAND)
    assert scene.captured == [] and 'lost' not in scene.statuses
    assert scene.resumed_after == 3 and scene.worst_error_m < .1


@pytest.mark.parametrize('hidden_frames', [1, 2])
def test_marginal_band_unseen_bystander_is_held_for_one_or_two_frames(hidden_frames):
    scene = crossing(hidden_frames, look(.40), seen_before=False, config=MARGINAL_BAND)
    # The held frames count toward the run, so the target's own observation
    # completes it sooner than after an empty dropout.
    assert scene.captured == [] and scene.resumed_after == 3-hidden_frames and scene.worst_error_m < .1


def test_marginal_band_accepts_a_persistent_unseen_stranger():
    # Why the band is off by default: nothing separates a never-seen stranger
    # inside it, standing where the target is expected, from the target itself.
    scene = crossing(3, look(.40), seen_before=False, config=MARGINAL_BAND)
    assert len(scene.captured) == 1
    assert crossing(3, look(.40), seen_before=False).captured == []


# (b) Similar-but-not-identical bystander standing next to the target.

@pytest.mark.parametrize('known_at_selection', [False, True])
def test_similar_bystander_beside_a_visible_target_changes_nothing(known_at_selection):
    scene = beside(0, look(.15), known_at_selection=known_at_selection)
    scene.track(40, others=[((0., .6, 0.), look(.15))])
    assert set(scene.statuses) == {'acquiring', 'tracking'} and scene.worst_error_m < .05
    # The template does not learn while another person is inside the gate.
    assert scene.tracker.association_state()['association_template_drift'] == pytest.approx(0., abs=1e-6)
    assert scene.tracker.association_state()['association_competitors'] == 1


@pytest.mark.parametrize('hidden_frames', [1, 3, 10])
@pytest.mark.parametrize('distance', [.15, .05])
def test_similar_bystander_beside_cannot_capture_during_target_dropout(hidden_frames, distance):
    scene = beside(hidden_frames, look(distance))
    assert scene.captured == [] and 'lost' not in scene.statuses
    assert scene.resumed_after == 3 and scene.worst_error_m < .1
    assert scene.tracker.estimate.track_id == 1


def test_similar_bystander_beside_cannot_capture_a_flickering_target():
    other = [((0., .6, 0.), look(.15))]
    scene = beside(0, look(.15))
    for _ in range(12):
        scene.step(target=None, others=other)
        scene.step(others=other)
    assert scene.captured == [] and 'lost' not in scene.statuses and scene.worst_error_m < .1
    assert scene.frames_until_tracking(others=other) == 2   # the run began on the last flicker frame


# (c) Slow template poisoning.

@pytest.mark.parametrize('step', [.03, .01, .005, .002])
def test_gradually_changing_impostor_cannot_drag_the_identity_away(step):
    scene = poisoned(step)
    bound = BeliefConfig().anchor_appearance_threshold
    # Nothing farther from the selection-time descriptor than the anchor bound
    # ever updated the belief, the template stayed inside that bound, and the
    # impostor's real appearance ends in loss rather than in a followed track.
    assert scene.accepted_distance <= bound
    assert scene.worst_drift <= bound
    assert scene.tracker.estimate.status == 'lost'
    assert appearance_distance(TARGET, STRANGER) > .7


def test_template_learns_slowly_and_only_from_clean_confident_frames():
    config = BeliefConfig()
    drift = lambda scene: scene.tracker.association_state()['association_template_drift']
    clean = started()
    assert drift(clean) == pytest.approx(0., abs=1e-6)
    clean.step(target=look(.10))
    # One 66 ms frame carries weight 1-exp(-0.066/1.3), about .05.
    weight = 1-math.exp(-PERIOD_NS*1e-9/config.template_time_constant_s)
    mixed = lambda w, other: tuple((1-w)*a+w*b for a, b in zip(TARGET, other))
    expected = appearance_distance(TARGET, mixed(weight, look(.10)))
    assert .049 < weight < .051 and drift(clean) == pytest.approx(expected, abs=1e-6) and .001 < expected < .10*.3
    unchanged = pytest.approx(0., abs=1e-6)
    # Any confident match teaches, so a lone person's gradual change is followed.
    far = started()
    assert far.step(target=look(.28)).status == 'tracking'
    assert drift(far) == pytest.approx(appearance_distance(TARGET, mixed(weight, look(.28))), abs=1e-6)
    # After a gap the update weighs more, but never more than template_max_step.
    sparse = started()
    for _ in range(20):
        sparse.step(target=None)
    for _ in range(3):
        sparse.step(target=look(.10))
    assert sparse.statuses[-1] == 'tracking'
    assert drift(sparse) == pytest.approx(appearance_distance(TARGET, mixed(config.template_max_step, look(.10))), abs=1e-6)
    # Another detection inside the position gate.
    crowded = started()
    assert crowded.step(target=look(.10), others=[((0., .7, 0.), STRANGER)]).status == 'tracking'
    assert drift(crowded) == unchanged
    # Outside the inner position bound: 0.66 m against a 0.335 m deviation.
    jump = started()
    jump.frame += 1
    shifted = jump.person(offset=(0., .66, 0.), appearance=look(.10))
    assert jump.tracker.update([shifted], jump.stamp).status == 'tracking'
    state = jump.tracker.association_state()
    assert config.template_update_sigma < state['association_innovation_sigma'] < config.association_sigma
    assert drift(jump) == unchanged


def test_anchor_bounds_what_an_adapted_template_can_accept():
    # The target's look drifts slowly and legitimately; the template follows.
    scene = started()
    for k in range(1, 121):
        assert scene.step(target=look(min(.004*k, .40))).status == 'tracking'
    state = scene.tracker.association_state()
    assert .3 < state['association_template_drift'] <= .40
    # Close to the adapted template, but too far from the selected person.
    assert scene.step(target=look(.50)).status == 'predicted'
    state = scene.tracker.association_state()
    assert state['association_appearance_distance'] < BeliefConfig().reacquire_appearance_threshold
    assert state['association_anchor_distance'] > BeliefConfig().anchor_appearance_threshold
    assert state['association_outcome'] == 'no_candidate'


# (d) Large measurement uncertainty.

def far_scene():
    scene = started(variance=FAR_RGB, jitter_m=.3)
    state = scene.tracker.association_state()
    assert state['association_gate_radius_m'] > 5.
    assert state['association_appearance_limit'] == pytest.approx(.25)
    return scene


@pytest.mark.parametrize('hidden_frames', [1, 3, 10])
def test_wide_gate_rejects_a_bystander_one_metre_away_that_the_old_gate_accepted(hidden_frames):
    scene = far_scene()
    other = [((0., 1., 0.), look(.40))]
    for _ in range(hidden_frames):
        scene.step(target=None, others=other)
        assert scene.tracker.association_state()['association_outcome'] == 'no_candidate'
    # Pure prediction throughout; then the usual three consecutive frames,
    # more when the 0.3 m measurement error breaks the run's consistency.
    assert scene.captured == [] and 3 <= scene.frames_until_tracking() <= 5


@pytest.mark.parametrize('hidden_frames', [1, 3, 10])
def test_wide_gate_similar_bystander_one_metre_away_cannot_capture(hidden_frames):
    scene = beside(hidden_frames, look(.15), offset_m=1., variance=FAR_RGB, jitter_m=.3)
    assert scene.captured == [] and 'lost' not in scene.statuses
    assert scene.resumed_after is not None


def test_gate_compensation_is_continuous_between_narrow_and_wide():
    tracker = BeliefTracker()
    assert tracker._appearance_scale(1.2) == 1. and tracker._appearance_scale(1.5) == 1.
    assert tracker._appearance_scale(2.25) == pytest.approx(1-.5*(1-.25/.30))
    assert tracker._appearance_scale(3.) == pytest.approx(.25/.30) and tracker._appearance_scale(9.) == pytest.approx(.25/.30)
    # The optional marginal band shrinks by the same factor.
    assert BeliefTracker(MARGINAL_BAND)._appearance_scale(3.) == pytest.approx(.25/.30)


# Missing descriptors fail closed in every state.

def test_detection_without_descriptor_is_never_the_selected_person():
    scene = Scene()
    with pytest.raises(ValueError, match='appearance descriptor'):
        scene.tracker.initialize(scene.person(appearance=()), scene.stamp)
    assert scene.tracker.estimate is None
    with pytest.raises(ValueError):
        BeliefConfig(require_appearance_for_reacquire=False)
    # While acquiring.
    scene = Scene()
    scene.select()
    assert scene.step(target=()).status == 'acquiring'
    assert scene.tracker.estimate.last_observed_ns == NS
    # While tracking: the exact predicted position, repeatedly.
    scene = started()
    seen = scene.tracker.estimate.last_observed_ns
    for _ in range(6):
        assert scene.step(target=()).status == 'predicted'
        assert scene.tracker.association_state()['association_outcome'] == 'no_candidate'
    assert scene.tracker.estimate.last_observed_ns == seen
    assert scene.frames_until_tracking() == 3


# Promptness: what the confirmation rule costs the real target.

@pytest.mark.parametrize('period_ns', [PERIOD_NS, 100_000_000])
@pytest.mark.parametrize('hidden_frames', [1, 2, 3])
def test_target_is_reaccepted_on_the_third_frame_after_a_short_dropout(hidden_frames, period_ns):
    scene = started(period_ns=period_ns)
    for _ in range(hidden_frames):
        assert scene.step(target=None).status == 'predicted'
    assert scene.frames_until_tracking() == 3
    assert scene.worst_error_m < .05 and scene.tracker.estimate.track_id == 1


def test_marginal_appearance_counts_as_a_missed_frame_by_default():
    scene = started()
    seen = scene.tracker.estimate.last_observed_ns
    for _ in range(6):
        estimate = scene.step(target=look(.38))     # accepted on one frame before this change
        assert estimate.status == 'predicted' and estimate.last_observed_ns == seen
        state = scene.tracker.association_state()
        assert state['association_outcome'] == 'no_candidate'
        assert state['association_appearance_distance'] == pytest.approx(.38, abs=1e-3)
        assert state['association_appearance_limit'] == pytest.approx(.30, abs=.01)
    assert scene.frames_until_tracking() == 3


@pytest.mark.parametrize('period_ns', [PERIOD_NS, 100_000_000, 200_000_000])
def test_marginal_band_is_confirmed_over_three_consecutive_frames(period_ns):
    scene = started(config=MARGINAL_BAND, period_ns=period_ns)
    seen = scene.tracker.estimate.last_observed_ns
    for expected in ('predicted', 'predicted', 'tracking'):
        estimate = scene.step(target=look(.38))
        assert estimate.status == expected
        held = scene.tracker.association_state()['association_held_for_confirmation']
        assert held is (expected == 'predicted')
        assert (estimate.last_observed_ns == seen) is (expected == 'predicted')
    # Accepted for position only: a marginal frame never teaches the template.
    assert scene.tracker.association_state()['association_template_drift'] == pytest.approx(0., abs=1e-6)
    # A break in the run starts the stricter recovery, which a marginal look fails.
    scene.step(target=look(.38))
    scene.step(target=None)
    for _ in range(4):
        assert scene.step(target=look(.38)).status == 'predicted'
    assert scene.frames_until_tracking() == 3


def test_association_quality_is_reported_for_each_outcome():
    scene = Scene()
    assert scene.tracker.association_state()['association_outcome'] == 'none'
    scene.select()
    scene.track(14)
    state = scene.tracker.association_state()
    assert state['association_outcome'] == 'updated' and state['association_consecutive_updates'] == 14
    assert state['association_stamp_ns'] == scene.stamp and state['association_competitors'] == 0
    assert state['association_appearance_distance'] == pytest.approx(0., abs=1e-6)
    assert state['association_gate_radius_m'] == pytest.approx(1.2, abs=.1)
    assert state['association_appearance_limit'] == pytest.approx(.30)
    scene.step(target=None)
    state = scene.tracker.association_state()
    assert state['association_outcome'] == 'no_candidate' and state['association_consecutive_updates'] == 0
    assert state['association_appearance_distance'] is None
    scene.step()
    state = scene.tracker.association_state()
    assert state['association_outcome'] == 'held' and state['association_pending_matches'] == 1
    assert state['association_appearance_limit'] == pytest.approx(.30)
    scene.frames_until_tracking()
    scene.step(others=[((0., .02, 0.), TARGET)])
    state = scene.tracker.association_state()
    assert state['association_outcome'] == 'ambiguous' and state['association_competitors'] == 1
    assert scene.tracker.estimate.status == 'lost'
    scene.step()
    assert scene.tracker.association_state()['association_outcome'] == 'lost'


def test_invalid_protection_limits_are_rejected():
    for changes in ({'anchor_appearance_threshold': 0.}, {'anchor_appearance_threshold': 1.5},
                    {'template_time_constant_s': .3}, {'template_max_step': 1.5},
                    {'template_update_sigma': 4.},
                    {'narrow_gate_radius_m': 3.}, {'wide_gate_appearance_threshold': 0.},
                    {'wide_gate_appearance_threshold': 1.5}, {'known_other_memory_ns': 4_000_000_000},
                    {'known_other_memory_ns': 1.}):
        with pytest.raises(ValueError):
            BeliefConfig(**changes)
