"""Bounded single-person Kalman belief with explicit occlusion and reacquisition.

Source-time posteriors are retained separately from timer-time predictions.
Calling predict ahead of an RGB message therefore does not make that later
message appear to travel backwards through the filter. Detector IDs are never
treated as persistent target identity.

Identity rules while a selection is active:

* A detection without an appearance descriptor is never the selected person.
* Every accepted observation must match both the slowly adapting appearance
  template and the fixed selection-time anchor.
* The appearance limit shrinks as the position gate widens, because a gate
  metres wide says little about which person was observed.
* One frame updates the belief only when it follows an accepted frame, matches
  the template confidently, and is clearly better explained by the selection
  than by any other person seen in earlier frames. After a missed frame, or
  for a contested or (if enabled) marginal match, consecutive observations
  must agree first; the belief stays in prediction meanwhile.
* The template learns only from unambiguous observations well inside both gates.

Optional extensions (each off by default, so the rules above are unchanged
unless a profile enables them):

* Measurements may carry a full position covariance (image-cue ranges are
  uncertain along the viewing ray only); association and the update use it.
* ``track_min_confidence``: a confirmed track that has not missed a frame may
  be continued by a less confident detection (people seen only in part score
  lower). Acquisition and every recovery keep ``min_confidence``.
* ``bearing_updates``: a detection with no range at all can still correct the
  person's direction while tracking, if it is the only candidate along that
  ray and matches confidently. It never confirms, recovers or teaches the
  appearance template, and at most ``bearing_max_streak`` such frames in a
  row are accepted.
* ``lidar_support_max_ns``: during a visual gap, a single person-sized LiDAR
  shape inside the position gate updates the position (never identity: the
  status stays ``predicted`` and a recovery still needs camera matches). The
  gap may then last up to that long instead of ``max_occlusion_ns``.
* ``lost_search_growth_m_s``: the lost-person search region grows with time.

Body-part descriptors (``monocular.PART_DESCRIPTOR_LENGTH`` values: upper and
lower body histograms) are compared part by part over the parts both
descriptors contain; a comparison of fewer parts is held to a stricter limit.
"""
from dataclasses import dataclass
import math
import numpy as np

from .types import PersonMeasurement, TargetEstimate, valid_ns, valid_frame

PART_BINS = 24
PART_DESCRIPTOR_LENGTH = 2*PART_BINS
# Vertical variance of the person's reference point in a camera measurement
# (floor height 0.05 m and torso reference 0.2 m, as in monocular.py). LiDAR
# and direction-only updates carry no height; they restate the reference
# height with this variance so the vertical uncertainty, like the camera's,
# stays bounded (the loss bound applies to every axis).
REFERENCE_HEIGHT_VARIANCE = .05**2 + .2**2


@dataclass(frozen=True)
class BeliefConfig:
    frame: str = 'world'
    max_measurement_age_ns: int = 500_000_000
    max_occlusion_ns: int = 3_000_000_000
    observed_grace_ns: int = 250_000_000
    acquire_matches: int = 3
    reacquire_matches: int = 3
    max_speed_m_s: float = 3.
    acceleration_std_m_s2: float = 1.
    initial_velocity_std_m_s: float = 1.
    association_sigma: float = 3.5
    association_floor_m: float = .25
    ambiguity_margin: float = .25
    # Widest distance to the adaptive template that can be associated while
    # tracking (was .45). At the default it equals the confident bound below,
    # so a weaker match counts as a missed frame. A larger value opens a
    # marginal band whose observations update the belief after
    # reacquire_matches consecutive agreeing frames; a stranger inside that
    # band who stays for that many frames is then accepted.
    appearance_threshold: float = .30
    # "Confident" appearance match: required for acquisition, for recovery
    # after a missed frame, and for a single frame to update the belief.
    reacquire_appearance_threshold: float = .30
    max_position_std_m: float = 2.
    # Retained for signature compatibility only. A descriptor is required in
    # every state, so False is rejected rather than silently ignored.
    require_appearance_for_reacquire: bool = True
    min_confidence: float = .6
    auto_reacquire_lost: bool = False
    lost_search_window_ns: int = 8_000_000_000
    lost_search_radius_m: float = 3.
    lost_reacquire_appearance_threshold: float = .25
    # Fixed bound on the distance to the selection-time descriptor. It is not
    # scaled or adapted; the adaptive template can never leave this ball.
    anchor_appearance_threshold: float = .45
    # The template is an exponential average over time, not over frames: an
    # update that arrives dt after the previous one has weight
    # 1-exp(-dt/template_time_constant_s), at most template_max_step. At 15 Hz
    # this is .05 per frame (it was .1 for every accepted frame); with sparse
    # updates it still follows the gradual change of a person's box histogram
    # with range and viewing angle, about .03-.06 per second in the recorded
    # RGB-only runs. The anchor bound above is the hard stop.
    template_time_constant_s: float = 1.3
    template_max_step: float = .25
    # The template learns only from an accepted confident observation at most
    # this normalized distance from the prediction (half the association
    # gate), with no other detection inside the position gate.
    template_update_sigma: float = 1.75
    # Limits on the distance to the adaptive template are unscaled up to the
    # narrow gate radius and shrink linearly until, at the wide gate radius,
    # the confident bound equals wide_gate_appearance_threshold. Defaults: the
    # recorded RGB-D gate is 1.2-1.3 m and a 5 m RGB-only gate about 1.5 m; a
    # 3 m gate is as wide as the lost-person search region, where position no
    # longer identifies anyone and that search's appearance bound applies.
    narrow_gate_radius_m: float = 1.5
    wide_gate_radius_m: float = 3.
    wide_gate_appearance_threshold: float = .25
    # How long a detection known not to be the selected person is remembered.
    known_other_memory_ns: int = 1_000_000_000
    # ---- optional extensions; see the module docstring ---------------------------
    # None keeps min_confidence for every update.
    track_min_confidence: float | None = None
    bearing_updates: bool = False
    bearing_std_rad: float = .035
    bearing_max_streak: int = 30
    # 0 disables LiDAR position updates.
    lidar_support_max_ns: int = 0
    lidar_position_std_m: float = .2
    lidar_max_gap_ns: int = 1_000_000_000
    lost_search_growth_m_s: float = 0.
    lost_search_max_radius_m: float = 5.
    # After a long track the adaptive template can have drifted far from the
    # selection (lighting and viewpoint change along a route); a person seen
    # again from the selection-time view then fails a template-only test.
    # True: a lost-search candidate may match either the template or the
    # anchor within lost_reacquire_appearance_threshold (the anchor bound
    # always applies), and a reacquisition through the anchor restarts the
    # template from it.
    lost_search_anchor_match: bool = False
    # ---- locking on again ---------------------------------------------------------
    # 0: the reacquire_matches views must come in consecutive frames. Otherwise they
    # may come within this long: a frame with nothing to see (a pillar in between)
    # does not start the count again. A frame with a doubtful or other person does.
    reacquire_window_ns: int = 0
    # 0: off. While the visual gap is shorter than this, a detection that is the only
    # one in the image and within position_lock_radius_m of the prediction may be
    # weaker (track_min_confidence) and look more different (a half hidden person's box
    # is partly the pillar) than otherwise. It needs position_lock_matches views whose
    # fitted motion agrees with the prediction, and never teaches the template.
    position_lock_ns: int = 0
    position_lock_radius_m: float = .7
    position_lock_appearance: float = .38
    position_lock_matches: int = 4
    position_lock_velocity_m_s: float = .6

    def __post_init__(self):
        positive=(self.max_speed_m_s, self.acceleration_std_m_s2, self.initial_velocity_std_m_s,
                  self.association_sigma, self.association_floor_m, self.ambiguity_margin, self.max_position_std_m,
                  self.template_update_sigma, self.narrow_gate_radius_m, self.wide_gate_radius_m,
                  self.template_time_constant_s)
        unit=(self.appearance_threshold, self.reacquire_appearance_threshold, self.min_confidence,
              self.anchor_appearance_threshold, self.template_max_step, self.wide_gate_appearance_threshold)
        if (not valid_frame(self.frame) or
                any(type(v) is not int or v <= 0 for v in
                    (self.max_measurement_age_ns, self.max_occlusion_ns, self.observed_grace_ns,
                     self.acquire_matches, self.reacquire_matches, self.known_other_memory_ns)) or
                self.max_measurement_age_ns > 5_000_000_000 or self.max_occlusion_ns > 15_000_000_000 or
                self.observed_grace_ns > self.max_occlusion_ns or
                self.known_other_memory_ns > self.max_occlusion_ns or
                not 2 <= self.acquire_matches <= 20 or not 2 <= self.reacquire_matches <= 20 or
                any(type(v) not in (int, float) or not math.isfinite(v) or v <= 0 for v in positive) or
                any(type(v) not in (int, float) or not math.isfinite(v) or not 0 <= v <= 1 for v in unit) or
                self.require_appearance_for_reacquire is not True or
                type(self.auto_reacquire_lost) is not bool or
                type(self.lost_search_window_ns) is not int or not 0 < self.lost_search_window_ns <= 120_000_000_000 or
                type(self.lost_search_radius_m) not in (int,float) or not math.isfinite(self.lost_search_radius_m) or
                not 0 < self.lost_search_radius_m <= 5. or
                type(self.lost_reacquire_appearance_threshold) not in (int,float) or
                not math.isfinite(self.lost_reacquire_appearance_threshold) or
                not 0 < self.lost_reacquire_appearance_threshold <= 1. or
                (self.auto_reacquire_lost and self.lost_reacquire_appearance_threshold>self.reacquire_appearance_threshold) or
                # The protections may be tightened by configuration, never
                # arranged so that they stop protecting.
                not 0 < self.anchor_appearance_threshold or
                # Never faster than the previous .1 per frame at 15 Hz.
                self.template_time_constant_s < .6 or
                not self.template_update_sigma <= self.association_sigma or
                not self.narrow_gate_radius_m < self.wide_gate_radius_m or
                not 0 < self.wide_gate_appearance_threshold or
                not self._extensions_valid()):
            raise ValueError('invalid person belief configuration')

    def _extensions_valid(self):
        number = lambda v: type(v) in (int, float) and math.isfinite(v)
        return ((self.track_min_confidence is None or
                 (number(self.track_min_confidence) and 0 < self.track_min_confidence <= self.min_confidence)) and
                type(self.bearing_updates) is bool and number(self.bearing_std_rad) and
                0 < self.bearing_std_rad <= .2 and
                type(self.bearing_max_streak) is int and 1 <= self.bearing_max_streak <= 300 and
                type(self.lidar_support_max_ns) is int and 0 <= self.lidar_support_max_ns <= 15_000_000_000 and
                (self.lidar_support_max_ns == 0 or self.lidar_support_max_ns >= self.max_occlusion_ns) and
                number(self.lidar_position_std_m) and 0 < self.lidar_position_std_m <= 1. and
                type(self.lidar_max_gap_ns) is int and 0 < self.lidar_max_gap_ns <= self.max_occlusion_ns and
                number(self.lost_search_growth_m_s) and 0 <= self.lost_search_growth_m_s <= 2. and
                number(self.lost_search_max_radius_m) and
                self.lost_search_radius_m <= self.lost_search_max_radius_m <= 25. and
                type(self.lost_search_anchor_match) is bool and
                type(self.reacquire_window_ns) is int and 0 <= self.reacquire_window_ns <= 2_000_000_000 and
                type(self.position_lock_ns) is int and 0 <= self.position_lock_ns <= self.max_occlusion_ns and
                number(self.position_lock_radius_m) and 0 < self.position_lock_radius_m <= 1. and
                number(self.position_lock_appearance) and
                0 < self.position_lock_appearance <= self.anchor_appearance_threshold and
                type(self.position_lock_matches) is int and 3 <= self.position_lock_matches <= 30 and
                number(self.position_lock_velocity_m_s) and 0 < self.position_lock_velocity_m_s <= 2.)


def _parts(descriptor):
    """The body parts of a part descriptor: normalized histograms, None where missing."""
    parts=[]
    for start in (0, PART_BINS):
        part=descriptor[start:start+PART_BINS]
        mass=sum(part)
        parts.append(tuple(v/mass for v in part) if mass>1e-9 else None)
    return parts


def appearance_distance(a, b):
    """Hellinger distance between normalized descriptors; None if unavailable.

    Body-part descriptors are compared over the parts both contain (mean
    Bhattacharyya coefficient). With one part in common the distance is
    multiplied by sqrt(2): half the evidence must match more closely.
    """
    if not a or not b or len(a) != len(b):
        return None
    if len(a)==PART_DESCRIPTOR_LENGTH:
        coefficients=[sum(math.sqrt(x*y) for x,y in zip(pa,pb))
                      for pa,pb in zip(_parts(a),_parts(b)) if pa is not None and pb is not None]
        if not coefficients:
            return None
        distance=math.sqrt(max(0., min(1., 1.-sum(coefficients)/len(coefficients))))
        return min(1., distance*math.sqrt(PART_DESCRIPTOR_LENGTH/(PART_BINS*len(coefficients))))
    coefficient=sum(math.sqrt(x*y) for x,y in zip(a,b))
    return math.sqrt(max(0., min(1., 1.-coefficient)))


def mix_appearance(template, observation, weight):
    """Template moved ``weight`` of the way towards an observation (same length, unit sum).

    Body-part descriptors mix part by part: a part the observation lacks is
    kept, a part the template lacks is taken from the observation.
    """
    if len(template)==PART_DESCRIPTOR_LENGTH:
        mixed=[]
        for old,new in zip(_parts(template),_parts(observation)):
            if new is None:
                mixed.append(old)
            elif old is None:
                mixed.append(new)
            else:
                mixed.append(tuple(o*(1.-weight)+n*weight for o,n in zip(old,new)))
        present=sum(part is not None for part in mixed)
        values=[]
        for part in mixed:
            values.extend([v/present for v in part] if part is not None else [0.]*PART_BINS)
    else:
        values=np.asarray(template)*(1.-weight)+np.asarray(observation)*weight
    values=np.asarray(values,dtype=float)
    return tuple(map(float,values/values.sum()))


@dataclass(frozen=True)
class _Evidence:
    """One detection inside the position gate, scored against the selection."""
    measurement: PersonMeasurement
    innovation: float            # normalized distance from the prediction
    gate_radius_m: float         # association_sigma * largest per-axis std
    scale: float                 # appearance-limit factor for that gate width
    limit: float                 # adaptive-template limit applied in this state
    appearance: object           # distance to the adaptive template, or None
    anchor: object               # distance to the selection-time descriptor, or None
    score: float


class BeliefTracker:
    def __init__(self, config=BeliefConfig()):
        if not isinstance(config, BeliefConfig):
            raise ValueError('invalid person belief configuration type')
        self.config=config
        self._estimate=None
        self._x=self._cov=None
        self._filter_ns=self._last_input_ns=self._last_clock_ns=0
        self._track_id=0
        self._appearance=()
        self._anchor=()
        self._template_ns=0
        self._ever_confirmed=False
        self._acquire_count=0
        self._recovery=False
        # Tracking, but the latest candidate was too weak for one frame.
        self._hold=False
        self._pending=[]
        # (stamp_ns, position, appearance) of detections known not to be the
        # selected person: seen in a batch whose belief update used another
        # detection, or continuing such a detection.
        self._others=[]
        self._lock_views=[]
        self._consecutive=0
        self._association=self._blank('none')
        self._lost=False
        self._search_center=None
        self._search_deadline_ns=None
        self._search_start_ns=None
        # Camera evidence time (equal to _filter_ns unless LiDAR updates ran).
        self._visual_ns=0
        self._lidar_ns=0
        self._lidar_updates=0
        self._lidar_note='none'
        self._bearing_streak=0
        self._bearing_updates=0
        self.reason='awaiting explicit person selection'

    @property
    def estimate(self):
        return self._estimate

    @staticmethod
    def _blank(outcome, stamp_ns=None):
        return {'stamp_ns':stamp_ns,'outcome':outcome,'evidence':None,'competitors':0}

    def association_state(self):
        """JSON-ready quality of the latest association decision.

        Distances and the innovation describe the detection that was selected
        or, if none qualified, the best-scoring one inside the position gate.
        """
        state=self._association;evidence=state['evidence']
        number=lambda value:None if value is None else float(value)
        return {'association_stamp_ns':state['stamp_ns'],
                'association_outcome':state['outcome'],
                'association_held_for_confirmation':state['outcome']=='held',
                'association_consecutive_updates':self._consecutive,
                'association_pending_matches':len(self._pending),
                'association_competitors':state['competitors'],
                'association_appearance_distance':number(evidence.appearance) if evidence else None,
                'association_anchor_distance':number(evidence.anchor) if evidence else None,
                'association_appearance_limit':number(evidence.limit) if evidence else None,
                'association_innovation_sigma':number(evidence.innovation) if evidence else None,
                'association_gate_radius_m':number(evidence.gate_radius_m) if evidence else None,
                'association_template_drift':number(appearance_distance(self._anchor,self._appearance))}

    def support_state(self):
        """JSON-ready evidence other than ranged camera observations (informational)."""
        return {'last_visual_stamp_ns':self._visual_ns or None,
                'lidar_last_update_stamp_ns':self._lidar_ns or None,
                'lidar_updates':self._lidar_updates,
                'lidar_note':self._lidar_note,
                'bearing_updates':self._bearing_updates,
                'bearing_streak':self._bearing_streak}

    def _clock(self, now_ns):
        if not valid_ns(now_ns):
            raise ValueError('invalid person belief clock')
        if self._last_clock_ns and now_ns < self._last_clock_ns:
            self._lost=True
            self._search_center=self._search_deadline_ns=None
            self.reason='person belief clock reversed; explicit reinitialization required'
            if self._x is not None:
                self._estimate=self._output(self._last_clock_ns, 'lost')
            raise ValueError(self.reason)
        self._last_clock_ns=now_ns

    def _source(self, measurement, now_ns):
        if not isinstance(measurement, PersonMeasurement) or measurement.frame != self.config.frame:
            raise ValueError('person observation frame differs from the configured inertial frame')
        if not 0 <= now_ns-measurement.stamp_ns <= self.config.max_measurement_age_ns:
            raise ValueError('stale or future person measurement')

    def _predicted(self, stamp_ns):
        dt=max(0, min(stamp_ns-self._filter_ns, self.config.max_occlusion_ns))*1e-9
        transition=np.eye(6);transition[:3,3:]=np.eye(3)*dt
        q=self.config.acceleration_std_m_s2**2
        noise=np.zeros((6,6))
        for a in range(3):
            noise[a,a]=q*dt**4/4
            noise[a,a+3]=noise[a+3,a]=q*dt**3/2
            noise[a+3,a+3]=q*dt**2
        return transition@self._x, transition@self._cov@transition.T+noise

    def _output(self, now_ns, status):
        x,cov=self._predicted(now_ns)
        return TargetEstimate(now_ns,self._filter_ns,self.config.frame,
            tuple(map(float,x[:3])),tuple(map(float,x[3:])),
            tuple(map(float,np.maximum(np.diag(cov)[:3],1e-12))),
            self._appearance,self._track_id,status)

    def _usable(self, measurement, minimum=None):
        minimum=self.config.min_confidence if minimum is None else minimum
        return (measurement.position is not None and measurement.confidence>=minimum and
                max(measurement.position_variance)<=self.config.max_position_std_m**2)

    def _maintaining(self):
        """A confirmed track that has not missed a frame: may use the lower confidence."""
        return self._ever_confirmed and not self._recovery

    def _minimum_confidence(self):
        config=self.config
        if self._maintaining() and config.track_min_confidence is not None:
            return config.track_min_confidence
        return config.min_confidence

    @staticmethod
    def _covariance(measurement):
        if measurement.position_covariance is not None:
            return np.asarray(measurement.position_covariance,dtype=float).reshape(3,3)
        return np.diag(measurement.position_variance)

    def initialize(self, measurement, now_ns, *, others=()):
        """Start a new identity from one explicitly selected observation.

        `others` are the remaining detections of the selection batch. They are
        remembered as people who are not the selection.
        """
        self._clock(now_ns);self._source(measurement,now_ns)
        others=tuple(others)
        if len(others)>32:
            raise ValueError('too many person measurements')
        for other in others:
            self._source(other,now_ns)
        if measurement.position is None or measurement.confidence < self.config.min_confidence:
            raise ValueError('initialization requires a confident observed 3-D person position')
        if max(measurement.position_variance)>self.config.max_position_std_m**2:
            raise ValueError('initial person uncertainty exceeds the configured bound')
        if not measurement.appearance:
            # Without a descriptor nothing later could be compared with the
            # selected person, so no identity would exist to protect.
            raise ValueError('initialization requires an appearance descriptor')
        self._track_id+=1
        self._x=np.asarray((*measurement.position,0.,0.,0.),dtype=float)
        self._cov=np.diag((*measurement.position_variance,
            *(self.config.initial_velocity_std_m_s**2,)*3))
        if measurement.position_covariance is not None:
            self._cov[:3,:3]=self._covariance(measurement)
        self._filter_ns=self._last_input_ns=self._visual_ns=measurement.stamp_ns
        self._lidar_ns=self._lidar_updates=self._bearing_streak=self._bearing_updates=0
        self._lidar_note='none'
        self._search_start_ns=None
        self._appearance=self._anchor=measurement.appearance
        self._template_ns=measurement.stamp_ns
        self._ever_confirmed=self._lost=self._recovery=self._hold=False
        self._acquire_count=1;self._pending=[];self._lock_views=[]
        self._others=[(other.stamp_ns,other.position,other.appearance) for other in others
                      if other is not measurement and other.stamp_ns==measurement.stamp_ns and self._usable(other)]
        self._consecutive=0
        self._association=self._blank('none')
        self._search_center=self._search_deadline_ns=None
        self.reason='confirming selected person across source observations'
        self._estimate=self._output(now_ns,'acquiring')
        return self._estimate

    def _status(self, now_ns):
        if self._lost:
            return 'lost'
        if not self._ever_confirmed:
            return 'acquiring'
        if self._recovery or self._hold or now_ns-self._visual_ns>self.config.observed_grace_ns:
            return 'predicted'
        return 'tracking'

    def _lidar_supported(self, now_ns):
        """Recent LiDAR updates may extend a visual gap up to lidar_support_max_ns."""
        config=self.config
        return (config.lidar_support_max_ns>0 and self._lidar_ns>self._visual_ns and
                0<=now_ns-self._lidar_ns<=config.lidar_max_gap_ns and
                now_ns-self._visual_ns<=config.lidar_support_max_ns)

    def predict(self, now_ns):
        self._clock(now_ns)
        if self._x is None:
            return None
        # A detector or transport outage can produce no batches at all. Enter
        # recovery based on elapsed observation time, not only empty batches,
        # so the first later detection cannot silently bypass reacquisition.
        # A confirmation run that is still receiving consecutive candidates is
        # timed from its latest candidate, so its length does not depend on
        # the frame rate; it never renews the prediction lifetime below.
        evidence_ns=self._pending[-1].stamp_ns if self._hold and self._pending else self._visual_ns
        if (not self._lost and self._ever_confirmed and not self._recovery and
                now_ns-max(self._visual_ns,evidence_ns)>self.config.observed_grace_ns):
            self._recovery=True;self._hold=False
            self._pending=[];self._consecutive=0;self._bearing_streak=0
            self.reason='person observation timed out; retaining bounded prediction'
        estimate=self._output(now_ns,self._status(now_ns))
        expired=(now_ns-self._visual_ns>self.config.max_occlusion_ns and not self._lidar_supported(now_ns))
        if (not self._lost and (expired or
                max(estimate.position_variance)>self.config.max_position_std_m**2)):
            self._lost=True;self._hold=False;self._pending=[];self._consecutive=0;self._bearing_streak=0
            self.reason='person prediction expired or uncertainty exceeded its bound'
            if self.config.auto_reacquire_lost and self._ever_confirmed and self._appearance:
                # The search region is fixed when visual loss is declared.
                # Its deadline never renews from predictions or candidates.
                self._search_center=tuple(estimate.position)
                self._search_start_ns=now_ns
                self._search_deadline_ns=now_ns+self.config.lost_search_window_ns
                self.reason='searching for the selected person inside a bounded region'
            estimate=self._output(now_ns,'lost')
        if self._lost and self._search_deadline_ns is not None and now_ns>self._search_deadline_ns:
            self._pending=[]
            self.reason='selected-person search expired; explicit reselection required'
        self._estimate=estimate
        return estimate

    def search_state(self,now_ns):
        if not valid_ns(now_ns):
            raise ValueError('invalid selected-person search clock')
        active=bool(self.config.auto_reacquire_lost and self._lost and self._search_center is not None and
                    self._search_deadline_ns is not None and now_ns<=self._search_deadline_ns)
        return {'selected_person_search_active':active,
                'selected_person_search_deadline_ns':self._search_deadline_ns,
                'selected_person_search_center':list(self._search_center) if active else None,
                'selected_person_search_radius_m':self._search_radius(now_ns) if active else None,
                'selected_person_search_started_ns':self._search_start_ns if active else None}

    def _search_radius(self, stamp_ns):
        """Search radius at a time: grows from lost_search_radius_m when configured."""
        config=self.config
        start=self._search_start_ns
        elapsed=0. if start is None else max(0,stamp_ns-start)*1e-9
        return float(min(config.lost_search_max_radius_m,
                         config.lost_search_radius_m+config.lost_search_growth_m_s*elapsed))

    def _lost_search_update(self,measurements,now_ns):
        candidates=[]
        for measurement in measurements:
            if (measurement.position is None or measurement.confidence<max(.7,self.config.min_confidence) or
                    max(measurement.position_variance)>min(.5,self.config.max_position_std_m)**2):
                continue
            distance=appearance_distance(self._appearance,measurement.appearance)
            anchor=appearance_distance(self._anchor,measurement.appearance)
            if distance is None or anchor is None or anchor>self.config.anchor_appearance_threshold:
                continue
            if self.config.lost_search_anchor_match:
                distance=min(distance,anchor)
            if distance>self.config.lost_reacquire_appearance_threshold:
                continue
            if math.dist(measurement.position,self._search_center)>self._search_radius(measurement.stamp_ns):
                continue
            elapsed=(measurement.stamp_ns-self._filter_ns)*1e-9
            allowance=2*math.sqrt(max(measurement.position_variance))+self.config.association_floor_m
            if math.dist(measurement.position,self._x[:3])>self.config.max_speed_m_s*elapsed+allowance:
                continue
            candidates.append(measurement)
        if len(candidates)>1:
            self._search_center=self._search_deadline_ns=None
            self._pending=[]
            self.reason='ambiguous selected-person search; explicit reselection required'
        elif not candidates:
            if measurements:
                self._pending=[]
            else:
                self._prune_pending(now_ns)
            self.reason='searching for the selected person inside a bounded region'
        else:
            chosen=candidates[0]
            if self._pending:
                previous=self._pending[-1]
                dt=(chosen.stamp_ns-previous.stamp_ns)*1e-9
                if (dt<=0 or dt>self._pending_limit_ns()*1e-9 or
                        math.dist(chosen.position,previous.position)>
                        self.config.max_speed_m_s*dt+self.config.association_floor_m):
                    self._pending=[]
            self._pending.append(chosen)
            self.reason='confirming the same selected person after visual loss'
            if len(self._pending)>=self.config.reacquire_matches:
                times=np.array([(m.stamp_ns-self._pending[0].stamp_ns)*1e-9 for m in self._pending])
                positions=np.array([m.position for m in self._pending])
                centered=times-times.mean()
                velocity=(centered[:,None]*(positions-positions.mean(axis=0))).sum(axis=0)/float(centered@centered)
                if np.isfinite(velocity).all() and np.linalg.norm(velocity)<=self.config.max_speed_m_s:
                    # Rebuild from the three real observations, not a long
                    # blind prediction, while preserving the selected ID.
                    self._x=np.asarray((*chosen.position,*velocity),dtype=float)
                    self._cov=np.diag((*chosen.position_variance,*(self.config.initial_velocity_std_m_s**2,)*3))
                    if chosen.position_covariance is not None:
                        self._cov[:3,:3]=self._covariance(chosen)
                    self._filter_ns=self._visual_ns=chosen.stamp_ns
                    self._search_start_ns=None
                    self._bearing_streak=0
                    if self.config.lost_search_anchor_match:
                        template=appearance_distance(self._appearance,chosen.appearance)
                        anchor=appearance_distance(self._anchor,chosen.appearance)
                        if template is not None and anchor is not None and anchor<template:
                            # Found through the selection-time view: start the template again from it.
                            self._appearance=self._anchor
                            self._template_ns=chosen.stamp_ns
                    self._lost=self._recovery=self._hold=False
                    self._search_center=self._search_deadline_ns=None
                    self._consecutive=1
                    self._association=self._blank('updated',chosen.stamp_ns)
                    self.reason='same selected person reacquired after bounded search'
                else:
                    self.reason='search observations have inconsistent motion; continuing bounded search'
                self._pending=[]
        self._estimate=self._output(now_ns,'lost' if self._lost else 'tracking')
        return self._estimate

    def _pending_limit_ns(self):
        return max(self.config.max_measurement_age_ns, self.config.reacquire_window_ns)

    def _prune_pending(self, stamp_ns):
        """Views older than the window no longer count towards a confirmation."""
        window=self.config.reacquire_window_ns
        self._pending=[m for m in self._pending if stamp_ns-m.stamp_ns<=window] if window else []

    def _position_locked(self, measurements, stamp_ns):
        """The single detection that position alone makes plausible after a short gap, or None."""
        config=self.config
        if (not config.position_lock_ns or not self._ever_confirmed or len(measurements)!=1 or
                stamp_ns-self._visual_ns>config.position_lock_ns or self._others):
            return None
        measurement=measurements[0]
        minimum=config.min_confidence if config.track_min_confidence is None else config.track_min_confidence
        if not self._usable(measurement,minimum):
            return None
        predicted,_=self._predicted(stamp_ns)
        if (math.dist(measurement.position[:2],predicted[:2])>config.position_lock_radius_m or
                max(measurement.position_variance[:2])>config.position_lock_radius_m**2):
            return None
        adaptive=appearance_distance(self._appearance,measurement.appearance)
        anchor=appearance_distance(self._anchor,measurement.appearance)
        if (adaptive is None or anchor is None or min(adaptive,anchor)>config.position_lock_appearance or
                anchor>config.anchor_appearance_threshold+.1):
            return None
        return _Evidence(measurement,0.,config.position_lock_radius_m,1.,config.position_lock_appearance,
                         adaptive,anchor,2*adaptive)

    def _position_lock_agrees(self, measurement):
        """Collect the view; True once enough of them move as the person was moving."""
        config=self.config
        limit=max(config.reacquire_window_ns,config.max_measurement_age_ns)
        self._lock_views=[m for m in self._lock_views if measurement.stamp_ns-m.stamp_ns<=limit]+[measurement]
        views=self._lock_views
        if len(views)<config.position_lock_matches:
            return False
        times=np.array([(m.stamp_ns-views[0].stamp_ns)*1e-9 for m in views])
        if times[-1]<.15:
            return False
        positions=np.array([m.position[:2] for m in views])
        centered=times-times.mean()
        velocity=(centered[:,None]*(positions-positions.mean(axis=0))).sum(axis=0)/float(centered@centered)
        return bool(np.linalg.norm(velocity-self._x[3:5])<=config.position_lock_velocity_m_s)

    def _appearance_scale(self, gate_radius_m):
        """Factor on the appearance limits for a position gate this wide."""
        config=self.config
        fraction=((gate_radius_m-config.narrow_gate_radius_m)/
                  (config.wide_gate_radius_m-config.narrow_gate_radius_m))
        confident=self._confident_limit()
        floor=min(1.,config.wide_gate_appearance_threshold/confident) if confident>0 else 1.
        return 1.-min(1.,max(0.,fraction))*(1.-floor)

    def _confident_limit(self):
        return min(self.config.reacquire_appearance_threshold,self.config.appearance_threshold)

    def _candidates(self, measurements, source_ns, minimum=None):
        """Detections inside the position gate, and those that may be the selection."""
        predicted,cov=self._predicted(source_ns)
        config=self.config
        # Only an established track that has not missed a frame may consider a
        # marginal appearance match (if that band is configured at all), and
        # then only through confirmation.
        base=(config.appearance_threshold if self._ever_confirmed and not self._recovery
              else self._confident_limit())
        in_gate=[];eligible=[]
        elapsed=(source_ns-self._filter_ns)*1e-9
        for measurement in measurements:
            if not self._usable(measurement,minimum):
                continue
            difference=np.asarray(measurement.position)-predicted[:3]
            if measurement.position_covariance is not None:
                # Full covariance: an image-cue range is uncertain along the
                # viewing ray only, so the gate is long and narrow.
                combined=(cov[:3,:3]+self._covariance(measurement)+
                          config.association_floor_m**2*np.eye(3))
                combined=(combined+combined.T)/2
                innovation=float(np.sqrt(max(0.,difference@np.linalg.solve(combined,difference))))
                widest=float(np.linalg.eigvalsh(combined)[-1])
            else:
                variance=np.diag(cov)[:3]+np.asarray(measurement.position_variance)+config.association_floor_m**2
                innovation=float(np.sqrt(np.sum(difference*difference/variance)))
                widest=float(variance.max())
            if innovation>config.association_sigma:
                continue
            displacement=math.dist(measurement.position,self._x[:3])
            allowance=2*math.sqrt(max(measurement.position_variance))+config.association_floor_m
            if displacement>config.max_speed_m_s*elapsed+allowance:
                continue
            radius=config.association_sigma*math.sqrt(widest)
            scale=self._appearance_scale(radius)
            adaptive=appearance_distance(self._appearance,measurement.appearance)
            anchor=appearance_distance(self._anchor,measurement.appearance)
            evidence=_Evidence(measurement,innovation,radius,scale,base*scale,adaptive,anchor,
                               innovation+2*(1. if adaptive is None else adaptive))
            in_gate.append(evidence)
            # A missing descriptor fails the appearance gate in every state.
            if (adaptive is not None and anchor is not None and adaptive<=evidence.limit and
                    anchor<=config.anchor_appearance_threshold):
                eligible.append(evidence)
        key=lambda item:item.score
        return sorted(in_gate,key=key),sorted(eligible,key=key)

    def _other_scores(self, measurement, target_distance):
        """How well each remembered non-target detection explains a detection.

        The score has the same form as the association score: a normalized
        position distance plus twice the appearance distance. Returns sorted
        (score, appearance distance, index) for the reachable ones.
        """
        config=self.config;scores=[]
        for index,(stamp_ns,position,appearance) in enumerate(self._others):
            dt=(measurement.stamp_ns-stamp_ns)*1e-9
            if not 0<dt<=config.known_other_memory_ns*1e-9:
                continue
            distance=math.dist(measurement.position,position)
            allowance=2*math.sqrt(max(measurement.position_variance))+config.association_floor_m
            if distance>config.max_speed_m_s*dt+allowance:
                continue
            # The other person keeps moving; the allowance stops growing after
            # the grace period so that a stale position does not explain everything.
            motion=(config.max_speed_m_s*min(dt,config.observed_grace_ns*1e-9))**2
            variance=np.asarray(measurement.position_variance)+config.association_floor_m**2+motion
            difference=np.asarray(measurement.position)-np.asarray(position)
            innovation=float(np.sqrt(np.sum(difference*difference/variance)))
            descriptor=appearance_distance(appearance,measurement.appearance)
            if descriptor is None:
                # No descriptor on one side: compare positions only.
                descriptor=0. if target_distance is None else target_distance
            scores.append((innovation+2*descriptor,descriptor,index))
        return sorted(scores)

    def _other_margin(self, evidence):
        """Score by which the selection explains a candidate better than any
        remembered other person does; None when nobody remembered could."""
        scores=self._other_scores(evidence.measurement,evidence.appearance)
        return scores[0][0]-evidence.score if scores else None

    def _remember_others(self, measurements, stamp_ns, eligible, accepted, minimum=None):
        """Maintain the detections known not to be the selected person."""
        config=self.config
        scored={id(item.measurement):item for item in eligible}
        for measurement in measurements:
            if measurement is accepted or not self._usable(measurement,minimum):
                continue
            item=scored.get(id(measurement))
            target_distance=(item.appearance if item is not None else
                             appearance_distance(self._appearance,measurement.appearance))
            scores=self._other_scores(measurement,target_distance)
            record=(measurement.stamp_ns,measurement.position,measurement.appearance)
            if accepted is not None:
                # The belief was updated from a different detection in this
                # batch, so this one is certainly somebody else.
                if scores and scores[0][0]<=config.association_sigma:
                    self._others[scores[0][2]]=record
                else:
                    self._others.append(record)
            elif scores:
                # Without a simultaneous observation of the selection, only a
                # detection that clearly continues a remembered other person
                # refreshes that memory; nothing new is learned.
                score,descriptor,index=scores[0]
                clear=item is None or score+config.ambiguity_margin<item.score
                if (clear and score<=config.association_sigma and
                        (target_distance is None or descriptor<=target_distance)):
                    self._others[index]=record
        self._others=[other for other in self._others
                      if stamp_ns-other[0]<=config.known_other_memory_ns][-32:]

    def _accept(self, evidence, competitors):
        measurement=evidence.measurement
        predicted,cov=self._predicted(measurement.stamp_ns)
        observation=np.zeros((3,6));observation[:3,:3]=np.eye(3)
        variance=self._covariance(measurement)
        innovation_cov=observation@cov@observation.T+variance
        gain=np.linalg.solve(innovation_cov,(cov@observation.T).T).T
        candidate=predicted+gain@(np.asarray(measurement.position)-predicted[:3])
        # Joseph form avoids accumulating a negative covariance through roundoff.
        residual=np.eye(6)-gain@observation
        updated_cov=residual@cov@residual.T+gain@variance@gain.T
        if (not np.isfinite(candidate).all() or not np.isfinite(updated_cov).all() or
                np.linalg.norm(candidate[3:])>self.config.max_speed_m_s):
            self._lost=True;self.reason='person filter state or estimated speed is invalid'
            self._search_center=self._search_deadline_ns=None
            return False
        self._x,self._cov=candidate,updated_cov
        # A LiDAR update may already have moved the filter past this image.
        self._filter_ns=max(self._filter_ns,measurement.stamp_ns)
        self._visual_ns=max(self._visual_ns,measurement.stamp_ns)
        self._bearing_streak=0
        # The template follows gradual change. It learns from a confident
        # match (never from the optional marginal band) that had no other
        # detection inside the gate and lay well inside the position gate.
        # Every sample is within the anchor bound, and the Bhattacharyya
        # coefficient is concave, so the mixture stays within that bound of
        # the selection-time descriptor however long the adaptation runs.
        config=self.config
        if (competitors==0 and evidence.innovation<=config.template_update_sigma and
                evidence.appearance<=self._confident_limit()*evidence.scale and
                len(self._appearance)==len(measurement.appearance)):
            elapsed=max(0,measurement.stamp_ns-self._template_ns)*1e-9
            weight=min(config.template_max_step,1.-math.exp(-elapsed/config.template_time_constant_s))
            self._appearance=mix_appearance(self._appearance,measurement.appearance,weight)
            self._template_ns=measurement.stamp_ns
        return True

    def _bearing_candidate(self, measurements, stamp_ns, minimum):
        """The one range-less detection that can continue the track, or None.

        ``(measurement, normal, lateral offset, ray noise variance)``. It must
        lie in the position gate across its ray, match the template
        confidently and the anchor, and nobody else (detected now, ranged or
        not, or remembered) may be along the same line.
        """
        config=self.config
        predicted,cov=self._predicted(stamp_ns)
        found=[]
        for measurement in measurements:
            if (measurement.position is not None or measurement.bearing_origin is None or
                    measurement.confidence<minimum):
                continue
            direction=np.asarray(measurement.bearing_direction[:2],dtype=float)
            length=float(np.linalg.norm(direction))
            if length<.2:
                continue
            unit=direction/length
            normal=np.array((-unit[1],unit[0]))
            origin=np.asarray(measurement.bearing_origin[:2],dtype=float)
            relative=predicted[:2]-origin
            ahead,lateral=float(relative@unit),float(relative@normal)
            if ahead<.5:
                continue
            noise=(ahead*config.bearing_std_rad)**2
            spread=float(normal@cov[:2,:2]@normal)+noise+config.association_floor_m**2
            if abs(lateral)>config.association_sigma*math.sqrt(spread):
                continue
            half_width=config.association_sigma*math.sqrt(spread)
            scale=self._appearance_scale(half_width)
            adaptive=appearance_distance(self._appearance,measurement.appearance)
            anchor=appearance_distance(self._anchor,measurement.appearance)
            if (adaptive is None or anchor is None or adaptive>self._confident_limit()*scale or
                    anchor>config.anchor_appearance_threshold):
                continue
            def along_line(point):
                offset=np.asarray(point[:2],dtype=float)-origin
                return float(offset@unit)>0 and abs(float(offset@normal))<=half_width
            for other in measurements:
                if other is measurement:
                    continue
                if other.position is not None and along_line(other.position):
                    return None
                if other.position is None and other.bearing_origin is not None:
                    other_direction=np.asarray(other.bearing_direction[:2],dtype=float)
                    if (np.linalg.norm(other_direction)>=.2 and
                            along_line(np.asarray(other.bearing_origin[:2])+
                                       ahead*other_direction/np.linalg.norm(other_direction))):
                        return None
            if any(0<stamp_ns-stamp<=config.known_other_memory_ns and along_line(position)
                   for stamp,position,_ in self._others):
                return None
            found.append((measurement,normal,lateral,noise))
        return found[0] if len(found)==1 else None

    @staticmethod
    def _linear_update(predicted, cov, rows, innovation, noise):
        """Kalman update for measurement rows (k x 6); Joseph form."""
        spread=rows@cov@rows.T+noise
        gain=np.linalg.solve(spread,(cov@rows.T).T).T
        candidate=predicted+gain@innovation
        residual=np.eye(6)-gain@rows
        return candidate,residual@cov@residual.T+gain@noise@gain.T

    def _bearing_update(self, measurement, normal, lateral, noise):
        """The person lies on the measured ray (across-ray offset zero), at the reference height."""
        predicted,cov=self._predicted(measurement.stamp_ns)
        rows=np.zeros((2,6));rows[0,:2]=normal;rows[1,2]=1.
        candidate,updated=self._linear_update(predicted,cov,rows,np.array((-lateral,0.)),
                                              np.diag((noise,REFERENCE_HEIGHT_VARIANCE)))
        if (not np.isfinite(candidate).all() or not np.isfinite(updated).all() or
                np.linalg.norm(candidate[3:])>self.config.max_speed_m_s):
            return False
        self._x,self._cov=candidate,updated
        self._filter_ns=max(self._filter_ns,measurement.stamp_ns)
        self._visual_ns=max(self._visual_ns,measurement.stamp_ns)
        self._bearing_streak+=1;self._bearing_updates+=1
        return True

    def update_lidar(self, positions, now_ns, *, stamp_ns):
        """Position-only update from person-sized LiDAR shapes during a visual gap.

        Used only while a confirmed person is not seen by the camera
        (``predicted`` after a missed observation). Exactly one shape inside
        the position gate updates the horizontal position; none or several
        change nothing. It never confirms identity: the status stays
        ``predicted`` and returning to ``tracking`` still needs the camera.
        """
        self._clock(now_ns)
        config=self.config
        if config.lidar_support_max_ns<=0 or self._x is None:
            return self._estimate
        if not valid_ns(stamp_ns) or not 0<=now_ns-stamp_ns<=config.max_measurement_age_ns:
            raise ValueError('stale or future LiDAR person shapes')
        positions=tuple(positions)
        if (len(positions)>32 or
                not all(isinstance(p,(tuple,list)) and len(p)>=2 and
                        all(type(v) in (int,float) and math.isfinite(v) for v in p[:2]) for p in positions)):
            raise ValueError('invalid LiDAR person shapes')
        estimate=self.predict(now_ns)
        if self._lost or not self._ever_confirmed or not self._recovery:
            self._lidar_note=('not used while the camera sees the person' if not self._lost and self._ever_confirmed
                              else 'not used for an unconfirmed or lost person')
            return estimate
        if stamp_ns<=self._filter_ns:
            self._lidar_note='LiDAR shapes are older than the current estimate'
            return estimate
        predicted,cov=self._predicted(stamp_ns)
        noise=config.lidar_position_std_m**2
        spread=cov[:2,:2]+(noise+config.association_floor_m**2)*np.eye(2)
        elapsed=(stamp_ns-self._filter_ns)*1e-9
        inside=[]
        for position in positions:
            point=np.asarray(position[:2],dtype=float)
            difference=point-predicted[:2]
            if float(np.sqrt(max(0.,difference@np.linalg.solve(spread,difference))))>config.association_sigma:
                continue
            if (math.dist(point,self._x[:2])>
                    config.max_speed_m_s*elapsed+2*config.lidar_position_std_m+config.association_floor_m):
                continue
            inside.append(point)
        if len(inside)!=1:
            self._lidar_note=('no person-sized LiDAR shape near the prediction' if not inside else
                              'several person-sized LiDAR shapes near the prediction: not used')
            return estimate
        rows=np.zeros((3,6));rows[0,0]=rows[1,1]=rows[2,2]=1.
        candidate,updated=self._linear_update(predicted,cov,rows,
                                              np.array((*(inside[0]-predicted[:2]),0.)),
                                              np.diag((noise,noise,REFERENCE_HEIGHT_VARIANCE)))
        if (not np.isfinite(candidate).all() or not np.isfinite(updated).all() or
                np.linalg.norm(candidate[3:])>config.max_speed_m_s):
            self._lidar_note='LiDAR shape implies an impossible speed: not used'
            return estimate
        self._x,self._cov=candidate,updated
        self._filter_ns=self._lidar_ns=stamp_ns
        self._lidar_updates+=1
        self._lidar_note='position held by one person-sized LiDAR shape'
        self._estimate=self._output(now_ns,self._status(now_ns))
        return self._estimate

    def update(self, measurements, now_ns, *, stamp_ns=None):
        self._clock(now_ns)
        measurements=tuple(measurements)
        if len(measurements)>32:
            raise ValueError('too many person measurements')
        for measurement in measurements:
            self._source(measurement,now_ns)
        if stamp_ns is None:
            stamp_ns=measurements[0].stamp_ns if measurements else now_ns
        if (not valid_ns(stamp_ns) or not 0<=now_ns-stamp_ns<=self.config.max_measurement_age_ns or
                any(measurement.stamp_ns!=stamp_ns for measurement in measurements)):
            raise ValueError('person batch must have one fresh source timestamp')
        if stamp_ns<=self._last_input_ns:
            raise ValueError('replayed or out-of-order person observation')
        self._last_input_ns=stamp_ns
        if self._x is None:
            self.reason='awaiting explicit person selection'
            return None
        if self.predict(now_ns).status=='lost':
            self._consecutive=0
            self._association=self._blank('lost',stamp_ns)
            if self.search_state(now_ns)['selected_person_search_active']:
                return self._lost_search_update(measurements,now_ns)
            return self._estimate
        config=self.config
        minimum=self._minimum_confidence()
        in_gate,eligible=self._candidates(measurements,stamp_ns,minimum)
        if len(eligible)>1 and eligible[1].score-eligible[0].score<=config.ambiguity_margin:
            self._lost=True;self._hold=False;self._pending=[];self._consecutive=0
            self._search_center=self._search_deadline_ns=None
            self.reason='ambiguous person identity; explicit reselection required'
            self._association={'stamp_ns':stamp_ns,'outcome':'ambiguous','evidence':eligible[0],
                               'competitors':len(in_gate)-1}
            self._estimate=self._output(now_ns,'lost')
            return self._estimate
        # Ambiguity over time. A candidate that a person seen in earlier
        # frames explains at least as well is not a candidate; it is withheld,
        # never latched as loss. One that the selection explains better by no
        # more than the ambiguity margin is contested and needs confirmation.
        margins={id(item):self._other_margin(item) for item in eligible}
        free=[item for item in eligible if margins[id(item)] is None or margins[id(item)]>0.]
        withheld=len(free)<len(eligible)
        if not self._ever_confirmed:
            # Acquisition is itself the multi-frame confirmation; each of its
            # observations must be uncontested as well as confident.
            free=[item for item in free
                  if margins[id(item)] is None or margins[id(item)]>config.ambiguity_margin]
        chosen=free[0] if free else None
        accepted=None
        locked=None
        if chosen is None and not withheld and (self._recovery or not self._maintaining()):
            locked=self._position_locked(measurements,stamp_ns)
        if locked is None and (len(measurements)>1 or withheld):
            self._lock_views=[]
        elif chosen is not None and self._recovery:
            # A view that passes the strict rules counts for the position lock as well.
            lock_view=self._position_locked(measurements,stamp_ns)
            if lock_view is not None and self._position_lock_agrees(chosen.measurement):
                locked=lock_view
        bearing=None
        if (chosen is None and config.bearing_updates and self._maintaining() and not self._hold and
                not eligible and self._bearing_streak<config.bearing_max_streak):
            bearing=self._bearing_candidate(measurements,stamp_ns,minimum)
        if bearing is not None and self._bearing_update(*bearing):
            # Seen without a range: direction corrected, nothing confirmed or learned.
            outcome='bearing_updated'
            self.reason='tracking confirmed person by direction only (no range in this image)'
            shown=in_gate[0] if in_gate else None
            competitors=len(in_gate)-(shown is not None)
        elif locked is not None and (chosen is not None or self._position_lock_agrees(locked.measurement)):
            shown=locked;competitors=0
            # The template must not learn a box that is half a pillar.
            kept=(self._appearance,self._template_ns)
            if self._accept(locked,1):
                self._appearance,self._template_ns=kept
                outcome='updated';accepted=locked.measurement
                self._pending=[];self._lock_views=[];self._recovery=self._hold=False
                self.reason='tracking confirmed person (locked on again by position)'
            else:
                outcome='lost';self._hold=False;self._pending=[];self._lock_views=[]
        elif locked is not None:
            outcome='held';shown=locked;competitors=0
            self._recovery=True;self._hold=False;self._bearing_streak=0
            self._prune_pending(stamp_ns)
            self.reason='locking on again: a person where the selected one should be'
        elif chosen is None:
            # Nothing there at all is no evidence against the views so far; anybody doubtful is.
            # Short of a window the count starts again with every such frame, as it always did.
            if in_gate or withheld or not self._ever_confirmed or not self._recovery:
                self._pending=[]
            else:
                self._prune_pending(stamp_ns)
            self._recovery=True;self._hold=False;self._bearing_streak=0
            if not self._ever_confirmed:self._acquire_count=0
            if withheld:
                outcome='known_other'
                self.reason='candidate is not distinguishable from another remembered person; retaining bounded prediction'
            else:
                outcome='no_candidate'
                self.reason='reliable person range or matching image observation missing; retaining bounded prediction'
            shown=eligible[0] if eligible else (in_gate[0] if in_gate else None)
            competitors=len(in_gate)-(shown is not None)
        else:
            shown=chosen;competitors=len(in_gate)-1
            outcome='updated'
            if self._ever_confirmed:
                contested=margins[id(chosen)] is not None and margins[id(chosen)]<=config.ambiguity_margin
                marginal=contested or chosen.appearance>self._confident_limit()*chosen.scale
                if marginal and not self._recovery:
                    self._hold=True
                if self._recovery or self._hold:
                    if self._pending:
                        previous=self._pending[-1]
                        dt=(chosen.measurement.stamp_ns-previous.stamp_ns)*1e-9
                        if (dt<=0 or dt>self._pending_limit_ns()*1e-9 or
                                math.dist(chosen.measurement.position,previous.position)>
                                config.max_speed_m_s*dt+config.association_floor_m):
                            self._pending=[]
                    self._pending.append(chosen.measurement)
                    if len(self._pending)<config.reacquire_matches:
                        outcome='held'
                        self.reason=('confirming the same person before resuming following' if self._recovery
                                     else 'marginal or contested association held for consecutive confirmation')
            if outcome=='updated':
                if self._accept(chosen,competitors):
                    accepted=chosen.measurement
                    self._pending=[];self._recovery=self._hold=False
                    if not self._ever_confirmed:
                        self._acquire_count+=1
                        self._ever_confirmed=self._acquire_count>=config.acquire_matches
                    self.reason='tracking confirmed person' if self._ever_confirmed else 'confirming selected person'
                else:
                    outcome='lost';self._hold=False;self._pending=[]
        self._consecutive=self._consecutive+1 if accepted is not None else 0
        self._association={'stamp_ns':stamp_ns,'outcome':outcome,'evidence':shown,'competitors':competitors}
        self._remember_others(measurements,stamp_ns,eligible,accepted,minimum)
        self._estimate=self._output(now_ns,self._status(now_ns))
        return self._estimate

    def reframe(self, reset):
        """Carry the belief into a world frame that jumped (an autopilot estimator reset).

        ``reset`` is ``(yaw_rad, pivot, to)`` from ``ardupilot_state.reset_from_status``:
        every position x becomes ``to + Rz(yaw_rad) (x - pivot)``, every velocity and
        covariance turns by ``yaw_rad``. The person, the people known not to be them,
        a running confirmation and the lost-person search region all move; who the
        person is, and every time, stays as it was.
        """
        try:
            yaw=float(reset[0]);pivot=np.asarray(reset[1],dtype=float);to=np.asarray(reset[2],dtype=float)
        except (TypeError,ValueError,IndexError) as exc:
            raise ValueError('invalid estimator reset') from exc
        if (pivot.shape!=(3,) or to.shape!=(3,) or not math.isfinite(yaw) or
                not np.isfinite(pivot).all() or not np.isfinite(to).all()):
            raise ValueError('invalid estimator reset')
        c,s=math.cos(yaw),math.sin(yaw)
        rotation=np.array(((c,-s,0.),(s,c,0.),(0.,0.,1.)))
        point=lambda p:None if p is None else tuple(map(float,to+rotation@(np.asarray(p,dtype=float)-pivot)))
        if self._x is not None:
            self._x[:3]=to+rotation@(self._x[:3]-pivot)
            self._x[3:]=rotation@self._x[3:]
            jacobian=np.zeros((6,6));jacobian[:3,:3]=jacobian[3:,3:]=rotation
            self._cov=jacobian@self._cov@jacobian.T
        self._others=[(stamp,point(position),appearance) for stamp,position,appearance in self._others]
        self._pending=[self._reframe_measurement(m,rotation,point) for m in self._pending]
        if self._search_center is not None:
            self._search_center=point(self._search_center)
        if self._estimate is not None and self._x is not None:
            self._estimate=self._output(self._estimate.stamp_ns,self._estimate.status)

    @staticmethod
    def _reframe_measurement(measurement, rotation, point):
        from dataclasses import replace
        variance=measurement.position_variance
        planar=max(variance[0],variance[1])                # a per-axis bound that holds at any heading
        covariance=measurement.position_covariance
        if covariance is not None:
            covariance=tuple(map(float,(rotation@np.asarray(covariance,dtype=float).reshape(3,3)@rotation.T).reshape(-1)))
        direction=measurement.bearing_direction
        return replace(measurement,position=point(measurement.position),
                       position_variance=(planar,planar,variance[2]),position_covariance=covariance,
                       bearing_origin=point(measurement.bearing_origin),
                       bearing_direction=None if direction is None else
                       tuple(map(float,rotation@np.asarray(direction,dtype=float))))

    def stop(self):
        self._estimate=None;self._x=self._cov=None
        self._filter_ns=self._last_input_ns=self._last_clock_ns=0
        self._appearance=self._anchor=();self._pending=[];self._others=[]
        self._template_ns=0
        self._search_center=self._search_deadline_ns=None
        self._ever_confirmed=self._lost=self._recovery=self._hold=False
        self._acquire_count=self._consecutive=0
        self._visual_ns=self._lidar_ns=self._lidar_updates=self._bearing_streak=self._bearing_updates=0
        self._lidar_note='none'
        self._search_start_ns=None
        self._association=self._blank('none')
        self.reason='person following stopped'
