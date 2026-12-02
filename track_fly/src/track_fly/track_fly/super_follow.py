"""Where to stand, and what to command, when SUPER plans the way. Pure functions, no ROS.

The goal comes from one of two sources (``goal_source``):

* ``person`` (the default): the person tracker says where the person is. ``choose_goal`` picks a point at
  the following distance that sees them past the LiDAR's recent 3-D points.
* ``external``: another program names a point in the world (``track_fly.goal.v1`` on ``/track_fly/goal``,
  ``parse_goal``), e.g. Agentic Navigation's agent. ``GoalKeeper`` holds the newest one; it counts only while
  its sender repeats it (``goal_timeout_s``), is dropped on an estimator reset (it was in the old frame), and
  is refused outside the geofence or clamped into its altitude band (``check_goal``).
* ``both``: external while a goal is held (until its sender cancels it, a reset drops it or a refused goal
  replaces it; a goal that is no longer repeated holds the vehicle, it does not hand over to the person),
  otherwise the person (``active_source``). Agentic Navigation runs this way: its agent's goals and its
  follow_person mission on one Track Fly.

SUPER plans a continuous trajectory to the goal; ``propose`` turns SUPER's current setpoint into a velocity
and yaw rate with every limit applied.

Frames: positions are ``track_fly_world`` (ENU). SUPER's reference is the
LiDAR's position. ``linear_flu`` is the velocity in the level heading frame.

Obstacles: SUPER's corridor and backup trajectory keep the vehicle clear.
``blocking_point`` is a second, independent look at the LiDAR's own recent
points along the commanded step. Neither sees what the LiDAR did not return.
"""
from dataclasses import dataclass, field, replace
import json
import math

import numpy as np

from .safety_limits import Geofence, keepout_limited_velocity, retreat_velocity

STATES = ('INHIBIT', 'NO_TARGET', 'RETREAT', 'HOLD', 'FOLLOW', 'AT_VIEWPOINT', 'SEARCH', 'GOTO', 'AT_GOAL')
GOAL_SOURCES = ('person', 'external', 'both')
GOAL_SCHEMA = 'track_fly.goal.v1'
WORLD_FRAME = 'track_fly_world'


@dataclass(frozen=True)
class FollowConfig:
    standoff_m: float = 5.
    max_speed_m_s: float = 1.2
    max_vertical_speed_m_s: float = .5
    max_yaw_rate_rad_s: float = .8
    max_accel_m_s2: float = 1.8
    vehicle_radius_m: float = .75
    person_keepout_m: float = 2.
    keepout_horizon_s: float = 1.
    retreat_gain_per_s: float = .8
    position_gain_per_s: float = 1.5
    height_gain_per_s: float = .8
    yaw_gain_per_s: float = 1.5
    yaw_lead_s: float = .3
    latency_s: float = .3
    max_decel_m_s2: float = 1.5
    nominal_height_m: float = 1.7
    arrival_tolerance_m: float = .3
    still_speed_m_s: float = .2
    max_target_std_m: float = 1.5
    max_odometry_age_s: float = .25
    max_cloud_age_s: float = .6
    max_target_age_s: float = .5
    max_status_age_s: float = 1.5
    max_setpoint_age_s: float = .25
    # SUPER's reference this far from the vehicle is not tracked: SUPER restarts from the measured position.
    max_reference_error_m: float = 1.
    control_period_s: float = .05
    search_speed_m_s: float = .6
    search_turn_rad_s: float = .4
    search_look_s: float = 3.
    search_sweep_s: float = 10.           # then +-60 degrees about the expected bearing for this long
    search_carry_s: float = 10.           # a person who walked keeps walking for at most this long
    goal_lead_s: float = .8
    # A place that loses sight of the person this long from now (or has not got it yet) is worth less.
    sight_horizons_s: tuple = (0., 2.)
    hidden_cost_rad: float = .5
    # A standing vehicle starts for a goal at least this far away: SUPER cannot optimise a trip of centimetres.
    restart_distance_m: float = .4
    # How fast a proposal that ends (person lost, no trajectory) is brought to zero. Faults zero it at once.
    release_decel_m_s2: float = 3.
    camera_hfov_rad: float = math.radians(56.)
    # goal_source external: a goal its sender has not repeated for this long no longer counts (hold).
    goal_timeout_s: float = 2.
    # ... the vehicle has arrived within this horizontal and vertical distance of it.
    goal_arrival_m: float = .3
    # ... it turns towards the goal while farther than this, then to the goal's yaw if one was given.
    goal_face_m: float = 1.

    def __post_init__(self):
        values = [getattr(self, name) for name in self.__dataclass_fields__ if name != 'sight_horizons_s']
        values += self.sight_horizons_s
        if any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in values):
            raise ValueError('every follower parameter must be a non-negative finite number')
        if not self.vehicle_radius_m < self.person_keepout_m < self.standoff_m < 8.:
            raise ValueError('require vehicle radius < person keep-out < stand-off < 8 m')
        if not 0 < self.max_speed_m_s or not 0 < self.control_period_s:
            raise ValueError('speed and control period must be positive')


def _wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def _clamp(value, limit):
    return max(-limit, min(limit, value))


def _fresh(age, limit):
    return age is not None and math.isfinite(age) and 0 <= age <= limit


def _finite(values, count=None):
    try:
        values = [float(v) for v in values]
    except (TypeError, ValueError):
        return False
    return (count is None or len(values) == count) and all(math.isfinite(v) for v in values)


# ---- 3-D points ------------------------------------------------------------------
def _segment_distance(points, a, b):
    """Distance of each point to the segment a-b, and how far along it (0..1) the closest spot is."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = b-a
    length_sq = float(d @ d)
    t = np.zeros(len(points)) if length_sq < 1e-12 else np.clip((points-a) @ d/length_sq, 0., 1.)
    return np.linalg.norm(points-(a+t[:, None]*d), axis=1), t


def sight_clear(points, eye, person_xyz, *, tube_m=.25, person_radius_m=.7, eye_radius_m=.3):
    """True when no recent LiDAR point lies on the line from ``eye`` to the person (3-D)."""
    if points is None or not len(points):
        return True
    distance, _ = _segment_distance(points, eye, person_xyz)
    blocking = distance < tube_m
    if not blocking.any():
        return True
    near = points[blocking]
    own = np.hypot(near[:, 0]-person_xyz[0], near[:, 1]-person_xyz[1]) < person_radius_m
    eye_side = np.linalg.norm(near-np.asarray(eye, float), axis=1) < eye_radius_m
    return bool((own | eye_side).all())


def place_free(points, xyz, *, radius_m, half_height_m=.5):
    """True when no recent LiDAR point lies in the cylinder the vehicle would occupy at ``xyz``."""
    if points is None or not len(points):
        return True
    level = np.abs(points[:, 2]-xyz[2]) <= half_height_m
    near = points[level]
    return not bool((np.hypot(near[:, 0]-xyz[0], near[:, 1]-xyz[1]) < radius_m).any())


def blocking_point(points, position, velocity, *, horizon_s, radius_m, half_height_m=.5, person_xy=None,
                   person_radius_m=.7):
    """The distance to a recent LiDAR point the commanded step would run into, or None.

    A point blocks when the swept vehicle would come within ``radius_m`` of it AND closer than it is now:
    a vehicle already near something can always move away from it. The followed person's own points are
    left out (the keep-out governs them).
    """
    if points is None or not len(points) or math.hypot(*velocity[:2]) < 1e-6:
        return None
    level = np.abs(points[:, 2]-position[2]) <= half_height_m
    xy = points[level][:, :2]
    if person_xy is not None and len(xy):
        xy = xy[np.hypot(xy[:, 0]-person_xy[0], xy[:, 1]-person_xy[1]) > person_radius_m]
    if not len(xy):
        return None
    start = np.asarray(position[:2], float)
    end = start+np.asarray(velocity[:2], float)*horizon_s
    swept, _ = _segment_distance(xy, start, end)
    now = np.linalg.norm(xy-start, axis=1)
    hits = (swept < radius_m) & (swept < now-.02)
    return float(swept[hits].min()) if hits.any() else None


# ---- the goal ----------------------------------------------------------------------
def choose_goal(person_xyz, person_velocity, vehicle_xyz, height_m, config, *, points=None, previous_angle=None,
                lead_s=0., step_deg=10):
    """``(goal_xyz, yaw_rad, angle_rad, seen)``: a place at the stand-off distance that sees the person.

    Places are tried on the circle around the (led) person, nearest to the vehicle's own bearing first;
    a switch away from the previous bearing costs a little so the goal does not flip. ``seen`` is False
    when every place is blocked or hidden by recent LiDAR points: the vehicle's own bearing is used then.
    """
    cx = person_xyz[0]+person_velocity[0]*lead_s
    cy = person_xyz[1]+person_velocity[1]*lead_s
    if not _finite((cx, cy, height_m, *vehicle_xyz)):
        raise ValueError('goal inputs must be finite')
    away = (vehicle_xyz[0]-cx, vehicle_xyz[1]-cy)
    base = math.atan2(away[1], away[0]) if math.hypot(*away) > 1e-3 else (previous_angle or 0.)

    def at(angle):
        return (cx+config.standoff_m*math.cos(angle), cy+config.standoff_m*math.sin(angle), float(height_m))

    angles = [base+math.radians(sign*k) for k in range(0, 181, step_deg) for sign in ((1, -1) if k else (1,))]
    if previous_angle is not None:
        angles.append(previous_angle)

    def cost(angle):
        value = abs(_wrap(angle-base))
        if previous_angle is not None:
            value += .35*abs(_wrap(angle-previous_angle))
        return value

    local = points
    if points is not None and len(points):
        reach = config.standoff_m+config.vehicle_radius_m+1.
        local = points[np.hypot(points[:, 0]-cx, points[:, 1]-cy) <= reach]
        # The ground is no occluder and no obstacle at flight height.
        local = local[local[:, 2] > min(height_m, person_xyz[2])-.8]
    speed = math.hypot(*person_velocity[:2])
    horizons = config.sight_horizons_s if lead_s > 0. and speed > config.still_speed_m_s else ()
    best = None
    for angle in sorted(angles, key=cost):
        if best is not None and cost(angle) >= best[0]:
            break                                # sorted by the part of the cost that cannot get smaller
        goal = at(angle)
        if not (place_free(local, goal, radius_m=config.vehicle_radius_m+.3) and
                sight_clear(local, goal, (cx, cy, person_xyz[2]))):
            continue
        total = cost(angle)+config.hidden_cost_rad*sum(
            not sight_clear(local, goal, (person_xyz[0]+person_velocity[0]*t, person_xyz[1]+person_velocity[1]*t,
                                          person_xyz[2])) for t in horizons)
        # The way there counts too: a place reached blind has lost the person before it is any use.
        way = math.dist(goal[:2], vehicle_xyz[:2])
        for part in (.3, .6) if way > 1. else ():
            t = min(part*way/config.max_speed_m_s, 3.) if horizons else 0.
            eye = tuple(vehicle_xyz[k]+part*(goal[k]-vehicle_xyz[k]) for k in range(3))
            total += config.hidden_cost_rad*(not sight_clear(
                local, eye, (person_xyz[0]+person_velocity[0]*t, person_xyz[1]+person_velocity[1]*t, person_xyz[2])))
        if best is None or total < best[0]:
            best = (total, goal, angle)
    if best is not None:
        _, goal, angle = best
        return goal, math.atan2(cy-goal[1], cx-goal[0]), _wrap(angle), True
    goal = at(base)
    return goal, math.atan2(cy-goal[1], cx-goal[0]), _wrap(base), False


def goal_needed(goal_xyz, lidar_xyz, person_speed_m_s, config, *, moving):
    """False when there is nothing to (re)plan: the vehicle is there, or so near that starting makes no sense.

    ``moving``: a trajectory is being flown. Its goal is then always brought up to date, or the vehicle
    would brake for an old one; only a person standing still at the right distance ends it.
    """
    distance = math.dist(goal_xyz, lidar_xyz)
    if not moving:
        return distance > config.restart_distance_m
    return distance > config.arrival_tolerance_m or person_speed_m_s > config.still_speed_m_s


def search_focus(info, velocity, config):
    """Where a lost person would be had they kept walking, inside the tracker's search region."""
    cx, cy = info['center'][:2]
    vx, vy = velocity[:2] if _finite(velocity[:2], 2) else (0., 0.)
    carry = min(info['elapsed_s'], config.search_carry_s)
    dx, dy = vx*carry, vy*carry
    reach = math.hypot(dx, dy)
    scale = min(1., info['radius_m']/reach) if reach > 1e-9 else 0.
    return cx+dx*scale, cy+dy*scale


# ---- a goal from outside (goal_source external) -----------------------------------------
@dataclass(frozen=True)
class ExternalGoal:
    """A point to fly to, as another program stated it: the vehicle's (base_link) position, world frame."""
    goal_id: str
    stamp_ns: int
    xyz: tuple
    yaw_rad: float = None


def parse_goal(text):
    """``(ExternalGoal, None)`` or, for a cancel, ``(None, goal id)`` from a ``track_fly.goal.v1`` message.

    ``{"schema": "track_fly.goal.v1", "stamp_ns": <int>, "frame": "track_fly_world", "id": "<text>",
    "xyz": [x, y, z], "yaw_rad": <float or null>}``; a cancel is ``{..., "id": "<id or *>", "cancel": true}``
    (no xyz). ``z`` is the height of the vehicle (base_link) in the world frame. Raises ValueError.
    """
    data = json.loads(text)
    if not isinstance(data, dict) or data.get('schema') != GOAL_SCHEMA:
        raise ValueError(f'not a {GOAL_SCHEMA} message')
    if data.get('frame') != WORLD_FRAME:
        raise ValueError(f"goal frame is {data.get('frame')!r}, not {WORLD_FRAME!r}")
    goal_id, stamp = data.get('id'), data.get('stamp_ns')
    if not isinstance(goal_id, str) or not 0 < len(goal_id) <= 64:
        raise ValueError('goal id must be a text of 1..64 characters')
    if type(stamp) is not int or stamp <= 0:
        raise ValueError('goal stamp_ns must be a positive integer')
    if data.get('cancel') is True:
        return None, goal_id
    if goal_id == '*':
        raise ValueError("'*' names every goal: only a cancel may use it")
    xyz, yaw = data.get('xyz'), data.get('yaw_rad')
    if not isinstance(xyz, list) or not _finite(xyz, 3) or any(type(v) is bool for v in xyz):
        raise ValueError('goal xyz must be three finite numbers')
    if yaw is not None and (type(yaw) not in (int, float) or not math.isfinite(yaw)):
        raise ValueError('goal yaw_rad must be a finite number or null')
    return ExternalGoal(goal_id, stamp, tuple(float(v) for v in xyz),
                        None if yaw is None else _wrap(float(yaw))), None


def check_goal(xyz, geofence, config):
    """``(xyz, note)``: the goal clamped into the geofence's altitude band (0.1 m inside), or ``(None, why)``
    when it cannot be flown to: no geofence yet, or outside the fence's radius (less the vehicle's radius).
    A goal outside the fence is refused, not moved to its edge: that would be a place nobody asked for."""
    if not _finite(xyz or (), 3):
        return None, 'the goal is not a finite point'
    if geofence is None:
        return None, 'no geofence yet (waiting for a healthy vehicle pose)'
    x, y, z = (float(v) for v in xyz)
    reach = geofence.radius_m-config.vehicle_radius_m
    off = math.hypot(x-geofence.center_xy[0], y-geofence.center_xy[1])
    if off > reach:
        return None, (f'goal refused: {off:.1f} m from the geofence centre, beyond the {reach:.1f} m it allows '
                      f'(radius {geofence.radius_m:.0f} m less the vehicle)')
    low, high = geofence.min_z_m+.1, geofence.max_z_m-.1
    clamped = min(high, max(low, z))
    note = None if clamped == z else f'goal height {z:.2f} m clamped to {clamped:.2f} m (altitude band)'
    return (x, y, clamped), note


class GoalKeeper:
    """The newest external goal and why there is none. Plain state, no ROS; times are seconds of one clock.

    A message with a stamp not newer than the last accepted one is ignored (out of order). A refused goal
    (outside the fence) or a cancel replaces the goal before it: the sender asked for something else, and
    holding is the right answer to both. ``reset`` drops the goal: it was in the frame before the jump.
    """

    def __init__(self):
        self.goal, self.received_s, self.note = None, None, 'no goal received yet'
        self._last_stamp = 0
        self.counts = {'goals': 0, 'cancels': 0, 'refused': 0, 'invalid': 0, 'resets': 0}

    def receive(self, text, now_s, geofence, config, *, accepting=True):
        """Take one message. Returns None when accepted, else why not (also kept as ``note``)."""
        try:
            goal, cancel_id = parse_goal(text)
        except (ValueError, TypeError) as exc:
            self.counts['invalid'] += 1
            return f'goal message rejected: {exc}'
        stamp = goal.stamp_ns if goal is not None else json.loads(text)['stamp_ns']
        if stamp <= self._last_stamp:
            self.counts['invalid'] += 1
            return 'goal message older than the last one: ignored'
        self._last_stamp = stamp
        if goal is None:
            self.counts['cancels'] += 1
            if self.goal is not None and cancel_id in ('*', self.goal.goal_id):
                self.goal, self.received_s = None, None
                self.note = f'goal {cancel_id!r} cancelled by its sender'
            return None
        if not accepting:
            self.counts['refused'] += 1
            self.goal, self.received_s = None, None
            self.note = 'goal refused: the vehicle estimator was just reset'
            return self.note
        checked, note = check_goal(goal.xyz, geofence, config)
        if checked is None:
            self.counts['refused'] += 1
            self.goal, self.received_s, self.note = None, None, note
            return note
        self.counts['goals'] += 1
        self.goal, self.received_s, self.note = replace(goal, xyz=checked), now_s, note
        return None

    def reset(self, why='the vehicle estimator was reset: the goal (in the old frame) was dropped'):
        self.counts['resets'] += 1
        self.goal, self.received_s, self.note = None, None, why

    def holding(self):
        return self.goal is not None

    def current(self, now_s):
        """``(goal or None, age_s or None, note)``."""
        if self.goal is None:
            return None, None, self.note
        return self.goal, now_s-self.received_s, self.note


def active_source(setting, keeper):
    """The goal source in use now: ``person`` or ``external`` (see the module's docstring for ``both``)."""
    if setting == 'both':
        return 'external' if keeper.holding() else 'person'
    return setting


# ---- the command -------------------------------------------------------------------
@dataclass(frozen=True)
class Setpoint:
    """SUPER's reference for the LiDAR's position at one instant."""
    position: tuple
    velocity: tuple
    backup: bool = False
    generation: int = 0


@dataclass(frozen=True)
class FollowInputs:
    """One snapshot. Ages are seconds since each item was received; None = never."""
    position: tuple = None                 # vehicle (base_link)
    lidar_position: tuple = None
    yaw_rad: float = None
    world_velocity: tuple = None
    odometry_age_s: float = None
    vehicle_status: dict = None
    vehicle_status_age_s: float = None
    target: object = None
    target_age_s: float = None
    points: object = None                  # (N, 3) recent LiDAR points, world
    cloud_age_s: float = None
    setpoint: Setpoint = None
    setpoint_age_s: float = None
    goal_xyz: tuple = None                 # for the LiDAR, as sent to SUPER
    goal_seen: bool = True
    geofence: Geofence = None
    previous_velocity: tuple = (0., 0., 0.)
    camera_yaw_offset_rad: float = 0.
    camera_hfov_rad: float = None
    ground_z: float = None
    search: dict = None                    # {'center', 'focus', 'radius_m', 'time_left_s', 'elapsed_s'} while lost
    goal_source: str = 'person'            # person | external
    external_goal: ExternalGoal = None     # goal_source external: the newest goal (vehicle position, world)
    external_goal_age_s: float = None      # ... seconds since its sender last repeated it
    external_goal_note: str = None         # ... why there is none, or what was changed about it


@dataclass(frozen=True)
class FollowCommand:
    state: str
    reason: str
    linear_flu: tuple = (0., 0., 0.)
    yaw_rate: float = 0.
    world_velocity: tuple = (0., 0., 0.)
    limits: tuple = ()
    live_blockers: tuple = ()
    details: dict = field(default_factory=dict)
    sent: bool = False                     # constant: nothing is ever sent to the autopilot

    def __post_init__(self):
        if self.state not in STATES or self.sent is not False:
            raise ValueError('invalid follower command')


def live_blockers(status):
    """Why a live (commanding) system would stay passive; informational only."""
    if not isinstance(status, dict):
        return ('no autopilot status',)
    found = [] if status.get('armed') is True else ['vehicle is not armed']
    if status.get('mode') != 'GUIDED':
        found.append(f"flight mode is {status.get('mode')}, not GUIDED")
    return tuple(found + [str(r) for r in status.get('reasons') or ()])


def face(config, *, yaw, xy, point, point_velocity=(0., 0.), vehicle_velocity=(0., 0.), camera_offset=0.):
    """Yaw rate that keeps the camera on a point, with lead and bearing-rate feed-forward."""
    lead = config.yaw_lead_s
    rx, ry = point[0]-xy[0], point[1]-xy[1]
    rvx, rvy = point_velocity[0]-vehicle_velocity[0], point_velocity[1]-vehicle_velocity[1]
    ax, ay = rx+rvx*lead, ry+rvy*lead
    if math.hypot(ax, ay) < 1e-6:
        return 0., 0.
    error = _wrap(math.atan2(ay, ax)-yaw-camera_offset)
    square = rx*rx+ry*ry
    rate = _clamp((rx*rvy-ry*rvx)/square, config.max_yaw_rate_rad_s) if square > .25 else 0.
    return _clamp(config.yaw_gain_per_s*error+rate, config.max_yaw_rate_rad_s), error


def propose(inputs, config=FollowConfig()):
    """The ``FollowCommand`` for one snapshot. Never raises: a fault ends in a zero command."""
    try:
        return _propose(inputs, config)
    except Exception as exc:                 # noqa: BLE001
        return FollowCommand('INHIBIT', f'internal fault: {type(exc).__name__}: {exc}')


def _propose(i, config):
    blockers = live_blockers(i.vehicle_status)

    def zero(state, reason, yaw_rate=0., **details):
        return FollowCommand(state, reason, yaw_rate=yaw_rate, live_blockers=blockers, details=details)

    if not (_finite(i.position or (), 3) and _finite(i.lidar_position or (), 3) and
            _finite(i.world_velocity or (), 3) and i.yaw_rad is not None and math.isfinite(i.yaw_rad)):
        return zero('INHIBIT', 'no vehicle pose')
    if not _fresh(i.odometry_age_s, config.max_odometry_age_s):
        return zero('INHIBIT', 'vehicle pose is stale')
    if not _fresh(i.vehicle_status_age_s, config.max_status_age_s):
        return zero('INHIBIT', 'autopilot status is stale or missing')
    if ((i.vehicle_status or {}).get('odometry') or {}).get('healthy') is not True:
        reasons = (i.vehicle_status or {}).get('reasons') or ['vehicle pose is not healthy']
        return zero('INHIBIT', str(reasons[0]))
    yaw, xy = float(i.yaw_rad), tuple(i.position[:2])
    measured = tuple(i.world_velocity)

    def release(state, reason, yaw_rate=0., **details):
        """A proposal that ends for a reason that is no fault: brought to zero quickly, not in one step."""
        speed = math.hypot(*i.previous_velocity[:2])
        keep = max(0., speed-config.release_decel_m_s2*config.control_period_s)
        velocity = tuple(v*keep/speed for v in i.previous_velocity[:2]) if speed > 1e-6 else (0., 0.)
        if (not any(velocity) or not _fresh(i.cloud_age_s, config.max_cloud_age_s) or
                blocking_point(i.points, i.position, velocity, horizon_s=.5, radius_m=config.vehicle_radius_m)):
            velocity = (0., 0.)
        c, s = math.cos(yaw), math.sin(yaw)
        flu = (c*velocity[0]+s*velocity[1], -s*velocity[0]+c*velocity[1], 0.)
        return FollowCommand(state, reason, flu, yaw_rate, (*velocity, 0.), (), blockers, details)
    if i.goal_source == 'external':
        return _propose_external(i, config, yaw, xy, measured, blockers, zero, release)
    if i.goal_source != 'person':
        return zero('INHIBIT', f'unknown goal source {i.goal_source!r}')
    target = i.target
    if target is None:
        return release('NO_TARGET', 'no person selected')
    if not _fresh(i.target_age_s, config.max_target_age_s):
        return release('NO_TARGET', 'person belief is stale')
    searching = target.status == 'lost' and i.search is not None
    if target.status == 'lost' and not searching:
        return release('NO_TARGET', 'person is lost and no search is running: click the person again to follow')
    if target.status not in ('tracking', 'predicted', 'lost'):
        return release('NO_TARGET', f'person is {target.status}')
    sigma = math.sqrt(max(target.position_variance[0], target.position_variance[1]))
    if not searching and sigma > config.max_target_std_m:
        return release('NO_TARGET', f'person position is too uncertain ({sigma:.1f} m)')
    person = tuple(i.search['focus'][:2]) if searching else tuple(float(v) for v in target.position[:2])
    person_velocity = (0., 0.) if searching else tuple(target.velocity[:2])
    gap = math.dist(xy, person)
    yaw_rate, error = face(config, yaw=yaw, xy=xy, point=person, point_velocity=person_velocity,
                           vehicle_velocity=measured, camera_offset=i.camera_yaw_offset_rad)
    if searching:
        since = i.search['elapsed_s']-config.search_look_s
        if since > config.search_sweep_s:
            yaw_rate = config.search_turn_rad_s     # they are not where they should be: look all around
        elif since > 0:
            sweep = math.radians(60.)*math.sin(2*math.pi*since/config.search_sweep_s)
            bearing = math.atan2(person[1]-xy[1], person[0]-xy[0])+sweep
            yaw_rate = _clamp(config.yaw_gain_per_s*_wrap(bearing-yaw-i.camera_yaw_offset_rad),
                              config.max_yaw_rate_rad_s)
    details = dict(gap_m=gap, person_sigma_m=sigma, target_status=target.status, off_axis_rad=error,
                   fence_violations=list(i.geofence.violations(i.position)) if i.geofence else [])
    if not _fresh(i.cloud_age_s, config.max_cloud_age_s):
        return zero('HOLD', 'no fresh LiDAR points', yaw_rate, **details)

    keepout_sigma = 0. if searching else sigma
    climb = _clamp(config.height_gain_per_s*(config.nominal_height_m+(i.ground_z or 0.)-i.position[2]),
                   config.max_vertical_speed_m_s)
    cap = config.search_speed_m_s if searching else config.max_speed_m_s
    if not searching and gap < config.person_keepout_m+2.*sigma:
        vx, vy = retreat_velocity(xy, person, keepout_m=config.person_keepout_m, sigma_m=sigma,
                                  gain_per_s=config.retreat_gain_per_s, max_speed_m_s=config.max_speed_m_s)
        state, reason, desired = 'RETREAT', f'person is {gap:.1f} m away, inside the keep-out', (vx, vy, climb)
    elif i.setpoint is None or not _fresh(i.setpoint_age_s, config.max_setpoint_age_s):
        # The curve has ended. Close the rest of the way to its end: SUPER compares the measured position
        # with its goal, and would otherwise plan the remaining centimetres over and over.
        end = None if i.setpoint is None else tuple(i.setpoint.position[k]-i.lidar_position[k] for k in range(3))
        if end is None or math.hypot(*end) > config.restart_distance_m+.1:
            return release('SEARCH' if searching else 'HOLD', 'SUPER has no current trajectory', yaw_rate, **details)
        state = 'SEARCH' if searching else 'AT_VIEWPOINT'
        reason, desired = 'holding the viewpoint', tuple(config.position_gain_per_s*v for v in end)
    else:
        sp = i.setpoint
        offset = tuple(sp.position[k]-i.lidar_position[k] for k in range(3))
        details.update(reference_error_m=math.dist(sp.position, i.lidar_position), backup=sp.backup,
                       generation=sp.generation)
        if math.hypot(*offset) > config.max_reference_error_m:
            return zero('HOLD', f'vehicle is {math.hypot(*offset):.1f} m from SUPER\'s trajectory: '
                        'waiting for it to restart from here', yaw_rate, **details)
        desired = tuple(sp.velocity[k]+config.position_gain_per_s*offset[k] for k in range(3))
        state = 'SEARCH' if searching else 'FOLLOW'
        reason = 'on SUPER\'s backup trajectory' if sp.backup else 'on SUPER\'s trajectory'
        if not i.goal_seen:
            reason += ' (no place with a clear view of the person)'
    return _limited(state, reason, desired, cap, yaw_rate, i, config, person, keepout_sigma, yaw, blockers, details)


def _propose_external(i, config, yaw, xy, measured, blockers, zero, release):
    """goal_source external: fly SUPER's trajectory to the goal another program states, every limit applied."""
    g = i.external_goal
    if g is None:
        return release('NO_TARGET', i.external_goal_note or 'no goal: nothing to fly to')
    if not _fresh(i.external_goal_age_s, config.goal_timeout_s):
        age = i.external_goal_age_s
        return release('HOLD', f'goal {g.goal_id!r} not repeated by its sender for '
                               f'{age if age is not None else math.inf:.1f} s: holding', goal_id=g.goal_id)
    goal, note = check_goal(g.xyz, i.geofence, config)
    if goal is None:
        return release('HOLD', note, goal_id=g.goal_id)
    offset = tuple(goal[k]-i.position[k] for k in range(3))
    horizontal, distance = math.hypot(*offset[:2]), math.dist(goal, i.position)
    arrived = horizontal <= config.goal_arrival_m and abs(offset[2]) <= config.goal_arrival_m
    if horizontal > config.goal_face_m:
        yaw_rate, _ = face(config, yaw=yaw, xy=xy, point=goal[:2], vehicle_velocity=measured)
    elif g.yaw_rad is not None:
        yaw_rate = _clamp(config.yaw_gain_per_s*_wrap(g.yaw_rad-yaw), config.max_yaw_rate_rad_s)
    else:
        yaw_rate = 0.
    details = dict(goal_id=g.goal_id, goal_xyz=list(goal), goal_distance_m=distance, goal_horizontal_m=horizontal,
                   goal_vertical_m=offset[2], arrived=arrived, goal_note=note or i.external_goal_note,
                   fence_violations=list(i.geofence.violations(i.position)) if i.geofence else [])
    if not _fresh(i.cloud_age_s, config.max_cloud_age_s):
        return zero('HOLD', 'no fresh LiDAR points', yaw_rate, **details)
    # A person the tracker follows still gets the keep-out; nobody selected: none.
    person, sigma, target = None, 0., i.target
    if (target is not None and _fresh(i.target_age_s, config.max_target_age_s) and
            getattr(target, 'status', None) in ('tracking', 'predicted')):
        person = tuple(float(v) for v in target.position[:2])
        sigma = math.sqrt(max(target.position_variance[0], target.position_variance[1]))
    fresh = i.setpoint is not None and _fresh(i.setpoint_age_s, config.max_setpoint_age_s)
    if arrived or (not fresh and distance <= config.restart_distance_m+.1):
        # There, or so near that SUPER is not asked to plan the rest: close it with the position gain.
        state, desired = 'AT_GOAL', tuple(config.position_gain_per_s*v for v in offset)
        reason = 'at the goal' if arrived else f'closing the last {distance:.2f} m to the goal'
    elif not fresh:
        return release('HOLD', 'SUPER has no current trajectory to the goal (planning)', yaw_rate, **details)
    else:
        sp = i.setpoint
        error = tuple(sp.position[k]-i.lidar_position[k] for k in range(3))
        details.update(reference_error_m=math.dist(sp.position, i.lidar_position), backup=sp.backup,
                       generation=sp.generation)
        if math.hypot(*error) > config.max_reference_error_m:
            return zero('HOLD', f'vehicle is {math.hypot(*error):.1f} m from SUPER\'s trajectory: '
                        'waiting for it to restart from here', yaw_rate, **details)
        desired = tuple(sp.velocity[k]+config.position_gain_per_s*error[k] for k in range(3))
        state = 'GOTO'
        reason = ('on SUPER\'s backup trajectory' if sp.backup else 'on SUPER\'s trajectory') + \
            f' to the goal, {distance:.1f} m away'
    return _limited(state, reason, desired, config.max_speed_m_s, yaw_rate, i, config, person, sigma, yaw,
                    blockers, details)


def _limited(state, reason, desired, cap, yaw_rate, i, config, person, sigma, yaw, blockers, details):
    xy, limits = tuple(i.position[:2]), []
    vx, vy = desired[:2]
    vz = _clamp(desired[2], config.max_vertical_speed_m_s)
    speed = math.hypot(vx, vy)
    if speed > cap:
        vx, vy = vx*cap/speed, vy*cap/speed
        limits.append('speed')
    px, py, pz = i.previous_velocity
    step = config.max_accel_m_s2*config.control_period_s
    dx, dy = vx-px, vy-py
    # Slowing down is never delayed: only growing speeds and turns are limited.
    if math.hypot(dx, dy) > step and math.hypot(vx, vy) > math.hypot(px, py)-step:
        scale = step/math.hypot(dx, dy)
        vx, vy = px+dx*scale, py+dy*scale
        limits.append('acceleration')
    if person is not None:                 # goal_source external with nobody followed: no person to keep out from
        kept = keepout_limited_velocity(xy, (vx, vy), person, keepout_m=config.person_keepout_m, sigma_m=sigma,
                                        horizon_s=config.keepout_horizon_s)
        details['keepout_slack_m'] = kept.slack_m
        if kept.limited:
            vx, vy = kept.velocity_xy
            limits.append('person keep-out')
    velocity = (vx, vy, vz)
    if i.geofence is not None:
        velocity, clipped = i.geofence.limited_velocity(i.position, velocity, horizon_s=config.keepout_horizon_s)
        if clipped:
            limits.append('geofence')
    fastest = max(math.hypot(*velocity[:2]), math.hypot(*i.world_velocity[:2]))
    horizon = config.latency_s+fastest/(2.*config.max_decel_m_s2)
    blocked = blocking_point(i.points, i.position, velocity, horizon_s=horizon, radius_m=config.vehicle_radius_m,
                             person_xy=person)
    if blocked is not None:
        velocity = (0., 0., velocity[2])
        limits.append('obstacle')
        reason = f'a LiDAR point would come within {blocked:.2f} m of the vehicle'
        state = 'SEARCH' if state == 'SEARCH' else 'HOLD'
    c, s = math.cos(yaw), math.sin(yaw)
    flu = (c*velocity[0]+s*velocity[1], -s*velocity[0]+c*velocity[1], velocity[2])
    return FollowCommand(state, reason, flu, yaw_rate, tuple(velocity), tuple(limits), blockers, details)


# ---- in words ----------------------------------------------------------------------
def describe(inputs, command, config):
    """What the follower wants, for the dashboard. Display only: never raises."""
    allowed = dict(zip(('forward_m_s', 'left_m_s', 'up_m_s'), command.linear_flu),
                   yaw_rate_rad_s=command.yaw_rate)
    blocked = [command.reason] if command.state in ('INHIBIT', 'NO_TARGET', 'HOLD') else []
    blocked += [f'limited by {name}' for name in command.limits]
    out = {'state': command.state, 'allowed': allowed, 'wanted': None, 'blocked_by': blocked, 'focus': None,
           'goal': None, 'live_blockers': list(command.live_blockers), 'steps': [command.reason],
           'headline': command.reason}
    try:
        if inputs.goal_source == 'external':
            return _describe_external(inputs, command, out)
        if inputs.target is None:
            out.update(headline='No person selected',
                       steps=['Click a person in the camera image to choose who to follow'])
            return out
        if not _finite(inputs.position or (), 3) or inputs.yaw_rad is None:
            return out
        point = inputs.search['focus'] if inputs.search else inputs.target.position
        x, y = inputs.position[:2]
        yaw = inputs.yaw_rad
        turn = _wrap(math.atan2(point[1]-y, point[0]-x)-yaw-inputs.camera_yaw_offset_rad)
        out.update(turn_deg=math.degrees(turn), focus={'kind': 'search area' if inputs.search else 'person',
                                                       'xy': [float(point[0]), float(point[1])]})
        steps = [f"Turn {'left' if turn > 0 else 'right'} {abs(math.degrees(turn)):.0f}°"
                 if abs(turn) > math.radians(5) else 'Keep facing the person']
        if inputs.goal_xyz is not None:
            dx, dy = inputs.goal_xyz[0]-inputs.lidar_position[0], inputs.goal_xyz[1]-inputs.lidar_position[1]
            forward, left = math.cos(yaw)*dx+math.sin(yaw)*dy, -math.sin(yaw)*dx+math.cos(yaw)*dy
            distance = math.hypot(dx, dy)
            out['move'] = {'forward_m': forward, 'left_m': left, 'up_m': inputs.goal_xyz[2]-inputs.lidar_position[2],
                           'distance_m': distance,
                           'goal_distance_to_focus_m': math.dist(inputs.goal_xyz[:2], point[:2])}
            out['goal'] = {'xy': list(inputs.goal_xyz[:2]), 'source': 'SUPER goal', 'checked': command.state == 'FOLLOW',
                           'route': []}
            speed = min(config.max_speed_m_s, config.position_gain_per_s*distance)
            scale = speed/distance if distance > 1e-6 else 0.
            out['wanted'] = {'forward_m_s': forward*scale, 'left_m_s': left*scale, 'up_m_s': command.linear_flu[2],
                             'yaw_rate_rad_s': command.yaw_rate}
            out['eta_s'] = distance/config.max_speed_m_s+abs(turn)/max(config.max_yaw_rate_rad_s, 1e-6)
            if distance > config.arrival_tolerance_m:
                steps.append(f'Fly {distance:.1f} m to the viewpoint')
            else:
                steps.append(f'Hold about {config.standoff_m:.0f} m from the person')
        out['moving_allowed'] = any(abs(v) > 1e-6 for v in command.linear_flu)
        out['steps'] = steps+[command.reason]
        out['headline'] = ', then '.join(steps[:2])
    except Exception as exc:                 # noqa: BLE001
        out['headline'] = f'intent unavailable ({type(exc).__name__})'
    return out


def _describe_external(inputs, command, out):
    """describe() for goal_source external: where the goal is and what the vehicle does about it."""
    g = inputs.external_goal
    if g is None:
        out.update(headline='No goal', steps=[inputs.external_goal_note or 'waiting for a goal on /track_fly/goal'])
        return out
    if not _finite(inputs.position or (), 3) or inputs.yaw_rad is None:
        return out
    x, y = inputs.position[:2]
    yaw = inputs.yaw_rad
    dx, dy = g.xyz[0]-x, g.xyz[1]-y
    distance = math.hypot(dx, dy)
    turn = _wrap(math.atan2(dy, dx)-yaw) if distance > 1e-6 else 0.
    out.update(turn_deg=math.degrees(turn), focus={'kind': 'goal', 'xy': [g.xyz[0], g.xyz[1]]},
               goal={'xy': [g.xyz[0], g.xyz[1]], 'z': g.xyz[2], 'id': g.goal_id, 'source': 'external goal',
                     'checked': command.state in ('GOTO', 'AT_GOAL'), 'route': []},
               move={'forward_m': math.cos(yaw)*dx+math.sin(yaw)*dy, 'left_m': -math.sin(yaw)*dx+math.cos(yaw)*dy,
                     'up_m': g.xyz[2]-inputs.position[2], 'distance_m': distance},
               moving_allowed=any(abs(v) > 1e-6 for v in command.linear_flu))
    steps = ([f'Fly {distance:.1f} m to goal {g.goal_id}'] if command.state != 'AT_GOAL'
             else [f'Hold at goal {g.goal_id}'])
    out['steps'] = steps+[command.reason]
    out['headline'] = ', then '.join(out['steps'][:2])
    return out
