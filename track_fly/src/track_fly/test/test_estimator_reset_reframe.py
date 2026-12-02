"""Carrying the person belief and the follower's home across an autopilot estimator reset.

When ArduPilot's EKF resets its yaw (or its position) in flight, every new
measurement lands in a world frame turned (or shifted) about the vehicle. The
monitor reports the frame's rigid motion (``last_reset``); the tracker moves
its belief with it, so the selected person is still where the camera sees them
and is neither lost nor confused with somebody else.
"""
import json
import math

import pytest

from track_fly.ardupilot_state import reframe_point, reframe_vector, reset_from_status
from track_fly.belief import BeliefConfig, BeliefTracker
from track_fly.ros_tracker import TrackerController
from track_fly.types import PersonMeasurement

NS = 1_000_000_000
LOOK = (.8, .2)


def seen(stamp, position, appearance=LOOK, **changes):
    args = dict(stamp_ns=stamp, frame='world', position=position, position_variance=(.04, .04, .04),
                appearance=appearance, confidence=.9, box=(10., 10., 30., 60.), detector_id='1')
    args.update(changes)
    return PersonMeasurement(**args)


def status(resets, reset=None):
    return {'schema': 'track_fly.vehicle_status.v1', 'odometry': {'reset_count': resets, 'last_reset': reset}}


def yaw_reset(yaw, pivot=(0., 0., 1.7), to=None):
    return {'stamp_ns': 5*NS, 'kind': 'yaw', 'yaw_rad': yaw, 'pivot': list(pivot),
            'to': list(to if to is not None else pivot), 'position_jump_m': 0.}


def test_reset_record_is_read_defensively():
    assert reset_from_status(status(1, yaw_reset(.2))) == (.2, (0., 0., 1.7), (0., 0., 1.7))
    for bad in (None, {}, status(1), status(1, {'yaw_rad': 'x'}), status(1, yaw_reset(float('nan'))),
                status(1, {**yaw_reset(.1), 'pivot': [1., 2.]}), status(1, yaw_reset(7.))):
        assert reset_from_status(bad) is None


def test_points_turn_about_the_pivot_and_shift_to_the_new_vehicle_position():
    reset = (math.pi/2, (1., 1., 2.), (1., 1., 2.))
    assert reframe_point((3., 1.), reset) == pytest.approx((1., 3.))
    assert reframe_point((3., 1., 1.), reset) == pytest.approx((1., 3., 1.))
    shifted = (0., (1., 1., 2.), (4., -1., 2.5))
    assert reframe_point((3., 1., 1.), shifted) == pytest.approx((6., -1., 1.5))
    assert reframe_vector((1., 0., .3), reset) == pytest.approx((0., 1., .3))


def confirmed_walker(config=BeliefConfig()):
    """A person 5 m east of a vehicle at the origin, walking north at 1 m/s, confirmed."""
    tracker = BeliefTracker(config)
    tracker.initialize(seen(NS, (5., 0., 1.)), NS)
    for i in range(1, 11):
        t = NS + i*100_000_000
        tracker.update([seen(t, (5., .1*i, 1.))], t)
    assert tracker.estimate.status == 'tracking'
    return tracker


def test_belief_moves_with_a_yaw_reset_and_the_person_stays_tracked():
    tracker = confirmed_walker()
    before = tracker.predict(NS + 1_000_000_000)
    reset = (math.radians(20.), (0., 0., 1.7), (0., 0., 1.7))
    tracker.reframe(reset)
    moved = tracker.predict(NS + 1_000_000_000)
    assert moved.position[:2] == pytest.approx(reframe_point(before.position, reset)[:2], abs=1e-9)
    assert moved.velocity[:2] == pytest.approx(reframe_vector(before.velocity, reset)[:2], abs=1e-9)
    assert sum(moved.position_variance[:2]) == pytest.approx(sum(before.position_variance[:2]))
    assert moved.track_id == before.track_id and moved.status == 'tracking'
    # The camera now reports the person in the turned frame: they stay tracked, same identity.
    for i in range(11, 21):
        t = NS + i*100_000_000
        result = tracker.update([seen(t, reframe_point((5., .1*i, 1.), reset))], t)
        assert result.status == 'tracking' and result.track_id == before.track_id


def test_without_reframing_a_large_yaw_reset_loses_the_person():
    """What the reframe prevents: 40 degrees about a vehicle 5 m away moves the person 3.4 m."""
    tracker = confirmed_walker()
    reset = (math.radians(40.), (0., 0., 1.7), (0., 0., 1.7))
    statuses = set()
    for i in range(11, 31):
        t = NS + i*100_000_000
        statuses.add(tracker.update([seen(t, reframe_point((5., .1*i, 1.), reset))], t).status)
    assert statuses & {'predicted', 'lost'}


def test_others_and_the_search_region_move_too():
    config = BeliefConfig(auto_reacquire_lost=True)
    tracker = BeliefTracker(config)
    tracker.initialize(seen(NS, (5., 0., 1.)), NS, others=(seen(NS, (5., 3., 1.), appearance=(.2, .8)),))
    assert tracker._others[0][1][:2] == (5., 3.)
    reset = (math.pi/2, (0., 0., 1.7), (1., 0., 1.7))
    tracker.reframe(reset)
    assert tracker._others[0][1][:2] == pytest.approx((-2., 5.))
    tracker._search_center = (5., 0., 1.)
    tracker.reframe(reset)
    assert tracker._search_center[:2] == pytest.approx((1., 5.))
    with pytest.raises(ValueError):
        tracker.reframe((float('nan'), (0., 0., 0.), (0., 0., 0.)))


def test_reframe_before_any_selection_is_harmless():
    tracker = BeliefTracker()
    tracker.reframe((.3, (0., 0., 0.), (1., 1., 0.)))
    assert tracker.estimate is None


def test_tracker_controller_reframes_and_forgets_the_old_batch():
    controller = TrackerController('world', observation_source='rgb_ground_plane')
    batch = {'schema': 'track_fly.measurements.v1', 'stamp_ns': NS, 'frame': 'world',
             'observation_source': 'rgb_ground_plane', 'observation_stamp_ns': NS, 'depth_stamp_ns': None,
             'measurements': [dict(stamp_ns=NS, frame='world', position=[5., 0., 1.],
                                   position_variance=[.04, .04, .04], appearance=list(LOOK), confidence=.9,
                                   box=[10., 10., 30., 60.], detector_id='1')]}
    controller.ingest(json.dumps(batch), NS + 10_000_000)
    controller.select(json.dumps({'schema': 'track_fly.selection.v1', 'stamp_ns': NS, 'index': 0}), NS + 20_000_000)
    assert controller.reframe((math.pi/2, (0., 0., 1.7), (0., 0., 1.7))) is True
    assert controller.batch is None and controller.lidar_shapes is None
    estimate = controller.tracker.predict(NS + 30_000_000)
    assert estimate.position[:2] == pytest.approx((0., 5.), abs=1e-6)
    with pytest.raises(ValueError):                 # the operator's click was on the old batch
        controller.select(json.dumps({'schema': 'track_fly.selection.v1', 'stamp_ns': NS, 'index': 0}),
                          NS + 40_000_000)


def test_follower_moves_its_home_and_drops_everything_of_the_old_frame():
    from collections import deque
    from types import SimpleNamespace
    from std_msgs.msg import String
    from track_fly.livox_cloud import PoseBuffer
    from track_fly.ros_super_follow import SuperFollower
    from track_fly.safety_limits import Geofence
    from track_fly.super_follow import FollowConfig, GoalKeeper
    resets = []
    goals = GoalKeeper()                                     # an external goal held when the frame jumps
    goals.receive(json.dumps({'schema': 'track_fly.goal.v1', 'stamp_ns': 1, 'frame': 'track_fly_world', 'id': 'g',
                              'xyz': [5., 0., 1.7]}), 0., Geofence((0., 0.), 30., .5, 6.), FollowConfig())
    follower = SimpleNamespace(
        p={'geofence_radius_m': 30., 'min_altitude_m': .5, 'max_altitude_m': 6.}, _reset_count=0, _reset_at=None,
        _home=(10., 0., 0.), _fence='old', _poses=PoseBuffer(), _clouds=deque(['old']), _points='old',
        _pending_cloud='old', _setpoint='old', _curve='old', _goal='old', _previous=(1., 0., 0.), _status=None,
        _stats={'resets': 0}, reset_pub=SimpleNamespace(publish=resets.append), _note=lambda text: None,
        get_logger=lambda: SimpleNamespace(warning=lambda text: None), _goals=goals)
    follower._set_home = lambda position: SuperFollower._set_home(follower, position)
    follower._on_frame_reset = lambda reset: SuperFollower._on_frame_reset(follower, reset)
    send = lambda value: SuperFollower.on_vehicle_status(follower, String(data=json.dumps(value)))
    send(status(0))
    assert not resets and follower._setpoint == 'old' and goals.holding()
    send(status(1, yaw_reset(math.pi/2, pivot=(20., 0., 1.7), to=(20., 0., 1.7))))
    assert follower._home == pytest.approx((20., -10., 0.))
    assert follower._fence.center_xy == pytest.approx((20., -10.)) and follower._fence.radius_m == 30.
    assert follower._setpoint is follower._curve is follower._goal is follower._pending_cloud is None
    assert not follower._clouds and len(follower._points) == 0 and follower._previous == (0., 0., 0.)
    assert len(resets) == 1 and follower._reset_at is not None       # SUPER is told to start over
    assert not goals.holding() and 'reset' in goals.note              # the external goal was in the old frame
    # Without a recorded frame motion the home is dropped and set again from the next healthy pose.
    send(status(2))
    assert follower._home is None and follower._fence is None and len(resets) == 2


def test_adapter_announces_a_reset_before_publishing_the_first_pose_in_the_new_frame():
    from types import SimpleNamespace
    from nav_msgs.msg import Odometry
    from track_fly.ardupilot_state import VehicleStateMonitor
    from track_fly.ros_ardupilot import ArduPilotAdapter
    events, clock = [], {'now': 0}
    adapter = SimpleNamespace(monitor=VehicleStateMonitor(), _publish_tf=False, _warn=events.append,
                              _now=lambda: clock['now'], on_status=lambda: events.append('status'),
                              odom_pub=SimpleNamespace(publish=lambda m: events.append(('odom', m.pose.pose.position.x))),
                              get_logger=lambda: SimpleNamespace(warning=lambda text: None))

    def sample(t, x):
        msg = Odometry()
        stamp = 100*NS + int(t*NS)
        msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(stamp, NS)
        msg.header.frame_id, msg.child_frame_id = 'map', 'base_link'
        msg.pose.pose.position.x, msg.pose.pose.position.z = x, 1.7
        msg.pose.pose.orientation.w = 1.
        clock['now'] = stamp + 20_000_000
        ArduPilotAdapter.on_odometry(adapter, msg)
    for i in range(5):
        sample(i*.05, 0.)
    assert events == [('odom', 0.)]*5
    sample(.25, 13.)                                   # the EKF moved 13 m in one step
    assert events[5:] == ['status', ('odom', 13.)]
    sample(.30, 13.)
    assert events[7:] == [('odom', 13.)]               # announced once
