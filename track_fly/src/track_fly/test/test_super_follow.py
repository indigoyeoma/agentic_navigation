"""The follower that plans with SUPER: goals, the command law, its limits and SUPER's configuration."""
from dataclasses import replace
import math
from pathlib import Path

import numpy as np
import pytest

from track_fly.safety_limits import Geofence
from track_fly.super_follow import (FollowConfig, FollowInputs, Setpoint, blocking_point, choose_goal, describe,
                                    goal_needed, propose, sight_clear)
from track_fly.types import TargetEstimate

CONFIG = FollowConfig()
HEALTHY = {'odometry': {'healthy': True}, 'armed': True, 'mode': 'GUIDED', 'reasons': []}
NS = 1_000_000_000


def target(x=5., y=0., velocity=(0., 0., 0.), status='tracking', variance=.01):
    return TargetEstimate(NS, NS, 'track_fly_world', (x, y, 1.), velocity, (variance, variance, .01), (), 1, status)


def inputs(**changes):
    values = dict(position=(0., 0., 1.7), lidar_position=(0., 0., 1.6), yaw_rad=0., world_velocity=(0., 0., 0.),
                  odometry_age_s=.02, vehicle_status=HEALTHY, vehicle_status_age_s=.1, target=target(6.),
                  target_age_s=.05, points=np.zeros((0, 3)), cloud_age_s=.1,
                  setpoint=Setpoint((.2, 0., 1.6), (.5, 0., 0.), False, 3), setpoint_age_s=.02,
                  goal_xyz=(1., 0., 1.6), previous_velocity=(.8, 0., 0.))
    values.update(changes)
    return FollowInputs(**values)


def column(x, y, radius=.1, top=3.):
    return np.array([(x+radius*math.cos(a), y+radius*math.sin(a), z)
                     for z in np.arange(0., top, .1) for a in np.linspace(0, 2*math.pi, 8, endpoint=False)])


# ---- the command -------------------------------------------------------------------
def test_follows_supers_velocity_plus_the_position_error():
    command = propose(inputs(), CONFIG)
    assert command.state == 'FOLLOW' and command.sent is False
    assert command.linear_flu[0] == pytest.approx(.5+CONFIG.position_gain_per_s*.2)
    assert command.linear_flu[1] == pytest.approx(0.) and command.limits == ()


def test_the_command_is_in_the_heading_frame():
    command = propose(inputs(yaw_rad=math.pi/2), CONFIG)
    assert command.linear_flu[0] == pytest.approx(0., abs=1e-9)
    assert command.linear_flu[1] == pytest.approx(-command.world_velocity[0])


@pytest.mark.parametrize('changes, state', [
    ({'position': None}, 'INHIBIT'), ({'lidar_position': None}, 'INHIBIT'),
    ({'world_velocity': (math.nan, 0., 0.)}, 'INHIBIT'), ({'yaw_rad': math.inf}, 'INHIBIT'),
    ({'odometry_age_s': .5}, 'INHIBIT'), ({'odometry_age_s': None}, 'INHIBIT'),
    ({'vehicle_status': None, 'vehicle_status_age_s': None}, 'INHIBIT'), ({'vehicle_status_age_s': 5.}, 'INHIBIT'),
    ({'vehicle_status': {'odometry': {'healthy': False}, 'reasons': ['reset']}}, 'INHIBIT'),
    ({'cloud_age_s': None}, 'HOLD'), ({'cloud_age_s': 2.}, 'HOLD'),
    ({'setpoint': Setpoint((3., 0., 1.6), (1., 0., 0.))}, 'HOLD'),      # SUPER is far ahead of the vehicle
    ({'target': 'not a target'}, 'INHIBIT')])
def test_a_fault_or_a_stale_input_gives_zero_translation_at_once(changes, state):
    command = propose(inputs(**changes), CONFIG)
    assert command.state == state and command.linear_flu == (0., 0., 0.)


@pytest.mark.parametrize('changes', [
    {'target': None}, {'target_age_s': 2.}, {'target': target(status='lost')}, {'target': target(status='acquiring')},
    {'target': target(variance=9.)}, {'setpoint_age_s': 1., 'setpoint': Setpoint((2., 0., 1.6), (1., 0., 0.))},
    {'setpoint': None, 'setpoint_age_s': None}])
def test_losing_the_person_or_the_trajectory_brakes_and_never_keeps_moving(changes):
    previous, speeds = (1., 0., 0.), []
    for _ in range(12):
        command = propose(inputs(previous_velocity=previous, **changes), CONFIG)
        assert command.state in ('NO_TARGET', 'HOLD')
        previous = command.world_velocity
        speeds.append(math.hypot(*previous[:2]))
    assert speeds[0] == pytest.approx(1.-CONFIG.release_decel_m_s2*CONFIG.control_period_s)
    assert all(b <= a for a, b in zip(speeds, speeds[1:])) and speeds[-1] == 0.


def test_braking_is_cut_to_zero_when_it_would_run_into_something():
    command = propose(inputs(target=None, previous_velocity=(1.2, 0., 0.), points=column(.9, 0.)), CONFIG)
    assert command.linear_flu == (0., 0., 0.)


def test_a_curve_that_ended_is_finished_not_abandoned():
    end = Setpoint((.24, 0., 1.6), (0., 0., 0.), False, 3)
    command = propose(inputs(setpoint=end, setpoint_age_s=5., previous_velocity=(.3, 0., 0.)), CONFIG)
    assert command.state == 'AT_VIEWPOINT'
    assert command.linear_flu[0] == pytest.approx(CONFIG.position_gain_per_s*.24, abs=1e-6)


def test_speed_and_acceleration_are_limited():
    fast = Setpoint((.5, 0., 1.6), (3., 0., 0.))
    command = propose(inputs(setpoint=fast, previous_velocity=(0., 0., 0.)), CONFIG)
    assert {'speed', 'acceleration'} <= set(command.limits)
    assert math.hypot(*command.linear_flu[:2]) <= CONFIG.max_accel_m_s2*CONFIG.control_period_s+1e-9
    steady = propose(inputs(setpoint=fast, previous_velocity=(1.2, 0., 0.)), CONFIG)
    assert math.hypot(*steady.linear_flu[:2]) <= CONFIG.max_speed_m_s+1e-9


def test_super_can_not_fly_into_the_person():
    near = inputs(target=target(2.3), setpoint=Setpoint((.5, 0., 1.6), (1.2, 0., 0.)))
    command = propose(near, CONFIG)
    assert 'person keep-out' in command.limits and command.linear_flu[0] <= .31


def test_a_person_inside_the_keepout_makes_it_back_away():
    command = propose(inputs(target=target(1.2), previous_velocity=(0., 0., 0.)), CONFIG)
    assert command.state == 'RETREAT' and command.linear_flu[0] < 0


def test_it_does_not_back_into_an_obstacle():
    command = propose(inputs(target=target(1.2), previous_velocity=(-.5, 0., 0.), points=column(-.9, 0.)), CONFIG)
    assert command.state == 'HOLD' and command.linear_flu[:2] == (0., 0.) and 'obstacle' in command.limits


def test_the_geofence_caps_outward_motion():
    command = propose(inputs(geofence=Geofence((-29.9, 0.), 30., .5, 6.)), CONFIG)
    assert 'geofence' in command.limits and command.linear_flu[0] <= .11


def test_a_lost_person_is_looked_for_and_then_all_around():
    search = {'center': (4., 3.), 'focus': (4., 3.), 'radius_m': 3., 'time_left_s': 15., 'elapsed_s': 1.}
    look = propose(inputs(target=target(status='lost'), search=search), CONFIG)
    assert look.state == 'SEARCH' and look.yaw_rate > 0
    assert math.hypot(*look.linear_flu[:2]) <= CONFIG.search_speed_m_s+1e-9
    sweep = [propose(inputs(target=target(status='lost'), search={**search, 'elapsed_s': 3.+t}), CONFIG).yaw_rate
             for t in (2.5, 7.5)]
    assert sweep[0] > 0 > sweep[1]
    turn = propose(inputs(target=target(status='lost'), search={**search, 'elapsed_s': 14.}), CONFIG)
    assert turn.yaw_rate == CONFIG.search_turn_rad_s


def test_yaw_faces_the_person():
    assert propose(inputs(target=target(4., 4.)), CONFIG).yaw_rate > 0
    assert propose(inputs(target=target(4., -4.)), CONFIG).yaw_rate < 0


def test_the_search_follows_a_person_who_kept_walking_but_stays_in_the_region():
    from track_fly.super_follow import search_focus
    info = {'center': (4., 3.), 'radius_m': 5., 'elapsed_s': 4.}
    assert search_focus(info, (.7, 0.), CONFIG) == pytest.approx((6.8, 3.))
    assert search_focus(info, (0., 0.), CONFIG) == (4., 3.)
    assert search_focus({**info, 'elapsed_s': 100.}, (.7, 0.), CONFIG) == pytest.approx((9., 3.))
    assert search_focus(info, (math.nan, 0.), CONFIG) == (4., 3.)


# ---- the independent look at the LiDAR's points ---------------------------------------
def test_a_point_ahead_blocks_and_one_behind_or_above_does_not():
    ask = lambda points, velocity=(1., 0., 0.): blocking_point(points, (0., 0., 1.7), velocity, horizon_s=.6,
                                                               radius_m=.75)
    assert ask(np.array([[1.2, 0., 1.7]])) is not None
    assert ask(np.array([[-.5, 0., 1.7]])) is None          # moving away from something near is always possible
    assert ask(np.array([[1.2, 0., 3.5]])) is None and ask(np.array([[1.2, 0., .2]])) is None
    assert ask(np.array([[3., 0., 1.7]])) is None
    assert ask(np.array([[1.2, 0., 1.7]]), (0., 0., .3)) is None
    assert ask(None) is None and ask(np.zeros((0, 3))) is None


def test_the_blocking_check_stops_the_command():
    command = propose(inputs(points=column(1., 0.)), CONFIG)
    assert command.state == 'HOLD' and 'obstacle' in command.limits and command.linear_flu[:2] == (0., 0.)


# ---- the goal ----------------------------------------------------------------------
def test_the_goal_is_at_the_standoff_on_the_vehicles_side_facing_the_person():
    xyz, yaw, angle, seen = choose_goal((10., 0., 1.), (0., 0.), (0., 0., 1.6), 1.6, CONFIG)
    assert xyz == pytest.approx((5., 0., 1.6)) and yaw == pytest.approx(0.) and seen
    assert abs(angle) == pytest.approx(math.pi)


def test_the_goal_leads_a_walking_person():
    xyz, *_ = choose_goal((10., 0., 1.), (1., 0.), (0., 0., 1.6), 1.6, CONFIG, lead_s=.8)
    assert xyz[0] == pytest.approx(5.8)


def test_a_place_behind_a_pillar_or_in_a_pillar_is_not_chosen():
    for pillar in (column(7., 0.), column(5., 0.)):
        xyz, _, _, seen = choose_goal((10., 0., 1.), (0., 0.), (0., 0., 1.6), 1.6, CONFIG, points=pillar)
        assert seen and abs(xyz[1]) > .4
        assert sight_clear(pillar, xyz, (10., 0., 1.))
        assert np.hypot(pillar[:, 0]-xyz[0], pillar[:, 1]-xyz[1]).min() > CONFIG.vehicle_radius_m


def test_an_obstacle_lower_than_the_line_of_sight_hides_nothing():
    low = column(7., 0., top=.6)
    xyz, *_ = choose_goal((10., 0., 1.), (0., 0.), (0., 0., 1.6), 1.6, CONFIG, points=low)
    assert xyz == pytest.approx((5., 0., 1.6))


def test_a_place_that_will_lose_them_is_avoided():
    pillar = column(8., .9)                    # between (5, 0) and where they will be in 2 s
    xyz, *_ = choose_goal((10., 0., 1.), (0., 1.), (0., 0., 1.6), 1.6, CONFIG, points=pillar, lead_s=.1)
    assert sight_clear(pillar, xyz, (10., 2., 1.))


def test_nothing_clear_falls_back_to_the_direct_line_and_says_so():
    ring = np.concatenate([column(10.+2.*math.cos(a), 2.*math.sin(a)) for a in np.linspace(0, 2*math.pi, 80)])
    xyz, _, _, seen = choose_goal((10., 0., 1.), (0., 0.), (0., 0., 1.6), 1.6, CONFIG, points=ring)
    assert not seen and xyz == pytest.approx((5., 0., 1.6))


def test_the_goal_keeps_its_side_when_both_are_equally_good():
    pillar = column(7., 0.)
    left, right = (choose_goal((10., 0., 1.), (0., 0.), (0., 0., 1.6), 1.6, CONFIG, points=pillar,
                               previous_angle=math.pi+offset)[0] for offset in (-.4, .4))
    assert left[1]*right[1] < 0


def test_replanning_stops_at_the_viewpoint_and_does_not_start_for_centimetres():
    there, near, far = (0., 0., 1.6), (.35, 0., 1.6), (1., 0., 1.6)
    assert not goal_needed(there, there, 0., CONFIG, moving=True)
    assert goal_needed(there, there, .8, CONFIG, moving=True)            # they walk: keep the curve up to date
    assert not goal_needed(near, there, .8, CONFIG, moving=False)
    assert goal_needed(far, there, 0., CONFIG, moving=False)


def test_the_description_never_raises():
    for i in (inputs(), inputs(target=None), inputs(position=None), inputs(goal_xyz=None),
              replace(inputs(), goal_xyz=(math.nan, 0., 0.))):
        assert describe(i, propose(i, CONFIG), CONFIG)['headline']


@pytest.mark.parametrize('bad', [{'standoff_m': 1.}, {'person_keepout_m': .5}, {'max_speed_m_s': math.nan},
                                 {'max_speed_m_s': 0.}, {'latency_s': -1.}])
def test_bad_configuration_is_refused(bad):
    with pytest.raises(ValueError):
        FollowConfig(**bad)


# ---- SUPER's configuration ------------------------------------------------------------
VEHICLE = dict(vehicle_radius_m=.75, max_speed_m_s=1.2, min_altitude_m=.5, max_altitude_m=6., lidar_offset_z_m=-.11)


def base():
    yaml = pytest.importorskip('yaml')
    return yaml.safe_load((Path(__file__).resolve().parents[1]/'config/super_mid360.yaml').read_text())


def test_super_configuration_for_the_vehicle():
    from track_fly import super_config
    original, config = base(), super_config.build_config(base(), **VEHICLE)
    rog = config['rog_map']
    assert config['super_planner']['robot_r'] == .75
    assert rog['inflation_step']*rog['inflation_resolution'] >= .75+rog['inflation_resolution']/2-1e-9
    assert config['traj_opt']['boundary']['max_vel'] < 1.2
    assert config['super_planner']['backup_traj_en'] is True
    assert config['super_planner']['frontend_in_known_free'] is False
    assert rog['virtual_ceil_height'] > 6.-.11+.75 and rog['virtual_ground_height'] < .5-.11-.75
    assert original == base()


def test_super_parameters_need_no_simulated_time_and_use_no_free_rays():
    from track_fly import super_config
    band = {k: VEHICLE[k] for k in ('min_altitude_m', 'max_altitude_m', 'lidar_offset_z_m')}
    p = super_config.node_parameters('/tmp/x.yaml', **band)
    assert p['track_fly_rog_free_rays'] is False and p['track_fly_rog_exact_sync'] is True
    assert (p['track_fly_gazebo_planar_min_z'], p['track_fly_gazebo_planar_max_z']) == pytest.approx((.39, 5.89))
    assert 'use_sim_time' not in p


def test_an_unknown_super_topic_is_refused():
    from track_fly import super_config
    config = base()
    config['fsm']['cmd_topic'] = '/mavros/setpoint_raw/local'
    with pytest.raises(ValueError, match='topic'):
        super_config.build_config(config, **VEHICLE)


@pytest.mark.parametrize('bad', [{'vehicle_radius_m': 0.}, {'max_speed_m_s': 9.}, {'min_altitude_m': 6.},
                                 {'lidar_offset_z_m': math.nan}])
def test_bad_vehicle_values_are_refused(bad):
    from track_fly import super_config
    with pytest.raises(ValueError):
        super_config.build_config(base(), **{**VEHICLE, **bad})


# ---- a goal from outside (goal_source external) -----------------------------------------
import json  # noqa: E402

from track_fly.super_follow import ExternalGoal, GoalKeeper, check_goal, parse_goal  # noqa: E402

FENCE = Geofence((0., 0.), 30., .5, 6.)


def goal_message(stamp=1, xyz=(4., 0., 1.7), goal_id='g1', yaw=None, **extra):
    data = {'schema': 'track_fly.goal.v1', 'stamp_ns': stamp, 'frame': 'track_fly_world', 'id': goal_id,
            'xyz': list(xyz), 'yaw_rad': yaw, **extra}
    return json.dumps(data)


def external(goal=ExternalGoal('g1', 1, (4., 0., 1.7)), age=.1, **changes):
    values = dict(goal_source='external', external_goal=goal, external_goal_age_s=age, target=None, target_age_s=None,
                  geofence=FENCE, setpoint=Setpoint((.2, 0., 1.6), (.5, 0., 0.), False, 3), goal_xyz=(4., 0., 1.6))
    values.update(changes)
    return inputs(**values)


def test_a_goal_message_is_parsed_and_checked():
    goal, cancel = parse_goal(goal_message(stamp=5, xyz=(1, 2, 3), yaw=7.))
    assert cancel is None and goal.xyz == (1., 2., 3.) and goal.stamp_ns == 5
    assert goal.yaw_rad == pytest.approx(7.-2*math.pi)
    assert parse_goal(json.dumps({'schema': 'track_fly.goal.v1', 'stamp_ns': 6, 'frame': 'track_fly_world',
                                  'id': '*', 'cancel': True})) == (None, '*')
    for bad in (goal_message(xyz=(1, 2)), goal_message(xyz=(1, 2, math.nan)).replace('NaN', 'NaN'),
                goal_message(xyz=(True, 2, 3)), goal_message(stamp=0), goal_message(goal_id=''),
                goal_message(goal_id='*'), goal_message(yaw='north'), goal_message().replace('track_fly_world', 'map'),
                goal_message().replace('goal.v1', 'goal.v0'), '[]', 'not json'):
        with pytest.raises(ValueError):
            parse_goal(bad)


def test_a_goal_outside_the_fence_is_refused_and_one_outside_the_band_is_clamped():
    assert check_goal((40., 0., 1.7), FENCE, CONFIG)[0] is None
    assert check_goal((29.5, 0., 1.7), FENCE, CONFIG)[0] is None          # the vehicle would stick out
    assert check_goal((4., 0., 1.7), None, CONFIG)[0] is None              # no fence yet: nothing is flown to
    assert check_goal((4., 0., 9.), FENCE, CONFIG) == ((4., 0., 5.9), 'goal height 9.00 m clamped to 5.90 m '
                                                                        '(altitude band)')
    assert check_goal((4., 0., 0.), FENCE, CONFIG)[0] == (4., 0., .6)
    assert check_goal((4., 0., 2.5), FENCE, CONFIG) == ((4., 0., 2.5), None)   # inside the band: unchanged


def test_the_keeper_holds_the_newest_goal_until_cancel_or_reset():
    keeper = GoalKeeper()
    assert keeper.current(0.) == (None, None, 'no goal received yet')
    assert keeper.receive(goal_message(stamp=10), 100., FENCE, CONFIG) is None
    goal, age, _ = keeper.current(101.5)
    assert goal.goal_id == 'g1' and age == pytest.approx(1.5)
    assert keeper.receive(goal_message(stamp=9, xyz=(8., 0., 1.7)), 102., FENCE, CONFIG) is not None   # out of order
    assert keeper.current(102.)[0].xyz == (4., 0., 1.7)
    assert keeper.receive(goal_message(stamp=11), 103., FENCE, CONFIG) is None                         # heartbeat
    assert keeper.current(103.2)[1] == pytest.approx(.2)
    cancel = json.dumps({'schema': 'track_fly.goal.v1', 'stamp_ns': 12, 'frame': 'track_fly_world', 'id': 'other',
                         'cancel': True})
    assert keeper.receive(cancel, 104., FENCE, CONFIG) is None and keeper.current(104.)[0] is not None
    assert keeper.receive(cancel.replace('other', 'g1').replace('12', '13'), 104., FENCE, CONFIG) is None
    assert keeper.current(104.)[0] is None and 'cancelled' in keeper.current(104.)[2]
    assert keeper.receive(goal_message(stamp=14), 105., FENCE, CONFIG) is None
    keeper.reset()
    goal, _, note = keeper.current(105.)
    assert goal is None and 'reset' in note
    # during the settling time after a reset a goal (computed before it, in the old frame) is not taken
    assert keeper.receive(goal_message(stamp=15), 105.5, FENCE, CONFIG, accepting=False) is not None
    assert keeper.current(105.5)[0] is None
    # a goal outside the fence replaces the old one with nothing: hold
    assert keeper.receive(goal_message(stamp=16), 106., FENCE, CONFIG) is None
    assert keeper.receive(goal_message(stamp=17, xyz=(50., 0., 1.7)), 106., FENCE, CONFIG) is not None
    assert keeper.current(106.)[0] is None and 'refused' in keeper.current(106.)[2]


def test_an_external_goal_is_flown_on_supers_trajectory_without_any_person():
    command = propose(external(), CONFIG)
    assert command.state == 'GOTO' and command.sent is False
    assert command.linear_flu[0] == pytest.approx(.5+CONFIG.position_gain_per_s*.2)
    assert command.details['goal_id'] == 'g1' and not command.details['arrived']
    assert describe(external(), command, CONFIG)['goal']['source'] == 'external goal'


def test_supers_vertical_motion_reaches_the_command():
    climb = Setpoint((.2, 0., 1.8), (.3, 0., .3), False, 3)              # SUPER climbs over something
    command = propose(external(setpoint=climb), CONFIG)
    assert command.state == 'GOTO' and command.world_velocity[2] > .3
    assert command.linear_flu[2] == command.world_velocity[2]


@pytest.mark.parametrize('changes, state', [
    ({'external_goal': None}, 'NO_TARGET'), ({'external_goal_age_s': 2.5}, 'HOLD'),
    ({'external_goal_age_s': None}, 'HOLD'),
    ({'external_goal': ExternalGoal('far', 1, (60., 0., 1.7))}, 'HOLD'), ({'geofence': None}, 'HOLD'),
    ({'setpoint': None, 'setpoint_age_s': None}, 'HOLD')])
def test_without_a_usable_goal_or_trajectory_it_brakes_and_never_keeps_moving(changes, state):
    previous, speeds = (.5, 0., 0.), []
    for _ in range(6):
        command = propose(external(previous_velocity=previous, **changes), CONFIG)
        assert command.state == state
        previous = command.world_velocity
        speeds.append(math.hypot(*previous[:2]))
    assert speeds[0] < .5 and speeds[-1] == 0.


@pytest.mark.parametrize('changes, state', [
    ({'odometry_age_s': .5}, 'INHIBIT'), ({'position': None}, 'INHIBIT'), ({'vehicle_status_age_s': 5.}, 'INHIBIT'),
    ({'vehicle_status': {'odometry': {'healthy': False}, 'reasons': ['reset']}}, 'INHIBIT'),
    ({'cloud_age_s': 2.}, 'HOLD'), ({'setpoint': Setpoint((3., 0., 1.6), (1., 0., 0.))}, 'HOLD'),
    ({'goal_source': 'elsewhere'}, 'INHIBIT')])
def test_faults_and_stale_inputs_zero_the_command_at_once(changes, state):
    command = propose(external(**changes), CONFIG)
    assert command.state == state and command.linear_flu == (0., 0., 0.)


def test_at_the_goal_it_holds_there_and_says_it_arrived():
    there = ExternalGoal('g1', 1, (.1, 0., 1.75), yaw_rad=1.)
    command = propose(external(goal=there, setpoint=None, setpoint_age_s=None, previous_velocity=(.15, 0., 0.)), CONFIG)
    assert command.state == 'AT_GOAL' and command.details['arrived']
    assert command.world_velocity[0] == pytest.approx(CONFIG.position_gain_per_s*.1)
    assert command.yaw_rate > 0                                       # turns to the goal's yaw once there
    near = ExternalGoal('g1', 1, (.45, 0., 1.7))                       # too near for SUPER: closed by the gain
    command = propose(external(goal=near, setpoint=None, setpoint_age_s=None), CONFIG)
    assert command.state == 'AT_GOAL' and not command.details['arrived']


def test_the_limits_and_the_lidar_step_check_stay():
    command = propose(external(points=column(1., 0.)), CONFIG)
    assert command.state == 'HOLD' and 'obstacle' in command.limits and command.linear_flu[:2] == (0., 0.)
    fast = propose(external(setpoint=Setpoint((.5, 0., 1.6), (3., 0., 0.)), previous_velocity=(1.2, 0., 0.)), CONFIG)
    assert 'speed' in fast.limits and math.hypot(*fast.linear_flu[:2]) <= CONFIG.max_speed_m_s+1e-9
    fenced = propose(external(geofence=Geofence((-29.9, 0.), 30., .5, 6.), external_goal=ExternalGoal(
        'g1', 1, (-1., 0., 1.7)), setpoint=Setpoint((.2, 0., 1.6), (.5, 0., 0.))), CONFIG)
    assert 'geofence' in fenced.limits


def test_a_tracked_person_is_still_kept_out_of():
    command = propose(external(target=target(2.3), target_age_s=.05,
                               setpoint=Setpoint((.5, 0., 1.6), (1.2, 0., 0.))), CONFIG)
    assert 'person keep-out' in command.limits


def test_the_external_description_never_raises():
    for i in (external(), external(goal=None), external(position=None), external(age=9.)):
        out = describe(i, propose(i, CONFIG), CONFIG)
        assert out['headline']


def test_both_flies_a_held_goal_and_the_person_otherwise():
    from track_fly.super_follow import active_source
    keeper = GoalKeeper()
    assert active_source('both', keeper) == 'person' and active_source('external', keeper) == 'external'
    keeper.receive(goal_message(stamp=1), 0., FENCE, CONFIG)
    assert active_source('both', keeper) == 'external' and active_source('person', keeper) == 'person'
    # not repeated: still the goal (held), never handed over to the person by itself
    goal, age, _ = keeper.current(100.)
    assert active_source('both', keeper) == 'external'
    assert propose(external(goal=goal, age=age), CONFIG).state == 'HOLD'
    keeper.reset()
    assert active_source('both', keeper) == 'person'
