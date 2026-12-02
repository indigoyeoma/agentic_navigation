"""The scripted-goal Gazebo run (run_gazebo.py --goals): goal parsing, the message, and the analysis, offline."""
import json
import math

import pytest

from scripts.analyze_gazebo import analyze_goals
from scripts.gazebo_goals import message, parse_goals
from track_fly.super_follow import parse_goal


def test_goals_are_parsed_with_the_default_height():
    assert parse_goals('9,5.5;8.6,-3,2', 1.5) == [(9., 5.5, 1.5), (8.6, -3., 2.)]
    for bad in ('', '1', '1,2,3,4', '1,nan', 'a,b'):
        with pytest.raises(ValueError):
            parse_goals(bad, 1.5)


def test_the_runner_speaks_the_followers_goal_schema():
    goal, _ = parse_goal(message(5, 'g1', (1., 2., 1.5)))
    assert goal.xyz == (1., 2., 1.5) and goal.goal_id == 'g1'
    assert parse_goal(message(6, '*', cancel=True)) == (None, '*')


def test_the_analysis_measures_each_goal(tmp_path):
    ns = 1_000_000_000
    poses = [{'stamp_ns': int(t*ns), 'position': [min(t, 5.), 0., 1.5], 'linear_velocity': [1. if t < 5 else 0., 0., 0.]}
             for t in [k*.1 for k in range(120)]]
    record = {'odometry_ground_truth': poses, 'goal_messages': [{'received_ns': 0}],
              'shadow_status': [{'stamp_ns': int(t*ns), 'state': 'GOTO' if t < 5 else 'AT_GOAL', 'reason': 'x',
                                 'limits': [], 'world_velocity': [0., 0., 0.]} for t in range(12)],
              'super_commands': [{'stamp_ns': 0, 'position': [0., 0., 1.4]}, {'stamp_ns': ns // 10,
                                                                               'position': [3., 0., 1.4]}]}
    goals = {'goals': [{'id': 'g1', 'xyz': [5., 0., 1.5], 'sent_at_sim_s': 0., 'result': 'arrived'},
                       {'id': 'g2', 'xyz': [5., 9., 1.5], 'sent_at_sim_s': 8., 'result': 'timeout'}],
             'cancelled_at_sim_s': 10.}
    out = analyze_goals(tmp_path, record, goals)
    first, second = out['goals']
    assert first['reached'] and first['time_to_reach_s'] == pytest.approx(4.7, abs=.11)
    assert first['setpoint_jump_count'] == 1 and first['states'] == {'GOTO': 5, 'AT_GOAL': 3}
    assert not second['reached'] and second['final_distance_m'] == pytest.approx(9.)
    assert json.dumps(out) and math.isclose(out['speed_after_cancel_max_m_s'], 0.)
