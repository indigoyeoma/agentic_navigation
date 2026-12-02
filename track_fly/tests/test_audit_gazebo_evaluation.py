import importlib.util
import math
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location('audit_gazebo_evaluation', Path(__file__).resolve().parents[1] / 'scripts/audit_gazebo_evaluation.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def sample(t, p, frame='track_fly_world'):
    return {'stamp_ns': t, 'position': p, 'frame': frame}


def test_pillars_and_sampled_distance():
    world = Path(__file__).resolve().parents[1] / 'gazebo/worlds/person_follow.sdf'
    pillars = module.read_pillars(world)
    assert len(pillars) == 25
    assert module.read_drone_radius(world.parents[1] / 'models/track_fly_drone/model.sdf') == .55
    record = {'odometry_ground_truth': [sample(100, [3, 1, 1.5]), sample(200, [3, .5, 1.5])],
              'actor_pose_evaluation': [sample(99, [3, 1.2, 1.0])]}
    result = module.audit(record, pillars, radius=.52, max_skew_ns=10)
    assert result['closest_pillar'] == 'pillar_3_p0'
    assert result['minimum_sampled_horizontal_pillar_clearance_m'] == pytest.approx(-.24)
    assert result['minimum_sampled_horizontal_actor_root_distance_m'] == pytest.approx(.2)
    assert result['minimum_sampled_3d_actor_root_distance_m'] == pytest.approx(math.hypot(.2, .5))
    assert result['paired_samples'] == 1
    assert result['unpaired_drone_samples'] == 1
    assert result['sampled_drone_path_length_m'] == pytest.approx(.5)
    assert result['median_sampled_horizontal_actor_root_distance_m'] == pytest.approx(.2)
    assert result['p95_sampled_horizontal_actor_root_distance_m'] == pytest.approx(.2)
    assert result['selected_window'] is None


def test_missing_actor_and_invalid_order_or_frame():
    drone = [sample(2, [0, 0, 0])]
    record = {'odometry_ground_truth': drone, 'actor_pose_evaluation': []}
    assert module.audit(record, [('post', 0, 2, .2)])['minimum_sampled_horizontal_actor_root_distance_m'] is None
    record['odometry_ground_truth'] = drone + [sample(1, [0, 0, 0])]
    with pytest.raises(ValueError):
        module.audit(record, [('post', 0, 2, .2)])
    record['odometry_ground_truth'] = [sample(1, [0, 0, 0], 'other')]
    with pytest.raises(ValueError):
        module.audit(record, [('post', 0, 2, .2)])


def test_selected_window_uses_time_and_marks_missing_heartbeats_unknown():
    second = 1_000_000_000
    def heartbeat(t, state, observed):
        return {'stamp_ns': int(t*second), 'target': {'status': state, 'last_observed_ns': int(observed*second)}}
    record = {'selection': {'stamp_ns': second}, 'targets': [
        heartbeat(1., 'tracking', 1.), heartbeat(1.1, 'predicted', 1.),
        heartbeat(2., 'tracking', 1.9), heartbeat(4.5, 'lost', 1.9)]}
    result = module.target_window(record, 5*second)
    assert result['state_fraction_of_selected_window'] == pytest.approx({
        'unselected': 0., 'acquiring': 0., 'tracking': .1, 'predicted': .075, 'lost': .075, 'unknown': .75})
    assert result['heartbeat_max_gap_s'] == pytest.approx(2.5)
    assert result['max_reported_observation_gap_s'] == pytest.approx(3.1)
    assert result['reported_distinct_observations'] == 2


def test_no_heartbeats_is_unknown_and_distance_percentile_uses_samples():
    second = 1_000_000_000
    window = module.target_window({'selection': {'stamp_ns': second}, 'targets': []}, 3*second)
    assert window['state_fraction_of_selected_window']['unknown'] == 1.
    assert window['max_reported_observation_gap_s'] is None
    assert module.percentile([1., 3., 5.], .95) == pytest.approx(4.8)
    assert module.percentile([], .95) is None
