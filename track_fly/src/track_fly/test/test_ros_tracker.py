"""Synthetic ROS-message coverage for selection and target state publication."""
import json
from dataclasses import asdict
from types import SimpleNamespace

import pytest
pytest.importorskip('rclpy')
from std_msgs.msg import String
from track_fly.ros_tracker import PersonTrackerNode, TrackerController
from track_fly.types import PersonMeasurement


def batch(stamp, positions=((0., 0., 2.),)):
    measurements = [PersonMeasurement(stamp, 'world', position, (.04,)*3,
                    (1., 0.), .9, (1., 2., 3., 4.)) for position in positions]
    return json.dumps({'schema': 'track_fly.measurements.v1', 'stamp_ns': stamp,
                       'frame': 'world', 'measurements': [asdict(m) for m in measurements]})


def selection(stamp, index=0):
    return json.dumps({'schema': 'track_fly.selection.v1', 'stamp_ns': stamp, 'index': index})


def test_disabled_has_no_topics_or_timer():
    import rclpy
    rclpy.init()
    node = PersonTrackerNode()
    try:
        assert not node._active and not hasattr(node, 'controller') and not hasattr(node, 'pub')
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_explicit_selection_freshness_confirmation_empty_and_loss():
    c = TrackerController()
    t = 1_000_000_000
    c.ingest(batch(t), t)
    assert c.snapshot(t)['target'] is None
    with pytest.raises(ValueError):
        c.select(selection(t, 1), t)
    assert c.select(selection(t), t).status == 'acquiring'
    for i in (1, 2):
        c.ingest(batch(t + i*100_000_000), t + i*100_000_000)
    assert c.snapshot(t + 200_000_000)['target']['status'] == 'tracking'
    with pytest.raises(ValueError):
        c.select(selection(t), t + 200_000_000)
    c.ingest(batch(t + 300_000_000, ()), t + 300_000_000)
    assert c.snapshot(t + 300_000_000)['target']['status'] == 'predicted'
    assert c.snapshot(t + 4_000_000_000)['target']['status'] == 'lost'


def test_timer_only_gap_requires_multiframe_reacquisition():
    c = TrackerController()
    t = 1_000_000_000
    c.ingest(batch(t), t)
    c.select(selection(t), t)
    for i in (1, 2):
        c.ingest(batch(t + i*100_000_000), t + i*100_000_000)
    assert c.snapshot(t + 600_000_000)['target']['status'] == 'predicted'
    for i in (7, 8):
        c.ingest(batch(t + i*100_000_000), t + i*100_000_000)
        assert c.snapshot(t + i*100_000_000)['target']['status'] == 'predicted'
    c.ingest(batch(t + 900_000_000), t + 900_000_000)
    assert c.snapshot(t + 900_000_000)['target']['status'] == 'tracking'


def test_invalid_and_replayed_batches_do_not_replace_selection():
    c = TrackerController()
    t = 1_000_000_000
    c.ingest(batch(t), t)
    for bad in (batch(t), batch(t + 1).replace('"world"', '"other"'), '{bad'):
        with pytest.raises(ValueError):
            c.ingest(bad, t + 1)
    assert c.select(selection(t), t + 1).status == 'acquiring'


def test_stale_selection_is_rejected():
    c = TrackerController()
    t = 1_000_000_000
    c.ingest(batch(t), t)
    with pytest.raises(ValueError):
        c.select(selection(t), t + 600_000_000)
    assert c.tracker.estimate is None


def test_ros_callbacks_publish_versioned_target_and_fail_closed_on_clock_reversal():
    out, warnings = [], []
    current = [1_000_000_000]
    obj = SimpleNamespace(controller=TrackerController(), now_ns=lambda: current[0],
                          pub=SimpleNamespace(publish=out.append),
                          get_logger=lambda: SimpleNamespace(warning=warnings.append))
    msg = String(data=batch(current[0]))
    PersonTrackerNode.on_measurements(obj, msg)
    PersonTrackerNode.on_selection(obj, String(data=selection(current[0])))
    PersonTrackerNode.on_timer(obj)
    assert json.loads(out[-1].data)['target']['status'] == 'acquiring'
    assert json.loads(out[-1].data)['measurement_stream_fresh'] is True
    current[0] -= 1
    PersonTrackerNode.on_timer(obj)
    assert json.loads(out[-1].data)['target'] is None
    assert json.loads(out[-1].data)['measurement_stream_fresh'] is False


def test_empty_valid_observation_renews_batch_freshness_but_dropout_does_not():
    c = TrackerController()
    t = 1_000_000_000
    initial = c.snapshot(t)
    assert initial['last_measurement_stamp_ns'] is None
    assert initial['measurement_stream_fresh'] is False
    c.ingest(batch(t), t)
    c.select(selection(t), t)
    for i in (1, 2):
        c.ingest(batch(t + i*100_000_000), t + i*100_000_000)
    empty = t + 300_000_000
    c.ingest(batch(empty, ()), empty)
    report = c.snapshot(empty)
    assert report['target']['status'] == 'predicted'
    assert report['last_measurement_stamp_ns'] == empty
    assert report['measurement_stream_fresh'] is True
    # A rejected batch must not renew the transport freshness clock.
    with pytest.raises(ValueError):
        c.ingest('{bad', empty + 100_000_000)
    report = c.snapshot(empty + 600_000_000)
    assert report['target']['status'] == 'predicted'
    assert report['last_measurement_stamp_ns'] == empty
    assert report['measurement_stream_fresh'] is False


def test_ambiguous_identity_reason_survives_later_prediction_and_timeout():
    c = TrackerController()
    t = 1_000_000_000
    c.ingest(batch(t), t)
    c.select(selection(t), t)
    for i in (1, 2):
        c.ingest(batch(t + i*100_000_000), t + i*100_000_000)
    c.ingest(batch(t + 300_000_000, ((.1, 0., 2.), (-.1, 0., 2.))), t + 300_000_000)
    for now in (t + 300_000_000, t + 600_000_000, t + 4_000_000_000):
        report = c.snapshot(now)
        assert report['target']['status'] == 'lost'
        assert report['reason'] == 'ambiguous person identity; explicit reselection required'


def test_empty_batch_distinguishes_matched_depth_from_depth_dropout():
    c = TrackerController()
    t = 1_000_000_000
    msg = json.loads(batch(t, ()))
    msg['depth_stamp_ns'] = t - 1_000_000
    c.ingest(json.dumps(msg), t)
    report = c.snapshot(t)
    assert report['measurement_stream_fresh'] is True
    assert report['aligned_depth_matched'] is True
    assert report['last_batch_depth_stamp_ns'] == t - 1_000_000
    assert report['last_matched_depth_stamp_ns'] == t - 1_000_000
    assert report['depth_stream_fresh'] is True
    bad = json.loads(batch(t + 100_000_000, ()))
    bad['depth_stamp_ns'] = t  # outside the pairing tolerance
    with pytest.raises(ValueError, match='pairing timestamp'):
        c.ingest(json.dumps(bad), t + 100_000_000)
    absent = json.loads(batch(t + 100_000_000, ()))
    absent['depth_stamp_ns'] = None
    c.ingest(json.dumps(absent), t + 100_000_000)
    report = c.snapshot(t + 100_000_000)
    assert report['measurement_stream_fresh'] is True
    assert report['aligned_depth_matched'] is False
    assert report['last_batch_depth_stamp_ns'] is None
    assert report['last_matched_depth_stamp_ns'] == t - 1_000_000
    assert report['depth_stream_fresh'] is True
    # Unmatched batches can continue to arrive during a real depth outage.
    absent['stamp_ns'] = t + 500_000_000
    c.ingest(json.dumps(absent), t + 500_000_000)
    report = c.snapshot(t + 500_000_000)
    assert report['measurement_stream_fresh'] is True
    assert report['depth_stream_fresh'] is False
    assert report['last_matched_depth_stamp_ns'] == t - 1_000_000


def test_opt_in_lost_search_fields_and_same_identity_reacquisition():
    controller=TrackerController(auto_reacquire_lost=True)
    t=1_000_000_000
    controller.ingest(batch(t),t);controller.select(selection(t),t)
    for source in (t+100_000_000,t+200_000_000):controller.ingest(batch(source),source)
    report=controller.snapshot(t+2_500_000_000)
    assert report['target']['status']=='lost'
    assert report['selected_person_search_active'] is True
    assert report['selected_person_search_radius_m']==3.
    assert report['selected_person_search_deadline_ns']==t+10_500_000_000
    identity=report['target']['track_id']
    for i in range(3):
        source=t+2_600_000_000+i*100_000_000
        controller.ingest(batch(source),source)
        report=controller.snapshot(source)
        assert report['target']['track_id']==identity
        assert report['target']['status']==('tracking' if i==2 else 'lost')
    assert report['selected_person_search_active'] is False
    assert report['selected_person_search_center'] is None


def mono_batch(stamp, positions=((0., 0., 2.),)):
    obj = json.loads(batch(stamp, positions))
    obj.update(observation_source='rgb_ground_plane', observation_stamp_ns=stamp, depth_stamp_ns=None)
    return json.dumps(obj)


def test_monocular_observation_freshness_never_claims_depth():
    c = TrackerController(observation_source='rgb_ground_plane')
    t = 1_000_000_000
    c.ingest(mono_batch(t), t)
    c.select(selection(t), t)
    for i in (1,2):
        c.ingest(mono_batch(t+i*100_000_000), t+i*100_000_000)
    value = c.snapshot(t+200_000_000)
    assert value['target']['status'] == 'tracking'
    assert value['observation_source'] == 'rgb_ground_plane'
    assert value['last_observation_stamp_ns'] == t+200_000_000
    assert value['observation_stream_fresh'] is True
    assert value['depth_stream_fresh'] is False
    assert value['last_matched_depth_stamp_ns'] is None
    assert value['aligned_depth_matched'] is False
    value = c.snapshot(t+800_000_001)
    assert value['observation_stream_fresh'] is False


def test_tracker_rejects_mixed_observation_sources_and_false_source_stamp():
    t = 1_000_000_000
    c = TrackerController(observation_source='rgb_ground_plane')
    for update in ({'observation_source':'rgbd'}, {'observation_stamp_ns':t-1}, {'depth_stamp_ns':t}):
        obj = json.loads(mono_batch(t))
        obj.update(update)
        with pytest.raises(ValueError, match='source'):
            c.ingest(json.dumps(obj), t)
    with pytest.raises(ValueError, match='source'):
        TrackerController().ingest(mono_batch(t), t)
    with pytest.raises(ValueError, match='source'):
        TrackerController(observation_source='other')


BASE_FIELDS = {'schema', 'stamp_ns', 'frame', 'target', 'last_measurement_stamp_ns',
               'measurement_stream_fresh', 'observation_source', 'last_observation_stamp_ns',
               'observation_stream_fresh', 'last_batch_depth_stamp_ns', 'aligned_depth_matched',
               'last_matched_depth_stamp_ns', 'depth_stream_fresh', 'selected_person_search_active',
               'selected_person_search_deadline_ns', 'selected_person_search_center',
               'selected_person_search_radius_m', 'selected_person_search_started_ns', 'reason'}
# Evidence other than ranged camera observations (bearing-only and LiDAR updates).
SUPPORT_FIELDS = {'last_visual_stamp_ns', 'lidar_last_update_stamp_ns', 'lidar_updates', 'lidar_note',
                  'bearing_updates', 'bearing_streak', 'lidar_person_shapes', 'lidar_shape_purpose',
                  'lidar_shape_stamp_ns'}
ASSOCIATION_FIELDS = {'association_stamp_ns': (int, type(None)), 'association_outcome': (str,),
                      'association_held_for_confirmation': (bool,),
                      'association_consecutive_updates': (int,), 'association_pending_matches': (int,),
                      'association_competitors': (int,),
                      'association_appearance_distance': (float, type(None)),
                      'association_anchor_distance': (float, type(None)),
                      'association_appearance_limit': (float, type(None)),
                      'association_innovation_sigma': (float, type(None)),
                      'association_gate_radius_m': (float, type(None)),
                      'association_template_drift': (float, type(None))}


def test_association_quality_is_added_beside_the_existing_target_fields():
    from track_fly.types import TargetEstimate
    c = TrackerController()
    t = 1_000_000_000
    reports = [c.snapshot(t)]
    c.ingest(batch(t), t)
    c.select(selection(t), t)
    for i in (1, 2, 3):
        c.ingest(batch(t + i*100_000_000), t + i*100_000_000)
    reports.append(c.snapshot(t + 300_000_000))
    c.ingest(batch(t + 400_000_000, ()), t + 400_000_000)
    reports.append(c.snapshot(t + 400_000_000))
    c.ingest(batch(t + 500_000_000), t + 500_000_000)
    reports.append(c.snapshot(t + 500_000_000))
    for report in reports:
        # Nothing existing was renamed or removed, the additions are top level
        # only, and the nested estimate still parses with the strict contract
        # the follower and the visualization apply.
        assert set(report) == BASE_FIELDS | set(ASSOCIATION_FIELDS) | SUPPORT_FIELDS
        for name, kinds in ASSOCIATION_FIELDS.items():
            assert type(report[name]) in kinds, name
        decoded = json.loads(json.dumps(report, allow_nan=False))
        if decoded['target'] is not None:
            TargetEstimate(**decoded['target'])
    unselected, tracking, missed, held = reports
    assert unselected['association_outcome'] == 'none' and unselected['association_stamp_ns'] is None
    assert tracking['association_outcome'] == 'updated' and tracking['association_consecutive_updates'] == 3
    assert tracking['association_stamp_ns'] == t + 300_000_000
    assert tracking['association_appearance_distance'] == pytest.approx(0., abs=1e-6)
    assert tracking['association_anchor_distance'] == pytest.approx(0., abs=1e-6)
    assert tracking['association_appearance_limit'] == pytest.approx(.30)
    assert tracking['association_competitors'] == 0 and tracking['association_held_for_confirmation'] is False
    assert missed['association_outcome'] == 'no_candidate' and missed['association_consecutive_updates'] == 0
    assert missed['target']['status'] == 'predicted' and missed['association_appearance_distance'] is None
    assert held['association_outcome'] == 'held' and held['association_held_for_confirmation'] is True
    assert held['association_pending_matches'] == 1 and held['target']['status'] == 'predicted'
    assert held['target']['track_id'] == tracking['target']['track_id']


def test_clock_fault_heartbeat_carries_the_same_fields():
    out = []
    current = [1_000_000_000]
    obj = SimpleNamespace(controller=TrackerController(), now_ns=lambda: current[0],
                          pub=SimpleNamespace(publish=out.append),
                          get_logger=lambda: SimpleNamespace(warning=lambda _: None))
    PersonTrackerNode.on_timer(obj)
    current[0] -= 1
    PersonTrackerNode.on_timer(obj)
    normal, fault = (json.loads(m.data) for m in out)
    assert set(normal) == set(fault) == BASE_FIELDS | set(ASSOCIATION_FIELDS) | SUPPORT_FIELDS
    assert fault['target'] is None and fault['association_outcome'] == 'none'
    assert fault['association_held_for_confirmation'] is False


def test_other_people_in_the_selection_batch_cannot_replace_the_selection():
    c = TrackerController()
    t = 1_000_000_000
    target, other = (0., 0., 2.), (0., .6, 2.)
    c.ingest(batch(t, (target, other)), t)
    c.select(selection(t, 0), t)
    for i in (1, 2, 3):
        c.ingest(batch(t + i*100_000_000, (target, other)), t + i*100_000_000)
    report = c.snapshot(t + 300_000_000)
    assert report['target']['status'] == 'tracking' and report['association_competitors'] == 1
    seen = report['target']['last_observed_ns']
    # The selected person is not detected; the other one, with an identical
    # descriptor and inside the position gate, is the only detection.
    for i in (4, 5, 6, 7, 8):
        c.ingest(batch(t + i*100_000_000, (other,)), t + i*100_000_000)
        report = c.snapshot(t + i*100_000_000)
        assert report['target']['status'] == 'predicted'
        assert report['target']['last_observed_ns'] == seen
        assert report['association_outcome'] == 'known_other'
    assert report['target']['position'][1] == pytest.approx(0., abs=.05)


def test_selection_without_appearance_descriptor_is_rejected():
    c = TrackerController()
    t = 1_000_000_000
    obj = json.loads(batch(t))
    obj['measurements'][0]['appearance'] = []
    c.ingest(json.dumps(obj), t)
    with pytest.raises(ValueError, match='appearance descriptor'):
        c.select(selection(t), t)
    assert c.tracker.estimate is None and c.snapshot(t)['target'] is None


def test_lidar_shapes_hold_a_person_out_of_view_in_the_tracker_controller():
    import numpy as np
    from track_fly.lidar_person import LidarPersonConfig
    c = TrackerController(belief_options={'lidar_support_max_ns': 10_000_000_000},
                          lidar_shape_config=LidarPersonConfig(max_elevation_rad=.9))
    t = 1_000_000_000
    position = (5., 0., 1.)
    c.ingest(batch(t, (position,)), t)
    c.select(selection(t), t)
    for i in (1, 2, 3):
        c.ingest(batch(t + i*100_000_000, (position,)), t + i*100_000_000)
    rng = np.random.default_rng(1)
    angle = rng.uniform(np.pi/2, 3*np.pi/2, 150)
    person = np.stack([5.+.25*np.cos(angle), .25*np.sin(angle), rng.uniform(.1, 1.75, 150)], axis=1)
    # While the camera sees the person nothing is looked for.
    assert c.ingest_lidar(person, (0., 0., 1.8), t + 300_000_000, t + 300_000_000) == []
    now = t + 300_000_000
    for i in range(1, 40):                                         # 3.9 s out of view
        now += 100_000_000
        c.ingest(batch(now, ()), now)
        shapes = c.ingest_lidar(person, (0., 0., 1.8), now, now)
    report = c.snapshot(now)
    assert report['target']['status'] == 'predicted' and report['lidar_updates'] > 30
    assert report['lidar_shape_purpose'] == 'gap' and len(report['lidar_person_shapes']) == 1
    assert len(shapes) == 1 and report['last_visual_stamp_ns'] == t + 300_000_000
    with pytest.raises(ValueError):
        c.ingest_lidar(person, (0., 0., 1.8), now - 2_000_000_000, now)
    with pytest.raises(ValueError):
        TrackerController(lost_search_window_s=121.)
