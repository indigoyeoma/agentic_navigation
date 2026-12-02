"""In-process synthetic messages only: detector boxes through the ROS tracker."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
pytest.importorskip('rclpy')
pytest.importorskip('cv_bridge')
pytest.importorskip('vision_msgs')
from cv_bridge import CvBridge
from geometry_msgs.msg import TransformStamped
from sensor_msgs.msg import CameraInfo
from std_msgs.msg import String
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose

from track_fly.depth import DepthConfig
from track_fly.ros_rgbd import CameraInfoHistory, RgbdReadOnly
from track_fly.ros_tracker import PersonTrackerNode, TrackerController
from track_fly.sync import RgbdSynchronizer


def stamp(header, ns):
    header.stamp.sec, header.stamp.nanosec = divmod(ns, 1_000_000_000)
    header.frame_id = 'optical'


def test_synthetic_box_to_belief_empty_depth_gap_reacquisition_and_loss():
    now = [1_000_000_000]
    bridge = CvBridge()
    transform = TransformStamped()
    transform.transform.rotation.w = 1.
    transform.transform.translation.x = 1.
    measurements, targets, errors = [], [], []
    rgbd = SimpleNamespace(sync=RgbdSynchronizer(12), bridge=bridge,
        info_history=CameraInfoHistory(12), config=DepthConfig(), label='person', world='world',
        buffer=SimpleNamespace(lookup_transform=lambda *args, **kwargs: transform),
        pub=SimpleNamespace(publish=measurements.append),
        get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=now[0])),
        reject=errors.append)
    tracker = SimpleNamespace(controller=TrackerController(), now_ns=lambda: now[0],
        pub=SimpleNamespace(publish=targets.append),
        get_logger=lambda: SimpleNamespace(warning=errors.append))

    def observe(seconds, *, detected=True, with_depth=True):
        now[0] = round(seconds * 1_000_000_000)
        ci = CameraInfo()
        ci.width = ci.height = 20
        ci.p = [10., 0., 10., 0., 0., 10., 10., 0., 0., 0., 1., 0.]
        stamp(ci.header, now[0])
        rgbd.info_history.add(ci)
        rgb = bridge.cv2_to_imgmsg(np.full((20, 20, 3), (200, 20, 10), dtype=np.uint8), encoding='rgb8')
        stamp(rgb.header, now[0])
        RgbdReadOnly.on_rgb(rgbd, rgb)
        if with_depth:
            depth = bridge.cv2_to_imgmsg(np.full((20, 20), 2000, np.uint16), encoding='16UC1')
            stamp(depth.header, now[0])
            RgbdReadOnly.on_depth(rgbd, depth)
        det = Detection2DArray()
        stamp(det.header, now[0])
        if detected:
            item = Detection2D()
            item.bbox.center.position.x = item.bbox.center.position.y = 10.
            item.bbox.size_x = item.bbox.size_y = 20.
            hypothesis = ObjectHypothesisWithPose()
            hypothesis.hypothesis.class_id = 'person'
            hypothesis.hypothesis.score = .9
            item.results = [hypothesis]
            det.detections = [item]
        before = len(measurements)
        RgbdReadOnly.on_detection(rgbd, det)
        assert not errors and len(measurements) == before + 1
        data = json.loads(measurements[-1].data)
        assert data['stamp_ns'] == now[0] and data['frame'] == 'world'
        PersonTrackerNode.on_measurements(tracker, measurements[-1])
        assert not errors
        return data

    first = observe(1.)
    assert first['depth_stamp_ns'] == now[0]
    assert tracker.controller.snapshot(now[0])['aligned_depth_matched'] is True
    assert first['measurements'][0]['bearing_origin'] == [1., 0., 0.]
    assert first['measurements'][0]['bearing_direction'] == pytest.approx([0., 0., 1.])
    select = String(data=json.dumps({'schema': 'track_fly.selection.v1', 'stamp_ns': now[0], 'index': 0}))
    PersonTrackerNode.on_selection(tracker, select)
    observe(1.1)
    observe(1.2)
    assert tracker.controller.snapshot(now[0])['target']['status'] == 'tracking'
    empty = observe(1.3, detected=False, with_depth=False)
    assert empty['measurements'] == []
    assert empty['depth_stamp_ns'] is None
    assert tracker.controller.snapshot(now[0])['aligned_depth_matched'] is False
    assert tracker.controller.snapshot(now[0])['depth_stream_fresh'] is True
    assert tracker.controller.snapshot(now[0])['target']['status'] == 'predicted'
    bearing = observe(1.4, with_depth=False)['measurements'][0]
    assert bearing['position'] is None and bearing['bearing_origin'] == [1., 0., 0.]
    assert bearing['bearing_direction'] == pytest.approx([0., 0., 1.])
    assert tracker.controller.snapshot(now[0])['aligned_depth_matched'] is False
    for sec in (1.5, 1.6, 1.7):
        observe(sec)
    assert tracker.controller.snapshot(now[0])['target']['status'] == 'tracking'
    assert tracker.controller.snapshot(now[0])['aligned_depth_matched'] is True
    # No messages at all: the timer enters recovery, then matching observations
    # must be confirmed again before following can resume.
    now[0] = 2_100_000_000
    PersonTrackerNode.on_timer(tracker)
    assert json.loads(targets[-1].data)['target']['status'] == 'predicted'
    assert json.loads(targets[-1].data)['aligned_depth_matched'] is True
    for sec in (2.2, 2.3):
        observe(sec)
        assert tracker.controller.snapshot(now[0])['target']['status'] == 'predicted'
    observe(2.4)
    assert tracker.controller.snapshot(now[0])['target']['status'] == 'tracking'
    now[0] = 6_000_000_000
    PersonTrackerNode.on_timer(tracker)
    assert json.loads(targets[-1].data)['target']['status'] == 'lost'
    assert json.loads(targets[-1].data)['aligned_depth_matched'] is False
    assert json.loads(targets[-1].data)['depth_stream_fresh'] is False
    assert not errors
