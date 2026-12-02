"""Synthetic ROS message tests; skipped without ROS dependencies."""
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
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose
from track_fly.ros_rgbd import CameraInfoHistory, RgbdReadOnly, camera_from_info, parse_detections
from track_fly.sync import RgbdSynchronizer
from track_fly.depth import DepthConfig


def info():
    m = CameraInfo()
    m.width = m.height = 20
    m.header.frame_id = 'optical'
    m.header.stamp.sec = 1
    m.p = [10., 0., 10., 0., 0., 10., 10., 0., 0., 0., 1., 0.]
    return m


def boxes():
    m = Detection2DArray()
    m.header.frame_id = 'optical'
    m.header.stamp.sec = 1
    d = Detection2D()
    d.bbox.center.position.x = d.bbox.center.position.y = 10.
    d.bbox.size_x = d.bbox.size_y = 20.
    hyp = ObjectHypothesisWithPose()
    hyp.hypothesis.class_id = 'person'
    hyp.hypothesis.score = 0.9
    d.results = [hyp]
    m.detections = [d]
    return m


def history(msg):
    cache = CameraInfoHistory(12)
    cache.add(msg)
    return cache


def test_detection_and_calibration_validation():
    assert camera_from_info(info()).fx == 10
    assert parse_detections(boxes(), 'person').detections[0].box == (0., 0., 20., 20.)
    m = info()
    m.p[3] = 1.
    with pytest.raises(ValueError):
        camera_from_info(m)
    d = boxes()
    d.detections[0].bbox.center.theta = 0.5
    with pytest.raises(ValueError):
        parse_detections(d, 'person')
    d.detections[0].bbox.center.theta = float('nan')
    with pytest.raises(ValueError):
        parse_detections(d, 'person')


@pytest.mark.parametrize('encoding,dtype,depth_value,padded', [('16UC1', np.uint16, 2000, False), ('32FC1', np.float32, 2., False), ('16UC1', np.uint16, 2000, True)])
def test_synthetic_ros_inputs_to_world_measurement(encoding, dtype, depth_value, padded):
    t = TransformStamped()
    t.transform.rotation.w = 1.
    t.transform.translation.x = 1.
    out, dropped = [], []
    class Buffer:
        def lookup_transform(self, target, source, time, timeout):
            assert (target, source, time.nanoseconds) == ('world', 'optical', 1_000_000_000)
            return t
    obj = SimpleNamespace(sync=RgbdSynchronizer(max_frames=3), bridge=CvBridge(),
                          info_history=history(info()), config=DepthConfig(), label='person', world='world',
                          buffer=Buffer(), pub=SimpleNamespace(publish=out.append),
                          get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=1_010_000_000)),
                          reject=dropped.append)
    rgb = obj.bridge.cv2_to_imgmsg(np.zeros((20, 20, 3), np.uint8), encoding='rgb8')
    depth = obj.bridge.cv2_to_imgmsg(np.full((20, 20), depth_value, dtype), encoding=encoding)
    if padded:
        rows = np.full((20, 22), depth_value, dtype=dtype)
        rows[:, 20:] = 0
        depth.step = rows.strides[0]
        depth.data = rows.tobytes()
    for msg in (rgb, depth):
        msg.header.frame_id = 'optical'
        msg.header.stamp.sec = 1
    RgbdReadOnly.on_rgb(obj, rgb)
    RgbdReadOnly.on_depth(obj, depth)
    RgbdReadOnly.on_detection(obj, boxes())
    assert not dropped
    data = json.loads(out[0].data)
    assert data['schema'] == 'track_fly.measurements.v1'
    assert data['stamp_ns'] == 1_000_000_000 and data['frame'] == 'world'
    assert data['measurements'][0]['position'] == pytest.approx([0.9, -0.1, 2.0])
    # Replay is rejected and no second message is published.
    RgbdReadOnly.on_detection(obj, boxes())
    assert dropped and len(out) == 1


@pytest.mark.parametrize('with_depth', [False, True])
def test_empty_detection_batch_preserves_source_stamp_and_world_frame(with_depth):
    t = TransformStamped()
    t.transform.rotation.w = 1.
    out, dropped = [], []
    obj = SimpleNamespace(sync=RgbdSynchronizer(max_frames=3), bridge=CvBridge(),
        info_history=history(info()), config=DepthConfig(), label='person', world='world',
        buffer=SimpleNamespace(lookup_transform=lambda *args, **kwargs: t),
        pub=SimpleNamespace(publish=out.append),
        get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=1_010_000_000)),
        reject=dropped.append)
    rgb = obj.bridge.cv2_to_imgmsg(np.zeros((20, 20, 3), np.uint8), encoding='rgb8')
    rgb.header.frame_id = 'optical'
    rgb.header.stamp.sec = 1
    RgbdReadOnly.on_rgb(obj, rgb)
    if with_depth:
        depth = obj.bridge.cv2_to_imgmsg(np.full((20, 20), 2000, np.uint16), encoding='16UC1')
        depth.header.frame_id = 'optical'
        depth.header.stamp.sec = 1
        RgbdReadOnly.on_depth(obj, depth)
    detections = boxes()
    detections.detections = []
    RgbdReadOnly.on_detection(obj, detections)
    assert not dropped
    data = json.loads(out[0].data)
    assert data['stamp_ns'] == 1_000_000_000 and data['frame'] == 'world'
    assert data['depth_stamp_ns'] == (1_000_000_000 if with_depth else None)
    assert data['measurements'] == []


def test_disabled_by_default_has_no_data_subscriptions_or_measurement_publisher():
    import rclpy
    rclpy.init()
    node = RgbdReadOnly()
    try:
        assert not node._active
        assert not hasattr(node, 'sync')
        assert not hasattr(node, 'pub')
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_real_local_tf_buffer_interpolates_at_image_stamp_and_rejects_extrapolation():
    from tf2_ros import Buffer
    import rclpy

    rclpy.init()
    try:
        buffer = Buffer()
        # 90-degree optical-frame yaw at both samples, translating along world x.
        for sec, x in ((1, 1.), (2, 3.)):
            t = TransformStamped()
            t.header.frame_id = 'world'
            t.child_frame_id = 'optical'
            t.header.stamp.sec = sec
            t.transform.translation.x = x
            t.transform.rotation.z = t.transform.rotation.w = 2 ** -0.5
            buffer.set_transform(t, 'synthetic_test')

        out, dropped = [], []
        cam_info = info()
        cam_info.header.stamp.nanosec = 500_000_000
        obj = SimpleNamespace(sync=RgbdSynchronizer(max_frames=3), bridge=CvBridge(),
            info_history=history(cam_info), config=DepthConfig(), label='person', world='world', buffer=buffer,
            pub=SimpleNamespace(publish=out.append),
            get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=1_510_000_000)),
            reject=dropped.append)
        rgb = obj.bridge.cv2_to_imgmsg(np.zeros((20, 20, 3), np.uint8), encoding='rgb8')
        depth = obj.bridge.cv2_to_imgmsg(np.full((20, 20), 2000, np.uint16), encoding='16UC1')
        for msg in (rgb, depth):
            msg.header.frame_id = 'optical'
            msg.header.stamp.sec = 1
            msg.header.stamp.nanosec = 500_000_000
        RgbdReadOnly.on_rgb(obj, rgb)
        RgbdReadOnly.on_depth(obj, depth)
        det = boxes()
        det.header.stamp.nanosec = 500_000_000
        RgbdReadOnly.on_detection(obj, det)
        assert not dropped
        assert json.loads(out[0].data)['measurements'][0]['position'] == pytest.approx([2.1, -0.1, 2.])
        # No latest-transform fallback: a future request remains pending only
        # until its source-age deadline, then is dropped.
        det.header.stamp.sec = 3
        det.header.stamp.nanosec = 0
        cam_info.header.stamp.sec = 3
        cam_info.header.stamp.nanosec = 0
        obj.info_history.add(cam_info)
        obj.get_clock = lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=3_010_000_000))
        RgbdReadOnly.on_detection(obj, det)
        assert not dropped and obj._pending_detection is not None and len(out) == 1
        obj.get_clock = lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=3_251_000_000))
        RgbdReadOnly.on_retry(obj)
        assert dropped and len(out) == 1
    finally:
        rclpy.shutdown()


def test_delayed_detection_uses_matching_historical_calibration():
    cache = CameraInfoHistory(4)
    first = info()
    cache.add(first)
    # Updating or reusing a message object must not alter saved calibration.
    first.header.stamp.sec = 2
    first.p[0] = 25.
    cache.add(first)
    old = cache.match(1_000_000_000, 'optical', 50_000_000, 2_000_000_000)
    assert camera_from_info(old).fx == 10.
    with pytest.raises(ValueError):
        cache.match(1_500_000_000, 'optical', 50_000_000, 2_000_000_000)
    with pytest.raises(ValueError):
        cache.add(info())
    malformed = info()
    malformed.header.stamp.sec = 3
    malformed.header.stamp.nanosec = 1_000_000_000
    with pytest.raises(ValueError):
        cache.add(malformed)


def test_delayed_detection_after_newer_frames_keeps_its_original_info():
    t = TransformStamped()
    t.transform.rotation.w = 1.
    class Buffer:
        def lookup_transform(self, target, source, time, timeout):
            assert time.nanoseconds == 1_000_000_000
            return t
    out, dropped = [], []
    obj = SimpleNamespace(sync=RgbdSynchronizer(max_frames=12), bridge=CvBridge(),
        info_history=CameraInfoHistory(12), config=DepthConfig(), label='person', world='world',
        buffer=Buffer(), pub=SimpleNamespace(publish=out.append),
        get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=1_160_000_000)),
        reject=dropped.append)
    for i in range(5):
        rgb = obj.bridge.cv2_to_imgmsg(np.zeros((20, 20, 3), np.uint8), encoding='rgb8')
        depth = obj.bridge.cv2_to_imgmsg(np.full((20, 20), 2000, np.uint16), encoding='16UC1')
        camera = info()
        camera.p[0] = 10. if i == 0 else 20.
        for msg in (rgb, depth, camera):
            msg.header.frame_id = 'optical'
            msg.header.stamp.sec = 1
            msg.header.stamp.nanosec = i * 30_000_000
        RgbdReadOnly.on_rgb(obj, rgb)
        RgbdReadOnly.on_depth(obj, depth)
        RgbdReadOnly.on_info(obj, camera)
    RgbdReadOnly.on_detection(obj, boxes())
    assert not dropped
    assert json.loads(out[0].data)['measurements'][0]['position'] == pytest.approx([-0.1, -0.1, 2.])


def test_pending_detection_retries_exact_tf_and_late_rgb_without_blocking():
    from tf2_ros import TransformException
    out, dropped, requests = [], [], []
    now, ready = [1_010_000_000], [False]
    t = TransformStamped()
    t.transform.rotation.w = 1.

    class Buffer:
        def lookup_transform(self, target, source, time, timeout):
            requests.append((target, source, time.nanoseconds, timeout.nanoseconds))
            if not ready[0]:
                raise TransformException('future TF')
            return t

    obj = SimpleNamespace(sync=RgbdSynchronizer(max_frames=3), bridge=CvBridge(),
        info_history=CameraInfoHistory(3), config=DepthConfig(), label='person', world='world',
        buffer=Buffer(), pub=SimpleNamespace(publish=out.append),
        get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=now[0])),
        reject=dropped.append)
    original = boxes()
    RgbdReadOnly.on_detection(obj, original)
    assert obj._pending_detection is not None and not out and not dropped
    # Retained metadata does not alias a caller-owned detection message.
    original.header.frame_id = 'mutated'
    RgbdReadOnly.on_info(obj, info())
    RgbdReadOnly.on_retry(obj)
    assert requests == [('world', 'optical', 1_000_000_000, 0)] and not out
    ready[0] = True
    now[0] = 1_020_000_000
    RgbdReadOnly.on_retry(obj)  # TF is ready but the matching RGB is not.
    assert obj._pending_detection is not None and not out
    rgb = obj.bridge.cv2_to_imgmsg(np.zeros((20, 20, 3), np.uint8), encoding='rgb8')
    rgb.header.frame_id = 'optical'
    rgb.header.stamp.sec = 1
    RgbdReadOnly.on_rgb(obj, rgb)
    depth = obj.bridge.cv2_to_imgmsg(np.full((20, 20), 2000, np.uint16), encoding='16UC1')
    depth.header = rgb.header
    RgbdReadOnly.on_depth(obj, depth)
    now[0] = 1_030_000_000
    RgbdReadOnly.on_retry(obj)
    assert len(out) == 1 and not dropped and obj._pending_detection is None
    result = json.loads(out[0].data)
    assert result['stamp_ns'] == result['depth_stamp_ns'] == 1_000_000_000
    assert result['measurements'][0]['position'] == pytest.approx([-.1, -.1, 2.])
    assert all(request[2:] == (1_000_000_000, 0) for request in requests)


def test_newer_pending_detection_replaces_older_and_replay_is_rejected():
    out, dropped = [], []
    now = [1_010_000_000]
    t = TransformStamped()
    t.transform.rotation.w = 1.
    obj = SimpleNamespace(sync=RgbdSynchronizer(max_frames=3), bridge=CvBridge(),
        info_history=CameraInfoHistory(3), config=DepthConfig(), label='person', world='world',
        buffer=SimpleNamespace(lookup_transform=lambda *args, **kwargs: t),
        pub=SimpleNamespace(publish=out.append),
        get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=now[0])),
        reject=dropped.append)
    old = boxes()
    RgbdReadOnly.on_detection(obj, old)
    new = boxes()
    new.header.stamp.nanosec = 100_000_000
    now[0] = 1_110_000_000
    RgbdReadOnly.on_detection(obj, new)
    assert stamp_ns_for_test(obj._pending_detection.header.stamp) == 1_100_000_000
    camera = info()
    camera.header.stamp.nanosec = 100_000_000
    RgbdReadOnly.on_info(obj, camera)
    rgb = obj.bridge.cv2_to_imgmsg(np.zeros((20, 20, 3), np.uint8), encoding='rgb8')
    rgb.header.frame_id = 'optical'
    rgb.header.stamp.sec, rgb.header.stamp.nanosec = 1, 100_000_000
    RgbdReadOnly.on_rgb(obj, rgb)
    RgbdReadOnly.on_retry(obj)
    assert len(out) == 1 and json.loads(out[0].data)['stamp_ns'] == 1_100_000_000
    RgbdReadOnly.on_detection(obj, old)
    assert len(out) == 1 and dropped


def stamp_ns_for_test(value):
    return value.sec * 1_000_000_000 + value.nanosec


def test_pending_detection_uses_real_tf_interpolation_after_future_sample_arrives():
    from tf2_ros import Buffer
    import rclpy
    rclpy.init()
    try:
        buffer = Buffer()
        def tf_at(nsec, x):
            msg = TransformStamped()
            msg.header.frame_id, msg.child_frame_id = 'world', 'optical'
            msg.header.stamp.sec, msg.header.stamp.nanosec = 1, nsec
            msg.transform.translation.x, msg.transform.rotation.w = x, 1.
            buffer.set_transform(msg, 'synthetic_test')
        tf_at(0, 1.)
        now, out, dropped = [1_060_000_000], [], []
        cam = info()
        cam.header.stamp.nanosec = 50_000_000
        obj = SimpleNamespace(sync=RgbdSynchronizer(max_frames=3), bridge=CvBridge(),
            info_history=history(cam), config=DepthConfig(), label='person', world='world',
            buffer=buffer, pub=SimpleNamespace(publish=out.append),
            get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=now[0])),
            reject=dropped.append)
        rgb = obj.bridge.cv2_to_imgmsg(np.zeros((20, 20, 3), np.uint8), encoding='rgb8')
        depth = obj.bridge.cv2_to_imgmsg(np.full((20, 20), 2000, np.uint16), encoding='16UC1')
        for msg in (rgb, depth):
            msg.header.frame_id = 'optical'
            msg.header.stamp.sec, msg.header.stamp.nanosec = 1, 50_000_000
        RgbdReadOnly.on_rgb(obj, rgb)
        RgbdReadOnly.on_depth(obj, depth)
        det = boxes()
        det.header.stamp.nanosec = 50_000_000
        RgbdReadOnly.on_detection(obj, det)
        assert obj._pending_detection is not None and not out and not dropped
        tf_at(100_000_000, 2.)
        now[0] = 1_110_000_000
        RgbdReadOnly.on_retry(obj)
        assert not dropped and len(out) == 1
        assert json.loads(out[0].data)['measurements'][0]['position'] == pytest.approx([1.4, -.1, 2.])
    finally:
        rclpy.shutdown()
