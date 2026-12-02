"""ROS adapter tests with synthetic RGB and fake inference, no model/hardware."""
from collections import OrderedDict
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip('rclpy')
pytest.importorskip('cv_bridge')
pytest.importorskip('vision_msgs')
from cv_bridge import CvBridge
from track_fly.detector import Detection, DetectionResult
from track_fly.ros_detector import OnnxDetectorNode, detection_message
from track_fly.ros_rgbd import parse_detections


def test_detector_message_preserves_source_and_is_rgbd_compatible():
    result = DetectionResult(1, 1_123_456_789, (Detection((1., 2., 5., 8.), .9),))
    msg = detection_message(result, 'optical', 'person')
    assert (msg.header.stamp.sec, msg.header.stamp.nanosec, msg.header.frame_id) == (1, 123456789, 'optical')
    assert parse_detections(msg, 'person').detections == result.detections
    assert detection_message(DetectionResult(2, 2_000_000_000, ()), 'optical', 'person').detections == []
    with pytest.raises(ValueError):
        detection_message(DetectionResult(3, 2_000_000_000, (result.detections[0],) * 65), 'optical', 'person')


def test_callbacks_publish_only_fresh_successful_original_frame():
    class Worker:
        def __init__(self):
            self.submissions = []
            self.result = None
        def submit(self, rgb, stamp):
            self.submissions.append((rgb.copy(), stamp))
        def take(self):
            result, self.result = self.result, None
            return result

    output, dropped = [], []
    now = [1_100_000_000]
    worker = Worker()
    node = SimpleNamespace(worker=worker, bridge=CvBridge(), headers=OrderedDict(),
        max_age_ns=200_000_000, label='person', pub=SimpleNamespace(publish=output.append),
        get_clock=lambda: SimpleNamespace(now=lambda: SimpleNamespace(nanoseconds=now[0])),
        reject=dropped.append)
    image = node.bridge.cv2_to_imgmsg(np.zeros((8, 8, 3), np.uint8), encoding='rgb8')
    image.header.frame_id = 'camera_optical'
    image.header.stamp.sec = 1
    OnnxDetectorNode.on_rgb(node, image)
    assert worker.submissions[0][1] == 1_000_000_000
    worker.result = DetectionResult(1, 1_000_000_000, (Detection((0., 0., 4., 4.), .8),))
    OnnxDetectorNode.on_timer(node)
    assert len(output) == 1 and output[0].header.frame_id == 'camera_optical'
    assert not dropped

    image.header.stamp.nanosec = 100_000_000
    OnnxDetectorNode.on_rgb(node, image)
    worker.result = DetectionResult(2, 1_100_000_000, (), 'backend failure')
    OnnxDetectorNode.on_timer(node)
    assert len(output) == 1 and 'inference failed' in str(dropped[-1])

    image.header.stamp.nanosec = 150_000_000
    now[0] = 1_150_000_000
    OnnxDetectorNode.on_rgb(node, image)
    now[0] = 1_400_000_001
    worker.result = DetectionResult(3, 1_150_000_000, ())
    OnnxDetectorNode.on_timer(node)
    assert len(output) == 1 and 'stale' in str(dropped[-1])


def test_disabled_by_default_creates_no_image_subscriber_or_worker():
    import rclpy
    rclpy.init()
    node = OnnxDetectorNode()
    try:
        assert not node._active
        assert not hasattr(node, 'worker')
        assert not hasattr(node, 'pub')
    finally:
        node.destroy_node()
        rclpy.shutdown()


def test_new_parameters_default_to_the_previous_onnxruntime_cpu_behaviour():
    import rclpy
    from track_fly.onnx_detector import DEFAULT_CPU_THREADS
    rclpy.init()
    node = OnnxDetectorNode()
    try:
        values = {name: node.get_parameter(name).value for name in (
            'backend', 'provider', 'precision', 'engine_path', 'engine_cache_dir', 'cpu_threads',
            'allow_engine_build', 'resize_mode', 'max_result_age_ms', 'confidence')}
        assert values == {'backend': 'onnxruntime', 'provider': 'CPUExecutionProvider',
                          'precision': 'fp16', 'engine_path': '', 'engine_cache_dir': '',
                          'cpu_threads': DEFAULT_CPU_THREADS, 'allow_engine_build': True,
                          'resize_mode': 'nearest', 'max_result_age_ms': 200, 'confidence': .5}
    finally:
        node.destroy_node()
        rclpy.shutdown()


class StubBackend:
    def __init__(self):
        self.closed = []

    def detect(self, rgb):
        return []

    def close(self, timeout=None):
        self.closed.append(timeout)
        return True


def enabled_node_arguments(**parameters):
    parameters = {'enabled': 'true', 'rgb_topic': '/camera/camera/color/image_raw',
                  'model_path': '/models/yolov8n.onnx', 'class_count': 80, **parameters}
    return ['--ros-args', *sum((['-p', f'{key}:={value}'] for key, value in parameters.items()), [])]


def test_tensorrt_parameters_select_the_backend_and_it_is_released_on_shutdown(monkeypatch):
    import rclpy
    import track_fly.ros_detector as module
    requested, stub = [], StubBackend()

    def create(**kwargs):
        requested.append(kwargs)
        return stub

    monkeypatch.setattr(module, 'create_backend', create)
    rclpy.init(args=enabled_node_arguments(
        backend='tensorrt', precision='fp16', engine_path='/models/yolov8n.fp16.engine',
        engine_cache_dir='/models', confidence=0.4, resize_mode='ultralytics_linear',
        allow_engine_build='false', cpu_threads=2, max_result_age_ms=150))
    node = OnnxDetectorNode()
    try:
        kwargs, = requested
        log = kwargs.pop('log')
        assert callable(log)
        assert kwargs == dict(
            backend='tensorrt', model_path='/models/yolov8n.onnx', class_count=80, person_class=0,
            confidence=.4, provider='CPUExecutionProvider', resize_mode='ultralytics_linear',
            precision='fp16', engine_path='/models/yolov8n.fp16.engine', engine_cache_dir='/models',
            cpu_threads=2, allow_engine_build=False, max_detections=64)
        assert node.backend is stub and node.max_age_ns == 150_000_000
        # Nothing new is published: only the detections topic besides ROS' own.
        topics = {publisher.topic_name for publisher in node.publishers}
        assert topics - {'/parameter_events', '/rosout'} == {'/track_fly_onnx_detector/detections'}
    finally:
        node.destroy_node()
        rclpy.shutdown()
    assert stub.closed == [1.0]


def test_backend_that_cannot_start_fails_node_construction_loudly(monkeypatch):
    import rclpy
    import track_fly.ros_detector as module

    def create(**kwargs):
        raise RuntimeError('TensorRT engine build failed (exit 1): out of memory')

    monkeypatch.setattr(module, 'create_backend', create)
    rclpy.init(args=enabled_node_arguments(backend='tensorrt'))
    try:
        with pytest.raises(RuntimeError, match='engine build failed'):
            OnnxDetectorNode()
    finally:
        rclpy.shutdown()


def test_unknown_backend_is_rejected_by_the_real_factory():
    import rclpy
    rclpy.init(args=enabled_node_arguments(backend='cuda'))
    try:
        with pytest.raises(ValueError, match='onnxruntime, tensorrt'):
            OnnxDetectorNode()
    finally:
        rclpy.shutdown()
