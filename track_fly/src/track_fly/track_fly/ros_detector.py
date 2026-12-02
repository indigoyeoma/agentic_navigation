"""Opt-in ROS image-to-person-detections adapter with bounded inference.

The output stamp and optical frame are copied from the actual source image.
An inference error or stale result is dropped, never published as an empty
successful detection batch. This node has no flight command interface.

`backend` selects the inference runtime: 'onnxruntime' (default; `provider`
picks CPU, CUDA or TensorRT execution) or 'tensorrt' (native TensorRT engine,
built once and cached, see `trt_detector`). There is no fallback between
them: a backend that cannot start fails node construction with the reason.
"""
from collections import OrderedDict
import sys

from cv_bridge import CvBridge, CvBridgeError
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from vision_msgs.msg import Detection2D, Detection2DArray, ObjectHypothesisWithPose

from .detector import LatestFrameWorker, create_backend
from .onnx_detector import DEFAULT_CPU_THREADS
from .types import valid_frame, valid_ns


def source_stamp_ns(header):
    sec, nsec = header.stamp.sec, header.stamp.nanosec
    if not 0 <= nsec < 1_000_000_000:
        raise ValueError('invalid image nanoseconds')
    stamp = sec * 1_000_000_000 + nsec
    if not valid_ns(stamp) or not valid_frame(header.frame_id):
        raise ValueError('image needs a valid source timestamp and optical frame')
    return stamp


def detection_message(result, frame, label):
    """Convert a successful result to the RGB-D adapter's input contract."""
    if (result.error is not None or not valid_ns(result.stamp_ns) or not valid_frame(frame) or
            len(result.detections) > 64):
        raise ValueError('cannot publish failed result or invalid source header')
    msg = Detection2DArray()
    msg.header.frame_id = frame
    msg.header.stamp.sec, msg.header.stamp.nanosec = divmod(result.stamp_ns, 1_000_000_000)
    for item in result.detections:
        x1, y1, x2, y2 = item.box
        det = Detection2D()
        det.header = msg.header
        det.id = item.detector_id
        det.bbox.center.position.x = (x1 + x2) / 2
        det.bbox.center.position.y = (y1 + y2) / 2
        det.bbox.size_x, det.bbox.size_y = x2 - x1, y2 - y1
        hypothesis = ObjectHypothesisWithPose()
        hypothesis.hypothesis.class_id = label
        hypothesis.hypothesis.score = item.confidence
        det.results = [hypothesis]
        msg.detections.append(det)
    return msg


class OnnxDetectorNode(Node):
    """Detector node for either backend; the name predates the TensorRT one."""
    def __init__(self):
        super().__init__('track_fly_onnx_detector')
        self.declare_parameter('enabled', False)
        self.declare_parameter('rgb_topic', '')
        self.declare_parameter('model_path', '')
        self.declare_parameter('person_label', 'person')
        self.declare_parameter('class_count', 0)
        self.declare_parameter('person_class', 0)
        self.declare_parameter('confidence', 0.5)
        self.declare_parameter('provider', 'CPUExecutionProvider')
        self.declare_parameter('resize_mode', 'nearest')
        self.declare_parameter('max_result_age_ms', 200)
        self.declare_parameter('backend', 'onnxruntime')
        self.declare_parameter('precision', 'fp16')
        self.declare_parameter('engine_path', '')
        self.declare_parameter('engine_cache_dir', '')
        self.declare_parameter('cpu_threads', DEFAULT_CPU_THREADS)
        self.declare_parameter('allow_engine_build', True)
        self._active = self.get_parameter('enabled').value is True
        if not self._active:
            self.get_logger().info('Detector disabled; no image subscriptions created')
            return
        rgb_topic = self.get_parameter('rgb_topic').value
        model_path = self.get_parameter('model_path').value
        self.label = self.get_parameter('person_label').value
        provider = self.get_parameter('provider').value
        age_ms = self.get_parameter('max_result_age_ms').value
        if (not all(isinstance(v, str) and v.strip() for v in (rgb_topic, model_path, self.label, provider)) or
                type(age_ms) is not int or not 1 <= age_ms <= 250):
            raise ValueError('configure image topic, model, person label, provider and bounded result age')
        self.max_age_ns = age_ms * 1_000_000
        backend = self.get_parameter('backend').value
        engine_path = self.get_parameter('engine_path').value
        cache_dir = self.get_parameter('engine_cache_dir').value
        if not all(isinstance(v, str) for v in (backend, engine_path, cache_dir)):
            raise ValueError('backend, engine path and engine cache directory must be strings')
        # May block for minutes the first time a TensorRT engine is built.
        self.backend = create_backend(
            backend=backend, model_path=model_path,
            class_count=self.get_parameter('class_count').value,
            person_class=self.get_parameter('person_class').value,
            confidence=self.get_parameter('confidence').value, provider=provider,
            resize_mode=self.get_parameter('resize_mode').value,
            precision=self.get_parameter('precision').value,
            engine_path=engine_path, engine_cache_dir=cache_dir,
            cpu_threads=self.get_parameter('cpu_threads').value,
            allow_engine_build=self.get_parameter('allow_engine_build').value,
            max_detections=64,
            log=self.get_logger().info)
        self.get_logger().info(f'Detector backend {backend} ready for {model_path}')
        self.worker = LatestFrameWorker(self.backend)
        self.bridge = CvBridge()
        # Metadata only; camera pixels are bounded by the worker's two slots.
        self.headers = OrderedDict()
        self.pub = self.create_publisher(Detection2DArray, '~/detections', 3)
        self.create_subscription(Image, rgb_topic, self.on_rgb, qos_profile_sensor_data)
        self.create_timer(0.01, self.on_timer)

    def reject(self, exc):
        self.get_logger().warning(f'detector frame dropped: {exc}')

    def on_rgb(self, msg):
        try:
            stamp = source_stamp_ns(msg.header)
            now = self.get_clock().now().nanoseconds
            if not 0 <= now - stamp <= self.max_age_ns:
                raise ValueError('stale or future image')
            rgb = self.bridge.imgmsg_to_cv2(msg, desired_encoding='rgb8')
            self.worker.submit(rgb, stamp)
            self.headers[stamp] = msg.header.frame_id
            while len(self.headers) > 64:
                self.headers.popitem(last=False)
        except (ValueError, RuntimeError, CvBridgeError) as exc:
            self.reject(exc)

    def on_timer(self):
        result = self.worker.take()
        if result is None:
            return
        frame = self.headers.pop(result.stamp_ns, None)
        # Inference completes in source order; older metadata is no longer needed.
        for stamp in tuple(self.headers):
            if stamp < result.stamp_ns:
                del self.headers[stamp]
        try:
            now = self.get_clock().now().nanoseconds
            if not 0 <= now - result.stamp_ns <= self.max_age_ns:
                raise ValueError('stale or future inference result')
            if result.error:
                raise ValueError(f'inference failed: {result.error}')
            self.pub.publish(detection_message(result, frame, self.label))
        except ValueError as exc:
            self.reject(exc)

    def destroy_node(self):
        if hasattr(self, 'worker'):
            if not self.worker.close(timeout=0.25):
                self.get_logger().warning('inference worker did not stop before shutdown')
            stats = self.worker.stats
            summary = (f'detector worker: {stats.submitted} frames accepted, '
                       f'{stats.dropped_pending} replaced by a newer frame before inference, '
                       f'{stats.completed} inferred, {stats.failed} failed, '
                       f'{stats.discarded_results} results never polled')
            if self.context.ok():
                self.get_logger().info(summary)
            else:  # after Ctrl-C the node logger can no longer reach /rosout
                print(summary, file=sys.stderr)
            # Releases the TensorRT engine and CUDA context; waits for a running call.
            if self.backend.close(timeout=1.0) is False:
                self.get_logger().warning('detector backend still busy; not released')
        return super().destroy_node()


def main(args=None):
    from .ros_runtime import run_node
    run_node(OnnxDetectorNode, args=args)
