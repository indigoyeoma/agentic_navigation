"""Opt-in, read-only Jazzy RGB-D measurement adapter.

Detection2DArray headers must identify the exact RGB frame and time; results
use a versioned JSON String contract until a ROS measurement message exists.
"""
import json
import math
from collections import deque
from copy import deepcopy
from dataclasses import asdict

from cv_bridge import CvBridge, CvBridgeError
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener
from vision_msgs.msg import Detection2DArray

from .depth import DepthConfig
from .detector import Detection, DetectionResult
from .sync import RgbdSynchronizer
from .types import Camera, RigidTransform
from .types import valid_frame, valid_ns


class AwaitingCameraInfo(LookupError, ValueError):
    """Matching calibration may still arrive; retain ValueError compatibility."""


def stamp_ns(stamp):
    if not 0 <= stamp.nanosec < 1_000_000_000:
        raise ValueError('invalid timestamp nanoseconds')
    value = stamp.sec * 1_000_000_000 + stamp.nanosec
    if not valid_ns(value):
        raise ValueError('invalid source timestamp')
    return value


class CameraInfoHistory:
    """Bounded snapshots matched by source timestamp, not arrival order."""
    def __init__(self, capacity):
        if type(capacity) is not int or not 1 <= capacity <= 64:
            raise ValueError('invalid camera info history capacity')
        self._items = deque(maxlen=capacity)
        self._last_stamp = 0

    def add(self, msg):
        stamp = stamp_ns(msg.header.stamp)
        if not valid_ns(stamp) or stamp <= self._last_stamp or not valid_frame(msg.header.frame_id):
            raise ValueError('invalid or out-of-order camera info')
        camera_from_info(msg)
        self._items.append(deepcopy(msg))
        self._last_stamp = stamp

    def match(self, stamp, frame, max_delta_ns, now_ns):
        choices = [msg for msg in self._items if msg.header.frame_id == frame and
                   abs(stamp_ns(msg.header.stamp) - stamp) <= max_delta_ns and
                   stamp_ns(msg.header.stamp) <= now_ns]
        if not choices:
            raise AwaitingCameraInfo('missing, unsynchronized or wrong-frame CameraInfo')
        return min(choices, key=lambda msg: (abs(stamp_ns(msg.header.stamp) - stamp), stamp_ns(msg.header.stamp)))


def camera_from_info(info):
    p = info.p
    if (len(p) != 12 or not all(math.isfinite(v) for v in p) or
            p[1] != 0 or p[3] != 0 or p[4] != 0 or p[7] != 0 or
            p[8] != 0 or p[9] != 0 or p[10] != 1 or p[11] != 0 or
            info.binning_x not in (0, 1) or info.binning_y not in (0, 1) or
            info.roi.x_offset or info.roi.y_offset or info.roi.width or info.roi.height):
        raise ValueError('unsupported camera projection, ROI or binning')
    return Camera(int(info.width), int(info.height), *(float(p[i]) for i in (0, 5, 2, 6)))


def parse_detections(msg, label):
    if len(msg.detections) > 64:
        raise ValueError('too many detections')
    detections = []
    for det in msg.detections:
        # Individual headers, if provided, must refer to the same observation.
        if det.header.frame_id and (det.header.frame_id != msg.header.frame_id or
                                    stamp_ns(det.header.stamp) != stamp_ns(msg.header.stamp)):
            raise ValueError('detection header mismatch')
        matches = [hyp.hypothesis.score for hyp in det.results if hyp.hypothesis.class_id == label]
        if not matches:
            continue
        center = det.bbox.center
        if not math.isfinite(center.theta) or abs(center.theta) > 1e-9:
            raise ValueError('rotated boxes unsupported')
        x, y, w, h = center.position.x, center.position.y, det.bbox.size_x, det.bbox.size_y
        detections.append(Detection((x-w/2, y-h/2, x+w/2, y+h/2), float(max(matches)), det.id))
    return DetectionResult(1, stamp_ns(msg.header.stamp), tuple(detections))


class RgbdReadOnly(Node):
    def __init__(self):
        super().__init__('track_fly_rgbd_read_only')
        self.declare_parameter('enabled', False)
        self.declare_parameter('calibration_validated', False)
        self.declare_parameter('alignment_validated', False)
        for name in ('rgb_topic', 'depth_topic', 'camera_info_topic', 'detections_topic', 'world_frame'):
            self.declare_parameter(name, '')
        self.declare_parameter('person_label', 'person')
        self.declare_parameter('buffer_frames', 12)
        self._active = bool(self.get_parameter('enabled').value)
        if not self._active:
            self.get_logger().info('RGB-D adapter disabled; no sensor subscriptions created')
            return
        if not (self.get_parameter('calibration_validated').value is True and
                self.get_parameter('alignment_validated').value is True):
            raise ValueError('explicit calibration and alignment attestations required')
        topics = {n: self.get_parameter(n).value for n in
                  ('rgb_topic', 'depth_topic', 'camera_info_topic', 'detections_topic', 'world_frame')}
        if not all(isinstance(v, str) and v for v in topics.values()):
            raise ValueError('all input topics and world frame must be configured')
        self.world = topics['world_frame']
        self.label = self.get_parameter('person_label').value
        capacity = self.get_parameter('buffer_frames').value
        self.bridge, self.sync = CvBridge(), RgbdSynchronizer(max_frames=capacity)
        self.config = DepthConfig()
        self.info_history = CameraInfoHistory(capacity)
        self.buffer = Buffer(node=self)
        self.listener = TransformListener(self.buffer, self, spin_thread=False)
        self.pub = self.create_publisher(String, '~/measurements', 1)
        self.create_subscription(Image, topics['rgb_topic'], self.on_rgb, qos_profile_sensor_data)
        self.create_subscription(Image, topics['depth_topic'], self.on_depth, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, topics['camera_info_topic'], self.on_info, qos_profile_sensor_data)
        self.create_subscription(Detection2DArray, topics['detections_topic'], self.on_detection, 3)
        self._pending_detection = None
        self._last_detection_stamp = 0
        self._last_retry_now = 0
        self.create_timer(.01, self.on_retry)

    def reject(self, exc):
        self.get_logger().warning(f'RGB-D observation dropped: {exc}')

    def on_rgb(self, msg):
        try:
            self.sync.add_rgb(stamp_ns(msg.header.stamp), msg.header.frame_id,
                              self.bridge.imgmsg_to_cv2(msg, desired_encoding='rgb8'))
        except (ValueError, CvBridgeError) as exc:
            self.reject(exc)

    def on_depth(self, msg):
        try:
            if msg.encoding not in ('16UC1', '32FC1'):
                raise ValueError('unsupported depth encoding')
            self.sync.add_depth(stamp_ns(msg.header.stamp), msg.header.frame_id,
                                self.bridge.imgmsg_to_cv2(msg, desired_encoding='passthrough'), msg.encoding)
        except (ValueError, CvBridgeError) as exc:
            self.reject(exc)

    def on_info(self, msg):
        try:
            self.info_history.add(msg)
        except ValueError as exc:
            self.reject(exc)

    def _process_detection(self, msg, now_ns):
        """One nonblocking attempt at the exact source time; may raise."""
        frame, stamp = msg.header.frame_id, stamp_ns(msg.header.stamp)
        info = self.info_history.match(stamp, frame, self.config.max_sync_ns, now_ns)
        camera = camera_from_info(info)
        transform = self.buffer.lookup_transform(self.world, frame, Time.from_msg(msg.header.stamp), timeout=Duration(seconds=0))
        t, q = transform.transform.translation, transform.transform.rotation
        rigid = RigidTransform((t.x, t.y, t.z), (q.x, q.y, q.z, q.w))
        result = parse_detections(msg, self.label)
        batch = self.sync.fuse_batch(result, now_ns=now_ns,
            camera=camera, optical_frame=frame, world_frame=self.world,
            world_from_camera=rigid, transform_stamp_ns=stamp,
            calibration_validated=True, alignment_validated=True, config=self.config)
        out = String()
        out.data = json.dumps({'schema': 'track_fly.measurements.v1',
                               'stamp_ns': stamp, 'frame': self.world,
                               'depth_stamp_ns': batch.depth_stamp_ns,
                               'measurements': [asdict(m) for m in batch.measurements]}, allow_nan=False)
        self.pub.publish(out)

    def on_detection(self, msg):
        try:
            stamp = stamp_ns(msg.header.stamp)
            now_ns = self.get_clock().now().nanoseconds
            if (not valid_frame(msg.header.frame_id) or not valid_ns(now_ns) or
                    not 0 <= now_ns-stamp <= self.config.max_age_ns or
                    stamp <= getattr(self, '_last_detection_stamp', 0)):
                raise ValueError('invalid, stale, future or out-of-order detection batch')
            parse_detections(msg, self.label)  # Validate before retaining the bounded copy.
            self._pending_detection = deepcopy(msg)
            self._last_detection_stamp = stamp
            RgbdReadOnly._retry_pending(self)
        except (ValueError, CvBridgeError) as exc:
            self.reject(exc)

    def on_retry(self):
        RgbdReadOnly._retry_pending(self)

    def _retry_pending(self):
        msg = getattr(self, '_pending_detection', None)
        if msg is None:
            return
        try:
            now_ns = self.get_clock().now().nanoseconds
            stamp = stamp_ns(msg.header.stamp)
            if (not valid_ns(now_ns) or now_ns < getattr(self, '_last_retry_now', 0) or
                    not 0 <= now_ns-stamp <= self.config.max_age_ns):
                raise ValueError('detection expired or clock reversed while awaiting inputs')
            self._last_retry_now = now_ns
            RgbdReadOnly._process_detection(self, msg, now_ns)
        except (LookupError, TransformException):
            # RGB, calibration or the exact timestamped TF may still arrive.
            # Never fall back to latest TF, and keep only this one pending item.
            return
        except (ValueError, CvBridgeError) as exc:
            self._pending_detection = None
            self.reject(exc)
            return
        self._pending_detection = None


def main(args=None):
    from .ros_runtime import run_node
    run_node(RgbdReadOnly, args=args)
