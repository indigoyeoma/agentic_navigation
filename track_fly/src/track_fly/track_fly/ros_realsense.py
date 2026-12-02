"""Camera publisher: RealSense D435i (or a recording / webcam stand-in) -> ROS images.

Topic and frame names match the ``realsense2_camera`` driver, so either can
feed the rest of the stack:

* ``/camera/camera/color/image_raw``                    sensor_msgs/Image rgb8
* ``/camera/camera/color/camera_info``                  sensor_msgs/CameraInfo
* ``/camera/camera/aligned_depth_to_color/image_raw``   sensor_msgs/Image 16UC1 (mm), when available
* ``/track_fly/camera/status``                          std_msgs/String JSON

All three image messages of one frame carry the same stamp and the frame
``camera_color_optical_frame``. A reader thread owns the device; if the camera
drops off USB it is re-opened without restarting the node. Read-only: this
node publishes sensor data and nothing else.
"""
import array
import json
import threading
import time

import rclpy
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String

from .camera_source import RealSenseSource, ReplaySource, WebcamSource

OPTICAL_FRAME = 'camera_color_optical_frame'


def image_message(pixels, encoding, stamp, frame_id):
    out = Image()
    out.header.stamp = stamp
    out.header.frame_id = frame_id
    out.height, out.width = int(pixels.shape[0]), int(pixels.shape[1])
    out.encoding = encoding
    out.is_bigendian = 0
    out.step = int(pixels.strides[0])
    # rclpy validates every element of a bytes/list assignment in Python (about
    # 100 ms for one VGA colour frame); an array('B') takes the fast path.
    out.data = array.array('B', pixels.tobytes())
    return out


def camera_info_message(camera, stamp, frame_id):
    out = CameraInfo()
    out.header.stamp = stamp
    out.header.frame_id = frame_id
    out.width, out.height = camera.width, camera.height
    out.distortion_model = 'plumb_bob'
    out.d = [0., 0., 0., 0., 0.]          # the colour stream is published rectified
    out.k = [camera.fx, 0., camera.cx, 0., camera.fy, camera.cy, 0., 0., 1.]
    out.r = [1., 0., 0., 0., 1., 0., 0., 0., 1.]
    out.p = [camera.fx, 0., camera.cx, 0., 0., camera.fy, camera.cy, 0., 0., 0., 1., 0.]
    return out


class CameraPublisher(Node):
    def __init__(self):
        super().__init__('track_fly_camera')
        self.declare_parameter('enabled', False)
        self.declare_parameter('source', 'realsense')       # realsense | replay | webcam
        self.declare_parameter('width', 640)
        self.declare_parameter('height', 480)
        self.declare_parameter('fps', 30)
        self.declare_parameter('depth', True)
        self.declare_parameter('serial', '')
        self.declare_parameter('replay_dir', '')
        self.declare_parameter('replay_rate', 1.)
        self.declare_parameter('webcam_device', '/dev/video0')
        self.declare_parameter('webcam_hfov_deg', 78.)
        self.declare_parameter('camera_ns', '/camera/camera')
        self.declare_parameter('frame_id', OPTICAL_FRAME)
        self._active = self.get_parameter('enabled').value is True
        if not self._active:
            self.get_logger().info('Camera publisher disabled; no device opened')
            return
        value = lambda name: self.get_parameter(name).value
        kind = value('source')
        if kind == 'realsense':
            self.source = RealSenseSource(width=value('width'), height=value('height'),
                                          fps=value('fps'), depth=value('depth'), serial=value('serial'))
        elif kind == 'replay':
            self.source = ReplaySource(value('replay_dir'), rate_scale=value('replay_rate'))
        elif kind == 'webcam':
            self.source = WebcamSource(device=value('webcam_device'), width=value('width'),
                                       height=value('height'), fps=value('fps'),
                                       hfov_deg=value('webcam_hfov_deg'))
        else:
            raise ValueError("source must be 'realsense', 'replay' or 'webcam'")
        self.kind = kind
        ns = value('camera_ns').rstrip('/')
        self.frame_id = value('frame_id')
        if not ns.startswith('/') or not self.frame_id:
            raise ValueError('camera_ns must be absolute and frame_id non-empty')
        self.rgb_pub = self.create_publisher(Image, ns + '/color/image_raw', qos_profile_sensor_data)
        self.info_pub = self.create_publisher(CameraInfo, ns + '/color/camera_info', qos_profile_sensor_data)
        self.depth_pub = self.create_publisher(Image, ns + '/aligned_depth_to_color/image_raw',
                                               qos_profile_sensor_data)
        self.status_pub = self.create_publisher(String, '/track_fly/camera/status', 5)
        self._lock = threading.Lock()
        self._stats = dict(frames=0, depth_frames=0, last_stamp_s=None, last_arrival_s=None,
                           rate_hz=None, stamp_source=None, calibrated=None, dropped_reads=0)
        self._stop = threading.Event()
        self._reader = threading.Thread(target=self._read_loop, name='camera-reader', daemon=True)
        self._reader.start()
        self.create_timer(1., self.on_status)
        self.get_logger().info(f'Camera publisher started (source: {kind})')

    def _read_loop(self):
        from builtin_interfaces.msg import Time
        last = None
        while not self._stop.is_set():
            try:
                frame = self.source.read(timeout_s=.5)
            except Exception as exc:        # a corrupt replay file must not kill the thread silently
                self.get_logger().error(f'camera source failed: {exc}')
                self._stop.wait(1.)
                continue
            if frame is None:
                with self._lock:
                    self._stats['dropped_reads'] += 1
                continue
            stamp = Time(sec=int(frame.stamp_s), nanosec=int((frame.stamp_s % 1.)*1e9))
            try:
                self.rgb_pub.publish(image_message(frame.rgb, 'rgb8', stamp, self.frame_id))
                self.info_pub.publish(camera_info_message(frame.intrinsics, stamp, self.frame_id))
                if frame.depth_mm is not None:
                    self.depth_pub.publish(image_message(frame.depth_mm, '16UC1', stamp, self.frame_id))
            except Exception:
                if self._stop.is_set() or not rclpy.ok():
                    return                  # shutting down: the context is already invalid
                raise
            now = time.time()
            with self._lock:
                s = self._stats
                s['frames'] += 1
                s['depth_frames'] += frame.depth_mm is not None
                if last is not None and now > last:
                    rate = 1./(now-last)
                    s['rate_hz'] = rate if s['rate_hz'] is None else .9*s['rate_hz'] + .1*rate
                s.update(last_stamp_s=frame.stamp_s, last_arrival_s=now,
                         stamp_source=frame.stamp_source, calibrated=frame.calibrated)
            last = now

    def on_status(self):
        with self._lock:
            stats = dict(self._stats)
        now = time.time()
        age = None if stats['last_arrival_s'] is None else now-stats['last_arrival_s']
        out = String()
        out.data = json.dumps({
            'schema': 'track_fly.camera_status.v1', 'source': self.kind,
            'streaming': age is not None and age < 1., 'age_s': age,
            'frames': stats['frames'], 'depth_frames': stats['depth_frames'],
            'rate_hz': stats['rate_hz'], 'stamp_source': stats['stamp_source'],
            'calibrated': stats['calibrated'], 'dropped_reads': stats['dropped_reads'],
            'restarts': getattr(self.source, 'restarts', 0),
            'last_error': getattr(self.source, 'last_error', None),
            'device': getattr(self.source, 'device', None)})
        self.status_pub.publish(out)

    def destroy_node(self):
        if getattr(self, '_active', False):
            self._stop.set()
            self._reader.join(timeout=2.)
            self.source.close()
        return super().destroy_node()


def main(args=None):
    from .ros_runtime import run_node
    run_node(CameraPublisher, args=args)
