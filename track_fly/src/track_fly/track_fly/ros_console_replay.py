"""Replay a lab-console recording into the shadow stack, under its own namespace.

The console (Jazzy) records rosbag2/MCAP directories, for example
``~/console/data/bags/test_1``, which ROS 2 Humble's ``ros2 bag`` cannot open.
This node reads the recording directly (``mcap_bag``) and publishes its sensor
streams again, on the wall clock, so the shadow stack sees exactly what the
console produced on the drone:

    /mavros/realsense/color/image_raw  ->  /console_replay/realsense/color/image_raw
    /mavros/livox/lidar                ->  /console_replay/livox/lidar

Safety and isolation:

* the target namespace may not contain ``mavros``, so a replay can never feed
  programs that read the live console topics (``hybrid_nav``, the console page);
* the node refuses to start if any other node already publishes on a target topic;
* command-typed or setpoint topics in a recording are never replayed;
* the recording file is only opened for reading.

Header stamps are moved to the replay time (``restamp``): ``auto`` moves a
stamp that was in the recorder's clock and keeps one in a sensor's own clock,
so the LiDAR adapter's clock detection sees what it would see live. The colour
stream's CameraInfo and the static TF tree are added from the files captured by
``console_check --save-calibration`` when the recording lacks them.

Output also ``/track_fly/replay/status`` (std_msgs/String JSON, 1 Hz).
"""
import json
import os
import threading
import time

from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import String

from . import console
from .console_health import COMMAND_TYPES
from .mcap_bag import McapError, cdr_header, iter_messages, with_header_stamp

HEADER_FIRST = {'sensor_msgs/msg/Image', 'sensor_msgs/msg/CompressedImage', 'sensor_msgs/msg/CameraInfo',
                'sensor_msgs/msg/PointCloud2', 'sensor_msgs/msg/Imu', 'sensor_msgs/msg/BatteryState',
                'sensor_msgs/msg/NavSatFix', 'nav_msgs/msg/Odometry', 'mavros_msgs/msg/State'}
NEVER_REPLAYED = set(COMMAND_TYPES) | {'geometry_msgs/msg/PoseStamped', 'trajectory_msgs/msg/MultiDOFJointTrajectory'}
SAME_CLOCK_S = 60.                  # a stamp this close to the recording time is in the recorder's clock
STREAM_QOS = QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE, durability=DurabilityPolicy.VOLATILE)
LATCHED_QOS = QoSProfile(depth=1, reliability=ReliabilityPolicy.RELIABLE,
                         durability=DurabilityPolicy.TRANSIENT_LOCAL)


def message_class(type_name):
    from rosidl_runtime_py.utilities import get_message
    return get_message(type_name)


def restamp(stamp_ns, log_time_ns, policy, *, bag_start_ns, replay_start_ns, rate):
    """Replay-time stamp for a recorded header stamp, or ``None`` to keep it."""
    if policy == 'never':
        return None
    if policy == 'auto' and abs(log_time_ns-stamp_ns) > SAME_CLOCK_S*1e9:
        return None                 # the sensor's own clock: keep it, as the live sensor would send it
    return int(replay_start_ns + (stamp_ns-bag_start_ns)/rate)


def load_camera_info(path):
    """CameraInfo from a ROS calibration YAML (as written by ``console_check``)."""
    import yaml
    from sensor_msgs.msg import CameraInfo
    with open(path) as stream:
        data = yaml.safe_load(stream)
    msg = CameraInfo()
    msg.header.frame_id = data.get('frame_id', console.CAMERA_FRAME)
    msg.width, msg.height = int(data['image_width']), int(data['image_height'])
    msg.distortion_model = data.get('distortion_model', 'plumb_bob')
    msg.d = [float(v) for v in data['distortion_coefficients']['data']]
    msg.k = [float(v) for v in data['camera_matrix']['data']]
    msg.r = [float(v) for v in data['rectification_matrix']['data']]
    msg.p = [float(v) for v in data['projection_matrix']['data']]
    return msg


def load_tf_static(path):
    """``[(parent, child, translation, rotation_xyzw)]`` from ``console_tf_static.yaml``."""
    import yaml
    with open(path) as stream:
        data = yaml.safe_load(stream) or {}
    return [(item['parent'], item['child'], tuple(item['translation_m']), tuple(item['rotation_xyzw']))
            for item in data.get('transforms') or []]


class ConsoleReplay(Node):
    def __init__(self):
        super().__init__('track_fly_console_replay')
        defaults = dict(enabled=False, bag=console.DEFAULT_BAG, source_ns=console.CONSOLE_NS,
                        target_ns=console.REPLAY_NS, rate=1., loop=True, restamp='auto',
                        topics=list(console.REPLAY_TOPICS), camera_info_file='', tf_static_file='',
                        start_delay_s=1.5, status_topic='/track_fly/replay/status')
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        value = lambda name: self.get_parameter(name).value
        self._active = value('enabled') is True
        if not self._active:
            self.get_logger().info('Console replay disabled')
            return
        self.bag = os.path.expanduser(value('bag'))
        self.source_ns = console.normalized_ns(value('source_ns'))
        self.target_ns = console.check_replay_ns(value('target_ns'))
        self.rate = float(value('rate'))
        self.loop = bool(value('loop'))
        self.policy = value('restamp')
        if not 0.05 <= self.rate <= 20. or self.policy not in ('auto', 'always', 'never'):
            raise ValueError('rate must be within 0.05..20 and restamp auto, always or never')
        self.start_delay_s = float(value('start_delay_s'))
        recorded = console.bag_topics(self.bag)
        self.routes = {}                                  # recorded topic -> (target, type, publisher)
        for relative in value('topics'):
            source = self.source_ns + '/' + relative.strip('/')
            kind = recorded.get(source)
            if kind is None:
                continue
            if kind in NEVER_REPLAYED or 'setpoint' in source:
                self.get_logger().warning(f'not replaying {source} ({kind}): command-type topics are never replayed')
                continue
            target = console.replay_topic(source, self.source_ns, self.target_ns)
            try:
                publisher = self.create_publisher(message_class(kind), target, STREAM_QOS)
            except (ValueError, ModuleNotFoundError, AttributeError) as exc:
                self.get_logger().warning(f'cannot replay {source}: type {kind} is not available ({exc})')
                continue
            self.routes[source] = (target, kind, publisher)
        if not self.routes:
            raise ValueError(f'{self.bag} has none of the console topics {sorted(value("topics"))} '
                             f'under {self.source_ns}')
        # CameraInfo for the colour stream when the recording has none.
        self.camera_info = self.info_pub = None
        color = self.source_ns + '/' + console.SENSOR_TOPICS['color']
        info = self.source_ns + '/' + console.SENSOR_TOPICS['color_info']
        if color in self.routes and info not in recorded and value('camera_info_file'):
            self.camera_info = load_camera_info(value('camera_info_file'))
            from sensor_msgs.msg import CameraInfo
            self.info_pub = self.create_publisher(
                CameraInfo, console.replay_topic(info, self.source_ns, self.target_ns), STREAM_QOS)
        self.tf_static = []
        tf_topic = self.source_ns + '/tf_static'
        if tf_topic not in recorded and value('tf_static_file'):
            from tf2_msgs.msg import TFMessage
            self.tf_static = load_tf_static(value('tf_static_file'))
            self.tf_pub = self.create_publisher(
                TFMessage, console.replay_topic(tf_topic, self.source_ns, self.target_ns), LATCHED_QOS)
        self.status_pub = self.create_publisher(String, value('status_topic'), 5)
        self._lock = threading.Lock()
        self._status = dict(state='starting', loop=0, position_s=0., duration_s=None, lag_ms=None,
                            published={target: 0 for target, _, _ in self.routes.values()},
                            restamped=0, kept_stamp=0, error=None)
        self._stop = threading.Event()
        # Ctrl-C shuts the context down before destroy_node runs; stop publishing first.
        self.context.on_shutdown(self._stop.set)
        self._thread = threading.Thread(target=self._run, name='console-replay', daemon=True)
        self._thread.start()
        self.create_timer(1., self.on_status)
        self.get_logger().info(
            f'Replaying {self.bag} at {self.rate:g}x{" in a loop" if self.loop else ""}: '
            + ', '.join(f'{source} -> {target}' for source, (target, _, _) in self.routes.items())
            + (f'; CameraInfo from {value("camera_info_file")}' if self.camera_info is not None else ''))

    # ---- playback ----------------------------------------------------------------------
    def _set(self, **changes):
        with self._lock:
            self._status.update(changes)

    def _others_publishing(self):
        busy = []
        for target, _, _ in self.routes.values():
            if self.count_publishers(target) > 1:
                busy.append(target)
        return busy

    def _publish_tf_static(self):
        if not self.tf_static:
            return
        from geometry_msgs.msg import TransformStamped
        from tf2_msgs.msg import TFMessage
        stamp = self.get_clock().now().to_msg()
        msg = TFMessage()
        for parent, child, t, q in self.tf_static:
            item = TransformStamped()
            item.header.stamp, item.header.frame_id, item.child_frame_id = stamp, parent, child
            item.transform.translation.x, item.transform.translation.y, item.transform.translation.z = t
            (item.transform.rotation.x, item.transform.rotation.y, item.transform.rotation.z,
             item.transform.rotation.w) = q
            msg.transforms.append(item)
        self.tf_pub.publish(msg)

    def _run(self):
        try:
            if self._stop.wait(self.start_delay_s):
                return
            busy = self._others_publishing()
            if busy:
                message = (f'refusing to replay: another node already publishes {", ".join(busy)}; '
                           'run the replay on its own ROS_DOMAIN_ID or stop that source')
                self.get_logger().error(message)
                self._set(state='refused', error=message)
                return
            self._publish_tf_static()
            color = self.source_ns + '/' + console.SENSOR_TOPICS['color']
            while not self._stop.is_set():
                self._play_once(color)
                if not self.loop or self._stop.is_set():
                    break
                with self._lock:
                    self._status['loop'] += 1
            if not self._stop.is_set():
                self._set(state='finished')
        except (McapError, OSError, ValueError) as exc:
            self.get_logger().error(f'replay stopped: {exc}')
            self._set(state='error', error=str(exc))

    def _play_once(self, color):
        bag_start = mono_start = replay_start = None
        self._set(state='playing')
        for message in iter_messages(self.bag, topics=self.routes):
            if self._stop.is_set():
                return
            if bag_start is None:
                bag_start, mono_start = message.log_time_ns, time.monotonic()
                replay_start = self.get_clock().now().nanoseconds
            due = mono_start + (message.log_time_ns-bag_start)*1e-9/self.rate
            while not self._stop.is_set():
                wait = due-time.monotonic()
                if wait <= 0:
                    break
                self._stop.wait(min(wait, .1))
            target, kind, publisher = self.routes[message.topic]
            data, stamp_ns, frame = message.data, None, None
            if kind in HEADER_FIRST:
                try:
                    stamp_ns, frame = cdr_header(data)
                except McapError:
                    stamp_ns = None
            if stamp_ns is not None:
                new = restamp(stamp_ns, message.log_time_ns, self.policy, bag_start_ns=bag_start,
                              replay_start_ns=replay_start, rate=self.rate)
                if new is not None and new >= 0:
                    data, stamp_ns = with_header_stamp(data, new), new
                    key = 'restamped'
                else:
                    key = 'kept_stamp'
                with self._lock:
                    self._status[key] += 1
            try:
                publisher.publish(data)
                if message.topic == color and self.info_pub is not None and stamp_ns is not None:
                    self.camera_info.header.stamp.sec, self.camera_info.header.stamp.nanosec = divmod(stamp_ns, 10**9)
                    self.camera_info.header.frame_id = frame or self.camera_info.header.frame_id
                    self.info_pub.publish(self.camera_info)
            except Exception:  # noqa: BLE001 - rclpy raises RCLError once the context is shut down
                if self._stop.is_set() or not self.context.ok():
                    self._stop.set()
                    return
                raise
            with self._lock:
                self._status['published'][target] += 1
                self._status['position_s'] = (message.log_time_ns-bag_start)*1e-9
                self._status['lag_ms'] = max(0., (time.monotonic()-due)*1e3)
        if bag_start is not None:
            with self._lock:
                self._status['duration_s'] = self._status['position_s']

    # ---- status and shutdown --------------------------------------------------------------
    def on_status(self):
        with self._lock:
            status = json.loads(json.dumps(self._status))
        out = String()
        out.data = json.dumps({'schema': 'track_fly.replay_status.v1', 'bag': self.bag, 'rate': self.rate,
                               'target_ns': self.target_ns, **status})
        self.status_pub.publish(out)

    def destroy_node(self):
        if getattr(self, '_active', False):
            self._stop.set()
            self._thread.join(timeout=2.)
        return super().destroy_node()


def main(args=None):
    from .ros_runtime import run_node
    run_node(ConsoleReplay, args=args)
