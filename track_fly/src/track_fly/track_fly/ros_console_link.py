"""Watch the lab console's streams that Track Fly reads, and report what is missing.

Two entry points share one monitor:

``console_link`` (started by ``shadow.launch.py console:=live|replay``)
    publishes ``/track_fly/console/status`` (std_msgs/String JSON, 1 Hz) for the
    dashboard. It only watches low-rate topics (camera_info, MAVROS state,
    odometry and battery, the static TF tree) and the graph; the LiDAR stream is
    taken from the LiDAR adapter's own status instead of being received twice.

``console_check`` (run by hand before a flight)
    additionally samples the colour images, the LiDAR clouds and the IMUs for a
    few seconds, prints one line per item and exits non-zero when a required
    input is missing. ``--save-calibration DIR`` stores the console D435i's colour
    camera_info and its static TF tree as YAML, which the replay and the mount
    estimator use when a recording lacks them.

Read-only: every interface here is a subscription; no publisher targets the
console or MAVROS, and no service is called. Subscriptions take the serialized
message (``raw=True``) and only read the header, so watching a 15 Hz camera
costs no image decoding.
"""
import argparse
import json
import math
import os
import sys
import time

from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from std_msgs.msg import String

from . import console
from .console_health import COMMAND_TYPES, StreamStats, evaluate, format_report, overall
from .mcap_bag import McapError, cdr_header
from .mount_estimate import StaticTree, rotation_angle_deg

TF_STATIC_QOS = QoSProfile(depth=100, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                           reliability=ReliabilityPolicy.RELIABLE)
PLACEHOLDER_MOUNTS = {'camera': ((.2, 0., -.05), (0., 0., 0.)), 'lidar': ((0., 0., .1), (0., 0., 0.))}


def is_placeholder_mounts(config):
    """True when any sensor in a mounts mapping still holds the values shipped as placeholders."""
    try:
        camera, lidar = config['camera'], config['lidar']
        found = {'camera': (tuple(float(v) for v in camera['translation_m']),
                            tuple(float(camera.get(k, 0.)) for k in ('pitch_down_deg', 'yaw_deg', 'roll_deg'))),
                 'lidar': (tuple(float(v) for v in lidar['translation_m']),
                           tuple(float(lidar.get(k, 0.)) for k in ('roll_deg', 'pitch_deg', 'yaw_deg')))}
    except (KeyError, TypeError, ValueError):
        return False
    return any(all(math.isclose(a, b, abs_tol=1e-9)
                   for part in range(2)
                   for a, b in zip(found[key][part], PLACEHOLDER_MOUNTS[key][part]))
               for key in found)


def camera_info_summary(msg, synthesized=False):
    return {'width': int(msg.width), 'height': int(msg.height), 'fx': float(msg.k[0]),
            'fy': float(msg.k[4]), 'cx': float(msg.k[2]), 'cy': float(msg.k[5]),
            'frame': msg.header.frame_id, 'synthesized': synthesized}


def camera_info_yaml(msg, source):
    """Standard ROS camera calibration YAML plus the frame and where it came from."""
    return {'image_width': int(msg.width), 'image_height': int(msg.height),
            'camera_name': 'console_d435i_color', 'frame_id': msg.header.frame_id,
            'camera_matrix': {'rows': 3, 'cols': 3, 'data': [float(v) for v in msg.k]},
            'distortion_model': msg.distortion_model,
            'distortion_coefficients': {'rows': 1, 'cols': len(msg.d), 'data': [float(v) for v in msg.d]},
            'rectification_matrix': {'rows': 3, 'cols': 3, 'data': [float(v) for v in msg.r]},
            'projection_matrix': {'rows': 3, 'cols': 4, 'data': [float(v) for v in msg.p]},
            'captured_from': source, 'captured_at': time.strftime('%Y-%m-%d %H:%M:%S %Z')}


def tf_static_yaml(transforms, source):
    return {'captured_from': source, 'captured_at': time.strftime('%Y-%m-%d %H:%M:%S %Z'),
            'transforms': [{'parent': parent, 'child': child, 'translation_m': list(t), 'rotation_xyzw': list(q)}
                           for parent, child, t, q in transforms]}


class ConsoleLink(Node):
    def __init__(self, *, sample_data=None, parameter_overrides=None):
        super().__init__('track_fly_console_link', parameter_overrides=parameter_overrides or [])
        defaults = dict(enabled=False, mode='live', console_ns=console.CONSOLE_NS,
                        require=['camera', 'lidar', 'vehicle'], sample_data=False,
                        mounts_file='', console_dir=console.CONSOLE_DIR,
                        status_topic='/track_fly/console/status', status_rate_hz=1.,
                        lidar_status_topic='/track_fly/lidar/status')
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        value = lambda name: self.get_parameter(name).value
        self._active = value('enabled') is True
        if not self._active:
            self.get_logger().info('Console link monitor disabled')
            return
        self.mode = value('mode')
        if self.mode not in ('live', 'replay'):
            raise ValueError('mode must be live or replay')
        self.ns = console.normalized_ns(value('console_ns'))
        self.require = tuple(value('require'))
        self.sample_data = value('sample_data') if sample_data is None else sample_data
        self.streams = {name: StreamStats() for name in (
            'color', 'color_info', 'camera_imu', 'lidar', 'lidar_imu', 'state', 'odometry', 'battery', 'attitude')}
        self.camera_info = self.camera_info_msg = self.image = self.lidar_layout = self.mavros_state = None
        self.tf_transforms = {}                   # child -> (parent, translation, rotation)
        self.placeholder_mounts = False
        mounts_file = value('mounts_file')
        if mounts_file:
            import yaml
            with open(mounts_file) as stream:
                self.placeholder_mounts = is_placeholder_mounts(yaml.safe_load(stream))
        self.network = None
        if self.mode == 'live':
            self.network = console.lidar_network(console.sensor_config(value('console_dir')),
                                                 console.host_addresses())
        self._subscribe()
        self.status_pub = self.create_publisher(String, value('status_topic'), 5)
        self.create_timer(1./float(value('status_rate_hz')), self.on_status)
        self.get_logger().info(f'Watching the lab console under {self.ns} ({self.mode}); read-only')

    # ---- subscriptions -------------------------------------------------------------
    def _subscribe(self):
        from mavros_msgs.msg import State
        from nav_msgs.msg import Odometry
        from sensor_msgs.msg import BatteryState, CameraInfo, Image, Imu, PointCloud2
        from tf2_msgs.msg import TFMessage
        t = lambda name: console.topic(self.ns, name)
        raw = dict(raw=True)
        # Continuously: only low-rate topics. rclpy costs ~1 ms of Python per callback
        # on the Jetson, so a 200 Hz IMU alone would take a third of a core.
        watch = [('color_info', CameraInfo, False), ('odometry', Odometry, True), ('battery', BatteryState, True)]
        if self.sample_data:
            watch += [('color', Image, True), ('lidar', PointCloud2, True), ('camera_imu', Imu, True),
                      ('lidar_imu', Imu, True), ('attitude', Imu, True)]
        self._types = {}
        for name, kind, is_raw in watch:
            self._types[name] = kind
            self.create_subscription(kind, t(name), lambda msg, name=name: self.on_message(name, msg),
                                     qos_profile_sensor_data, **(raw if is_raw else {}))
        self.create_subscription(State, t('state'), self.on_state, qos_profile_sensor_data)
        self.create_subscription(TFMessage, t('tf_static'), self.on_tf_static, TF_STATIC_QOS)
        self.lidar_status = None
        if not self.sample_data:
            # The LiDAR adapter already measures the cloud stream; reuse it instead of
            # receiving every cloud a second time.
            self.create_subscription(String, self.get_parameter('lidar_status_topic').value,
                                     self.on_lidar_status, 5)

    def on_lidar_status(self, msg):
        try:
            self.lidar_status = (time.monotonic(), json.loads(msg.data))
        except ValueError:
            pass

    def _lidar_from_adapter(self):
        """Stream summary and layout verdict from ``/track_fly/lidar/status``."""
        if self.lidar_status is None or time.monotonic()-self.lidar_status[0] > 3.:
            return None, None
        data = self.lidar_status[1]
        streaming = bool(data.get('streaming'))
        stream = {'count': data.get('clouds', 0), 'rate_hz': data.get('rate_hz') if streaming else None,
                  'age_s': data.get('age_s'), 'frame': None,
                  'latency_s': data.get('stamp_offset_s') if data.get('stamp_source') == 'sensor' else None}
        layout = None
        if data.get('clouds'):
            ok = data.get('published', 0) > 0 or not data.get('rejected')
            layout = {'ok': ok, 'detail': data.get('last_rejection') or '', 'points': data.get('points_in', 0),
                      'returns': data.get('returns'), 'timestamp': None}
        return stream, layout

    def _header(self, name, msg):
        """Arrival-to-stamp latency and frame of a raw or decoded message."""
        try:
            if isinstance(msg, (bytes, bytearray)):
                stamp_ns, frame = cdr_header(msg)
            else:
                stamp_ns = msg.header.stamp.sec*1_000_000_000 + msg.header.stamp.nanosec
                frame = msg.header.frame_id
        except (McapError, AttributeError):
            return None, None
        now_ns = self.get_clock().now().nanoseconds
        return (now_ns-stamp_ns)*1e-9 if stamp_ns > 0 else None, frame

    def on_message(self, name, msg):
        latency, frame = self._header(name, msg)
        self.streams[name].add(latency_s=latency, frame=frame)
        if name == 'color_info':
            self.camera_info_msg = msg
            self.camera_info = camera_info_summary(msg)
        elif name == 'color' and self.image is None:
            from rclpy.serialization import deserialize_message
            image = deserialize_message(msg, self._types['color'])
            self.image = {'width': int(image.width), 'height': int(image.height), 'encoding': image.encoding}
        elif name == 'lidar' and self.lidar_layout is None:
            self.lidar_layout = self._lidar_layout(msg)

    def _lidar_layout(self, raw):
        from rclpy.serialization import deserialize_message

        from .livox_cloud import parse_points
        from .ros_livox import cloud_layout
        cloud = deserialize_message(raw, self._types['lidar'])
        try:
            xyz, _ = parse_points(bytes(cloud.data), cloud_layout(cloud))
        except ValueError as exc:
            return {'ok': False, 'detail': str(exc)}
        return {'ok': True, 'detail': '', 'points': int(len(xyz)), 'returns': int((xyz != 0).any(axis=1).sum()),
                'timestamp': any(field.name == 'timestamp' for field in cloud.fields)}

    def on_state(self, msg):
        self.streams['state'].add()
        self.mavros_state = {'connected': bool(msg.connected), 'armed': bool(msg.armed), 'mode': msg.mode}

    def on_tf_static(self, msg):
        for transform in msg.transforms:
            t, q = transform.transform.translation, transform.transform.rotation
            self.tf_transforms[transform.child_frame_id] = (
                transform.header.frame_id, (t.x, t.y, t.z), (q.x, q.y, q.z, q.w))

    # ---- snapshot ----------------------------------------------------------------------
    def tf_summary(self):
        tree = StaticTree((parent, child, t, q) for child, (parent, t, q) in self.tf_transforms.items())
        out = {'frames': sorted(tree.frames())}
        # The camera's mount is base_link -> realsense_link (the housing); below it the
        # driver adds the optical-frame convention and the factory extrinsics.
        for key, frames in (('camera', ('realsense_link', console.CAMERA_FRAME)),
                            ('lidar', (console.LIDAR_FRAME,))):
            for frame in frames:
                try:
                    translation, rotation = tree.lookup(console.BASE_FRAME, frame)
                except LookupError:
                    continue
                out[key] = {'frame': frame, 'translation': [float(v) for v in translation],
                            'rotation_deg': rotation_angle_deg(rotation)}
                break
        return out

    def command_publishers(self):
        found = []
        for name, kinds in self.get_topic_names_and_types():
            if not name.startswith(self.ns + '/'):
                continue
            for kind in kinds:
                if kind in COMMAND_TYPES:
                    infos = self.get_publishers_info_by_topic(name)
                    if infos:
                        found.append((name, kind, sorted({i.node_namespace.rstrip('/') + '/' + i.node_name
                                                          for i in infos})))
        return found

    def snapshot(self):
        streams = {name: stats.summary() for name, stats in self.streams.items()}
        layout = self.lidar_layout
        if not self.sample_data:
            adapter, adapter_layout = self._lidar_from_adapter()
            if adapter is not None:
                streams['lidar'], layout = adapter, adapter_layout
        for name in ('color', 'lidar', 'state'):
            streams[name]['publishers'] = self.count_publishers(console.topic(self.ns, name))
        return {'mode': self.mode, 'ns': self.ns, 'streams': streams, 'camera_info': self.camera_info,
                'image': self.image, 'lidar_layout': layout, 'mavros_state': self.mavros_state,
                'tf': self.tf_summary(), 'command_publishers': self.command_publishers(),
                'network': self.network, 'placeholder_mounts': self.placeholder_mounts}

    def report(self):
        snapshot = self.snapshot()
        items = evaluate(snapshot, require=self.require)
        return snapshot, items

    def on_status(self):
        snapshot, items = self.report()
        out = String()
        out.data = json.dumps({'schema': 'track_fly.console_status.v1', 'mode': self.mode, 'ns': self.ns,
                               'overall': overall(items), 'checks': items, 'streams': snapshot['streams']},
                              default=str)
        self.status_pub.publish(out)

    # ---- calibration capture ---------------------------------------------------------------
    def save_calibration(self, directory):
        import yaml
        os.makedirs(directory, exist_ok=True)
        written = []
        source = f'lab console, {self.ns}'
        if self.camera_info_msg is not None:
            path = os.path.join(directory, console.CAMERA_INFO_FILE)
            with open(path, 'w') as stream:
                yaml.safe_dump(camera_info_yaml(self.camera_info_msg, source), stream, sort_keys=False)
            written.append(path)
        if self.tf_transforms:
            path = os.path.join(directory, console.TF_STATIC_FILE)
            transforms = [(parent, child, t, q) for child, (parent, t, q) in sorted(self.tf_transforms.items())]
            with open(path, 'w') as stream:
                yaml.safe_dump(tf_static_yaml(transforms, source), stream, sort_keys=False)
            written.append(path)
        return written


def package_config_dir():
    """The installed ``share/track_fly/config``, or the source tree's ``config`` when not installed."""
    try:
        from ament_index_python.packages import get_package_share_directory
        return os.path.join(get_package_share_directory('track_fly'), 'config')
    except Exception:  # noqa: BLE001 - running from a source checkout
        source = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'config')
        return source if os.path.isdir(source) else ''


def main(args=None):
    """``console_link``: the continuous monitor for the shadow launch."""
    from .ros_runtime import run_node
    run_node(ConsoleLink, args=args)


def check_main(argv=None):
    """``console_check``: sample the console for a few seconds and print what Track Fly would get."""
    parser = argparse.ArgumentParser(prog='console_check', description=check_main.__doc__)
    parser.add_argument('--ns', default=console.CONSOLE_NS, help='console namespace (default /mavros)')
    parser.add_argument('--replay', action='store_true', help=f'check a replay under {console.REPLAY_NS} instead')
    parser.add_argument('--duration', type=float, default=5., help='seconds to listen (default 5)')
    parser.add_argument('--require', default='camera,lidar,vehicle',
                        help='inputs whose absence is a failure, comma separated (default camera,lidar,vehicle)')
    parser.add_argument('--mounts', default='', help='Track Fly mounts file to check for placeholders')
    parser.add_argument('--console-dir', default=console.CONSOLE_DIR, help='console checkout (read only)')
    parser.add_argument('--save-calibration', metavar='DIR', default='',
                        help='write the colour camera_info and static TF tree seen on the console to DIR')
    parser.add_argument('--json', action='store_true', help='print the snapshot and verdicts as JSON')
    parser.add_argument('--dds-profile', choices=('network', 'none'), default='network',
                        help="network: the shadow launch's large-message Fast DDS profile, so sampled images "
                             'are not dropped (default); none: keep the shell DDS settings')
    options = parser.parse_args(argv)
    config_dir = package_config_dir()
    if options.dds_profile == 'network' and config_dir:
        # Must be in place before the DDS participant is created.
        os.environ['FASTRTPS_DEFAULT_PROFILES_FILE'] = os.path.join(config_dir, 'fastdds_network_large.xml')
        os.environ.pop('ROS_LOCALHOST_ONLY', None)
    import rclpy
    from rclpy.parameter import Parameter
    mounts = options.mounts or (os.path.join(config_dir, 'vehicle_mounts.yaml') if config_dir else '')
    require = [item for item in options.require.split(',') if item]
    rclpy.init(args=None)
    node = None
    try:
        node = ConsoleLink(sample_data=True, parameter_overrides=[
            Parameter('enabled', value=True), Parameter('mode', value='replay' if options.replay else 'live'),
            Parameter('console_ns', value=console.REPLAY_NS if options.replay else options.ns),
            Parameter('require', value=require or ['none']), Parameter('mounts_file', value=mounts),
            Parameter('console_dir', value=options.console_dir),
            Parameter('status_topic', value='/track_fly/console/check_status')])
        deadline = time.monotonic() + max(1., options.duration)
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=.1)
        snapshot, items = node.report()
        written = node.save_calibration(options.save_calibration) if options.save_calibration else []
    finally:
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
    if options.json:
        print(json.dumps({'overall': overall(items), 'checks': items, 'snapshot': snapshot,
                          'saved': written}, indent=2, default=str))
    else:
        where = console.REPLAY_NS if options.replay else options.ns
        print(format_report(items, header=f'Lab console under {where}, {options.duration:.0f} s sample, '
                                          f'ROS_DOMAIN_ID={os.environ.get("ROS_DOMAIN_ID", "0")}'))
        for path in written:
            print(f'saved {path}')
        print(f'overall: {overall(items).upper()}')
    return 1 if overall(items) == 'fail' else 0


if __name__ == '__main__':
    sys.exit(check_main())
