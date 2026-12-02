"""Read-only ArduPilot telemetry adapter (MAVROS -> Track Fly).

Subscribes to MAVROS telemetry topics, validates them with
``ardupilot_state.VehicleStateMonitor`` and republishes:

* ``/track_fly/vehicle/odometry``  nav_msgs/Odometry, ``track_fly_world`` -> ``base_link``
* ``/track_fly/vehicle/status``    std_msgs/String JSON (``track_fly.vehicle_status.v1``)
* TF ``track_fly_world -> base_link`` and the static sensor mounts

THIS NODE CANNOT COMMAND THE VEHICLE. It creates no publisher on any MAVROS
topic and no service client at all; ``test_no_actuation.py`` enforces that on
the source and on the running graph. Arming, mode changes and setpoints are
out of scope for the whole package.
"""
import json
import math

from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import BatteryState, NavSatFix
from std_msgs.msg import String
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

from .ardupilot_state import MonitorConfig, VehicleStateMonitor
from .mounts import load_mounts

WORLD_FRAME = 'track_fly_world'
BODY_FRAME = 'base_link'


def stamp_ns(stamp):
    return stamp.sec*1_000_000_000 + stamp.nanosec


def odometry_message(sample, stamp, twist_covariance=None, pose_covariance=None):
    out = Odometry()
    out.header.stamp = stamp
    out.header.frame_id = WORLD_FRAME
    out.child_frame_id = BODY_FRAME
    p, q = out.pose.pose.position, out.pose.pose.orientation
    p.x, p.y, p.z = sample.transform.translation
    q.x, q.y, q.z, q.w = sample.transform.rotation
    v, w = out.twist.twist.linear, out.twist.twist.angular
    v.x, v.y, v.z = sample.linear_body
    w.x, w.y, w.z = sample.angular_body
    if pose_covariance is not None:
        out.pose.covariance = pose_covariance
    if twist_covariance is not None:
        out.twist.covariance = twist_covariance
    return out


def transform_message(parent, child, transform, stamp):
    out = TransformStamped()
    out.header.stamp = stamp
    out.header.frame_id = parent
    out.child_frame_id = child
    t, q = out.transform.translation, out.transform.rotation
    t.x, t.y, t.z = transform.translation
    q.x, q.y, q.z, q.w = transform.rotation
    return out


class ArduPilotAdapter(Node):
    def __init__(self):
        super().__init__('track_fly_ardupilot')
        self.declare_parameter('enabled', False)
        self.declare_parameter('mavros_ns', '/mavros')
        self.declare_parameter('fcu_odometry_frames', ['odom', 'map'])
        self.declare_parameter('publish_tf', True)
        self.declare_parameter('mounts_file', '')
        self.declare_parameter('status_rate_hz', 5.)
        self.declare_parameter('max_odometry_age_s', .5)
        self.declare_parameter('min_odometry_rate_hz', 8.)
        self.declare_parameter('min_battery_fraction', .2)
        self.declare_parameter('min_battery_voltage_v', 0.)
        self.declare_parameter('max_tilt_deg', 50.)
        self._active = self.get_parameter('enabled').value is True
        if not self._active:
            self.get_logger().info('ArduPilot adapter disabled; no interfaces created')
            return
        ns = self.get_parameter('mavros_ns').value.rstrip('/')
        rate = self.get_parameter('status_rate_hz').value
        if not ns.startswith('/') or type(rate) not in (int, float) or not .5 <= rate <= 50:
            raise ValueError('mavros_ns must be absolute and status_rate_hz within 0.5..50')
        self.monitor = VehicleStateMonitor(MonitorConfig(
            max_odometry_age_s=self.get_parameter('max_odometry_age_s').value,
            min_odometry_rate_hz=self.get_parameter('min_odometry_rate_hz').value,
            min_battery_fraction=self.get_parameter('min_battery_fraction').value,
            min_battery_voltage_v=self.get_parameter('min_battery_voltage_v').value,
            max_tilt_rad=math.radians(self.get_parameter('max_tilt_deg').value)),
            accepted_odometry_frames=tuple(self.get_parameter('fcu_odometry_frames').value))
        self._publish_tf = self.get_parameter('publish_tf').value is True
        self.tf = TransformBroadcaster(self)
        self.static_tf = StaticTransformBroadcaster(self)
        mounts_file = self.get_parameter('mounts_file').value
        if mounts_file:
            import yaml
            with open(mounts_file) as stream:
                mounts = load_mounts(yaml.safe_load(stream))
            now = self.get_clock().now().to_msg()
            self.static_tf.sendTransform([
                transform_message(BODY_FRAME, mount.frame, mount.base_from_sensor, now)
                for mount in mounts.values()])
        # Outputs: Track Fly topics only.
        self.odom_pub = self.create_publisher(Odometry, '/track_fly/vehicle/odometry',
                                              qos_profile_sensor_data)
        self.status_pub = self.create_publisher(String, '/track_fly/vehicle/status', 5)
        # Inputs: MAVROS telemetry. Best-effort matches every MAVROS publisher QoS.
        from mavros_msgs.msg import State
        self.create_subscription(State, ns + '/state', self.on_state, qos_profile_sensor_data)
        self.create_subscription(Odometry, ns + '/local_position/odom', self.on_odometry,
                                 qos_profile_sensor_data)
        self.create_subscription(BatteryState, ns + '/battery', self.on_battery,
                                 qos_profile_sensor_data)
        self.create_subscription(NavSatFix, ns + '/global_position/raw/fix', self.on_gps,
                                 qos_profile_sensor_data)
        self.create_timer(1./rate, self.on_status)
        self._warned = None
        self.get_logger().info(f'ArduPilot adapter listening on {ns} (read-only)')

    def _now(self):
        return self.get_clock().now().nanoseconds

    def _warn(self, exc):
        # One line per distinct reason; telemetry arrives at tens of hertz.
        if str(exc) != self._warned:
            self._warned = str(exc)
            self.get_logger().warning(f'autopilot telemetry rejected: {exc}')

    def on_state(self, msg):
        try:
            self.monitor.on_state(connected=bool(msg.connected), armed=bool(msg.armed),
                                  guided=bool(msg.guided), mode=str(msg.mode),
                                  system_status=int(msg.system_status), received_ns=self._now())
        except ValueError as exc:
            self._warn(exc)

    def on_odometry(self, msg):
        try:
            p, q = msg.pose.pose.position, msg.pose.pose.orientation
            v, w = msg.twist.twist.linear, msg.twist.twist.angular
            sample = self.monitor.on_odometry(
                stamp_ns=stamp_ns(msg.header.stamp), frame_id=msg.header.frame_id,
                child_frame_id=msg.child_frame_id, position=(p.x, p.y, p.z),
                orientation_xyzw=(q.x, q.y, q.z, q.w), linear=(v.x, v.y, v.z),
                angular=(w.x, w.y, w.z), received_ns=self._now())
        except ValueError as exc:
            self._warn(exc)
            return
        if sample.reset_count != getattr(self, '_announced_resets', 0):
            # An estimator reset: tell every consumer now (they clear or move what they built in
            # the old frame), before the first pose in the new frame, not at the next 5 Hz status.
            self._announced_resets = sample.reset_count
            self.get_logger().warning(f'autopilot estimator reset #{sample.reset_count}: {self.monitor.last_reset}')
            self.on_status()
        self.odom_pub.publish(odometry_message(sample, msg.header.stamp, msg.twist.covariance,
                                               msg.pose.covariance))
        if self._publish_tf:
            self.tf.sendTransform(transform_message(WORLD_FRAME, BODY_FRAME, sample.transform,
                                                    msg.header.stamp))

    def on_battery(self, msg):
        try:
            fraction = msg.percentage if math.isfinite(msg.percentage) and 0 <= msg.percentage <= 1 else None
            self.monitor.on_battery(voltage_v=float(msg.voltage), fraction=fraction,
                                    received_ns=self._now())
        except ValueError as exc:
            self._warn(exc)

    def on_gps(self, msg):
        try:
            self.monitor.on_gps(status=int(msg.status.status), received_ns=self._now())
        except ValueError as exc:
            self._warn(exc)

    def on_status(self):
        out = String()
        out.data = json.dumps(self.monitor.status(self._now()))
        self.status_pub.publish(out)


def main(args=None):
    from .ros_runtime import run_node
    run_node(ArduPilotAdapter, args=args)
