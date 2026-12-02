"""Simulation-only Gazebo ground-truth odometry -> ROS TF adapter.

The static extrinsic corresponds to the independent track_fly Gazebo model:
camera origin 0.22 m forward, Gazebo camera x forward and pitched 16 degrees down.
This module has no aircraft, controller or PX4 interface.
"""
import json
import math
import time

from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import String
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

from .mounts import quaternion_from_rpy
from .types import RigidTransform, valid_ns


WORLD_FRAME = 'track_fly_world'
BODY_FRAME = 'base_link'
OPTICAL_FRAME = 'camera_color_optical_frame'
LIDAR_FRAME = 'track_fly_drone/base_link/lidar'
# Mounted as on the drone (gazebo_mounts.yaml, model.sdf): upside down and turned, below the body.
LIDAR_XYZ = (.1, 0., -.11)
LIDAR_RPY_DEG = (180., 0., 88.)
ODOM_TOPIC = '/track_fly/ground_truth/odometry'
MAX_AGE_NS = 500_000_000
CAMERA_PITCH_RAD = math.radians(16.)


def static_camera_transform(stamp):
    """Map the downward-pitched optical camera into the FLU base frame."""
    out = TransformStamped()
    out.header.stamp = stamp
    out.header.frame_id = BODY_FRAME
    out.child_frame_id = OPTICAL_FRAME
    out.transform.translation.x = .22
    # BODY<-sensor Ry(pitch) composed with sensor<-optical (-.5,.5,-.5,.5),
    # using Hamilton quaternion x,y,z,w. This matches the rendered sensor pose.
    c,s = math.cos(CAMERA_PITCH_RAD/2),math.sin(CAMERA_PITCH_RAD/2)
    q = out.transform.rotation
    q.x, q.y, q.z, q.w = -.5*(c+s), .5*(c+s), .5*(s-c), .5*(c-s)
    return out


def static_lidar_transform(stamp):
    """Map the simulated, inverted lidar's sensor frame into base FLU."""
    out = TransformStamped()
    out.header.stamp = stamp
    out.header.frame_id = BODY_FRAME
    out.child_frame_id = LIDAR_FRAME
    out.transform.translation.x, out.transform.translation.y, out.transform.translation.z = LIDAR_XYZ
    q = quaternion_from_rpy(*(math.radians(v) for v in LIDAR_RPY_DEG))
    out.transform.rotation.x, out.transform.rotation.y, out.transform.rotation.z, out.transform.rotation.w = q
    return out


def dynamic_body_transform(msg, now_ns, last_stamp_ns):
    """Validate fresh simulation odometry and construct world -> body TF."""
    ns = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
    if (not 0 <= msg.header.stamp.nanosec < 1_000_000_000 or not valid_ns(ns) or
            not valid_ns(now_ns) or ns <= last_stamp_ns or not 0 <= now_ns-ns <= MAX_AGE_NS or
            msg.header.frame_id != WORLD_FRAME or msg.child_frame_id != BODY_FRAME):
        raise ValueError('invalid, stale, future, replayed or wrong-frame simulation odometry')
    p, q, twist = msg.pose.pose.position, msg.pose.pose.orientation, msg.twist.twist
    RigidTransform((p.x, p.y, p.z), (q.x, q.y, q.z, q.w))
    if not all(math.isfinite(v) for v in (twist.linear.x, twist.linear.y, twist.linear.z,
            twist.angular.x, twist.angular.y, twist.angular.z, *msg.pose.covariance, *msg.twist.covariance)):
        raise ValueError('nonfinite simulation odometry')
    out = TransformStamped()
    out.header = msg.header
    out.child_frame_id = BODY_FRAME
    out.transform.translation.x, out.transform.translation.y, out.transform.translation.z = p.x, p.y, p.z
    out.transform.rotation = q
    return out, ns


class GazeboPoseAdapter(Node):
    def __init__(self):
        super().__init__('track_fly_gazebo_pose')
        self.declare_parameter('enabled', False)
        self._active = self.get_parameter('enabled').value is True
        if not self._active:
            self.get_logger().info('Gazebo pose adapter disabled; no data interfaces created')
            return
        if self.get_parameter('use_sim_time').value is not True:
            raise ValueError('simulation-only pose adapter requires use_sim_time')
        self.last_stamp_ns = 0
        self.tf = TransformBroadcaster(self)
        self.static_tf = StaticTransformBroadcaster(self)
        # What the drone's vehicle adapters publish, so the same launch file runs on either.
        self.odom_pub = self.create_publisher(Odometry, '/track_fly/vehicle/odometry', qos_profile_sensor_data)
        self.status_pub = self.create_publisher(String, '/track_fly/vehicle/status', 5)
        self.last_received_s, self.rate_hz = None, 0.
        self.create_timer(.2, self.on_status)
        self.create_subscription(Odometry, ODOM_TOPIC, self.on_odom, qos_profile_sensor_data)
        stamp = self.get_clock().now().to_msg()
        self.static_tf.sendTransform([static_camera_transform(stamp), static_lidar_transform(stamp)])

    def on_odom(self, msg):
        try:
            transform, stamp = dynamic_body_transform(msg, self.get_clock().now().nanoseconds, self.last_stamp_ns)
            self.tf.sendTransform(transform)
            self.odom_pub.publish(msg)
            self.last_stamp_ns = stamp
            now = time.monotonic()
            if self.last_received_s is not None and now > self.last_received_s:
                self.rate_hz += .1*(1./(now-self.last_received_s)-self.rate_hz)
            self.last_received_s = now
        except ValueError as exc:
            self.get_logger().warning(f'simulation ground-truth odometry rejected: {exc}')

    def on_status(self):
        healthy = self.last_received_s is not None and time.monotonic()-self.last_received_s < .5
        out = String()
        out.data = json.dumps({
            'schema': 'track_fly.vehicle_status.v1', 'source': 'gazebo', 'link': {'connected': healthy},
            'mode': 'GUIDED', 'armed': True, 'battery': None,
            'odometry': {'healthy': healthy, 'reset_count': 0, 'rate_hz': self.rate_hz},
            'reasons': [] if healthy else ['no simulated odometry']})
        self.status_pub.publish(out)


def main(args=None):
    from .ros_runtime import run_node
    run_node(GazeboPoseAdapter, args=args)
