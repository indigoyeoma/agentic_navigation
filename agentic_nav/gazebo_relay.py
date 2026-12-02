"""GAZEBO ONLY: let the simulated rig fly what this stack's LINK puts out, after the reflex and the gate.

The pre-deployment check (scripts/run_gazebo.sh) runs the drone's chain unchanged: mission or agent -> goal ->
Track Fly's SUPER -> proposal -> setpoint -> reflex -> gate -> link. On the drone the link (shadow) publishes the
setpoint it would send on /agentic_nav/setpoint_proposed and sends nothing. Here this node turns that setpoint into
the velocity the live link would command for it (MavrosLink.velocity_command, the same law: proportional to the
offset, speed, climb and yaw rate capped) and puts it on the simulated rig's private velocity topic,
/track_fly/drone/cmd_vel, which only the Gazebo bridge consumes. (The live link's coast-guard limits are not applied
here: they cap a velocity interface's coasting, which the simulated rig does not do.)

It refuses to start unless every simulation guard holds: simulated time, an explicit allow_gazebo_motion, an
isolated ROS domain (never 0, the vehicle's graph) and a track_fly_* Gazebo partition (as Track Fly's own Gazebo
relay, ros_gazebo_shadow_drive.py). It has no MAVROS publisher and no service client; no launch file of the drone
starts it (only scripts/run_gazebo.py does). A setpoint older than max_age_s (wall time: the stack runs on the system
clock), a stale pose or a malformed message gives zero, and zero is published when the node stops.
"""
from __future__ import annotations

import math
import os
import time

CMD_TOPIC = "/track_fly/drone/cmd_vel"
SETPOINT_TOPIC = "/agentic_nav/setpoint_proposed"
POSE_TOPIC = "/track_fly/vehicle/odometry"


def _wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def link_velocity(sp_xyz, sp_yaw, pose_xyz, pose_yaw, *, gain=1.0, max_speed=0.5, max_climb=0.5, yaw_gain=1.0,
                  max_yaw_rate_deg_s=30.0):
    """MavrosLink.velocity_command without limits: world ENU velocity and yaw rate toward a position setpoint."""
    dx, dy, dz = (float(sp_xyz[k]) - float(pose_xyz[k]) for k in range(3))
    vx, vy = dx * gain, dy * gain
    n = math.hypot(vx, vy)
    if n > max_speed:
        vx, vy = vx * max_speed / n, vy * max_speed / n
    vz = max(-max_climb, min(max_climb, dz * gain))
    wmax = math.radians(max_yaw_rate_deg_s)
    wz = max(-wmax, min(wmax, _wrap(float(sp_yaw) - float(pose_yaw)) * yaw_gain))
    return vx, vy, vz, wz


def rig_command(setpoint, setpoint_age_s, pose, pose_age_s, *, max_age_s=0.3, **gains):
    """The rig's command (forward, left, up, yaw rate in the level heading frame), or zeros when anything is stale
    or malformed. setpoint: (x, y, z, yaw) world; pose: (x, y, z, yaw) world."""
    zero = (0.0, 0.0, 0.0, 0.0)
    for item, age in ((setpoint, setpoint_age_s), (pose, pose_age_s)):
        if item is None or age is None or not 0.0 <= age <= max_age_s:
            return zero
        if len(item) != 4 or not all(isinstance(v, float) and math.isfinite(v) for v in item):
            return zero
    vx, vy, vz, wz = link_velocity(setpoint[:3], setpoint[3], pose[:3], pose[3], **gains)
    c, s = math.cos(pose[3]), math.sin(pose[3])
    return c * vx + s * vy, -s * vx + c * vy, vz, wz


def main():
    import rclpy
    from geometry_msgs.msg import PoseStamped, Twist
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data

    class Relay(Node):
        def __init__(self):
            super().__init__("agentic_nav_gazebo_relay")
            for name, value in (("allow_gazebo_motion", False), ("max_age_s", 0.3), ("velocity_gain", 1.0),
                                ("max_speed_m_s", 0.5), ("max_climb_m_s", 0.5), ("yaw_gain", 1.0),
                                ("max_yaw_rate_deg_s", 30.0)):
                self.declare_parameter(name, value)
            domain, partition = os.environ.get("ROS_DOMAIN_ID", ""), os.environ.get("GZ_PARTITION", "")
            if (self.get_parameter("use_sim_time").value is not True or
                    self.get_parameter("allow_gazebo_motion").value is not True or
                    not domain.isdigit() or int(domain) == 0 or not partition.startswith("track_fly_")):
                raise ValueError("explicit Gazebo motion, sim clock and isolated domain/partition required")
            g = {k: float(self.get_parameter(k).value) for k in ("max_age_s", "velocity_gain", "max_speed_m_s",
                                                                  "max_climb_m_s", "yaw_gain", "max_yaw_rate_deg_s")}
            if not 0 < g["max_age_s"] <= 1.0 or not 0 < g["max_speed_m_s"] <= 3.0:
                raise ValueError("max_age_s must be within (0, 1] s and max_speed_m_s within (0, 3] m/s")
            self.max_age = g["max_age_s"]
            self.gains = dict(gain=g["velocity_gain"], max_speed=g["max_speed_m_s"], max_climb=g["max_climb_m_s"],
                              yaw_gain=g["yaw_gain"], max_yaw_rate_deg_s=g["max_yaw_rate_deg_s"])
            self.setpoint = self.pose = None          # ((x, y, z, yaw), received wall time)
            self.pub = self.create_publisher(Twist, CMD_TOPIC, 5)
            self.create_subscription(PoseStamped, SETPOINT_TOPIC, self.on_setpoint, 10)
            self.create_subscription(Odometry, POSE_TOPIC, self.on_pose, qos_profile_sensor_data)
            self.create_timer(0.05, self.on_timer)
            self.counts = {"setpoints": 0, "moving": 0, "zero": 0}
            self.get_logger().warning("GAZEBO relay: the simulated rig flies this stack's gated setpoints")

        @staticmethod
        def _yaw(q):
            return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))

        def on_setpoint(self, msg):
            p = msg.pose.position
            self.setpoint = ((float(p.x), float(p.y), float(p.z), float(self._yaw(msg.pose.orientation))), time.time())
            self.counts["setpoints"] += 1

        def on_pose(self, msg):
            p = msg.pose.pose.position
            self.pose = ((float(p.x), float(p.y), float(p.z), float(self._yaw(msg.pose.pose.orientation))), time.time())

        def publish(self, values):
            out = Twist()
            out.linear.x, out.linear.y, out.linear.z, out.angular.z = (float(v) for v in values)
            self.pub.publish(out)

        def on_timer(self):
            now = time.time()
            sp, pose = self.setpoint, self.pose
            cmd = rig_command(sp[0] if sp else None, now - sp[1] if sp else None, pose[0] if pose else None,
                              now - pose[1] if pose else None, max_age_s=self.max_age, **self.gains)
            self.counts["moving" if any(abs(v) > 1e-6 for v in cmd) else "zero"] += 1
            self.publish(cmd)

    rclpy.init()
    node = Relay()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            for _ in range(3):
                node.publish((0.0, 0.0, 0.0, 0.0))        # the rig stops when the relay does
                time.sleep(0.02)
            node.get_logger().info(f"relay counts: {node.counts}")
        except Exception:
            pass
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
