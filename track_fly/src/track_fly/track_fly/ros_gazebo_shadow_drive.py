"""GAZEBO ONLY: let the simulated rig fly the shadow follower's proposed command.

The shadow follower only displays what it would command. To measure that logic
in closed loop (how often and how fast a person who walked out of view is
found again, how close the rig gets to obstacles and to the person), this node
copies the proposal onto the simulated rig's private velocity topic,
``/track_fly/drone/cmd_vel``, which only the Gazebo bridge consumes.

It refuses to start unless every simulation guard of the Gazebo follower
holds: simulated time, an explicit ``allow_gazebo_motion``, an isolated ROS
domain (never 0, the vehicle's graph) and a ``track_fly_*`` Gazebo partition.
It has no MAVROS publisher and no service client, and nothing on the real
vehicle starts it (``shadow.launch.py`` does not know it). A proposal older
than ``max_age_s`` of simulated time, or a malformed one, is replaced by zero,
and zero is published when the node stops. The Gazebo follower must not run
at the same time (the runner starts one or the other).
"""
import math
import os

from geometry_msgs.msg import Twist, TwistStamped
from rclpy.node import Node

CMD_TOPIC = '/track_fly/drone/cmd_vel'
PROPOSAL_TOPIC = '/track_fly/shadow/cmd_vel'


def relay_command(proposal, received_ns, now_ns, *, max_age_ns):
    """The rig command for a proposal (body FLU velocity and yaw rate), or zero when stale/invalid."""
    zero = (0., 0., 0., 0.)
    if proposal is None or received_ns is None or not 0 <= now_ns-received_ns <= max_age_ns:
        return zero
    values = tuple(proposal)
    if len(values) != 4 or not all(type(v) is float and math.isfinite(v) for v in values):
        return zero
    if math.hypot(values[0], values[1]) > 3. or abs(values[2]) > 2. or abs(values[3]) > 3.:
        return zero                                        # far outside any proposal the gate can make
    return values


class GazeboShadowDrive(Node):
    def __init__(self):
        super().__init__('track_fly_gazebo_shadow_drive')
        self.declare_parameter('enabled', False)
        self.declare_parameter('allow_gazebo_motion', False)
        self.declare_parameter('max_age_s', .2)
        self._active = self.get_parameter('enabled').value is True
        if not self._active:
            self.get_logger().info('Gazebo shadow drive disabled; no interfaces created')
            return
        domain, partition = os.environ.get('ROS_DOMAIN_ID', ''), os.environ.get('GZ_PARTITION', '')
        if (self.get_parameter('use_sim_time').value is not True or
                self.get_parameter('allow_gazebo_motion').value is not True or
                not domain.isdigit() or int(domain) == 0 or not partition.startswith('track_fly_')):
            raise ValueError('explicit Gazebo motion, sim clock and isolated domain/partition required')
        max_age = float(self.get_parameter('max_age_s').value)
        if not 0 < max_age <= 1.:
            raise ValueError('max_age_s must be within (0, 1] s')
        self.max_age_ns = round(max_age*1e9)
        self.proposal = self.received_ns = None
        self.relayed = self.zeroed = 0
        self.pub = self.create_publisher(Twist, CMD_TOPIC, 1)
        self.create_subscription(TwistStamped, PROPOSAL_TOPIC, self.on_proposal, 5)
        self.create_timer(.05, self.on_timer)
        self.get_logger().warning('GAZEBO ONLY: the simulated rig flies the shadow follower proposal')

    def on_proposal(self, msg):
        t = msg.twist
        self.proposal = (float(t.linear.x), float(t.linear.y), float(t.linear.z), float(t.angular.z))
        self.received_ns = self.get_clock().now().nanoseconds

    def on_timer(self):
        values = relay_command(self.proposal, self.received_ns, self.get_clock().now().nanoseconds,
                               max_age_ns=self.max_age_ns)
        command = Twist()
        command.linear.x, command.linear.y, command.linear.z = values[:3]
        command.angular.z = values[3]
        self.pub.publish(command)
        if any(values):
            self.relayed += 1
        else:
            self.zeroed += 1

    def destroy_node(self):
        if getattr(self, '_active', False):
            try:
                self.pub.publish(Twist())
            except Exception:
                pass
        return super().destroy_node()


def main(args=None):
    from .ros_runtime import run_node
    run_node(GazeboShadowDrive, args=args)
