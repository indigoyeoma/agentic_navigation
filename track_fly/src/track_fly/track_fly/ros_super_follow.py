"""Follower that plans with SUPER: computes and DISPLAYS the velocity command; never sends it.

The goal is the selected person's viewpoint (goal_source person, the default) or a point another program
names on /track_fly/goal (goal_source external; super_follow.GoalKeeper: repeated by its sender at least
every goal_timeout_s or it no longer counts, dropped on an estimator reset, refused outside the geofence).

Inputs
  /track_fly/vehicle/odometry, /track_fly/vehicle/status   the vehicle's pose and health
  /track_fly/lidar/world_cloud     the LiDAR's points in the world frame
  /track_fly/lidar/ground          (optional) the ground height it measures
  /track_fly/tracker/target        the selected person
  /track_fly/goal                  (goal_source external) track_fly.goal.v1, std_msgs/String JSON
  camera_info_topic                (optional) the camera's field of view
  /track_fly/super/command, poly   SUPER's setpoints and committed trajectory

Outputs (Track Fly topics only)
  /track_fly/super/cloud, odom, goal, frame_reset   what SUPER needs, to its contract
  /track_fly/shadow/cmd_vel        TwistStamped  proposed command, level heading frame
  /track_fly/shadow/status         track_fly.shadow.status.v2
  /track_fly/shadow/path           SUPER's committed trajectory, sampled

THE COMMAND IS NOT SENT TO THE AUTOPILOT. ``/track_fly/shadow/cmd_vel`` is a
display topic: this node has no MAVROS publisher and no service client, and
nothing on the vehicle forwards that topic. In Gazebo a separate, guarded
process lets the simulated rig fly it.

The decisions are in ``super_follow.py`` (pure functions); this file moves
data. The same node, with the same parameters, runs on the drone and in Gazebo.
"""
from collections import deque
import json
import math
import time

from geometry_msgs.msg import PoseStamped, TwistStamped
from nav_msgs.msg import Odometry, Path
import numpy as np
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, PointCloud2
from std_msgs.msg import String, UInt64MultiArray

from .ardupilot_state import reframe_point, reset_from_status
from .livox_cloud import CloudLayout, PoseBuffer, compose, parse_points
from .mounts import load_mounts, rotate
from .person_mask import PersonMaskConfig, person_mask
from .ros_livox import ns_to_stamp, xyz_cloud_message
from .safety_limits import Geofence
from .super_follow import (GOAL_SOURCES, FollowConfig, FollowInputs, GoalKeeper, Setpoint, active_source, check_goal,
                           choose_goal, describe, goal_needed, propose, search_focus)
from .super_polynomial import parse_super_polynomial
from .super_trace import SuperTraceValidator
from .types import RigidTransform, TargetEstimate

WORLD_FRAME, BODY_FRAME = 'track_fly_world', 'base_link'
SCHEMA = 'track_fly.shadow.status.v2'
RESET_HOLD_S = 2.                     # after an estimator reset nothing is proposed for this long


def yaw_of(q):
    x, y, z, w = q
    return math.atan2(2.*(w*z + x*y), 1. - 2.*(y*y + z*z))


def stamp_of(header):
    return header.stamp.sec*1_000_000_000 + header.stamp.nanosec


def parse_target(text):
    """``(TargetEstimate or None, reason, message)`` from the tracker's JSON."""
    data = json.loads(text)
    if not isinstance(data, dict) or data.get('schema') != 'track_fly.target.v1':
        raise ValueError('not a track_fly.target.v1 message')
    if data.get('frame') != WORLD_FRAME:
        raise ValueError(f"target frame is {data.get('frame')!r}, not {WORLD_FRAME!r}")
    raw, estimate = data.get('target'), None
    if raw is not None:
        estimate = TargetEstimate(
            stamp_ns=raw['stamp_ns'], last_observed_ns=raw['last_observed_ns'], frame=raw['frame'],
            position=tuple(raw['position']), velocity=tuple(raw['velocity']),
            position_variance=tuple(raw['position_variance']), appearance=tuple(raw.get('appearance') or ()),
            track_id=raw['track_id'], status=raw['status'])
        if estimate.frame != WORLD_FRAME:
            raise ValueError('target estimate is not in the world frame')
    return estimate, data.get('reason'), data


def search_info(raw):
    """The tracker's lost-person search, or None when none is running."""
    if not isinstance(raw, dict) or raw.get('selected_person_search_active') is not True:
        return None
    center, radius = raw.get('selected_person_search_center'), raw.get('selected_person_search_radius_m')
    deadline, started, stamp = (raw.get('selected_person_search_deadline_ns'),
                                raw.get('selected_person_search_started_ns'), raw.get('stamp_ns'))
    if (not isinstance(center, list) or len(center) < 2 or
            not all(isinstance(v, (int, float)) and math.isfinite(v) for v in center[:2]) or
            not isinstance(radius, (int, float)) or not math.isfinite(radius) or radius <= 0 or
            type(deadline) is not int or type(stamp) is not int):
        return None
    elapsed = (stamp-started)*1e-9 if type(started) is int else 0.
    return {'center': (float(center[0]), float(center[1])), 'radius_m': float(radius),
            'time_left_s': max(0., (deadline-stamp)*1e-9), 'elapsed_s': max(0., elapsed)}


def polynomial_path(curve, now_s, *, step_s=.1, limit=80):
    """World points along the rest of a committed trajectory."""
    duration = curve.position[0].duration
    elapsed = min(duration, max(0., now_s-curve.position_start_s))
    count = min(limit, int((duration-elapsed)/step_s)+1)
    times = [min(duration, elapsed+k*step_s) for k in range(count)]
    if not times or times[-1] < duration:
        times.append(duration)
    return [[axis.evaluate(t) for axis in curve.position] for t in times]


class SuperFollower(Node):
    def __init__(self):
        super().__init__('track_fly_super_follow')
        defaults = dict(
            enabled=False, mounts_file='', standoff_m=5., max_speed_m_s=1.2, max_yaw_rate_rad_s=.8,
            vehicle_radius_m=.75, person_keepout_m=2., nominal_height_m=1.7, min_altitude_m=.5,
            max_altitude_m=6., geofence_radius_m=30., search_speed_m_s=.6, goal_rate_hz=4.,
            # Points of the last this many seconds count as obstacles and occluders for goals and the step check.
            recent_points_s=1., max_points=20000,
            odometry_topic='/track_fly/vehicle/odometry', status_topic='/track_fly/vehicle/status',
            cloud_topic='/track_fly/lidar/world_cloud', target_topic='/track_fly/tracker/target',
            ground_topic='', camera_info_topic='', camera_yaw_deg=0.,
            # person: the tracked person's viewpoint; external: the point another program sends on goal_topic;
            # both: external while a goal is held, otherwise the person.
            goal_source='person', goal_topic='/track_fly/goal', goal_timeout_s=2.)
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        self._active = self.get_parameter('enabled').value is True
        if not self._active:
            self.get_logger().info('SUPER follower disabled; no interfaces created')
            return
        p = self.p = {name: self.get_parameter(name).value for name in defaults}
        if not p['mounts_file']:
            raise ValueError('mounts_file is required: SUPER plans for the LiDAR\'s position')
        import yaml
        with open(p['mounts_file']) as stream:
            self.base_from_lidar = load_mounts(yaml.safe_load(stream))['lidar'].base_from_sensor
        self.config = FollowConfig(**{name: float(p[name]) for name in (
            'standoff_m', 'max_speed_m_s', 'max_yaw_rate_rad_s', 'vehicle_radius_m', 'person_keepout_m',
            'nominal_height_m', 'search_speed_m_s', 'goal_timeout_s')}, max_accel_m_s2=1.5*float(p['max_speed_m_s']))
        if not 1. <= float(p['goal_rate_hz']) <= 10.:
            raise ValueError('goal_rate_hz must be within 1..10')
        if p['goal_source'] not in GOAL_SOURCES:
            raise ValueError(f'goal_source must be one of {GOAL_SOURCES}')
        if not .2 <= float(p['goal_timeout_s']) <= 5.:
            raise ValueError('goal_timeout_s must be within 0.2..5 s')
        self._goal_source = p['goal_source']
        self._goals = GoalKeeper()
        self._camera_yaw = math.radians(float(p['camera_yaw_deg']))
        self._hfov = self._ground = self._home = self._fence = None
        self._poses = PoseBuffer()
        self._odom = None               # (received, stamp_ns, RigidTransform, world velocity)
        self._status = None             # (received, dict)
        self._walking = None            # (track id, velocity) when last seen
        self._target = None             # (received, estimate, reason, raw)
        self._clouds = deque()          # (received, (N, 3) points without the person's)
        self._points = np.zeros((0, 3))
        self._pending_cloud = None      # (stamp_ns, received, points) waiting for its pose
        self._last_super_stamp = 0
        self._setpoint = None           # (received, Setpoint)
        self._curve = None              # (generation, SuperPolynomialTrajectory)
        self._goal = None               # dict(xyz, yaw, angle, seen, track_id)
        self._last_goal_ns = 0
        self._last_goal_sent = None
        self._reset_count = None
        self._reset_at = None
        self._previous = (0., 0., 0.)
        self._validator = SuperTraceValidator()
        self._cycle = 0
        self._stats = dict(goals=0, goals_hidden=0, clouds=0, clouds_dropped=0, person_points_removed=0,
                           setpoints=0, setpoints_rejected=0, trajectories=0, backup_setpoints=0,
                           map_ms=None, plan_ms=None, resets=0, last_error=None)

        from mars_quadrotor_msgs.msg import PolynomialTrajectory, PositionCommand
        self._poly_type = PolynomialTrajectory
        self.cloud_pub = self.create_publisher(PointCloud2, '/track_fly/super/cloud', 5)
        self.odom_pub = self.create_publisher(Odometry, '/track_fly/super/odom', 5)
        self.measured_pub = self.create_publisher(Odometry, '/track_fly/super/measured_odom', qos_profile_sensor_data)
        self.goal_pub = self.create_publisher(PoseStamped, '/track_fly/super/goal', 1)
        self.reset_pub = self.create_publisher(UInt64MultiArray, '/track_fly/super/frame_reset', 1)
        self.cmd_pub = self.create_publisher(TwistStamped, '/track_fly/shadow/cmd_vel', 10)
        self.status_pub = self.create_publisher(String, '/track_fly/shadow/status', 5)
        self.path_pub = self.create_publisher(Path, '/track_fly/shadow/path', 2)
        latest = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
        self.create_subscription(Odometry, p['odometry_topic'], self.on_odometry, qos_profile_sensor_data)
        self.create_subscription(String, p['status_topic'], self.on_vehicle_status, 5)
        self.create_subscription(PointCloud2, p['cloud_topic'], self.on_cloud, qos_profile_sensor_data)
        self.create_subscription(String, p['target_topic'], self.on_target, 5)
        self.create_subscription(PositionCommand, '/track_fly/super/command', self.on_setpoint, latest)
        # Heartbeats share this topic with trajectories: a deeper queue, so none is displaced.
        self.create_subscription(PolynomialTrajectory, '/track_fly/super/poly', self.on_poly,
                                 qos_profile_sensor_data)
        if p['ground_topic']:
            self.create_subscription(String, p['ground_topic'], self.on_ground, 5)
        if p['camera_info_topic']:
            self.create_subscription(CameraInfo, p['camera_info_topic'], self.on_camera_info,
                                     qos_profile_sensor_data)
        if self._goal_source in ('external', 'both'):
            self.create_subscription(String, p['goal_topic'], self.on_external_goal, 5)
        self.create_timer(self.config.control_period_s, self.on_control)
        self.create_timer(1./float(p['goal_rate_hz']), self.on_goal_timer)
        self.get_logger().warning(f'SUPER follower running (goal source: {self._goal_source}): commands are '
                                  'computed and displayed on /track_fly/shadow/cmd_vel and are NOT sent to the autopilot')

    def _note(self, error):
        if error != self._stats['last_error']:
            self.get_logger().warning(f'follower input rejected: {error}')
        self._stats['last_error'] = error

    def _now_ns(self):
        return self.get_clock().now().nanoseconds

    # ---- inputs -------------------------------------------------------------------
    def on_odometry(self, msg):
        if msg.header.frame_id != WORLD_FRAME or msg.child_frame_id != BODY_FRAME:
            return self._note('odometry is not track_fly_world -> base_link')
        p, q, v = msg.pose.pose.position, msg.pose.pose.orientation, msg.twist.twist.linear
        try:
            pose = RigidTransform((p.x, p.y, p.z), (q.x, q.y, q.z, q.w))
            if not all(math.isfinite(x) for x in (v.x, v.y, v.z)):
                raise ValueError('non-finite velocity')
            self._poses.add(stamp_of(msg.header), pose)
        except ValueError as exc:
            return self._note(f'odometry: {exc}')
        self._odom = (time.monotonic(), stamp_of(msg.header), pose, rotate(pose.rotation, (v.x, v.y, v.z)))
        self.measured_pub.publish(self._lidar_odometry(stamp_of(msg.header), pose))
        if self._pending_cloud is not None:
            self._feed_super()

    def on_vehicle_status(self, msg):
        try:
            data = json.loads(msg.data)
            if data.get('schema') != 'track_fly.vehicle_status.v1':
                raise ValueError('not a vehicle status message')
        except (ValueError, AttributeError) as exc:
            return self._note(f'vehicle status: {exc}')
        resets = (data.get('odometry') or {}).get('reset_count')
        self._status = (time.monotonic(), data)
        if self._reset_count is not None and resets != self._reset_count:
            self._on_frame_reset(reset_from_status(data))
        self._reset_count = resets

    def _on_frame_reset(self, reset):
        """The world frame jumped: whatever was mapped or planned in the old one is dropped."""
        self._stats['resets'] += 1
        self._reset_at = time.monotonic()
        self._poses.clear()
        self._clouds.clear()
        self._points = np.zeros((0, 3))
        self._pending_cloud = self._setpoint = self._curve = self._goal = None
        self._goals.reset()                            # an external goal was in the old frame
        self._previous = (0., 0., 0.)
        home, self._home, self._fence = self._home, None, None
        if home is not None and reset is not None:
            # The fence moves with the frame; re-centring it would hand out a fresh radius each time.
            self._set_home(reframe_point(home, reset))
        out = UInt64MultiArray()
        out.data = [self._stats['resets']]
        self.reset_pub.publish(out)                    # SUPER leaves; the launch file starts it again, empty
        self.get_logger().warning('vehicle estimator reset: SUPER restarts with an empty map')

    def _set_home(self, position):
        self._home = tuple(position)
        self._fence = Geofence(self._home[:2], float(self.p['geofence_radius_m']),
                               float(self.p['min_altitude_m']), float(self.p['max_altitude_m']))

    def on_ground(self, msg):
        from .ground_estimate import parse_ground_message
        z = parse_ground_message(msg.data, self._now_ns())
        if z is not None:
            self._ground = (time.monotonic(), z)

    def on_camera_info(self, msg):
        fx = float(msg.p[0]) if msg.p[0] > 0 else float(msg.k[0])
        if msg.width > 0 and math.isfinite(fx) and fx > 0:
            self._hfov = 2.*math.atan(msg.width/(2.*fx))

    def on_external_goal(self, msg):
        error = self._goals.receive(msg.data, time.monotonic(), self._fence, self.config,
                                    accepting=not self._resetting())
        if error is not None:
            self._note(error)

    def on_target(self, msg):
        try:
            estimate, reason, raw = parse_target(msg.data)
        except (ValueError, KeyError, TypeError) as exc:
            self._target = None
            return self._note(f'target: {exc}')
        self._target = (time.monotonic(), estimate, reason, raw)
        if estimate is not None and estimate.status == 'tracking':
            self._walking = (estimate.track_id, tuple(estimate.velocity[:2]))

    def on_cloud(self, msg):
        if msg.header.frame_id != WORLD_FRAME:
            return self._note('cloud is not in the world frame')
        started = time.perf_counter()
        try:
            layout = CloudLayout(int(msg.width), int(msg.height), int(msg.point_step), int(msg.row_step),
                                 bool(msg.is_bigendian), tuple((f.name, int(f.offset), int(f.datatype), int(f.count))
                                                               for f in msg.fields))
            xyz, _ = parse_points(msg.data, layout)
        except ValueError as exc:
            return self._note(f'cloud: {exc}')
        stamp, received = stamp_of(msg.header), time.monotonic()
        self._stats['clouds'] += 1
        xyz = xyz[np.isfinite(xyz).all(axis=1)]
        # The followed person walks where the vehicle will be: their points must not become map.
        target = self._target[1] if self._target else None
        mask, _ = person_mask(xyz, target, cloud_stamp_ns=stamp, config=PersonMaskConfig(
            max_height_m=2.1+(self._ground_z() or 0.)))
        self._stats['person_points_removed'] = int(mask.sum())
        xyz = np.asarray(xyz[~mask], dtype=np.float32)
        limit = int(self.p['max_points'])
        self._clouds.append((received, xyz if len(xyz) <= limit else xyz[::math.ceil(len(xyz)/limit)]))
        while self._clouds and received-self._clouds[0][0] > float(self.p['recent_points_s']):
            self._clouds.popleft()
        self._points = np.concatenate([points for _, points in self._clouds])
        if self._pending_cloud is not None:
            self._stats['clouds_dropped'] += 1
        self._pending_cloud = (stamp, received, xyz)
        self._feed_super()
        self._stats['map_ms'] = (time.perf_counter()-started)*1e3

    def _feed_super(self):
        """Cloud and LiDAR pose under one stamp, as SUPER's exact pairing requires."""
        stamp, received, xyz = self._pending_cloud
        try:
            body = self._poses.at(stamp)
        except LookupError:
            if time.monotonic()-received > .3:
                self._pending_cloud = None
                self._stats['clouds_dropped'] += 1
            return
        except ValueError as exc:
            self._pending_cloud = None
            self._stats['clouds_dropped'] += 1
            return self._note(f'no pose for the cloud time: {exc}')
        self._pending_cloud = None
        if stamp <= self._last_super_stamp or not len(xyz):
            return
        self._last_super_stamp = stamp
        self.odom_pub.publish(self._lidar_odometry(stamp, body))
        self.cloud_pub.publish(xyz_cloud_message(xyz, ns_to_stamp(stamp), 'world'))

    def _lidar_odometry(self, stamp, body):
        lidar = compose(body, self.base_from_lidar)
        out = Odometry()
        out.header.stamp, out.header.frame_id, out.child_frame_id = ns_to_stamp(stamp), 'world', 'lidar'
        position, rotation = out.pose.pose.position, out.pose.pose.orientation
        position.x, position.y, position.z = (float(v) for v in lidar.translation)
        rotation.x, rotation.y, rotation.z, rotation.w = (float(v) for v in lidar.rotation)
        # Only its magnitude is used (is the vehicle moving); world axes.
        velocity = self._odom[3]
        out.twist.twist.linear.x, out.twist.twist.linear.y, out.twist.twist.linear.z = (float(v) for v in velocity)
        return out

    # ---- from SUPER ---------------------------------------------------------------
    def on_setpoint(self, msg):
        now = self._now_ns()
        stamp = stamp_of(msg.header)
        # Simulated time advances in steps: the same instant can be sampled twice, or be a step ahead of us.
        if self._setpoint is not None and stamp == self._setpoint[2]:
            return
        if 0 < stamp-now <= 100_000_000:
            now = stamp
        try:
            sample = self._validator.observe(msg, now_ns=max(now, getattr(self, '_validator_ns', 0)))
        except ValueError as exc:
            self._stats['setpoints_rejected'] += 1
            return self._note(f'SUPER setpoint: {exc}')
        self._validator_ns = max(now, getattr(self, '_validator_ns', 0))
        if sample.trajectory_id <= 0:
            return
        self._stats['setpoints'] += 1
        self._stats['backup_setpoints'] += sample.backup
        self._setpoint = (time.monotonic(), Setpoint(sample.position, sample.velocity, sample.backup,
                                                     sample.trajectory_id), stamp)

    def on_poly(self, msg):
        if not msg.type & self._poly_type.POSITION_TRAJ:
            return
        now = self._now_ns()
        stamp = stamp_of(msg.header)
        try:
            curve = parse_super_polynomial(msg, now_ns=stamp if 0 < stamp-now <= 100_000_000 else now)
        except ValueError as exc:
            return self._note(f'SUPER trajectory: {exc}')
        self._stats['trajectories'] += 1
        self._curve = (msg.trajectory_id, curve)

    def _search(self, target):
        if target is None or target[1] is None or target[1].status != 'lost':
            return None
        info = search_info(target[3])
        if info is not None:
            known = self._walking is not None and self._walking[0] == target[1].track_id
            info['focus'] = search_focus(info, self._walking[1] if known else (0., 0.), self.config)
        return info

    # ---- goal ---------------------------------------------------------------------
    def _ground_z(self):
        return (self._ground[1] if self._ground is not None and time.monotonic()-self._ground[0] <= 2. else None)

    def _lidar_pose(self):
        return None if self._odom is None else compose(self._odom[2], self.base_from_lidar).translation

    def _resetting(self):
        return self._reset_at is not None and time.monotonic()-self._reset_at < RESET_HOLD_S

    def _active_source(self):
        return active_source(self._goal_source, self._goals)

    def on_goal_timer(self):
        if self._active_source() == 'external':
            return self._external_goal_timer()
        now = time.monotonic()
        if (self._resetting() or self._odom is None or self._target is None or self._target[1] is None or
                now-self._odom[0] > self.config.max_odometry_age_s or
                now-self._target[0] > self.config.max_target_age_s or not self._clouds or
                now-self._clouds[-1][0] > self.config.max_cloud_age_s):
            return
        estimate = self._target[1]
        velocity, lead, position = tuple(estimate.velocity[:2]), self.config.goal_lead_s, tuple(estimate.position)
        if estimate.status == 'lost':
            info = self._search(self._target)
            if info is None:
                self._goal = None
                return
            position, velocity, lead = (*info['focus'], position[2]), (0., 0.), 0.
        elif estimate.status not in ('tracking', 'predicted'):
            self._goal = None
            return
        elif (estimate.status == 'tracking' and
              math.sqrt(max(estimate.position_variance[:2])) > self.config.max_target_std_m):
            return
        started = time.perf_counter()
        lidar = self._lidar_pose()
        # SUPER plans the LiDAR's position; the mount's height is the only offset that matters at any heading.
        offset_z = lidar[2]-self._odom[2].translation[2]
        ground = self._ground_z() or 0.
        base_height = min(float(self.p['max_altitude_m'])-.1,
                          max(float(self.p['min_altitude_m'])+.1, ground+self.config.nominal_height_m))
        height = base_height+offset_z
        previous = (self._goal['angle'] if self._goal is not None and
                    self._goal['track_id'] == estimate.track_id else None)
        try:
            xyz, yaw, angle, seen = choose_goal(position, velocity, lidar, height, self.config, points=self._points,
                                                previous_angle=previous, lead_s=lead)
        except ValueError as exc:
            return self._note(f'goal: {exc}')
        self._goal = {'xyz': xyz, 'yaw': yaw, 'angle': angle, 'seen': seen, 'track_id': estimate.track_id}
        self._stats['plan_ms'] = (time.perf_counter()-started)*1e3
        moving = (self._setpoint is not None and
                  time.monotonic()-self._setpoint[0] <= self.config.max_setpoint_age_s)
        if not goal_needed(xyz, lidar, math.hypot(*velocity), self.config, moving=moving):
            return
        if self._send_goal(xyz, yaw):
            self._stats['goals_hidden'] += not seen

    def _send_goal(self, xyz, yaw):
        """One goal to SUPER: frame world, stamp strictly increasing and not in the future (its contract)."""
        stamp = self._now_ns()
        if stamp <= self._last_goal_ns:
            return False
        self._last_goal_ns = stamp
        out = PoseStamped()
        out.header.stamp, out.header.frame_id = ns_to_stamp(stamp), 'world'
        out.pose.position.x, out.pose.position.y, out.pose.position.z = (float(v) for v in xyz)
        out.pose.orientation.z, out.pose.orientation.w = math.sin(yaw/2), math.cos(yaw/2)
        self.goal_pub.publish(out)
        self._stats['goals'] += 1
        return True

    def _external_goal_timer(self):
        """goal_source external: SUPER is given the LiDAR's place when the vehicle stands at the goal."""
        now = time.monotonic()
        goal, age, _ = self._goals.current(now)
        if (goal is None or age > self.config.goal_timeout_s or self._resetting() or self._odom is None or
                now-self._odom[0] > self.config.max_odometry_age_s or not self._clouds or
                now-self._clouds[-1][0] > self.config.max_cloud_age_s):
            if goal is None:
                self._goal = None
            return
        checked, _ = check_goal(goal.xyz, self._fence, self.config)
        if checked is None:
            self._goal = None
            return
        body, lidar = self._odom[2].translation, self._lidar_pose()
        # SUPER plans the LiDAR's position: the goal moved by the mount's offset at the present attitude.
        xyz = tuple(float(checked[k]+lidar[k]-body[k]) for k in range(3))
        yaw = goal.yaw_rad if goal.yaw_rad is not None else math.atan2(xyz[1]-lidar[1], xyz[0]-lidar[0])
        self._goal = {'xyz': xyz, 'yaw': yaw, 'angle': None, 'seen': True, 'track_id': None, 'id': goal.goal_id}
        moving = (self._setpoint is not None and
                  time.monotonic()-self._setpoint[0] <= self.config.max_setpoint_age_s)
        if goal_needed(xyz, lidar, 0., self.config, moving=moving):
            self._send_goal(xyz, yaw)

    # ---- command ------------------------------------------------------------------
    def _inputs(self):
        now = time.monotonic()
        age = lambda item: None if item is None else now-item[0]
        odom, status, target = self._odom, self._status, self._target
        if odom is not None and self._home is None and status is not None and \
                (status[1].get('odometry') or {}).get('healthy') is True and not self._resetting():
            self._set_home(odom[2].translation)
        data = status[1] if status else None
        if self._resetting() and data is not None:
            data = {**data, 'odometry': {**(data.get('odometry') or {}), 'healthy': False},
                    'reasons': ['the vehicle estimator was reset: waiting for it to settle']}
        estimate = target[1] if target else None
        return FollowInputs(
            position=odom[2].translation if odom else None, lidar_position=self._lidar_pose(),
            yaw_rad=yaw_of(odom[2].rotation) if odom else None, world_velocity=odom[3] if odom else None,
            odometry_age_s=age(odom), vehicle_status=data, vehicle_status_age_s=age(status),
            target=estimate, target_age_s=age(target), points=self._points,
            cloud_age_s=now-self._clouds[-1][0] if self._clouds else None,
            setpoint=self._setpoint[1] if self._setpoint else None, setpoint_age_s=age(self._setpoint),
            goal_xyz=self._goal['xyz'] if self._goal else None, goal_seen=self._goal['seen'] if self._goal else True,
            geofence=self._fence, previous_velocity=self._previous, camera_yaw_offset_rad=self._camera_yaw,
            camera_hfov_rad=self._hfov, ground_z=self._ground_z(),
            search=self._search(target) if self._active_source() == 'person' else None,
            goal_source=self._active_source(), **self._external_inputs(now))

    def _external_inputs(self, now):
        if self._active_source() != 'external':
            return {}
        goal, age, note = self._goals.current(now)
        return dict(external_goal=goal, external_goal_age_s=age, external_goal_note=note)

    def on_control(self):
        inputs = self._inputs()
        command = propose(inputs, self.config)
        self._previous = command.world_velocity
        out = TwistStamped()
        out.header.stamp, out.header.frame_id = self.get_clock().now().to_msg(), BODY_FRAME
        out.twist.linear.x, out.twist.linear.y, out.twist.linear.z = (float(v) for v in command.linear_flu)
        out.twist.angular.z = float(command.yaw_rate)
        self.cmd_pub.publish(out)                 # display topic only
        self._cycle += 1
        if self._cycle % 4 == 0:
            self._publish_status(command, inputs, out.header.stamp)

    def _publish_status(self, command, inputs, stamp):
        now_ns = stamp.sec*1_000_000_000 + stamp.nanosec
        points = []
        if self._curve is not None and inputs.setpoint is not None and \
                inputs.setpoint_age_s <= self.config.max_setpoint_age_s:
            try:
                points = polynomial_path(self._curve[1], now_ns*1e-9)
            except ValueError:
                points = []
        estimate, raw = inputs.target, (self._target[3] if self._target else {})
        config = self.config
        hfov = inputs.camera_hfov_rad or config.camera_hfov_rad
        search = inputs.search
        status = {
            'schema': SCHEMA, 'stamp_ns': now_ns, 'planner': 'SUPER', 'sent_to_autopilot': False,
            'goal_source': inputs.goal_source, 'goal_source_setting': self._goal_source,
            'external_goal': (None if self._goal_source == 'person' else {
                'goal': (None if inputs.external_goal is None else
                         {'id': inputs.external_goal.goal_id, 'xyz': list(inputs.external_goal.xyz),
                          'yaw_rad': inputs.external_goal.yaw_rad, 'stamp_ns': inputs.external_goal.stamp_ns}),
                'age_s': inputs.external_goal_age_s, 'note': inputs.external_goal_note,
                'timeout_s': self.config.goal_timeout_s, 'counts': dict(self._goals.counts),
                'arrived': bool(command.details.get('arrived'))}),
            'state': command.state, 'reason': command.reason,
            'command': {'forward_m_s': command.linear_flu[0], 'left_m_s': command.linear_flu[1],
                        'up_m_s': command.linear_flu[2], 'yaw_rate_rad_s': command.yaw_rate},
            'world_velocity': list(command.world_velocity), 'limits': list(command.limits),
            'live_blockers': list(command.live_blockers), 'details': command.details,
            'pose': (None if inputs.position is None else
                     {'x': inputs.position[0], 'y': inputs.position[1], 'z': inputs.position[2],
                      'height_above_ground_m': (None if inputs.ground_z is None else
                                                inputs.position[2]-inputs.ground_z),
                      'yaw_rad': inputs.yaw_rad, 'speed_m_s': math.hypot(*inputs.world_velocity[:2])}),
            'home': list(self._home) if self._home else None,
            'person': (None if estimate is None else
                       {'x': estimate.position[0], 'y': estimate.position[1], 'status': estimate.status,
                        'track_id': estimate.track_id, 'velocity': list(estimate.velocity[:2]),
                        'sigma_m': math.sqrt(max(estimate.position_variance[:2]))}),
            'tracker_reason': self._target[2] if self._target else None,
            'path': [pt[:2] for pt in points], 'path_xyz': points,
            'ages_s': {'odometry': inputs.odometry_age_s, 'cloud': inputs.cloud_age_s,
                       'target': inputs.target_age_s, 'setpoint': inputs.setpoint_age_s,
                       'vehicle_status': inputs.vehicle_status_age_s},
            'geofence': (None if inputs.geofence is None else
                         {'center': list(inputs.geofence.center_xy), 'radius_m': inputs.geofence.radius_m,
                          'min_z_m': inputs.geofence.min_z_m, 'max_z_m': inputs.geofence.max_z_m}),
            'stats': dict(self._stats),
            'limits_config': {'max_speed_m_s': config.max_speed_m_s, 'vehicle_radius_m': config.vehicle_radius_m,
                              'person_keepout_m': config.person_keepout_m, 'standoff_m': config.standoff_m,
                              'max_yaw_rate_rad_s': config.max_yaw_rate_rad_s,
                              'max_vertical_speed_m_s': config.max_vertical_speed_m_s,
                              'search_speed_m_s': config.search_speed_m_s},
            'intent': describe(inputs, command, config), 'standoff_now_m': config.standoff_m,
            'camera': {'hfov_deg': math.degrees(hfov), 'yaw_offset_deg': math.degrees(self._camera_yaw),
                       'hfov_source': 'CameraInfo' if inputs.camera_hfov_rad else 'configured'},
            'loss': None,
            'search': (None if search is None else
                       {**dict(zip(('step', 'text'),
                                   ('look', 'looking where they should be')
                                   if search['elapsed_s'] <= config.search_look_s else
                                   ('sweep', 'sweeping around where they should be')
                                   if search['elapsed_s'] <= config.search_look_s+config.search_sweep_s else
                                   ('turn', 'turning to look all around'))), 'center_xy': list(search['center']),
                        'radius_m': search['radius_m'], 'time_left_s': search['time_left_s'],
                        'focus_xy': list(search['focus']), 'focus_source': 'prediction'}),
            'goal': None if self._goal is None else {k: self._goal[k] for k in ('xyz', 'yaw', 'seen')},
            'lidar_shapes': [],
            'tracker_support': {k: raw.get(k) for k in ('lidar_updates', 'lidar_note', 'bearing_updates')}
            if raw else {},
        }
        out = String()
        out.data = json.dumps(status, allow_nan=False, default=float)
        self.status_pub.publish(out)
        path = Path()
        path.header.stamp, path.header.frame_id = stamp, WORLD_FRAME
        for x, y, z in points:
            pose = PoseStamped()
            pose.header = path.header
            pose.pose.position.x, pose.pose.position.y, pose.pose.position.z = x, y, z
            pose.pose.orientation.w = 1.
            path.poses.append(pose)
        self.path_pub.publish(path)


def main(args=None):
    from .ros_runtime import run_node
    run_node(SuperFollower, args=args)
