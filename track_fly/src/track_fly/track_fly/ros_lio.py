"""LiDAR-inertial odometry adapter: FAST-LIO2 -> Track Fly's vehicle pose.

FAST-LIO2 (``fast_lio`` in this workspace, patched: ``docs/lio.md``) estimates
the motion of the MID-360 from its points and its own IMU, with no GPS, no
compass and no camera. This node turns its per-scan answer into the pose the
stack uses (``lio_odometry.py`` has the mathematics):

Input   ``status_topic``           std_msgs/String  the patched FAST-LIO's per-scan JSON (pose, velocity,
                                                    gravity, biases, match quality)
        ``imu_topic``              sensor_msgs/Imu  the MID-360's IMU (200 Hz), for the pose between scans
        ``reference_odometry_topic`` / ``reference_status_topic``  (mode ``shadow``) the autopilot's pose
Output  ``/track_fly/lio/odometry``  nav_msgs/Odometry  ``track_fly_world -> base_link`` by LIO
        ``/track_fly/lio/status``    std_msgs/String JSON (``track_fly.lio_status.v1``)
        mode ``primary`` only: ``/track_fly/vehicle/odometry``, ``/track_fly/vehicle/status`` and the TF
        ``track_fly_world -> base_link`` with the sensor mounts, i.e. what the ArduPilot adapter publishes

Modes
  ``shadow``   LIO runs beside the autopilot's estimate, which the stack keeps using. The LIO frame is
               anchored on the autopilot's pose once, and the status reports how far the two have parted
               since. Nothing consumes the LIO pose. This is how a new estimator is checked in flight.
  ``primary``  LIO is the vehicle pose (``shadow.launch.py vehicle:=lio``): the stack works with no GPS,
               indoors or with the autopilot's position estimate unavailable. The frame starts at the
               configured ``initial_xyz`` / ``initial_yaw_deg``; z is up as the LIO measures gravity.

The vehicle must stand still for the first second after FAST-LIO starts: it takes gravity, the gyro
bias and the accelerometer scale from those samples.

THIS NODE CANNOT COMMAND THE VEHICLE: it publishes poses and status on Track Fly topics only.
"""
import json
import math

from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
import numpy as np
from rclpy.node import Node
from rclpy.qos import HistoryPolicy, QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import Imu
from std_msgs.msg import String
from tf2_ros import StaticTransformBroadcaster, TransformBroadcaster

from .lio_odometry import (STATUS_SCHEMA, HealthConfig, LioFrame, LioHealth, LioPropagator, ReferenceComparison,
                           SensorClock, base_from_imu, matrix_to_quat, parse_fast_lio_status, quat_to_matrix,
                           state_from_status, tilt_of, yaw_of)
from .livox_cloud import PoseBuffer
from .mounts import load_mounts
from .types import RigidTransform

WORLD_FRAME = 'track_fly_world'
BODY_FRAME = 'base_link'


def ns_to_stamp(ns):
    from builtin_interfaces.msg import Time
    return Time(sec=int(ns//1_000_000_000), nanosec=int(ns % 1_000_000_000))


def stamp_ns(stamp):
    return stamp.sec*1_000_000_000 + stamp.nanosec


def odometry_message(stamp, rotation, position, linear_body, angular_body, position_variance=None):
    out = Odometry()
    out.header.stamp, out.header.frame_id, out.child_frame_id = stamp, WORLD_FRAME, BODY_FRAME
    p, q = out.pose.pose.position, out.pose.pose.orientation
    p.x, p.y, p.z = (float(v) for v in position)
    q.x, q.y, q.z, q.w = matrix_to_quat(rotation)
    v, w = out.twist.twist.linear, out.twist.twist.angular
    v.x, v.y, v.z = (float(x) for x in linear_body)
    w.x, w.y, w.z = (float(x) for x in angular_body)
    if position_variance is not None:
        covariance = [0.]*36
        covariance[0], covariance[7], covariance[14] = (float(x) for x in position_variance)
        out.pose.covariance = covariance
    return out


def transform_message(parent, child, rotation_xyzw, translation, stamp):
    out = TransformStamped()
    out.header.stamp, out.header.frame_id, out.child_frame_id = stamp, parent, child
    t, q = out.transform.translation, out.transform.rotation
    t.x, t.y, t.z = (float(v) for v in translation)
    q.x, q.y, q.z, q.w = (float(v) for v in rotation_xyzw)
    return out


class LioAdapter(Node):
    def __init__(self):
        super().__init__('track_fly_lio')
        defaults = dict(
            enabled=False, mode='shadow', mounts_file='',
            status_topic='/track_fly/lio/fast_lio/status', imu_topic='/livox/imu',
            reference_odometry_topic='/track_fly/vehicle/odometry',
            reference_status_topic='/track_fly/vehicle/status',
            # shadow: 'reference' waits for the autopilot's pose, 'fixed' never uses it, 'auto' uses it
            # when one arrives within anchor_wait_s of the first LIO answer and the fixed pose otherwise.
            anchor='auto', anchor_wait_s=3., anchor_after_scans=10,
            initial_xyz=[0., 0., 0.], initial_yaw_deg=0.,
            # The frame's "up" follows the filter's gravity estimate at most this fast (0 freezes it at
            # the anchor): the estimate improves by about half a degree once the vehicle moves.
            relevel_rate_deg_s=.2,
            output_rate_hz=50., status_rate_hz=5., publish_tf=True,
            max_age_s=.5, min_rate_hz=5., min_effective_points=50, min_constraint_points=3.)
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        if self.get_parameter('enabled').value is not True:
            self.get_logger().info('LIO adapter disabled; no interfaces created')
            return
        p = {name: self.get_parameter(name).value for name in defaults}
        if p['mode'] not in ('shadow', 'primary') or p['anchor'] not in ('auto', 'reference', 'fixed'):
            raise ValueError('mode must be shadow or primary and anchor auto, reference or fixed')
        initial = [float(v) for v in p['initial_xyz']]
        if len(initial) != 3 or not all(math.isfinite(v) for v in initial + [float(p['initial_yaw_deg'])]):
            raise ValueError('initial_xyz must be three finite metres and initial_yaw_deg finite')
        if not 0 <= float(p['relevel_rate_deg_s']) <= 5:
            raise ValueError('relevel_rate_deg_s must be within 0..5 degrees per second')
        if not 0 <= p['output_rate_hz'] <= 200 or not .5 <= p['status_rate_hz'] <= 50 or \
                type(p['anchor_after_scans']) is not int or p['anchor_after_scans'] < 1 or not p['mounts_file']:
            raise ValueError('output_rate_hz within 0..200, status_rate_hz within 0.5..50, anchor_after_scans '
                             '>= 1 and a mounts_file are required')
        self.p = p
        self.primary = p['mode'] == 'primary'
        self.use_reference = not self.primary and p['anchor'] != 'fixed'
        self.initial_position, self.initial_yaw = np.asarray(initial), math.radians(float(p['initial_yaw_deg']))
        import yaml
        with open(p['mounts_file']) as stream:
            self.mounts = load_mounts(yaml.safe_load(stream))
        self.frame = LioFrame(base_from_imu(self.mounts['lidar'].base_from_sensor))
        self.clock = SensorClock()
        self.propagator = LioPropagator(max_age_ns=int(float(p['max_age_s'])*1e9))
        self.health = LioHealth(HealthConfig(max_age_s=float(p['max_age_s']), min_rate_hz=float(p['min_rate_hz']),
                                             min_effective_points=int(p['min_effective_points']),
                                             min_constraint_points=float(p['min_constraint_points'])))
        self.comparison = ReferenceComparison()
        self.reference = PoseBuffer(capacity=400)
        self._reference_healthy = None
        self._reference_resets = None
        self._reference_seen = False
        self._first_state_ns = None          # host arrival of the first FAST-LIO answer (anchor timing)
        self._scans_seen = 0
        self._last_diag = None
        self._last_state_stamp = None
        self._answer_delay_s = None          # how long after a scan's end its answer arrives (smoothed)
        self._relevel_rate = math.radians(float(p['relevel_rate_deg_s']))
        self._level_remaining = None
        self._last_output_ns = None
        self._last_pose = None               # (rotation, position, speed) of base_link, newest output
        self._imu_count = 0
        self._outputs = 0
        self._output_rate = None
        self._resets = 0                     # FAST-LIO restarts seen (the LIO frame was re-anchored)
        self._last_reset = None
        self._reference_reanchors = 0
        self._last_reference_jump = None
        self._notes = {}
        every = 0 if p['output_rate_hz'] <= 0 else max(1, round(200./float(p['output_rate_hz'])))
        self._decimate = every               # publish every n-th IMU sample; 0 = once per FAST-LIO answer

        self.odom_pub = self.create_publisher(Odometry, '/track_fly/lio/odometry', qos_profile_sensor_data)
        self.status_pub = self.create_publisher(String, '/track_fly/lio/status', 5)
        self.vehicle_odom_pub = self.vehicle_status_pub = self.tf = None
        if self.primary:
            # LIO is the vehicle pose: the topics and TF the ArduPilot adapter would publish.
            self.vehicle_odom_pub = self.create_publisher(Odometry, '/track_fly/vehicle/odometry',
                                                          qos_profile_sensor_data)
            self.vehicle_status_pub = self.create_publisher(String, '/track_fly/vehicle/status', 5)
            if p['publish_tf'] is True:
                self.tf = TransformBroadcaster(self)
            self.static_tf = StaticTransformBroadcaster(self)
            now = self.get_clock().now().to_msg()
            self.static_tf.sendTransform([
                transform_message(BODY_FRAME, mount.frame, mount.base_from_sensor.rotation,
                                  mount.base_from_sensor.translation, now) for mount in self.mounts.values()])
        reliable = QoSProfile(reliability=ReliabilityPolicy.RELIABLE, history=HistoryPolicy.KEEP_LAST, depth=20)
        imu_qos = QoSProfile(reliability=ReliabilityPolicy.BEST_EFFORT, history=HistoryPolicy.KEEP_LAST, depth=100)
        self.create_subscription(String, p['status_topic'], self.on_lio, reliable)
        self.create_subscription(Imu, p['imu_topic'], self.on_imu, imu_qos)
        if self.use_reference:
            self.create_subscription(Odometry, p['reference_odometry_topic'], self.on_reference,
                                     qos_profile_sensor_data)
            self.create_subscription(String, p['reference_status_topic'], self.on_reference_status, 5)
        self.create_timer(1./float(p['status_rate_hz']), self.on_status)
        self.get_logger().info(f"LIO adapter ({p['mode']}): FAST-LIO status on {p['status_topic']}, IMU on "
                               f"{p['imu_topic']}; keep the vehicle still while FAST-LIO starts")

    # ---- inputs -----------------------------------------------------------------------------------
    def _now(self):
        return self.get_clock().now().nanoseconds

    def _note(self, key, text):
        if self._notes.get(key) != text:
            self._notes[key] = text
            if text:
                self.get_logger().warning(text)

    def on_reference(self, msg):
        if msg.header.frame_id != WORLD_FRAME or msg.child_frame_id != BODY_FRAME:
            return
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        try:
            self.reference.add(stamp_ns(msg.header.stamp), RigidTransform((p.x, p.y, p.z), (q.x, q.y, q.z, q.w)))
            self._reference_seen = True
        except ValueError:
            pass

    def on_reference_status(self, msg):
        try:
            data = json.loads(msg.data)
            odometry = data.get('odometry') or {}
            healthy, resets = odometry.get('healthy') is True, odometry.get('reset_count')
        except (ValueError, AttributeError):
            return
        self._reference_healthy = healthy
        if type(resets) is int:
            if self._reference_resets is not None and resets != self._reference_resets and self.frame.anchored \
                    and self.frame.anchor_info.source == 'reference':
                # The autopilot's frame jumped (an estimator reset). The LIO did not: what the comparison
                # showed just before is the size of that jump. Anchor again so that the comparison keeps
                # measuring how the two estimators part, not a constant offset.
                self._last_reference_jump = None if self.comparison.last is None else dict(self.comparison.last)
                self._reference_reanchors += 1
                self.reference.clear()
                self.comparison.clear()
                self.frame.clear()
                self._last_output_ns = None
                # Two more scans, so that poses of the new autopilot frame have arrived; the wait for
                # the reference starts over with the next FAST-LIO answer.
                self._scans_seen = max(0, int(self.p['anchor_after_scans']) - 2)
                self._first_state_ns = None
                self.get_logger().warning('autopilot estimator reset: the LIO comparison frame is anchored again')
            self._reference_resets = resets

    def on_imu(self, msg):
        arrival = self._now()
        stamp = stamp_ns(msg.header.stamp)
        w = msg.angular_velocity
        gyro = (w.x, w.y, w.z)
        if stamp <= 0 or not all(math.isfinite(v) for v in gyro):
            return self._note('imu', 'LiDAR IMU sample rejected (invalid stamp or values)')
        try:
            self.clock.observe(stamp, arrival)
            if not self.propagator.add_imu(stamp, gyro):
                return
        except ValueError as exc:
            return self._note('imu', f'LiDAR IMU sample rejected: {exc}')
        self._imu_count += 1
        if self._decimate and self._imu_count % self._decimate == 0:
            self._publish_propagated()

    def on_lio(self, msg):
        arrival = self._now()
        data = parse_fast_lio_status(msg.data)
        if data is None:
            return self._note('lio', 'FAST-LIO status rejected (not fast_lio.status.v1, or non-finite)')
        try:
            state = state_from_status(data)
        except ValueError as exc:
            return self._note('lio', f'FAST-LIO status rejected: {exc}')
        if self._last_state_stamp is not None and state.stamp_ns <= self._last_state_stamp:
            # Time went backwards: FAST-LIO was restarted, and with it its world frame.
            self._restart(arrival)
        elapsed_s = None if self._last_state_stamp is None else (state.stamp_ns - self._last_state_stamp)*1e-9
        self._last_state_stamp = state.stamp_ns
        if self.clock.source is not None:
            delay = (arrival - self.clock.to_host(state.stamp_ns))*1e-9
            self._answer_delay_s = delay if self._answer_delay_s is None else .9*self._answer_delay_s + .1*delay
        self._last_diag = data
        if self._first_state_ns is None:
            self._first_state_ns = arrival
        self._scans_seen += 1
        try:
            self.propagator.add_state(state)
        except ValueError as exc:
            return self._note('lio', f'FAST-LIO state rejected: {exc}')
        self._note('lio', '')
        if not self.frame.anchored:
            self._try_anchor(state, data, arrival)
        elif elapsed_s is not None and 0 < elapsed_s < 1.:
            # "Up" as the filter knows it now: better than at the anchor once the vehicle has moved.
            self._level_remaining = self.frame.relevel(data['gravity'], max_step_rad=self._relevel_rate*elapsed_s)
        anchored = self.frame.anchored
        was_unconstrained = self.health.unconstrained
        self.health.on_state(arrival, speed_m_s=float(np.linalg.norm(state.velocity)),
                             gravity_tilt_rad=self.frame.gravity_drift_rad(data['gravity']) if anchored else None,
                             diagnostics=data)
        if was_unconstrained and not self.health.unconstrained:
            # The LiDAR has something to hold on to again, but while it had not, the position slid by an
            # unknown amount: for whoever uses this pose, the frame has jumped.
            self._resets += 1
            self._last_reset = {'stamp_ns': arrival, 'kind': 'LiDAR odometry was unconstrained'}
            self.get_logger().warning('LiDAR odometry is constrained again after sliding: announced as a reset')
        if not anchored:
            return
        rotation, position = self.frame.base_pose((state.rotation, state.position))
        if self.frame.anchor_info.source == 'reference' and self.clock.source is not None:
            try:
                ref = self.reference.at(self.clock.to_host(state.stamp_ns), max_extrapolation_ns=60_000_000)
                self.comparison.add(rotation, position, quat_to_matrix(ref.rotation), ref.translation)
            except (LookupError, ValueError):
                pass
        if not self._decimate:
            self._publish(state.stamp_ns, state.rotation, state.position, state, np.zeros(3))

    def _restart(self, arrival):
        self._resets += 1
        self._last_reset = {'stamp_ns': arrival, 'kind': 'LiDAR odometry restarted'}
        self.frame.clear()
        self.propagator.clear()
        self.health.clear()
        self.comparison.clear()
        self._scans_seen = 0
        self._first_state_ns = arrival
        self._last_output_ns = None
        self.get_logger().warning('FAST-LIO restarted: its frame is new, anchoring again')

    def _try_anchor(self, state, data, arrival):
        """Place the LIO frame once FAST-LIO has settled; True when it is placed."""
        if self._scans_seen < int(self.p['anchor_after_scans']) or self.clock.source is None:
            return False
        position, yaw, source = self.initial_position, self.initial_yaw, 'fixed'
        if self.use_reference:
            waited = (arrival - self._first_state_ns)*1e-9
            reference = None
            if self._reference_healthy is not False:
                try:
                    reference = self.reference.at(self.clock.to_host(state.stamp_ns), max_extrapolation_ns=60_000_000)
                except (LookupError, ValueError):
                    reference = None
            if reference is not None:
                position = np.asarray(reference.translation)
                yaw, source = yaw_of(quat_to_matrix(reference.rotation)), 'reference'
            elif self.p['anchor'] == 'reference' or waited < float(self.p['anchor_wait_s']):
                return False                 # keep waiting for the autopilot's pose
        if self.primary and self._last_pose is not None:
            # A restart in flight: continue from where the vehicle was last known to be. The pose in
            # between is unknown, which is why the restart was announced as a reset.
            position, yaw = self._last_pose[1], yaw_of(self._last_pose[0])
        try:
            anchor = self.frame.anchor((state.rotation, state.position), data['gravity'], position=position,
                                       yaw_rad=float(yaw), stamp_ns=arrival, source=source)
        except ValueError as exc:
            self._note('anchor', f'LIO frame not anchored: {exc}')
            return False
        self._note('anchor', '')
        self.get_logger().info(
            f'LIO frame anchored ({source}): base_link at ({anchor.position[0]:.2f}, {anchor.position[1]:.2f}, '
            f'{anchor.position[2]:.2f}) m, heading {math.degrees(anchor.yaw_rad):.1f} deg, roll '
            f'{math.degrees(anchor.roll_rad):.2f} deg, pitch {math.degrees(anchor.pitch_rad):.2f} deg, '
            f'gravity {anchor.gravity_m_s2:.3f} m/s^2')
        return True

    # ---- outputs ----------------------------------------------------------------------------------
    def _publish_propagated(self):
        if not self.frame.anchored:
            return
        result = self.propagator.propagate()
        if result is None:
            return
        stamp, rotation, position, gyro = result
        self._publish(stamp, rotation, position, self.propagator.state, gyro)

    def _publish(self, sensor_stamp_ns, r_li, p_li, state, gyro):
        host_ns = self.clock.to_host(sensor_stamp_ns)
        if self._last_output_ns is not None and host_ns <= self._last_output_ns:
            return
        rotation, position = self.frame.base_pose((r_li, p_li))
        r_wi, _ = self.frame.imu_pose((r_li, p_li))
        velocity_world = self.frame.world_vector(state.velocity)
        linear, angular = self.frame.base_twist(r_wi, velocity_world, gyro)
        variance = (self._last_diag or {}).get('position_variance')
        stamp = ns_to_stamp(host_ns)
        message = odometry_message(stamp, rotation, position, linear, angular, variance)
        self.odom_pub.publish(message)
        if self.primary and self.health.report(self._now())['healthy']:
            self.vehicle_odom_pub.publish(message)
            if self.tf is not None:
                self.tf.sendTransform(transform_message(WORLD_FRAME, BODY_FRAME, matrix_to_quat(rotation),
                                                        position, stamp))
        if self._last_output_ns is not None:
            rate = 1e9/(host_ns - self._last_output_ns)
            self._output_rate = rate if self._output_rate is None else .9*self._output_rate + .1*rate
        self._last_output_ns = host_ns
        self._last_pose = (rotation, position, float(np.linalg.norm(linear)))
        self._outputs += 1

    def on_status(self):
        now = self._now()
        report = self.health.report(now)
        reasons, notes = list(report['reasons']), list(report['notes'])
        anchor = self.frame.anchor_info
        if report['fresh'] and anchor is None:
            if self.use_reference and not self._reference_seen:
                reasons.append('LiDAR odometry is waiting for the autopilot pose to anchor its frame')
            else:
                reasons.append('LiDAR odometry is settling (frame not anchored yet)')
        if self._last_diag is not None and self._imu_count == 0:
            reasons.append('no LiDAR IMU samples received')
        if anchor is not None and anchor.source == 'fixed' and self.use_reference:
            notes.append('no autopilot pose at start: the LIO frame is anchored at the configured start pose, '
                         'so there is nothing to compare it with')
        healthy = report['healthy'] and anchor is not None and not reasons
        diag = self._last_diag or {}
        pose = None
        if self._last_pose is not None:
            rotation, position, speed = self._last_pose
            pose = {'position': [float(v) for v in position], 'yaw_rad': yaw_of(rotation),
                    'tilt_rad': tilt_of(rotation), 'speed_m_s': speed}
        status = {
            'schema': STATUS_SCHEMA, 'stamp_ns': now, 'mode': self.p['mode'], 'ok': healthy, 'healthy': healthy,
            'reasons': reasons, 'notes': notes,
            'fast_lio': {'rate_hz': report['rate_hz'], 'age_s': report['age_s'], 'scans': report['scans'],
                         **{name: diag.get(name) for name in (
                             'effective_points', 'residual_mean', 'scan_points', 'down_points', 'map_points',
                             'returns', 'points_in', 'point_times', 'imu_samples', 'process_ms')},
                         'answer_delay_s': self._answer_delay_s,
                         'constraint_points': report['constraint_points'],
                         'unconstrained_scans': report['unconstrained_scans'],
                         # How far the filter's "up" has moved since the anchor, how much of that the
                         # frame has followed, and what is still to go.
                         'gravity_drift_rad': (self.frame.gravity_drift_rad(diag['gravity'])
                                               if anchor is not None and 'gravity' in diag else None),
                         'levelling_correction_rad': (self.frame.levelling_correction_rad
                                                      if anchor is not None else None),
                         'levelling_remaining_rad': (self.frame.gravity_tilt_rad(diag['gravity'])
                                                     if anchor is not None and 'gravity' in diag else None),
                         'position_sigma_m': ([math.sqrt(max(0., float(v))) for v in diag['position_variance']]
                                              if isinstance(diag.get('position_variance'), list) else None)},
            'output': {'rate_hz': self._output_rate, 'count': self._outputs,
                       'propagated': bool(self._decimate), 'imu_gaps': self.propagator.gaps},
            'clock': {'source': self.clock.source,
                      'offset_s': None if self.clock.offset_ns is None else self.clock.offset_ns*1e-9},
            'anchor': None if anchor is None else {
                'source': anchor.source, 'position': list(anchor.position), 'yaw_rad': anchor.yaw_rad,
                'roll_rad': anchor.roll_rad, 'pitch_rad': anchor.pitch_rad, 'gravity_m_s2': anchor.gravity_m_s2,
                'age_s': (now - anchor.stamp_ns)*1e-9},
            'pose': pose,
            'reference': self.comparison.report() if anchor is not None and anchor.source == 'reference' else None,
            'reference_reanchors': self._reference_reanchors, 'last_reference_jump': self._last_reference_jump,
            'restarts': self._resets,
        }
        out = String()
        out.data = json.dumps(status)
        self.status_pub.publish(out)
        if self.primary:
            vehicle = String()
            vehicle.data = json.dumps({
                'schema': 'track_fly.vehicle_status.v1', 'source': 'lio', 'stamp_ns': now,
                'ok': healthy, 'reasons': reasons,
                'link': {'connected': False, 'heartbeat_age_s': None},
                'armed': None, 'guided': None, 'mode': 'LIO', 'system_status': None, 'battery': None, 'gps': None,
                'odometry': {'fresh': report['fresh'], 'healthy': healthy, 'age_s': report['age_s'],
                             'rate_hz': self._output_rate, 'reset_count': self._resets,
                             'last_reset': self._last_reset,
                             'position': pose['position'] if pose else None,
                             'speed_m_s': pose['speed_m_s'] if pose else None,
                             'tilt_rad': pose['tilt_rad'] if pose else None},
                'rejected': 0, 'last_rejection': None})
            self.vehicle_status_pub.publish(vehicle)


def main(args=None):
    from .ros_runtime import run_node
    run_node(LioAdapter, args=args)
