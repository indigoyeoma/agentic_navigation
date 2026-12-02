"""Opt-in, read-only ROS target tracker with explicit operator selection.

The selection refers to an index in the latest measurement batch, not to a
detector ID. This node publishes belief only and never commands a vehicle.
"""
from dataclasses import asdict
import json
import math
import time

from rclpy.node import Node
from std_msgs.msg import String

from .belief import BeliefConfig, BeliefTracker
from .depth import DepthConfig
from .lidar_person import LidarPersonConfig, find_person_shapes
from .types import PersonMeasurement, valid_ns

DEPTH_STREAM_MAX_AGE_NS = 500_000_000
# Published when no association state can be reported (clock fault).
ASSOCIATION_UNAVAILABLE = {
    'association_stamp_ns': None, 'association_outcome': 'none',
    'association_held_for_confirmation': False, 'association_consecutive_updates': 0,
    'association_pending_matches': 0, 'association_competitors': 0,
    'association_appearance_distance': None, 'association_anchor_distance': None,
    'association_appearance_limit': None, 'association_innovation_sigma': None,
    'association_gate_radius_m': None, 'association_template_drift': None}
# Evidence other than ranged camera observations; neutral values for a clock fault.
SUPPORT_UNAVAILABLE = {
    'last_visual_stamp_ns': None, 'lidar_last_update_stamp_ns': None, 'lidar_updates': 0,
    'lidar_note': 'none', 'bearing_updates': 0, 'bearing_streak': 0,
    'lidar_person_shapes': [], 'lidar_shape_purpose': None, 'lidar_shape_stamp_ns': None}
LIDAR_SHAPE_MAX_AGE_NS = 500_000_000


def _object(text):
    if not isinstance(text, str) or len(text) > 131072:
        raise ValueError('invalid or oversized JSON message')
    try:
        value = json.loads(text, parse_constant=lambda _: (_ for _ in ()).throw(ValueError('nonfinite JSON')))
    except (ValueError, RecursionError) as exc:
        raise ValueError('invalid JSON message') from exc
    if not isinstance(value, dict):
        raise ValueError('expected JSON object')
    return value


class TrackerController:
    """Testable single-clock protocol around the bounded target filter."""
    def __init__(self, frame='world', *, auto_reacquire_lost=False,
                 lost_search_window_s=8., lost_search_radius_m=3., observation_source='rgbd',
                 belief_options=None, lidar_shape_config=None):
        if (type(lost_search_window_s) not in (int,float) or
                not math.isfinite(lost_search_window_s) or not 0<lost_search_window_s<=120.):
            raise ValueError('invalid selected-person search window')
        if observation_source not in ('rgbd', 'rgb_ground_plane'):
            raise ValueError('invalid configured observation source')
        if belief_options is not None and not isinstance(belief_options, dict):
            raise ValueError('belief options must be a dictionary')
        self.observation_source = observation_source
        self.last_observation_stamp_ns = None
        self.tracker = BeliefTracker(BeliefConfig(frame=frame,auto_reacquire_lost=auto_reacquire_lost,
            lost_search_window_ns=round(lost_search_window_s*1e9),lost_search_radius_m=lost_search_radius_m,
            **(belief_options or {})))
        self.lidar_shape_config = lidar_shape_config or LidarPersonConfig()
        if not isinstance(self.lidar_shape_config, LidarPersonConfig):
            raise ValueError('invalid LiDAR person-shape configuration')
        # (stamp_ns, shapes, centre, radius, purpose) of the latest LiDAR look.
        self.lidar_shapes = None
        self.frame = frame
        self.batch = None
        self.last_stamp_ns = 0
        self.last_batch_depth_stamp_ns = None
        self.last_matched_depth_stamp_ns = None

    def ingest(self, text, now_ns):
        obj = _object(text)
        stamp = obj.get('stamp_ns')
        depth_stamp = obj.get('depth_stamp_ns')
        raw = obj.get('measurements')
        if (obj.get('schema') != 'track_fly.measurements.v1' or
                obj.get('frame') != self.frame or not valid_ns(stamp) or
                not valid_ns(now_ns) or not 0 <= now_ns-stamp <= self.tracker.config.max_measurement_age_ns or
                stamp <= self.last_stamp_ns or not isinstance(raw, list) or len(raw) > 32):
            raise ValueError('invalid, stale or out-of-order measurement batch')
        source = obj.get('observation_source', 'rgbd')
        observation_stamp = obj.get('observation_stamp_ns', stamp if source == 'rgbd' else None)
        if (source != self.observation_source or not valid_ns(observation_stamp) or observation_stamp != stamp or
                (source == 'rgb_ground_plane' and ('depth_stamp_ns' not in obj or depth_stamp is not None))):
            raise ValueError('observation source or RGB source timestamp mismatch')
        if (depth_stamp is not None and
                (not valid_ns(depth_stamp) or depth_stamp > now_ns or
                 abs(depth_stamp-stamp) > DepthConfig().max_sync_ns)):
            raise ValueError('invalid depth pairing timestamp')
        try:
            measurements = tuple(PersonMeasurement(**entry) for entry in raw)
        except (TypeError, ValueError) as exc:
            raise ValueError('invalid person measurement') from exc
        if any(m.frame != self.frame or m.stamp_ns != stamp for m in measurements):
            raise ValueError('batch timestamp or frame mismatch')
        if self.tracker.estimate is not None:
            self.tracker.update(measurements, now_ns, stamp_ns=stamp)
        self.batch = (stamp, measurements)
        self.last_stamp_ns = stamp
        self.last_observation_stamp_ns = observation_stamp
        self.last_batch_depth_stamp_ns = depth_stamp
        if depth_stamp is not None:
            self.last_matched_depth_stamp_ns = max(depth_stamp, self.last_matched_depth_stamp_ns or 0)

    def select(self, text, now_ns):
        obj = _object(text)
        stamp, index = obj.get('stamp_ns'), obj.get('index')
        if (obj.get('schema') != 'track_fly.selection.v1' or
                self.batch is None or not valid_ns(stamp) or stamp != self.batch[0] or
                type(index) is not int or not 0 <= index < len(self.batch[1])):
            raise ValueError('selection must identify an item in the latest batch')
        # Everyone else in the batch the operator chose from is known not to
        # be the selection; the belief remembers them as other people.
        others = tuple(m for i, m in enumerate(self.batch[1]) if i != index)
        return self.tracker.initialize(self.batch[1][index], now_ns, others=others)

    def reframe(self, reset):
        """Move the belief with an autopilot estimator reset (``ardupilot_state.reset_from_status``).

        The latest batch was measured in the old frame, so a selection referring to it
        is refused from now on (the operator clicks again on a new image).
        """
        self.tracker.reframe(reset)
        self.batch = None
        self.lidar_shapes = None
        return True

    def ingest_lidar(self, points_world, sensor_origin, stamp_ns, now_ns, *, floor_z_m=0.):
        """Look for person-sized LiDAR shapes where the person should be.

        During a visual gap (``predicted``) they may hold the position (see
        ``BeliefTracker.update_lidar``); during a lost-person search they are
        only reported, as a hint for where to look. Nothing here changes who
        the person is. Returns the shapes found.
        """
        if not valid_ns(stamp_ns) or not valid_ns(now_ns) or not 0 <= now_ns-stamp_ns <= \
                self.tracker.config.max_measurement_age_ns:
            raise ValueError('stale or future LiDAR cloud')
        estimate = self.tracker.predict(now_ns) if self.tracker.estimate is not None else None
        if estimate is None:
            self.lidar_shapes = None
            return []
        search = self.tracker.search_state(now_ns)
        if estimate.status == 'predicted':
            sigma = math.sqrt(max(estimate.position_variance[:2]))
            center, radius, purpose = estimate.position[:2], min(4., 1. + 3.5*sigma), 'gap'
        elif estimate.status == 'lost' and search['selected_person_search_active']:
            center = search['selected_person_search_center'][:2]
            radius, purpose = search['selected_person_search_radius_m'] + 1., 'search'
        else:
            self.lidar_shapes = None
            return []
        shapes = find_person_shapes(points_world, center_xy=center, radius_m=radius,
                                    sensor_origin=sensor_origin, floor_z_m=floor_z_m,
                                    config=self.lidar_shape_config)
        if purpose == 'gap':
            self.tracker.update_lidar([(shape.x, shape.y) for shape in shapes], now_ns, stamp_ns=stamp_ns)
        self.lidar_shapes = (stamp_ns, shapes, [float(v) for v in center], float(radius), purpose)
        return shapes

    def _lidar_report(self, now_ns):
        item = self.lidar_shapes
        if item is None or not 0 <= now_ns-item[0] <= LIDAR_SHAPE_MAX_AGE_NS:
            return {'lidar_person_shapes': [], 'lidar_shape_purpose': None, 'lidar_shape_stamp_ns': None}
        return {'lidar_person_shapes': [shape.as_dict() for shape in item[1]],
                'lidar_shape_purpose': item[4], 'lidar_shape_stamp_ns': item[0]}

    def snapshot(self, now_ns):
        estimate = self.tracker.predict(now_ns)
        # A prediction may be useful during visual occlusion, but it cannot
        # establish that the perception pipeline is still producing batches.
        # This flag covers batch freshness only, not independent sensor health.
        fresh = bool(self.last_stamp_ns and
                     0 <= now_ns-self.last_stamp_ns <= self.tracker.config.max_measurement_age_ns)
        return {'schema': 'track_fly.target.v1', 'stamp_ns': now_ns,
                'frame': self.frame, 'target': asdict(estimate) if estimate else None,
                'last_measurement_stamp_ns': self.last_stamp_ns or None,
                'measurement_stream_fresh': fresh,
                'observation_source': self.observation_source,
                'last_observation_stamp_ns': self.last_observation_stamp_ns,
                'observation_stream_fresh': bool(self.last_observation_stamp_ns is not None and
                    0 <= now_ns-self.last_observation_stamp_ns <= self.tracker.config.max_measurement_age_ns),
                'last_batch_depth_stamp_ns': self.last_batch_depth_stamp_ns,
                'aligned_depth_matched': bool(fresh and self.last_batch_depth_stamp_ns is not None),
                # Matching establishes timestamped transport only; it does not
                # establish usable depth ranges or physical sensor health.
                'last_matched_depth_stamp_ns': self.last_matched_depth_stamp_ns,
                'depth_stream_fresh': bool(self.last_matched_depth_stamp_ns is not None and
                    0 <= now_ns-self.last_matched_depth_stamp_ns <= DEPTH_STREAM_MAX_AGE_NS),
                **self.tracker.search_state(now_ns),
                # Additional association-quality fields. They describe how the
                # latest batch was matched to the selection; they never
                # authorize motion and do not replace status or track_id.
                **self.tracker.association_state(),
                **self.tracker.support_state(),
                **self._lidar_report(now_ns),
                'reason': self.tracker.reason}


class PersonTrackerNode(Node):
    def __init__(self):
        super().__init__('track_fly_person_tracker')
        self.declare_parameter('enabled', False)
        self.declare_parameter('world_frame', 'world')
        self.declare_parameter('measurements_topic', '')
        self.declare_parameter('selection_topic', '')
        self.declare_parameter('observation_source', 'rgbd')
        self.declare_parameter('auto_reacquire_lost',False)
        self.declare_parameter('lost_search_window_s',8.)
        self.declare_parameter('lost_search_radius_m',3.)
        # Optional belief extensions (see belief.py); the defaults keep them off.
        self.declare_parameter('track_min_confidence', -1.)      # < 0: same as the acquisition minimum
        self.declare_parameter('bearing_updates', False)
        self.declare_parameter('lidar_support_s', 0.)             # 0: no LiDAR position updates
        self.declare_parameter('lost_search_growth_m_s', 0.)
        self.declare_parameter('lost_search_max_radius_m', 5.)
        self.declare_parameter('lost_search_anchor_match', False)
        # Soft lock: see BeliefConfig, "locking on again". 0 = the strict rules.
        self.declare_parameter('reacquire_window_s', 0.)
        self.declare_parameter('position_lock_s', 0.)
        # World-frame LiDAR cloud for person-sized shapes ('' = not used).
        self.declare_parameter('lidar_cloud_topic', '')
        self.declare_parameter('lidar_origin_topic', '/track_fly/lidar/sensor_origin')
        self.declare_parameter('floor_z_m', 0.)
        # Ground height measured by the LiDAR ('' = always floor_z_m).
        self.declare_parameter('ground_topic', '')
        self.declare_parameter('lidar_max_elevation_deg', 7.)
        # Vehicle status ('' = not used): an estimator reset moves the belief with the world frame.
        self.declare_parameter('vehicle_status_topic', '')
        # Publish the estimate as soon as a measurement batch is folded in (event-driven),
        # instead of only on the 10 Hz timer, which then fills gaps only. Off: the earlier behaviour.
        self.declare_parameter('publish_on_measurement', False)
        self._active = self.get_parameter('enabled').value is True
        if not self._active:
            self.get_logger().info('person tracker disabled; no data interfaces created')
            return
        frame = self.get_parameter('world_frame').value
        measurement_topic = self.get_parameter('measurements_topic').value
        selection_topic = self.get_parameter('selection_topic').value
        if not all(isinstance(v, str) and v for v in (frame, measurement_topic, selection_topic)):
            raise ValueError('world frame, measurement and selection topics are required')
        value = lambda name: self.get_parameter(name).value
        minimum = float(value('track_min_confidence'))
        lidar_support = float(value('lidar_support_s'))
        options = {'track_min_confidence': None if minimum < 0 else minimum,
                   'bearing_updates': value('bearing_updates') is True,
                   'lidar_support_max_ns': max(0, round(lidar_support*1e9)),
                   'lost_search_growth_m_s': float(value('lost_search_growth_m_s')),
                   'lost_search_max_radius_m': float(value('lost_search_max_radius_m')),
                   'lost_search_anchor_match': value('lost_search_anchor_match') is True,
                   'reacquire_window_ns': round(float(value('reacquire_window_s'))*1e9),
                   'position_lock_ns': round(float(value('position_lock_s'))*1e9)}
        self.controller = TrackerController(frame,
            auto_reacquire_lost=value('auto_reacquire_lost'),
            lost_search_window_s=value('lost_search_window_s'),
            lost_search_radius_m=value('lost_search_radius_m'),
            observation_source=value('observation_source'), belief_options=options,
            lidar_shape_config=LidarPersonConfig(
                max_elevation_rad=math.radians(float(value('lidar_max_elevation_deg')))))
        self.floor_z = float(value('floor_z_m'))
        self.ground = None                                # (stamp_ns, z) of the latest LiDAR ground height
        if value('ground_topic'):
            self.create_subscription(String, value('ground_topic'), self.on_ground, 5)
        self.pub = self.create_publisher(String, '~/target', 1)
        self.create_subscription(String, measurement_topic, self.on_measurements, 3)
        self.create_subscription(String, selection_topic, self.on_selection, 1)
        cloud_topic = value('lidar_cloud_topic')
        self._origins = {}
        if isinstance(cloud_topic, str) and cloud_topic:
            from geometry_msgs.msg import PointStamped
            from rclpy.qos import qos_profile_sensor_data
            from sensor_msgs.msg import PointCloud2
            self.create_subscription(PointStamped, value('lidar_origin_topic'), self.on_origin,
                                     qos_profile_sensor_data)
            self.create_subscription(PointCloud2, cloud_topic, self.on_cloud, qos_profile_sensor_data)
        self._publish_on_measurement = value('publish_on_measurement') is True
        self._reset_count = None
        status_topic = value('vehicle_status_topic')
        if isinstance(status_topic, str) and status_topic:
            self.create_subscription(String, status_topic, self.on_vehicle_status, 5)
        self._last_publish = None                       # time.monotonic() of the last publication
        self.timer = self.create_timer(0.1, self.on_timer)

    def now_ns(self):
        return self.get_clock().now().nanoseconds

    def on_measurements(self, msg):
        try:
            self.controller.ingest(msg.data, self.now_ns())
        except (ValueError, TypeError) as exc:
            self.get_logger().warning(f'measurement batch rejected: {exc}')
            return
        if getattr(self, '_publish_on_measurement', False):
            self.on_timer(from_measurement=True)

    def on_ground(self, msg):
        from .ground_estimate import parse_ground_message
        z = parse_ground_message(msg.data, self.now_ns())
        if z is not None:
            self.ground = (self.now_ns(), z)

    def floor_at(self, now_ns):
        """The LiDAR ground height while it is fresh (2 s), else the configured floor."""
        ground = getattr(self, 'ground', None)
        if ground is not None and 0 <= now_ns-ground[0] <= 2_000_000_000:
            return ground[1]
        return self.floor_z

    def on_origin(self, msg):
        if msg.header.frame_id != self.controller.frame:
            return
        stamp = msg.header.stamp.sec*1_000_000_000 + msg.header.stamp.nanosec
        self._origins[stamp] = (msg.point.x, msg.point.y, msg.point.z)
        while len(self._origins) > 16:
            self._origins.pop(next(iter(self._origins)))

    def on_cloud(self, msg):
        """Person-sized LiDAR shapes, only while the person is not seen by the camera."""
        try:
            if msg.header.frame_id != self.controller.frame:
                raise ValueError(f'LiDAR cloud frame {msg.header.frame_id!r} is not the world frame')
            estimate = self.controller.tracker.estimate
            if estimate is None or estimate.status not in ('predicted', 'lost'):
                return                                    # nothing to look for: save the work
            stamp = msg.header.stamp.sec*1_000_000_000 + msg.header.stamp.nanosec
            origin = self._origins.get(stamp)
            if origin is None:
                return
            from .livox_cloud import CloudLayout, parse_points
            layout = CloudLayout(int(msg.width), int(msg.height), int(msg.point_step), int(msg.row_step),
                                 bool(msg.is_bigendian),
                                 tuple((f.name, int(f.offset), int(f.datatype), int(f.count)) for f in msg.fields))
            points, _ = parse_points(msg.data, layout)
            now = self.now_ns()
            self.controller.ingest_lidar(points, origin, stamp, now, floor_z_m=self.floor_at(now))
        except (ValueError, TypeError) as exc:
            self.get_logger().warning(f'LiDAR cloud not used for person shapes: {exc}',
                                      throttle_duration_sec=5.)

    def on_vehicle_status(self, msg):
        """An estimator reset moves the world frame: move the belief with it."""
        from .ardupilot_state import reset_from_status
        try:
            status = _object(msg.data)
        except ValueError:
            return
        resets = (status.get('odometry') or {}).get('reset_count')
        if type(resets) is not int:
            return
        previous, self._reset_count = self._reset_count, resets
        if previous is None or resets == previous:
            return
        reset = reset_from_status(status)
        if reset is None:
            self.get_logger().warning('vehicle estimator reset without a recorded frame motion: the person '
                                      'belief stays in the old frame')
            return
        try:
            self.controller.reframe(reset)
        except ValueError as exc:
            self.get_logger().warning(f'estimator reset not applied to the person belief: {exc}')
            return
        self.get_logger().warning(f'vehicle estimator reset ({math.degrees(reset[0]):+.1f} deg, '
                                  f'{math.dist(reset[1][:2], reset[2][:2]):.2f} m): person belief moved with it')

    def on_selection(self, msg):
        try:
            self.controller.select(msg.data, self.now_ns())
        except (ValueError, TypeError) as exc:
            self.get_logger().warning(f'person selection rejected: {exc}')

    def on_timer(self, from_measurement=False):
        last = getattr(self, '_last_publish', None)
        if (not from_measurement and getattr(self, '_publish_on_measurement', False) and
                last is not None and time.monotonic() - last < .095):
            return                                      # a measurement published it already
        now = self.now_ns()
        try:
            value = self.controller.snapshot(now)
        except ValueError as exc:
            # Clock reversal is a fault; never present a stale estimate as fresh.
            value = {'schema': 'track_fly.target.v1', 'stamp_ns': now,
                     'frame': self.controller.frame, 'target': None,
                     'last_measurement_stamp_ns': self.controller.last_stamp_ns or None,
                     'measurement_stream_fresh': False,
                     'observation_source': self.controller.observation_source,
                     'last_observation_stamp_ns': self.controller.last_observation_stamp_ns,
                     'observation_stream_fresh': False,
                     'last_batch_depth_stamp_ns': self.controller.last_batch_depth_stamp_ns,
                     'aligned_depth_matched': False,
                     'last_matched_depth_stamp_ns': self.controller.last_matched_depth_stamp_ns,
                    'depth_stream_fresh': False,
                    'selected_person_search_active':False,
                    'selected_person_search_deadline_ns':None,
                    'selected_person_search_center':None,
                    'selected_person_search_radius_m':None,
                    'selected_person_search_started_ns':None,
                    **ASSOCIATION_UNAVAILABLE,
                    **SUPPORT_UNAVAILABLE,
                    'reason': str(exc)}
        msg = String()
        msg.data = json.dumps(value, allow_nan=False)
        self.pub.publish(msg)
        self._last_publish = time.monotonic()


def main(args=None):
    from .ros_runtime import run_node
    run_node(PersonTrackerNode, args=args)
