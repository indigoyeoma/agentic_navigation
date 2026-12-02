#!/usr/bin/env python3
"""Record the simulation perception topics; optionally select one candidate once."""
import argparse
from collections import Counter
from dataclasses import asdict
import json
import math
import os
import signal
from pathlib import Path
import time

import cv2
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.parameter import Parameter
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from geometry_msgs.msg import PoseStamped, Twist
from nav_msgs.msg import Odometry
from std_msgs.msg import String, UInt64MultiArray
from vision_msgs.msg import Detection2DArray


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--duration', type=float, default=30., help='wall-clock recording duration')
    parser.add_argument('--select-index', type=int, default=0, help='explicit simulated operator selection in first eligible batch')
    parser.add_argument('--no-select', action='store_true', help='select nobody (goal_source external runs)')
    parser.add_argument('--measurements-topic', default='/track_fly/mono/measurements',
                        help='source of person measurements for recording and selection')
    args = parser.parse_args()
    if args.no_select:
        args.select_index = None
    if args.output.exists() or not 0 < args.duration <= 600 or (args.select_index is not None and args.select_index < 0):
        parser.error('use a new output and bounded duration/nonnegative selection')
    if not args.measurements_topic.startswith('/'):
        parser.error('measurements-topic must be an absolute ROS topic')
    if os.environ.get('ROS_DOMAIN_ID', '0') in ('0', '55'):
        parser.error('configure a private simulation ROS_DOMAIN_ID')
    rclpy.init()
    stop_requested = False

    def request_stop(signum, frame):
        nonlocal stop_requested
        stop_requested = True

    # Preserve the captured trace and close video containers when an experiment
    # is stopped early, instead of losing its in-memory evidence on SIGINT.
    for signum in (signal.SIGINT, signal.SIGTERM, signal.SIGUSR1):
        signal.signal(signum, request_stop)
    node = Node('track_fly_gazebo_recorder', parameter_overrides=[Parameter('use_sim_time', value=True)])
    bridge = CvBridge()
    pub = node.create_publisher(String, '/track_fly/select', 1)
    records = {'measurements': [], 'targets': [], 'detections': [], 'images': [], 'overview_images': [],
               'odometry_ground_truth': [], 'actor_pose_evaluation': [], 'actuator_commands': [], 
               'super_commands': [], 'super_commits': [], 'super_goals': [], 'super_polynomials': [],
               'shadow_status': [], 'goal_messages': [], 'agentic_setpoints': [],
               'selection': None, 'unconfirmed_selections': []}
    counts = Counter()
    image_path = args.output.with_suffix('.jpg')
    if image_path.exists():
        parser.error('snapshot image path already exists')
    start = time.monotonic()
    writers = {}
    event_stream = args.output.with_suffix('.events.jsonl').open('x')
    last_target_status = [None]

    def event(kind, data):
        event_stream.write(json.dumps({'kind': kind, 'data': data}, allow_nan=False) + '\n')
        event_stream.flush()

    def write_video(key, array, fps):
        if key not in writers:
            path = args.output.with_name(args.output.stem + '_' + key + '.mp4')
            if path.exists():
                raise ValueError('video path already exists')
            writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*'mp4v'), fps,
                                    (array.shape[1], array.shape[0]))
            if not writer.isOpened():
                raise RuntimeError('video writer could not open')
            writers[key] = writer
        writers[key].write(array)

    previous_choice = [None]
    # The tracker accepts a selection only for the batch it holds as its
    # latest; a click that arrives before it has seen that batch (start-up,
    # discovery) is rejected. Like an operator who sees nothing selected,
    # click again, but only until the tracker has reported a target once.
    selection_confirmed = [False]
    retry_after_ns = 1_000_000_000

    def measurements(msg):
        value = json.loads(msg.data)
        records['measurements'].append(value)
        if records['selection'] is None and args.select_index is not None:
            candidates = value['measurements']
            chosen = candidates[args.select_index] if args.select_index < len(candidates) else None
            # Act like a careful operator: select only a confident detection
            # with a usable range (sigma <= 1 m; a box that misses the feet gives
            # a far, very uncertain range) that agrees with the previous frame.
            usable = (chosen is not None and chosen['position'] is not None and chosen['confidence'] >= .6
                      and max(chosen['position_variance'][:2]) <= 1.)
            stable = (usable and previous_choice[0] is not None and
                      math.dist(chosen['position'][:2], previous_choice[0]) <= 1.)
            previous_choice[0] = chosen['position'][:2] if usable else None
            if stable:
                selection = {'schema': 'track_fly.selection.v1', 'stamp_ns': value['stamp_ns'], 'index': args.select_index}
                out = String(); out.data = json.dumps(selection); pub.publish(out)
                records['selection'] = selection
                event('selection', selection)

    def target(msg):
        value = json.loads(msg.data)
        records['targets'].append(value)
        counts[value['target']['status'] if value['target'] else 'unselected'] += 1
        current = value['target']['status'] if value['target'] else 'unselected'
        if records['selection'] is not None and not selection_confirmed[0]:
            if value['target'] is not None:
                selection_confirmed[0] = True
            elif value['stamp_ns'] - records['selection']['stamp_ns'] > retry_after_ns:
                records['unconfirmed_selections'].append(records['selection'])
                event('selection_unconfirmed', records['selection'])
                records['selection'] = None
                previous_choice[0] = None
        if current != last_target_status[0]:
            event('target_status', {'stamp_ns': value['stamp_ns'], 'status': current, 'reason': value['reason']})
            last_target_status[0] = current

    def detections(msg):
        records['detections'].append({'stamp_ns': msg.header.stamp.sec*10**9+msg.header.stamp.nanosec,
            'frame': msg.header.frame_id, 'boxes': [
                {'center_xy': [d.bbox.center.position.x, d.bbox.center.position.y],
                 'size_xy': [d.bbox.size_x, d.bbox.size_y],
                 'scores': [h.hypothesis.score for h in d.results]} for d in msg.detections]})

    def image(msg):
        array = bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        if not image_path.exists():
            cv2.imwrite(str(image_path), array)
        write_video('camera', array, 15.)
        records['images'].append({'stamp_ns': msg.header.stamp.sec*10**9+msg.header.stamp.nanosec,
                                  'frame': msg.header.frame_id, 'width': msg.width, 'height': msg.height})

    def overview(msg):
        array = bridge.imgmsg_to_cv2(msg, desired_encoding='bgr8')
        write_video('overview', array, 10.)
        records['overview_images'].append({'stamp_ns': msg.header.stamp.sec*10**9+msg.header.stamp.nanosec,
                                           'width': msg.width, 'height': msg.height})

    def odometry(msg):
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        v, w = msg.twist.twist.linear, msg.twist.twist.angular
        records['odometry_ground_truth'].append({'stamp_ns': msg.header.stamp.sec*10**9+msg.header.stamp.nanosec,
            'frame': msg.header.frame_id, 'child_frame': msg.child_frame_id,
            'position': [p.x, p.y, p.z], 'rotation_xyzw': [q.x,q.y,q.z,q.w],
            'linear_velocity': [v.x,v.y,v.z], 'angular_velocity': [w.x,w.y,w.z]})

    def actor_pose(msg):
        p, q = msg.pose.position, msg.pose.orientation
        records['actor_pose_evaluation'].append({'stamp_ns': msg.header.stamp.sec*10**9+msg.header.stamp.nanosec,
            'received_ns': node.get_clock().now().nanoseconds, 'frame': msg.header.frame_id,
            'position': [p.x,p.y,p.z], 'rotation_xyzw': [q.x,q.y,q.z,q.w]})

    def velocity(msg):
        records['actuator_commands'].append({'stamp_ns': node.get_clock().now().nanoseconds,
            'linear_flu': [msg.linear.x,msg.linear.y,msg.linear.z], 'yaw_rate': msg.angular.z})

    def shadow_status(msg):
        try:
            value = json.loads(msg.data)
        except ValueError:
            return
        intent, search, loss = value.get('intent') or {}, value.get('search') or {}, value.get('loss') or {}
        records['shadow_status'].append({'stamp_ns': node.get_clock().now().nanoseconds,
            'state': value.get('state'), 'reason': value.get('reason'), 'command': value.get('command'),
            'limits': value.get('limits'), 'gap_m': (value.get('details') or {}).get('gap_m'),
            'sent_to_autopilot': value.get('sent_to_autopilot'),
            'map_ms': (value.get('stats') or {}).get('map_ms'),
            'plan_ms': (value.get('stats') or {}).get('plan_ms'),
            'person_status': (value.get('person') or {}).get('status'),
            'intent_headline': intent.get('headline'), 'wanted': intent.get('wanted'),
            'search_step': search.get('step'), 'search_focus': search.get('focus_source'),
            'loss_cause': loss.get('cause'), 'details': value.get('details'), 'ages_s': value.get('ages_s'),
            'world_velocity': value.get('world_velocity'), 'stats': value.get('stats'),
            'goal': value.get('goal'), 'goal_source': value.get('goal_source'),
            'external_goal': value.get('external_goal'), 'pose': value.get('pose')})

    def goal_message(msg):
        try:
            value = json.loads(msg.data)
        except ValueError:
            return
        records['goal_messages'].append({'received_ns': node.get_clock().now().nanoseconds, 'message': value})

    node.create_subscription(String, '/track_fly/shadow/status', shadow_status, 5)
    node.create_subscription(String, '/track_fly/goal', goal_message, 5)

    def agentic_setpoint(msg):
        # Agentic_Navigation's gated setpoint (its Gazebo check flies the rig on it); nothing publishes it here
        p, q = msg.pose.position, msg.pose.orientation
        records['agentic_setpoints'].append({'received_ns': node.get_clock().now().nanoseconds,
                                             'position': [p.x, p.y, p.z], 'rotation_xyzw': [q.x, q.y, q.z, q.w]})
    node.create_subscription(PoseStamped, '/agentic_nav/setpoint_proposed', agentic_setpoint, 10)
    node.create_subscription(String, args.measurements_topic, measurements, 3)
    node.create_subscription(String, '/track_fly/tracker/target', target, 3)
    node.create_subscription(Detection2DArray, '/track_fly/detector/detections', detections, 3)
    node.create_subscription(Image, '/sim/camera/color/image_raw', image, qos_profile_sensor_data)
    node.create_subscription(Image, '/track_fly/overview/image', overview, qos_profile_sensor_data)
    node.create_subscription(Odometry, '/track_fly/ground_truth/odometry', odometry, qos_profile_sensor_data)
    node.create_subscription(PoseStamped, '/track_fly/evaluation/actor_pose', actor_pose, qos_profile_sensor_data)
    from mars_quadrotor_msgs.msg import PositionCommand, PolynomialTrajectory
    from track_fly.super_polynomial import parse_super_polynomial
    def super_command(msg):
        p = msg.position
        records['super_commands'].append({'stamp_ns': msg.header.stamp.sec*10**9+msg.header.stamp.nanosec,
            'received_ns': node.get_clock().now().nanoseconds, 'position': [p.x,p.y,p.z],
            'frame': msg.header.frame_id, 'yaw': msg.yaw, 'flag': msg.trajectory_flag,
            'trajectory_id': msg.trajectory_id})
    def super_commit(msg):
        row = {'received_ns': node.get_clock().now().nanoseconds, 'data': list(msg.data)}
        records['super_commits'].append(row)
        event('super_commit', row)
    def super_goal(msg):
        p, q = msg.pose.position, msg.pose.orientation
        records['super_goals'].append({'received_ns': node.get_clock().now().nanoseconds,
            'stamp_ns': msg.header.stamp.sec*10**9+msg.header.stamp.nanosec,
            'frame': msg.header.frame_id, 'position': [p.x,p.y,p.z],
            'rotation_xyzw': [q.x,q.y,q.z,q.w]})
    def super_polynomial(msg):
        if not msg.type & msg.POSITION_TRAJ:
            return
        now = node.get_clock().now().nanoseconds
        try:
            curve = parse_super_polynomial(msg, now_ns=now)
            records['super_polynomials'].append({'received_ns': now,
                'trajectory_id': msg.trajectory_id, 'trajectory': asdict(curve)})
        except ValueError:
            counts['rejected_super_polynomial'] += 1
    node.create_subscription(PositionCommand, '/track_fly/super/command', super_command, qos_profile_sensor_data)
    node.create_subscription(UInt64MultiArray, '/track_fly/super/commit', super_commit, qos_profile_sensor_data)
    node.create_subscription(PoseStamped, '/track_fly/super/goal', super_goal, qos_profile_sensor_data)
    node.create_subscription(PolynomialTrajectory, '/track_fly/super/poly', super_polynomial, qos_profile_sensor_data)
    node.create_subscription(Twist, '/track_fly/drone/cmd_vel', velocity, 3)
    try:
        while not stop_requested and time.monotonic()-start < args.duration:
            rclpy.spin_once(node, timeout_sec=.1)
    finally:
        node.destroy_node(); rclpy.try_shutdown()
        for writer in writers.values():
            writer.release()
        event_stream.close()
    summary = {'wall_duration_s': time.monotonic()-start, 'ros_domain_id': os.environ['ROS_DOMAIN_ID'],
        'source': 'actual Gazebo bridged rendered images and running ROS detector/person-observation/tracker',
        'measurements_topic': args.measurements_topic,
        'target_status_counts': dict(counts), 'image_count': len(records['images']),
        'detection_batches': len(records['detections']), 'measurement_batches': len(records['measurements']),
        'overview_frames': len(records['overview_images']), 'video_fps': {'camera': 15., 'overview': 10.},
        'vehicle_displacement_m': (math.dist(records['odometry_ground_truth'][0]['position'],
                                            records['odometry_ground_truth'][-1]['position'])
                                   if records['odometry_ground_truth'] else None),
        'nonzero_velocity_commands': sum(any(abs(v)>1e-8 for v in c['linear_flu']) or abs(c['yaw_rate'])>1e-8
                                         for c in records['actuator_commands']),
        'super_command_samples': len(records['super_commands']), 'actor_pose_samples': len(records['actor_pose_evaluation']),
        'selection': records['selection'],
        'unconfirmed_selection_count': len(records['unconfirmed_selections']), 'snapshot': image_path.name,
        'limitations': ['simulation ground-truth camera pose', 'single rendered actor',
                        'actor pose sampled from renderer; renderer latency unknown',
                        'ideal Gazebo velocity actuator; no flight validation']}
    with args.output.open('x') as stream:
        json.dump({'summary': summary, **records}, stream, indent=2, allow_nan=False)
        stream.write('\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
