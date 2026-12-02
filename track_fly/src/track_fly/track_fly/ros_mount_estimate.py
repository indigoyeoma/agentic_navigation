"""``estimate_mounts``: camera and LiDAR tilt and height from the console's own sensor data.

Stand the vehicle still on flat ground with open ground in view, then either

    ros2 run track_fly estimate_mounts --live          # the console's live topics, 6 s
    ros2 run track_fly estimate_mounts --bag ~/console/data/bags/<recording>

It reads (all optional; whatever is available is used):

* the D435i IMU and depth point cloud: camera pitch/roll from gravity and from
  the ground plane, and the camera's height above the ground;
* the MID-360 cloud and IMU: LiDAR roll/pitch and height;
* the autopilot attitude (MAVROS ``imu/data``) to turn tilt relative to gravity
  into the mount angle relative to ``base_link``; level is assumed without it;
* the console's static TF tree (live, or ``config/console_tf_static.yaml``)
  for the D435i's factory IMU/depth-to-colour extrinsics.

It prints both measurements side by side and, with ``--out``, writes a copy of
the mounts file with the measured angles (and heights, given
``--base-height-m``). It never edits the mounts file in place. Yaw and the
horizontal position are not observable this way and keep their configured
values. The D435i accelerometer has no factory bias calibration; when the two
camera measurements disagree, trust the ground plane.
"""
import argparse
import math
import os
import sys
import time

import numpy as np

from . import console
from .mcap_bag import iter_messages
from .mount_estimate import (G, NotStill, StaticTree, camera_tilt_from_up, combine_planes, fit_ground_plane,
                             gravity_up, tilt_from_up, unit, up_in_base)
from .mounts import rotate

STREAMS = ('camera_imu', 'depth_points', 'lidar', 'lidar_imu', 'attitude')
MAX_FRAMES = 12


# ------------------------------------------------------------------ inputs ----

def _types():
    from sensor_msgs.msg import Imu, PointCloud2
    return {'camera_imu': Imu, 'depth_points': PointCloud2, 'lidar': PointCloud2, 'lidar_imu': Imu,
            'attitude': Imu}


def thin(items, count=MAX_FRAMES):
    """At most ``count`` items spread evenly over the list."""
    if len(items) <= count:
        return list(items)
    return [items[int(i)] for i in np.linspace(0, len(items)-1, count)]


def collect_bag(path, ns=console.CONSOLE_NS):
    """Serialized messages per stream from a console recording."""
    topics = {console.topic(ns, name): name for name in STREAMS}
    collected = {name: [] for name in STREAMS}
    for message in iter_messages(path, topics=topics):
        collected[topics[message.topic]].append(message.data)
    for name in ('depth_points', 'lidar'):
        collected[name] = thin(collected[name])
    return collected


def collect_live(ns=console.CONSOLE_NS, duration_s=6.):
    """Serialized messages per stream and the static TF tree from the live console."""
    import rclpy
    from rclpy.qos import qos_profile_sensor_data
    from tf2_msgs.msg import TFMessage

    from .ros_console_link import TF_STATIC_QOS
    collected = {name: [] for name in STREAMS}
    transforms = {}
    last_frame = {}
    rclpy.init(args=None)
    node = rclpy.create_node('track_fly_estimate_mounts')
    try:
        types = _types()

        def keep(name, data):
            if name in ('depth_points', 'lidar'):          # big clouds: one every 0.4 s is plenty
                now = time.monotonic()
                if now-last_frame.get(name, 0.) < .4:
                    return
                last_frame[name] = now
            collected[name].append(data)

        for name in STREAMS:
            node.create_subscription(types[name], console.topic(ns, name),
                                     lambda data, name=name: keep(name, data), qos_profile_sensor_data, raw=True)

        def on_tf(msg):
            for item in msg.transforms:
                t, q = item.transform.translation, item.transform.rotation
                transforms[item.child_frame_id] = (item.header.frame_id, (t.x, t.y, t.z), (q.x, q.y, q.z, q.w))
        node.create_subscription(TFMessage, console.topic(ns, 'tf_static'), on_tf, TF_STATIC_QOS)
        deadline = time.monotonic() + duration_s
        while time.monotonic() < deadline:
            rclpy.spin_once(node, timeout_sec=.1)
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
    return collected, [(parent, child, t, q) for child, (parent, t, q) in transforms.items()]


# ---------------------------------------------------------------- analysis ----

def _imu_arrays(raw_messages):
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import Imu
    accel, gyro, frame, orientation = [], [], None, []
    for data in raw_messages:
        msg = deserialize_message(data, Imu)
        a, w, q = msg.linear_acceleration, msg.angular_velocity, msg.orientation
        accel.append((a.x, a.y, a.z))
        gyro.append((w.x, w.y, w.z))
        orientation.append((q.x, q.y, q.z, q.w))
        frame = msg.header.frame_id
    return np.array(accel), np.array(gyro), frame, np.array(orientation)


def _clouds(raw_messages):
    from rclpy.serialization import deserialize_message
    from sensor_msgs.msg import PointCloud2

    from dataclasses import replace

    from .livox_cloud import parse_points
    from .ros_livox import cloud_layout
    for data in raw_messages:
        msg = deserialize_message(data, PointCloud2)
        layout = cloud_layout(msg)
        if layout.height == 1 and len(msg.data) == layout.width*layout.point_step != layout.row_step:
            # realsense2_camera's dense cloud keeps row_step of the full depth frame
            # (640x480 points) although it sends only the valid points in one row.
            layout = replace(layout, row_step=layout.width*layout.point_step)
        xyz, _ = parse_points(bytes(msg.data), layout, max_points=2_000_000)
        yield msg.header.frame_id, xyz


def best_ground_plane(xyz, hints, **options):
    """Ground fit for the most supported of several up hints (upright and inverted mounts)."""
    best, error = None, 'no frames'
    for hint in hints:
        try:
            plane = fit_ground_plane(xyz, up_hint=hint, **options)
        except ValueError as exc:
            error = str(exc)
            continue
        if best is None or plane.inliers > best.inliers:
            best = plane
    if best is None:
        raise ValueError(error)
    return best


def _rotation(tree, target, source):
    if target == source:
        return (0., 0., 0., 1.)
    return tree.lookup(target, source)[1]


def vehicle_up(collected, assume_level):
    """Up in base_link from the autopilot attitude, or level."""
    if not assume_level and collected.get('attitude'):
        _, _, _, orientation = _imu_arrays(collected['attitude'])
        orientation = orientation[np.isfinite(orientation).all(axis=1)]
        orientation = orientation[np.linalg.norm(orientation, axis=1) > .5]
        if len(orientation):
            ups = np.array([up_in_base(tuple(q)) for q in orientation])
            return unit(ups.mean(axis=0)), f'autopilot attitude ({len(orientation)} samples)'
    return np.array([0., 0., 1.]), 'level (assumed)'


def _angles(pitch, roll):
    return {'pitch_deg': math.degrees(pitch), 'roll_deg': math.degrees(roll)}


def analyse(collected, tree, mounts, *, assume_level=False):
    """Every tilt/height measurement available in ``collected``; see the module docstring."""
    up_base, attitude_source = vehicle_up(collected, assume_level)
    camera_yaw = math.radians(float(mounts['camera'].get('yaw_deg', 0.)))
    lidar_yaw = math.radians(float(mounts['lidar'].get('yaw_deg', 0.)))
    color = console.CAMERA_FRAME
    result = {'vehicle_up': [float(v) for v in up_base], 'vehicle_attitude': attitude_source,
              'camera': {}, 'lidar': {}, 'notes': []}

    # ---- camera: IMU gravity ----------------------------------------------------------
    up_color_imu = None
    if collected.get('camera_imu'):
        accel, gyro, frame, _ = _imu_arrays(collected['camera_imu'])
        try:
            reading = gravity_up(accel, gyro)
            up_color_imu = rotate(_rotation(tree, color, frame), reading.up)
            pitch, roll = camera_tilt_from_up(up_color_imu, up_base, camera_yaw)
            result['camera']['imu'] = {**_angles(pitch, roll), 'samples': reading.samples,
                                       'spread_deg': reading.spread_deg,
                                       'magnitude': reading.magnitude, 'frame': frame}
            if abs(reading.magnitude-G) > .3:
                result['notes'].append(f'D435i accelerometer reads {reading.magnitude:.2f} m/s^2 at rest '
                                       '(bias: the ground plane is the better camera reference)')
        except NotStill as exc:
            result['camera']['imu'] = {'error': str(exc)}
        except LookupError as exc:
            result['camera']['imu'] = {'error': f'no IMU-to-colour extrinsics: {exc}'}
    # ---- camera: depth ground plane ---------------------------------------------------------
    if collected.get('depth_points'):
        planes, frame, last_error = [], None, 'no frames'
        for frame, xyz in _clouds(collected['depth_points']):
            # Up is -y in an optical frame for an upright camera; without an IMU an
            # upside-down camera is tried as well.
            hints = ([rotate(_rotation(tree, frame, color), tuple(up_color_imu))] if up_color_imu is not None
                     else [(0., -1., 0.), (0., 1., 0.)])
            try:
                planes.append(best_ground_plane(xyz, hints, max_range_m=8.))
            except (ValueError, LookupError) as exc:
                last_error = str(exc)
        if planes:
            plane = combine_planes(planes)
            try:
                to_color = _rotation(tree, color, frame)
                normal = rotate(to_color, plane['normal'])
                color_origin = tree.lookup(frame, color)[0] if frame != color else (0., 0., 0.)
                height = float(np.dot(plane['normal'], color_origin)) + plane['height_m']
                pitch, roll = camera_tilt_from_up(normal, up_base, camera_yaw)
                result['camera']['ground'] = {**_angles(pitch, roll), 'height_m': height, **{
                    k: plane[k] for k in ('frames', 'tilt_spread_deg', 'height_spread_m', 'rms_m')}}
            except LookupError as exc:
                result['camera']['ground'] = {'error': f'no depth-to-colour extrinsics: {exc}'}
        else:
            result['camera']['ground'] = {'error': last_error}
    # ---- LiDAR ---------------------------------------------------------------------------------
    up_lidar_imu = None
    if collected.get('lidar_imu'):
        accel, gyro, frame, _ = _imu_arrays(collected['lidar_imu'])
        try:
            reading = gravity_up(accel, gyro)
            up_lidar_imu = rotate(_rotation(tree, console.LIDAR_FRAME, frame or console.LIDAR_FRAME), reading.up)
            pitch, roll = tilt_from_up(up_lidar_imu, up_base, lidar_yaw)
            result['lidar']['imu'] = {**_angles(pitch, roll), 'samples': reading.samples,
                                      'spread_deg': reading.spread_deg, 'frame': frame}
        except (NotStill, LookupError) as exc:
            result['lidar']['imu'] = {'error': str(exc)}
    if collected.get('lidar'):
        planes, last_error = [], 'no frames'
        for frame, xyz in _clouds(collected['lidar']):
            # MID-360s are often mounted upside down under a drone; without the
            # LiDAR's IMU both orientations are tried and the better supported wins.
            hints = [tuple(up_lidar_imu)] if up_lidar_imu is not None else [(0., 0., 1.), (0., 0., -1.)]
            try:
                planes.append(best_ground_plane(xyz, hints, max_range_m=15., inlier_m=.04))
            except ValueError as exc:
                last_error = str(exc)
        if planes:
            plane = combine_planes(planes)
            pitch, roll = tilt_from_up(plane['normal'], up_base, lidar_yaw)
            result['lidar']['ground'] = {**_angles(pitch, roll), 'height_m': plane['height_m'], **{
                k: plane[k] for k in ('frames', 'tilt_spread_deg', 'height_spread_m', 'rms_m')}}
            if abs(math.degrees(roll)) > 90. and abs(float(mounts['lidar'].get('roll_deg', 0.))) <= 90.:
                result['notes'].append(
                    f'lidar: the MID-360 is upside down (roll {math.degrees(roll):+.1f} deg). '
                    f"vehicle_mounts.yaml has roll {float(mounts['lidar'].get('roll_deg', 0.)):+.1f} deg; "
                    'an inverted LiDAR declared upright puts the ground above the sensor in the obstacle map')
        else:
            result['lidar']['ground'] = {'error': last_error}
    # ---- choose -------------------------------------------------------------------------------
    for sensor in ('camera', 'lidar'):
        found = result[sensor]
        best = next((found[k] for k in ('ground', 'imu') if 'pitch_deg' in found.get(k, {})), None)
        result[sensor]['recommended'] = best
        if 'pitch_deg' in found.get('ground', {}) and 'pitch_deg' in found.get('imu', {}):
            gap = max(abs(found['ground'][k]-found['imu'][k]) for k in ('pitch_deg', 'roll_deg'))
            if gap > 1.5:
                result['notes'].append(f'{sensor}: ground plane and IMU differ by {gap:.1f} deg '
                                       '(sloped ground, or IMU bias); the ground plane is used')
    return result


def suggested_mounts(mounts, result, base_height_m=None):
    """A copy of the mounts mapping with the recommended angles (and heights)."""
    import copy
    out = copy.deepcopy(mounts)
    camera, lidar = result['camera'].get('recommended'), result['lidar'].get('recommended')
    if camera:
        out['camera']['pitch_down_deg'] = round(camera['pitch_deg'], 2)
        out['camera']['roll_deg'] = round(camera['roll_deg'], 2)
        if base_height_m is not None and 'height_m' in camera:
            out['camera']['translation_m'][2] = round(camera['height_m']-base_height_m, 3)
    if lidar:
        out['lidar']['pitch_deg'] = round(lidar['pitch_deg'], 2)
        out['lidar']['roll_deg'] = round(lidar['roll_deg'], 2)
        if base_height_m is not None and 'height_m' in lidar:
            out['lidar']['translation_m'][2] = round(lidar['height_m']-base_height_m, 3)
    return out


def format_result(result, mounts):
    def line(label, item, kind):
        if not item:
            return f'  {label:<20} not available'
        if 'error' in item:
            return f'  {label:<20} not measured: {item["error"]}'
        text = (f"  {label:<20} {kind} {item['pitch_deg']:+6.2f} deg, roll {item['roll_deg']:+6.2f} deg")
        if 'height_m' in item:
            text += f", {item['height_m']:.3f} m above the ground"
        if 'frames' in item:
            text += f" ({item['frames']} frames, tilt spread {item['tilt_spread_deg']:.2f} deg, rms {item['rms_m']*1e3:.0f} mm)"
        elif 'samples' in item:
            text += f" ({item['samples']} samples, spread {item['spread_deg']:.2f} deg)"
        return text
    camera, lidar = mounts['camera'], mounts['lidar']
    lines = [f"Vehicle attitude: {result['vehicle_attitude']}",
             'Camera (D435i colour optical frame), pitch positive = looking down:',
             line('depth ground plane', result['camera'].get('ground'), 'pitch down'),
             line('IMU gravity', result['camera'].get('imu'), 'pitch down'),
             f"  {'configured':<20} pitch down {float(camera.get('pitch_down_deg', 0.)):+6.2f} deg, "
             f"roll {float(camera.get('roll_deg', 0.)):+6.2f} deg",
             'LiDAR (MID-360, livox_frame), pitch positive = nose down:',
             line('ground plane', result['lidar'].get('ground'), 'pitch'),
             line('IMU gravity', result['lidar'].get('imu'), 'pitch'),
             f"  {'configured':<20} pitch {float(lidar.get('pitch_deg', 0.)):+6.2f} deg, "
             f"roll {float(lidar.get('roll_deg', 0.)):+6.2f} deg"]
    lines += [f'Note: {note}' for note in result['notes']]
    return '\n'.join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(prog='estimate_mounts', description=__doc__.split('\n\n')[0])
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--bag', help='console recording (rosbag2 directory or .mcap), read only')
    source.add_argument('--live', action='store_true', help='listen to the live console (default)')
    parser.add_argument('--ns', default=console.CONSOLE_NS, help='console namespace in the data (default /mavros)')
    parser.add_argument('--duration', type=float, default=6., help='seconds to listen in live mode')
    parser.add_argument('--mounts', default='', help='mounts file to start from (default: the installed one)')
    parser.add_argument('--tf-static', default='', help='static TF YAML when the data has none '
                                                         '(default: config/console_tf_static.yaml)')
    parser.add_argument('--assume-level', action='store_true',
                        help='ignore the autopilot attitude and treat the vehicle as level')
    parser.add_argument('--base-height-m', type=float, default=None,
                        help='height of base_link above the ground while standing; also fills the z translations')
    parser.add_argument('--out', default='', help='write the suggested mounts file here (never in place)')
    options = parser.parse_args(argv)
    import yaml

    from .ros_console_link import package_config_dir
    from .ros_console_replay import load_tf_static
    config_dir = package_config_dir()
    mounts_path = options.mounts or os.path.join(config_dir, 'vehicle_mounts.yaml')
    with open(mounts_path) as stream:
        mounts = yaml.safe_load(stream)
    if options.bag:
        collected, transforms = collect_bag(options.bag, options.ns), []
        where = f'recording {options.bag}'
    else:
        os.environ.setdefault('FASTRTPS_DEFAULT_PROFILES_FILE', os.path.join(config_dir, 'fastdds_network_large.xml'))
        os.environ.pop('ROS_LOCALHOST_ONLY', None)
        collected, transforms = collect_live(options.ns, options.duration)
        where = f'live console under {options.ns}'
    if not transforms:
        tf_file = options.tf_static or os.path.join(config_dir, console.TF_STATIC_FILE)
        if os.path.isfile(tf_file):
            transforms = load_tf_static(tf_file)
            where += f'; D435i extrinsics from {tf_file}'
    counts = ', '.join(f'{name} {len(items)}' for name, items in collected.items())
    print(f'Data: {where}\nMessages: {counts}')
    if not any(collected.values()):
        print('Nothing to measure: no IMU, depth or LiDAR data. Is the console publishing under '
              f'{options.ns}? (console_check shows what it publishes.)')
        return 1
    result = analyse(collected, StaticTree(transforms), mounts, assume_level=options.assume_level)
    print(format_result(result, mounts))
    if options.out:
        if os.path.abspath(options.out) == os.path.abspath(mounts_path):
            print('refusing to overwrite the mounts file in place; choose another --out')
            return 1
        suggestion = suggested_mounts(mounts, result, options.base_height_m)
        with open(options.out, 'w') as stream:
            stream.write(f'# Measured by estimate_mounts from the {where}, {time.strftime("%Y-%m-%d %H:%M")}.\n'
                         '# Tilt from the sensors; yaw and horizontal position as configured.\n')
            yaml.safe_dump(suggestion, stream, sort_keys=False)
        print(f'wrote {options.out}; use it with mounts_file:={os.path.abspath(options.out)}')
    return 0


if __name__ == '__main__':
    sys.exit(main())
