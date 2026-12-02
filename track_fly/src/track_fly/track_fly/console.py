"""The lab console's ROS interface, as Track Fly reads it.

On the drone the lab console (``~/console``, a separate repository that Track
Fly never modifies) runs a privileged Jazzy container on the host network,
ROS domain 0. It owns the hardware and publishes, all under one namespace
(``/mavros`` on the Aurelia X6, set by its ``CONSOLE_ARDUPILOT_NAMESPACE`` and
its sensors bringup):

* the D435i (``realsense2_camera``): colour, depth, IMU, a static TF tree with
  the factory extrinsics, in frames ``realsense_*``;
* the MID-360 (``livox_ros_driver2``, ``xfer_format`` 0): PointCloud2 with
  x y z intensity tag line timestamp, frame ``livox_frame``;
* MAVROS for the CubeOrange+, when started from the console page;
* ``sensors_state_publisher``: ``base_link -> sensor`` mounts on ``<ns>/tf_static``.

Track Fly only subscribes to these. A recording made with the console's
recorder is replayed under ``REPLAY_NS`` instead, so a replay can never be
mistaken for, or mixed into, the live sensor topics other programs read.

Pure Python; no ROS import.
"""
import ipaddress
import json
import os
import re
import subprocess

CONSOLE_NS = '/mavros'
REPLAY_NS = '/console_replay'
CONSOLE_DIR = os.path.expanduser('~/console')
DEFAULT_BAG = os.path.join(CONSOLE_DIR, 'data', 'bags', 'test_1')

CAMERA_FRAME = 'realsense_color_optical_frame'
DEPTH_FRAME = 'realsense_depth_optical_frame'
CAMERA_IMU_FRAME = 'realsense_imu_optical_frame'
LIDAR_FRAME = 'livox_frame'
BASE_FRAME = 'base_link'

# Relative to the console namespace.
SENSOR_TOPICS = {
    'color': 'realsense/color/image_raw',
    'color_info': 'realsense/color/camera_info',
    'depth_points': 'realsense/depth/color/points',
    'camera_imu': 'realsense/imu',
    'lidar': 'livox/lidar',
    'lidar_imu': 'livox/imu',
    'tf_static': 'tf_static',
}
VEHICLE_TOPICS = {
    'state': 'state',
    'odometry': 'local_position/odom',
    'battery': 'battery',
    'attitude': 'imu/data',
}

# Shipped next to the launch files: what the console's D435i reported when it
# was captured with ``console_check --save-calibration``.
CAMERA_INFO_FILE = 'console_d435i_color_camera_info.yaml'
TF_STATIC_FILE = 'console_tf_static.yaml'

MODES = ('none', 'live', 'replay')


def topic(ns, name):
    """Absolute topic of a console stream (``SENSOR_TOPICS`` or ``VEHICLE_TOPICS`` key)."""
    relative = SENSOR_TOPICS.get(name) or VEHICLE_TOPICS.get(name)
    if relative is None:
        raise KeyError(f'unknown console stream {name!r}')
    return normalized_ns(ns) + '/' + relative


def normalized_ns(ns):
    ns = '/' + str(ns).strip().strip('/')
    if not re.fullmatch(r'/[A-Za-z][A-Za-z0-9_]*(/[A-Za-z][A-Za-z0-9_]*)*', ns):
        raise ValueError(f'invalid ROS namespace {ns!r}')
    return ns


def check_replay_ns(ns):
    """A replay namespace must never be a live MAVROS or console namespace."""
    ns = normalized_ns(ns)
    if 'mavros' in ns.lower():
        raise ValueError(f'replay namespace {ns!r} would publish into the live MAVROS/console topics')
    return ns


def replay_topic(recorded, source_ns=CONSOLE_NS, target_ns=REPLAY_NS):
    """Where a recorded console topic is replayed, or ``None`` if it is not a console topic."""
    source, target = normalized_ns(source_ns), check_replay_ns(target_ns)
    if not recorded.startswith(source + '/'):
        return None
    return target + recorded[len(source):]


def launch_preset(mode, ns=CONSOLE_NS):
    """Launch-argument values that point the shadow stack at the console's streams.

    ``live``: the console's own topics; nothing on the hardware is opened by
    Track Fly, and MAVROS is read, not started. ``replay``: the console
    recording replayed under ``REPLAY_NS``; a recording has no autopilot pose,
    so the vehicle is the bench stand-in.
    """
    if mode not in MODES:
        raise ValueError(f'console must be one of {", ".join(MODES)}')
    if mode == 'none':
        return {}
    base = normalized_ns(ns) if mode == 'live' else REPLAY_NS
    preset = {'camera': 'external', 'camera_ns': base + '/realsense', 'camera_frame': CAMERA_FRAME,
              'lidar': 'external', 'lidar_topic': base + '/' + SENSOR_TOPICS['lidar'],
              'lidar_frame': LIDAR_FRAME}
    if mode == 'live':
        preset.update(vehicle='mavros_external', mavros_ns=normalized_ns(ns))
    else:
        preset.update(vehicle='bench')
    return preset


def apply_preset(values, defaults, mode, ns=CONSOLE_NS):
    """Fill the preset into launch arguments the caller left at their defaults.

    An argument given explicitly on the command line keeps its value, so for
    example ``console:=live vehicle:=bench lidar:=none`` is the indoor bench test.
    """
    out = dict(values)
    for name, value in launch_preset(mode, ns).items():
        if out.get(name) == defaults.get(name):
            out[name] = value
    return out


def bag_topics(path):
    """``{topic: type}`` of a console recording, from its ``metadata.yaml`` when present."""
    path = os.path.expanduser(str(path))
    metadata = os.path.join(path, 'metadata.yaml') if os.path.isdir(path) else None
    if metadata and os.path.isfile(metadata):
        import yaml
        with open(metadata) as stream:
            info = (yaml.safe_load(stream) or {}).get('rosbag2_bagfile_information') or {}
        found = {}
        for entry in info.get('topics_with_message_count') or []:
            meta = entry.get('topic_metadata') or {}
            if meta.get('name') and entry.get('message_count', 1):
                found[meta['name']] = meta.get('type', '')
        if found:
            return found
    from .mcap_bag import summary
    return {name: entry['type'] for name, entry in summary(path).items()}


# Recorded console topics the replay publishes by default (relative to the console
# namespace), when the recording has them. Depth point clouds (38 MB/s) and the
# NexiGo webcam are left out: nothing in the shadow stack reads them.
REPLAY_TOPICS = ('realsense/color/image_raw', 'realsense/color/camera_info',
                 'realsense/aligned_depth_to_color/image_raw', 'realsense/imu',
                 'livox/lidar', 'livox/imu', 'state', 'local_position/odom', 'battery', 'imu/data',
                 'global_position/raw/fix')


def replay_vehicle(bag_topic_names, source_ns=CONSOLE_NS):
    """``mavros_external`` when the recording carries the autopilot pose, else ``bench``."""
    odometry = normalized_ns(source_ns) + '/' + VEHICLE_TOPICS['odometry']
    return 'mavros_external' if odometry in set(bag_topic_names) else 'bench'


# ------------------------------------------------- console configuration ----

def sensor_config(console_dir=CONSOLE_DIR):
    """What the console's sensors workspace says about this machine (read-only).

    Returns ``None`` when the file is missing or unreadable; never raises for a
    console that is not installed here.
    """
    path = os.path.join(console_dir, 'components', 'CPSL_ROS2_Sensors', 'docker', 'device_config.json')
    try:
        with open(path) as stream:
            config = json.load(stream)
    except (OSError, ValueError):
        return None
    robot = config.get('active_robot') or ''
    entry = (config.get('robots') or {}).get(robot) or config
    platform = entry.get('platform') or {}
    lidars = [item for item in entry.get('lidars') or [] if item.get('enabled', True)]
    realsense = ((platform.get('realsense') or {}).get('realsense') or {})
    return {'path': path, 'active_robot': robot,
            'lidar_ips': [item.get('ip') for item in lidars if item.get('ip')],
            'lidar_host_ip': platform.get('livox_host_ip') or None,
            'lidar_enabled': bool(platform.get('lidar_enable')),
            'camera_imu': bool(realsense.get('imu')),
            'color_profile': realsense.get('color_profile'),
            'mounts': platform.get('sensor_poses') or platform.get('sensor_mounts') or {}}


def host_addresses():
    """IPv4 addresses of this computer's interfaces, ``{address: interface}``."""
    try:
        text = subprocess.run(['ip', '-4', '-o', 'addr', 'show'], capture_output=True, text=True,
                              timeout=3, check=False).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    found = {}
    for line in text.splitlines():
        parts = line.split()
        if len(parts) >= 4 and parts[2] == 'inet':
            found[parts[3].split('/')[0]] = parts[1]
    return found


def lidar_network(config, addresses):
    """Can this computer reach the MID-360 configured in the console? ``(ok, message)``."""
    if not config or not config.get('lidar_ips'):
        return None, 'no Livox configured in the console'
    host = config.get('lidar_host_ip')
    if host and host in addresses:
        return True, f'host address {host} is up on {addresses[host]}'
    lidar = config['lidar_ips'][0]
    try:
        subnet = ipaddress.ip_network(lidar + '/24', strict=False)
    except ValueError:
        return False, f'invalid Livox address {lidar!r} in the console configuration'
    same = [address for address in addresses if ipaddress.ip_address(address) in subnet]
    if same:
        return True, f'{same[0]} is on the Livox subnet {subnet}'
    return False, (f'no interface on the Livox subnet {subnet}: the console expects host {host or "?"} '
                   f'and the MID-360 at {lidar}; plug in the LiDAR Ethernet and set the static address')
