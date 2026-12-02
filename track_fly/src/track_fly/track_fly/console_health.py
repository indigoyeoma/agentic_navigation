"""Is the lab console giving Track Fly what it needs? Pure evaluation of observations.

``ros_console_link`` observes the console's topics (rates, frames, clocks, the
static TF tree, MAVROS state, publishers on the graph) and hands a snapshot to
``evaluate``, which returns one verdict per item:

* ``ok``   - fine for shadow mode;
* ``warn`` - works, but something the operator should know or fix;
* ``fail`` - a required input is missing or unusable;
* ``info`` - context only.

The same verdicts are printed by ``console_check``, published on
``/track_fly/console/status`` and shown on the dashboard.
"""
from collections import deque
import math
import time

from . import console

MIN_CAMERA_HZ = 10.          # the console runs the D435i colour stream at 15 Hz
MIN_LIDAR_HZ = 7.            # MID-360 at 10 Hz
MIN_ODOMETRY_HZ = 8.         # the ArduPilot adapter's own health limit
MAX_LATENCY_S = .35
MOUNT_IDENTITY_EPS = 1e-6
COMMAND_TYPES = ('geometry_msgs/msg/Twist', 'geometry_msgs/msg/TwistStamped',
                 'mavros_msgs/msg/PositionTarget', 'mavros_msgs/msg/AttitudeTarget',
                 'mavros_msgs/msg/GlobalPositionTarget', 'mavros_msgs/msg/OverrideRCIn')


class StreamStats:
    """Arrival rate, age and header latency of one topic over a sliding window."""

    def __init__(self, window_s=3.):
        self.window_s = window_s
        self.arrivals = deque()
        self.latencies = deque(maxlen=50)
        self.count = 0
        self.frame = None
        self.last = None

    def add(self, arrival_s=None, latency_s=None, frame=None):
        now = time.monotonic() if arrival_s is None else arrival_s
        self.count += 1
        self.last = now
        self.arrivals.append(now)
        while self.arrivals and now-self.arrivals[0] > self.window_s:
            self.arrivals.popleft()
        if latency_s is not None and math.isfinite(latency_s):
            self.latencies.append(latency_s)
        if frame is not None:
            self.frame = frame

    def summary(self, now=None):
        now = time.monotonic() if now is None else now
        age = None if self.last is None else now-self.last
        rate = None
        if len(self.arrivals) >= 2 and age is not None and age < 2.:
            span = self.arrivals[-1]-self.arrivals[0]
            rate = (len(self.arrivals)-1)/span if span > 0 else None
        latency = sorted(self.latencies)[len(self.latencies)//2] if self.latencies else None
        return {'count': self.count, 'rate_hz': rate, 'age_s': age, 'frame': self.frame,
                'latency_s': latency}


def _item(check, level, detail):
    return {'check': check, 'level': level, 'detail': detail}


def _rate_text(stream):
    rate = stream.get('rate_hz')
    return 'no data' if rate is None else f'{rate:.1f} Hz'


def _clock_text(latency):
    if latency is None:
        return ''
    if -.02 <= latency <= .5:
        return f', {latency*1e3:.0f} ms behind arrival (host clock)'
    return f', stamps {latency:+.1f} s from arrival (sensor clock: Track Fly falls back to arrival time)'


def evaluate(snapshot, *, require=('camera', 'lidar', 'vehicle')):
    """Verdicts for a snapshot built by the link monitor; see the module docstring."""
    streams = snapshot.get('streams', {})
    get = lambda name: streams.get(name) or {}
    items = []
    replay = snapshot.get('mode') == 'replay'
    source = 'the console recording' if replay else 'the console'

    # ---- camera ---------------------------------------------------------------------
    color, info = get('color'), get('color_info')
    rate = color.get('rate_hz') if color else None
    if rate is None:
        rate = info.get('rate_hz')                    # monitor watches camera_info when images are not sampled
    needed = 'camera' in require
    if rate is None:
        items.append(_item('Camera', 'fail' if needed else 'warn',
                           f'no D435i colour stream from {source}' +
                           ('' if replay else ': is the RealSense driver running in the console?')))
    else:
        frame = color.get('frame') or info.get('frame')
        latency = color.get('latency_s') if color.get('latency_s') is not None else info.get('latency_s')
        level = 'ok' if rate >= MIN_CAMERA_HZ else 'warn'
        detail = f'{rate:.1f} Hz' + _clock_text(latency)
        if frame and frame != console.CAMERA_FRAME:
            level, detail = 'warn', detail + f'; frame {frame!r}, expected {console.CAMERA_FRAME!r}'
        if latency is not None and latency > MAX_LATENCY_S:
            level, detail = 'warn', detail + ' (late: the Jetson may be overloaded)'
        items.append(_item('Camera', level, detail))
    calibration = snapshot.get('camera_info')
    image = snapshot.get('image')
    if calibration:
        detail = (f"{calibration['width']}x{calibration['height']}, fx {calibration['fx']:.1f} "
                  f"fy {calibration['fy']:.1f}")
        level = 'ok'
        if image and (image['width'], image['height']) != (calibration['width'], calibration['height']):
            level, detail = 'fail', detail + f"; image is {image['width']}x{image['height']}"
        if image and image.get('encoding') not in ('rgb8', 'bgr8'):
            level, detail = 'fail', detail + f"; image encoding {image.get('encoding')} is not rgb8/bgr8"
        if calibration.get('synthesized'):
            detail += ' (from the captured calibration file)'
        items.append(_item('Camera calibration', level, detail))
    elif rate is not None:
        items.append(_item('Camera calibration', 'fail' if needed else 'warn',
                           'no camera_info: RGB-only ranging needs the intrinsics'))

    # ---- LiDAR ----------------------------------------------------------------------
    lidar = get('lidar')
    needed = 'lidar' in require
    network = snapshot.get('network')
    if lidar.get('rate_hz') is None:
        detail = f'no MID-360 cloud from {source}'
        if lidar.get('publishers'):
            detail += f" (the driver is running: {lidar['publishers']} publisher)"
        items.append(_item('LiDAR', 'fail' if needed else 'warn', detail))
    else:
        level = 'ok' if lidar['rate_hz'] >= MIN_LIDAR_HZ else 'warn'
        detail = _rate_text(lidar) + _clock_text(lidar.get('latency_s'))
        if lidar.get('frame') and lidar['frame'] != console.LIDAR_FRAME:
            level, detail = 'warn', detail + f"; frame {lidar['frame']!r}, expected {console.LIDAR_FRAME!r}"
        layout = snapshot.get('lidar_layout')
        if layout:
            if not layout['ok']:
                level, detail = 'fail', detail + f"; cloud layout not readable: {layout['detail']}"
            else:
                detail += f", {layout['points']} points"
                if layout.get('returns') is not None:
                    detail += f" ({layout['returns']} returns)"
                detail += ', per-point time' if layout.get('timestamp') else ''
        items.append(_item('LiDAR', level, detail))
    if network is not None and network[0] is not None and lidar.get('rate_hz') is None:
        items.append(_item('LiDAR network', 'ok' if network[0] else 'warn', network[1]))

    # ---- vehicle --------------------------------------------------------------------
    needed = 'vehicle' in require
    state = snapshot.get('mavros_state')
    odometry = get('odometry')
    if not get('state').get('publishers') and state is None:
        items.append(_item('MAVROS', 'fail' if needed else 'info',
                           'not running' + ('' if replay else ': press Start MAVROS on the console page')))
    else:
        if state is None:
            items.append(_item('MAVROS', 'warn', 'running, no state message yet'))
        else:
            link = 'flight controller connected' if state['connected'] else 'no flight controller heartbeat'
            items.append(_item('MAVROS', 'ok' if state['connected'] else ('fail' if needed else 'warn'),
                               f"{link}; mode {state['mode'] or '?'}, {'ARMED' if state['armed'] else 'disarmed'}"))
            if state['mode'] == 'GUIDED':
                items.append(_item('Flight mode', 'warn',
                                   'GUIDED: other programs on this ROS graph can move the vehicle; '
                                   'fly the shadow test in Loiter, PosHold or AltHold'))
        if odometry.get('rate_hz') is None:
            items.append(_item('Vehicle pose', 'fail' if needed else 'warn',
                               'no local position: ArduPilot sends it after a GPS fix sets the EKF origin'))
        elif odometry['rate_hz'] < MIN_ODOMETRY_HZ:
            items.append(_item('Vehicle pose', 'warn',
                               f"{odometry['rate_hz']:.1f} Hz, below {MIN_ODOMETRY_HZ:.0f} Hz: set SR0_POSITION "
                               'and SR0_EXTRA1 to 20 on the CubeOrange+ (Mission Planner / QGroundControl)'))
        else:
            items.append(_item('Vehicle pose', 'ok', _rate_text(odometry) + _clock_text(odometry.get('latency_s'))))

    # ---- IMUs used by estimate_mounts --------------------------------------------------
    for name, label in (('camera_imu', 'D435i IMU'), ('lidar_imu', 'MID-360 IMU')):
        stream = get(name)
        if stream.get('rate_hz') is not None:
            items.append(_item(label, 'info', _rate_text(stream) + ' (used by estimate_mounts)'))

    # ---- mounts -----------------------------------------------------------------------
    tf = snapshot.get('tf') or {}
    for key, label in (('camera', 'camera'), ('lidar', 'LiDAR')):
        mount = tf.get(key)
        if mount is None:
            if tf.get('frames'):
                items.append(_item(f'Console {label} mount', 'info',
                                   f'no base_link -> {label} transform on the console TF tree'))
            continue
        translation, rotation = mount['translation'], mount['rotation_deg']
        if max(abs(v) for v in translation) < 1e-3 and rotation < .05:
            items.append(_item(f'Console {label} mount', 'info',
                               'not measured in the console (zero); Track Fly uses vehicle_mounts.yaml'))
        else:
            items.append(_item(f'Console {label} mount', 'info',
                               f"base_link -> {label}: [{translation[0]:.3f}, {translation[1]:.3f}, "
                               f"{translation[2]:.3f}] m, {rotation:.1f} deg"))

    # ---- command publishers -------------------------------------------------------------
    for topic, kind, nodes in snapshot.get('command_publishers', []):
        # Humble cannot read the node names of Jazzy participants (the console container).
        known = [name for name in nodes if 'UNKNOWN' not in name]
        names = ', '.join(known) if known else 'a node in another ROS 2 distribution (the console container)'
        items.append(_item('Command publisher', 'warn',
                           f'{topic} ({kind.rsplit("/", 1)[-1]}) is published by {names}. Track Fly never '
                           'publishes there; fly in a pilot mode so nothing else can move the vehicle'))
    if snapshot.get('placeholder_mounts'):
        items.append(_item('Track Fly mounts', 'warn',
                           'vehicle_mounts.yaml still holds placeholders: measure the airframe '
                           '(ros2 run track_fly estimate_mounts gives tilt and height)'))
    return items


def overall(items):
    levels = {item['level'] for item in items}
    return 'fail' if 'fail' in levels else ('warn' if 'warn' in levels else 'ok')


def format_report(items, header=''):
    marks = {'ok': ' OK ', 'warn': 'WARN', 'fail': 'FAIL', 'info': 'info'}
    width = max((len(item['check']) for item in items), default=10)
    lines = [header] if header else []
    lines += [f"[{marks[item['level']]}] {item['check']:<{width}}  {item['detail']}" for item in items]
    return '\n'.join(lines)
