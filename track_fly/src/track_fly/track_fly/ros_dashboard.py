"""Live web dashboard: camera with detections, top-down map, proposed command, health.

    http://<jetson-address>:8097/

Viewable from any browser that can reach the Jetson (Wi-Fi, Tailscale), so it
works while the drone is in the air. It shows

* the camera image with every person box, the selected person highlighted
  (with how their range was obtained), where the person is predicted to be
  when they are not detected (an arrow at the image edge when they are out of
  view), and which way the follower wants to turn;
* "What the drone would do": the follower's intent in words (turn, fly,
  climb, search step), a drone-centred compass with the wanted and the
  allowed motion, and what blocks it, so the intended action is visible even
  when the proposal is zero (for example on a bench without a LiDAR map);
* the observed obstacle map with the vehicle, its camera view, the person,
  the keep-out ring, the planned route, the proposed velocity and, while the
  person is lost, the search area, the exit point, LiDAR person shapes and
  the sweep direction;
* the proposed command (forward / left / up / yaw rate), the follower state and
  the reason, with a permanent "NOT SENT TO AUTOPILOT" banner;
* autopilot state (mode, armed, battery, link), sensor rates and data ages;
* with ``console:=live|replay``, the lab console link: what the console publishes and
  what is missing (``console_link``), and the replay position.

Clicking a person in the camera image publishes the one-time operator
selection for the tracker. That is the only thing this node publishes; it has
no MAVROS publisher and no service client.
"""
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
import threading
import time

import numpy as np
from nav_msgs.msg import OccupancyGrid
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import String
from vision_msgs.msg import Detection2DArray

from .dashboard_page import PAGE

BOUNDARY = b'--trackflyframe'


class Rate:
    def __init__(self):
        self.last = self.hz = None
        self.count = 0

    def tick(self):
        now = time.monotonic()
        if self.last is not None and now > self.last:
            hz = 1./(now-self.last)
            self.hz = hz if self.hz is None else .85*self.hz + .15*hz
        self.last, self.count = now, self.count+1

    def summary(self):
        age = None if self.last is None else time.monotonic()-self.last
        return {'hz': None if age is None or age > 2. else self.hz, 'age_s': age, 'count': self.count}


def find_box(measurements, x, y):
    """Index of the smallest box containing pixel (x, y), or None."""
    best = None
    for index, item in enumerate(measurements):
        x1, y1, x2, y2 = item['box']
        if x1 <= x <= x2 and y1 <= y <= y2:
            area = (x2-x1)*(y2-y1)
            if best is None or area < best[0]:
                best = (area, index)
    return None if best is None else best[1]


def _wrap(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def _target_index(measurements, target):
    """Index of the measurement that is the selected person, by position or else by direction."""
    if not target or not measurements:
        return None
    tx, ty = target['x'], target['y']
    best = None
    for index, item in enumerate(measurements):
        position = item.get('position')
        if position is not None:
            distance = math.hypot(position[0]-tx, position[1]-ty)
            if distance < 1.5 and (best is None or distance < best[0]):
                best = (distance, index)
    if best is not None:
        return best[1]
    # No ranged match: a box whose viewing ray passes within 0.6 m of the estimate.
    for index, item in enumerate(measurements):
        origin, direction = item.get('bearing_origin'), item.get('bearing_direction')
        if item.get('position') is not None or not origin or not direction:
            continue
        rx, ry = tx-origin[0], ty-origin[1]
        norm = math.hypot(direction[0], direction[1])
        if norm < .2:
            continue
        ux, uy = direction[0]/norm, direction[1]/norm
        ahead, across = rx*ux+ry*uy, abs(-uy*rx+ux*ry)
        if ahead > .5 and across < .6 and (best is None or across < best[0]):
            best = (across, index)
    return None if best is None else best[1]


RANGE_WORDS = {'feet': 'feet', 'lidar': 'LiDAR', 'lidar+feet': 'LiDAR+feet', 'head': 'head', 'height': 'height',
               'size': 'size', 'head+size': 'head+size', 'height+size': 'height+size', 'depth': 'depth'}


def _camera_column(shadow, width, point_xy):
    """``(column or None, relative bearing)`` of a world point in the camera image, from the pose."""
    pose, camera = shadow.get('pose'), shadow.get('camera') or {}
    if not pose:
        return None, None
    hfov = math.radians(camera.get('hfov_deg') or 56.)
    offset = math.radians(camera.get('yaw_offset_deg') or 0.)
    bearing = _wrap(math.atan2(point_xy[1]-pose['y'], point_xy[0]-pose['x'])-pose['yaw_rad']-offset)
    if abs(bearing) >= hfov/2:
        return None, bearing
    focal = (width/2)/math.tan(hfov/2)
    return width/2 - focal*math.tan(bearing), bearing


def _arrow_label(cv2, frame, text, origin, colour):
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, .55, 2)
    x, y = origin
    cv2.rectangle(frame, (x-4, y-h-6), (x+w+4, y+6), (20, 20, 20), -1)
    cv2.putText(frame, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, .55, colour, 2, cv2.LINE_AA)


def render_camera(cv2, rgb, boxes, measurements, target, shadow):
    """Annotated BGR frame. ``boxes`` are (x1, y1, x2, y2, score); all inputs may be None."""
    frame = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    height, width = frame.shape[:2]
    chosen = _target_index(measurements, target)
    if measurements:
        for index, item in enumerate(measurements):
            x1, y1, x2, y2 = (int(round(v)) for v in item['box'])
            selected = index == chosen
            colour = (80, 220, 80) if selected else (0, 200, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), colour, 3 if selected else 2)
            label = ('TARGET ' if selected else f'#{index} ') + f"{item.get('confidence', 0):.2f}"
            if item.get('range_m') is not None:
                label += f" {item['range_m']:.1f} m"
                source = RANGE_WORDS.get(item.get('range_source') or '')
                if source and source != 'feet':
                    label += f' ({source})'
            elif item.get('position') is None:
                label += ' no range'
            cv2.rectangle(frame, (x1, max(0, y1-20)), (x1+9*len(label)+6, y1), colour, -1)
            cv2.putText(frame, label, (x1+3, y1-5), cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 1, cv2.LINE_AA)
    elif boxes:
        for x1, y1, x2, y2, score in boxes:
            cv2.rectangle(frame, (int(x1), int(y1)), (int(x2), int(y2)), (0, 200, 255), 2)
            cv2.putText(frame, f'{score:.2f}', (int(x1)+3, int(y1)+16), cv2.FONT_HERSHEY_SIMPLEX, .5,
                        (0, 200, 255), 1, cv2.LINE_AA)
    if shadow:
        _camera_guides(cv2, frame, shadow, chosen is not None)
    cv2.rectangle(frame, (0, height-46), (width, height), (30, 30, 30), -1)
    if shadow:
        command = shadow['command']
        cv2.putText(frame, f"{shadow['state']}: {shadow['reason']}"[:78], (8, height-28),
                    cv2.FONT_HERSHEY_SIMPLEX, .5, (255, 255, 255), 1, cv2.LINE_AA)
        text = (f"fwd {command['forward_m_s']:+.2f}  left {command['left_m_s']:+.2f}  "
                f"up {command['up_m_s']:+.2f} m/s  yaw {math.degrees(command['yaw_rate_rad_s']):+.0f} deg/s"
                "   [NOT SENT]")
        cv2.putText(frame, text, (8, height-8), cv2.FONT_HERSHEY_SIMPLEX, .5, (120, 220, 255), 1, cv2.LINE_AA)
    else:
        cv2.putText(frame, 'follower not running', (8, height-16), cv2.FONT_HERSHEY_SIMPLEX, .5,
                    (200, 200, 200), 1, cv2.LINE_AA)
    return frame


def _camera_guides(cv2, frame, shadow, target_boxed):
    """Where the person (or the search focus) is when not boxed, and which way the follower turns."""
    height, width = frame.shape[:2]
    person = shadow.get('person')
    intent = shadow.get('intent') or {}
    focus = intent.get('focus') or {}
    point = None
    if person and person.get('status') in ('predicted', 'tracking') and not target_boxed:
        point, words = (person['x'], person['y']), ('PREDICTED' if person['status'] == 'predicted'
                                                    else 'PERSON')
    elif shadow.get('state') == 'SEARCH' and focus.get('xy'):
        point, words = focus['xy'], 'SEARCH HERE'
    if point is not None:
        column, bearing = _camera_column(shadow, width, point)
        amber = (0, 190, 255)
        if column is not None:
            u = int(round(column))
            for y in range(0, height-50, 16):
                cv2.line(frame, (u, y), (u, min(height-50, y+8)), amber, 2, cv2.LINE_AA)
            _arrow_label(cv2, frame, words, (max(4, min(width-130, u-50)), 100), amber)
        elif bearing is not None:
            left = bearing > 0
            x = 14 if left else width-14
            tip, tail = (x, height//2), (x+(46 if left else -46), height//2)
            cv2.arrowedLine(frame, tail, tip, amber, 6, cv2.LINE_AA, tipLength=.5)
            text = f"{words} {abs(math.degrees(bearing)):.0f} DEG {'LEFT' if left else 'RIGHT'}"
            _arrow_label(cv2, frame, text, (8 if left else width-12-11*len(text), height//2-32), amber)
    turn = intent.get('turn_deg')
    if turn is not None and abs(turn) >= 5 and shadow.get('state') not in ('INHIBIT', 'NO_TARGET'):
        # A curved arrow at the top centre, sweeping towards the turn (at least 70 degrees drawn).
        cx, cy, r = width//2, 14, 42
        left = turn > 0
        sweep = max(70., min(160., abs(turn)))
        green = (80, 255, 180)
        steps = 12
        angles = [math.radians(-90.-(sweep*k/steps if left else -sweep*k/steps)) for k in range(steps+1)]
        points = [(int(cx+r*math.cos(a)), int(cy+r+r*math.sin(a))) for a in angles]
        for a, b in zip(points, points[1:]):
            cv2.line(frame, a, b, green, 4, cv2.LINE_AA)
        end, before = angles[-1], angles[-2]
        tip = points[-1]
        # Arrowhead along the arc's direction of travel.
        direction = (math.cos(end)-math.cos(before), math.sin(end)-math.sin(before))
        norm = math.hypot(*direction) or 1.
        ux, uy = direction[0]/norm, direction[1]/norm
        head = [tip, (int(tip[0]-12*ux+7*uy), int(tip[1]-12*uy-7*ux)), (int(tip[0]-12*ux-7*uy), int(tip[1]-12*uy+7*ux))]
        cv2.fillConvexPoly(frame, np.array(head, np.int32), green, cv2.LINE_AA)
        _arrow_label(cv2, frame, f"TURN {'LEFT' if left else 'RIGHT'} {abs(turn):.0f} DEG",
                     (cx+(-230 if left else 56), cy+56), green)
    move = intent.get('move') or {}
    if move and move.get('distance_m') is not None and move['distance_m'] > .3 and \
            shadow.get('state') not in ('INHIBIT', 'NO_TARGET'):
        forward, sideways = move.get('forward_m', 0.), move.get('left_m', 0.)
        parts = []
        if abs(forward) >= .1:
            parts.append(f"{abs(forward):.1f} m {'FWD' if forward > 0 else 'BACK'}")
        if abs(sideways) >= .1:
            parts.append(f"{abs(sideways):.1f} m {'LEFT' if sideways > 0 else 'RIGHT'}")
        if parts:
            blocked = not intent.get('moving_allowed')
            _arrow_label(cv2, frame, ('WANTS ' if blocked else 'FLY ') + ' '.join(parts),
                         (8, 22), (120, 200, 255) if blocked else (80, 255, 180))


# A selection needs a range this certain; the follower itself accepts up to 1.5 m.
SELECTION_MAX_SIGMA_M = 1.5


def selection_check(items, x, y):
    """None if the box under (x, y) can be selected, otherwise why not (for the operator)."""
    index = find_box(items, x, y)
    if index is None:
        return 'no person box under that point'
    item = items[index]
    if item['position'] is None:
        why = item.get('geometry_status') or 'no usable range cue'
        return (f'that person has no range estimate in this image ({why.replace("_", " ")}); '
                'click again when more of them is visible')
    if item['confidence'] < .6:
        return f"detection confidence is {item['confidence']:.2f}, below the 0.60 needed to select"
    if item['sigma_m'] > SELECTION_MAX_SIGMA_M:
        return (f"range is too uncertain (±{item['sigma_m']:.1f} m); click again when they are closer "
                'or more of them is visible')
    return None


def render_map(cv2, grid, shadow, size=560, span_m=24.):
    """Top-down BGR view centred on the vehicle, north up. ``grid`` may be None."""
    image = np.full((size, size, 3), 46, np.uint8)
    pose = shadow.get('pose') if shadow else None
    centre = (pose['x'], pose['y']) if pose else ((grid['origin'][0]+grid['width']*grid['resolution']/2,
                                                   grid['origin'][1]+grid['height']*grid['resolution']/2)
                                                  if grid else (0., 0.))
    scale = size/span_m

    def pixel(x, y):
        return (int(round(size/2 + (x-centre[0])*scale)), int(round(size/2 - (y-centre[1])*scale)))

    if grid is not None:
        cells = grid['cells']
        colours = np.zeros(cells.shape+(3,), np.uint8)
        colours[cells < 0] = (46, 46, 46)
        colours[cells == 0] = (200, 205, 200)
        colours[cells > 50] = (40, 40, 220)
        resolution = grid['resolution']
        x0 = int(math.floor((centre[0]-span_m/2-grid['origin'][0])/resolution))
        y0 = int(math.floor((centre[1]-span_m/2-grid['origin'][1])/resolution))
        count = int(round(span_m/resolution))
        window = np.full((count, count, 3), 46, np.uint8)
        sx0, sy0 = max(0, x0), max(0, y0)
        sx1, sy1 = min(cells.shape[1], x0+count), min(cells.shape[0], y0+count)
        if sx1 > sx0 and sy1 > sy0:
            window[sy0-y0:sy1-y0, sx0-x0:sx1-x0] = colours[sy0:sy1, sx0:sx1]
        image = cv2.resize(window[::-1], (size, size), interpolation=cv2.INTER_NEAREST)
    for metres in range(-int(span_m/2), int(span_m/2)+1, 2):            # 2 m grid lines
        gx, _ = pixel(math.floor(centre[0]/2)*2+metres, 0.)
        _, gy = pixel(0., math.floor(centre[1]/2)*2+metres)
        cv2.line(image, (gx, 0), (gx, size), (90, 90, 90), 1)
        cv2.line(image, (0, gy), (size, gy), (90, 90, 90), 1)
    if shadow:
        fence = shadow.get('geofence')
        if fence:
            cv2.circle(image, pixel(*fence['center']), int(fence['radius_m']*scale), (0, 160, 255), 1, cv2.LINE_AA)
        path = shadow.get('path') or []
        for a, b in zip(path, path[1:]):
            cv2.line(image, pixel(*a), pixel(*b), (255, 150, 30), 2, cv2.LINE_AA)
        if path:
            cv2.circle(image, pixel(*path[-1]), 5, (255, 150, 30), -1, cv2.LINE_AA)
        intent = shadow.get('intent') or {}
        goal = intent.get('goal') or {}
        if goal.get('xy') and not goal.get('checked') and pose:
            # The geometric goal (not obstacle-checked): dashed line from the vehicle.
            a, b = pixel(pose['x'], pose['y']), pixel(*goal['xy'])
            length = max(1, int(math.dist(a, b)//10))
            for k in range(0, length, 2):
                p0 = (int(a[0]+(b[0]-a[0])*k/length), int(a[1]+(b[1]-a[1])*k/length))
                p1 = (int(a[0]+(b[0]-a[0])*(k+1)/length), int(a[1]+(b[1]-a[1])*(k+1)/length))
                cv2.line(image, p0, p1, (110, 215, 255), 2, cv2.LINE_AA)      # BGR: light yellow
            cv2.circle(image, b, 6, (110, 215, 255), 2, cv2.LINE_AA)
        loss = shadow.get('loss') or {}
        for a, b in zip(loss.get('path') or [], (loss.get('path') or [])[1:]):
            cv2.line(image, pixel(*a), pixel(*b), (0, 140, 255), 1, cv2.LINE_AA)
        if loss.get('exit_xy'):
            ex, ey = pixel(*loss['exit_xy'])
            cv2.line(image, (ex-6, ey-6), (ex+6, ey+6), (0, 140, 255), 2, cv2.LINE_AA)
            cv2.line(image, (ex-6, ey+6), (ex+6, ey-6), (0, 140, 255), 2, cv2.LINE_AA)
            cv2.putText(image, 'exit', (ex+8, ey+4), cv2.FONT_HERSHEY_SIMPLEX, .4, (0, 140, 255), 1, cv2.LINE_AA)
        search = shadow.get('search') or {}
        if search.get('center_xy') and search.get('radius_m'):
            centre_px = pixel(*search['center_xy'])
            cv2.circle(image, centre_px, max(2, int(search['radius_m']*scale)), (255, 80, 220), 2, cv2.LINE_AA)
            cv2.putText(image, 'search', (centre_px[0]+6, centre_px[1]-6), cv2.FONT_HERSHEY_SIMPLEX, .45,
                        (255, 80, 220), 1, cv2.LINE_AA)
        if search.get('focus_xy'):
            fx, fy = pixel(*search['focus_xy'])
            cv2.drawMarker(image, (fx, fy), (255, 80, 220), cv2.MARKER_TILTED_CROSS, 12, 2, cv2.LINE_AA)
        if search.get('sweep_center_rad') is not None and pose and search.get('step') in ('sweep', 'full_turn'):
            p = pixel(pose['x'], pose['y'])
            half = math.radians(60.)
            for edge in (-half, half):
                angle = search['sweep_center_rad']+edge
                cv2.line(image, p, (int(p[0]+60*math.cos(angle)), int(p[1]-60*math.sin(angle))),
                         (255, 80, 220), 1, cv2.LINE_AA)
        for sx, sy in shadow.get('lidar_shapes') or []:
            q = pixel(sx, sy)
            cv2.rectangle(image, (q[0]-5, q[1]-5), (q[0]+5, q[1]+5), (255, 0, 255), 2, cv2.LINE_AA)
        camera = shadow.get('camera') or {}
        if pose and camera.get('hfov_deg'):
            p = pixel(pose['x'], pose['y'])
            heading = pose['yaw_rad']+math.radians(camera.get('yaw_offset_deg') or 0.)
            half = math.radians(camera['hfov_deg'])/2
            reach = 8.*scale
            for edge in (-half, half):
                angle = heading+edge
                cv2.line(image, p, (int(p[0]+reach*math.cos(angle)), int(p[1]-reach*math.sin(angle))),
                         (230, 200, 40), 2, cv2.LINE_AA)                               # BGR: teal
        person = shadow.get('person')
        if person:
            centre_px = pixel(person['x'], person['y'])
            keepout = shadow['limits_config']['person_keepout_m'] + 2*person['sigma_m']
            cv2.circle(image, centre_px, int(keepout*scale), (60, 60, 255), 1, cv2.LINE_AA)
            cv2.circle(image, centre_px, int(shadow['limits_config']['standoff_m']*scale), (120, 200, 120), 1,
                       cv2.LINE_AA)
            colour = (80, 220, 80) if person['status'] == 'tracking' else (0, 200, 255)
            cv2.circle(image, centre_px, 7, colour, -1, cv2.LINE_AA)
            cv2.putText(image, person['status'], (centre_px[0]+10, centre_px[1]-8), cv2.FONT_HERSHEY_SIMPLEX,
                        .45, colour, 1, cv2.LINE_AA)
        if pose:
            p = pixel(pose['x'], pose['y'])
            yaw = pose['yaw_rad']
            radius = shadow['limits_config']['vehicle_radius_m']*scale
            cv2.circle(image, p, int(radius), (255, 255, 255), 1, cv2.LINE_AA)
            nose = (int(p[0]+1.8*radius*math.cos(yaw)), int(p[1]-1.8*radius*math.sin(yaw)))
            cv2.line(image, p, nose, (255, 255, 255), 2, cv2.LINE_AA)
            vx, vy = shadow['world_velocity'][:2]
            if vx or vy:
                tip = (int(p[0]+vx*scale*1.5), int(p[1]-vy*scale*1.5))
                cv2.arrowedLine(image, p, tip, (120, 220, 255), 2, cv2.LINE_AA, tipLength=.25)
    cv2.putText(image, 'N', (size//2-5, 16), cv2.FONT_HERSHEY_SIMPLEX, .5, (220, 220, 220), 1, cv2.LINE_AA)
    cv2.putText(image, '2 m grid', (8, size-8), cv2.FONT_HERSHEY_SIMPLEX, .4, (170, 170, 170), 1, cv2.LINE_AA)
    return image


class Dashboard(Node):
    def __init__(self):
        super().__init__('track_fly_dashboard')
        defaults = dict(enabled=False, port=8097, bind='0.0.0.0',
                        rgb_topic='/camera/camera/color/image_raw',
                        detections_topic='/track_fly/detector/detections',
                        measurements_topic='/track_fly/mono/measurements',
                        target_topic='/track_fly/tracker/target',
                        selection_topic='/track_fly/select',
                        shadow_status_topic='/track_fly/shadow/status',
                        vehicle_status_topic='/track_fly/vehicle/status',
                        camera_status_topic='/track_fly/camera/status',
                        lidar_status_topic='/track_fly/lidar/status',
                        console_status_topic='/track_fly/console/status',
                        replay_status_topic='/track_fly/replay/status',
                        lio_status_topic='/track_fly/lio/status',
                        map_topic='/track_fly/shadow/map', stream_fps=12., jpeg_quality=70)
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        self._active = self.get_parameter('enabled').value is True
        if not self._active:
            self.get_logger().info('Dashboard disabled')
            return
        p = self.p = {name: self.get_parameter(name).value for name in defaults}
        import cv2
        self.cv2 = cv2
        self._lock = threading.Lock()
        self._rgb = self._boxes = self._measurements = self._target = self._grid = None
        self._json = {}                    # name -> (received monotonic, dict)
        self._rates = {name: Rate() for name in ('camera', 'detector', 'measurements', 'tracker',
                                                 'shadow', 'map')}
        self._select_message = None
        self.select_pub = self.create_publisher(String, p['selection_topic'], 1)
        self.create_subscription(Image, p['rgb_topic'], self.on_rgb, qos_profile_sensor_data)
        self.create_subscription(Detection2DArray, p['detections_topic'], self.on_detections, 3)
        self.create_subscription(String, p['measurements_topic'], self.on_measurements, 3)
        self.create_subscription(String, p['target_topic'], self.on_target, 3)
        self.create_subscription(OccupancyGrid, p['map_topic'], self.on_map, 1)
        for name in ('shadow_status', 'vehicle_status', 'camera_status', 'lidar_status', 'console_status',
                     'replay_status', 'lio_status'):
            self.create_subscription(String, p[name+'_topic'],
                                     lambda msg, name=name: self.on_json(name, msg), 5)
        self._server = ThreadingHTTPServer((p['bind'], int(p['port'])), self._handler())
        self._server.daemon_threads = True
        self._thread = threading.Thread(target=self._server.serve_forever, name='dashboard-http',
                                        daemon=True)
        self._thread.start()
        self.get_logger().info(f"Dashboard on http://{p['bind']}:{p['port']}/")

    # ---- ROS inputs ---------------------------------------------------------------
    def on_rgb(self, msg):
        if msg.encoding not in ('rgb8', 'bgr8') or msg.step < 3*msg.width:
            return
        pixels = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step)[:, :3*msg.width]
        pixels = pixels.reshape(msg.height, msg.width, 3)
        if msg.encoding == 'bgr8':
            pixels = pixels[:, :, ::-1]
        with self._lock:
            self._rgb = (time.monotonic(), np.ascontiguousarray(pixels))
        self._rates['camera'].tick()

    def on_detections(self, msg):
        boxes = []
        for det in msg.detections[:64]:
            c = det.bbox.center.position
            score = max((h.hypothesis.score for h in det.results), default=0.)
            boxes.append((c.x-det.bbox.size_x/2, c.y-det.bbox.size_y/2,
                          c.x+det.bbox.size_x/2, c.y+det.bbox.size_y/2, score))
        with self._lock:
            self._boxes = (time.monotonic(), boxes)
        self._rates['detector'].tick()

    def on_measurements(self, msg):
        try:
            data = json.loads(msg.data)
            items = []
            for item in data['measurements']:
                position = item.get('position')
                origin = item.get('bearing_origin')
                rng = (None if position is None or origin is None else
                       math.hypot(position[0]-origin[0], position[1]-origin[1]))
                variance = item.get('position_variance') or [0., 0., 0.]
                statuses = data.get('geometry_status') or []
                items.append({'box': [float(v) for v in item['box']], 'position': position,
                              'confidence': float(item['confidence']), 'range_m': rng,
                              'sigma_m': math.sqrt(max(float(v) for v in variance[:2])),
                              'range_source': item.get('range_source') or '',
                              'geometry_status': statuses[len(items)] if len(items) < len(statuses) else None,
                              'bearing_origin': origin, 'bearing_direction': item.get('bearing_direction')})
            batch = (time.monotonic(), int(data['stamp_ns']), items)
        except (ValueError, KeyError, TypeError):
            return
        with self._lock:
            self._measurements = batch
        self._rates['measurements'].tick()

    def on_target(self, msg):
        try:
            data = json.loads(msg.data)
        except ValueError:
            return
        target = data.get('target')
        summary = {'selected': target is not None, 'status': target['status'] if target else None,
                   'reason': data.get('reason'), 'stream_fresh': data.get('measurement_stream_fresh'),
                   'x': target['position'][0] if target else None,
                   'y': target['position'][1] if target else None,
                   'search_active': data.get('selected_person_search_active'),
                   'search_radius_m': data.get('selected_person_search_radius_m'),
                   'lidar_updates': data.get('lidar_updates'), 'lidar_note': data.get('lidar_note'),
                   'bearing_updates': data.get('bearing_updates'),
                   'association_outcome': data.get('association_outcome')}
        with self._lock:
            self._target = (time.monotonic(), summary)
        self._rates['tracker'].tick()

    def on_map(self, msg):
        cells = np.frombuffer(msg.data, np.int8).reshape(msg.info.height, msg.info.width)
        with self._lock:
            self._grid = {'cells': cells, 'resolution': msg.info.resolution,
                          'origin': (msg.info.origin.position.x, msg.info.origin.position.y),
                          'width': msg.info.width, 'height': msg.info.height}
        self._rates['map'].tick()

    def on_json(self, name, msg):
        try:
            data = json.loads(msg.data)
        except ValueError:
            return
        with self._lock:
            self._json[name] = (time.monotonic(), data)
        if name == 'shadow_status':
            self._rates['shadow'].tick()

    # ---- views --------------------------------------------------------------------
    def _fresh(self, item, limit=1.5):
        return item is not None and time.monotonic()-item[0] <= limit

    def camera_jpeg(self):
        with self._lock:
            rgb, boxes, batch, target = self._rgb, self._boxes, self._measurements, self._target
            shadow = self._json.get('shadow_status')
        if not self._fresh(rgb):
            frame = np.full((480, 640, 3), 30, np.uint8)
            self.cv2.putText(frame, 'no camera image', (200, 240), self.cv2.FONT_HERSHEY_SIMPLEX, .8,
                             (200, 200, 200), 2, self.cv2.LINE_AA)
        else:
            frame = render_camera(
                self.cv2, rgb[1], boxes[1] if self._fresh(boxes, .6) else None,
                batch[2] if self._fresh(batch, .6) else None,
                target[1] if self._fresh(target) and target[1]['selected'] else None,
                shadow[1] if self._fresh(shadow) else None)
        ok, data = self.cv2.imencode('.jpg', frame, [self.cv2.IMWRITE_JPEG_QUALITY, int(self.p['jpeg_quality'])])
        return data.tobytes() if ok else b''

    def map_jpeg(self):
        with self._lock:
            grid = self._grid
            shadow = self._json.get('shadow_status')
        image = render_map(self.cv2, grid, shadow[1] if self._fresh(shadow) else None)
        ok, data = self.cv2.imencode('.jpg', image, [self.cv2.IMWRITE_JPEG_QUALITY, 80])
        return data.tobytes() if ok else b''

    def state(self):
        now = time.monotonic()
        with self._lock:
            out = {name: ({'age_s': now-item[0], **item[1]}) for name, item in self._json.items()}
            target = self._target
            batch = self._measurements
            message = self._select_message
        out['tracker'] = None if target is None else {'age_s': now-target[0], **target[1]}
        out['candidates'] = (0 if batch is None or now-batch[0] > 1. else len(batch[2]))
        # How the selected person's range was obtained in the latest image (None: not ranged).
        out['target_range_source'] = None
        if (batch is not None and now-batch[0] <= 1. and target is not None and target[1].get('selected') and
                target[1].get('x') is not None):
            index = _target_index(batch[2], target[1])
            if index is not None:
                out['target_range_source'] = batch[2][index].get('range_source') or None
        out['rates'] = {name: rate.summary() for name, rate in self._rates.items()}
        out['select_message'] = message
        out['server_time'] = time.time()
        return out

    def select(self, x, y):
        """Publish the one-time operator selection for the person under pixel (x, y)."""
        with self._lock:
            batch = self._measurements
        if batch is None or time.monotonic()-batch[0] > 1.:
            message = 'no fresh person measurement to select from'
        else:
            message = selection_check(batch[2], x, y)
            if message is None:
                index = find_box(batch[2], x, y)
                out = String()
                out.data = json.dumps({'schema': 'track_fly.selection.v1', 'stamp_ns': batch[1],
                                       'index': index})
                self.select_pub.publish(out)
                source = RANGE_WORDS.get(batch[2][index].get('range_source') or '', 'image')
                message = f"selected person #{index} (range from {source}, ±{batch[2][index]['sigma_m']:.1f} m)"
        with self._lock:
            self._select_message = message
        return message

    # ---- HTTP ---------------------------------------------------------------------
    def _handler(self):
        node = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def _send(self, code, kind, body):
                self.send_response(code)
                self.send_header('Content-Type', kind)
                self.send_header('Content-Length', str(len(body)))
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                self.wfile.write(body)

            def _stream(self, producer, fps):
                self.send_response(200)
                self.send_header('Content-Type', 'multipart/x-mixed-replace; boundary=trackflyframe')
                self.send_header('Cache-Control', 'no-store')
                self.end_headers()
                period = 1./fps
                try:
                    while True:
                        started = time.monotonic()
                        data = producer()
                        self.wfile.write(BOUNDARY + b'\r\nContent-Type: image/jpeg\r\nContent-Length: ' +
                                         str(len(data)).encode() + b'\r\n\r\n' + data + b'\r\n')
                        time.sleep(max(.005, period-(time.monotonic()-started)))
                except (BrokenPipeError, ConnectionResetError, OSError):
                    pass

            def do_GET(self):
                path = self.path.split('?')[0]
                if path == '/':
                    self._send(200, 'text/html; charset=utf-8', PAGE.encode())
                elif path == '/state.json':
                    self._send(200, 'application/json',
                               json.dumps(node.state(), default=str).encode())
                elif path == '/camera.mjpg':
                    self._stream(node.camera_jpeg, max(1., min(30., float(node.p['stream_fps']))))
                elif path == '/map.mjpg':
                    self._stream(node.map_jpeg, 4.)
                elif path == '/camera.jpg':
                    self._send(200, 'image/jpeg', node.camera_jpeg())
                elif path == '/map.jpg':
                    self._send(200, 'image/jpeg', node.map_jpeg())
                else:
                    self._send(404, 'text/plain', b'not found')

            def do_POST(self):
                if self.path != '/select':
                    return self._send(404, 'text/plain', b'not found')
                try:
                    length = int(self.headers.get('Content-Length', '0'))
                    body = json.loads(self.rfile.read(min(length, 4096)) or b'{}')
                    message = node.select(float(body['x']), float(body['y']))
                except (ValueError, KeyError, TypeError):
                    return self._send(400, 'application/json', b'{"message": "bad request"}')
                self._send(200, 'application/json', json.dumps({'message': message}).encode())

        return Handler

    def destroy_node(self):
        if getattr(self, '_active', False):
            # serve_forever polls every 0.5 s; streaming handlers are daemon
            # threads and end with the process.
            self._server.shutdown()
            self._server.server_close()
        return super().destroy_node()


def main(args=None):
    """Spin with tolerance: one undecodable message must not take the display down.

    Seen once in a simulator session: rclpy raised "Unable to convert call
    argument to Python object" while taking a message, which ends
    ``rclpy.spin``. A display node should log that and carry on.
    """
    import rclpy
    from rclpy.executors import ExternalShutdownException

    rclpy.init(args=args)
    node = None
    try:
        node = Dashboard()
        failures = 0
        while rclpy.ok():
            try:
                rclpy.spin_once(node, timeout_sec=.2)
            except (KeyboardInterrupt, ExternalShutdownException):
                break
            except Exception as exc:                 # noqa: BLE001 - display only, keep serving
                failures += 1
                if failures <= 5 or failures % 100 == 0:
                    node.get_logger().warning(f'dashboard input skipped ({failures}): {exc}')
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        import signal
        for number in (signal.SIGINT, signal.SIGTERM):
            signal.signal(number, signal.SIG_IGN)     # a repeated signal must not interrupt cleanup
        if node is not None:
            node.destroy_node()
        rclpy.try_shutdown()
