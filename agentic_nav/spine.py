"""The spine: Track Fly's state, LiDAR and person-tracking topics as inputs of the navigation core.

Track Fly (track_fly/, ROS 2 nodes) is the stack's lower half. It turns the raw sensors into things
that have been checked: a vehicle pose that says when it jumped or cannot be trusted (the autopilot's,
or FAST-LIO2's with no GPS), LiDAR points moved one by one with the vehicle's motion, the ground height
the LiDAR measures, and the person the operator chose, tracked through occlusion. This module reads
those topics and nothing else of ROS:

  /track_fly/vehicle/odometry   nav_msgs/Odometry   track_fly_world -> base_link (ENU / FLU), validated
  /track_fly/vehicle/status     std_msgs/String     health, armed/mode, estimator resets (JSON)
  /track_fly/lio/status         std_msgs/String     FAST-LIO2: health, difference to the autopilot (JSON)
  /track_fly/lidar/world_cloud  sensor_msgs/PointCloud2   world-frame points of one scan (deskewed)
  /track_fly/lidar/sensor_origin geometry_msgs/PointStamped  the LiDAR in the world at that scan
  /track_fly/lidar/ground       std_msgs/String     ground height around the vehicle (JSON)
  /track_fly/tracker/target     std_msgs/String     the followed person (JSON, track_fly.target.v1)
  /track_fly/<mono|rgbd>/measurements  std_msgs/String   every person seen in one image, with range
  /track_fly/shadow/status, /track_fly/shadow/cmd_vel     the follower's proposal (state, velocity)

and writes two: /track_fly/select (which person to follow) and /track_fly/goal (planner.backend super: the point
SUPER is to fly to, track_fly.goal.v1, repeated by agentic_nav/super_goal.py as Track Fly requires). Neither is a
command: Track Fly only proposes, and this stack's gate and link decide what is sent.

`Spine` owns the ROS node. `SpineLink` is the stack's flight-controller link on top of it: poses come
from the validated odometry, the live gate is MAVROS's (inherited) plus two rules of its own: no
commanding on an unhealthy pose, and none while the pose is FAST-LIO2's, whose frame is not the
autopilot's. `SpineLidar` hands the world-frame scans to the voxel map.
"""
from __future__ import annotations

import json
import math
import threading
import time
from collections import deque
from dataclasses import dataclass, replace

import numpy as np

from .fc_link import MavrosLink
from .geometry import Pose, PoseBuffer, quat_to_R
from .lidar import LidarSourceBase

NS = "/track_fly"
WORLD_FRAME, BODY_FRAME = "track_fly_world", "base_link"


# ------------------------------------------------------------------------------------------ plain data
@dataclass
class WorldCloud:
    """One LiDAR scan already in the world frame (Track Fly's livox_adapter)."""
    xyz: np.ndarray            # (N, 3) float32, world
    origin: np.ndarray         # (3,) the LiDAR's position in the world for this scan
    stamp: float               # host epoch seconds
    seq: int


@dataclass
class PersonTarget:
    """The followed person as the tracker reports them (track_fly.target.v1)."""
    stamp: float               # of the estimate, host epoch seconds
    received: float
    position: np.ndarray       # world xyz
    velocity: np.ndarray
    sigma_m: float
    track_id: int
    status: str                # acquiring | tracking | predicted | lost
    last_observed: float
    reason: str
    stream_fresh: bool

    def as_dict(self):
        return {"position": [round(float(v), 3) for v in self.position],
                "velocity": [round(float(v), 3) for v in self.velocity], "sigma_m": round(self.sigma_m, 2),
                "track_id": self.track_id, "status": self.status, "reason": self.reason,
                "age_s": round(time.time() - self.received, 2),
                "seen_s_ago": round(time.time() - self.last_observed, 2), "stream_fresh": self.stream_fresh}


@dataclass
class FollowerProposal:
    """What Track Fly's SUPER follower would do now (track_fly/ros_super_follow.py), in the world frame."""
    received: float
    state: str                 # INHIBIT | NO_TARGET | SEARCH | RETREAT | HOLD | FOLLOW | AT_VIEWPOINT
    reason: str
    velocity_w: np.ndarray     # m/s, world ENU
    yaw_rate: float            # rad/s
    intent: dict | None = None
    path: list | None = None
    search: dict | None = None
    goal_source: str = "person"          # the source in use now: person | external (goal_source both switches)
    external_goal: dict | None = None    # {goal: {id, xyz, ...}, age_s, note, arrived, ...} with an external source
    details: dict | None = None          # the proposal's details (goal_distance_m, arrived, reference_error_m, ...)
    geofence: dict | None = None         # Track Fly's own fence: {center, radius_m, min_z_m, max_z_m} or None
    path_xyz: list | None = None         # SUPER's committed trajectory, sampled (world xyz)


def parse_target(text: str, received: float) -> PersonTarget | None:
    """The tracker's JSON as a PersonTarget; None when no person is selected or the message is unusable."""
    try:
        data = json.loads(text)
        t = data.get("target")
        if data.get("schema") != "track_fly.target.v1" or not isinstance(t, dict):
            return None
        if data.get("frame") != WORLD_FRAME or t.get("frame") != WORLD_FRAME:
            return None
        pos, vel = np.asarray(t["position"], float), np.asarray(t["velocity"], float)
        var = np.asarray(t["position_variance"], float)
        if pos.shape != (3,) or vel.shape != (3,) or not (np.isfinite(pos).all() and np.isfinite(vel).all()):
            return None
        if t["status"] not in ("acquiring", "tracking", "predicted", "lost"):
            return None
        return PersonTarget(float(t["stamp_ns"]) * 1e-9, received, pos, vel, float(math.sqrt(max(var[:2].max(), 0.0))),
                            int(t["track_id"]), str(t["status"]), float(t["last_observed_ns"]) * 1e-9,
                            str(data.get("reason") or ""), bool(data.get("measurement_stream_fresh")))
    except (ValueError, KeyError, TypeError):
        return None


def parse_measurements(text: str) -> tuple[int, list] | None:
    """One image's people: (stamp_ns, [{box, position, confidence, sigma_m, range_source}])."""
    try:
        data = json.loads(text)
        stamp, out = int(data["stamp_ns"]), []
        for item in data["measurements"]:
            pos = item.get("position")
            var = item.get("position_variance") or [0.0, 0.0, 0.0]
            out.append({"box": [float(v) for v in item["box"]],
                        "position": None if pos is None else [float(v) for v in pos],
                        "confidence": float(item["confidence"]),
                        "sigma_m": float(math.sqrt(max(float(v) for v in var[:2]))),
                        "range_source": item.get("range_source") or ""})
        return stamp, out
    except (ValueError, KeyError, TypeError):
        return None


def reset_transform(status: dict):
    """(yaw_rad, pivot_xyz, to_xyz) of the last estimator reset in a vehicle status, or None when it does not
    say how the frame moved (the pose then has no usable relation to what was built before)."""
    reset = (status.get("odometry") or {}).get("last_reset") if isinstance(status, dict) else None
    if not isinstance(reset, dict):
        return None
    try:
        yaw = float(reset["yaw_rad"])
        pivot = np.asarray(reset["pivot"], float)
        to = np.asarray(reset["to"], float)
    except (KeyError, TypeError, ValueError):
        return None
    if pivot.shape != (3,) or to.shape != (3,) or not (np.isfinite(pivot).all() and np.isfinite(to).all()) \
            or not math.isfinite(yaw) or abs(yaw) > math.pi:
        return None
    return yaw, pivot, to


def reframe_xy(xy, reset):
    """A world point built before an estimator reset, in the frame after it: to + Rz(yaw) (p - pivot)."""
    yaw, pivot, to = reset
    c, s = math.cos(yaw), math.sin(yaw)
    p = np.asarray(xy, float)
    d = p[:2] - pivot[:2]
    out = np.array([to[0] + c * d[0] - s * d[1], to[1] + s * d[0] + c * d[1]])
    if p.shape[0] > 2:
        return np.array([out[0], out[1], p[2] + to[2] - pivot[2]])
    return out


# ------------------------------------------------------------------------------------------ the node
class Spine:
    """Subscriber node on Track Fly's topics (plus the selection publisher). Thread-safe getters."""

    def __init__(self, ns: str = NS, measurements: str = "mono", node_name: str = "agentic_nav_spine"):
        self.ns = ns.rstrip("/")
        self.measurements_topic = f"{self.ns}/{measurements}/measurements"
        self.node_name = node_name
        self.node = None
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._cloud_cond = threading.Condition()
        self._cloud: WorldCloud | None = None
        self._origins: dict = {}                     # stamp_ns -> origin, a few
        self._pending_cloud = None                   # (stamp_ns, xyz) waiting for its origin
        self._vehicle_status = None                  # (received, dict)
        self._lio_status = None
        self._lidar_status = None
        self._ground = None                          # (received, z)
        self._target = None                          # PersonTarget or (received, None)
        self._target_t = 0.0
        self._batches: deque = deque(maxlen=60)      # (stamp_ns, received, [items])
        self._follower: FollowerProposal | None = None
        self._cmd = None                             # (received, vx_flu, vy_flu, vz, yaw_rate)
        self._reset_count = None
        self._last_pose_ok = 0.0                     # arrival time of the last pose with a plausible stamp
        self._last_late = 0.0                        # arrival time of the last pose that came too late
        self.on_odometry = None                      # callback(Pose)
        self.on_reset = None                         # callback(reset or None, status dict)
        self.counts = {"odometry": 0, "clouds": 0, "status": 0, "targets": 0, "batches": 0, "follower": 0,
                       "rejected": 0, "selections": 0}
        self.cloud_rate = 0.0
        self._cr = (time.time(), 0)
        self.error = None

    # ---- lifecycle -------------------------------------------------------------------------
    def start(self):
        import rclpy
        from geometry_msgs.msg import PointStamped, TwistStamped
        from nav_msgs.msg import Odometry
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import PointCloud2
        from std_msgs.msg import String
        if not rclpy.ok():
            rclpy.init()
        n = self.node = rclpy.create_node(self.node_name, enable_rosout=False, start_parameter_services=False)
        self._String = String
        n.create_subscription(Odometry, f"{self.ns}/vehicle/odometry", self._on_odometry, qos_profile_sensor_data)
        n.create_subscription(String, f"{self.ns}/vehicle/status", self._on_vehicle_status, 5)
        n.create_subscription(String, f"{self.ns}/lio/status", lambda m: self._on_json("_lio_status", m), 5)
        n.create_subscription(String, f"{self.ns}/lidar/status", lambda m: self._on_json("_lidar_status", m), 5)
        n.create_subscription(PointCloud2, f"{self.ns}/lidar/world_cloud", self._on_cloud, qos_profile_sensor_data)
        n.create_subscription(PointStamped, f"{self.ns}/lidar/sensor_origin", self._on_origin, qos_profile_sensor_data)
        n.create_subscription(String, f"{self.ns}/lidar/ground", self._on_ground, 5)
        n.create_subscription(String, f"{self.ns}/tracker/target", self._on_target, 3)
        n.create_subscription(String, self.measurements_topic, self._on_measurements, 3)
        n.create_subscription(String, f"{self.ns}/shadow/status", self._on_follower_status, 5)
        n.create_subscription(TwistStamped, f"{self.ns}/shadow/cmd_vel", self._on_cmd, 10)
        self._select_pub = n.create_publisher(String, f"{self.ns}/select", 1)
        self._goal_pub = n.create_publisher(String, f"{self.ns}/goal", 5)
        self._exec = SingleThreadedExecutor()
        self._exec.add_node(n)
        self._thread = threading.Thread(target=self._spin, daemon=True, name="spine")
        self._thread.start()
        return self

    def _spin(self):
        while not self._stop.is_set():
            try:
                self._exec.spin_once(timeout_sec=0.1)
            except Exception as exc:                # executor/context shut down underneath us
                if not self._stop.is_set():
                    self.error = repr(exc)
                    time.sleep(0.1)

    def stop(self):
        self._stop.set()
        if getattr(self, "_thread", None):
            self._thread.join(timeout=2)
        if self.node is not None:
            try:
                self._exec.shutdown()
                self.node.destroy_node()
            except Exception:
                pass
            self.node = None

    # ---- callbacks -------------------------------------------------------------------------
    @staticmethod
    def _stamp(header) -> float:
        return header.stamp.sec + header.stamp.nanosec * 1e-9

    def _on_odometry(self, msg):
        if msg.header.frame_id != WORLD_FRAME or msg.child_frame_id != BODY_FRAME:
            self.counts["rejected"] += 1
            return
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        vals = (p.x, p.y, p.z, q.x, q.y, q.z, q.w)
        if not all(math.isfinite(v) for v in vals) or abs(q.x * q.x + q.y * q.y + q.z * q.z + q.w * q.w - 1.0) > 1e-3:
            self.counts["rejected"] += 1
            return
        now = time.time()
        stamp = self._stamp(msg.header)
        if not -0.05 <= now - stamp <= 0.5:
            # A pose more than 0.5 s late (or from the future) is dropped, not restamped: given the arrival time it
            # would become the newest pose with an old position, and the pose buffer then drops the fresh ones after
            # it (simulated under load: a 7.8 m/s speed spike, and the gate's braking check reached 22 m ahead).
            # Only when every pose has been off for 2 s (a recording with its own clock) is the arrival time used.
            self.counts["late"] = self.counts.get("late", 0) + 1
            self._last_late = now
            if now - self._last_pose_ok < 2.0:
                return
            stamp = now
        else:
            self._last_pose_ok = now
        pose = Pose(stamp, np.array([p.x, p.y, p.z]), quat_to_R((q.w, q.x, q.y, q.z)))
        self.counts["odometry"] += 1
        if self.on_odometry is not None:
            self.on_odometry(pose)

    def poses_on_arrival_clock(self) -> bool:
        """True while the poses are stamped with their arrival time (every pose for 2 s came more than 0.5 s late or
        from the future): right for a recording with its own clock, but their age is then unknown, so the live gate
        refuses to command with them (SpineLink._vehicle_gate)."""
        now = time.time()
        return now - self._last_late < 1.0 and now - self._last_pose_ok >= 2.0

    def _on_vehicle_status(self, msg):
        try:
            data = json.loads(msg.data)
        except ValueError:
            self.counts["rejected"] += 1
            return
        if not isinstance(data, dict) or data.get("schema") != "track_fly.vehicle_status.v1":
            self.counts["rejected"] += 1
            return
        self.counts["status"] += 1
        resets = (data.get("odometry") or {}).get("reset_count")
        fire = None
        with self._lock:
            self._vehicle_status = (time.time(), data)
            if type(resets) is int:
                if self._reset_count is not None and resets != self._reset_count:
                    fire = reset_transform(data)
                    fire = (fire,)
                self._reset_count = resets
        if fire is not None and self.on_reset is not None:
            self.on_reset(fire[0], data)

    def _on_json(self, attr, msg):
        try:
            data = json.loads(msg.data)
        except ValueError:
            return
        if isinstance(data, dict):
            with self._lock:
                setattr(self, attr, (time.time(), data))

    def _on_origin(self, msg):
        if msg.header.frame_id != WORLD_FRAME:
            return
        key = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        with self._lock:
            self._origins[key] = np.array([msg.point.x, msg.point.y, msg.point.z])
            while len(self._origins) > 16:
                self._origins.pop(next(iter(self._origins)))
            pending = self._pending_cloud
        if pending is not None and pending[0] == key:
            self._publish_cloud(*pending)

    def _on_cloud(self, msg):
        if msg.header.frame_id != WORLD_FRAME or msg.point_step < 12 or msg.is_bigendian:
            self.counts["rejected"] += 1
            return
        n = msg.width * msg.height
        offsets = {f.name: f.offset for f in msg.fields if f.name in ("x", "y", "z") and f.datatype == 7}
        if n == 0 or len(offsets) != 3 or len(msg.data) < n * msg.point_step:
            if n:
                self.counts["rejected"] += 1
            return
        raw = np.frombuffer(msg.data, np.uint8, count=n * msg.point_step).reshape(n, msg.point_step)
        xyz = np.stack([raw[:, offsets[k]:offsets[k] + 4].copy().view("<f4")[:, 0] for k in ("x", "y", "z")], axis=1)
        key = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        self._publish_cloud(key, xyz)

    def _publish_cloud(self, key, xyz):
        with self._lock:
            origin = self._origins.get(key)
            self._pending_cloud = None if origin is not None else (key, xyz)
        if origin is None:                           # the origin of this scan has not arrived yet
            return
        stamp = key * 1e-9
        if abs(time.time() - stamp) > 5.0:
            # A source on its own clock (Gazebo's simulated time, a recording): the scan is stamped on arrival, as the
            # poses are (_on_odometry). Seconds off the system clock it would age the map at once.
            stamp = time.time()
            self.counts["clouds_restamped"] = self.counts.get("clouds_restamped", 0) + 1
        with self._cloud_cond:
            seq = 0 if self._cloud is None else self._cloud.seq + 1
            self._cloud = WorldCloud(xyz, origin, stamp, seq)
            self._cloud_cond.notify_all()
        self.counts["clouds"] += 1
        t, k = self._cr
        now = time.time()
        if now - t >= 2.0:
            self.cloud_rate = round((self.counts["clouds"] - k) / (now - t), 1)
            self._cr = (now, self.counts["clouds"])

    def _on_ground(self, msg):
        try:
            data = json.loads(msg.data)
            z = float(data["z_m"])
        except (ValueError, KeyError, TypeError):
            return
        if data.get("schema") == "track_fly.ground.v1" and math.isfinite(z):
            with self._lock:
                self._ground = (time.time(), z, float(data.get("spread_m") or 0.0))

    def _on_target(self, msg):
        now = time.time()
        target = parse_target(msg.data, now)
        with self._lock:
            self._target, self._target_t = target, now
        self.counts["targets"] += 1

    def _on_measurements(self, msg):
        parsed = parse_measurements(msg.data)
        if parsed is None:
            self.counts["rejected"] += 1
            return
        with self._lock:
            self._batches.append((parsed[0], time.time(), parsed[1]))
        self.counts["batches"] += 1

    def _on_follower_status(self, msg):
        try:
            data = json.loads(msg.data)
            wv = np.asarray(data["world_velocity"], float)
            prop = FollowerProposal(time.time(), str(data["state"]), str(data.get("reason") or ""), wv,
                                    float(data["command"]["yaw_rate_rad_s"]), data.get("intent"), data.get("path"),
                                    data.get("search"), str(data.get("goal_source") or "person"),
                                    data.get("external_goal"), data.get("details"), data.get("geofence"),
                                    data.get("path_xyz"))
        except (ValueError, KeyError, TypeError):
            self.counts["rejected"] += 1
            return
        if wv.shape != (3,) or not np.isfinite(wv).all() or not math.isfinite(prop.yaw_rate):
            self.counts["rejected"] += 1
            return
        with self._lock:
            self._follower = prop
        self.counts["follower"] += 1

    def _on_cmd(self, msg):
        v, w = msg.twist.linear, msg.twist.angular
        vals = (v.x, v.y, v.z, w.z)
        if all(math.isfinite(x) for x in vals):
            with self._lock:
                self._cmd = (time.time(),) + vals

    # ---- getters ---------------------------------------------------------------------------
    def vehicle_status(self, max_age_s: float = 1.5):
        """(status dict, age_s) or (None, age) when missing or stale."""
        with self._lock:
            item = self._vehicle_status
        if item is None:
            return None, math.inf
        age = time.time() - item[0]
        return (item[1] if age <= max_age_s else None), age

    def lio_status(self, max_age_s: float = 2.0):
        with self._lock:
            item = self._lio_status
        return item[1] if item is not None and time.time() - item[0] <= max_age_s else None

    def lidar_status(self, max_age_s: float = 3.0):
        with self._lock:
            item = self._lidar_status
        return item[1] if item is not None and time.time() - item[0] <= max_age_s else None

    def ground_z(self, max_age_s: float = 2.0):
        """The ground height the LiDAR measures around the vehicle (world z), or None when not fresh."""
        with self._lock:
            item = self._ground
        return item[1] if item is not None and time.time() - item[0] <= max_age_s else None

    def target(self, max_age_s: float = 1.0) -> PersonTarget | None:
        with self._lock:
            t, when = self._target, self._target_t
        return t if t is not None and time.time() - when <= max_age_s else None

    def tracker_alive(self, max_age_s: float = 1.5) -> bool:
        with self._lock:
            return time.time() - self._target_t <= max_age_s

    def batches(self):
        with self._lock:
            return list(self._batches)

    def latest_batch(self, max_age_s: float = 1.0):
        with self._lock:
            b = self._batches[-1] if self._batches else None
        return b if b is not None and time.time() - b[1] <= max_age_s else None

    def people_xy(self, max_age_s: float = 1.0, lost_keep_s: float = 10.0) -> list:
        """World xy of every person ranged in the newest image, plus the followed person's estimate, also for
        lost_keep_s after the tracker lost them (for the gate's keep-out: a person walking up to the vehicle is
        lost first, when they no longer fit in the image; seen in simulation, 0.12 m)."""
        out = []
        b = self.latest_batch(max_age_s)
        if b is not None:
            out += [np.asarray(m["position"][:2], float) for m in b[2] if m["position"] is not None]
        t = self.target(max_age_s)
        if t is not None and (t.status != "lost" or time.time() - t.last_observed <= lost_keep_s):
            out.append(t.position[:2].copy())
        return out

    def people_for_map(self, stamp: float, base_m: float = 0.6, max_age_s: float = 1.0) -> list:
        """(xy, radius) of the people measured now, placed for a sensor time `stamp`: returns from them are kept
        out of the static map. The followed person is moved along their estimated velocity to that time; the
        radius is base_m plus the estimate's uncertainty (at most 0.5 m). Lost estimates are not used (where the
        person is not, a real obstacle could be hidden)."""
        out = []
        b = self.latest_batch(max_age_s)
        if b is not None:
            out += [(np.asarray(m["position"][:2], float), base_m + min(m["sigma_m"], 0.5))
                    for m in b[2] if m["position"] is not None]
        t = self.target(max_age_s)
        if t is not None and t.status != "lost":
            dt = float(np.clip(stamp - t.stamp, -0.5, 1.0))
            out.append((t.position[:2] + t.velocity[:2] * dt, base_m + min(t.sigma_m, 0.5)))
        return out

    def follower(self, yaw: float | None = None, max_age_s: float = 0.6) -> FollowerProposal | None:
        """The follower's newest proposal. The 20 Hz command (body frame) refreshes the 5 Hz status's velocity
        when the vehicle's heading is given."""
        with self._lock:
            prop, cmd = self._follower, self._cmd
        now = time.time()
        if prop is None or now - prop.received > max_age_s:
            return None
        if cmd is not None and yaw is not None and now - cmd[0] <= 0.3 and cmd[0] >= prop.received:
            c, s = math.cos(yaw), math.sin(yaw)
            vw = np.array([c * cmd[1] - s * cmd[2], s * cmd[1] + c * cmd[2], cmd[3]])
            return replace(prop, received=cmd[0], velocity_w=vw, yaw_rate=cmd[4])
        return prop

    def wait_cloud(self, seq: int, timeout: float = 1.0) -> WorldCloud | None:
        with self._cloud_cond:
            ok = self._cloud_cond.wait_for(lambda: self._cloud is not None and self._cloud.seq > seq, timeout)
            return self._cloud if ok else None

    # ---- the one output --------------------------------------------------------------------
    def select_person(self, batch_stamp_ns: int, index: int) -> bool:
        """Tell the tracker which person of an image batch to follow (the dashboard's click does the same)."""
        if self.node is None:
            return False
        out = self._String()
        out.data = json.dumps({"schema": "track_fly.selection.v1", "stamp_ns": int(batch_stamp_ns), "index": int(index)})
        self._select_pub.publish(out)
        self.counts["selections"] += 1
        return True

    def send_goal(self, goal_id: str, xyz, yaw: float | None = None) -> bool:
        """The point Track Fly's SUPER follower is to fly to (goal_source external / both): world frame, the
        vehicle's position (base_link). It counts only while repeated (super_goal.py does, at heartbeat_hz)."""
        xyz = [float(v) for v in xyz]
        if len(xyz) != 3 or not all(math.isfinite(v) for v in xyz) or (yaw is not None and not math.isfinite(yaw)):
            raise ValueError("a goal needs a finite x, y, z (and yaw)")
        return self._publish_goal({"id": str(goal_id), "xyz": xyz, "yaw_rad": None if yaw is None else float(yaw)})

    def cancel_goal(self, goal_id: str = "*") -> bool:
        """Track Fly drops the goal at once (it would otherwise hold 2 s after the last repetition)."""
        return self._publish_goal({"id": str(goal_id), "cancel": True})

    def _publish_goal(self, fields: dict) -> bool:
        if self.node is None:
            return False
        with self._lock:
            stamp = max(time.time_ns(), getattr(self, "_goal_stamp", 0) + 1)    # strictly increasing
            self._goal_stamp = stamp
        out = self._String()
        out.data = json.dumps({"schema": "track_fly.goal.v1", "stamp_ns": stamp, "frame": WORLD_FRAME, **fields})
        self._goal_pub.publish(out)
        self.counts["goals"] = self.counts.get("goals", 0) + 1
        return True

    def info(self) -> dict:
        vs, age = self.vehicle_status()
        t = self.target()
        f = self.follower()
        od = (vs or {}).get("odometry") or {}
        return {"vehicle_status_age_s": None if not math.isfinite(age) else round(age, 2),
                "pose_source": None if vs is None else (vs.get("source") or "autopilot"),
                "pose_healthy": od.get("healthy"), "pose_reasons": (vs or {}).get("reasons"),
                "poses_on_arrival_clock": self.poses_on_arrival_clock(),
                "resets": od.get("reset_count"), "ground_z": self.ground_z(),
                "cloud_hz": self.cloud_rate, "target": None if t is None else t.as_dict(),
                "tracker_alive": self.tracker_alive(),
                "follower": None if f is None else {"state": f.state, "reason": f.reason, "goal_source": f.goal_source,
                                                    "speed_m_s": round(float(np.linalg.norm(f.velocity_w[:2])), 2)},
                "lio": self.lio_status(), "counts": dict(self.counts), "error": self.error}


# ------------------------------------------------------------------------------------------ the link
class SpineLink(MavrosLink):
    """Poses from Track Fly's validated odometry; vehicle state and the live gate from MAVROS as before.

    Shadow by default, exactly like the MAVROS link. Two extra conditions close the live gate: the pose
    must be healthy (Track Fly says why not: an estimator reset, a stale or slow stream, a LiDAR odometry
    with nothing to hold on to), and it must be the autopilot's own. FAST-LIO2's pose lives in a frame the
    autopilot knows nothing about, so a position setpoint computed in it would send the vehicle somewhere
    else; with that pose the stack plans, maps and shows what it would do, and commands nothing."""
    kind = "spine"

    def __init__(self, spine: Spine, ns="/mavros", mode="shadow", allow_live=False, lcfg=None, commanding=True):
        super().__init__(ns, mode, allow_live, lcfg=lcfg, commanding=commanding)
        self.spine = spine
        self.reset_listeners = []                 # callables(reset or None, status): the stack registers one
        self.resets = 0
        self.last_reset = None

    def start(self):
        super().start()
        self.spine.on_odometry = self._on_spine_pose
        self.spine.on_reset = self._on_spine_reset
        if self.spine.node is None:
            self.spine.start()
        return self

    def _on_pose(self, msg):
        """MAVROS's raw local position: not used. The validated odometry replaces it."""

    def _on_spine_pose(self, pose: Pose):
        self.poses.add(pose)
        self.counts["pose"] += 1

    def _on_spine_reset(self, reset, status):
        # Everything stamped before the jump is in the old frame: forget the pose history first.
        self.poses = PoseBuffer(span_s=10.0)
        self.resets += 1
        self.last_reset = {"t": time.time(), "known": reset is not None,
                           "kind": ((status.get("odometry") or {}).get("last_reset") or {}).get("kind")}
        for fn in list(self.reset_listeners):
            try:
                fn(reset, status)
            except Exception as exc:              # a listener must not take the ROS thread down
                self.error = f"reset listener: {exc!r}"

    def pose_health(self) -> tuple[bool, str]:
        """Is the pose usable right now, and if not, why (Track Fly's words)."""
        vs, age = self.spine.vehicle_status()
        if vs is None:
            return False, ("no vehicle status from Track Fly" if not math.isfinite(age)
                           else f"vehicle status is {age:.1f} s old")
        od = vs.get("odometry") or {}
        if od.get("healthy") is not True:
            reasons = vs.get("reasons") or ["vehicle pose is not healthy"]
            return False, str(reasons[0])
        return True, "ok"

    def pose_source(self) -> str | None:
        vs, _ = self.spine.vehicle_status()
        return None if vs is None else (vs.get("source") or "autopilot")

    def state(self):
        s = super().state()
        vs, age = self.spine.vehicle_status()
        if vs is not None:
            if self._state is None or time.time() - self._state_t > 2.0:   # no MAVROS state here: Track Fly's view
                s.update(connected=bool((vs.get("link") or {}).get("connected")), armed=bool(vs.get("armed")),
                         mode=vs.get("mode"))
            if s.get("battery") is None and vs.get("battery"):
                b = vs["battery"]
                s["battery"] = {"voltage": b.get("voltage_v"), "percentage": b.get("fraction")}
        ok, why = self.pose_health()
        s.update(pose_source=self.pose_source(), pose_healthy=ok, pose_reason=None if ok else why,
                 resets=self.resets)
        return s

    def _vehicle_gate(self):
        ok, why = self.pose_health()
        if not ok:
            return False, f"pose not usable: {why}"
        if self.spine.poses_on_arrival_clock():
            return False, ("Track Fly's poses arrive more than 0.5 s late (stamped on arrival, their real age unknown): "
                           "nothing is commanded with them")
        # Only the autopilot's own pose may drive commands (Track Fly's ardupilot / mavros_external vehicles, whose
        # status names no other source). Anything else is refused here, not only by the launcher.
        src = self.pose_source()
        if src == "lio":
            return False, ("the pose is FAST-LIO2's, whose frame is not the autopilot's: nothing can be commanded "
                           "with it (run it beside the autopilot pose: lio:=shadow)")
        if src == "bench":
            return False, ("the pose is Track Fly's fixed bench pose, not the vehicle's: nothing can be commanded "
                           "with it (start the flight profile: bash start_agentic_nav.sh flight)")
        if src != "autopilot":
            return False, f"the pose source {src!r} is not the autopilot's: nothing can be commanded with it"
        return super()._vehicle_gate()

    def info(self):
        d = super().info()
        d["spine"] = self.spine.info()
        d["last_reset"] = self.last_reset
        return d

    def stop(self):
        self.spine.on_odometry = self.spine.on_reset = None
        super().stop()


# ------------------------------------------------------------------------------------------ the LiDAR
class SpineLidar(LidarSourceBase):
    """Track Fly's world-frame LiDAR scans as a map sensor (the stack integrates them without a pose lookup)."""
    name = "spine"
    world_frame = True

    def __init__(self, spine: Spine):
        super().__init__()
        self.spine = spine
        self.state = "waiting for /track_fly/lidar/world_cloud"

    def wait_newer(self, seq, timeout=1.0):
        c = self.spine.wait_cloud(seq, timeout)
        if c is not None:
            self.state, self.n, self.last_points, self.rate_hz = "ready", c.seq + 1, len(c.xyz), self.spine.cloud_rate
            self.frame, self.clock = WORLD_FRAME, "header"
            self._latest = c
        return c

    def latest(self):
        return self._latest

    def info(self):
        d = super().info()
        ls = self.spine.lidar_status()
        if ls is not None:
            d["adapter"] = {k: ls.get(k) for k in ("streaming", "rate_hz", "returns", "points_out", "stamp_source",
                                                   "deskew", "deskewed", "deskew_fallbacks", "dropped_no_pose")}
        d["ground_z"] = self.spine.ground_z()
        return d


def world_cloud_rays(cloud: WorldCloud, max_range_m: float, max_points: int):
    """A world-frame scan as (endpoints, hit mask, origin) for VoxelMap.integrate. Returns beyond max_range_m
    become free-space rays cut there (no hit), as for the depth camera; the scan is thinned evenly to max_points."""
    xyz = cloud.xyz
    if len(xyz) > max_points:
        xyz = xyz[np.linspace(0, len(xyz) - 1, max_points).astype(int)]
    d = xyz.astype(np.float64) - cloud.origin
    r = np.linalg.norm(d, axis=1)
    ok = np.isfinite(r) & (r > 1e-3)
    d, r = d[ok], r[ok]
    hit = r <= max_range_m
    scale = np.where(hit, 1.0, max_range_m / np.maximum(r, 1e-6))
    return (cloud.origin + d * scale[:, None]).astype(np.float32), hit, cloud.origin
