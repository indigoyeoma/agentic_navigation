"""Flight-controller links. Every link gives poses (world ENU / body FLU) and vehicle state; only some
may send commands, and only through command_gate().

  NullLink       bench: the drone sits still at a configured pose; never commands anything
  MavlinkLink    an autopilot over MAVLink (pymavlink). Arming/takeoff/mode changes are refused unless the
                 autopilot proves it is a simulator (it has the SIM_SPEEDUP parameter); this project no longer
                 runs ArduPilot SITL (Gazebo is its only simulator, 30 November 2026), so in practice it reads.
  MavrosLink     the real drone through MAVROS on its NUC (ROS 2). Shadow by default: proposals go
                 to /agentic_nav/* topics only. Live publishing needs link.mode=live AND the operator
                 flag AND the pilot having armed + switched to GUIDED; it never arms or changes modes.

Pose time stamps are the Jetson's receive time: the NUC's and the simulator's clocks are not
synchronised to the Jetson's, and the link latency (a few ms) is far below the planning rates."""
from __future__ import annotations

import math
import os
import threading
import time
from collections import deque

import numpy as np

from .geometry import R_ENU_NED, R_FLU_FRD, Pose, PoseBuffer, rpy_to_R, wrap_pi

LIVE_ENV = "AGENTIC_NAV_ALLOW_LIVE"
MIN_LIVE_POSE_HZ = 10           # live commanding needs poses at least this often (mapping + interpolation)


class BaseLink:
    kind = "base"
    may_command = False          # class-level: can this link type ever move a vehicle

    def __init__(self, mode: str = "shadow"):
        self.mode = mode
        self.poses = PoseBuffer(span_s=10.0)
        self.counts = {"pose": 0, "sent": 0, "blocked": 0}
        self.last_gate = (False, "not evaluated")
        self.error = None

    def start(self):
        return self

    def stop(self):
        pass

    def latest_pose(self) -> Pose | None:
        return self.poses.latest()

    def pose_at(self, stamp: float):
        return self.poses.at(stamp)

    def state(self) -> dict:
        return {"connected": False, "armed": False, "mode": None, "landed": None, "battery": None}

    def command_gate(self) -> tuple[bool, str]:
        return False, f"{self.kind} link in {self.mode} mode does not command a vehicle"

    def gate_preview(self) -> tuple[bool, str]:
        """Would the vehicle-side conditions let a setpoint through if live commanding were enabled?
        (For shadow flight tests: shows when the drone would have accepted commands.)"""
        return self.command_gate()

    def send_setpoint(self, xyz_enu, yaw_enu, limits=None) -> bool:
        """Send one gated setpoint if the link's command gate is open. `limits` (MAVROS velocity interface only):
        {"xy": m/s, "down": m/s} caps from the stack's coast guard."""
        ok, why = self.command_gate()
        self.last_gate = (ok, why)
        if not ok:
            self.counts["blocked"] += 1
            return False
        self._send(np.asarray(xyz_enu, float), float(yaw_enu))
        self.counts["sent"] += 1
        return True

    def _send(self, xyz, yaw):
        raise NotImplementedError

    def idle(self):
        """No setpoint this tick (no mission, nothing to send): a link that commands velocities stops the vehicle."""

    def release(self):
        """The stack stopped commanding for good (the pilot or another node took over): forget that it was."""

    def coast_s(self) -> float:
        """How long the autopilot would go on with the last command if commands stopped arriving (0: it holds the
        last position target)."""
        return 0.0

    def set_commanding(self, on: bool) -> bool:
        return False

    def publish_shadow(self, setpoint, plan_waypoints=None, limits=None):
        """Visualisation hook (MAVROS link publishes ROS topics); no-op elsewhere."""

    def can_takeoff(self) -> bool:
        return False

    def takeoff(self, alt: float) -> tuple[bool, str]:
        return False, f"{self.kind} link cannot take off (the pilot does that)"

    def land(self) -> tuple[bool, str]:
        return False, f"{self.kind} link cannot land (the pilot does that)"

    def info(self) -> dict:
        lp = self.latest_pose()
        return {"kind": self.kind, "mode": self.mode, "state": self.state(),
                "pose": lp.as_dict() if lp else None,
                "pose_age_s": round(time.time() - lp.stamp, 3) if lp else None,
                "pose_hz": round(self.poses.rate_hz(), 1),
                "counts": dict(self.counts), "gate": list(self.last_gate), "error": self.error,
                "messages": [t for _, t in getattr(self, "statustext", [])[-8:]]}


# =============================================================================== bench
class NullLink(BaseLink):
    kind = "none"

    def __init__(self, xyz=(0, 0, 0.35), yaw_deg=90.0):
        super().__init__("shadow")
        self._pose = Pose.from_xyz_yaw(time.time(), xyz, math.radians(yaw_deg))

    def latest_pose(self):
        p = self._pose
        return Pose(time.time(), p.t.copy(), p.R.copy())

    def pose_at(self, stamp):
        p = self._pose
        return Pose(stamp, p.t.copy(), p.R.copy()), 0.0

    def set_pose(self, xyz, R):
        """Replace the parked pose (bench.BenchLeveler: roll, pitch and height measured from the floor)."""
        self._pose = Pose(time.time(), np.asarray(xyz, float).copy(), np.asarray(R, float).copy())

    def state(self):
        return {"connected": True, "armed": False, "mode": "BENCH", "landed": True, "battery": None}

    def gate_preview(self):
        return False, "bench: no flight controller is connected"


# =============================================================================== replay
class ReplayLink(BaseLink):
    """Poses come from the recording being replayed (each frame carries the pose recorded with it)."""
    kind = "replay"

    def __init__(self, source):
        super().__init__("shadow")
        self.source = source

    def latest_pose(self):
        f = self.source.latest()
        if f is None or f.pose is None:
            return None
        return Pose(time.time(), f.pose.t.copy(), f.pose.R.copy())

    def pose_at(self, stamp):
        f = self.source.latest()
        if f is None or f.pose is None:
            return None, math.inf
        return Pose(stamp, f.pose.t.copy(), f.pose.R.copy()), abs(stamp - f.stamp)

    def state(self):
        return {"connected": True, "armed": False, "mode": "REPLAY", "landed": None, "battery": None}


# =============================================================================== MAVLink
ARDUCOPTER_MODES = {0: "STABILIZE", 1: "ACRO", 2: "ALT_HOLD", 3: "AUTO", 4: "GUIDED", 5: "LOITER", 6: "RTL",
                    7: "CIRCLE", 9: "LAND", 11: "DRIFT", 13: "SPORT", 14: "FLIP", 15: "AUTOTUNE",
                    16: "POSHOLD", 17: "BRAKE", 18: "THROW", 20: "GUIDED_NOGPS", 21: "SMART_RTL"}
MODE_IDS = {v: k for k, v in ARDUCOPTER_MODES.items()}
# SET_POSITION_TARGET_LOCAL_NED type_mask: use x, y, z and yaw; ignore velocity, acceleration, yaw rate
POS_YAW_MASK = (1 << 3) | (1 << 4) | (1 << 5) | (1 << 6) | (1 << 7) | (1 << 8) | (1 << 11)


def ned_pose_to_enu(xyz_ned, roll, pitch, yaw):
    """MAVLink LOCAL_POSITION_NED + ATTITUDE (FRD body in NED) -> (ENU position, FLU->ENU rotation)."""
    p = R_ENU_NED @ np.asarray(xyz_ned, float)
    R = R_ENU_NED @ rpy_to_R(roll, pitch, yaw) @ R_FLU_FRD
    return p, R


def enu_setpoint_to_ned(xyz_enu, yaw_enu):
    x, y, z = (float(v) for v in xyz_enu)
    return (y, x, -z), wrap_pi(math.pi / 2 - yaw_enu)


class MavlinkLink(BaseLink):
    kind = "mavlink"
    may_command = True

    def __init__(self, url="tcp:127.0.0.1:5760", mode="sitl", source_system=245):
        super().__init__(mode)
        self.url, self.source_system = url, source_system
        self.master = None
        self.is_sitl = False
        self.hb = {"mode": None, "armed": False, "t": 0.0, "system_status": None}
        self.landed_state = None
        self.battery = None
        self.home_set = False
        self._att = None
        self._stop = threading.Event()
        self._thread = None
        self._send_lock = threading.Lock()
        self.statustext = []

    def start(self, timeout=30.0):
        from pymavlink import mavutil
        self.mavutil = mavutil
        self.master = mavutil.mavlink_connection(self.url, source_system=self.source_system, source_component=191,
                                                 autoreconnect=True)
        hb = self._wait_autopilot_heartbeat(timeout)
        if hb is None:
            raise RuntimeError(f"no autopilot heartbeat on {self.url} within {timeout:.0f} s")
        self._on_heartbeat(hb)
        for msg_id, hz in ((32, 30), (30, 30), (1, 2), (33, 5), (245, 2), (242, 0.5)):
            self._command_long(511, msg_id, 1e6 / hz)        # MAV_CMD_SET_MESSAGE_INTERVAL
        self.is_sitl = self._probe_sitl()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="mavlink-rx")
        self._thread.start()
        return self

    def _wait_autopilot_heartbeat(self, timeout):
        """The first heartbeat from the autopilot itself (component 1). ArduPilot forwards the heartbeats of
        other MAVLink nodes (a MAVROS companion, a ground station) to every port, and commands must not be
        addressed to those, so the target system/component are pinned here."""
        t_end = time.time() + timeout
        while time.time() < t_end:
            m = self.master.recv_match(type="HEARTBEAT", blocking=True, timeout=1.0)
            if m is None:
                continue
            if m.get_srcComponent() == 1 and m.type not in (6, 18, 26, 27) and m.autopilot != 8:
                self.master.target_system, self.master.target_component = m.get_srcSystem(), 1
                return m
        return None

    def _probe_sitl(self) -> bool:
        self.master.mav.param_request_read_send(self.master.target_system, self.master.target_component,
                                                b"SIM_SPEEDUP", -1)
        t_end = time.time() + 5
        while time.time() < t_end:
            m = self.master.recv_match(type="PARAM_VALUE", blocking=True, timeout=0.5)
            if m is not None and m.param_id.rstrip("\x00") == "SIM_SPEEDUP":
                return True
        return False

    def _command_long(self, cmd, *params):
        p = list(params) + [0] * (7 - len(params))
        with self._send_lock:
            self.master.mav.command_long_send(self.master.target_system, self.master.target_component, cmd, 0, *p)

    def _on_heartbeat(self, m):
        if m.get_srcComponent() != 1 or m.type == 6:  # 6 = GCS
            return
        self.hb = {"mode": ARDUCOPTER_MODES.get(m.custom_mode, str(m.custom_mode)),
                   "armed": bool(m.base_mode & 128), "t": time.time(), "system_status": m.system_status}

    def _loop(self):
        while not self._stop.is_set():
            try:
                m = self.master.recv_match(blocking=True, timeout=0.5)
            except Exception as exc:  # socket hiccup: pymavlink reconnects
                self.error = repr(exc)
                time.sleep(0.2)
                continue
            if m is None:
                continue
            t = m.get_type()
            now = time.time()
            if t == "HEARTBEAT":
                self._on_heartbeat(m)
            elif t == "ATTITUDE":
                self._att = (m.roll, m.pitch, m.yaw)
            elif t == "LOCAL_POSITION_NED" and self._att is not None:
                p, R = ned_pose_to_enu((m.x, m.y, m.z), *self._att)
                self.poses.add(Pose(now, p, R))
                self.counts["pose"] += 1
            elif t == "EXTENDED_SYS_STATE":
                self.landed_state = m.landed_state            # 1 on ground, 2 in air, 3 takeoff, 4 landing
            elif t == "SYS_STATUS":
                self.battery = {"voltage": round(m.voltage_battery / 1000, 2), "remaining": m.battery_remaining}
            elif t == "HOME_POSITION":
                self.home_set = True
            elif t == "STATUSTEXT":
                self.statustext.append((round(now, 2), m.text))
                del self.statustext[:-30]

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)
        try:
            self.master.close()
        except Exception:
            pass

    def state(self):
        age = time.time() - self.hb["t"]
        return {"connected": age < 3.0, "armed": self.hb["armed"], "mode": self.hb["mode"],
                "landed": None if self.landed_state is None else self.landed_state == 1,
                "battery": self.battery, "sitl": self.is_sitl, "home_set": self.home_set,
                "heartbeat_age_s": round(age, 2)}

    def command_gate(self):
        if self.mode != "sitl":
            return False, "mavlink link only commands simulators (link.mode must be sitl)"
        if not self.is_sitl:
            return False, "autopilot is not a simulator (no SIM_SPEEDUP parameter): refusing to command"
        st = self.state()
        if not st["connected"]:
            return False, "no heartbeat"
        if not st["armed"]:
            return False, "not armed"
        if st["mode"] != "GUIDED":
            return False, f"mode {st['mode']} != GUIDED"
        lp = self.latest_pose()
        if lp is None or time.time() - lp.stamp > 0.5:
            return False, "pose stale"
        return True, "ok"

    def _send(self, xyz, yaw):
        (n, e, d), yaw_ned = enu_setpoint_to_ned(xyz, yaw)
        with self._send_lock:
            self.master.mav.set_position_target_local_ned_send(
                0, self.master.target_system, self.master.target_component, 1, POS_YAW_MASK,
                n, e, d, 0, 0, 0, 0, 0, 0, yaw_ned, 0)

    def can_takeoff(self):
        return self.mode == "sitl" and self.is_sitl

    def set_mode(self, name: str):
        with self._send_lock:
            self.master.mav.set_mode_send(self.master.target_system, 1, MODE_IDS[name])  # 1 = CUSTOM_MODE_ENABLED

    def takeoff(self, alt, timeout=60.0):
        if not self.can_takeoff():
            return False, "takeoff refused: not a simulator"
        t_end = time.time() + timeout
        while not self.home_set and time.time() < t_end:       # EKF origin/home needs GPS lock in SITL
            self._command_long(410)                             # MAV_CMD_GET_HOME_POSITION
            time.sleep(1.0)
        if not self.home_set:
            return False, "no home position (EKF not ready)"
        self.set_mode("GUIDED")
        while self.hb["mode"] != "GUIDED" and time.time() < t_end:
            time.sleep(0.2)
        last_try = 0.0
        while not self.hb["armed"] and time.time() < t_end:
            if time.time() - last_try > 2.0:
                self._command_long(400, 1)                      # MAV_CMD_COMPONENT_ARM_DISARM
                last_try = time.time()
            time.sleep(0.2)
        if not self.hb["armed"]:
            return False, "arming failed: " + "; ".join(t for _, t in self.statustext[-3:])
        self._command_long(22, 0, 0, 0, 0, 0, 0, alt)           # MAV_CMD_NAV_TAKEOFF
        return True, "takeoff commanded"

    def land(self):
        if not self.can_takeoff():
            return False, "land refused: not a simulator"
        self.set_mode("LAND")
        return True, "LAND mode"


# =============================================================================== MAVROS
class MavrosLink(BaseLink):
    """MAVROS: the vehicle's state and pose in, the stack's setpoints out (live mode only).

    Live commanding goes through whichever setpoint interface the MAVROS that owns the flight controller offers,
    found on the ROS graph at every gate check:
      position  {ns}/setpoint_position/local (PoseStamped, ENU): ArduPilot flies to the point with its own position
                controller. Preferred.
      velocity  {ns}/setpoint_velocity/cmd_vel_unstamped (Twist, ENU world frame, MAVROS mav_frame LOCAL_NED): the
                gated position setpoint is turned into a velocity with the gain of ArduPilot's position loop
                (PSC_POSXY_P = 1). The lab console's MAVROS offers only this one. When commanding stops (switched off,
                gate closed, stack stopped) a zero velocity is sent, so ArduPilot does not keep the last velocity for
                its GUIDED timeout (GUID_TIMEOUT, 3 s on the X6).
    Live also needs: the commanding switch on (console; off at start unless link.start_commanding), MAVROS connected,
    armed, GUIDED, a fresh pose at 10 Hz or more, and no other node publishing on the setpoint topic in use.

    Velocity commands keep going after the sender stops: ArduPilot holds the last one for GUID_TIMEOUT. So the link
    sends a zero velocity when commanding stops for any reason it can see (switch off, gate closed, no setpoint, the
    control loop silent for link.stall_brake_s, the stack shutting down), and the stack caps the speed so that the
    coasting it cannot prevent (the stack or MAVROS killed outright) stays clear of mapped obstacles, people and the
    floor (safety.coast_speed; coast_s() tells the stack how long the coast would last).

    In both modes the link asks MAVROS for the position and attitude streams at link.request_rates_hz
    (MAV_CMD_SET_MESSAGE_INTERVAL: telemetry only, forgotten when the autopilot reboots; the X6 streams them at 2 and
    4 Hz by default, too slow for the pose checks). That request is the only thing shadow mode causes to be sent;
    shadow mode has no publisher on any MAVROS setpoint topic. What live mode would send is published on
    /agentic_nav/setpoint_proposed (position) and /agentic_nav/cmd_vel_proposed (velocity) in both modes."""
    kind = "mavros"
    may_command = True
    POS_TOPIC = "setpoint_position/local"
    VEL_TOPIC = "setpoint_velocity/cmd_vel_unstamped"
    STREAMS = {32: "LOCAL_POSITION_NED", 30: "ATTITUDE", 245: "EXTENDED_SYS_STATE"}
    STREAM_HZ = {245: 5.0}                   # the landed state needs no more; the others at link.request_rates_hz
    LANDED = {0: "undefined", 1: "on the ground", 2: "in the air", 3: "taking off", 4: "landing"}

    def __init__(self, ns="/mavros", mode="shadow", allow_live=False, lcfg=None, commanding=True):
        super().__init__(mode)
        from .config import LinkCfg
        self.lcfg = lcfg if lcfg is not None else LinkCfg()
        self.ns = ns.rstrip("/")
        self.allow_live = bool(allow_live) and mode == "live" and os.environ.get(LIVE_ENV) == "1"
        self.commanding = bool(commanding) and self.allow_live
        self._state, self._state_t = None, 0.0
        self.battery = None
        self.node = None
        self.landed_state = None             # mavros_msgs/ExtendedState: 1 on ground, 2 in air, 3 takeoff, 4 landing
        self._ext_t = 0.0
        self.gps = None                      # mavros_msgs/GPSRAW (mavros_extras gps_status plugin)
        self.navsat = None                   # sensor_msgs/NavSatFix status (core global_position plugin)
        self.statustext = []                 # autopilot messages (STATUSTEXT), newest last
        self.interface = None                # the setpoint interface in use: position | velocity | None
        self._iface = (0.0, None, "not checked")
        self._own = deque(maxlen=60)         # (time, topic, values) of what this link published, to tell it apart
        self.foreign = None                  # (time, topic): another node's setpoint on a topic this link uses
        self._sending = False                # the last call put a setpoint out
        self._zero_until = 0.0               # velocity interface: zero velocities until then (a brake after commanding)
        self._rate_req = {"t": 0.0, "results": {}, "error": None, "n": 0}
        self.last_twist = None
        self._last_send = 0.0                # when the last setpoint went out
        self._limits = None                  # the coast guard's caps for the setpoint being sent
        self._gate_foreign = False           # the gate is closed because another node commands: no brake
        self.preview = None                  # what live mode would send for the latest setpoint
        self._cmd_hist = deque(maxlen=60)    # (time, vx, vy) of the velocity commands sent
        self._mismatch_since = None
        self.direction_fault = None          # velocity commands moved the vehicle the wrong way: commanding refused
        self._cmd_iface = None               # the interface commands went out on since Commanding was switched on
        self.iface_fault = None              # the interface changed while commanding: refused until switched off and on
        # One lock around "check the gate, publish" and the commanding switch: once set_commanding(False) returns, no
        # command checked before it can still go out (the switch runs on the console's thread, sends on the control
        # loop's; until 20 November one command could follow the switch, unbraked for a tick).
        self._cmd_lock = threading.RLock()
        self.counts.update(zero=0, foreign=0, stall=0)

    # ------------------------------------------------------------------ ROS
    def start(self):
        import rclpy
        from geometry_msgs.msg import PoseStamped, Twist
        from nav_msgs.msg import Path
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import BatteryState
        from sensor_msgs.msg import NavSatFix
        try:
            from mavros_msgs.msg import GPSRAW, ExtendedState, State, StatusText
        except ImportError:
            State = ExtendedState = GPSRAW = StatusText = None
        self._PoseStamped, self._Path, self._Twist = PoseStamped, Path, Twist
        if not rclpy.ok():
            rclpy.init()
        self.node = rclpy.create_node("agentic_nav")
        n = self.node
        n.create_subscription(PoseStamped, f"{self.ns}/local_position/pose", self._on_pose, qos_profile_sensor_data)
        n.create_subscription(BatteryState, f"{self.ns}/battery", self._on_battery, qos_profile_sensor_data)
        self.has_state_msg = State is not None
        n.create_subscription(NavSatFix, f"{self.ns}/global_position/global", self._on_navsat, qos_profile_sensor_data)
        if State is not None:
            n.create_subscription(State, f"{self.ns}/state", self._on_state, 10)
            n.create_subscription(ExtendedState, f"{self.ns}/extended_state", self._on_ext, qos_profile_sensor_data)
            n.create_subscription(GPSRAW, f"{self.ns}/gpsstatus/gps1/raw", self._on_gps, qos_profile_sensor_data)
            n.create_subscription(StatusText, f"{self.ns}/statustext/recv", self._on_text, qos_profile_sensor_data)
        self.pub_prop = n.create_publisher(PoseStamped, "/agentic_nav/setpoint_proposed", 10)
        self.pub_vel_prop = n.create_publisher(Twist, "/agentic_nav/cmd_vel_proposed", 10)
        self.pub_path = n.create_publisher(Path, "/agentic_nav/path", 10)
        self.pub_live = self.pub_vel = self._rate_client = None
        self._listeners = {}                  # setpoint topic -> subscription (live: other nodes commanding)
        self._listen_t = 0.0
        if self.allow_live:
            self.pub_live = n.create_publisher(PoseStamped, f"{self.ns}/{self.POS_TOPIC}", 10)
            self.pub_vel = n.create_publisher(Twist, f"{self.ns}/{self.VEL_TOPIC}", 10)
        if self.lcfg.request_rates_hz > 0:
            try:
                from mavros_msgs.srv import MessageInterval
                self._MessageInterval = MessageInterval
                self._rate_client = n.create_client(MessageInterval, f"{self.ns}/set_message_interval")
            except ImportError:
                self._rate_client = None
        self._exec = SingleThreadedExecutor()
        self._exec.add_node(n)
        self._stopping = threading.Event()
        self._spin = threading.Thread(target=self._spin_loop, daemon=True, name="mavros-spin")
        self._spin.start()
        return self

    def _spin_loop(self):
        next_zero = 0.0
        while not self._stopping.is_set():
            try:
                self._exec.spin_once(timeout_sec=0.05)
                now = time.time()
                if self._sending and now - self._last_send > self.lcfg.stall_brake_s:
                    # the control loop went quiet while commanding (stuck, crashed thread): stop the vehicle
                    with self._cmd_lock:
                        if self._sending and time.time() - self._last_send > self.lcfg.stall_brake_s:
                            self.counts["stall"] += 1
                            self._sending = False
                            self._brake()
                if self.pub_vel is not None and now < self._zero_until and now >= next_zero:
                    self._publish_zero()
                    next_zero = now + 0.1
                if self._rate_client is not None:
                    self._maybe_request_rates(now)
                if self.allow_live and now - self._listen_t >= 1.0:
                    self._listen_t = now
                    self._sync_listeners()
            except Exception as exc:  # executor/context shut down underneath us
                if not self._stopping.is_set():
                    self.error = repr(exc)
                    time.sleep(0.1)

    # ------------------------------------------------------------------ inputs
    def _on_pose(self, msg):
        q = msg.pose.orientation
        from .geometry import quat_to_R
        R = quat_to_R((q.w, q.x, q.y, q.z))
        p = msg.pose.position
        self.poses.add(Pose(time.time(), np.array([p.x, p.y, p.z]), R))
        self.counts["pose"] += 1

    def _on_state(self, msg):
        self._state = {"connected": msg.connected, "armed": msg.armed, "mode": msg.mode}
        self._state_t = time.time()

    def _on_battery(self, msg):
        self.battery = {"voltage": round(msg.voltage, 2), "percentage": round(msg.percentage, 3)}

    def _on_ext(self, msg):
        self.landed_state = int(msg.landed_state)
        self._ext_t = time.time()

    def _on_gps(self, msg):
        self.gps = {"fix_type": int(msg.fix_type), "satellites": int(msg.satellites_visible),
                    "hdop": round(msg.eph / 100.0, 2) if msg.eph != 65535 else None, "t": time.time()}

    def _on_navsat(self, msg):
        self.navsat = {"status": int(msg.status.status), "lat": round(msg.latitude, 7), "lon": round(msg.longitude, 7),
                       "alt": round(msg.altitude, 2), "t": time.time()}

    def _on_text(self, msg):
        self.statustext.append((round(time.time(), 2), str(msg.text)))
        del self.statustext[:-30]

    @staticmethod
    def _pose_values(m):
        p, q = m.pose.position, m.pose.orientation
        return (p.x, p.y, p.z, q.z, q.w)

    @staticmethod
    def _twist_values(m):
        return (m.linear.x, m.linear.y, m.linear.z, m.angular.z)

    def _sync_listeners(self):
        """Listen on a MAVROS setpoint topic (to notice another node commanding: the console's drive pad, a script)
        only while MAVROS itself subscribes to it. The lab console's page counts that topic's subscribers as "MAVROS
        is subscribed to velocity setpoints"; an unconditional listener would make it say so with MAVROS down.
        Runs on the spin thread, between spins."""
        for topic, mtype, values in ((self.POS_TOPIC, self._PoseStamped, self._pose_values),
                                     (self.VEL_TOPIC, self._Twist, self._twist_values)):
            mavros_listens = self._subscribers(topic) > 0
            if mavros_listens and topic not in self._listeners:
                self._listeners[topic] = self.node.create_subscription(
                    mtype, f"{self.ns}/{topic}", lambda m, tp=topic, fv=values: self._on_setpoint(tp, fv(m)), 10)
            elif not mavros_listens and topic in self._listeners:
                self.node.destroy_subscription(self._listeners.pop(topic))

    def _on_setpoint(self, topic, values):
        """A message on a setpoint topic. One this link published comes back too (same values, sent within the
        last 2 s); anything else is another node commanding the vehicle: the console's drive pad, a script."""
        now = time.time()
        for t, tp, vals in reversed(list(self._own)):      # a snapshot: the control thread appends meanwhile
            if tp == topic and vals == values and now - t < 2.0:
                return
        self.foreign = (now, topic)
        self.counts["foreign"] += 1

    # ------------------------------------------------------------------ streams
    def _maybe_request_rates(self, now):
        """Ask MAVROS for the position and attitude streams and the landed state (MAV_CMD_SET_MESSAGE_INTERVAL;
        reverts when the autopilot reboots) once it is connected, and again every 10 s while the pose rate stays
        under the live minimum or the landed state is missing (a MAVROS or autopilot restart forgets them). The X6
        sends no EXTENDED_SYS_STATE unless asked."""
        hz = float(self.lcfg.request_rates_hz)
        if hz <= 0 or self._state is None or not self._state.get("connected"):
            return
        r = self._rate_req
        if r.get("pending") or now - r["t"] < (10.0 if r["n"] else 1.0):
            return
        if r["n"] and self.poses.rate_hz() >= MIN_LIVE_POSE_HZ and now - self._ext_t < 3.0:
            return
        if not self._rate_client.service_is_ready():
            r["error"] = f"no {self.ns}/set_message_interval service (MAVROS sys_status plugin)"
            r["t"] = now
            return
        r.update(t=now, n=r["n"] + 1, error=None, pending=len(self.STREAMS))
        for mid in self.STREAMS:
            req = self._MessageInterval.Request()
            req.message_id, req.message_rate = int(mid), float(self.STREAM_HZ.get(mid, hz))
            fut = self._rate_client.call_async(req)
            fut.add_done_callback(lambda f, mid=mid: self._rate_done(mid, f))

    def _rate_done(self, mid, fut):
        r = self._rate_req
        try:
            ok = bool(fut.result().success)
        except Exception as exc:
            ok, r["error"] = False, repr(exc)
        r["results"][self.STREAMS[mid]] = ok
        r["pending"] = max(0, r.get("pending", 1) - 1)

    # ------------------------------------------------------------------ the setpoint interface
    # Subscribers that are certainly not MAVROS: `ros2 topic echo/hz/...` (node _ros2cli_<pid>) and bag recorders.
    # MAVROS itself cannot be recognised by name: the lab console's runs ROS 2 Jazzy in Docker, and this Humble host
    # sees its subscriptions as _NODE_NAME_UNKNOWN_ (measured 20 November with the console's own image).
    NOT_MAVROS_PREFIXES = ("_ros2cli", "rosbag2", "ros2bag")

    def _subscribers(self, topic) -> int:
        """Subscribers on a setpoint topic that may be MAVROS: not this link's own listener, not a ros2 CLI tool or
        a bag recorder (an echo on setpoint_position used to switch a velocity link to positions nobody reads)."""
        try:
            infos = self.node.get_subscriptions_info_by_topic(f"{self.ns}/{topic}")
        except Exception:
            return 0
        me = self.node.get_name()
        return sum(1 for i in infos if not (i.node_name == me and i.node_namespace in ("/", ""))
                   and not i.node_name.startswith(self.NOT_MAVROS_PREFIXES))

    def select_interface(self, now=None):
        """(interface or None, why): what the vehicle's MAVROS subscribes to, per link.setpoint_interface
        (auto | position | velocity). Re-read once a second."""
        now = time.time() if now is None else now
        t, iface, why = self._iface
        if now - t < 1.0:
            return iface, why
        want = self.lcfg.setpoint_interface
        pos = self._subscribers(self.POS_TOPIC) if want in ("auto", "position") else 0
        vel = self._subscribers(self.VEL_TOPIC) if want in ("auto", "velocity") else 0
        if pos:
            iface, why = "position", f"{self.ns}/{self.POS_TOPIC}"
        elif vel:
            iface, why = "velocity", f"{self.ns}/{self.VEL_TOPIC}"
        else:
            iface = None
            why = ({"auto": f"nothing subscribes to {self.ns}/{self.POS_TOPIC} or {self.ns}/{self.VEL_TOPIC}: the "
                            "MAVROS that owns the flight controller loads neither setpoint_position nor "
                            "setpoint_velocity",
                    "position": f"nothing subscribes to {self.ns}/{self.POS_TOPIC} (MAVROS plugin setpoint_position)",
                    "velocity": f"nothing subscribes to {self.ns}/{self.VEL_TOPIC} (MAVROS plugin setpoint_velocity)"}
                   [want])
        self._iface = (now, iface, why)
        return iface, why

    # ------------------------------------------------------------------ gate
    def state(self):
        s = dict(self._state or {"connected": False, "armed": False, "mode": None})
        s.update(landed=None if self.landed_state in (None, 0) else self.landed_state == 1,
                 battery=self.battery, state_age_s=round(time.time() - self._state_t, 2)
                 if self._state else None, mavros_msgs=getattr(self, "has_state_msg", False),
                 gps=self.gps, navsat=self.navsat,
                 landed_state=None if self.landed_state is None else self.LANDED.get(self.landed_state, str(self.landed_state)),
                 landed_state_age_s=None if self.landed_state is None else round(time.time() - self._ext_t, 2),
                 foreign_setpoint_s_ago=None if self.foreign is None else round(time.time() - self.foreign[0], 2),
                 foreign_setpoint_topic=None if self.foreign is None else self.foreign[1])
        return s

    def release(self):
        self._sending = False             # no brake: the pilot's mode or the other node's commands now apply

    def set_commanding(self, on: bool) -> bool:
        """The console's commanding switch (live mode only). Switched off while commanding, a velocity interface gets
        a zero velocity at once (the position interface holds its last point)."""
        if not self.allow_live:
            return False
        on = bool(on)
        with self._cmd_lock:                  # waits for a send in progress, so it is braked too
            if not on and self.commanding and self._sending:
                self._sending = False
                self._brake()
            if on and not self.commanding:
                self.iface_fault = None       # the operator switched off and on again: a new start
                self._cmd_iface = None
            self.commanding = on
        return True

    def command_gate(self):
        if self.mode != "live":
            return False, "shadow mode: proposals are published on /agentic_nav/setpoint_proposed only"
        if not self.allow_live:
            return False, f"live mode needs --live and {LIVE_ENV}=1"
        if not self.commanding:
            return False, "commanding is switched off (console: Commanding ON); showing what would be sent"
        return self._vehicle_gate()

    def gate_preview(self):
        return self._vehicle_gate()

    def _vehicle_gate(self):
        """The vehicle-side live conditions (all must hold for a setpoint to be published)."""
        if self._state is None:
            return False, "no /mavros/state (mavros_msgs missing on this host or MAVROS down)"
        if time.time() - self._state_t > 2.0:
            return False, "MAVROS state stale"
        if not self._state["connected"]:
            return False, "FCU not connected"
        if not self._state["armed"]:
            return False, "not armed (arming and takeoff are the pilot's job)"
        if self._state["mode"] != "GUIDED":
            return False, f"mode {self._state['mode']} != GUIDED (the pilot's mode switch always wins)"
        # ArduPilot lets a velocity target end a GUIDED take-off half way (no guard in 4.5.7), and ignores it on the
        # ground: command only while the autopilot itself says the vehicle is in the air.
        ls = self.landed_state
        if ls is None or time.time() - self._ext_t > 3.0:
            return False, "no landed state from the autopilot (EXTENDED_SYS_STATE, requested at 5 Hz)"
        if ls != 2:
            return False, {1: "on the ground: taking off is the pilot's (or the console's) job",
                           3: "taking off: agentic_nav waits until the take-off is finished",
                           4: "landing"}.get(ls, f"landed state {ls} ({self.LANDED.get(ls, '?')})")
        lp = self.latest_pose()
        if lp is None or time.time() - lp.stamp > 0.5:
            return False, "pose stale"
        hz = self.poses.rate_hz()
        if hz < MIN_LIVE_POSE_HZ:
            return False, (f"pose rate {hz:.0f} Hz < {MIN_LIVE_POSE_HZ} Hz: the flight controller streams its position "
                           "too slowly (SR0_POSITION / SR0_EXTRA1; live mode requests 30 Hz, see README)")
        self._gate_foreign = False
        if self.direction_fault is not None:
            return False, self.direction_fault
        if self.node is not None:
            if self.iface_fault is not None:
                return False, self.iface_fault
            iface, why = self.select_interface()
            if self._cmd_iface is not None and iface != self._cmd_iface:
                # Since Commanding was switched on, commands went out on one interface and the graph now says another
                # (MAVROS restarted with other plugins, a new subscriber): brake on the one in use (if commands are
                # still flowing) and stop; the operator decides by switching Commanding off and on.
                self.iface_fault = (f"setpoint interface changed from {self._cmd_iface} to {iface or 'none'} while "
                                    "commanding: braked; switch Commanding off and on again to go on")
                return False, self.iface_fault
            if iface is None:
                return False, why
            f = self.foreign
            if f is not None and time.time() - f[0] < 2.0:
                self._gate_foreign = True
                return False, (f"another node published on {self.ns}/{f[1]} {time.time() - f[0]:.1f} s ago (the console's "
                               "drive pad?): agentic_nav does not command over it")
        return True, "ok"

    # ------------------------------------------------------------------ out
    def send_setpoint(self, xyz_enu, yaw_enu, limits=None) -> bool:
        with self._cmd_lock:
            self._limits = limits
            ok = super().send_setpoint(xyz_enu, yaw_enu)
            if ok:
                self._last_send = time.time()
            elif self._sending and not self._gate_foreign:
                self._brake()                 # commanding just stopped: do not leave a velocity running
            self._sending = ok and self.direction_fault is None
            return ok

    def idle(self):
        with self._cmd_lock:
            if self._sending:
                self._sending = False
                self._brake()

    def coast_s(self):
        if not self.lcfg.coast_guard or self.node is None:
            return 0.0
        iface = self._iface[1] if self._iface[0] else self.select_interface()[0]
        return float(self.lcfg.guided_timeout_s) if iface == "velocity" else 0.0

    def _pose_msg(self, xyz, yaw):
        m = self._PoseStamped()
        m.header.stamp = self.node.get_clock().now().to_msg()
        m.header.frame_id = "map"
        m.pose.position.x, m.pose.position.y, m.pose.position.z = (float(v) for v in xyz)
        m.pose.orientation.w, m.pose.orientation.z = math.cos(yaw / 2), math.sin(yaw / 2)
        return m

    def velocity_command(self, xyz, yaw, pose=None, limits=None):
        """The velocity that flies toward a position setpoint like ArduPilot's position loop would: proportional to
        the offset (link.velocity_gain), horizontal speed, climb rate and yaw rate capped, the horizontal speed and
        the descent rate also by the coast guard's `limits`. World ENU, yaw rate CCW."""
        c = self.lcfg
        p = pose if pose is not None else self.latest_pose()
        lim = limits or {}
        vmax = min(c.max_speed_m_s, float(lim.get("xy", math.inf)))
        down = min(c.max_climb_m_s, float(lim.get("down", math.inf)))
        d = np.asarray(xyz, float) - p.t
        vxy = d[:2] * c.velocity_gain
        n = float(np.linalg.norm(vxy))
        if n > vmax:
            vxy = vxy * (vmax / n) if n > 0 else vxy
        vz = float(np.clip(d[2] * c.velocity_gain, -down, c.max_climb_m_s))
        wmax = math.radians(c.max_yaw_rate_deg_s)
        wz = float(np.clip(wrap_pi(float(yaw) - p.yaw) * c.yaw_gain, -wmax, wmax))
        return float(vxy[0]), float(vxy[1]), vz, wz

    def _send(self, xyz, yaw):
        self._zero_until = 0.0                # a new command ends any zero-velocity burst (before a fault can start one)
        self._cmd_iface = self.interface_in_use()
        if self._cmd_iface == "velocity":
            vx, vy, vz, wz = self.velocity_command(xyz, yaw, limits=self._limits)
            self._publish_twist(vx, vy, vz, wz)
            self._cmd_hist.append((time.time(), vx, vy))
            self._check_direction()
        else:
            m = self._pose_msg(xyz, yaw)
            self._own.append((time.time(), self.POS_TOPIC, self._pose_values(m)))
            self.pub_live.publish(m)

    def _check_direction(self, now=None):
        """The vehicle must go the way it is told. After 1.5 s of a steady velocity command (at least 0.3 m/s,
        direction within 20 deg), the velocity measured from the pose over the last 0.5 s (at least 0.2 m/s) must be
        within 60 deg of it; 1.5 s of disagreement ends commanding for this run. It catches a velocity frame that
        is not the world frame (MAVROS setpoint_velocity mav_frame other than LOCAL_NED: the lab console's drive pad
        would want BODY_NED for its "forward"), and any other mapping error, before the vehicle goes far."""
        now = time.time() if now is None else now
        recent = [c for c in self._cmd_hist if now - c[0] <= 1.5]
        steady = (len(recent) >= 10 and now - recent[0][0] >= 1.2
                  and all(math.hypot(c[1], c[2]) >= 0.3 for c in recent))
        if steady:
            ref = math.atan2(recent[-1][2], recent[-1][1])
            steady = all(abs(wrap_pi(math.atan2(c[2], c[1]) - ref)) <= math.radians(20) for c in recent)
        p1 = self.latest_pose()
        p0 = self.poses.at(now - 0.5)[0] if p1 is not None else None
        if not steady or p0 is None or p1.stamp - p0.stamp < 0.3:
            self._mismatch_since = None
            return
        v = (p1.t[:2] - p0.t[:2]) / (p1.stamp - p0.stamp)
        if float(np.linalg.norm(v)) < 0.2:
            return                            # still accelerating (or held back): no verdict either way
        err = abs(wrap_pi(math.atan2(v[1], v[0]) - ref))
        if err <= math.radians(60):
            self._mismatch_since = None
            return
        if self._mismatch_since is None:
            self._mismatch_since = now
        elif now - self._mismatch_since >= 1.5:
            self.direction_fault = (f"velocity commands move the drone the wrong way ({math.degrees(err):.0f} deg off for "
                                    f"{now - self._mismatch_since:.1f} s): is MAVROS setpoint_velocity's mav_frame "
                                    "LOCAL_NED? Commanding is off until agentic_nav is restarted")
            self.counts["direction_fault"] = 1
            self._sending = False
            self._brake()

    def interface_in_use(self):
        self.interface = self._iface[1]
        return self.interface

    def _publish_twist(self, vx, vy, vz, wz):
        m = self._Twist()
        m.linear.x, m.linear.y, m.linear.z, m.angular.z = vx, vy, vz, wz
        self._own.append((time.time(), self.VEL_TOPIC, self._twist_values(m)))
        self.pub_vel.publish(m)
        self.last_twist = (round(time.time(), 3), round(vx, 3), round(vy, 3), round(vz, 3), round(wz, 3))

    def _publish_zero(self):
        self._publish_twist(0.0, 0.0, 0.0, 0.0)
        self.counts["zero"] += 1

    def _brake(self):
        """Commanding stopped: a velocity interface gets zero velocities for 0.3 s (three messages), so ArduPilot
        stops now instead of keeping the last velocity for GUID_TIMEOUT. A position interface needs nothing: the
        autopilot holds its last target."""
        iface = self._cmd_iface if self._cmd_iface is not None else self._iface[1]   # the one commands went out on
        if self.pub_vel is not None and iface == "velocity":
            self._publish_zero()
            self._zero_until = time.time() + 0.3

    def publish_shadow(self, setpoint, plan_waypoints=None, limits=None):
        if self.node is None:
            return
        self.pub_prop.publish(self._pose_msg(setpoint.xyz, setpoint.yaw))
        iface = self.select_interface()[0]
        lp = self.latest_pose()
        if iface == "velocity" and lp is not None:
            # what live mode sends (or sent, this tick) for this setpoint, on a topic MAVROS does not read
            vx, vy, vz, wz = self.velocity_command(setpoint.xyz, setpoint.yaw, pose=lp, limits=limits)
            m = self._Twist()
            m.linear.x, m.linear.y, m.linear.z, m.angular.z = vx, vy, vz, wz
            self.pub_vel_prop.publish(m)
            self.preview = {"interface": "velocity", "t": round(time.time(), 3),
                            "v_enu": [round(vx, 3), round(vy, 3), round(vz, 3)], "yaw_rate_deg_s": round(math.degrees(wz), 1),
                            "speed_m_s": round(math.hypot(vx, vy), 3),
                            "limits": None if not limits else {k: (round(v, 3) if isinstance(v, float) else v)
                                                               for k, v in limits.items()}}
        elif iface == "position":
            self.preview = {"interface": "position", "t": round(time.time(), 3),
                            "xyz": [round(float(v), 3) for v in setpoint.xyz], "yaw_deg": round(math.degrees(setpoint.yaw), 1)}
        else:
            self.preview = {"interface": None, "t": round(time.time(), 3), "note": self._iface[2]}
        if plan_waypoints is not None and len(plan_waypoints):
            path = self._Path()
            path.header.stamp = self.node.get_clock().now().to_msg()
            path.header.frame_id = "map"
            for x, y in plan_waypoints:
                path.poses.append(self._pose_msg((x, y, setpoint.xyz[2]), setpoint.yaw))
            self.pub_path.publish(path)

    def info(self):
        d = super().info()
        r = self._rate_req
        d["command"] = {"live_capable": self.allow_live, "commanding": self.commanding if self.allow_live else None,
                        "interface": self._iface[1], "interface_note": self._iface[2],
                        "interface_setting": self.lcfg.setpoint_interface,
                        "interface_in_use": self._cmd_iface, "interface_fault": self.iface_fault,
                        "foreign_s_ago": None if self.foreign is None else round(time.time() - self.foreign[0], 1),
                        "foreign_topic": None if self.foreign is None else self.foreign[1],
                        "rate_request": {"hz": self.lcfg.request_rates_hz, "tries": r["n"], "results": r["results"],
                                         "error": r["error"]},
                        "coast_s": self.coast_s(), "last_twist": self.last_twist, "preview": self.preview,
                        "sending": self._sending, "direction_fault": self.direction_fault,
                        "listening_for_other_senders": sorted(getattr(self, "_listeners", {}))}
        return d

    def stop(self):
        if self.node is None:
            return
        if self._sending and self._iface[1] == "velocity" and self.pub_vel is not None:
            for _ in range(3):                # leaving: do not let a velocity run on for GUID_TIMEOUT
                self._publish_zero()
                time.sleep(0.05)
        self._stopping.set()
        self._spin.join(timeout=2)
        try:
            self._exec.shutdown()
            self.node.destroy_node()
        except Exception:
            pass
        self.node = None


def make_link(cfg, allow_live=False) -> BaseLink:
    lc = cfg.link
    if lc.kind == "none":
        return NullLink(lc.bench_pose_xyz, lc.bench_yaw_deg)
    if lc.kind == "mavlink":
        return MavlinkLink(lc.url, lc.mode)
    if lc.kind == "mavros":
        return MavrosLink(lc.mavros_ns, lc.mode, allow_live=allow_live, lcfg=lc, commanding=lc.start_commanding)
    if lc.kind == "spine":
        from .spine import Spine, SpineLink
        return SpineLink(Spine(cfg.spine.ns, cfg.spine.measurements), lc.mavros_ns, lc.mode, allow_live=allow_live,
                         lcfg=lc, commanding=lc.start_commanding)
    raise ValueError(lc.kind)
