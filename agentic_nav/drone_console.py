"""The drone console as agentic_nav sees it. Read-only.

The drone console is CONSOLE V2 (drone_vla/console_v2, http://127.0.0.1:8090, native ROS 2 Humble, starts at boot). It owns:
  * the CubeOrange+ on this Jetson's USB, through its MAVROS (user unit `mavros`, console_v2/config/mavros_params.yaml)
  * the H264 USB camera: /camera/usb/image_raw (colour only, NO depth: `--source ros` needs a RealSense driver)
  * the Livox MID-360, on domain 96; domain 0 gets the voxel world, /track_fly/lidar/voxel_world (no raw cloud)
Its page is view only: it arms nothing, changes no mode, has no drive pad.

The lab console (~/console, docker `console-console-1`, http://127.0.0.1:8080) is off by default since 2026-11-30 and is
looked at only when asked for: HN_DRONE_CONSOLE=lab (check_drone_console.py --lab). The rest describes the lab console:

It runs ON THE JETSON (ROS 2 Jazzy, host network, ROS domain 0, namespace /mavros) and owns the hardware:
  * the CubeOrange+ on this Jetson's USB, through its MAVROS ("Start MAVROS" on http://127.0.0.1:8080)
  * the RealSense D435i (realsense2_camera): colour, aligned depth, IMU, static TF
  * the Livox MID-360 (livox_ros_driver2): /mavros/livox/lidar
agentic_nav only reads those. Nothing here writes to the console's files, calls its services or publishes
on its topics; the ROS part only asks the graph who publishes and who subscribes.

Both consoles' MAVROS load the same plugin allowlist (the lab's: components/CPSL_ROS2_ArduPilot/.../mavros_params.yaml):
sys_status, sys_time, imu, local_position, global_position, command, setpoint_velocity, waypoint, geofence.
Two consequences for agentic_nav:
  * no `setpoint_position`, but `setpoint_velocity`: agentic_nav's live link (fc_link.MavrosLink) finds that
    MAVROS subscribes only to /mavros/setpoint_velocity/cmd_vel_unstamped and sends velocities there (the topic the
    console's own velocity pad uses). A MAVROS with neither would leave live setpoints with nobody to take them.
  * no `gps_status`: /mavros/gpsstatus/gps1/raw is never published, so the satellite count is unknown;
    the GPS check falls back to NavSatFix (/mavros/global_position/global).
`evaluate()` reports both from the live graph, so a changed console configuration shows up by itself."""
from __future__ import annotations

import ipaddress
import json
import os
import re
import subprocess
import threading
import time
from pathlib import Path

NS = "/mavros"
CONSOLE_URL = "http://127.0.0.1:8090/"        # console v2
LAB_CONSOLE_URL = "http://127.0.0.1:8080/"    # the lab console, only with HN_DRONE_CONSOLE=lab
START_V2 = "bash ~/drone_vla/console_v2/console_v2.sh start"

# relative to the console's namespace; a name that starts with / is absolute
_MAVROS_TOPICS = {
    "state": "state",
    "pose": "local_position/pose",
    "gps_raw": "gpsstatus/gps1/raw",
    "navsat": "global_position/global",
    "position_setpoint": "setpoint_position/local",
    "velocity_setpoint": "setpoint_velocity/cmd_vel_unstamped",
}
TOPICS = {                                   # console v2
    **_MAVROS_TOPICS,
    "color": "/camera/usb/image_raw",
    "lidar": "/track_fly/lidar/voxel_world",
    "lidar_raw": "livox/lidar",              # what --lidar (RosLidarSource) reads: console v2 does not publish it
}
LAB_TOPICS = {
    **_MAVROS_TOPICS,
    "color": "realsense/color/image_raw/compressed",
    "depth": "realsense/aligned_depth_to_color/image_raw/compressedDepth",
    "camera_imu": "realsense/imu",
    "lidar": "livox/lidar",
    "lidar_imu": "livox/imu",
}
V2_MAVROS_PARAMS = Path("config/mavros_params.yaml")
V2_LIDAR = {"active_robot": "", "lidar_ips": ["192.168.1.189"], "lidar_host_ip": "192.168.1.89", "lidar_enabled": True}
MAVROS_PARAMS = Path("components/CPSL_ROS2_ArduPilot/src/aurelia_x6_mavlink/config/mavros_params.yaml")
DEVICE_CONFIG = Path("components/CPSL_ROS2_Sensors/docker/device_config.json")
FCU_PATTERN = re.compile(r"CubePilot|ArduPilot|Pixhawk|PX4|Holybro|mRo|Hex_", re.I)
DRIVERS = {"mavros_node": "MAVROS", "realsense2_camera_node": "RealSense", "livox_ros_driver2_node": "Livox",
           "usb_camera_node": "USB camera"}
BIG_UDP_BYTES = 8 * 1024 * 1024              # the console's own Fast DDS profile expects 128 MB


def console_kind() -> str:
    """"v2" (default) or "lab" (only when asked for: HN_DRONE_CONSOLE=lab)."""
    kind = os.environ.get("HN_DRONE_CONSOLE", "v2").strip().lower() or "v2"
    if kind not in ("v2", "lab"):
        raise ValueError(f"HN_DRONE_CONSOLE must be v2 or lab, not {kind!r}")
    return kind


def topics(kind: str | None = None) -> dict:
    return LAB_TOPICS if (kind or console_kind()) == "lab" else TOPICS


def console_dir(kind: str | None = None) -> Path:
    if (kind or console_kind()) != "lab":
        return Path(__file__).resolve().parent.parent.parent / "console_v2"
    return Path(os.environ.get("HN_DRONE_CONSOLE_DIR", str(Path.home() / "console")))


def topic(name: str, ns: str = NS, kind: str | None = None) -> str:
    t = topics(kind)[name]
    return t if t.startswith("/") else ns.rstrip("/") + "/" + t


# ------------------------------------------------------------------ facts (files, devices, processes)
def mavros_plugins(cdir: Path | None = None, kind: str | None = None) -> list[str] | None:
    """The console MAVROS's plugin allowlist, read from its configuration (None if unreadable)."""
    kind = kind or console_kind()
    path = (cdir or console_dir(kind)) / (MAVROS_PARAMS if kind == "lab" else V2_MAVROS_PARAMS)
    try:
        import yaml
        data = yaml.safe_load(path.read_text())
    except Exception:
        return None
    found: list[str] = []

    def walk(node):
        if isinstance(node, dict):
            for k, v in node.items():
                if k == "plugin_allowlist" and isinstance(v, list):
                    found.extend(str(p) for p in v)
                else:
                    walk(v)
        elif isinstance(node, list):
            for v in node:
                walk(v)
    walk(data)
    return found or None


def sensor_config(cdir: Path | None = None, kind: str | None = None) -> dict | None:
    """What the console configures for its sensors (read-only). Console v2: the MID-360's fixed addresses."""
    kind = kind or console_kind()
    if kind != "lab":
        return dict(V2_LIDAR)
    try:
        cfg = json.loads(((cdir or console_dir(kind)) / DEVICE_CONFIG).read_text())
    except Exception:
        return None
    robot = cfg.get("active_robot") or ""
    entry = (cfg.get("robots") or {}).get(robot) or cfg
    plat = entry.get("platform") or {}
    rs = (plat.get("realsense") or {}).get("realsense") or {}
    return {"active_robot": robot,
            "lidar_ips": [x.get("ip") for x in entry.get("lidars") or [] if x.get("enabled", True) and x.get("ip")],
            "lidar_host_ip": plat.get("livox_host_ip") or None,
            "lidar_enabled": bool(plat.get("lidar_enable")),
            "color_profile": rs.get("color_profile"), "depth_profile": rs.get("depth_profile"),
            "align_depth": rs.get("align_depth"), "camera_imu": rs.get("imu")}


def serial_fcus() -> list[str]:
    """Flight controllers on this computer's USB (/dev/serial/by-id names)."""
    try:
        return sorted(p.name for p in Path("/dev/serial/by-id").iterdir() if FCU_PATTERN.search(p.name))
    except OSError:
        return []


def fcu_label(by_id: str) -> str:
    """'usb-CubePilot_CubeOrange+_4100...-if00' -> 'CubePilot CubeOrange+ (ttyACM0)': short enough for the console."""
    name = re.sub(r"^usb-", "", os.path.basename(by_id).split(":")[0])
    name = re.sub(r"_[0-9A-Fa-f]{8,}.*$", "", name).replace("_", " ")
    try:
        tty = os.path.basename(os.path.realpath(Path("/dev/serial/by-id") / os.path.basename(by_id).split(":")[0]))
    except OSError:
        tty = ""
    return f"{name} ({tty})" if tty and tty != os.path.basename(by_id) else name


def console_processes() -> dict:
    """Drivers running on this computer (the lab container's are in the same process list), and the FCU URL a MAVROS
    launch was given. "LiDAR" = console v2's live_lidar.launch.py; "lab" = the lab console itself is up."""
    out = {"drivers": {}, "fcu_url": None, "jazzy": False, "lab": False}
    for d in Path("/proc").iterdir():
        if not d.name.isdigit():
            continue
        try:
            args = (d / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        text = " ".join(a.decode("utf-8", "replace") for a in args if a)
        if not text:
            continue
        exe = os.path.basename(args[0].decode("utf-8", "replace"))
        if "src.console.main" in text:
            out["lab"] = True
        if exe.startswith("python") and "ros2" in text and "live_lidar.launch.py" in text:
            out["drivers"]["LiDAR"] = out["drivers"].get("LiDAR", 0) + 1
        if exe in DRIVERS:
            out["drivers"][DRIVERS[exe]] = out["drivers"].get(DRIVERS[exe], 0) + 1
            out["jazzy"] |= "/jazzy/" in text or text.startswith("/console/")
        m = re.search(r"fcu_url:=(\S+)", text)
        if m and ("mavros" in text or "aurelia" in text):
            out["fcu_url"] = m.group(1)
    return out


def host_addresses() -> dict:
    try:
        text = subprocess.run(["ip", "-4", "-o", "addr", "show"], capture_output=True, text=True, timeout=3).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    return {p[3].split("/")[0]: p[1] for p in (line.split() for line in text.splitlines()) if len(p) >= 4 and p[2] == "inet"}


def lidar_network(cfg: dict | None, addresses: dict) -> tuple[bool | None, str]:
    """Can this computer reach the MID-360 the console is configured for?"""
    if not cfg or not cfg.get("lidar_ips"):
        return None, "no Livox configured in the drone console"
    host = cfg.get("lidar_host_ip")
    if host and host in addresses:
        return True, f"host address {host} is up on {addresses[host]}"
    lidar = cfg["lidar_ips"][0]
    try:
        net = ipaddress.ip_network(lidar + "/24", strict=False)
    except ValueError:
        return False, f"invalid Livox address {lidar!r} in the console configuration"
    same = [a for a in addresses if ipaddress.ip_address(a) in net]
    if same:
        return True, f"{same[0]} is on the Livox subnet {net}"
    return False, (f"no interface on the Livox subnet {net} (the console expects host {host or '?'}, "
                   f"MID-360 {lidar}): plug in the LiDAR's Ethernet and give it that static address")


def udp_rmem_max() -> int | None:
    try:
        return int(Path("/proc/sys/net/core/rmem_max").read_text())
    except (OSError, ValueError):
        return None


def gather_facts(cdir: Path | None = None, kind: str | None = None) -> dict:
    kind = kind or console_kind()
    cdir = cdir or console_dir(kind)
    cfg = sensor_config(cdir, kind)
    return {"kind": kind, "console_dir": str(cdir),
            "present": (cdir / ("docker-compose.yml" if kind == "lab" else "console_v2.sh")).is_file(),
            "mavros_plugins": mavros_plugins(cdir, kind), "sensors": cfg, "fcus": serial_fcus(),
            "processes": console_processes(), "lidar_network": lidar_network(cfg, host_addresses()),
            "rmem_max": udp_rmem_max(), "t": round(time.time(), 2)}


# ---------------------------------------------------------------------------------- evaluation
def _row(name, status, value, hint=""):
    return {"name": name, "status": status, "value": value, "hint": hint}


def _unknown(names):
    """Humble cannot read the node names of Jazzy participants (the console container)."""
    known = [n for n in names if "UNKNOWN" not in n]
    return ", ".join(known) if known else "a node in another ROS 2 distribution (the drone console container)"


def evaluate(facts: dict, graph: dict | None, *, link_kind: str = "mavros", link_mode: str = "shadow",
             lidar_enabled: bool = False) -> list[dict]:
    """Preflight rows (name, status ok|warn|fail|info, value, hint) about the drone console (facts["kind"]: v2, lab)."""
    rows = []
    lab = facts.get("kind", "v2") == "lab"
    url = LAB_CONSOLE_URL if lab else CONSOLE_URL
    title = "the lab console" if lab else "console v2"
    graph = graph or {}
    pubs = graph.get("publishers", {})
    subs = graph.get("subscribers", {})
    procs = facts.get("processes") or {}
    drivers = procs.get("drivers") or {}
    plugins = facts.get("mavros_plugins")
    on_drone_graph = link_kind in ("mavros", "spine")
    if not facts.get("present") and not drivers:
        return [_row("Drone console", "info", f"not found ({facts.get('console_dir')})",
                     "agentic_nav then needs its own camera (--source realsense) and a MAVROS elsewhere")]
    running = [n for n in (("MAVROS", "RealSense", "Livox") if lab else ("MAVROS", "USB camera", "LiDAR")) if drivers.get(n)]
    rows.append(_row("Drone console", "ok" if running else "info",
                     f"{title}, " + (("running: " + ", ".join(running)) if running else "no console drivers running"),
                     f"its page: {url}" + ("" if lab or running else f"; start it: {START_V2}")))
    if lab and procs.get("lab") is False:                # asked for, but off: whatever runs here is not the lab console's
        rows[-1] = _row("Drone console", "warn", "the lab console is not running (off by default)",
                        "start it: docker start console-console-1; the native drivers seen below are console v2's")
        title = "console v2"
    if not lab and procs.get("lab"):
        rows.append(_row("Lab console", "warn", "also running (docker console-console-1): it competes for the LiDAR and MAVROS",
                         "off by default; if nobody asked for it: docker stop console-console-1"))

    # ---- who owns the flight controller
    fcus = facts.get("fcus") or []
    mavros_pub = pubs.get("state", 0) > 0
    if drivers.get("MAVROS"):
        fcu = facts["processes"].get("fcu_url") or (fcus[0] if fcus else "")
        rows.append(_row("MAVROS", "ok" if mavros_pub else "warn",
                         f"{title}'s MAVROS on this Jetson ({fcu_label(fcu) if fcu else '?'})",
                         fcu if mavros_pub else "the process runs but /mavros/state has no publisher yet"))
    elif mavros_pub:
        rows.append(_row("MAVROS", "ok", "publishing on this ROS graph (not the console's: another computer or a "
                                         "simulator)"))
    elif fcus:
        rows.append(_row("MAVROS", "fail" if on_drone_graph else "info",
                         f"not running; the flight controller ({fcu_label(fcus[0])}) is on this Jetson's USB",
                         (f"press Start MAVROS on the lab console page ({url})" if lab else f"start it: {START_V2}")
                         + "; agentic_nav never opens the flight controller itself"))
    else:
        rows.append(_row("MAVROS", "fail" if on_drone_graph else "info",
                         "no MAVROS on this Jetson or the network, and no flight controller on USB",
                         "plug in the CubeOrange+ USB cable, then " + ("Start MAVROS on the lab console page" if lab else START_V2)))

    # ---- can MAVROS take agentic_nav's live setpoints? (the link uses whichever of the two MAVROS subscribes to;
    # its own listener on these topics exists only while MAVROS subscribes, so it cannot make a count true)
    if mavros_pub:
        pos, vel = subs.get("position_setpoint", 0) > 0, subs.get("velocity_setpoint", 0) > 0
        if pos:
            rows.append(_row("Live setpoint path", "ok", "MAVROS subscribes to /mavros/setpoint_position/local: "
                                                         "agentic_nav sends positions"))
        elif vel:
            rows.append(_row("Live setpoint path", "ok", "MAVROS subscribes to /mavros/setpoint_velocity/cmd_vel_unstamped "
                                                         "(no setpoint_position): agentic_nav sends velocities",
                             "the plugins both consoles' MAVROS load (README, Live commanding)"))
        else:
            missing = plugins is not None and not ({"setpoint_position", "setpoint_velocity"} & set(plugins))
            why = ("its plugin allowlist has neither setpoint_position nor setpoint_velocity" if missing else
                   "nothing subscribes to /mavros/setpoint_position/local or /mavros/setpoint_velocity/cmd_vel_unstamped")
            rows.append(_row("Live setpoint path", "fail" if link_mode == "live" else "info",
                             f"live setpoints would reach nobody: {why}",
                             "shadow tests are unaffected; live needs setpoint_velocity (or setpoint_position) in the "
                             "console's MAVROS plugin allowlist" + (" (a change in ~/console, yours to make)" if lab else
                                                                    " (console_v2/config/mavros_params.yaml)")))
        if pubs.get("gps_raw", 0) == 0:
            rows.append(_row("GPS detail", "info", "no satellite count (/mavros/gpsstatus/gps1/raw is not published)",
                             "the console's MAVROS has no gps_status plugin; the GPS check uses NavSatFix status"))
    others = [n for n in graph.get("position_setpoint_publishers", []) if n != "/agentic_nav"]
    if others:
        rows.append(_row("Other commanders", "fail", f"/mavros/setpoint_position/local is published by {_unknown(others)}",
                         "only agentic_nav (live) may publish position setpoints"))
    pad = [n for n in graph.get("velocity_setpoint_publishers", []) if n != "/agentic_nav"]   # agentic_nav live: its own
    if pad and not lab:                                  # console v2 has no drive pad: nobody should publish here
        rows.append(_row("Other velocity commander", "warn" if link_mode == "live" else "info",
                         f"{_unknown(pad)} publishes /mavros/setpoint_velocity/cmd_vel_unstamped",
                         "console v2 commands nothing, so this is another program (the lab console's drive pad, if it runs). "
                         "agentic_nav stops commanding for good when it sends"))
    elif pad:
        rows.append(_row("Console drive pad", "warn" if link_mode == "live" else "info",
                         f"{_unknown(pad)} publishes /mavros/setpoint_velocity/cmd_vel_unstamped",
                         "in GUIDED its drive pad moves the drone too (its \"forward\" goes east: MAVROS reads it in the "
                         "world frame). agentic_nav stops commanding for good when the pad sends; do not use the pad "
                         "while agentic_nav is live"))

    # ---- sensors the console publishes
    if drivers.get("RealSense") and pubs.get("color", 0) == 0:
        rows.append(_row("Console camera", "warn", "realsense2_camera runs but publishes no compressed colour",
                         "restart the RealSense driver from the drone console page"))
    sensors = facts.get("sensors") or {}
    net_ok, net_msg = facts.get("lidar_network") or (None, "")
    lidar_pub = pubs.get("lidar", 0) > 0
    if not lab:
        if drivers.get("USB camera") and pubs.get("color", 0) == 0:
            rows.append(_row("Console camera", "warn", "the USB camera node runs but /camera/usb/image_raw has no publisher",
                             "systemctl --user restart usb-camera"))
        if lidar_pub:
            rows.append(_row("Console LiDAR", "ok", "voxel world publishing on /track_fly/lidar/voxel_world"))
        else:
            rows.append(_row("Console LiDAR", "fail" if lidar_enabled else "info", "no voxel world",
                             net_msg if net_ok is False else f"is the MID-360 powered? Then: {START_V2}"))
        if lidar_enabled and pubs.get("lidar_raw", 0) == 0:
            rows.append(_row("Raw LiDAR cloud", "fail", "--lidar needs raw scans on /mavros/livox/lidar: no publisher",
                             "console v2 keeps the raw scans on domain 96 and publishes only the voxel world"))
    elif lidar_pub:
        rows.append(_row("Console LiDAR", "ok" if lidar_enabled else "info",
                         "MID-360 publishing on /mavros/livox/lidar" + ("" if lidar_enabled else " (not used)"),
                         "" if lidar_enabled else "start with --lidar ros to add it to the 3D map"))
    elif sensors.get("lidar_ips") or drivers.get("Livox"):
        rows.append(_row("Console LiDAR", "fail" if lidar_enabled else "info", "no MID-360 cloud",
                         net_msg if net_ok is False else "is the MID-360 powered and its driver started?"))
    rmem = facts.get("rmem_max")
    if rmem is not None and rmem < BIG_UDP_BYTES and lidar_enabled:
        # measured 2026-11-05: 0.5 MB clouds at 10 Hz over UDP-only DDS with 208 KB buffers arrived complete (10.1 Hz,
        # 0 lost); raw 0.9 MB images at 15 Hz did not (2.6 fps). The LiDAR row shows the rate actually received.
        rows.append(_row("UDP buffers", "info", f"net.core.rmem_max {rmem // 1024} KB",
                         "enough for the MID-360 in a loopback test; if the LiDAR row shows < 8 Hz: "
                         "sudo bash sudo_setup.sh --udp-buffers"))
    return rows


def summary_pill(rows: list[dict]) -> tuple[str, str]:
    """(text, class) for the console header pill."""
    get = {r["name"]: r for r in rows}
    if "Drone console" in get and get["Drone console"]["value"].startswith("not found"):
        return "drone console: not found", ""
    mav = get.get("MAVROS", {}).get("status")
    lid = get.get("Console LiDAR", {})
    parts = ["MAVROS " + ("✓" if mav == "ok" else "✗")]
    if lid:
        parts.append("LiDAR " + ("✓" if "publishing" in lid.get("value", "") else "✗"))
    worst = "bad" if any(r["status"] == "fail" for r in rows) else (
        "warn" if any(r["status"] == "warn" for r in rows) else "ok")
    name = "lab console" if get.get("Drone console", {}).get("value", "").startswith("the lab console") else "console v2"
    return f"{name}: " + " · ".join(parts), worst


# ---------------------------------------------------------------------------------- graph monitor
class DroneConsoleMonitor:
    """Watches the drone console from the ROS graph (publisher/subscriber counts, every `period_s`) and the
    process list (every 5 periods). Its node subscribes to nothing and publishes nothing."""

    def __init__(self, ns: str = NS, period_s: float = 2.0, cdir: Path | None = None,
                 kind: str | None = None):
        self.kind = kind or console_kind()
        self.ns, self.period_s, self.cdir = ns.rstrip("/"), float(period_s), cdir
        self.facts: dict = {}
        self.graph: dict = {}
        self.node = None
        self.error = None
        self._stop = threading.Event()
        self._thread = None

    def start(self):
        import rclpy
        if not rclpy.ok():
            rclpy.init()
        self.node = rclpy.create_node("agentic_nav_console_watch", enable_rosout=False,
                                      start_parameter_services=False)
        self.facts = gather_facts(self.cdir, self.kind)
        self._thread = threading.Thread(target=self._loop, daemon=True, name="drone-console")
        self._thread.start()
        return self

    def _publisher_names(self, t):
        try:
            return sorted({(i.node_namespace.rstrip("/") + "/" + i.node_name) if i.node_namespace != "/"
                           else "/" + i.node_name for i in self.node.get_publishers_info_by_topic(t)})
        except Exception:
            return []

    def poll_graph(self) -> dict:
        n = self.node
        pubs, subs = {}, {}
        for name in topics(self.kind):
            t = topic(name, self.ns, self.kind)
            pubs[name] = n.count_publishers(t)
            subs[name] = n.count_subscribers(t)
        return {"publishers": pubs, "subscribers": subs, "t": round(time.time(), 2),
                "position_setpoint_publishers": self._publisher_names(topic("position_setpoint", self.ns))
                if pubs["position_setpoint"] else [],
                "velocity_setpoint_publishers": self._publisher_names(topic("velocity_setpoint", self.ns))
                if pubs["velocity_setpoint"] else []}

    def _loop(self):
        i = 0
        while not self._stop.is_set():
            try:
                self.graph = self.poll_graph()
                i += 1
                if i % 5 == 0:
                    self.facts = gather_facts(self.cdir, self.kind)
                self.error = None
            except Exception as exc:                     # the context may be shutting down
                self.error = repr(exc)
            self._stop.wait(self.period_s)

    def rows(self, link_kind="mavros", link_mode="shadow", lidar_enabled=False) -> list[dict]:
        return evaluate(self.facts, self.graph, link_kind=link_kind, link_mode=link_mode, lidar_enabled=lidar_enabled)

    def info(self, **kw) -> dict:
        rows = self.rows(**kw)
        text, cls = summary_pill(rows)
        return {"rows": rows, "pill": text, "pill_class": cls, "graph": self.graph,
                "facts": {k: v for k, v in self.facts.items() if k != "sensors"}, "error": self.error}

    def stop(self):
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=3)
        if self.node is not None:
            try:
                self.node.destroy_node()
            except Exception:
                pass
            self.node = None
