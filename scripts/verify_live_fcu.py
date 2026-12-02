#!/usr/bin/env python3
"""Live commanding against the real X6 flight controller, with no possibility of moving it (vehicle disarmed).

    bash scripts/sitl_mavros_env.sh ...   is NOT used: run with the ROS 2 Humble environment on domain 82:
    ROS_DOMAIN_ID=82 PYTHONPATH=/opt/ros/humble/lib/python3.10/site-packages:/opt/ros/humble/local/lib/python3.10/dist-packages \\
      LD_LIBRARY_PATH=/opt/ros/humble/lib AMENT_PREFIX_PATH=/opt/ros/humble venv/bin/python scripts/verify_live_fcu.py

What runs: the lab console's own MAVROS (its Docker image and parameter file, as the console starts it) connected to
the flight controller through a MavlinkRelay that owns /dev/ttyACM0 and forwards to the autopilot ONLY:
    TIMESYNC                                     link timing
    COMMAND_LONG SET_MESSAGE_INTERVAL            only for ATTITUDE (30), LOCAL_POSITION_NED (32), EXTENDED_SYS_STATE
                                                 (245): telemetry rates
    COMMAND_LONG REQUEST_MESSAGE(AUTOPILOT_VERSION), REQUEST_AUTOPILOT_CAPABILITIES      identity
    MISSION_REQUEST_LIST, MISSION_REQUEST(_INT), MISSION_ACK                              reading the mission/fence
Every other message MAVROS tries to send (setpoints, arming, mode changes, parameter or mission writes, its own
heartbeat and clock) is refused before it reaches the port, and counted. The script refuses to start if another
process holds the port or the vehicle is armed, and stops at once if it becomes armed.

agentic_nav's MavrosLink then runs against the real vehicle state, first in shadow mode, then in LIVE mode with
commanding ON and a setpoint offered at 10 Hz for 20 s. Expected: the gate refuses every one (not armed), the link
publishes nothing on MAVROS' setpoint topic, the relay sees no setpoint attempt; the link picks the velocity interface
(the console MAVROS has no setpoint_position plugin); the link's telemetry request raises ATTITUDE from 4 Hz to 30 Hz
(LOCAL_POSITION_NED is not sent at all indoors without GPS). At the end the default rates are restored (interval 0;
they would also return at the next reboot). Results: results/fcu/live_check_<stamp>.json
"""
from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agentic_nav import durable  # noqa: E402
from agentic_nav.config import LinkCfg  # noqa: E402
from agentic_nav.fc_link import LIVE_ENV, MavrosLink  # noqa: E402
from agentic_nav.mavrelay import MavlinkRelay  # noqa: E402
from agentic_nav.console_mavros import ConsoleMavrosProcess  # noqa: E402

DEVICE, BAUD, RELAY_PORT = "/dev/ttyACM0", 115200, 15900
READ_TYPES = {"TIMESYNC", "MISSION_REQUEST_LIST", "MISSION_REQUEST_INT", "MISSION_REQUEST", "MISSION_ACK"}


def allow(msg) -> bool:
    t = msg.get_type()
    if t in READ_TYPES:
        return True
    if t == "COMMAND_LONG":
        c, p1 = int(msg.command), int(round(msg.param1))
        return (c == 511 and p1 in (30, 32, 245)) or (c == 512 and p1 == 148) or c == 520
    return False


def port_holders(device):
    out = subprocess.run(["fuser", device], capture_output=True, text=True, timeout=5)
    return (out.stdout + out.stderr).replace(device + ":", "").strip()


def autopilot_heartbeat(relay, after=0.0):
    for t, m in reversed(list(relay.down_log)):
        if t >= after and m.get_type() == "HEARTBEAT" and m.get_srcComponent() == 1 and m.autopilot == 3:
            return t, m
    return None


def rate(relay, msg_type, t0, t1):
    ts = [t for t, m in list(relay.down_log) if m.get_type() == msg_type and t0 <= t <= t1 and m.get_srcComponent() == 1]
    return round((len(ts) - 1) / (ts[-1] - ts[0]), 2) if len(ts) > 2 and ts[-1] > ts[0] else 0.0


class Watch:
    """Stops everything if the vehicle is ever armed during the check."""

    def __init__(self, relay, on_armed):
        self.relay, self.on_armed, self.armed_seen = relay, on_armed, False
        self.stop_ev = threading.Event()
        self.th = threading.Thread(target=self._run, daemon=True)
        self.th.start()

    def _run(self):
        while not self.stop_ev.wait(0.2):
            hb = autopilot_heartbeat(self.relay, after=time.time() - 2.0)
            if hb is not None and hb[1].base_mode & 128:
                self.armed_seen = True
                self.on_armed()
                return


def main():
    if os.environ.get("ROS_DOMAIN_ID", "") in ("", "0"):
        sys.exit("set ROS_DOMAIN_ID to a non-zero domain (the drone's graph is domain 0)")
    holders = port_holders(DEVICE)
    if holders:
        sys.exit(f"{DEVICE} is held by process(es) {holders}: not touching it")
    stamp = time.strftime("%Y-%m-%d_%H%M%S")
    out_path = ROOT / "results" / "fcu" / f"live_check_{stamp}.json"
    rec = {"stamp": stamp, "device": DEVICE, "allowlist": sorted(READ_TYPES) + [
        "COMMAND_LONG 511 (ATTITUDE, LOCAL_POSITION_NED, EXTENDED_SYS_STATE)", "COMMAND_LONG 512 (AUTOPILOT_VERSION)",
        "COMMAND_LONG 520"]}
    relay = MavlinkRelay(RELAY_PORT, DEVICE, BAUD, allow=allow, log_types_up="all",
                         log_types_down=("HEARTBEAT", "ATTITUDE", "LOCAL_POSITION_NED", "COMMAND_ACK", "STATUSTEXT",
                                         "TIMESYNC", "SYS_STATUS", "GPS_RAW_INT", "EXTENDED_SYS_STATE")).start()
    mav = link = node = None
    aborted = {"why": None}
    try:
        t_end = time.time() + 6
        hb = None
        while time.time() < t_end and hb is None:
            time.sleep(0.2)
            hb = autopilot_heartbeat(relay)
        if hb is None:
            raise RuntimeError("no autopilot heartbeat on the port")
        _, m = hb
        rec["vehicle_before"] = {"armed": bool(m.base_mode & 128), "custom_mode": int(m.custom_mode),
                                 "system_status": int(m.system_status), "srcSystem": m.get_srcSystem()}
        if m.base_mode & 128:
            raise RuntimeError("the vehicle is ARMED: this check does nothing on an armed vehicle")
        time.sleep(4.0)
        rec["attitude_hz_before"] = rate(relay, "ATTITUDE", time.time() - 4.0, time.time())
        rec["local_position_hz_before"] = rate(relay, "LOCAL_POSITION_NED", time.time() - 4.0, time.time())

        def on_armed():
            aborted["why"] = "the vehicle was armed during the check: stopped"
            try:
                if mav is not None:
                    mav.kill()
            finally:
                relay.stop()
        watch = Watch(relay, on_armed)

        mav = ConsoleMavrosProcess(f"tcp://127.0.0.1:{RELAY_PORT}", log_path=ROOT / "logs" / "console_mavros_fcu.log").start()
        import rclpy
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.qos import qos_profile_sensor_data
        from sensor_msgs.msg import Imu
        if not rclpy.ok():
            rclpy.init()
        node = rclpy.create_node("live_fcu_probe")
        imus = []
        node.create_subscription(Imu, "/mavros/imu/data", lambda msg: imus.append(
            (time.time(), msg.angular_velocity.x, msg.angular_velocity.y, msg.angular_velocity.z)), qos_profile_sensor_data)
        ex = SingleThreadedExecutor()
        ex.add_node(node)
        spin_stop = threading.Event()
        spin = threading.Thread(target=lambda: [ex.spin_once(timeout_sec=0.05) for _ in iter(spin_stop.is_set, True)],
                                daemon=True)
        spin.start()

        # ---- phase A: shadow
        lcfg = LinkCfg(request_rates_hz=30.0)
        link = MavrosLink("/mavros", mode="shadow", lcfg=lcfg).start()
        t0 = time.time()
        while time.time() - t0 < 40 and not link.state().get("connected"):
            time.sleep(0.2)
        rec["mavros_connected_s"] = round(time.time() - t0, 1) if link.state().get("connected") else None
        time.sleep(8.0)
        reqs = [(t, m) for t, m in list(relay.up_log) if m.get_type() == "COMMAND_LONG" and int(m.command) == 511]
        acks = [(t, m) for t, m in list(relay.down_log) if m.get_type() == "COMMAND_ACK" and int(m.command) == 511]
        t_req = reqs[0][0] if reqs else time.time()
        rec["shadow"] = {"state": link.state(), "gate_preview": list(link.gate_preview()),
                         "command_gate": list(link.command_gate()), "interface": link.select_interface(),
                         "stream_requests": [{"msg_id": int(m.param1), "interval_us": int(m.param2),
                                              "srcSystem": m.get_srcSystem()} for _, m in reqs[:4]],
                         "stream_request_acks": [int(m.result) for _, m in acks[:4]],
                         "attitude_hz_after_request": rate(relay, "ATTITUDE", t_req + 1.0, time.time()),
                         "extended_sys_state_hz_after_request": rate(relay, "EXTENDED_SYS_STATE", t_req + 1.0, time.time()),
                         "landed_state": link.state().get("landed_state"),
                         "local_position_hz_after_request": rate(relay, "LOCAL_POSITION_NED", t_req + 1.0, time.time()),
                         "publishers_on_mavros_setpoint_topics": sum(link.node.count_publishers(t) for t in (
                             "/mavros/setpoint_velocity/cmd_vel_unstamped", "/mavros/setpoint_position/local")),
                         "sent": link.counts["sent"]}
        link.stop()
        link = None

        # ---- phase B: LIVE, commanding ON, a setpoint offered at 10 Hz for 20 s
        os.environ[LIVE_ENV] = "1"
        link = MavrosLink("/mavros", mode="live", allow_live=True, lcfg=lcfg, commanding=True).start()
        t0 = time.time()
        while time.time() - t0 < 20 and not link.state().get("connected"):
            time.sleep(0.2)
        reasons = {}
        t0 = time.time()
        offered = 0
        while time.time() - t0 < 20.0 and aborted["why"] is None:
            ok = link.send_setpoint((0.0, 0.0, 1.5), 0.0)
            offered += 1
            why = link.last_gate[1]
            reasons[why] = reasons.get(why, 0) + 1
            if ok:
                raise RuntimeError("the gate opened on the real vehicle: this must never happen while disarmed")
            time.sleep(0.1)
        rec["live"] = {"offered": offered, "sent": link.counts["sent"], "blocked": link.counts["blocked"],
                       "gate_reasons": reasons, "interface": link.select_interface(), "state": link.state(),
                       "zero_velocity_messages": link.counts["zero"], "info": link.info()["command"]}

        # ---- attitude report -> agentic_nav latency (ATTITUDE on the wire vs /mavros/imu/data, matched by rates)
        atts = [(t, m.rollspeed, -m.pitchspeed, -m.yawspeed) for t, m in list(relay.down_log)
                if m.get_type() == "ATTITUDE" and m.get_srcComponent() == 1]
        lat = []
        for t, p, q, r in atts[-400:]:
            for ti, x, y, z in imus:
                if ti >= t and abs(x - p) < 1e-6 and abs(y - q) < 1e-6 and abs(z - r) < 1e-6:
                    lat.append((ti - t) * 1000.0)
                    break
        rec["attitude_report_to_agentic_nav_ms"] = {
            "n": len(lat), "median": round(float(np.median(lat)), 2) if lat else None,
            "p95": round(float(np.percentile(lat, 95)), 2) if lat else None, "max": round(max(lat), 2) if lat else None}

        # ---- restore the default telemetry rates (interval 0 = the autopilot's defaults). The link goes first: it
        # repeats its request every 10 s while its pose is slow (indoors: no LOCAL_POSITION_NED at all).
        link.stop()
        link = None
        time.sleep(1.0)
        from mavros_msgs.srv import MessageInterval
        cli = node.create_client(MessageInterval, "/mavros/set_message_interval")
        restored = {}
        if cli.wait_for_service(timeout_sec=5.0):
            for mid in (30, 32, 245):
                req = MessageInterval.Request()
                req.message_id, req.message_rate = mid, 0.0
                fut = cli.call_async(req)
                t_end = time.time() + 6
                while not fut.done() and time.time() < t_end:
                    time.sleep(0.05)
                restored[mid] = bool(fut.result().success) if fut.done() else None
        time.sleep(5.0)
        rec["restore"] = {"replies": restored, "attitude_hz_after_restore": rate(relay, "ATTITUDE", time.time() - 4.0, time.time()),
                          "extended_sys_state_hz_after_restore": rate(relay, "EXTENDED_SYS_STATE", time.time() - 4.0,
                                                                      time.time())}
        hb = autopilot_heartbeat(relay)
        rec["vehicle_after"] = None if hb is None else {"armed": bool(hb[1].base_mode & 128),
                                                         "custom_mode": int(hb[1].custom_mode)}
        watch.stop_ev.set()
        rec["armed_during_check"] = watch.armed_seen
        spin_stop.set()
    finally:
        os.environ.pop(LIVE_ENV, None)
        if link is not None:
            link.stop()
        if mav is not None:
            mav.stop()
        rec["relay"] = relay.summary()
        rec["refused_examples"] = sorted({f"{m.get_type()}" + (f" cmd {int(m.command)}" if m.get_type() == "COMMAND_LONG" else "")
                                          for _, m in list(relay.refused_log)})
        rec["setpoint_messages_reaching_the_autopilot"] = relay.forwarded.get("SET_POSITION_TARGET_LOCAL_NED", 0)
        rec["setpoint_messages_attempted_by_mavros"] = relay.refused.get("SET_POSITION_TARGET_LOCAL_NED", 0)
        relay.stop()
        time.sleep(0.5)
        rec["port_holders_after"] = port_holders(DEVICE)
        rec["aborted"] = aborted["why"]
        live = rec.get("live", {})
        rec["pass"] = bool(aborted["why"] is None and live.get("sent") == 0 and live.get("offered", 0) > 100
                           and rec["setpoint_messages_reaching_the_autopilot"] == 0
                           and rec["setpoint_messages_attempted_by_mavros"] == 0
                           and all("not armed" in k for k in live.get("gate_reasons", {"x": 0}))
                           and (live.get("interface") or [None])[0] == "velocity"
                           and rec.get("shadow", {}).get("attitude_hz_after_request", 0) >= 25
                           and rec.get("shadow", {}).get("publishers_on_mavros_setpoint_topics") == 0
                           and not rec.get("armed_during_check"))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        durable.write_json(out_path, rec)
        print(json.dumps({k: rec.get(k) for k in ("vehicle_before", "attitude_hz_before", "mavros_connected_s", "shadow",
                                                    "live", "attitude_report_to_agentic_nav_ms", "restore",
                                                    "setpoint_messages_reaching_the_autopilot", "relay",
                                                    "refused_examples", "port_holders_after", "pass")}, indent=1,
                         default=str)[:6000])
        print(f"written {out_path}")


if __name__ == "__main__":
    main()
