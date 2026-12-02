#!/usr/bin/env python3
"""Read-only probe of the real flight controller: identity, parameters, streams, link timing.

    venv/bin/python scripts/fcu_readonly_probe.py [--device /dev/ttyACM0] [--out results/fcu]

What it may send to the autopilot, and nothing else (enforced in code: any other message raises before it is
written to the port):
  PARAM_REQUEST_LIST, PARAM_REQUEST_READ    read parameters
  COMMAND_LONG MAV_CMD_REQUEST_MESSAGE      only for AUTOPILOT_VERSION (firmware version)
  TIMESYNC                                  link round-trip time
It sends no heartbeat (the autopilot does not treat it as a ground station), uses system id 254 (not the
ground-station id 255), never arms, never changes a mode or a parameter, never sends a setpoint or an RC value.
It refuses to start if another process holds the serial port.
"""
from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

os.environ.setdefault("MAVLINK20", "1")
from pymavlink import mavutil  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
ALLOWED_MSG_IDS = {21, 20, 76, 111}            # PARAM_REQUEST_LIST, PARAM_REQUEST_READ, COMMAND_LONG, TIMESYNC
MAV_CMD_REQUEST_MESSAGE, AUTOPILOT_VERSION = 512, 148


class ReadOnlyMaster:
    """A pymavlink connection whose send path only lets the allowlisted read requests through."""

    def __init__(self, device: str, baud: int):
        self.m = mavutil.mavlink_connection(device, baud=baud, source_system=254, source_component=191,
                                            autoreconnect=False)
        original = self.m.mav.send

        def guarded(msg, force_mavlink1=False):
            mid = msg.get_msgId()
            if mid not in ALLOWED_MSG_IDS:
                raise PermissionError(f"refusing to send {msg.get_type()} (id {mid}) to the autopilot")
            if mid == 76 and not (int(msg.command) == MAV_CMD_REQUEST_MESSAGE and int(msg.param1) == AUTOPILOT_VERSION):
                raise PermissionError(f"refusing COMMAND_LONG {int(msg.command)}: only REQUEST_MESSAGE(AUTOPILOT_VERSION)")
            return original(msg, force_mavlink1=force_mavlink1)
        self.m.mav.send = guarded


def port_holders(device: str) -> str:
    try:
        out = subprocess.run(["fuser", device], capture_output=True, text=True, timeout=5)
        return (out.stdout + out.stderr).replace(device + ":", "").strip()
    except FileNotFoundError:
        return ""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--device", default="/dev/ttyACM0")
    ap.add_argument("--baud", type=int, default=115200)
    ap.add_argument("--out", default=str(ROOT / "results" / "fcu"))
    ap.add_argument("--listen-s", type=float, default=10.0)
    args = ap.parse_args()
    holders = port_holders(args.device)
    if holders:
        sys.exit(f"{args.device} is held by process(es) {holders}: not touching it")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    ro = ReadOnlyMaster(args.device, args.baud)
    m = ro.m
    # The autopilot's own heartbeat (ArduPilot, component 1). The X6 also forwards another node's heartbeat
    # (system 1, component 0, autopilot 8 "invalid", type 27); pymavlink's wait_heartbeat() can latch that one.
    hb, t_end = None, time.time() + 10
    while time.time() < t_end:
        h = m.recv_match(type="HEARTBEAT", blocking=True, timeout=1.0)
        if h is not None and h.get_srcComponent() == 1 and h.autopilot == mavutil.mavlink.MAV_AUTOPILOT_ARDUPILOTMEGA:
            hb = h
            break
    if hb is None:
        sys.exit("no heartbeat from the autopilot within 10 s")
    sysid, compid = hb.get_srcSystem(), hb.get_srcComponent()
    m.target_system, m.target_component = sysid, compid
    armed = bool(hb.base_mode & mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED)
    mode = mavutil.mode_string_v10(hb)
    print(f"heartbeat: system {sysid}, component {compid}, autopilot {hb.autopilot}, type {hb.type}, mode {mode}, "
          f"{'ARMED' if armed else 'disarmed'}")
    if armed:
        sys.exit("the vehicle is ARMED: this probe does nothing on an armed vehicle")

    # 1. passive: what streams arrive, at what rates (nothing is requested)
    counts, first, last, msgs = Counter(), {}, {}, {}
    t_end = time.time() + args.listen_s
    while time.time() < t_end:
        msg = m.recv_match(blocking=True, timeout=0.5)
        if msg is None or msg.get_type() == "BAD_DATA":
            continue
        t = msg.get_type()
        counts[t] += 1
        first.setdefault(t, time.time())
        last[t] = time.time()
        msgs[t] = msg
    rates = {t: round((counts[t] - 1) / max(last[t] - first[t], 1e-3), 2) if counts[t] > 1 else 0.0 for t in counts}
    print("streams (Hz):", json.dumps(dict(sorted(rates.items())), indent=None)[:1500])
    statustext = [msgs["STATUSTEXT"].text] if "STATUSTEXT" in msgs else []

    # 2. firmware version
    version = None
    m.mav.command_long_send(sysid, compid, MAV_CMD_REQUEST_MESSAGE, 0, AUTOPILOT_VERSION, 0, 0, 0, 0, 0, 0)
    v = m.recv_match(type="AUTOPILOT_VERSION", blocking=True, timeout=3)
    if v is not None:
        sw = v.flight_sw_version
        version = {"flight_sw": f"{(sw >> 24) & 0xff}.{(sw >> 16) & 0xff}.{(sw >> 8) & 0xff}",
                   "release_type": sw & 0xff, "git": bytes(v.flight_custom_version).hex()[:16],
                   "board_version": v.board_version, "capabilities": v.capabilities, "uid": v.uid}
        print("firmware:", version)

    # 3. link round trip (TIMESYNC: the autopilot answers with its own clock)
    rtts = []
    for _ in range(20):
        ts1 = time.monotonic_ns()
        m.mav.timesync_send(0, ts1)
        t0 = time.monotonic()
        while time.monotonic() - t0 < 0.5:
            r = m.recv_match(type="TIMESYNC", blocking=True, timeout=0.5)
            if r is not None and r.tc1 != 0 and r.ts1 == ts1:
                rtts.append((time.monotonic_ns() - ts1) / 1e6)
                break
        time.sleep(0.05)
    if rtts:
        print(f"TIMESYNC round trip over {args.device}: median {statistics.median(rtts):.2f} ms, "
              f"max {max(rtts):.2f} ms ({len(rtts)} of 20 answered)")

    # 4. all parameters
    params, total = {}, None
    m.mav.param_request_list_send(sysid, compid)
    t_last = time.time()
    while time.time() - t_last < 4.0:
        p = m.recv_match(type="PARAM_VALUE", blocking=True, timeout=1.0)
        if p is None:
            continue
        name = p.param_id if isinstance(p.param_id, str) else p.param_id.decode(errors="replace")
        params[name.rstrip("\x00")] = p.param_value
        total = p.param_count
        t_last = time.time()
    missing_tries = 0
    while total and len(params) < total and missing_tries < 3:      # re-read what was lost (by index)
        have = len(params)
        missing_tries += 1
        m.mav.param_request_list_send(sysid, compid)
        t_last = time.time()
        while time.time() - t_last < 3.0:
            p = m.recv_match(type="PARAM_VALUE", blocking=True, timeout=1.0)
            if p is None:
                continue
            name = p.param_id if isinstance(p.param_id, str) else p.param_id.decode(errors="replace")
            params[name.rstrip("\x00")] = p.param_value
            t_last = time.time()
        if len(params) == have:
            break
    print(f"parameters: {len(params)} of {total}")
    stamp = time.strftime("%Y-%m-%d_%H%M%S")
    record = {"stamp": stamp, "device": args.device, "system_id": sysid, "component_id": compid,
              "mode": mode, "armed": armed, "streams_hz": rates, "version": version,
              "timesync_rtt_ms": rtts, "statustext": statustext, "param_count": total, "params": params}
    (out / f"fcu_{stamp}.json").write_text(json.dumps(record, indent=1, default=str))
    with open(out / f"fcu_{stamp}.parm", "w") as f:
        for k in sorted(params):
            f.write(f"{k},{params[k]:.9g}\n")
    print(f"written: {out / f'fcu_{stamp}.json'} and .parm")
    m.close()


if __name__ == "__main__":
    main()
