"""A MAVLink relay between MAVROS and an autopilot that sees (and can refuse) every message.

  MAVROS --tcp--> MavlinkRelay --tcp or serial--> autopilot (SITL, or the real flight controller)

* Autopilot -> MAVROS: bytes are forwarded unchanged; a parsed copy is counted and logged.
* MAVROS -> autopilot: the byte stream is parsed into whole MAVLink messages; each one is passed to `allow(msg)`
  and forwarded byte-exact only if it returns True. Refused messages are counted by type and never written.
  Bytes that do not form a valid message are dropped.

Uses: timestamps for latency measurements (when MAVROS put a setpoint on the wire, when a position report left the
autopilot), the exact fields of what MAVROS sends, and on the real flight controller a hard allowlist so that a
read-only test cannot send anything else (scripts/verify_live_fcu.py).
"""
from __future__ import annotations

import os
import socket
import threading
import time
from collections import Counter, deque

os.environ.setdefault("MAVLINK20", "1")
from pymavlink import mavutil  # noqa: E402


class MavlinkRelay:
    def __init__(self, listen_port: int, upstream: str, baud: int = 115200, allow=None, keep: int = 20000,
                 log_types_up=("SET_POSITION_TARGET_LOCAL_NED", "COMMAND_LONG", "COMMAND_INT", "SET_MODE"),
                 log_types_down=("LOCAL_POSITION_NED", "ATTITUDE", "HEARTBEAT", "COMMAND_ACK", "STATUSTEXT",
                                 "POSITION_TARGET_LOCAL_NED")):
        """upstream: 'tcp:HOST:PORT' or a serial device path ('/dev/ttyACM0')."""
        self.listen_port, self.upstream, self.baud = int(listen_port), upstream, baud
        self.allow = allow or (lambda msg: True)
        self.log_all_up = log_types_up == "all"
        self.log_types_up, self.log_types_down = set(() if self.log_all_up else log_types_up), set(log_types_down)
        self.up_log = deque(maxlen=keep)       # (t, msg) MAVROS -> autopilot, forwarded
        self.down_log = deque(maxlen=keep)     # (t, msg) autopilot -> MAVROS
        self.forwarded, self.refused, self.down_counts = Counter(), Counter(), Counter()
        self.refused_log = deque(maxlen=200)
        self._stop = threading.Event()
        self._client = None
        self._up = None
        self._threads = []
        self.error = None

    # ------------------------------------------------------------------ lifecycle
    def start(self):
        if self.upstream.startswith("tcp:"):
            _, host, port = self.upstream.split(":")
            self._up = socket.create_connection((host, int(port)), timeout=10)
            self._up.settimeout(0.2)
            self._up_read = lambda: self._up.recv(4096)
            self._up_write = self._up.sendall
        else:
            import serial
            self._up = serial.Serial(self.upstream, self.baud, timeout=0.05, exclusive=True)
            self._up_read = lambda: self._up.read(4096)
            self._up_write = self._up.write
        self._srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._srv.bind(("127.0.0.1", self.listen_port))
        self._srv.listen(1)
        self._srv.settimeout(0.2)
        for fn, name in ((self._accept_loop, "relay-accept"), (self._down_loop, "relay-down")):
            th = threading.Thread(target=fn, daemon=True, name=name)
            th.start()
            self._threads.append(th)
        return self

    def stop(self):
        self._stop.set()
        for th in self._threads:
            th.join(timeout=2)
        for s in (self._client, self._srv, self._up):
            try:
                if s is not None:
                    s.close()
            except Exception:
                pass

    # ------------------------------------------------------------------ MAVROS side
    def _accept_loop(self):
        while not self._stop.is_set():
            try:
                c, _ = self._srv.accept()
            except socket.timeout:
                continue
            except OSError:
                return
            c.settimeout(0.2)
            c.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
            if self._client is not None:            # one MAVROS at a time; a reconnect replaces it
                try:
                    self._client.close()
                except Exception:
                    pass
            self._client = c
            th = threading.Thread(target=self._up_loop, args=(c,), daemon=True, name="relay-up")
            th.start()
            self._threads.append(th)

    def _up_loop(self, c):
        parser = mavutil.mavlink.MAVLink(None)
        parser.robust_parsing = True
        while not self._stop.is_set():
            try:
                data = c.recv(4096)
            except socket.timeout:
                continue
            except OSError:
                return
            if not data:
                return
            t = time.time()
            try:
                msgs = parser.parse_buffer(data) or []
            except Exception as exc:
                self.error = repr(exc)
                continue
            for msg in msgs:
                if msg.get_type() == "BAD_DATA":
                    continue
                if not self.allow(msg):
                    self.refused[msg.get_type()] += 1
                    self.refused_log.append((t, msg))
                    continue
                try:
                    self._up_write(msg.get_msgbuf())
                except Exception as exc:
                    self.error = repr(exc)
                    return
                self.forwarded[msg.get_type()] += 1
                if self.log_all_up or msg.get_type() in self.log_types_up:
                    self.up_log.append((t, msg))

    # ------------------------------------------------------------------ autopilot side
    def _down_loop(self):
        parser = mavutil.mavlink.MAVLink(None)
        parser.robust_parsing = True
        while not self._stop.is_set():
            try:
                data = self._up_read()
            except socket.timeout:
                continue
            except Exception as exc:
                self.error = repr(exc)
                time.sleep(0.05)
                continue
            if not data:
                if self.upstream.startswith("tcp:"):
                    self.error = "upstream closed"
                    return
                continue
            t = time.time()
            c = self._client
            if c is not None:
                try:
                    c.sendall(data)
                except OSError:
                    pass
            try:
                msgs = parser.parse_buffer(data) or []
            except Exception:
                continue
            for msg in msgs:
                tp = msg.get_type()
                if tp == "BAD_DATA":
                    continue
                self.down_counts[tp] += 1
                if tp in self.log_types_down:
                    self.down_log.append((t, msg))

    # ------------------------------------------------------------------ queries
    def rate_hz(self, msg_type: str, window_s: float = 3.0, src_component: int | None = 1) -> float:
        now = time.time()
        ts = [t for t, m in list(self.down_log) if m.get_type() == msg_type and now - t <= window_s
              and (src_component is None or m.get_srcComponent() == src_component)]
        return (len(ts) - 1) / (ts[-1] - ts[0]) if len(ts) > 2 and ts[-1] > ts[0] else 0.0

    def summary(self) -> dict:
        return {"forwarded_to_autopilot": dict(self.forwarded), "refused": dict(self.refused),
                "from_autopilot": dict(self.down_counts.most_common(25)), "error": self.error}
