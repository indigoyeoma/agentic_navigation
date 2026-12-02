"""MavlinkLink against a fake ArduPilot on localhost TCP (no SITL needed):
pose conversion NED->ENU through real MAVLink messages, setpoint encoding, and the rule that only a
simulator (SIM_SPEEDUP parameter present) is ever commanded."""
import math
import sys
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from pymavlink import mavutil  # noqa: E402

from agentic_nav.fc_link import POS_YAW_MASK, MavlinkLink  # noqa: E402


class FakeArduCopter:
    def __init__(self, port, is_sim=True, armed=True, mode=4, companion=False):
        self.port, self.is_sim, self.armed, self.mode = port, is_sim, armed, mode
        self.companion = companion          # also forward a MAVROS-like companion's heartbeat (sys 1, comp 191)
        self.targets = []
        self.commands = []
        self._stop = threading.Event()
        self.ready = threading.Event()
        self.th = threading.Thread(target=self.run, daemon=True)
        self.th.start()

    def run(self):
        m = mavutil.mavlink_connection(f"tcpin:127.0.0.1:{self.port}", source_system=1, source_component=1)
        self.ready.set()
        last = 0.0
        while not self._stop.is_set():
            now = time.time()
            if now - last > 0.05:
                last = now
                base = mavutil.mavlink.MAV_MODE_FLAG_CUSTOM_MODE_ENABLED | (
                    mavutil.mavlink.MAV_MODE_FLAG_SAFETY_ARMED if self.armed else 0)
                try:
                    if self.companion:              # ArduPilot routes other nodes' heartbeats to every port
                        m.mav.srcComponent = 191
                        m.mav.heartbeat_send(mavutil.mavlink.MAV_TYPE_ONBOARD_CONTROLLER,
                                             mavutil.mavlink.MAV_AUTOPILOT_INVALID, 0, 0, mavutil.mavlink.MAV_STATE_ACTIVE)
                        m.mav.srcComponent = 1
                    m.mav.heartbeat_send(mavutil.mavlink.MAV_TYPE_HEXAROTOR, mavutil.mavlink.MAV_AUTOPILOT_ARDUPILOTMEGA,
                                         base, self.mode, mavutil.mavlink.MAV_STATE_ACTIVE)
                    m.mav.attitude_send(int(now * 1000) & 0xFFFFFFFF, 0.0, 0.0, 0.0, 0, 0, 0)       # facing north
                    m.mav.local_position_ned_send(int(now * 1000) & 0xFFFFFFFF, 1.0, 2.0, -3.0, 0, 0, 0)
                except Exception:
                    pass
            msg = m.recv_match(blocking=True, timeout=0.02)
            if msg is None:
                continue
            t = msg.get_type()
            if t == "PARAM_REQUEST_READ" and self.is_sim and msg.param_id.rstrip("\x00") == "SIM_SPEEDUP":
                m.mav.param_value_send(b"SIM_SPEEDUP", 1.0, mavutil.mavlink.MAV_PARAM_TYPE_REAL32, 1, 0)
            elif t == "SET_POSITION_TARGET_LOCAL_NED":
                self.targets.append(msg)
            elif t == "COMMAND_LONG":
                self.commands.append(msg.command)
        m.close()

    def stop(self):
        self._stop.set()
        self.th.join(timeout=2)


class MavlinkLinkTests(unittest.TestCase):
    def _link(self, port, **kw):
        fake = FakeArduCopter(port, **kw)
        fake.ready.wait(5)
        time.sleep(0.2)
        link = MavlinkLink(f"tcp:127.0.0.1:{port}", mode="sitl").start(timeout=10)
        t_end = time.time() + 5
        while link.latest_pose() is None and time.time() < t_end:
            time.sleep(0.05)
        return fake, link

    def test_simulator_pose_and_setpoint(self):
        fake, link = self._link(57611, is_sim=True)
        try:
            self.assertTrue(link.is_sitl)
            p = link.latest_pose()
            self.assertIsNotNone(p)
            self.assertTrue(all(abs(a - b) < 1e-6 for a, b in zip(p.t, (2.0, 1.0, 3.0))), p.t)   # ENU
            self.assertAlmostEqual(math.degrees(p.yaw), 90.0, places=4)                          # north
            st = link.state()
            self.assertEqual(st["mode"], "GUIDED")
            self.assertTrue(st["armed"])
            ok, why = link.command_gate()
            self.assertTrue(ok, why)
            self.assertTrue(link.send_setpoint([5.0, -2.0, 1.5], 0.0))                          # ENU, facing east
            t_end = time.time() + 3
            while not fake.targets and time.time() < t_end:
                time.sleep(0.05)
            self.assertTrue(fake.targets, "fake autopilot got no SET_POSITION_TARGET_LOCAL_NED")
            m = fake.targets[-1]
            self.assertEqual((m.x, m.y, m.z), (-2.0, 5.0, -1.5))                                # NED
            self.assertAlmostEqual(m.yaw, math.pi / 2, places=5)
            self.assertEqual(m.type_mask, POS_YAW_MASK)
            self.assertEqual(m.coordinate_frame, mavutil.mavlink.MAV_FRAME_LOCAL_NED)
        finally:
            link.stop()
            fake.stop()

    def test_real_autopilot_is_never_commanded(self):
        fake, link = self._link(57612, is_sim=False)
        try:
            self.assertFalse(link.is_sitl)
            ok, why = link.command_gate()
            self.assertFalse(ok)
            self.assertIn("not a simulator", why)
            self.assertFalse(link.send_setpoint([0.0, 0.0, 1.5], 0.0))
            self.assertFalse(link.takeoff(1.5)[0])
            self.assertFalse(link.land()[0])
            time.sleep(0.5)
            self.assertFalse(fake.targets)
            self.assertNotIn(400, fake.commands)         # never MAV_CMD_COMPONENT_ARM_DISARM
            self.assertNotIn(22, fake.commands)          # never MAV_CMD_NAV_TAKEOFF
        finally:
            link.stop()
            fake.stop()

    def test_commands_address_the_autopilot_not_a_companion(self):
        fake, link = self._link(57614, is_sim=True, companion=True)
        try:
            self.assertEqual((link.master.target_system, link.master.target_component), (1, 1))
            self.assertTrue(link.send_setpoint([1.0, 1.0, 1.5], 0.0))
            t_end = time.time() + 3
            while not fake.targets and time.time() < t_end:
                time.sleep(0.05)
            self.assertTrue(fake.targets)
            self.assertEqual(fake.targets[-1].target_component, 1)
        finally:
            link.stop()
            fake.stop()

    def test_not_guided_blocks(self):
        fake, link = self._link(57613, is_sim=True, mode=5)                  # LOITER
        try:
            ok, why = link.command_gate()
            self.assertFalse(ok)
            self.assertIn("LOITER", why)
        finally:
            link.stop()
            fake.stop()


if __name__ == "__main__":
    unittest.main()
