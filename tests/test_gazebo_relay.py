"""The Gazebo relay (agentic_nav/gazebo_relay.py) can only ever move the simulated rig.

Static checks over the source (as track_fly's test_no_actuation.py does for Track Fly): what it publishes, the guards
it must check before it starts, that nothing the drone runs starts it; and its velocity law against the live link's.
"""
import ast
import math
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agentic_nav import gazebo_relay as G  # noqa: E402
from agentic_nav.config import load_config  # noqa: E402
from agentic_nav.fc_link import MavrosLink  # noqa: E402
from agentic_nav.geometry import Pose  # noqa: E402

SOURCE = (ROOT / "agentic_nav" / "gazebo_relay.py").read_text()


def calls(tree, name):
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            f = node.func
            if (isinstance(f, ast.Attribute) and f.attr == name) or (isinstance(f, ast.Name) and f.id == name):
                yield node


class RelayGuardTests(unittest.TestCase):
    def test_it_publishes_the_rigs_private_topic_only_and_calls_no_service(self):
        tree = ast.parse(SOURCE)
        pubs = [ast.unparse(c.args[1]) for c in calls(tree, "create_publisher")]
        self.assertEqual(pubs, ["CMD_TOPIC"])
        self.assertEqual(G.CMD_TOPIC, "/track_fly/drone/cmd_vel")
        self.assertFalse(list(calls(tree, "create_client")))
        code = "\n".join(line for line in SOURCE.splitlines() if not line.lstrip().startswith("#"))
        for node in ast.walk(tree):                 # docstrings may name what is forbidden; only code is checked
            if isinstance(node, (ast.Module, ast.ClassDef, ast.FunctionDef)) and ast.get_docstring(node):
                code = code.replace(ast.get_docstring(node, clean=False), "")
        for word in ("mavros", "mavlink", "pymavlink", "setpoint_velocity", "setpoint_position", "CommandBool", "SetMode"):
            self.assertNotIn(word, code.lower() if word.islower() else code, word)

    def test_it_refuses_to_start_without_every_simulation_guard(self):
        for guard in ('"use_sim_time"', '"allow_gazebo_motion"', '"ROS_DOMAIN_ID"', '"GZ_PARTITION"',
                      'int(domain) == 0', 'startswith("track_fly_")'):
            self.assertIn(guard, SOURCE)

    def test_nothing_the_drone_runs_starts_it(self):
        for path in [ROOT / "start_agentic_nav.sh", ROOT / "start_nav.sh", ROOT / "flight_test.sh",
                     ROOT / "scripts" / "run_nav.py", *sorted((ROOT / "track_fly/src/track_fly/launch").glob("*.py"))]:
            self.assertNotIn("gazebo_relay", path.read_text(), path.name)
        runner = (ROOT / "scripts" / "run_gazebo.py").read_text()
        self.assertIn("agentic_nav.gazebo_relay", runner)
        self.assertIn("'GZ_PARTITION': 'track_fly_'", runner)
        self.assertIn("assert env['ROS_DOMAIN_ID'] != '0'", runner)

    def test_stale_or_malformed_input_gives_zero(self):
        sp, pose = (1.0, 0.0, 1.5, 0.0), (0.0, 0.0, 1.5, 0.0)
        self.assertNotEqual(G.rig_command(sp, 0.1, pose, 0.05), (0.0, 0.0, 0.0, 0.0))
        for args in ((sp, 0.5, pose, 0.05), (sp, 0.1, pose, 0.5), (None, None, pose, 0.0), (sp, 0.1, None, None),
                     ((math.nan, 0.0, 1.5, 0.0), 0.1, pose, 0.0), ((1, 0, 1, 0), 0.1, pose, 0.0), (sp, -1.0, pose, 0.0)):
            self.assertEqual(G.rig_command(*args), (0.0, 0.0, 0.0, 0.0), args)

    def test_the_law_is_the_live_links_in_the_heading_frame(self):
        lc = load_config().link
        link = SimpleNamespace(lcfg=lc, latest_pose=lambda: None)
        for sp, pose in (((2.0, 1.0, 2.0, 0.5), (0.0, 0.0, 1.5, 0.3)), ((0.1, -0.2, 1.0, -2.0), (0.0, 0.0, 1.4, 1.0))):
            p = Pose.from_xyz_yaw(0.0, pose[:3], pose[3])
            want = MavrosLink.velocity_command(link, sp[:3], sp[3], pose=p)
            got = G.link_velocity(sp[:3], sp[3], pose[:3], pose[3], gain=lc.velocity_gain, max_speed=lc.max_speed_m_s,
                                  max_climb=lc.max_climb_m_s, yaw_gain=lc.yaw_gain,
                                  max_yaw_rate_deg_s=lc.max_yaw_rate_deg_s)
            for a, b in zip(want, got):
                self.assertAlmostEqual(a, b, places=9)
            fwd, left, up, wz = G.rig_command(sp, 0.0, pose, 0.0, gain=lc.velocity_gain, max_speed=lc.max_speed_m_s,
                                              max_climb=lc.max_climb_m_s, yaw_gain=lc.yaw_gain,
                                              max_yaw_rate_deg_s=lc.max_yaw_rate_deg_s)
            c, s = math.cos(pose[3]), math.sin(pose[3])
            self.assertAlmostEqual(fwd, c * got[0] + s * got[1])
            self.assertAlmostEqual(left, -s * got[0] + c * got[1])
            self.assertEqual((up, wz), got[2:])


if __name__ == "__main__":
    unittest.main()
