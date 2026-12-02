"""scripts/gazebo_scenes.py: the reference scene (simulation/hidden_person_shell_world.py, square block, in
simulation/research_green_arena.py) rebuilt on Track Fly's world, with the reference's numbers."""
import sys
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))
import gazebo_scenes as G  # noqa: E402


def box_of(world, name):
    m = world.find(f"model[@name='{name}']")
    c = [float(v) for v in m.find("pose").text.split()[:3]]
    s = [float(v) for v in m.find("link/collision/geometry/box/size").text.split()]
    return [round(a - b / 2, 3) for a, b in zip(c, s)], [round(a + b / 2, 3) for a, b in zip(c, s)]


class HiddenPersonSceneTests(unittest.TestCase):
    def setUp(self):
        self.tree = ET.parse(ROOT / "track_fly/gazebo/worlds/person_follow.sdf")
        self.truth = G.configure_scene(self.tree, "hidden_person")
        self.world = self.tree.getroot().find("world")

    def test_the_reference_geometry(self):
        self.assertEqual(box_of(self.world, "shell_occlusion_wall"), ([1.65, -2.5, 0.0], [4.15, 2.5, 2.2]))
        p = self.world.find("model[@name='shell_person']")
        self.assertEqual(p.find("pose").text, "5.5 0 0 0 0 0")
        self.assertEqual(p.find("static").text, "true")
        self.assertEqual(p.find("link/collision/geometry/box/size").text, "1 1 2.2")
        self.assertEqual(p.find("link/visual/geometry/mesh/uri").text, "model://person_standing/meshes/standing.dae")
        self.assertEqual(box_of(self.world, "research_green_wall_east"), ([17.0, -15.25, 0.0], [17.25, 15.25, 5.0]))
        self.assertEqual(box_of(self.world, "research_green_wall_south"), ([-13.25, -15.25, 0.0], [17.25, -15.0, 5.0]))
        self.assertEqual(self.world.find("include[name='track_fly_drone']/pose").text, "0 0 1.5 0 0 0")

    def test_no_walking_actor_and_no_pillars(self):
        self.assertIsNone(self.world.find("actor"))
        self.assertIsNone(self.world.find("model[@name='pillar_course']"))

    def test_the_mesh_and_its_licence_are_where_the_runner_looks(self):
        m = G.MODEL_PATH / "person_standing"
        self.assertTrue((m / "meshes/standing.dae").is_file())
        self.assertIn("Creative Commons Attribution 3.0", (m / "LICENSE").read_text())
        self.assertTrue(G.GUI_CONFIG.is_file())

    def test_truth_is_for_scoring(self):
        self.assertEqual(self.truth["person_xy"], [5.5, 0.0])
        b = self.truth["box"]
        self.assertAlmostEqual(G.box_distance((0.0, 0.0), b["center_xyz"], b["size_xyz"]), 1.65)
        self.assertAlmostEqual(G.box_distance((2.9, 3.5), b["center_xyz"], b["size_xyz"]), 1.0)
        self.assertEqual(G.box_distance((3.0, 0.0), b["center_xyz"], b["size_xyz"]), 0.0)


if __name__ == "__main__":
    unittest.main()
