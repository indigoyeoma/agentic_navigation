import importlib.util
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET


root = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('scenario_generator', root / 'tools/generate_scenario.py')
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class ScenariosTest(unittest.TestCase):
    def setUp(self):
        self.fixture = ET.parse(root / 'worlds/sensor_bench.sdf')

    def test_wall_and_opening_are_distinct_and_fixture_is_unchanged(self):
        wall = module.generate(self.fixture, 'solid_wall').getroot()
        door = module.generate(self.fixture, 'doorway').getroot()
        blocked = module.generate(self.fixture, 'blocked_doorway').getroot()
        self.assertIsNotNone(wall.find("./world/model[@name='wall']"))
        self.assertIsNone(wall.find("./world/model[@name='lintel']"))
        self.assertIsNotNone(door.find("./world/model[@name='lintel']"))
        self.assertIsNone(door.find("./world/model[@name='door_obstacle']"))
        self.assertIsNotNone(blocked.find("./world/model[@name='door_obstacle']"))
        self.assertIsNotNone(self.fixture.getroot().find("./world/model[@name='target']"))
        self.assertIsNotNone(door.find("./world/model[@name='x6_sensor_bench']"))

    def test_corridor_and_moving_target(self):
        corridor = module.generate(self.fixture, 'corridor').getroot()
        for name in ('corridor_left', 'corridor_right', 'corridor_end', 'corridor_obstacle'):
            self.assertIsNotNone(corridor.find(f"./world/model[@name='{name}']"))
        moving = module.generate(self.fixture, 'moving_target').getroot()
        target = moving.find("./world/model[@name='target']")
        self.assertEqual(target.findtext('static'), 'false')
        self.assertEqual(len(target.findall('./plugin/waypoints/waypoint')), 2)
        self.assertIsNotNone(target.find('./link/collision/geometry/box'))

    def test_invalid_scenario_and_source_rejected(self):
        with self.assertRaises(ValueError):
            module.generate(self.fixture, 'invalid')
        with self.assertRaises(ValueError):
            module.generate(ET.ElementTree(ET.fromstring('<sdf><world/></sdf>')), 'doorway')

    def test_cli_preserves_existing_output_without_force(self):
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / 'world.sdf'
            output.write_text('existing data')
            result = subprocess.run([sys.executable, str(root / 'tools/generate_scenario.py'),
                                     '--input', str(root / 'worlds/sensor_bench.sdf'),
                                     '--scenario', 'doorway', '--output', str(output)],
                                    capture_output=True, check=False)
            self.assertNotEqual(result.returncode, 0)
            self.assertEqual(output.read_text(), 'existing data')


if __name__ == '__main__':
    unittest.main()
