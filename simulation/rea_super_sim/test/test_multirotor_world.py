"""Checks on the generated test fixture; these do not simulate vehicle dynamics."""
import copy
import importlib.util
import json
from pathlib import Path
import unittest

PACKAGE = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location('world_generator', PACKAGE / 'tools/generate_multirotor_world.py')
generator = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(generator)


class ModelTest(unittest.TestCase):
    def setUp(self):
        self.config = json.loads((PACKAGE / 'config/provisional_multirotor.json').read_text())
        self.fixture = PACKAGE / 'worlds/sensor_bench.sdf'

    def test_controller_rotors_match_motor_joints_and_directions(self):
        root = generator.generate(self.config, self.fixture).getroot()
        model = root.find("./world/model[@name='provisional_hexarotor']")
        self.assertIsNotNone(model)
        self.assertIsNone(root.find("./world/model[@name='x6_sensor_bench']"))
        self.assertEqual(len(model.findall('joint')), 6)
        self.assertEqual(len(model.findall("./link[@name='base_link']/sensor")), 3)
        rotors = model.findall("./plugin[@name='gz::sim::systems::MulticopterVelocityControl']/rotorConfiguration/rotor")
        motors = model.findall("./plugin[@name='gz::sim::systems::MulticopterMotorModel']")
        self.assertEqual(len(rotors), 6)
        self.assertEqual(len(motors), 6)
        for index, (rotor, motor) in enumerate(zip(rotors, motors)):
            self.assertEqual(rotor.findtext('jointName'), motor.findtext('jointName'))
            self.assertEqual(motor.findtext('actuator_number'), str(index))
            self.assertEqual(rotor.findtext('direction'), '1' if index % 2 == 0 else '-1')
            self.assertEqual(motor.findtext('turningDirection'), 'ccw' if index % 2 == 0 else 'cw')
            self.assertIsNotNone(model.find(f"./joint[@name='{motor.findtext('jointName')}']"))

    def test_camera_declares_optical_frame(self):
        root = generator.generate(self.config, self.fixture).getroot()
        camera = root.find("./world/model[@name='provisional_hexarotor']/link[@name='base_link']/sensor[@name='front_camera']/camera")
        self.assertEqual(camera.findtext('optical_frame_id'), 'camera_optical_frame')

    def test_config_rejects_invalid_mass_and_motion_limit(self):
        for key, value in [('body_mass_kg', 0), ('arm_radius_m', float('nan')),
                           ('max_linear_velocity_m_s', [1, -1, 1])]:
            config = copy.deepcopy(self.config)
            config[key] = value
            with self.assertRaises(ValueError, msg=key):
                generator.generate(config, self.fixture)

    def test_default_rotors_theoretically_produce_more_than_weight(self):
        # Necessary dimensional plausibility check only; not evidence of stable flight.
        c = self.config
        max_thrust = 6 * c['motor_force_constant'] * c['max_rot_velocity_rad_s']**2
        weight = (c['body_mass_kg'] + 6*c['rotor_mass_kg']) * 9.81
        self.assertGreater(max_thrust, weight)

    def test_ground_truth_odom_frames_topic_and_override(self):
        root = generator.generate(self.config, self.fixture).getroot()
        odom = root.find("./world/model[@name='provisional_hexarotor']/plugin[@name='gz::sim::systems::OdometryPublisher']")
        self.assertEqual(odom.findtext('dimensions'), '3')
        self.assertEqual(odom.findtext('odom_frame'), 'world')
        self.assertEqual(odom.findtext('robot_base_frame'), 'base_link')
        self.assertEqual(odom.findtext('odom_topic'), '/model/provisional_hexarotor/odometry')
        custom = dict(self.config, ground_truth_odom_topic='/model/test_robot/odometry',
                      ground_truth_body_frame='test_robot/base_link')
        odom = generator.generate(custom, self.fixture).getroot().find("./world/model/plugin[@name='gz::sim::systems::OdometryPublisher']")
        self.assertEqual(odom.findtext('odom_topic'), custom['ground_truth_odom_topic'])
        self.assertEqual(odom.findtext('robot_base_frame'), custom['ground_truth_body_frame'])
        for invalid in ('', '/bad frame', '/robot//odom'):
            with self.assertRaises(ValueError):
                generator.generate(dict(self.config, ground_truth_odom_topic=invalid), self.fixture)

    def test_lidar_profiles_and_forward_geometry(self):
        for mid, forward in ((True, False), (False, True), (True, True)):
            config = copy.deepcopy(self.config)
            config['mid360_enabled'] = mid
            config['forward_lidar']['enabled'] = forward
            sensors = generator.generate(config, self.fixture).getroot().findall(
                "./world/model[@name='provisional_hexarotor']/link[@name='base_link']/sensor")
            names = {sensor.get('name') for sensor in sensors}
            self.assertEqual('mid360_like' in names, mid)
            self.assertEqual('forward_lidar' in names, forward)
            if forward:
                sensor = next(sensor for sensor in sensors if sensor.get('name') == 'forward_lidar')
                self.assertEqual(sensor.findtext('topic'), '/rea/forward_lidar/scan')
                horizontal = sensor.find('./lidar/scan/horizontal')
                self.assertAlmostEqual(float(horizontal.findtext('max_angle')) -
                                       float(horizontal.findtext('min_angle')),
                                       config['forward_lidar']['horizontal_fov_rad'])

    def test_invalid_forward_lidar_config_rejected(self):
        for key, value in [('pose', [0, 0]), ('horizontal_fov_rad', 0),
                           ('vertical_samples', 0), ('range_max_m', 0.1),
                           ('noise_stddev_m', float('nan'))]:
            config = copy.deepcopy(self.config)
            config['forward_lidar']['enabled'] = True
            config['forward_lidar'][key] = value
            with self.assertRaises(ValueError, msg=key):
                generator.generate(config, self.fixture)
        config = copy.deepcopy(self.config)
        config['mid360_enabled'] = False
        with self.assertRaises(ValueError):
            generator.generate(config, self.fixture)

    def test_sensor_bridges_are_only_gazebo_to_ros_and_exclude_commands(self):
        import ast
        import yaml
        config = yaml.safe_load((PACKAGE / 'config/bridge.yaml').read_text())
        self.assertTrue(config)
        for bridge in config:
            self.assertEqual(bridge['direction'], 'GZ_TO_ROS')
            self.assertNotIn('Twist', bridge['ros_type_name'])
            self.assertNotIn('command', bridge['gz_topic_name'])
        tree = ast.parse((PACKAGE / 'launch/ground_truth_odom_bridge.launch.py').read_text())
        strings = [node.value for node in ast.walk(tree) if isinstance(node, ast.Constant) and isinstance(node.value, str)]
        self.assertIn('@nav_msgs/msg/Odometry[gz.msgs.Odometry', strings)
        self.assertFalse(any('Twist' in value or 'command' in value for value in strings))
        nodes = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Name) and node.func.id == 'Node']
        self.assertEqual(len(nodes), 1)
        forward = ast.parse((PACKAGE / 'launch/forward_lidar_bridge.launch.py').read_text())
        strings = [node.value for node in ast.walk(forward) if isinstance(node, ast.Constant) and isinstance(node.value, str)]
        self.assertIn('/rea/forward_lidar/scan/points@sensor_msgs/msg/PointCloud2[gz.msgs.PointCloudPacked', strings)
        self.assertFalse(any('Twist' in value or 'command' in value for value in strings))


if __name__ == '__main__':
    unittest.main()
