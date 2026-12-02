"""Opt-in detector -> calibrated RGB-D -> explicitly selected target belief."""
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    defaults = {
        'enabled': 'false', 'calibration_validated': 'false',
        'alignment_validated': 'false', 'use_sim_time': 'false',
        'rgb_topic': '', 'depth_topic': '', 'camera_info_topic': '',
        'world_frame': 'world', 'model_path': '', 'class_count': '80',
        'person_class': '0', 'person_label': 'person',
        'provider': 'CPUExecutionProvider', 'resize_mode': 'ultralytics_linear',
        # backend: onnxruntime (provider above) or tensorrt (native FP16 engine,
        # built next to the model on first start; use this on a Jetson).
        'backend': 'onnxruntime', 'precision': 'fp16', 'engine_path': '', 'engine_cache_dir': '',
        'allow_engine_build': 'true', 'cpu_threads': '4', 'confidence': '0.5',
        'selection_topic': '/track_fly/select',
    }
    args = [DeclareLaunchArgument(name, default_value=value) for name, value in defaults.items()]

    def value(name, kind=str):
        return ParameterValue(LaunchConfiguration(name), value_type=kind)

    common = {'enabled': value('enabled', bool), 'use_sim_time': value('use_sim_time', bool)}
    detector = Node(package='track_fly', executable='onnx_detector', name='detector',
        namespace='track_fly', output='screen', parameters=[common, {
            **{k: value(k) for k in ('rgb_topic', 'model_path', 'person_label', 'provider', 'resize_mode',
                                     'backend', 'precision', 'engine_path', 'engine_cache_dir')},
            'class_count': value('class_count', int), 'person_class': value('person_class', int),
            'allow_engine_build': value('allow_engine_build', bool), 'cpu_threads': value('cpu_threads', int),
            'confidence': value('confidence', float),
        }])
    rgbd = Node(package='track_fly', executable='rgbd_read_only', name='rgbd',
        namespace='track_fly', output='screen', parameters=[common, {
            **{k: value(k) for k in ('rgb_topic', 'depth_topic', 'camera_info_topic', 'world_frame', 'person_label')},
            'detections_topic': '/track_fly/detector/detections',
            'calibration_validated': value('calibration_validated', bool),
            'alignment_validated': value('alignment_validated', bool),
        }])
    tracker = Node(package='track_fly', executable='person_tracker', name='tracker',
        namespace='track_fly', output='screen', parameters=[common, {
            'world_frame': value('world_frame'), 'selection_topic': value('selection_topic'),
            'measurements_topic': '/track_fly/rgbd/measurements',
        }])
    from launch.actions import SetEnvironmentVariable
    # numpy's OpenBLAS otherwise starts a busy-waiting thread per core in every node.
    threads = [SetEnvironmentVariable('OPENBLAS_NUM_THREADS', '1'), SetEnvironmentVariable('OMP_NUM_THREADS', '1')]
    return LaunchDescription([*args, *threads, detector, rgbd, tracker])
