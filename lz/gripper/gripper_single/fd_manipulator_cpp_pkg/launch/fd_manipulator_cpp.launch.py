from launch import LaunchDescription
from launch_ros.actions import Node
from ament_index_python.packages import get_package_share_directory
from pathlib import Path

def generate_launch_description():
    parameters_file_path = Path(
        get_package_share_directory('fd_manipulator_cpp_pkg'),
        'config',
        'manipulator_config.yaml'
    )

    return LaunchDescription([
        Node(
            package='fd_manipulator_cpp_pkg',
            executable='fd_manipulator_node',
            name='fd_manipulator_node',
            parameters=[parameters_file_path],
            respawn=True,
            respawn_delay=5,
            output='screen',
            emulate_tty=True
        )
    ])