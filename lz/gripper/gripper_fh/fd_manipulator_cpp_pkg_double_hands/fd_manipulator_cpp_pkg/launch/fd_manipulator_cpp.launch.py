from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue

def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument('left_dev', default_value='/dev/ttyUSB0'),
        DeclareLaunchArgument('right_dev', default_value='/dev/ttyUSB1'),
        DeclareLaunchArgument('left_id', default_value='1'),
        DeclareLaunchArgument('right_id', default_value='1'),
        DeclareLaunchArgument('baudrate', default_value='115200'),
        DeclareLaunchArgument('close_speed', default_value='500'),
        DeclareLaunchArgument('close_power', default_value='800'),
        DeclareLaunchArgument('open_speed', default_value='500'),
        DeclareLaunchArgument('publish_opening', default_value='true'),
        DeclareLaunchArgument('opening_publish_hz', default_value='30.0'),
        DeclareLaunchArgument('opening_poll_hz', default_value='30.0'),
        Node(
            package='fd_manipulator_cpp_pkg',
            executable='fd_manipulator_node',
            name='fd_manipulator_node_left',
            parameters=[{
                'prefix': 'left_',
                'dev': LaunchConfiguration('left_dev'),
                'baudrate': ParameterValue(LaunchConfiguration('baudrate'), value_type=int),
                'id': ParameterValue(LaunchConfiguration('left_id'), value_type=int),
                'close_speed': ParameterValue(LaunchConfiguration('close_speed'), value_type=int),
                'close_power': ParameterValue(LaunchConfiguration('close_power'), value_type=int),
                'open_speed': ParameterValue(LaunchConfiguration('open_speed'), value_type=int),
                'publish_opening': ParameterValue(LaunchConfiguration('publish_opening'), value_type=bool),
                'opening_publish_hz': ParameterValue(LaunchConfiguration('opening_publish_hz'), value_type=float),
                'opening_poll_hz': ParameterValue(LaunchConfiguration('opening_poll_hz'), value_type=float),
            }],
            respawn=True,
            respawn_delay=5,
            output='screen',
            emulate_tty=True
        ),
        Node(
            package='fd_manipulator_cpp_pkg',
            executable='fd_manipulator_node',
            name='fd_manipulator_node_right',
            parameters=[{
                'prefix': 'right_',
                'dev': LaunchConfiguration('right_dev'),
                'baudrate': ParameterValue(LaunchConfiguration('baudrate'), value_type=int),
                'id': ParameterValue(LaunchConfiguration('right_id'), value_type=int),
                'close_speed': ParameterValue(LaunchConfiguration('close_speed'), value_type=int),
                'close_power': ParameterValue(LaunchConfiguration('close_power'), value_type=int),
                'open_speed': ParameterValue(LaunchConfiguration('open_speed'), value_type=int),
                'publish_opening': ParameterValue(LaunchConfiguration('publish_opening'), value_type=bool),
                'opening_publish_hz': ParameterValue(LaunchConfiguration('opening_publish_hz'), value_type=float),
                'opening_poll_hz': ParameterValue(LaunchConfiguration('opening_poll_hz'), value_type=float),
            }],
            respawn=True,
            respawn_delay=5,
            output='screen',
            emulate_tty=True
        )
    ])
