from launch import LaunchDescription
from launch.actions import ExecuteProcess

def generate_launch_description():
    return LaunchDescription([
        # 1. Sensor
        ExecuteProcess(
            cmd=['bash', '-c', 'bash ~/pika_ros/scripts/start_single_gripper.bash'],
            output='screen',
            name='sensor'
        ),
        # 2. SpaceMouse
        ExecuteProcess(
            cmd=['bash', '-c', 'bash ~/spacemouse_ros2_1/spacemouse_ros2/start_spacemouse_teleop_stack.sh'],
            output='screen',
            name='spacemouse'
        ),
        # 3. Gripper
        ExecuteProcess(
            cmd=['python3', '/home/USER/spacemouse_ros2_1/spacemouse_ros2/ctrl_gripper.py'],
            output='screen',
            name='gripper'
        ),
    ])