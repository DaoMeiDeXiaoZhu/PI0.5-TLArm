"""Start the three RGB-only RealSense ROS 2 camera nodes used by RTC/UMI."""

from __future__ import annotations

import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


def _camera(serial_arg: str, name: str, profile_arg: str) -> IncludeLaunchDescription:
    launch_file = os.path.join(
        get_package_share_directory("realsense2_camera"), "launch", "rs_launch.py"
    )
    return IncludeLaunchDescription(
        PythonLaunchDescriptionSource([launch_file]),
        launch_arguments={
            "serial_no": LaunchConfiguration(serial_arg),
            "camera_namespace": "",
            "camera_name": name,
            "initial_reset": "true",
            "wait_for_device_timeout": "10.0",
            "reconnect_timeout": "6.0",
            "enable_color": "true",
            "rgb_camera.color_profile": LaunchConfiguration(profile_arg),
            "depth_module.color_profile": LaunchConfiguration(profile_arg),
            "rgb_camera.color_format": "RGB8",
            "rgb_camera.enable_auto_exposure": "true",
            "enable_depth": "false",
            "enable_infra": "false",
            "enable_infra1": "false",
            "enable_infra2": "false",
            "enable_gyro": "false",
            "enable_accel": "false",
            "publish_tf": "false",
            "pointcloud.enable": "false",
            "align_depth.enable": "false",
        }.items(),
    )


def generate_launch_description() -> LaunchDescription:
    arguments = [
        DeclareLaunchArgument("global_serial"),
        DeclareLaunchArgument("left_wrist_serial"),
        DeclareLaunchArgument("right_wrist_serial"),
        DeclareLaunchArgument("global_profile", default_value="640x480x30"),
        DeclareLaunchArgument("left_wrist_profile", default_value="640x480x30"),
        DeclareLaunchArgument("right_wrist_profile", default_value="640x480x30"),
    ]
    return LaunchDescription(
        arguments
        + [
            _camera("global_serial", "global_camera", "global_profile"),
            _camera("left_wrist_serial", "left_wrist_camera", "left_wrist_profile"),
            _camera("right_wrist_serial", "right_wrist_camera", "right_wrist_profile"),
        ]
    )
