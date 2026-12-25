"""Launch the three RealSense color cameras for TCB705 dual-arm collection."""

from __future__ import annotations

import os

from ament_index_python.packages import get_package_share_directory
from ament_index_python.packages import PackageNotFoundError
from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription
from launch.actions import TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource


REALSENSE_INSTALL_CANDIDATES = [
    "/home/ubuntu/realsense-ros/install",
    "/home/ubuntu/tl_cyx/hand_eye_calibration_renx/ros2_ws/install",
    "/home/ubuntu/tl_cyx/hand_eye_calibration_cyx/hand_eye_calibration/ros2_ws/install",
]

REALSENSE_LAUNCH_CANDIDATES = [
    "/home/ubuntu/realsense-ros/install/realsense2_camera/share/realsense2_camera/launch/rs_launch.py",
    "/home/ubuntu/tl_cyx/hand_eye_calibration_renx/ros2_ws/install/realsense2_camera/share/realsense2_camera/launch/rs_launch.py",
    "/home/ubuntu/tl_cyx/hand_eye_calibration_cyx/hand_eye_calibration/ros2_ws/install/realsense2_camera/share/realsense2_camera/launch/rs_launch.py",
]


def env_default(name: str, default: str) -> str:
    return os.environ.get(name, default)


def prepend_env_path(name: str, values: list[str]) -> None:
    current = [part for part in os.environ.get(name, "").split(":") if part]
    updated = [value for value in values if value and value not in current]
    if updated:
        os.environ[name] = ":".join(updated + current)


def ament_package_prefixes(install_root: str) -> list[str]:
    if not os.path.isdir(install_root):
        return []

    prefixes = []
    for name in sorted(os.listdir(install_root)):
        prefix = os.path.join(install_root, name)
        if os.path.exists(
            os.path.join(prefix, "share", "ament_index", "resource_index", "packages")
        ):
            prefixes.append(prefix)
    return prefixes


def ensure_realsense_environment() -> None:
    if os.environ.get("TCB705_UMI_REALSENSE_ENV_READY") == "1":
        return

    for install_root in REALSENSE_INSTALL_CANDIDATES:
        prefixes = ament_package_prefixes(install_root)
        if not prefixes:
            continue

        prepend_env_path("AMENT_PREFIX_PATH", prefixes)
        prepend_env_path("CMAKE_PREFIX_PATH", prefixes)
        prepend_env_path("LD_LIBRARY_PATH", [os.path.join(prefix, "lib") for prefix in prefixes])
        prepend_env_path("PATH", [os.path.join(prefix, "bin") for prefix in prefixes])
        prepend_env_path(
            "PYTHONPATH",
            [
                os.path.join(prefix, "lib", "python3.12", "site-packages")
                for prefix in prefixes
                if os.path.isdir(os.path.join(prefix, "lib", "python3.12", "site-packages"))
            ],
        )
        os.environ["TCB705_UMI_REALSENSE_ENV_READY"] = "1"
        return


def realsense_launch_file() -> str:
    override = os.environ.get("REALSENSE2_CAMERA_RS_LAUNCH")
    if override:
        return override

    ensure_realsense_environment()
    try:
        return os.path.join(
            get_package_share_directory("realsense2_camera"),
            "launch",
            "rs_launch.py",
        )
    except PackageNotFoundError:
        for path in REALSENSE_LAUNCH_CANDIDATES:
            if os.path.exists(path):
                return path
        raise


def realsense_launch(
    *,
    serial_no: str,
    camera_name: str,
    camera_profile: str,
):
    return IncludeLaunchDescription(
        PythonLaunchDescriptionSource([realsense_launch_file()]),
        launch_arguments={
            # rs_launch.py loads params through YAML. Keep numeric serials quoted
            # so realsense2_camera receives a string, not an integer.
            "serial_no": f"'{serial_no}'",
            # Keep camera_namespace empty so topics become:
            # /global_camera/color/image_raw, not /global_camera/camera/color/image_raw.
            "camera_namespace": "",
            "camera_name": camera_name,
            "initial_reset": env_default("CAMERA_INITIAL_RESET", "true"),
            "wait_for_device_timeout": "10.0",
            "reconnect_timeout": "6.0",
            "enable_sync": "false",
            "enable_color": "true",
            "rgb_camera.color_profile": camera_profile,
            "rgb_camera.color_format": "RGB8",
            "rgb_camera.enable_auto_exposure": "true",
            "depth_module.color_profile": camera_profile,
            "depth_module.depth_profile": camera_profile,
            "depth_module.infra_profile": camera_profile,
            # This collection path only records color. Disable extra streams when
            # the installed realsense2_camera launch file supports these args.
            "enable_depth": "false",
            "enable_infra1": "false",
            "enable_infra2": "false",
            "enable_gyro": "false",
            "enable_accel": "false",
            "publish_tf": "false",
            "pointcloud.enable": "false",
            "align_depth.enable": "false",
        }.items(),
    )


def generate_launch_description():
    ensure_realsense_environment()

    camera_width = env_default("CAMERA_WIDTH", "640")
    camera_height = env_default("CAMERA_HEIGHT", "480")
    camera_fps = env_default("CAMERA_FPS", "30")
    camera_profile_default = env_default(
        "CAMERA_PROFILE",
        f"{camera_width}x{camera_height}x{camera_fps}",
    )
    global_d455_serial = env_default("GLOBAL_D455_SERIAL", "")
    left_d405_serial = env_default("LEFT_D405_SERIAL", "")
    right_d405_serial = env_default("RIGHT_D405_SERIAL", "")

    # Start cameras one at a time. Every realsense2_camera node enumerates all
    # devices and may reset its own; concurrent startup makes UVC control calls
    # fail with "Device or resource busy".
    stagger_sec = float(env_default("CAMERA_START_STAGGER_SEC", "8.0"))
    cameras = [
        (global_d455_serial, "global_camera"),
        (left_d405_serial, "left_wrist_camera"),
        (right_d405_serial, "right_wrist_camera"),
    ]

    return LaunchDescription(
        [
            TimerAction(
                period=index * stagger_sec,
                actions=[
                    realsense_launch(
                        serial_no=serial_no,
                        camera_name=camera_name,
                        camera_profile=camera_profile_default,
                    )
                ],
            )
            for index, (serial_no, camera_name) in enumerate(cameras)
        ]
    )
