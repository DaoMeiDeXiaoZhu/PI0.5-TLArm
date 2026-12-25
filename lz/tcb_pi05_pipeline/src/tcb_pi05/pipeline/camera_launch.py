import os

from ament_index_python.packages import get_package_share_directory
from ament_index_python.packages import PackageNotFoundError
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration


TOP_CAMERA_NAME = "top_camera"
WRIST_CAMERA_NAME = "wrist_camera"
TOP_CAMERA_COLOR_TOPIC = f"/{TOP_CAMERA_NAME}/color/image_raw"
WRIST_CAMERA_COLOR_TOPIC = f"/{WRIST_CAMERA_NAME}/color/image_raw"

REALSENSE_INSTALL_CANDIDATES = [
    "/home/ubuntu/tl_cyx/hand_eye_calibration_renx/ros2_ws/install",
    "/home/ubuntu/tl_cyx/hand_eye_calibration_cyx/hand_eye_calibration/ros2_ws/install",
]

REALSENSE_LAUNCH_CANDIDATES = [
    "/home/ubuntu/tl_cyx/hand_eye_calibration_renx/ros2_ws/install/realsense2_camera/share/realsense2_camera/launch/rs_launch.py",
    "/home/ubuntu/tl_cyx/hand_eye_calibration_cyx/hand_eye_calibration/ros2_ws/install/realsense2_camera/share/realsense2_camera/launch/rs_launch.py",
]


def _prepend_env_path(name: str, values: list[str]) -> None:
    current = [part for part in os.environ.get(name, "").split(":") if part]
    updated = [value for value in values if value and value not in current]
    if updated:
        os.environ[name] = ":".join(updated + current)


def _ament_package_prefixes(install_root: str) -> list[str]:
    if not os.path.isdir(install_root):
        return []
    prefixes = []
    for name in sorted(os.listdir(install_root)):
        prefix = os.path.join(install_root, name)
        if os.path.exists(os.path.join(prefix, "share", "ament_index", "resource_index", "packages")):
            prefixes.append(prefix)
    return prefixes


def _ensure_realsense_environment() -> None:
    if os.environ.get("TCB_PI05_REALSENSE_ENV_READY") == "1":
        return
    for install_root in REALSENSE_INSTALL_CANDIDATES:
        prefixes = _ament_package_prefixes(install_root)
        if not prefixes:
            continue
        _prepend_env_path("AMENT_PREFIX_PATH", prefixes)
        _prepend_env_path("CMAKE_PREFIX_PATH", prefixes)
        _prepend_env_path("LD_LIBRARY_PATH", [os.path.join(prefix, "lib") for prefix in prefixes])
        _prepend_env_path("PATH", [os.path.join(prefix, "bin") for prefix in prefixes])
        _prepend_env_path(
            "PYTHONPATH",
            [
                os.path.join(prefix, "lib", "python3.12", "site-packages")
                for prefix in prefixes
                if os.path.isdir(os.path.join(prefix, "lib", "python3.12", "site-packages"))
            ],
        )
        os.environ["TCB_PI05_REALSENSE_ENV_READY"] = "1"
        return


def _realsense_launch_file() -> str:
    override = os.environ.get("REALSENSE2_CAMERA_RS_LAUNCH")
    if override:
        return override
    _ensure_realsense_environment()
    try:
        return os.path.join(get_package_share_directory("realsense2_camera"), "launch", "rs_launch.py")
    except PackageNotFoundError:
        for path in REALSENSE_LAUNCH_CANDIDATES:
            if os.path.exists(path):
                return path
        raise


def _realsense_launch(camera_name: str, serial_arg: str, camera_profile: LaunchConfiguration):
    return IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            [_realsense_launch_file()]
        ),
        launch_arguments={
            "camera_namespace": "",
            "camera_name": camera_name,
            "serial_no": LaunchConfiguration(serial_arg),
            "initial_reset": "true",
            "wait_for_device_timeout": "10.0",
            "reconnect_timeout": "6.0",
            "enable_sync": "false",
            "enable_color": "true",
            "rgb_camera.color_profile": camera_profile,
            "rgb_camera.color_format": "RGB8",
            "rgb_camera.enable_auto_exposure": "true",
            "depth_module.color_profile": camera_profile,
            "depth_module.depth_profile": camera_profile,
            "enable_infra": "false",
            "enable_infra1": "false",
            "enable_infra2": "false",
            "enable_depth": "false",
            "enable_gyro": "false",
            "enable_accel": "false",
            "publish_tf": "false",
            "depth_module.infra_profile": camera_profile,
            "pointcloud.enable": "false",
            "align_depth.enable": "false",
        }.items(),
    )


def generate_launch_description():
    _ensure_realsense_environment()
    camera_profile = LaunchConfiguration("camera_profile")

    declared_arguments = [
        DeclareLaunchArgument("top_camera_serial", default_value="'900000000004'"),
        DeclareLaunchArgument("wrist_camera_serial", default_value="'900000000005'"),
        DeclareLaunchArgument("camera_profile", default_value="640x480x30"),
    ]

    return LaunchDescription(
        declared_arguments
        + [
            _realsense_launch(TOP_CAMERA_NAME, "top_camera_serial", camera_profile),
            _realsense_launch(WRIST_CAMERA_NAME, "wrist_camera_serial", camera_profile),
        ]
    )


if __name__ == "__main__":
    generate_launch_description()
