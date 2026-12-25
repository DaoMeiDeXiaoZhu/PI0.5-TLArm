from setuptools import setup


package_name = "spacemouse_ros2"


setup(
    name=package_name,
    version="0.1.0",
    packages=[package_name],
    data_files=[
        ("share/ament_index/resource_index/packages", [f"resource/{package_name}"]),
        (f"share/{package_name}", ["package.xml"]),
    ],
    install_requires=["setuptools", "numpy", "hidapi"],
    zip_safe=True,
    maintainer="ubuntu",
    maintainer_email="ubuntu@localhost",
    description="Standalone ROS2 Humble SpaceMouse input publisher.",
    license="MIT",
    tests_require=["pytest"],
    entry_points={
        "console_scripts": [
            "spacemouse_node = spacemouse_ros2.spacemouse_node:main",
        ],
    },
)
