#!/usr/bin/env python3
"""Publish capture-compatible FK poses from tl_driver joint feedback."""

from __future__ import annotations

import argparse
import importlib.util
import math
import time
from pathlib import Path
from typing import Sequence

import numpy as np
import rclpy
from rclpy.node import Node
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray


LEFT_JOINTS = tuple(f"left_tl_robot_joint{i}" for i in range(1, 8))
RIGHT_JOINTS = tuple(f"right_tl_robot_joint{i}" for i in range(1, 8))


def _load_robot_kinematics(ik_file: Path):
    spec = importlib.util.spec_from_file_location("tl_capture_robot_kinematics", str(ik_file))
    if spec is None or spec.loader is None:
        raise ImportError(f"failed to load {ik_file}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.RobotKinematics


class IsomorphicTlDriverFkStatePublisher(Node):
    def __init__(
        self,
        *,
        joint_state_topic: str,
        left_pose_topic: str,
        right_pose_topic: str,
        urdf: Path,
        ik_file: Path,
        publish_hz_limit: float,
    ) -> None:
        super().__init__("isomorphic_tl_driver_fk_state_publisher")
        robot_kinematics = _load_robot_kinematics(ik_file)
        self._left_fk = robot_kinematics(
            str(urdf),
            "left_tl_robot_link0",
            "left_tl_robot_link_end",
            publish_ik_values=False,
        )
        self._right_fk = robot_kinematics(
            str(urdf),
            "right_tl_robot_link0",
            "right_tl_robot_link_end",
            publish_ik_values=False,
        )
        self._left_pub = self.create_publisher(Float64MultiArray, left_pose_topic, 10)
        self._right_pub = self.create_publisher(Float64MultiArray, right_pose_topic, 10)
        self._last_publish_mono = 0.0
        self._min_period = 0.0
        if publish_hz_limit > 0.0:
            self._min_period = 1.0 / float(publish_hz_limit)
        self._last_warn_mono = 0.0

        self.create_subscription(JointState, joint_state_topic, self._on_joint_state, 10)
        self.get_logger().info(
            "Publishing FK capture poses from "
            f"{joint_state_topic} -> {left_pose_topic}, {right_pose_topic}"
        )
        self.get_logger().info(f"URDF={urdf}")
        self.get_logger().info(f"RobotKinematics={ik_file}")

    def _warn_throttle(self, message: str, period_sec: float = 2.0) -> None:
        now = time.monotonic()
        if now - self._last_warn_mono >= period_sec:
            self._last_warn_mono = now
            self.get_logger().warn(message)

    @staticmethod
    def _extract_deg(msg: JointState, names: Sequence[str]) -> np.ndarray | None:
        name_to_pos = {str(n): float(p) for n, p in zip(msg.name, msg.position)}
        missing = [name for name in names if name not in name_to_pos]
        if missing:
            return None
        return np.asarray([math.degrees(name_to_pos[name]) for name in names], dtype=np.float64)

    @staticmethod
    def _pose_msg(transform: np.ndarray) -> Float64MultiArray:
        pos = np.asarray(transform[:3, 3], dtype=np.float64)
        quat_xyzw = Rotation.from_matrix(np.asarray(transform[:3, :3], dtype=np.float64)).as_quat()
        msg = Float64MultiArray()
        msg.data = [
            float(pos[0]),
            float(pos[1]),
            float(pos[2]),
            float(quat_xyzw[0]),
            float(quat_xyzw[1]),
            float(quat_xyzw[2]),
            float(quat_xyzw[3]),
        ]
        return msg

    def _on_joint_state(self, msg: JointState) -> None:
        now = time.monotonic()
        if self._min_period > 0.0 and now - self._last_publish_mono < self._min_period:
            return

        left_deg = self._extract_deg(msg, LEFT_JOINTS)
        right_deg = self._extract_deg(msg, RIGHT_JOINTS)
        if left_deg is None or right_deg is None:
            self._warn_throttle("Waiting for complete left/right TCB705 joint names in tl_driver feedback")
            return

        try:
            left_tf = self._left_fk.fkine(left_deg, unit="degrees")
            right_tf = self._right_fk.fkine(right_deg, unit="degrees")
        except Exception as exc:
            self._warn_throttle(f"FK failed: {exc}")
            return

        self._left_pub.publish(self._pose_msg(left_tf))
        self._right_pub.publish(self._pose_msg(right_tf))
        self._last_publish_mono = now


def main() -> None:
    parser = argparse.ArgumentParser(description="Publish FK pose topics for isomorphic tl_driver capture")
    parser.add_argument("--joint-state-topic", default="/tl_driver/current_joint_states")
    parser.add_argument("--left-pose-topic", default="/isomorphic_capture/arm_pose_left")
    parser.add_argument("--right-pose-topic", default="/isomorphic_capture/arm_pose_right")
    parser.add_argument(
        "--urdf",
        type=Path,
        default=Path("/home/ubuntu/lz/spacemouse_ros2/tl_robot_description/urdf/dual_tcb705.urdf"),
    )
    parser.add_argument(
        "--ik-file",
        type=Path,
        default=Path("/home/ubuntu/lz/tl_kinematics/tl_kinematics.py"),
    )
    parser.add_argument("--publish-hz-limit", type=float, default=30.0)
    args = parser.parse_args()

    rclpy.init()
    node = IsomorphicTlDriverFkStatePublisher(
        joint_state_topic=args.joint_state_topic,
        left_pose_topic=args.left_pose_topic,
        right_pose_topic=args.right_pose_topic,
        urdf=args.urdf.expanduser().resolve(),
        ik_file=args.ik_file.expanduser().resolve(),
        publish_hz_limit=max(0.0, float(args.publish_hz_limit)),
    )
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
