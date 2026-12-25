#!/usr/bin/env python3
"""Bridge isomorphic reset commands to the shared TCB705 HOME trajectory."""

from __future__ import annotations

import argparse
from pathlib import Path

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import UInt16

from tl_kinematics import DualArmResetStreamer, load_reset_pose_file


class IsomorphicResetHomeBridge(Node):
    def __init__(
        self,
        *,
        joint_state_topic: str,
        left_reset_topic: str,
        right_reset_topic: str,
        trajectory_topic: str,
        left_reset_pose: Path,
        right_reset_pose: Path,
        duration_sec: float,
        publish_hz: float,
    ) -> None:
        super().__init__("isomorphic_reset_home_bridge")
        self._name_to_pos_rad: dict[str, float] = {}
        self._left_names, self._left_goal = load_reset_pose_file(left_reset_pose)
        self._right_names, self._right_goal = load_reset_pose_file(right_reset_pose)
        self._streamer = DualArmResetStreamer(
            self,
            trajectory_topic,
            publish_hz=publish_hz,
            duration_sec=duration_sec,
        )

        self.create_subscription(JointState, joint_state_topic, self._on_joint_state, 10)
        self.create_subscription(UInt16, left_reset_topic, self._on_left_reset, 10)
        self.create_subscription(UInt16, right_reset_topic, self._on_right_reset, 10)
        self.get_logger().info(
            f"Bridge {left_reset_topic}, {right_reset_topic} -> HOME trajectory {trajectory_topic}"
        )
        self.get_logger().info(f"left HOME={left_reset_pose}")
        self.get_logger().info(f"right HOME={right_reset_pose}")
        self.get_logger().info(f"reset duration={duration_sec:g}s publish_hz={publish_hz:g}")

    def _on_joint_state(self, msg: JointState) -> None:
        self._name_to_pos_rad = {str(n): float(p) for n, p in zip(msg.name, msg.position)}

    def _start_home(self, side: str) -> None:
        if not self._name_to_pos_rad:
            self.get_logger().warn("Ignore reset: no tl_driver joint feedback yet")
            return
        if side == "left":
            names = self._left_names
            goal = self._left_goal
        else:
            names = self._right_names
            goal = self._right_goal
        self._streamer.start_arm_reset(side, self._name_to_pos_rad, names, goal)
        self.get_logger().info(f"{side} HOME reset started")

    def _on_left_reset(self, msg: UInt16) -> None:
        if int(msg.data) == 0:
            return
        self._start_home("left")

    def _on_right_reset(self, msg: UInt16) -> None:
        if int(msg.data) == 0:
            return
        self._start_home("right")


def main() -> None:
    parser = argparse.ArgumentParser(description="Bridge isomorphic reset commands to TCB705 HOME")
    parser.add_argument("--joint-state-topic", default="/tl_driver/current_joint_states")
    parser.add_argument("--left-reset-topic", default="/tl_control/reset_cmd_l")
    parser.add_argument("--right-reset-topic", default="/tl_control/reset_cmd_r")
    parser.add_argument("--trajectory-topic", default="/tl_driver/joint_trajectory")
    parser.add_argument(
        "--left-reset-pose",
        type=Path,
        default=Path("/home/ubuntu/lz/spacemouse_ros2/tl_kinematics/config/reset_pose_left.json"),
    )
    parser.add_argument(
        "--right-reset-pose",
        type=Path,
        default=Path("/home/ubuntu/lz/spacemouse_ros2/tl_kinematics/config/reset_pose_right.json"),
    )
    parser.add_argument("--duration-sec", type=float, default=5.0)
    parser.add_argument("--publish-hz", type=float, default=100.0)
    args = parser.parse_args()

    rclpy.init()
    node = IsomorphicResetHomeBridge(
        joint_state_topic=args.joint_state_topic,
        left_reset_topic=args.left_reset_topic,
        right_reset_topic=args.right_reset_topic,
        trajectory_topic=args.trajectory_topic,
        left_reset_pose=args.left_reset_pose.expanduser().resolve(),
        right_reset_pose=args.right_reset_pose.expanduser().resolve(),
        duration_sec=max(0.1, float(args.duration_sec)),
        publish_hz=max(1.0, float(args.publish_hz)),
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
