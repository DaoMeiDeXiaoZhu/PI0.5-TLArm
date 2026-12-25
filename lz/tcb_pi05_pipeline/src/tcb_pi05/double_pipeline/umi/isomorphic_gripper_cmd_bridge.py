#!/usr/bin/env python3
"""Bridge isomorphic JointState gripper commands to the current binary gripper topics."""

from __future__ import annotations

import argparse
import time

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from std_msgs.msg import UInt16


class IsomorphicGripperCmdBridge(Node):
    def __init__(
        self,
        *,
        input_topic: str,
        left_topic: str,
        right_topic: str,
        close_threshold: float,
    ) -> None:
        super().__init__("isomorphic_gripper_cmd_bridge")
        self._close_threshold = float(close_threshold)
        self._left_pub = self.create_publisher(UInt16, left_topic, 1)
        self._right_pub = self.create_publisher(UInt16, right_topic, 1)
        self._last: dict[str, int] = {}
        self._last_log_mono = 0.0
        self.create_subscription(JointState, input_topic, self._on_cmd, 10)
        self.get_logger().info(
            f"Bridge {input_topic} left_jaw/right_jaw openlen -> {left_topic}, {right_topic}; "
            f"close when openlen <= {self._close_threshold:g}"
        )

    def _publish_if_changed(self, side: str, pub, openlen: float) -> None:
        close_cmd = 1 if float(openlen) <= self._close_threshold else 0
        if self._last.get(side) == close_cmd:
            return
        self._last[side] = close_cmd
        pub.publish(UInt16(data=close_cmd))
        now = time.monotonic()
        if now - self._last_log_mono >= 0.5:
            self._last_log_mono = now
            action = "close" if close_cmd else "open"
            self.get_logger().info(f"{side} gripper {action} from openlen={openlen:.1f}")

    def _on_cmd(self, msg: JointState) -> None:
        name_to_pos = {str(n): float(p) for n, p in zip(msg.name, msg.position)}
        if "left_jaw" in name_to_pos:
            self._publish_if_changed("left", self._left_pub, name_to_pos["left_jaw"])
        if "right_jaw" in name_to_pos:
            self._publish_if_changed("right", self._right_pub, name_to_pos["right_jaw"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Bridge isomorphic gripper JointState to binary gripper topics")
    parser.add_argument("--input-topic", default="/fd_robot/manipulator/joint_state_cmd")
    parser.add_argument("--left-topic", default="/fd_robot/fd_gripper_left")
    parser.add_argument("--right-topic", default="/fd_robot/fd_gripper_right")
    parser.add_argument("--close-threshold", type=float, default=500.0)
    args = parser.parse_args()

    rclpy.init()
    node = IsomorphicGripperCmdBridge(
        input_topic=args.input_topic,
        left_topic=args.left_topic,
        right_topic=args.right_topic,
        close_threshold=args.close_threshold,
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
