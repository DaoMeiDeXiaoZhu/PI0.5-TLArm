#!/usr/bin/env python3
"""
Subscribe:
  - /spacemouse/raw (sensor_msgs/Joy)

Publish:
  - /rollout/cartesian_delta_action_raw (std_msgs/Float64MultiArray)

Mapping:
  - axes[0:3] -> dx,dy,dz (mm)
  - axes[3:6] -> droll,dpitch,dyaw (rad)
  - buttons[1] -> gripper_cmd (0/1 as float in element 7)

Scale:
  - out[0:6] *= scale (default 0.1); out[6] (button) not scaled
"""

from __future__ import annotations

import argparse
import time
from typing import Sequence

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import Joy
from std_msgs.msg import Float64MultiArray, UInt16


class SpacemouseRawToCartesianDeltaNode(Node):
    def __init__(
        self,
        *,
        input_topic: str,
        output_topic: str,
        queue_size: int,
        scale: float,
        scale_rpy: float,
    ) -> None:
        super().__init__("spacemouse_raw_to_cartesian_delta_right")
        self._log_throttle_last_t: dict[str, float] = {}
        self._scale = float(scale)
        self._scale_rpy = float(scale_rpy)
        self._pub = self.create_publisher(Float64MultiArray, output_topic, queue_size)
        self._reset_pub_right = self.create_publisher(UInt16, "/fd_robot/reset_cmd_single_right", 1)
        self._last_reset_btn0: int = 0
        self._joy_sub = self.create_subscription(Joy, input_topic, self._on_joy, queue_size)

        self.get_logger().info(f"Subscribing: {input_topic} (sensor_msgs/Joy)")
        self.get_logger().info(
            f"Publishing: {output_topic} (Float64MultiArray: [dx,dy,dz(mm), dr,dp,dy(rad), button2]; "
            f"scale={self._scale} on first 3 dims, "
            f"scale_rpy={self._scale_rpy} on last 3 dims)"
        )

    def _warn_throttle(self, period_ms: int, msg: str, *, key: str = "warn") -> None:
        now = time.monotonic()
        last = self._log_throttle_last_t.get(key, None)
        if last is None or (now - last) * 1000.0 >= float(period_ms):
            self._log_throttle_last_t[key] = now
            self.get_logger().warn(msg)

    def _info_throttle(self, period_ms: int, msg: str, *, key: str = "info") -> None:
        now = time.monotonic()
        last = self._log_throttle_last_t.get(key, None)
        if last is None or (now - last) * 1000.0 >= float(period_ms):
            self._log_throttle_last_t[key] = now
            self.get_logger().info(msg)

    def _on_joy(self, msg: Joy) -> None:
        axes: Sequence[float] = msg.axes
        buttons: Sequence[int] = msg.buttons

        if len(axes) < 6:
            self._warn_throttle(2000, f"/spacemouse/raw axes too short: {len(axes)} < 6", key="axes_too_short")
            return
        if len(buttons) < 2:
            self._warn_throttle(
                2000, f"/spacemouse/raw buttons too short: {len(buttons)} < 2", key="buttons_too_short"
            )
            return

        # buttons[0] -> publish reset cmd (UInt16) on rising edge.
        b0 = 1 if int(buttons[0]) != 0 else 0
        if b0 == 1 and self._last_reset_btn0 == 0:
            self._reset_pub_right.publish(UInt16(data=1))
        self._last_reset_btn0 = b0

        b2 = 1.0 if int(buttons[1]) != 0 else 0.0
        out = Float64MultiArray()
        out.data = [
            float(axes[0]) * self._scale,
            float(axes[1]) * self._scale,
            float(axes[2]) * self._scale,
            float(axes[3]) * self._scale_rpy,
            float(axes[4]) * self._scale_rpy,
            float(axes[5]) * self._scale_rpy,
            b2,
        ]

        if any(abs(float(v)) > 1.0e-6 for v in axes[:6]) or b0 != 0 or b2 != 0.0:
            self._info_throttle(
                1000,
                f"right SpaceMouse delta={list(out.data)} buttons={list(buttons)}",
                key="nonzero_delta",
            )

        self._pub.publish(out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert /spacemouse/raw Joy -> /rollout/cartesian_delta_action_raw")
    parser.add_argument("--input", default="/right/spacemouse/raw", help="Input Joy topic")
    parser.add_argument("--output", default="/right/rollout/cartesian_delta_action_raw", help="Output delta topic")
    parser.add_argument("--queue", type=int, default=10, help="Publisher/subscriber queue size")
    parser.add_argument("--scale", type=float, default=1.0, help="Scale applied to first 3 dims")
    parser.add_argument("--scale_rpy", type=float, default=0.001, help="Scale applied to last 3 dims")#0.001
    args = parser.parse_args()

    rclpy.init()
    node = SpacemouseRawToCartesianDeltaNode(
        input_topic=args.input,
        output_topic=args.output,
        queue_size=args.queue,
        scale=args.scale,
        scale_rpy=args.scale_rpy,
    )
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        try:
            node.destroy_node()
        except Exception:
            pass
        try:
            if rclpy.ok():
                rclpy.shutdown()
        except Exception:
            pass


if __name__ == "__main__":
    main()
