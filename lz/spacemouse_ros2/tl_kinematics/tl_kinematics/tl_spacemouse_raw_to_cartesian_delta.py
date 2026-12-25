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
import math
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
        rot_deadzone: float,
        rot_suppress_dominance_ratio: float,
        rot_suppress_keep_ratio: float,
        reset_topic: str,
    ) -> None:
        super().__init__("spacemouse_raw_to_cartesian_delta")
        self._log_throttle_last_t: dict[str, float] = {}
        self._scale = float(scale)
        self._scale_rpy = float(scale_rpy)
        self._rot_deadzone = max(0.0, float(rot_deadzone))
        self._rot_suppress_dominance_ratio = max(1.0, float(rot_suppress_dominance_ratio))
        self._rot_suppress_keep_ratio = min(1.0, max(0.0, float(rot_suppress_keep_ratio)))
        self._pub = self.create_publisher(Float64MultiArray, output_topic, queue_size)
        self._reset_pub = self.create_publisher(UInt16, reset_topic, 1)
        self._last_reset_btn0: int = 0
        self.create_subscription(Joy, input_topic, self._on_joy, queue_size)

        self.get_logger().info(f"Subscribing: {input_topic} (sensor_msgs/Joy)")
        self.get_logger().info(
            f"Publishing: {output_topic} (Float64MultiArray: [dx,dy,dz(mm), dr,dp,dy(rad), button2]; "
            f"scale={self._scale} on first 3 dims, "
            f"scale_rpy={self._scale_rpy} on last 3 dims, "
            f"rot_deadzone={self._rot_deadzone}, "
            f"rot_suppress_dominance_ratio={self._rot_suppress_dominance_ratio}, "
            f"rot_suppress_keep_ratio={self._rot_suppress_keep_ratio})"
        )

    def _warn_throttle(self, period_ms: int, msg: str, *, key: str = "warn") -> None:
        now = time.monotonic()
        last = self._log_throttle_last_t.get(key, None)
        if last is None or (now - last) * 1000.0 >= float(period_ms):
            self._log_throttle_last_t[key] = now
            self.get_logger().warn(msg)

    def _filter_rotation_cross_talk(self, trans: list[float], rot: list[float]) -> list[float]:
        filtered = [0.0 if abs(v) < self._rot_deadzone else float(v) for v in rot]
        trans_norm = math.sqrt(sum(float(v) * float(v) for v in trans))
        rot_norm = math.sqrt(sum(float(v) * float(v) for v in filtered))
        if trans_norm <= 1e-9 or rot_norm <= 1e-9:
            return filtered

        ratio = trans_norm / max(rot_norm, 1e-9)
        if ratio <= self._rot_suppress_dominance_ratio:
            return filtered

        ramp = min(1.0, (ratio - self._rot_suppress_dominance_ratio) / self._rot_suppress_dominance_ratio)
        keep = 1.0 - ramp * (1.0 - self._rot_suppress_keep_ratio)
        return [v * keep for v in filtered]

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
            self._reset_pub.publish(UInt16(data=1))
        self._last_reset_btn0 = b0

        b2 = 1.0 if int(buttons[1]) != 0 else 0.0
        trans = [float(axes[0]), float(axes[1]), float(axes[2])]
        rot = self._filter_rotation_cross_talk(
            trans,
            [float(axes[3]), float(axes[4]), float(axes[5])],
        )
        out = Float64MultiArray()
        out.data = [
            trans[0] * self._scale,
            trans[1] * self._scale,
            trans[2] * self._scale,
            rot[0] * self._scale_rpy,
            rot[1] * self._scale_rpy,
            rot[2] * self._scale_rpy,
            b2,
        ]
        self._pub.publish(out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Convert /spacemouse/raw Joy -> /rollout/cartesian_delta_action_raw")
    parser.add_argument("--input", default="/spacemouse/raw", help="Input Joy topic")
    parser.add_argument("--output", default="/rollout/cartesian_delta_action_raw", help="Output delta topic")
    parser.add_argument("--reset-topic", default="/fd_robot/reset_cmd_single_l", help="Reset command topic")
    parser.add_argument("--queue", type=int, default=10, help="Publisher/subscriber queue size")
    parser.add_argument("--scale", type=float, default=1.0, help="Scale applied to first 3 dims")
    parser.add_argument("--scale_rpy", type=float, default=0.001, help="Scale applied to last 3 dims")#0.001
    parser.add_argument("--rot-deadzone", type=float, default=0.0, help="Raw rotation-axis deadzone before RPY scaling")
    parser.add_argument(
        "--rot-suppress-dominance-ratio",
        type=float,
        default=1.0,
        help="Suppress rotation when translation_norm / rotation_norm exceeds this ratio",
    )
    parser.add_argument(
        "--rot-suppress-keep-ratio",
        type=float,
        default=1.0,
        help="How much rotation to keep at full translation dominance suppression",
    )
    args = parser.parse_args()

    rclpy.init()
    node = SpacemouseRawToCartesianDeltaNode(
        input_topic=args.input,
        output_topic=args.output,
        queue_size=args.queue,
        scale=args.scale,
        scale_rpy=args.scale_rpy,
        rot_deadzone=args.rot_deadzone,
        rot_suppress_dominance_ratio=args.rot_suppress_dominance_ratio,
        rot_suppress_keep_ratio=args.rot_suppress_keep_ratio,
        reset_topic=args.reset_topic,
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
