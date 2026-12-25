"""ROS2 node that publishes SpaceMouse raw and filtered commands."""

from __future__ import annotations

import numpy as np

from geometry_msgs.msg import TwistStamped
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from sensor_msgs.msg import Joy

from .spacemouse_input import SpaceMouseInput


def _apply_deadzone(values: np.ndarray, deadzone: float) -> np.ndarray:
    clipped = np.asarray(values, dtype=np.float64).copy()
    clipped[np.abs(clipped) < deadzone] = 0.0
    return clipped


def _shape_signal(values: np.ndarray, expo: float) -> np.ndarray:
    """Non-linear shaping for finer control around zero."""
    v = np.asarray(values, dtype=np.float64)
    p = max(float(expo), 1.0)
    return np.sign(v) * (np.abs(v) ** p)


def _suppress_translation_during_rotation(
    lin_cmd: np.ndarray,
    ang_cmd: np.ndarray,
    dominance_ratio: float,
    keep_ratio: float,
) -> np.ndarray:
    """Suppress translation when rotation intent clearly dominates."""
    lin = np.asarray(lin_cmd, dtype=np.float64)
    ang = np.asarray(ang_cmd, dtype=np.float64)
    lin_norm = float(np.linalg.norm(lin))
    ang_norm = float(np.linalg.norm(ang))
    if lin_norm <= 1e-9 or ang_norm <= 1e-9:
        return lin

    dom = max(float(dominance_ratio), 1.0)
    keep = float(np.clip(keep_ratio, 0.0, 1.0))
    ratio = ang_norm / max(lin_norm, 1e-9)
    if ratio <= dom:
        return lin

    ramp = min(1.0, (ratio - dom) / dom)
    scale = 1.0 - ramp * (1.0 - keep)
    return lin * scale


class SpaceMouseNode(Node):
    def __init__(self) -> None:
        super().__init__("spacemouse_node")

        self.declare_parameter("backend", "auto")
        self.declare_parameter("device_name", "")
        self.declare_parameter("frame_id", "spacemouse")
        self.declare_parameter("deadzone", 0.02)
        self.declare_parameter("pos_scale", 0.3)
        self.declare_parameter("pos_expo", 2.5)
        self.declare_parameter("rot_scale", 0.9)
        self.declare_parameter("rot_expo", 2.5)
        self.declare_parameter("rot_dominance_ratio", 1.5)
        self.declare_parameter("rot_translation_keep", 0.05)
        self.declare_parameter("disable_rot_translation_decouple", False)
        self.declare_parameter("poll_hz", 250.0)
        self.declare_parameter("publish_hz", 100.0)
        self.declare_parameter("joy_topic", "/spacemouse/raw")
        self.declare_parameter("twist_topic", "/spacemouse/twist")
        # 多鼠标 HID：枚举后按 path 排序，再按索引绑定（0=第一只，1=第二只…）。避免两节点都打开 matches[0]。
        self.declare_parameter("hid_device_index", 0)

        backend = self.get_parameter("backend").get_parameter_value().string_value
        device_name = self.get_parameter("device_name").get_parameter_value().string_value or None
        self._frame_id = self.get_parameter("frame_id").get_parameter_value().string_value
        self._deadzone = float(self.get_parameter("deadzone").value)
        self._pos_scale = float(self.get_parameter("pos_scale").value)
        self._pos_expo = float(self.get_parameter("pos_expo").value)
        self._rot_scale = float(self.get_parameter("rot_scale").value)
        self._rot_expo = float(self.get_parameter("rot_expo").value)
        self._rot_dominance_ratio = float(self.get_parameter("rot_dominance_ratio").value)
        self._rot_translation_keep = float(self.get_parameter("rot_translation_keep").value)
        self._disable_rot_translation_decouple = bool(self.get_parameter("disable_rot_translation_decouple").value)
        poll_hz = float(self.get_parameter("poll_hz").value)
        publish_hz = float(self.get_parameter("publish_hz").value)
        joy_topic = self.get_parameter("joy_topic").get_parameter_value().string_value
        twist_topic = self.get_parameter("twist_topic").get_parameter_value().string_value
        hid_device_index = int(self.get_parameter("hid_device_index").value)

        self._device = SpaceMouseInput(
            backend=backend,
            device_name=device_name,
            poll_hz=poll_hz,
            hid_device_index=hid_device_index,
        )

        self._joy_pub = self.create_publisher(Joy, joy_topic, 10)
        self._twist_pub = self.create_publisher(TwistStamped, twist_topic, 10)
        self._timer = self.create_timer(1.0 / max(publish_hz, 1.0), self._publish_once)

        self.get_logger().info(
            f"Connected SpaceMouse device='{self._device.device_name}' backend='{self._device.backend_name}' "
            f"hid_device_index={hid_device_index}"
        )
        self.get_logger().info(
            f"Publishing Joy on '{joy_topic}' and TwistStamped on '{twist_topic}'"
        )

    def destroy_node(self) -> bool:
        self._device.close()
        return super().destroy_node()

    def _publish_once(self) -> None:
        state = self._device.get_state()
        stamp = self.get_clock().now().to_msg()

        raw_axes = np.concatenate([state.translation, state.rotation]).astype(np.float64)
        filtered_translation = _shape_signal(
            _apply_deadzone(state.translation, self._deadzone), self._pos_expo
        ) * self._pos_scale
        filtered_rotation = _shape_signal(
            _apply_deadzone(state.rotation, self._deadzone), self._rot_expo
        ) * self._rot_scale
        if not self._disable_rot_translation_decouple:
            filtered_translation = _suppress_translation_during_rotation(
                filtered_translation,
                filtered_rotation,
                self._rot_dominance_ratio,
                self._rot_translation_keep,
            )

        joy_msg = Joy()
        joy_msg.header.stamp = stamp
        joy_msg.header.frame_id = self._frame_id
        joy_msg.axes = raw_axes.tolist()
        joy_msg.buttons = [
            int(state.buttons.get("left", False)),
            int(state.buttons.get("right", False)),
        ]
        self._joy_pub.publish(joy_msg)

        twist_msg = TwistStamped()
        twist_msg.header.stamp = stamp
        twist_msg.header.frame_id = self._frame_id
        twist_msg.twist.linear.x = float(filtered_translation[0])
        twist_msg.twist.linear.y = float(filtered_translation[1])
        twist_msg.twist.linear.z = float(filtered_translation[2])
        twist_msg.twist.angular.x = float(filtered_rotation[0])
        twist_msg.twist.angular.y = float(filtered_rotation[1])
        twist_msg.twist.angular.z = float(filtered_rotation[2])
        self._twist_pub.publish(twist_msg)


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = SpaceMouseNode()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()
