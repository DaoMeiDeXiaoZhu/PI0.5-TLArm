#!/usr/bin/env python3
"""Display three ROS camera topics side by side in one unannotated window."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import threading

import cv2
import numpy as np
import rclpy
from cv_bridge import CvBridge
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image


def resize_with_pi05_pad(frame: np.ndarray, size: int) -> np.ndarray:
    height, width = frame.shape[:2]
    ratio = max(width / size, height / size)
    resized_height = max(1, int(height / ratio))
    resized_width = max(1, int(width / ratio))
    resized = cv2.resize(
        frame,
        (resized_width, resized_height),
        interpolation=cv2.INTER_LINEAR,
    )
    top = (size - resized_height) // 2
    left = (size - resized_width) // 2
    output = np.zeros((size, size, 3), dtype=np.uint8)
    output[top : top + resized_height, left : left + resized_width] = resized
    return output


class ThreeCameraViewer(Node):
    def __init__(
        self,
        topics: list[str],
        crops: list[list[int] | None],
        image_size: int,
    ) -> None:
        super().__init__("tcb705_three_camera_viewer")
        self._bridge = CvBridge()
        self._lock = threading.Lock()
        self._crops = crops
        self._image_size = image_size
        self._frames: list[np.ndarray | None] = [None, None, None]
        self._subscriptions = [
            self.create_subscription(
                Image,
                topic,
                lambda message, index=index: self._on_image(index, message),
                qos_profile_sensor_data,
            )
            for index, topic in enumerate(topics)
        ]

    def _on_image(self, index: int, message: Image) -> None:
        try:
            frame = self._bridge.imgmsg_to_cv2(message, desired_encoding="bgr8")
        except Exception as exc:
            self.get_logger().warning(f"image conversion failed: {exc}")
            return
        crop = self._crops[index]
        if crop is not None:
            x, y, width, height = crop
            if (
                x < 0
                or y < 0
                or width <= 0
                or height <= 0
                or x + width > frame.shape[1]
                or y + height > frame.shape[0]
            ):
                self.get_logger().warning(
                    f"camera crop {crop} exceeds frame {frame.shape}"
                )
                return
            frame = frame[y : y + height, x : x + width]
        frame = resize_with_pi05_pad(frame, self._image_size)
        with self._lock:
            self._frames[index] = np.ascontiguousarray(frame)

    def canvas(self) -> np.ndarray:
        with self._lock:
            frames = [None if frame is None else frame.copy() for frame in self._frames]
        tiles: list[np.ndarray] = []
        for frame in frames:
            if frame is None:
                tile = np.zeros(
                    (self._image_size, self._image_size, 3), dtype=np.uint8
                )
            else:
                tile = frame
            tiles.append(tile)
        return np.hstack(tiles)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--global-topic", default="/global_camera/color/image_raw")
    parser.add_argument("--left-topic", default="/left_wrist_camera/color/image_raw")
    parser.add_argument("--right-topic", default="/right_wrist_camera/color/image_raw")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "config/default.json",
    )
    parser.add_argument("--window-name", default="TCB705 Three Cameras")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = json.loads(args.config.expanduser().resolve().read_text(encoding="utf-8"))
    image_size = int(config["policy"]["image_size"])
    if image_size <= 0:
        raise ValueError("policy.image_size must be positive")
    cameras_by_role = {str(camera["role"]): camera for camera in config["cameras"]}
    roles = ["global", "left_wrist", "right_wrist"]
    if set(roles) - set(cameras_by_role):
        raise ValueError("config must contain global, left_wrist, and right_wrist cameras")
    crops = [cameras_by_role[role].get("crop") for role in roles]
    rclpy.init(args=[])
    viewer = ThreeCameraViewer(
        [args.global_topic, args.left_topic, args.right_topic],
        crops,
        image_size,
    )
    cv2.namedWindow(args.window_name, cv2.WINDOW_NORMAL)
    try:
        while rclpy.ok():
            rclpy.spin_once(viewer, timeout_sec=0.01)
            cv2.imshow(
                args.window_name,
                viewer.canvas(),
            )
            key = cv2.waitKey(1) & 0xFF
            if key in (27, ord("q"), ord("Q")):
                break
    finally:
        viewer.destroy_node()
        rclpy.shutdown()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
