#!/usr/bin/env python3
"""Record VR/Pico controller pose topics to a CSV file."""

from __future__ import annotations

import argparse
import csv
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import rclpy
from rclpy.node import Node
from rclpy.executors import ExternalShutdownException
from rclpy.qos import qos_profile_sensor_data
from std_msgs.msg import Float64MultiArray


TOPICS = {
    "left": "/left/rollout/vr_controller_pose_raw",
    "right": "/right/rollout/vr_controller_pose_raw",
}


def _desktop_dir() -> Path:
    candidates = []
    xdg_desktop = os.environ.get("XDG_DESKTOP_DIR")
    if xdg_desktop:
        candidates.append(Path(xdg_desktop).expanduser())

    home = Path.home()
    candidates.extend([home / "Desktop", home / "桌面"])

    user_dirs = home / ".config" / "user-dirs.dirs"
    if user_dirs.is_file():
        for line in user_dirs.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("XDG_DESKTOP_DIR="):
                value = line.split("=", 1)[1].strip().strip('"')
                value = value.replace("$HOME", str(home))
                candidates.insert(0, Path(value).expanduser())
                break

    for path in candidates:
        if path.is_dir():
            return path
    return home / "Desktop"


def _default_output_path() -> Path:
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return _desktop_dir() / f"vr_control_data_{stamp}.csv"


class VrControlRecorder(Node):
    def __init__(self, *, output_path: Path, flush_every: int, print_every_sec: float) -> None:
        super().__init__("vr_control_data_recorder")
        self._output_path = output_path
        self._flush_every = max(1, int(flush_every))
        self._print_every_sec = max(0.1, float(print_every_sec))
        self._count = 0
        self._side_counts = {side: 0 for side in TOPICS}
        self._last_print_t = time.monotonic()
        self._start_t = self._last_print_t

        output_path.parent.mkdir(parents=True, exist_ok=True)
        self._fp = output_path.open("w", newline="", encoding="utf-8")
        self._writer = csv.writer(self._fp)
        self._writer.writerow(
            [
                "wall_time_ns",
                "monotonic_sec",
                "ros_time_sec",
                "side",
                "side_index",
                "topic",
                "x",
                "y",
                "z",
                "qx",
                "qy",
                "qz",
                "qw",
                "gripper_signal",
                "active",
                "raw_len",
                "raw_values",
            ]
        )
        self._fp.flush()

        for side, topic in TOPICS.items():
            self.create_subscription(
                Float64MultiArray,
                topic,
                self._make_callback(side, topic),
                qos_profile_sensor_data,
            )

        self.get_logger().info(f"Recording VR control data to: {output_path}")
        self.get_logger().info(
            "Columns are x,y,z,qx,qy,qz,qw,gripper_signal,active from "
            "/left|right/rollout/vr_controller_pose_raw"
        )

    def _make_callback(self, side: str, topic: str):
        def _callback(msg: Float64MultiArray) -> None:
            data = [float(v) for v in msg.data]
            padded = data + [0.0] * max(0, 9 - len(data))
            now = time.monotonic()
            ros_now = self.get_clock().now().nanoseconds / 1.0e9
            self._side_counts[side] += 1
            self._count += 1
            self._writer.writerow(
                [
                    time.time_ns(),
                    f"{now:.9f}",
                    f"{ros_now:.9f}",
                    side,
                    self._side_counts[side],
                    topic,
                    f"{padded[0]:.9f}",
                    f"{padded[1]:.9f}",
                    f"{padded[2]:.9f}",
                    f"{padded[3]:.9f}",
                    f"{padded[4]:.9f}",
                    f"{padded[5]:.9f}",
                    f"{padded[6]:.9f}",
                    f"{padded[7]:.9f}",
                    f"{padded[8]:.9f}",
                    len(data),
                    " ".join(f"{v:.9f}" for v in data),
                ]
            )

            if self._count % self._flush_every == 0:
                self._fp.flush()

            if now - self._last_print_t >= self._print_every_sec:
                elapsed = max(1.0e-9, now - self._start_t)
                left_hz = self._side_counts["left"] / elapsed
                right_hz = self._side_counts["right"] / elapsed
                self._last_print_t = now
                self.get_logger().info(
                    f"recorded total={self._count}, "
                    f"left={self._side_counts['left']} ({left_hz:.1f}Hz avg), "
                    f"right={self._side_counts['right']} ({right_hz:.1f}Hz avg)"
                )

        return _callback

    def close(self) -> None:
        try:
            self._fp.flush()
            self._fp.close()
        except Exception:
            pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Record VR/Pico controller pose topics to CSV")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="CSV output path. Default: ~/Desktop/vr_control_data_<timestamp>.csv",
    )
    parser.add_argument("--flush-every", type=int, default=20)
    parser.add_argument("--print-every-sec", type=float, default=2.0)
    args = parser.parse_args()

    output_path = args.output.expanduser() if args.output is not None else _default_output_path()
    os.environ.setdefault("ROS_LOG_DIR", "/tmp/ros-log")

    rclpy.init()
    node: Optional[VrControlRecorder] = None
    try:
        node = VrControlRecorder(
            output_path=output_path,
            flush_every=args.flush_every,
            print_every_sec=args.print_every_sec,
        )
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.close()
            node.destroy_node()
        rclpy.try_shutdown()
        print(f"Saved VR control data: {output_path}", flush=True)


if __name__ == "__main__":
    main()
