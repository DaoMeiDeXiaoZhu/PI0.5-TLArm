#!/usr/bin/env python3
"""Record dual SpaceMouse raw Joy and converted cartesian delta topics to CSV."""

from __future__ import annotations

import argparse
import csv
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Optional

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Joy
from std_msgs.msg import Float64MultiArray


RAW_TOPICS = {
    "left": "/left/spacemouse/raw",
    "right": "/right/spacemouse/raw",
}

DELTA_TOPICS = {
    "left": "/left/rollout/cartesian_delta_action_raw",
    "right": "/right/rollout/cartesian_delta_action_raw",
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
    return _desktop_dir() / f"spacemouse_control_data_{stamp}.csv"


class SpaceMouseControlRecorder(Node):
    def __init__(
        self,
        *,
        output_path: Path,
        flush_every: int,
        print_every_sec: float,
        record_raw: bool,
        record_delta: bool,
    ) -> None:
        super().__init__("spacemouse_control_data_recorder")
        self._output_path = output_path
        self._flush_every = max(1, int(flush_every))
        self._print_every_sec = max(0.1, float(print_every_sec))
        self._count = 0
        self._counts: dict[tuple[str, str], int] = {}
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
                "message_kind",
                "topic",
                "axis_x",
                "axis_y",
                "axis_z",
                "axis_roll",
                "axis_pitch",
                "axis_yaw",
                "button_left",
                "button_right",
                "dx",
                "dy",
                "dz",
                "droll",
                "dpitch",
                "dyaw",
                "gripper_signal",
                "raw_len",
                "raw_values",
            ]
        )
        self._fp.flush()

        if record_raw:
            for side, topic in RAW_TOPICS.items():
                self._counts[(side, "joy_raw")] = 0
                self.create_subscription(
                    Joy,
                    topic,
                    self._make_raw_callback(side, topic),
                    qos_profile_sensor_data,
                )

        if record_delta:
            for side, topic in DELTA_TOPICS.items():
                self._counts[(side, "delta")] = 0
                self.create_subscription(
                    Float64MultiArray,
                    topic,
                    self._make_delta_callback(side, topic),
                    qos_profile_sensor_data,
                )

        self.get_logger().info(f"Recording SpaceMouse control data to: {output_path}")
        self.get_logger().info(
            "Raw Joy topics: /left|right/spacemouse/raw; "
            "delta topics: /left|right/rollout/cartesian_delta_action_raw"
        )

    def _next_index(self, side: str, kind: str) -> int:
        key = (side, kind)
        self._counts[key] = self._counts.get(key, 0) + 1
        self._count += 1
        return self._counts[key]

    def _write_row(
        self,
        *,
        side: str,
        side_index: int,
        kind: str,
        topic: str,
        axis_values: list[float],
        button_values: list[int],
        delta_values: list[float],
        raw_values: list[float],
    ) -> None:
        now = time.monotonic()
        ros_now = self.get_clock().now().nanoseconds / 1.0e9
        axes = axis_values + [0.0] * max(0, 6 - len(axis_values))
        buttons = button_values + [0] * max(0, 2 - len(button_values))
        delta = delta_values + [0.0] * max(0, 7 - len(delta_values))
        self._writer.writerow(
            [
                time.time_ns(),
                f"{now:.9f}",
                f"{ros_now:.9f}",
                side,
                side_index,
                kind,
                topic,
                f"{axes[0]:.9f}",
                f"{axes[1]:.9f}",
                f"{axes[2]:.9f}",
                f"{axes[3]:.9f}",
                f"{axes[4]:.9f}",
                f"{axes[5]:.9f}",
                int(buttons[0]),
                int(buttons[1]),
                f"{delta[0]:.9f}",
                f"{delta[1]:.9f}",
                f"{delta[2]:.9f}",
                f"{delta[3]:.9f}",
                f"{delta[4]:.9f}",
                f"{delta[5]:.9f}",
                f"{delta[6]:.9f}",
                len(raw_values),
                " ".join(f"{v:.9f}" for v in raw_values),
            ]
        )

        if self._count % self._flush_every == 0:
            self._fp.flush()

        if now - self._last_print_t >= self._print_every_sec:
            self._last_print_t = now
            elapsed = max(1.0e-9, now - self._start_t)
            parts = []
            for key in sorted(self._counts):
                count = self._counts[key]
                parts.append(f"{key[0]}:{key[1]}={count} ({count / elapsed:.1f}Hz avg)")
            self.get_logger().info(f"recorded total={self._count}, " + ", ".join(parts))

    def _make_raw_callback(self, side: str, topic: str):
        def _callback(msg: Joy) -> None:
            axes = [float(v) for v in msg.axes]
            buttons = [int(v) for v in msg.buttons]
            raw_values = axes + [float(v) for v in buttons]
            self._write_row(
                side=side,
                side_index=self._next_index(side, "joy_raw"),
                kind="joy_raw",
                topic=topic,
                axis_values=axes,
                button_values=buttons,
                delta_values=[],
                raw_values=raw_values,
            )

        return _callback

    def _make_delta_callback(self, side: str, topic: str):
        def _callback(msg: Float64MultiArray) -> None:
            data = [float(v) for v in msg.data]
            self._write_row(
                side=side,
                side_index=self._next_index(side, "delta"),
                kind="delta",
                topic=topic,
                axis_values=[],
                button_values=[],
                delta_values=data,
                raw_values=data,
            )

        return _callback

    def close(self) -> None:
        try:
            self._fp.flush()
            self._fp.close()
        except Exception:
            pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Record dual SpaceMouse raw and delta topics to CSV")
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="CSV output path. Default: ~/Desktop/spacemouse_control_data_<timestamp>.csv",
    )
    parser.add_argument("--flush-every", type=int, default=20)
    parser.add_argument("--print-every-sec", type=float, default=2.0)
    parser.add_argument("--raw-only", action="store_true", help="record only /left|right/spacemouse/raw")
    parser.add_argument(
        "--delta-only",
        action="store_true",
        help="record only /left|right/rollout/cartesian_delta_action_raw",
    )
    args = parser.parse_args()

    if args.raw_only and args.delta_only:
        raise ValueError("--raw-only and --delta-only cannot be used together")

    output_path = args.output.expanduser() if args.output is not None else _default_output_path()
    os.environ.setdefault("ROS_LOG_DIR", "/tmp/ros-log")

    rclpy.init()
    node: Optional[SpaceMouseControlRecorder] = None
    try:
        node = SpaceMouseControlRecorder(
            output_path=output_path,
            flush_every=args.flush_every,
            print_every_sec=args.print_every_sec,
            record_raw=not args.delta_only,
            record_delta=not args.raw_only,
        )
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.close()
            node.destroy_node()
        rclpy.try_shutdown()
        print(f"Saved SpaceMouse control data: {output_path}", flush=True)


if __name__ == "__main__":
    main()
