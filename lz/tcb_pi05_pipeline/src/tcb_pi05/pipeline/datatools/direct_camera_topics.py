#!/usr/bin/env python3
"""Open fixed D435 cameras directly and publish datatools image topics."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import time
from dataclasses import dataclass


COMBINED_PYTHON = "/home/ubuntu/miniconda3/envs/lerobot_pi05/bin/python"
REQUIRED_LD_DIR = "/home/ubuntu/miniconda3/envs/tcb705/lib"
BASE_DIR = Path(__file__).resolve().parent
ROS_DISTRO = os.environ.get("ROS_DISTRO", "jazzy")
ROS_LIB_DIR = Path(f"/opt/ros/{ROS_DISTRO}") / "lib"

TOP_SERIAL = "900000000004"
WRIST_SERIAL = "900000000005"
DEFAULT_WIDTH = 640
DEFAULT_HEIGHT = 480
DEFAULT_FPS = 30

TOP_CAMERA_NAME = "top_camera"
WRIST_CAMERA_NAME = "wrist_camera"
TOP_CAMERA_TOPIC = f"/{TOP_CAMERA_NAME}/color/image_raw"
WRIST_CAMERA_TOPIC = f"/{WRIST_CAMERA_NAME}/color/image_raw"


def ensure_runtime() -> None:
    current_python = os.path.realpath(sys.executable)
    target_python = os.path.realpath(COMBINED_PYTHON)
    if current_python == target_python:
        return
    if not os.path.exists(COMBINED_PYTHON):
        return

    env = os.environ.copy()
    current_ld = [part for part in env.get("LD_LIBRARY_PATH", "").split(":") if part]
    required_ld = [REQUIRED_LD_DIR]
    if ROS_LIB_DIR.is_dir():
        required_ld.append(str(ROS_LIB_DIR))
    env["LD_LIBRARY_PATH"] = ":".join([p for p in required_ld if p not in current_ld] + current_ld)
    env.pop("PYTHONHOME", None)
    env["_TCB_PI05_DIRECT_CAMERA_REEXEC"] = "1"
    os.execvpe(COMBINED_PYTHON, [COMBINED_PYTHON, *sys.argv], env)


ensure_runtime()

import numpy as np  # noqa: E402
import pyrealsense2 as rs  # noqa: E402
import rclpy  # noqa: E402
from rclpy.node import Node  # noqa: E402
from sensor_msgs.msg import Image  # noqa: E402


@dataclass
class CameraHandle:
    role: str
    serial: str
    pipeline: object
    profile: object
    encoding: str


class DirectCameraPublisher(Node):
    def __init__(self, args: argparse.Namespace):
        super().__init__("direct_camera_topics")
        self.args = args
        self.expected_period = 1.0 / float(args.fps)
        self.last_stats_time = time.monotonic()
        self.frame_counts = {"top": 0, "wrist": 0}
        self.timeout_counts = {"top": 0, "wrist": 0}
        self.handles = {}
        self.image_publishers = {
            "top": self.create_publisher(Image, args.top_topic, 10),
            "wrist": self.create_publisher(Image, args.wrist_topic, 10),
        }

        self.handles["top"] = self._open_camera("top", args.top_serial)
        time.sleep(args.startup_settle_sec)
        self.handles["wrist"] = self._open_camera("wrist", args.wrist_serial)
        time.sleep(args.startup_settle_sec)
        self._wait_for_first_frames()
        self.last_stats_time = time.monotonic()

        self.get_logger().info(
            f"Publishing top={args.top_topic} serial={args.top_serial}, "
            f"wrist={args.wrist_topic} serial={args.wrist_serial}"
        )

    def _open_camera(self, role: str, serial: str):
        attempts = [(rs.format.rgb8, "rgb8"), (rs.format.bgr8, "bgr8")]
        last_error: Exception | None = None
        for rs_format, encoding in attempts:
            pipeline = rs.pipeline()
            config = rs.config()
            config.enable_device(serial)
            config.enable_stream(
                rs.stream.color,
                int(self.args.width),
                int(self.args.height),
                rs_format,
                int(self.args.fps),
            )
            try:
                self.get_logger().info(
                    f"Opening {role}: serial={serial}, "
                    f"stream={self.args.width}x{self.args.height}@{self.args.fps} {encoding}"
                )
                profile = pipeline.start(config)
                self._configure_color_sensor(profile)
                return CameraHandle(
                    role=role,
                    serial=serial,
                    pipeline=pipeline,
                    profile=profile,
                    encoding=encoding,
                )
            except Exception as exc:
                last_error = exc
                try:
                    pipeline.stop()
                except Exception:
                    pass
        raise RuntimeError(f"Failed to open {role} camera serial={serial}: {last_error}")

    def _configure_color_sensor(self, profile) -> None:
        try:
            sensor = profile.get_device().first_color_sensor()
        except Exception:
            return
        try:
            if sensor.supports(rs.option.enable_auto_exposure):
                sensor.set_option(rs.option.enable_auto_exposure, 1.0)
        except Exception:
            pass
        try:
            if sensor.supports(rs.option.auto_exposure_priority):
                sensor.set_option(rs.option.auto_exposure_priority, 0.0)
        except Exception:
            pass

    def _wait_for_first_frames(self) -> None:
        deadline = time.monotonic() + float(self.args.warmup_timeout_sec)
        pending = set(self.handles)
        while pending and time.monotonic() < deadline:
            for role in list(pending):
                frame = self._next_frame(role, timeout_ms=250)
                if frame is not None:
                    pending.remove(role)
                    self.get_logger().info(f"{role} first frame OK")
        if pending:
            missing = ", ".join(sorted(pending))
            raise RuntimeError(
                f"No first frame from: {missing}. Check USB bandwidth, camera power, "
                "and whether another process is already using the camera."
            )

    def close(self) -> None:
        for role, handle in list(self.handles.items()):
            try:
                handle.pipeline.stop()
                self.get_logger().info(f"Closed {role} camera")
            except Exception as exc:
                self.get_logger().warning(f"Failed to close {role} camera: {exc}")
        self.handles.clear()

    def spin_once(self) -> None:
        published = False
        for role, handle in self.handles.items():
            frame = self._next_frame(role, timeout_ms=int(self.args.frame_timeout_ms))
            if not frame:
                continue
            self.image_publishers[role].publish(self._image_msg(self.handles[role], frame))
            self.frame_counts[role] += 1
            published = True

        now = time.monotonic()
        if now - self.last_stats_time >= 1.0:
            top = self.frame_counts["top"]
            wrist = self.frame_counts["wrist"]
            top_timeout = self.timeout_counts["top"]
            wrist_timeout = self.timeout_counts["wrist"]
            self.get_logger().info(
                f"fps approx | top={top} wrist={wrist} | "
                f"timeouts top={top_timeout} wrist={wrist_timeout}"
            )
            self.frame_counts = {"top": 0, "wrist": 0}
            self.timeout_counts = {"top": 0, "wrist": 0}
            self.last_stats_time = now

        if not published:
            time.sleep(0.001)

    def _next_frame(self, role: str, timeout_ms: int):
        try:
            frames = self.handles[role].pipeline.wait_for_frames(timeout_ms)
            frame = frames.get_color_frame()
            if not frame:
                self.timeout_counts[role] += 1
                return None
            return frame
        except Exception:
            self.timeout_counts[role] += 1
            return None

    def _image_msg(self, handle: CameraHandle, frame) -> Image:
        image = np.asanyarray(frame.get_data())
        if image.ndim != 3 or image.shape[2] != 3:
            raise RuntimeError(f"{handle.role} frame has unsupported shape: {image.shape}")
        image = np.ascontiguousarray(image)

        msg = Image()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = f"{handle.role}_camera_color_frame"
        msg.height = int(image.shape[0])
        msg.width = int(image.shape[1])
        msg.encoding = handle.encoding
        msg.is_bigendian = False
        msg.step = int(image.shape[1] * image.shape[2])
        msg.data = image.tobytes()
        return msg


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--top-serial", default=TOP_SERIAL)
    parser.add_argument("--wrist-serial", default=WRIST_SERIAL)
    parser.add_argument("--top-topic", default=TOP_CAMERA_TOPIC)
    parser.add_argument("--wrist-topic", default=WRIST_CAMERA_TOPIC)
    parser.add_argument("--width", type=int, default=DEFAULT_WIDTH)
    parser.add_argument("--height", type=int, default=DEFAULT_HEIGHT)
    parser.add_argument("--fps", type=int, default=DEFAULT_FPS)
    parser.add_argument("--startup-settle-sec", type=float, default=0.35)
    parser.add_argument("--warmup-timeout-sec", type=float, default=8.0)
    parser.add_argument("--frame-timeout-ms", type=int, default=100)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    rclpy.init()
    node = None
    try:
        node = DirectCameraPublisher(args)
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.0)
            node.spin_once()
    except KeyboardInterrupt:
        return 0
    finally:
        if node is not None:
            node.close()
            node.destroy_node()
        rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
