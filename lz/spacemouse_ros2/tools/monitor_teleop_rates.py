#!/usr/bin/env python3
"""Monitor VR/teleop/driver topic rates in one terminal."""

from __future__ import annotations

import argparse
import math
import os
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Optional, Type

import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from sensor_msgs.msg import JointState, Joy
from std_msgs.msg import Float64MultiArray, String
from trajectory_msgs.msg import JointTrajectory


@dataclass
class TopicSpec:
    label: str
    topic: str
    msg_type: Type
    expected_hz: Optional[float]
    note: str
    sensor_qos: bool = False
    stamps: Deque[float] = field(default_factory=lambda: deque(maxlen=2000))
    total: int = 0
    last_msg_summary: str = "-"


def _fmt_hz(value: Optional[float]) -> str:
    if value is None or not math.isfinite(value):
        return "-"
    return f"{value:6.1f}"


def _summarize_msg(msg) -> str:
    if isinstance(msg, Float64MultiArray):
        data = list(msg.data)
        if len(data) >= 9:
            return f"active={data[8]:.0f} grip={data[7]:.2f}"
        if len(data) >= 7:
            return f"grip={data[6]:.2f}"
        return f"len={len(data)}"
    if isinstance(msg, JointState):
        return f"joints={len(msg.name)}"
    if isinstance(msg, JointTrajectory):
        return f"points={len(msg.points)}"
    if isinstance(msg, Joy):
        return f"axes={len(msg.axes)} buttons={len(msg.buttons)}"
    if isinstance(msg, String):
        return str(msg.data)[:18]
    return "-"


class TeleopRateMonitor(Node):
    def __init__(self, *, window_sec: float, print_period_sec: float, include_spacemouse: bool) -> None:
        super().__init__("teleop_rate_monitor")
        self._window_sec = float(window_sec)
        self._print_period_sec = float(print_period_sec)
        self._specs = self._build_specs(include_spacemouse=include_spacemouse)

        reliable_qos = QoSProfile(depth=100, reliability=ReliabilityPolicy.RELIABLE)
        for idx, spec in enumerate(self._specs):
            qos = qos_profile_sensor_data if spec.sensor_qos else reliable_qos
            self.create_subscription(
                spec.msg_type,
                spec.topic,
                self._make_callback(idx),
                qos,
            )

        self.create_timer(self._print_period_sec, self._print_table)
        self.get_logger().info(
            f"Monitoring {len(self._specs)} topics, window={self._window_sec:g}s. "
            "Ctrl-C to stop."
        )

    @staticmethod
    def _build_specs(*, include_spacemouse: bool) -> list[TopicSpec]:
        specs = [
            TopicSpec(
                "vr_pose_L",
                "/left/rollout/vr_controller_pose_raw",
                Float64MultiArray,
                100.0,
                "VR bridge -> IK, left",
                True,
            ),
            TopicSpec(
                "vr_pose_R",
                "/right/rollout/vr_controller_pose_raw",
                Float64MultiArray,
                100.0,
                "VR bridge -> IK, right",
                True,
            ),
            TopicSpec(
                "legacy_delta_L",
                "/left/rollout/cartesian_delta_action_raw",
                Float64MultiArray,
                None,
                "old delta path; should be quiet in direct-pico VR",
                True,
            ),
            TopicSpec(
                "legacy_delta_R",
                "/right/rollout/cartesian_delta_action_raw",
                Float64MultiArray,
                None,
                "old delta path; should be quiet in direct-pico VR",
                True,
            ),
            TopicSpec(
                "ik_target_L",
                "/teleop/joint_targets_left",
                JointState,
                100.0,
                "IK -> relay, left",
            ),
            TopicSpec(
                "ik_target_R",
                "/teleop/joint_targets_right",
                JointState,
                100.0,
                "IK -> relay, right",
            ),
            TopicSpec(
                "driver_input",
                "/tl_driver/joint_trajectory",
                JointTrajectory,
                100.0,
                "relay -> driver callback input",
            ),
            TopicSpec(
                "servo_send_L",
                "/tl_driver/armleft/motion_complete",
                String,
                100.0,
                "driver publishes on each servo_j send",
            ),
            TopicSpec(
                "servo_send_R",
                "/tl_driver/armright/motion_complete",
                String,
                100.0,
                "driver publishes on each servo_j send",
            ),
            TopicSpec(
                "joint_feedback",
                "/tl_driver/current_joint_states",
                JointState,
                None,
                "driver feedback/state publisher",
            ),
        ]
        if include_spacemouse:
            specs.extend(
                [
                    TopicSpec(
                        "sm_raw_L",
                        "/left/spacemouse/raw",
                        Joy,
                        50.0,
                        "SpaceMouse compare, left",
                        True,
                    ),
                    TopicSpec(
                        "sm_raw_R",
                        "/right/spacemouse/raw",
                        Joy,
                        50.0,
                        "SpaceMouse compare, right",
                        True,
                    ),
                ]
            )
        return specs

    def _make_callback(self, idx: int):
        def _callback(msg) -> None:
            now = time.monotonic()
            spec = self._specs[idx]
            spec.stamps.append(now)
            spec.total += 1
            spec.last_msg_summary = _summarize_msg(msg)

        return _callback

    def _window_hz(self, spec: TopicSpec, now: float) -> Optional[float]:
        while spec.stamps and now - spec.stamps[0] > self._window_sec:
            spec.stamps.popleft()
        if len(spec.stamps) < 2:
            return None
        elapsed = spec.stamps[-1] - spec.stamps[0]
        if elapsed <= 1.0e-9:
            return None
        return (len(spec.stamps) - 1) / elapsed

    @staticmethod
    def _age_sec(spec: TopicSpec, now: float) -> Optional[float]:
        if not spec.stamps:
            return None
        return now - spec.stamps[-1]

    def _print_table(self) -> None:
        now = time.monotonic()
        lines = []
        lines.append("\033[2J\033[H")
        lines.append(
            "Teleop topic rates. "
            "If driver_input is 100Hz but servo_send is lower/uneven, the bottleneck is inside driver/SDK."
        )
        lines.append(
            "If vr_pose is uneven but SpaceMouse is smooth, the bottleneck is VR SDK/input publishing."
        )
        lines.append("")
        lines.append(
            f"{'label':<16} {'hz':>7} {'expect':>7} {'age':>7} {'total':>8} {'last':<22} note"
        )
        lines.append("-" * 112)
        for spec in self._specs:
            hz = self._window_hz(spec, now)
            age = self._age_sec(spec, now)
            age_s = "-" if age is None else f"{age:6.2f}s"
            expect_s = "-" if spec.expected_hz is None else f"{spec.expected_hz:6.1f}"
            lines.append(
                f"{spec.label:<16} {_fmt_hz(hz):>7} {expect_s:>7} {age_s:>7} "
                f"{spec.total:8d} {spec.last_msg_summary:<22} {spec.note}"
            )
        print("\n".join(lines), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Monitor teleop and driver topic rates")
    parser.add_argument("--window-sec", type=float, default=3.0)
    parser.add_argument("--print-period-sec", type=float, default=0.5)
    parser.add_argument("--include-spacemouse", action="store_true")
    args = parser.parse_args()

    os.environ.setdefault("ROS_LOG_DIR", "/tmp/ros-log")
    rclpy.init()
    node = TeleopRateMonitor(
        window_sec=args.window_sec,
        print_period_sec=args.print_period_sec,
        include_spacemouse=args.include_spacemouse,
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
