#!/usr/bin/env python3
"""Relay dual-arm teleop JointState targets to tl_driver JointTrajectory."""

from __future__ import annotations

from dataclasses import dataclass
import time
from typing import Optional

import rclpy
from rclpy.node import Node
from sensor_msgs.msg import JointState
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint


LEFT_JOINTS = tuple(f"left_tl_robot_joint{i}" for i in range(1, 8))
RIGHT_JOINTS = tuple(f"right_tl_robot_joint{i}" for i in range(1, 8))
ALL_JOINTS = LEFT_JOINTS + RIGHT_JOINTS


@dataclass
class ArmTarget:
    positions: Optional[list[float]] = None
    updated_mono: float = 0.0


class TeleopTargetsToDriverTrajectory(Node):
    def __init__(self) -> None:
        super().__init__("teleop_targets_to_tl_driver_trajectory")

        self.declare_parameter("joint_states_topic", "/tl_driver/current_joint_states")
        self.declare_parameter("left_target_topic", "/teleop/joint_targets_left")
        self.declare_parameter("right_target_topic", "/teleop/joint_targets_right")
        self.declare_parameter("trajectory_topic", "/tl_driver/joint_trajectory")
        self.declare_parameter("point_time_from_start_sec", 0.2)
        self.declare_parameter("target_hold_sec", 0.2)
        self.declare_parameter("max_publish_hz", 0.0)

        self._point_dt = float(self.get_parameter("point_time_from_start_sec").value)
        self._target_hold_sec = float(self.get_parameter("target_hold_sec").value)
        self._max_publish_hz = float(self.get_parameter("max_publish_hz").value)
        self._min_publish_period = 0.0
        if self._max_publish_hz > 0.0:
            self._min_publish_period = 1.0 / self._max_publish_hz
        self._publish_timer = None
        self._last_publish_mono = 0.0
        self._latest_feedback: dict[str, float] = {}
        self._left = ArmTarget()
        self._right = ArmTarget()
        self._log_throttle_last_t: dict[str, float] = {}

        self._pub = self.create_publisher(
            JointTrajectory,
            self.get_parameter("trajectory_topic").value,
            10,
        )
        self._joint_states_sub = self.create_subscription(
            JointState,
            self.get_parameter("joint_states_topic").value,
            self._on_joint_states,
            10,
        )
        self._left_target_sub = self.create_subscription(
            JointState,
            self.get_parameter("left_target_topic").value,
            self._on_left_target,
            10,
        )
        self._right_target_sub = self.create_subscription(
            JointState,
            self.get_parameter("right_target_topic").value,
            self._on_right_target,
            10,
        )

        self.get_logger().info(
            "Relay /teleop/joint_targets_left|right -> /tl_driver/joint_trajectory"
        )
        if self._max_publish_hz > 0.0:
            self.get_logger().info(
                f"Rate limiting /tl_driver/joint_trajectory to <= {self._max_publish_hz:g}Hz"
            )
            self._publish_timer = self.create_timer(
                self._min_publish_period,
                lambda: self._publish_combined(active_side="timer", enforce_rate_limit=False),
            )

    def _info_throttle(self, period_sec: float, msg: str, *, key: str = "info") -> None:
        now = time.monotonic()
        last = self._log_throttle_last_t.get(key)
        if last is None or now - last >= float(period_sec):
            self._log_throttle_last_t[key] = now
            self.get_logger().info(msg)

    def _warn_throttle(self, period_sec: float, msg: str, *, key: str = "warn") -> None:
        now = time.monotonic()
        last = self._log_throttle_last_t.get(key)
        if last is None or now - last >= float(period_sec):
            self._log_throttle_last_t[key] = now
            self.get_logger().warn(msg)

    def _on_joint_states(self, msg: JointState) -> None:
        self._latest_feedback.update(
            (str(name), float(pos)) for name, pos in zip(msg.name, msg.position)
        )

    def _extract(self, msg: JointState, names: tuple[str, ...]) -> Optional[list[float]]:
        name_to_pos = {str(name): float(pos) for name, pos in zip(msg.name, msg.position)}
        missing = [name for name in names if name not in name_to_pos]
        if missing:
            self._warn_throttle(
                1.0,
                f"Ignore target with missing joints: {missing}",
                key=f"missing_target_{names[0]}",
            )
            return None
        return [name_to_pos[name] for name in names]

    def _feedback_positions(self, names: tuple[str, ...]) -> Optional[list[float]]:
        missing = [name for name in names if name not in self._latest_feedback]
        if missing:
            self._warn_throttle(
                1.0,
                f"Waiting for feedback before publishing full dual trajectory; missing: {missing}",
                key=f"missing_feedback_{names[0]}",
            )
            return None
        return [self._latest_feedback[name] for name in names]

    def _on_left_target(self, msg: JointState) -> None:
        positions = self._extract(msg, LEFT_JOINTS)
        if positions is None:
            return
        self._left.positions = positions
        self._left.updated_mono = time.monotonic()
        if self._publish_timer is None:
            self._publish_combined(active_side="left")

    def _on_right_target(self, msg: JointState) -> None:
        positions = self._extract(msg, RIGHT_JOINTS)
        if positions is None:
            return
        self._right.positions = positions
        self._right.updated_mono = time.monotonic()
        if self._publish_timer is None:
            self._publish_combined(active_side="right")

    def _publish_combined(self, *, active_side: str, enforce_rate_limit: bool = True) -> None:
        now = time.monotonic()
        if enforce_rate_limit and self._min_publish_period > 0.0 and now - self._last_publish_mono < self._min_publish_period:
            return

        left = self._left.positions
        right = self._right.positions
        if now - self._left.updated_mono > self._target_hold_sec:
            left = None
        if now - self._right.updated_mono > self._target_hold_sec:
            right = None

        if left is None:
            left = self._feedback_positions(LEFT_JOINTS)
        if right is None:
            right = self._feedback_positions(RIGHT_JOINTS)
        if left is None or right is None:
            return

        traj = JointTrajectory()
        traj.header.stamp.sec = 0
        traj.header.stamp.nanosec = 0
        traj.joint_names = list(ALL_JOINTS)

        point = JointTrajectoryPoint()
        point.positions = [float(x) for x in (left + right)]
        sec = int(self._point_dt)
        nsec = int(round((self._point_dt - sec) * 1e9))
        point.time_from_start.sec = sec
        point.time_from_start.nanosec = nsec
        traj.points = [point]

        self._pub.publish(traj)
        self._last_publish_mono = now
        self._info_throttle(
            1.0,
            f"Published /tl_driver/joint_trajectory from {active_side} target",
            key="published_trajectory",
        )
        self.get_logger().debug(f"Published combined trajectory from {active_side} target")


def main() -> None:
    rclpy.init()
    node = TeleopTargetsToDriverTrajectory()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
