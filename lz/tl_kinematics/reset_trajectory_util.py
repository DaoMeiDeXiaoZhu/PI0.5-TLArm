"""复位关节轨迹：从 JSON 加载目标角，100Hz 线性插值后发布至 /tl_driver/joint_trajectory。"""
from __future__ import annotations

import json
import threading
import time
import weakref
from pathlib import Path
from typing import Literal, Optional, Sequence

from builtin_interfaces.msg import Duration
from rclpy.node import Node
from rclpy.publisher import Publisher
from rclpy.qos import qos_profile_system_default
from rclpy.timer import Timer
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

DUAL_ARM_JOINT_NAMES: tuple[str, ...] = (
    "left_tl_robot_joint1",
    "left_tl_robot_joint2",
    "left_tl_robot_joint3",
    "left_tl_robot_joint4",
    "left_tl_robot_joint5",
    "left_tl_robot_joint6",
    "left_tl_robot_joint7",
    "right_tl_robot_joint1",
    "right_tl_robot_joint2",
    "right_tl_robot_joint3",
    "right_tl_robot_joint4",
    "right_tl_robot_joint5",
    "right_tl_robot_joint6",
    "right_tl_robot_joint7",
)

_active_streamer_ref: Optional[weakref.ReferenceType["DualArmResetStreamer"]] = None
_active_streamer_lock = threading.Lock()


def load_reset_pose_file(path: Path) -> tuple[list[str], list[float]]:
    """
    从 JSON 加载关节名与目标角（弧度）。

    格式::

        {
          "joint_names": ["left_tl_robot_joint1", ...],
          "positions_rad": [0.0, 0.1, ...]
        }
    """
    if not path.is_file():
        raise FileNotFoundError(str(path))
    with path.open(encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, dict):
        raise ValueError("根节点须为 JSON object")
    names = data.get("joint_names")
    pos = data.get("positions_rad")
    if not isinstance(names, list) or not isinstance(pos, list):
        raise ValueError("须包含 joint_names 与 positions_rad 两个数组")
    if len(names) != len(pos):
        raise ValueError(f"joint_names({len(names)}) 与 positions_rad({len(pos)}) 长度须一致")
    return [str(x) for x in names], [float(x) for x in pos]


def build_dual_arm_reset_targets(
    all_joint_names: Sequence[str],
    name_to_pos_rad: dict[str, float],
    moving_joint_names: Sequence[str],
    moving_goal_rad: Sequence[float],
) -> tuple[list[float], list[float]]:
    """构造 14 关节起点/终点：仅 moving 关节插值到目标，其余保持复位起点。"""
    if len(moving_joint_names) != len(moving_goal_rad):
        raise ValueError("moving_goal_rad 长度须与 moving_joint_names 一致")
    start = [float(name_to_pos_rad.get(name, 0.0)) for name in all_joint_names]
    goal = start.copy()
    move_map = {name: float(rad) for name, rad in zip(moving_joint_names, moving_goal_rad)}
    for i, name in enumerate(all_joint_names):
        if name in move_map:
            goal[i] = move_map[name]
    return start, goal


def build_reset_trajectory_point(
    joint_names: Sequence[str],
    positions_rad: Sequence[float],
    *,
    point_duration_sec: float = 0.2,
    stamp=None,
) -> JointTrajectory:
    """单点 JointTrajectory，与 tl_driver 期望格式一致（time_from_start ≈ 0.2s）。"""
    if len(joint_names) != len(positions_rad):
        raise ValueError("positions_rad 长度须与 joint_names 一致")

    traj = JointTrajectory()
    if stamp is not None:
        traj.header.stamp = stamp
    traj.joint_names = list(joint_names)

    dur = float(point_duration_sec)
    sec = int(dur)
    nsec = int(round((dur - sec) * 1e9))
    if nsec >= 1_000_000_000:
        sec += nsec // 1_000_000_000
        nsec %= 1_000_000_000

    point = JointTrajectoryPoint()
    point.positions = [float(x) for x in positions_rad]
    point.time_from_start = Duration(sec=sec, nanosec=nsec)
    traj.points = [point]
    return traj


def build_linear_reset_trajectory(
    joint_names: Sequence[str],
    name_to_pos_rad: dict[str, float],
    goal_rad: Sequence[float],
    duration_sec: float,
) -> JointTrajectory:
    """两点轨迹（旧 JTC 方式，保留兼容）。"""
    jn = list(joint_names)
    if len(jn) != len(goal_rad):
        raise ValueError("goal_rad 长度须与 joint_names 一致")
    start = [float(name_to_pos_rad.get(name, 0.0)) for name in jn]
    goal = [float(x) for x in goal_rad]

    traj = JointTrajectory()
    traj.header.stamp.sec = 0
    traj.header.stamp.nanosec = 0
    traj.joint_names = jn

    p0 = JointTrajectoryPoint()
    p0.positions = start
    p0.time_from_start = Duration(sec=0, nanosec=0)

    dur = float(duration_sec)
    sec = int(dur)
    nsec = int(round((dur - sec) * 1e9))
    if nsec >= 1_000_000_000:
        sec += nsec // 1_000_000_000
        nsec %= 1_000_000_000

    p1 = JointTrajectoryPoint()
    p1.positions = goal
    p1.time_from_start = Duration(sec=sec, nanosec=nsec)

    traj.points = [p0, p1]
    return traj


class DualArmResetStreamer:
    """100Hz 线性插值，向 /tl_driver/joint_trajectory 连续下发 14 关节单点轨迹。"""

    def __init__(
        self,
        node: Node,
        topic: str,
        *,
        joint_names: Sequence[str] = DUAL_ARM_JOINT_NAMES,
        publish_hz: float = 100.0,
        duration_sec: float = 10.0,
        point_duration_sec: float = 0.2,
    ) -> None:
        self._node = node
        self._joint_names = list(joint_names)
        self._publish_hz = float(publish_hz)
        self._duration_sec = float(duration_sec)
        self._point_duration_sec = float(point_duration_sec)
        self._pub: Publisher = node.create_publisher(
            JointTrajectory,
            topic,
            qos_profile_system_default,
        )
        self._timer: Optional[Timer] = None
        self._start_rad: list[float] = []
        self._goal_rad: list[float] = []
        self._t0_mono: float = 0.0
        self._arm_label: str = ""

    @property
    def topic(self) -> str:
        return self._pub.topic_name

    def start_arm_reset(
        self,
        arm: Literal["left", "right"],
        name_to_pos_rad: dict[str, float],
        moving_joint_names: Sequence[str],
        moving_goal_rad: Sequence[float],
    ) -> None:
        start, goal = build_dual_arm_reset_targets(
            self._joint_names,
            name_to_pos_rad,
            moving_joint_names,
            moving_goal_rad,
        )
        self._start_arm_reset_internal(arm, start, goal)

    def _start_arm_reset_internal(
        self,
        arm: str,
        start_rad: Sequence[float],
        goal_rad: Sequence[float],
    ) -> None:
        with _active_streamer_lock:
            _cancel_active_streamer()
            global _active_streamer_ref
            _active_streamer_ref = weakref.ref(self)

        self.cancel(local_only=True)
        self._arm_label = arm
        self._start_rad = [float(x) for x in start_rad]
        self._goal_rad = [float(x) for x in goal_rad]
        self._t0_mono = time.monotonic()
        period = 1.0 / self._publish_hz
        self._timer = self._node.create_timer(period, self._on_timer)
        self._publish_interpolated(min(1.0, 0.0))

    def cancel(self, *, local_only: bool = False) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._node.destroy_timer(self._timer)
            self._timer = None
        if not local_only:
            with _active_streamer_lock:
                global _active_streamer_ref
                if _active_streamer_ref is not None and _active_streamer_ref() is self:
                    _active_streamer_ref = None

    def _on_timer(self) -> None:
        elapsed = time.monotonic() - self._t0_mono
        alpha = min(1.0, elapsed / self._duration_sec)
        self._publish_interpolated(alpha)
        if alpha >= 1.0:
            self._node.get_logger().info(
                f"复位插值完成 ({self._arm_label} arm, {self._duration_sec:g}s @ "
                f"{self._publish_hz:g}Hz) -> {self.topic}"
            )
            self.cancel()

    def _publish_interpolated(self, alpha: float) -> None:
        q = [
            s + alpha * (g - s)
            for s, g in zip(self._start_rad, self._goal_rad)
        ]
        msg = build_reset_trajectory_point(
            self._joint_names,
            q,
            point_duration_sec=self._point_duration_sec,
            stamp=self._node.get_clock().now().to_msg(),
        )
        self._pub.publish(msg)


def _cancel_active_streamer() -> None:
    global _active_streamer_ref
    if _active_streamer_ref is None:
        return
    streamer = _active_streamer_ref()
    if streamer is not None:
        streamer.cancel(local_only=True)
    _active_streamer_ref = None
