#!/usr/bin/env python3
"""
双臂 SpaceMouse 逆解节点（v2）：单进程、单定时器同步发布 teleop 关节目标。

与 pico `ros_mujoco_teleop_controller._send_command()` 类似：
  - 固定频率（默认 50Hz）在同一次回调里发布
    `/teleop/joint_targets_left` 与 `/teleop/joint_targets_right`
    （再由 tl_teleop_targets_to_driver_trajectory.py 合成 `/tl_driver/joint_trajectory`）
  - 仅在该臂「激活」时发布（最近一次有效 IK 后 active_timeout 内）

订阅（沿用 v1 话题命名）：
  - /tl_driver/current_joint_states
  - /left/rollout/cartesian_delta_action_raw
  - /right/rollout/cartesian_delta_action_raw
  - /fd_robot/reset_cmd_single_left / _right
"""

from __future__ import annotations

import argparse
import math
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence

_pkg_root = Path(__file__).resolve().parent.parent
_pkg_root_s = str(_pkg_root)
while _pkg_root_s in sys.path:
    sys.path.remove(_pkg_root_s)
sys.path.insert(0, _pkg_root_s)

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray, UInt16

from tl_kinematics import (
    DualArmResetStreamer,
    RobotKinematics,
    TracIKRobotKinematics,
    load_reset_pose_file,
)


def _to_float_array(x: Sequence[float]) -> np.ndarray:
    return np.asarray(list(x), dtype=np.float64)


def _gripper_signal_matches(value: float, target: float, *, tol: float = 1e-3) -> bool:
    return abs(float(value) - float(target)) <= tol


@dataclass
class ArmSideConfig:
    side: str
    executed_action_topic: str
    vr_controller_pose_topic: str
    teleop_joint_names: Sequence[str]
    end_frame: str
    gripper_topic: str
    reset_cmd_topic: str
    reset_pose_file: str
    joint_command_topic: str
    arm_pose_topic: str
    base_frame: str = "base_link"
    cartesian_delta_xyz_unit_mm: bool = True
    delta_realign_xyz_thresh_mm: float = 1.0e-3
    delta_realign_rpy_thresh_rad: float = 1.0e-6
    gripper_threshold: float = 0.9


LEFT_ARM_CFG = ArmSideConfig(
    side="left",
    executed_action_topic="/left/rollout/cartesian_delta_action_raw",
    vr_controller_pose_topic="/left/rollout/vr_controller_pose_raw",
    teleop_joint_names=tuple(f"left_tl_robot_joint{i}" for i in range(1, 8)),
    base_frame="left_tl_robot_link0",
    end_frame="left_tl_robot_link_end",
    gripper_topic="/fd_robot/fd_gripper_left",
    reset_cmd_topic="/fd_robot/reset_cmd_single_left",
    reset_pose_file="tl_kinematics/config/reset_pose_left.json",
    joint_command_topic="/left/joint_command",
    arm_pose_topic="/fd_robot/arm_pose_single_left",
)

RIGHT_ARM_CFG = ArmSideConfig(
    side="right",
    executed_action_topic="/right/rollout/cartesian_delta_action_raw",
    vr_controller_pose_topic="/right/rollout/vr_controller_pose_raw",
    teleop_joint_names=tuple(f"right_tl_robot_joint{i}" for i in range(1, 8)),
    base_frame="right_tl_robot_link0",
    end_frame="right_tl_robot_link_end",
    gripper_topic="/fd_robot/fd_gripper_right",
    reset_cmd_topic="/fd_robot/reset_cmd_single_right",
    reset_pose_file="tl_kinematics/config/reset_pose_right.json",
    joint_command_topic="/right/joint_command",
    arm_pose_topic="/fd_robot/arm_pose_single_right",
)


class ArmIKChannel:
    """单臂 IK 通道：delta 回调里只算 IK 并缓存；不在此直接发 joint_targets。"""

    def __init__(
        self,
        node: Node,
        cfg: ArmSideConfig,
        urdf_path: Path,
        reset_streamer: DualArmResetStreamer,
        repo_root: Path,
        *,
        reset_trajectory_duration_sec: float,
    ) -> None:
        self._node = node
        self.cfg = cfg
        self._log_throttle_last_t: dict[str, float] = {}
        self._reset_streamer = reset_streamer
        self._reset_trajectory_duration_sec = reset_trajectory_duration_sec

        self._node.get_logger().info(
            f"[{cfg.side}] Loading IK from {urdf_path}, "
            f"base_frame={cfg.base_frame}, end_frame={cfg.end_frame}"
        )
        ik_solver_name = str(self._node.get_parameter("ik_solver").value).lower()
        ik_solver_cls = TracIKRobotKinematics if ik_solver_name == "tracik" else RobotKinematics
        self.ik_solver = ik_solver_cls(
            urdf_path=str(urdf_path),
            base_frame=cfg.base_frame,
            end_frame=cfg.end_frame,
        )
        self._node.get_logger().info(f"[{cfg.side}] IK solver={ik_solver_name}")

        self.robot_joint_names = list(
            getattr(
                self.ik_solver,
                "robot_joint_names",
                [self.ik_solver.model.names[jid] for jid in self.ik_solver.active_joints],
            )
        )
        self._publish_names = list(cfg.teleop_joint_names)

        self._latest_q_deg: Optional[np.ndarray] = None
        self._pose_initialized = False
        self._curr_pos: Optional[np.ndarray] = None
        self._curr_rot: Optional[Rotation] = None
        self._measured_pos: Optional[np.ndarray] = None
        self._measured_rot: Optional[Rotation] = None
        self._name_to_joint_rad: dict[str, float] = {}
        self._teleop_blocked_until: float = 0.0

        self._cached_q_rad: Optional[List[float]] = None
        self._active_until: float = 0.0
        self._vr_ref_controller_pos: Optional[np.ndarray] = None
        self._vr_ref_controller_rot: Optional[Rotation] = None
        self._vr_ref_ee_pos: Optional[np.ndarray] = None
        self._vr_ref_ee_rot: Optional[Rotation] = None
        self._vr_filtered_controller_pos: Optional[np.ndarray] = None
        self._vr_filtered_controller_rot: Optional[Rotation] = None

        self._last_gripper_out: Optional[int] = None
        self._gripper_state_publish_count: int = 0

        reset_path = Path(cfg.reset_pose_file)
        if not reset_path.is_absolute():
            reset_path = repo_root / reset_path
        try:
            self._reset_joint_names, self._reset_goal_rad = load_reset_pose_file(reset_path)
        except Exception as e:
            self._reset_joint_names = list(cfg.teleop_joint_names)
            self._reset_goal_rad = [0.0] * len(self._reset_joint_names)
            self._node.get_logger().warn(f"[{cfg.side}] 复位文件未加载 ({e}): {reset_path}")

        arm_pose_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        self._joint_cmd_pub = node.create_publisher(
            Float64MultiArray, cfg.joint_command_topic, 1
        )
        self._gripper_pub = node.create_publisher(UInt16, cfg.gripper_topic, 1)
        self._arm_pose_pub = node.create_publisher(
            Float64MultiArray, cfg.arm_pose_topic, arm_pose_qos
        )
        self._reset_sub = node.create_subscription(
            UInt16, cfg.reset_cmd_topic, self._on_reset_cmd, 1
        )
        self._delta_sub = node.create_subscription(
            Float64MultiArray,
            cfg.executed_action_topic,
            self._on_delta_action,
            qos_profile_sensor_data,
        )
        self._vr_pose_sub = node.create_subscription(
            Float64MultiArray,
            cfg.vr_controller_pose_topic,
            self._on_vr_controller_pose,
            qos_profile_sensor_data,
        )

    def _warn_throttle(self, period_ms: int, msg: str, *, key: str = "warn") -> None:
        now = time.monotonic()
        last = self._log_throttle_last_t.get(key)
        if last is None or (now - last) * 1000.0 >= float(period_ms):
            self._log_throttle_last_t[key] = now
            self._node.get_logger().warn(f"[{self.cfg.side}] {msg}")

    def _info_throttle(self, period_ms: int, msg: str, *, key: str = "info") -> None:
        now = time.monotonic()
        last = self._log_throttle_last_t.get(key)
        if last is None or (now - last) * 1000.0 >= float(period_ms):
            self._log_throttle_last_t[key] = now
            self._node.get_logger().info(msg)

    def _on_reset_cmd(self, msg: UInt16) -> None:
        if int(msg.data) == 0:
            return
        try:
            self._reset_streamer.start_arm_reset(
                self.cfg.side,
                self._name_to_joint_rad,
                self._reset_joint_names,
                self._reset_goal_rad,
            )
        except Exception as e:
            self._node.get_logger().error(f"[{self.cfg.side}] 复位失败: {e}")
            return
        self._teleop_blocked_until = time.monotonic() + self._reset_trajectory_duration_sec
        self._active_until = 0.0
        self._reset_vr_reference()
        if self._measured_pos is not None and self._measured_rot is not None:
            self._curr_pos = self._measured_pos.copy()
            self._curr_rot = Rotation.from_matrix(self._measured_rot.as_matrix())
        self._node.get_logger().info(f"[{self.cfg.side}] 复位轨迹已启动")

    def on_joint_states(self, msg: JointState) -> None:
        name_to_pos = {n: p for n, p in zip(msg.name, msg.position)}
        self._name_to_joint_rad = {str(n): float(p) for n, p in zip(msg.name, msg.position)}

        q_teleop_deg = []
        missing = []
        for jn in self._publish_names:
            if jn not in name_to_pos:
                missing.append(jn)
                q_teleop_deg.append(0.0)
            else:
                q_teleop_deg.append(float(name_to_pos[jn]) * 180.0 / math.pi)
        if missing:
            self._warn_throttle(
                2000, f"Missing joints in joint_states: {missing}", key="missing_joint_states"
            )
            return

        q_teleop_deg_arr = np.asarray(q_teleop_deg, dtype=np.float64)
        q_robot_deg = np.zeros(self.ik_solver.n_joints, dtype=np.float64)
        for i, r_name in enumerate(self.robot_joint_names):
            if r_name not in self._publish_names:
                continue
            idx_in_publish = self._publish_names.index(r_name)
            q_robot_deg[i] = q_teleop_deg_arr[idx_in_publish]
        self._latest_q_deg = q_robot_deg

        try:
            T_fk = self.ik_solver.fkine(q_robot_deg, unit="degrees")
        except Exception as e:
            self._warn_throttle(2000, f"FK failed: {e}", key="fk_failed")
            return

        pos = np.asarray(T_fk[:3, 3], dtype=np.float64)
        rot = Rotation.from_matrix(np.asarray(T_fk[:3, :3], dtype=np.float64))
        q_xyzw = rot.as_quat()

        out = Float64MultiArray()
        out.data = [
            float(pos[0]), float(pos[1]), float(pos[2]),
            float(q_xyzw[3]), float(q_xyzw[0]), float(q_xyzw[1]), float(q_xyzw[2]),
        ]
        self._arm_pose_pub.publish(out)

        self._measured_pos = pos.copy()
        self._measured_rot = Rotation.from_matrix(rot.as_matrix())
        if not self._pose_initialized:
            self._curr_pos = self._measured_pos.copy()
            self._curr_rot = Rotation.from_matrix(self._measured_rot.as_matrix())
            self._pose_initialized = True
            self._node.get_logger().info(
                f"[{self.cfg.side}] arm_pose initialized pos(m)={self._curr_pos.tolist()}"
            )

    def _realign_pose_from_measurement(self) -> None:
        if not self._pose_initialized:
            return
        if self._measured_pos is None or self._measured_rot is None:
            return
        self._curr_pos = self._measured_pos.copy()
        self._curr_rot = Rotation.from_matrix(self._measured_rot.as_matrix())

    def _reset_vr_reference(self) -> None:
        self._vr_ref_controller_pos = None
        self._vr_ref_controller_rot = None
        self._vr_ref_ee_pos = None
        self._vr_ref_ee_rot = None
        self._vr_filtered_controller_pos = None
        self._vr_filtered_controller_rot = None

    def _filter_vr_controller_pose(
        self,
        controller_pos: np.ndarray,
        controller_rot: Rotation,
    ) -> tuple[np.ndarray, Rotation]:
        alpha = float(self._node.get_parameter("vr_pose_lowpass_alpha").value)
        alpha = max(0.0, min(1.0, alpha))
        if (
            alpha >= 1.0
            or self._vr_filtered_controller_pos is None
            or self._vr_filtered_controller_rot is None
        ):
            self._vr_filtered_controller_pos = controller_pos.copy()
            self._vr_filtered_controller_rot = Rotation.from_matrix(controller_rot.as_matrix())
            return controller_pos, controller_rot

        filtered_pos = (
            (1.0 - alpha) * self._vr_filtered_controller_pos
            + alpha * controller_pos
        )
        delta_rotvec = (
            controller_rot * self._vr_filtered_controller_rot.inv()
        ).as_rotvec()
        filtered_rot = Rotation.from_rotvec(delta_rotvec * alpha) * self._vr_filtered_controller_rot

        self._vr_filtered_controller_pos = filtered_pos.copy()
        self._vr_filtered_controller_rot = Rotation.from_matrix(filtered_rot.as_matrix())
        return filtered_pos, filtered_rot

    def _publish_gripper_from_signal(self, grip_signal: float) -> None:
        v_in = float(grip_signal)
        # Absolute EEF replay may publish a recorded continuous opening on the
        # dedicated Pika target topic.  A negative signal is an explicit
        # opt-out for this binary 0=open/1=close path; existing VR/replay
        # values remain non-negative and are therefore unchanged.
        if v_in < 0.0:
            return
        if _gripper_signal_matches(v_in, 0.0) or _gripper_signal_matches(v_in, 1.0):
            v01 = 1 if int(round(v_in)) != 0 else 0
        else:
            v01 = 1 if v_in > float(self.cfg.gripper_threshold) else 0

        if self._last_gripper_out is None or self._last_gripper_out != int(v01):
            self._gripper_state_publish_count = 0
        if self._gripper_state_publish_count >= 3:
            self._last_gripper_out = int(v01)
            return
        self._gripper_state_publish_count += 1
        self._last_gripper_out = int(v01)
        self._gripper_pub.publish(UInt16(data=int(v01)))

    def _clear_active_target(self) -> None:
        self._cached_q_rad = None
        self._active_until = 0.0

    @staticmethod
    def _angle_diff_deg(a: np.ndarray, b: np.ndarray) -> np.ndarray:
        return (np.asarray(a, dtype=np.float64) - np.asarray(b, dtype=np.float64) + 180.0) % 360.0 - 180.0

    def _ik_joint_step_is_safe(self, q_solve_deg: np.ndarray, q_ref_deg: np.ndarray) -> bool:
        max_step_deg = float(self._node.get_parameter("ik_max_joint_step_deg").value)
        if max_step_deg <= 0.0:
            return True
        diff = self._angle_diff_deg(q_solve_deg, q_ref_deg)
        max_abs = float(np.max(np.abs(diff)))
        if max_abs <= max_step_deg:
            return True
        joint_idx = int(np.argmax(np.abs(diff))) + 1
        self._warn_throttle(
            1000,
            f"IK solution rejected: joint jump J{joint_idx}={max_abs:.2f}deg > {max_step_deg:.2f}deg",
            key="ik_joint_jump_rejected",
        )
        return False

    def _rotation_delta(self, delta_rot: np.ndarray, step_scale: float) -> Rotation:
        mode = str(self._node.get_parameter("rotation_delta_mode").value)
        scaled = delta_rot * float(step_scale)
        if mode == "rotvec":
            return Rotation.from_rotvec(scaled)
        if mode != "euler_xyz":
            self._warn_throttle(
                2000,
                f"Unknown rotation_delta_mode={mode!r}; using euler_xyz",
                key="bad_rotation_delta_mode",
            )
        return Rotation.from_euler("xyz", scaled, degrees=False)

    def _set_vr_reference(self, controller_pos: np.ndarray, controller_rot: Rotation) -> bool:
        if self._measured_pos is None or self._measured_rot is None:
            self._warn_throttle(
                1000,
                "VR active but measured end-effector pose is not ready",
                key="vr_missing_measured_pose",
            )
            return False
        self._vr_ref_controller_pos = controller_pos.copy()
        self._vr_ref_controller_rot = Rotation.from_matrix(controller_rot.as_matrix())
        self._vr_ref_ee_pos = self._measured_pos.copy()
        self._vr_ref_ee_rot = Rotation.from_matrix(self._measured_rot.as_matrix())
        self._curr_pos = self._vr_ref_ee_pos.copy()
        self._curr_rot = Rotation.from_matrix(self._vr_ref_ee_rot.as_matrix())
        self._node.get_logger().info(
            f"[{self.cfg.side}] VR reference set: ee_pos(m)={self._vr_ref_ee_pos.tolist()}"
        )
        return True

    def _apply_vr_controller_pose(self, data: Sequence[float]) -> None:
        arr = _to_float_array(data)
        if arr.shape[0] < 9:
            self._warn_throttle(
                2000,
                f"{self.cfg.vr_controller_pose_topic} too short, expected >=9",
                key="vr_pose_too_short",
            )
            return

        grip_sig = float(arr[7])
        active = bool(float(arr[8]) > 0.5)
        self._publish_gripper_from_signal(grip_sig)

        if not active:
            self._reset_vr_reference()
            self._realign_pose_from_measurement()
            return

        if time.monotonic() < self._teleop_blocked_until:
            return

        controller_pos = np.asarray(arr[:3], dtype=np.float64)
        quat = np.asarray(arr[3:7], dtype=np.float64)
        quat_norm = float(np.linalg.norm(quat))
        if quat_norm <= 1.0e-9 or not bool(np.all(np.isfinite(quat))):
            self._warn_throttle(
                1000,
                f"Invalid VR controller quaternion: {quat.tolist()}",
                key="vr_bad_quat",
            )
            self._reset_vr_reference()
            return
        controller_rot = Rotation.from_quat(quat / quat_norm)

        controller_pos, controller_rot = self._filter_vr_controller_pose(
            controller_pos,
            controller_rot,
        )

        if (
            self._vr_ref_controller_pos is None
            or self._vr_ref_controller_rot is None
            or self._vr_ref_ee_pos is None
            or self._vr_ref_ee_rot is None
        ):
            self._set_vr_reference(controller_pos, controller_rot)
            return

        translation_scale = float(self._node.get_parameter("vr_translation_scale").value)
        rotation_scale = float(self._node.get_parameter("vr_rotation_scale").value)
        delta_pos = (controller_pos - self._vr_ref_controller_pos) * translation_scale
        delta_rotvec = (
            controller_rot * self._vr_ref_controller_rot.inv()
        ).as_rotvec() * rotation_scale

        target_pos = self._vr_ref_ee_pos + delta_pos
        target_rot = Rotation.from_rotvec(delta_rotvec) * self._vr_ref_ee_rot

        if self._curr_pos is None or self._curr_rot is None:
            self._curr_pos = self._vr_ref_ee_pos.copy()
            self._curr_rot = Rotation.from_matrix(self._vr_ref_ee_rot.as_matrix())

        step_pos_m = target_pos - self._curr_pos
        step_rotvec = (target_rot * self._curr_rot.inv()).as_rotvec()
        step = [
            float(step_pos_m[0] * 1000.0),
            float(step_pos_m[1] * 1000.0),
            float(step_pos_m[2] * 1000.0),
            float(step_rotvec[0]),
            float(step_rotvec[1]),
            float(step_rotvec[2]),
        ]
        ok = self.apply_delta_action(
            step,
            log_failures=False,
            active_timeout_sec=self._node.get_parameter("active_timeout_sec").value,
        )
        if ok is None:
            self._warn_throttle(
                1000,
                "VR target IK failed or missing state; "
                f"target_pos_m={target_pos.tolist()}, step={step}",
                key="vr_target_failed",
            )

    def apply_delta_action(
        self,
        delta: Sequence[float],
        *,
        log_failures: bool = True,
        active_timeout_sec: float = 1.0,
    ) -> Optional[List[float]]:
        data_full = _to_float_array(delta)
        grip_sig: Optional[float] = float(data_full[6]) if data_full.shape[0] >= 7 else None
        data = data_full[:6] if data_full.shape[0] > 6 else data_full

        if data.shape[0] < 6:
            if log_failures:
                self._node.get_logger().warn(
                    f"[{self.cfg.side}] apply_delta_action: delta length must be >= 6"
                )
            if grip_sig is not None:
                self._publish_gripper_from_signal(grip_sig)
            return None

        if time.monotonic() < self._teleop_blocked_until:
            if grip_sig is not None:
                self._publish_gripper_from_signal(grip_sig)
            self._clear_active_target()
            return None

        if self._latest_q_deg is None or self._curr_pos is None or self._curr_rot is None:
            if grip_sig is not None:
                self._publish_gripper_from_signal(grip_sig)
            self._clear_active_target()
            return None

        delta_pos = np.asarray(data[:3], dtype=np.float64)
        if self.cfg.cartesian_delta_xyz_unit_mm:
            delta_pos = delta_pos * 1.0e-3
        delta_rpy = np.asarray(data[3:6], dtype=np.float64)

        q_solve = None
        pos_new = None
        R_new = None
        used_scale = 0.0
        # Near workspace or joint-limit boundaries, a full SpaceMouse increment can
        # be unsolvable while a smaller step in the same direction is still useful.
        for step_scale in (1.0, 0.5, 0.25, 0.1):
            candidate_pos = self._curr_pos + delta_pos * step_scale
            R_delta = self._rotation_delta(delta_rpy, step_scale)
            candidate_rot = R_delta * self._curr_rot

            T_desire = np.eye(4, dtype=np.float64)
            T_desire[:3, :3] = candidate_rot.as_matrix()
            T_desire[:3, 3] = candidate_pos

            q_solve = self.ik_solver.ikine(T_desire, self._latest_q_deg)
            if q_solve is not None:
                q_solve_arr = np.asarray(q_solve, dtype=np.float64)
                if not self._ik_joint_step_is_safe(q_solve_arr, self._latest_q_deg):
                    q_solve = None
                    continue
                pos_new = candidate_pos
                R_new = candidate_rot
                used_scale = step_scale
                break
        if q_solve is None:
            if grip_sig is not None:
                self._publish_gripper_from_signal(grip_sig)
            if log_failures:
                self._warn_throttle(
                    1000,
                    "IK failed; "
                    f"pos={self._curr_pos.tolist()}, "
                    f"delta_xyz_m={delta_pos.tolist()}, "
                    f"delta_rpy_rad={delta_rpy.tolist()}",
                    key="ik_failed_detail",
                )
            self._clear_active_target()
            return None

        q_solve = np.asarray(q_solve, dtype=np.float64)
        q_publish_deg = np.zeros(len(self._publish_names), dtype=np.float64)
        for i, r_name in enumerate(self.robot_joint_names):
            if r_name not in self._publish_names:
                continue
            publish_idx = self._publish_names.index(r_name)
            q_publish_deg[publish_idx] = q_solve[i]

        q_publish_rad = (q_publish_deg * math.pi / 180.0).tolist()
        if grip_sig is not None:
            self._publish_gripper_from_signal(grip_sig)

        if used_scale < 1.0:
            self._warn_throttle(
                1000,
                f"IK accepted reduced delta scale={used_scale:g}",
                key="ik_reduced_delta",
            )
        self._curr_pos = pos_new
        self._curr_rot = R_new
        self._cached_q_rad = q_publish_rad
        self._active_until = time.monotonic() + float(active_timeout_sec)
        self._info_throttle(
            1000,
            f"[{self.cfg.side}] IK accepted delta={data_full.tolist()}",
            key="ik_accepted_delta",
        )
        return q_publish_rad

    def _on_delta_action(self, msg: Float64MultiArray) -> None:
        data = _to_float_array(msg.data)
        if data.shape[0] < 6:
            self._warn_throttle(
                2000,
                f"{self.cfg.executed_action_topic} too short, expected >=6",
                key="delta_too_short",
            )
            return

        grip_sig: Optional[float] = float(data[6]) if data.shape[0] >= 7 else None

        delta_xyz_mm = np.asarray(data[:3], dtype=np.float64)
        delta_rpy = np.asarray(data[3:6], dtype=np.float64)
        if self.cfg.cartesian_delta_xyz_unit_mm:
            thr_mm = float(self.cfg.delta_realign_xyz_thresh_mm)
            thr_rpy = float(self.cfg.delta_realign_rpy_thresh_rad)
            if bool(np.all(np.abs(delta_xyz_mm) < thr_mm)) and bool(np.all(np.abs(delta_rpy) < thr_rpy)):
                if grip_sig is not None:
                    self._publish_gripper_from_signal(grip_sig)
                self._realign_pose_from_measurement()
                return

        ok = self.apply_delta_action(
            data,
            log_failures=False,
            active_timeout_sec=self._node.get_parameter("active_timeout_sec").value,
        )
        if ok is None and time.monotonic() >= self._teleop_blocked_until:
            self._warn_throttle(
                1000,
                "IK failed or missing state; "
                f"latest_q_ready={self._latest_q_deg is not None}, "
                f"pose_ready={self._curr_pos is not None and self._curr_rot is not None}, "
                f"delta={data.tolist()}",
                key="ik_failed_or_missing",
            )

    def _on_vr_controller_pose(self, msg: Float64MultiArray) -> None:
        self._apply_vr_controller_pose(msg.data)

    def is_active(self) -> bool:
        return (
            self._cached_q_rad is not None
            and time.monotonic() < self._active_until
        )

    def build_joint_state_msg(self, stamp) -> JointState:
        js = JointState()
        js.header.stamp = stamp
        js.name = list(self._publish_names)
        js.position = list(self._cached_q_rad or [])
        js.velocity = []
        js.effort = []
        return js

    def publish_joint_command(self) -> None:
        if self._cached_q_rad is None:
            return
        cmd = Float64MultiArray()
        cmd.data = list(self._cached_q_rad)
        self._joint_cmd_pub.publish(cmd)


@dataclass
class DualNodeConfig:
    ik_solver: str = "tracik"
    joint_states_topic: str = "/tl_driver/current_joint_states"
    joint_targets_left_topic: str = "/teleop/joint_targets_left"
    joint_targets_right_topic: str = "/teleop/joint_targets_right"
    publish_hz: float = 50.0
    active_timeout_sec: float = 1.0
    rotation_delta_mode: str = "euler_xyz"
    vr_translation_scale: float = 1.0
    vr_rotation_scale: float = 0.5
    vr_pose_lowpass_alpha: float = 0.25
    ik_max_joint_step_deg: float = 10.0
    reset_joint_traj_topic: str = "/tl_driver/joint_trajectory"
    reset_trajectory_duration_sec: float = 10.0
    reset_publish_hz: float = 100.0
    reset_point_time_from_start_sec: float = 0.2


class DualArmSpaceMouseIKNode(Node):
    """单节点双臂 IK + 同步发布 teleop joint_targets（与 pico 发布模式一致）。"""

    def __init__(self, cfg: DualNodeConfig) -> None:
        super().__init__("spacemouse_dual_arm_ik")
        self.cfg = cfg

        self.declare_parameter("publish_hz", cfg.publish_hz)
        self.declare_parameter("ik_solver", cfg.ik_solver)
        self.declare_parameter("active_timeout_sec", cfg.active_timeout_sec)
        self.declare_parameter("rotation_delta_mode", cfg.rotation_delta_mode)
        self.declare_parameter("vr_translation_scale", cfg.vr_translation_scale)
        self.declare_parameter("vr_rotation_scale", cfg.vr_rotation_scale)
        self.declare_parameter("vr_pose_lowpass_alpha", cfg.vr_pose_lowpass_alpha)
        self.declare_parameter("ik_max_joint_step_deg", cfg.ik_max_joint_step_deg)

        repo_root = Path(__file__).resolve().parents[2]
        urdf_path = Path(
            os.environ.get(
                "TLIBOT_TELEOP_URDF",
                str(repo_root / "tl_robot_description" / "urdf" / "dual_tcb705.urdf"),
            )
        )
        if not urdf_path.is_file():
            raise FileNotFoundError(f"URDF not found: {urdf_path}")

        self._reset_streamer = DualArmResetStreamer(
            self,
            cfg.reset_joint_traj_topic,
            publish_hz=cfg.reset_publish_hz,
            duration_sec=cfg.reset_trajectory_duration_sec,
            point_duration_sec=cfg.reset_point_time_from_start_sec,
        )

        self._left = ArmIKChannel(
            self, LEFT_ARM_CFG, urdf_path, self._reset_streamer, repo_root,
            reset_trajectory_duration_sec=cfg.reset_trajectory_duration_sec,
        )
        self._right = ArmIKChannel(
            self, RIGHT_ARM_CFG, urdf_path, self._reset_streamer, repo_root,
            reset_trajectory_duration_sec=cfg.reset_trajectory_duration_sec,
        )

        self._pub_left = self.create_publisher(
            JointState, cfg.joint_targets_left_topic, 1
        )
        self._pub_right = self.create_publisher(
            JointState, cfg.joint_targets_right_topic, 1
        )

        self._joint_states_sub = self.create_subscription(
            JointState, cfg.joint_states_topic, self._on_joint_states, 1
        )

        publish_hz = float(self.get_parameter("publish_hz").value)
        self._publish_timer = self.create_timer(1.0 / publish_hz, self._publish_teleop_joint_targets)

        self.get_logger().info(
            f"Dual-arm IK node started @ {publish_hz:g}Hz unified publish"
        )
        self.get_logger().info(
            f"  joint_states: {cfg.joint_states_topic}"
        )
        self.get_logger().info(
            f"  publish: {cfg.joint_targets_left_topic}, {cfg.joint_targets_right_topic}"
        )
        self.get_logger().info(
            f"  active_timeout_sec={self.get_parameter('active_timeout_sec').value}"
        )
        self.get_logger().info(
            f"  ik_solver={self.get_parameter('ik_solver').value}"
        )
        self.get_logger().info(
            f"  rotation_delta_mode={self.get_parameter('rotation_delta_mode').value}"
        )
        self.get_logger().info(
            "  VR direct-pico mode: "
            f"translation_scale={self.get_parameter('vr_translation_scale').value}, "
            f"rotation_scale={self.get_parameter('vr_rotation_scale').value}"
        )
        self.get_logger().info(
            f"  vr_pose_lowpass_alpha={self.get_parameter('vr_pose_lowpass_alpha').value}"
        )
        self.get_logger().info(
            f"  ik_max_joint_step_deg={self.get_parameter('ik_max_joint_step_deg').value}"
        )

    def _on_joint_states(self, msg: JointState) -> None:
        self._left.on_joint_states(msg)
        self._right.on_joint_states(msg)

    def _publish_teleop_joint_targets(self) -> None:
        """同一次定时器回调内发布左右 teleop 目标（对齐 pico _send_command 模式）。"""
        stamp = self.get_clock().now().to_msg()

        if self._left.is_active():
            self._pub_left.publish(self._left.build_joint_state_msg(stamp))
            self._left.publish_joint_command()

        if self._right.is_active():
            self._pub_right.publish(self._right.build_joint_state_msg(stamp))
            self._right.publish_joint_command()


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "双臂 SpaceMouse IK（v2）：单线程同步发布 "
            "/teleop/joint_targets_left|right"
        )
    )
    parser.add_argument(
        "--publish-hz",
        type=float,
        default=50.0,
        help="teleop joint_targets 统一发布频率 (Hz)",
    )
    parser.add_argument(
        "--ik-solver",
        choices=("tracik", "pinocchio"),
        default="tracik",
        help="IK 求解器：tracik 使用 tracikpy，pinocchio 使用旧的雅可比迭代法",
    )
    parser.add_argument(
        "--active-timeout-sec",
        type=float,
        default=1.0,
        help="有效 IK 后持续发布的超时 (秒)，对齐 tl_hardware AUTO 模式",
    )
    parser.add_argument(
        "--rotation-delta-mode",
        choices=("euler_xyz", "rotvec"),
        default="euler_xyz",
        help="输入 delta[3:6] 的旋转表达；SpaceMouse 用 euler_xyz，VR 用 rotvec",
    )
    parser.add_argument(
        "--vr-translation-scale",
        type=float,
        default=1.0,
        help="VR 手柄相对参考位移到机械臂末端目标位移的比例",
    )
    parser.add_argument(
        "--vr-rotation-scale",
        type=float,
        default=0.5,
        help="VR 手柄相对参考旋转到机械臂末端目标旋转的比例",
    )
    parser.add_argument(
        "--vr-pose-lowpass-alpha",
        type=float,
        default=0.25,
        help="VR pose 一阶低通系数；越小越平滑但延迟越大，1.0 表示不滤波",
    )
    parser.add_argument(
        "--ik-max-joint-step-deg",
        type=float,
        default=10.0,
        help="单次 IK 结果允许的最大关节跳变角度；<=0 表示关闭保护",
    )
    args = parser.parse_args()

    rclpy.init()
    cfg = DualNodeConfig(
        ik_solver=args.ik_solver,
        publish_hz=args.publish_hz,
        active_timeout_sec=args.active_timeout_sec,
        rotation_delta_mode=args.rotation_delta_mode,
        vr_translation_scale=args.vr_translation_scale,
        vr_rotation_scale=args.vr_rotation_scale,
        vr_pose_lowpass_alpha=args.vr_pose_lowpass_alpha,
        ik_max_joint_step_deg=args.ik_max_joint_step_deg,
    )
    node = DualArmSpaceMouseIKNode(cfg)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        try:
            node.destroy_node()
        except Exception:
            pass
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
