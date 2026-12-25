#!/usr/bin/env python3
"""
Subscribe:
  - /joint_states (sensor_msgs/JointState)
  - /fd_robot/arm_pose_right (std_msgs/Float64MultiArray, len>=7)
    **第一帧**初始化内部位姿；之后持续缓存最新测量；**默认同周期（1s）**用最新测量校正 _curr_pos/_curr_rot，抑制积分漂移。
  - /rollout/cartesian_delta_action_raw (std_msgs/Float64MultiArray, len>=7)
    与 `rollout_real_robot_cartesian_delta_only.py` 一致：6 维笛卡尔增量 + 第 7 维 gripper_cmd。
    示例（单条消息）: [2.27103, 3.574, 0.04368, -0.00012, -0.00053, 0.00256, -0.02367]

Compute:
  - Use tl_kinematics.RobotKinematics (URDF: tl_kinematics/urdf/cahnghong.urdf)
  - Use arm_pose_right first frame as initial pose, then accumulate delta[0:6] to an internal pose (SE3)
  - Solve IK with q_initial from joint_states

Publish:
  - /joint_command (std_msgs/Float64MultiArray, radians) [可选兼容]
  - /teleop/joint_targets_right (sensor_msgs/JointState, position 为弧度，与 teleop_joint_names 顺序一致)
  - 夹爪：第 7 维按阈值二值化（默认 0.8）：>thr 发 plus_one，否则发 minus_one（Float32）

Pose assumptions:
  - /fd_robot/arm_pose_right = [x, y, z, qx, qy, qz, qw] (unit: meters, quaternion in xyzw order)
  - /rollout/cartesian_delta_action_raw = [dx, dy, dz, drx, dry, drz, gripper_cmd]；
    **dx,dy,dz 单位为毫米 (mm)**，在节点内换算为米后与 arm_pose(米) 相加；drx,dry,drz 为绕固定轴欧拉 xyz（弧度）。
    姿态合成：p_new = p + d_xyz_m，R_new = R_delta * R_current（pre-multiply）
  - gripper_cmd：按阈值二值化后映射到 movetgt Float32（见 NodeConfig）

Internal test (可不依赖 delta 话题):
  - `DeltaActionToJointsIKNode.apply_delta_action(delta, publish=...)` after joint_states + arm_pose are received
  - `run_test_delta_once(delta)`；`run_internal_test_once()` 使用 `INTERNAL_TEST_DELTA`
  - `python .../tl_delta_action_to_joints_ik_node.py --test`
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass
from pathlib import Path
import argparse
import time
from typing import Dict, List, Optional, Sequence

# 直接 `python3 tl_kinematics/tl_...py` 时，脚本目录里的 tl_kinematics.py 会抢占包名；
# 须把项目根（含 pyproject.toml 的 tl_kinematics/）置于 sys.path 最前。
_pkg_root = Path(__file__).resolve().parent.parent
_pkg_root_s = str(_pkg_root)
while _pkg_root_s in sys.path:
    sys.path.remove(_pkg_root_s)
sys.path.insert(0, _pkg_root_s)

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, qos_profile_sensor_data
from scipy.spatial.transform import Rotation
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray, UInt16

from tl_kinematics import (
    RobotKinematics,
    DualArmResetStreamer,
    load_reset_pose_file,
)

# ---------------------------------------------------------------------------
# 内部单次测试：与 /rollout/cartesian_delta_action_raw 一致 — (dx,dy,dz) 单位 mm，(drx,dry,drz) 弧度。
# ---------------------------------------------------------------------------
INTERNAL_TEST_DELTA: Sequence[float] = (
    10.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
)


@dataclass
class NodeConfig:
    joint_states_topic: str = "/tl_driver/current_joint_states"
    joint_command_topic: str = "/right/joint_command"
    # 逆解关节目标：JointState，关节名与 teleop_joint_names 一致，position 为弧度
    joint_targets_topic: str = "/teleop/joint_targets_right"
    arm_pose_topic: str = "/fd_robot/arm_pose_single_right"
    executed_action_topic: str = "/right/rollout/cartesian_delta_action_raw"
    # delta 前 3 维为毫米时 True（默认），合成位姿前乘 1e-3 转为米；若为米则置 False
    cartesian_delta_xyz_unit_mm: bool = True
    # 第 7 维 gripper_cmd：直接发布 UInt16(0/1)
    gripper_topic: str = "/fd_robot/fd_gripper_single_right"
    gripper_threshold: float = 0.9

    # Joint order used by robot controller topic /joint_command
    teleop_joint_names: Sequence[str] = (
        "right_tl_robot_joint1",
        "right_tl_robot_joint2",
        "right_tl_robot_joint3",
        "right_tl_robot_joint4",
        "right_tl_robot_joint5",
        "right_tl_robot_joint6",
        "right_tl_robot_joint7",
    )

    # RobotKinematics frames
    base_frame: str = "body_link"
    end_frame: str = "right_tl_robot_link7"

    # Quaternion order in arm_pose_right: [qx,qy,qz,qw]
    quat_xyzw: bool = True

    # 当接收到 /rollout/cartesian_delta_action_raw 时，若 xyz 三维（此处单位为 mm）同时小于该阈值，
    # 则将内部积分位姿重置为最新测量（本节点从 joint_states 做 FK 得到的 _measured_*），减轻漂移。
    delta_realign_xyz_thresh_mm: float = 1.0e-3

    # 复位：订阅 UInt16（非 0 触发）→ 100Hz 插值发布 14 关节 JointTrajectory 至 tl_driver
    reset_cmd_topic: str = "/fd_robot/reset_cmd_single_right"
    reset_joint_traj_topic: str = "/tl_driver/joint_trajectory"
    reset_trajectory_duration_sec: float = 10.0
    reset_publish_hz: float = 50.0
    reset_point_time_from_start_sec: float = 0.2
    reset_pose_file: str = "tl_kinematics/config/reset_pose_right.json"


def _to_float_array(x: Sequence[float]) -> np.ndarray:
    return np.asarray(list(x), dtype=np.float64)


def _gripper_signal_matches(value: float, target: float, *, tol: float = 1e-3) -> bool:
    return abs(float(value) - float(target)) <= tol


def _parse_arm_pose_float64(msg_data: Sequence[float]) -> tuple[np.ndarray, Rotation] | None:
    """解析 [x,y,z,w,x,y,z]（米，四元数 wxyz），与 seven_dof_arm_ros2_sync_dual 的 pose7 约定一致。"""
    data = _to_float_array(msg_data)
    if data.shape[0] < 7:
        return None
    pos = np.asarray(data[:3], dtype=np.float64)
    qw, qx, qy, qz = (float(data[3]), float(data[4]), float(data[5]), float(data[6]))
    q_xyzw = np.array([qx, qy, qz, qw], dtype=np.float64)
    rot = Rotation.from_quat(q_xyzw)
    return pos, rot


class DeltaActionToJointsIKNode(Node):
    def __init__(self, cfg: NodeConfig):
        super().__init__("delta_action_to_joints_ik")
        self.cfg = cfg
        self._log_throttle_last_t: dict[str, float] = {}
        self._last_logged_pos_m: dict[str, np.ndarray] = {}
        self._last_info_log_mono: dict[str, float] = {}

        repo_root = Path(__file__).resolve().parents[2]  # spacemouse_ros2_comp/
        urdf_path = repo_root / "tl_robot_description" / "urdf" / "w2_fh04.urdf"
        if not urdf_path.is_file():
            raise FileNotFoundError(f"URDF not found: {urdf_path}")

        self.get_logger().info(f"Loading IK model from URDF: {urdf_path}")
        self.ik_solver = RobotKinematics(
            urdf_path=str(urdf_path),
            base_frame=cfg.base_frame,
            end_frame=cfg.end_frame,
        )

        # Map: teleop joint name -> IK joint index (in RobotKinematics active joint order)
        robot_joint_names = [self.ik_solver.model.names[jid] for jid in self.ik_solver.active_joints]
        self.robot_joint_names = robot_joint_names

        teleop_to_robot_idx: Dict[str, int] = {}
        for r_i, r_name in enumerate(robot_joint_names):
            teleop_to_robot_idx[r_name] = r_i
        self._teleop_to_robot_idx = teleop_to_robot_idx

        # Precompute publish ordering from teleop_joint_names
        self._publish_names = list(cfg.teleop_joint_names)

        self._latest_q_deg: Optional[np.ndarray] = None  # in RobotKinematics active order
        self._latest_teleop_q_deg: Optional[np.ndarray] = None  # in teleop publish order

        # arm_pose：由 joint_states 做 FK 自行解算并发布到 cfg.arm_pose_topic；
        # 第一帧 FK 初始化 _curr_*；后续持续刷新 _measured_*；可选定时把测量写回 _curr_* 重对齐
        self._pose_initialized: bool = False
        self._init_pos: Optional[np.ndarray] = None  # (3,) meters
        self._init_rot: Optional[Rotation] = None
        self._curr_pos: Optional[np.ndarray] = None  # (3,) meters
        self._curr_rot: Optional[Rotation] = None
        self._measured_pos: Optional[np.ndarray] = None
        self._measured_rot: Optional[Rotation] = None

        self._latest_delta: Optional[np.ndarray] = None  # (6,)
        self._last_gripper_out: Optional[int] = None  # 0/1
        self._gripper_state_publish_count: int = 0
        self._name_to_joint_rad: dict[str, float] = {}
        self._teleop_blocked_until: float = 0.0

        reset_path = Path(cfg.reset_pose_file)
        if not reset_path.is_absolute():
            reset_path = repo_root / reset_path
        try:
            self._reset_joint_names, self._reset_goal_rad = load_reset_pose_file(reset_path)
            self.get_logger().info(
                f"复位目标已加载: {reset_path} ({len(self._reset_joint_names)} joints)"
            )
        except Exception as e:
            self._reset_joint_names = list(cfg.teleop_joint_names)
            self._reset_goal_rad = [0.0] * len(self._reset_joint_names)
            self.get_logger().warn(
                f"复位文件未加载 ({e})，使用 teleop_joint_names 全 0 目标: {reset_path}"
            )

        self._reset_streamer = DualArmResetStreamer(
            self,
            cfg.reset_joint_traj_topic,
            publish_hz=cfg.reset_publish_hz,
            duration_sec=cfg.reset_trajectory_duration_sec,
            point_duration_sec=cfg.reset_point_time_from_start_sec,
        )
        self.create_subscription(
            UInt16,
            cfg.reset_cmd_topic,
            self._on_reset_cmd,
            1,
        )

        self._joint_cmd_pub = self.create_publisher(
            Float64MultiArray, cfg.joint_command_topic, 1
        )
        self._joint_targets_pub = self.create_publisher(
            JointState, cfg.joint_targets_topic, 1
        )
        self._gripper_pub = self.create_publisher(UInt16, cfg.gripper_topic, 1)
        # Recorder (seven_dof_arm_ros2_sync_dual) typically subscribes with default RELIABLE QoS.
        # Publish arm_pose with RELIABLE to avoid QoS incompatibility.
        arm_pose_qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        self._arm_pose_pub = self.create_publisher(Float64MultiArray, cfg.arm_pose_topic, arm_pose_qos)

        # NOTE: robot state topics often use sensor-data QoS (best_effort).
        self.create_subscription(
            JointState,
            cfg.joint_states_topic,
            self._on_joint_states,
            1,
        )
        self.create_subscription(
            Float64MultiArray,
            cfg.executed_action_topic,
            self._on_delta_action,
            qos_profile_sensor_data,
        )

        self.get_logger().info(
            f"Subscribed cartesian delta: {cfg.executed_action_topic} "
            f"(dx,dy,dz unit={'mm' if cfg.cartesian_delta_xyz_unit_mm else 'm'}; dr* rad; + gripper)"
        )
        self.get_logger().info(
            f"Publishing IK joint targets: {cfg.joint_targets_topic} (JointState), "
            f"and {cfg.joint_command_topic} (Float64MultiArray); "
            f"gripper (UInt16 0/1): {cfg.gripper_topic} (thr={cfg.gripper_threshold})"
        )
        self.get_logger().info(
            f"Publishing FK arm_pose from {cfg.joint_states_topic} -> {cfg.arm_pose_topic} "
            f"(Float64MultiArray: [x,y,z,qw,qx,qy,qz], meters, quat wxyz; QoS=RELIABLE)"
        )
        self.get_logger().info(
            f"复位: {cfg.reset_cmd_topic} -> {cfg.reset_joint_traj_topic} "
            f"({cfg.reset_trajectory_duration_sec:g}s @ {cfg.reset_publish_hz:g}Hz, "
            f"14 joints, point t={cfg.reset_point_time_from_start_sec:g}s)"
        )
        self.get_logger().info("Node initialized and waiting for topics...")

    def _warn_throttle(self, period_ms: int, msg: str, *, key: str = "warn") -> None:
        now = time.monotonic()
        last = self._log_throttle_last_t.get(key, None)
        if last is None or (now - last) * 1000.0 >= float(period_ms):
            self._log_throttle_last_t[key] = now
            self.get_logger().warn(msg)

    def _info_pose_if_changed(
        self,
        key: str,
        pos_m: np.ndarray,
        *,
        tol_m: float = 1.0e-6,
        prefix: str = "pos(m)=",
    ) -> None:
        """只在位姿位置发生变化时打一次 info（避免持续刷屏）。"""
        p = np.asarray(pos_m, dtype=np.float64).reshape(3)
        last = self._last_logged_pos_m.get(key, None)
        if last is not None:
            if float(np.max(np.abs(p - last))) <= float(tol_m):
                return
        self._last_logged_pos_m[key] = p.copy()
        self.get_logger().info(f"{prefix}{p.tolist()}")

    def _info_pose_throttle(
        self,
        key: str,
        pos_m: np.ndarray,
        *,
        period_sec: float,
        prefix: str = "pos(m)=",
    ) -> None:
        """按时间间隔打印 info（例如每 3s 一次）。"""
        now = time.monotonic()
        last = self._last_info_log_mono.get(key, None)
        if last is not None and (now - last) < float(period_sec):
            return
        self._last_info_log_mono[key] = now
        p = np.asarray(pos_m, dtype=np.float64).reshape(3)
        self.get_logger().info(f"{prefix}{p.tolist()}")

    def _on_reset_cmd(self, msg: UInt16) -> None:
        if int(msg.data) == 0:
            return
        try:
            self._reset_streamer.start_arm_reset(
                "right",
                self._name_to_joint_rad,
                self._reset_joint_names,
                self._reset_goal_rad,
            )
        except Exception as e:
            self.get_logger().error(f"复位轨迹启动失败: {e}")
            return
        self._teleop_blocked_until = time.monotonic() + float(
            self.cfg.reset_trajectory_duration_sec
        )
        if self._measured_pos is not None and self._measured_rot is not None:
            self._curr_pos = self._measured_pos.copy()
            self._curr_rot = Rotation.from_matrix(self._measured_rot.as_matrix())
        self.get_logger().info(
            f"已开始复位插值 -> {self.cfg.reset_joint_traj_topic} "
            f"(右臂 {len(self._reset_joint_names)} 关节, "
            f"{self.cfg.reset_trajectory_duration_sec:g}s @ {self.cfg.reset_publish_hz:g}Hz；"
            f"遥操作增量暂停 {self.cfg.reset_trajectory_duration_sec:g}s)"
        )

    def _on_joint_states(self, msg: JointState) -> None:
        name_to_pos = {n: p for n, p in zip(msg.name, msg.position)}
        self._name_to_joint_rad = {str(n): float(p) for n, p in zip(msg.name, msg.position)}
        q_teleop_deg = []
        missing = []
        for jn in self._publish_names:
            if jn not in name_to_pos:
                missing.append(jn)
                q_teleop_deg.append(0.0)
            else:
                # ROS JointState typically in radians -> convert to degrees for tl_kinematics
                q_teleop_deg.append(float(name_to_pos[jn]) * 180.0 / math.pi)
        if missing:
            self._warn_throttle(2000, f"Missing joints in joint_states: {missing}", key="missing_joint_states")
            return

        q_teleop_deg_arr = np.asarray(q_teleop_deg, dtype=np.float64)
        self._latest_teleop_q_deg = q_teleop_deg_arr

        # Convert to RobotKinematics active joint order
        q_robot_deg = np.zeros(self.ik_solver.n_joints, dtype=np.float64)
        for i, r_name in enumerate(self.robot_joint_names):
            if r_name not in self._publish_names:
                continue
            idx_in_publish = self._publish_names.index(r_name)
            q_robot_deg[i] = q_teleop_deg_arr[idx_in_publish]

        self._latest_q_deg = q_robot_deg

        # FK: joint_states -> end-effector pose
        try:
            T_fk = self.ik_solver.fkine(q_robot_deg, unit="degrees")
        except Exception as e:
            self._warn_throttle(2000, f"FK failed in fkine(): {e}", key="fk_failed")
            return

        pos = np.asarray(T_fk[:3, 3], dtype=np.float64)
        rot = Rotation.from_matrix(np.asarray(T_fk[:3, :3], dtype=np.float64))
        q_xyzw = rot.as_quat()  # scipy: [x,y,z,w]

        # publish arm_pose
        out = Float64MultiArray()
        out.data = [
            float(pos[0]),
            float(pos[1]),
            float(pos[2]),
            float(q_xyzw[3]),  # w
            float(q_xyzw[0]),  # x
            float(q_xyzw[1]),  # y
            float(q_xyzw[2]),  # z
        ]
        self._arm_pose_pub.publish(out)

        # update internal pose cache
        self._measured_pos = pos.copy()
        self._measured_rot = Rotation.from_matrix(rot.as_matrix())
        if not self._pose_initialized:
            self._init_pos = self._measured_pos.copy()
            self._init_rot = Rotation.from_matrix(self._measured_rot.as_matrix())
            self._curr_pos = self._init_pos.copy()
            self._curr_rot = Rotation.from_matrix(self._init_rot.as_matrix())
            self._pose_initialized = True
            self.get_logger().info(
                f"arm_pose initialized from FK on {self.cfg.joint_states_topic}: "
                f"pos(m)={self._curr_pos.tolist()}"
            )

    def _on_arm_pose_realign_timer(self) -> None:
        """将内部积分位姿重置为最新测量（由 joint_states FK 得到），减轻漂移。"""
        if not self._pose_initialized:
            return
        if self._measured_pos is None or self._measured_rot is None:
            return
        self._curr_pos = self._measured_pos.copy()
        self._curr_rot = Rotation.from_matrix(self._measured_rot.as_matrix())
        self._info_pose_throttle(
            "pose_realign_curr_pos",
            self._curr_pos,
            period_sec=3.0,
            prefix="pose realign curr_pos(m)=",
        )

    def _publish_joint_commands_rad(self, q_publish_rad: Sequence[float]) -> None:
        """发布与话题回调相同的两路结果（Float64MultiArray + JointState）。"""
        rad_list = list(q_publish_rad)
        cmd = Float64MultiArray()
        cmd.data = rad_list
        self._joint_cmd_pub.publish(cmd)

        js = JointState()
        js.header.stamp = self.get_clock().now().to_msg()
        js.name = list(self._publish_names)
        js.position = rad_list
        self._joint_targets_pub.publish(js)

    def _publish_gripper_from_signal(self, grip_signal: float) -> None:
        """发布 UInt16(0/1)。优先支持输入就是 0/1；否则按 threshold 二值化。"""
        v_in = float(grip_signal)
        if _gripper_signal_matches(v_in, 0.0) or _gripper_signal_matches(v_in, 1.0):
            v01 = 1 if int(round(v_in)) != 0 else 0
        else:
            v01 = 1 if v_in > float(self.cfg.gripper_threshold) else 0

        # Publish policy:
        # - For each stable state (0 or 1), publish at most 3 times.
        # - Counter resets when state changes.
        if self._last_gripper_out is None or self._last_gripper_out != int(v01):
            self._gripper_state_publish_count = 0

        if self._gripper_state_publish_count >= 3:
            self._last_gripper_out = int(v01)
            return

        self._gripper_state_publish_count += 1
        self._last_gripper_out = int(v01)
        self._gripper_pub.publish(UInt16(data=int(v01)))

    def apply_delta_action(
        self,
        delta: Sequence[float],
        *,
        publish: bool = True,
        log_failures: bool = True,
    ) -> Optional[List[float]]:
        """
        与订阅 /rollout/cartesian_delta_action_raw（或 cfg.executed_action_topic）时相同的逆解逻辑。

        使用当前缓存的初始位姿与关节初值：
          - 初始末端位姿：来自 `arm_pose_topic` 的第一帧；之后内部累加 delta 维护 `_curr_pos/_curr_rot`
          - `_latest_q_deg`：来自 `/joint_states`

        Args:
            delta: [dx,dy,dz] mm（若 cfg.cartesian_delta_xyz_unit_mm）或米，[drx,dry,drz] 弧度；可选第 7 维 gripper_cmd
            publish: 为 True 时发布关节目标与夹爪 Float32（见 NodeConfig）
            log_failures: 是否在失败时打日志（话题回调里用 throttle 在外层处理）

        Returns:
            成功时返回 teleop 关节顺序下的 7 个关节角（弧度）；失败返回 None。
        """
        data_full = _to_float_array(delta)
        grip_sig: Optional[float] = float(data_full[6]) if data_full.shape[0] >= 7 else None
        data = data_full[:6] if data_full.shape[0] > 6 else data_full

        if data.shape[0] < 6:
            if log_failures:
                self.get_logger().warn("apply_delta_action: delta length must be >= 6")
            if publish and grip_sig is not None:
                self._publish_gripper_from_signal(grip_sig)
            return None

        if time.monotonic() < self._teleop_blocked_until:
            if log_failures:
                self._warn_throttle(
                    2000,
                    "apply_delta_action: 复位轨迹执行中，已跳过遥操作增量",
                    key="teleop_blocked_reset",
                )
            if publish and grip_sig is not None:
                self._publish_gripper_from_signal(grip_sig)
            return None

        if self._latest_q_deg is None or self._curr_pos is None or self._curr_rot is None:
            if log_failures:
                self.get_logger().warn(
                    "apply_delta_action: need joint_states + arm_pose first "
                    "(missing q_deg / initial pose)."
                )
            if publish and grip_sig is not None:
                self._publish_gripper_from_signal(grip_sig)
            return None

        delta_pos = np.asarray(data[:3], dtype=np.float64)
        if self.cfg.cartesian_delta_xyz_unit_mm:
            delta_pos = delta_pos * 1.0e-3
        delta_rpy = np.asarray(data[3:6], dtype=np.float64)
        # Internal accumulated pose update:
        # arm_pose(米) + 平移增量(米) + 欧拉 xyz（弧度），pre-multiply
        pos_new = self._curr_pos + delta_pos

        R_delta = Rotation.from_euler("xyz", delta_rpy, degrees=False)
        R_new = R_delta * self._curr_rot  # pre-multiply

        T_desire = np.eye(4, dtype=np.float64)
        T_desire[:3, :3] = R_new.as_matrix()
        T_desire[:3, 3] = pos_new

        q_solve = self.ik_solver.ikine(T_desire, self._latest_q_deg)
        if q_solve is None:
            if log_failures:
                self.get_logger().warn("apply_delta_action: IK failed (no solution).")
            if publish and grip_sig is not None:
                self._publish_gripper_from_signal(grip_sig)
            return None

        q_solve = np.asarray(q_solve, dtype=np.float64)

        q_publish_deg = np.zeros(len(self._publish_names), dtype=np.float64)
        for i, r_name in enumerate(self.robot_joint_names):
            if r_name not in self._publish_names:
                continue
            publish_idx = self._publish_names.index(r_name)
            q_publish_deg[publish_idx] = q_solve[i]

        q_publish_rad = (q_publish_deg * math.pi / 180.0).tolist()
        if publish:
            self._publish_joint_commands_rad(q_publish_rad)
            if grip_sig is not None:
                self._publish_gripper_from_signal(grip_sig)

        # 仅当逆解成功时推进内部位姿（避免 IK 失败导致位姿漂移）
        self._curr_pos = pos_new
        self._curr_rot = R_new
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
        # 当 delta xyz 三维同时很小（此处单位为 mm）时，用最新测量重置内部位姿，减轻漂移。
        delta_xyz_mm = np.asarray(data[:3], dtype=np.float64)
        if self.cfg.cartesian_delta_xyz_unit_mm:
            thr_mm = float(self.cfg.delta_realign_xyz_thresh_mm)
            if bool(np.all(np.abs(delta_xyz_mm) < thr_mm)):
                self._on_arm_pose_realign_timer()
                return
        # 与 apply_delta_action 相同；不打详细日志，由下方 throttle 汇总提示
        ok = self.apply_delta_action(data, publish=True, log_failures=False)
        if ok is None and time.monotonic() >= self._teleop_blocked_until:
            self._warn_throttle(1000, "IK failed (no solution) or missing state.", key="ik_failed_or_missing")

    def close(self) -> None:
        try:
            self.destroy_node()
        except Exception:
            pass


def wait_until_kinematics_ready(
    node: DeltaActionToJointsIKNode,
    timeout_sec: float = 30.0,
) -> bool:
    """
    阻塞直到 FK 依赖的数据已就绪（收到 joint_states 并完成 FK 初始化内部位姿），
    或超时。用于 `--test` 等内部测试。
    """
    t0 = time.time()
    while rclpy.ok() and (time.time() - t0) < timeout_sec:
        if (
            node._latest_q_deg is not None
            and node._curr_pos is not None
            and node._curr_rot is not None
        ):
            return True
        rclpy.spin_once(node, timeout_sec=0.05)
    return False


def run_test_delta_once(
    delta: Sequence[float],
    *,
    publish: bool = True,
    max_wait_sec: float = 30.0,
) -> Optional[List[float]]:
    """
    独立测试入口：初始化 rclpy + 节点，等待当前关节与末端位姿话题，再对给定末端增量做一次逆解。

    等价于「有增量话题时的处理」，但不依赖 `/hil_serl/executed_delta_action`。
    若当前进程尚未 `rclpy.init()`，本函数会 init，并在结束时 `shutdown`。

    Args:
        delta: [dx, dy, dz, droll, dpitch, dyaw]
        publish: 是否发布到 `/joint_command` 与 `/teleop/joint_targets_right`
        max_wait_sec: 等待 joint_states + arm_pose 的最长时间

    Returns:
        成功时返回 7 个关节角（弧度，teleop 顺序）；失败返回 None。
    """
    own_init = False
    if not rclpy.ok():
        rclpy.init()
        own_init = True
    cfg = NodeConfig()
    node = DeltaActionToJointsIKNode(cfg)
    try:
        if not wait_until_kinematics_ready(node, timeout_sec=max_wait_sec):
            node.get_logger().error(
                "run_test_delta_once: timeout waiting for joint_states + arm_pose"
            )
            return None
        return node.apply_delta_action(delta, publish=publish, log_failures=True)
    finally:
        node.close()
        if own_init:
            rclpy.shutdown()


def run_internal_test_once(
    *,
    publish: bool = True,
    max_wait_sec: float = 30.0,
) -> Optional[List[float]]:
    """使用模块常量 `INTERNAL_TEST_DELTA` 调用 `run_test_delta_once`。"""
    return run_test_delta_once(
        INTERNAL_TEST_DELTA,
        publish=publish,
        max_wait_sec=max_wait_sec,
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Delta+IK 节点：默认常驻订阅；可用 --test 按 INTERNAL_TEST_DELTA 做一次逆解测试。"
    )
    parser.add_argument(
        "--test",
        action="store_true",
        help="内部测试：使用本文件中的 INTERNAL_TEST_DELTA，不依赖 executed_delta_action 话题",
    )
    parser.add_argument(
        "--test-no-publish",
        action="store_true",
        help="与 --test 联用：只计算并打印，不发布话题",
    )
    parser.add_argument(
        "--max-wait",
        type=float,
        default=30.0,
        help="--test 时等待 joint_states+arm_pose 的最长时间（秒）",
    )
    args = parser.parse_args()
    print(f"args: hj {args}", flush=True)
    rclpy.init()
    cfg = NodeConfig()
    node = DeltaActionToJointsIKNode(cfg)
    try:
        if args.test:
            if not wait_until_kinematics_ready(node, timeout_sec=args.max_wait):
                print(
                    "ERROR: timeout waiting for /joint_states and /teleop/arm_pose_right",
                    flush=True,
                )
                return
            d = list(INTERNAL_TEST_DELTA)
            out = node.apply_delta_action(
                d,
                publish=not args.test_no_publish,
                log_failures=True,
            )
            if out is None:
                print("ERROR: IK failed or invalid delta", flush=True)
                return
            print(f"INTERNAL_TEST_DELTA (dx,dy,dz, droll,dpitch,dyaw): {d}", flush=True)
            print("joint_targets (rad), order = teleop_joint_names:")
            for name, q in zip(node._publish_names, out):
                print(f"  {name}: {q}")
        else:
            rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.close()
        try:
            if rclpy.ok():
                rclpy.shutdown()
        except Exception:
            pass


if __name__ == "__main__":
    main()

