#!/usr/bin/env python3
"""
Dual-arm VR teleop using the same IK library and NRC SDK as:

  /home/ubuntu/lz/22.07/TCB_SDK/example/TL_arm_control_teleop_node.py

The reference NRC SDK is a Python-3.10 extension, while ROS Jazzy rclpy is
Python-3.12.  To keep the SDK version exact, this node runs SDK calls in a
Python-3.10 JSON worker and keeps ROS + IK in the Jazzy process.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import queue
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
from scipy.interpolate import CubicHermiteSpline
from scipy.spatial.transform import Rotation
from std_msgs.msg import Float64MultiArray, UInt16


REFERENCE_ROOT = Path("/home/ubuntu/lz/22.07/TCB_SDK")
REFERENCE_EXAMPLE = REFERENCE_ROOT / "example"
REFERENCE_SDK_DIR = REFERENCE_EXAMPLE / "天链机器人-机械臂SDK(Python)/Python/Linux/x86/2403_SDK_x86"
REFERENCE_IK_FILE = Path("/home/ubuntu/lz/tl_kinematics/tl_kinematics_qp.py")
DEFAULT_SDK_PYTHON = Path("/home/ubuntu/miniconda3/envs/xrobotoolkit310/bin/python")

SERVO_VMAX = [60.0, 60.0, 60.0, 60.0, 60.0, 60.0, 60.0]
SERVO_AMAX = [3000.0, 3000.0, 3000.0, 3000.0, 3000.0, 3000.0, 3000.0]
SERVO_JMAX = [50000.0, 50000.0, 50000.0, 50000.0, 50000.0, 50000.0, 50000.0]
DEFAULT_IK_RETRIES = 0
EEF_CORRECTION = np.array([0.005, 0.0, 0.0], dtype=np.float64)
JOINT_LIMITS = np.array(
    [
        [-360.0, 360.0],
        [-135.0, 135.0],
        [-360.0, 360.0],
        [-235.0, 55.0],
        [-360.0, 360.0],
        [-200.0, 35.0],
        [-360.0, 360.0],
    ],
    dtype=np.float64,
)
MAX_DELTA_DEG = float(os.environ.get("DIRECT_IK_MAX_DELTA_DEG", "8.0"))


def _load_reference_robot_kinematics(ik_file: Path):
    spec = importlib.util.spec_from_file_location("tl_reference_robot_kinematics", str(ik_file))
    if spec is None or spec.loader is None:
        raise ImportError(f"failed to load {ik_file}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.RobotKinematics


def _float_array(values: Sequence[float]) -> np.ndarray:
    return np.asarray(list(values), dtype=np.float64)


@dataclass
class ArmConfig:
    side: str
    ip: str
    base_frame: str
    end_frame: str
    vr_topic: str
    absolute_pose_topic: str
    absolute_joint_topic: str
    gripper_topic: str
    reset_topic: str
    reset_pose_file: str


@dataclass
class TeleopConfig:
    left_ip: str
    right_ip: str
    urdf_path: Path
    reference_ik_file: Path
    reference_sdk_dir: Path
    sdk_python: Path
    speed: int = 60
    control_hz: float = 30.0
    state_publish_hz: float = 30.0
    actual_state_publish_hz: float = 10.0
    ik_retries: int = DEFAULT_IK_RETRIES
    active_release_grace_sec: float = 0.25
    enable_replay_inputs: bool = False
    vr_translation_scale: float = 1.0
    vr_rotation_scale: float = 0.5
    vr_pose_lowpass_alpha: float = 0.45
    vr_spline_enabled: bool = False
    vr_spline_horizon_samples: float = 1.5
    vr_target_max_step_m: float = 0.015
    vr_target_max_rot_step_rad: float = 0.10
    vr_joint_max_step_deg: float = 5.0
    absolute_pose_max_step_m: float = 0.005
    absolute_pose_max_rot_step_rad: float = 0.02
    absolute_joint_max_step_deg: float = 3.0
    reset_duration_sec: float = 10.0
    reset_hz: float = 100.0


def _as_bool(value: str | bool) -> bool:
    if isinstance(value, bool):
        return value
    return str(value).strip().lower() in ("1", "true", "yes", "on")


def _load_reset_goal_deg(reset_pose_file: str) -> np.ndarray:
    path = Path(reset_pose_file)
    if not path.is_absolute():
        repo_root = Path(__file__).resolve().parents[2]
        path = repo_root / path
    with path.open(encoding="utf-8") as f:
        data = json.load(f)
    positions_rad = data.get("positions_rad")
    if not isinstance(positions_rad, list) or len(positions_rad) != 7:
        raise ValueError(f"bad reset pose file: {path}")
    return np.degrees(np.asarray([float(x) for x in positions_rad], dtype=np.float64))


class ReferenceNrcBridge:
    def __init__(self, sdk_python: Path, sdk_dir: Path) -> None:
        worker_path = Path(__file__).with_name("tl_reference_nrc_servoj_worker.py")
        if not sdk_python.is_file():
            raise FileNotFoundError(f"SDK Python not found: {sdk_python}")
        if not sdk_dir.is_dir():
            raise FileNotFoundError(f"reference SDK dir not found: {sdk_dir}")
        env = os.environ.copy()
        sdk_python_lib = sdk_python.parent.parent / "lib"
        env["LD_LIBRARY_PATH"] = f"{sdk_python_lib}:{env.get('LD_LIBRARY_PATH', '')}"
        self._proc = subprocess.Popen(
            [str(sdk_python), str(worker_path), "--sdk-dir", str(sdk_dir)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            bufsize=1,
            env=env,
        )
        self._lock = threading.Lock()
        self._next_id = 1

    def request(self, payload: dict[str, Any], timeout_sec: float = 10.0) -> dict[str, Any]:
        if self._proc.stdin is None or self._proc.stdout is None:
            raise RuntimeError("SDK worker pipes are closed")
        deadline = time.monotonic() + timeout_sec
        with self._lock:
            req_id = self._next_id
            self._next_id += 1
            payload = dict(payload)
            payload["id"] = req_id
            self._proc.stdin.write(json.dumps(payload, ensure_ascii=True) + "\n")
            self._proc.stdin.flush()
            while time.monotonic() < deadline:
                line = self._proc.stdout.readline()
                if line == "":
                    raise RuntimeError("SDK worker exited")
                try:
                    resp = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if resp.get("id") != req_id:
                    continue
                if not resp.get("ok"):
                    raise RuntimeError(resp.get("error", "SDK worker error"))
                return dict(resp.get("result") or {})
        raise TimeoutError("SDK worker request timed out")

    def init_arm(self, side: str, ip: str, speed: int) -> np.ndarray:
        result = self.request(
            {
                "cmd": "init",
                "side": side,
                "ip": ip,
                "ctrl_port": "6001",
                "servo_port": "7000",
                "speed": speed,
                "vmax": SERVO_VMAX,
                "amax": SERVO_AMAX,
                "jmax": SERVO_JMAX,
            },
            timeout_sec=20.0,
        )
        return np.asarray(result["q_deg"], dtype=np.float64)

    def get_q(self, side: str) -> np.ndarray:
        result = self.request({"cmd": "get_q", "side": side})
        return np.asarray(result["q_deg"], dtype=np.float64)

    def servo_j(self, side: str, q_deg: np.ndarray) -> Any:
        result = self.request({"cmd": "servoj", "side": side, "q_deg": q_deg.round(3).tolist()})
        return result.get("ret")

    def shutdown(self) -> None:
        try:
            self.request({"cmd": "shutdown"}, timeout_sec=3.0)
        except Exception:
            pass
        if self._proc.poll() is None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self._proc.kill()


class DirectReferenceArm:
    def __init__(
        self,
        node: Node,
        cfg: ArmConfig,
        common: TeleopConfig,
        bridge: ReferenceNrcBridge,
        robot_kinematics_cls: type,
    ) -> None:
        self.node = node
        self.cfg = cfg
        self.common = common
        self.bridge = bridge
        self._log_last: dict[str, float] = {}
        self._latest_lock = threading.Lock()
        self._q_lock = threading.Lock()
        self._reset_lock = threading.Lock()
        self._running = True
        self._teleop_blocked_until = 0.0
        self._reset_thread: Optional[threading.Thread] = None

        self.T_robot_start: Optional[np.ndarray] = None
        self.T_robot_start_inv: Optional[np.ndarray] = None
        self._latest_T_vr: Optional[np.ndarray] = None
        self._latest_active = False
        self._last_active_monotonic = 0.0
        self._vr_ref_controller_pos: Optional[np.ndarray] = None
        self._vr_ref_controller_rot: Optional[Rotation] = None
        self._vr_ref_ee_pos: Optional[np.ndarray] = None
        self._vr_ref_ee_rot: Optional[Rotation] = None
        self._vr_filtered_controller_pos: Optional[np.ndarray] = None
        self._vr_filtered_controller_rot: Optional[Rotation] = None
        self._last_vr_target_pos: Optional[np.ndarray] = None
        self._last_vr_target_rot: Optional[Rotation] = None

        self.q_current_rad: Optional[np.ndarray] = None
        self.q_current_deg: Optional[np.ndarray] = None
        self.pose_queue: queue.Queue[tuple[float, np.ndarray]] = queue.Queue(maxsize=3)
        self.joint_queue: queue.Queue[tuple[float, np.ndarray]] = queue.Queue(maxsize=3)
        self.reset_goal_deg = _load_reset_goal_deg(cfg.reset_pose_file)

        self.ik_solver = robot_kinematics_cls(
            str(common.urdf_path),
            cfg.base_frame,
            cfg.end_frame,
            publish_ik_values=False,
        )
        if hasattr(self.ik_solver, "set_nominal_joints"):
            self.ik_solver.set_nominal_joints(self.reset_goal_deg)
        self._init_robot_anchor()

        self.gripper_pub = node.create_publisher(UInt16, cfg.gripper_topic, 1)
        self.sub = node.create_subscription(
            Float64MultiArray,
            cfg.vr_topic,
            self._vr_pose_callback,
            qos_profile_sensor_data,
        )
        self.absolute_pose_sub = None
        self.absolute_joint_sub = None
        if common.enable_replay_inputs:
            self.absolute_pose_sub = node.create_subscription(
                Float64MultiArray,
                cfg.absolute_pose_topic,
                self._absolute_eef_pose_callback,
                qos_profile_sensor_data,
            )
            self.absolute_joint_sub = node.create_subscription(
                Float64MultiArray,
                cfg.absolute_joint_topic,
                self._absolute_joint_callback,
                qos_profile_sensor_data,
            )
        self.reset_sub = node.create_subscription(
            UInt16,
            cfg.reset_topic,
            self._on_reset_cmd,
            1,
        )
        self.timer = node.create_timer(1.0 / float(common.control_hz), self._control_timer)
        self.worker = threading.Thread(target=self._ik_worker, daemon=True)
        self.worker.start()
        self.joint_worker = None
        if common.enable_replay_inputs:
            self.joint_worker = threading.Thread(target=self._joint_worker, daemon=True)
            self.joint_worker.start()

    def _info_throttle(self, period_sec: float, msg: str, *, key: str) -> None:
        now = time.monotonic()
        last = self._log_last.get(key)
        if last is None or now - last >= period_sec:
            self._log_last[key] = now
            self.node.get_logger().info(f"[{self.cfg.side}] {msg}")

    def _warn_throttle(self, period_sec: float, msg: str, *, key: str) -> None:
        now = time.monotonic()
        last = self._log_last.get(key)
        if last is None or now - last >= period_sec:
            self._log_last[key] = now
            self.node.get_logger().warn(f"[{self.cfg.side}] {msg}")

    def _init_robot_anchor(self) -> None:
        q_deg = self.bridge.init_arm(self.cfg.side, self.cfg.ip, self.common.speed)
        self._set_robot_anchor(q_deg)
        self.node.get_logger().info(f"[{self.cfg.side}] anchored initial robot pose q={q_deg.round(3).tolist()}")

    def _set_robot_anchor(self, q_deg: np.ndarray) -> None:
        with self._q_lock:
            self.q_current_deg = np.asarray(q_deg, dtype=np.float64)
            self.q_current_rad = np.radians(self.q_current_deg)
            self.T_robot_start = self.ik_solver.fkine(self.q_current_rad, unit="radians")
            self.T_robot_start_inv = np.linalg.inv(self.T_robot_start)

    def _reset_vr_anchor(self) -> None:
        with self._latest_lock:
            self._latest_T_vr = None
            self._latest_active = False
        self._vr_ref_controller_pos = None
        self._vr_ref_controller_rot = None
        self._vr_ref_ee_pos = None
        self._vr_ref_ee_rot = None
        self._vr_filtered_controller_pos = None
        self._vr_filtered_controller_rot = None
        self._last_vr_target_pos = None
        self._last_vr_target_rot = None
        self._drain_pose_queue()
        self._drain_joint_queue()

    def _current_ee_pose_from_robot(self) -> tuple[np.ndarray, Rotation]:
        q_deg = self.bridge.get_q(self.cfg.side)
        self._set_robot_anchor(q_deg)
        with self._q_lock:
            q_rad = None if self.q_current_rad is None else self.q_current_rad.copy()
        if q_rad is None:
            raise RuntimeError("current joint position is not ready")
        T_curr = self.ik_solver.fkine(q_rad, unit="radians")
        return (
            np.asarray(T_curr[:3, 3], dtype=np.float64),
            Rotation.from_matrix(np.asarray(T_curr[:3, :3], dtype=np.float64)),
        )

    def state_snapshot(self) -> tuple[np.ndarray, np.ndarray] | None:
        with self._q_lock:
            q_rad = None if self.q_current_rad is None else self.q_current_rad.copy()
        if q_rad is None:
            return None
        T_curr = self.ik_solver.fkine(q_rad, unit="radians")
        quat_xyzw = Rotation.from_matrix(np.asarray(T_curr[:3, :3], dtype=np.float64)).as_quat()
        pose = np.concatenate((np.asarray(T_curr[:3, 3], dtype=np.float64), quat_xyzw))
        return q_rad, pose

    def actual_state_snapshot(self) -> tuple[np.ndarray, np.ndarray]:
        """Read encoder feedback through the already-owned SDK worker.

        This deliberately does not update ``q_current_*``: those fields are
        controller state and may be a just-issued target.  The returned value
        is reserved for capture/replay verification of actual robot feedback.
        """
        q_rad = np.radians(self.bridge.get_q(self.cfg.side))
        T_curr = self.ik_solver.fkine(q_rad, unit="radians")
        quat_xyzw = Rotation.from_matrix(np.asarray(T_curr[:3, :3], dtype=np.float64)).as_quat()
        pose = np.concatenate((np.asarray(T_curr[:3, 3], dtype=np.float64), quat_xyzw))
        return q_rad, pose

    def _current_commanded_ee_pose(self) -> tuple[np.ndarray, Rotation] | None:
        """Return the current commanded EEF pose from the latest joint command."""
        with self._q_lock:
            q_rad = None if self.q_current_rad is None else self.q_current_rad.copy()
        if q_rad is None:
            return None
        T_curr = self.ik_solver.fkine(q_rad, unit="radians")
        return (
            np.asarray(T_curr[:3, 3], dtype=np.float64),
            Rotation.from_matrix(np.asarray(T_curr[:3, :3], dtype=np.float64)),
        )

    def _filter_vr_controller_pose(
        self,
        controller_pos: np.ndarray,
        controller_rot: Rotation,
    ) -> tuple[np.ndarray, Rotation]:
        alpha = max(0.0, min(1.0, float(self.common.vr_pose_lowpass_alpha)))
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
        delta_rotvec = (controller_rot * self._vr_filtered_controller_rot.inv()).as_rotvec()
        filtered_rot = Rotation.from_rotvec(delta_rotvec * alpha) * self._vr_filtered_controller_rot

        self._vr_filtered_controller_pos = filtered_pos.copy()
        self._vr_filtered_controller_rot = Rotation.from_matrix(filtered_rot.as_matrix())
        return filtered_pos, filtered_rot

    def _set_vr_reference(self, controller_pos: np.ndarray, controller_rot: Rotation) -> bool:
        try:
            ee_pos, ee_rot = self._current_ee_pose_from_robot()
        except Exception as exc:
            self._warn_throttle(1.0, f"failed to set VR reference: {exc}", key="vr_ref")
            return False
        self._vr_ref_controller_pos = controller_pos.copy()
        self._vr_ref_controller_rot = Rotation.from_matrix(controller_rot.as_matrix())
        self._vr_ref_ee_pos = ee_pos.copy()
        self._vr_ref_ee_rot = Rotation.from_matrix(ee_rot.as_matrix())
        self._last_vr_target_pos = ee_pos.copy()
        self._last_vr_target_rot = Rotation.from_matrix(ee_rot.as_matrix())
        self.node.get_logger().info(
            f"[{self.cfg.side}] VR reference set: ee_pos(m)={self._vr_ref_ee_pos.tolist()}"
        )
        return True

    def _apply_vr_cubic_spline(
        self,
        current_pos: Optional[np.ndarray],
        current_rot: Optional[Rotation],
        target_pos: np.ndarray,
        target_rot: Rotation,
    ) -> tuple[np.ndarray, Rotation]:
        """Interpolate directly from the last commanded pose to the VR target.

        This is a causal cubic Hermite segment with zero endpoint velocity.
        Since the controller target changes continuously, the segment is
        replanned every control cycle.  It therefore does not require future
        samples or add a fixed history delay.  The existing target-step
        limiter remains after this method as a safety layer.
        """
        if (
            not self.common.vr_spline_enabled
            or current_pos is None
            or current_rot is None
        ):
            return target_pos, target_rot

        # One normalized spline segment is traversed over this many control
        # cycles. A value of 1.0 reaches the target in one cycle; 1.5 is a
        # small amount of smoothing without the old history-based delay.
        horizon = max(1.0, float(self.common.vr_spline_horizon_samples))
        u = min(1.0, 1.0 / horizon)
        try:
            spline_pos = CubicHermiteSpline(
                [0.0, 1.0],
                np.stack((current_pos, target_pos), axis=0),
                np.zeros((2, 3), dtype=np.float64),
            )
            smoothed_pos = np.asarray(spline_pos(u), dtype=np.float64)
            delta_rotvec = (target_rot * current_rot.inv()).as_rotvec()
            smoothstep = 3.0 * u * u - 2.0 * u * u * u
            smoothed_rot = Rotation.from_rotvec(delta_rotvec * smoothstep) * current_rot
            if not np.isfinite(smoothed_pos).all():
                raise ValueError("cubic Hermite spline returned non-finite position")
            return smoothed_pos, smoothed_rot
        except Exception as exc:
            self._warn_throttle(
                2.0,
                f"VR cubic Hermite fallback: {exc}",
                key="vr_spline",
            )
            return target_pos, target_rot

    def _limit_vr_target_step(
        self,
        target_pos: np.ndarray,
        target_rot: Rotation,
    ) -> tuple[np.ndarray, Rotation]:
        if self._last_vr_target_pos is None or self._last_vr_target_rot is None:
            self._last_vr_target_pos = target_pos.copy()
            self._last_vr_target_rot = Rotation.from_matrix(target_rot.as_matrix())
            return target_pos, target_rot

        max_step = max(0.0, float(self.common.vr_target_max_step_m))
        delta_pos = target_pos - self._last_vr_target_pos
        delta_norm = float(np.linalg.norm(delta_pos))
        limited_pos = target_pos
        pos_limited = False
        if max_step > 0.0 and delta_norm > max_step:
            limited_pos = self._last_vr_target_pos + delta_pos * (max_step / delta_norm)
            pos_limited = True

        max_rot = max(0.0, float(self.common.vr_target_max_rot_step_rad))
        delta_rotvec = (target_rot * self._last_vr_target_rot.inv()).as_rotvec()
        delta_angle = float(np.linalg.norm(delta_rotvec))
        limited_rot = target_rot
        rot_limited = False
        if max_rot > 0.0 and delta_angle > max_rot:
            limited_rot = Rotation.from_rotvec(delta_rotvec * (max_rot / delta_angle)) * self._last_vr_target_rot
            rot_limited = True

        self._last_vr_target_pos = limited_pos.copy()
        self._last_vr_target_rot = Rotation.from_matrix(limited_rot.as_matrix())
        if pos_limited or rot_limited:
            self._info_throttle(
                1.0,
                "VR target limited "
                f"pos_step={delta_norm * 1000.0:.1f}mm "
                f"rot_step={delta_angle:.3f}rad",
                key="vr_target_limited",
            )
        return limited_pos, limited_rot

    def _drain_pose_queue(self) -> None:
        while True:
            try:
                self.pose_queue.get_nowait()
                self.pose_queue.task_done()
            except queue.Empty:
                return

    def _drain_joint_queue(self) -> None:
        while True:
            try:
                self.joint_queue.get_nowait()
                self.joint_queue.task_done()
            except queue.Empty:
                return

    def _on_reset_cmd(self, msg: UInt16) -> None:
        if int(msg.data) == 0:
            return
        with self._reset_lock:
            if self._reset_thread is not None and self._reset_thread.is_alive():
                self._warn_throttle(1.0, "reset already running, ignore duplicate command", key="reset_running")
                return
            self._teleop_blocked_until = time.monotonic() + float(self.common.reset_duration_sec)
            self._reset_vr_anchor()
            self._reset_thread = threading.Thread(target=self._run_reset_trajectory, daemon=True)
            self._reset_thread.start()
        self.node.get_logger().info(f"[{self.cfg.side}] reset trajectory started from {self.cfg.reset_topic}")

    def _run_reset_trajectory(self) -> None:
        try:
            try:
                start_deg = self.bridge.get_q(self.cfg.side)
            except Exception:
                with self._q_lock:
                    start_deg = None if self.q_current_deg is None else self.q_current_deg.copy()
                if start_deg is None:
                    raise RuntimeError("no current joint position for reset")

            goal_deg = self.reset_goal_deg.copy()
            duration = max(0.1, float(self.common.reset_duration_sec))
            hz = max(1.0, float(self.common.reset_hz))
            period = 1.0 / hz
            t0 = time.monotonic()

            while self._running and rclpy.ok():
                alpha = min(1.0, (time.monotonic() - t0) / duration)
                q_deg = start_deg + alpha * (goal_deg - start_deg)
                self.bridge.servo_j(self.cfg.side, q_deg)
                with self._q_lock:
                    self.q_current_deg = q_deg.copy()
                    self.q_current_rad = np.radians(q_deg)
                if alpha >= 1.0:
                    break
                time.sleep(period)

            try:
                self._set_robot_anchor(self.bridge.get_q(self.cfg.side))
            except Exception:
                self._set_robot_anchor(goal_deg)
            self._reset_vr_anchor()
            self.node.get_logger().info(f"[{self.cfg.side}] reset trajectory finished")
        except Exception as exc:
            self.node.get_logger().error(f"[{self.cfg.side}] reset failed: {exc}")
        finally:
            self._teleop_blocked_until = 0.0

    def _vr_pose_callback(self, msg: Float64MultiArray) -> None:
        data = _float_array(msg.data)
        if data.shape[0] < 9:
            self._warn_throttle(2.0, f"{self.cfg.vr_topic} too short: {data.shape[0]}", key="short")
            return

        grip = float(data[7])
        active = bool(float(data[8]) > 0.5)
        if grip >= 0.0:
            self.gripper_pub.publish(UInt16(data=1 if grip > 0.5 else 0))
        if not active:
            with self._latest_lock:
                self._latest_active = False
            self._drain_pose_queue()
            inactive_sec = time.monotonic() - self._last_active_monotonic
            if inactive_sec >= max(0.0, float(self.common.active_release_grace_sec)):
                self._reset_vr_anchor()
            return

        quat = np.asarray(data[3:7], dtype=np.float64)
        norm = float(np.linalg.norm(quat))
        if norm <= 1e-9:
            self._reset_vr_anchor()
            return
        quat /= norm

        T_vr = np.eye(4, dtype=np.float64)
        T_vr[:3, :3] = Rotation.from_quat(quat).as_matrix()
        T_vr[:3, 3] = np.asarray(data[:3], dtype=np.float64)

        with self._latest_lock:
            self._latest_T_vr = T_vr
            self._latest_active = True
            self._last_active_monotonic = time.monotonic()

    def _absolute_eef_pose_callback(self, msg: Float64MultiArray) -> None:
        data = _float_array(msg.data)
        if data.shape[0] < 8:
            self._warn_throttle(
                2.0,
                f"{self.cfg.absolute_pose_topic} too short: {data.shape[0]}",
                key="absolute_short",
            )
            return

        grip = float(data[6])
        active = bool(float(data[7]) > 0.5)
        # A negative signal is used by recorded_raw gripper replay to opt out
        # of this binary 0=open/1=close path.  The continuous raw opening is
        # published separately to the Pika driver's receive_movetgt topic.
        # Existing non-negative VR and binary replay commands are unchanged.
        if grip >= 0.0:
            self.gripper_pub.publish(UInt16(data=1 if grip > 0.5 else 0))
        if not active:
            self._drain_pose_queue()
            return

        T_target = np.eye(4, dtype=np.float64)
        T_target[:3, :3] = Rotation.from_euler("xyz", data[3:6]).as_matrix()
        T_target[:3, 3] = np.asarray(data[:3], dtype=np.float64)
        T_target = self._limit_absolute_target_step(T_target)
        # _ik_worker adds EEF_CORRECTION before IK. HDF5 eef_pose and the
        # limited target are already absolute end-frame poses, so compensate
        # here to replay the requested pose in the same convention.
        T_target[:3, 3] -= EEF_CORRECTION
        try:
            self._drain_pose_queue()
            self.pose_queue.put_nowait((time.time(), T_target))
        except queue.Full:
            pass

    def _absolute_joint_callback(self, msg: Float64MultiArray) -> None:
        data = _float_array(msg.data)
        if data.shape[0] < 9:
            self._warn_throttle(
                2.0,
                f"{self.cfg.absolute_joint_topic} too short: {data.shape[0]}",
                key="joint_short",
            )
            return

        grip = float(data[7])
        active = bool(float(data[8]) > 0.5)
        if grip >= 0.0:
            self.gripper_pub.publish(UInt16(data=1 if grip > 0.5 else 0))
        if not active:
            self._drain_joint_queue()
            return

        q_target_rad = np.asarray(data[:7], dtype=np.float64)
        if not np.isfinite(q_target_rad).all():
            self._warn_throttle(2.0, "absolute joint target contains NaN/inf", key="joint_bad")
            return

        q_target_deg = np.degrees(q_target_rad)
        q_target_deg = self._limit_absolute_joint_step(q_target_deg)
        try:
            self._drain_joint_queue()
            self.joint_queue.put_nowait((time.time(), q_target_deg))
        except queue.Full:
            pass

    def _limit_absolute_joint_step(self, q_target_deg: np.ndarray) -> np.ndarray:
        with self._q_lock:
            q_cur_deg = None if self.q_current_deg is None else self.q_current_deg.copy()
        if q_cur_deg is None:
            return q_target_deg

        max_step = max(0.0, float(self.common.absolute_joint_max_step_deg))
        if max_step <= 0.0:
            return q_target_deg

        delta = q_target_deg - q_cur_deg
        max_abs = float(np.max(np.abs(delta)))
        if max_abs <= max_step:
            return q_target_deg

        scale = max_step / max_abs
        self._info_throttle(
            1.0,
            f"absolute joint target limited max_delta={max_abs:.2f}deg",
            key="joint_limited",
        )
        return q_cur_deg + delta * scale

    def _limit_absolute_target_step(self, T_target: np.ndarray) -> np.ndarray:
        with self._q_lock:
            q_rad = None if self.q_current_rad is None else self.q_current_rad.copy()
        if q_rad is None:
            return T_target

        T_curr = self.ik_solver.fkine(q_rad, unit="radians")
        curr_pos = np.asarray(T_curr[:3, 3], dtype=np.float64)
        curr_rot = Rotation.from_matrix(np.asarray(T_curr[:3, :3], dtype=np.float64))
        target_pos = np.asarray(T_target[:3, 3], dtype=np.float64)
        target_rot = Rotation.from_matrix(np.asarray(T_target[:3, :3], dtype=np.float64))

        limited = T_target.copy()
        max_step = max(0.0, float(self.common.absolute_pose_max_step_m))
        delta_pos = target_pos - curr_pos
        delta_norm = float(np.linalg.norm(delta_pos))
        pos_limited = False
        if max_step > 0.0 and delta_norm > max_step:
            limited[:3, 3] = curr_pos + delta_pos * (max_step / delta_norm)
            pos_limited = True

        max_rot = max(0.0, float(self.common.absolute_pose_max_rot_step_rad))
        delta_rotvec = (target_rot * curr_rot.inv()).as_rotvec()
        delta_angle = float(np.linalg.norm(delta_rotvec))
        rot_limited = False
        if max_rot > 0.0 and delta_angle > max_rot:
            limited_rot = Rotation.from_rotvec(delta_rotvec * (max_rot / delta_angle)) * curr_rot
            limited[:3, :3] = limited_rot.as_matrix()
            rot_limited = True

        if pos_limited or rot_limited:
            self._info_throttle(
                1.0,
                "absolute target limited "
                f"pos_step={delta_norm * 1000.0:.1f}mm "
                f"rot_step={delta_angle:.3f}rad",
                key="absolute_limited",
            )
        return limited

    def _control_timer(self) -> None:
        if time.monotonic() < self._teleop_blocked_until:
            return

        with self._latest_lock:
            T_vr = None if self._latest_T_vr is None else self._latest_T_vr.copy()
            active = self._latest_active
        if not active or T_vr is None:
            return

        controller_pos = np.asarray(T_vr[:3, 3], dtype=np.float64)
        controller_rot = Rotation.from_matrix(np.asarray(T_vr[:3, :3], dtype=np.float64))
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

        delta_pos = (
            controller_pos - self._vr_ref_controller_pos
        ) * float(self.common.vr_translation_scale)
        delta_rotvec = (
            controller_rot * self._vr_ref_controller_rot.inv()
        ).as_rotvec() * float(self.common.vr_rotation_scale)

        target_pos = self._vr_ref_ee_pos + delta_pos
        target_rot = Rotation.from_rotvec(delta_rotvec) * self._vr_ref_ee_rot
        current_pose = self._current_commanded_ee_pose()
        current_pos = None if current_pose is None else current_pose[0]
        current_rot = None if current_pose is None else current_pose[1]
        target_pos, target_rot = self._apply_vr_cubic_spline(
            current_pos,
            current_rot,
            target_pos,
            target_rot,
        )
        target_pos, target_rot = self._limit_vr_target_step(target_pos, target_rot)

        T_target = np.eye(4, dtype=np.float64)
        T_target[:3, :3] = target_rot.as_matrix()
        T_target[:3, 3] = target_pos
        try:
            self._drain_pose_queue()
            self.pose_queue.put_nowait((time.time(), T_target))
        except queue.Full:
            pass

    def _ik_valid(self, q_deg: np.ndarray, q_prev_deg: np.ndarray) -> bool:
        in_limits = np.all(q_deg >= JOINT_LIMITS[:, 0]) and np.all(q_deg <= JOINT_LIMITS[:, 1])
        continuous = np.all(np.abs(q_deg - q_prev_deg) <= MAX_DELTA_DEG)
        return bool(in_limits and continuous)

    def _limit_vr_joint_step(self, q_target_deg: np.ndarray, q_cur_deg: np.ndarray) -> np.ndarray:
        max_step = max(0.0, float(self.common.vr_joint_max_step_deg))
        if max_step <= 0.0:
            return q_target_deg
        delta = q_target_deg - q_cur_deg
        max_abs = float(np.max(np.abs(delta)))
        if max_abs <= max_step:
            return q_target_deg
        limited = q_cur_deg + np.clip(delta, -max_step, max_step)
        self._info_throttle(
            1.0,
            f"VR joint target limited max_delta={max_abs:.1f}deg",
            key="vr_joint_limited",
        )
        return limited

    def _ik_worker(self) -> None:
        rng = np.random.default_rng()
        while self._running and rclpy.ok():
            try:
                enqueue_time, T_target = self.pose_queue.get(timeout=1.0)
            except queue.Empty:
                continue

            try:
                wait_ms = (time.time() - enqueue_time) * 1000.0
                self._info_throttle(1.0, f"queue wait: {wait_ms:.1f}ms size={self.pose_queue.qsize()}", key="queue")
                if time.monotonic() < self._teleop_blocked_until:
                    continue

                with self._q_lock:
                    q_cur_deg = None if self.q_current_deg is None else self.q_current_deg.copy()
                if q_cur_deg is None:
                    continue

                T_target = T_target.copy()
                T_target[:3, 3] += EEF_CORRECTION

                t_ik_start = time.time()
                q_next_deg = self.ik_solver.ikine(T_target, q_cur_deg)
                if q_next_deg is not None:
                    q_next_deg = np.asarray(q_next_deg, dtype=np.float64)
                    if not self._ik_valid(q_next_deg, q_cur_deg):
                        q_next_deg = None

                retries_used = 0
                if q_next_deg is None:
                    for retries_used in range(1, max(0, int(self.common.ik_retries)) + 1):
                        noise = rng.uniform(-5.0, 5.0, len(q_cur_deg))
                        q_try_deg = self.ik_solver.ikine(T_target, q_cur_deg + noise)
                        if q_try_deg is not None:
                            q_try_deg = np.asarray(q_try_deg, dtype=np.float64)
                            if self._ik_valid(q_try_deg, q_cur_deg):
                                q_next_deg = q_try_deg
                                break

                t_ik_ms = (time.time() - t_ik_start) * 1000.0
                if q_next_deg is None:
                    self._warn_throttle(1.0, f"IK failed, cost={t_ik_ms:.1f}ms retries={retries_used}", key="ik")
                    continue

                q_next_deg = self._limit_vr_joint_step(q_next_deg, q_cur_deg)
                ret = self.bridge.servo_j(self.cfg.side, q_next_deg)
                ik_stats = getattr(self.ik_solver, "ik_last_stats", {}) or {}
                self._info_throttle(
                    1.0,
                    "servoJ sent "
                    f"ret={ret} cost={t_ik_ms:.1f}ms "
                    f"sigma_min={float(ik_stats.get('sigma_min', float('nan'))):.4f} "
                    f"lambda={float(ik_stats.get('damping', float('nan'))):.3f} "
                    f"q={q_next_deg.round(1).tolist()}",
                    key="sent",
                )
                with self._q_lock:
                    self.q_current_deg = q_next_deg.copy()
                    self.q_current_rad = np.radians(q_next_deg)
            except Exception as exc:
                self._warn_throttle(1.0, f"worker error: {exc}", key="worker")
            finally:
                self.pose_queue.task_done()

    def _joint_worker(self) -> None:
        while self._running and rclpy.ok():
            try:
                enqueue_time, q_target_deg = self.joint_queue.get(timeout=1.0)
            except queue.Empty:
                continue

            try:
                wait_ms = (time.time() - enqueue_time) * 1000.0
                self._info_throttle(1.0, f"joint queue wait: {wait_ms:.1f}ms size={self.joint_queue.qsize()}", key="joint_queue")
                if time.monotonic() < self._teleop_blocked_until:
                    continue
                if not np.all(q_target_deg >= JOINT_LIMITS[:, 0]) or not np.all(q_target_deg <= JOINT_LIMITS[:, 1]):
                    self._warn_throttle(1.0, f"joint target outside limits q={q_target_deg.round(1).tolist()}", key="joint_limits")
                    continue

                ret = self.bridge.servo_j(self.cfg.side, q_target_deg)
                self._info_throttle(
                    1.0,
                    f"joint servoJ sent ret={ret} q={q_target_deg.round(1).tolist()}",
                    key="joint_sent",
                )
                with self._q_lock:
                    self.q_current_deg = q_target_deg.copy()
                    self.q_current_rad = np.radians(q_target_deg)
            except Exception as exc:
                self._warn_throttle(1.0, f"joint worker error: {exc}", key="joint_worker")
            finally:
                self.joint_queue.task_done()

    def shutdown(self) -> None:
        self._running = False


class VrDirectSdkTeleopNode(Node):
    def __init__(self, cfg: TeleopConfig) -> None:
        super().__init__("tlibot_vr_direct_sdk_teleop_dual")
        if not cfg.urdf_path.is_file():
            raise FileNotFoundError(cfg.urdf_path)
        if not cfg.reference_ik_file.is_file():
            raise FileNotFoundError(cfg.reference_ik_file)

        robot_kinematics_cls = _load_reference_robot_kinematics(cfg.reference_ik_file)
        self.bridge = ReferenceNrcBridge(cfg.sdk_python, cfg.reference_sdk_dir)
        self.left = DirectReferenceArm(
            self,
            ArmConfig(
                side="left",
                ip=cfg.left_ip,
                base_frame="left_tl_robot_link0",
                end_frame="left_tl_robot_link_end",
                vr_topic="/left/rollout/vr_controller_pose_raw",
                absolute_pose_topic="/left/rollout/eef_pose_absolute_raw",
                absolute_joint_topic="/left/rollout/joint_position_absolute_raw",
                gripper_topic="/fd_robot/fd_gripper_left",
                reset_topic="/fd_robot/reset_cmd_single_left",
                reset_pose_file="tl_kinematics/config/reset_pose_left.json",
            ),
            cfg,
            self.bridge,
            robot_kinematics_cls,
        )
        self.right = DirectReferenceArm(
            self,
            ArmConfig(
                side="right",
                ip=cfg.right_ip,
                base_frame="right_tl_robot_link0",
                end_frame="right_tl_robot_link_end",
                vr_topic="/right/rollout/vr_controller_pose_raw",
                absolute_pose_topic="/right/rollout/eef_pose_absolute_raw",
                absolute_joint_topic="/right/rollout/joint_position_absolute_raw",
                gripper_topic="/fd_robot/fd_gripper_right",
                reset_topic="/fd_robot/reset_cmd_single_right",
                reset_pose_file="tl_kinematics/config/reset_pose_right.json",
            ),
            cfg,
            self.bridge,
            robot_kinematics_cls,
        )
        self._joint_names = (
            [f"left_tl_robot_joint{i}" for i in range(1, 8)]
            + [f"right_tl_robot_joint{i}" for i in range(1, 8)]
        )
        state_qos_depth = 10
        self._joint_state_pub = self.create_publisher(
            JointState,
            "/tlibot_vr_direct_sdk/current_joint_states",
            state_qos_depth,
        )
        self._left_pose_pub = self.create_publisher(
            Float64MultiArray,
            "/tlibot_vr_direct_sdk/arm_pose_left",
            state_qos_depth,
        )
        self._right_pose_pub = self.create_publisher(
            Float64MultiArray,
            "/tlibot_vr_direct_sdk/arm_pose_right",
            state_qos_depth,
        )
        self._actual_joint_state_pub = self.create_publisher(
            JointState,
            "/tlibot_vr_direct_sdk/actual_joint_states",
            state_qos_depth,
        )
        self._actual_left_pose_pub = self.create_publisher(
            Float64MultiArray,
            "/tlibot_vr_direct_sdk/actual_arm_pose_left",
            state_qos_depth,
        )
        self._actual_right_pose_pub = self.create_publisher(
            Float64MultiArray,
            "/tlibot_vr_direct_sdk/actual_arm_pose_right",
            state_qos_depth,
        )
        state_publish_hz = max(1.0, float(cfg.state_publish_hz))
        self._state_timer = self.create_timer(1.0 / state_publish_hz, self._publish_state)
        actual_state_publish_hz = max(1.0, float(cfg.actual_state_publish_hz))
        self._actual_state_timer = self.create_timer(1.0 / actual_state_publish_hz, self._publish_actual_state)
        self.get_logger().warn(
            "Direct reference-SDK VR teleop is active. Do not run tl_driver at the same time."
        )
        self.get_logger().info(f"IK file: {cfg.reference_ik_file}")
        self.get_logger().info(f"SDK dir: {cfg.reference_sdk_dir}")
        self.get_logger().info(f"SDK Python: {cfg.sdk_python}")
        self.get_logger().info(
            "Publishing direct-SDK state: /tlibot_vr_direct_sdk/current_joint_states, "
            "/tlibot_vr_direct_sdk/arm_pose_left, /tlibot_vr_direct_sdk/arm_pose_right "
            f"@ {state_publish_hz:g}Hz"
        )
        self.get_logger().info(
            "Publishing measured SDK encoder feedback: /tlibot_vr_direct_sdk/actual_joint_states, "
            "/tlibot_vr_direct_sdk/actual_arm_pose_left, /tlibot_vr_direct_sdk/actual_arm_pose_right "
            f"@ {actual_state_publish_hz:g}Hz"
        )
        self.get_logger().info(
            f"VR legacy mapping: translation_scale={cfg.vr_translation_scale:g}, "
            f"rotation_scale={cfg.vr_rotation_scale:g}, lowpass={cfg.vr_pose_lowpass_alpha:g}, "
            f"cubic_spline={cfg.vr_spline_enabled}, "
            f"spline_horizon={cfg.vr_spline_horizon_samples:g} samples, "
            f"target_max_step={cfg.vr_target_max_step_m * 1000.0:g}mm, "
            f"target_max_rot={cfg.vr_target_max_rot_step_rad:g}rad, "
            f"joint_max_step={cfg.vr_joint_max_step_deg:g}deg, "
            f"reset={cfg.reset_duration_sec:g}s @ {cfg.reset_hz:g}Hz, "
            f"ik_retries={cfg.ik_retries}, active_release_grace={cfg.active_release_grace_sec:g}s"
        )
        self.get_logger().info(
            "Absolute eef replay limits: "
            f"max_step={cfg.absolute_pose_max_step_m * 1000.0:g}mm, "
            f"max_rot={cfg.absolute_pose_max_rot_step_rad:g}rad"
        )
        self.get_logger().info(
            f"Absolute joint replay limit: max_step={cfg.absolute_joint_max_step_deg:g}deg"
        )
        self.get_logger().info(
            f"Replay input topics enabled: {cfg.enable_replay_inputs}"
        )

    def _publish_state(self) -> None:
        left_state = self.left.state_snapshot()
        right_state = self.right.state_snapshot()
        if left_state is None or right_state is None:
            return

        left_q, left_pose = left_state
        right_q, right_pose = right_state
        stamp = self.get_clock().now().to_msg()

        joint_msg = JointState()
        joint_msg.header.stamp = stamp
        joint_msg.name = list(self._joint_names)
        joint_msg.position = np.concatenate((left_q, right_q)).astype(float).tolist()
        self._joint_state_pub.publish(joint_msg)

        left_msg = Float64MultiArray()
        left_msg.data = left_pose.astype(float).tolist()
        self._left_pose_pub.publish(left_msg)

        right_msg = Float64MultiArray()
        right_msg.data = right_pose.astype(float).tolist()
        self._right_pose_pub.publish(right_msg)

    def _publish_actual_state(self) -> None:
        try:
            left_q, left_pose = self.left.actual_state_snapshot()
            right_q, right_pose = self.right.actual_state_snapshot()
        except Exception as exc:
            self.get_logger().warn(f"actual SDK feedback read failed: {exc}")
            return
        stamp = self.get_clock().now().to_msg()
        joint_msg = JointState()
        joint_msg.header.stamp = stamp
        joint_msg.name = list(self._joint_names)
        joint_msg.position = np.concatenate((left_q, right_q)).astype(float).tolist()
        self._actual_joint_state_pub.publish(joint_msg)
        left_msg = Float64MultiArray()
        left_msg.data = left_pose.astype(float).tolist()
        self._actual_left_pose_pub.publish(left_msg)
        right_msg = Float64MultiArray()
        right_msg.data = right_pose.astype(float).tolist()
        self._actual_right_pose_pub.publish(right_msg)

    def shutdown(self) -> None:
        self.left.shutdown()
        self.right.shutdown()
        self.bridge.shutdown()


def main() -> None:
    parser = argparse.ArgumentParser(description="Dual-arm VR teleop using reference 22.07 NRC SDK + RobotKinematics.")
    parser.add_argument("--left-ip", default=os.environ.get("TLIBOT_LEFT_IP", "192.0.2.14"))
    parser.add_argument("--right-ip", default=os.environ.get("TLIBOT_RIGHT_IP", "192.0.2.13"))
    parser.add_argument("--urdf", type=Path, default=Path("/home/ubuntu/lz/spacemouse_ros2/tl_robot_description/urdf/dual_tcb705.urdf"))
    parser.add_argument("--reference-ik-file", type=Path, default=REFERENCE_IK_FILE)
    parser.add_argument("--reference-sdk-dir", type=Path, default=REFERENCE_SDK_DIR)
    parser.add_argument("--sdk-python", type=Path, default=DEFAULT_SDK_PYTHON)
    parser.add_argument("--speed", type=int, default=60)
    parser.add_argument("--control-hz", type=float, default=30.0)
    parser.add_argument("--state-publish-hz", type=float, default=float(os.environ.get("DIRECT_STATE_PUBLISH_HZ", "30.0")))
    parser.add_argument(
        "--actual-state-publish-hz",
        type=float,
        default=float(os.environ.get("DIRECT_ACTUAL_STATE_PUBLISH_HZ", "10.0")),
        help="fresh SDK encoder-feedback publishing rate; distinct from cached controller state",
    )
    parser.add_argument("--ik-retries", type=int, default=int(os.environ.get("DIRECT_IK_RETRIES", str(DEFAULT_IK_RETRIES))))
    parser.add_argument("--active-release-grace-sec", type=float, default=float(os.environ.get("DIRECT_ACTIVE_RELEASE_GRACE_SEC", "0.25")))
    parser.add_argument(
        "--enable-replay-inputs",
        action="store_true",
        default=_as_bool(os.environ.get("DIRECT_ENABLE_REPLAY_INPUTS", "0")),
        help="Subscribe to absolute EEF/joint replay topics. Normal VR teleop leaves these off.",
    )
    parser.add_argument("--vr-translation-scale", type=float, default=float(os.environ.get("DIRECT_VR_TRANSLATION_SCALE", "1.0")))
    parser.add_argument("--vr-rotation-scale", type=float, default=float(os.environ.get("DIRECT_VR_ROTATION_SCALE", "0.5")))
    parser.add_argument("--vr-pose-lowpass-alpha", type=float, default=float(os.environ.get("DIRECT_VR_POSE_LOWPASS_ALPHA", "0.45")))
    parser.add_argument(
        "--vr-spline-enabled",
        action="store_true",
        default=_as_bool(os.environ.get("DIRECT_VR_SPLINE_ENABLED", "0")),
        help="Enable causal current-to-target cubic spline smoothing for VR EEF targets.",
    )
    parser.add_argument(
        "--vr-spline-horizon-samples",
        type=float,
        default=float(os.environ.get("DIRECT_VR_SPLINE_HORIZON_SAMPLES", "1.5")),
    )
    parser.add_argument("--vr-target-max-step-m", type=float, default=float(os.environ.get("DIRECT_VR_TARGET_MAX_STEP_M", "0.015")))
    parser.add_argument("--vr-target-max-rot-step-rad", type=float, default=float(os.environ.get("DIRECT_VR_TARGET_MAX_ROT_STEP_RAD", "0.10")))
    parser.add_argument("--vr-joint-max-step-deg", type=float, default=float(os.environ.get("DIRECT_VR_JOINT_MAX_STEP_DEG", "5.0")))
    parser.add_argument("--absolute-pose-max-step-m", type=float, default=float(os.environ.get("DIRECT_ABSOLUTE_POSE_MAX_STEP_M", "0.005")))
    parser.add_argument("--absolute-pose-max-rot-step-rad", type=float, default=float(os.environ.get("DIRECT_ABSOLUTE_POSE_MAX_ROT_STEP_RAD", "0.02")))
    parser.add_argument("--absolute-joint-max-step-deg", type=float, default=float(os.environ.get("DIRECT_ABSOLUTE_JOINT_MAX_STEP_DEG", "3.0")))
    parser.add_argument("--reset-duration-sec", type=float, default=float(os.environ.get("DIRECT_RESET_DURATION_SEC", "10.0")))
    parser.add_argument("--reset-hz", type=float, default=float(os.environ.get("DIRECT_RESET_HZ", "100.0")))
    args = parser.parse_args()

    cfg = TeleopConfig(
        left_ip=args.left_ip,
        right_ip=args.right_ip,
        urdf_path=args.urdf.expanduser().resolve(),
        reference_ik_file=args.reference_ik_file.expanduser().resolve(),
        reference_sdk_dir=args.reference_sdk_dir.expanduser().resolve(),
        sdk_python=args.sdk_python.expanduser().resolve(),
        speed=args.speed,
        control_hz=args.control_hz,
        state_publish_hz=args.state_publish_hz,
        actual_state_publish_hz=args.actual_state_publish_hz,
        ik_retries=max(0, int(args.ik_retries)),
        active_release_grace_sec=max(0.0, float(args.active_release_grace_sec)),
        enable_replay_inputs=bool(args.enable_replay_inputs),
        vr_translation_scale=args.vr_translation_scale,
        vr_rotation_scale=args.vr_rotation_scale,
        vr_pose_lowpass_alpha=args.vr_pose_lowpass_alpha,
        vr_spline_enabled=bool(args.vr_spline_enabled),
        vr_spline_horizon_samples=max(1.0, float(args.vr_spline_horizon_samples)),
        vr_target_max_step_m=args.vr_target_max_step_m,
        vr_target_max_rot_step_rad=args.vr_target_max_rot_step_rad,
        vr_joint_max_step_deg=args.vr_joint_max_step_deg,
        absolute_pose_max_step_m=args.absolute_pose_max_step_m,
        absolute_pose_max_rot_step_rad=args.absolute_pose_max_rot_step_rad,
        absolute_joint_max_step_deg=args.absolute_joint_max_step_deg,
        reset_duration_sec=args.reset_duration_sec,
        reset_hz=args.reset_hz,
    )

    os.environ.setdefault("ROS_LOG_DIR", "/tmp/ros-log")
    rclpy.init()
    node: Optional[VrDirectSdkTeleopNode] = None
    try:
        node = VrDirectSdkTeleopNode(cfg)
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.get_logger().info("shutting down direct reference-SDK teleop")
            node.shutdown()
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
