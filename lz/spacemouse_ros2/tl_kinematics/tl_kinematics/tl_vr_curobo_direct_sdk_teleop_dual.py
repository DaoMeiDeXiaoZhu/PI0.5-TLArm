#!/usr/bin/env python3
"""Dual-arm VR teleop using cuRobo IK and the existing direct SDK bridge.

This is an intentionally parallel path.  It consumes the same VR topics and
publishes the same state topics as ``tl_vr_direct_sdk_teleop_dual.py`` but
does not modify or import the old IK execution path.  The SDK bridge class is
reused because it is only the already-proven Python-3.10 NRC worker boundary;
the IK solver and teleop node are new.

The first version uses cuRobo's kinematics-only URDF loader.  Collision sphere
fitting is not enabled until the TCB705 link geometry and self-collision model
have been checked separately.  This keeps a failed/over-conservative
collision model from becoming a surprise hardware stop during the comparison.
"""

from __future__ import annotations

import argparse
import json
import os
import queue
import subprocess
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
from scipy.spatial.transform import Rotation

import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import JointState
from std_msgs.msg import Float64MultiArray, UInt16

from tl_vr_direct_sdk_teleop_dual import ReferenceNrcBridge


DEFAULT_URDF = Path("/home/ubuntu/lz/spacemouse_ros2/tl_robot_description/urdf/dual_tcb705.urdf")
DEFAULT_SDK_DIR = Path(
    "/home/ubuntu/lz/22.07/TCB_SDK/example/天链机器人-机械臂SDK(Python)/Python/Linux/x86/2403_SDK_x86"
)
DEFAULT_SDK_PYTHON = Path("/home/ubuntu/miniconda3/envs/xrobotoolkit310/bin/python")

SERVO_VMAX = [60.0] * 7
SERVO_AMAX = [3000.0] * 7
SERVO_JMAX = [50000.0] * 7

# These match the existing direct-SDK path's hardware-side safety envelope.
JOINT_LIMITS_DEG = np.array(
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


def _float_array(values) -> np.ndarray:
    return np.asarray(list(values), dtype=np.float64)


def _load_reset_goal_deg(path: str) -> np.ndarray:
    reset_path = Path(path)
    with reset_path.open(encoding="utf-8") as stream:
        data = json.load(stream)
    values = data.get("positions_rad")
    if not isinstance(values, list) or len(values) != 7:
        raise ValueError(f"bad reset pose file: {reset_path}")
    return np.degrees(np.asarray([float(value) for value in values], dtype=np.float64))


@dataclass
class CuroboConfig:
    urdf_path: Path
    base_link: str
    tool_frame: str
    robot_config_path: Optional[Path]
    enable_self_collision: bool
    control_hz: float
    num_seeds: int
    use_cuda_graph: bool
    velocity_regularization_weight: float
    acceleration_regularization_weight: float
    position_tolerance: float
    orientation_tolerance: float


class CuroboIKBackend:
    """Small adapter from numpy/scipy poses to the cuRobo V2 API."""

    def __init__(self, cfg: CuroboConfig, logger) -> None:
        self.logger = logger
        self._cuda_lock = threading.RLock()
        try:
            import torch
            from curobo.inverse_kinematics import InverseKinematics, InverseKinematicsCfg
            from curobo.types import DeviceCfg, GoalToolPose, JointState as CuroboJointState
            from curobo.types import Pose
            from curobo.config_io import load_yaml
            # cuRobo V2 exposes common tensor types from ``curobo.types``
            # (a module), while RobotCfg lives in the internal types module.
            # ``curobo.types.robot`` is a v1-style package path and is not
            # valid for the checked-out V2 tree.
            from curobo._src.types.robot import RobotCfg
        except Exception as exc:  # pragma: no cover - depends on deployment env
            raise RuntimeError(
                "cuRobo import failed. Install/use the cuRobo environment before "
                f"starting the parallel VR path: {exc}"
            ) from exc

        if not torch.cuda.is_available():
            raise RuntimeError(
                "cuRobo VR path requires a working NVIDIA CUDA driver/GPU. "
                "The legacy VR launcher is unchanged and remains available."
            )

        self.torch = torch
        self.DeviceCfg = DeviceCfg
        self.GoalToolPose = GoalToolPose
        self.CuroboJointState = CuroboJointState
        self.Pose = Pose
        self._load_yaml = load_yaml
        self.device_cfg = DeviceCfg(device=torch.device("cuda", 0))
        if cfg.robot_config_path is not None:
            if not cfg.robot_config_path.is_file():
                raise FileNotFoundError(cfg.robot_config_path)
            robot_data = self._load_yaml(str(cfg.robot_config_path))
            robot_kinematics = robot_data.get(
                "kinematics",
                robot_data.get("robot_cfg", {}).get("kinematics", {}),
            )
            config_base = robot_kinematics.get("base_link")
            if config_base != cfg.base_link:
                raise RuntimeError(
                    f"{cfg.base_link}: collision config base_link={config_base!r}; "
                    "it must match the proven per-arm VR base frame"
                )
            robot_cfg = RobotCfg.create(
                robot_data,
                device_cfg=self.device_cfg,
                load_collision_spheres=bool(cfg.enable_self_collision),
            )
        else:
            robot_cfg = RobotCfg.from_basic(
                urdf_path=str(cfg.urdf_path),
                base_link=cfg.base_link,
                tool_frames=[cfg.tool_frame],
                device_cfg=self.device_cfg,
            )
        ik_cfg = InverseKinematicsCfg.create(
            robot=robot_cfg,
            num_seeds=max(1, int(cfg.num_seeds)),
            seed_solver_num_seeds=max(1, int(cfg.num_seeds)),
            max_batch_size=1,
            self_collision_check=bool(cfg.enable_self_collision),
            load_collision_spheres=bool(cfg.enable_self_collision),
            use_cuda_graph=bool(cfg.use_cuda_graph),
            optimization_dt=1.0 / max(1.0, float(cfg.control_hz)),
            velocity_regularization_weight=float(cfg.velocity_regularization_weight),
            acceleration_regularization_weight=float(cfg.acceleration_regularization_weight),
            position_tolerance=float(cfg.position_tolerance),
            orientation_tolerance=float(cfg.orientation_tolerance),
            success_requires_convergence=True,
        )
        self.solver = InverseKinematics(ik_cfg)
        self.joint_names = list(self.solver.kinematics.joint_names)
        if len(self.joint_names) != 7:
            raise RuntimeError(
                f"{cfg.base_link}: cuRobo found {len(self.joint_names)} active joints "
                f"({self.joint_names}), expected 7"
            )
        self.tool_frame = cfg.tool_frame
        self._last_log = 0.0

        self.logger.info(
            f"cuRobo ready: base={cfg.base_link}, tool={cfg.tool_frame}, "
            f"joints={self.joint_names}, seeds={cfg.num_seeds}, "
            f"cuda_graph={cfg.use_cuda_graph}, "
            f"self_collision={cfg.enable_self_collision}"
        )

    def _joint_state(self, q_rad: np.ndarray):
        return self.CuroboJointState.from_numpy(
            joint_names=self.joint_names,
            position=np.asarray(q_rad, dtype=np.float32).reshape(1, 7),
            device_cfg=self.device_cfg,
        )

    def _goal(self, position: np.ndarray, rotation: Rotation):
        # scipy returns xyzw; cuRobo Pose expects wxyz.
        xyzw = rotation.as_quat()
        wxyz = np.array([xyzw[3], xyzw[0], xyzw[1], xyzw[2]], dtype=np.float32)
        pose = self.Pose(
            position=self.torch.as_tensor(
                np.asarray(position, dtype=np.float32).reshape(1, 3),
                device=self.device_cfg.device,
            ),
            quaternion=self.torch.as_tensor(
                wxyz.reshape(1, 4), device=self.device_cfg.device
            ),
        )
        return self.GoalToolPose.from_poses(
            {self.tool_frame: pose}, ordered_tool_frames=[self.tool_frame], num_goalset=1
        )

    def solve(self, q_current_rad: np.ndarray, target_pos: np.ndarray, target_rot: Rotation):
        # The ROS timer and IK worker are different host threads.  Keep all
        # calls into one cuRobo solver serialized per arm.
        with self._cuda_lock:
            current = self._joint_state(q_current_rad)
            goal = self._goal(target_pos, target_rot)
            result = self.solver.solve_pose(
                goal_tool_poses=goal,
                current_state=current,
                return_seeds=1,
            )
            success = bool(result.success.reshape(-1)[0].item())
            if not success or result.js_solution is None:
                return None, {
                    "success": False,
                    "position_error": float(result.position_error.reshape(-1)[0].item()),
                    "rotation_error": float(result.rotation_error.reshape(-1)[0].item()),
                }
            q_next = result.js_solution.position.reshape(-1, 7)[0].detach().cpu().numpy()
            stats = {
                "success": True,
                "position_error": float(result.position_error.reshape(-1)[0].item()),
                "rotation_error": float(result.rotation_error.reshape(-1)[0].item()),
            }
            return q_next.astype(np.float64), stats

    def fk(self, q_rad: np.ndarray) -> tuple[np.ndarray, Rotation]:
        with self._cuda_lock:
            state = self._joint_state(q_rad)
            kin = self.solver.compute_kinematics(state)
            pose = kin.tool_poses.get_link_pose(self.tool_frame)
            position = pose.position.reshape(-1, 3)[0].detach().cpu().numpy().astype(np.float64)
            wxyz = pose.quaternion.reshape(-1, 4)[0].detach().cpu().numpy().astype(np.float64)
            rotation = Rotation.from_quat([wxyz[1], wxyz[2], wxyz[3], wxyz[0]])
            return position, rotation

    def close(self) -> None:
        with self._cuda_lock:
            destroy = getattr(self.solver, "destroy", None)
            if destroy is not None:
                destroy()


class CuroboReferenceNrcBridge(ReferenceNrcBridge):
    """Use the existing NRC worker with a clean SDK-only process environment.

    The cuRobo ROS process has ROS and CUDA runtime paths in its environment.
    The old bridge forwarded all of those variables to the Python-3.10 SDK
    worker.  This parallel bridge keeps only the SDK Python/site environment
    and the SDK directory in the child process, reducing C/C++ runtime symbol
    collisions without changing the old bridge.
    """

    def __init__(self, sdk_python: Path, sdk_dir: Path) -> None:
        worker_path = Path(__file__).with_name("tl_reference_nrc_servoj_worker.py")
        if not sdk_python.is_file():
            raise FileNotFoundError(f"SDK Python not found: {sdk_python}")
        if not sdk_dir.is_dir():
            raise FileNotFoundError(f"reference SDK dir not found: {sdk_dir}")

        sdk_python_lib = sdk_python.parent.parent / "lib"
        env: dict[str, str] = {}
        for key in ("HOME", "PATH", "USER", "LANG", "LC_ALL", "TMPDIR"):
            value = os.environ.get(key)
            if value:
                env[key] = value
        env["PYTHONPATH"] = str(sdk_dir)
        env["PYTHONUNBUFFERED"] = "1"
        env["LD_LIBRARY_PATH"] = os.pathsep.join((str(sdk_python_lib), str(sdk_dir)))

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


@dataclass
class ArmConfig:
    side: str
    ip: str
    base_link: str
    tool_frame: str
    vr_topic: str
    gripper_topic: str
    reset_topic: str
    reset_pose_file: Path


class CuroboArm:
    def __init__(self, node: Node, cfg: ArmConfig, common, bridge: ReferenceNrcBridge):
        self.node = node
        self.cfg = cfg
        self.common = common
        self.bridge = bridge
        self._running = True
        self._q_lock = threading.Lock()
        self._vr_lock = threading.Lock()
        self._log_last: dict[str, float] = {}
        self._reset_thread: Optional[threading.Thread] = None
        self._blocked_until = 0.0
        self._latest_vr_pos: Optional[np.ndarray] = None
        self._latest_vr_rot: Optional[Rotation] = None
        self._latest_active = False
        self._last_active = 0.0
        self._ref_controller_pos: Optional[np.ndarray] = None
        self._ref_controller_rot: Optional[Rotation] = None
        self._ref_ee_pos: Optional[np.ndarray] = None
        self._ref_ee_rot: Optional[Rotation] = None
        self._filtered_pos: Optional[np.ndarray] = None
        self._filtered_rot: Optional[Rotation] = None
        self.q_current_deg = np.zeros(7, dtype=np.float64)
        self.q_current_rad = np.zeros(7, dtype=np.float64)
        self.last_commanded_pos: Optional[np.ndarray] = None
        self.last_commanded_rot: Optional[Rotation] = None
        self.goal_queue: queue.Queue[tuple[float, np.ndarray, Rotation]] = queue.Queue(maxsize=2)
        self.reset_goal_deg = _load_reset_goal_deg(str(cfg.reset_pose_file))
        backend_cfg = CuroboConfig(
            urdf_path=common.urdf_path,
            base_link=cfg.base_link,
            tool_frame=cfg.tool_frame,
            robot_config_path=(
                common.left_collision_config
                if cfg.side == "left"
                else common.right_collision_config
            ),
            enable_self_collision=common.enable_self_collision,
            control_hz=common.control_hz,
            num_seeds=common.num_seeds,
            use_cuda_graph=common.use_cuda_graph,
            velocity_regularization_weight=common.velocity_regularization_weight,
            acceleration_regularization_weight=common.acceleration_regularization_weight,
            position_tolerance=common.position_tolerance,
            orientation_tolerance=common.orientation_tolerance,
        )
        self.backend = CuroboIKBackend(backend_cfg, node.get_logger())

        q_deg = self.bridge.init_arm(cfg.side, cfg.ip, common.speed)
        self._set_q(q_deg)
        self._ref_ee_pos, self._ref_ee_rot = self.backend.fk(self.q_current_rad)
        self.last_commanded_pos = self._ref_ee_pos.copy()
        self.last_commanded_rot = Rotation.from_matrix(self._ref_ee_rot.as_matrix())

        self.gripper_pub = node.create_publisher(UInt16, cfg.gripper_topic, 1)
        self.vr_sub = node.create_subscription(
            Float64MultiArray, cfg.vr_topic, self._vr_callback, qos_profile_sensor_data
        )
        self.reset_sub = node.create_subscription(UInt16, cfg.reset_topic, self._reset_callback, 1)
        self.timer = node.create_timer(1.0 / max(1.0, common.control_hz), self._control_timer)
        self.worker = threading.Thread(target=self._ik_worker, daemon=True)
        self.worker.start()
        node.get_logger().info(f"[{cfg.side}] cuRobo VR arm anchored at q={q_deg.round(3).tolist()}")

    def _set_q(self, q_deg: np.ndarray) -> None:
        q_deg = np.asarray(q_deg, dtype=np.float64).reshape(7)
        with self._q_lock:
            self.q_current_deg = q_deg.copy()
            self.q_current_rad = np.radians(q_deg)

    def _throttle(self, level: str, period: float, message: str, key: str) -> None:
        now = time.monotonic()
        if now - self._log_last.get(key, 0.0) < period:
            return
        self._log_last[key] = now
        # rclpy Jazzy binds the severity to the caller location.  Calling
        # ``getattr(logger, level)`` from this one line can therefore make a
        # later INFO/WARN call raise ``Logger severity cannot be changed``.
        # Keep each severity at its own source location and never let logging
        # take down the IK worker.
        text = f"[{self.cfg.side}] {message}"
        try:
            if level in ("warn", "warning"):
                self.node.get_logger().warning(text)
            elif level == "error":
                self.node.get_logger().error(text)
            elif level == "debug":
                self.node.get_logger().debug(text)
            else:
                self.node.get_logger().info(text)
        except Exception as exc:
            print(f"[curobo vr] logging failed: {exc}; {text}", flush=True)

    def _reset_anchors(self) -> None:
        with self._vr_lock:
            self._latest_active = False
            self._latest_vr_pos = None
            self._latest_vr_rot = None
        self._ref_controller_pos = None
        self._ref_controller_rot = None
        self._filtered_pos = None
        self._filtered_rot = None
        self._ref_ee_pos = None
        self._ref_ee_rot = None
        self.last_commanded_pos = None
        self.last_commanded_rot = None
        while True:
            try:
                self.goal_queue.get_nowait()
                self.goal_queue.task_done()
            except queue.Empty:
                break

    def _vr_callback(self, msg: Float64MultiArray) -> None:
        data = _float_array(msg.data)
        if data.size < 9:
            self._throttle("warn", 2.0, f"VR message too short: {data.size}", "short")
            return
        grip = float(data[7])
        active = bool(float(data[8]) > 0.5)
        if grip >= 0.0:
            self.gripper_pub.publish(UInt16(data=1 if grip > 0.5 else 0))
        if not active:
            with self._vr_lock:
                self._latest_active = False
            if time.monotonic() - self._last_active >= self.common.active_release_grace_sec:
                self._reset_anchors()
            return

        quat = np.asarray(data[3:7], dtype=np.float64)
        norm = float(np.linalg.norm(quat))
        if norm <= 1.0e-9:
            self._reset_anchors()
            return
        with self._vr_lock:
            self._latest_vr_pos = np.asarray(data[:3], dtype=np.float64)
            self._latest_vr_rot = Rotation.from_quat(quat / norm)
            self._latest_active = True
            self._last_active = time.monotonic()

    def _current_ee(self) -> tuple[np.ndarray, Rotation]:
        with self._q_lock:
            q = self.q_current_rad.copy()
        return self.backend.fk(q)

    def _set_reference(self, controller_pos: np.ndarray, controller_rot: Rotation) -> bool:
        try:
            ee_pos, ee_rot = self._current_ee()
        except Exception as exc:
            self._throttle("warn", 1.0, f"failed to anchor VR: {exc}", "anchor")
            return False
        self._ref_controller_pos = controller_pos.copy()
        self._ref_controller_rot = Rotation.from_matrix(controller_rot.as_matrix())
        self._ref_ee_pos = ee_pos.copy()
        self._ref_ee_rot = Rotation.from_matrix(ee_rot.as_matrix())
        self.last_commanded_pos = ee_pos.copy()
        self.last_commanded_rot = Rotation.from_matrix(ee_rot.as_matrix())
        self.node.get_logger().info(f"[{self.cfg.side}] cuRobo VR reference anchored at {ee_pos.round(4).tolist()}")
        return True

    def _filter(self, pos: np.ndarray, rot: Rotation) -> tuple[np.ndarray, Rotation]:
        alpha = float(np.clip(self.common.pose_lowpass_alpha, 0.0, 1.0))
        if alpha >= 1.0 or self._filtered_pos is None or self._filtered_rot is None:
            self._filtered_pos = pos.copy()
            self._filtered_rot = Rotation.from_matrix(rot.as_matrix())
            return pos, rot
        filtered_pos = (1.0 - alpha) * self._filtered_pos + alpha * pos
        delta = (rot * self._filtered_rot.inv()).as_rotvec()
        filtered_rot = Rotation.from_rotvec(alpha * delta) * self._filtered_rot
        self._filtered_pos = filtered_pos.copy()
        self._filtered_rot = Rotation.from_matrix(filtered_rot.as_matrix())
        return filtered_pos, filtered_rot

    def _control_timer(self) -> None:
        if time.monotonic() < self._blocked_until:
            return
        with self._vr_lock:
            active = self._latest_active
            pos = None if self._latest_vr_pos is None else self._latest_vr_pos.copy()
            rot = None if self._latest_vr_rot is None else Rotation.from_matrix(self._latest_vr_rot.as_matrix())
        if not active or pos is None or rot is None:
            return
        pos, rot = self._filter(pos, rot)
        if self._ref_controller_pos is None or self._ref_controller_rot is None:
            self._set_reference(pos, rot)
            return
        if self._ref_ee_pos is None or self._ref_ee_rot is None:
            return

        target_pos = self._ref_ee_pos + (pos - self._ref_controller_pos) * self.common.translation_scale
        delta_rot = (rot * self._ref_controller_rot.inv()).as_rotvec() * self.common.rotation_scale
        target_rot = Rotation.from_rotvec(delta_rot) * self._ref_ee_rot

        if self.last_commanded_pos is not None:
            step = target_pos - self.last_commanded_pos
            step_norm = float(np.linalg.norm(step))
            if self.common.target_max_step_m > 0.0 and step_norm > self.common.target_max_step_m:
                target_pos = self.last_commanded_pos + step * (self.common.target_max_step_m / step_norm)
        if self.last_commanded_rot is not None:
            rotvec = (target_rot * self.last_commanded_rot.inv()).as_rotvec()
            angle = float(np.linalg.norm(rotvec))
            if self.common.target_max_rot_step_rad > 0.0 and angle > self.common.target_max_rot_step_rad:
                target_rot = Rotation.from_rotvec(
                    rotvec * (self.common.target_max_rot_step_rad / angle)
                ) * self.last_commanded_rot

        self.last_commanded_pos = target_pos.copy()
        self.last_commanded_rot = Rotation.from_matrix(target_rot.as_matrix())
        try:
            while self.goal_queue.full():
                self.goal_queue.get_nowait()
                self.goal_queue.task_done()
            self.goal_queue.put_nowait((time.time(), target_pos, target_rot))
        except queue.Full:
            pass

    def _ik_worker(self) -> None:
        while self._running and rclpy.ok():
            try:
                enqueue_time, target_pos, target_rot = self.goal_queue.get(timeout=1.0)
            except queue.Empty:
                continue
            try:
                with self._q_lock:
                    q_cur = self.q_current_rad.copy()
                q_next, stats = self.backend.solve(q_cur, target_pos, target_rot)
                if q_next is None:
                    self._throttle(
                        "warn",
                        1.0,
                        "cuRobo IK failed "
                        f"wait={(time.time() - enqueue_time) * 1000.0:.1f}ms "
                        f"pos_err={stats['position_error'] * 1000.0:.2f}mm "
                        f"rot_err={stats['rotation_error']:.4f}rad",
                        "ik_fail",
                    )
                    continue
                q_next_deg = np.degrees(q_next)
                with self._q_lock:
                    q_cur_deg = self.q_current_deg.copy()
                delta = q_next_deg - q_cur_deg
                max_delta = float(np.max(np.abs(delta)))
                if not np.all(q_next_deg >= JOINT_LIMITS_DEG[:, 0]) or not np.all(q_next_deg <= JOINT_LIMITS_DEG[:, 1]):
                    self._throttle("warn", 1.0, f"cuRobo solution outside hardware limits: {q_next_deg.round(1).tolist()}", "limits")
                    continue
                if self.common.joint_max_step_deg > 0.0 and max_delta > self.common.joint_max_step_deg:
                    q_next_deg = q_cur_deg + np.clip(delta, -self.common.joint_max_step_deg, self.common.joint_max_step_deg)
                ret = self.bridge.servo_j(self.cfg.side, q_next_deg)
                self._set_q(q_next_deg)
                self._throttle(
                    "info",
                    1.0,
                    f"cuRobo servoJ ret={ret} max_dq={max_delta:.2f}deg "
                    f"pos_err={stats['position_error'] * 1000.0:.2f}mm "
                    f"rot_err={stats['rotation_error']:.4f}rad",
                    "sent",
                )
            except Exception as exc:
                self._throttle("warn", 1.0, f"cuRobo worker error: {exc}", "worker")
            finally:
                self.goal_queue.task_done()

    def _reset_callback(self, msg: UInt16) -> None:
        if int(msg.data) != 1 or (self._reset_thread and self._reset_thread.is_alive()):
            return
        self._reset_thread = threading.Thread(target=self._reset_trajectory, daemon=True)
        self._reset_thread.start()

    def _reset_trajectory(self) -> None:
        self._blocked_until = time.monotonic() + self.common.reset_duration_sec + 0.1
        self._reset_anchors()
        with self._q_lock:
            start = self.q_current_deg.copy()
        duration = max(0.1, self.common.reset_duration_sec)
        period = 1.0 / max(1.0, self.common.reset_hz)
        started = time.monotonic()
        try:
            while self._running:
                alpha = min(1.0, (time.monotonic() - started) / duration)
                q = start + alpha * (self.reset_goal_deg - start)
                self.bridge.servo_j(self.cfg.side, q)
                self._set_q(q)
                if alpha >= 1.0:
                    break
                time.sleep(period)
            self._set_q(self.bridge.get_q(self.cfg.side))
            self.node.get_logger().info(f"[{self.cfg.side}] cuRobo VR reset finished")
        except Exception as exc:
            self.node.get_logger().error(f"[{self.cfg.side}] reset failed: {exc}")
        finally:
            self._blocked_until = 0.0

    def state_snapshot(self) -> tuple[np.ndarray, np.ndarray] | None:
        with self._q_lock:
            q = self.q_current_rad.copy()
        try:
            pos, rot = self.backend.fk(q)
        except Exception as exc:
            self._throttle("warn", 1.0, f"state FK failed: {exc}", "state_fk")
            return None
        return q, np.concatenate((pos, rot.as_quat()))

    def shutdown(self) -> None:
        self._running = False
        self.backend.close()


@dataclass
class TeleopConfig:
    left_ip: str
    right_ip: str
    urdf_path: Path
    left_collision_config: Optional[Path]
    right_collision_config: Optional[Path]
    enable_self_collision: bool
    sdk_dir: Path
    sdk_python: Path
    speed: int
    control_hz: float
    state_publish_hz: float
    num_seeds: int
    use_cuda_graph: bool
    velocity_regularization_weight: float
    acceleration_regularization_weight: float
    position_tolerance: float
    orientation_tolerance: float
    active_release_grace_sec: float
    translation_scale: float
    rotation_scale: float
    pose_lowpass_alpha: float
    target_max_step_m: float
    target_max_rot_step_rad: float
    joint_max_step_deg: float
    reset_duration_sec: float
    reset_hz: float


class CuroboVrNode(Node):
    def __init__(self, cfg: TeleopConfig) -> None:
        super().__init__("tlibot_vr_curobo_direct_sdk_teleop_dual")
        if not cfg.urdf_path.is_file():
            raise FileNotFoundError(cfg.urdf_path)
        if cfg.enable_self_collision:
            for side, path in (
                ("left", cfg.left_collision_config),
                ("right", cfg.right_collision_config),
            ):
                if path is None or not path.is_file():
                    raise FileNotFoundError(
                        f"{side} collision config is required when self-collision is enabled: {path}"
                    )
        bridge = CuroboReferenceNrcBridge(cfg.sdk_python, cfg.sdk_dir)
        self.bridge = bridge
        try:
            self.left = CuroboArm(
                self,
                ArmConfig(
                    "left", cfg.left_ip, "left_tl_robot_link0", "left_tl_robot_link_end",
                    "/left/rollout/vr_controller_pose_raw", "/fd_robot/fd_gripper_left",
                    "/fd_robot/reset_cmd_single_left",
                    Path("/home/ubuntu/lz/spacemouse_ros2/tl_kinematics/config/reset_pose_left.json"),
                ),
                cfg,
                bridge,
            )
            self.right = CuroboArm(
                self,
                ArmConfig(
                    "right", cfg.right_ip, "right_tl_robot_link0", "right_tl_robot_link_end",
                    "/right/rollout/vr_controller_pose_raw", "/fd_robot/fd_gripper_right",
                    "/fd_robot/reset_cmd_single_right",
                    Path("/home/ubuntu/lz/spacemouse_ros2/tl_kinematics/config/reset_pose_right.json"),
                ),
                cfg,
                bridge,
            )
        except Exception:
            bridge.shutdown()
            raise

        self.joint_pub = self.create_publisher(JointState, "/tlibot_vr_direct_sdk/current_joint_states", 10)
        self.left_pose_pub = self.create_publisher(Float64MultiArray, "/tlibot_vr_direct_sdk/arm_pose_left", 10)
        self.right_pose_pub = self.create_publisher(Float64MultiArray, "/tlibot_vr_direct_sdk/arm_pose_right", 10)
        self._joint_names = [f"left_tl_robot_joint{i}" for i in range(1, 8)] + [
            f"right_tl_robot_joint{i}" for i in range(1, 8)
        ]
        self.state_timer = self.create_timer(
            1.0 / max(1.0, cfg.state_publish_hz), self._publish_state
        )
        self.get_logger().warn(
            "cuRobo VR direct-SDK path is active. Do not run the legacy direct-SDK "
            "VR launcher or tl_driver at the same time."
        )
        self.get_logger().info(
            f"cuRobo IK: seeds={cfg.num_seeds}, velocity_reg={cfg.velocity_regularization_weight:g}, "
            f"acceleration_reg={cfg.acceleration_regularization_weight:g}, "
            f"control={cfg.control_hz:g}Hz, state={cfg.state_publish_hz:g}Hz"
        )

    def _publish_state(self) -> None:
        left = self.left.state_snapshot()
        right = self.right.state_snapshot()
        if left is None or right is None:
            return
        left_q, left_pose = left
        right_q, right_pose = right
        stamp = self.get_clock().now().to_msg()
        joint = JointState()
        joint.header.stamp = stamp
        joint.name = list(self._joint_names)
        joint.position = np.concatenate((left_q, right_q)).astype(float).tolist()
        self.joint_pub.publish(joint)
        left_msg = Float64MultiArray()
        left_msg.data = left_pose.astype(float).tolist()
        self.left_pose_pub.publish(left_msg)
        right_msg = Float64MultiArray()
        right_msg.data = right_pose.astype(float).tolist()
        self.right_pose_pub.publish(right_msg)

    def shutdown(self) -> None:
        self.left.shutdown()
        self.right.shutdown()
        self.bridge.shutdown()


def _as_bool(value: str) -> bool:
    return value.strip().lower() in {"1", "true", "yes", "on"}


def _optional_env_path(name: str) -> Optional[Path]:
    value = os.environ.get(name, "").strip()
    return Path(value) if value else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Parallel dual-arm VR teleop using cuRobo IK.")
    parser.add_argument("--left-ip", default=os.environ.get("TLIBOT_LEFT_IP", "192.0.2.14"))
    parser.add_argument("--right-ip", default=os.environ.get("TLIBOT_RIGHT_IP", "192.0.2.13"))
    parser.add_argument("--urdf", type=Path, default=Path(os.environ.get("CUROBO_VR_URDF", str(DEFAULT_URDF))))
    parser.add_argument(
        "--left-collision-config",
        type=Path,
        default=_optional_env_path("CUROBO_VR_LEFT_COLLISION_CONFIG"),
    )
    parser.add_argument(
        "--right-collision-config",
        type=Path,
        default=_optional_env_path("CUROBO_VR_RIGHT_COLLISION_CONFIG"),
    )
    parser.add_argument(
        "--enable-self-collision",
        type=_as_bool,
        default=_as_bool(os.environ.get("CUROBO_VR_ENABLE_SELF_COLLISION", "0")),
        help="Enable the optional per-arm collision-sphere configs; disabled by default.",
    )
    parser.add_argument("--sdk-dir", type=Path, default=Path(os.environ.get("TL_REFERENCE_NRC_SDK_DIR", str(DEFAULT_SDK_DIR))))
    parser.add_argument("--sdk-python", type=Path, default=Path(os.environ.get("TL_REFERENCE_SDK_PYTHON", str(DEFAULT_SDK_PYTHON))))
    parser.add_argument("--speed", type=int, default=int(os.environ.get("CUROBO_VR_SPEED", "60")))
    parser.add_argument("--control-hz", type=float, default=float(os.environ.get("CUROBO_VR_CONTROL_HZ", "90")))
    parser.add_argument("--state-publish-hz", type=float, default=float(os.environ.get("CUROBO_VR_STATE_PUBLISH_HZ", "90")))
    parser.add_argument("--num-seeds", type=int, default=int(os.environ.get("CUROBO_VR_NUM_SEEDS", "4")))
    parser.add_argument(
        "--use-cuda-graph",
        type=_as_bool,
        default=_as_bool(os.environ.get("CUROBO_VR_USE_CUDA_GRAPH", "0")),
        help="Use CUDA graph capture. Disabled by default because ROS state and IK run on different threads.",
    )
    parser.add_argument("--velocity-regularization-weight", type=float, default=float(os.environ.get("CUROBO_VR_VELOCITY_REG", "1.0")))
    parser.add_argument("--acceleration-regularization-weight", type=float, default=float(os.environ.get("CUROBO_VR_ACCELERATION_REG", "10.0")))
    parser.add_argument("--position-tolerance", type=float, default=float(os.environ.get("CUROBO_VR_POSITION_TOLERANCE", "0.003")))
    parser.add_argument("--orientation-tolerance", type=float, default=float(os.environ.get("CUROBO_VR_ORIENTATION_TOLERANCE", "0.05")))
    parser.add_argument("--active-release-grace-sec", type=float, default=float(os.environ.get("CUROBO_VR_ACTIVE_RELEASE_GRACE_SEC", "0.25")))
    parser.add_argument("--translation-scale", type=float, default=float(os.environ.get("CUROBO_VR_TRANSLATION_SCALE", "1.0")))
    parser.add_argument("--rotation-scale", type=float, default=float(os.environ.get("CUROBO_VR_ROTATION_SCALE", "0.5")))
    parser.add_argument("--pose-lowpass-alpha", type=float, default=float(os.environ.get("CUROBO_VR_POSE_LOWPASS_ALPHA", "0.45")))
    parser.add_argument("--target-max-step-m", type=float, default=float(os.environ.get("CUROBO_VR_TARGET_MAX_STEP_M", "0.015")))
    parser.add_argument("--target-max-rot-step-rad", type=float, default=float(os.environ.get("CUROBO_VR_TARGET_MAX_ROT_STEP_RAD", "0.10")))
    parser.add_argument("--joint-max-step-deg", type=float, default=float(os.environ.get("CUROBO_VR_JOINT_MAX_STEP_DEG", "5.0")))
    parser.add_argument("--reset-duration-sec", type=float, default=float(os.environ.get("CUROBO_VR_RESET_DURATION_SEC", "10.0")))
    parser.add_argument("--reset-hz", type=float, default=float(os.environ.get("CUROBO_VR_RESET_HZ", "90.0")))
    args = parser.parse_args()

    cfg = TeleopConfig(
        left_ip=args.left_ip,
        right_ip=args.right_ip,
        urdf_path=args.urdf.expanduser().resolve(),
        left_collision_config=(
            args.left_collision_config.expanduser().resolve()
            if args.left_collision_config is not None
            else None
        ),
        right_collision_config=(
            args.right_collision_config.expanduser().resolve()
            if args.right_collision_config is not None
            else None
        ),
        enable_self_collision=args.enable_self_collision,
        sdk_dir=args.sdk_dir.expanduser().resolve(),
        sdk_python=args.sdk_python.expanduser().resolve(),
        speed=args.speed,
        control_hz=args.control_hz,
        state_publish_hz=args.state_publish_hz,
        num_seeds=max(1, args.num_seeds),
        use_cuda_graph=args.use_cuda_graph,
        velocity_regularization_weight=args.velocity_regularization_weight,
        acceleration_regularization_weight=args.acceleration_regularization_weight,
        position_tolerance=args.position_tolerance,
        orientation_tolerance=args.orientation_tolerance,
        active_release_grace_sec=max(0.0, args.active_release_grace_sec),
        translation_scale=args.translation_scale,
        rotation_scale=args.rotation_scale,
        pose_lowpass_alpha=args.pose_lowpass_alpha,
        target_max_step_m=args.target_max_step_m,
        target_max_rot_step_rad=args.target_max_rot_step_rad,
        joint_max_step_deg=args.joint_max_step_deg,
        reset_duration_sec=args.reset_duration_sec,
        reset_hz=args.reset_hz,
    )
    os.environ.setdefault("ROS_LOG_DIR", "/tmp/ros-log")
    rclpy.init()
    node: Optional[CuroboVrNode] = None
    try:
        node = CuroboVrNode(cfg)
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.get_logger().info("shutting down cuRobo VR teleop")
            node.shutdown()
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
