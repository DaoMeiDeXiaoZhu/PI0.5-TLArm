#!/usr/bin/env python3
"""ROS target ingress for replay/VR capture through unified LocalMotion.

Accepted joint target topics (radians):
  /left|right/rollout/joint_position_absolute_raw  [q1..q7, grip, active]
  /tcb705_local_motion/left|right_joint_target     [q1..q7, active]

Accepted HDF5 EEF replay topics (metres/radians):
  /left|right/rollout/eef_pose_absolute_raw
      [x, y, z, roll, pitch, yaw, grip, active]

EEF replay uses the recorded fixed-axis xyz RPY contract.  It is converted to
quaternion wxyz, step-limited, solved by CuRobo IK, then routed through the
same joint low-pass, cubic interpolation, exact-point CuRobo gate, and sole SDK
writer as every other LocalMotion input.

The bridge owns both NRC arm connections.  Existing camera/capture and Pika
gripper processes remain separate and must not open the arm SDK ports.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np

ROS_DISTRO = os.environ.get("ROS_DISTRO", "jazzy")
ROS_SITE = Path(f"/opt/ros/{ROS_DISTRO}/lib/python3.12/site-packages")
if ROS_SITE.is_dir() and str(ROS_SITE) not in sys.path:
    sys.path.insert(0, str(ROS_SITE))

import rclpy  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import qos_profile_sensor_data  # noqa: E402
from sensor_msgs.msg import JointState  # noqa: E402
from std_msgs.msg import Float64MultiArray  # noqa: E402

from tcb705_dual_sdk_infer.common import load_config  # noqa: E402
from tcb705_dual_sdk_infer.local_motion_control import (  # noqa: E402
    LocalMotionConfig,
    LocalMotionController,
)
from tcb705_dual_sdk_infer.trajectory_smoothing import (  # noqa: E402
    limit_joint_action_from_reference,
)


class JsonWorker:
    def __init__(self, command: list[str], environment: dict[str, str]) -> None:
        self.process = subprocess.Popen(
            command,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            text=True,
            bufsize=1,
            env=environment,
        )
        self._request_id = 0
        self._lock = threading.Lock()

    def call(self, command: str, **payload: Any) -> dict[str, Any]:
        with self._lock:
            if self.process.stdin is None or self.process.stdout is None:
                raise RuntimeError("worker pipes unavailable")
            self._request_id += 1
            request = {"id": self._request_id, "command": command, **payload}
            self.process.stdin.write(json.dumps(request) + "\n")
            self.process.stdin.flush()
            line = self.process.stdout.readline()
            if not line:
                raise RuntimeError(
                    f"worker {command} exited unexpectedly: {self.process.poll()}"
                )
            response = json.loads(line)
            if response.get("id") != self._request_id or not response.get("ok"):
                raise RuntimeError(
                    f"worker {command} failed: {response.get('error', response)}"
                )
            return dict(response["result"])

    def close(self) -> None:
        try:
            if self.process.poll() is None:
                self.call("shutdown")
        except Exception:
            pass
        if self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=3.0)
            except subprocess.TimeoutExpired:
                self.process.kill()


class JointTargetMux:
    """Merge asynchronous left/right producers without creating two writers."""

    def __init__(self, initial_action: np.ndarray, stale_timeout_sec: float) -> None:
        self.target = np.asarray(initial_action, dtype=np.float64).reshape(16).copy()
        self.stale_timeout_sec = max(0.02, float(stale_timeout_sec))
        self.last_active = {"left": float("-inf"), "right": float("-inf")}
        self.explicit_active = {"left": False, "right": False}

    def update(self, side: str, joints_rad: Any, active: bool, now: float) -> None:
        joints = np.asarray(joints_rad, dtype=np.float64)
        if joints.shape != (7,) or not np.all(np.isfinite(joints)):
            raise ValueError(f"{side} target must be finite [7]")
        start = 0 if side == "left" else 8
        if active:
            self.target[start : start + 7] = joints
            self.last_active[side] = float(now)
        self.explicit_active[side] = bool(active)

    def active_sides(self, now: float) -> list[str]:
        return [
            side
            for side in ("left", "right")
            if self.explicit_active[side]
            and float(now) - self.last_active[side] <= self.stale_timeout_sec
        ]

    def rebase_inactive_sides(self, measured: np.ndarray, active_sides: list[str]) -> None:
        measured = np.asarray(measured, dtype=np.float64).reshape(16)
        for side, start in (("left", 0), ("right", 8)):
            if side not in active_sides:
                self.target[start : start + 7] = measured[start : start + 7]


def quaternion_wxyz_from_rpy_xyz(rpy: Any) -> np.ndarray:
    """Match scipy Rotation.from_euler("xyz", rpy), without a SciPy runtime."""
    roll, pitch, yaw = np.asarray(rpy, dtype=np.float64).reshape(3)
    if not np.all(np.isfinite((roll, pitch, yaw))):
        raise ValueError("RPY target must be finite")
    cr, sr = np.cos(roll * 0.5), np.sin(roll * 0.5)
    cp, sp = np.cos(pitch * 0.5), np.sin(pitch * 0.5)
    cy, sy = np.cos(yaw * 0.5), np.sin(yaw * 0.5)
    quaternion = np.asarray(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ],
        dtype=np.float64,
    )
    return quaternion / np.linalg.norm(quaternion)


def _normalize_wxyz(quaternion: Any) -> np.ndarray:
    result = np.asarray(quaternion, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(result))
    if not np.all(np.isfinite(result)) or norm <= 1.0e-8:
        raise ValueError("quaternion must be finite and nonzero")
    return result / norm


def _slerp_wxyz(current: Any, target: Any, fraction: float) -> np.ndarray:
    current_q = _normalize_wxyz(current)
    target_q = _normalize_wxyz(target)
    dot = float(np.dot(current_q, target_q))
    if dot < 0.0:
        target_q = -target_q
        dot = -dot
    dot = float(np.clip(dot, -1.0, 1.0))
    fraction = float(np.clip(fraction, 0.0, 1.0))
    if dot > 0.9995:
        return _normalize_wxyz(current_q + fraction * (target_q - current_q))
    angle = float(np.arccos(dot))
    scale = np.sin(angle)
    return _normalize_wxyz(
        np.sin((1.0 - fraction) * angle) / scale * current_q
        + np.sin(fraction * angle) / scale * target_q
    )


def limit_eef_action_from_reference(
    target: Any,
    reference: Any,
    max_position_step_m: float,
    max_rotation_step_rad: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Limit a dual EEF target with one scale so both arms stay synchronized."""
    target_array = np.asarray(target, dtype=np.float64).reshape(16).copy()
    reference_array = np.asarray(reference, dtype=np.float64).reshape(16)
    if not np.all(np.isfinite(target_array)) or not np.all(np.isfinite(reference_array)):
        raise ValueError("EEF target/reference must be finite [16]")
    details: dict[str, Any] = {}
    scales: list[float] = []
    for side, start in (("left", 0), ("right", 8)):
        target_array[start + 3 : start + 7] = _normalize_wxyz(
            target_array[start + 3 : start + 7]
        )
        current_q = _normalize_wxyz(reference_array[start + 3 : start + 7])
        target_q = target_array[start + 3 : start + 7]
        position_step = float(
            np.linalg.norm(target_array[start : start + 3] - reference_array[start : start + 3])
        )
        rotation_step = float(
            2.0 * np.arccos(np.clip(abs(float(np.dot(current_q, target_q))), 0.0, 1.0))
        )
        scale = 1.0
        if max_position_step_m > 0.0 and position_step > max_position_step_m:
            scale = min(scale, max_position_step_m / position_step)
        if max_rotation_step_rad > 0.0 and rotation_step > max_rotation_step_rad:
            scale = min(scale, max_rotation_step_rad / rotation_step)
        details[side] = {
            "position_step_m": position_step,
            "rotation_step_rad": rotation_step,
            "scale": scale,
        }
        scales.append(scale)
    global_scale = min(scales)
    if global_scale < 1.0:
        for _side, start in (("left", 0), ("right", 8)):
            target_array[start : start + 3] = (
                reference_array[start : start + 3]
                + global_scale
                * (target_array[start : start + 3] - reference_array[start : start + 3])
            )
            target_array[start + 3 : start + 7] = _slerp_wxyz(
                reference_array[start + 3 : start + 7],
                target_array[start + 3 : start + 7],
                global_scale,
            )
    target_array[[7, 15]] = np.clip(target_array[[7, 15]], 0.0, 1.0)
    details["global_scale"] = global_scale
    return target_array, details


def eef_state_from_fk(fk: dict[str, Any], joint_state: Any) -> np.ndarray:
    joint_array = np.asarray(joint_state, dtype=np.float64).reshape(16)
    result: list[float] = []
    for side, grip_index in (("left", 7), ("right", 15)):
        pose = fk[side]
        position = np.asarray(pose["position_m"], dtype=np.float64).reshape(3)
        quaternion = _normalize_wxyz(pose["quaternion_wxyz"])
        if not np.all(np.isfinite(position)):
            raise ValueError(f"invalid {side} CuRobo FK position")
        result.extend(position.tolist())
        result.extend(quaternion.tolist())
        result.append(float(np.clip(joint_array[grip_index], 0.0, 1.0)))
    return np.asarray(result, dtype=np.float64)


class EefTargetMux:
    """Merge asynchronous HDF5 xyz+RPY targets and track new target frames."""

    def __init__(self, initial_eef: Any, stale_timeout_sec: float) -> None:
        self.target = np.asarray(initial_eef, dtype=np.float64).reshape(16).copy()
        self.stale_timeout_sec = max(0.02, float(stale_timeout_sec))
        self.last_active = {"left": float("-inf"), "right": float("-inf")}
        self.explicit_active = {"left": False, "right": False}
        self.generation = 0
        self.side_generation = {"left": 0, "right": 0}

    def update(self, side: str, xyz_rpy: Any, grip: float, active: bool, now: float) -> None:
        values = np.asarray(xyz_rpy, dtype=np.float64).reshape(6)
        if not np.all(np.isfinite(values)) or not np.isfinite(grip):
            raise ValueError(f"{side} EEF target must be finite xyz+RPY+grip")
        start = 0 if side == "left" else 8
        if active:
            self.target[start : start + 3] = values[:3]
            self.target[start + 3 : start + 7] = quaternion_wxyz_from_rpy_xyz(values[3:6])
            self.target[start + 7] = float(np.clip(grip, 0.0, 1.0))
            self.last_active[side] = float(now)
            self.generation += 1
            self.side_generation[side] += 1
        self.explicit_active[side] = bool(active)

    def active_sides(self, now: float) -> list[str]:
        return [
            side
            for side in ("left", "right")
            if self.explicit_active[side]
            and float(now) - self.last_active[side] <= self.stale_timeout_sec
        ]

    def rebase_inactive_sides(self, eef_state: Any, active_sides: list[str]) -> None:
        state = np.asarray(eef_state, dtype=np.float64).reshape(16)
        for side, start in (("left", 0), ("right", 8)):
            if side not in active_sides:
                self.target[start : start + 8] = state[start : start + 8]

    def frame_ready(
        self, processed_side_generation: dict[str, int], required_sides: list[str]
    ) -> bool:
        """Wait for both sides of a dual replay frame before running dual IK."""
        return all(
            self.side_generation[side] > processed_side_generation[side]
            for side in required_sides
        )


class RosLocalMotionBridge(Node):
    def __init__(self, args: argparse.Namespace, config: dict[str, Any]) -> None:
        super().__init__("tcb705_ros_local_motion_bridge")
        self.args = args
        self.config = config
        self._closed = False
        self._motion_active = False
        self._last_state = np.zeros(16, dtype=np.float64)
        self._last_state[[7, 15]] = 1.0

        project_src = str(Path(__file__).resolve().parents[1])
        sdk_python = Path(args.sdk_python).resolve()
        sdk_lib = sdk_python.parent.parent / "lib"
        if not (sdk_lib / "libpython3.10.so.1.0").is_file():
            raise FileNotFoundError(sdk_lib / "libpython3.10.so.1.0")
        sdk_env = os.environ.copy()
        sdk_env["LD_LIBRARY_PATH"] = str(sdk_lib) + os.pathsep + sdk_env.get(
            "LD_LIBRARY_PATH", ""
        )
        sdk_env["PYTHONPATH"] = project_src + os.pathsep + sdk_env.get(
            "PYTHONPATH", ""
        )
        self.hardware = JsonWorker(
            [
                str(sdk_python),
                "-u",
                str(Path(__file__).with_name("arm_local_motion_sdk_worker.py")),
                "--config",
                str(Path(args.config).resolve()),
            ],
            sdk_env,
        )

        curobo_cfg = config["curobo"]
        curobo_python = Path(args.curobo_python or curobo_cfg["python"]).resolve()
        curobo_root = Path(curobo_cfg["root"]).resolve()
        curobo_env = os.environ.copy()
        curobo_env["PYTHONPATH"] = os.pathsep.join(
            [str(curobo_root), project_src, curobo_env.get("PYTHONPATH", "")]
        )
        self.curobo = JsonWorker(
            [
                str(curobo_python),
                "-u",
                str(Path(__file__).with_name("curobo_collision_worker.py")),
                "--config",
                str(Path(args.config).resolve()),
            ],
            curobo_env,
        )

        gate = self.curobo.call("init")
        init = self.hardware.call("init")
        self._last_state = np.asarray(init["state"], dtype=np.float64)
        self._last_feedback_seq = int(init.get("feedback_seq", 0))
        self._last_feedback_time_unix_ns = int(
            init.get("sample_time_unix_ns", time.time_ns())
        )
        self._last_feedback_sample_span_ns = int(init.get("sample_span_ns", 0))
        self._feedback_rate_window_time = time.monotonic()
        self._feedback_rate_window_seq = self._last_feedback_seq
        current_check = self._check_exact(self._last_state.tolist())
        if not current_check.get("allowed", False):
            raise RuntimeError(f"current robot state is blocked by CuRobo: {current_check}")
        self.local_motion = LocalMotionController(
            self._last_state,
            LocalMotionConfig(
                lowpass_alpha=args.lowpass_alpha,
                spline_horizon_samples=args.spline_horizon_samples,
                require_curobo=True,
            ),
        )
        self.mux = JointTargetMux(self._last_state, args.input_stale_timeout_sec)
        self.eef_mux: EefTargetMux | None = None
        self._eef_reference: np.ndarray | None = None
        self._eef_joint_target = self._last_state.copy()
        self._eef_side_generation_processed = {"left": 0, "right": 0}
        if args.input_mode == "eef":
            initial_fk = self.curobo.call(
                "fk",
                left_joints_rad=self._last_state[:7].tolist(),
                right_joints_rad=self._last_state[8:15].tolist(),
            )
            self._eef_reference = eef_state_from_fk(initial_fk, self._last_state)
            self.eef_mux = EefTargetMux(
                self._eef_reference, args.input_stale_timeout_sec
            )
        self.hardware.call(
            "start_streaming",
            control_hz=args.control_hz,
            feedback_hz=args.sdk_feedback_hz,
            dry_run=args.dry_run,
            require_local_motion_interface=True,
        )

        if args.input_mode == "joint":
            self.create_subscription(
                Float64MultiArray,
                "/left/rollout/joint_position_absolute_raw",
                lambda msg: self._on_replay("left", msg),
                qos_profile_sensor_data,
            )
            self.create_subscription(
                Float64MultiArray,
                "/right/rollout/joint_position_absolute_raw",
                lambda msg: self._on_replay("right", msg),
                qos_profile_sensor_data,
            )
            self.create_subscription(
                Float64MultiArray,
                "/tcb705_local_motion/left_joint_target",
                lambda msg: self._on_teleop_target("left", msg),
                qos_profile_sensor_data,
            )
            self.create_subscription(
                Float64MultiArray,
                "/tcb705_local_motion/right_joint_target",
                lambda msg: self._on_teleop_target("right", msg),
                qos_profile_sensor_data,
            )
        else:
            self.create_subscription(
                Float64MultiArray,
                "/left/rollout/eef_pose_absolute_raw",
                lambda msg: self._on_eef_replay("left", msg),
                qos_profile_sensor_data,
            )
            self.create_subscription(
                Float64MultiArray,
                "/right/rollout/eef_pose_absolute_raw",
                lambda msg: self._on_eef_replay("right", msg),
                qos_profile_sensor_data,
            )
        self._state_pub = self.create_publisher(
            JointState, "/tcb705_local_motion/current_joint_states", 10
        )
        self._actual_pub = (
            self.create_publisher(
                JointState, "/tlibot_vr_direct_sdk/actual_joint_states", 10
            )
            if args.publish_legacy_actual_state
            else None
        )
        self.create_timer(1.0 / args.control_hz, self._control_tick)
        self.create_timer(1.0 / args.state_publish_hz, self._publish_state)
        self.get_logger().info(
            f"LocalMotion ready: {args.input_mode} targets -> CuRobo IK when EEF "
            "-> joint lowpass -> cubic -> exact CuRobo -> arms-only SDK; "
            f"gate={gate['scope']} dry_run={args.dry_run} "
            f"control={args.control_hz:g}Hz feedback={args.sdk_feedback_hz:g}Hz "
            f"state_publish={args.state_publish_hz:g}Hz"
        )
        if args.ready_file:
            Path(args.ready_file).write_text("ready\n", encoding="utf-8")

    def _on_replay(self, side: str, msg: Float64MultiArray) -> None:
        data = np.asarray(msg.data, dtype=np.float64)
        if data.shape[0] < 9:
            self.get_logger().warn(f"short {side} replay target: {data.shape[0]}")
            return
        try:
            self.mux.update(side, data[:7], bool(data[8] > 0.5), time.monotonic())
        except Exception as exc:
            self.get_logger().warn(f"bad {side} replay target: {exc}")

    def _on_teleop_target(self, side: str, msg: Float64MultiArray) -> None:
        data = np.asarray(msg.data, dtype=np.float64)
        if data.shape[0] < 8:
            self.get_logger().warn(f"short {side} teleop target: {data.shape[0]}")
            return
        try:
            self.mux.update(side, data[:7], bool(data[7] > 0.5), time.monotonic())
        except Exception as exc:
            self.get_logger().warn(f"bad {side} teleop target: {exc}")

    def _on_eef_replay(self, side: str, msg: Float64MultiArray) -> None:
        data = np.asarray(msg.data, dtype=np.float64)
        if data.shape[0] < 8:
            self.get_logger().warn(f"short {side} EEF replay target: {data.shape[0]}")
            return
        if self.eef_mux is None:
            self.get_logger().error("received EEF target while input mode is not EEF")
            return
        try:
            self.eef_mux.update(
                side, data[:6], float(data[6]), bool(data[7] > 0.5), time.monotonic()
            )
        except Exception as exc:
            self.get_logger().warn(f"bad {side} EEF replay target: {exc}")

    def _check_exact(self, action: list[float]) -> dict[str, Any]:
        try:
            return self.curobo.call(
                "check",
                left_joints_rad=action[:7],
                right_joints_rad=action[8:15],
            )
        except Exception as exc:
            return {"allowed": False, "error": f"{type(exc).__name__}: {exc}"}

    def _control_tick(self) -> None:
        now = time.monotonic()
        active_sides = (
            self.mux.active_sides(now)
            if self.args.input_mode == "joint"
            else self.eef_mux.active_sides(now) if self.eef_mux is not None else []
        )
        if not active_sides:
            self._motion_active = False
            return
        try:
            if not self._motion_active:
                measured = np.asarray(
                    self.hardware.call("state")["state"], dtype=np.float64
                )
                self._last_state = measured
                self.local_motion.reset(measured)
                if self.args.input_mode == "joint":
                    self.mux.rebase_inactive_sides(measured, active_sides)
                else:
                    fk = self.curobo.call(
                        "fk",
                        left_joints_rad=measured[:7].tolist(),
                        right_joints_rad=measured[8:15].tolist(),
                    )
                    self._eef_reference = eef_state_from_fk(fk, measured)
                    assert self.eef_mux is not None
                    self.eef_mux.rebase_inactive_sides(
                        self._eef_reference, active_sides
                    )
                    self._eef_joint_target = measured.copy()
                self._motion_active = True
            target = self.mux.target
            if self.args.input_mode == "eef":
                assert self.eef_mux is not None
                assert self._eef_reference is not None
                if self.eef_mux.frame_ready(
                    self._eef_side_generation_processed,
                    self.args.replay_side_list,
                ):
                    self.eef_mux.rebase_inactive_sides(
                        self._eef_reference, active_sides
                    )
                    limited_eef, eef_safety = limit_eef_action_from_reference(
                        self.eef_mux.target,
                        self._eef_reference,
                        self.args.max_eef_position_step_m,
                        self.args.max_eef_rotation_step_rad,
                    )
                    solution = self.curobo.call(
                        "solve_eef",
                        left_joints_rad=self.local_motion.output_action[:7].tolist(),
                        right_joints_rad=self.local_motion.output_action[8:15].tolist(),
                        action=limited_eef.tolist(),
                    )
                    self._eef_side_generation_processed = dict(
                        self.eef_mux.side_generation
                    )
                    if not solution.get("allowed", False):
                        self.get_logger().error(
                            f"EEF replay target blocked by CuRobo IK: {solution}"
                        )
                        return
                    self._eef_joint_target = np.asarray(
                        solution["joint_action"], dtype=np.float64
                    ).reshape(16)
                    self._eef_joint_target[[7, 15]] = self._last_state[[7, 15]]
                    self._eef_reference = limited_eef
                    if eef_safety["global_scale"] < 1.0:
                        self.get_logger().warn(
                            "EEF replay step limited: "
                            f"scale={eef_safety['global_scale']:.4f}"
                        )
                target = self._eef_joint_target
            limited, _safety = limit_joint_action_from_reference(
                target,
                self.local_motion.output_action,
                self.args.max_joint_step_deg,
                self.config["robot"]["joint_limits_deg"],
            )
            plan = self.local_motion.plan_batch([limited], self._check_exact)
            if not plan["allowed"]:
                self.get_logger().error(
                    f"LocalMotion blocked by CuRobo: {plan['reports'][-1]}"
                )
                return
            self.hardware.call(
                "enqueue", actions=plan["actions"], local_motion_checked=True
            )
        except Exception as exc:
            self.get_logger().error(f"LocalMotion control tick failed: {exc}")

    def _publish_state(self) -> None:
        try:
            sample = self.hardware.call("state")
            self._last_state = np.asarray(sample["state"], dtype=np.float64)
            self._last_feedback_seq = int(
                sample.get("feedback_seq", self._last_feedback_seq)
            )
            self._last_feedback_time_unix_ns = int(
                sample.get(
                    "sample_time_unix_ns", self._last_feedback_time_unix_ns
                )
            )
            self._last_feedback_sample_span_ns = int(
                sample.get("sample_span_ns", self._last_feedback_sample_span_ns)
            )
        except Exception as exc:
            self.get_logger().warn(f"arm feedback failed: {exc}")
            return
        msg = JointState()
        # Preserve the real encoder sampling time. Re-publishing a cached
        # sample must not make it appear newer than the underlying SDK read.
        msg.header.stamp.sec = self._last_feedback_time_unix_ns // 1_000_000_000
        msg.header.stamp.nanosec = (
            self._last_feedback_time_unix_ns % 1_000_000_000
        )
        msg.name = [
            *[f"left_tl_robot_joint{i}" for i in range(1, 8)],
            *[f"right_tl_robot_joint{i}" for i in range(1, 8)],
        ]
        msg.position = np.concatenate(
            (self._last_state[:7], self._last_state[8:15])
        ).astype(float).tolist()
        self._state_pub.publish(msg)
        if self._actual_pub is not None:
            self._actual_pub.publish(msg)
        now_monotonic = time.monotonic()
        elapsed = now_monotonic - self._feedback_rate_window_time
        if elapsed >= 2.0:
            feedback_hz = (
                self._last_feedback_seq - self._feedback_rate_window_seq
            ) / elapsed
            sample_age_ms = max(
                0.0,
                (time.time_ns() - self._last_feedback_time_unix_ns) / 1.0e6,
            )
            sample_span_ms = self._last_feedback_sample_span_ns / 1.0e6
            message = (
                f"real SDK feedback={feedback_hz:.1f}Hz "
                f"age={sample_age_ms:.1f}ms dual_read_span={sample_span_ms:.1f}ms "
                f"target={self.args.sdk_feedback_hz:g}Hz"
            )
            if feedback_hz < 0.8 * self.args.sdk_feedback_hz:
                self.get_logger().warn(message)
            else:
                self.get_logger().info(message)
            self._feedback_rate_window_time = now_monotonic
            self._feedback_rate_window_seq = self._last_feedback_seq

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self.args.ready_file:
            Path(self.args.ready_file).unlink(missing_ok=True)
        try:
            self.hardware.call("stop_streaming")
        except Exception:
            pass
        self.hardware.close()
        self.curobo.close()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--sdk-python", required=True)
    parser.add_argument("--curobo-python")
    parser.add_argument("--input-mode", choices=("joint", "eef"), default="joint")
    parser.add_argument("--replay-side", choices=("both", "left", "right"), default="both")
    parser.add_argument("--control-hz", type=float, default=100.0)
    parser.add_argument("--sdk-feedback-hz", type=float, default=90.0)
    parser.add_argument("--state-publish-hz", type=float, default=30.0)
    parser.add_argument("--max-joint-step-deg", type=float, default=1.0)
    parser.add_argument("--max-eef-position-step-m", type=float, default=0.05)
    parser.add_argument("--max-eef-rotation-step-rad", type=float, default=0.5)
    parser.add_argument("--lowpass-alpha", type=float, default=0.90)
    parser.add_argument("--spline-horizon-samples", type=float, default=1.5)
    parser.add_argument("--input-stale-timeout-sec", type=float, default=0.25)
    parser.add_argument("--ready-file")
    parser.add_argument("--publish-legacy-actual-state", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--validate-only", action="store_true")
    args = parser.parse_args()
    args.replay_side_list = (
        ["left", "right"] if args.replay_side == "both" else [args.replay_side]
    )
    if args.dry_run == args.execute and not args.validate_only:
        raise ValueError("choose exactly one of --dry-run or --execute")
    for name in (
        "control_hz",
        "sdk_feedback_hz",
        "state_publish_hz",
        "max_joint_step_deg",
        "max_eef_position_step_m",
        "max_eef_rotation_step_rad",
        "input_stale_timeout_sec",
    ):
        if float(getattr(args, name)) <= 0.0:
            raise ValueError(f"--{name.replace('_', '-')} must be positive")
    LocalMotionConfig(
        args.lowpass_alpha, args.spline_horizon_samples, True
    ).validate()
    return args


def main() -> int:
    args = parse_args()
    config_path = Path(args.config).resolve()
    config = load_config(config_path)
    if args.validate_only:
        curobo = config["curobo"]
        required = [
            config_path,
            Path(args.sdk_python).resolve(),
            Path(args.curobo_python or curobo["python"]).resolve(),
            Path(curobo["root"]).resolve(),
            Path(curobo["left_collision_config"]).resolve(),
            Path(curobo["right_collision_config"]).resolve(),
        ]
        missing = [str(path) for path in required if not path.exists()]
        if missing:
            raise FileNotFoundError(f"LocalMotion validation missing: {missing}")
        print(
            json.dumps(
                {
                    "status": "VALID",
                    "config": str(config_path),
                    "control_hz": args.control_hz,
                    "sdk_feedback_hz": args.sdk_feedback_hz,
                    "state_publish_hz": args.state_publish_hz,
                    "lowpass_alpha": args.lowpass_alpha,
                    "spline_horizon_samples": args.spline_horizon_samples,
                    "input_mode": args.input_mode,
                    "input_contract": (
                        "joint radians"
                        if args.input_mode == "joint"
                        else "absolute EEF xyz metres + fixed-axis xyz RPY radians"
                    ),
                },
                indent=2,
            )
        )
        return 0

    rclpy.init()
    node: RosLocalMotionBridge | None = None
    try:
        node = RosLocalMotionBridge(args, config)
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if node is not None:
            node.close()
            node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
