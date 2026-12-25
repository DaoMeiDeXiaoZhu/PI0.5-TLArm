#!/usr/bin/env python3
"""Run a safety-gated PI0.5 rollout on TCB710 via ROS joint targets.

The script supports both dataset contracts used in this workspace:

* state10/action7 EEF-delta: action is TCP delta + gripper, solved through IK.
* state8/action8 joint-target: action is next-frame joint target rad + gripper.
"""

from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any


COMBINED_PYTHON = "/home/ubuntu/miniconda3/envs/lerobot_pi05/bin/python"
REQUIRED_LD_DIR = "/home/ubuntu/miniconda3/envs/tcb705/lib"
ROS_DISTRO = os.environ.get("SPACEMOUSE_ROS_DISTRO") or os.environ.get("ROS_DISTRO") or "jazzy"
ROS_ROOT = Path(f"/opt/ros/{ROS_DISTRO}")
ROS_LIB_DIR = ROS_ROOT / "lib"
ROS_PYTHON_SITE_PACKAGES = ROS_LIB_DIR / "python3.12" / "site-packages"
BASE_DIR = Path(__file__).resolve().parent
PIPELINE_ROOT = Path(__file__).resolve().parents[3]
LEROBOT_SRC_DIR = PIPELINE_ROOT / "code" / "lerobot" / "src"
TL_KIN_ROOT = Path("/home/ubuntu/tl_xh/spacemouse_ros2/tl_kinematics")
TL_LEROBOT_SITE_PACKAGES = Path(
    "/home/ubuntu/miniconda3/envs/tl_lerobot/lib/python3.12/site-packages"
)
TL_LEROBOT_CMEEL_SITE_PACKAGES = (
    TL_LEROBOT_SITE_PACKAGES / "cmeel.prefix/lib/python3.12/site-packages"
)
URDF_PATH = TL_KIN_ROOT / "urdf" / "tcb710_ys.urdf"

DEFAULT_RUN_DIR = Path(
    PIPELINE_ROOT
    / "outputs"
    / "lerobot"
    / "pi05_tcb710_joint_target_state8_obs1_30hz_r16_bs1_lr2.5e-5_100k"
)
DEFAULT_DATASET_ROOT = (
    PIPELINE_ROOT / "data" / "lerobot_v3" / "single_arm_joint_target_state8_smooth_gripper"
)
DEFAULT_DATASET_REPO_ID = "local/tcb710_hdf5_joint_target_dual_d435_30hz_state8_smooth_gripper"
DEFAULT_CHECKPOINT = "100000"
DEFAULT_JOINT_STATE_TOPIC = "/joint_states_single"
DEFAULT_JOINT_TARGET_TOPIC = "/teleop/joint_targets_single_left"
DEFAULT_GRIPPER_TOPIC = "/fd_robot/fd_gripper_single"
DEFAULT_GRIPPER_FEEDBACK_TOPIC = "/fd_robot/manipulator/current_opening_single"
DEFAULT_TOP_IMAGE_TOPIC = "/top_camera/color/image_raw"
DEFAULT_WRIST_IMAGE_TOPIC = "/wrist_camera/color/image_raw"
ROS_JOINT_NAMES = [f"tl_robot_joint{index}" for index in range(1, 8)]
GRIPPER_OPENING_SCALE = 1000.0
EEF_ACTION_DIM = 7
EEF_GRIPPER_ACTION_INDEX = 6
JOINT_TARGET_ACTION_DIM = 8
JOINT_TARGET_GRIPPER_ACTION_INDEX = 7


def ensure_runtime() -> None:
    current_python = os.path.realpath(sys.executable)
    target_python = os.path.realpath(COMBINED_PYTHON)
    current_ld = os.environ.get("LD_LIBRARY_PATH", "")
    required = [REQUIRED_LD_DIR]
    if ROS_LIB_DIR.is_dir():
        required.append(str(ROS_LIB_DIR))
    if current_python == target_python and all(path in current_ld for path in required):
        return
    env = os.environ.copy()
    parts = [part for part in current_ld.split(":") if part]
    env["LD_LIBRARY_PATH"] = ":".join([path for path in required if path not in parts] + parts)
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONPATH", None)
    os.execvpe(COMBINED_PYTHON, [COMBINED_PYTHON, *sys.argv], env)


ensure_runtime()
for path in (
    BASE_DIR,
    LEROBOT_SRC_DIR,
    TL_KIN_ROOT,
    TL_LEROBOT_SITE_PACKAGES,
    TL_LEROBOT_CMEEL_SITE_PACKAGES,
    ROS_PYTHON_SITE_PACKAGES,
):
    if path.is_dir() and str(path) not in sys.path:
        sys.path.insert(0, str(path))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import rclpy  # noqa: E402
import torch  # noqa: E402
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.signals import SignalHandlerOptions  # noqa: E402
from sensor_msgs.msg import Image, JointState  # noqa: E402
from std_msgs.msg import Float32, UInt16  # noqa: E402
from lerobot.configs import PreTrainedConfig  # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402
from lerobot.policies.factory import make_policy, make_pre_post_processors  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402
from tl_kinematics import RobotKinematics  # noqa: E402

from tcb710_eef_pipeline_common import (  # noqa: E402
    DEFAULT_SAFETY_LIMITS,
    FPS,
    TASK,
    action_limit_reason,
    grasp_close_tcp_z_stats,
    latency_compensated_chunk_index,
    state_from_measurement,
)


@dataclass
class ImageFrame:
    rgb: np.ndarray
    received_at: float


def image_msg_to_rgb(msg: Image) -> np.ndarray:
    encoding = (msg.encoding or "").lower()
    channel_counts = {
        "rgb8": 3,
        "bgr8": 3,
        "rgba8": 4,
        "bgra8": 4,
        "8uc3": 3,
        "mono8": 1,
    }
    if encoding not in channel_counts:
        raise RuntimeError(f"Unsupported image encoding: {msg.encoding!r}")
    channels = channel_counts[encoding]
    height = int(msg.height)
    width = int(msg.width)
    step = int(msg.step)
    min_step = width * channels
    if height <= 0 or width <= 0 or step < min_step:
        raise RuntimeError(
            f"Invalid image layout: height={height}, width={width}, step={step}, "
            f"encoding={msg.encoding!r}"
        )
    data = np.frombuffer(msg.data, dtype=np.uint8)
    needed = height * step
    if data.size < needed:
        raise RuntimeError(f"Image payload too short: {data.size} < {needed}")
    rows = data[:needed].reshape(height, step)
    pixels = rows[:, :min_step].reshape(height, width, channels)
    if encoding in ("rgb8", "8uc3"):
        rgb = pixels
    elif encoding == "bgr8":
        rgb = pixels[:, :, ::-1]
    elif encoding == "rgba8":
        rgb = pixels[:, :, :3]
    elif encoding == "bgra8":
        rgb = pixels[:, :, [2, 1, 0]]
    elif encoding == "mono8":
        rgb = np.repeat(pixels, 3, axis=2)
    else:
        raise RuntimeError(f"Unsupported image encoding: {msg.encoding!r}")
    return np.ascontiguousarray(rgb)


class RobotCommandBridge:
    def __init__(
        self,
        state_topic: str,
        target_topic: str,
        gripper_topic: str,
        gripper_feedback_topic: str,
        top_image_topic: str,
        wrist_image_topic: str,
    ):
        if not rclpy.ok():
            rclpy.init(args=None, signal_handler_options=SignalHandlerOptions.NO)
        self._lock = threading.Lock()
        self._joints_deg: np.ndarray | None = None
        self._state_stamp = 0.0
        self._gripper_opening: float | None = None
        self._gripper_stamp = 0.0
        self._images: dict[str, ImageFrame] = {}
        self._image_errors: dict[str, str] = {}
        self._gripper_feedback_topic = gripper_feedback_topic
        self._top_image_topic = top_image_topic
        self._wrist_image_topic = wrist_image_topic
        self._node = Node("tcb710_pi05_command_bridge")
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self._node)
        self._node.create_subscription(JointState, state_topic, self._on_state, 20)
        if gripper_feedback_topic:
            self._node.create_subscription(
                Float32,
                gripper_feedback_topic,
                self._on_gripper_feedback,
                20,
            )
        self._node.create_subscription(
            Image,
            top_image_topic,
            lambda msg: self._on_image("top", msg),
            10,
        )
        self._node.create_subscription(
            Image,
            wrist_image_topic,
            lambda msg: self._on_image("wrist", msg),
            10,
        )
        self._thread = threading.Thread(
            target=self._spin,
            daemon=True,
            name="pi05-rollout-ros",
        )
        self._thread.start()
        time.sleep(0.75)
        competing = self._node.get_publishers_info_by_topic(target_topic)
        if competing:
            names = [f"{item.node_namespace}/{item.node_name}" for item in competing]
            self.close()
            raise RuntimeError(
                f"Competing publisher(s) already exist on {target_topic}: {names}. "
                "Stop start_spacemouse_teleop_stack.sh and run the driver-only launcher."
            )
        self._target_pub = self._node.create_publisher(JointState, target_topic, 10)
        self._gripper_pub = self._node.create_publisher(UInt16, gripper_topic, 10)

    def _spin(self) -> None:
        try:
            self._executor.spin()
        except ExternalShutdownException:
            pass

    def _on_state(self, msg: JointState) -> None:
        if len(msg.position) < 7:
            return
        if msg.name and all(name in msg.name for name in ROS_JOINT_NAMES):
            mapping = {name: value for name, value in zip(msg.name, msg.position)}
            values = [mapping[name] for name in ROS_JOINT_NAMES]
        else:
            values = msg.position[:7]
        joints = np.degrees(np.asarray(values, dtype=np.float64))
        with self._lock:
            self._joints_deg = joints
            self._state_stamp = time.monotonic()

    def _on_gripper_feedback(self, msg: Float32) -> None:
        raw_opening = float(msg.data)
        normalized = raw_opening / GRIPPER_OPENING_SCALE
        if not math.isfinite(normalized):
            return
        with self._lock:
            self._gripper_opening = float(np.clip(normalized, 0.0, 1.0))
            self._gripper_stamp = time.monotonic()

    def _on_image(self, role: str, msg: Image) -> None:
        try:
            rgb = image_msg_to_rgb(msg)
        except Exception as exc:
            with self._lock:
                self._image_errors[role] = str(exc)
            return
        with self._lock:
            self._images[role] = ImageFrame(rgb=rgb, received_at=time.monotonic())
            self._image_errors.pop(role, None)

    def wait_ready(self, timeout_sec: float = 8.0) -> None:
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            with self._lock:
                ready = self._joints_deg is not None
            if ready:
                return
            time.sleep(0.02)
        raise RuntimeError("Timed out waiting for robot joint state")

    def joints(self, max_age_sec: float = 0.2) -> np.ndarray:
        with self._lock:
            if self._joints_deg is None:
                raise RuntimeError("No robot joint state")
            age = time.monotonic() - self._state_stamp
            if age > max_age_sec:
                raise RuntimeError(f"Robot joint state is stale: {age:.3f}s")
            return self._joints_deg.copy()

    def wait_images_ready(self, timeout_sec: float = 8.0) -> None:
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            with self._lock:
                ready = "top" in self._images and "wrist" in self._images
                errors = dict(self._image_errors)
            if ready:
                return
            if errors:
                detail = ", ".join(
                    f"{role}: {error}" for role, error in sorted(errors.items())
                )
                raise RuntimeError(f"Image topic decode failed: {detail}")
            time.sleep(0.02)
        raise RuntimeError(
            "Timed out waiting for camera images "
            f"(top={self._top_image_topic}, wrist={self._wrist_image_topic})"
        )

    def images(self, max_age_sec: float) -> tuple[np.ndarray, np.ndarray]:
        now = time.monotonic()
        with self._lock:
            missing = [role for role in ("top", "wrist") if role not in self._images]
            errors = dict(self._image_errors)
            if missing:
                if errors:
                    detail = ", ".join(
                        f"{role}: {error}" for role, error in sorted(errors.items())
                    )
                    raise RuntimeError(f"Image topic decode failed: {detail}")
                raise RuntimeError(f"Missing camera image(s): {', '.join(missing)}")
            top = self._images["top"]
            wrist = self._images["wrist"]
            top_age = now - top.received_at
            wrist_age = now - wrist.received_at
            if top_age > max_age_sec or wrist_age > max_age_sec:
                raise RuntimeError(
                    f"Camera image is stale: top={top_age:.3f}s, wrist={wrist_age:.3f}s, "
                    f"limit={max_age_sec:.3f}s"
                )
            return top.rgb.copy(), wrist.rgb.copy()

    def gripper_feedback(self) -> tuple[float, float]:
        now = time.monotonic()
        with self._lock:
            if self._gripper_opening is None:
                topic = self._gripper_feedback_topic or "<disabled>"
                raise RuntimeError(f"No gripper feedback received on {topic}")
            return self._gripper_opening, now - self._gripper_stamp

    def publish_target(self, joints_deg: np.ndarray) -> None:
        msg = JointState()
        msg.header.stamp = self._node.get_clock().now().to_msg()
        msg.name = ROS_JOINT_NAMES
        msg.position = np.radians(np.asarray(joints_deg, dtype=np.float64)).tolist()
        self._target_pub.publish(msg)

    def publish_gripper(self, close: bool) -> None:
        # External driver convention: UInt16(1)=close, UInt16(0)=open.
        self._gripper_pub.publish(UInt16(data=1 if close else 0))

    def close(self) -> None:
        try:
            self._executor.shutdown()
        except Exception:
            pass
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)
        try:
            self._node.destroy_node()
        except Exception:
            pass


class GripperDebouncer:
    def __init__(
        self,
        required_close_plans: int,
        required_open_plans: int,
        min_close_hold_steps: int,
        min_open_hold_steps: int,
    ):
        self.required_close_plans = required_close_plans
        self.required_open_plans = required_open_plans
        self.min_close_hold_steps = min_close_hold_steps
        self.min_open_hold_steps = min_open_hold_steps
        self.close_count = 0
        self.open_count = 0
        self.closed = False
        self.close_step: int | None = None
        self.last_open_step = 0
        self.last_plan_id: int | None = None
        self.blocked_reason: str | None = None

    def update(
        self,
        value: float,
        step: int,
        plan_id: int,
        gripper_opening: float,
        close_block_reason: str | None,
    ) -> bool | None:
        if plan_id == self.last_plan_id:
            return None
        self.last_plan_id = plan_id
        self.blocked_reason = None
        if value <= 0.3:
            if self.closed:
                self.close_count = 0
                self.open_count = 0
                return None
            if close_block_reason is not None:
                self.close_count = 0
                self.open_count = 0
                self.blocked_reason = close_block_reason
                return None
            if gripper_opening < 0.8:
                self.close_count = 0
                self.open_count = 0
                self.blocked_reason = (
                    f"close blocked until gripper is physically open: {gripper_opening:.3f}"
                )
                return None
            if step - self.last_open_step < self.min_open_hold_steps:
                self.close_count = 0
                self.open_count = 0
                self.blocked_reason = "close blocked during post-open settle time"
                return None
            self.close_count += 1
            self.open_count = 0
        elif value >= 0.7:
            if not self.closed:
                self.close_count = 0
                self.open_count = 0
                return None
            hold_complete = (
                self.close_step is not None
                and step - self.close_step >= self.min_close_hold_steps
            )
            if not hold_complete:
                self.close_count = 0
                self.open_count = 0
                self.blocked_reason = "open blocked during minimum close hold"
                return None
            if gripper_opening > 0.5:
                self.close_count = 0
                self.open_count = 0
                self.blocked_reason = (
                    f"open blocked until close physically settles: {gripper_opening:.3f}"
                )
                return None
            self.open_count += 1
            self.close_count = 0
        else:
            self.close_count = self.open_count = 0
        if not self.closed and self.close_count >= self.required_close_plans:
            self.closed = True
            self.close_step = step
            self.close_count = 0
            return True
        if self.closed and self.open_count >= self.required_open_plans:
            self.closed = False
            self.last_open_step = step
            self.open_count = 0
            return False
        return None


def gripper_plan_vote(
    chunk: np.ndarray,
    start_index: int,
    vote_steps: int,
    vote_ratio: float,
    gripper_index: int,
) -> tuple[float, float, float]:
    stop = min(len(chunk), start_index + vote_steps)
    values = np.asarray(chunk[start_index:stop, gripper_index], dtype=np.float64)
    if values.size == 0:
        raise RuntimeError("Cannot vote on an empty gripper action segment")
    close_fraction = float(np.mean(values <= 0.3))
    open_fraction = float(np.mean(values >= 0.7))
    if close_fraction >= vote_ratio:
        return 0.0, close_fraction, open_fraction
    if open_fraction >= vote_ratio:
        return 1.0, close_fraction, open_fraction
    return 0.5, close_fraction, open_fraction


def policy_prefetch_start_step(
    replan_steps: int,
    control_hz: float,
    inference_sec: float,
    max_observation_age_sec: float,
) -> int:
    """Choose when to start async inference for the next chunk.

    The observation should be fresh when the chunk is swapped in, but inference
    must start early enough to finish before the current chunk runs out.
    """
    estimated_steps = int(math.ceil(max(float(inference_sec), 0.0) * float(control_hz))) + 3
    fresh_steps = max(1, int(math.floor(float(max_observation_age_sec) * float(control_hz))) - 1)
    prefetch_steps = min(int(replan_steps), max(1, min(estimated_steps, fresh_steps)))
    return max(1, int(replan_steps) - prefetch_steps)


def smooth_joint_target(
    target_deg: np.ndarray,
    previous_deg: np.ndarray | None,
    current_deg: np.ndarray,
    alpha: float,
    max_step_deg: float,
    deadband_deg: float,
) -> np.ndarray:
    if math.isclose(alpha, 1.0) and max_step_deg <= 0 and deadband_deg <= 0:
        return np.asarray(target_deg, dtype=np.float64)
    base = np.asarray(current_deg if previous_deg is None else previous_deg, dtype=np.float64)
    target = np.asarray(target_deg, dtype=np.float64)
    filtered = base + float(alpha) * (target - base)
    if max_step_deg > 0:
        delta = np.clip(filtered - base, -float(max_step_deg), float(max_step_deg))
        filtered = base + delta
    if deadband_deg > 0:
        delta = filtered - base
        filtered = np.where(np.abs(delta) < float(deadband_deg), base, filtered)
    return filtered


def state_from_joint_target_measurement(
    joints_deg: np.ndarray, gripper_opening: float
) -> np.ndarray:
    joints_rad = np.radians(np.asarray(joints_deg, dtype=np.float64))
    gripper = np.asarray([np.clip(gripper_opening, 0.0, 1.0)], dtype=np.float64)
    return np.concatenate([joints_rad, gripper]).astype(np.float32)


def parse_max_joint_delta_deg(raw: str) -> np.ndarray | None:
    text = str(raw).strip()
    if text.lower() in {"", "none", "off", "disable", "disabled", "false"}:
        return None
    values = np.asarray([float(value) for value in text.split(",")], dtype=np.float64)
    if values.shape == (1,):
        values = np.repeat(values, 7)
    if values.shape != (7,) or np.any(values <= 0):
        raise RuntimeError(
            "--max-joint-delta-deg must be 'none', one positive value, "
            "or seven comma-separated positive values"
        )
    return values


class GripperFeedback:
    def __init__(self, bridge: RobotCommandBridge, initial_value: float):
        self.bridge = bridge
        self.value = float(np.clip(initial_value, 0.0, 1.0))
        self.last_error: str | None = None

    def poll(self) -> tuple[float, float]:
        try:
            self.value, age = self.bridge.gripper_feedback()
            self.last_error = None
            return self.value, age
        except Exception as exc:
            self.last_error = str(exc)
            return self.value, math.inf

    def close(self) -> None:
        pass


class SafeIK:
    def __init__(self, max_joint_delta_deg: np.ndarray | None, fixed_joints: list[int]):
        if not URDF_PATH.is_file():
            raise FileNotFoundError(f"URDF not found: {URDF_PATH}")
        self.kinematics = RobotKinematics(
            urdf_path=str(URDF_PATH),
            base_frame="tl_robot_link0",
            end_frame="tl_robot_link7",
        )
        self.max_joint_delta = max_joint_delta_deg
        self.fixed_indices = [joint - 1 for joint in fixed_joints]

    def tcp_pose7(self, joints_deg: np.ndarray) -> np.ndarray:
        transform = self.kinematics.fkine(joints_deg, unit="degrees")
        position = transform[:3, 3]
        qx, qy, qz, qw = Rotation.from_matrix(transform[:3, :3]).as_quat()
        return np.asarray([*position, qw, qx, qy, qz], dtype=np.float64)

    def solve(self, current_deg: np.ndarray, action: np.ndarray) -> tuple[np.ndarray | None, str | None]:
        transform = self.kinematics.fkine(current_deg, unit="degrees")
        position = transform[:3, 3] + action[:3] * 1.0e-3
        rotation = Rotation.from_rotvec(action[3:6]) * Rotation.from_matrix(transform[:3, :3])
        target = np.eye(4, dtype=np.float64)
        target[:3, :3] = rotation.as_matrix()
        target[:3, 3] = position
        solved = self.kinematics.ikine(target, current_deg)
        if solved is None:
            return None, "IK failed"
        solved = np.asarray(solved, dtype=np.float64)
        delta = solved - current_deg
        for index in self.fixed_indices:
            solved[index] = current_deg[index]
            delta[index] = 0.0
        if self.max_joint_delta is not None:
            violations = np.flatnonzero(np.abs(delta) > self.max_joint_delta)
            if violations.size:
                detail = ", ".join(
                    f"J{index + 1}={delta[index]:+.3f}>{self.max_joint_delta[index]:.3f}deg"
                    for index in violations
                )
                return None, f"IK joint delta rejected: {detail}"
        lower = np.degrees(self.kinematics.joint_limits["lower"]) + 1.0
        upper = np.degrees(self.kinematics.joint_limits["upper"]) - 1.0
        if np.any(solved < lower) or np.any(solved > upper):
            return None, "IK target is inside the 1-degree joint-limit margin"
        return solved, None


class JointTargetSafety:
    def __init__(
        self,
        max_joint_delta_deg: np.ndarray | None,
        fixed_joints: list[int],
        joint_limit_margin_deg: float = 1.0,
    ):
        if not URDF_PATH.is_file():
            raise FileNotFoundError(f"URDF not found: {URDF_PATH}")
        self.kinematics = RobotKinematics(
            urdf_path=str(URDF_PATH),
            base_frame="tl_robot_link0",
            end_frame="tl_robot_link7",
        )
        self.max_joint_delta = max_joint_delta_deg
        self.fixed_indices = [joint - 1 for joint in fixed_joints]
        self.lower = np.degrees(self.kinematics.joint_limits["lower"]) + joint_limit_margin_deg
        self.upper = np.degrees(self.kinematics.joint_limits["upper"]) - joint_limit_margin_deg

    def target_from_action(
        self, current_deg: np.ndarray, action: np.ndarray
    ) -> tuple[np.ndarray | None, str | None]:
        action = np.asarray(action, dtype=np.float64)
        if action.shape[0] < JOINT_TARGET_ACTION_DIM:
            return None, f"joint-target action has {action.shape[0]} dims, expected 8"
        target_rad = action[:7]
        if not np.all(np.isfinite(target_rad)):
            return None, "joint-target action contains non-finite joint values"
        target_deg = np.degrees(target_rad)
        current_deg = np.asarray(current_deg, dtype=np.float64)
        delta = target_deg - current_deg
        for index in self.fixed_indices:
            target_deg[index] = current_deg[index]
            delta[index] = 0.0
        if self.max_joint_delta is not None:
            violations = np.flatnonzero(np.abs(delta) > self.max_joint_delta)
            if violations.size:
                detail = ", ".join(
                    f"J{index + 1}={delta[index]:+.3f}>{self.max_joint_delta[index]:.3f}deg"
                    for index in violations
                )
                return None, f"joint target delta rejected: {detail}"
        below = np.flatnonzero(target_deg < self.lower)
        above = np.flatnonzero(target_deg > self.upper)
        if below.size or above.size:
            parts = [
                *(f"J{index + 1}={target_deg[index]:.2f}<lower {self.lower[index]:.2f}" for index in below),
                *(f"J{index + 1}={target_deg[index]:.2f}>upper {self.upper[index]:.2f}" for index in above),
            ]
            return None, "joint target is inside the 1-degree joint-limit margin: " + ", ".join(parts)
        return target_deg, None

    def tcp_z(self, joints_deg: np.ndarray) -> float:
        transform = self.kinematics.fkine(joints_deg, unit="degrees")
        return float(transform[2, 3])


def checkpoint_dataset_check(checkpoint: Path, dataset_root: Path, repo_id: str) -> None:
    train_config = checkpoint / "train_config.json"
    if not train_config.is_file():
        raise FileNotFoundError(f"Missing checkpoint train_config.json: {train_config}")
    config = json.loads(train_config.read_text(encoding="utf-8"))
    trained = config.get("dataset") or {}
    expected_root = Path(trained.get("root", "")).expanduser().resolve()
    if trained.get("repo_id") != repo_id or expected_root != dataset_root:
        raise RuntimeError(
            f"Checkpoint dataset mismatch: checkpoint={trained.get('repo_id')} {expected_root}, "
            f"requested={repo_id} {dataset_root}"
        )


@dataclass
class ObservationSample:
    state: np.ndarray
    top_rgb: np.ndarray
    wrist_rgb: np.ndarray


class TemporalObservationBuffer:
    def __init__(self, n_obs_steps: int, step_stride: int):
        if n_obs_steps < 1 or step_stride < 1:
            raise ValueError("n_obs_steps and step_stride must be positive")
        self.n_obs_steps = n_obs_steps
        self.step_stride = step_stride
        self.samples: deque[ObservationSample] = deque(
            maxlen=(n_obs_steps - 1) * step_stride + 1
        )

    def append(self, sample: ObservationSample) -> None:
        self.samples.append(sample)

    def build(self, task: str, device: torch.device) -> dict[str, Any]:
        if not self.samples:
            raise RuntimeError("Temporal observation buffer is empty")
        available = list(self.samples)
        selected: list[ObservationSample] = []
        padding: list[bool] = []
        for offset in range(self.n_obs_steps - 1, -1, -1):
            requested = len(available) - 1 - offset * self.step_stride
            padding.append(requested < 0)
            selected.append(available[max(0, requested)])
        states = torch.from_numpy(np.stack([sample.state for sample in selected])).unsqueeze(0)
        top = torch.from_numpy(np.stack([sample.top_rgb for sample in selected])).permute(0, 3, 1, 2).float().div(255).unsqueeze(0)
        wrist = torch.from_numpy(np.stack([sample.wrist_rgb for sample in selected])).permute(0, 3, 1, 2).float().div(255).unsqueeze(0)
        pad = torch.as_tensor(padding, dtype=torch.bool).unsqueeze(0)
        return {
            "observation.state": states.to(device),
            "observation.images.top": top.to(device),
            "observation.images.wrist": wrist.to(device),
            "observation.images.top_is_pad": pad.to(device),
            "observation.images.wrist_is_pad": pad.to(device),
            "task": [task],
            "robot_type": "tcb710",
        }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", default=str(DEFAULT_RUN_DIR))
    parser.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    parser.add_argument("--dataset-root", default=str(DEFAULT_DATASET_ROOT))
    parser.add_argument("--repo-id", default=DEFAULT_DATASET_REPO_ID)
    parser.add_argument("--task", default=TASK)
    parser.add_argument("--steps", type=int, default=900)
    parser.add_argument("--control-hz", type=float, default=30.0)
    parser.add_argument("--replan-steps", type=int, default=5)
    parser.add_argument(
        "--max-policy-observation-age-sec",
        type=float,
        default=0.5,
        help="Discard an asynchronously predicted chunk if its source observation is older than this.",
    )
    parser.add_argument(
        "--no-latency-compensation",
        action="store_true",
        help="Execute asynchronous chunks from index 0 instead of skipping elapsed action steps.",
    )
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument(
        "--action-scale",
        type=float,
        default=1.0,
        help="Scale EEF delta xyz/rotvec action dimensions before IK; gripper command is unchanged.",
    )
    parser.add_argument("--max-translation-mm", type=float, default=5.0)
    parser.add_argument("--max-rotation-rad", type=float, default=0.05)
    parser.add_argument(
        "--max-joint-delta-deg",
        default=",".join(str(value) for value in DEFAULT_SAFETY_LIMITS.max_joint_delta_deg),
        help="Seven comma-separated per-step limits in degrees.",
    )
    parser.add_argument(
        "--joint-target-smoothing-alpha",
        type=float,
        default=1.0,
        help="Low-pass filter for published joint-target commands; 1 disables smoothing.",
    )
    parser.add_argument(
        "--max-published-joint-step-deg",
        type=float,
        default=0.0,
        help="Optional per-tick slew limit for published joint targets; <=0 disables.",
    )
    parser.add_argument(
        "--joint-target-deadband-deg",
        type=float,
        default=0.0,
        help="Hold each published joint target when the filtered per-tick change is below this threshold.",
    )
    parser.add_argument("--fixed-joints", nargs="*", type=int, default=[])
    parser.add_argument(
        "--close-confirm-plans",
        "--close-debounce-steps",
        dest="close_confirm_plans",
        type=int,
        default=3,
        help="Independent policy plans that must vote close; old close-debounce name is an alias.",
    )
    parser.add_argument(
        "--open-confirm-plans",
        "--open-debounce-steps",
        dest="open_confirm_plans",
        type=int,
        default=3,
        help="Independent policy plans that must vote open; old open-debounce name is an alias.",
    )
    parser.add_argument("--min-close-hold-steps", type=int, default=45)
    parser.add_argument("--min-open-hold-steps", type=int, default=30)
    parser.add_argument("--gripper-vote-steps", type=int, default=8)
    parser.add_argument("--gripper-vote-ratio", type=float, default=0.75)
    parser.add_argument("--close-height-margin-m", type=float, default=0.005)
    parser.add_argument("--disable-close-height-gate", action="store_true")
    parser.add_argument(
        "--stop-after-release-steps",
        type=int,
        default=150,
        help="Stop this many control steps after a debounced reopen; 0 disables auto-stop.",
    )
    parser.add_argument(
        "--gripper-feedback-poll-sec",
        type=float,
        default=0.2,
        help="Deprecated compatibility flag; gripper feedback is now read from a ROS topic.",
    )
    parser.add_argument("--max-gripper-feedback-age-sec", type=float, default=2.0)
    parser.add_argument("--max-consecutive-rejections", type=int, default=3)
    parser.add_argument("--apply-gripper", action="store_true", help="Enable gripper commands; default arm-only")
    parser.add_argument("--dry-run", action="store_true", help="Predict and validate one action without publishing")
    parser.add_argument("--debug-dir", default="")
    parser.add_argument("--joint-state-topic", default=DEFAULT_JOINT_STATE_TOPIC)
    parser.add_argument("--joint-target-topic", default=DEFAULT_JOINT_TARGET_TOPIC)
    parser.add_argument("--gripper-topic", default=DEFAULT_GRIPPER_TOPIC)
    parser.add_argument("--gripper-feedback-topic", default=DEFAULT_GRIPPER_FEEDBACK_TOPIC)
    parser.add_argument("--top-image-topic", default=DEFAULT_TOP_IMAGE_TOPIC)
    parser.add_argument("--wrist-image-topic", default=DEFAULT_WRIST_IMAGE_TOPIC)
    parser.add_argument("--max-image-age-sec", type=float, default=0.5)
    parser.add_argument("--image-ready-timeout-sec", type=float, default=8.0)
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if (
        args.steps <= 0
        or args.control_hz <= 0
        or args.replan_steps <= 0
        or args.max_policy_observation_age_sec <= 0
        or args.close_confirm_plans <= 0
        or args.open_confirm_plans <= 0
        or args.min_close_hold_steps < 0
        or args.min_open_hold_steps < 0
        or args.gripper_vote_steps <= 0
        or not 0.5 < args.gripper_vote_ratio <= 1.0
        or not 0.0 < args.joint_target_smoothing_alpha <= 1.0
        or args.max_published_joint_step_deg < 0
        or args.joint_target_deadband_deg < 0
        or args.close_height_margin_m < 0
        or args.stop_after_release_steps < 0
        or args.gripper_feedback_poll_sec <= 0
        or args.max_gripper_feedback_age_sec <= 0
        or args.max_image_age_sec <= 0
        or args.image_ready_timeout_sec <= 0
    ):
        raise RuntimeError(
            "steps, control-hz, replan-steps and feedback/image/observation age limits must be positive"
        )
    if args.action_scale <= 0:
        raise RuntimeError("--action-scale must be positive")
    joint_limits = parse_max_joint_delta_deg(args.max_joint_delta_deg)
    if any(index < 1 or index > 7 for index in args.fixed_joints):
        raise RuntimeError("--fixed-joints values must be in 1..7")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    dataset_root = Path(args.dataset_root).expanduser().resolve()
    checkpoint = Path(args.run_dir).expanduser().resolve() / "checkpoints" / args.checkpoint / "pretrained_model"
    if not checkpoint.is_dir():
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}")
    checkpoint_dataset_check(checkpoint, dataset_root, args.repo_id)
    dataset = LeRobotDataset(args.repo_id, root=dataset_root)
    state_shape = tuple(dataset.meta.features["observation.state"]["shape"])
    action_shape = tuple(dataset.meta.features["action"]["shape"])
    if state_shape == (8,) and action_shape == (JOINT_TARGET_ACTION_DIM,):
        action_contract = "joint_target_state8_action8"
        action_dim = JOINT_TARGET_ACTION_DIM
        gripper_action_index = JOINT_TARGET_GRIPPER_ACTION_INDEX
    elif state_shape == (10,) and action_shape == (EEF_ACTION_DIM,):
        action_contract = "eef_delta_state10_action7"
        action_dim = EEF_ACTION_DIM
        gripper_action_index = EEF_GRIPPER_ACTION_INDEX
    else:
        raise RuntimeError(
            f"Unsupported dataset contract: observation.state={state_shape}, action={action_shape}"
        )
    print(f"Dataset contract: {action_contract}")
    if joint_limits is None:
        print("Per-step joint delta limit: disabled; URDF joint-limit margin is still enforced.")
    else:
        print(f"Per-step joint delta limit deg: {np.round(joint_limits, 3).tolist()}")
    close_z_stats: dict[str, Any] | None = None
    close_z_limit = math.inf
    if action_contract == "eef_delta_state10_action7":
        close_z_stats = grasp_close_tcp_z_stats(dataset_root)
        close_z_limit = float(close_z_stats["q99"]) + args.close_height_margin_m
        print(
            "Grasp close TCP-z gate: "
            f"training_q99={close_z_stats['q99']:.4f}m, "
            f"limit={close_z_limit:.4f}m, samples={close_z_stats['count']}, "
            f"enabled={not args.disable_close_height_gate}"
        )
    elif not args.disable_close_height_gate:
        print("Warning: TCP-z close-height gate is unavailable for state8 joint-target data; disabling it.")
        args.disable_close_height_gate = True

    cfg = PreTrainedConfig.from_pretrained(checkpoint)
    cfg.device = str(device)
    if getattr(cfg, "n_obs_steps", 1) > 1 and not math.isclose(
        args.control_hz, FPS, rel_tol=0.0, abs_tol=1.0e-6
    ):
        raise RuntimeError(
            f"Temporal checkpoint requires control-hz={FPS}, got {args.control_hz}"
        )
    if getattr(cfg, "use_peft", False):
        cfg.pretrained_path = str(checkpoint)
    policy = make_policy(cfg, ds_meta=dataset.meta)
    preprocessor, postprocessor = make_pre_post_processors(
        cfg,
        pretrained_path=str(checkpoint),
        dataset_stats=dataset.meta.stats,
        preprocessor_overrides={"device_processor": {"device": str(device)}},
    )
    generator = torch.Generator(device=device).manual_seed(args.seed) if args.seed >= 0 else None
    safe_ik: SafeIK | None = None
    joint_target_safety: JointTargetSafety | None = None
    if action_contract == "eef_delta_state10_action7":
        safe_ik = SafeIK(joint_limits, args.fixed_joints)
    else:
        joint_target_safety = JointTargetSafety(joint_limits, args.fixed_joints)
    bridge = RobotCommandBridge(
        args.joint_state_topic,
        args.joint_target_topic,
        args.gripper_topic,
        args.gripper_feedback_topic,
        args.top_image_topic,
        args.wrist_image_topic,
    )
    inference_pool: ThreadPoolExecutor | None = None
    pending_future: Future | None = None
    pending_observation_time: float | None = None
    pending_observation_step: int | None = None
    debug_file = None
    gripper_feedback: GripperFeedback | None = None
    try:
        bridge.wait_ready()
        bridge.wait_images_ready(args.image_ready_timeout_sec)
        debug_dir = Path(args.debug_dir).expanduser().resolve() if args.debug_dir else None
        gripper_state_index = 7 if action_contract == "joint_target_state8_action8" else 0
        state_stats = dataset.meta.stats["observation.state"]
        if debug_dir is not None:
            debug_dir.mkdir(parents=True, exist_ok=True)
            debug_file = (debug_dir / "rollout.jsonl").open("w", encoding="utf-8")
            (debug_dir / "run_config.json").write_text(
                json.dumps(
                    {
                        "args": vars(args),
                        "checkpoint": str(checkpoint),
                        "dataset_root": str(dataset_root),
                        "dataset_contract": action_contract,
                        "gripper_action_index": gripper_action_index,
                        "normalization_mapping": {
                            str(key): str(value) for key, value in cfg.normalization_mapping.items()
                        },
                        "gripper_state_q01": state_stats["q01"][gripper_state_index],
                        "gripper_state_q99": state_stats["q99"][gripper_state_index],
                        "grasp_close_tcp_z_stats": close_z_stats,
                        "grasp_close_tcp_z_limit_m": close_z_limit,
                    },
                    indent=2,
                    default=str,
                )
                + "\n",
                encoding="utf-8",
            )

        try:
            gripper_state, gripper_feedback_age = bridge.gripper_feedback()
        except Exception as exc:
            if args.apply_gripper:
                raise RuntimeError(f"Initial gripper feedback is required: {exc}") from exc
            print(f"Warning: initial gripper state read failed, assuming open: {exc}")
            gripper_state = 1.0
            gripper_feedback_age = math.inf
        gripper_feedback = GripperFeedback(bridge, gripper_state)

        history = TemporalObservationBuffer(
            getattr(cfg, "n_obs_steps", 1), getattr(cfg, "obs_step_stride", 1)
        )

        def capture_sample() -> tuple[
            ObservationSample,
            np.ndarray,
            np.ndarray,
            np.ndarray,
            float,
            float | None,
        ]:
            joints = bridge.joints()
            top, wrist = bridge.images(args.max_image_age_sec)
            if action_contract == "joint_target_state8_action8":
                if joint_target_safety is None:
                    raise RuntimeError("joint-target safety checker is not initialized")
                state = state_from_joint_target_measurement(joints, gripper_state)
                tcp_z = joint_target_safety.tcp_z(joints)
            else:
                if safe_ik is None:
                    raise RuntimeError("EEF IK checker is not initialized")
                pose7 = safe_ik.tcp_pose7(joints)
                state = state_from_measurement(joints, gripper_state, pose7)
                tcp_z = float(pose7[2])
            sample = ObservationSample(state=state, top_rgb=top, wrist_rgb=wrist)
            return sample, joints, top, wrist, gripper_state, tcp_z

        def infer(observation: dict[str, Any]) -> tuple[np.ndarray, float]:
            inference_started = time.perf_counter()
            with torch.inference_mode():
                processed = preprocessor(observation)
                noise = torch.randn(
                    (1, cfg.chunk_size, cfg.max_action_dim), generator=generator, device=device
                )
                output = policy.predict_action_chunk(processed, noise=noise)
                output = postprocessor(output)
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
            return (
                output[0].detach().cpu().numpy().astype(np.float32),
                time.perf_counter() - inference_started,
            )

        def scaled_action(action: np.ndarray) -> np.ndarray:
            result = np.asarray(action, dtype=np.float32).copy()
            result[:6] *= float(args.action_scale)
            return result

        debouncer = GripperDebouncer(
            args.close_confirm_plans,
            args.open_confirm_plans,
            args.min_close_hold_steps,
            args.min_open_hold_steps,
        )
        policy.reset()
        sample, current, top, wrist, gripper, current_tcp_z = capture_sample()
        history.append(sample)
        observation = history.build(args.task, device)
        started = time.perf_counter()
        chunk, plan_inference_sec = infer(observation)
        print(f"Initial inference: {time.perf_counter() - started:.3f}s, chunk={chunk.shape}")
        if chunk.shape[1] != action_dim:
            raise RuntimeError(
                f"Policy output shape {chunk.shape} does not match {action_contract}"
            )
        first_action = np.asarray(chunk[0], dtype=np.float32)
        target: np.ndarray | None
        reject_reason: str | None
        if action_contract == "joint_target_state8_action8":
            if joint_target_safety is None:
                raise RuntimeError("joint-target safety checker is not initialized")
            target, reject_reason = joint_target_safety.target_from_action(current, first_action)
        else:
            if safe_ik is None:
                raise RuntimeError("EEF IK checker is not initialized")
            first_action = scaled_action(first_action)
            reject_reason = action_limit_reason(
                first_action,
                limits=type(DEFAULT_SAFETY_LIMITS)(
                    args.max_translation_mm,
                    args.max_rotation_rad,
                    (
                        tuple(joint_limits.tolist())
                        if joint_limits is not None
                        else DEFAULT_SAFETY_LIMITS.max_joint_delta_deg
                    ),
                ),
            )
            target = None
            if reject_reason is None:
                target, reject_reason = safe_ik.solve(current, first_action)
        print(f"First policy action={np.round(chunk[0], 5).tolist()}")
        if action_contract == "eef_delta_state10_action7" and not math.isclose(args.action_scale, 1.0):
            print(f"First scaled action x{args.action_scale:g}={np.round(first_action, 5).tolist()}")
        else:
            print(f"First action={np.round(first_action, 5).tolist()}")
        target_label = "joint target" if action_contract == "joint_target_state8_action8" else "IK target"
        print(f"First {target_label}={None if target is None else np.round(target, 4).tolist()}")
        if reject_reason:
            print(f"First action rejected: {reject_reason}")
        if args.dry_run:
            print("Dry run complete; no joint or gripper command was published.")
            return 0 if target is not None else 2

        inference_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="pi05-infer")
        chunk_index = 0
        steps_on_plan = 0
        plan_id = 0
        plan_observation_age_sec = 0.0
        plan_source_step = 0
        plan_start_index = 0
        plan_execute_steps = min(args.replan_steps, len(chunk) - plan_start_index)
        plan_gripper_vote, plan_close_fraction, plan_open_fraction = gripper_plan_vote(
            chunk,
            plan_start_index,
            args.gripper_vote_steps,
            args.gripper_vote_ratio,
            gripper_action_index,
        )
        consecutive_rejections = 0
        stale_chunks = 0
        executed = 0
        release_step: int | None = None
        last_published_target: np.ndarray | None = None
        next_tick = time.perf_counter()
        print(
            f"Rollout starting: {args.control_hz:.1f}Hz, replan={args.replan_steps}, "
            f"history={history.n_obs_steps}x{history.step_stride}/30Hz, "
            f"contract={action_contract}, "
            f"gripper={'enabled' if args.apply_gripper else 'disabled'}, "
            f"action_scale={args.action_scale:g}"
        )
        while executed < args.steps:
            sleep_sec = next_tick - time.perf_counter()
            if sleep_sec > 0:
                time.sleep(sleep_sec)
            tick = time.perf_counter()
            next_tick += 1.0 / args.control_hz
            if tick > next_tick:
                next_tick = tick + 1.0 / args.control_hz

            gripper_state, gripper_feedback_age = gripper_feedback.poll()
            if args.apply_gripper and gripper_feedback_age > args.max_gripper_feedback_age_sec:
                detail = (
                    f": {gripper_feedback.last_error}" if gripper_feedback.last_error else ""
                )
                raise RuntimeError(
                    f"Gripper feedback is stale: {gripper_feedback_age:.3f}s"
                    f" > {args.max_gripper_feedback_age_sec:.3f}s{detail}"
                )
            sample, current, latest_top, latest_wrist, gripper, current_tcp_z = capture_sample()
            history.append(sample)

            if pending_future is not None and pending_future.done() and steps_on_plan >= plan_execute_steps:
                candidate_chunk, candidate_inference_sec = pending_future.result()
                pending_future = None
                if pending_observation_time is None or pending_observation_step is None:
                    raise RuntimeError("Missing timestamp for asynchronous policy observation")
                observation_age = time.monotonic() - pending_observation_time
                pending_observation_time = None
                source_step = pending_observation_step
                pending_observation_step = None
                if observation_age > args.max_policy_observation_age_sec:
                    stale_chunks += 1
                    print(
                        f"Step {executed}: discarded stale policy chunk "
                        f"(observation_age={observation_age:.3f}s, "
                        f"limit={args.max_policy_observation_age_sec:.3f}s)"
                    )
                else:
                    candidate_start_index = (
                        0
                        if args.no_latency_compensation
                        else latency_compensated_chunk_index(
                            observation_age, args.control_hz, len(candidate_chunk)
                        )
                    )
                    if candidate_start_index >= len(candidate_chunk):
                        stale_chunks += 1
                        print(
                            f"Step {executed}: discarded exhausted policy chunk "
                            f"(observation_age={observation_age:.3f}s)"
                        )
                        continue
                    chunk = candidate_chunk
                    chunk_index = candidate_start_index
                    steps_on_plan = 0
                    plan_id += 1
                    plan_observation_age_sec = observation_age
                    plan_inference_sec = candidate_inference_sec
                    plan_source_step = source_step
                    plan_start_index = candidate_start_index
                    plan_execute_steps = min(args.replan_steps, len(chunk) - plan_start_index)
                    (
                        plan_gripper_vote,
                        plan_close_fraction,
                        plan_open_fraction,
                    ) = gripper_plan_vote(
                        chunk,
                        plan_start_index,
                        args.gripper_vote_steps,
                        args.gripper_vote_ratio,
                        gripper_action_index,
                    )
            prefetch_start_step = policy_prefetch_start_step(
                plan_execute_steps,
                args.control_hz,
                plan_inference_sec,
                args.max_policy_observation_age_sec,
            )
            if pending_future is None and steps_on_plan >= prefetch_start_step:
                observation = history.build(args.task, device)
                pending_observation_time = time.monotonic()
                pending_observation_step = executed
                pending_future = inference_pool.submit(infer, observation)
                if debug_dir is not None:
                    cv2.imwrite(str(debug_dir / f"plan_{executed:05d}_top.jpg"), cv2.cvtColor(latest_top, cv2.COLOR_RGB2BGR))
                    cv2.imwrite(str(debug_dir / f"plan_{executed:05d}_wrist.jpg"), cv2.cvtColor(latest_wrist, cv2.COLOR_RGB2BGR))

            if chunk_index >= len(chunk):
                raise RuntimeError("Exhausted action chunk before next inference completed")
            policy_action = chunk[chunk_index]
            raw_action = np.asarray(policy_action, dtype=np.float32)
            if action_contract == "joint_target_state8_action8":
                if joint_target_safety is None:
                    raise RuntimeError("joint-target safety checker is not initialized")
                target, reject_reason = joint_target_safety.target_from_action(current, raw_action)
            else:
                if safe_ik is None:
                    raise RuntimeError("EEF IK checker is not initialized")
                raw_action = scaled_action(raw_action)
                limits = type(DEFAULT_SAFETY_LIMITS)(
                    args.max_translation_mm,
                    args.max_rotation_rad,
                    (
                        tuple(joint_limits.tolist())
                        if joint_limits is not None
                        else DEFAULT_SAFETY_LIMITS.max_joint_delta_deg
                    ),
                )
                reject_reason = action_limit_reason(raw_action, limits)
                target = None
                if reject_reason is None:
                    target, reject_reason = safe_ik.solve(current, raw_action)
            if target is None:
                consecutive_rejections += 1
                print(f"Step {executed}: rejected: {reject_reason}")
                if consecutive_rejections >= args.max_consecutive_rejections:
                    raise RuntimeError("Too many consecutive unsafe/failed policy actions")
            else:
                policy_target = target
                published_target = (
                    smooth_joint_target(
                        policy_target,
                        last_published_target,
                        current,
                        args.joint_target_smoothing_alpha,
                        args.max_published_joint_step_deg,
                        args.joint_target_deadband_deg,
                    )
                    if action_contract == "joint_target_state8_action8"
                    else policy_target
                )
                bridge.publish_target(published_target)
                last_published_target = published_target.copy()
                consecutive_rejections = 0
            close_block_reason = None
            if (
                not args.disable_close_height_gate
                and current_tcp_z is not None
                and current_tcp_z > close_z_limit
            ):
                close_block_reason = (
                    f"close blocked: tcp_z={current_tcp_z:.4f}m > "
                    f"learned limit={close_z_limit:.4f}m"
                )
            is_plan_start = chunk_index == plan_start_index
            command = debouncer.update(
                plan_gripper_vote,
                executed,
                plan_id,
                gripper_state,
                close_block_reason,
            )
            if is_plan_start and debouncer.blocked_reason is not None:
                print(f"Step {executed}: {debouncer.blocked_reason}")
            if command is not None and args.apply_gripper:
                bridge.publish_gripper(close=command)
                print(f"Step {executed}: gripper {'close' if command else 'open'}")
                if not command:
                    release_step = executed
            if debug_file is not None:
                debug_file.write(
                    json.dumps(
                        {
                            "step": executed,
                            "plan_id": plan_id,
                            "plan_source_step": plan_source_step,
                            "plan_start_index": plan_start_index,
                            "plan_execute_steps": plan_execute_steps,
                            "plan_observation_age_sec": plan_observation_age_sec,
                            "plan_inference_sec": plan_inference_sec,
                            "policy_prefetch_start_step": prefetch_start_step,
                            "plan_gripper_vote": plan_gripper_vote,
                            "plan_close_fraction": plan_close_fraction,
                            "plan_open_fraction": plan_open_fraction,
                            "chunk_index": chunk_index,
                            "policy_action": policy_action.tolist(),
                            "action": raw_action.tolist(),
                            "action_scale": float(args.action_scale),
                            "current_joints_deg": current.tolist(),
                            "policy_target_joints_deg": None if target is None else target.tolist(),
                            "target_joints_deg": None if target is None else published_target.tolist(),
                            "joint_target_smoothing_alpha": args.joint_target_smoothing_alpha,
                            "max_published_joint_step_deg": args.max_published_joint_step_deg,
                            "joint_target_deadband_deg": args.joint_target_deadband_deg,
                            "rejected": reject_reason,
                            "gripper_event": command,
                            "gripper_opening": gripper_state,
                            "gripper_feedback_age_sec": gripper_feedback_age,
                            "tcp_z_m": current_tcp_z,
                            "gripper_gate_blocked": debouncer.blocked_reason,
                            "gripper_closed_state": debouncer.closed,
                            "gripper_close_count": debouncer.close_count,
                            "gripper_open_count": debouncer.open_count,
                        }
                    )
                    + "\n"
                )
                debug_file.flush()
            executed += 1
            chunk_index += 1
            steps_on_plan += 1
            if (
                release_step is not None
                and args.stop_after_release_steps > 0
                and executed - release_step >= args.stop_after_release_steps
            ):
                print(
                    f"Task cycle complete: stopped {args.stop_after_release_steps} "
                    "steps after gripper release"
                )
                break
        print(f"Rollout complete: executed_steps={executed}, stale_chunks={stale_chunks}")
        return 0
    finally:
        if pending_future is not None:
            pending_future.cancel()
        if inference_pool is not None:
            inference_pool.shutdown(wait=True, cancel_futures=True)
        if debug_file is not None:
            debug_file.close()
        if gripper_feedback is not None:
            gripper_feedback.close()
        bridge.close()


if __name__ == "__main__":
    raise SystemExit(main())
