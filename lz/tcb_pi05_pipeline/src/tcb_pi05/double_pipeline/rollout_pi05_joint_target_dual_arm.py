#!/usr/bin/env python3
"""Run PI0.5 dual-arm joint-target rollout on TCB705.

This is the real-robot counterpart of offline_infer_check_dual_arm.py. It is
adapted from the older single-arm TCB710 rollout scripts, but targets the
current fold-clothes data contract:

    observation.state/action: 16D = left7 + left_gripper + right7 + right_gripper
    images: global, left_wrist, right_wrist

The script publishes:
    /teleop/joint_targets_left   sensor_msgs/JointState, radians
    /teleop/joint_targets_right  sensor_msgs/JointState, radians
    /fd_robot/fd_gripper_left    std_msgs/UInt16, 0=open, 1=close
    /fd_robot/fd_gripper_right   std_msgs/UInt16, 0=open, 1=close

With ``--gripper-command-mode target_opening``, it instead publishes the
continuous 0..1000 target opening to the active dual-gripper driver topics.
"""

from __future__ import annotations

import argparse
import ast
from dataclasses import dataclass
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from typing import Any
import xml.etree.ElementTree as ET


COMBINED_PYTHON = "/home/ubuntu/miniconda3/envs/lerobot_pi05/bin/python"
ROS_DISTRO = os.environ.get("ROS_DISTRO") or "jazzy"
ROS_ROOT = Path(f"/opt/ros/{ROS_DISTRO}")
ROS_LIB_DIR = ROS_ROOT / "lib"
ROS_SITE_PACKAGES = ROS_LIB_DIR / "python3.12" / "site-packages"
BASE_DIR = Path(__file__).resolve().parent
PIPELINE_ROOT = BASE_DIR.parents[2]
LEROBOT_SRC_DIR = PIPELINE_ROOT / "code" / "lerobot" / "src"
DEFAULT_URDF_PATH = Path("/home/ubuntu/lz/spacemouse_ros2/tl_robot_description/urdf/dual_tcb705.urdf")
DEFAULT_SDK_LIMIT_SOURCE = Path(
    "/home/ubuntu/lz/spacemouse_ros2/tl_kinematics/tl_kinematics/tl_vr_direct_sdk_teleop_dual.py"
)

DEFAULT_DATASET_ROOT = (
    PIPELINE_ROOT / "data" / "lerobot_v3" / "dual_arm_fold_clothes_joint_target_state16"
)
DEFAULT_DATASET_REPO_ID = "local/tcb705_dual_fold_clothes_joint_target_state16"
DEFAULT_DEBUG_DIR = BASE_DIR / "rollout_reports"
DEFAULT_TASK = "fold clothes"
DEFAULT_TOKENIZER_PATH = PIPELINE_ROOT / "cache" / "huggingface" / "paligemma-3b-pt-224"

LEFT_JOINT_NAMES = [f"left_tl_robot_joint{i}" for i in range(1, 8)]
RIGHT_JOINT_NAMES = [f"right_tl_robot_joint{i}" for i in range(1, 8)]
ALL_JOINT_NAMES = LEFT_JOINT_NAMES + RIGHT_JOINT_NAMES
LEFT_GRIPPER_INDEX = 7
RIGHT_GRIPPER_INDEX = 15
GRIPPER_OPENING_SCALE = 1000.0


def ensure_runtime() -> None:
    current_python = os.path.realpath(sys.executable)
    target_python = os.path.realpath(COMBINED_PYTHON)
    current_ld = os.environ.get("LD_LIBRARY_PATH", "")
    required = [str(ROS_LIB_DIR)] if ROS_LIB_DIR.is_dir() else []
    if current_python == target_python and all(path in current_ld for path in required):
        return
    if not os.path.exists(COMBINED_PYTHON):
        return
    env = os.environ.copy()
    parts = [part for part in current_ld.split(":") if part]
    env["LD_LIBRARY_PATH"] = ":".join([path for path in required if path not in parts] + parts)
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONPATH", None)
    os.execvpe(COMBINED_PYTHON, [COMBINED_PYTHON, *sys.argv], env)


ensure_runtime()
for path in (BASE_DIR, LEROBOT_SRC_DIR, ROS_SITE_PACKAGES):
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
from std_msgs.msg import Float32, Float64MultiArray, String, UInt16  # noqa: E402
from lerobot.configs import PreTrainedConfig  # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402
from lerobot.policies.factory import make_policy, make_pre_post_processors  # noqa: E402


@dataclass
class ImageFrame:
    rgb: np.ndarray
    received_at: float


ImageCrop = tuple[int, int, int, int]


def parse_image_crop(value: str) -> ImageCrop | None:
    value = str(value or "").strip()
    if not value:
        return None
    parts = [int(part.strip()) for part in value.split(",")]
    if len(parts) != 4:
        raise ValueError(f"crop must be x,y,width,height, got {value!r}")
    x, y, width, height = parts
    if x < 0 or y < 0 or width <= 0 or height <= 0:
        raise ValueError(f"invalid crop {value!r}: expected x>=0, y>=0, width>0, height>0")
    return x, y, width, height


def apply_image_crop(rgb: np.ndarray, crop: ImageCrop | None) -> np.ndarray:
    if crop is None:
        return rgb
    x, y, width, height = crop
    frame_height, frame_width = rgb.shape[:2]
    x0 = max(0, min(int(x), frame_width - 1))
    y0 = max(0, min(int(y), frame_height - 1))
    x1 = max(x0 + 1, min(x0 + int(width), frame_width))
    y1 = max(y0 + 1, min(y0 + int(height), frame_height))
    return rgb[y0:y1, x0:x1]


def image_msg_to_rgb_chw(msg: Image, image_size: int, crop: ImageCrop | None = None) -> np.ndarray:
    encoding = (msg.encoding or "").lower()
    channels_by_encoding = {
        "rgb8": 3,
        "bgr8": 3,
        "rgba8": 4,
        "bgra8": 4,
        "8uc3": 3,
        "mono8": 1,
    }
    if encoding not in channels_by_encoding:
        raise RuntimeError(f"Unsupported image encoding: {msg.encoding!r}")
    channels = channels_by_encoding[encoding]
    height = int(msg.height)
    width = int(msg.width)
    step = int(msg.step)
    min_step = width * channels
    if height <= 0 or width <= 0 or step < min_step:
        raise RuntimeError(
            f"Invalid image layout: height={height}, width={width}, step={step}, encoding={msg.encoding!r}"
        )
    data = np.frombuffer(msg.data, dtype=np.uint8)
    needed = height * step
    if data.size < needed:
        raise RuntimeError(f"Image payload too short: {data.size} < {needed}")
    pixels = data[:needed].reshape(height, step)[:, :min_step].reshape(height, width, channels)
    if encoding in ("rgb8", "8uc3"):
        rgb = pixels[:, :, :3]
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
    rgb = apply_image_crop(rgb, crop)
    if rgb.shape[0] != image_size or rgb.shape[1] != image_size:
        rgb = cv2.resize(rgb, (image_size, image_size), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.uint8)


def normalized_gripper(raw: float) -> float:
    if not math.isfinite(raw):
        return 1.0
    return float(np.clip(raw / GRIPPER_OPENING_SCALE, 0.0, 1.0))


def load_checkpoint_config(checkpoint: Path) -> Any:
    """Load older PI05 config code with a newer inert export flag.

    Some checkpoints include ``pre_chunked_action: false`` even though the
    locally installed PI05Config predates that optional field.  Parse a
    temporary compatibility copy instead of editing the user checkpoint.
    """
    try:
        return PreTrainedConfig.from_pretrained(checkpoint)
    except Exception:
        payload = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
        if payload.pop("pre_chunked_action", None) is not False:
            raise
        with tempfile.TemporaryDirectory(prefix="pi05_config_compat_") as temp_dir:
            (Path(temp_dir) / "config.json").write_text(json.dumps(payload), encoding="utf-8")
            return PreTrainedConfig.from_pretrained(temp_dir)


class HysteresisGripper:
    def __init__(self, open_threshold: float, close_threshold: float, initial_open: bool = True) -> None:
        if not 0 <= close_threshold <= open_threshold <= 1:
            raise ValueError("Expected 0 <= close_threshold <= open_threshold <= 1")
        self.open_threshold = float(open_threshold)
        self.close_threshold = float(close_threshold)
        self.is_open = bool(initial_open)

    def update(self, value: float) -> bool:
        value = float(np.clip(value, 0.0, 1.0))
        if value >= self.open_threshold:
            self.is_open = True
        elif value <= self.close_threshold:
            self.is_open = False
        return self.is_open


@dataclass(frozen=True)
class UrdfJoint:
    name: str
    parent: str
    child: str
    joint_type: str
    xyz: np.ndarray
    rpy: np.ndarray
    axis: np.ndarray


def _parse_xyz(value: str | None, default: tuple[float, float, float]) -> np.ndarray:
    if not value:
        return np.asarray(default, dtype=np.float64)
    values = [float(part) for part in value.split()]
    if len(values) != 3:
        raise ValueError(f"expected 3-vector, got {value!r}")
    return np.asarray(values, dtype=np.float64)


def _rpy_matrix(rpy: np.ndarray) -> np.ndarray:
    roll, pitch, yaw = [float(v) for v in rpy]
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.asarray([[1, 0, 0], [0, cr, -sr], [0, sr, cr]], dtype=np.float64)
    ry = np.asarray([[cp, 0, sp], [0, 1, 0], [-sp, 0, cp]], dtype=np.float64)
    rz = np.asarray([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]], dtype=np.float64)
    return rz @ ry @ rx


def _axis_angle_matrix(axis: np.ndarray, theta: float) -> np.ndarray:
    norm = float(np.linalg.norm(axis))
    if norm <= 0:
        raise ValueError("joint axis must be non-zero")
    x, y, z = [float(v) for v in axis / norm]
    c = math.cos(float(theta))
    s = math.sin(float(theta))
    one_c = 1.0 - c
    return np.asarray(
        [
            [c + x * x * one_c, x * y * one_c - z * s, x * z * one_c + y * s],
            [y * x * one_c + z * s, c + y * y * one_c, y * z * one_c - x * s],
            [z * x * one_c - y * s, z * y * one_c + x * s, c + z * z * one_c],
        ],
        dtype=np.float64,
    )


def _transform(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    t = np.eye(4, dtype=np.float64)
    t[:3, :3] = rotation
    t[:3, 3] = translation
    return t


class SimpleUrdfFk:
    def __init__(self, urdf_path: str, base_frame: str, end_frame: str) -> None:
        root = ET.parse(urdf_path).getroot()
        child_to_joint: dict[str, UrdfJoint] = {}
        for joint_el in root.findall("joint"):
            parent_el = joint_el.find("parent")
            child_el = joint_el.find("child")
            if parent_el is None or child_el is None:
                continue
            origin_el = joint_el.find("origin")
            axis_el = joint_el.find("axis")
            joint = UrdfJoint(
                name=str(joint_el.attrib["name"]),
                parent=str(parent_el.attrib["link"]),
                child=str(child_el.attrib["link"]),
                joint_type=str(joint_el.attrib.get("type", "fixed")),
                xyz=_parse_xyz(origin_el.attrib.get("xyz") if origin_el is not None else None, (0.0, 0.0, 0.0)),
                rpy=_parse_xyz(origin_el.attrib.get("rpy") if origin_el is not None else None, (0.0, 0.0, 0.0)),
                axis=_parse_xyz(axis_el.attrib.get("xyz") if axis_el is not None else None, (1.0, 0.0, 0.0)),
            )
            child_to_joint[joint.child] = joint

        chain_reversed: list[UrdfJoint] = []
        frame = end_frame
        while frame != base_frame:
            if frame not in child_to_joint:
                raise ValueError(f"could not trace URDF chain from {base_frame!r} to {end_frame!r}")
            joint = child_to_joint[frame]
            chain_reversed.append(joint)
            frame = joint.parent
        self.chain = list(reversed(chain_reversed))
        self.active_joint_names = [
            joint.name
            for joint in self.chain
            if joint.joint_type in ("revolute", "continuous", "prismatic")
        ]

    def fkine(self, joint_angles_rad: np.ndarray) -> np.ndarray:
        values = np.asarray(joint_angles_rad, dtype=np.float64).reshape(-1)
        if len(values) != len(self.active_joint_names):
            raise ValueError(f"expected {len(self.active_joint_names)} joints, got {len(values)}")
        joint_value = dict(zip(self.active_joint_names, values))
        pose = np.eye(4, dtype=np.float64)
        for joint in self.chain:
            pose = pose @ _transform(_rpy_matrix(joint.rpy), joint.xyz)
            if joint.joint_type in ("revolute", "continuous"):
                pose = pose @ _transform(_axis_angle_matrix(joint.axis, joint_value[joint.name]), np.zeros(3))
            elif joint.joint_type == "prismatic":
                pose = pose @ _transform(np.eye(3), joint.axis * joint_value[joint.name])
        return pose


class TcpWorkspaceLimiter:
    def __init__(
        self,
        urdf_path: str,
        min_z: float,
        left_min_x: float,
        right_min_x: float,
        max_tcp_step_m: float,
    ) -> None:
        self.min_z = float(min_z)
        self.left_min_x = float(left_min_x)
        self.right_min_x = float(right_min_x)
        self.max_tcp_step_m = float(max_tcp_step_m)
        self.left_fk = SimpleUrdfFk(urdf_path, "left_tl_robot_link0", "left_tl_robot_link_end")
        self.right_fk = SimpleUrdfFk(urdf_path, "right_tl_robot_link0", "right_tl_robot_link_end")

    def _xyz(self, side: str, joints_rad: np.ndarray) -> np.ndarray:
        fk = self.left_fk if side == "left" else self.right_fk
        pose = fk.fkine(np.asarray(joints_rad, dtype=np.float64))
        return np.asarray(pose[:3, 3], dtype=np.float64)

    def filter_action(self, action: np.ndarray, current_state: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
        filtered = np.asarray(action, dtype=np.float64).reshape(16).copy()
        current = np.asarray(current_state, dtype=np.float64).reshape(16)
        left_target_xyz = self._xyz("left", filtered[:7])
        right_target_xyz = self._xyz("right", filtered[8:15])
        left_current_xyz = self._xyz("left", current[:7])
        right_current_xyz = self._xyz("right", current[8:15])
        limited_sides: list[str] = []
        left_step_m = float(np.linalg.norm(left_target_xyz - left_current_xyz))
        right_step_m = float(np.linalg.norm(right_target_xyz - right_current_xyz))
        if (
            left_target_xyz[2] < self.min_z
            or (self.left_min_x > 0 and left_target_xyz[0] < self.left_min_x)
            or (self.max_tcp_step_m > 0 and left_step_m > self.max_tcp_step_m)
        ):
            filtered[:7] = current[:7]
            limited_sides.append("left")
        if (
            right_target_xyz[2] < self.min_z
            or (self.right_min_x > 0 and right_target_xyz[0] < self.right_min_x)
            or (self.max_tcp_step_m > 0 and right_step_m > self.max_tcp_step_m)
        ):
            filtered[8:15] = current[8:15]
            limited_sides.append("right")
        return filtered.astype(np.float32), {
            "min_tcp_z": self.min_z,
            "left_min_tcp_x": self.left_min_x,
            "right_min_tcp_x": self.right_min_x,
            "max_tcp_step_m": self.max_tcp_step_m,
            "left_target_xyz": left_target_xyz.tolist(),
            "right_target_xyz": right_target_xyz.tolist(),
            "left_current_xyz": left_current_xyz.tolist(),
            "right_current_xyz": right_current_xyz.tolist(),
            "left_target_z": float(left_target_xyz[2]),
            "right_target_z": float(right_target_xyz[2]),
            "left_current_z": float(left_current_xyz[2]),
            "right_current_z": float(right_current_xyz[2]),
            "left_step_m": left_step_m,
            "right_step_m": right_step_m,
            "limited_sides": limited_sides,
        }


def parse_joint_target_limits(urdf_path: Path, sdk_source: Path) -> tuple[np.ndarray, np.ndarray]:
    root = ET.parse(urdf_path).getroot()
    urdf_limits: dict[str, tuple[float, float]] = {}
    for joint in root.findall("joint"):
        limit = joint.find("limit")
        if limit is None or "lower" not in limit.attrib or "upper" not in limit.attrib:
            continue
        urdf_limits[joint.attrib.get("name", "")] = (
            float(limit.attrib["lower"]),
            float(limit.attrib["upper"]),
        )
    urdf_ordered = [
        urdf_limits[f"{side}_tl_robot_joint{index}"]
        for side in ("left", "right")
        for index in range(1, 8)
    ]
    urdf = np.asarray(urdf_ordered, dtype=np.float64)

    tree = ast.parse(sdk_source.read_text(encoding="utf-8"), filename=str(sdk_source))
    sdk_single = None
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if not any(isinstance(target, ast.Name) and target.id == "JOINT_LIMITS" for target in node.targets):
            continue
        if isinstance(node.value, ast.Call) and node.value.args:
            sdk_single = np.asarray(ast.literal_eval(node.value.args[0]), dtype=np.float64)
            break
    if sdk_single is None or sdk_single.shape != (7, 2):
        raise RuntimeError(f"Could not parse JOINT_LIMITS from {sdk_source}")
    sdk = np.radians(np.concatenate([sdk_single, sdk_single], axis=0))
    return np.maximum(urdf[:, 0], sdk[:, 0]), np.minimum(urdf[:, 1], sdk[:, 1])


def check_joint_target_limits(
    action: np.ndarray,
    lower: np.ndarray,
    upper: np.ndarray,
    tolerance_rad: float,
) -> tuple[str | None, dict[str, Any]]:
    target = np.concatenate([action[:7], action[8:15]]).astype(np.float64)
    below = target < lower - tolerance_rad
    above = target > upper + tolerance_rad
    bad = np.flatnonzero(below | above)
    info = {
        "lower_deg": np.degrees(lower).tolist(),
        "upper_deg": np.degrees(upper).tolist(),
        "target_deg": np.degrees(target).tolist(),
        "violating_joint_indices": bad.tolist(),
    }
    if not len(bad):
        return None, info
    details = ", ".join(
        f"J{index + 1}={math.degrees(target[index]):.2f}deg outside "
        f"[{math.degrees(lower[index]):.2f},{math.degrees(upper[index]):.2f}]"
        for index in bad
    )
    return f"joint target outside URDF/SDK intersection: {details}", info


class DualArmPolicyBridge:
    def __init__(
        self,
        joint_state_topic: str,
        left_target_topic: str,
        right_target_topic: str,
        left_gripper_topic: str,
        right_gripper_topic: str,
        left_gripper_target_topic: str,
        right_gripper_target_topic: str,
        left_gripper_feedback_topic: str,
        right_gripper_feedback_topic: str,
        global_image_topic: str,
        left_wrist_image_topic: str,
        right_wrist_image_topic: str,
        image_size: int,
        global_crop: ImageCrop | None,
        output_backend: str,
        initial_subtask: str,
        subtask_topic: str,
    ) -> None:
        if not rclpy.ok():
            rclpy.init(args=None, signal_handler_options=SignalHandlerOptions.NO)
        self._lock = threading.Lock()
        self._joints_rad: np.ndarray | None = None
        self._state_stamp = 0.0
        self._left_gripper: float | None = None
        self._right_gripper: float | None = None
        self._left_gripper_stamp = 0.0
        self._right_gripper_stamp = 0.0
        self._images: dict[str, ImageFrame] = {}
        self._image_errors: dict[str, str] = {}
        self._image_size = int(image_size)
        self._subtask = str(initial_subtask).strip()
        self._subtask_topic = str(subtask_topic).strip()
        self._subtask_stamp = time.monotonic() if self._subtask else 0.0
        self._image_crops: dict[str, ImageCrop | None] = {
            "global": global_crop,
            "left_wrist": None,
            "right_wrist": None,
        }
        self._output_backend = output_backend
        self._topics = {
            "joint_state": joint_state_topic,
            "global": global_image_topic,
            "left_wrist": left_wrist_image_topic,
            "right_wrist": right_wrist_image_topic,
            "left_gripper_feedback": left_gripper_feedback_topic,
            "right_gripper_feedback": right_gripper_feedback_topic,
        }

        self._node = Node("tcb705_dual_pi05_joint_target_rollout")
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self._node)
        self._node.create_subscription(JointState, joint_state_topic, self._on_joint_state, 20)
        self._node.create_subscription(Float32, left_gripper_feedback_topic, self._on_left_gripper, 20)
        self._node.create_subscription(Float32, right_gripper_feedback_topic, self._on_right_gripper, 20)
        self._node.create_subscription(Image, global_image_topic, lambda msg: self._on_image("global", msg), 10)
        self._node.create_subscription(
            Image, left_wrist_image_topic, lambda msg: self._on_image("left_wrist", msg), 10
        )
        self._node.create_subscription(
            Image, right_wrist_image_topic, lambda msg: self._on_image("right_wrist", msg), 10
        )
        if self._subtask_topic:
            self._node.create_subscription(String, self._subtask_topic, self._on_subtask, 10)
        self._thread = threading.Thread(target=self._spin, daemon=True, name="dual-rollout-ros")
        self._thread.start()
        time.sleep(0.75)
        if output_backend == "direct_sdk_replay":
            self._left_pub = self._node.create_publisher(Float64MultiArray, left_target_topic, 10)
            self._right_pub = self._node.create_publisher(Float64MultiArray, right_target_topic, 10)
        else:
            self._left_pub = self._node.create_publisher(JointState, left_target_topic, 10)
            self._right_pub = self._node.create_publisher(JointState, right_target_topic, 10)
        self._left_gripper_pub = self._node.create_publisher(UInt16, left_gripper_topic, 10)
        self._right_gripper_pub = self._node.create_publisher(UInt16, right_gripper_topic, 10)
        self._left_gripper_target_pub = self._node.create_publisher(
            Float32, left_gripper_target_topic, 10
        )
        self._right_gripper_target_pub = self._node.create_publisher(
            Float32, right_gripper_target_topic, 10
        )

    def _spin(self) -> None:
        try:
            self._executor.spin()
        except ExternalShutdownException:
            pass

    def _on_joint_state(self, msg: JointState) -> None:
        if len(msg.position) < 14:
            return
        mapping = {str(name): float(value) for name, value in zip(msg.name, msg.position)}
        if all(name in mapping for name in ALL_JOINT_NAMES):
            joints = [mapping[name] for name in ALL_JOINT_NAMES]
        else:
            joints = list(msg.position[:14])
        with self._lock:
            self._joints_rad = np.asarray(joints, dtype=np.float64)
            self._state_stamp = time.monotonic()

    def _on_left_gripper(self, msg: Float32) -> None:
        with self._lock:
            self._left_gripper = normalized_gripper(float(msg.data))
            self._left_gripper_stamp = time.monotonic()

    def _on_right_gripper(self, msg: Float32) -> None:
        with self._lock:
            self._right_gripper = normalized_gripper(float(msg.data))
            self._right_gripper_stamp = time.monotonic()

    def _on_image(self, role: str, msg: Image) -> None:
        try:
            image = image_msg_to_rgb_chw(msg, self._image_size, self._image_crops.get(role))
        except Exception as exc:
            with self._lock:
                self._image_errors[role] = str(exc)
            return
        with self._lock:
            self._images[role] = ImageFrame(rgb=image, received_at=time.monotonic())
            self._image_errors.pop(role, None)

    def _on_subtask(self, msg: String) -> None:
        subtask = str(msg.data).strip()
        with self._lock:
            if subtask == self._subtask:
                return
            self._subtask = subtask
            self._subtask_stamp = time.monotonic()
        self._node.get_logger().info(
            f"PI05 subtask updated: {subtask!r}" if subtask else "PI05 subtask cleared; using task only"
        )

    def wait_ready(self, timeout_sec: float, require_gripper: bool) -> None:
        deadline = time.monotonic() + float(timeout_sec)
        while time.monotonic() < deadline:
            with self._lock:
                ready = self._joints_rad is not None and all(
                    key in self._images for key in ("global", "left_wrist", "right_wrist")
                )
                if require_gripper:
                    ready = ready and self._left_gripper is not None and self._right_gripper is not None
                errors = dict(self._image_errors)
            if ready:
                return
            if errors:
                detail = ", ".join(f"{key}: {value}" for key, value in sorted(errors.items()))
                raise RuntimeError(f"Image decode failed: {detail}")
            time.sleep(0.02)
        raise RuntimeError(f"Timed out waiting for rollout inputs: {self._topics}")

    def observation(self, max_state_age_sec: float, max_image_age_sec: float, require_gripper: bool) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            if self._joints_rad is None:
                raise RuntimeError("No dual-arm joint state received")
            state_age = now - self._state_stamp
            if state_age > float(max_state_age_sec):
                raise RuntimeError(f"Dual-arm joint state is stale: {state_age:.3f}s")
            missing_images = [key for key in ("global", "left_wrist", "right_wrist") if key not in self._images]
            if missing_images:
                raise RuntimeError(f"Missing image(s): {missing_images}")
            image_ages = {key: now - self._images[key].received_at for key in ("global", "left_wrist", "right_wrist")}
            stale = {key: age for key, age in image_ages.items() if age > float(max_image_age_sec)}
            if stale:
                raise RuntimeError(f"Camera image stale: {stale}")
            if self._left_gripper is None or self._right_gripper is None:
                if require_gripper:
                    raise RuntimeError("Missing gripper feedback")
                left_gripper = right_gripper = 1.0
            else:
                left_age = now - self._left_gripper_stamp
                right_age = now - self._right_gripper_stamp
                if require_gripper and (left_age > max_state_age_sec or right_age > max_state_age_sec):
                    raise RuntimeError(
                        f"Gripper feedback stale: left={left_age:.3f}s right={right_age:.3f}s"
                    )
                left_gripper = self._left_gripper
                right_gripper = self._right_gripper

            joints = self._joints_rad.copy()
            state = np.concatenate(
                [joints[:7], [left_gripper], joints[7:14], [right_gripper]]
            ).astype(np.float32)
            images = {key: self._images[key].rgb.copy() for key in ("global", "left_wrist", "right_wrist")}
            subtask = self._subtask
        return {
            "state": state,
            "images": images,
            "state_age": state_age,
            "image_ages": image_ages,
            "subtask": subtask,
        }

    def publish_action(
        self,
        action: np.ndarray,
        apply_gripper: bool,
        left_open: bool,
        right_open: bool,
        gripper_command_mode: str,
        gripper_target_closed: float,
        gripper_target_open: float,
    ) -> None:
        action = np.asarray(action, dtype=np.float64).reshape(16)
        use_target_opening = apply_gripper and gripper_command_mode == "target_opening"
        if self._output_backend == "direct_sdk_replay":
            left = Float64MultiArray()
            right = Float64MultiArray()
            left_gripper_signal = (
                -1.0 if use_target_opening or not apply_gripper else (0.0 if left_open else 1.0)
            )
            right_gripper_signal = (
                -1.0 if use_target_opening or not apply_gripper else (0.0 if right_open else 1.0)
            )
            left.data = [*[float(x) for x in action[:7]], left_gripper_signal, 1.0]
            right.data = [*[float(x) for x in action[8:15]], right_gripper_signal, 1.0]
            self._left_pub.publish(left)
            self._right_pub.publish(right)
        else:
            left = JointState()
            left.header.stamp = self._node.get_clock().now().to_msg()
            left.name = LEFT_JOINT_NAMES
            left.position = action[:7].tolist()
            right = JointState()
            right.header.stamp = left.header.stamp
            right.name = RIGHT_JOINT_NAMES
            right.position = action[8:15].tolist()
            self._left_pub.publish(left)
            self._right_pub.publish(right)
        if use_target_opening:
            span = float(gripper_target_open) - float(gripper_target_closed)
            left_target = float(gripper_target_closed) + span * float(
                np.clip(action[LEFT_GRIPPER_INDEX], 0.0, 1.0)
            )
            right_target = float(gripper_target_closed) + span * float(
                np.clip(action[RIGHT_GRIPPER_INDEX], 0.0, 1.0)
            )
            self._left_gripper_target_pub.publish(Float32(data=left_target))
            self._right_gripper_target_pub.publish(Float32(data=right_target))
        elif apply_gripper:
            self._left_gripper_pub.publish(UInt16(data=0 if left_open else 1))
            self._right_gripper_pub.publish(UInt16(data=0 if right_open else 1))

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


def image_feature_keys(features: dict[str, Any]) -> list[str]:
    return sorted(key for key in features if key.startswith("observation.images."))


def build_policy_observation(
    sample: dict[str, Any],
    image_keys: list[str],
    task: str,
) -> dict[str, Any]:
    image_by_feature = {
        "observation.images.global": sample["images"]["global"],
        "observation.images.left_wrist": sample["images"]["left_wrist"],
        "observation.images.right_wrist": sample["images"]["right_wrist"],
    }
    subtask = str(sample.get("subtask", "")).strip()
    # PI05's current action model consumes the standard language-token field.
    # The tokenizer has an optional subtask field, but this PI05 model does not
    # pass it into ``predict_action_chunk``.  Compose the subtask into the
    # task prompt so the semantic command actually conditions action sampling.
    effective_task = task if not subtask else f"{task}\nCurrent subtask: {subtask}"
    obs: dict[str, Any] = {
        "task": effective_task,
        "observation.state": torch.from_numpy(sample["state"]),
    }
    for key in image_keys:
        if key not in image_by_feature:
            raise KeyError(f"Unsupported image feature for live rollout: {key}")
        obs[key] = torch.from_numpy(image_by_feature[key]).float().div(255.0)
    return obs


def check_action_safety(
    action: np.ndarray,
    current_state: np.ndarray,
    max_joint_step_rad: float,
) -> str | None:
    if action.shape != (16,) or not np.isfinite(action).all():
        return "action is not a finite 16-vector"
    target = np.concatenate([action[:7], action[8:15]])
    current = np.concatenate([current_state[:7], current_state[8:15]])
    if max_joint_step_rad > 0:
        delta = np.abs(target - current)
        numerical_tolerance_rad = math.radians(1e-5)
        if np.any(delta > max_joint_step_rad + numerical_tolerance_rad):
            index = int(np.argmax(delta))
            return (
                f"joint step J{index + 1}={math.degrees(delta[index]):.2f}deg exceeds "
                f"{math.degrees(max_joint_step_rad):.2f}deg"
            )
    if not (0.0 <= action[LEFT_GRIPPER_INDEX] <= 1.0 and 0.0 <= action[RIGHT_GRIPPER_INDEX] <= 1.0):
        return "gripper action outside [0,1]"
    return None


def limit_joint_target_step(
    action: np.ndarray,
    current_state: np.ndarray,
    max_joint_step_rad: float,
) -> tuple[np.ndarray, dict[str, Any]]:
    limited = np.asarray(action, dtype=np.float64).reshape(16).copy()
    current = np.asarray(current_state, dtype=np.float64).reshape(16)
    target_joints = np.concatenate([limited[:7], limited[8:15]])
    current_joints = np.concatenate([current[:7], current[8:15]])
    delta = target_joints - current_joints
    max_abs = float(np.max(np.abs(delta)))
    scale = 1.0
    if max_joint_step_rad > 0 and max_abs > max_joint_step_rad:
        scale = float(max_joint_step_rad / max_abs)
        target_joints = current_joints + delta * scale
        limited[:7] = target_joints[:7]
        limited[8:15] = target_joints[7:]
    limited_delta = target_joints - current_joints
    return limited.astype(np.float32), {
        "enabled": max_joint_step_rad > 0,
        "limited": scale < 1.0,
        "scale": scale,
        "raw_max_abs_joint_delta_deg": math.degrees(max_abs),
        "limited_max_abs_joint_delta_deg": math.degrees(float(np.max(np.abs(limited_delta)))),
        "raw_joint_delta_deg": np.degrees(delta).tolist(),
        "limited_joint_delta_deg": np.degrees(limited_delta).tolist(),
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="pretrained_model checkpoint directory")
    parser.add_argument("--dataset-root", default=str(DEFAULT_DATASET_ROOT))
    parser.add_argument("--repo-id", default=DEFAULT_DATASET_REPO_ID)
    parser.add_argument("--tokenizer-path", default=str(DEFAULT_TOKENIZER_PATH))
    parser.add_argument("--task", default=DEFAULT_TASK)
    parser.add_argument(
        "--subtask",
        default="",
        help="Optional current subtask text appended to the PI05 language prompt.",
    )
    parser.add_argument(
        "--subtask-topic",
        default="",
        help="Optional std_msgs/String topic; incoming text replaces --subtask during rollout.",
    )
    parser.add_argument("--steps", type=int, default=900)
    parser.add_argument("--control-hz", type=float, default=30.0)
    parser.add_argument("--replan-steps", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", default="cuda", choices=["cpu", "cuda"])
    parser.add_argument("--joint-state-topic", default="/tlibot_vr_direct_sdk/current_joint_states")
    parser.add_argument(
        "--output-backend",
        default="teleop_joint_state",
        choices=["teleop_joint_state", "direct_sdk_replay"],
    )
    parser.add_argument("--left-target-topic", default="/teleop/joint_targets_left")
    parser.add_argument("--right-target-topic", default="/teleop/joint_targets_right")
    parser.add_argument("--left-gripper-topic", default="/fd_robot/fd_gripper_left")
    parser.add_argument("--right-gripper-topic", default="/fd_robot/fd_gripper_right")
    parser.add_argument(
        "--gripper-command-mode",
        choices=["binary", "target_opening"],
        default="binary",
        help="binary publishes UInt16 open/close; target_opening publishes continuous Float32 opening targets",
    )
    parser.add_argument(
        "--left-gripper-target-topic",
        default="/fd_robot/manipulator/receive_movetgt_left",
    )
    parser.add_argument(
        "--right-gripper-target-topic",
        default="/fd_robot/manipulator/receive_movetgt_right",
    )
    parser.add_argument("--gripper-target-closed", type=float, default=3.0)
    parser.add_argument("--gripper-target-open", type=float, default=GRIPPER_OPENING_SCALE)
    parser.add_argument("--left-gripper-feedback-topic", default="/fd_robot/manipulator/left_current_opening_left")
    parser.add_argument("--right-gripper-feedback-topic", default="/fd_robot/manipulator/right_current_opening_right")
    parser.add_argument("--global-image-topic", default="/global_camera/color/image_raw")
    parser.add_argument("--left-wrist-image-topic", default="/left_wrist_camera/color/image_raw")
    parser.add_argument("--right-wrist-image-topic", default="/right_wrist_camera/color/image_raw")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument(
        "--global-crop",
        default="",
        help="crop global camera before resize, x,y,width,height in source pixels; empty disables crop",
    )
    parser.add_argument("--ready-timeout-sec", type=float, default=10.0)
    parser.add_argument("--max-state-age-sec", type=float, default=0.5)
    parser.add_argument("--max-image-age-sec", type=float, default=0.5)
    parser.add_argument("--max-joint-step-deg", type=float, default=8.0)
    parser.add_argument(
        "--limit-joint-step",
        action="store_true",
        help="scale the full dual-arm joint delta to max-joint-step-deg instead of rejecting it",
    )
    parser.add_argument("--max-tcp-step-m", type=float, default=0.0)
    parser.add_argument(
        "--min-tcp-z",
        type=float,
        default=0.0,
        help="minimum TCP z in each arm base frame; <=0 disables Cartesian z filtering",
    )
    parser.add_argument("--left-min-tcp-x", type=float, default=0.0)
    parser.add_argument("--right-min-tcp-x", type=float, default=0.0)
    parser.add_argument("--urdf-path", default=str(DEFAULT_URDF_PATH))
    parser.add_argument("--sdk-limit-source", default=str(DEFAULT_SDK_LIMIT_SOURCE))
    parser.add_argument("--joint-limit-tolerance-deg", type=float, default=0.01)
    parser.add_argument("--enforce-joint-limits", action="store_true")
    parser.add_argument("--stop-on-joint-limit", action="store_true")
    parser.add_argument("--confirm-first-action", action="store_true")
    parser.add_argument(
        "--stop-on-workspace-limit",
        action="store_true",
        help="stop rollout once a Cartesian workspace limit is hit repeatedly",
    )
    parser.add_argument("--workspace-limit-stop-count", type=int, default=1)
    parser.add_argument("--apply-gripper", action="store_true")
    parser.add_argument("--gripper-open-threshold", type=float, default=0.65)
    parser.add_argument("--gripper-close-threshold", type=float, default=0.35)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--warmup-inferences", type=int, default=0)
    parser.add_argument("--debug-dir", default="")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.steps <= 0 or args.control_hz <= 0 or args.replan_steps <= 0:
        raise ValueError("steps, control-hz and replan-steps must be positive")
    if args.warmup_inferences < 0:
        raise ValueError("warmup-inferences must be non-negative")
    if args.workspace_limit_stop_count <= 0:
        raise ValueError("workspace-limit-stop-count must be positive")
    if args.image_size <= 0 or args.max_state_age_sec <= 0 or args.max_image_age_sec <= 0:
        raise ValueError("image/state age limits and image-size must be positive")
    if args.max_joint_step_deg < 0 or args.max_tcp_step_m < 0 or args.joint_limit_tolerance_deg < 0:
        raise ValueError("joint/TCP step limits and joint-limit tolerance must be non-negative")
    if not math.isfinite(args.gripper_target_closed) or not math.isfinite(args.gripper_target_open):
        raise ValueError("gripper target endpoints must be finite")
    global_crop = parse_image_crop(args.global_crop)
    workspace_limit_enabled = (
        args.min_tcp_z > 0
        or args.left_min_tcp_x > 0
        or args.right_min_tcp_x > 0
        or args.max_tcp_step_m > 0
    )
    if workspace_limit_enabled and not Path(args.urdf_path).expanduser().is_file():
        raise FileNotFoundError(f"URDF not found for TCP workspace limit: {args.urdf_path}")
    joint_lower = joint_upper = None
    if args.enforce_joint_limits:
        urdf_path = Path(args.urdf_path).expanduser().resolve()
        sdk_limit_source = Path(args.sdk_limit_source).expanduser().resolve()
        if not urdf_path.is_file() or not sdk_limit_source.is_file():
            raise FileNotFoundError(
                f"Joint-limit sources missing: urdf={urdf_path}, sdk={sdk_limit_source}"
            )
        joint_lower, joint_upper = parse_joint_target_limits(urdf_path, sdk_limit_source)

    checkpoint = Path(args.checkpoint).expanduser().resolve()
    dataset_root = Path(args.dataset_root).expanduser().resolve()
    tokenizer_path = Path(args.tokenizer_path).expanduser().resolve()
    for path, label in (
        (checkpoint / "config.json", "checkpoint config"),
        (dataset_root / "meta" / "info.json", "dataset metadata"),
        (tokenizer_path / "tokenizer_config.json", "local tokenizer"),
    ):
        if not path.is_file():
            raise FileNotFoundError(f"{label} not found: {path}")
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")

    cfg = load_checkpoint_config(checkpoint)
    cfg.pretrained_path = str(checkpoint)
    cfg.device = str(device)
    dataset = LeRobotDataset(args.repo_id, root=dataset_root)
    features = dataset.meta.features
    state_shape = tuple(features["observation.state"]["shape"])
    action_shape = tuple(features["action"]["shape"])
    if state_shape != (16,) or action_shape != (16,):
        raise RuntimeError(f"Unsupported dataset contract: state={state_shape}, action={action_shape}")
    image_keys = image_feature_keys(features)
    expected = {
        "observation.images.global",
        "observation.images.left_wrist",
        "observation.images.right_wrist",
    }
    if set(image_keys) != expected:
        raise RuntimeError(f"Live rollout expects image keys {sorted(expected)}, got {image_keys}")

    policy = make_policy(cfg, ds_meta=dataset.meta)
    preprocessor, postprocessor = make_pre_post_processors(
        cfg,
        pretrained_path=str(checkpoint),
        dataset_stats=dataset.meta.stats,
        preprocessor_overrides={
            "device_processor": {"device": str(device)},
            "tokenizer_processor": {"tokenizer_name": str(tokenizer_path)},
        },
    )
    policy = policy.to(device)
    policy.eval()
    generator = torch.Generator(device=device).manual_seed(args.seed) if args.seed >= 0 else None

    def predict_chunk(sample: dict[str, Any], noise_generator: torch.Generator | None) -> tuple[np.ndarray, float]:
        obs = build_policy_observation(sample, image_keys, args.task)
        processed = preprocessor(obs)
        noise = torch.randn(
            (1, cfg.chunk_size, cfg.max_action_dim),
            generator=noise_generator,
            device=device,
        )
        started = time.perf_counter()
        output = policy.predict_action_chunk(processed, noise=noise)
        output = postprocessor(output)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        return output[0].detach().cpu().numpy().astype(np.float32), (time.perf_counter() - started) * 1000.0

    debug_dir = (
        Path(args.debug_dir).expanduser().resolve()
        if args.debug_dir
        else DEFAULT_DEBUG_DIR / time.strftime("%Y%m%d_%H%M%S")
    )
    debug_dir.mkdir(parents=True, exist_ok=False)
    debug_file = (debug_dir / "rollout.jsonl").open("w", encoding="utf-8")
    (debug_dir / "run_config.json").write_text(
        json.dumps(
            {
                "args": vars(args),
                "checkpoint": str(checkpoint),
                "dataset_root": str(dataset_root),
                "image_keys": image_keys,
                "global_crop": global_crop,
                "initial_subtask": str(args.subtask).strip(),
                "subtask_topic": str(args.subtask_topic).strip(),
                "use_relative_actions": bool(getattr(cfg, "use_relative_actions", False)),
                "action_mode": (
                    "relative_joint_delta"
                    if bool(getattr(cfg, "use_relative_actions", False))
                    else "absolute_joint_target"
                ),
                "normalization_mapping": {str(k): str(v) for k, v in cfg.normalization_mapping.items()},
            },
            indent=2,
            ensure_ascii=False,
            default=str,
        )
        + "\n",
        encoding="utf-8",
    )

    bridge = DualArmPolicyBridge(
        args.joint_state_topic,
        args.left_target_topic,
        args.right_target_topic,
        args.left_gripper_topic,
        args.right_gripper_topic,
        args.left_gripper_target_topic,
        args.right_gripper_target_topic,
        args.left_gripper_feedback_topic,
        args.right_gripper_feedback_topic,
        args.global_image_topic,
        args.left_wrist_image_topic,
        args.right_wrist_image_topic,
        args.image_size,
        global_crop,
        args.output_backend,
        args.subtask,
        args.subtask_topic,
    )
    left_gripper = HysteresisGripper(args.gripper_open_threshold, args.gripper_close_threshold)
    right_gripper = HysteresisGripper(args.gripper_open_threshold, args.gripper_close_threshold)
    workspace_limiter = (
        TcpWorkspaceLimiter(
            str(Path(args.urdf_path).expanduser().resolve()),
            args.min_tcp_z,
            args.left_min_tcp_x,
            args.right_min_tcp_x,
            args.max_tcp_step_m,
        )
        if workspace_limit_enabled
        else None
    )
    max_joint_step = math.radians(float(args.max_joint_step_deg))
    period = 1.0 / float(args.control_hz)
    current_chunk: np.ndarray | None = None
    chunk_index = 0
    rejected = 0
    workspace_limit_streak = 0
    first_action_reviewed = False
    live_publish_confirmed = not args.confirm_first_action or args.dry_run
    try:
        bridge.wait_ready(args.ready_timeout_sec, require_gripper=args.apply_gripper)
        if args.warmup_inferences:
            warmup_generator = (
                torch.Generator(device=device).manual_seed(args.seed + 1000003)
                if args.seed >= 0
                else None
            )
            with torch.inference_mode():
                for warmup_index in range(args.warmup_inferences):
                    warmup_sample = bridge.observation(
                        args.max_state_age_sec,
                        args.max_image_age_sec,
                        require_gripper=args.apply_gripper,
                    )
                    _, warmup_ms = predict_chunk(warmup_sample, warmup_generator)
                    print(
                        f"Warm-up inference {warmup_index + 1}/{args.warmup_inferences}: "
                        f"{warmup_ms:.1f} ms (no action published)"
                    )
        print(
            f"Starting rollout steps={args.steps} control_hz={args.control_hz} "
            f"replan_steps={args.replan_steps} dry_run={args.dry_run} apply_gripper={args.apply_gripper} "
            f"gripper_command_mode={args.gripper_command_mode} "
            f"workspace_limit={'enabled' if workspace_limiter is not None else 'disabled'} "
            f"min_tcp_z={args.min_tcp_z} left_min_tcp_x={args.left_min_tcp_x} right_min_tcp_x={args.right_min_tcp_x}"
        )
        next_t = time.perf_counter()
        with torch.inference_mode():
            for step in range(int(args.steps)):
                next_t += period
                sample = bridge.observation(
                    args.max_state_age_sec,
                    args.max_image_age_sec,
                    require_gripper=args.apply_gripper,
                )
                decision_started = time.perf_counter()
                need_infer = current_chunk is None or chunk_index >= len(current_chunk) or step % args.replan_steps == 0
                inference_ms = 0.0
                if need_infer:
                    current_chunk, inference_ms = predict_chunk(sample, generator)
                    chunk_index = 0
                raw_action = np.asarray(current_chunk[chunk_index], dtype=np.float32)
                chunk_index += 1
                joint_limit_reason: str | None = None
                joint_limit_info: dict[str, Any] | None = None
                if args.enforce_joint_limits:
                    assert joint_lower is not None and joint_upper is not None
                    joint_limit_reason, joint_limit_info = check_joint_target_limits(
                        raw_action,
                        joint_lower,
                        joint_upper,
                        math.radians(args.joint_limit_tolerance_deg),
                    )
                joint_step_limit_info: dict[str, Any] | None = None
                if joint_limit_reason is None and args.limit_joint_step:
                    guarded_action, joint_step_limit_info = limit_joint_target_step(
                        raw_action,
                        sample["state"],
                        max_joint_step,
                    )
                else:
                    guarded_action = raw_action
                workspace_limit_info: dict[str, Any] | None = None
                if joint_limit_reason is None and workspace_limiter is not None:
                    action, workspace_limit_info = workspace_limiter.filter_action(
                        guarded_action, sample["state"]
                    )
                else:
                    action = guarded_action
                workspace_limited = bool(
                    workspace_limit_info is not None and workspace_limit_info.get("limited_sides")
                )
                if workspace_limited:
                    workspace_limit_streak += 1
                else:
                    workspace_limit_streak = 0
                workspace_stop_reason: str | None = None
                if args.stop_on_workspace_limit and workspace_limit_streak >= args.workspace_limit_stop_count:
                    workspace_stop_reason = (
                        "workspace limit hit "
                        f"{workspace_limit_streak} consecutive step(s): "
                        f"{workspace_limit_info.get('limited_sides') if workspace_limit_info else []}"
                    )
                action = action.copy()
                action[LEFT_GRIPPER_INDEX] = np.clip(action[LEFT_GRIPPER_INDEX], 0.0, 1.0)
                action[RIGHT_GRIPPER_INDEX] = np.clip(action[RIGHT_GRIPPER_INDEX], 0.0, 1.0)
                reason = joint_limit_reason or check_action_safety(action, sample["state"], max_joint_step)
                joint_limit_stop_reason = (
                    joint_limit_reason if args.stop_on_joint_limit and joint_limit_reason is not None else None
                )
                stop_reason = joint_limit_stop_reason or workspace_stop_reason
                decision_latency_ms = (time.perf_counter() - decision_started) * 1000.0
                if not first_action_reviewed and args.confirm_first_action:
                    current_joints = np.concatenate([sample["state"][:7], sample["state"][8:15]])
                    target_joints = np.concatenate([raw_action[:7], raw_action[8:15]])
                    preview = {
                        "joint_delta_deg": np.degrees(target_joints - current_joints).tolist(),
                        "max_abs_joint_delta_deg": float(
                            np.max(np.abs(np.degrees(target_joints - current_joints)))
                        ),
                        "joint_limit": joint_limit_info,
                        "joint_step_limit": joint_step_limit_info,
                        "workspace": workspace_limit_info,
                        "reject_reason": reason,
                        "stop_reason": stop_reason,
                    }
                    print("First action review:")
                    print(json.dumps(preview, indent=2, ensure_ascii=False))
                    first_action_reviewed = True
                if not live_publish_confirmed and reason is None and stop_reason is None:
                    try:
                        confirmation = input("Type PUBLISH to allow live commands: ").strip()
                    except EOFError:
                        confirmation = ""
                    if confirmation == "PUBLISH":
                        live_publish_confirmed = True
                    else:
                        stop_reason = "first live action was not manually confirmed"
                left_open = left_gripper.update(float(action[LEFT_GRIPPER_INDEX]))
                right_open = right_gripper.update(float(action[RIGHT_GRIPPER_INDEX]))
                if reason is not None:
                    rejected += 1
                elif stop_reason is not None:
                    rejected += 1
                elif not args.dry_run:
                    bridge.publish_action(
                        action,
                        args.apply_gripper,
                        left_open,
                        right_open,
                        args.gripper_command_mode,
                        args.gripper_target_closed,
                        args.gripper_target_open,
                    )
                debug_file.write(
                    json.dumps(
                        {
                            "step": step,
                            "chunk_index": chunk_index - 1,
                            "inference_ms": inference_ms,
                            "decision_latency_ms": decision_latency_ms,
                            "rejected": reason is not None or stop_reason is not None,
                            "reject_reason": reason,
                            "stop_reason": stop_reason,
                            "left_gripper_open": left_open,
                            "right_gripper_open": right_open,
                            "left_gripper_target": float(args.gripper_target_closed)
                            + (float(args.gripper_target_open) - float(args.gripper_target_closed))
                            * float(action[LEFT_GRIPPER_INDEX]),
                            "right_gripper_target": float(args.gripper_target_closed)
                            + (float(args.gripper_target_open) - float(args.gripper_target_closed))
                            * float(action[RIGHT_GRIPPER_INDEX]),
                            "state": sample["state"].tolist(),
                            "task": args.task,
                            "subtask": sample["subtask"],
                            "raw_action": raw_action.tolist(),
                            "action": action.tolist(),
                            "workspace": workspace_limit_info,
                            "tcp_z_limit": workspace_limit_info,
                            "joint_limit": joint_limit_info,
                            "joint_step_limit": joint_step_limit_info,
                            "state_age": sample["state_age"],
                            "image_ages": sample["image_ages"],
                        },
                        ensure_ascii=False,
                    )
                    + "\n"
                )
                debug_file.flush()
                if stop_reason is not None:
                    print(f"Stopping rollout: {stop_reason}")
                    break
                sleep_t = next_t - time.perf_counter()
                if sleep_t > 0:
                    time.sleep(sleep_t)
                else:
                    next_t = time.perf_counter()
        print(f"Rollout done. rejected={rejected}, report={debug_dir}")
    finally:
        debug_file.close()
        bridge.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
