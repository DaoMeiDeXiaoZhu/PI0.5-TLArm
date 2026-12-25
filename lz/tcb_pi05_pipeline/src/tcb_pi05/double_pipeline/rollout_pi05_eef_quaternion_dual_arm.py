#!/usr/bin/env python3
"""Run a PI0.5 16D absolute-EEF policy on the TCB705 direct-SDK replay inputs.

This entrypoint is intentionally separate from ``rollout_pi05_joint_target_dual_arm.py``.
It expects the state/action contract used by the EEF-quaternion dataset:

  left xyz + quaternion(wxyz) + gripper + right xyz + quaternion(wxyz) + gripper

The direct-SDK node supplies current poses as ``xyz + quaternion(xyzw)`` on
``/tlibot_vr_direct_sdk/arm_pose_{left,right}``, and accepts absolute replay
commands as ``xyz + rpy + gripper_signal + active``.  This script performs only
those representation conversions; IK and servoJ remain in the direct-SDK node.
It is dry-run by default. Pass ``--execute`` only after the direct-SDK node is
running with replay inputs enabled and the first-action preview is acceptable.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import tempfile
import threading
import time
from typing import Any

COMBINED_PYTHON = "/home/ubuntu/miniconda3/envs/lerobot_pi05/bin/python"
ROS_DISTRO = os.environ.get("ROS_DISTRO") or "jazzy"
ROS_LIB_DIR = Path(f"/opt/ros/{ROS_DISTRO}/lib")
ROS_SITE_PACKAGES = ROS_LIB_DIR / "python3.12" / "site-packages"
BASE_DIR = Path(__file__).resolve().parent
PIPELINE_ROOT = BASE_DIR.parents[2]
LEROBOT_SRC_DIR = PIPELINE_ROOT / "code" / "lerobot" / "src"

DEFAULT_CHECKPOINT = Path("/home/ubuntu/lz/721eff/040000/pretrained_model")
DEFAULT_DATASET_ROOT = (
    PIPELINE_ROOT / "data" / "lerobot_v3" / "dual_arm_fold_shorts_eef_quaternion_state16_top140_clean_v1"
)
DEFAULT_DATASET_REPO_ID = "local/dual_arm_fold_shorts_eef_quaternion_state16_top140_clean_v1"
DEFAULT_TOKENIZER_PATH = PIPELINE_ROOT / "cache" / "huggingface" / "paligemma-3b-pt-224"
DEFAULT_REPORT_DIR = BASE_DIR / "rollout_reports_eef"

LEFT_POSE_TOPIC = "/tlibot_vr_direct_sdk/arm_pose_left"
RIGHT_POSE_TOPIC = "/tlibot_vr_direct_sdk/arm_pose_right"
LEFT_TARGET_TOPIC = "/left/rollout/eef_pose_absolute_raw"
RIGHT_TARGET_TOPIC = "/right/rollout/eef_pose_absolute_raw"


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
for path in (LEROBOT_SRC_DIR, ROS_SITE_PACKAGES):
    if path.is_dir() and str(path) not in sys.path:
        sys.path.insert(0, str(path))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import rclpy  # noqa: E402
import torch  # noqa: E402
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import qos_profile_sensor_data  # noqa: E402
from rclpy.signals import SignalHandlerOptions  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402
from sensor_msgs.msg import Image  # noqa: E402
from std_msgs.msg import Float32, Float64MultiArray  # noqa: E402
from lerobot.configs import PreTrainedConfig  # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402
from lerobot.policies.factory import make_policy, make_pre_post_processors  # noqa: E402


def load_checkpoint_config(checkpoint: Path) -> Any:
    """Accept newer exports whose only extra config flag is false."""
    try:
        return PreTrainedConfig.from_pretrained(checkpoint)
    except Exception:
        payload = json.loads((checkpoint / "config.json").read_text(encoding="utf-8"))
        if payload.pop("pre_chunked_action", None) is not False:
            raise
        with tempfile.TemporaryDirectory(prefix="pi05_config_compat_") as temp_dir:
            (Path(temp_dir) / "config.json").write_text(json.dumps(payload), encoding="utf-8")
            return PreTrainedConfig.from_pretrained(temp_dir)


def parse_crop(value: str) -> tuple[int, int, int, int] | None:
    if not str(value).strip():
        return None
    values = [int(part.strip()) for part in value.split(",")]
    if len(values) != 4 or values[0] < 0 or values[1] < 0 or values[2] <= 0 or values[3] <= 0:
        raise ValueError(f"crop must be x,y,width,height, got {value!r}")
    return tuple(values)  # type: ignore[return-value]


def image_to_chw(message: Image, image_size: int, crop: tuple[int, int, int, int] | None) -> np.ndarray:
    encoding = (message.encoding or "").lower()
    channels = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4, "mono8": 1}.get(encoding)
    if channels is None or message.height <= 0 or message.width <= 0 or message.step < message.width * channels:
        raise RuntimeError(f"unsupported image layout: encoding={message.encoding!r}")
    needed = int(message.height) * int(message.step)
    raw = np.frombuffer(message.data, dtype=np.uint8)
    if raw.size < needed:
        raise RuntimeError(f"short image payload: {raw.size} < {needed}")
    pixels = raw[:needed].reshape(message.height, message.step)[:, : message.width * channels]
    pixels = pixels.reshape(message.height, message.width, channels)
    if encoding == "bgr8":
        rgb = pixels[:, :, ::-1]
    elif encoding == "bgra8":
        rgb = pixels[:, :, [2, 1, 0]]
    elif encoding == "mono8":
        rgb = np.repeat(pixels, 3, axis=2)
    else:
        rgb = pixels[:, :, :3]
    if crop is not None:
        x, y, width, height = crop
        rgb = rgb[y : min(y + height, rgb.shape[0]), x : min(x + width, rgb.shape[1])]
    if rgb.size == 0:
        raise RuntimeError("image crop is empty")
    if rgb.shape[:2] != (image_size, image_size):
        rgb = cv2.resize(rgb, (image_size, image_size), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(rgb.transpose(2, 0, 1), dtype=np.uint8)


def normalize_gripper(value: float) -> float:
    return float(np.clip(value / 1000.0, 0.0, 1.0)) if math.isfinite(value) else 1.0


def pose_xyzw_to_state_wxyz(pose: np.ndarray, gripper: float) -> np.ndarray:
    pose = np.asarray(pose, dtype=np.float64)
    if pose.shape != (7,) or not np.isfinite(pose).all():
        raise ValueError(f"invalid direct-SDK pose: {pose}")
    quaternion_xyzw = pose[3:7]
    norm = float(np.linalg.norm(quaternion_xyzw))
    if norm <= 1e-8:
        raise ValueError("direct-SDK pose has a zero quaternion")
    quaternion_xyzw = quaternion_xyzw / norm
    return np.asarray([*pose[:3], quaternion_xyzw[3], *quaternion_xyzw[:3], gripper], dtype=np.float32)


def state_wxyz_to_rotation(values: np.ndarray) -> Rotation:
    quaternion_wxyz = np.asarray(values, dtype=np.float64)
    norm = float(np.linalg.norm(quaternion_wxyz))
    if norm <= 1e-8:
        raise ValueError("action has a zero quaternion")
    return Rotation.from_quat((quaternion_wxyz / norm)[[1, 2, 3, 0]])


def normalize_action(action: np.ndarray) -> np.ndarray:
    action = np.asarray(action, dtype=np.float64).reshape(16).copy()
    if not np.isfinite(action).all():
        raise ValueError("action contains NaN or inf")
    for start in (0, 8):
        quaternion = action[start + 3 : start + 7]
        norm = float(np.linalg.norm(quaternion))
        if norm <= 1e-8:
            raise ValueError(f"action {start // 8} has a zero quaternion")
        action[start + 3 : start + 7] = quaternion / norm
        action[start + 7] = float(np.clip(action[start + 7], 0.0, 1.0))
    return action.astype(np.float32)


def action_to_message(action: np.ndarray, side: str, active: bool, apply_gripper: bool, threshold: float) -> Float64MultiArray:
    start = 0 if side == "left" else 8
    values = np.asarray(action[start : start + 8], dtype=np.float64)
    rpy = state_wxyz_to_rotation(values[3:7]).as_euler("xyz", degrees=False)
    gripper_signal = 0.0 if values[7] >= threshold else 1.0
    message = Float64MultiArray()
    message.data = [*values[:3].tolist(), *rpy.tolist(), gripper_signal if apply_gripper else -1.0, 1.0 if active else 0.0]
    return message


class EefPolicyBridge:
    def __init__(self, args: argparse.Namespace, global_crop: tuple[int, int, int, int] | None) -> None:
        if not rclpy.ok():
            rclpy.init(args=None, signal_handler_options=SignalHandlerOptions.NO)
        self._lock = threading.Lock()
        self._poses: dict[str, np.ndarray] = {}
        self._pose_stamps: dict[str, float] = {}
        self._grippers: dict[str, float] = {}
        self._gripper_stamps: dict[str, float] = {}
        self._images: dict[str, tuple[np.ndarray, float]] = {}
        self._image_errors: dict[str, str] = {}
        self._image_size = int(args.image_size)
        self._global_crop = global_crop
        self._node = Node("tcb705_dual_pi05_eef_quaternion_rollout")
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self._node)
        self._node.create_subscription(Float64MultiArray, args.left_pose_topic, lambda m: self._on_pose("left", m), qos_profile_sensor_data)
        self._node.create_subscription(Float64MultiArray, args.right_pose_topic, lambda m: self._on_pose("right", m), qos_profile_sensor_data)
        self._node.create_subscription(Float32, args.left_gripper_feedback_topic, lambda m: self._on_gripper("left", m), qos_profile_sensor_data)
        self._node.create_subscription(Float32, args.right_gripper_feedback_topic, lambda m: self._on_gripper("right", m), qos_profile_sensor_data)
        self._node.create_subscription(Image, args.global_image_topic, lambda m: self._on_image("global", m), qos_profile_sensor_data)
        self._node.create_subscription(Image, args.left_wrist_image_topic, lambda m: self._on_image("left_wrist", m), qos_profile_sensor_data)
        self._node.create_subscription(Image, args.right_wrist_image_topic, lambda m: self._on_image("right_wrist", m), qos_profile_sensor_data)
        self._left_pub = self._node.create_publisher(Float64MultiArray, args.left_target_topic, qos_profile_sensor_data)
        self._right_pub = self._node.create_publisher(Float64MultiArray, args.right_target_topic, qos_profile_sensor_data)
        self._thread = threading.Thread(target=self._spin, daemon=True, name="eef-rollout-ros")
        self._thread.start()

    def _spin(self) -> None:
        try:
            self._executor.spin()
        except ExternalShutdownException:
            pass

    def _on_pose(self, side: str, message: Float64MultiArray) -> None:
        values = np.asarray(message.data, dtype=np.float64)
        if values.size != 7 or not np.isfinite(values).all() or np.linalg.norm(values[3:7]) <= 1e-8:
            return
        with self._lock:
            self._poses[side] = values.copy()
            self._pose_stamps[side] = time.monotonic()

    def _on_gripper(self, side: str, message: Float32) -> None:
        with self._lock:
            self._grippers[side] = normalize_gripper(float(message.data))
            self._gripper_stamps[side] = time.monotonic()

    def _on_image(self, role: str, message: Image) -> None:
        try:
            image = image_to_chw(message, self._image_size, self._global_crop if role == "global" else None)
        except Exception as exc:
            with self._lock:
                self._image_errors[role] = str(exc)
            return
        with self._lock:
            self._images[role] = (image, time.monotonic())
            self._image_errors.pop(role, None)

    def wait_ready(self, timeout_sec: float, require_gripper: bool) -> None:
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            with self._lock:
                ready = set(self._poses) == {"left", "right"} and set(self._images) == {"global", "left_wrist", "right_wrist"}
                if require_gripper:
                    ready = ready and set(self._grippers) == {"left", "right"}
                errors = dict(self._image_errors)
            if ready:
                return
            if errors:
                raise RuntimeError(f"camera decode failed: {errors}")
            time.sleep(0.02)
        raise RuntimeError("timed out waiting for EEF poses and cameras")

    def observation(self, max_pose_age: float, max_image_age: float, require_gripper: bool) -> dict[str, Any]:
        now = time.monotonic()
        with self._lock:
            missing = {"left", "right"} - set(self._poses)
            if missing:
                raise RuntimeError(f"missing pose feedback: {sorted(missing)}")
            pose_ages = {side: now - self._pose_stamps[side] for side in ("left", "right")}
            if any(age > max_pose_age for age in pose_ages.values()):
                raise RuntimeError(f"EEF pose feedback stale: {pose_ages}")
            missing_images = {"global", "left_wrist", "right_wrist"} - set(self._images)
            if missing_images:
                raise RuntimeError(f"missing images: {sorted(missing_images)}")
            image_ages = {key: now - self._images[key][1] for key in self._images}
            if any(age > max_image_age for age in image_ages.values()):
                raise RuntimeError(f"camera image stale: {image_ages}")
            if require_gripper and set(self._grippers) != {"left", "right"}:
                raise RuntimeError("missing gripper feedback")
            if require_gripper and any(now - self._gripper_stamps[s] > max_pose_age for s in ("left", "right")):
                raise RuntimeError("gripper feedback is stale")
            left_gripper = self._grippers.get("left", 1.0)
            right_gripper = self._grippers.get("right", 1.0)
            state = np.concatenate((pose_xyzw_to_state_wxyz(self._poses["left"], left_gripper), pose_xyzw_to_state_wxyz(self._poses["right"], right_gripper)))
            images = {key: self._images[key][0].copy() for key in self._images}
        return {"state": state.astype(np.float32), "images": images, "pose_ages": pose_ages, "image_ages": image_ages}

    def publish(self, action: np.ndarray, apply_gripper: bool, threshold: float, active: bool) -> None:
        self._left_pub.publish(action_to_message(action, "left", active, apply_gripper, threshold))
        self._right_pub.publish(action_to_message(action, "right", active, apply_gripper, threshold))

    def close(self) -> None:
        try:
            self._executor.shutdown()
        except Exception:
            pass
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._node.destroy_node()


def guard_action(action: np.ndarray, state: np.ndarray, max_pos_step_m: float, max_rot_step_rad: float, limit: bool) -> tuple[np.ndarray, dict[str, Any], str | None]:
    action = normalize_action(action)
    state = np.asarray(state, dtype=np.float64).reshape(16)
    scales: list[float] = []
    details: dict[str, Any] = {}
    for side, start in (("left", 0), ("right", 8)):
        position_delta = action[start : start + 3] - state[start : start + 3]
        position_step = float(np.linalg.norm(position_delta))
        current_rotation = state_wxyz_to_rotation(state[start + 3 : start + 7])
        target_rotation = state_wxyz_to_rotation(action[start + 3 : start + 7])
        rotation_delta = target_rotation * current_rotation.inv()
        rotation_step = float(rotation_delta.magnitude())
        scale = 1.0
        if max_pos_step_m > 0 and position_step > max_pos_step_m:
            scale = min(scale, max_pos_step_m / position_step)
        if max_rot_step_rad > 0 and rotation_step > max_rot_step_rad:
            scale = min(scale, max_rot_step_rad / rotation_step)
        details[side] = {"position_step_m": position_step, "rotation_step_rad": rotation_step, "scale": scale}
        scales.append(scale)
    scale = min(scales)
    if scale < 1.0 and not limit:
        return action, details, f"EEF action step exceeds limit: {details}"
    if scale < 1.0:
        for _, start in (("left", 0), ("right", 8)):
            action[start : start + 3] = state[start : start + 3] + scale * (action[start : start + 3] - state[start : start + 3])
            current_rotation = state_wxyz_to_rotation(state[start + 3 : start + 7])
            target_rotation = state_wxyz_to_rotation(action[start + 3 : start + 7])
            limited_rotation = Rotation.from_rotvec((target_rotation * current_rotation.inv()).as_rotvec() * scale) * current_rotation
            xyzw = limited_rotation.as_quat()
            action[start + 3 : start + 7] = xyzw[[3, 0, 1, 2]]
        details["global_scale"] = scale
    return action.astype(np.float32), details, None


def build_policy_observation(sample: dict[str, Any], image_keys: list[str], task: str) -> dict[str, Any]:
    image_map = {
        "observation.images.global": sample["images"]["global"],
        "observation.images.left_wrist": sample["images"]["left_wrist"],
        "observation.images.right_wrist": sample["images"]["right_wrist"],
    }
    result: dict[str, Any] = {"task": task, "observation.state": torch.from_numpy(sample["state"])}
    for key in image_keys:
        result[key] = torch.from_numpy(image_map[key]).float().div(255.0)
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default=str(DEFAULT_CHECKPOINT))
    parser.add_argument("--dataset-root", default=str(DEFAULT_DATASET_ROOT))
    parser.add_argument("--repo-id", default=DEFAULT_DATASET_REPO_ID)
    parser.add_argument("--tokenizer-path", default=str(DEFAULT_TOKENIZER_PATH))
    parser.add_argument("--task", default="Fold the shorts")
    parser.add_argument("--steps", type=int, default=900)
    parser.add_argument("--control-hz", type=float, default=30.0)
    parser.add_argument("--replan-steps", type=int, default=5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--left-pose-topic", default=LEFT_POSE_TOPIC)
    parser.add_argument("--right-pose-topic", default=RIGHT_POSE_TOPIC)
    parser.add_argument("--left-target-topic", default=LEFT_TARGET_TOPIC)
    parser.add_argument("--right-target-topic", default=RIGHT_TARGET_TOPIC)
    parser.add_argument("--left-gripper-feedback-topic", default="/fd_robot/manipulator/left_current_opening_left")
    parser.add_argument("--right-gripper-feedback-topic", default="/fd_robot/manipulator/right_current_opening_right")
    parser.add_argument("--global-image-topic", default="/global_camera/color/image_raw")
    parser.add_argument("--left-wrist-image-topic", default="/left_wrist_camera/color/image_raw")
    parser.add_argument("--right-wrist-image-topic", default="/right_wrist_camera/color/image_raw")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--global-crop", default="0,140,640,340")
    parser.add_argument("--ready-timeout-sec", type=float, default=10.0)
    parser.add_argument("--max-pose-age-sec", type=float, default=0.5)
    parser.add_argument("--max-image-age-sec", type=float, default=0.5)
    parser.add_argument("--max-eef-pos-step-m", type=float, default=0.03)
    parser.add_argument("--max-eef-rot-step-rad", type=float, default=0.35)
    parser.add_argument("--limit-eef-step", action="store_true")
    parser.add_argument("--apply-gripper", action="store_true")
    parser.add_argument(
        "--gripper-open-threshold",
        type=float,
        default=0.8,
        help="Model gripper opening at or above this value means open (default: 0.8).",
    )
    parser.add_argument("--execute", action="store_true", help="publish live replay targets; omitted means dry-run")
    parser.add_argument("--confirm-first-action", action="store_true")
    parser.add_argument("--warmup-inferences", type=int, default=0)
    parser.add_argument("--debug-dir", default="")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.steps <= 0 or args.control_hz <= 0 or args.replan_steps <= 0 or args.image_size <= 0:
        raise ValueError("steps, control-hz, replan-steps, and image-size must be positive")
    checkpoint = Path(args.checkpoint).expanduser().resolve()
    dataset_root = Path(args.dataset_root).expanduser().resolve()
    tokenizer_path = Path(args.tokenizer_path).expanduser().resolve()
    for path, label in ((checkpoint / "config.json", "checkpoint config"), (dataset_root / "meta" / "info.json", "dataset metadata"), (tokenizer_path / "tokenizer_config.json", "local tokenizer")):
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
    if tuple(features["observation.state"]["shape"]) != (16,) or tuple(features["action"]["shape"]) != (16,):
        raise RuntimeError("EEF rollout requires 16D state/action")
    expected_images = {"observation.images.global", "observation.images.left_wrist", "observation.images.right_wrist"}
    image_keys = sorted(key for key in features if key.startswith("observation.images."))
    if set(image_keys) != expected_images:
        raise RuntimeError(f"expected images {sorted(expected_images)}, got {image_keys}")
    state_names = set(features["observation.state"].get("names", []))
    if not {"left_qw", "left_qx", "left_qy", "left_qz", "right_qw", "right_qx", "right_qy", "right_qz"}.issubset(state_names):
        raise RuntimeError("dataset is 16D but is not the required quaternion EEF contract")
    policy = make_policy(cfg, ds_meta=dataset.meta).to(device)
    preprocessor, postprocessor = make_pre_post_processors(
        cfg,
        pretrained_path=str(checkpoint),
        dataset_stats=dataset.meta.stats,
        preprocessor_overrides={
            "device_processor": {"device": str(device)},
            "tokenizer_processor": {"tokenizer_name": str(tokenizer_path)},
        },
    )
    policy.eval()
    generator = torch.Generator(device=device).manual_seed(args.seed) if args.seed >= 0 else None
    global_crop = parse_crop(args.global_crop)
    report_dir = Path(args.debug_dir).expanduser().resolve() if args.debug_dir else DEFAULT_REPORT_DIR / time.strftime("%Y%m%d_%H%M%S")
    report_dir.mkdir(parents=True, exist_ok=False)
    (report_dir / "run_config.json").write_text(json.dumps({"args": vars(args), "checkpoint": str(checkpoint), "dataset_root": str(dataset_root)}, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    log = (report_dir / "rollout.jsonl").open("w", encoding="utf-8")
    bridge = EefPolicyBridge(args, global_crop)
    current_chunk: np.ndarray | None = None
    chunk_index = 0
    confirmed = not args.confirm_first_action or not args.execute
    try:
        bridge.wait_ready(args.ready_timeout_sec, args.apply_gripper)
        def predict(sample: dict[str, Any]) -> tuple[np.ndarray, float]:
            processed = preprocessor(build_policy_observation(sample, image_keys, args.task))
            noise = torch.randn((1, cfg.chunk_size, cfg.max_action_dim), generator=generator, device=device)
            started = time.perf_counter()
            output = postprocessor(policy.predict_action_chunk(processed, noise=noise))
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            return output[0].detach().cpu().numpy().astype(np.float32), (time.perf_counter() - started) * 1000.0
        with torch.inference_mode():
            for _ in range(args.warmup_inferences):
                _, elapsed = predict(bridge.observation(args.max_pose_age_sec, args.max_image_age_sec, args.apply_gripper))
                print(f"Warm-up inference: {elapsed:.1f} ms (no command published)")
            if args.execute:
                inactive = np.zeros(16, dtype=np.float32)
                inactive[[3, 11]] = 1.0
                for _ in range(3):
                    bridge.publish(inactive, False, args.gripper_open_threshold, active=False)
                    time.sleep(1.0 / args.control_hz)
            print(f"Starting EEF rollout steps={args.steps} hz={args.control_hz} replan={args.replan_steps} execute={args.execute}")
            next_time = time.perf_counter()
            for step in range(args.steps):
                next_time += 1.0 / args.control_hz
                sample = bridge.observation(args.max_pose_age_sec, args.max_image_age_sec, args.apply_gripper)
                inference_ms = 0.0
                if current_chunk is None or chunk_index >= len(current_chunk) or step % args.replan_steps == 0:
                    current_chunk, inference_ms = predict(sample)
                    chunk_index = 0
                raw_action = current_chunk[chunk_index]
                chunk_index += 1
                action, safety, rejected = guard_action(raw_action, sample["state"], args.max_eef_pos_step_m, args.max_eef_rot_step_rad, args.limit_eef_step)
                if step == 0 and args.confirm_first_action:
                    print("First EEF action review:")
                    print(json.dumps({"safety": safety, "rejected": rejected, "raw_action": raw_action.tolist(), "action": action.tolist()}, indent=2, ensure_ascii=False))
                    if args.execute and not confirmed:
                        confirmed = input("Type PUBLISH to allow live commands: ").strip() == "PUBLISH"
                        if not confirmed:
                            rejected = "first live action was not manually confirmed"
                if args.execute and rejected is None and confirmed:
                    bridge.publish(action, args.apply_gripper, args.gripper_open_threshold, active=True)
                log.write(json.dumps({"step": step, "chunk_index": chunk_index - 1, "inference_ms": inference_ms, "rejected": rejected, "safety": safety, "state": sample["state"].tolist(), "raw_action": raw_action.tolist(), "action": action.tolist(), "pose_ages": sample["pose_ages"], "image_ages": sample["image_ages"]}, ensure_ascii=False) + "\n")
                log.flush()
                if rejected is not None:
                    print(f"Stopping rollout: {rejected}")
                    break
                sleep = next_time - time.perf_counter()
                if sleep > 0:
                    time.sleep(sleep)
                else:
                    next_time = time.perf_counter()
    finally:
        if args.execute:
            inactive = np.zeros(16, dtype=np.float32)
            inactive[[3, 11]] = 1.0
            for _ in range(3):
                bridge.publish(inactive, False, args.gripper_open_threshold, active=False)
                time.sleep(1.0 / args.control_hz)
        log.close()
        bridge.close()
    print(f"EEF rollout done. report={report_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
