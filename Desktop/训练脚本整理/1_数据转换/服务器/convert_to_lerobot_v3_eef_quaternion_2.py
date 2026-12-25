#!/usr/bin/env python3
"""Convert dual-arm UMI HDF5 episodes to absolute EEF LeRobot v3 data.

The source HDF5 contract is::

    joint    = left_j1..left_j7, left_gripper, right_j1..right_j7, right_gripper
    eef_pose = left_xyz_rpy, left_gripper, right_xyz_rpy, right_gripper

The output contract is absolute pose-to-pose control:

    observation.state = current left/right xyz + quaternion(wxyz) + gripper
    action            = next-frame left/right xyz + quaternion(wxyz)
                        + contact-aware continuous gripper target

The existing joint-target converter is intentionally left unchanged. The three
camera streams are decoded frame-by-frame to keep memory bounded, while LeRobot
frame writing remains ordered and uses configurable image writer threads.
"""

from __future__ import annotations

import argparse
import base64
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any


COMBINED_PYTHON = "/home/shujn/miniconda3/envs/lerobot/bin/python"
REQUIRED_LD_DIR = "/home/shujn/miniconda3/envs/lerobot/lib"
BASE_DIR = Path(__file__).resolve().parent
PIPELINE_ROOT = Path("/data2/umi")
LEROBOT_SRC_DIR = Path("/data2/umi/src")
ROS_DISTRO = os.environ.get("SPACEMOUSE_ROS_DISTRO") or os.environ.get("ROS_DISTRO") or "jazzy"
ROS_LIB_DIR = Path(f"/opt/ros/{ROS_DISTRO}") / "lib"


def ensure_runtime() -> None:
    current_python = os.path.realpath(sys.executable)
    target_python = os.path.realpath(COMBINED_PYTHON)
    current_ld = os.environ.get("LD_LIBRARY_PATH", "")
    required = [REQUIRED_LD_DIR]
    if ROS_LIB_DIR.is_dir():
        required.append(str(ROS_LIB_DIR))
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
if LEROBOT_SRC_DIR.is_dir() and str(LEROBOT_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(LEROBOT_SRC_DIR))

import cv2  # noqa: E402
import h5py  # noqa: E402
import numpy as np  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402
from lerobot.configs.video import RGBEncoderConfig  # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402
from lerobot.utils.constants import ACTION, OBS_STATE  # noqa: E402


# OpenCV's internal pool plus our stream pool would oversubscribe the CPU.
cv2.setNumThreads(1)

PIPELINE_VERSION = "tcb705-umi-dual-hdf5-eef-quaternion-wxyz-state16-contact-gripper-v2"
ROBOT_TYPE = "tcb705_dual_eef"
FPS = 30
TASK = "fold clothes"
DATASET_DIR = BASE_DIR / "pika_data"
DATASET_ROOT = PIPELINE_ROOT / "data" / "lerobot_v3" / "dual_arm_fold_clothes_eef_quaternion_state16_contact_gripper"
DATASET_REPO_ID = "local/tcb705_dual_fold_clothes_eef_quaternion_state16_contact_gripper"

IMAGE_SHAPE = (480, 640, 3)
IMAGE_NAMES = ["height", "width", "channels"]
TIMING_NAMES = ["sample_interval_ms", "source_frame_index", "next_source_frame_index"]
JOINT_NAMES = [f"left_j{index}_rad" for index in range(1, 8)] + [
    f"right_j{index}_rad" for index in range(1, 8)
]
GRIPPER_NAMES = ["left_raw_opening", "right_raw_opening"]
GRIPPER_ACTION_NAMES = ["left_target_opening", "right_target_opening"]

JOINT_KEY = "joint"
EEF_KEY = "eef_pose"
TASK_KEY = "language_instruction"
CAMERA_VIDEO_KEYS = {
    "global": "cameraColor/global_camera",
    "left_wrist": "cameraColor/left_wrist_camera",
    "right_wrist": "cameraColor/right_wrist_camera",
}
OUTPUT_IMAGE_KEYS = {name: f"observation.images.{name}" for name in CAMERA_VIDEO_KEYS}

LEFT_EEF_NAMES = [
    "left_x_m", "left_y_m", "left_z_m", "left_qw", "left_qx", "left_qy", "left_qz", "left_gripper_opening"
]
RIGHT_EEF_NAMES = [
    "right_x_m", "right_y_m", "right_z_m", "right_qw", "right_qx", "right_qy", "right_qz", "right_gripper_opening"
]
STATE_NAMES = LEFT_EEF_NAMES + RIGHT_EEF_NAMES
ACTION_NAMES = [f"target_{name}" for name in STATE_NAMES]
EEF_RPY_NAMES = [
    "left_x_m", "left_y_m", "left_z_m", "left_roll_rad", "left_pitch_rad", "left_yaw_rad",
    "right_x_m", "right_y_m", "right_z_m", "right_roll_rad", "right_pitch_rad", "right_yaw_rad",
]
EEF_QUAT_NAMES = ["left_qw", "left_qx", "left_qy", "left_qz", "right_qw", "right_qx", "right_qy", "right_qz"]
CropBox = tuple[int, int, int, int]
ImageShape = tuple[int, int, int]


def features(image_shapes: dict[str, ImageShape]) -> dict[str, dict[str, Any]]:
    return {
        OBS_STATE: {"dtype": "float32", "shape": (16,), "names": STATE_NAMES},
        ACTION: {"dtype": "float32", "shape": (16,), "names": ACTION_NAMES},
        OUTPUT_IMAGE_KEYS["global"]: {"dtype": "video", "shape": image_shapes["global"], "names": IMAGE_NAMES},
        OUTPUT_IMAGE_KEYS["left_wrist"]: {"dtype": "video", "shape": image_shapes["left_wrist"], "names": IMAGE_NAMES},
        OUTPUT_IMAGE_KEYS["right_wrist"]: {"dtype": "video", "shape": image_shapes["right_wrist"], "names": IMAGE_NAMES},
        "debug.joints_rad": {"dtype": "float32", "shape": (14,), "names": JOINT_NAMES},
        "debug.next_joints_rad": {"dtype": "float32", "shape": (14,), "names": JOINT_NAMES},
        "debug.eef_pose_rpy": {"dtype": "float32", "shape": (12,), "names": EEF_RPY_NAMES},
        "debug.next_eef_pose_rpy": {"dtype": "float32", "shape": (12,), "names": EEF_RPY_NAMES},
        "debug.eef_quat_wxyz": {"dtype": "float32", "shape": (8,), "names": EEF_QUAT_NAMES},
        "debug.next_eef_quat_wxyz": {"dtype": "float32", "shape": (8,), "names": EEF_QUAT_NAMES},
        "debug.gripper_raw": {"dtype": "float32", "shape": (2,), "names": GRIPPER_NAMES},
        "debug.next_gripper_raw": {"dtype": "float32", "shape": (2,), "names": GRIPPER_NAMES},
        "debug.gripper_smooth_raw": {"dtype": "float32", "shape": (2,), "names": GRIPPER_NAMES},
        "debug.next_gripper_smooth_raw": {"dtype": "float32", "shape": (2,), "names": GRIPPER_NAMES},
        "debug.gripper_action_target": {"dtype": "float32", "shape": (2,), "names": GRIPPER_ACTION_NAMES},
        "debug.timing": {"dtype": "float32", "shape": (3,), "names": TIMING_NAMES},
    }


class EpisodeWriter:
    def __init__(
        self,
        root: Path,
        repo_id: str,
        image_shapes: dict[str, ImageShape],
        image_writer_processes: int,
        image_writer_threads: int,
        rgb_encoder: RGBEncoderConfig,
    ):
        info_path = root / "meta" / "info.json"
        if not root.exists() or not info_path.exists():
            if root.exists():
                if any(root.iterdir()):
                    raise RuntimeError(
                        f"Existing dataset root is not a valid LeRobot dataset: {root}; "
                        f"missing {info_path}. Use a new --dataset-root."
                    )
                shutil.rmtree(root)
            self.dataset = LeRobotDataset.create(
                repo_id=repo_id,
                fps=FPS,
                root=root,
                robot_type=ROBOT_TYPE,
                features=features(image_shapes),
                use_videos=True,
                image_writer_processes=image_writer_processes,
                image_writer_threads=image_writer_threads,
                rgb_encoder=rgb_encoder,
            )
        else:
            self.dataset = LeRobotDataset.resume(
                repo_id=repo_id,
                root=root,
                image_writer_processes=image_writer_processes,
                image_writer_threads=image_writer_threads,
                rgb_encoder=rgb_encoder,
            )
            if int(self.dataset.meta.fps) != FPS:
                raise RuntimeError(f"Existing dataset fps={self.dataset.meta.fps}, expected {FPS}")
            existing = self.dataset.meta.features
            for key in (OBS_STATE, ACTION):
                if tuple(existing[key]["shape"]) != (16,) or list(existing[key]["names"]) != (
                    STATE_NAMES if key == OBS_STATE else ACTION_NAMES
                ):
                    raise RuntimeError(f"Existing dataset {key} is not the EEF quaternion state16 contract: {root}")
        self.count = 0

    @property
    def total_episodes(self) -> int:
        return int(self.dataset.meta.total_episodes)

    def add_frame(self, frame: dict[str, Any]) -> None:
        self.dataset.add_frame(frame)
        self.count += 1

    def save_episode(self) -> None:
        if self.count:
            self.dataset.save_episode()
        self.count = 0

    def discard_episode(self) -> None:
        if self.count:
            self.dataset.clear_episode_buffer(delete_images=True)
        self.count = 0

    def close(self) -> None:
        if self.count:
            self.discard_episode()
        self.dataset.finalize()


def hdf5_scalar_to_string(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.ndarray):
        if value.shape == ():
            return hdf5_scalar_to_string(value.item())
        if value.size == 1:
            return hdf5_scalar_to_string(value.reshape(-1)[0])
    return str(value)


def crop_and_resize_frame(frame_rgb: np.ndarray, crop: CropBox | None, image_shape: ImageShape) -> np.ndarray:
    if crop is not None:
        x, y, width, height = crop
        frame_height, frame_width = frame_rgb.shape[:2]
        x0 = max(0, min(int(x), frame_width - 1))
        y0 = max(0, min(int(y), frame_height - 1))
        x1 = max(x0 + 1, min(x0 + int(width), frame_width))
        y1 = max(y0 + 1, min(y0 + int(height), frame_height))
        frame_rgb = frame_rgb[y0:y1, x0:x1]
    if frame_rgb.shape != image_shape:
        frame_rgb = cv2.resize(frame_rgb, (image_shape[1], image_shape[0]), interpolation=cv2.INTER_AREA)
    return np.ascontiguousarray(frame_rgb, dtype=np.uint8)


def decode_base64_video(video_b64: str, image_shape: ImageShape, crop: CropBox | None) -> list[np.ndarray]:
    if "," in video_b64:
        video_b64 = video_b64.split(",", 1)[1]
    video_binary = base64.b64decode(video_b64)
    temp_path = None
    frames: list[np.ndarray] = []
    try:
        with tempfile.NamedTemporaryFile(suffix=".mp4", delete=False) as temp_video:
            temp_video.write(video_binary)
            temp_path = temp_video.name
        cap = cv2.VideoCapture(temp_path)
        if not cap.isOpened():
            raise RuntimeError("failed to open decoded HDF5 video")
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            frames.append(crop_and_resize_frame(frame_rgb, crop, image_shape))
        cap.release()
    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)
    if not frames:
        raise RuntimeError("decoded HDF5 video contains no frames")
    return frames


def read_videos_parallel(
    h5: h5py.File,
    allow_missing: bool,
    fallback_count: int,
    image_shapes: dict[str, ImageShape],
    crops: dict[str, CropBox | None],
    decode_workers: int,
) -> dict[str, list[np.ndarray]]:
    payloads: dict[str, str | None] = {}
    for name, key in CAMERA_VIDEO_KEYS.items():
        if key not in h5:
            if not allow_missing:
                raise RuntimeError(f"missing HDF5 video key: {key}")
            payloads[name] = None
        else:
            payloads[name] = hdf5_scalar_to_string(h5[key][()])

    def decode_one(name: str) -> list[np.ndarray]:
        payload = payloads[name]
        if payload is None:
            return [np.zeros(image_shapes[name], dtype=np.uint8) for _ in range(fallback_count)]
        return decode_base64_video(payload, image_shapes[name], crops.get(name))

    with ThreadPoolExecutor(max_workers=max(1, decode_workers), thread_name_prefix="hdf5-video") as pool:
        futures = {name: pool.submit(decode_one, name) for name in CAMERA_VIDEO_KEYS}
        return {name: futures[name].result() for name in CAMERA_VIDEO_KEYS}



class HDF5VideoReader:
    """Decode embedded MP4 streams frame-by-frame instead of buffering all RGB frames."""

    def __init__(
        self,
        h5: h5py.File,
        allow_missing: bool,
        fallback_count: int,
        image_shapes: dict[str, ImageShape],
        crops: dict[str, CropBox | None],
    ):
        self.image_shapes = image_shapes
        self.crops = crops
        self.index = 0
        self.captures: dict[str, cv2.VideoCapture | None] = {}
        self.temp_dir = tempfile.TemporaryDirectory(prefix="lerobot_hdf5_video_")
        frame_counts: list[int] = []
        try:
            for name, key in CAMERA_VIDEO_KEYS.items():
                if key not in h5:
                    if not allow_missing:
                        raise RuntimeError(f"missing HDF5 video key: {key}")
                    self.captures[name] = None
                    frame_counts.append(int(fallback_count))
                    continue

                video_b64 = hdf5_scalar_to_string(h5[key][()])
                if "," in video_b64:
                    video_b64 = video_b64.split(",", 1)[1]
                video_path = Path(self.temp_dir.name) / f"{name}.mp4"
                video_path.write_bytes(base64.b64decode(video_b64))
                del video_b64

                capture = cv2.VideoCapture(str(video_path))
                if not capture.isOpened():
                    capture.release()
                    raise RuntimeError(f"failed to open decoded HDF5 video: {key}")
                frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
                if frame_count <= 0:
                    capture.release()
                    raise RuntimeError(f"decoded HDF5 video contains no frames: {key}")
                self.captures[name] = capture
                frame_counts.append(frame_count)
        except Exception:
            self.close()
            raise

        self.frame_count = min(frame_counts)

    def read(self) -> dict[str, np.ndarray]:
        frames: dict[str, np.ndarray] = {}
        for name in CAMERA_VIDEO_KEYS:
            capture = self.captures[name]
            if capture is None:
                frames[name] = np.zeros(self.image_shapes[name], dtype=np.uint8)
                continue
            ok, frame_bgr = capture.read()
            if not ok:
                raise RuntimeError(f"{name}: failed to decode video frame {self.index}")
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            frames[name] = crop_and_resize_frame(frame_rgb, self.crops.get(name), self.image_shapes[name])
        self.index += 1
        return frames

    def close(self) -> None:
        for capture in getattr(self, "captures", {}).values():
            if capture is not None:
                capture.release()
        self.captures = {}
        temp_dir = getattr(self, "temp_dir", None)
        if temp_dir is not None:
            temp_dir.cleanup()
            self.temp_dir = None

    def __del__(self) -> None:
        self.close()

def read_task(h5: h5py.File, fallback: str, override: str | None) -> str:
    if override is not None:
        return override
    if TASK_KEY not in h5:
        return fallback
    value = hdf5_scalar_to_string(h5[TASK_KEY][()]).strip()
    return value or fallback


def median_filter_1d(values: np.ndarray, window: int) -> np.ndarray:
    if window <= 1:
        return values.astype(np.float32)
    if window % 2 == 0:
        raise ValueError("gripper median window must be odd")
    radius = window // 2
    padded = np.pad(values.astype(np.float32), (radius, radius), mode="edge")
    filtered = np.empty_like(values, dtype=np.float32)
    for index in range(len(values)):
        filtered[index] = float(np.median(padded[index : index + window]))
    return filtered


def smooth_gripper_raw(values: np.ndarray, median_window: int, max_step_raw: float, lowpass_alpha: float) -> np.ndarray:
    if values.ndim != 1:
        raise ValueError(f"expected 1D gripper raw values, got {values.shape}")
    if len(values) == 0:
        return values.astype(np.float32)
    if not 0.0 <= lowpass_alpha <= 1.0:
        raise ValueError("--gripper-lowpass-alpha must be in [0, 1]")
    values = np.nan_to_num(values.astype(np.float32), nan=float(values[0]), posinf=0.0, neginf=0.0)
    values = median_filter_1d(values, median_window)
    if max_step_raw > 0:
        limited = values.copy()
        for index in range(1, len(limited)):
            limited[index] = limited[index - 1] + float(
                np.clip(values[index] - limited[index - 1], -max_step_raw, max_step_raw)
            )
        values = limited
    if 0.0 < lowpass_alpha < 1.0:
        filtered = values.copy()
        for index in range(1, len(filtered)):
            filtered[index] = lowpass_alpha * values[index] + (1.0 - lowpass_alpha) * filtered[index - 1]
        values = filtered
    return values.astype(np.float32)


def normalize_gripper_opening(values: np.ndarray, closed_raw: float, open_raw: float) -> np.ndarray:
    denom = float(open_raw) - float(closed_raw)
    if abs(denom) < 1.0e-9:
        opening = values.astype(np.float32)
    else:
        opening = (values.astype(np.float32) - float(closed_raw)) / denom
    return np.clip(opening, 0.0, 1.0).astype(np.float32)


def build_contact_aware_gripper_action(
    opening: np.ndarray,
    detection_opening: np.ndarray | None = None,
    close_detect_window: int = 4,
    close_drop_threshold: float = 0.03,
    contact_min_opening: float = 0.02,
    contact_max_opening: float = 0.25,
    plateau_confirm_frames: int = 5,
    plateau_range_threshold: float = 0.006,
    release_detect_window: int = 4,
    release_rise_threshold: float = 0.03,
    close_tail_frames: int = 12,
) -> np.ndarray:
    """Continuous gripper action target from real feedback: 0=closed, 1=open.

    Keeps the original trajectory everywhere except after a non-zero low-opening
    contact platform (cloth grasped), where it appends a continuous decay to 0.
    A strict zero platform is never treated as contact (see README section 7.2).
    """
    g = np.clip(np.asarray(opening, dtype=np.float32), 0.0, 1.0)
    detect = g if detection_opening is None else np.clip(
        np.asarray(detection_opening, dtype=np.float32), 0.0, 1.0
    )
    if g.ndim != 1 or detect.ndim != 1 or g.shape != detect.shape:
        raise ValueError(
            "opening and detection_opening must be one-dimensional arrays with the same shape"
        )
    if close_detect_window <= 0 or plateau_confirm_frames <= 0 or release_detect_window <= 0:
        raise ValueError("gripper detection windows and plateau confirmation frames must be positive")
    if close_tail_frames <= 0:
        raise ValueError("--gripper-close-tail-frames must be positive")
    if min(
        close_drop_threshold,
        plateau_range_threshold,
        release_rise_threshold,
    ) < 0.0:
        raise ValueError("gripper detection thresholds must be non-negative")
    if not 0.0 <= contact_min_opening <= contact_max_opening <= 1.0:
        raise ValueError("gripper contact opening range must satisfy 0 <= min <= max <= 1")

    action = g.copy()
    n = len(g)

    min_len = max(close_detect_window, plateau_confirm_frames, release_detect_window) + 1
    if n < min_len:
        return action

    index = max(close_detect_window, plateau_confirm_frames)
    was_closing = False

    while index < n:
        close_start = max(0, index - close_detect_window)
        close_drop = float(detect[close_start] - detect[index])

        if close_drop >= close_drop_threshold:
            was_closing = True

        if was_closing:
            plateau_start = index - plateau_confirm_frames + 1
            plateau = detect[plateau_start : index + 1]

            plateau_center = float(np.median(plateau))
            plateau_range = float(np.max(plateau) - np.min(plateau))

            is_nonzero_low_platform = contact_min_opening <= plateau_center <= contact_max_opening
            is_stable = plateau_range <= plateau_range_threshold

            if is_nonzero_low_platform and is_stable:
                contact_start = plateau_start

                release_start = n
                search_index = max(contact_start + 1, release_detect_window)
                while search_index < n:
                    release_prev = search_index - release_detect_window
                    release_rise = float(detect[search_index] - detect[release_prev])
                    if release_rise >= release_rise_threshold:
                        # The cumulative window confirms a release, but its left
                        # edge is still part of the contact platform. Locate the
                        # first sample that rises beyond normal plateau jitter so
                        # the target is not restored several frames too early.
                        release_window = detect[release_prev : search_index + 1]
                        running_min = float(release_window[0])
                        onset_threshold = max(
                            np.finfo(np.float32).eps,
                            min(plateau_range_threshold, release_rise_threshold),
                        )
                        release_start = search_index
                        for offset in range(1, len(release_window)):
                            value = float(release_window[offset])
                            running_min = min(running_min, value)
                            if value - running_min > onset_threshold:
                                release_start = release_prev + offset
                                break
                        break
                    search_index += 1

                tail_end = min(contact_start + close_tail_frames, release_start)
                tail_length = tail_end - contact_start
                if tail_length > 0:
                    action[contact_start:tail_end] = np.linspace(
                        float(g[contact_start]), 0.0, tail_length, dtype=np.float32
                    )
                if tail_end < release_start:
                    action[tail_end:release_start] = 0.0
                if release_start < n:
                    action[release_start:] = g[release_start:]

                index = max(release_start, contact_start + plateau_confirm_frames)
                was_closing = False
                continue

        index += 1

    return np.clip(action, 0.0, 1.0).astype(np.float32)


def hdf5_paths(dataset_dir: Path, selected: list[int] | None, explicit: list[str] | None) -> list[Path]:
    if explicit:
        return [Path(path).expanduser().resolve() for path in explicit]
    if selected is not None:
        paths: list[Path] = []
        for index in selected:
            direct = dataset_dir / f"episode{index}" / "data.hdf5"
            if direct.exists():
                paths.append(direct)
            else:
                paths.extend(dataset_dir.rglob(f"episode{index}/data.hdf5"))
        return sorted(set(paths), key=str)
    paths = [
        episode / "data.hdf5"
        for episode in dataset_dir.iterdir()
        if episode.is_dir() and episode.name.startswith("episode")
        and episode.name.removeprefix("episode").isdigit()
        and (episode / "data.hdf5").exists()
    ] if dataset_dir.is_dir() else []
    if not paths and dataset_dir.exists():
        paths = [path for path in dataset_dir.rglob("episode*/data.hdf5") if path.parent.name[7:].isdigit()]
    return sorted(paths, key=str)


def parse_crop_box(value: str | None) -> CropBox | None:
    if value is None or not str(value).strip():
        return None
    parts = [int(part.strip()) for part in str(value).replace("x", ",").split(",") if part.strip()]
    if len(parts) != 4 or parts[0] < 0 or parts[1] < 0 or parts[2] <= 0 or parts[3] <= 0:
        raise ValueError("crop box must be x,y,width,height with x/y>=0 and width/height>0")
    return tuple(parts)  # type: ignore[return-value]


def parse_image_shape(value: str) -> ImageShape:
    nums = [int(part.strip()) for part in value.lower().replace("x", ",").split(",") if part.strip()]
    if len(nums) == 2:
        nums.append(3)
    if len(nums) != 3 or nums[0] <= 0 or nums[1] <= 0 or nums[2] != 3:
        raise ValueError("image shape must be H,W or H,W,3")
    return tuple(nums)  # type: ignore[return-value]


def parse_video_preset(value: str | None) -> int | str | None:
    if value is None or not value.strip():
        return None
    return int(value) if value.isdigit() else value


def quaternion_wxyz_from_rpy(rpy: np.ndarray) -> np.ndarray:
    """Convert XYZ RPY radians to continuous, normalized quaternion in wxyz order."""
    rpy = np.asarray(rpy, dtype=np.float64)
    finite_rows = np.isfinite(rpy).all(axis=1)
    safe_rpy = np.nan_to_num(rpy, nan=0.0, posinf=0.0, neginf=0.0)
    q_xyzw = Rotation.from_euler("xyz", safe_rpy).as_quat()
    q_wxyz = q_xyzw[:, [3, 0, 1, 2]]
    q_wxyz /= np.linalg.norm(q_wxyz, axis=1, keepdims=True)
    for index in range(1, len(q_wxyz)):
        if float(np.dot(q_wxyz[index - 1], q_wxyz[index])) < 0.0:
            q_wxyz[index] *= -1.0
    q_wxyz[~finite_rows] = np.nan
    return q_wxyz.astype(np.float32)


def make_eef_series(eef_data: np.ndarray, gripper_opening: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return state16, raw RPY debug12, and continuous quaternion debug8."""
    rpy_debug = np.concatenate([eef_data[:, 0:6], eef_data[:, 7:13]], axis=1).astype(np.float32)
    left_quat = quaternion_wxyz_from_rpy(eef_data[:, 3:6])
    right_quat = quaternion_wxyz_from_rpy(eef_data[:, 10:13])
    state = np.concatenate(
        [
            eef_data[:, 0:3], left_quat, gripper_opening[:, 0:1],
            eef_data[:, 7:10], right_quat, gripper_opening[:, 1:2],
        ],
        axis=1,
    ).astype(np.float32)
    quat_debug = np.concatenate([left_quat, right_quat], axis=1).astype(np.float32)
    return state, rpy_debug, quat_debug


def get_transform_matrix(pos_rpy: np.ndarray) -> np.ndarray:
    """pos_rpy: [x,y,z,rx,ry,rz] (meters, radians) -> 4x4 homogeneous transform."""
    r = Rotation.from_euler("xyz", pos_rpy[3:6])
    T = np.eye(4)
    T[:3, :3] = r.as_matrix()
    T[:3, 3] = pos_rpy[0:3]
    return T


def get_delta_action_arm(pos_rpy_curr: np.ndarray, pos_rpy_next: np.ndarray) -> np.ndarray:
    """Single-arm t->t+1 delta via proper SE(3) composition (T_delta = inv(T_curr) @ T_next),
    NOT naive quaternion subtraction. Mirrors the main pika/umi project's get_action_8d.
    Returns 7-dim [dx,dy,dz, qw,qx,qy,qz]; gripper is handled separately (kept absolute)."""
    T_curr = get_transform_matrix(pos_rpy_curr.astype(np.float64))
    T_next = get_transform_matrix(pos_rpy_next.astype(np.float64))
    T_delta = np.linalg.inv(T_curr) @ T_next
    pos = T_delta[:3, 3]
    quat_xyzw = Rotation.from_matrix(T_delta[:3, :3]).as_quat()
    quat_wxyz = quat_xyzw[[3, 0, 1, 2]]
    if quat_wxyz[0] < 0.0:
        quat_wxyz = -quat_wxyz
    return np.concatenate([pos, quat_wxyz]).astype(np.float64)


def get_delta_action_16d(eef_curr: np.ndarray, eef_next: np.ndarray, gripper_next: np.ndarray) -> np.ndarray:
    """Dual-arm 16-dim delta action for one frame. eef_curr/eef_next are single rows of the raw
    eef_pose[N,14] array: [left_xyz(3), left_rpy(3), left_gripper(1), right_xyz(3), right_rpy(3), right_gripper(1)].
    gripper_next: [left_gripper_action, right_gripper_action], absolute contact-aware targets (not delta).
    Layout matches the absolute-mode state16: 0:3 left dxyz, 3:7 left dquat wxyz, 7 left gripper,
    8:11 right dxyz, 11:15 right dquat wxyz, 15 right gripper."""
    left_delta = get_delta_action_arm(eef_curr[0:6], eef_next[0:6])
    right_delta = get_delta_action_arm(eef_curr[7:13], eef_next[7:13])
    return np.concatenate([left_delta, [gripper_next[0]], right_delta, [gripper_next[1]]]).astype(np.float32)


def convert_hdf5_episode(
    writer: EpisodeWriter | None,
    hdf5_path: Path,
    allow_missing_images: bool,
    left_closed: float,
    left_open: float,
    right_closed: float,
    right_open: float,
    median_window: int,
    max_step_raw: float,
    lowpass_alpha: float,
    contact_gripper_params: dict[str, float],
    task_fallback: str,
    task_override: str | None,
    image_shapes: dict[str, ImageShape],
    crops: dict[str, CropBox | None],
    decode_workers: int,
    dry_run: bool,
    action_mode: str = "absolute",
) -> dict[str, int]:
    with h5py.File(hdf5_path, "r") as h5:
        if JOINT_KEY not in h5 or EEF_KEY not in h5:
            raise RuntimeError(f"{hdf5_path}: required HDF5 datasets are 'joint' and 'eef_pose'")
        joint_data = np.asarray(h5[JOINT_KEY][:], dtype=np.float32)
        eef_data = np.asarray(h5[EEF_KEY][:], dtype=np.float32)
        if joint_data.ndim != 2 or joint_data.shape[1] < 16:
            raise RuntimeError(f"{hdf5_path}: expected joint shape [N, >=16], got {joint_data.shape}")
        if eef_data.ndim != 2 or eef_data.shape[1] < 14:
            raise RuntimeError(f"{hdf5_path}: expected eef_pose shape [N, >=14], got {eef_data.shape}")
        video_reader = HDF5VideoReader(
            h5, allow_missing_images, min(len(joint_data), len(eef_data)), image_shapes, crops
        )
        task = read_task(h5, task_fallback, task_override)

    frame_count = min(len(joint_data), len(eef_data), video_reader.frame_count)
    if frame_count < 2:
        raise RuntimeError(f"{hdf5_path}: need at least 2 aligned frames, got {frame_count}")

    raw_gripper = np.stack([joint_data[:frame_count, 7], joint_data[:frame_count, 15]], axis=1).astype(np.float32)
    smooth_gripper = np.stack(
        [
            smooth_gripper_raw(raw_gripper[:, 0], median_window, max_step_raw, lowpass_alpha),
            smooth_gripper_raw(raw_gripper[:, 1], median_window, max_step_raw, lowpass_alpha),
        ],
        axis=1,
    )
    state_opening = np.stack(
        [
            normalize_gripper_opening(raw_gripper[:, 0], left_closed, left_open),
            normalize_gripper_opening(raw_gripper[:, 1], right_closed, right_open),
        ],
        axis=1,
    )
    detection_opening = np.stack(
        [
            normalize_gripper_opening(smooth_gripper[:, 0], left_closed, left_open),
            normalize_gripper_opening(smooth_gripper[:, 1], right_closed, right_open),
        ],
        axis=1,
    )
    gripper_action = np.stack(
        [
            build_contact_aware_gripper_action(
                state_opening[:, 0],
                detection_opening=detection_opening[:, 0],
                **contact_gripper_params,
            ),
            build_contact_aware_gripper_action(
                state_opening[:, 1],
                detection_opening=detection_opening[:, 1],
                **contact_gripper_params,
            ),
        ],
        axis=1,
    ).astype(np.float32)
    state_series, rpy_series, quat_series = make_eef_series(eef_data[:frame_count], state_opening)
    source_joints = np.concatenate([joint_data[:frame_count, 0:7], joint_data[:frame_count, 8:15]], axis=1).astype(np.float32)

    written = invalid = 0
    for index in range(frame_count - 1):
        current_frames = video_reader.read()
        state = state_series[index]
        # state16 layout: 0:3 left xyz, 3:7 left quat wxyz, 7 left gripper,
        # 8:11 right xyz, 11:15 right quat wxyz, 15 right gripper.
        if action_mode == "delta":
            action = get_delta_action_16d(
                eef_data[index], eef_data[index + 1],
                np.array([gripper_action[index + 1, 0], gripper_action[index + 1, 1]]),
            )
        else:
            action = state_series[index + 1].copy()
            action[7] = gripper_action[index + 1, 0]
            action[15] = gripper_action[index + 1, 1]
        if not np.isfinite(state).all() or not np.isfinite(action).all():
            invalid += 1
            continue
        frame = {
            OBS_STATE: state,
            ACTION: action,
            OUTPUT_IMAGE_KEYS["global"]: current_frames["global"],
            OUTPUT_IMAGE_KEYS["left_wrist"]: current_frames["left_wrist"],
            OUTPUT_IMAGE_KEYS["right_wrist"]: current_frames["right_wrist"],
            "debug.joints_rad": source_joints[index],
            "debug.next_joints_rad": source_joints[index + 1],
            "debug.eef_pose_rpy": rpy_series[index],
            "debug.next_eef_pose_rpy": rpy_series[index + 1],
            "debug.eef_quat_wxyz": quat_series[index],
            "debug.next_eef_quat_wxyz": quat_series[index + 1],
            "debug.gripper_raw": raw_gripper[index],
            "debug.next_gripper_raw": raw_gripper[index + 1],
            "debug.gripper_smooth_raw": smooth_gripper[index],
            "debug.next_gripper_smooth_raw": smooth_gripper[index + 1],
            "debug.gripper_action_target": gripper_action[index + 1],
            "debug.timing": np.asarray([1000.0 / FPS, float(index), float(index + 1)], dtype=np.float32),
            "task": task,
        }
        if not dry_run:
            if writer is None:
                raise RuntimeError("writer is required when dry_run is false")
            writer.add_frame(frame)
        written += 1

    video_reader.close()
    if not dry_run:
        if writer is None:
            raise RuntimeError("writer is required when dry_run is false")
        if written:
            writer.save_episode()
        else:
            writer.discard_episode()
    return {"written": written, "invalid": invalid, "source_frames": frame_count}


def build_parser() -> argparse.ArgumentParser:
    default_decode_workers = max(1, min(3, os.cpu_count() or 1))
    default_writer_threads = max(4, min(8, os.cpu_count() or 4))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", default=str(DATASET_DIR), help="UMI root containing episode*/data.hdf5")
    parser.add_argument("--hdf5-path", nargs="*", help="explicit data.hdf5 path(s); overrides --dataset-dir")
    parser.add_argument("--episode-index", type=int, nargs="*", help="convert only these episode indices")
    parser.add_argument("--dataset-root", default=str(DATASET_ROOT), help="new LeRobot v3 EEF dataset root")
    parser.add_argument("--repo-id", default=DATASET_REPO_ID)
    parser.add_argument("--task", default=TASK)
    parser.add_argument("--task-override", default=None)
    parser.add_argument("--image-shape", default="480,640,3", help="output video shape as H,W,C")
    parser.add_argument("--global-image-shape", default=None)
    parser.add_argument("--left-wrist-image-shape", default=None)
    parser.add_argument("--right-wrist-image-shape", default=None)
    parser.add_argument("--global-crop", default=None, help="x,y,width,height in source pixels")
    parser.add_argument("--left-wrist-crop", default=None, help="x,y,width,height in source pixels")
    parser.add_argument("--right-wrist-crop", default=None, help="x,y,width,height in source pixels")
    parser.add_argument("--allow-missing-images", action="store_true")
    parser.add_argument("--left-gripper-closed-raw", type=float, default=0.0)
    parser.add_argument("--left-gripper-open-raw", type=float, default=1000.0)
    parser.add_argument("--right-gripper-closed-raw", type=float, default=0.0)
    parser.add_argument("--right-gripper-open-raw", type=float, default=1000.0)
    parser.add_argument("--gripper-median-window", type=int, default=5)
    parser.add_argument("--gripper-max-step-raw", type=float, default=80.0)
    parser.add_argument("--gripper-lowpass-alpha", type=float, default=0.35)
    parser.add_argument("--gripper-close-detect-window", type=int, default=4)
    parser.add_argument("--gripper-close-drop-threshold", type=float, default=0.03)
    parser.add_argument("--gripper-contact-min-opening", type=float, default=0.02)
    parser.add_argument("--gripper-contact-max-opening", type=float, default=0.25)
    parser.add_argument("--gripper-plateau-confirm-frames", type=int, default=5)
    parser.add_argument("--gripper-plateau-range-threshold", type=float, default=0.006)
    parser.add_argument("--gripper-release-detect-window", type=int, default=4)
    parser.add_argument("--gripper-release-rise-threshold", type=float, default=0.03)
    parser.add_argument("--gripper-close-tail-frames", type=int, default=12)
    parser.add_argument("--decode-workers", type=int, default=default_decode_workers, help="parallel camera decode threads")
    parser.add_argument("--image-writer-processes", type=int, default=0)
    parser.add_argument("--image-writer-threads", type=int, default=default_writer_threads)
    parser.add_argument("--video-codec", default="libsvtav1")
    parser.add_argument("--video-crf", type=float, default=30.0)
    parser.add_argument("--video-preset", default=None)
    parser.add_argument("--video-gop", type=int, default=2)
    parser.add_argument("--num-shards", type=int, default=None, help="split selected episodes into this many shards for parallel conversion")
    parser.add_argument("--shard-index", type=int, default=None, help="0-based shard to convert in this process; requires --num-shards")
    parser.add_argument("--dry-run", action="store_true", help="parse and count without writing output")
    parser.add_argument(
        "--action-mode", choices=["absolute", "delta"], default="absolute",
        help="absolute: action=next-frame absolute pose (default, unchanged). "
             "delta: action=t->t+1 relative pose via SE(3) composition (T_delta=inv(T_curr)@T_next), "
             "not naive quaternion subtraction; gripper stays absolute either way.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.decode_workers <= 0 or args.image_writer_processes < 0 or args.image_writer_threads <= 0:
        raise ValueError("worker/process/thread counts must be positive, with processes >= 0")
    if not args.hdf5_path and not Path(args.dataset_dir).expanduser().is_dir():
        raise FileNotFoundError(f"dataset dir not found: {args.dataset_dir}")
    paths = hdf5_paths(Path(args.dataset_dir).expanduser().resolve(), args.episode_index, args.hdf5_path)
    if not paths:
        raise RuntimeError(f"No data.hdf5 files found under {args.dataset_dir}")

    if args.num_shards is not None or args.shard_index is not None:
        if args.num_shards is None or args.shard_index is None:
            raise ValueError("--num-shards and --shard-index must be provided together")
        if args.num_shards <= 0:
            raise ValueError("--num-shards must be positive")
        if not (0 <= args.shard_index < args.num_shards):
            raise ValueError(f"--shard-index must be in [0, {args.num_shards})")
        total_paths = len(paths)
        paths = paths[args.shard_index :: args.num_shards]
        print(f"shard {args.shard_index}/{args.num_shards}: {len(paths)}/{total_paths} episode(s) selected")
        if not paths:
            print("shard has no episodes assigned, nothing to write")
            return 0

    contact_gripper_params = dict(
        close_detect_window=int(args.gripper_close_detect_window),
        close_drop_threshold=float(args.gripper_close_drop_threshold),
        contact_min_opening=float(args.gripper_contact_min_opening),
        contact_max_opening=float(args.gripper_contact_max_opening),
        plateau_confirm_frames=int(args.gripper_plateau_confirm_frames),
        plateau_range_threshold=float(args.gripper_plateau_range_threshold),
        release_detect_window=int(args.gripper_release_detect_window),
        release_rise_threshold=float(args.gripper_release_rise_threshold),
        close_tail_frames=int(args.gripper_close_tail_frames),
    )

    default_shape = parse_image_shape(args.image_shape)
    image_shapes = {
        "global": parse_image_shape(args.global_image_shape) if args.global_image_shape else default_shape,
        "left_wrist": parse_image_shape(args.left_wrist_image_shape) if args.left_wrist_image_shape else default_shape,
        "right_wrist": parse_image_shape(args.right_wrist_image_shape) if args.right_wrist_image_shape else default_shape,
    }
    crops = {
        "global": parse_crop_box(args.global_crop),
        "left_wrist": parse_crop_box(args.left_wrist_crop),
        "right_wrist": parse_crop_box(args.right_wrist_crop),
    }
    encoder = RGBEncoderConfig(
        vcodec=str(args.video_codec),
        crf=float(args.video_crf),
        preset=parse_video_preset(args.video_preset),
        g=int(args.video_gop),
    )
    dataset_root = Path(args.dataset_root).expanduser().resolve()
    writer = None if args.dry_run else EpisodeWriter(
        dataset_root,
        str(args.repo_id),
        image_shapes,
        int(args.image_writer_processes),
        int(args.image_writer_threads),
        encoder,
    )
    total_written = total_invalid = 0
    try:
        if writer is not None and writer.total_episodes:
            completed_episodes = writer.total_episodes
            if completed_episodes > len(paths):
                raise RuntimeError(
                    f"Existing dataset has {completed_episodes} episode(s), "
                    f"but this shard only has {len(paths)} input episode(s)"
                )
            print(f"resume: skipping {completed_episodes} completed input episode(s)")
            paths = paths[completed_episodes:]
        print(f"{PIPELINE_VERSION}: data.hdf5 -> LeRobot v3 absolute EEF quaternion(wxyz)")
        print(f"input={Path(args.dataset_dir).expanduser().resolve()} output={dataset_root} dry_run={args.dry_run}")
        print(
            f"video_decode_mode=stream decode_workers={args.decode_workers} "
            f"image_writer_processes={args.image_writer_processes} "
            f"image_writer_threads={args.image_writer_threads}"
        )
        if args.action_mode == "delta":
            print(
                "contract: observation.state=current pose16 with raw gripper feedback; "
                "action=t->t+1 RELATIVE arm pose (SE(3) composition, inv(T_curr)@T_next; "
                "not naive quaternion subtraction) plus contact-aware ABSOLUTE gripper target; "
                "quaternion order=wxyz"
            )
        else:
            print(
                "contract: observation.state=current pose16 with raw gripper feedback; "
                "action=next-frame absolute arm pose plus contact-aware gripper target; "
                "quaternion order=wxyz"
            )
        print("input HDF5 files are read-only and are never deleted or modified")
        for hdf5_path in paths:
            result = convert_hdf5_episode(
                writer,
                hdf5_path,
                bool(args.allow_missing_images),
                float(args.left_gripper_closed_raw),
                float(args.left_gripper_open_raw),
                float(args.right_gripper_closed_raw),
                float(args.right_gripper_open_raw),
                int(args.gripper_median_window),
                float(args.gripper_max_step_raw),
                float(args.gripper_lowpass_alpha),
                contact_gripper_params,
                str(args.task),
                None if args.task_override is None else str(args.task_override),
                image_shapes,
                crops,
                int(args.decode_workers),
                bool(args.dry_run),
                str(args.action_mode),
            )
            total_written += result["written"]
            total_invalid += result["invalid"]
            print(f"{hdf5_path}: source_frames={result['source_frames']} written={result['written']} invalid={result['invalid']}")
        if not args.dry_run:
            contract = {
                "pipeline_version": PIPELINE_VERSION,
                "source": "HDF5 eef_pose xyz+rpy+gripper and joint gripper feedback",
                "quaternion_order": "wxyz",
                "observation_state": STATE_NAMES,
                "action": ACTION_NAMES,
                "action_semantics": (
                    "arm dims: absolute next-frame EEF xyz+quaternion(wxyz), not delta; "
                    "gripper dims (7, 15): contact-aware continuous target opening in [0, 1], "
                    "not raw next-frame feedback"
                ),
                "gripper_state_semantics": (
                    "raw feedback normalized by configured closed/open calibration; "
                    "0=fully closed, 1=fully open"
                ),
                "gripper_detection_semantics": (
                    "median/step-limited/low-pass feedback is used only for contact and release detection"
                ),
                "gripper_closed_raw": {
                    "left": float(args.left_gripper_closed_raw),
                    "right": float(args.right_gripper_closed_raw),
                },
                "gripper_open_raw": {
                    "left": float(args.left_gripper_open_raw),
                    "right": float(args.right_gripper_open_raw),
                },
                "contact_aware_gripper_params": contact_gripper_params,
                "fps": FPS,
                "decode_workers": int(args.decode_workers),
                "image_writer_processes": int(args.image_writer_processes),
                "image_writer_threads": int(args.image_writer_threads),
                "shard": (
                    {"index": int(args.shard_index), "num_shards": int(args.num_shards)}
                    if args.num_shards is not None
                    else None
                ),
            }
            (dataset_root / "meta" / "eef_quaternion_contract.json").write_text(
                json.dumps(contract, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
        print(f"done: written={total_written} invalid={total_invalid} episodes={len(paths)}")
        return 0
    finally:
        if writer is not None:
            writer.close()


if __name__ == "__main__":
    raise SystemExit(main())
