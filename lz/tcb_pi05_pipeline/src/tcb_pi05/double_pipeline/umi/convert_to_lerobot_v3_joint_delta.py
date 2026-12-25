#!/usr/bin/env python3
"""Convert UMI dual-arm data.hdf5 episodes to LeRobot v3 joint-target data."""

from __future__ import annotations

import argparse
import base64
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
from typing import Any


COMBINED_PYTHON = "/home/ubuntu/miniconda3/envs/tl_lerobot/bin/python"
REQUIRED_LD_DIR = "/home/ubuntu/miniconda3/envs/tcb705/lib"
BASE_DIR = Path(__file__).resolve().parent
PIPELINE_ROOT = BASE_DIR.parents[3]
LEROBOT_SRC_DIR = PIPELINE_ROOT / "code" / "lerobot" / "src"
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
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402
from lerobot.configs.video import VideoEncoderConfig  # noqa: E402
from lerobot.utils.constants import ACTION, OBS_STATE  # noqa: E402


PIPELINE_VERSION = "tcb705-umi-dual-hdf5-joint-target-state16-v1"
ROBOT_TYPE = "tcb705_dual"
FPS = 30
TASK = "fold clothes"
DATASET_DIR = BASE_DIR / "pika_data"
DATASET_ROOT = PIPELINE_ROOT / "data" / "lerobot_v3" / "dual_arm_fold_clothes_joint_target_state16"
DATASET_REPO_ID = "local/tcb705_dual_fold_clothes_joint_target_state16"

LEFT_JOINT_NAMES = [f"left_j{index}_rad" for index in range(1, 8)]
RIGHT_JOINT_NAMES = [f"right_j{index}_rad" for index in range(1, 8)]
JOINT_NAMES = [*LEFT_JOINT_NAMES, *RIGHT_JOINT_NAMES]
STATE_NAMES = [
    *LEFT_JOINT_NAMES,
    "left_gripper_opening",
    *RIGHT_JOINT_NAMES,
    "right_gripper_opening",
]
ACTION_NAMES = [
    *[f"target_{name}" for name in LEFT_JOINT_NAMES],
    "target_left_gripper_opening",
    *[f"target_{name}" for name in RIGHT_JOINT_NAMES],
    "target_right_gripper_opening",
]
IMAGE_SHAPE = (480, 640, 3)
IMAGE_NAMES = ["height", "width", "channels"]
TIMING_NAMES = ["sample_interval_ms", "source_frame_index", "next_source_frame_index"]
GRIPPER_NAMES = ["left_raw_opening", "right_raw_opening"]
CropBox = tuple[int, int, int, int]
ImageShape = tuple[int, int, int]

JOINT_KEY = "joint"
TASK_KEY = "language_instruction"
CAMERA_VIDEO_KEYS = {
    "global": "cameraColor/global_camera",
    "left_wrist": "cameraColor/left_wrist_camera",
    "right_wrist": "cameraColor/right_wrist_camera",
}
OUTPUT_IMAGE_KEYS = {
    name: f"observation.images.{name}" for name in CAMERA_VIDEO_KEYS
}
LEFT_JOINT_SLICE = slice(0, 7)
RIGHT_JOINT_SLICE = slice(8, 15)
LEFT_GRIPPER_INDEX = 7
RIGHT_GRIPPER_INDEX = 15


def features(image_shapes: dict[str, ImageShape]) -> dict[str, dict[str, Any]]:
    return {
        OBS_STATE: {"dtype": "float32", "shape": (len(STATE_NAMES),), "names": STATE_NAMES},
        ACTION: {"dtype": "float32", "shape": (len(ACTION_NAMES),), "names": ACTION_NAMES},
        OUTPUT_IMAGE_KEYS["global"]: {"dtype": "video", "shape": image_shapes["global"], "names": IMAGE_NAMES},
        OUTPUT_IMAGE_KEYS["left_wrist"]: {"dtype": "video", "shape": image_shapes["left_wrist"], "names": IMAGE_NAMES},
        OUTPUT_IMAGE_KEYS["right_wrist"]: {"dtype": "video", "shape": image_shapes["right_wrist"], "names": IMAGE_NAMES},
        "debug.joints_rad": {"dtype": "float32", "shape": (14,), "names": JOINT_NAMES},
        "debug.next_joints_rad": {"dtype": "float32", "shape": (14,), "names": JOINT_NAMES},
        "debug.joint_delta_rad": {"dtype": "float32", "shape": (14,), "names": JOINT_NAMES},
        "debug.gripper_raw": {"dtype": "float32", "shape": (2,), "names": GRIPPER_NAMES},
        "debug.next_gripper_raw": {"dtype": "float32", "shape": (2,), "names": GRIPPER_NAMES},
        "debug.gripper_smooth_raw": {"dtype": "float32", "shape": (2,), "names": GRIPPER_NAMES},
        "debug.next_gripper_smooth_raw": {"dtype": "float32", "shape": (2,), "names": GRIPPER_NAMES},
        "debug.timing": {"dtype": "float32", "shape": (len(TIMING_NAMES),), "names": TIMING_NAMES},
    }


class EpisodeWriter:
    def __init__(
        self,
        root: Path,
        repo_id: str,
        image_shapes: dict[str, ImageShape],
        camera_encoder: VideoEncoderConfig | None = None,
    ):
        info_path = root / "meta" / "info.json"
        if not root.exists() or not info_path.exists():
            if root.exists():
                if any(root.iterdir()):
                    raise RuntimeError(
                        f"Existing dataset root is not a valid LeRobot dataset: {root}\n"
                        f"Missing {info_path}. Move/remove this directory, or pass --dataset-root "
                        "to write to a different output path."
                    )
                shutil.rmtree(root)
            self.dataset = LeRobotDataset.create(
                repo_id=repo_id,
                fps=FPS,
                root=root,
                robot_type=ROBOT_TYPE,
                features=features(image_shapes),
                use_videos=True,
                image_writer_processes=0,
                image_writer_threads=4,
                camera_encoder=camera_encoder,
            )
        else:
            self.dataset = LeRobotDataset.resume(
                repo_id=repo_id,
                root=root,
                image_writer_processes=0,
                image_writer_threads=4,
            )
            if int(self.dataset.meta.fps) != FPS:
                raise RuntimeError(f"Existing dataset fps={self.dataset.meta.fps}, expected {FPS}")
            existing_features = getattr(self.dataset.meta, "features", {})
            for name, key in OUTPUT_IMAGE_KEYS.items():
                existing_shape = tuple(existing_features.get(key, {}).get("shape", ()))
                expected_shape = image_shapes[name]
                if existing_shape and existing_shape != expected_shape:
                    raise RuntimeError(
                        f"Existing dataset image shape for {key} is {existing_shape}, "
                        f"expected {expected_shape}. Use a new --dataset-root for cropped output."
                    )
        self.count = 0

    def add_frame(self, frame: dict[str, Any]) -> None:
        self.dataset.add_frame(frame)
        self.count += 1

    def save_episode(self) -> int:
        count = self.count
        if count:
            self.dataset.save_episode()
        self.count = 0
        return count

    @property
    def total_episodes(self) -> int:
        return int(self.dataset.meta.total_episodes)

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


def crop_and_resize_frame(
    frame_rgb: np.ndarray,
    crop: CropBox | None,
    image_shape: ImageShape,
) -> np.ndarray:
    if crop is not None:
        x, y, width, height = crop
        frame_height, frame_width = frame_rgb.shape[:2]
        x0 = max(0, min(int(x), frame_width - 1))
        y0 = max(0, min(int(y), frame_height - 1))
        x1 = max(x0 + 1, min(x0 + int(width), frame_width))
        y1 = max(y0 + 1, min(y0 + int(height), frame_height))
        frame_rgb = frame_rgb[y0:y1, x0:x1]
    if frame_rgb.shape != image_shape:
        frame_rgb = cv2.resize(
            frame_rgb,
            (image_shape[1], image_shape[0]),
            interpolation=cv2.INTER_AREA,
        )
    return np.ascontiguousarray(frame_rgb, dtype=np.uint8)


def decode_base64_video(
    video_b64: str,
    image_shape: ImageShape,
    crop: CropBox | None,
) -> list[np.ndarray]:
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


def read_video_frames(
    h5: h5py.File,
    key: str,
    allow_missing: bool,
    fallback_count: int,
    image_shape: ImageShape,
    crop: CropBox | None,
) -> list[np.ndarray]:
    if key not in h5:
        if allow_missing:
            return [np.zeros(image_shape, dtype=np.uint8) for _ in range(fallback_count)]
        raise RuntimeError(f"missing HDF5 video key: {key}")
    video_b64 = hdf5_scalar_to_string(h5[key][()])
    return decode_base64_video(video_b64, image_shape, crop)


def read_task(h5: h5py.File, fallback: str) -> str:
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


def smooth_gripper_raw(
    raw_values: np.ndarray,
    median_window: int,
    max_step_raw: float,
    lowpass_alpha: float,
) -> np.ndarray:
    if raw_values.ndim != 1:
        raise ValueError(f"expected 1D gripper raw values, got {raw_values.shape}")
    if len(raw_values) == 0:
        return raw_values.astype(np.float32)
    if not 0.0 <= lowpass_alpha <= 1.0:
        raise ValueError("--gripper-lowpass-alpha must be in [0, 1]")

    values = np.nan_to_num(raw_values.astype(np.float32), nan=raw_values[0]).astype(np.float32)
    values = median_filter_1d(values, median_window)

    if max_step_raw > 0:
        limited = values.copy()
        for index in range(1, len(limited)):
            delta = float(values[index] - limited[index - 1])
            delta = float(np.clip(delta, -max_step_raw, max_step_raw))
            limited[index] = limited[index - 1] + delta
        values = limited

    if 0.0 < lowpass_alpha < 1.0:
        filtered = values.copy()
        for index in range(1, len(filtered)):
            filtered[index] = (
                lowpass_alpha * values[index]
                + (1.0 - lowpass_alpha) * filtered[index - 1]
            )
        values = filtered

    return values.astype(np.float32)


def normalize_gripper_opening(raw_values: np.ndarray, closed_raw: float, open_raw: float) -> np.ndarray:
    denom = float(open_raw) - float(closed_raw)
    if abs(denom) < 1.0e-9:
        opening = raw_values.astype(np.float32)
    else:
        opening = (raw_values.astype(np.float32) - float(closed_raw)) / denom
    return np.clip(opening, 0.0, 1.0).astype(np.float32)


def hdf5_paths(dataset_dir: Path, selected: list[int] | None, explicit: list[str] | None) -> list[Path]:
    if explicit:
        return [Path(path).expanduser().resolve() for path in explicit]
    if selected is not None:
        paths = []
        for index in selected:
            direct = dataset_dir / f"episode{index}" / "data.hdf5"
            if direct.exists():
                paths.append(direct)
                continue
            paths.extend(dataset_dir.rglob(f"episode{index}/data.hdf5"))
        return sorted(set(paths), key=lambda path: str(path))
    if not dataset_dir.exists():
        return []
    paths = []
    for episode in dataset_dir.iterdir():
        if episode.is_dir() and episode.name.startswith("episode"):
            suffix = episode.name.removeprefix("episode")
            if suffix.isdigit():
                hdf5_path = episode / "data.hdf5"
                if hdf5_path.exists():
                    paths.append(hdf5_path)
    if not paths:
        for hdf5_path in dataset_dir.rglob("episode*/data.hdf5"):
            suffix = hdf5_path.parent.name.removeprefix("episode")
            if suffix.isdigit():
                paths.append(hdf5_path)
    return sorted(paths, key=lambda path: str(path))


def parse_max_joint_delta(value: str) -> np.ndarray:
    parts = [float(part.strip()) for part in value.split(",") if part.strip()]
    if len(parts) == 1:
        parts *= 14
    elif len(parts) == 7:
        parts *= 2
    if len(parts) != 14:
        raise ValueError("--max-joint-delta-rad must contain 1, 7, or 14 comma-separated values")
    return np.asarray(parts, dtype=np.float32)


def parse_crop_box(value: str | None) -> CropBox | None:
    if value is None or str(value).strip() == "":
        return None
    parts = [int(part.strip()) for part in str(value).replace("x", ",").split(",") if part.strip()]
    if len(parts) != 4:
        raise ValueError("crop box must be x,y,width,height")
    x, y, width, height = parts
    if x < 0 or y < 0 or width <= 0 or height <= 0:
        raise ValueError("crop box expects x>=0, y>=0, width>0, height>0")
    return (x, y, width, height)


def repair_joint_delta(
    raw_delta: np.ndarray,
    max_joint_delta_rad: np.ndarray,
    policy: str,
) -> tuple[np.ndarray, bool, bool]:
    finite = bool(np.isfinite(raw_delta).all())
    too_large = bool(np.any(np.abs(raw_delta) > max_joint_delta_rad))
    unsafe = (not finite) or too_large
    if not unsafe:
        return raw_delta.astype(np.float32), False, False

    if policy in ("drop", "split"):
        return raw_delta.astype(np.float32), True, True

    if policy == "keep":
        if not finite:
            return raw_delta.astype(np.float32), True, True
        return raw_delta.astype(np.float32), True, False

    if policy != "clip":
        raise ValueError(f"unsupported unsafe action policy: {policy}")

    repaired = np.nan_to_num(
        raw_delta.astype(np.float32),
        nan=0.0,
        posinf=float(np.max(max_joint_delta_rad)),
        neginf=-float(np.max(max_joint_delta_rad)),
    )
    repaired = np.clip(repaired, -max_joint_delta_rad, max_joint_delta_rad).astype(np.float32)
    return repaired, True, False


def arm_joints(row: np.ndarray) -> np.ndarray:
    return np.concatenate([row[LEFT_JOINT_SLICE], row[RIGHT_JOINT_SLICE]]).astype(np.float32)


def state_from_row(row: np.ndarray, left_gripper: float, right_gripper: float) -> np.ndarray:
    return np.concatenate(
        [
            row[LEFT_JOINT_SLICE],
            np.asarray([left_gripper], dtype=np.float32),
            row[RIGHT_JOINT_SLICE],
            np.asarray([right_gripper], dtype=np.float32),
        ]
    ).astype(np.float32)


def action_from_targets(
    target_joints: np.ndarray,
    next_left_gripper: float,
    next_right_gripper: float,
) -> np.ndarray:
    return np.concatenate(
        [
            target_joints[:7],
            np.asarray([next_left_gripper], dtype=np.float32),
            target_joints[7:14],
            np.asarray([next_right_gripper], dtype=np.float32),
        ]
    ).astype(np.float32)


def convert_hdf5_episode(
    writer: EpisodeWriter | None,
    hdf5_path: Path,
    max_joint_delta_rad: np.ndarray,
    unsafe_action_policy: str,
    allow_missing_images: bool,
    left_gripper_closed_raw: float,
    left_gripper_open_raw: float,
    right_gripper_closed_raw: float,
    right_gripper_open_raw: float,
    gripper_median_window: int,
    gripper_max_step_raw: float,
    gripper_lowpass_alpha: float,
    task_fallback: str,
    task_override: str | None,
    image_shapes: dict[str, ImageShape],
    camera_crops: dict[str, CropBox | None],
    trim_leading_static: bool,
    leading_motion_threshold_rad: float,
    min_segment_transitions: int,
    dry_run: bool,
) -> dict[str, Any]:
    if not hdf5_path.exists():
        raise FileNotFoundError(f"HDF5 not found: {hdf5_path}")
    with h5py.File(hdf5_path, "r") as h5:
        if JOINT_KEY not in h5:
            raise RuntimeError(f"{hdf5_path}: missing required dataset '{JOINT_KEY}'")
        joint_data = np.asarray(h5[JOINT_KEY][:], dtype=np.float32)
        if joint_data.ndim != 2 or joint_data.shape[1] < 16:
            raise RuntimeError(f"{hdf5_path}: expected joint shape [N, >=16], got {joint_data.shape}")
        video_frames = {
            name: read_video_frames(
                h5,
                key,
                allow_missing_images,
                len(joint_data),
                image_shapes[name],
                camera_crops.get(name),
            )
            for name, key in CAMERA_VIDEO_KEYS.items()
        }
        task = task_override if task_override is not None else read_task(h5, task_fallback)

    frame_count = min([len(joint_data), *[len(frames) for frames in video_frames.values()]])
    if frame_count < 2:
        counts = " ".join(f"{name}={len(frames)}" for name, frames in video_frames.items())
        raise RuntimeError(
            f"{hdf5_path}: need at least 2 aligned frames, got joint={len(joint_data)} {counts}"
        )

    left_gripper_raw_series = joint_data[:frame_count, LEFT_GRIPPER_INDEX].astype(np.float32)
    right_gripper_raw_series = joint_data[:frame_count, RIGHT_GRIPPER_INDEX].astype(np.float32)
    left_gripper_smooth_raw = smooth_gripper_raw(
        left_gripper_raw_series,
        gripper_median_window,
        gripper_max_step_raw,
        gripper_lowpass_alpha,
    )
    right_gripper_smooth_raw = smooth_gripper_raw(
        right_gripper_raw_series,
        gripper_median_window,
        gripper_max_step_raw,
        gripper_lowpass_alpha,
    )
    left_gripper_opening = normalize_gripper_opening(
        left_gripper_smooth_raw,
        left_gripper_closed_raw,
        left_gripper_open_raw,
    )
    right_gripper_opening = normalize_gripper_opening(
        right_gripper_smooth_raw,
        right_gripper_closed_raw,
        right_gripper_open_raw,
    )

    for label, raw_series, smooth_series in (
        ("left", left_gripper_raw_series, left_gripper_smooth_raw),
        ("right", right_gripper_raw_series, right_gripper_smooth_raw),
    ):
        if len(raw_series) > 1:
            raw_abs_delta = np.abs(np.diff(raw_series))
            smooth_abs_delta = np.abs(np.diff(smooth_series))
            print(
                f"{hdf5_path}: {label}_gripper "
                f"raw_delta_p99={np.percentile(raw_abs_delta, 99):.2f}, "
                f"raw_delta_max={np.max(raw_abs_delta):.2f}, "
                f"smooth_delta_p99={np.percentile(smooth_abs_delta, 99):.2f}, "
                f"smooth_delta_max={np.max(smooth_abs_delta):.2f}"
            )

    source_joint_delta = np.diff(
        np.asarray([arm_joints(row) for row in joint_data[:frame_count]], dtype=np.float32),
        axis=0,
    )
    start_transition = 0
    if trim_leading_static:
        moving = np.max(np.abs(source_joint_delta), axis=1) > float(leading_motion_threshold_rad)
        moving_indices = np.flatnonzero(moving)
        if len(moving_indices) == 0:
            return {
                "written": 0,
                "unsafe": 0,
                "dropped": frame_count - 1,
                "trimmed": frame_count - 1,
                "short_discarded": 0,
                "output_episodes": 0,
                "provenance": [],
            }
        start_transition = int(moving_indices[0])

    split_mode = unsafe_action_policy == "split"
    written = unsafe = dropped = short_discarded = output_episodes = 0
    segment_written = 0
    segment_start: int | None = None
    provenance: list[dict[str, Any]] = []

    def flush_segment(stop_transition: int, reason: str) -> None:
        nonlocal written, short_discarded, output_episodes, segment_written, segment_start
        if segment_written <= 0:
            segment_start = None
            return
        source_start = int(segment_start if segment_start is not None else stop_transition - segment_written)
        record = {
            "source_hdf5": str(hdf5_path),
            "source_start_transition": source_start,
            "source_stop_transition_exclusive": int(stop_transition),
            "transitions": int(segment_written),
            "boundary_reason": reason,
            "task": task,
            "saved": bool(segment_written >= min_segment_transitions),
            "output_episode": None,
        }
        if segment_written >= min_segment_transitions:
            if not dry_run:
                if writer is None:
                    raise RuntimeError("writer is required when dry_run is false")
                record["output_episode"] = writer.total_episodes
                writer.save_episode()
            written += segment_written
            output_episodes += 1
        else:
            if not dry_run:
                if writer is None:
                    raise RuntimeError("writer is required when dry_run is false")
                writer.discard_episode()
            short_discarded += segment_written
        provenance.append(record)
        segment_written = 0
        segment_start = None

    for index in range(start_transition, frame_count - 1):
        current = joint_data[index]
        nxt = joint_data[index + 1]
        joints = arm_joints(current)
        next_joints = arm_joints(nxt)
        gripper_raw = np.asarray(
            [current[LEFT_GRIPPER_INDEX], current[RIGHT_GRIPPER_INDEX]],
            dtype=np.float32,
        )
        next_gripper_raw = np.asarray(
            [nxt[LEFT_GRIPPER_INDEX], nxt[RIGHT_GRIPPER_INDEX]],
            dtype=np.float32,
        )
        gripper_smooth = np.asarray(
            [left_gripper_smooth_raw[index], right_gripper_smooth_raw[index]],
            dtype=np.float32,
        )
        next_gripper_smooth = np.asarray(
            [left_gripper_smooth_raw[index + 1], right_gripper_smooth_raw[index + 1]],
            dtype=np.float32,
        )

        state = state_from_row(
            current,
            float(left_gripper_opening[index]),
            float(right_gripper_opening[index]),
        )
        raw_joint_delta = (next_joints - joints).astype(np.float32)
        joint_delta, is_unsafe, should_drop = repair_joint_delta(
            raw_joint_delta,
            max_joint_delta_rad,
            unsafe_action_policy,
        )
        target_joints = (joints + joint_delta).astype(np.float32)
        action = action_from_targets(
            target_joints,
            float(left_gripper_opening[index + 1]),
            float(right_gripper_opening[index + 1]),
        )

        invalid = not np.isfinite(state).all() or not np.isfinite(action).all()
        if is_unsafe:
            unsafe += 1
        if should_drop or invalid:
            dropped += 1
            if split_mode:
                flush_segment(index, "unsafe_transition" if is_unsafe else "invalid_transition")
            continue

        frame = {
            OBS_STATE: state,
            ACTION: action,
            OUTPUT_IMAGE_KEYS["global"]: video_frames["global"][index],
            OUTPUT_IMAGE_KEYS["left_wrist"]: video_frames["left_wrist"][index],
            OUTPUT_IMAGE_KEYS["right_wrist"]: video_frames["right_wrist"][index],
            "debug.joints_rad": joints,
            "debug.next_joints_rad": next_joints,
            "debug.joint_delta_rad": joint_delta,
            "debug.gripper_raw": gripper_raw,
            "debug.next_gripper_raw": next_gripper_raw,
            "debug.gripper_smooth_raw": gripper_smooth,
            "debug.next_gripper_smooth_raw": next_gripper_smooth,
            "debug.timing": np.asarray(
                [1000.0 / FPS, float(index), float(index + 1)],
                dtype=np.float32,
            ),
            "task": task,
        }
        if split_mode and segment_start is None:
            segment_start = index
        if not dry_run:
            if writer is None:
                raise RuntimeError("writer is required when dry_run is false")
            writer.add_frame(frame)
        if split_mode:
            segment_written += 1
        else:
            written += 1

    if split_mode:
        flush_segment(frame_count - 1, "source_episode_end")
    else:
        if not dry_run:
            if writer is None:
                raise RuntimeError("writer is required when dry_run is false")
            if written:
                output_episode = writer.total_episodes
                writer.save_episode()
            else:
                output_episode = None
                writer.discard_episode()
        else:
            output_episode = None
        if written:
            output_episodes = 1
            provenance.append(
                {
                    "source_hdf5": str(hdf5_path),
                    "source_start_transition": start_transition,
                    "source_stop_transition_exclusive": frame_count - 1,
                    "transitions": written,
                    "boundary_reason": "source_episode_end",
                    "task": task,
                    "saved": True,
                    "output_episode": output_episode,
                }
            )
    return {
        "written": written,
        "unsafe": unsafe,
        "dropped": dropped,
        "trimmed": start_transition,
        "short_discarded": short_discarded,
        "output_episodes": output_episodes,
        "provenance": provenance,
    }


def parse_image_shape(value: str) -> tuple[int, int, int]:
    parts = value.lower().replace("x", ",").split(",")
    nums = [int(part.strip()) for part in parts if part.strip()]
    if len(nums) == 2:
        height, width = nums
        channels = 3
    elif len(nums) == 3:
        height, width, channels = nums
    else:
        raise ValueError("--image-shape must be H,W or H,W,C")
    if height <= 0 or width <= 0 or channels != 3:
        raise ValueError("--image-shape expects positive height/width and 3 channels")
    return (height, width, channels)


def parse_optional_image_shape(value: str | None, fallback: ImageShape) -> ImageShape:
    if value is None or str(value).strip() == "":
        return fallback
    return parse_image_shape(str(value))


def parse_video_preset(value: str | None) -> int | str | None:
    if value is None or value.strip() == "":
        return None
    return int(value) if value.isdigit() else value


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", default=str(DATASET_DIR), help="UMI root containing episode*/data.hdf5")
    parser.add_argument("--hdf5-path", nargs="*", help="explicit data.hdf5 path(s); overrides --dataset-dir")
    parser.add_argument("--episode-index", type=int, nargs="*", help="convert only these episode indices")
    parser.add_argument("--dataset-root", default=str(DATASET_ROOT), help="LeRobot v3 dataset root")
    parser.add_argument("--repo-id", default=DATASET_REPO_ID)
    parser.add_argument("--task", default=TASK)
    parser.add_argument("--task-override", default=None, help="force one exact task string for every output frame")
    parser.add_argument("--image-shape", default="480,640,3", help="output video shape as H,W,C")
    parser.add_argument("--global-image-shape", default=None, help="global camera output shape as H,W,C")
    parser.add_argument("--left-wrist-image-shape", default=None, help="left wrist camera output shape as H,W,C")
    parser.add_argument("--right-wrist-image-shape", default=None, help="right wrist camera output shape as H,W,C")
    parser.add_argument(
        "--global-crop",
        default=None,
        help="crop global camera before resize, as x,y,width,height in source pixels",
    )
    parser.add_argument(
        "--left-wrist-crop",
        default=None,
        help="crop left wrist camera before resize, as x,y,width,height in source pixels",
    )
    parser.add_argument(
        "--right-wrist-crop",
        default=None,
        help="crop right wrist camera before resize, as x,y,width,height in source pixels",
    )
    parser.add_argument(
        "--max-joint-delta-rad",
        default="0.08",
        help="unsafe per-step target-current joint span threshold; 1, 7, or 14 comma-separated values",
    )
    parser.add_argument(
        "--max-joint-step-deg",
        type=float,
        default=None,
        help="scalar degree threshold overriding --max-joint-delta-rad",
    )
    parser.add_argument(
        "--unsafe-action-policy",
        choices=("clip", "drop", "keep", "split"),
        default="keep",
        help=(
            "keep writes exact targets; clip limits spans; drop removes transitions in-place; "
            "split removes unsafe transitions and starts a new output episode"
        ),
    )
    parser.add_argument("--keep-unsafe-frames", action="store_true", help="deprecated alias for --unsafe-action-policy keep")
    parser.add_argument("--allow-missing-images", action="store_true", help="write black frames when an HDF5 video key is absent")
    parser.add_argument("--gripper-closed-raw", type=float, default=None, help="set both left/right closed raw value")
    parser.add_argument("--gripper-open-raw", type=float, default=None, help="set both left/right open raw value")
    parser.add_argument("--left-gripper-closed-raw", type=float, default=3.0)
    parser.add_argument("--left-gripper-open-raw", type=float, default=1000.0)
    parser.add_argument("--right-gripper-closed-raw", type=float, default=3.0)
    parser.add_argument("--right-gripper-open-raw", type=float, default=1000.0)
    parser.add_argument("--gripper-median-window", type=int, default=5, help="odd window size for gripper raw median filter; 1 disables")
    parser.add_argument("--gripper-max-step-raw", type=float, default=80.0, help="max per-frame gripper raw change after median filtering; <=0 disables")
    parser.add_argument("--gripper-lowpass-alpha", type=float, default=0.35, help="EMA alpha for gripper raw smoothing; 1 disables low-pass")
    parser.add_argument("--video-codec", default="libsvtav1", help="LeRobot camera codec, for example libsvtav1, h264, or auto")
    parser.add_argument("--video-crf", type=float, default=30.0)
    parser.add_argument("--video-preset", default=None, help="codec preset; integer or codec-specific string")
    parser.add_argument("--video-gop", type=int, default=2, help="keyframe interval")
    parser.add_argument(
        "--trim-leading-static",
        action="store_true",
        help="start each source episode at the first transition where either arm moves",
    )
    parser.add_argument("--leading-motion-threshold-rad", type=float, default=1e-6)
    parser.add_argument(
        "--min-segment-transitions",
        type=int,
        default=50,
        help="minimum transitions saved for each segment created by split policy",
    )
    parser.add_argument(
        "--write-provenance-manifest",
        action="store_true",
        help="write meta/conversion_provenance.jsonl in the output dataset",
    )
    parser.add_argument("--dry-run", action="store_true", help="parse and count frames without writing a dataset")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    dataset_dir = Path(args.dataset_dir).expanduser().resolve()
    dataset_root = Path(args.dataset_root).expanduser().resolve()
    paths = hdf5_paths(dataset_dir, args.episode_index, args.hdf5_path)
    if not paths:
        raise RuntimeError(f"No data.hdf5 files found under {dataset_dir}")

    default_image_shape = parse_image_shape(str(args.image_shape))
    image_shapes = {
        "global": parse_optional_image_shape(args.global_image_shape, default_image_shape),
        "left_wrist": parse_optional_image_shape(args.left_wrist_image_shape, default_image_shape),
        "right_wrist": parse_optional_image_shape(args.right_wrist_image_shape, default_image_shape),
    }
    camera_crops = {
        "global": parse_crop_box(args.global_crop),
        "left_wrist": parse_crop_box(args.left_wrist_crop),
        "right_wrist": parse_crop_box(args.right_wrist_crop),
    }
    max_joint_delta_rad = parse_max_joint_delta(args.max_joint_delta_rad)
    if args.max_joint_step_deg is not None:
        if args.max_joint_step_deg <= 0:
            raise ValueError("--max-joint-step-deg must be positive")
        max_joint_delta_rad = np.full(14, np.deg2rad(args.max_joint_step_deg), dtype=np.float32)
    if args.leading_motion_threshold_rad < 0:
        raise ValueError("--leading-motion-threshold-rad must be non-negative")
    if args.min_segment_transitions <= 0:
        raise ValueError("--min-segment-transitions must be positive")
    unsafe_action_policy = "keep" if args.keep_unsafe_frames else str(args.unsafe_action_policy)
    left_closed = float(args.gripper_closed_raw if args.gripper_closed_raw is not None else args.left_gripper_closed_raw)
    left_open = float(args.gripper_open_raw if args.gripper_open_raw is not None else args.left_gripper_open_raw)
    right_closed = float(args.gripper_closed_raw if args.gripper_closed_raw is not None else args.right_gripper_closed_raw)
    right_open = float(args.gripper_open_raw if args.gripper_open_raw is not None else args.right_gripper_open_raw)

    camera_encoder = VideoEncoderConfig(
        vcodec=str(args.video_codec),
        crf=float(args.video_crf),
        preset=parse_video_preset(args.video_preset),
        g=int(args.video_gop),
    )
    writer = (
        None
        if args.dry_run
        else EpisodeWriter(dataset_root, args.repo_id, image_shapes, camera_encoder=camera_encoder)
    )
    total_written = total_unsafe = total_dropped = total_trimmed = total_short_discarded = 0
    total_output_episodes = 0
    provenance: list[dict[str, Any]] = []
    try:
        print(f"{PIPELINE_VERSION}: data.hdf5 -> LeRobot v3 dual-arm joint-target")
        print(f"input={dataset_dir} output={dataset_root} dry_run={args.dry_run}")
        print(f"unsafe_action_policy={unsafe_action_policy} max_joint_delta_rad={max_joint_delta_rad.tolist()}")
        print(
            f"trim_leading_static={args.trim_leading_static} "
            f"leading_motion_threshold_rad={args.leading_motion_threshold_rad} "
            f"min_segment_transitions={args.min_segment_transitions}"
        )
        print(f"task_fallback={args.task!r} task_override={args.task_override!r}")
        print(f"image_shapes={image_shapes} allow_missing_images={args.allow_missing_images}")
        print(
            f"video_encoder=codec={camera_encoder.vcodec}, crf={camera_encoder.crf}, "
            f"preset={camera_encoder.preset}, g={camera_encoder.g}"
        )
        print(f"camera_crops={camera_crops}")
        print(
            "gripper_smoothing="
            f"median_window={args.gripper_median_window}, "
            f"max_step_raw={args.gripper_max_step_raw}, "
            f"lowpass_alpha={args.gripper_lowpass_alpha}, "
            f"left_closed_raw={left_closed}, left_open_raw={left_open}, "
            f"right_closed_raw={right_closed}, right_open_raw={right_open}"
        )
        print("input HDF5 files are read-only and are never deleted or modified")
        for hdf5_path in paths:
            result = convert_hdf5_episode(
                writer,
                hdf5_path,
                max_joint_delta_rad,
                unsafe_action_policy,
                bool(args.allow_missing_images),
                left_closed,
                left_open,
                right_closed,
                right_open,
                int(args.gripper_median_window),
                float(args.gripper_max_step_raw),
                float(args.gripper_lowpass_alpha),
                str(args.task),
                None if args.task_override is None else str(args.task_override),
                image_shapes,
                camera_crops,
                bool(args.trim_leading_static),
                float(args.leading_motion_threshold_rad),
                int(args.min_segment_transitions),
                bool(args.dry_run),
            )
            total_written += int(result["written"])
            total_unsafe += int(result["unsafe"])
            total_dropped += int(result["dropped"])
            total_trimmed += int(result["trimmed"])
            total_short_discarded += int(result["short_discarded"])
            total_output_episodes += int(result["output_episodes"])
            provenance.extend(result["provenance"])
            print(
                f"{hdf5_path}: written={result['written']} unsafe={result['unsafe']} "
                f"dropped={result['dropped']} trimmed={result['trimmed']} "
                f"short_discarded={result['short_discarded']} "
                f"output_episodes={result['output_episodes']}"
            )
        if args.write_provenance_manifest and not args.dry_run:
            manifest_path = dataset_root / "meta" / "conversion_provenance.jsonl"
            with manifest_path.open("w", encoding="utf-8") as handle:
                for record in provenance:
                    handle.write(json.dumps(record, ensure_ascii=False) + "\n")
            print(f"provenance_manifest={manifest_path}")
        print(
            f"done: written={total_written} unsafe={total_unsafe} dropped={total_dropped} "
            f"trimmed={total_trimmed} short_discarded={total_short_discarded} "
            f"output_episodes={total_output_episodes}"
        )
        return 0
    finally:
        if writer is not None:
            writer.close()


if __name__ == "__main__":
    raise SystemExit(main())
