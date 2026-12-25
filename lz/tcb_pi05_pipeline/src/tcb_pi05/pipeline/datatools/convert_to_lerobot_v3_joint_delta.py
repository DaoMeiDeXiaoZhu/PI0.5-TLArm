#!/usr/bin/env python3
"""Convert datatools data.hdf5 episodes to LeRobot v3 joint-target training data."""

from __future__ import annotations

import argparse
import base64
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
from lerobot.utils.constants import ACTION, OBS_STATE  # noqa: E402


PIPELINE_VERSION = "tcb710-hdf5-joint-target-state8-smooth-gripper-v1"
ROBOT_TYPE = "tcb710"
FPS = 30
TASK = "pick up snack and place it inside the yellow taped area"
DATASET_ROOT = PIPELINE_ROOT / "data" / "lerobot_v3" / "single_arm_joint_target_state8_smooth_gripper"
DATASET_REPO_ID = "local/tcb710_hdf5_joint_target_dual_d435_30hz_state8_smooth_gripper"

JOINT_NAMES = [f"joint_{index}_rad" for index in range(1, 8)]
STATE_NAMES = [*JOINT_NAMES, "gripper_opening"]
ACTION_NAMES = [f"target_joint_{index}_rad" for index in range(1, 8)] + ["target_gripper_opening"]
IMAGE_SHAPE = (480, 640, 3)
IMAGE_NAMES = ["height", "width", "channels"]
TIMING_NAMES = ["sample_interval_ms", "source_frame_index", "next_source_frame_index"]

JOINT_KEY = "joint"
TOP_VIDEO_KEY = "cameraColor/top_camera"
WRIST_VIDEO_KEY = "cameraColor/wrist_camera"
TASK_KEY = "language_instruction"


def features() -> dict[str, dict[str, Any]]:
    return {
        OBS_STATE: {"dtype": "float32", "shape": (len(STATE_NAMES),), "names": STATE_NAMES},
        ACTION: {"dtype": "float32", "shape": (len(ACTION_NAMES),), "names": ACTION_NAMES},
        "observation.images.top": {"dtype": "video", "shape": IMAGE_SHAPE, "names": IMAGE_NAMES},
        "observation.images.wrist": {"dtype": "video", "shape": IMAGE_SHAPE, "names": IMAGE_NAMES},
        "debug.joints_rad": {"dtype": "float32", "shape": (7,), "names": JOINT_NAMES},
        "debug.next_joints_rad": {"dtype": "float32", "shape": (7,), "names": JOINT_NAMES},
        "debug.joint_delta_rad": {"dtype": "float32", "shape": (7,), "names": JOINT_NAMES},
        "debug.gripper_raw": {"dtype": "float32", "shape": (1,), "names": ["raw_opening"]},
        "debug.next_gripper_raw": {"dtype": "float32", "shape": (1,), "names": ["raw_opening"]},
        "debug.gripper_smooth_raw": {"dtype": "float32", "shape": (1,), "names": ["smooth_raw_opening"]},
        "debug.next_gripper_smooth_raw": {"dtype": "float32", "shape": (1,), "names": ["smooth_raw_opening"]},
        "debug.timing": {"dtype": "float32", "shape": (len(TIMING_NAMES),), "names": TIMING_NAMES},
    }


class EpisodeWriter:
    def __init__(self, root: Path, repo_id: str):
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
                features=features(),
                use_videos=True,
                image_writer_processes=0,
                image_writer_threads=4,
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


def decode_base64_video(video_b64: str, image_shape: tuple[int, int, int]) -> list[np.ndarray]:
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
            if frame_rgb.shape != image_shape:
                frame_rgb = cv2.resize(
                    frame_rgb,
                    (image_shape[1], image_shape[0]),
                    interpolation=cv2.INTER_AREA,
                )
            frames.append(np.ascontiguousarray(frame_rgb, dtype=np.uint8))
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
) -> list[np.ndarray]:
    if key not in h5:
        if allow_missing:
            return [np.zeros(IMAGE_SHAPE, dtype=np.uint8) for _ in range(fallback_count)]
        raise RuntimeError(f"missing HDF5 video key: {key}")
    video_b64 = hdf5_scalar_to_string(h5[key][()])
    return decode_base64_video(video_b64, IMAGE_SHAPE)


def read_task(h5: h5py.File, fallback: str) -> str:
    if TASK_KEY not in h5:
        return fallback
    value = hdf5_scalar_to_string(h5[TASK_KEY][()]).strip()
    return value or fallback


def parse_gripper_opening(raw_value: float, closed_raw: float, open_raw: float) -> float:
    denom = float(open_raw) - float(closed_raw)
    if abs(denom) < 1.0e-9:
        opening = raw_value
    else:
        opening = (raw_value - float(closed_raw)) / denom
    return float(np.clip(opening, 0.0, 1.0))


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
        return [dataset_dir / f"episode{index}" / "data.hdf5" for index in selected]
    paths = []
    for episode in dataset_dir.iterdir():
        if episode.is_dir() and episode.name.startswith("episode"):
            suffix = episode.name.removeprefix("episode")
            if suffix.isdigit():
                hdf5_path = episode / "data.hdf5"
                if hdf5_path.exists():
                    paths.append(hdf5_path)
    return sorted(paths, key=lambda path: int(path.parent.name.removeprefix("episode")))


def parse_max_joint_delta(value: str) -> np.ndarray:
    parts = [float(part.strip()) for part in value.split(",") if part.strip()]
    if len(parts) == 1:
        parts *= 7
    if len(parts) != 7:
        raise ValueError("--max-joint-delta-rad must contain 1 value or 7 comma-separated values")
    return np.asarray(parts, dtype=np.float32)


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

    if policy == "drop":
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


def convert_hdf5_episode(
    writer: EpisodeWriter,
    hdf5_path: Path,
    max_joint_delta_rad: np.ndarray,
    unsafe_action_policy: str,
    allow_missing_images: bool,
    gripper_closed_raw: float,
    gripper_open_raw: float,
    gripper_median_window: int,
    gripper_max_step_raw: float,
    gripper_lowpass_alpha: float,
    task_fallback: str,
    dry_run: bool,
) -> tuple[int, int, int]:
    if not hdf5_path.exists():
        raise FileNotFoundError(f"HDF5 not found: {hdf5_path}")
    with h5py.File(hdf5_path, "r") as h5:
        if JOINT_KEY not in h5:
            raise RuntimeError(f"{hdf5_path}: missing required dataset '{JOINT_KEY}'")
        joint_data = np.asarray(h5[JOINT_KEY][:], dtype=np.float32)
        if joint_data.ndim != 2 or joint_data.shape[1] < 8:
            raise RuntimeError(f"{hdf5_path}: expected joint shape [N, >=8], got {joint_data.shape}")
        top_frames = read_video_frames(h5, TOP_VIDEO_KEY, allow_missing_images, len(joint_data))
        wrist_frames = read_video_frames(h5, WRIST_VIDEO_KEY, allow_missing_images, len(joint_data))
        task = read_task(h5, task_fallback)

    frame_count = min(len(joint_data), len(top_frames), len(wrist_frames))
    if frame_count < 2:
        raise RuntimeError(
            f"{hdf5_path}: need at least 2 aligned frames, got "
            f"joint={len(joint_data)} top={len(top_frames)} wrist={len(wrist_frames)}"
        )

    gripper_raw_series = joint_data[:frame_count, 7].astype(np.float32)
    gripper_smooth_raw = smooth_gripper_raw(
        gripper_raw_series,
        gripper_median_window,
        gripper_max_step_raw,
        gripper_lowpass_alpha,
    )
    gripper_opening = normalize_gripper_opening(
        gripper_smooth_raw,
        gripper_closed_raw,
        gripper_open_raw,
    )
    if len(gripper_raw_series) > 1:
        raw_abs_delta = np.abs(np.diff(gripper_raw_series))
        smooth_abs_delta = np.abs(np.diff(gripper_smooth_raw))
        print(
            f"{hdf5_path}: gripper raw_delta_p99={np.percentile(raw_abs_delta, 99):.2f}, "
            f"raw_delta_max={np.max(raw_abs_delta):.2f}, "
            f"smooth_delta_p99={np.percentile(smooth_abs_delta, 99):.2f}, "
            f"smooth_delta_max={np.max(smooth_abs_delta):.2f}"
        )

    written = unsafe = dropped = 0
    for index in range(frame_count - 1):
        current = joint_data[index]
        nxt = joint_data[index + 1]
        joints = current[:7].astype(np.float32)
        next_joints = nxt[:7].astype(np.float32)
        gripper_raw = float(current[7])
        next_gripper_raw = float(nxt[7])
        gripper_smooth = float(gripper_smooth_raw[index])
        next_gripper_smooth = float(gripper_smooth_raw[index + 1])
        gripper = float(gripper_opening[index])
        next_gripper = float(gripper_opening[index + 1])
        state = np.concatenate([joints, np.asarray([gripper], dtype=np.float32)]).astype(np.float32)
        raw_joint_delta = (next_joints - joints).astype(np.float32)
        joint_delta, is_unsafe, should_drop = repair_joint_delta(
            raw_joint_delta,
            max_joint_delta_rad,
            unsafe_action_policy,
        )
        target_joints = (joints + joint_delta).astype(np.float32)
        action = np.concatenate([target_joints, np.asarray([next_gripper], dtype=np.float32)]).astype(np.float32)

        invalid = not np.isfinite(state).all() or not np.isfinite(action).all()
        if is_unsafe:
            unsafe += 1
        if should_drop or invalid:
            dropped += 1
            continue

        frame = {
            OBS_STATE: state,
            ACTION: action,
            "observation.images.top": top_frames[index],
            "observation.images.wrist": wrist_frames[index],
            "debug.joints_rad": joints,
            "debug.next_joints_rad": next_joints,
            "debug.joint_delta_rad": joint_delta,
            "debug.gripper_raw": np.asarray([gripper_raw], dtype=np.float32),
            "debug.next_gripper_raw": np.asarray([next_gripper_raw], dtype=np.float32),
            "debug.gripper_smooth_raw": np.asarray([gripper_smooth], dtype=np.float32),
            "debug.next_gripper_smooth_raw": np.asarray([next_gripper_smooth], dtype=np.float32),
            "debug.timing": np.asarray(
                [1000.0 / FPS, float(index), float(index + 1)],
                dtype=np.float32,
            ),
            "task": task,
        }
        if not dry_run:
            writer.add_frame(frame)
        written += 1

    if dry_run:
        return written, unsafe, dropped
    if written:
        writer.save_episode()
    else:
        writer.discard_episode()
    return written, unsafe, dropped


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", help="datatools root containing episode*/data.hdf5")
    parser.add_argument("--hdf5-path", nargs="*", help="explicit data.hdf5 path(s); overrides --dataset-dir")
    parser.add_argument("--episode-index", type=int, nargs="*", help="convert only these episode indices")
    parser.add_argument("--dataset-root", default=str(DATASET_ROOT), help="LeRobot v3 dataset root")
    parser.add_argument("--repo-id", default=DATASET_REPO_ID)
    parser.add_argument("--task", default=TASK)
    parser.add_argument("--max-joint-delta-rad", default="0.08", help="unsafe per-step target-current joint span threshold; one value or 7 comma-separated values")
    parser.add_argument(
        "--unsafe-action-policy",
        choices=("clip", "drop", "keep"),
        default="keep",
        help="keep writes exact next-frame joint targets; clip limits unsafe target-current joint spans; drop removes unsafe transitions",
    )
    parser.add_argument("--keep-unsafe-frames", action="store_true", help="deprecated alias for --unsafe-action-policy keep")
    parser.add_argument("--allow-missing-images", action="store_true", help="write black top/wrist frames when HDF5 video keys are absent")
    parser.add_argument("--gripper-closed-raw", type=float, default=3.0)
    parser.add_argument("--gripper-open-raw", type=float, default=1000.0)
    parser.add_argument("--gripper-median-window", type=int, default=5, help="odd window size for gripper raw median filter; 1 disables")
    parser.add_argument("--gripper-max-step-raw", type=float, default=80.0, help="max per-frame gripper raw change after median filtering; <=0 disables")
    parser.add_argument("--gripper-lowpass-alpha", type=float, default=0.35, help="EMA alpha for gripper raw smoothing; 1 disables low-pass")
    parser.add_argument("--dry-run", action="store_true", help="parse and count frames without writing a dataset")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if not args.dataset_dir and not args.hdf5_path:
        raise SystemExit("Either --dataset-dir or --hdf5-path is required")
    dataset_dir = Path(args.dataset_dir).expanduser().resolve() if args.dataset_dir else Path(".")
    dataset_root = Path(args.dataset_root).expanduser().resolve()
    paths = hdf5_paths(dataset_dir, args.episode_index, args.hdf5_path)
    if not paths:
        raise RuntimeError(f"No data.hdf5 files found under {dataset_dir}")

    max_joint_delta_rad = parse_max_joint_delta(args.max_joint_delta_rad)
    unsafe_action_policy = "keep" if args.keep_unsafe_frames else str(args.unsafe_action_policy)
    writer = None if args.dry_run else EpisodeWriter(dataset_root, args.repo_id)
    total_written = total_unsafe = total_dropped = 0
    try:
        print(f"{PIPELINE_VERSION}: data.hdf5 -> LeRobot v3 joint-target")
        print(f"output={dataset_root} dry_run={args.dry_run}")
        print(f"unsafe_action_policy={unsafe_action_policy} max_joint_delta_rad={max_joint_delta_rad.tolist()}")
        print(
            "gripper_smoothing="
            f"median_window={args.gripper_median_window}, "
            f"max_step_raw={args.gripper_max_step_raw}, "
            f"lowpass_alpha={args.gripper_lowpass_alpha}, "
            f"closed_raw={args.gripper_closed_raw}, "
            f"open_raw={args.gripper_open_raw}"
        )
        print("input HDF5 files are read-only and are never deleted or modified")
        for hdf5_path in paths:
            active_writer = writer
            if active_writer is None:
                class DryRunWriter:
                    pass
                active_writer = DryRunWriter()  # type: ignore[assignment]
            written, unsafe, dropped = convert_hdf5_episode(
                active_writer,  # type: ignore[arg-type]
                hdf5_path,
                max_joint_delta_rad,
                unsafe_action_policy,
                bool(args.allow_missing_images),
                float(args.gripper_closed_raw),
                float(args.gripper_open_raw),
                int(args.gripper_median_window),
                float(args.gripper_max_step_raw),
                float(args.gripper_lowpass_alpha),
                str(args.task),
                bool(args.dry_run),
            )
            total_written += written
            total_unsafe += unsafe
            total_dropped += dropped
            print(f"{hdf5_path}: written={written} unsafe={unsafe} dropped={dropped}")
        print(f"done: written={total_written} unsafe={total_unsafe} dropped={total_dropped}")
        return 0
    finally:
        if writer is not None:
            writer.close()


if __name__ == "__main__":
    raise SystemExit(main())
