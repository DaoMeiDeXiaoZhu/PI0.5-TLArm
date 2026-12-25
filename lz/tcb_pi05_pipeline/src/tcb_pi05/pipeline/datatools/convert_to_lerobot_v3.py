#!/usr/bin/env python3
"""Convert datatools timestamp folders into the current TCB710 LeRobot v3 dataset."""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import shutil
import sys
from typing import Any


COMBINED_PYTHON = "/home/ubuntu/miniconda3/envs/lerobot_pi05/bin/python"
REQUIRED_LD_DIR = "/home/ubuntu/miniconda3/envs/tcb705/lib"
BASE_DIR = Path(__file__).resolve().parent
PIPELINE_DIR = BASE_DIR.parent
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
for path in (PIPELINE_DIR, LEROBOT_SRC_DIR):
    if path.is_dir() and str(path) not in sys.path:
        sys.path.insert(0, str(path))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402
from lerobot.utils.constants import ACTION, OBS_STATE  # noqa: E402

from tcb710_eef_pipeline_common import (  # noqa: E402
    ACTION_NAMES,
    DATASET_REPO_ID,
    DATASET_ROOT,
    DEFAULT_SAFETY_LIMITS,
    FPS,
    IK_STATUS_NAMES,
    JOINT_NAMES,
    PIPELINE_VERSION,
    STATE_NAMES,
    TASK,
    TCP_POSE_NAMES,
    TIMING_NAMES,
    action_limit_reason,
    eef_delta_from_poses,
    state_from_measurement,
)


IMAGE_SHAPE = (480, 640, 3)
IMAGE_NAMES = ["height", "width", "channels"]
SUPPORTED_IMAGE_EXTS = (".jpg", ".jpeg", ".png")
SUPPORTED_JSON_EXTS = (".json",)

DEFAULT_PATHS = {
    "joints": "arm/jointState/marchineArmJoint",
    "pose": "arm/endPose/machineArmEffpose",
    "joint_target": "arm/jointTarget/tcb710SingleLeft",
    "raw_delta": "arm/cartesianDelta/raw",
    "gripper": "gripper/encoder/pika",
    "top": "camera/color/top_camera",
    "wrist": "camera/color/wrist_camera",
}


def features() -> dict[str, dict[str, Any]]:
    return {
        OBS_STATE: {"dtype": "float32", "shape": (len(STATE_NAMES),), "names": STATE_NAMES},
        ACTION: {"dtype": "float32", "shape": (len(ACTION_NAMES),), "names": ACTION_NAMES},
        "observation.images.top": {"dtype": "video", "shape": IMAGE_SHAPE, "names": IMAGE_NAMES},
        "observation.images.wrist": {"dtype": "video", "shape": IMAGE_SHAPE, "names": IMAGE_NAMES},
        "debug.tcp_pose_before": {"dtype": "float32", "shape": (7,), "names": TCP_POSE_NAMES},
        "debug.joints_deg": {"dtype": "float32", "shape": (7,), "names": JOINT_NAMES},
        "debug.joint_target_from_ik": {"dtype": "float32", "shape": (7,), "names": JOINT_NAMES},
        "debug.joint_delta_from_ik": {"dtype": "float32", "shape": (7,), "names": JOINT_NAMES},
        "debug.raw_eef_delta_sum": {"dtype": "float32", "shape": (6,), "names": ACTION_NAMES[:6]},
        "debug.timing": {"dtype": "float32", "shape": (8,), "names": TIMING_NAMES},
        "debug.ik_status": {"dtype": "float32", "shape": (3,), "names": IK_STATUS_NAMES},
    }


class EpisodeWriter:
    def __init__(self, root: Path, repo_id: str, task: str):
        self.root = root
        self.repo_id = repo_id
        self.task = task
        self.count = 0
        self.created = not root.exists()
        if self.created:
            self.dataset = LeRobotDataset.create(
                repo_id=repo_id,
                fps=FPS,
                root=root,
                robot_type="tcb710",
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
        self.episodes_before = self.dataset.num_episodes

    @property
    def saved_episodes(self) -> int:
        return max(0, self.dataset.num_episodes - self.episodes_before)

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
        if self.created and self.saved_episodes == 0:
            shutil.rmtree(self.root, ignore_errors=True)


def filename_timestamp(name: str) -> float:
    stem = Path(name).stem
    return float(stem)


def sorted_files(folder: Path, suffixes: tuple[str, ...]) -> list[str]:
    if not folder.is_dir():
        return []
    files = [p.name for p in folder.iterdir() if p.is_file() and p.suffix.lower() in suffixes]
    return sorted(files, key=filename_timestamp)


def synced_files(folder: Path, suffixes: tuple[str, ...]) -> list[str]:
    sync_path = folder / "sync.txt"
    if sync_path.exists():
        files = []
        for line in sync_path.read_text(encoding="utf-8").splitlines():
            name = line.strip()
            if name and (folder / name).exists() and Path(name).suffix.lower() in suffixes:
                files.append(name)
        if files:
            return files
    return sorted_files(folder, suffixes)


def nearest_file(timestamp: float, names: list[str], max_dt: float) -> str | None:
    if not names:
        return None
    times = np.asarray([filename_timestamp(name) for name in names], dtype=np.float64)
    index = int(np.searchsorted(times, timestamp))
    candidates = []
    if index < len(names):
        candidates.append(index)
    if index > 0:
        candidates.append(index - 1)
    best = min(candidates, key=lambda i: abs(times[i] - timestamp))
    return names[best] if abs(times[best] - timestamp) <= max_dt else None


def build_alignment(episode_dir: Path, paths: dict[str, str], max_dt: float, allow_missing_images: bool) -> list[dict[str, str | None]]:
    folders = {key: episode_dir / value for key, value in paths.items()}
    files = {
        "joints": synced_files(folders["joints"], SUPPORTED_JSON_EXTS),
        "pose": synced_files(folders["pose"], SUPPORTED_JSON_EXTS),
        "joint_target": synced_files(folders["joint_target"], SUPPORTED_JSON_EXTS),
        "raw_delta": synced_files(folders["raw_delta"], SUPPORTED_JSON_EXTS),
        "gripper": synced_files(folders["gripper"], SUPPORTED_JSON_EXTS),
        "top": synced_files(folders["top"], SUPPORTED_IMAGE_EXTS),
        "wrist": synced_files(folders["wrist"], SUPPORTED_IMAGE_EXTS),
    }

    required = ["joints", "pose", "gripper"]
    if not allow_missing_images:
        required += ["top", "wrist"]
    missing = [key for key in required if not files[key]]
    if missing:
        raise RuntimeError(f"{episode_dir.name}: missing required streams: {missing}")

    synced_lengths = [len(files[key]) for key in required if (folders[key] / "sync.txt").exists()]
    if synced_lengths and len(set(synced_lengths)) == 1:
        count = synced_lengths[0]
        rows = []
        for i in range(count):
            row = {}
            for key, names in files.items():
                row[key] = names[i] if i < len(names) else None
            rows.append(row)
        return rows

    reference_key = "top" if files["top"] else min(required, key=lambda key: len(files[key]))
    rows = []
    for ref_name in files[reference_key]:
        timestamp = filename_timestamp(ref_name)
        row: dict[str, str | None] = {}
        valid = True
        for key, names in files.items():
            if not names:
                row[key] = None
                continue
            matched = nearest_file(timestamp, names, max_dt)
            row[key] = matched
            if key in required and matched is None:
                valid = False
                break
        if valid:
            rows.append(row)
    return rows


def load_json(folder: Path, name: str | None) -> dict[str, Any] | None:
    if not name:
        return None
    with (folder / name).open("r", encoding="utf-8") as f:
        return json.load(f)


def finite_vector(values: Any, size: int, default: float = 0.0) -> np.ndarray:
    if values is None:
        return np.full(size, default, dtype=np.float64)
    array = np.asarray(values, dtype=np.float64).reshape(-1)
    if array.size < size:
        padded = np.full(size, default, dtype=np.float64)
        padded[: array.size] = array
        array = padded
    else:
        array = array[:size]
    if not np.isfinite(array).all():
        array = np.nan_to_num(array, nan=default, posinf=default, neginf=default)
    return array


def parse_joints(data: dict[str, Any] | None) -> np.ndarray:
    if not data:
        return np.full(7, np.nan, dtype=np.float32)
    values = data.get("position", data.get("data"))
    joints = finite_vector(values, 7)
    # ROS JointState positions are radians. Very large values usually mean the
    # upstream source already wrote degrees.
    if np.nanmax(np.abs(joints)) <= math.tau + 0.5:
        joints = np.degrees(joints)
    return joints.astype(np.float32)


def parse_pose7(data: dict[str, Any] | None) -> np.ndarray:
    if not data:
        raise RuntimeError("missing TCP pose")
    if all(key in data for key in ("x", "y", "z", "qw", "qx", "qy", "qz")):
        return np.asarray(
            [data["x"], data["y"], data["z"], data["qw"], data["qx"], data["qy"], data["qz"]],
            dtype=np.float32,
        )
    raw_values = data.get("data")
    if raw_values is not None and np.asarray(raw_values, dtype=np.float64).reshape(-1).size >= 7:
        raw = finite_vector(raw_values, 7)
        return raw[:7].astype(np.float32)
    if all(key in data for key in ("x", "y", "z", "roll", "pitch", "yaw")):
        rotation = Rotation.from_euler("xyz", [data["roll"], data["pitch"], data["yaw"]])
        qx, qy, qz, qw = rotation.as_quat()
        return np.asarray([data["x"], data["y"], data["z"], qw, qx, qy, qz], dtype=np.float32)
    raise RuntimeError(f"unsupported TCP pose JSON keys: {sorted(data)}")


def parse_gripper(data: dict[str, Any] | None, command_topic: bool) -> float:
    if not data:
        return 1.0
    raw = data.get("angle", data.get("data", 0.0))
    if isinstance(raw, list):
        raw = raw[0] if raw else 0.0
    value = float(raw)
    if command_topic:
        # /fd_robot/fd_gripper_single convention: 1=close, 0=open.
        return 0.0 if int(round(value)) != 0 else 1.0
    if value > 1.0:
        return float(np.clip(value / 1000.0, 0.0, 1.0))
    return float(np.clip(value, 0.0, 1.0))


def parse_raw_delta(data: dict[str, Any] | None) -> np.ndarray:
    if not data:
        return np.zeros(6, dtype=np.float32)
    return finite_vector(data.get("data"), 6).astype(np.float32)


def read_image(folder: Path, name: str | None, allow_missing: bool) -> np.ndarray:
    if not name:
        if allow_missing:
            return np.zeros(IMAGE_SHAPE, dtype=np.uint8)
        raise RuntimeError(f"missing image in {folder}")
    image = cv2.imread(str(folder / name), cv2.IMREAD_COLOR)
    if image is None:
        if allow_missing:
            return np.zeros(IMAGE_SHAPE, dtype=np.uint8)
        raise RuntimeError(f"failed to read image: {folder / name}")
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    if image.shape != IMAGE_SHAPE:
        image = cv2.resize(image, (IMAGE_SHAPE[1], IMAGE_SHAPE[0]), interpolation=cv2.INTER_AREA)
    return image


def timestamp_ms(name: str | None) -> float:
    return filename_timestamp(name) * 1000.0 if name else -1.0


def episode_dirs(dataset_dir: Path, selected: list[int] | None) -> list[Path]:
    if selected is not None:
        return [dataset_dir / f"episode{index}" for index in selected]
    episodes = []
    for path in dataset_dir.iterdir():
        if path.is_dir() and path.name.startswith("episode"):
            suffix = path.name.removeprefix("episode")
            if suffix.isdigit():
                episodes.append(path)
    return sorted(episodes, key=lambda p: int(p.name.removeprefix("episode")))


def convert_episode(
    writer: EpisodeWriter,
    episode_dir: Path,
    paths: dict[str, str],
    max_dt: float,
    keep_unsafe_frames: bool,
    allow_missing_images: bool,
    gripper_feedback_topic: bool,
    dry_run: bool,
) -> tuple[int, int]:
    rows = build_alignment(episode_dir, paths, max_dt, allow_missing_images)
    if len(rows) < 2:
        raise RuntimeError(f"{episode_dir.name}: need at least 2 aligned frames, got {len(rows)}")
    folders = {key: episode_dir / value for key, value in paths.items()}
    written = rejected = 0

    parsed = []
    for row in rows:
        joints = parse_joints(load_json(folders["joints"], row["joints"]))
        pose = parse_pose7(load_json(folders["pose"], row["pose"]))
        gripper = parse_gripper(load_json(folders["gripper"], row["gripper"]), not gripper_feedback_topic)
        target = parse_joints(load_json(folders["joint_target"], row["joint_target"])) if row["joint_target"] else None
        raw_delta = parse_raw_delta(load_json(folders["raw_delta"], row["raw_delta"])) if row["raw_delta"] else np.zeros(6, dtype=np.float32)
        parsed.append((row, joints, pose, gripper, target, raw_delta))

    for index in range(len(parsed) - 1):
        row, joints, pose, gripper, _target, _raw_delta = parsed[index]
        next_row, _next_joints, next_pose, next_gripper, next_target, next_raw_delta = parsed[index + 1]
        action = eef_delta_from_poses(pose, next_pose, next_gripper)
        reason = action_limit_reason(action)
        if reason and not keep_unsafe_frames:
            rejected += 1
            continue

        target = (
            next_target.astype(np.float32)
            if next_target is not None
            else np.full(7, np.nan, dtype=np.float32)
        )
        joint_delta = target - joints
        sample_interval_ms = timestamp_ms(next_row["pose"]) - timestamp_ms(row["pose"])
        timing = np.asarray(
            [
                sample_interval_ms,
                0.0,
                0.0,
                0.0 if next_target is not None else -1.0,
                0.0 if next_row["raw_delta"] else -1.0,
                timestamp_ms(row["top"]),
                timestamp_ms(row["wrist"]),
                0.0,
            ],
            dtype=np.float32,
        )
        frame = {
            OBS_STATE: state_from_measurement(joints, gripper, pose),
            ACTION: action.astype(np.float32),
            "observation.images.top": read_image(folders["top"], row["top"], allow_missing_images),
            "observation.images.wrist": read_image(folders["wrist"], row["wrist"], allow_missing_images),
            "debug.tcp_pose_before": pose.astype(np.float32),
            "debug.joints_deg": joints.astype(np.float32),
            "debug.joint_target_from_ik": target,
            "debug.joint_delta_from_ik": joint_delta.astype(np.float32),
            "debug.raw_eef_delta_sum": next_raw_delta.astype(np.float32),
            "debug.timing": timing,
            "debug.ik_status": np.asarray(
                [1.0 if next_row["raw_delta"] else 0.0, 1.0 if next_target is not None else 0.0, 1.0 if next_target is not None else 0.0],
                dtype=np.float32,
            ),
            "task": writer.task,
        }
        if not dry_run:
            writer.add_frame(frame)
        written += 1

    if dry_run:
        return written, rejected
    if written:
        writer.save_episode()
    else:
        writer.discard_episode()
    return written, rejected


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", required=True, help="datatools root containing episode0, episode1, ...")
    parser.add_argument("--episode-index", type=int, nargs="*", help="convert only these episode indices")
    parser.add_argument("--dataset-root", default=str(DATASET_ROOT), help="LeRobot v3 dataset root")
    parser.add_argument("--repo-id", default=DATASET_REPO_ID)
    parser.add_argument("--task", default=TASK)
    parser.add_argument("--max-dt", type=float, default=0.10, help="nearest-neighbor alignment tolerance in seconds")
    parser.add_argument("--keep-unsafe-frames", action="store_true", help="keep transitions beyond EEF action limits")
    parser.add_argument("--allow-missing-images", action="store_true", help="write black top/wrist frames when images are absent")
    parser.add_argument(
        "--gripper-command-topic",
        action="store_true",
        help="treat gripper values as /fd_robot/fd_gripper_single command values instead of opening feedback",
    )
    parser.add_argument("--dry-run", action="store_true", help="parse and count frames without writing a dataset")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    dataset_dir = Path(args.dataset_dir).expanduser().resolve()
    dataset_root = Path(args.dataset_root).expanduser().resolve()
    if not dataset_dir.is_dir():
        raise FileNotFoundError(f"datatools dataset dir not found: {dataset_dir}")

    paths = DEFAULT_PATHS.copy()
    episodes = episode_dirs(dataset_dir, args.episode_index)
    if not episodes:
        raise RuntimeError(f"No episode* directories found under {dataset_dir}")

    writer = None if args.dry_run else EpisodeWriter(dataset_root, args.repo_id, args.task)
    total_written = total_rejected = 0
    try:
        print(f"{PIPELINE_VERSION}: datatools -> LeRobot v3")
        print(f"input={dataset_dir}")
        print(f"output={dataset_root} dry_run={args.dry_run}")
        for episode_dir in episodes:
            if not episode_dir.is_dir():
                print(f"skip missing {episode_dir}")
                continue
            active_writer = writer
            if active_writer is None:
                class DryRunWriter:
                    task = args.task
                active_writer = DryRunWriter()  # type: ignore[assignment]
            written, rejected = convert_episode(
                active_writer,  # type: ignore[arg-type]
                episode_dir,
                paths,
                float(args.max_dt),
                bool(args.keep_unsafe_frames),
                bool(args.allow_missing_images),
                not bool(args.gripper_command_topic),
                bool(args.dry_run),
            )
            total_written += written
            total_rejected += rejected
            print(f"{episode_dir.name}: written={written} rejected={rejected}")
        print(f"done: written={total_written} rejected={total_rejected}")
        return 0
    finally:
        if writer is not None:
            writer.close()


if __name__ == "__main__":
    raise SystemExit(main())
