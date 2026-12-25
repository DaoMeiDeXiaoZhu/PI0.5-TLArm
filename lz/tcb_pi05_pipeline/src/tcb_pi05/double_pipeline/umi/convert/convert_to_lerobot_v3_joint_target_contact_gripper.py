#!/usr/bin/env python3
"""Convert UMI dual-arm HDF5 to absolute joint-target LeRobot v3 data.

This is the joint-space counterpart of
``convert_to_lerobot_v3_eef_quaternion_2.py``.  It deliberately reuses the
same gripper feedback filtering and contact-aware close-tail labels:

* observation.state: current 7 left joints + left opening + 7 right joints
  + right opening;
* action: absolute next-frame 7 left joint targets + contact-aware left
  gripper target + absolute next-frame 7 right joint targets + contact-aware
  right gripper target.

The close-tail is label-only.  It never inserts frames or holds the arm pose.
Input HDF5 files are opened read-only and are never modified.
"""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import sys
from typing import Any


BASE_PATH = Path(__file__).with_name("convert_to_lerobot_v3_eef_quaternion_2.py")
# The historical v2 converter calculates its local LeRobot path relative to
# ``.../src``.  In this checkout the actual source is one directory higher.
# Put that checkout first and provide the pre-2026 class alias before loading
# v2, exactly as the grasp-hold compatibility wrapper does.
LOCAL_LEROBOT_SRC = Path(__file__).resolve().parents[5] / "code" / "lerobot" / "src"
if LOCAL_LEROBOT_SRC.is_dir() and str(LOCAL_LEROBOT_SRC) not in sys.path:
    sys.path.insert(0, str(LOCAL_LEROBOT_SRC))
from lerobot.configs import video as lerobot_video  # noqa: E402

if not hasattr(lerobot_video, "RGBEncoderConfig"):
    lerobot_video.RGBEncoderConfig = lerobot_video.VideoEncoderConfig
SPEC = importlib.util.spec_from_file_location("tcb705_contact_gripper_v2", BASE_PATH)
if SPEC is None or SPEC.loader is None:
    raise RuntimeError(f"failed to load shared close-tail converter: {BASE_PATH}")
v2 = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = v2
SPEC.loader.exec_module(v2)


PIPELINE_VERSION = "tcb705-umi-dual-hdf5-joint-target-state16-contact-gripper-v2"
ROBOT_TYPE = "tcb705_dual_joint"

LEFT_JOINT_NAMES = [f"left_j{index}_rad" for index in range(1, 8)]
RIGHT_JOINT_NAMES = [f"right_j{index}_rad" for index in range(1, 8)]
JOINT_NAMES = LEFT_JOINT_NAMES + RIGHT_JOINT_NAMES
STATE_NAMES = [
    *LEFT_JOINT_NAMES,
    "left_gripper_opening",
    *RIGHT_JOINT_NAMES,
    "right_gripper_opening",
]
ACTION_NAMES = [f"target_{name}" for name in STATE_NAMES]
GRIPPER_ACTION_NAMES = ["left_target_opening", "right_target_opening"]


def features(image_shapes: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """LeRobot features for absolute joint targets, keeping v2 debug fields."""
    return {
        v2.OBS_STATE: {"dtype": "float32", "shape": (16,), "names": STATE_NAMES},
        v2.ACTION: {"dtype": "float32", "shape": (16,), "names": ACTION_NAMES},
        v2.OUTPUT_IMAGE_KEYS["global"]: {
            "dtype": "video", "shape": image_shapes["global"], "names": v2.IMAGE_NAMES,
        },
        v2.OUTPUT_IMAGE_KEYS["left_wrist"]: {
            "dtype": "video", "shape": image_shapes["left_wrist"], "names": v2.IMAGE_NAMES,
        },
        v2.OUTPUT_IMAGE_KEYS["right_wrist"]: {
            "dtype": "video", "shape": image_shapes["right_wrist"], "names": v2.IMAGE_NAMES,
        },
        "debug.joints_rad": {"dtype": "float32", "shape": (14,), "names": JOINT_NAMES},
        "debug.next_joints_rad": {"dtype": "float32", "shape": (14,), "names": JOINT_NAMES},
        "debug.joint_delta_rad": {"dtype": "float32", "shape": (14,), "names": JOINT_NAMES},
        "debug.eef_pose_rpy": {"dtype": "float32", "shape": (12,), "names": v2.EEF_RPY_NAMES},
        "debug.next_eef_pose_rpy": {"dtype": "float32", "shape": (12,), "names": v2.EEF_RPY_NAMES},
        "debug.eef_quat_wxyz": {"dtype": "float32", "shape": (8,), "names": v2.EEF_QUAT_NAMES},
        "debug.next_eef_quat_wxyz": {"dtype": "float32", "shape": (8,), "names": v2.EEF_QUAT_NAMES},
        "debug.gripper_raw": {"dtype": "float32", "shape": (2,), "names": v2.GRIPPER_NAMES},
        "debug.next_gripper_raw": {"dtype": "float32", "shape": (2,), "names": v2.GRIPPER_NAMES},
        "debug.gripper_smooth_raw": {"dtype": "float32", "shape": (2,), "names": v2.GRIPPER_NAMES},
        "debug.next_gripper_smooth_raw": {"dtype": "float32", "shape": (2,), "names": v2.GRIPPER_NAMES},
        "debug.gripper_action_target": {
            "dtype": "float32", "shape": (2,), "names": GRIPPER_ACTION_NAMES,
        },
        "debug.timing": {"dtype": "float32", "shape": (3,), "names": v2.TIMING_NAMES},
    }


def joint_state_series(joint_data: Any, gripper_opening: Any) -> Any:
    """Build state16 in the native SDK joint order, with normalized opening."""
    return v2.np.concatenate(
        [
            joint_data[:, 0:7],
            gripper_opening[:, 0:1],
            joint_data[:, 8:15],
            gripper_opening[:, 1:2],
        ],
        axis=1,
    ).astype(v2.np.float32)


class EpisodeWriterCompat:
    """Current-LeRobot writer API, with the joint state/action contract gate."""

    def __init__(
        self,
        root: Path,
        repo_id: str,
        image_shapes: dict[str, Any],
        image_writer_processes: int,
        image_writer_threads: int,
        camera_encoder: Any,
    ) -> None:
        info_path = root / "meta" / "info.json"
        if not root.exists() or not info_path.exists():
            if root.exists() and any(root.iterdir()):
                raise RuntimeError(
                    f"Existing dataset root is not a valid LeRobot dataset: {root}; "
                    f"missing {info_path}. Use a new --dataset-root."
                )
            if root.exists():
                v2.shutil.rmtree(root)
            self.dataset = v2.LeRobotDataset.create(
                repo_id=repo_id,
                fps=v2.FPS,
                root=root,
                robot_type=ROBOT_TYPE,
                features=features(image_shapes),
                use_videos=True,
                image_writer_processes=image_writer_processes,
                image_writer_threads=image_writer_threads,
                camera_encoder=camera_encoder,
            )
        else:
            self.dataset = v2.LeRobotDataset.resume(
                repo_id=repo_id,
                root=root,
                image_writer_processes=image_writer_processes,
                image_writer_threads=image_writer_threads,
                camera_encoder=camera_encoder,
            )
            if int(self.dataset.meta.fps) != v2.FPS:
                raise RuntimeError(f"Existing dataset fps={self.dataset.meta.fps}, expected {v2.FPS}")
            existing = self.dataset.meta.features
            for key, expected in ((v2.OBS_STATE, STATE_NAMES), (v2.ACTION, ACTION_NAMES)):
                if tuple(existing[key]["shape"]) != (16,) or list(existing[key]["names"]) != expected:
                    raise RuntimeError(f"Existing dataset {key} is not this joint-target state16 contract: {root}")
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


def convert_hdf5_episode(
    writer: Any,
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
    image_shapes: dict[str, Any],
    crops: dict[str, Any],
    dry_run: bool,
) -> dict[str, int]:
    with v2.h5py.File(hdf5_path, "r") as h5:
        if v2.JOINT_KEY not in h5 or v2.EEF_KEY not in h5:
            raise RuntimeError(f"{hdf5_path}: required HDF5 datasets are 'joint' and 'eef_pose'")
        joint_data = v2.np.asarray(h5[v2.JOINT_KEY][:], dtype=v2.np.float32)
        eef_data = v2.np.asarray(h5[v2.EEF_KEY][:], dtype=v2.np.float32)
        if joint_data.ndim != 2 or joint_data.shape[1] < 16:
            raise RuntimeError(f"{hdf5_path}: expected joint shape [N, >=16], got {joint_data.shape}")
        if eef_data.ndim != 2 or eef_data.shape[1] < 14:
            raise RuntimeError(f"{hdf5_path}: expected eef_pose shape [N, >=14], got {eef_data.shape}")
        video_reader = v2.HDF5VideoReader(
            h5, allow_missing_images, min(len(joint_data), len(eef_data)), image_shapes, crops
        )
        task = v2.read_task(h5, task_fallback, task_override)

    frame_count = min(len(joint_data), len(eef_data), video_reader.frame_count)
    if frame_count < 2:
        video_reader.close()
        raise RuntimeError(f"{hdf5_path}: need at least 2 aligned frames, got {frame_count}")

    raw_gripper = v2.np.stack(
        [joint_data[:frame_count, 7], joint_data[:frame_count, 15]], axis=1
    ).astype(v2.np.float32)
    smooth_gripper = v2.np.stack(
        [
            v2.smooth_gripper_raw(raw_gripper[:, 0], median_window, max_step_raw, lowpass_alpha),
            v2.smooth_gripper_raw(raw_gripper[:, 1], median_window, max_step_raw, lowpass_alpha),
        ],
        axis=1,
    )
    state_opening = v2.np.stack(
        [
            v2.normalize_gripper_opening(raw_gripper[:, 0], left_closed, left_open),
            v2.normalize_gripper_opening(raw_gripper[:, 1], right_closed, right_open),
        ],
        axis=1,
    )
    detection_opening = v2.np.stack(
        [
            v2.normalize_gripper_opening(smooth_gripper[:, 0], left_closed, left_open),
            v2.normalize_gripper_opening(smooth_gripper[:, 1], right_closed, right_open),
        ],
        axis=1,
    )
    gripper_action = v2.np.stack(
        [
            v2.build_contact_aware_gripper_action(
                state_opening[:, arm], detection_opening=detection_opening[:, arm], **contact_gripper_params
            )
            for arm in range(2)
        ],
        axis=1,
    ).astype(v2.np.float32)
    state_series = joint_state_series(joint_data[:frame_count], state_opening)
    source_joints = v2.np.concatenate(
        [joint_data[:frame_count, 0:7], joint_data[:frame_count, 8:15]], axis=1
    ).astype(v2.np.float32)
    _, rpy_series, quat_series = v2.make_eef_series(eef_data[:frame_count], state_opening)

    written = invalid = 0
    try:
        for index in range(frame_count - 1):
            current_frames = video_reader.read()
            state = state_series[index]
            action = state_series[index + 1].copy()
            # Action is an absolute next joint target; only gripper targets use
            # the v2 contact-aware close-tail instead of next raw feedback.
            action[7] = gripper_action[index + 1, 0]
            action[15] = gripper_action[index + 1, 1]
            if not v2.np.isfinite(state).all() or not v2.np.isfinite(action).all():
                invalid += 1
                continue
            frame = {
                v2.OBS_STATE: state,
                v2.ACTION: action,
                v2.OUTPUT_IMAGE_KEYS["global"]: current_frames["global"],
                v2.OUTPUT_IMAGE_KEYS["left_wrist"]: current_frames["left_wrist"],
                v2.OUTPUT_IMAGE_KEYS["right_wrist"]: current_frames["right_wrist"],
                "debug.joints_rad": source_joints[index],
                "debug.next_joints_rad": source_joints[index + 1],
                "debug.joint_delta_rad": source_joints[index + 1] - source_joints[index],
                "debug.eef_pose_rpy": rpy_series[index],
                "debug.next_eef_pose_rpy": rpy_series[index + 1],
                "debug.eef_quat_wxyz": quat_series[index],
                "debug.next_eef_quat_wxyz": quat_series[index + 1],
                "debug.gripper_raw": raw_gripper[index],
                "debug.next_gripper_raw": raw_gripper[index + 1],
                "debug.gripper_smooth_raw": smooth_gripper[index],
                "debug.next_gripper_smooth_raw": smooth_gripper[index + 1],
                "debug.gripper_action_target": gripper_action[index + 1],
                "debug.timing": v2.np.asarray(
                    [1000.0 / v2.FPS, float(index), float(index + 1)], dtype=v2.np.float32
                ),
                "task": task,
            }
            if not dry_run:
                if writer is None:
                    raise RuntimeError("writer is required when dry_run is false")
                writer.add_frame(frame)
            written += 1
    finally:
        video_reader.close()

    if not dry_run:
        if writer is None:
            raise RuntimeError("writer is required when dry_run is false")
        if written:
            writer.save_episode()
        else:
            writer.discard_episode()
    return {"written": written, "invalid": invalid, "source_frames": frame_count}


def main() -> int:
    parser = v2.build_parser()
    parser.description = __doc__
    parser.set_defaults(
        dataset_root=str(v2.PIPELINE_ROOT / "data" / "lerobot_v3" / "dual_arm_fold_clothes_joint_target_contact_gripper"),
        repo_id="local/tcb705_dual_fold_clothes_joint_target_contact_gripper",
    )
    args = parser.parse_args()
    if args.decode_workers <= 0 or args.image_writer_processes < 0 or args.image_writer_threads <= 0:
        raise ValueError("worker/process/thread counts must be positive, with processes >= 0")
    if not args.hdf5_path and not Path(args.dataset_dir).expanduser().is_dir():
        raise FileNotFoundError(f"dataset dir not found: {args.dataset_dir}")
    paths = v2.hdf5_paths(Path(args.dataset_dir).expanduser().resolve(), args.episode_index, args.hdf5_path)
    if not paths:
        raise RuntimeError(f"No data.hdf5 files found under {args.dataset_dir}")
    if args.num_shards is not None or args.shard_index is not None:
        if args.num_shards is None or args.shard_index is None:
            raise ValueError("--num-shards and --shard-index must be provided together")
        if args.num_shards <= 0 or not (0 <= args.shard_index < args.num_shards):
            raise ValueError("invalid --num-shards/--shard-index")
        total_paths = len(paths)
        paths = paths[args.shard_index :: args.num_shards]
        print(f"shard {args.shard_index}/{args.num_shards}: {len(paths)}/{total_paths} episode(s) selected")
        if not paths:
            return 0

    contact_params = {
        "close_detect_window": int(args.gripper_close_detect_window),
        "close_drop_threshold": float(args.gripper_close_drop_threshold),
        "contact_min_opening": float(args.gripper_contact_min_opening),
        "contact_max_opening": float(args.gripper_contact_max_opening),
        "plateau_confirm_frames": int(args.gripper_plateau_confirm_frames),
        "plateau_range_threshold": float(args.gripper_plateau_range_threshold),
        "release_detect_window": int(args.gripper_release_detect_window),
        "release_rise_threshold": float(args.gripper_release_rise_threshold),
        "close_tail_frames": int(args.gripper_close_tail_frames),
    }
    default_shape = v2.parse_image_shape(args.image_shape)
    image_shapes = {
        "global": v2.parse_image_shape(args.global_image_shape) if args.global_image_shape else default_shape,
        "left_wrist": v2.parse_image_shape(args.left_wrist_image_shape) if args.left_wrist_image_shape else default_shape,
        "right_wrist": v2.parse_image_shape(args.right_wrist_image_shape) if args.right_wrist_image_shape else default_shape,
    }
    crops = {
        "global": v2.parse_crop_box(args.global_crop),
        "left_wrist": v2.parse_crop_box(args.left_wrist_crop),
        "right_wrist": v2.parse_crop_box(args.right_wrist_crop),
    }
    encoder = v2.RGBEncoderConfig(
        vcodec=str(args.video_codec), crf=float(args.video_crf),
        preset=v2.parse_video_preset(args.video_preset), g=int(args.video_gop),
    )
    root = Path(args.dataset_root).expanduser().resolve()
    # EpisodeWriter performs its resume-contract check through these module
    # globals; patch only this child process, never the EEF converter on disk.
    v2.STATE_NAMES, v2.ACTION_NAMES = STATE_NAMES, ACTION_NAMES
    v2.ROBOT_TYPE, v2.PIPELINE_VERSION, v2.features = ROBOT_TYPE, PIPELINE_VERSION, features
    writer = None if args.dry_run else EpisodeWriterCompat(
        root, str(args.repo_id), image_shapes, int(args.image_writer_processes),
        int(args.image_writer_threads), encoder,
    )
    total_written = total_invalid = 0
    try:
        if writer is not None and writer.total_episodes:
            if writer.total_episodes > len(paths):
                raise RuntimeError("existing dataset has more episodes than selected inputs")
            print(f"resume: skipping {writer.total_episodes} completed input episode(s)")
            paths = paths[writer.total_episodes:]
        print(f"{PIPELINE_VERSION}: data.hdf5 -> LeRobot v3 absolute joint targets")
        print("contract: state=current joints16; action=next-frame absolute joints plus contact-aware gripper tail")
        print("input HDF5 files are read-only and are never deleted or modified")
        for hdf5_path in paths:
            result = convert_hdf5_episode(
                writer, hdf5_path, bool(args.allow_missing_images),
                float(args.left_gripper_closed_raw), float(args.left_gripper_open_raw),
                float(args.right_gripper_closed_raw), float(args.right_gripper_open_raw),
                int(args.gripper_median_window), float(args.gripper_max_step_raw),
                float(args.gripper_lowpass_alpha), contact_params, str(args.task),
                None if args.task_override is None else str(args.task_override),
                image_shapes, crops, bool(args.dry_run),
            )
            total_written += result["written"]
            total_invalid += result["invalid"]
            print(f"{hdf5_path}: source_frames={result['source_frames']} written={result['written']} invalid={result['invalid']}")
        if not args.dry_run:
            contract = {
                "pipeline_version": PIPELINE_VERSION,
                "source": "HDF5 joint angles and joint gripper feedback",
                "observation_state": STATE_NAMES,
                "action": ACTION_NAMES,
                "action_semantics": "absolute next-frame joint targets; gripper dims 7/15 use contact-aware continuous close-tail target",
                "contact_aware_gripper_params": contact_params,
                "fps": v2.FPS,
            }
            (root / "meta" / "joint_target_contact_gripper_contract.json").write_text(
                json.dumps(contract, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
            )
        print(f"done: written={total_written} invalid={total_invalid} episodes={len(paths)}")
        return 0
    finally:
        if writer is not None:
            writer.close()


if __name__ == "__main__":
    raise SystemExit(main())
