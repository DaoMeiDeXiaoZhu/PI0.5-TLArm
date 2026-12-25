#!/usr/bin/env python3
"""Read-only audit for the TCB705 dual-arm fold-shorts joint-target dataset."""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import math
import subprocess
import xml.etree.ElementTree as ET
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import pandas as pd
import pyarrow.dataset as pads
import pyarrow.parquet as pq


PIPELINE_ROOT = Path(__file__).resolve().parents[4]
BASE_DIR = Path(__file__).resolve().parent
DEFAULT_DATASET_ROOT = (
    PIPELINE_ROOT / "data/lerobot_v3/dual_arm_fold_clothes_joint_target_state16_global_top140"
)
DEFAULT_RAW_ROOT = BASE_DIR / "pika_data"
DEFAULT_URDF = Path("/home/ubuntu/lz/spacemouse_ros2/tl_robot_description/urdf/dual_tcb705.urdf")
DEFAULT_SDK_NODE = Path(
    "/home/ubuntu/lz/spacemouse_ros2/tl_kinematics/tl_kinematics/tl_vr_direct_sdk_teleop_dual.py"
)

JOINT_STATE_INDICES = np.asarray([*range(7), *range(8, 15)], dtype=np.int64)
LEFT_JOINT_SLICE = slice(0, 7)
RIGHT_JOINT_SLICE = slice(7, 14)
LEFT_GRIPPER_INDEX = 7
RIGHT_GRIPPER_INDEX = 15
JOINT_NAMES = [f"left_j{i}" for i in range(1, 8)] + [f"right_j{i}" for i in range(1, 8)]
QUANTILES = (0.01, 0.10, 0.50, 0.90, 0.99)


@dataclass(frozen=True)
class EpisodeSpan:
    episode: int
    start: int
    stop: int


def jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(jsonable(value), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def sha256(path: Path) -> str | None:
    if not path.is_file():
        return None
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def run_capture(args: list[str]) -> str:
    completed = subprocess.run(args, check=False, capture_output=True, text=True)
    output = completed.stdout
    if completed.stderr:
        output += completed.stderr
    return output


def episode_spans(episode_index: np.ndarray) -> list[EpisodeSpan]:
    if episode_index.ndim != 1 or len(episode_index) == 0:
        raise ValueError("episode_index must be a non-empty vector")
    boundaries = np.flatnonzero(np.diff(episode_index) != 0) + 1
    starts = np.r_[0, boundaries]
    stops = np.r_[boundaries, len(episode_index)]
    spans = []
    for start, stop in zip(starts, stops, strict=True):
        spans.append(EpisodeSpan(int(episode_index[start]), int(start), int(stop)))
    return spans


def first_motion_frame(delta: np.ndarray, frame_index: np.ndarray, joint_slice: slice, threshold: float) -> int:
    moving = np.max(np.abs(delta[:, joint_slice]), axis=1) > threshold
    indices = np.flatnonzero(moving)
    return int(frame_index[indices[0]]) if len(indices) else -1


def contiguous_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    changes = np.flatnonzero(np.diff(np.r_[False, mask, False].astype(np.int8)))
    return [(int(start), int(stop)) for start, stop in zip(changes[::2], changes[1::2], strict=True)]


def parse_urdf_limits(path: Path) -> tuple[np.ndarray, np.ndarray]:
    root = ET.parse(path).getroot()
    limits: dict[str, tuple[float, float]] = {}
    for joint in root.findall("joint"):
        name = joint.attrib.get("name", "")
        limit = joint.find("limit")
        if limit is None or "lower" not in limit.attrib or "upper" not in limit.attrib:
            continue
        limits[name] = (float(limit.attrib["lower"]), float(limit.attrib["upper"]))
    ordered = []
    for side in ("left", "right"):
        for index in range(1, 8):
            ordered.append(limits[f"{side}_tl_robot_joint{index}"])
    array = np.asarray(ordered, dtype=np.float64)
    return array[:, 0], array[:, 1]


def parse_sdk_limits(path: Path) -> tuple[np.ndarray, np.ndarray]:
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    single_arm = None
    for node in tree.body:
        if not isinstance(node, ast.Assign):
            continue
        if not any(isinstance(target, ast.Name) and target.id == "JOINT_LIMITS" for target in node.targets):
            continue
        if isinstance(node.value, ast.Call) and node.value.args:
            single_arm = np.asarray(ast.literal_eval(node.value.args[0]), dtype=np.float64)
            break
    if single_arm is None or single_arm.shape != (7, 2):
        raise RuntimeError(f"Could not parse JOINT_LIMITS from {path}")
    both = np.concatenate([single_arm, single_arm], axis=0)
    return np.radians(both[:, 0]), np.radians(both[:, 1])


def feature_stats(array: np.ndarray) -> dict[str, Any]:
    quantile_values = np.quantile(array, QUANTILES, axis=0)
    result: dict[str, Any] = {
        "min": np.min(array, axis=0),
        "max": np.max(array, axis=0),
        "mean": np.mean(array, axis=0),
        "std": np.std(array, axis=0),
        "count": [len(array)],
    }
    for quantile, values in zip(QUANTILES, quantile_values, strict=True):
        result[f"q{int(quantile * 100):02d}"] = values
    return result


def stat_comparison(saved: dict[str, Any], actual: dict[str, Any], array: np.ndarray) -> dict[str, Any]:
    saved_q01 = np.asarray(saved["q01"], dtype=np.float64)
    saved_q99 = np.asarray(saved["q99"], dtype=np.float64)
    actual_q01 = np.asarray(actual["q01"], dtype=np.float64)
    actual_q99 = np.asarray(actual["q99"], dtype=np.float64)
    saved_normalized = 2.0 * (array - saved_q01) / (saved_q99 - saved_q01) - 1.0
    actual_normalized = 2.0 * (array - actual_q01) / (actual_q99 - actual_q01) - 1.0
    return {
        "saved": saved,
        "actual_global": actual,
        "saved_q_abs_error_max": float(
            max(np.max(np.abs(saved_q01 - actual_q01)), np.max(np.abs(saved_q99 - actual_q99)))
        ),
        "saved_normalized_outside_percent": np.mean(np.abs(saved_normalized) > 1.0, axis=0) * 100.0,
        "saved_normalized_min": np.min(saved_normalized, axis=0),
        "saved_normalized_max": np.max(saved_normalized, axis=0),
        "global_normalized_outside_percent": np.mean(np.abs(actual_normalized) > 1.0, axis=0) * 100.0,
        "global_normalized_min": np.min(actual_normalized, axis=0),
        "global_normalized_max": np.max(actual_normalized, axis=0),
    }


def sync_timestamp_ms(sync_path: Path, frame: int) -> float | None:
    if not sync_path.is_file():
        return None
    column = pd.read_csv(sync_path, usecols=["directSdkJoint"])["directSdkJoint"].astype(str)
    if frame < 0 or frame + 1 >= len(column):
        return None
    current = float(Path(column.iloc[frame]).stem)
    nxt = float(Path(column.iloc[frame + 1]).stem)
    return (nxt - current) * 1000.0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--raw-root", type=Path, default=DEFAULT_RAW_ROOT)
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    parser.add_argument("--sdk-node", type=Path, default=DEFAULT_SDK_NODE)
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--motion-threshold-rad", type=float, default=1e-6)
    parser.add_argument("--max-valid-joint-step-deg", type=float, default=5.1)
    parser.add_argument("--sdk-limit-proximity-deg", type=float, default=3.0)
    parser.add_argument("--limit-min-run-frames", type=int, default=15)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    dataset_root = args.dataset_root.expanduser().resolve()
    raw_root = args.raw_root.expanduser().resolve()
    urdf = args.urdf.expanduser().resolve()
    sdk_node = args.sdk_node.expanduser().resolve()
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = (
        args.output_dir.expanduser().resolve()
        if args.output_dir is not None
        else BASE_DIR.parent / "audit_reports" / timestamp
    )
    output_dir.mkdir(parents=True, exist_ok=False)

    required = [dataset_root / "meta/info.json", dataset_root / "meta/stats.json", urdf, sdk_node]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing required files: {missing}")

    table = pads.dataset(dataset_root / "data", format="parquet").to_table(
        columns=[
            "observation.state",
            "action",
            "debug.joints_rad",
            "debug.next_joints_rad",
            "debug.joint_delta_rad",
            "episode_index",
            "frame_index",
        ]
    )
    state = np.asarray(table["observation.state"].to_pylist(), dtype=np.float64)
    action = np.asarray(table["action"].to_pylist(), dtype=np.float64)
    joints = np.asarray(table["debug.joints_rad"].to_pylist(), dtype=np.float64)
    next_joints = np.asarray(table["debug.next_joints_rad"].to_pylist(), dtype=np.float64)
    delta = np.asarray(table["debug.joint_delta_rad"].to_pylist(), dtype=np.float64)
    episode_index = np.asarray(table["episode_index"], dtype=np.int64)
    frame_index = np.asarray(table["frame_index"], dtype=np.int64)
    spans = episode_spans(episode_index)

    raw_paths = sorted(raw_root.rglob("episode*/data.hdf5"), key=lambda path: str(path))
    if len(raw_paths) != len(spans):
        raise RuntimeError(f"Raw/LeRobot episode mismatch: raw={len(raw_paths)} lerobot={len(spans)}")

    urdf_lower, urdf_upper = parse_urdf_limits(urdf)
    sdk_lower, sdk_upper = parse_sdk_limits(sdk_node)
    policy_lower = np.maximum(urdf_lower, sdk_lower)
    policy_upper = np.minimum(urdf_upper, sdk_upper)
    sdk_margin = np.minimum(joints - sdk_lower, sdk_upper - joints)

    episode_rows = []
    jump_rows = []
    limit_rows = []
    left_onsets = []
    right_onsets = []
    either_onsets = []
    first_transition_static = 0
    first30_static = 0
    right_first = left_first = same_first = 0
    step_deg = np.degrees(np.max(np.abs(delta), axis=1))
    jump_mask = step_deg > float(args.max_valid_joint_step_deg)

    eef_parts = []
    eef_episode_parts = []
    for span, raw_path in zip(spans, raw_paths, strict=True):
        local = slice(span.start, span.stop)
        local_delta = delta[local]
        local_frames = frame_index[local]
        left_onset = first_motion_frame(local_delta, local_frames, LEFT_JOINT_SLICE, args.motion_threshold_rad)
        right_onset = first_motion_frame(local_delta, local_frames, RIGHT_JOINT_SLICE, args.motion_threshold_rad)
        valid_onsets = [value for value in (left_onset, right_onset) if value >= 0]
        either_onset = min(valid_onsets) if valid_onsets else -1
        left_onsets.append(left_onset)
        right_onsets.append(right_onset)
        either_onsets.append(either_onset)
        if right_onset >= 0 and (left_onset < 0 or right_onset < left_onset):
            right_first += 1
        elif left_onset >= 0 and (right_onset < 0 or left_onset < right_onset):
            left_first += 1
        else:
            same_first += 1
        local_moving = np.max(np.abs(local_delta), axis=1) > args.motion_threshold_rad
        first_transition_static += int(not bool(local_moving[0]))
        first30_static += int(not np.any(local_moving[local_frames < 30]))

        with h5py.File(raw_path, "r") as h5:
            raw_length = int(h5["joint"].shape[0])
            if "eef_pose" in h5:
                eef = np.asarray(h5["eef_pose"][:], dtype=np.float64)
                eef_parts.append(eef)
                eef_episode_parts.append(np.full(len(eef), span.episode, dtype=np.int64))

        local_jump_indices = np.flatnonzero(jump_mask[local])
        for offset in local_jump_indices:
            absolute = span.start + int(offset)
            joint = int(np.argmax(np.abs(delta[absolute])))
            raw_frame = int(frame_index[absolute])
            dt_ms = sync_timestamp_ms(raw_path.parent / "sync_alignment.csv", raw_frame)
            jump_rows.append(
                {
                    "episode": span.episode,
                    "raw_hdf5": str(raw_path),
                    "frame": raw_frame,
                    "joint": JOINT_NAMES[joint],
                    "delta_deg": float(np.degrees(delta[absolute, joint])),
                    "max_abs_delta_deg": float(step_deg[absolute]),
                    "direct_sdk_dt_ms": dt_ms,
                }
            )

        local_margin = sdk_margin[local]
        for side, joint_index, gripper_index in (
            ("left", 3, LEFT_GRIPPER_INDEX),
            ("right", 10, RIGHT_GRIPPER_INDEX),
        ):
            near = local_margin[:, joint_index] <= math.radians(args.sdk_limit_proximity_deg)
            for run_start, run_stop in contiguous_runs(near):
                if run_stop - run_start < args.limit_min_run_frames:
                    continue
                absolute = np.arange(span.start + run_start, span.start + run_stop)
                limit_rows.append(
                    {
                        "episode": span.episode,
                        "raw_hdf5": str(raw_path),
                        "side": side,
                        "joint": JOINT_NAMES[joint_index],
                        "start_frame": int(frame_index[absolute[0]]),
                        "end_frame": int(frame_index[absolute[-1]]),
                        "frames": int(len(absolute)),
                        "start_fraction": float(run_start / (span.stop - span.start)),
                        "end_fraction": float(run_stop / (span.stop - span.start)),
                        "remaining_frames": int(span.stop - span.start - run_stop),
                        "joint_min_deg": float(np.degrees(np.min(joints[absolute, joint_index]))),
                        "joint_max_deg": float(np.degrees(np.max(joints[absolute, joint_index]))),
                        "left_max_step_deg": float(
                            np.degrees(np.max(np.abs(delta[absolute, LEFT_JOINT_SLICE])))
                        ),
                        "right_max_step_deg": float(
                            np.degrees(np.max(np.abs(delta[absolute, RIGHT_JOINT_SLICE])))
                        ),
                        "gripper_range": float(np.ptp(state[absolute, gripper_index])),
                    }
                )

        episode_rows.append(
            {
                "episode": span.episode,
                "raw_hdf5": str(raw_path),
                "raw_frames": raw_length,
                "lerobot_transitions": span.stop - span.start,
                "left_motion_frame": left_onset,
                "right_motion_frame": right_onset,
                "either_motion_frame": either_onset,
                "leading_static_transitions": max(either_onset, 0),
                "jump_transitions_gt_threshold": int(np.sum(jump_mask[local])),
                "sdk_near_limit_frames": int(
                    np.sum(np.any(local_margin <= math.radians(args.sdk_limit_proximity_deg), axis=1))
                ),
            }
        )

    saved_stats = json.loads((dataset_root / "meta/stats.json").read_text(encoding="utf-8"))
    actual_state_stats = feature_stats(state)
    actual_action_stats = feature_stats(action)
    stats_report = {
        "observation.state": stat_comparison(saved_stats["observation.state"], actual_state_stats, state),
        "action": stat_comparison(saved_stats["action"], actual_action_stats, action),
    }

    same_episode_next = episode_index[:-1] == episode_index[1:]
    action_joint = action[:, JOINT_STATE_INDICES]
    state_joint = state[:, JOINT_STATE_INDICES]
    contract_error = np.abs(action_joint[:-1][same_episode_next] - state_joint[1:][same_episode_next])
    debug_error = np.abs((action_joint - state_joint) - delta)
    next_debug_error = np.abs(action_joint - next_joints)

    eef_report: dict[str, Any] = {}
    if eef_parts:
        eef = np.concatenate(eef_parts, axis=0)
        eef_ep = np.concatenate(eef_episode_parts, axis=0)
        for name, column, threshold in (
            ("left_x", 0, 0.16),
            ("right_x", 7, 0.16),
            ("left_z", 2, 0.1654972777),
            ("right_z", 9, 0.1654972777),
        ):
            values = eef[:, column]
            below = values < threshold
            eef_report[name] = {
                "configured_threshold_m": threshold,
                "min_m": float(np.min(values)),
                "q0001_m": float(np.quantile(values, 0.0001)),
                "q001_m": float(np.quantile(values, 0.001)),
                "q01_m": float(np.quantile(values, 0.01)),
                "frames_below": int(np.sum(below)),
                "episodes_below": int(len(np.unique(eef_ep[below]))) if np.any(below) else 0,
            }

    onset_array = np.asarray([value for value in either_onsets if value >= 0], dtype=np.int64)
    summary = {
        "created_at": datetime.now().astimezone().isoformat(),
        "dataset_root": dataset_root,
        "raw_root": raw_root,
        "total_episodes": len(spans),
        "total_transitions": len(episode_index),
        "first_transition_static_episodes": first_transition_static,
        "first30_static_episodes": first30_static,
        "right_first_episodes": right_first,
        "left_first_episodes": left_first,
        "same_or_no_motion_episodes": same_first,
        "either_motion_frame": {
            "min": int(np.min(onset_array)),
            "median": float(np.median(onset_array)),
            "p90": float(np.quantile(onset_array, 0.90)),
            "max": int(np.max(onset_array)),
        },
        "joint_step": {
            "valid_threshold_deg": args.max_valid_joint_step_deg,
            "gt_threshold": int(np.sum(jump_mask)),
            "gt_8deg": int(np.sum(step_deg > 8.0)),
            "gt_10deg": int(np.sum(step_deg > 10.0)),
            "max_deg": float(np.max(step_deg)),
        },
        "sdk_limit": {
            "proximity_deg": args.sdk_limit_proximity_deg,
            "near_frames": int(
                np.sum(np.any(sdk_margin <= math.radians(args.sdk_limit_proximity_deg), axis=1))
            ),
            "near_episodes": int(
                len(
                    np.unique(
                        episode_index[
                            np.any(sdk_margin <= math.radians(args.sdk_limit_proximity_deg), axis=1)
                        ]
                    )
                )
            ),
            "long_runs": len(limit_rows),
        },
        "contract": {
            "action_vs_next_state_max_abs_error": float(np.max(contract_error)),
            "action_minus_state_vs_debug_delta_max_abs_error": float(np.max(debug_error)),
            "action_vs_debug_next_joints_max_abs_error": float(np.max(next_debug_error)),
        },
        "workspace": eef_report,
        "urdf_lower_rad": urdf_lower,
        "urdf_upper_rad": urdf_upper,
        "sdk_lower_rad": sdk_lower,
        "sdk_upper_rad": sdk_upper,
        "policy_intersection_lower_rad": policy_lower,
        "policy_intersection_upper_rad": policy_upper,
    }

    pd.DataFrame(episode_rows).to_csv(output_dir / "episode_source_and_onset.csv", index=False)
    pd.DataFrame(jump_rows).to_csv(output_dir / "joint_jump_transitions.csv", index=False)
    pd.DataFrame(limit_rows).to_csv(output_dir / "joint_limit_runs.csv", index=False)
    write_json(output_dir / "summary.json", summary)
    write_json(output_dir / "global_numeric_stats_comparison.json", stats_report)

    tracked_files = [
        Path(__file__).resolve(),
        BASE_DIR / "convert_to_lerobot_v3_joint_delta.py",
        BASE_DIR.parent / "train_pi05_lora_dual_arm.sh",
        BASE_DIR.parent / "train_pi05_lora_dual_arm_top140.sh",
        BASE_DIR.parent / "offline_infer_check_dual_arm.py",
        BASE_DIR.parent / "rollout_pi05_joint_target_dual_arm.py",
        BASE_DIR.parent / "infer_pi05_dual_arm_top140.sh",
        PIPELINE_ROOT / "code/lerobot/src/lerobot/datasets/compute_stats.py",
        PIPELINE_ROOT / "code/lerobot/src/lerobot/processor/normalize_processor.py",
        PIPELINE_ROOT / "code/lerobot/src/lerobot/policies/pi05/processor_pi05.py",
        urdf,
        sdk_node,
    ]
    snapshot = {str(path): sha256(path) for path in tracked_files}
    write_json(output_dir / "source_sha256.json", snapshot)
    (output_dir / "umi_targeted_git_diff.txt").write_text(
        run_capture(
            [
                "git",
                "-C",
                str(BASE_DIR),
                "diff",
                "--",
                "convert_to_lerobot_v3_joint_delta.py",
                "README.md",
            ]
        ),
        encoding="utf-8",
    )
    (output_dir / "lerobot_targeted_git_diff.txt").write_text(
        run_capture(
            [
                "git",
                "-C",
                str(PIPELINE_ROOT / "code/lerobot"),
                "diff",
                "--",
                "src/lerobot/datasets/compute_stats.py",
                "src/lerobot/processor/normalize_processor.py",
                "src/lerobot/policies/pi05/processor_pi05.py",
            ]
        ),
        encoding="utf-8",
    )

    markdown = f"""# Dual-arm fold-shorts dataset audit

- Dataset: `{dataset_root}`
- Raw root: `{raw_root}`
- Episodes/transitions: {len(spans)} / {len(episode_index)}
- First transition static: {first_transition_static}/{len(spans)}
- First 30 frames static: {first30_static}/{len(spans)}
- Right/left first: {right_first} / {left_first}
- Either-arm onset median: {np.median(onset_array):.1f} frames
- Joint transitions > {args.max_valid_joint_step_deg:g} deg: {int(np.sum(jump_mask))}
- Joint transitions > 8 deg: {int(np.sum(step_deg > 8.0))}
- Maximum joint transition: {np.max(step_deg):.3f} deg
- Frames within {args.sdk_limit_proximity_deg:g} deg of SDK limit: {summary['sdk_limit']['near_frames']}
- Long SDK-limit runs: {len(limit_rows)}
- Action/next-state maximum error: {summary['contract']['action_vs_next_state_max_abs_error']:.3e}
- Saved-vs-global action q maximum error: {stats_report['action']['saved_q_abs_error_max']:.6f}

The audit is read-only. See the CSV and JSON files in this directory for complete evidence.
"""
    (output_dir / "README.md").write_text(markdown, encoding="utf-8")

    print(f"audit_dir={output_dir}")
    print(json.dumps(jsonable(summary), indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
