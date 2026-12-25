#!/usr/bin/env python3
"""Check TCB710 LeRobot v3 joint-target dataset quality."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
from typing import Any


COMBINED_PYTHON = "/home/ubuntu/miniconda3/envs/tl_lerobot/bin/python"
BASE_DIR = Path(__file__).resolve().parent
PIPELINE_ROOT = BASE_DIR.parents[3]
DEFAULT_DATASET_ROOT = PIPELINE_ROOT / "data" / "lerobot_v3" / "single_arm_joint_target_state8_smooth_gripper"


def ensure_runtime() -> None:
    current_python = os.path.realpath(sys.executable)
    target_python = os.path.realpath(COMBINED_PYTHON)
    if current_python == target_python or not os.path.exists(COMBINED_PYTHON):
        return
    env = os.environ.copy()
    env.pop("PYTHONHOME", None)
    os.execvpe(COMBINED_PYTHON, [COMBINED_PYTHON, *sys.argv], env)


ensure_runtime()

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402


def as_matrix(series: pd.Series, width: int | None = None) -> np.ndarray:
    values = [np.asarray(v, dtype=np.float32).reshape(-1) for v in series.to_list()]
    if not values:
        return np.empty((0, width or 0), dtype=np.float32)
    arr = np.vstack(values).astype(np.float32)
    if width is not None and arr.shape[1] != width:
        raise RuntimeError(f"Expected width {width}, got {arr.shape[1]}")
    return arr


def percentiles(values: np.ndarray, qs: tuple[int, ...] = (50, 90, 95, 99, 100)) -> dict[str, float]:
    if values.size == 0:
        return {f"p{q}": 0.0 for q in qs}
    return {f"p{q}": float(np.percentile(values, q)) for q in qs}


def contiguous_ranges(indices: np.ndarray, fps: float) -> list[dict[str, Any]]:
    if len(indices) == 0:
        return []
    ranges = []
    start = prev = int(indices[0])
    for item in indices[1:]:
        idx = int(item)
        if idx <= prev + 1:
            prev = idx
        else:
            ranges.append(
                {
                    "start": start,
                    "end": prev,
                    "start_s": start / fps,
                    "end_s": (prev + 1) / fps,
                }
            )
            start = prev = idx
    ranges.append({"start": start, "end": prev, "start_s": start / fps, "end_s": (prev + 1) / fps})
    return ranges


def format_ranges(ranges: list[dict[str, Any]], limit: int = 8) -> str:
    if not ranges:
        return "none"
    parts = []
    for item in ranges[:limit]:
        start = item["start"]
        end = item["end"]
        if start == end:
            parts.append(f"{start}({item['start_s']:.1f}s)")
        else:
            parts.append(f"{start}-{end}({item['start_s']:.1f}-{item['end_s']:.1f}s)")
    if len(ranges) > limit:
        parts.append(f"... +{len(ranges) - limit} ranges")
    return ", ".join(parts)


def load_dataset(root: Path) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, Any]]:
    info_path = root / "meta" / "info.json"
    if not info_path.exists():
        raise FileNotFoundError(f"Missing {info_path}")
    info = json.loads(info_path.read_text())

    data_files = sorted((root / "data").glob("chunk-*/file-*.parquet"))
    if not data_files:
        raise FileNotFoundError(f"No parquet data files under {root / 'data'}")
    data_df = pd.concat([pd.read_parquet(path) for path in data_files], ignore_index=True)

    episode_files = sorted((root / "meta" / "episodes").glob("chunk-*/file-*.parquet"))
    if not episode_files:
        raise FileNotFoundError(f"No episode parquet files under {root / 'meta' / 'episodes'}")
    episode_df = pd.concat([pd.read_parquet(path) for path in episode_files], ignore_index=True)
    return data_df, episode_df, info


def video_info(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {"path": str(path), "exists": False}
    cmd = [
        "ffprobe",
        "-v",
        "error",
        "-select_streams",
        "v:0",
        "-show_entries",
        "stream=nb_frames,avg_frame_rate,width,height,duration",
        "-of",
        "json",
        str(path),
    ]
    try:
        proc = subprocess.run(cmd, check=True, text=True, capture_output=True)
        streams = json.loads(proc.stdout).get("streams", [])
        stream = streams[0] if streams else {}
        return {
            "path": str(path),
            "exists": True,
            "width": int(stream.get("width", 0) or 0),
            "height": int(stream.get("height", 0) or 0),
            "duration": float(stream.get("duration", 0.0) or 0.0),
            "nb_frames": int(stream.get("nb_frames", 0) or 0),
            "avg_frame_rate": stream.get("avg_frame_rate", ""),
        }
    except Exception as exc:
        return {"path": str(path), "exists": True, "error": str(exc)}


def analyze_dataset(root: Path, joint_threshold: float, gripper_open_jump_threshold: float) -> dict[str, Any]:
    data_df, episode_df, info = load_dataset(root)
    fps = float(info.get("fps", 30))
    state = as_matrix(data_df["observation.state"], 8)
    action = as_matrix(data_df["action"], 8)
    joints = as_matrix(data_df["debug.joints_rad"], 7)
    next_joints = as_matrix(data_df["debug.next_joints_rad"], 7)
    action_target = action[:, :7]
    expected_delta = next_joints - joints
    action_delta = action_target - joints
    raw_abs_delta = np.abs(expected_delta)
    max_raw_delta = np.max(raw_abs_delta, axis=1)
    max_action_delta = np.max(np.abs(action_delta), axis=1)
    unsafe = max_raw_delta > joint_threshold
    action_over_limit = max_action_delta > (joint_threshold + 1.0e-6)

    gripper_raw = np.asarray(data_df["debug.gripper_raw"], dtype=np.float32)
    next_gripper_raw = np.asarray(data_df["debug.next_gripper_raw"], dtype=np.float32)
    gripper_smooth = np.asarray(data_df["debug.gripper_smooth_raw"], dtype=np.float32)
    next_gripper_smooth = np.asarray(data_df["debug.next_gripper_smooth_raw"], dtype=np.float32)
    raw_gripper_delta = np.abs(next_gripper_raw - gripper_raw)
    smooth_gripper_delta = np.abs(next_gripper_smooth - gripper_smooth)

    episode_reports = []
    for _, row in episode_df.sort_values("episode_index").iterrows():
        ep = int(row["episode_index"])
        start = int(row["dataset_from_index"])
        end = int(row["dataset_to_index"])
        ep_slice = slice(start, end)
        ep_unsafe = unsafe[ep_slice]
        ep_max_raw = max_raw_delta[ep_slice]
        ep_raw_g = raw_gripper_delta[ep_slice]
        ep_smooth_g = smooth_gripper_delta[ep_slice]
        bad_idx = np.where(ep_unsafe)[0]
        episode_reports.append(
            {
                "episode_index": ep,
                "length": int(row["length"]),
                "dataset_from_index": start,
                "dataset_to_index": end,
                "unsafe_count": int(ep_unsafe.sum()),
                "unsafe_ratio": float(ep_unsafe.mean() if len(ep_unsafe) else 0.0),
                "joint_delta_p99": float(np.percentile(ep_max_raw, 99)) if len(ep_max_raw) else 0.0,
                "joint_delta_max": float(np.max(ep_max_raw)) if len(ep_max_raw) else 0.0,
                "unsafe_ranges": contiguous_ranges(bad_idx, fps),
                "gripper_raw_delta_p99": float(np.percentile(ep_raw_g, 99)) if len(ep_raw_g) else 0.0,
                "gripper_raw_delta_max": float(np.max(ep_raw_g)) if len(ep_raw_g) else 0.0,
                "gripper_smooth_delta_p99": float(np.percentile(ep_smooth_g, 99)) if len(ep_smooth_g) else 0.0,
                "gripper_smooth_delta_max": float(np.max(ep_smooth_g)) if len(ep_smooth_g) else 0.0,
            }
        )

    video_reports = {}
    for key in ("observation.images.top", "observation.images.wrist"):
        video_files = sorted((root / "videos" / key).glob("chunk-*/file-*.mp4"))
        infos = [video_info(path) for path in video_files]
        video_reports[key] = {
            "files": infos,
            "total_frames": int(sum(item.get("nb_frames", 0) for item in infos)),
        }

    report = {
        "dataset_root": str(root),
        "fps": fps,
        "total_episodes": int(info.get("total_episodes", len(episode_df))),
        "total_frames": int(len(data_df)),
        "meta_total_frames": int(info.get("total_frames", -1)),
        "features": list(info.get("features", {}).keys()),
        "joint_threshold": float(joint_threshold),
        "unsafe_count": int(unsafe.sum()),
        "unsafe_ratio": float(unsafe.mean() if len(unsafe) else 0.0),
        "action_over_limit_count": int(action_over_limit.sum()),
        "joint_raw_delta": percentiles(max_raw_delta),
        "joint_target_delta": percentiles(max_action_delta),
        "gripper_raw_delta": percentiles(raw_gripper_delta),
        "gripper_smooth_delta": percentiles(smooth_gripper_delta),
        "state_gripper": percentiles(state[:, 7]),
        "action_gripper": percentiles(action[:, 7]),
        "state_action_joint_target_continuity_max_error": state_action_joint_target_continuity(data_df, state, action),
        "gripper_open_count": int(np.sum(state[:, 7] >= gripper_open_jump_threshold)),
        "gripper_closed_or_holding_count": int(np.sum(state[:, 7] <= 0.45)),
        "state_action_gripper_continuity_max_error": state_action_gripper_continuity(data_df, state, action),
        "episodes": episode_reports,
        "videos": video_reports,
    }
    return report


def state_action_joint_target_continuity(data_df: pd.DataFrame, state: np.ndarray, action: np.ndarray) -> float:
    errors = []
    for _ep, indices in data_df.groupby("episode_index").indices.items():
        idx = np.asarray(indices, dtype=np.int64)
        if len(idx) < 2:
            continue
        current = action[idx[:-1], :7]
        nxt = state[idx[1:], :7]
        errors.append(np.max(np.abs(current - nxt)))
    if not errors:
        return 0.0
    return float(np.max(errors))


def state_action_gripper_continuity(data_df: pd.DataFrame, state: np.ndarray, action: np.ndarray) -> float:
    errors = []
    for ep, indices in data_df.groupby("episode_index").indices.items():
        idx = np.asarray(indices, dtype=np.int64)
        if len(idx) < 2:
            continue
        # action[t, gripper] should match next row's state gripper inside the same episode.
        current = action[idx[:-1], 7]
        nxt = state[idx[1:], 7]
        errors.append(np.max(np.abs(current - nxt)))
    if not errors:
        return 0.0
    return float(np.max(errors))


def print_report(report: dict[str, Any]) -> None:
    print("=== LeRobot v3 Joint-Target Quality ===")
    print(f"dataset: {report['dataset_root']}")
    print(f"fps={report['fps']} episodes={report['total_episodes']} frames={report['total_frames']}")
    print(f"meta_total_frames={report['meta_total_frames']}")
    print(
        f"joint unsafe: {report['unsafe_count']} / {report['total_frames']} "
        f"= {report['unsafe_ratio'] * 100:.2f}% (threshold={report['joint_threshold']:.4f} rad)"
    )
    print(f"action over limit after conversion: {report['action_over_limit_count']}")
    print(f"joint raw delta: {format_percentiles(report['joint_raw_delta'])}")
    print(f"joint target-current delta: {format_percentiles(report['joint_target_delta'])}")
    print(f"gripper raw delta: {format_percentiles(report['gripper_raw_delta'])}")
    print(f"gripper smooth delta: {format_percentiles(report['gripper_smooth_delta'])}")
    print(f"state gripper: {format_percentiles(report['state_gripper'])}")
    print(f"action gripper: {format_percentiles(report['action_gripper'])}")
    print(f"state/action joint target continuity max error: {report['state_action_joint_target_continuity_max_error']:.8f}")
    print(f"state/action gripper continuity max error: {report['state_action_gripper_continuity_max_error']:.8f}")
    print()
    print("episode length unsafe unsafe% joint_p99 joint_max grip_raw_max grip_smooth_max ranges")
    for item in report["episodes"]:
        print(
            f"{item['episode_index']:>7} "
            f"{item['length']:>6} "
            f"{item['unsafe_count']:>6} "
            f"{item['unsafe_ratio'] * 100:>6.2f}% "
            f"{item['joint_delta_p99']:>9.4f} "
            f"{item['joint_delta_max']:>9.4f} "
            f"{item['gripper_raw_delta_max']:>12.2f} "
            f"{item['gripper_smooth_delta_max']:>15.2f} "
            f"{format_ranges(item['unsafe_ranges'])}"
        )
    print()
    for key, video in report["videos"].items():
        print(f"{key}: total_video_frames={video['total_frames']}")
        for item in video["files"]:
            print(
                "  "
                f"{Path(item['path']).name}: exists={item.get('exists')} "
                f"frames={item.get('nb_frames')} "
                f"fps={item.get('avg_frame_rate')} "
                f"size={item.get('width')}x{item.get('height')} "
                f"duration={item.get('duration')}"
            )


def format_percentiles(data: dict[str, float]) -> str:
    return ", ".join(f"{key}={value:.4f}" for key, value in data.items())


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", default=str(DEFAULT_DATASET_ROOT), help="LeRobot v3 dataset root")
    parser.add_argument("--joint-threshold-rad", type=float, default=0.08)
    parser.add_argument("--gripper-open-threshold", type=float, default=0.8)
    parser.add_argument("--json-out", help="Optional path for JSON report")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    root = Path(args.dataset_root).expanduser().resolve()
    report = analyze_dataset(root, float(args.joint_threshold_rad), float(args.gripper_open_threshold))
    print_report(report)
    json_out = Path(args.json_out).expanduser().resolve() if args.json_out else root / "meta" / "joint_target_quality_report.json"
    json_out.parent.mkdir(parents=True, exist_ok=True)
    json_out.write_text(json.dumps(report, indent=2, ensure_ascii=False))
    print(f"\nJSON report saved: {json_out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
