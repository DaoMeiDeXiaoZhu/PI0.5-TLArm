#!/usr/bin/env python3
"""Print state/action rows from the current clean-v1 dual-arm dataset."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.dataset as ds


BASE_DIR = Path(__file__).resolve().parent
ROOT_DIR = BASE_DIR.parents[2]
DEFAULT_DATASET_ROOT = (
    ROOT_DIR
    / "data"
    / "lerobot_v3"
    / "dual_arm_fold_shorts_joint_target_state16_top140_clean_v1"
)
STATE_KEY = "observation.state"
ACTION_KEY = "action"
LEFT_GRIPPER_INDEX = 7
RIGHT_GRIPPER_INDEX = 15
JOINT_INDICES = [*range(7), *range(8, 15)]


def load_info(root: Path) -> dict[str, Any]:
    path = root / "meta" / "info.json"
    if not path.is_file():
        raise FileNotFoundError(f"Dataset metadata not found: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def feature_names(info: dict[str, Any], key: str) -> list[str]:
    names = info.get("features", {}).get(key, {}).get("names")
    if not isinstance(names, list) or len(names) != 16:
        raise RuntimeError(f"Expected 16 names for {key}, got {names!r}")
    return [str(name) for name in names]


def vector(value: Any, label: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64).reshape(-1)
    if result.shape != (16,) or not np.isfinite(result).all():
        raise RuntimeError(f"{label} must be a finite 16-vector, got {result.shape}")
    return result


def fmt(value: float, precision: int) -> str:
    return f"{float(value):+.{precision}f}"


def print_vector(title: str, names: list[str], values: np.ndarray, precision: int) -> None:
    print(title)
    for index, (name, value) in enumerate(zip(names, values, strict=True)):
        suffix = ""
        if index in JOINT_INDICES:
            suffix = f"  ({math.degrees(float(value)):+.3f} deg)"
        print(f"  [{index:02d}] {name:<36} {fmt(value, precision)}{suffix}")


def print_row(row: dict[str, Any], info: dict[str, Any], precision: int) -> None:
    state_names = feature_names(info, STATE_KEY)
    action_names = feature_names(info, ACTION_KEY)
    state = vector(row[STATE_KEY], STATE_KEY)
    action = vector(row[ACTION_KEY], ACTION_KEY)

    training_action = action.copy()
    training_action[JOINT_INDICES] -= state[JOINT_INDICES]
    training_names = [
        name.replace("target_", "delta_", 1) if index in JOINT_INDICES else name
        for index, name in enumerate(action_names)
    ]

    print("=" * 88)
    print(
        f"episode={int(row['episode_index'])} frame={int(row['frame_index'])} "
        f"global_index={int(row['index'])} timestamp={float(row['timestamp']):.6f}s"
    )
    print_vector("observation.state (raw dataset state):", state_names, state, precision)
    print_vector("action (raw dataset absolute next-frame target):", action_names, action, precision)
    print_vector(
        "training action (relative joints; grippers remain absolute):",
        training_names,
        training_action,
        precision,
    )

    left_max = np.max(np.abs(training_action[:7]))
    right_max = np.max(np.abs(training_action[8:15]))
    print(
        "summary: "
        f"left_max_joint_delta={math.degrees(float(left_max)):.6f}deg, "
        f"right_max_joint_delta={math.degrees(float(right_max)):.6f}deg, "
        f"state_grippers=({state[LEFT_GRIPPER_INDEX]:.6f}, {state[RIGHT_GRIPPER_INDEX]:.6f}), "
        f"action_grippers=({action[LEFT_GRIPPER_INDEX]:.6f}, {action[RIGHT_GRIPPER_INDEX]:.6f})"
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--frame", type=int, default=0)
    parser.add_argument("--count", type=int, default=1)
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--precision", type=int, default=6)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.episode < 0 or args.frame < 0:
        raise ValueError("--episode and --frame must be non-negative")
    if args.count < 1 or args.stride < 1:
        raise ValueError("--count and --stride must be positive")
    if not 1 <= args.precision <= 12:
        raise ValueError("--precision must be in 1..12")

    root = args.dataset_root.expanduser().resolve()
    info = load_info(root)
    data_files = sorted((root / "data").glob("chunk-*/file-*.parquet"))
    if not data_files:
        raise FileNotFoundError(f"No dataset parquet files found under: {root / 'data'}")

    requested_frames = [args.frame + offset * args.stride for offset in range(args.count)]
    frame_filter = ds.field("frame_index").isin(requested_frames)
    table = ds.dataset(data_files, format="parquet").to_table(
        columns=["episode_index", "frame_index", "index", "timestamp", STATE_KEY, ACTION_KEY],
        filter=(ds.field("episode_index") == args.episode) & frame_filter,
    )
    rows = sorted(table.to_pylist(), key=lambda row: int(row["frame_index"]))
    found = {int(row["frame_index"]) for row in rows}
    missing = [frame for frame in requested_frames if frame not in found]
    if missing:
        raise RuntimeError(
            f"Episode {args.episode} does not contain requested frame(s): {missing}; "
            f"found={sorted(found)}"
        )

    print(f"dataset_root={root}")
    print(f"dataset_fps={info.get('fps')} requested_frames={requested_frames}")
    print(
        "contract: raw action is the next-frame absolute joint target; during corrected-relative "
        "training, joint dimensions use action-state and gripper dimensions stay absolute."
    )
    for row in rows:
        print_row(row, info, args.precision)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
