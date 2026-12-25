#!/home/ubuntu/miniconda3/envs/tl_lerobot/bin/python
"""Label raw HDF5 trajectories that contain unsafe joint-position jumps.

The source HDF5 files are never changed.  Labels are written to a central CSV
and JSONL manifest; ``--write-sidecars`` additionally places a
``data.hdf5.jump_labels.json`` file beside every source HDF5 trajectory.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import h5py
import numpy as np


DEFAULT_HDF5_ROOT = Path(__file__).resolve().parent / "pika_data"
JOINT_COLUMNS = np.asarray([0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14], dtype=np.int64)
JOINT_NAMES = [
    *(f"left_j{index}" for index in range(1, 8)),
    *(f"right_j{index}" for index in range(1, 8)),
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hdf5-root", type=Path, default=DEFAULT_HDF5_ROOT)
    parser.add_argument("--max-joint-step-deg", type=float, default=5.1)
    parser.add_argument("--csv-output", type=Path, default=None)
    parser.add_argument("--jsonl-output", type=Path, default=None)
    parser.add_argument(
        "--write-sidecars",
        action="store_true",
        help="Write data.hdf5.jump_labels.json next to every source HDF5 file.",
    )
    return parser.parse_args()


def label_trajectory(hdf5_path: Path, max_joint_step_deg: float) -> dict[str, Any]:
    with h5py.File(hdf5_path, "r") as handle:
        if "joint" not in handle:
            return {
                "hdf5_path": str(hdf5_path),
                "trajectory_label": "invalid_missing_joint",
                "frame_count": 0,
                "jump_count": 0,
                "jumps": [],
            }
        values = np.asarray(handle["joint"], dtype=np.float64)

    if values.ndim != 2 or values.shape[1] < 15:
        return {
            "hdf5_path": str(hdf5_path),
            "trajectory_label": "invalid_joint_shape",
            "frame_count": int(values.shape[0]) if values.ndim else 0,
            "jump_count": 0,
            "jumps": [],
            "joint_shape": list(values.shape),
        }

    joints = values[:, JOINT_COLUMNS]
    if not np.isfinite(joints).all():
        return {
            "hdf5_path": str(hdf5_path),
            "trajectory_label": "invalid_nonfinite_joint",
            "frame_count": int(len(joints)),
            "jump_count": 0,
            "jumps": [],
        }

    delta_deg = np.abs(np.diff(joints, axis=0)) * (180.0 / np.pi)
    max_by_transition = np.max(delta_deg, axis=1) if len(delta_deg) else np.empty(0, dtype=np.float64)
    jump_indices = np.flatnonzero(max_by_transition > max_joint_step_deg)
    jumps: list[dict[str, Any]] = []
    for index in jump_indices:
        joint_offset = int(np.argmax(delta_deg[index]))
        jumps.append(
            {
                "transition_index": int(index),
                "from_frame": int(index),
                "to_frame": int(index + 1),
                "joint": JOINT_NAMES[joint_offset],
                "max_abs_joint_step_deg": float(delta_deg[index, joint_offset]),
                "all_joint_abs_step_deg": delta_deg[index].tolist(),
            }
        )
    max_step = float(np.max(max_by_transition)) if len(max_by_transition) else 0.0
    return {
        "schema_version": 1,
        "hdf5_path": str(hdf5_path),
        "joint_dataset": "joint",
        "frame_count": int(len(joints)),
        "joint_columns": JOINT_COLUMNS.tolist(),
        "joint_names": JOINT_NAMES,
        "max_joint_step_deg_threshold": float(max_joint_step_deg),
        "trajectory_label": "contains_joint_jump" if jumps else "continuous_joint_trajectory",
        "jump_count": len(jumps),
        "max_abs_joint_step_deg": max_step,
        "jumps": jumps,
    }


def write_outputs(labels: list[dict[str, Any]], csv_output: Path, jsonl_output: Path) -> None:
    csv_output.parent.mkdir(parents=True, exist_ok=True)
    jsonl_output.parent.mkdir(parents=True, exist_ok=True)
    with csv_output.open("w", newline="", encoding="utf-8") as handle:
        fields = [
            "hdf5_path",
            "trajectory_label",
            "frame_count",
            "jump_count",
            "max_abs_joint_step_deg",
            "jump_transition_indices",
        ]
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        for label in labels:
            writer.writerow(
                {
                    "hdf5_path": label["hdf5_path"],
                    "trajectory_label": label["trajectory_label"],
                    "frame_count": label["frame_count"],
                    "jump_count": label["jump_count"],
                    "max_abs_joint_step_deg": label.get("max_abs_joint_step_deg", ""),
                    "jump_transition_indices": json.dumps(
                        [jump["transition_index"] for jump in label["jumps"]], ensure_ascii=False
                    ),
                }
            )
    with jsonl_output.open("w", encoding="utf-8") as handle:
        for label in labels:
            handle.write(json.dumps(label, ensure_ascii=False) + "\n")


def main() -> int:
    args = parse_args()
    if args.max_joint_step_deg <= 0:
        raise ValueError("--max-joint-step-deg must be positive")
    hdf5_root = args.hdf5_root.expanduser().resolve()
    paths = sorted(hdf5_root.rglob("data.hdf5"))
    if not paths:
        raise FileNotFoundError(f"No data.hdf5 files under {hdf5_root}")
    csv_output = (args.csv_output or hdf5_root / "hdf5_joint_jump_labels.csv").expanduser().resolve()
    jsonl_output = (args.jsonl_output or hdf5_root / "hdf5_joint_jump_labels.jsonl").expanduser().resolve()

    labels = [label_trajectory(path, args.max_joint_step_deg) for path in paths]
    write_outputs(labels, csv_output, jsonl_output)
    if args.write_sidecars:
        for label in labels:
            sidecar = Path(label["hdf5_path"] + ".jump_labels.json")
            sidecar.write_text(json.dumps(label, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    jumped = [label for label in labels if label["trajectory_label"] == "contains_joint_jump"]
    invalid = [label for label in labels if label["trajectory_label"].startswith("invalid_")]
    print(f"HDF5 trajectories: {len(labels)}")
    print(f"contains_joint_jump: {len(jumped)}")
    print(f"invalid: {len(invalid)}")
    print(f"CSV: {csv_output}")
    print(f"JSONL: {jsonl_output}")
    if args.write_sidecars:
        print("Sidecars: <data.hdf5>.jump_labels.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
