#!/usr/bin/env python3
"""Measure whether recorded joint and EEF labels agree during static portions.

This is read-only.  It uses the raw HDF5 files and excludes episodes rejected
by the canonical conversion report, so its result describes the actual
candidate training set.  A persistent error while joints are static suggests a
frame/TCP/zero calibration mismatch; an error only during movement suggests
sampling-time misalignment.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
from pathlib import Path

import h5py
import numpy as np
from scipy.spatial.transform import Rotation


KINEMATICS = Path("/home/ubuntu/lz/spacemouse_ros2/tl_kinematics/tl_kinematics/tl_kinematics.py")
URDF = Path("/home/ubuntu/lz/spacemouse_ros2/tl_robot_description/urdf/dual_tcb705.urdf")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--conversion-report", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--urdf", type=Path, default=URDF)
    parser.add_argument(
        "--static-step-deg", type=float, default=0.15,
        help="a frame is static only if both adjacent 14-joint steps are at most this value",
    )
    parser.add_argument(
        "--sample-stride", type=int, default=1,
        help="check every Nth static frame; 1 checks every eligible static frame",
    )
    return parser.parse_args()


def load_kinematics(urdf: Path):
    if not KINEMATICS.is_file() or not urdf.is_file():
        raise FileNotFoundError(f"missing kinematics={KINEMATICS} or urdf={urdf}")
    spec = importlib.util.spec_from_file_location("static_alignment_kinematics", KINEMATICS)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot import kinematics")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return (
        module.RobotKinematics(str(urdf), "left_tl_robot_link0", "left_tl_robot_link_end"),
        module.RobotKinematics(str(urdf), "right_tl_robot_link0", "right_tl_robot_link_end"),
    )


def fk(robot, joints: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    transform = robot.fkine(joints, unit="radians")
    return transform[:3, 3], transform[:3, :3]


def rotation_error_deg(actual: np.ndarray, recorded_rpy: np.ndarray) -> float:
    expected = Rotation.from_euler("xyz", recorded_rpy).as_matrix()
    cosine = float(np.clip((np.trace(actual.T @ expected) - 1.0) / 2.0, -1.0, 1.0))
    return math.degrees(math.acos(cosine))


def summary(values: list[float]) -> dict[str, float | int]:
    array = np.asarray(values, dtype=np.float64)
    if not len(array):
        return {"count": 0, "p50": float("nan"), "p95": float("nan"), "max": float("nan")}
    return {
        "count": int(len(array)),
        "p50": float(np.quantile(array, 0.50)),
        "p95": float(np.quantile(array, 0.95)),
        "max": float(np.max(array)),
    }


def main() -> int:
    args = parse_args()
    if args.static_step_deg <= 0 or args.sample_stride < 1:
        raise ValueError("static-step-deg must be > 0 and sample-stride must be >= 1")
    if args.report.exists():
        raise FileExistsError(f"refusing to overwrite report: {args.report}")

    source_root = args.source_root.resolve()
    conversion = json.loads(args.conversion_report.read_text(encoding="utf-8"))
    excluded = {item["file"] for item in conversion.get("errors", [])}
    files = sorted(source_root.rglob("data.hdf5"))
    left_robot, right_robot = load_kinematics(args.urdf.resolve())
    values = {side: {"position_mm": [], "rotation_deg": []} for side in ("left", "right")}
    per_file = []
    skipped_no_static = skipped_excluded = invalid = 0

    for number, path in enumerate(files, start=1):
        relative = str(path.relative_to(source_root))
        if relative in excluded:
            skipped_excluded += 1
            continue
        try:
            with h5py.File(path, "r") as h5:
                joint = np.asarray(h5["joint"][:], dtype=np.float64)
                eef = np.asarray(h5["eef_pose"][:], dtype=np.float64)
            if joint.ndim != 2 or eef.ndim != 2 or joint.shape[0] != eef.shape[0] or joint.shape[1] < 16 or eef.shape[1] < 14:
                raise RuntimeError("bad joint/eef shapes")
            joint14 = np.concatenate([joint[:, :7], joint[:, 8:15]], axis=1)
            step = np.max(np.abs(np.degrees(np.diff(joint14, axis=0))), axis=1)
            static = np.zeros(len(joint), dtype=bool)
            static[1:-1] = (step[:-1] <= args.static_step_deg) & (step[1:] <= args.static_step_deg)
            indices = np.flatnonzero(static)[::args.sample_stride]
            if not len(indices):
                skipped_no_static += 1
                continue
            file_values = {side: {"position_mm": [], "rotation_deg": []} for side in ("left", "right")}
            for index in indices:
                for side, robot, joint_slice, eef_slice in (
                    ("left", left_robot, joint[index, :7], eef[index, :6]),
                    ("right", right_robot, joint[index, 8:15], eef[index, 7:13]),
                ):
                    xyz, matrix = fk(robot, joint_slice)
                    position_mm = float(np.linalg.norm(xyz - eef_slice[:3]) * 1000.0)
                    rotation_deg = rotation_error_deg(matrix, eef_slice[3:6])
                    values[side]["position_mm"].append(position_mm)
                    values[side]["rotation_deg"].append(rotation_deg)
                    file_values[side]["position_mm"].append(position_mm)
                    file_values[side]["rotation_deg"].append(rotation_deg)
            per_file.append({
                "file": relative,
                "static_frames_checked": int(len(indices)),
                **{
                    f"{side}_position_mm_median": float(np.median(file_values[side]["position_mm"]))
                    for side in ("left", "right")
                },
                **{
                    f"{side}_rotation_deg_median": float(np.median(file_values[side]["rotation_deg"]))
                    for side in ("left", "right")
                },
            })
        except Exception:
            invalid += 1
        if number % 50 == 0 or number == len(files):
            print(f"static checked {number}/{len(files)}; eligible={len(per_file)}; invalid={invalid}", flush=True)

    report = {
        "source_root": str(source_root),
        "conversion_report": str(args.conversion_report.resolve()),
        "static_definition": {
            "both_adjacent_joint_steps_deg_at_most": args.static_step_deg,
            "sample_stride": args.sample_stride,
        },
        "source_files": len(files),
        "excluded_by_conversion": skipped_excluded,
        "files_without_static_frames": skipped_no_static,
        "invalid_files": invalid,
        "eligible_files": len(per_file),
        "static_fk_vs_raw_eef": {
            side: {
                "position_mm": summary(values[side]["position_mm"]),
                "rotation_deg": summary(values[side]["rotation_deg"]),
                "position_over_10mm_frames": int(np.count_nonzero(np.asarray(values[side]["position_mm"]) > 10.0)),
                "rotation_over_2deg_frames": int(np.count_nonzero(np.asarray(values[side]["rotation_deg"]) > 2.0)),
            }
            for side in ("left", "right")
        },
        "persistent_offset_files_top50": sorted(
            per_file,
            key=lambda row: max(
                row["left_position_mm_median"], row["right_position_mm_median"],
                10.0 * row["left_rotation_deg_median"], 10.0 * row["right_rotation_deg_median"],
            ),
            reverse=True,
        )[:50],
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
