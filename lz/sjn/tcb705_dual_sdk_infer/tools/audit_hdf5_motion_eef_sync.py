#!/usr/bin/env python3
"""List candidate episodes whose raw EEF labels disagree with FK while moving.

Read-only.  Static-frame agreement is checked separately; this report detects
motion-only disagreement, which is normally a timestamp/alignment or dropped
sample issue rather than a fixed TCP calibration offset.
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


def args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--conversion-report", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--urdf", type=Path, default=URDF)
    parser.add_argument("--static-step-deg", type=float, default=0.15)
    parser.add_argument("--position-threshold-mm", type=float, default=20.0)
    parser.add_argument("--rotation-threshold-deg", type=float, default=5.0)
    return parser.parse_args()


def load_robots(urdf: Path):
    spec = importlib.util.spec_from_file_location("motion_sync_kinematics", KINEMATICS)
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot import kinematics")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return (
        module.RobotKinematics(str(urdf), "left_tl_robot_link0", "left_tl_robot_link_end"),
        module.RobotKinematics(str(urdf), "right_tl_robot_link0", "right_tl_robot_link_end"),
    )


def error(robot, joint: np.ndarray, eef: np.ndarray) -> tuple[float, float]:
    transform = robot.fkine(joint, unit="radians")
    position_mm = float(np.linalg.norm(transform[:3, 3] - eef[:3]) * 1000.0)
    expected = Rotation.from_euler("xyz", eef[3:6]).as_matrix()
    cosine = float(np.clip((np.trace(transform[:3, :3].T @ expected) - 1.0) / 2.0, -1.0, 1.0))
    return position_mm, math.degrees(math.acos(cosine))


def main() -> int:
    opts = args()
    if opts.report.exists():
        raise FileExistsError(f"refusing to overwrite report: {opts.report}")
    root = opts.source_root.resolve()
    excluded = {item["file"] for item in json.loads(opts.conversion_report.read_text())["errors"]}
    left_robot, right_robot = load_robots(opts.urdf.resolve())
    candidates = []
    scanned = skipped = 0

    for number, path in enumerate(sorted(root.rglob("data.hdf5")), start=1):
        relative = str(path.relative_to(root))
        if relative in excluded:
            skipped += 1
            continue
        with h5py.File(path, "r") as h5:
            joint = np.asarray(h5["joint"][:], dtype=np.float64)
            eef = np.asarray(h5["eef_pose"][:], dtype=np.float64)
        joint14 = np.concatenate([joint[:, :7], joint[:, 8:15]], axis=1)
        steps = np.zeros(len(joint), dtype=np.float64)
        steps[1:] = np.max(np.abs(np.degrees(np.diff(joint14, axis=0))), axis=1)
        moving = np.flatnonzero(steps > opts.static_step_deg)
        if not len(moving):
            continue
        side_errors = {side: {"pos": [], "rot": []} for side in ("left", "right")}
        for index in moving:
            for side, robot, js, es in (
                ("left", left_robot, joint[index, :7], eef[index, :6]),
                ("right", right_robot, joint[index, 8:15], eef[index, 7:13]),
            ):
                pos, rot = error(robot, js, es)
                side_errors[side]["pos"].append(pos)
                side_errors[side]["rot"].append(rot)
        row = {
            "file": relative,
            "moving_frames_checked": int(len(moving)),
            **{
                f"{side}_{field}_{stat}": float(func(side_errors[side][field]))
                for side in ("left", "right") for field in ("pos", "rot")
                for stat, func in (("p95", lambda x: np.quantile(x, .95)), ("max", np.max))
            },
        }
        if (
            row["left_pos_max"] > opts.position_threshold_mm
            or row["right_pos_max"] > opts.position_threshold_mm
            or row["left_rot_max"] > opts.rotation_threshold_deg
            or row["right_rot_max"] > opts.rotation_threshold_deg
        ):
            candidates.append(row)
        scanned += 1
        if number % 25 == 0:
            print(f"motion checked {number}; candidates={len(candidates)}", flush=True)

    candidates.sort(key=lambda row: max(
        row["left_pos_max"], row["right_pos_max"],
        10.0 * row["left_rot_max"], 10.0 * row["right_rot_max"],
    ), reverse=True)
    report = {
        "source_root": str(root),
        "excluded_by_conversion": skipped,
        "motion_definition_step_deg_gt": opts.static_step_deg,
        "candidate_thresholds": {"position_mm": opts.position_threshold_mm, "rotation_deg": opts.rotation_threshold_deg},
        "scanned_eligible_files": scanned,
        "motion_eef_sync_candidate_count": len(candidates),
        "motion_eef_sync_candidates": candidates,
    }
    opts.report.parent.mkdir(parents=True, exist_ok=True)
    opts.report.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
