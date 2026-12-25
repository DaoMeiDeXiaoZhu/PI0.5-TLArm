#!/usr/bin/env python3
"""Audit raw dual-TCB705 HDF5 data and optionally build a non-destructive EEF overlay.

The raw files are always opened read-only.  With ``--output-root`` this writes
two output folders below ``--output-root``:

* ``plus90_original`` contains complete copies of the unchanged original +90
  degree HDF5 files;
* ``minus90_converted_to_plus90`` contains complete copied HDF5 files whose
  ``joint`` and ``eef_pose`` labels are corrected.

The original raw HDF5 root is never written.
"""

from __future__ import annotations

import argparse
import base64
import importlib.util
import json
import math
import os
import shutil
from collections import Counter
from datetime import datetime
from pathlib import Path
from typing import Any

import h5py
import numpy as np
from scipy.spatial.transform import Rotation


RAW_JOINT_RIGHT_J7 = 14
DEFAULT_URDF = Path("/home/ubuntu/lz/spacemouse_ros2/tl_robot_description/urdf/dual_tcb705.urdf")
DEFAULT_KINEMATICS = Path(
    "/home/ubuntu/lz/spacemouse_ros2/tl_kinematics/tl_kinematics/tl_kinematics.py"
)
CAMERA_KEYS = (
    "cameraColor/global_camera",
    "cameraColor/left_wrist_camera",
    "cameraColor/right_wrist_camera",
)
COMPANION_FILENAMES = ("stats.json", "sync_alignment.csv")
PLUS90_DIRNAME = "plus90_original"
MINUS90_DIRNAME = "minus90_converted_to_plus90"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True, help="root containing episode*/data.hdf5")
    parser.add_argument(
        "--hdf5-path", type=Path, nargs="+",
        help="convert/audit only these source data.hdf5 files; each must be below --source-root",
    )
    parser.add_argument("--report", type=Path, required=True, help="new JSON audit report path")
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    parser.add_argument(
        "--fk-stride", type=int, default=1,
        help="validate every Nth frame with FK; 1 means every recorded frame",
    )
    parser.add_argument(
        "--output-root", type=Path,
        help=("new split root; creates plus90_original and minus90_converted_to_plus90. "
              "Omit for audit only. It must not already exist."),
    )
    parser.add_argument(
        "--resume", action="store_true",
        help=("resume an interrupted conversion in --output-root. Existing output HDF5 files "
              "are never overwritten: only structurally complete files are skipped; a partial "
              "or mismatched destination is reported as an error."),
    )
    parser.add_argument(
        "--purge-incomplete-output", action="store_true",
        help=("only with --resume: delete an existing destination data.hdf5 after it fails "
              "the strict completion check, then regenerate it from the unchanged source. "
              "Completed outputs are never deleted."),
    )
    parser.add_argument("--target-right-j7-deg", type=float, default=90.0)
    parser.add_argument(
        "--ik-gate-samples-per-mode", type=int, default=0,
        help="optional per-mode seeded IK checks; 0 disables numerical IK and keeps the deterministic FK solution",
    )
    parser.add_argument("--max-fk-position-mm", type=float, default=2.0)
    parser.add_argument("--max-fk-rotation-deg", type=float, default=2.0)
    parser.add_argument(
        "--strict-raw-eef-fk", action="store_true",
        help="fail if recorded raw eef_pose is not FK-synchronous with same-row joint",
    )
    parser.add_argument(
        "--verify-all-camera-payloads", action="store_true",
        help="base64-decode every embedded MP4 scalar (slow); default checks existence and nonzero storage only",
    )
    return parser.parse_args()


def load_robot_kinematics(urdf: Path, side: str):
    if not DEFAULT_KINEMATICS.is_file():
        raise FileNotFoundError(DEFAULT_KINEMATICS)
    spec = importlib.util.spec_from_file_location("tcb705_hdf5_fk", DEFAULT_KINEMATICS)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot import {DEFAULT_KINEMATICS}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.RobotKinematics(str(urdf), f"{side}_tl_robot_link0", f"{side}_tl_robot_link_end")


def mode_from_j7(j7_rad: float) -> str:
    degrees = math.degrees(float(j7_rad))
    if 45.0 <= degrees <= 135.0:
        return "plus90"
    if -135.0 <= degrees <= -45.0:
        return "minus90"
    return "other"


def angle_error_deg(actual: np.ndarray, expected: np.ndarray) -> float:
    relative = actual.T @ expected
    cosine = np.clip((np.trace(relative) - 1.0) * 0.5, -1.0, 1.0)
    return float(np.degrees(np.arccos(cosine)))


def fk_pose(robot: Any, joints_rad: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    transform = robot.fkine(joints_rad, unit="radians")
    return transform[:3, 3].astype(np.float64), transform[:3, :3].astype(np.float64)


def validate_camera_payload(h5: h5py.File, key: str, decode_payload: bool) -> tuple[bool, int, str]:
    if key not in h5:
        return False, 0, "missing"
    dataset = h5[key]
    size = int(dataset.id.get_storage_size())
    if dataset.shape != () or size <= 0:
        return False, size, "empty_or_not_scalar"
    if not decode_payload:
        return True, size, "nonempty_uninspected"
    data = dataset[()]
    if not isinstance(data, (bytes, bytearray)) or not data:
        return False, size, "empty_or_not_bytes"
    try:
        probe = base64.b64decode(data[:128], validate=False)
    except Exception:
        return False, size, "not_base64"
    return b"ftyp" in probe, size, "mp4_base64" if b"ftyp" in probe else "base64_without_ftyp"


def create_converted_hdf5(
    source: Path,
    output: Path,
    joint: np.ndarray,
    eef: np.ndarray,
    transformed: bool,
) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, output)
    with h5py.File(output, "r+") as output_h5:
        output_h5.attrs["tcb705_conversion_source"] = str(source)
        output_h5.attrs["tcb705_conversion_target_right_j7_deg"] = 90.0
        output_h5.attrs["tcb705_conversion_transformed_minus90"] = bool(transformed)
        del output_h5["joint"]
        del output_h5["eef_pose"]
        output_h5.create_dataset("joint", data=joint, compression="gzip", compression_opts=1, shuffle=True)
        output_h5.create_dataset("eef_pose", data=eef, compression="gzip", compression_opts=1, shuffle=True)


def copy_original_hdf5(source: Path, output: Path) -> None:
    """Place an unchanged +90 HDF5 under the new_data hierarchy as a full copy."""
    output.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, output)


def completed_output_hdf5(
    source: Path,
    output: Path,
    mode: str,
    expected_joint_shape: tuple[int, ...],
    expected_eef_shape: tuple[int, ...],
    target_j7_deg: float,
) -> bool:
    """Return True only for an already-finished destination safe to retain on resume.

    This intentionally does not repair or replace an existing destination. A driver
    crash can leave a truncated file behind; such a file must remain visible as an
    error instead of being silently accepted or overwritten.
    """
    if not output.is_file():
        return False
    try:
        with h5py.File(output, "r") as h5:
            if "joint" not in h5 or "eef_pose" not in h5:
                return False
            if tuple(h5["joint"].shape) != expected_joint_shape:
                return False
            if tuple(h5["eef_pose"].shape) != expected_eef_shape:
                return False
            if mode == "plus90":
                # A +90 output must be a byte-for-byte copy of its source.
                return output.stat().st_size == source.stat().st_size
            if not bool(h5.attrs.get("tcb705_conversion_transformed_minus90", False)):
                return False
            if abs(float(h5.attrs.get("tcb705_conversion_target_right_j7_deg", float("nan"))) - target_j7_deg) > 1e-6:
                return False
            rows = h5["joint"]
            sample_indices = sorted({0, len(rows) // 2, len(rows) - 1})
            sample = np.asarray(rows[sample_indices], dtype=np.float32)
            if not np.isfinite(sample).all():
                return False
            return abs(math.degrees(float(np.median(sample[:, RAW_JOINT_RIGHT_J7]))) - target_j7_deg) <= 8.0
    except (OSError, RuntimeError, ValueError, KeyError):
        return False


def copy_companion_files(source_hdf5: Path, output_hdf5: Path) -> tuple[int, int]:
    """Copy raw capture diagnostics beside each generated HDF5 file."""
    copied = missing = 0
    for filename in COMPANION_FILENAMES:
        source = source_hdf5.parent / filename
        target = output_hdf5.parent / filename
        if source.is_file():
            shutil.copy2(source, target)
            copied += 1
        else:
            missing += 1
    return copied, missing


def canonicalize_right_eef(
    joint: np.ndarray,
    eef: np.ndarray,
    left_robot: Any,
    right_robot: Any,
    target_j7_rad: float,
) -> tuple[np.ndarray, np.ndarray]:
    raw_joint = np.asarray(joint, dtype=np.float32)
    fixed_eef = np.asarray(eef, dtype=np.float32).copy()
    delta = target_j7_rad - float(np.median(raw_joint[: min(30, len(raw_joint)), RAW_JOINT_RIGHT_J7]))
    # A -90 source is rotated exactly by pi.  Refuse arbitrary offsets so that
    # a bad/mixed episode cannot silently become a training label.
    if abs(abs(delta) - math.pi) > math.radians(8.0):
        raise RuntimeError(f"unexpected right-J7 canonicalization delta {math.degrees(delta):.2f} deg")
    # This virtual joint trajectory is the corrected training trajectory and
    # is an exact IK solution for the FK-generated TCP below.
    virtual_joint = raw_joint.copy()
    virtual_joint[:, RAW_JOINT_RIGHT_J7] += np.float32(delta)
    return virtual_joint, recompute_eef_from_joint(virtual_joint, fixed_eef, left_robot, right_robot)


def recompute_eef_from_joint(
    joint: np.ndarray,
    eef_template: np.ndarray,
    left_robot: Any,
    right_robot: Any,
) -> np.ndarray:
    """Use the exact same row's joints for both TCP labels; retain only gripper raw values."""
    fixed_eef = np.asarray(eef_template, dtype=np.float32).copy()
    for index, row in enumerate(np.asarray(joint, dtype=np.float32)):
        left_xyz, left_matrix = fk_pose(left_robot, row[0:7])
        right_xyz, right_matrix = fk_pose(right_robot, row[8:15])
        fixed_eef[index, 0:3] = left_xyz
        fixed_eef[index, 3:6] = Rotation.from_matrix(left_matrix).as_euler("xyz")
        fixed_eef[index, 7:10] = right_xyz
        fixed_eef[index, 10:13] = Rotation.from_matrix(right_matrix).as_euler("xyz")
    return fixed_eef


def seeded_ik_gate(robot: Any, samples: list[tuple[np.ndarray, np.ndarray]], target_j7_deg: float) -> dict[str, float | int]:
    """Check that the canonical FK pose resolves back to the same +90 branch.

    The actual output retains the exact analytical joint solution (rather than
    replacing it with a numerical IK result), but IK is still used as a gate to
    catch a frame/URDF convention mismatch.
    """
    max_position_mm = max_rotation_deg = max_joint_deg = max_j7_error_deg = 0.0
    for seed_rad, target_rpy in samples:
        target = np.eye(4, dtype=np.float64)
        target[:3, 3] = target_rpy[:3]
        target[:3, :3] = Rotation.from_euler("xyz", target_rpy[3:6]).as_matrix()
        solution_deg = robot.ikine(target, np.degrees(seed_rad))
        if solution_deg is None:
            raise RuntimeError("seeded IK failed for a corrected TCP target")
        solution_rad = np.radians(np.asarray(solution_deg, dtype=np.float64))
        xyz, matrix = fk_pose(robot, solution_rad)
        max_position_mm = max(max_position_mm, float(np.linalg.norm(xyz - target_rpy[:3]) * 1000.0))
        max_rotation_deg = max(max_rotation_deg, angle_error_deg(matrix, target[:3, :3]))
        max_joint_deg = max(max_joint_deg, float(np.max(np.abs(np.degrees(solution_rad - seed_rad)))))
        max_j7_error_deg = max(max_j7_error_deg, abs(math.degrees(solution_rad[6]) - target_j7_deg))
    return {
        "samples": len(samples),
        "position_mm_max": max_position_mm,
        "rotation_deg_max": max_rotation_deg,
        "solution_minus_seed_deg_max": max_joint_deg,
        "solution_right_j7_minus_target_deg_max": max_j7_error_deg,
    }


def main() -> int:
    args = parse_args()
    source_root = args.source_root.expanduser().resolve()
    report_path = args.report.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve() if args.output_root else None
    urdf = args.urdf.expanduser().resolve()
    if args.fk_stride < 1:
        raise ValueError("--fk-stride must be >= 1")
    if args.ik_gate_samples_per_mode < 0:
        raise ValueError("--ik-gate-samples-per-mode must be >= 0")
    if not source_root.is_dir():
        raise FileNotFoundError(source_root)
    if not urdf.is_file():
        raise FileNotFoundError(urdf)
    if report_path.exists():
        raise FileExistsError(f"refusing to overwrite report: {report_path}")
    if args.resume and output_root is None:
        raise ValueError("--resume requires --output-root")
    if args.purge_incomplete_output and not args.resume:
        raise ValueError("--purge-incomplete-output requires --resume")
    if output_root is not None and output_root.exists() and any(output_root.iterdir()) and not args.resume:
        raise FileExistsError(f"refusing to write into non-empty output root: {output_root}")

    if args.hdf5_path:
        files = sorted(path.expanduser().resolve() for path in args.hdf5_path)
        for path in files:
            if not path.is_file() or path.name != "data.hdf5":
                raise FileNotFoundError(f"not a data.hdf5 file: {path}")
            try:
                path.relative_to(source_root)
            except ValueError as exc:
                raise ValueError(f"--hdf5-path must be under --source-root: {path}") from exc
    else:
        files = sorted(source_root.rglob("data.hdf5"))
    if not files:
        raise FileNotFoundError(f"no data.hdf5 below {source_root}")
    left_robot = load_robot_kinematics(urdf, "left")
    right_robot = load_robot_kinematics(urdf, "right")
    target_j7_rad = math.radians(args.target_right_j7_deg)

    errors: list[dict[str, str]] = []
    mode_counts: Counter[str] = Counter()
    camera_failures: Counter[str] = Counter()
    invalid_schema = 0
    total_frames = total_fk_rows = transformed_frames = 0
    plus90_original_hdf5_copies = 0
    resumed_hdf5_files = 0
    purged_incomplete_hdf5_files = 0
    companion_files_copied = companion_files_missing = 0
    max_position_mm = {"left": 0.0, "right": 0.0}
    max_rotation_deg = {"left": 0.0, "right": 0.0}
    position_error_samples = {"left": [], "right": []}
    rotation_error_samples = {"left": [], "right": []}
    joint_lower = np.concatenate([left_robot.joint_limits["lower"], right_robot.joint_limits["lower"]])
    joint_upper = np.concatenate([left_robot.joint_limits["upper"], right_robot.joint_limits["upper"]])
    joint_min_deg = np.full(14, np.inf, dtype=np.float64)
    joint_max_deg = np.full(14, -np.inf, dtype=np.float64)
    joint_limit_violation_rows = 0
    joint_step_max_deg = {"left": 0.0, "right": 0.0}
    joint_step_over_5deg = {"left": 0, "right": 0}
    raw_eef_file_outliers: list[dict[str, Any]] = []
    mode_examples: dict[str, list[str]] = {"plus90": [], "minus90": [], "other": []}
    ik_samples: dict[str, list[tuple[np.ndarray, np.ndarray]]] = {"plus90": [], "minus90": []}

    for number, path in enumerate(files, start=1):
        relative = path.relative_to(source_root)
        try:
            with h5py.File(path, "r") as h5:
                if "joint" not in h5 or "eef_pose" not in h5:
                    raise RuntimeError("missing joint or eef_pose")
                joint = np.asarray(h5["joint"][:], dtype=np.float32)
                eef = np.asarray(h5["eef_pose"][:], dtype=np.float32)
                if joint.ndim != 2 or joint.shape[1] < 16 or eef.ndim != 2 or eef.shape[1] < 14:
                    raise RuntimeError(f"bad shapes joint={joint.shape}, eef_pose={eef.shape}")
                if len(joint) != len(eef) or len(joint) < 2:
                    raise RuntimeError(f"unaligned/too-short lengths joint={len(joint)}, eef_pose={len(eef)}")
                if not np.isfinite(joint).all() or not np.isfinite(eef).all():
                    raise RuntimeError("joint or eef_pose contains NaN/inf")
                for key in CAMERA_KEYS:
                    valid, _size, reason = validate_camera_payload(h5, key, args.verify_all_camera_payloads)
                    if not valid:
                        camera_failures[f"{key}:{reason}"] += 1

            initial_j7 = float(np.median(joint[: min(30, len(joint)), RAW_JOINT_RIGHT_J7]))
            mode = mode_from_j7(initial_j7)
            mode_counts[mode] += 1
            if len(mode_examples[mode]) < 8:
                mode_examples[mode].append(f"{relative}:{math.degrees(initial_j7):.2f}")
            if mode == "other":
                raise RuntimeError(f"right J7 start is not near +/-90 deg ({math.degrees(initial_j7):.2f} deg)")

            joint14 = np.concatenate([joint[:, 0:7], joint[:, 8:15]], axis=1).astype(np.float64)
            joint_min_deg = np.minimum(joint_min_deg, np.degrees(np.min(joint14, axis=0)))
            joint_max_deg = np.maximum(joint_max_deg, np.degrees(np.max(joint14, axis=0)))
            joint_limit_violation_rows += int(np.count_nonzero((joint14 < joint_lower) | (joint14 > joint_upper)))
            step_deg = np.abs(np.degrees(np.diff(joint14, axis=0)))
            if len(step_deg):
                for side, segment in (("left", step_deg[:, 0:7]), ("right", step_deg[:, 7:14])):
                    max_per_row = np.max(segment, axis=1)
                    joint_step_max_deg[side] = max(joint_step_max_deg[side], float(np.max(max_per_row)))
                    joint_step_over_5deg[side] += int(np.count_nonzero(max_per_row > 5.0))

            if len(ik_samples[mode]) < args.ik_gate_samples_per_mode:
                if mode == "minus90":
                    corrected_joint, corrected_eef = canonicalize_right_eef(
                        joint, eef, left_robot, right_robot, target_j7_rad
                    )
                    remaining = args.ik_gate_samples_per_mode - len(ik_samples[mode])
                    for index in np.linspace(0, len(joint) - 1, min(remaining, len(joint)), dtype=int):
                        ik_samples[mode].append((corrected_joint[index, 8:15], corrected_eef[index, 7:13]))
                else:
                    remaining = args.ik_gate_samples_per_mode - len(ik_samples[mode])
                    for index in np.linspace(0, len(joint) - 1, min(remaining, len(joint)), dtype=int):
                        ik_samples[mode].append((joint[index, 8:15], eef[index, 7:13]))

            file_max_position_mm = {"left": 0.0, "right": 0.0}
            file_max_rotation_deg = {"left": 0.0, "right": 0.0}
            for frame in range(0, len(joint), args.fk_stride):
                left_xyz, left_rot = fk_pose(left_robot, joint[frame, 0:7])
                right_xyz, right_rot = fk_pose(right_robot, joint[frame, 8:15])
                expected_left = eef[frame, 0:6]
                expected_right = eef[frame, 7:13]
                left_position_mm = float(np.linalg.norm(left_xyz - expected_left[:3]) * 1000.0)
                right_position_mm = float(np.linalg.norm(right_xyz - expected_right[:3]) * 1000.0)
                left_rotation_deg = angle_error_deg(left_rot, Rotation.from_euler("xyz", expected_left[3:6]).as_matrix())
                right_rotation_deg = angle_error_deg(right_rot, Rotation.from_euler("xyz", expected_right[3:6]).as_matrix())
                for side, position_mm, rotation_deg in (
                    ("left", left_position_mm, left_rotation_deg),
                    ("right", right_position_mm, right_rotation_deg),
                ):
                    max_position_mm[side] = max(max_position_mm[side], position_mm)
                    max_rotation_deg[side] = max(max_rotation_deg[side], rotation_deg)
                    file_max_position_mm[side] = max(file_max_position_mm[side], position_mm)
                    file_max_rotation_deg[side] = max(file_max_rotation_deg[side], rotation_deg)
                    position_error_samples[side].append(position_mm)
                    rotation_error_samples[side].append(rotation_deg)
                total_fk_rows += 1
            raw_eef_file_outliers.append({
                "file": str(relative),
                "mode": mode,
                "left_position_mm_max": file_max_position_mm["left"],
                "right_position_mm_max": file_max_position_mm["right"],
                "left_rotation_deg_max": file_max_rotation_deg["left"],
                "right_rotation_deg_max": file_max_rotation_deg["right"],
            })

            if output_root is not None:
                output = (
                    output_root / MINUS90_DIRNAME / relative
                    if mode == "minus90"
                    else output_root / PLUS90_DIRNAME / relative
                )
                already_complete = False
                if output.exists():
                    if not args.resume:
                        raise FileExistsError(f"refusing to overwrite existing output: {output}")
                    if not completed_output_hdf5(
                        path,
                        output,
                        mode,
                        tuple(joint.shape),
                        tuple(eef.shape),
                        args.target_right_j7_deg,
                    ):
                        if not args.purge_incomplete_output:
                            raise RuntimeError(
                                f"existing output is incomplete or mismatched after interruption; "
                                f"refusing to overwrite: {output}"
                            )
                        output.unlink()
                        purged_incomplete_hdf5_files += 1
                    else:
                        resumed_hdf5_files += 1
                        if mode == "minus90":
                            transformed_frames += len(joint)
                        else:
                            plus90_original_hdf5_copies += 1
                        copied, missing = copy_companion_files(path, output)
                        companion_files_copied += copied
                        companion_files_missing += missing
                        already_complete = True
                if not already_complete:
                    if mode == "minus90":
                        fixed_joint, fixed_eef = canonicalize_right_eef(
                            joint, eef, left_robot, right_robot, target_j7_rad
                        )
                        transformed_frames += len(joint)
                        create_converted_hdf5(path, output, fixed_joint, fixed_eef, transformed=True)
                    else:
                        copy_original_hdf5(path, output)
                        plus90_original_hdf5_copies += 1
                    copied, missing = copy_companion_files(path, output)
                    companion_files_copied += copied
                    companion_files_missing += missing
            total_frames += len(joint)
        except Exception as exc:
            invalid_schema += 1
            errors.append({"file": str(relative), "error": str(exc)})
        if number % 25 == 0 or number == len(files):
            print(f"checked {number}/{len(files)} files; frames={total_frames}; errors={len(errors)}", flush=True)

    report = {
        "created_at": datetime.now().astimezone().isoformat(),
        "source_root": str(source_root),
        "source_files": len(files),
        "valid_files": len(files) - invalid_schema,
        "invalid_files": invalid_schema,
        "total_frames": total_frames,
        "fk_stride": args.fk_stride,
        "fk_rows_checked": total_fk_rows,
        "right_j7_mode_counts": dict(mode_counts),
        "right_j7_mode_examples": mode_examples,
        "eef_fk_error": {
            side: {
                "position_mm_max": max_position_mm[side],
                "position_mm_p95": float(np.quantile(position_error_samples[side], 0.95)),
                "rotation_deg_max": max_rotation_deg[side],
                "rotation_deg_p95": float(np.quantile(rotation_error_samples[side], 0.95)),
            }
            for side in ("left", "right")
        },
        "raw_joint": {
            "min_degrees": joint_min_deg.tolist(),
            "max_degrees": joint_max_deg.tolist(),
            "urdf_limit_violation_values": joint_limit_violation_rows,
            "consecutive_step_deg_max": joint_step_max_deg,
            "consecutive_steps_over_5deg": joint_step_over_5deg,
        },
        "raw_eef_fk_outlier_files_top50": sorted(
            raw_eef_file_outliers,
            key=lambda row: max(row["left_position_mm_max"], row["right_position_mm_max"]),
            reverse=True,
        )[:50],
        "camera_payload_failures": dict(camera_failures),
        "seeded_ik_gate": {
            mode: seeded_ik_gate(right_robot, samples, args.target_right_j7_deg)
            for mode, samples in ik_samples.items() if samples
        },
        "errors": errors,
        "canonical_overlay": {
            "output_root": str(output_root) if output_root else None,
            "plus90_original_dirname": PLUS90_DIRNAME,
            "minus90_converted_dirname": MINUS90_DIRNAME,
            "plus90_original_hdf5_copies": plus90_original_hdf5_copies,
            "resumed_hdf5_files": resumed_hdf5_files,
            "purged_incomplete_hdf5_files": purged_incomplete_hdf5_files,
            "companion_files": {
                "filenames": list(COMPANION_FILENAMES),
                "copied": companion_files_copied,
                "missing": companion_files_missing,
            },
            "target_right_j7_degrees": args.target_right_j7_deg,
            "transformed_minus90_frames": transformed_frames,
            "joint_transform": "minus90 episodes add pi to right J7; plus90 episodes are copied unchanged",
            "eef_transform": "all corrected labels are written from the corrected joint trajectory FK; raw eef_pose is not included",
            "camera_transform": "none; every HDF5 is copied in full, including its embedded camera payloads",
        },
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, ensure_ascii=False))

    if errors:
        return 2
    if args.strict_raw_eef_fk and (any(value > args.max_fk_position_mm for value in max_position_mm.values()) or any(
        value > args.max_fk_rotation_deg for value in max_rotation_deg.values()
    )):
        print("FK gate failed: recorded EEF differs from the teleoperation URDF", flush=True)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
