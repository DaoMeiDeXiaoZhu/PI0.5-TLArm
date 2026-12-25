#!/usr/bin/env python3
"""Analyze joint-limit direction and bounds for a fixed offline inference slice."""

from __future__ import annotations

import argparse
import ast
import json
import math
from pathlib import Path
from typing import Any
import xml.etree.ElementTree as ET

import numpy as np
import pyarrow.dataset as pads


DEFAULT_URDF = Path("/home/ubuntu/lz/spacemouse_ros2/tl_robot_description/urdf/dual_tcb705.urdf")
DEFAULT_SDK_NODE = Path(
    "/home/ubuntu/lz/spacemouse_ros2/tl_kinematics/tl_kinematics/tl_vr_direct_sdk_teleop_dual.py"
)
JOINT_ACTION_DIMS = np.asarray([*range(7), *range(8, 15)], dtype=np.int64)
CATEGORY_DIM = {
    "left_j4_ge_52deg": 3,
    "right_j4_ge_52deg": 11,
    "left_j7_abs_ge_179deg": 6,
    "right_j7_abs_ge_179deg": 14,
}
JOINT_NAMES = {
    3: "left_j4",
    6: "left_j7",
    11: "right_j4",
    14: "right_j7",
}


def parse_urdf_limits(path: Path) -> tuple[np.ndarray, np.ndarray]:
    root = ET.parse(path).getroot()
    limits: dict[str, tuple[float, float]] = {}
    for joint in root.findall("joint"):
        limit = joint.find("limit")
        if limit is None or "lower" not in limit.attrib or "upper" not in limit.attrib:
            continue
        limits[joint.attrib.get("name", "")] = (
            float(limit.attrib["lower"]),
            float(limit.attrib["upper"]),
        )
    ordered = [
        limits[f"{side}_tl_robot_joint{index}"]
        for side in ("left", "right")
        for index in range(1, 8)
    ]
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


def percentiles(values: list[float]) -> dict[str, float]:
    array = np.asarray(values, dtype=np.float64)
    if not len(array):
        return {"mean": 0.0, "p50": 0.0, "p95": 0.0, "max": 0.0}
    return {
        "mean": float(np.mean(array)),
        "p50": float(np.percentile(array, 50)),
        "p95": float(np.percentile(array, 95)),
        "max": float(np.max(array)),
    }


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def direction(delta: float, boundary_sign: float, threshold: float) -> str:
    toward_boundary = delta * boundary_sign
    if abs(delta) <= threshold:
        return "hold"
    return "approach" if toward_boundary > 0 else "leave"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--indices-file", type=Path, required=True)
    parser.add_argument("--frames-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    parser.add_argument("--sdk-node", type=Path, default=DEFAULT_SDK_NODE)
    parser.add_argument("--direction-threshold-deg", type=float, default=0.05)
    parser.add_argument("--hold-tolerance-deg", type=float, default=1.0)
    parser.add_argument("--limit-tolerance-deg", type=float, default=0.01)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    root = args.dataset_root.expanduser().resolve()
    indices_path = args.indices_file.expanduser().resolve()
    frames_path = args.frames_file.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    urdf = args.urdf.expanduser().resolve()
    sdk_node = args.sdk_node.expanduser().resolve()

    manifest_payload = json.loads(indices_path.read_text(encoding="utf-8"))
    manifest = manifest_payload["indices"]
    inferred = read_jsonl(frames_path)
    manifest_by_index = {int(row["dataset_index"]): row for row in manifest}
    inferred_by_index = {int(row["dataset_index"]): row for row in inferred}
    if set(manifest_by_index) != set(inferred_by_index):
        raise RuntimeError("Manifest and offline inference frame indices do not match")

    table = pads.dataset(root / "data", format="parquet").to_table(
        columns=["index", "observation.state", "action"]
    )
    dataset_indices = np.asarray(table["index"], dtype=np.int64)
    if not np.array_equal(dataset_indices, np.arange(len(dataset_indices))):
        raise RuntimeError("Dataset index is not identical to parquet row position")
    state = np.asarray(table["observation.state"].to_pylist(), dtype=np.float64)
    target = np.asarray(table["action"].to_pylist(), dtype=np.float64)

    urdf_lower, urdf_upper = parse_urdf_limits(urdf)
    sdk_lower, sdk_upper = parse_sdk_limits(sdk_node)
    policy_lower = np.maximum(urdf_lower, sdk_lower)
    policy_upper = np.minimum(urdf_upper, sdk_upper)
    action_lower = np.full(16, -np.inf, dtype=np.float64)
    action_upper = np.full(16, np.inf, dtype=np.float64)
    action_lower[JOINT_ACTION_DIMS] = policy_lower
    action_upper[JOINT_ACTION_DIMS] = policy_upper

    threshold = math.radians(args.direction_threshold_deg)
    hold_tolerance = math.radians(args.hold_tolerance_deg)
    limit_tolerance = math.radians(args.limit_tolerance_deg)
    active_errors_deg: list[float] = []
    direction_totals = {"approach": 0, "leave": 0, "hold": 0}
    direction_matches = {"approach": 0, "leave": 0}
    hold_within_tolerance = 0
    predicted_violations: list[dict[str, Any]] = []
    target_violations: list[dict[str, Any]] = []
    records: list[dict[str, Any]] = []

    for dataset_index in sorted(manifest_by_index):
        manifest_row = manifest_by_index[dataset_index]
        inferred_row = inferred_by_index[dataset_index]
        prediction = np.asarray(inferred_row["predicted_action"], dtype=np.float64)
        current = state[dataset_index]
        expected = target[dataset_index]

        for label, values, violations in (
            ("predicted", prediction, predicted_violations),
            ("target", expected, target_violations),
        ):
            bad = np.flatnonzero(
                (values < action_lower - limit_tolerance) | (values > action_upper + limit_tolerance)
            )
            for dim in bad:
                excess = max(action_lower[dim] - values[dim], values[dim] - action_upper[dim])
                violations.append(
                    {
                        "source": label,
                        "dataset_index": dataset_index,
                        "action_dim": int(dim),
                        "value_deg": float(math.degrees(values[dim])),
                        "lower_deg": float(math.degrees(action_lower[dim])),
                        "upper_deg": float(math.degrees(action_upper[dim])),
                        "excess_deg": float(math.degrees(excess)),
                    }
                )

        for category in manifest_row.get("categories", []):
            dim = CATEGORY_DIM[category]
            boundary_sign = 1.0 if expected[dim] >= 0 else -1.0
            expected_delta = float(expected[dim] - current[dim])
            predicted_delta = float(prediction[dim] - current[dim])
            expected_direction = direction(expected_delta, boundary_sign, threshold)
            predicted_direction = direction(predicted_delta, boundary_sign, threshold)
            direction_totals[expected_direction] += 1
            if expected_direction in direction_matches and predicted_direction == expected_direction:
                direction_matches[expected_direction] += 1
            if expected_direction == "hold" and abs(predicted_delta) <= hold_tolerance:
                hold_within_tolerance += 1
            error_deg = abs(math.degrees(prediction[dim] - expected[dim]))
            active_errors_deg.append(error_deg)
            records.append(
                {
                    "episode": int(manifest_row["episode"]),
                    "frame": int(manifest_row["frame"]),
                    "dataset_index": dataset_index,
                    "category": category,
                    "joint": JOINT_NAMES[dim],
                    "current_deg": float(math.degrees(current[dim])),
                    "target_deg": float(math.degrees(expected[dim])),
                    "predicted_deg": float(math.degrees(prediction[dim])),
                    "target_delta_deg": float(math.degrees(expected_delta)),
                    "predicted_delta_deg": float(math.degrees(predicted_delta)),
                    "target_direction": expected_direction,
                    "predicted_direction": predicted_direction,
                    "abs_error_deg": error_deg,
                }
            )

    non_hold_total = direction_totals["approach"] + direction_totals["leave"]
    non_hold_matches = direction_matches["approach"] + direction_matches["leave"]
    summary = {
        "frames": len(inferred),
        "active_joint_evaluations": len(records),
        "active_joint_abs_error_deg": percentiles(active_errors_deg),
        "target_direction_counts": direction_totals,
        "direction_matches": direction_matches,
        "non_hold_direction_accuracy": non_hold_matches / non_hold_total if non_hold_total else 0.0,
        "hold_within_tolerance": hold_within_tolerance,
        "hold_within_tolerance_accuracy": (
            hold_within_tolerance / direction_totals["hold"] if direction_totals["hold"] else 0.0
        ),
        "direction_threshold_deg": args.direction_threshold_deg,
        "hold_tolerance_deg": args.hold_tolerance_deg,
        "limit_tolerance_deg": args.limit_tolerance_deg,
        "predicted_joint_limit_violation_count": len(predicted_violations),
        "predicted_joint_limit_violation_frames": len(
            {row["dataset_index"] for row in predicted_violations}
        ),
        "target_joint_limit_violation_count": len(target_violations),
        "target_joint_limit_violation_frames": len({row["dataset_index"] for row in target_violations}),
        "policy_lower_deg": np.degrees(policy_lower).tolist(),
        "policy_upper_deg": np.degrees(policy_upper).tolist(),
    }
    payload = {
        "dataset_root": str(root),
        "indices_file": str(indices_path),
        "frames_file": str(frames_path),
        "urdf": str(urdf),
        "sdk_node": str(sdk_node),
        "summary": summary,
        "predicted_joint_limit_violations": predicted_violations,
        "target_joint_limit_violations": target_violations,
        "records": records,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"Report: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
