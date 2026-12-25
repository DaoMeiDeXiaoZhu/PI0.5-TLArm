#!/usr/bin/env python3
"""Analyze multi-step joint-limit behavior from saved offline action chunks."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from analyze_joint_limit_gate import CATEGORY_DIM, parse_sdk_limits, parse_urdf_limits, percentiles


DEFAULT_URDF = Path("/home/ubuntu/lz/spacemouse_ros2/tl_robot_description/urdf/dual_tcb705.urdf")
DEFAULT_SDK_NODE = Path(
    "/home/ubuntu/lz/spacemouse_ros2/tl_kinematics/tl_kinematics/tl_vr_direct_sdk_teleop_dual.py"
)
JOINT_ACTION_DIMS = np.asarray([*range(7), *range(8, 15)], dtype=np.int64)


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def direction(delta: float, boundary_sign: float, threshold: float) -> str:
    if abs(delta) <= threshold:
        return "hold"
    return "approach" if delta * boundary_sign > 0 else "leave"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames-file", type=Path, required=True)
    parser.add_argument("--indices-file", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--horizons", type=int, nargs="+", default=[1, 5, 50])
    parser.add_argument("--urdf", type=Path, default=DEFAULT_URDF)
    parser.add_argument("--sdk-node", type=Path, default=DEFAULT_SDK_NODE)
    parser.add_argument("--direction-threshold-deg", type=float, default=0.05)
    parser.add_argument("--hold-tolerance-deg", type=float, default=1.0)
    parser.add_argument("--limit-tolerance-deg", type=float, default=0.01)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    frames_path = args.frames_file.expanduser().resolve()
    indices_path = args.indices_file.expanduser().resolve()
    output_path = args.output.expanduser().resolve()
    rows = read_jsonl(frames_path)
    manifest_payload = json.loads(indices_path.read_text(encoding="utf-8"))
    manifest_by_index = {
        int(row["dataset_index"]): row for row in manifest_payload["indices"]
    }
    if {int(row["dataset_index"]) for row in rows} != set(manifest_by_index):
        raise RuntimeError("Manifest and chunk report frame indices do not match")
    required = {"observation_state", "predicted_action_chunk", "target_action_chunk"}
    if any(not required <= set(row) for row in rows):
        raise RuntimeError("Frames report was not produced with --chunk-eval-steps")

    urdf_lower, urdf_upper = parse_urdf_limits(args.urdf.expanduser().resolve())
    sdk_lower, sdk_upper = parse_sdk_limits(args.sdk_node.expanduser().resolve())
    lower14 = np.maximum(urdf_lower, sdk_lower)
    upper14 = np.minimum(urdf_upper, sdk_upper)
    lower = np.full(16, -np.inf, dtype=np.float64)
    upper = np.full(16, np.inf, dtype=np.float64)
    lower[JOINT_ACTION_DIMS] = lower14
    upper[JOINT_ACTION_DIMS] = upper14
    limit_tolerance = math.radians(args.limit_tolerance_deg)
    direction_threshold = math.radians(args.direction_threshold_deg)
    hold_tolerance = math.radians(args.hold_tolerance_deg)

    results: dict[str, Any] = {}
    for horizon in sorted(set(args.horizons)):
        active_errors_deg: list[float] = []
        command_step_deg: list[float] = []
        direction_totals = {"approach": 0, "leave": 0, "hold": 0}
        direction_matches = {"approach": 0, "leave": 0}
        hold_matches = 0
        violating_actions = 0
        violating_sequences = 0
        maximum_excess_deg = 0.0
        valid_actions = 0

        for row in rows:
            current = np.asarray(row["observation_state"], dtype=np.float64)
            predicted = np.asarray(row["predicted_action_chunk"], dtype=np.float64)
            target = np.asarray(row["target_action_chunk"], dtype=np.float64)
            length = min(horizon, len(predicted), len(target))
            if not length:
                continue
            predicted = predicted[:length]
            target = target[:length]
            valid_actions += length

            below = predicted < lower - limit_tolerance
            above = predicted > upper + limit_tolerance
            bad_actions = np.any(below | above, axis=1)
            violating_actions += int(np.count_nonzero(bad_actions))
            violating_sequences += int(np.any(bad_actions))
            finite_lower = np.where(np.isfinite(lower), lower, -np.inf)
            finite_upper = np.where(np.isfinite(upper), upper, np.inf)
            excess = np.maximum(finite_lower - predicted, predicted - finite_upper)
            maximum_excess_deg = max(maximum_excess_deg, math.degrees(float(np.max(excess))))

            previous = np.concatenate([current[None, :], predicted[:-1]], axis=0)
            steps = np.max(np.abs(predicted[:, JOINT_ACTION_DIMS] - previous[:, JOINT_ACTION_DIMS]), axis=1)
            command_step_deg.extend(np.degrees(steps).tolist())

            manifest_row = manifest_by_index[int(row["dataset_index"])]
            for category in manifest_row.get("categories", []):
                dim = CATEGORY_DIM[category]
                expected = float(target[-1, dim])
                actual = float(predicted[-1, dim])
                boundary_sign = 1.0 if expected >= 0 else -1.0
                expected_direction = direction(expected - current[dim], boundary_sign, direction_threshold)
                predicted_direction = direction(actual - current[dim], boundary_sign, direction_threshold)
                direction_totals[expected_direction] += 1
                if expected_direction in direction_matches and predicted_direction == expected_direction:
                    direction_matches[expected_direction] += 1
                if expected_direction == "hold" and abs(actual - current[dim]) <= hold_tolerance:
                    hold_matches += 1
                active_errors_deg.append(abs(math.degrees(actual - expected)))

        moving_total = direction_totals["approach"] + direction_totals["leave"]
        moving_matches = direction_matches["approach"] + direction_matches["leave"]
        step_array = np.asarray(command_step_deg, dtype=np.float64)
        results[str(horizon)] = {
            "valid_actions": valid_actions,
            "active_endpoint_abs_error_deg": percentiles(active_errors_deg),
            "target_endpoint_direction_counts": direction_totals,
            "endpoint_direction_matches": direction_matches,
            "non_hold_endpoint_direction_accuracy": (
                moving_matches / moving_total if moving_total else 0.0
            ),
            "hold_endpoint_within_tolerance_accuracy": (
                hold_matches / direction_totals["hold"] if direction_totals["hold"] else 0.0
            ),
            "command_step_max_joint_deg": percentiles(command_step_deg),
            "command_steps_over_1deg": int(np.count_nonzero(step_array > 1.0)),
            "command_steps_over_2deg": int(np.count_nonzero(step_array > 2.0)),
            "command_steps_over_5deg": int(np.count_nonzero(step_array > 5.0)),
            "command_steps_over_8deg": int(np.count_nonzero(step_array > 8.0)),
            "joint_limit_violating_actions": violating_actions,
            "joint_limit_violating_sequences": violating_sequences,
            "joint_limit_maximum_excess_deg": maximum_excess_deg,
        }

    payload = {
        "frames_file": str(frames_path),
        "indices_file": str(indices_path),
        "horizons": results,
        "direction_threshold_deg": args.direction_threshold_deg,
        "hold_tolerance_deg": args.hold_tolerance_deg,
        "limit_tolerance_deg": args.limit_tolerance_deg,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(payload, indent=2))
    print(f"Report: {output_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
