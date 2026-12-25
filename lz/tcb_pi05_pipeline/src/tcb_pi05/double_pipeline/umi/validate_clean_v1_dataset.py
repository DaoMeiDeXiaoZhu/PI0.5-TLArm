#!/usr/bin/env python3
"""Run hard quality gates for the dual-arm fold-shorts clean_v1 dataset."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.dataset as pads
import pyarrow.parquet as pq


EXPECTED_TASK = "Fold the shorts"
JOINT_ACTION_INDICES = np.asarray([0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14])


def jsonable(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(item) for item in value]
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, np.generic):
        return value.item()
    return value


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def read_episode_rows(root: Path) -> list[dict[str, Any]]:
    files = sorted((root / "meta/episodes").rglob("*.parquet"))
    return [row for file in files for row in pq.read_table(file).to_pylist()]


def add_check(checks: list[dict[str, Any]], name: str, passed: bool, **details: Any) -> None:
    checks.append({"name": name, "passed": bool(passed), **details})


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--audit-dir", type=Path, required=True)
    parser.add_argument("--max-joint-step-deg", type=float, default=5.1)
    parser.add_argument("--min-segment-transitions", type=int, default=50)
    parser.add_argument("--stats-atol", type=float, default=1e-6)
    parser.add_argument("--contract-atol", type=float, default=1e-6)
    parser.add_argument("--min-limit-retention", type=float, default=0.95)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    root = args.dataset_root.expanduser().resolve()
    audit_dir = args.audit_dir.expanduser().resolve()
    info = json.loads((root / "meta/info.json").read_text(encoding="utf-8"))
    stats = json.loads((root / "meta/stats.json").read_text(encoding="utf-8"))
    provenance = read_jsonl(root / "meta/conversion_provenance.jsonl")
    episodes = read_episode_rows(root)
    table = pads.dataset(root / "data", format="parquet").to_table(
        columns=[
            "episode_index",
            "frame_index",
            "task_index",
            "observation.state",
            "action",
            "debug.joints_rad",
            "debug.next_joints_rad",
            "debug.joint_delta_rad",
        ]
    )
    episode_index = np.asarray(table["episode_index"].to_numpy(), dtype=np.int64)
    frame_index = np.asarray(table["frame_index"].to_numpy(), dtype=np.int64)
    state = np.asarray(table["observation.state"].to_pylist(), dtype=np.float64)
    action = np.asarray(table["action"].to_pylist(), dtype=np.float64)
    joints = np.asarray(table["debug.joints_rad"].to_pylist(), dtype=np.float64)
    next_joints = np.asarray(table["debug.next_joints_rad"].to_pylist(), dtype=np.float64)
    joint_delta = np.asarray(table["debug.joint_delta_rad"].to_pylist(), dtype=np.float64)
    checks: list[dict[str, Any]] = []

    total_rows = len(table)
    episode_lengths = {int(row["episode_index"]): int(row["length"]) for row in episodes}
    add_check(
        checks,
        "metadata_totals_match_parquet",
        int(info["total_frames"]) == total_rows
        and int(info["total_episodes"]) == len(episodes)
        and sum(episode_lengths.values()) == total_rows,
        info_frames=int(info["total_frames"]),
        parquet_rows=total_rows,
        info_episodes=int(info["total_episodes"]),
        episode_metadata_rows=len(episodes),
    )
    counts = dict(zip(*np.unique(episode_index, return_counts=True), strict=True))
    add_check(
        checks,
        "episode_lengths_match",
        counts == episode_lengths,
        min_length=min(counts.values()),
        max_length=max(counts.values()),
    )
    add_check(
        checks,
        "minimum_segment_length",
        min(counts.values()) >= args.min_segment_transitions,
        required=args.min_segment_transitions,
        actual=min(counts.values()),
    )

    tasks = pq.read_table(root / "meta/tasks.parquet").to_pylist()
    task_values = sorted({str(row["task"]) for row in tasks})
    add_check(
        checks,
        "single_exact_task",
        task_values == [EXPECTED_TASK] and int(info["total_tasks"]) == 1,
        tasks=task_values,
    )

    saved = [record for record in provenance if record.get("saved")]
    saved_outputs = sorted(int(record["output_episode"]) for record in saved)
    add_check(
        checks,
        "provenance_covers_outputs",
        saved_outputs == list(range(int(info["total_episodes"])))
        and sum(int(record["transitions"]) for record in saved) == total_rows,
        saved_records=len(saved),
        saved_transitions=sum(int(record["transitions"]) for record in saved),
    )

    max_step_rad = float(np.max(np.abs(joint_delta)))
    threshold_rad = math.radians(args.max_joint_step_deg)
    add_check(
        checks,
        "joint_step_threshold",
        max_step_rad <= threshold_rad + 1e-7,
        max_step_deg=math.degrees(max_step_rad),
        threshold_deg=args.max_joint_step_deg,
    )
    delta_error = float(np.max(np.abs((next_joints - joints) - joint_delta)))
    target_error = float(np.max(np.abs(action[:, JOINT_ACTION_INDICES] - next_joints)))
    add_check(
        checks,
        "debug_action_contract",
        max(delta_error, target_error) <= args.contract_atol,
        delta_max_abs_error=delta_error,
        action_target_max_abs_error=target_error,
    )

    continuation = (episode_index[1:] == episode_index[:-1]) & (frame_index[1:] == frame_index[:-1] + 1)
    action_next_error = float(np.max(np.abs(action[:-1][continuation] - state[1:][continuation])))
    add_check(
        checks,
        "action_equals_next_state_within_segment",
        action_next_error <= args.contract_atol,
        max_abs_error=action_next_error,
    )

    stats_errors: dict[str, float] = {}
    outside_percent: dict[str, list[float]] = {}
    for key, array in (("observation.state", state), ("action", action)):
        expected_q01 = np.quantile(array, 0.01, axis=0)
        expected_q99 = np.quantile(array, 0.99, axis=0)
        actual_q01 = np.asarray(stats[key]["q01"], dtype=np.float64)
        actual_q99 = np.asarray(stats[key]["q99"], dtype=np.float64)
        stats_errors[key] = float(
            max(np.max(np.abs(expected_q01 - actual_q01)), np.max(np.abs(expected_q99 - actual_q99)))
        )
        outside_percent[key] = (
            np.mean((array < actual_q01) | (array > actual_q99), axis=0) * 100.0
        ).tolist()
    add_check(
        checks,
        "true_global_state_action_quantiles",
        max(stats_errors.values()) <= args.stats_atol,
        max_abs_errors=stats_errors,
        outside_percent=outside_percent,
    )

    split = json.loads((root / "meta/split_manifest.json").read_text(encoding="utf-8"))
    train_sources = set(json.loads((root / "meta/train_raw_episode_ids.json").read_text()))
    val_sources = set(json.loads((root / "meta/val_raw_episode_ids.json").read_text()))
    train_outputs = set(json.loads((root / "meta/train_output_episode_ids.json").read_text()))
    val_outputs = set(json.loads((root / "meta/val_output_episode_ids.json").read_text()))
    all_sources = {str(record["source_hdf5"]) for record in saved}
    all_outputs = set(saved_outputs)
    add_check(
        checks,
        "source_grouped_split_complete",
        not (train_sources & val_sources)
        and train_sources | val_sources == all_sources
        and not (train_outputs & val_outputs)
        and train_outputs | val_outputs == all_outputs
        and len(val_sources) == 40,
        train_raw_sources=len(train_sources),
        val_raw_sources=len(val_sources),
        train_output_episodes=len(train_outputs),
        val_output_episodes=len(val_outputs),
        date_val_actual=split["date_val_actual"],
    )
    output_owner = {int(record["output_episode"]): str(record["source_hdf5"]) for record in saved}
    ownership_ok = all(output_owner[index] in train_sources for index in train_outputs) and all(
        output_owner[index] in val_sources for index in val_outputs
    )
    add_check(checks, "split_output_ownership", ownership_ok)

    intervals: dict[str, list[tuple[int, int]]] = defaultdict(list)
    for record in saved:
        intervals[str(Path(record["source_hdf5"]).resolve())].append(
            (int(record["source_start_transition"]), int(record["source_stop_transition_exclusive"]))
        )
    limit_total = limit_retained = 0
    limit_sources: set[str] = set()
    with (audit_dir / "joint_limit_runs.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            source = str(Path(row["raw_hdf5"]).resolve())
            start = int(row["start_frame"])
            stop = int(row["end_frame"]) + 1
            limit_sources.add(source)
            limit_total += stop - start
            for interval_start, interval_stop in intervals.get(source, []):
                limit_retained += max(0, min(stop, interval_stop) - max(start, interval_start))
    retention = limit_retained / limit_total if limit_total else 0.0
    add_check(
        checks,
        "valid_joint_limit_segments_retained",
        retention >= args.min_limit_retention,
        retained_frames=limit_retained,
        audited_frames=limit_total,
        retention=retention,
        retained_limit_sources=len(limit_sources & set(intervals)),
        audited_limit_sources=len(limit_sources),
    )

    report = {
        "created_at": datetime.now().astimezone().isoformat(),
        "dataset_root": str(root),
        "audit_dir": str(audit_dir),
        "passed": all(check["passed"] for check in checks),
        "checks": checks,
    }
    report_path = root / "meta/clean_v1_validation.json"
    report_path.write_text(json.dumps(jsonable(report), indent=2) + "\n", encoding="utf-8")
    for check in checks:
        print(f"[{'PASS' if check['passed'] else 'FAIL'}] {check['name']}")
    print(f"report={report_path}")
    if not report["passed"]:
        print(json.dumps(jsonable(report), indent=2))
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
