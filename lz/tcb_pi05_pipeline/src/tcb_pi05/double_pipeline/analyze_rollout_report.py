#!/usr/bin/env python3
"""Analyze one guarded dual-arm rollout report and emit a strict dry-run gate."""

from __future__ import annotations

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import mean
from typing import Any


JOINT_INDICES = [*range(7), *range(8, 15)]
EXPECTED_CHECKPOINT_SUFFIX = (
    "outputs/lerobot/pi05_tcb705_dual_fold_shorts_clean_v1_relative_corrected_20k_"
    "20260719_130730/checkpoints/020000/pretrained_model"
)
EXPECTED_TASK = "Fold the shorts"
MAX_FIRST_LEFT_BACKWARD_M = 0.005
EXPECTED_TOPICS = {
    "joint_state_topic": "/tlibot_vr_direct_sdk/current_joint_states",
    "left_target_topic": "/left/rollout/joint_position_absolute_raw",
    "right_target_topic": "/right/rollout/joint_position_absolute_raw",
}


def percentile(values: list[float], q: float) -> float | None:
    if not values:
        return None
    ordered = sorted(float(value) for value in values)
    position = (len(ordered) - 1) * q
    lower = math.floor(position)
    upper = math.ceil(position)
    if lower == upper:
        return ordered[lower]
    fraction = position - lower
    return ordered[lower] * (1.0 - fraction) + ordered[upper] * fraction


def numeric_summary(values: list[float]) -> dict[str, float | int | None]:
    return {
        "count": len(values),
        "mean": mean(values) if values else None,
        "p95": percentile(values, 0.95),
        "max": max(values) if values else None,
    }


def load_jsonl(path: Path) -> tuple[list[dict[str, Any]], list[str]]:
    rows: list[dict[str, Any]] = []
    errors: list[str] = []
    if not path.is_file():
        return rows, [f"missing rollout log: {path}"]
    for line_number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"invalid JSON at rollout.jsonl:{line_number}: {exc}")
            continue
        if not isinstance(row, dict):
            errors.append(f"rollout.jsonl:{line_number} is not a JSON object")
            continue
        rows.append(row)
    return rows, errors


def _as_finite_vector(value: Any, length: int) -> list[float] | None:
    if not isinstance(value, list) or len(value) != length:
        return None
    try:
        result = [float(item) for item in value]
    except (TypeError, ValueError):
        return None
    return result if all(math.isfinite(item) for item in result) else None


def _check_config(args: dict[str, Any], checkpoint: str, failures: list[str]) -> None:
    required_values = {
        "task": EXPECTED_TASK,
        "dry_run": True,
        "apply_gripper": False,
        "replan_steps": 1,
        "limit_joint_step": True,
        "warmup_inferences": 1,
        "output_backend": "direct_sdk_replay",
        "enforce_joint_limits": True,
        "stop_on_joint_limit": True,
        "stop_on_workspace_limit": True,
        "workspace_limit_stop_count": 1,
    }
    for key, expected in required_values.items():
        if args.get(key) != expected:
            failures.append(f"config {key}={args.get(key)!r}, expected {expected!r}")
    for key, expected in EXPECTED_TOPICS.items():
        if args.get(key) != expected:
            failures.append(f"config {key}={args.get(key)!r}, expected {expected!r}")
    if not checkpoint.endswith(EXPECTED_CHECKPOINT_SUFFIX):
        failures.append("checkpoint is not the retained corrected-relative 20k checkpoint")
    try:
        if float(args.get("max_joint_step_deg")) > 1.0:
            failures.append("max_joint_step_deg is greater than 1 degree")
        if float(args.get("max_tcp_step_m")) > 0.01:
            failures.append("max_tcp_step_m is greater than 0.01 m")
        if float(args.get("control_hz")) > 5.0:
            failures.append("control_hz is greater than 5 Hz")
    except (TypeError, ValueError):
        failures.append("joint/TCP/control rate limits are missing or non-numeric")


def analyze_report(report_dir: Path) -> dict[str, Any]:
    report_dir = report_dir.expanduser().resolve()
    config_path = report_dir / "run_config.json"
    failures: list[str] = []
    if not config_path.is_file():
        config: dict[str, Any] = {}
        failures.append(f"missing run config: {config_path}")
    else:
        try:
            config = json.loads(config_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError) as exc:
            config = {}
            failures.append(f"invalid run_config.json: {exc}")
    args = config.get("args") if isinstance(config.get("args"), dict) else {}
    checkpoint = str(config.get("checkpoint") or args.get("checkpoint") or "")
    _check_config(args, checkpoint, failures)

    rows, load_errors = load_jsonl(report_dir / "rollout.jsonl")
    failures.extend(load_errors)
    requested_steps = args.get("steps")
    if not isinstance(requested_steps, int) or requested_steps <= 0:
        failures.append("config steps is missing or invalid")
    elif len(rows) != requested_steps:
        failures.append(f"rollout contains {len(rows)} rows, expected {requested_steps}")
    if not rows:
        failures.append("rollout contains no action rows")

    rejected_rows = [row for row in rows if bool(row.get("rejected"))]
    if rejected_rows:
        failures.append(f"{len(rejected_rows)} action row(s) were rejected")
    stop_rows = [row for row in rows if row.get("stop_reason")]
    if stop_rows:
        failures.append(f"{len(stop_rows)} action row(s) requested an immediate stop")

    reject_reasons = Counter(str(row.get("reject_reason")) for row in rows if row.get("reject_reason"))
    stop_reasons = Counter(str(row.get("stop_reason")) for row in rows if row.get("stop_reason"))
    workspace_limited = Counter()
    joint_limit_violations = 0
    joint_delta_by_side: dict[str, list[float]] = {"left": [], "right": []}
    guarded_joint_delta_by_side: dict[str, list[float]] = {"left": [], "right": []}
    tcp_step_by_side: dict[str, list[float]] = {"left": [], "right": []}
    state_ages: list[float] = []
    image_ages: dict[str, list[float]] = {"global": [], "left_wrist": [], "right_wrist": []}
    decision_latencies_sec: list[float] = []
    decision_state_ages: list[float] = []
    decision_image_ages: dict[str, list[float]] = {"global": [], "left_wrist": [], "right_wrist": []}
    missing_tcp_rows = 0
    malformed_action_rows = 0
    joint_step_limited_rows = 0

    for row in rows:
        try:
            decision_latency_sec = float(row.get("decision_latency_ms")) / 1000.0
        except (TypeError, ValueError):
            decision_latency_sec = math.nan
        if math.isfinite(decision_latency_sec) and decision_latency_sec >= 0:
            decision_latencies_sec.append(decision_latency_sec)

        state = _as_finite_vector(row.get("state"), 16)
        raw_action = _as_finite_vector(row.get("raw_action"), 16)
        action = _as_finite_vector(row.get("action"), 16)
        if state is None or raw_action is None or action is None:
            malformed_action_rows += 1
        else:
            left_delta = max(abs(math.degrees(raw_action[i] - state[i])) for i in range(7))
            right_delta = max(abs(math.degrees(raw_action[i] - state[i])) for i in range(8, 15))
            joint_delta_by_side["left"].append(left_delta)
            joint_delta_by_side["right"].append(right_delta)
            guarded_joint_delta_by_side["left"].append(
                max(abs(math.degrees(action[i] - state[i])) for i in range(7))
            )
            guarded_joint_delta_by_side["right"].append(
                max(abs(math.degrees(action[i] - state[i])) for i in range(8, 15))
            )

        joint_step_limit = row.get("joint_step_limit")
        if not isinstance(joint_step_limit, dict):
            failures.append(f"step {row.get('step')} lacks joint-step limiter evidence")
        elif bool(joint_step_limit.get("limited")):
            joint_step_limited_rows += 1

        joint_limit = row.get("joint_limit")
        if not isinstance(joint_limit, dict):
            joint_limit_violations += 1
        elif joint_limit.get("violating_joint_indices"):
            joint_limit_violations += 1

        workspace = row.get("workspace", row.get("tcp_z_limit"))
        if not isinstance(workspace, dict):
            missing_tcp_rows += 1
        else:
            limited_sides = workspace.get("limited_sides")
            if isinstance(limited_sides, list):
                workspace_limited.update(str(side) for side in limited_sides)
            for side in ("left", "right"):
                try:
                    value = float(workspace[f"{side}_step_m"])
                except (KeyError, TypeError, ValueError):
                    missing_tcp_rows += 1
                    break
                if math.isfinite(value):
                    tcp_step_by_side[side].append(value)
                else:
                    missing_tcp_rows += 1
                    break

        try:
            state_age = float(row.get("state_age"))
            if math.isfinite(state_age):
                state_ages.append(state_age)
                if math.isfinite(decision_latency_sec):
                    decision_state_ages.append(state_age + decision_latency_sec)
        except (TypeError, ValueError):
            pass
        ages = row.get("image_ages")
        if isinstance(ages, dict):
            for key in image_ages:
                try:
                    value = float(ages[key])
                except (KeyError, TypeError, ValueError):
                    continue
                if math.isfinite(value):
                    image_ages[key].append(value)
                    if math.isfinite(decision_latency_sec):
                        decision_image_ages[key].append(value + decision_latency_sec)

    if malformed_action_rows:
        failures.append(f"{malformed_action_rows} row(s) have malformed state/raw_action vectors")
    if joint_limit_violations:
        failures.append(f"{joint_limit_violations} row(s) lack a clean joint-limit result")
    if workspace_limited:
        failures.append(f"workspace limiter rejected sides: {dict(workspace_limited)}")
    if missing_tcp_rows:
        failures.append(f"{missing_tcp_rows} row(s) lack complete TCP step metrics")

    max_joint_step_deg = float(args.get("max_joint_step_deg", 0.0) or 0.0)
    max_tcp_step_m = float(args.get("max_tcp_step_m", 0.0) or 0.0)
    for side in ("left", "right"):
        if (
            guarded_joint_delta_by_side[side]
            and max(guarded_joint_delta_by_side[side]) > max_joint_step_deg + 1e-5
        ):
            failures.append(f"{side} guarded joint step exceeds configured limit")
        if tcp_step_by_side[side] and max(tcp_step_by_side[side]) > max_tcp_step_m + 1e-8:
            failures.append(f"{side} raw TCP step exceeds configured limit")

    max_state_age = float(args.get("max_state_age_sec", 0.0) or 0.0)
    max_image_age = float(args.get("max_image_age_sec", 0.0) or 0.0)
    if len(decision_latencies_sec) != len(rows):
        failures.append("decision latency is missing or invalid")
    if len(state_ages) != len(rows) or len(decision_state_ages) != len(rows):
        failures.append("state freshness is missing")
    elif decision_state_ages and max(decision_state_ages) > max_state_age:
        failures.append("decision-time state age exceeds max_state_age_sec")
    for key, values in image_ages.items():
        decision_values = decision_image_ages[key]
        if len(values) != len(rows) or len(decision_values) != len(rows):
            failures.append(f"{key} image freshness is missing")
        elif decision_values and max(decision_values) > max_image_age:
            failures.append(f"decision-time {key} image age exceeds max_image_age_sec")
    control_hz = float(args.get("control_hz", 0.0) or 0.0)
    deadline_sec = 1.0 / control_hz if control_hz > 0 else 0.0
    deadline_miss_count = sum(value > deadline_sec for value in decision_latencies_sec)
    if deadline_miss_count:
        failures.append(
            f"{deadline_miss_count} decision(s) exceeded the {deadline_sec * 1000.0:.1f} ms control deadline"
        )

    first_action: dict[str, Any] | None = None
    if rows:
        state = _as_finite_vector(rows[0].get("state"), 16)
        raw_action = _as_finite_vector(rows[0].get("raw_action"), 16)
        if state is not None and raw_action is not None:
            first_action = {
                "joint_delta_deg": [math.degrees(raw_action[i] - state[i]) for i in JOINT_INDICES],
                "left_max_abs_joint_delta_deg": max(
                    abs(math.degrees(raw_action[i] - state[i])) for i in range(7)
                ),
                "right_max_abs_joint_delta_deg": max(
                    abs(math.degrees(raw_action[i] - state[i])) for i in range(8, 15)
                ),
                "reject_reason": rows[0].get("reject_reason"),
                "stop_reason": rows[0].get("stop_reason"),
            }
            guarded_action = _as_finite_vector(rows[0].get("action"), 16)
            if guarded_action is not None:
                first_action["guarded_joint_delta_deg"] = [
                    math.degrees(guarded_action[i] - state[i]) for i in JOINT_INDICES
                ]
            workspace = rows[0].get("workspace", rows[0].get("tcp_z_limit"))
            if isinstance(workspace, dict):
                for side in ("left", "right"):
                    target_xyz = _as_finite_vector(workspace.get(f"{side}_target_xyz"), 3)
                    current_xyz = _as_finite_vector(workspace.get(f"{side}_current_xyz"), 3)
                    if target_xyz is not None and current_xyz is not None:
                        first_action[f"{side}_tcp_delta_xyz_m"] = [
                            target - current for target, current in zip(target_xyz, current_xyz)
                        ]
            if not all(f"{side}_tcp_delta_xyz_m" in first_action for side in ("left", "right")):
                failures.append("first action lacks signed left/right TCP delta vectors")
            else:
                left_backward_m = max(0.0, -first_action["left_tcp_delta_xyz_m"][0])
                first_action["left_backward_negative_x_m"] = left_backward_m
                if left_backward_m > MAX_FIRST_LEFT_BACKWARD_M + 1e-9:
                    failures.append(
                        f"first left TCP backward step is {left_backward_m * 1000.0:.3f} mm, "
                        f"greater than {MAX_FIRST_LEFT_BACKWARD_M * 1000.0:.1f} mm"
                    )

    return {
        "schema_version": 1,
        "report_dir": str(report_dir),
        "gate": "PASS" if not failures else "FAIL",
        "gate_passed": not failures,
        "failures": failures,
        "config": {
            "checkpoint": checkpoint,
            "task": args.get("task"),
            "steps_requested": requested_steps,
            "dry_run": args.get("dry_run"),
            "apply_gripper": args.get("apply_gripper"),
            "control_hz": args.get("control_hz"),
            "replan_steps": args.get("replan_steps"),
            "limit_joint_step": args.get("limit_joint_step"),
            "warmup_inferences": args.get("warmup_inferences"),
            "max_joint_step_deg": args.get("max_joint_step_deg"),
            "max_tcp_step_m": args.get("max_tcp_step_m"),
        },
        "counts": {
            "rows": len(rows),
            "rejected": len(rejected_rows),
            "stop_rows": len(stop_rows),
            "joint_limit_violations_or_missing": joint_limit_violations,
            "joint_step_limited_rows": joint_step_limited_rows,
            "workspace_limited_sides": dict(workspace_limited),
            "reject_reasons": dict(reject_reasons),
            "stop_reasons": dict(stop_reasons),
        },
        "metrics": {
            "left_raw_max_abs_joint_delta_deg": numeric_summary(joint_delta_by_side["left"]),
            "right_raw_max_abs_joint_delta_deg": numeric_summary(joint_delta_by_side["right"]),
            "left_guarded_max_abs_joint_delta_deg": numeric_summary(
                guarded_joint_delta_by_side["left"]
            ),
            "right_guarded_max_abs_joint_delta_deg": numeric_summary(
                guarded_joint_delta_by_side["right"]
            ),
            "left_tcp_step_m": numeric_summary(tcp_step_by_side["left"]),
            "right_tcp_step_m": numeric_summary(tcp_step_by_side["right"]),
            "decision_latency_ms": numeric_summary(
                [value * 1000.0 for value in decision_latencies_sec]
            ),
            "control_deadline_ms": deadline_sec * 1000.0,
            "control_deadline_miss_count": deadline_miss_count,
            "state_age_sec": numeric_summary(state_ages),
            "decision_state_age_sec": numeric_summary(decision_state_ages),
            "image_age_sec": {key: numeric_summary(values) for key, values in image_ages.items()},
            "decision_image_age_sec": {
                key: numeric_summary(values) for key, values in decision_image_ages.items()
            },
        },
        "first_action": first_action,
        "note": (
            "PASS only approves the guarded online dry-run evidence. It does not approve live publishing "
            "or prove encoder-level command tracking."
        ),
    }


def render_markdown(report: dict[str, Any]) -> str:
    counts = report["counts"]
    metrics = report["metrics"]
    lines = [
        "# Guarded rollout dry-run analysis",
        "",
        f"- Gate: **{report['gate']}**",
        f"- Rows: {counts['rows']}",
        f"- Rejected: {counts['rejected']}",
        f"- Stop rows: {counts['stop_rows']}",
        f"- Joint-limit violations or missing results: {counts['joint_limit_violations_or_missing']}",
        f"- Workspace-limited sides: `{json.dumps(counts['workspace_limited_sides'], ensure_ascii=False)}`",
        "",
        "## Motion metrics",
        "",
        f"- Joint-step limited rows: `{counts['joint_step_limited_rows']}`",
        f"- Left raw max joint step: `{metrics['left_raw_max_abs_joint_delta_deg']['max']}` deg",
        f"- Right raw max joint step: `{metrics['right_raw_max_abs_joint_delta_deg']['max']}` deg",
        f"- Left guarded max joint step: `{metrics['left_guarded_max_abs_joint_delta_deg']['max']}` deg",
        f"- Right guarded max joint step: `{metrics['right_guarded_max_abs_joint_delta_deg']['max']}` deg",
        f"- Left max TCP step: `{metrics['left_tcp_step_m']['max']}` m",
        f"- Right max TCP step: `{metrics['right_tcp_step_m']['max']}` m",
        f"- Max decision latency: `{metrics['decision_latency_ms']['max']}` ms",
        f"- Control deadline misses: `{metrics['control_deadline_miss_count']}`",
        "",
        "## Failures",
        "",
    ]
    failures = report["failures"]
    lines.extend(f"- {failure}" for failure in failures)
    if not failures:
        lines.append("- None")
    lines.extend(["", "## Scope", "", report["note"], ""])
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report_dir", help="directory containing run_config.json and rollout.jsonl")
    parser.add_argument("--json-output", default="analysis.json")
    parser.add_argument("--markdown-output", default="analysis.md")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    report_dir = Path(args.report_dir).expanduser().resolve()
    report = analyze_report(report_dir)
    json_output = report_dir / args.json_output
    markdown_output = report_dir / args.markdown_output
    json_output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    markdown_output.write_text(render_markdown(report), encoding="utf-8")
    print(f"Guarded dry-run gate: {report['gate']}")
    for failure in report["failures"]:
        print(f"FAIL: {failure}")
    print(f"JSON report: {json_output}")
    print(f"Markdown report: {markdown_output}")
    return 0 if report["gate_passed"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
