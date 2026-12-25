#!/usr/bin/env python3
"""Summarize commanded smoothness metrics from one EEF rollout.jsonl."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


JOINT_INDICES = [0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14]


def metric(values: np.ndarray) -> dict[str, float]:
    absolute = np.abs(values).reshape(-1)
    if not len(absolute):
        return {"p95": 0.0, "max": 0.0}
    return {
        "p95": float(np.percentile(absolute, 95.0)),
        "max": float(np.max(absolute)),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("rollout", type=Path)
    parser.add_argument("--control-hz", type=float, default=100.0)
    args = parser.parse_args()

    records = [json.loads(line) for line in args.rollout.read_text().splitlines() if line.strip()]
    stream = [
        action
        for record in records
        for action in record.get("stream_joint_actions_100hz", [])
    ]
    if len(stream) < 4:
        raise SystemExit("rollout has fewer than four logged 100 Hz stream points")
    positions = np.rad2deg(np.asarray(stream, dtype=np.float64)[:, JOINT_INDICES])
    velocity = np.diff(positions, axis=0) * args.control_hz
    acceleration = np.diff(velocity, axis=0) * args.control_hz
    jerk = np.diff(acceleration, axis=0) * args.control_hz
    queue_sizes = [
        int(point["streaming_qsize"])
        for record in records
        for point in record.get("timing_sec", {}).get("points", [])
        if "streaming_qsize" in point
    ]
    sdk_statuses = [
        record["sdk_stream_status"]
        for record in records
        if isinstance(record.get("sdk_stream_status"), dict)
    ]
    summary = {
        "records": len(records),
        "model_actions": sum(int(record.get("executed_steps", 0)) for record in records),
        "stream_points": len(stream),
        "blocked_records": sum(bool(record.get("blocked_by_curobo")) for record in records),
        "queue_size": {
            "min": min(queue_sizes) if queue_sizes else None,
            "max": max(queue_sizes) if queue_sizes else None,
        },
        "sdk_stream_max_late_ms": max(
            (float(status.get("max_late_ms", 0.0)) for status in sdk_statuses),
            default=0.0,
        ),
        "abs_velocity_deg_s": metric(velocity),
        "abs_acceleration_deg_s2": metric(acceleration),
        "abs_jerk_deg_s3": metric(jerk),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
