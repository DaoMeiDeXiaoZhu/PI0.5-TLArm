#!/usr/bin/env python3
"""Read-only sync-error classifier for converted UMI HDF5 episodes."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--report", type=Path, required=True)
    parser.add_argument("--threshold-ms", type=float, default=100.0)
    args = parser.parse_args()
    if args.threshold_ms <= 0:
        raise ValueError("threshold-ms must be positive")
    if args.report.exists():
        raise FileExistsError(f"refusing to overwrite report: {args.report}")
    root = args.dataset_root.resolve()
    if not root.is_dir():
        raise FileNotFoundError(root)

    groups: dict[str, list[dict[str, object]]] = {
        "keep_lt_threshold": [],
        "boundary_eq_threshold": [],
        "exclude_gt_threshold": [],
        "missing_or_invalid_stats": [],
    }
    for hdf5_path in sorted(root.rglob("data.hdf5")):
        episode = hdf5_path.parent
        relative = str(episode.relative_to(root))
        stats_path = episode / "stats.json"
        try:
            payload = json.loads(stats_path.read_text(encoding="utf-8"))
            value = float(payload["sync_and_temporal"]["sync_error_ms"]["max"])
            if not math.isfinite(value):
                raise ValueError("non-finite sync_error_ms.max")
        except Exception as exc:
            groups["missing_or_invalid_stats"].append({"episode": relative, "error": str(exc)})
            continue
        row = {"episode": relative, "sync_error_ms_max": value}
        if value < args.threshold_ms:
            groups["keep_lt_threshold"].append(row)
        elif value > args.threshold_ms:
            groups["exclude_gt_threshold"].append(row)
        else:
            groups["boundary_eq_threshold"].append(row)

    report = {
        "dataset_root": str(root),
        "field": "sync_and_temporal.sync_error_ms.max",
        "threshold_ms": args.threshold_ms,
        "counts": {name: len(rows) for name, rows in groups.items()},
        **groups,
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("dataset_root", "field", "threshold_ms", "counts")}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
