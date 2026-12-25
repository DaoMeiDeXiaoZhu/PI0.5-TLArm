#!/usr/bin/env python3
"""Compute true full-dataset numeric statistics for a local LeRobot v3 dataset."""

from __future__ import annotations

import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.dataset as pads


QUANTILES = (0.01, 0.10, 0.50, 0.90, 0.99)
META_KEYS = {"index", "episode_index", "frame_index", "timestamp", "task_index"}


def sha256(path: Path) -> str:
    digest = hashlib.sha256(path.read_bytes())
    return digest.hexdigest()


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


def feature_stats(array: np.ndarray) -> dict[str, Any]:
    result: dict[str, Any] = {
        "min": np.min(array, axis=0),
        "max": np.max(array, axis=0),
        "mean": np.mean(array, axis=0),
        "std": np.std(array, axis=0),
        "count": np.asarray([len(array)], dtype=np.int64),
    }
    for quantile, values in zip(QUANTILES, np.quantile(array, QUANTILES, axis=0), strict=True):
        result[f"q{int(quantile * 100):02d}"] = values
    return result


def load_numeric(data: pads.Dataset, key: str) -> np.ndarray:
    column = data.to_table(columns=[key])[key]
    values = column.to_pylist()
    if not values:
        raise RuntimeError(f"Feature {key} is empty")
    return np.asarray(values, dtype=np.float64)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--write", action="store_true", help="replace numeric entries in meta/stats.json")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    root = args.dataset_root.expanduser().resolve()
    info_path = root / "meta/info.json"
    stats_path = root / "meta/stats.json"
    if not info_path.is_file() or not stats_path.is_file():
        raise FileNotFoundError(f"Not a LeRobot dataset: {root}")

    info = json.loads(info_path.read_text(encoding="utf-8"))
    old_stats = json.loads(stats_path.read_text(encoding="utf-8"))
    data = pads.dataset(root / "data", format="parquet")
    numeric_keys = [
        key
        for key, feature in info["features"].items()
        if feature.get("dtype") not in {"video", "image", "string", "language"} and key not in META_KEYS
    ]

    new_stats = dict(old_stats)
    feature_report: dict[str, Any] = {}
    for key in numeric_keys:
        array = load_numeric(data, key)
        actual = feature_stats(array)
        old = old_stats.get(key)
        report: dict[str, Any] = {
            "shape": list(array.shape),
            "actual": actual,
        }
        if old and "q01" in old and "q99" in old:
            old_q01 = np.asarray(old["q01"], dtype=np.float64)
            old_q99 = np.asarray(old["q99"], dtype=np.float64)
            actual_q01 = np.asarray(actual["q01"], dtype=np.float64)
            actual_q99 = np.asarray(actual["q99"], dtype=np.float64)
            report.update(
                {
                    "old_q_max_abs_error": float(
                        max(np.max(np.abs(old_q01 - actual_q01)), np.max(np.abs(old_q99 - actual_q99)))
                    ),
                    "old_outside_percent": np.mean(
                        (array < old_q01) | (array > old_q99), axis=0
                    )
                    * 100.0,
                    "global_outside_percent": np.mean(
                        (array < actual_q01) | (array > actual_q99), axis=0
                    )
                    * 100.0,
                }
            )
        feature_report[key] = report
        new_stats[key] = actual
        print(f"computed {key}: shape={array.shape}")

    old_sha = sha256(stats_path)
    manifest = {
        "created_at": datetime.now().astimezone().isoformat(),
        "dataset_root": str(root),
        "method": "direct exact numpy statistics over every parquet row",
        "quantiles": list(QUANTILES),
        "numeric_features": numeric_keys,
        "stats_sha256_before": old_sha,
        "write_requested": bool(args.write),
        "features": feature_report,
    }

    if args.write:
        stats_path.write_text(
            json.dumps(jsonable(new_stats), indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        manifest["stats_sha256_after"] = sha256(stats_path)
        manifest["written"] = True
    else:
        manifest["written"] = False

    manifest_path = root / "meta/global_stats_manifest.json"
    manifest_path.write_text(
        json.dumps(jsonable(manifest), indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    print(f"manifest={manifest_path}")
    print(f"stats_written={bool(args.write)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
