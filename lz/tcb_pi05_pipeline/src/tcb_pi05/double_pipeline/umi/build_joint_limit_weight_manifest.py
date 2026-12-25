#!/usr/bin/env python3
"""Build train-only index ranges around J4/J7 joint-limit task segments."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.dataset as pads


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def contiguous_ranges(indices: np.ndarray) -> list[tuple[int, int]]:
    if not len(indices):
        return []
    breaks = np.flatnonzero(np.diff(indices) != 1) + 1
    parts = np.split(indices, breaks)
    return [(int(part[0]), int(part[-1]) + 1) for part in parts]


def merge_ranges(ranges: list[tuple[int, int]]) -> list[list[int]]:
    merged: list[list[int]] = []
    for start, stop in sorted(ranges):
        if merged and start <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], stop)
        else:
            merged.append([start, stop])
    return merged


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--train-episodes", type=Path, required=True)
    parser.add_argument("--validation-episodes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--context-frames", type=int, default=50)
    parser.add_argument("--j4-threshold-deg", type=float, default=52.0)
    parser.add_argument("--j7-threshold-deg", type=float, default=179.0)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    root = args.dataset_root.expanduser().resolve()
    train_path = args.train_episodes.expanduser().resolve()
    validation_path = args.validation_episodes.expanduser().resolve()
    output = args.output.expanduser().resolve()
    if args.context_frames < 0:
        raise ValueError("--context-frames must be non-negative")

    train = [int(value) for value in json.loads(train_path.read_text(encoding="utf-8"))]
    validation = [int(value) for value in json.loads(validation_path.read_text(encoding="utf-8"))]
    if set(train) & set(validation):
        raise RuntimeError("training and validation episode lists overlap")

    table = pads.dataset(root / "data", format="parquet").to_table(
        columns=["index", "episode_index", "action"]
    )
    indices = np.asarray(table["index"], dtype=np.int64)
    episodes = np.asarray(table["episode_index"], dtype=np.int64)
    action = np.asarray(table["action"].to_pylist(), dtype=np.float64)
    if not np.array_equal(indices, np.arange(len(indices))):
        raise RuntimeError("Dataset index is not identical to parquet row position")

    train_mask = np.isin(episodes, np.asarray(train, dtype=np.int64))
    validation_mask = np.isin(episodes, np.asarray(validation, dtype=np.int64))
    categories = {
        "left_j4_ge_52deg": action[:, 3] >= math.radians(args.j4_threshold_deg),
        "right_j4_ge_52deg": action[:, 11] >= math.radians(args.j4_threshold_deg),
        "left_j7_abs_ge_179deg": np.abs(action[:, 6]) >= math.radians(args.j7_threshold_deg),
        "right_j7_abs_ge_179deg": np.abs(action[:, 14]) >= math.radians(args.j7_threshold_deg),
    }
    limit_mask = np.logical_or.reduce(list(categories.values()))
    candidate_mask = train_mask & limit_mask

    expanded_ranges: list[tuple[int, int]] = []
    selected_episodes: list[int] = []
    for episode in train:
        episode_indices = np.flatnonzero(episodes == episode)
        if not len(episode_indices):
            raise RuntimeError(f"training episode is absent from parquet: {episode}")
        local_candidates = episode_indices[candidate_mask[episode_indices]]
        if not len(local_candidates):
            continue
        selected_episodes.append(episode)
        episode_start, episode_stop = int(episode_indices[0]), int(episode_indices[-1]) + 1
        for start, stop in contiguous_ranges(local_candidates):
            expanded_ranges.append(
                (
                    max(episode_start, start - args.context_frames),
                    min(episode_stop, stop + args.context_frames),
                )
            )
    ranges = merge_ranges(expanded_ranges)
    if not ranges:
        raise RuntimeError("no training joint-limit ranges were found")

    boosted_mask = np.zeros(len(indices), dtype=bool)
    for start, stop in ranges:
        boosted_mask[start:stop] = True
    validation_leakage = int(np.count_nonzero(boosted_mask & validation_mask))
    if validation_leakage:
        raise RuntimeError(f"joint-limit ranges leak {validation_leakage} validation frames")

    payload: dict[str, Any] = {
        "version": 1,
        "dataset_root": str(root),
        "selection": "train-only J4/J7 limit frames expanded within each output episode",
        "context_frames": args.context_frames,
        "thresholds_deg": {"j4_upper": args.j4_threshold_deg, "j7_absolute": args.j7_threshold_deg},
        "action_indices": [3, 6, 11, 14],
        "train_episode_count": len(train),
        "validation_episode_count": len(validation),
        "selected_train_episodes": selected_episodes,
        "selected_train_episode_count": len(selected_episodes),
        "candidate_frames": int(np.count_nonzero(candidate_mask)),
        "boosted_frames": int(np.count_nonzero(boosted_mask)),
        "boosted_fraction_of_train": float(np.count_nonzero(boosted_mask) / np.count_nonzero(train_mask)),
        "validation_leakage_frames": validation_leakage,
        "category_candidate_counts": {
            name: int(np.count_nonzero(train_mask & mask)) for name, mask in categories.items()
        },
        "source_files": {
            "train_episodes": str(train_path),
            "train_episodes_sha256": sha256(train_path),
            "validation_episodes": str(validation_path),
            "validation_episodes_sha256": sha256(validation_path),
        },
        "ranges": ranges,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                key: payload[key]
                for key in (
                    "train_episode_count",
                    "validation_episode_count",
                    "selected_train_episode_count",
                    "candidate_frames",
                    "boosted_frames",
                    "boosted_fraction_of_train",
                    "validation_leakage_frames",
                    "category_candidate_counts",
                )
            },
            indent=2,
        )
    )
    print(f"Report: {output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
