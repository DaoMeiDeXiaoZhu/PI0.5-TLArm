#!/usr/bin/env python3
"""Build fixed general and joint-limit validation index manifests for offline inference."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.dataset as pads
import pyarrow.parquet as pq


def write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def episode_rows(root: Path) -> dict[int, dict[str, Any]]:
    paths = sorted((root / "meta/episodes").rglob("*.parquet"))
    if not paths:
        raise FileNotFoundError(f"No episode metadata parquet files under {root / 'meta/episodes'}")
    return {
        int(row["episode_index"]): row
        for path in paths
        for row in pq.read_table(
            path, columns=["episode_index", "dataset_from_index", "dataset_to_index", "length"]
        ).to_pylist()
    }


def record(episode: int, frame: int, dataset_index: int, categories: list[str] | None = None) -> dict:
    result: dict[str, Any] = {
        "episode": int(episode),
        "frame": int(frame),
        "dataset_index": int(dataset_index),
    }
    if categories:
        result["categories"] = categories
    return result


def build_general(rows: dict[int, dict[str, Any]], validation: list[int]) -> list[dict]:
    fractions = (0.2, 0.4, 0.6, 0.8)
    selected: list[dict] = []
    for episode in validation:
        row = rows[episode]
        length = int(row["length"])
        start = int(row["dataset_from_index"])
        frames = sorted({min(length - 1, max(0, int(length * fraction))) for fraction in fractions})
        selected.extend(record(episode, frame, start + frame) for frame in frames)
    return selected


def build_joint_limit(root: Path, validation: list[int], per_episode: int) -> tuple[list[dict], dict]:
    table = pads.dataset(root / "data", format="parquet").to_table(
        columns=["index", "episode_index", "frame_index", "observation.state", "action"]
    )
    indices = np.asarray(table["index"], dtype=np.int64)
    episodes = np.asarray(table["episode_index"], dtype=np.int64)
    frames = np.asarray(table["frame_index"], dtype=np.int64)
    state = np.asarray(table["observation.state"].to_pylist(), dtype=np.float64)
    action = np.asarray(table["action"].to_pylist(), dtype=np.float64)
    validation_mask = np.isin(episodes, np.asarray(validation, dtype=np.int64))

    category_masks = {
        "left_j4_ge_52deg": action[:, 3] >= math.radians(52.0),
        "right_j4_ge_52deg": action[:, 11] >= math.radians(52.0),
        "left_j7_abs_ge_179deg": np.abs(action[:, 6]) >= math.radians(179.0),
        "right_j7_abs_ge_179deg": np.abs(action[:, 14]) >= math.radians(179.0),
    }
    combined = validation_mask & np.logical_or.reduce(list(category_masks.values()))
    candidate_indices = np.flatnonzero(combined)
    by_episode: dict[int, list[int]] = {}
    for index in candidate_indices:
        by_episode.setdefault(int(episodes[index]), []).append(int(index))

    selected: list[dict] = []
    for episode in sorted(by_episode):
        candidates = by_episode[episode]
        positions = np.linspace(0, len(candidates) - 1, min(per_episode, len(candidates)), dtype=int)
        for position in sorted(set(positions.tolist())):
            index = candidates[position]
            categories = [name for name, mask in category_masks.items() if bool(mask[index])]
            selected.append(record(episode, int(frames[index]), int(indices[index]), categories))

    category_counts = {
        name: int(np.count_nonzero(validation_mask & mask)) for name, mask in category_masks.items()
    }
    selected_category_counts = {
        name: sum(name in item.get("categories", []) for item in selected) for name in category_masks
    }
    direction_counts = {"approach": 0, "hold": 0, "leave": 0}
    for item in selected:
        index = int(item["dataset_index"])
        active_dims = []
        if "left_j4_ge_52deg" in item["categories"]:
            active_dims.append(3)
        if "right_j4_ge_52deg" in item["categories"]:
            active_dims.append(11)
        if "left_j7_abs_ge_179deg" in item["categories"]:
            active_dims.append(6)
        if "right_j7_abs_ge_179deg" in item["categories"]:
            active_dims.append(14)
        delta = action[index, active_dims] - state[index, active_dims]
        if np.any(np.abs(delta) <= math.radians(0.05)):
            direction_counts["hold"] += 1
        if np.any(delta > math.radians(0.05)):
            direction_counts["approach"] += 1
        if np.any(delta < -math.radians(0.05)):
            direction_counts["leave"] += 1

    metadata = {
        "candidate_frames": int(len(candidate_indices)),
        "candidate_episodes": len(by_episode),
        "category_candidate_counts": category_counts,
        "selected_category_counts": selected_category_counts,
        "selected_direction_counts": direction_counts,
    }
    return selected, metadata


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--validation-episodes", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--limit-frames-per-episode", type=int, default=4)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    root = args.dataset_root.expanduser().resolve()
    validation_path = args.validation_episodes.expanduser().resolve()
    output_dir = args.output_dir.expanduser().resolve()
    if args.limit_frames_per_episode < 1:
        raise ValueError("--limit-frames-per-episode must be positive")
    validation = [int(value) for value in json.loads(validation_path.read_text(encoding="utf-8"))]
    rows = episode_rows(root)
    missing = sorted(set(validation) - set(rows))
    if missing:
        raise RuntimeError(f"Validation episodes missing from metadata: {missing}")

    general = build_general(rows, validation)
    limit, limit_metadata = build_joint_limit(root, validation, args.limit_frames_per_episode)
    if not general or not limit:
        raise RuntimeError(f"Empty evaluation selection: general={len(general)} limit={len(limit)}")
    general_payload = {
        "version": 1,
        "dataset_root": str(root),
        "selection": "20%, 40%, 60%, and 80% of every validation output episode",
        "validation_episode_count": len(validation),
        "indices": general,
    }
    limit_payload = {
        "version": 1,
        "dataset_root": str(root),
        "selection": "up to fixed evenly-spaced joint-limit frames per validation output episode",
        "validation_episode_count": len(validation),
        "limit_frames_per_episode": args.limit_frames_per_episode,
        **limit_metadata,
        "indices": limit,
    }
    write_json(output_dir / "general_validation_indices.json", general_payload)
    write_json(output_dir / "joint_limit_validation_indices.json", limit_payload)
    print(
        json.dumps(
            {
                "general_frames": len(general),
                "general_episodes": len({item["episode"] for item in general}),
                "joint_limit_frames": len(limit),
                "joint_limit_episodes": len({item["episode"] for item in limit}),
                **limit_metadata,
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
