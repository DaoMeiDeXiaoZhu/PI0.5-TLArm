#!/usr/bin/env python3
"""Build non-destructive PI0.5 relative-action normalization statistics."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from lerobot.datasets.compute_stats import compute_relative_action_stats
from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.datasets.utils import serialize_dict
from lerobot.processor import RelativeActionsProcessorStep
from lerobot.utils.constants import ACTION, OBS_STATE


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_episode_ids(path: Path) -> list[int]:
    values = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(values, list) or not values:
        raise ValueError(f"Episode id file must contain a non-empty JSON list: {path}")
    episode_ids = [int(value) for value in values]
    if len(episode_ids) != len(set(episode_ids)):
        raise ValueError(f"Episode id file contains duplicates: {path}")
    return episode_ids


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", type=Path, required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--train-episodes", type=Path, required=True)
    parser.add_argument("--validation-episodes", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--chunk-size", type=int, default=50)
    parser.add_argument("--exclude-joint", action="append", default=["gripper"])
    parser.add_argument("--num-workers", type=int, default=0)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    root = args.dataset_root.expanduser().resolve()
    output = args.output.expanduser().resolve()
    train_path = args.train_episodes.expanduser().resolve()
    val_path = args.validation_episodes.expanduser().resolve()
    if args.chunk_size < 2:
        raise ValueError("--chunk-size must be at least 2")
    if args.num_workers < 0:
        raise ValueError("--num-workers cannot be negative")

    required = [root / "meta/info.json", root / "meta/stats.json", train_path, val_path]
    missing = [str(path) for path in required if not path.is_file()]
    if missing:
        raise FileNotFoundError(f"Required dataset artifacts are missing: {missing}")

    train_episodes = load_episode_ids(train_path)
    validation_episodes = load_episode_ids(val_path)
    overlap = sorted(set(train_episodes) & set(validation_episodes))
    if overlap:
        raise RuntimeError(f"Training/validation episode overlap: {overlap[:20]}")

    dataset = LeRobotDataset(args.repo_id, root=root, episodes=train_episodes)
    if dataset.num_episodes != len(train_episodes):
        raise RuntimeError(
            f"Selected dataset has {dataset.num_episodes} episodes, expected {len(train_episodes)}"
        )
    selected_episode_ids = sorted({int(value) for value in dataset.hf_dataset["episode_index"]})
    if selected_episode_ids != sorted(train_episodes):
        raise RuntimeError("Loaded dataset episode ids do not exactly match the training split")

    features = dataset.meta.features
    action_feature = features.get(ACTION, {})
    state_feature = features.get(OBS_STATE, {})
    action_dim = int(action_feature.get("shape", [0])[0])
    state_dim = int(state_feature.get("shape", [0])[0])
    action_names = list(action_feature.get("names") or [])
    state_names = list(state_feature.get("names") or [])
    if action_dim != 16 or state_dim != 16 or len(action_names) != 16 or len(state_names) != 16:
        raise RuntimeError(
            f"Expected state16/action16 with names, got state={state_dim}, action={action_dim}"
        )
    expected_state_names = [name.removeprefix("target_") for name in action_names]
    if expected_state_names != state_names:
        raise RuntimeError("Action dimensions do not align one-to-one with observation.state dimensions")

    mask_step = RelativeActionsProcessorStep(
        enabled=True,
        exclude_joints=args.exclude_joint,
        action_names=action_names,
    )
    relative_mask = mask_step._build_mask(action_dim)
    excluded_dims = [index for index, enabled in enumerate(relative_mask) if not enabled]
    if excluded_dims != [7, 15]:
        raise RuntimeError(f"Expected only dual gripper dimensions [7, 15] to remain absolute: {excluded_dims}")

    stats = compute_relative_action_stats(
        hf_dataset=dataset.hf_dataset,
        features=features,
        chunk_size=args.chunk_size,
        exclude_joints=args.exclude_joint,
        num_workers=args.num_workers,
    )
    serialized_stats = serialize_dict(stats)
    for name, values in serialized_stats.items():
        array = np.asarray(values)
        if name != "count" and array.shape != (action_dim,):
            raise RuntimeError(f"Unexpected {name} shape: {array.shape}")
        if not np.isfinite(array).all():
            raise RuntimeError(f"Non-finite values in relative action stats field: {name}")
    q01 = np.asarray(serialized_stats["q01"])
    q99 = np.asarray(serialized_stats["q99"])
    if np.any(q01 >= q99):
        raise RuntimeError(f"Degenerate q01/q99 dimensions: {np.flatnonzero(q01 >= q99).tolist()}")

    payload = {
        "schema_version": 1,
        "dataset_root": str(root),
        "dataset_repo_id": args.repo_id,
        "source_files": {
            "dataset_stats": str(root / "meta/stats.json"),
            "dataset_stats_sha256": sha256(root / "meta/stats.json"),
            "train_episodes": str(train_path),
            "train_episodes_sha256": sha256(train_path),
            "validation_episodes": str(val_path),
            "validation_episodes_sha256": sha256(val_path),
        },
        "split": {
            "train_episode_count": len(train_episodes),
            "train_frame_count": len(dataset.hf_dataset),
            "validation_episode_count": len(validation_episodes),
            "validation_leakage": overlap,
            "train_episode_ids": train_episodes,
        },
        "contract": {
            "use_relative_actions": True,
            "definition": "action joint target minus current observation.state; excluded dimensions stay absolute",
            "reference_state": "current chunk-start observation.state",
            "chunk_size": args.chunk_size,
            "exclude_joints": args.exclude_joint,
            "relative_dimensions": [index for index, enabled in enumerate(relative_mask) if enabled],
            "absolute_dimensions": excluded_dims,
            "action_names": action_names,
        },
        ACTION: serialized_stats,
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    summary = {
        "output": str(output),
        "train_episodes": len(train_episodes),
        "train_frames": len(dataset.hf_dataset),
        "validation_leakage": len(overlap),
        "relative_dimensions": int(sum(relative_mask)),
        "absolute_dimensions": excluded_dims,
        "stats_count": int(np.asarray(serialized_stats["count"]).reshape(-1)[0]),
        "joint_q01_min": float(q01[np.asarray(relative_mask)].min()),
        "joint_q99_max": float(q99[np.asarray(relative_mask)].max()),
    }
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
