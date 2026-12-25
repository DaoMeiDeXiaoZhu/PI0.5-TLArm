#!/usr/bin/env python3
"""Plot dual-arm gripper opening trajectories from a LeRobot v3 dataset.

The default source is ``action`` because it is the gripper-opening target used
for PI05 training.  Use ``--source state`` to inspect recorded feedback.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pyarrow.dataset as pa_dataset


DEFAULT_DATASET = Path(
    "/home/ubuntu/lz/tcb_pi05_pipeline/data/lerobot_v3/"
    "dual_arm_fold_shorts_eef_quaternion_state16_top140_clean_v1"
)
DEFAULT_OUTPUT_DIR = Path(
    "/home/ubuntu/lz/tcb_pi05_pipeline/src/tcb_pi05/double_pipeline/"
    "gripper_opening_plots"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Draw gripper opening over time for a dual-arm LeRobot dataset."
    )
    parser.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET)
    parser.add_argument("--episode", type=int, default=0, help="Episode shown in the top plot.")
    parser.add_argument(
        "--source",
        choices=("action", "state"),
        default="action",
        help="action=training target; state=recorded observation feedback.",
    )
    parser.add_argument("--bins", type=int, default=200, help="Normalized-time bins for summary.")
    parser.add_argument(
        "--close-threshold",
        type=float,
        default=0.5,
        help="Opening below this value is treated as closed.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output PNG path. Defaults to double_pipeline/gripper_opening_plots/.",
    )
    return parser.parse_args()


def feature_indices(info: dict, source: str) -> tuple[int, int]:
    feature_key = "action" if source == "action" else "observation.state"
    names = info["features"][feature_key].get("names", [])
    prefix = "target_" if source == "action" else ""
    needed = (f"{prefix}left_gripper_opening", f"{prefix}right_gripper_opening")
    missing = [name for name in needed if name not in names]
    if missing:
        raise ValueError(f"{feature_key} has no expected gripper fields: {missing}; names={names}")
    return names.index(needed[0]), names.index(needed[1])


def read_table(root: Path, source: str, episode: int | None = None):
    parquet_root = root / "data"
    if not parquet_root.is_dir():
        raise FileNotFoundError(f"LeRobot parquet directory not found: {parquet_root}")
    dataset = pa_dataset.dataset(parquet_root, format="parquet")
    columns = ["episode_index", "frame_index", "action" if source == "action" else "observation.state"]
    filter_expr = None if episode is None else pa_dataset.field("episode_index") == episode
    return dataset.to_table(columns=columns, filter=filter_expr)


def as_opening(table, source: str, left_index: int, right_index: int):
    value_col = "action" if source == "action" else "observation.state"
    values = np.asarray(table[value_col].to_pylist(), dtype=np.float32)
    if values.ndim != 2:
        raise ValueError(f"Expected a 2-D {value_col} column, got shape {values.shape}")
    return values[:, left_index], values[:, right_index]


def binned_quantiles(table, source: str, left_index: int, right_index: int, bins: int):
    episode = np.asarray(table["episode_index"].to_numpy(), dtype=np.int64)
    frame = np.asarray(table["frame_index"].to_numpy(), dtype=np.int64)
    left, right = as_opening(table, source, left_index, right_index)
    max_frame = {}
    for ep, fr in zip(episode, frame):
        max_frame[ep] = max(max_frame.get(ep, -1), int(fr))
    denominator = np.asarray([max(max_frame[int(ep)], 1) for ep in episode], dtype=np.float32)
    bin_index = np.minimum((frame / denominator * bins).astype(int), bins - 1)

    quantiles = np.full((2, 3, bins), np.nan, dtype=np.float32)
    for bin_id in range(bins):
        mask = bin_index == bin_id
        if mask.any():
            quantiles[0, :, bin_id] = np.quantile(left[mask], (0.10, 0.50, 0.90))
            quantiles[1, :, bin_id] = np.quantile(right[mask], (0.10, 0.50, 0.90))
    return np.linspace(0.0, 100.0, bins), quantiles, len(max_frame)


def main() -> None:
    args = parse_args()
    if args.bins < 2:
        raise ValueError("--bins must be at least 2")

    info_path = args.dataset_root / "meta" / "info.json"
    with info_path.open() as f:
        info = json.load(f)
    fps = float(info["fps"])
    left_index, right_index = feature_indices(info, args.source)

    selected = read_table(args.dataset_root, args.source, args.episode)
    if selected.num_rows == 0:
        raise ValueError(f"Episode {args.episode} is not present in {args.dataset_root}")
    selected_frame = np.asarray(selected["frame_index"].to_numpy(), dtype=np.int64)
    order = np.argsort(selected_frame)
    selected_left, selected_right = as_opening(selected, args.source, left_index, right_index)

    all_rows = read_table(args.dataset_root, args.source)
    progress, quantiles, episode_count = binned_quantiles(
        all_rows, args.source, left_index, right_index, args.bins
    )

    fig, axes = plt.subplots(2, 1, figsize=(12, 8), constrained_layout=True)
    time_s = selected_frame[order] / fps
    axes[0].plot(time_s, selected_left[order], label="left", color="#1f77b4", linewidth=1.6)
    axes[0].plot(time_s, selected_right[order], label="right", color="#ff7f0e", linewidth=1.6)
    axes[0].axhline(args.close_threshold, color="#666666", linestyle="--", linewidth=1, label="close threshold")
    axes[0].set(
        title=f"Episode {args.episode}: {args.source} gripper opening (training FPS={fps:g})",
        xlabel="time (s)",
        ylabel="opening",
        ylim=(-0.05, 1.05),
    )
    axes[0].grid(alpha=0.25)
    axes[0].legend(loc="best")

    for side, color, label in ((0, "#1f77b4", "left"), (1, "#ff7f0e", "right")):
        low, median, high = quantiles[side]
        axes[1].fill_between(progress, low, high, color=color, alpha=0.18)
        axes[1].plot(progress, median, color=color, linewidth=1.8, label=f"{label} median (p10-p90 band)")
    axes[1].axhline(args.close_threshold, color="#666666", linestyle="--", linewidth=1, label="close threshold")
    axes[1].set(
        title=f"All {episode_count} episodes: opening by normalized episode progress",
        xlabel="episode progress (%)",
        ylabel="opening",
        ylim=(-0.05, 1.05),
        xlim=(0, 100),
    )
    axes[1].grid(alpha=0.25)
    axes[1].legend(loc="best")

    output = args.output or DEFAULT_OUTPUT_DIR / f"episode_{args.episode:04d}_{args.source}.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    print(f"Saved plot: {output}")
    print(f"source={args.source} fps={fps:g} selected_frames={selected.num_rows} total_episodes={episode_count}")


if __name__ == "__main__":
    main()
