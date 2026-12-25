#!/usr/bin/env python3
"""
Multi-sensor timestamp synchronization.

Usage:
    python data_sync.py --dataset-dir /path/to/dataset --episode-index episode_001

Sensor subdirectory names are read from the YAML config (topics[].sub_path).
Each sensor's data lives at <datasetDir>/<episodeIndex>/<sub_path>/.
Uses the shortest sensor stream as the reference and writes sync.txt in each subfolder.
"""

import argparse
import os
import sys
import yaml
import numpy as np


_SUPPORTED_EXTS = (".json", ".jpg")


def get_data_files(folder: str) -> list[str]:
    files = [f for f in os.listdir(folder) if f.endswith(_SUPPORTED_EXTS)]
    files.sort()
    return files


def filename_to_float(name: str) -> float:
    for ext in _SUPPORTED_EXTS:
        if name.endswith(ext):
            return float(name.removesuffix(ext))
    raise ValueError(f"Unsupported file extension: {name}")


def sync_sensors(dataset_dir: str, episode_index: str, config_path: str, max_dt: float = 0.1) -> None:
    base_path = os.path.join(dataset_dir, f'episode{episode_index}')
    if not os.path.isdir(base_path):
        print(f"Directory not found: {base_path}")
        sys.exit(1)

    with open(config_path) as f:
        config = yaml.safe_load(f)

    sub_paths = [t["sub_path"] for t in config.get("topics", []) if "sub_path" in t]
    sensor_dirs = [os.path.join(base_path, sp) for sp in sub_paths]
    sensor_dirs = [d for d in sensor_dirs if os.path.isdir(d)]

    if not sensor_dirs:
        print(f"No sensor directories found under {base_path} (check sub_path entries in YAML)")
        sys.exit(1)

    sensor_files: dict[str, list[str]] = {}
    for d in sensor_dirs:
        files = get_data_files(d)
        if files:
            sensor_files[d] = files
            print(f"  {os.path.basename(d)}: {len(files)} files")
        else:
            print(f"  {os.path.basename(d)}: empty, skipping")

    if not sensor_files:
        print("No data found in any sensor directory.")
        sys.exit(1)

    ref_dir = min(sensor_files, key=lambda d: len(sensor_files[d]))
    ref_files = sensor_files[ref_dir]
    print(f"\nReference (shortest): {os.path.basename(ref_dir)} ({len(ref_files)} files)")

    ref_times = np.array([filename_to_float(f) for f in ref_files])

    # For each sensor find nearest match and record the best index + actual time diff
    matched_indices: dict[str, np.ndarray] = {}
    matched_diffs: dict[str, np.ndarray] = {}
    for d, files in sensor_files.items():
        times = np.array([filename_to_float(f) for f in files])
        indices = np.searchsorted(times, ref_times)
        indices = np.clip(indices, 0, len(times) - 1)
        prev_indices = np.clip(indices - 1, 0, len(times) - 1)
        diff_curr = np.abs(times[indices] - ref_times)
        diff_prev = np.abs(times[prev_indices] - ref_times)
        best = np.where(diff_prev < diff_curr, prev_indices, indices)
        matched_indices[d] = best
        matched_diffs[d] = np.where(diff_prev < diff_curr, diff_prev, diff_curr)

    # Keep only reference timestamps where every sensor has a match within max_dt
    valid_mask = np.ones(len(ref_times), dtype=bool)
    for d, diffs in matched_diffs.items():
        valid_mask &= diffs <= max_dt

    n_dropped = int((~valid_mask).sum())
    if n_dropped:
        print(f"Dropped {n_dropped} timestamps exceeding max_dt={max_dt}s")

    # Nearest-neighbor matching may map multiple reference timestamps to the
    # same lower-rate/jittered sensor sample. Keep the synchronization one-to-one
    # so downstream cleanup cannot collapse duplicate filenames and break frame
    # counts across sensors.
    one_to_one_mask = np.zeros(len(ref_times), dtype=bool)
    used_indices = {d: set() for d in sensor_files}
    duplicate_dropped = 0
    for i, is_valid in enumerate(valid_mask):
        if not is_valid:
            continue
        row_indices = {d: int(matched_indices[d][i]) for d in sensor_files}
        if any(idx in used_indices[d] for d, idx in row_indices.items()):
            duplicate_dropped += 1
            continue
        one_to_one_mask[i] = True
        for d, idx in row_indices.items():
            used_indices[d].add(idx)

    if duplicate_dropped:
        print(f"Dropped {duplicate_dropped} timestamps with duplicate nearest-neighbor matches")

    valid_mask = one_to_one_mask

    for d, files in sensor_files.items():
        best = matched_indices[d][valid_mask]
        matched = [files[i] for i in best]
        sync_path = os.path.join(d, "sync.txt")
        with open(sync_path, "w") as f:
            f.write("\n".join(matched) + "\n")
        print(f"Written: {sync_path} ({len(matched)} entries)")


def parse_ros_args(argv: list[str]) -> dict[str, str]:
    """Parse 'key:=value' style arguments."""
    return {k: v for a in argv if ":=" in a for k, v in [a.partition(":=")[::2]]}


def main() -> None:
    ros = parse_ros_args(sys.argv[1:])
    remaining = [a for a in sys.argv[1:] if ":=" not in a]

    default_config = os.path.join(os.path.dirname(__file__), "capture_config.yaml")
    parser = argparse.ArgumentParser(description="Synchronize multi-sensor timestamps.")
    parser.add_argument("--dataset-dir", default=ros.get("datasetDir"))
    parser.add_argument("--episode-index", default=ros.get("episodeIndex"))
    parser.add_argument("--config", default=ros.get("config", default_config),
                        help="Path to YAML config (default: capture_config.yaml)")
    parser.add_argument("--max-dt", type=float, default=float(ros.get("max_dt", 0.1)),
                        help="Max allowed time difference (s) between matched frames (default: 0.1)")
    args = parser.parse_args(remaining)

    dataset_dir = args.dataset_dir
    episode_index = args.episode_index

    if not dataset_dir or not episode_index:
        parser.error("Both --dataset-dir and --episode-index are required.\n"
                     "  Example: python data_sync.py --dataset-dir /data --episode-index ep001")

    sync_sensors(dataset_dir, episode_index, args.config, max_dt=args.max_dt)


if __name__ == "__main__":
    main()
