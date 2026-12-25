#!/usr/bin/env python3
"""Build a LeRobot v3 absolute-EEF-target dataset from the recorded HDF5 poses.

The source HDF5 already contains ``eef_pose`` with 14 values per frame:

    left  [x_m, y_m, z_m, roll_rad, pitch_rad, yaw_rad, gripper_raw]
    right [x_m, y_m, z_m, roll_rad, pitch_rad, yaw_rad, gripper_raw]

This converter keeps the audited clean-v1 episode/video alignment, reads the
EEF arrays from the original HDF5 files, and writes:

    observation.state = current absolute EEF pose + normalized grippers
    action           = next absolute EEF pose + normalized grippers

The video tree is hard-linked instead of decoded/re-encoded. HDF5 episodes are
read in parallel processes; a single process writes the Parquet dataset so the
output remains deterministic and no two workers mutate one LeRobot dataset.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from copy import deepcopy
import json
import multiprocessing
import os
from pathlib import Path
import shutil
import sys
from typing import Any

import numpy as np


COMBINED_PYTHON = "/home/ubuntu/miniconda3/envs/tl_lerobot/bin/python"
BASE_DIR = Path(__file__).resolve().parent
PIPELINE_ROOT = BASE_DIR.parents[3]
DEFAULT_SOURCE_DATASET = (
    PIPELINE_ROOT
    / "data"
    / "lerobot_v3"
    / "dual_arm_fold_shorts_joint_target_state16_top140_clean_v1"
)
DEFAULT_OUTPUT_DATASET = (
    PIPELINE_ROOT
    / "data"
    / "lerobot_v3"
    / "dual_arm_fold_shorts_eef_pose_target_state14_top140_clean_v1"
)
DEFAULT_HDF5_ROOT = BASE_DIR / "pika_data"


def ensure_runtime() -> None:
    current_python = os.path.realpath(sys.executable)
    target_python = os.path.realpath(COMBINED_PYTHON)
    if current_python == target_python or not os.path.exists(COMBINED_PYTHON):
        return
    env = os.environ.copy()
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONPATH", None)
    os.execvpe(COMBINED_PYTHON, [COMBINED_PYTHON, *sys.argv], env)


ensure_runtime()

import h5py  # noqa: E402
import pyarrow as pa  # noqa: E402
import pyarrow.dataset as pads  # noqa: E402
import pyarrow.parquet as pq  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402


FPS = 30
STATE_NAME_TEMPLATE = (
    "{side}_tcp_x_m",
    "{side}_tcp_y_m",
    "{side}_tcp_z_m",
    "{side}_tcp_roll_rad",
    "{side}_tcp_pitch_rad",
    "{side}_tcp_yaw_rad",
    "{side}_gripper_opening",
)
STATE_NAMES = [name.format(side=side) for side in ("left", "right") for name in STATE_NAME_TEMPLATE]
ACTION_NAME_TEMPLATE = (
    "target_{side}_tcp_x_m",
    "target_{side}_tcp_y_m",
    "target_{side}_tcp_z_m",
    "target_{side}_tcp_roll_rad",
    "target_{side}_tcp_pitch_rad",
    "target_{side}_tcp_yaw_rad",
    "target_{side}_gripper_opening",
)
ACTION_NAMES = [name.format(side=side) for side in ("left", "right") for name in ACTION_NAME_TEMPLATE]
QUAT_STATE_NAME_TEMPLATE = (
    "{side}_x_m",
    "{side}_y_m",
    "{side}_z_m",
    "{side}_qw",
    "{side}_qx",
    "{side}_qy",
    "{side}_qz",
    "{side}_gripper_opening",
)
QUAT_STATE_NAMES = [
    name.format(side=side) for side in ("left", "right") for name in QUAT_STATE_NAME_TEMPLATE
]
QUAT_ACTION_NAMES = [f"target_{name}" for name in QUAT_STATE_NAMES]
VIDEO_KEYS = (
    "observation.images.global",
    "observation.images.left_wrist",
    "observation.images.right_wrist",
)
QUANTILES = {"q01": 0.01, "q10": 0.10, "q50": 0.50, "q90": 0.90, "q99": 0.99}


def numeric_stats(values: np.ndarray) -> dict[str, Any]:
    values = np.asarray(values, dtype=np.float64)
    return {
        "min": np.min(values, axis=0).tolist(),
        "max": np.max(values, axis=0).tolist(),
        "mean": np.mean(values, axis=0).tolist(),
        "std": np.std(values, axis=0).tolist(),
        "count": [len(values)],
        **{name: np.quantile(values, q, axis=0).tolist() for name, q in QUANTILES.items()},
    }


def normalize_eef(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != 14:
        raise ValueError(f"expected eef_pose [N,14], got {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError("eef_pose contains NaN or inf")
    result = values.copy()
    # The original HDF5 records raw opening; preserve the converter's existing
    # 3..1000 calibration and expose the policy-facing value in [0, 1].
    for index in (6, 13):
        result[:, index] = np.clip((result[:, index] - 3.0) / 997.0, 0.0, 1.0)
    return result


def rpy14_to_quat16(values: np.ndarray) -> np.ndarray:
    """Convert dual-arm xyz+rpy+gripper to xyz+quaternion(wxyz)+gripper."""
    values = np.asarray(values, dtype=np.float32)
    if values.ndim != 2 or values.shape[1] != 14:
        raise ValueError(f"expected normalized EEF [N,14], got {values.shape}")
    output = np.empty((len(values), 16), dtype=np.float32)
    for source_start, output_start in ((0, 0), (7, 8)):
        output[:, output_start : output_start + 3] = values[:, source_start : source_start + 3]
        q_xyzw = Rotation.from_euler(
            "xyz", values[:, source_start + 3 : source_start + 6], degrees=False
        ).as_quat()
        # Keep signs continuous.  q and -q are the same rotation, but a
        # continuous sign makes the serialized trajectory easier to inspect.
        q_wxyz = q_xyzw[:, [3, 0, 1, 2]]
        for index in range(1, len(q_wxyz)):
            if float(np.dot(q_wxyz[index - 1], q_wxyz[index])) < 0.0:
                q_wxyz[index] *= -1.0
        output[:, output_start + 3 : output_start + 7] = q_wxyz
        output[:, output_start + 7] = values[:, source_start + 6]
    return output


def load_eef_segment(task: tuple[int, str, int, int]) -> tuple[int, np.ndarray, np.ndarray]:
    """Read one output episode's state/action pair in a worker process."""
    output_episode, hdf5_path, start, stop = task
    with h5py.File(hdf5_path, "r") as handle:
        if "eef_pose" not in handle:
            raise KeyError(f"eef_pose is missing from {hdf5_path}")
        values = np.asarray(handle["eef_pose"][start : stop + 1], dtype=np.float32)
    if len(values) != stop - start + 1:
        raise RuntimeError(
            f"{hdf5_path}: requested frames [{start},{stop + 1}), got {len(values)}"
        )
    values = normalize_eef(values)
    return output_episode, values[:-1], values[1:]


def replace_column(table: pa.Table, name: str, values: np.ndarray) -> pa.Table:
    index = table.schema.get_field_index(name)
    if index < 0:
        raise KeyError(f"column missing: {name}")
    field_type = table.schema.field(index).type
    values = np.asarray(values)
    if values.ndim == 2:
        array = pa.FixedSizeListArray.from_arrays(
            pa.array(values.reshape(-1), type=pa.float32()),
            int(values.shape[1]),
        )
    else:
        array = pa.array(values.tolist(), type=field_type)
    return table.set_column(index, name, array)


def link_video_tree(source_root: Path, output_root: Path, mode: str) -> tuple[int, str]:
    count = 0
    actual_mode = mode
    for source in sorted((source_root / "videos").rglob("*.mp4")):
        target = output_root / "videos" / source.relative_to(source_root / "videos")
        target.parent.mkdir(parents=True, exist_ok=True)
        if mode == "hardlink":
            try:
                os.link(source, target)
            except OSError as exc:
                if exc.errno != 18:  # EXDEV: source/output are on different filesystems.
                    raise
                target.symlink_to(source)
                actual_mode = "symlink_fallback"
        else:
            target.symlink_to(source)
        count += 1
    return count, actual_mode


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dataset", type=Path, default=DEFAULT_SOURCE_DATASET)
    parser.add_argument("--hdf5-root", type=Path, default=DEFAULT_HDF5_ROOT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_DATASET)
    parser.add_argument("--episode-index", type=int, nargs="*", default=None)
    parser.add_argument(
        "--workers",
        type=int,
        default=min(16, max(1, (os.cpu_count() or 2) - 1)),
        help="parallel HDF5 readers; default is min(16, cpu_count-1)",
    )
    parser.add_argument("--video-link-mode", choices=("hardlink", "symlink"), default="hardlink")
    parser.add_argument(
        "--rotation-representation",
        choices=("rpy", "quaternion"),
        default="rpy",
        help="EEF orientation in state/action; quaternion is stored as wxyz",
    )
    parser.add_argument("--dry-run", action="store_true", help="read/validate EEF slices without writing")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    source_root = args.source_dataset.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    hdf5_root = args.hdf5_root.expanduser().resolve()
    if args.workers <= 0:
        raise ValueError("--workers must be positive")
    for required in (
        source_root / "meta/info.json",
        source_root / "meta/episodes/chunk-000/file-000.parquet",
        source_root / "meta/conversion_provenance.jsonl",
    ):
        if not required.is_file():
            raise FileNotFoundError(required)
    if output_root.exists() and not args.dry_run:
        raise FileExistsError(f"refusing to overwrite existing output: {output_root}")

    source_info = json.loads((source_root / "meta/info.json").read_text(encoding="utf-8"))
    source_data = pads.dataset(source_root / "data", format="parquet").to_table()
    source_episodes = pq.read_table(source_root / "meta/episodes/chunk-000/file-000.parquet")
    episode_rows = {int(row["episode_index"]): row for row in source_episodes.to_pylist()}
    provenance = read_jsonl(source_root / "meta/conversion_provenance.jsonl")
    by_output = {
        int(row["output_episode"]): row
        for row in provenance
        if row.get("saved") and row.get("output_episode") is not None
    }
    selected = sorted(episode_rows) if args.episode_index is None else sorted(set(args.episode_index))
    if not selected:
        raise ValueError("no episodes selected")
    missing = [episode for episode in selected if episode not in episode_rows or episode not in by_output]
    if missing:
        raise ValueError(f"selected episodes missing metadata/provenance: {missing[:10]}")

    tasks: list[tuple[int, str, int, int]] = []
    source_segments: list[tuple[int, pa.Table]] = []
    for new_episode, old_episode in enumerate(selected):
        meta = episode_rows[old_episode]
        record = by_output[old_episode]
        source_path = Path(record["source_hdf5"]).expanduser()
        if not source_path.is_file():
            candidate = hdf5_root / source_path.name
            if candidate.is_file():
                source_path = candidate
            else:
                raise FileNotFoundError(source_path)
        start = int(record["source_start_transition"])
        stop = int(record["source_stop_transition_exclusive"])
        length = int(meta["length"])
        if stop - start != length:
            raise RuntimeError(
                f"episode {old_episode}: provenance length={stop-start}, metadata length={length}"
            )
        data_from = int(meta["dataset_from_index"])
        source_segments.append((old_episode, source_data.slice(data_from, length)))
        tasks.append((new_episode, str(source_path), start, stop))

    print(
        f"EEF conversion: source_episodes={len(selected)} source_frames="
        f"{sum(segment.num_rows for _, segment in source_segments)} workers={args.workers} "
        f"dry_run={args.dry_run}"
    )
    eef_by_new_episode: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for episode, state, action in pool.map(load_eef_segment, tasks, chunksize=1):
            eef_by_new_episode[episode] = (state, action)
    if len(eef_by_new_episode) != len(selected):
        raise RuntimeError("parallel EEF conversion returned an incomplete episode set")

    output_segments: list[pa.Table] = []
    output_episode_rows: list[dict[str, Any]] = []
    all_state: list[np.ndarray] = []
    all_action: list[np.ndarray] = []
    output_index = 0
    for new_episode, ((old_episode, segment), task) in enumerate(zip(source_segments, tasks)):
        state, action = eef_by_new_episode[new_episode]
        if len(state) != segment.num_rows or len(action) != segment.num_rows:
            raise RuntimeError(f"episode {old_episode}: EEF/data length mismatch")
        if args.rotation_representation == "quaternion":
            # state=values[:-1], action=values[1:]. Convert the reconstructed
            # source sequence together so quaternion signs stay continuous at
            # the state/action boundary as well.
            combined = rpy14_to_quat16(np.concatenate((state[:1], action), axis=0))
            state, action = combined[:-1], combined[1:]
        segment = replace_column(segment, "observation.state", state)
        segment = replace_column(segment, "action", action)
        segment = replace_column(segment, "episode_index", np.full(len(state), new_episode, dtype=np.int64))
        segment = replace_column(segment, "frame_index", np.arange(len(state), dtype=np.int64))
        segment = replace_column(segment, "index", np.arange(output_index, output_index + len(state), dtype=np.int64))
        segment = replace_column(segment, "timestamp", np.arange(len(state), dtype=np.float64) / FPS)
        segment = replace_column(segment, "task_index", np.zeros(len(state), dtype=np.int64))
        output_segments.append(segment)
        all_state.append(state)
        all_action.append(action)

        meta = deepcopy(episode_rows[old_episode])
        meta.update(
            {
                "episode_index": new_episode,
                "dataset_from_index": output_index,
                "dataset_to_index": output_index + len(state),
                "length": len(state),
                "data/chunk_index": 0,
                "data/file_index": 0,
                "meta/episodes/chunk_index": 0,
                "meta/episodes/file_index": 0,
                "tasks": [str(meta.get("tasks", ["Fold the shorts"])[0])],
            }
        )
        for feature, values in (("observation.state", state), ("action", action)):
            stats = numeric_stats(values)
            for stat_name, stat_value in stats.items():
                meta[f"stats/{feature}/{stat_name}"] = stat_value
        output_episode_rows.append(meta)
        output_index += len(state)

    if args.dry_run:
        states = np.concatenate(all_state, axis=0)
        actions = np.concatenate(all_action, axis=0)
        print(json.dumps({"frames": len(states), "state": numeric_stats(states), "action": numeric_stats(actions)}, indent=2))
        return 0

    output_root.mkdir(parents=True)
    (output_root / "data/chunk-000").mkdir(parents=True)
    (output_root / "meta/episodes/chunk-000").mkdir(parents=True)
    combined = pa.concat_tables(output_segments)
    pq.write_table(combined, output_root / "data/chunk-000/file-000.parquet", compression="zstd")
    episode_table = pa.Table.from_pylist(output_episode_rows, schema=source_episodes.schema)
    pq.write_table(episode_table, output_root / "meta/episodes/chunk-000/file-000.parquet", compression="zstd")
    shutil.copy2(source_root / "meta/tasks.parquet", output_root / "meta/tasks.parquet")

    info = deepcopy(source_info)
    info["total_episodes"] = len(selected)
    info["total_frames"] = output_index
    info["splits"] = {"train": f"0:{len(selected)}"}
    state_names = STATE_NAMES if args.rotation_representation == "rpy" else QUAT_STATE_NAMES
    action_names = ACTION_NAMES if args.rotation_representation == "rpy" else QUAT_ACTION_NAMES
    state_shape = len(state_names)
    info["features"]["observation.state"] = {
        "dtype": "float32",
        "shape": [state_shape],
        "names": state_names,
    }
    info["features"]["action"] = {
        "dtype": "float32",
        "shape": [state_shape],
        "names": action_names,
    }
    (output_root / "meta/info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")

    stats = json.loads((source_root / "meta/stats.json").read_text(encoding="utf-8"))
    stats["observation.state"] = numeric_stats(np.concatenate(all_state, axis=0))
    stats["action"] = numeric_stats(np.concatenate(all_action, axis=0))
    (output_root / "meta/stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")

    video_links, video_link_mode = link_video_tree(source_root, output_root, args.video_link_mode)
    manifest = {
        "method": "derive absolute EEF state/action from original HDF5 eef_pose; reuse source videos",
        "rotation_representation": args.rotation_representation,
        "source_dataset": str(source_root),
        "hdf5_root": str(hdf5_root),
        "output_dataset": str(output_root),
        "source_episodes": len(selected),
        "output_episodes": len(selected),
        "output_frames": output_index,
        "state_contract": state_names,
        "action_contract": action_names,
        "gripper_calibration": {"closed_raw": 3.0, "open_raw": 1000.0},
        "workers": args.workers,
        "video_link_mode": video_link_mode,
        "video_links": video_links,
    }
    (output_root / "meta/eef_conversion_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
