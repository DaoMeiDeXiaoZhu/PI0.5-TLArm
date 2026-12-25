#!/usr/bin/env python3
"""Safely merge the four self-contained LeRobot shards under ``730``.

The source shards are read-only.  A new dataset is written to a staging
directory and renamed into place only after the official LeRobot aggregation,
the task-label repair, and structural validation all succeed.
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from lerobot.datasets.compute_stats import aggregate_stats
from lerobot.datasets.io_utils import load_stats, write_info, write_stats, write_tasks
from lerobot.datasets.lerobot_dataset import LeRobotDataset


EXPECTED_SHARDS = ("shard_00", "shard_01", "shard_02", "shard_03")
FOLD_TASK = "Fold the shorts"
# shard_01 episode309 is the one erroneous task-label record.  The first
# shard contains 334 episodes, so its merged index is 334 + 309 = 643.
BAD_LABEL_MERGED_EPISODE = 643
EXPECTED_BAD_LABEL_FRAMES = 1343


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-root",
        type=Path,
        default=Path("/home/ubuntu/lz/tcb_pi05_pipeline/730"),
        help="Directory containing shard_00 through shard_03.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path("/home/ubuntu/lz/tcb_pi05_pipeline/730/merged_lerobot_1334"),
        help="New merged dataset directory. It must not already exist.",
    )
    parser.add_argument(
        "--repo-id",
        default="local/tcb705_dual_eef_fold_shorts_1334_merged",
        help="Local LeRobot repository identifier embedded in output metadata.",
    )
    return parser.parse_args()


def load_info(root: Path) -> dict:
    with (root / "meta" / "info.json").open() as file:
        return json.load(file)


def repair_task_label(root: Path) -> None:
    """Replace the accidental shell-command task with Fold the shorts."""
    data_changed = 0
    for path in sorted((root / "data").rglob("*.parquet")):
        table = pq.read_table(path)
        frame = table.to_pandas()
        mask = frame["episode_index"].eq(BAD_LABEL_MERGED_EPISODE)
        if mask.any():
            data_changed += int(mask.sum())
            frame.loc[mask, "task_index"] = 0
            frame.to_parquet(path, index=False)
    if data_changed != EXPECTED_BAD_LABEL_FRAMES:
        raise RuntimeError(
            f"Expected {EXPECTED_BAD_LABEL_FRAMES} repaired rows in episode "
            f"{BAD_LABEL_MERGED_EPISODE}, found {data_changed}."
        )

    metadata_changed = 0
    for path in sorted((root / "meta" / "episodes").rglob("*.parquet")):
        table = pq.read_table(path)
        frame = table.to_pandas()
        mask = frame["episode_index"].eq(BAD_LABEL_MERGED_EPISODE)
        if mask.any():
            metadata_changed += int(mask.sum())
            frame.loc[mask, "tasks"] = pd.Series(
                [[FOLD_TASK]] * int(mask.sum()), index=frame.index[mask], dtype=object
            )
            frame.to_parquet(path, index=False)
    if metadata_changed != 1:
        raise RuntimeError(f"Expected one repaired metadata row, found {metadata_changed}.")

    write_tasks(
        pd.DataFrame({"task_index": [0]}, index=pd.Index([FOLD_TASK], name="task")),
        root,
    )

    info_path = root / "meta" / "info.json"
    info = json.loads(info_path.read_text())
    info["total_tasks"] = 1
    info_path.write_text(json.dumps(info, indent=2) + "\n")

    stats_path = root / "meta" / "stats.json"
    stats = json.loads(stats_path.read_text())
    total_frames = int(info["total_frames"])
    stats["task_index"] = {
        "min": [0], "max": [0], "mean": [0.0], "std": [0.0], "count": [total_frames],
        "q01": [0.0], "q10": [0.0], "q50": [0.0], "q90": [0.0], "q99": [0.0],
    }
    stats_path.write_text(json.dumps(stats, indent=2) + "\n")


def merge_without_reencoding(sources: list[Path], root: Path, repo_id: str) -> tuple[int, int]:
    """Merge data and metadata while hard-linking each immutable source video.

    The original video containers already contain complete episode ranges.
    Keeping each container intact avoids a lossy and slow re-encode.  We assign
    a unique destination file index for every source video and update episode
    references accordingly.
    """
    reference_info = load_info(sources[0])
    video_keys = [key for key, feature in reference_info["features"].items() if feature["dtype"] == "video"]
    for source in sources[1:]:
        info = load_info(source)
        for key in ("fps", "robot_type", "features"):
            if info.get(key) != reference_info.get(key):
                raise ValueError(f"{source} has incompatible {key} metadata.")

    root.mkdir(parents=True)
    (root / "data" / "chunk-000").mkdir(parents=True)
    (root / "meta" / "episodes" / "chunk-000").mkdir(parents=True)
    video_file_next = {key: 0 for key in video_keys}
    data_file_next = 0
    episode_offset = 0
    frame_offset = 0
    episode_tables: list[pd.DataFrame] = []

    for source in sources:
        source_episodes = pd.concat(
            [pq.read_table(path).to_pandas() for path in sorted((source / "meta" / "episodes").rglob("*.parquet"))],
            ignore_index=True,
        )
        source_episodes = source_episodes.sort_values("episode_index").reset_index(drop=True)

        video_maps: dict[str, dict[tuple[int, int], tuple[int, int]]] = {}
        for key in video_keys:
            chunk_col = f"videos/{key}/chunk_index"
            file_col = f"videos/{key}/file_index"
            pairs = sorted({(int(c), int(f)) for c, f in zip(source_episodes[chunk_col], source_episodes[file_col], strict=True)})
            mapping: dict[tuple[int, int], tuple[int, int]] = {}
            for source_chunk, source_file in pairs:
                source_video = source / "videos" / key / f"chunk-{source_chunk:03d}" / f"file-{source_file:03d}.mp4"
                if not source_video.is_file() or source_video.stat().st_size == 0:
                    raise FileNotFoundError(f"Missing or empty source video: {source_video}")
                target_file = video_file_next[key]
                target_video = root / "videos" / key / "chunk-000" / f"file-{target_file:03d}.mp4"
                target_video.parent.mkdir(parents=True, exist_ok=True)
                if source_video.stat().st_dev != target_video.parent.stat().st_dev:
                    raise OSError("Source and destination are on different filesystems; refusing a large video copy.")
                os.link(source_video, target_video)
                mapping[(source_chunk, source_file)] = (0, target_file)
                video_file_next[key] += 1
            video_maps[key] = mapping

        data_map: dict[tuple[int, int], tuple[int, int]] = {}
        data_pairs = sorted({(int(c), int(f)) for c, f in zip(source_episodes["data/chunk_index"], source_episodes["data/file_index"], strict=True)})
        for source_chunk, source_file in data_pairs:
            source_data = source / "data" / f"chunk-{source_chunk:03d}" / f"file-{source_file:03d}.parquet"
            if not source_data.is_file():
                raise FileNotFoundError(f"Missing source data parquet: {source_data}")
            data = pq.read_table(source_data).to_pandas()
            data["episode_index"] = data["episode_index"].astype("int64") + episode_offset
            data["index"] = data["index"].astype("int64") + frame_offset
            data["task_index"] = 0
            target_data = root / "data" / "chunk-000" / f"file-{data_file_next:03d}.parquet"
            data.to_parquet(target_data, index=False)
            data_map[(source_chunk, source_file)] = (0, data_file_next)
            data_file_next += 1

        merged_episodes = source_episodes.copy()
        merged_episodes["episode_index"] = merged_episodes["episode_index"].astype("int64") + episode_offset
        merged_episodes["dataset_from_index"] = merged_episodes["dataset_from_index"].astype("int64") + frame_offset
        merged_episodes["dataset_to_index"] = merged_episodes["dataset_to_index"].astype("int64") + frame_offset
        merged_episodes["tasks"] = [[FOLD_TASK] for _ in range(len(merged_episodes))]
        merged_episodes["meta/episodes/chunk_index"] = 0
        merged_episodes["meta/episodes/file_index"] = 0
        for source_col, target_col in (("data/chunk_index", "data/file_index"),):
            pairs = list(zip(merged_episodes[source_col], merged_episodes[target_col], strict=True))
            mapped = [data_map[(int(chunk), int(file))] for chunk, file in pairs]
            merged_episodes[source_col] = [chunk for chunk, _ in mapped]
            merged_episodes[target_col] = [file for _, file in mapped]
        for key in video_keys:
            chunk_col = f"videos/{key}/chunk_index"
            file_col = f"videos/{key}/file_index"
            mapped = [video_maps[key][(int(chunk), int(file))] for chunk, file in zip(merged_episodes[chunk_col], merged_episodes[file_col], strict=True)]
            merged_episodes[chunk_col] = [chunk for chunk, _ in mapped]
            merged_episodes[file_col] = [file for _, file in mapped]
        episode_tables.append(merged_episodes)
        episode_offset += len(source_episodes)
        frame_offset += int(source_episodes["length"].sum())

    episodes = pd.concat(episode_tables, ignore_index=True).sort_values("episode_index")
    episodes.to_parquet(root / "meta" / "episodes" / "chunk-000" / "file-000.parquet", index=False)
    write_tasks(pd.DataFrame({"task_index": [0]}, index=pd.Index([FOLD_TASK], name="task")), root)

    info = reference_info.copy()
    info.update(
        {
            "repo_id": repo_id,
            "total_episodes": episode_offset,
            "total_frames": frame_offset,
            "total_tasks": 1,
            "splits": {"train": f"0:{episode_offset}"},
        }
    )
    write_info(info, root)
    stats = aggregate_stats([load_stats(source) for source in sources])
    stats["task_index"] = {
        "min": np.array([0]), "max": np.array([0]), "mean": np.array([0.0]), "std": np.array([0.0]),
        "count": np.array([frame_offset]), "q01": np.array([0.0]), "q10": np.array([0.0]),
        "q50": np.array([0.0]), "q90": np.array([0.0]), "q99": np.array([0.0]),
    }
    write_stats(stats, root)
    shutil.copy2(sources[0] / "meta" / "eef_quaternion_contract.json", root / "meta")
    return episode_offset, frame_offset


def validate_output(root: Path, expected_episodes: int, expected_frames: int, repo_id: str) -> dict:
    info = load_info(root)
    if int(info["total_episodes"]) != expected_episodes:
        raise RuntimeError(f"info.json episodes={info['total_episodes']}, expected {expected_episodes}")
    if int(info["total_frames"]) != expected_frames:
        raise RuntimeError(f"info.json frames={info['total_frames']}, expected {expected_frames}")

    tasks = pq.read_table(root / "meta" / "tasks.parquet").to_pandas()
    if list(tasks.index) != [FOLD_TASK] or tasks["task_index"].tolist() != [0]:
        raise RuntimeError(f"Unexpected tasks.parquet: {tasks}")

    episodes = pd.concat(
        [pq.read_table(path).to_pandas() for path in sorted((root / "meta" / "episodes").rglob("*.parquet"))],
        ignore_index=True,
    ).sort_values("episode_index")
    ids = episodes["episode_index"].tolist()
    if ids != list(range(expected_episodes)):
        raise RuntimeError("Merged episode indices are not globally contiguous.")
    if any(tasks != [FOLD_TASK] for tasks in episodes["tasks"]):
        raise RuntimeError("One or more merged episodes do not have the Fold the shorts task label.")

    data = pd.concat(
        [pq.read_table(path).to_pandas() for path in sorted((root / "data").rglob("*.parquet"))],
        ignore_index=True,
    ).sort_values("index")
    if len(data) != expected_frames or data["index"].tolist() != list(range(expected_frames)):
        raise RuntimeError("Merged global frame indices are not contiguous.")
    if data["task_index"].nunique() != 1 or int(data["task_index"].iloc[0]) != 0:
        raise RuntimeError("Merged data contains an unexpected task_index.")

    lengths = data.groupby("episode_index").size().sort_index().tolist()
    if lengths != episodes["length"].tolist():
        raise RuntimeError("Per-episode frame counts do not match meta/episodes lengths.")
    if not data.groupby("episode_index")["frame_index"].apply(lambda x: x.tolist() == list(range(len(x)))).all():
        raise RuntimeError("One or more episodes have non-contiguous frame_index values.")

    video_keys = [key for key, feature in info["features"].items() if feature["dtype"] == "video"]
    for key in video_keys:
        chunk_col = f"videos/{key}/chunk_index"
        file_col = f"videos/{key}/file_index"
        start_col = f"videos/{key}/from_timestamp"
        end_col = f"videos/{key}/to_timestamp"
        for _, row in episodes.iterrows():
            path = root / "videos" / key / f"chunk-{int(row[chunk_col]):03d}" / f"file-{int(row[file_col]):03d}.mp4"
            if not path.is_file() or path.stat().st_size == 0:
                raise RuntimeError(f"Missing or empty video: {path}")
            if float(row[start_col]) > float(row[end_col]):
                raise RuntimeError(f"Invalid video timestamp range for episode {row['episode_index']} ({key})")

    # Confirms the finalized directory is accepted as a local LeRobot dataset.
    dataset = LeRobotDataset(repo_id, root=root, download_videos=False)
    if len(dataset) != expected_frames or dataset.meta.total_episodes != expected_episodes:
        raise RuntimeError("LeRobotDataset load returned inconsistent totals.")

    return {
        "total_episodes": expected_episodes,
        "total_frames": expected_frames,
        "video_files": len(list((root / "videos").rglob("*.mp4"))),
        "data_parquet_files": len(list((root / "data").rglob("*.parquet"))),
    }


def main() -> None:
    args = parse_args()
    source_root = args.source_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    staging_root = output_root.with_name(output_root.name + ".partial")
    sources = [source_root / name for name in EXPECTED_SHARDS]

    if output_root.exists() or staging_root.exists():
        raise FileExistsError(f"Refusing to overwrite existing output or staging directory: {output_root}")
    for source in sources:
        if not (source / "meta" / "info.json").is_file():
            raise FileNotFoundError(f"Missing source LeRobot metadata: {source}")

    infos = [load_info(source) for source in sources]
    expected_episodes = sum(int(info["total_episodes"]) for info in infos)
    expected_frames = sum(int(info["total_frames"]) for info in infos)
    print(f"Merging {len(sources)} source datasets: {expected_episodes} episodes, {expected_frames} frames")
    try:
        merged_episodes, merged_frames = merge_without_reencoding(sources, staging_root, args.repo_id)
        if (merged_episodes, merged_frames) != (expected_episodes, expected_frames):
            raise RuntimeError(
                f"Merge totals {(merged_episodes, merged_frames)} differ from "
                f"source totals {(expected_episodes, expected_frames)}."
            )
        report = validate_output(staging_root, expected_episodes, expected_frames, args.repo_id)
        (staging_root / "merge_manifest.json").write_text(
            json.dumps(
                {
                    "source_shards": [str(source) for source in sources],
                    "repaired_task_label": {
                        "merged_episode": BAD_LABEL_MERGED_EPISODE,
                        "replacement": FOLD_TASK,
                    },
                    "validation": report,
                },
                indent=2,
            )
            + "\n"
        )
        os.rename(staging_root, output_root)
    except Exception:
        # Preserve a failed staging directory for inspection, never touching sources.
        print(f"Merge stopped; inspect staging output if present: {staging_root}")
        raise
    print(json.dumps({"output_root": str(output_root), **report}, indent=2))


if __name__ == "__main__":
    main()
