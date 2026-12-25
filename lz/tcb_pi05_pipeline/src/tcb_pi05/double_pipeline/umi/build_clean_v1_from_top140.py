#!/usr/bin/env python3
"""Derive clean_v1 from the audited top140 dataset while reusing its video files."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import os
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.dataset as pads
import pyarrow.parquet as pq


EXPECTED_TASK = "Fold the shorts"
VIDEO_KEYS = (
    "observation.images.global",
    "observation.images.left_wrist",
    "observation.images.right_wrist",
)
QUANTILES = {"q01": 0.01, "q10": 0.10, "q50": 0.50, "q90": 0.90, "q99": 0.99}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_episode_table(root: Path) -> pa.Table:
    files = sorted((root / "meta/episodes").rglob("*.parquet"))
    if not files:
        raise FileNotFoundError(root / "meta/episodes")
    return pa.concat_tables([pq.read_table(path) for path in files])


def replace_column(table: pa.Table, name: str, values: Any) -> pa.Table:
    index = table.schema.get_field_index(name)
    return table.set_column(index, name, pa.array(values, type=table.schema.field(index).type))


def numeric_stats(values: np.ndarray) -> dict[str, Any]:
    def list_value(value: Any) -> list[Any]:
        return np.atleast_1d(value).tolist()

    result = {
        "min": list_value(np.min(values, axis=0)),
        "max": list_value(np.max(values, axis=0)),
        "mean": list_value(np.mean(values, axis=0)),
        "std": list_value(np.std(values, axis=0)),
        "count": [len(values)],
    }
    for name, quantile in QUANTILES.items():
        result[name] = list_value(np.quantile(values, quantile, axis=0))
    return result


def episode_stats_row(template: dict[str, Any], segment: pa.Table) -> dict[str, Any]:
    row = dict(template)
    cache: dict[str, dict[str, Any]] = {}
    for column in template:
        if not column.startswith("stats/"):
            continue
        feature, stat = column.removeprefix("stats/").rsplit("/", 1)
        if feature in VIDEO_KEYS or feature not in segment.column_names:
            continue
        if feature not in cache:
            cache[feature] = numeric_stats(np.asarray(segment[feature].to_pylist(), dtype=np.float64))
        row[column] = cache[feature][stat]
    return row


def link_video_tree(source_root: Path, output_root: Path, mode: str) -> int:
    count = 0
    for source in sorted(source_root.rglob("*.mp4")):
        relative = source.relative_to(source_root)
        target = output_root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        if mode == "hardlink":
            os.link(source, target)
        else:
            target.symlink_to(source)
        count += 1
    return count


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--source-map", type=Path, required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--max-joint-step-deg", type=float, default=5.1)
    parser.add_argument("--leading-motion-threshold-rad", type=float, default=1e-6)
    parser.add_argument("--min-segment-transitions", type=int, default=50)
    parser.add_argument("--video-link-mode", choices=("hardlink", "symlink"), default="hardlink")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    source_root = args.source_root.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    source_map_path = args.source_map.expanduser().resolve()
    if output_root.exists():
        raise FileExistsError(f"refusing to overwrite: {output_root}")
    if not (source_root / "meta/info.json").is_file():
        raise FileNotFoundError(source_root / "meta/info.json")

    info_path = source_root / "meta/info.json"
    source_info = json.loads(info_path.read_text(encoding="utf-8"))
    if source_info["features"]["observation.images.global"]["shape"] != [340, 640, 3]:
        raise RuntimeError("source is not the audited 340x640 global top140 dataset")
    tasks = pq.read_table(source_root / "meta/tasks.parquet").to_pylist()
    if sorted({str(row["task"]) for row in tasks}) != [EXPECTED_TASK]:
        raise RuntimeError(f"source task must be exactly {EXPECTED_TASK!r}")

    with source_map_path.open(newline="", encoding="utf-8") as handle:
        source_by_episode = {int(row["episode"]): row["raw_hdf5"] for row in csv.DictReader(handle)}
    source_episodes = read_episode_table(source_root)
    source_episode_rows = {int(row["episode_index"]): row for row in source_episodes.to_pylist()}
    if set(source_episode_rows) != set(source_by_episode):
        raise RuntimeError("source-map episode indices do not match source dataset")

    source_data = pads.dataset(source_root / "data", format="parquet").to_table()
    old_indices = np.asarray(source_data["index"].to_numpy(), dtype=np.int64)
    if not np.array_equal(old_indices, np.arange(len(source_data))):
        raise RuntimeError("source parquet rows are not in global index order")

    threshold_rad = math.radians(args.max_joint_step_deg)
    segments: list[pa.Table] = []
    episode_rows: list[dict[str, Any]] = []
    provenance: list[dict[str, Any]] = []
    output_episode = 0
    output_index = 0
    total_unsafe = total_trimmed = total_short = 0

    for old_episode in sorted(source_episode_rows):
        old_meta = source_episode_rows[old_episode]
        source_path = str(Path(source_by_episode[old_episode]).resolve())
        offset = int(old_meta["dataset_from_index"])
        length = int(old_meta["length"])
        episode = source_data.slice(offset, length)
        delta = np.asarray(episode["debug.joint_delta_rad"].to_pylist(), dtype=np.float64)
        moving = np.flatnonzero(np.max(np.abs(delta), axis=1) > args.leading_motion_threshold_rad)
        if len(moving) == 0:
            total_trimmed += length
            continue
        start = int(moving[0])
        total_trimmed += start
        unsafe = np.max(np.abs(delta), axis=1) > threshold_rad
        total_unsafe += int(np.sum(unsafe[start:]))

        ranges: list[tuple[int, int, str]] = []
        segment_start = start
        for index in np.flatnonzero(unsafe[start:]) + start:
            ranges.append((segment_start, int(index), "unsafe_transition"))
            segment_start = int(index) + 1
        ranges.append((segment_start, length, "source_episode_end"))

        for segment_start, segment_stop, reason in ranges:
            segment_length = segment_stop - segment_start
            record = {
                "source_hdf5": source_path,
                "source_lerobot_episode": old_episode,
                "source_start_transition": segment_start,
                "source_stop_transition_exclusive": segment_stop,
                "transitions": segment_length,
                "boundary_reason": reason,
                "task": EXPECTED_TASK,
                "saved": segment_length >= args.min_segment_transitions,
                "output_episode": None,
            }
            if segment_length < args.min_segment_transitions:
                total_short += max(segment_length, 0)
                provenance.append(record)
                continue

            segment = episode.slice(segment_start, segment_length)
            segment = replace_column(segment, "episode_index", np.full(segment_length, output_episode))
            segment = replace_column(segment, "frame_index", np.arange(segment_length))
            segment = replace_column(segment, "index", np.arange(output_index, output_index + segment_length))
            segment = replace_column(segment, "timestamp", np.arange(segment_length) / float(source_info["fps"]))
            segment = replace_column(segment, "task_index", np.zeros(segment_length, dtype=np.int64))
            segments.append(segment)

            row = episode_stats_row(old_meta, segment)
            row.update(
                {
                    "episode_index": output_episode,
                    "tasks": [EXPECTED_TASK],
                    "length": segment_length,
                    "data/chunk_index": 0,
                    "data/file_index": 0,
                    "dataset_from_index": output_index,
                    "dataset_to_index": output_index + segment_length,
                    "meta/episodes/chunk_index": 0,
                    "meta/episodes/file_index": 0,
                }
            )
            for video_key in VIDEO_KEYS:
                prefix = f"videos/{video_key}"
                source_from = float(old_meta[f"{prefix}/from_timestamp"])
                row[f"{prefix}/from_timestamp"] = source_from + segment_start / float(source_info["fps"])
                row[f"{prefix}/to_timestamp"] = source_from + segment_stop / float(source_info["fps"])
            episode_rows.append(row)
            record["output_episode"] = output_episode
            provenance.append(record)
            output_episode += 1
            output_index += segment_length

    if not segments:
        raise RuntimeError("no output segments were retained")
    output_root.mkdir(parents=True)
    (output_root / "data/chunk-000").mkdir(parents=True)
    (output_root / "meta/episodes/chunk-000").mkdir(parents=True)
    combined = pa.concat_tables(segments)
    pq.write_table(combined, output_root / "data/chunk-000/file-000.parquet", compression="zstd")
    episode_table = pa.Table.from_pylist(episode_rows, schema=source_episodes.schema)
    pq.write_table(episode_table, output_root / "meta/episodes/chunk-000/file-000.parquet", compression="zstd")
    shutil.copy2(source_root / "meta/tasks.parquet", output_root / "meta/tasks.parquet")
    shutil.copy2(source_root / "meta/stats.json", output_root / "meta/stats.json")
    video_links = link_video_tree(source_root / "videos", output_root / "videos", args.video_link_mode)

    info = dict(source_info)
    info.update(
        {
            "total_episodes": output_episode,
            "total_frames": output_index,
            "total_tasks": 1,
            "splits": {"train": f"0:{output_episode}"},
        }
    )
    (output_root / "meta/info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
    with (output_root / "meta/conversion_provenance.jsonl").open("w", encoding="utf-8") as handle:
        for record in provenance:
            handle.write(json.dumps(record) + "\n")
    manifest = {
        "created_at": datetime.now().astimezone().isoformat(),
        "method": f"filter audited top140 parquet and {args.video_link_mode} immutable video files",
        "source_root": str(source_root),
        "source_info_sha256": sha256(info_path),
        "source_map": str(source_map_path),
        "source_episodes": len(source_episode_rows),
        "output_episodes": output_episode,
        "output_frames": output_index,
        "trimmed_leading_transitions": total_trimmed,
        "unsafe_transitions_removed": total_unsafe,
        "short_segment_transitions_discarded": total_short,
        "video_link_mode": args.video_link_mode,
        "video_links": video_links,
        "global_image_shape": info["features"]["observation.images.global"]["shape"],
    }
    (output_root / "meta/reuse_build_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
