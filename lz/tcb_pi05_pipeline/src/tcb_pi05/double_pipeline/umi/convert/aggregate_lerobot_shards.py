#!/usr/bin/env python3
"""Merge N LeRobot v3 shard datasets (produced by parallel runs of
convert_to_lerobot_v3_eef_quaternion_2.py --num-shards N --shard-index i)
into a single LeRobot v3 dataset.

LeRobotDataset writes must be serial, so parallel conversion is done by having
each of the N worker processes/terminals write its own independent shard
dataset. This script then concatenates those shards on disk (parquet + mp4
concatenation, index/timestamp remapping) using LeRobot's own
`lerobot.datasets.aggregate.aggregate_datasets`, the same mechanism LeRobot
uses to aggregate SLURM-sharded ports (see examples/port_datasets/slurm_aggregate_shards.py
upstream). No frames are re-decoded or re-encoded; this is a metadata/file merge.

Expected shard layout (matches run_parallel_convert.sh):

    {shards_dir}/shard_00/
    {shards_dir}/shard_01/
    ...

Each shard directory must be a valid LeRobot v3 dataset root (has meta/info.json).
Shards with no episodes (converter exits early and never creates the root) are
skipped automatically.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

COMBINED_PYTHON = "/home/ubuntu/miniconda3/envs/tl_lerobot/bin/python"
REQUIRED_LD_DIR = "/home/ubuntu/miniconda3/envs/tcb705/lib"
ROS_DISTRO = os.environ.get("SPACEMOUSE_ROS_DISTRO") or os.environ.get("ROS_DISTRO") or "jazzy"
ROS_LIB_DIR = Path(f"/opt/ros/{ROS_DISTRO}") / "lib"


def ensure_runtime() -> None:
    current_python = os.path.realpath(sys.executable)
    target_python = os.path.realpath(COMBINED_PYTHON)
    current_ld = os.environ.get("LD_LIBRARY_PATH", "")
    required = [REQUIRED_LD_DIR]
    if ROS_LIB_DIR.is_dir():
        required.append(str(ROS_LIB_DIR))
    if current_python == target_python and all(path in current_ld for path in required):
        return
    if not os.path.exists(COMBINED_PYTHON):
        return
    env = os.environ.copy()
    parts = [part for part in current_ld.split(":") if part]
    env["LD_LIBRARY_PATH"] = ":".join([path for path in required if path not in parts] + parts)
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONPATH", None)
    os.execvpe(COMBINED_PYTHON, [COMBINED_PYTHON, *sys.argv], env)


ensure_runtime()

from lerobot.datasets.aggregate import aggregate_datasets  # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata  # noqa: E402


def discover_shard_roots(shards_dir: Path, num_shards: int | None) -> list[Path]:
    if num_shards is not None:
        candidates = [shards_dir / f"shard_{index:02d}" for index in range(num_shards)]
    else:
        candidates = sorted(p for p in shards_dir.glob("shard_*") if p.is_dir())
    roots = []
    for candidate in candidates:
        info_path = candidate / "meta" / "info.json"
        if not info_path.exists():
            print(f"skip {candidate}: no meta/info.json (empty shard or not yet converted)")
            continue
        roots.append(candidate)
    return roots


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--shards-dir", help="parent directory containing shard_00, shard_01, ... subdirectories")
    parser.add_argument("--shard-root", nargs="*", help="explicit shard dataset root path(s); overrides --shards-dir")
    parser.add_argument("--num-shards", type=int, default=None, help="expected shard count when using --shards-dir")
    parser.add_argument("--aggr-root", required=True, help="output LeRobot v3 dataset root")
    parser.add_argument("--aggr-repo-id", required=True, help="output dataset repo id")
    parser.add_argument("--data-files-size-in-mb", type=int, default=None)
    parser.add_argument("--video-files-size-in-mb", type=int, default=None)
    parser.add_argument("--chunk-size", type=int, default=None)
    parser.add_argument("--no-concatenate-videos", action="store_true", help="keep one mp4 per source file instead of packing into shards")
    parser.add_argument("--no-concatenate-data", action="store_true", help="keep one parquet per source file instead of packing into shards")
    return parser


def main() -> int:
    args = build_parser().parse_args()

    if args.shard_root:
        shard_roots = [Path(p).expanduser().resolve() for p in args.shard_root]
        missing = [p for p in shard_roots if not (p / "meta" / "info.json").exists()]
        if missing:
            raise RuntimeError(f"not valid LeRobot dataset roots (missing meta/info.json): {missing}")
    elif args.shards_dir:
        shard_roots = discover_shard_roots(Path(args.shards_dir).expanduser().resolve(), args.num_shards)
    else:
        raise ValueError("either --shard-root or --shards-dir is required")

    if not shard_roots:
        raise RuntimeError("no valid shard dataset roots found")

    aggr_root = Path(args.aggr_root).expanduser().resolve()
    if aggr_root.exists() and any(aggr_root.iterdir()):
        raise RuntimeError(f"--aggr-root already exists and is not empty: {aggr_root}")

    repo_ids = [f"local/shard-{index:02d}" for index in range(len(shard_roots))]

    total_source_episodes = total_source_frames = 0
    for repo_id, root in zip(repo_ids, shard_roots, strict=True):
        meta = LeRobotDatasetMetadata(repo_id, root=root)
        total_source_episodes += meta.total_episodes
        total_source_frames += meta.total_frames
        print(f"{root}: episodes={meta.total_episodes} frames={meta.total_frames}")

    print(f"merging {len(shard_roots)} shard(s): total episodes={total_source_episodes} total frames={total_source_frames}")
    print(f"output: root={aggr_root} repo_id={args.aggr_repo_id}")

    aggregate_datasets(
        repo_ids=repo_ids,
        aggr_repo_id=str(args.aggr_repo_id),
        roots=shard_roots,
        aggr_root=aggr_root,
        data_files_size_in_mb=args.data_files_size_in_mb,
        video_files_size_in_mb=args.video_files_size_in_mb,
        chunk_size=args.chunk_size,
        concatenate_videos=not args.no_concatenate_videos,
        concatenate_data=not args.no_concatenate_data,
    )

    result_meta = LeRobotDatasetMetadata(str(args.aggr_repo_id), root=aggr_root)
    print(f"done: episodes={result_meta.total_episodes} frames={result_meta.total_frames}")
    if result_meta.total_episodes != total_source_episodes or result_meta.total_frames != total_source_frames:
        raise RuntimeError(
            "aggregated counts do not match source shards: "
            f"got episodes={result_meta.total_episodes} frames={result_meta.total_frames}, "
            f"expected episodes={total_source_episodes} frames={total_source_frames}"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
