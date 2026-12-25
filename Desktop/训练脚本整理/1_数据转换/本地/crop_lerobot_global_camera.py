#!/usr/bin/env python3
"""Create a separately stored LeRobot dataset with only global-camera video cropped."""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
from pathlib import Path

import pyarrow.parquet as pq
from lerobot.datasets.lerobot_dataset import LeRobotDataset


GLOBAL_KEY = "observation.images.global"


def parse_crop(value: str) -> tuple[int, int, int, int]:
    parts = tuple(int(part.strip()) for part in value.split(","))
    if len(parts) != 4 or parts[0] < 0 or parts[1] < 0 or parts[2] <= 0 or parts[3] <= 0:
        raise ValueError("crop must be x,y,width,height")
    return parts


def video_dimensions(path: Path) -> tuple[int, int]:
    command = [
        "ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height",
        "-of", "csv=p=0", str(path),
    ]
    width, height = subprocess.check_output(command, text=True).strip().split(",")
    return int(width), int(height)


def video_packets(path: Path) -> int:
    command = [
        "ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0",
        "-show_entries", "stream=nb_read_packets", "-of", "default=nokey=1:noprint_wrappers=1", str(path),
    ]
    return int(subprocess.check_output(command, text=True).strip())


def crop_one(source: Path, target: Path, crop: tuple[int, int, int, int]) -> Path:
    x, y, width, height = crop
    target.parent.mkdir(parents=True, exist_ok=True)
    command = [
        "ffmpeg", "-nostdin", "-loglevel", "error", "-y", "-i", str(source),
        "-map", "0:v:0", "-an", "-vf", f"crop={width}:{height}:{x}:{y}",
        "-c:v", "libsvtav1", "-svtav1-params", "lp=8", "-crf", "30", "-preset", "10", "-g", "2", str(target),
    ]
    subprocess.run(command, check=True)
    return target


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--source-root", type=Path,
        default=Path("/home/ubuntu/lz/tcb_pi05_pipeline/730/merged_lerobot_1334"),
    )
    parser.add_argument(
        "--output-root", type=Path,
        default=Path("/home/ubuntu/lz/tcb_pi05_pipeline/730/merged_lerobot_1334_global_crop_0_140_640_340"),
    )
    parser.add_argument("--crop", default="0,140,640,340")
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--repo-id", default="local/tcb705_dual_eef_fold_shorts_1334_global_crop")
    return parser.parse_args()


def hardlink_tree(source: Path, target: Path, skip_prefix: str, skip_files: set[str]) -> None:
    for path in source.rglob("*"):
        relative = path.relative_to(source)
        relative_text = relative.as_posix()
        if relative_text.startswith(skip_prefix) or relative_text in skip_files:
            continue
        destination = target / relative
        if path.is_dir():
            destination.mkdir(parents=True, exist_ok=True)
        elif path.is_file():
            destination.parent.mkdir(parents=True, exist_ok=True)
            if path.stat().st_dev != destination.parent.stat().st_dev:
                raise OSError("Source and target must be on the same filesystem for safe hard links.")
            os.link(path, destination)


def main() -> None:
    args = parse_args()
    source = args.source_root.expanduser().resolve()
    output = args.output_root.expanduser().resolve()
    staging = output.with_name(output.name + ".partial")
    crop = parse_crop(args.crop)
    if args.workers <= 0:
        raise ValueError("workers must be positive")
    if output.exists():
        raise FileExistsError(f"Refusing to overwrite existing output: {output}")
    if not (source / "meta" / "info.json").is_file():
        raise FileNotFoundError(f"Not a LeRobot root: {source}")

    info = json.loads((source / "meta" / "info.json").read_text())
    source_width, source_height = info["features"][GLOBAL_KEY]["shape"][1::-1]
    x, y, width, height = crop
    if x + width > source_width or y + height > source_height:
        raise ValueError(f"Crop {crop} exceeds source global video size {(source_width, source_height)}")

    try:
        global_videos = sorted((source / "videos" / GLOBAL_KEY).rglob("*.mp4"))
        if not global_videos:
            raise RuntimeError("No global-camera videos found")
        if not staging.exists():
            staging.mkdir(parents=True)
            # All non-global assets remain immutable and are shared, not copied.
            hardlink_tree(source, staging, f"videos/{GLOBAL_KEY}/", {"meta/info.json"})
            (staging / "meta").mkdir(parents=True, exist_ok=True)
            shutil.copy2(source / "meta" / "info.json", staging / "meta" / "info.json")
        else:
            print(f"Resuming existing staging directory: {staging}", flush=True)

        pending_videos = [
            video for video in global_videos
            if not (staging / video.relative_to(source)).is_file()
            or (staging / video.relative_to(source)).stat().st_size == 0
        ]
        print(
            f"Cropping {len(pending_videos)}/{len(global_videos)} global videos "
            f"from {source_width}x{source_height} to {width}x{height}",
            flush=True,
        )
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(crop_one, video, staging / video.relative_to(source), crop) for video in pending_videos]
            for completed, future in enumerate(concurrent.futures.as_completed(futures), start=1):
                future.result()
                if completed % 10 == 0 or completed == len(futures):
                    print(f"cropped {completed}/{len(pending_videos)} pending global videos", flush=True)

        info["repo_id"] = args.repo_id
        info["features"][GLOBAL_KEY]["shape"] = [height, width, 3]
        video_info = info["features"][GLOBAL_KEY]["info"]
        video_info["video.height"] = height
        video_info["video.width"] = width
        (staging / "meta" / "info.json").write_text(json.dumps(info, indent=2) + "\n")

        episodes = pq.read_table(next((staging / "meta" / "episodes").rglob("*.parquet"))).to_pandas()
        for _, row in episodes.iterrows():
            video = staging / "videos" / GLOBAL_KEY / f"chunk-{int(row[f'videos/{GLOBAL_KEY}/chunk_index']):03d}" / f"file-{int(row[f'videos/{GLOBAL_KEY}/file_index']):03d}.mp4"
            if not video.is_file() or video.stat().st_size == 0:
                raise RuntimeError(f"Missing cropped global video: {video}")

        def validate_video(source_video: Path) -> None:
            cropped_video = staging / source_video.relative_to(source)
            if video_dimensions(cropped_video) != (width, height):
                raise RuntimeError(f"Wrong crop dimensions: {cropped_video}")
            # Packet counting reads container indexes without decoding every frame.
            # AV1 encodes one video packet per frame here, so this detects truncation/drops.
            if video_packets(cropped_video) != video_packets(source_video):
                raise RuntimeError(f"Packet-count mismatch after crop: {source_video}")

        print(f"Fast-validating {len(global_videos)} global videos with {args.workers} workers", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(validate_video, video) for video in global_videos]
            for completed, future in enumerate(concurrent.futures.as_completed(futures), start=1):
                future.result()
                if completed % 10 == 0 or completed == len(futures):
                    print(f"validated {completed}/{len(futures)} global videos", flush=True)

        dataset = LeRobotDataset(args.repo_id, root=staging, download_videos=False)
        if len(dataset) != int(info["total_frames"]):
            raise RuntimeError("LeRobotDataset length differs from info.json")
        manifest = {
            "source_root": str(source), "crop": {"x": x, "y": y, "width": width, "height": height},
            "global_videos": len(global_videos), "total_episodes": int(info["total_episodes"]),
            "total_frames": int(info["total_frames"]), "validation": "passed (parallel dimensions and packet counts)",
        }
        (staging / "global_crop_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        os.rename(staging, output)
        print(json.dumps({"output_root": str(output), **manifest}, indent=2))
    except Exception:
        print(f"Crop stopped; source is unchanged and staging remains at {staging}")
        raise


if __name__ == "__main__":
    main()
