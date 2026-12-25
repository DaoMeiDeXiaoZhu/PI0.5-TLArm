#!/usr/bin/env python3
"""Build a separate Pi0.5-ready LeRobot root with 224x224 RGB videos.

The global camera is cropped before resizing.  All cameras then use the same
``resize_with_pad_torch`` geometry as the local Pi0.5 policy: aspect ratio is
preserved and black padding fills the unused area.  Numeric LeRobot data and
metadata are hard-linked; every camera video is re-encoded into the output.

Run this only after the source LeRobot conversion has finalized.  It never
modifies the source root and publishes the output atomically after validation.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from lerobot.datasets.lerobot_dataset import LeRobotDataset


CAMERA_KEYS = (
    "observation.images.global",
    "observation.images.left_wrist",
    "observation.images.right_wrist",
)


def parse_crop(value: str) -> tuple[int, int, int, int]:
    parts = tuple(int(part.strip()) for part in value.split(","))
    if len(parts) != 4 or parts[0] < 0 or parts[1] < 0 or parts[2] <= 0 or parts[3] <= 0:
        raise ValueError("crop must be x,y,width,height")
    return parts


def video_dimensions(path: Path) -> tuple[int, int]:
    output = subprocess.check_output(
        [
            "ffprobe", "-v", "error", "-select_streams", "v:0",
            "-show_entries", "stream=width,height", "-of", "csv=p=0", str(path),
        ],
        text=True,
    ).strip()
    width, height = output.split(",")
    return int(width), int(height)


def video_packets(path: Path) -> int:
    return int(
        subprocess.check_output(
            [
                "ffprobe", "-v", "error", "-count_packets", "-select_streams", "v:0",
                "-show_entries", "stream=nb_read_packets",
                "-of", "default=nokey=1:noprint_wrappers=1", str(path),
            ],
            text=True,
        ).strip()
    )


def resize_with_pad_pi05(images: torch.Tensor, size: int) -> torch.Tensor:
    """Same geometric rule as Pi0.5's resize_with_pad_torch for float images."""
    if images.ndim != 4 or images.shape[-1] != 3:
        raise ValueError(f"expected [B,H,W,3], got {tuple(images.shape)}")
    images = images.permute(0, 3, 1, 2)
    _, _, current_height, current_width = images.shape
    ratio = max(current_width / size, current_height / size)
    resized_height = int(current_height / ratio)
    resized_width = int(current_width / ratio)
    resized = F.interpolate(
        images,
        size=(resized_height, resized_width),
        mode="bilinear",
        align_corners=False,
    ).clamp(0.0, 1.0)
    pad_h0, remainder_h = divmod(size - resized_height, 2)
    pad_h1 = pad_h0 + remainder_h
    pad_w0, remainder_w = divmod(size - resized_width, 2)
    pad_w1 = pad_w0 + remainder_w
    return F.pad(resized, (pad_w0, pad_w1, pad_h0, pad_h1), value=0.0).permute(0, 2, 3, 1)


def encode_video(
    source: Path,
    target: Path,
    *,
    crop: tuple[int, int, int, int] | None,
    size: int,
    batch_size: int,
    codec: str,
    crf: float,
    preset: str,
    device: str,
) -> None:
    source_width, source_height = video_dimensions(source)
    if crop is not None:
        x, y, width, height = crop
        if x + width > source_width or y + height > source_height:
            raise ValueError(f"crop {crop} exceeds {source_width}x{source_height}: {source}")

    target.parent.mkdir(parents=True, exist_ok=True)
    decode_command = [
        "ffmpeg", "-nostdin", "-loglevel", "error", "-hwaccel", "none", "-i", str(source),
        "-map", "0:v:0", "-an", "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ]
    encode_command = [
        "ffmpeg", "-nostdin", "-loglevel", "error", "-y",
        "-f", "rawvideo", "-pixel_format", "rgb24", "-video_size", f"{size}x{size}",
        "-framerate", "30", "-i", "-", "-map", "0:v:0", "-an", "-c:v", codec,
    ]
    if codec == "libsvtav1":
        encode_command.extend(["-svtav1-params", "lp=8"])
    encode_command.extend(["-crf", str(crf), "-preset", str(preset), "-g", "2", str(target)])
    decoder = subprocess.Popen(decode_command, stdout=subprocess.PIPE)
    encoder = subprocess.Popen(encode_command, stdin=subprocess.PIPE)
    if decoder.stdout is None or encoder.stdin is None:
        decoder.kill()
        encoder.kill()
        raise RuntimeError("failed to create ffmpeg pipe")

    def read_exact(byte_count: int) -> bytes | None:
        chunks: list[bytes] = []
        remaining = byte_count
        while remaining:
            chunk = decoder.stdout.read(remaining)
            if not chunk:
                if not chunks:
                    return None
                raise RuntimeError(f"truncated decoded frame from {source}")
            chunks.append(chunk)
            remaining -= len(chunk)
        return b"".join(chunks)

    pending: list[torch.Tensor] = []
    frame_count = 0
    frame_bytes = source_width * source_height * 3
    try:
        while True:
            encoded_frame = read_exact(frame_bytes)
            if encoded_frame is None:
                break
            frame_rgb = np.frombuffer(encoded_frame, dtype=np.uint8).reshape(source_height, source_width, 3)
            if crop is not None:
                x, y, width, height = crop
                frame_rgb = frame_rgb[y : y + height, x : x + width]
            pending.append(torch.from_numpy(frame_rgb.copy()))
            if len(pending) < batch_size:
                continue
            batch = torch.stack(pending).to(device=device, dtype=torch.float32).div_(255.0)
            output = resize_with_pad_pi05(batch, size)
            encoder.stdin.write(torch.round(output.mul(255.0)).to(torch.uint8).cpu().numpy().tobytes())
            frame_count += len(pending)
            pending.clear()
        if pending:
            batch = torch.stack(pending).to(device=device, dtype=torch.float32).div_(255.0)
            output = resize_with_pad_pi05(batch, size)
            encoder.stdin.write(torch.round(output.mul(255.0)).to(torch.uint8).cpu().numpy().tobytes())
            frame_count += len(pending)
        encoder.stdin.close()
        if decoder.wait() != 0:
            raise RuntimeError(f"ffmpeg decode failed for {source}")
        if encoder.wait() != 0:
            raise RuntimeError(f"ffmpeg encode failed for {source}")
    except Exception:
        decoder.kill()
        encoder.kill()
        decoder.wait()
        encoder.wait()
        target.unlink(missing_ok=True)
        raise
    if frame_count == 0:
        raise RuntimeError(f"no frames decoded from {source}")


def is_completed_video(source: Path, target: Path, size: int) -> bool:
    if not target.is_file() or target.stat().st_size == 0:
        return False
    try:
        return video_dimensions(target) == (size, size) and video_packets(target) == video_packets(source)
    except (OSError, subprocess.CalledProcessError, ValueError):
        return False


def hardlink_nonvideo_tree(source: Path, staging: Path) -> None:
    for path in source.rglob("*"):
        relative = path.relative_to(source)
        relative_text = relative.as_posix()
        if relative_text.startswith("videos/") or relative_text == "meta/info.json":
            continue
        destination = staging / relative
        if path.is_dir():
            destination.mkdir(parents=True, exist_ok=True)
        elif path.is_file():
            destination.parent.mkdir(parents=True, exist_ok=True)
            if path.stat().st_dev != destination.parent.stat().st_dev:
                raise OSError("source and output must be on the same filesystem for hard links")
            os.link(path, destination)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--repo-id", required=True)
    parser.add_argument("--global-crop", default="0,140,640,340")
    parser.add_argument("--image-size", type=int, default=224)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--torch-threads", type=int, default=4, help="CPU threads shared by Pi0.5 resize")
    parser.add_argument("--device", default="cpu", help="cpu or cuda; use one worker with cuda")
    parser.add_argument("--video-codec", default="libsvtav1")
    parser.add_argument("--video-crf", type=float, default=30.0)
    parser.add_argument("--video-preset", default="10")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source = args.source_root.expanduser().resolve()
    output = args.output_root.expanduser().resolve()
    staging = output.with_name(output.name + ".partial")
    crop = parse_crop(args.global_crop)
    if args.image_size <= 0 or args.workers <= 0 or args.batch_size <= 0 or args.torch_threads <= 0:
        raise ValueError("image size, workers, batch size, and torch threads must be positive")
    if args.device.startswith("cuda") and args.workers != 1:
        raise ValueError("use --workers 1 with --device cuda to avoid competing CUDA encoders")
    if output.exists():
        raise FileExistsError(f"refusing to overwrite existing output: {output}")
    if not (source / "meta" / "info.json").is_file():
        raise FileNotFoundError(f"not a LeRobot root: {source}")
    torch.set_num_threads(args.torch_threads)
    torch.set_num_interop_threads(1)

    info = json.loads((source / "meta" / "info.json").read_text())
    for key in CAMERA_KEYS:
        if key not in info["features"]:
            raise KeyError(f"missing camera feature {key}")
    source_width, source_height = info["features"][CAMERA_KEYS[0]]["shape"][1::-1]
    x, y, width, height = crop
    if x + width > source_width or y + height > source_height:
        raise ValueError(f"global crop {crop} exceeds source {source_width}x{source_height}")

    if not staging.exists():
        staging.mkdir(parents=True)
        hardlink_nonvideo_tree(source, staging)
        (staging / "meta").mkdir(parents=True, exist_ok=True)
        shutil.copy2(source / "meta" / "info.json", staging / "meta" / "info.json")
    else:
        print(f"resuming staging directory: {staging}", flush=True)

    jobs: list[tuple[str, Path, Path, tuple[int, int, int, int] | None]] = []
    for key in CAMERA_KEYS:
        for source_video in sorted((source / "videos" / key).rglob("*.mp4")):
            target_video = staging / source_video.relative_to(source)
            if is_completed_video(source_video, target_video, args.image_size):
                continue
            target_video.unlink(missing_ok=True)
            jobs.append((key, source_video, target_video, crop if key == CAMERA_KEYS[0] else None))
    if not jobs:
        print("all videos already encoded in staging", flush=True)
    else:
        print(f"encoding {len(jobs)} camera videos to {args.image_size}x{args.image_size}", flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [
                pool.submit(
                    encode_video, source_video, target_video, crop=job_crop,
                    size=args.image_size, batch_size=args.batch_size, codec=args.video_codec,
                    crf=args.video_crf, preset=args.video_preset, device=args.device,
                )
                for _, source_video, target_video, job_crop in jobs
            ]
            for completed, future in enumerate(concurrent.futures.as_completed(futures), start=1):
                future.result()
                if completed % 10 == 0 or completed == len(futures):
                    print(f"encoded {completed}/{len(jobs)} videos", flush=True)

    for key in CAMERA_KEYS:
        info["features"][key]["shape"] = [args.image_size, args.image_size, 3]
        video_info = info["features"][key].setdefault("info", {})
        video_info["video.height"] = args.image_size
        video_info["video.width"] = args.image_size
    info["repo_id"] = args.repo_id
    (staging / "meta" / "info.json").write_text(json.dumps(info, indent=2) + "\n")

    episodes_file = next((staging / "meta" / "episodes").rglob("*.parquet"))
    episodes = pq.read_table(episodes_file).to_pandas()
    for key in CAMERA_KEYS:
        for _, row in episodes.iterrows():
            video = staging / "videos" / key / f"chunk-{int(row[f'videos/{key}/chunk_index']):03d}" / f"file-{int(row[f'videos/{key}/file_index']):03d}.mp4"
            if not video.is_file() or video.stat().st_size == 0:
                raise RuntimeError(f"missing output video: {video}")

    output_videos = sorted((staging / "videos").rglob("*.mp4"))
    print(f"validating {len(output_videos)} videos", flush=True)
    for video in output_videos:
        if video_dimensions(video) != (args.image_size, args.image_size):
            raise RuntimeError(f"wrong dimensions: {video}")
        source_video = source / video.relative_to(staging)
        if video_packets(video) != video_packets(source_video):
            raise RuntimeError(f"packet-count mismatch: {video}")

    dataset = LeRobotDataset(args.repo_id, root=staging, download_videos=False)
    if len(dataset) != int(info["total_frames"]):
        raise RuntimeError("LeRobotDataset frame count differs from metadata")
    manifest = {
        "source_root": str(source),
        "global_crop": {"x": x, "y": y, "width": width, "height": height},
        "image_size": args.image_size,
        "resize": "Pi0.5 resize_with_pad_torch geometry, then uint8 video encoding",
        "total_episodes": int(info["total_episodes"]),
        "total_frames": int(info["total_frames"]),
    }
    (staging / "pi05_224_preprocess_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    os.rename(staging, output)
    print(json.dumps({"output_root": str(output), **manifest}, indent=2))


if __name__ == "__main__":
    main()
