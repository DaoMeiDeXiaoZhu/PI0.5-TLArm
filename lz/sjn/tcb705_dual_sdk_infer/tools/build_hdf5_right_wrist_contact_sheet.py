#!/usr/bin/env python3
"""Render one camera stream from two UMI HDF5 episodes into one audit image.

This is read-only with respect to the HDF5 inputs.  It is intended for checking
whether two collection configurations have the same camera orientation before
mixing them in a LeRobot conversion.
"""

from __future__ import annotations

import argparse
import base64
import os
import tempfile
from pathlib import Path

import cv2
import h5py
import numpy as np


DEFAULT_CAMERA_KEY = "cameraColor/right_wrist_camera"


def read_video_frames(hdf5_path: Path, camera_key: str, requested_indices: list[int]) -> tuple[list[np.ndarray], int]:
    with h5py.File(hdf5_path, "r") as h5:
        if camera_key not in h5:
            raise KeyError(f"missing {camera_key}: {hdf5_path}")
        encoded = h5[camera_key][()]
    if isinstance(encoded, bytes):
        encoded = encoded.decode("utf-8")
    if isinstance(encoded, np.ndarray):
        encoded = encoded.item()
    if "," in encoded:
        encoded = encoded.split(",", 1)[1]
    payload = base64.b64decode(encoded, validate=True)
    fd, temp_name = tempfile.mkstemp(prefix="right-wrist-audit-", suffix=".mp4")
    try:
        with os.fdopen(fd, "wb") as out:
            out.write(payload)
        capture = cv2.VideoCapture(temp_name)
        if not capture.isOpened():
            raise RuntimeError(f"cannot decode camera video: {hdf5_path}")
        count = int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
        if count < 1:
            raise RuntimeError(f"camera video has no frames: {hdf5_path}")
        frames: list[np.ndarray] = []
        for index in requested_indices:
            capture.set(cv2.CAP_PROP_POS_FRAMES, min(max(index, 0), count - 1))
            ok, frame = capture.read()
            if not ok or frame is None:
                raise RuntimeError(f"cannot decode camera frame {index}: {hdf5_path}")
            frames.append(frame)
        capture.release()
        return frames, count
    finally:
        Path(temp_name).unlink(missing_ok=True)


def panel(frame: np.ndarray, title: str, output_width: int, output_height: int) -> np.ndarray:
    scale = min(output_width / frame.shape[1], output_height / frame.shape[0])
    resized = cv2.resize(frame, (round(frame.shape[1] * scale), round(frame.shape[0] * scale)), interpolation=cv2.INTER_AREA)
    canvas = np.zeros((output_height + 36, output_width, 3), dtype=np.uint8)
    y = 36 + (output_height - resized.shape[0]) // 2
    x = (output_width - resized.shape[1]) // 2
    canvas[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
    cv2.putText(canvas, title, (12, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (0, 255, 0), 2, cv2.LINE_AA)
    return canvas


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--converted", type=Path, required=True, help="HDF5 from the -90 to +90 converted set")
    parser.add_argument("--original", type=Path, required=True, help="HDF5 from the native +90 set")
    parser.add_argument("--camera-key", default=DEFAULT_CAMERA_KEY, help=f"embedded HDF5 camera key (default: {DEFAULT_CAMERA_KEY})")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--width", type=int, default=640)
    parser.add_argument("--height", type=int, default=480)
    args = parser.parse_args()
    if args.width < 1 or args.height < 1:
        raise ValueError("width and height must be positive")

    # Ask each source for its own beginning, middle, and final frame.
    _first_probe, first_count = read_video_frames(args.converted, args.camera_key, [0])
    _second_probe, second_count = read_video_frames(args.original, args.camera_key, [0])
    # Re-read at actual proportional positions; the first decoding above reports frame counts.
    fractions = [0.0, 0.5, 1.0]
    first_indices = [round((first_count - 1) * x) for x in fractions]
    second_indices = [round((second_count - 1) * x) for x in fractions]
    first_frames, _ = read_video_frames(args.converted, args.camera_key, first_indices)
    second_frames, _ = read_video_frames(args.original, args.camera_key, second_indices)

    rows = []
    for label, frames, indices, path in (
        ("CONVERTED -90 to +90", first_frames, first_indices, args.converted),
        ("NATIVE +90 ORIGINAL", second_frames, second_indices, args.original),
    ):
        header = np.zeros((42, args.width * 3, 3), dtype=np.uint8)
        cv2.putText(header, f"{label}: {path.parent.parent.name}/{path.parent.name}", (12, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 220, 255), 2, cv2.LINE_AA)
        tiles = [panel(frame, f"frame {index}", args.width, args.height) for frame, index in zip(frames, indices, strict=True)]
        rows.append(np.vstack((header, np.hstack(tiles))))
    output = np.vstack(rows)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(args.output), output):
        raise RuntimeError(f"failed to write {args.output}")
    print(f"wrote={args.output}")
    print(f"camera_key={args.camera_key}")
    print(f"converted_frames={first_count} sampled={first_indices}")
    print(f"original_frames={second_count} sampled={second_indices}")


if __name__ == "__main__":
    main()
