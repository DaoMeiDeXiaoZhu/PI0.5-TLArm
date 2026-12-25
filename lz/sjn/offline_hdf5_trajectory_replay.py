#!/usr/bin/env python3
"""Render a dual-arm HDF5 episode into a video without ROS or robot motion.

The input is a UMI ``data.hdf5`` file containing the three base64 MP4 streams
and ``eef_pose``.  The output always includes the recorded global/left-wrist/
right-wrist images plus a local-frame trajectory panel.  If a global-camera
calibration JSON is supplied, the recorded left/right EEF trajectories are
also projected directly onto the global camera image.

No ROS node, network connection, robot SDK, or control topic is used.
"""

from __future__ import annotations

import argparse
import base64
import json
from pathlib import Path
import tempfile
from typing import Any

import cv2
import h5py
import numpy as np
from scipy.spatial.transform import Rotation


CAMERA_KEYS = {
    "global": "cameraColor/global_camera",
    "left_wrist": "cameraColor/left_wrist_camera",
    "right_wrist": "cameraColor/right_wrist_camera",
}
LEFT_COLOR = (45, 75, 235)  # BGR red
RIGHT_COLOR = (235, 130, 35)  # BGR blue
GT_COLOR = (65, 210, 65)


def scalar_text(value: Any) -> str:
    """Decode an h5py scalar that may be bytes, numpy bytes, or str."""
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.bytes_):
        return bytes(value).decode("utf-8")
    if isinstance(value, str):
        return value
    if isinstance(value, np.ndarray) and value.shape == ():
        return scalar_text(value.item())
    return str(value)


class VideoStreams:
    """Three sequential OpenCV readers backed by temporary decoded MP4 files.

    Decoding a complete 30 Hz episode to Python arrays would occupy multiple
    gigabytes.  This class keeps only the current frame from each camera.
    """

    def __init__(self, payloads: dict[str, str]) -> None:
        self._temporary_directory = tempfile.TemporaryDirectory(prefix="sjn_hdf5_video_")
        self._captures: dict[str, cv2.VideoCapture] = {}
        self._next_index: dict[str, int] = {}
        self.lengths: dict[str, int] = {}
        for name, payload in payloads.items():
            self._captures[name] = self._open_payload(payload, name)
            self._next_index[name] = 0
            length = int(round(self._captures[name].get(cv2.CAP_PROP_FRAME_COUNT)))
            if length <= 0:
                raise RuntimeError(f"{name}: decoder reported no frames")
            self.lengths[name] = length

    def _open_payload(self, payload: str, label: str) -> cv2.VideoCapture:
        """Decode a base64 MP4 into a temporary file and open it."""
        try:
            encoded = base64.b64decode(payload, validate=True)
        except Exception as exc:  # pragma: no cover - error text is the useful part
            raise RuntimeError(f"{label}: invalid base64 video: {exc}") from exc
        if not encoded:
            raise RuntimeError(f"{label}: empty video payload")

        video_path = Path(self._temporary_directory.name) / f"{label}.mp4"
        video_path.write_bytes(encoded)
        capture = cv2.VideoCapture(str(video_path))
        if not capture.isOpened():
            raise RuntimeError(f"{label}: OpenCV cannot open decoded MP4")
        return capture

    def frame(self, index: int) -> dict[str, np.ndarray]:
        """Return synchronized BGR images at a nondecreasing source index."""
        result: dict[str, np.ndarray] = {}
        for name, capture in self._captures.items():
            if index < self._next_index[name]:
                raise ValueError("VideoStreams only supports increasing frame indices")
            while self._next_index[name] <= index:
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError(f"{name}: cannot decode source frame {self._next_index[name]}")
                self._next_index[name] += 1
            result[name] = frame
        return result

    def close(self) -> None:
        for capture in self._captures.values():
            capture.release()
        self._temporary_directory.cleanup()


def read_episode(hdf5_path: Path) -> tuple[VideoStreams, np.ndarray]:
    with h5py.File(hdf5_path, "r") as source:
        if "eef_pose" not in source:
            raise RuntimeError(f"{hdf5_path}: missing eef_pose")
        eef_pose = np.asarray(source["eef_pose"][:], dtype=np.float64)
        if eef_pose.ndim != 2 or eef_pose.shape[1] < 14:
            raise RuntimeError(f"{hdf5_path}: expected eef_pose [N,14+], got {eef_pose.shape}")
        payloads: dict[str, str] = {}
        for name, key in CAMERA_KEYS.items():
            if key not in source:
                raise RuntimeError(f"{hdf5_path}: missing camera stream {key}")
            payloads[name] = scalar_text(source[key][()])
    return VideoStreams(payloads), eef_pose[:, :14]


def matrix(value: Any, name: str) -> np.ndarray:
    result = np.asarray(value, dtype=np.float64)
    if result.shape != (4, 4):
        raise ValueError(f"{name} must be a 4x4 matrix, got {result.shape}")
    return result


class GlobalProjector:
    """Project each arm's base-frame XYZ values into the fixed global camera."""

    def __init__(self, payload: dict[str, Any]) -> None:
        section = payload.get("global", payload)
        self.camera_matrix = np.asarray(section["camera_matrix"], dtype=np.float64)
        if self.camera_matrix.shape != (3, 3):
            raise ValueError("camera_matrix must be a 3x3 matrix")
        distortion = section.get("distortion_coefficients", [0, 0, 0, 0, 0])
        self.distortion = np.asarray(distortion, dtype=np.float64).reshape(-1, 1)
        self.marker_offsets: dict[str, np.ndarray | None] = {}
        for side in ("left", "right"):
            value = section.get(f"{side}_metrics", {}).get("marker_offset_from_link_end_m")
            offset = np.asarray(value, dtype=np.float64) if value is not None else None
            self.marker_offsets[side] = offset if offset is not None and offset.shape == (3,) else None
        direct_keys = ("camera_from_left_base", "camera_from_right_base")
        self.has_shared_world = not all(key in section for key in direct_keys)
        if self.has_shared_world:
            self.world_from_left = matrix(section["world_from_left_base"], "world_from_left_base")
            self.world_from_right = matrix(section["world_from_right_base"], "world_from_right_base")
            self.camera_from_world = matrix(section["camera_from_world"], "camera_from_world")
            self.camera_from_left = self.camera_from_world @ self.world_from_left
            self.camera_from_right = self.camera_from_world @ self.world_from_right
        else:
            self.camera_from_left = matrix(section["camera_from_left_base"], "camera_from_left_base")
            self.camera_from_right = matrix(section["camera_from_right_base"], "camera_from_right_base")

    @classmethod
    def from_json(cls, path: Path) -> "GlobalProjector":
        return cls(json.loads(path.read_text(encoding="utf-8")))

    def pixels(self, xyz_in_arm_base: np.ndarray, side: str) -> np.ndarray:
        xyz = np.asarray(xyz_in_arm_base, dtype=np.float64).reshape(-1, 3)
        camera_from_base = self.camera_from_left if side == "left" else self.camera_from_right
        homogeneous = np.c_[xyz, np.ones(len(xyz))]
        camera_xyz = (camera_from_base @ homogeneous.T).T[:, :3]
        valid = np.isfinite(camera_xyz).all(axis=1) & (camera_xyz[:, 2] > 1e-6)
        pixels = np.full((len(xyz), 2), np.nan, dtype=np.float64)
        if valid.any():
            projected, _ = cv2.projectPoints(
                camera_xyz[valid], np.zeros(3), np.zeros(3), self.camera_matrix, self.distortion
            )
            pixels[valid] = projected.reshape(-1, 2)
        return pixels

    def world_xy(self, xyz_in_arm_base: np.ndarray, side: str) -> np.ndarray:
        if not self.has_shared_world:
            raise RuntimeError("direct base-to-camera calibration has no shared world frame")
        xyz = np.asarray(xyz_in_arm_base, dtype=np.float64).reshape(-1, 3)
        world_from_base = self.world_from_left if side == "left" else self.world_from_right
        homogeneous = np.c_[xyz, np.ones(len(xyz))]
        return (world_from_base @ homogeneous.T).T[:, :2]

    def projection_points(self, eef_pose: np.ndarray, side: str, point: str) -> tuple[np.ndarray, str]:
        """Choose raw link_end TCP or the calibrated visible marker point."""
        start = 0 if side == "left" else 7
        xyz = np.asarray(eef_pose[:, start : start + 3], dtype=np.float64)
        offset = self.marker_offsets[side]
        use_marker = point == "marker" or (point == "auto" and offset is not None)
        if not use_marker:
            return xyz, "TCP"
        if offset is None:
            raise RuntimeError("--projection-point marker requires marker_offset_from_link_end_m in calibration JSON")
        rpy = np.asarray(eef_pose[:, start + 3 : start + 6], dtype=np.float64)
        points = xyz + Rotation.from_euler("xyz", rpy).apply(offset)
        return points, "marker"


def draw_label(image: np.ndarray, text: str, origin: tuple[int, int], color: tuple[int, int, int] = (255, 255, 255)) -> None:
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(image, text, origin, cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)


def draw_polyline(image: np.ndarray, pixels: np.ndarray, color: tuple[int, int, int], dashed: bool) -> None:
    pixels = np.asarray(pixels, dtype=np.float64)
    for index in range(len(pixels) - 1):
        a, b = pixels[index], pixels[index + 1]
        if not (np.isfinite(a).all() and np.isfinite(b).all()):
            continue
        if dashed and index % 2:
            continue
        cv2.line(image, tuple(np.rint(a).astype(int)), tuple(np.rint(b).astype(int)), color, 2, cv2.LINE_AA)


def draw_projected_trajectory(
    image: np.ndarray,
    projector: GlobalProjector,
    eef_pose: np.ndarray,
    frame_index: int,
    past: int,
    future: int,
    projection_point: str,
) -> None:
    begin, end = max(0, frame_index - past), min(len(eef_pose), frame_index + future + 1)
    for side, color in (("left", LEFT_COLOR), ("right", RIGHT_COLOR)):
        points, point_label = projector.projection_points(eef_pose[begin:end], side, projection_point)
        pixels = projector.pixels(points, side)
        current = frame_index - begin
        draw_polyline(image, pixels[: current + 1], color, dashed=False)
        draw_polyline(image, pixels[current:], GT_COLOR, dashed=True)
        if 0 <= current < len(pixels) and np.isfinite(pixels[current]).all():
            cv2.circle(image, tuple(np.rint(pixels[current]).astype(int)), 6, color, -1, cv2.LINE_AA)
    draw_label(image, f"{point_label} | solid: recorded past   green dash: recorded future", (12, 25))


def fit_to_panel(image: np.ndarray, width: int, height: int) -> np.ndarray:
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    scale = min(width / image.shape[1], height / image.shape[0])
    resized = cv2.resize(image, (round(image.shape[1] * scale), round(image.shape[0] * scale)))
    y = (height - resized.shape[0]) // 2
    x = (width - resized.shape[1]) // 2
    canvas[y : y + resized.shape[0], x : x + resized.shape[1]] = resized
    return canvas


def local_trajectory_panel(
    eef_pose: np.ndarray,
    frame_index: int,
    past: int,
    future: int,
    projector: GlobalProjector | None,
    width: int = 320,
    height: int = 240,
) -> np.ndarray:
    panel = np.full((height, width, 3), 24, dtype=np.uint8)
    begin, end = max(0, frame_index - past), min(len(eef_pose), frame_index + future + 1)
    series: list[tuple[str, np.ndarray, tuple[int, int, int]]] = []
    has_shared_world = projector is not None and projector.has_shared_world
    if not has_shared_world:
        series = [
            ("left base XY", eef_pose[begin:end, 0:2], LEFT_COLOR),
            ("right base XY", eef_pose[begin:end, 7:9], RIGHT_COLOR),
        ]
    else:
        series = [
            ("shared world XY", projector.world_xy(eef_pose[begin:end, 0:3], "left"), LEFT_COLOR),
            ("shared world XY", projector.world_xy(eef_pose[begin:end, 7:10], "right"), RIGHT_COLOR),
        ]
    points = np.concatenate([value for _, value, _ in series], axis=0)
    finite = np.isfinite(points).all(axis=1)
    if finite.any():
        low, high = points[finite].min(axis=0), points[finite].max(axis=0)
        span = np.maximum(high - low, 1e-3)
        pad = 0.12 * span
        low, high = low - pad, high + pad
        span = high - low
        for _, values, color in series:
            pixels = np.c_[
                16 + (values[:, 0] - low[0]) / span[0] * (width - 32),
                height - 24 - (values[:, 1] - low[1]) / span[1] * (height - 48),
            ]
            current = frame_index - begin
            draw_polyline(panel, pixels[: current + 1], color, dashed=False)
            draw_polyline(panel, pixels[current:], GT_COLOR, dashed=True)
            if 0 <= current < len(pixels) and np.isfinite(pixels[current]).all():
                cv2.circle(panel, tuple(np.rint(pixels[current]).astype(int)), 4, color, -1, cv2.LINE_AA)
    draw_label(panel, "trajectory: " + ("shared world XY" if has_shared_world else "separate arm-base XY"), (8, 20))
    return panel


def make_output_frame(
    frames: dict[str, np.ndarray],
    eef_pose: np.ndarray,
    index: int,
    past: int,
    future: int,
    projector: GlobalProjector | None,
    projection_point: str,
) -> np.ndarray:
    global_image = frames["global"].copy()
    if projector is not None:
        draw_projected_trajectory(global_image, projector, eef_pose, index, past, future, projection_point)
    else:
        draw_label(global_image, "No global-camera calibration: pixel overlay disabled", (12, 25), (0, 210, 255))
    global_panel = fit_to_panel(global_image, 960, 720)
    left_panel = fit_to_panel(frames["left_wrist"], 320, 240)
    right_panel = fit_to_panel(frames["right_wrist"], 320, 240)
    trajectory_panel = local_trajectory_panel(eef_pose, index, past, future, projector)
    draw_label(global_panel, f"global | frame {index:05d}", (12, 705))
    draw_label(left_panel, "left wrist", (8, 225))
    draw_label(right_panel, "right wrist", (8, 225))
    right_column = np.vstack([left_panel, right_panel, trajectory_panel])
    return np.hstack([global_panel, right_column])


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hdf5", required=True, help="source UMI episode data.hdf5")
    parser.add_argument("--output", required=True, help="output .mp4 path; parent directory may be new")
    parser.add_argument("--calibration", help="global camera calibration JSON; enables pixel overlay")
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=0, help="0 means until the end")
    parser.add_argument("--stride", type=int, default=1, help="render every Nth recorded frame")
    parser.add_argument("--past", type=int, default=20, help="recorded trajectory tail before current frame")
    parser.add_argument("--future", type=int, default=50, help="recorded trajectory preview after current frame")
    parser.add_argument("--fps", type=float, default=30.0, help="recorded input frame rate")
    parser.add_argument(
        "--projection-point", choices=("auto", "marker", "tcp"), default="auto",
        help="auto uses calibrated visible marker when available; tcp draws raw link_end position",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    hdf5_path, output_path = Path(args.hdf5).expanduser().resolve(), Path(args.output).expanduser().resolve()
    if not hdf5_path.is_file():
        raise FileNotFoundError(hdf5_path)
    if args.stride < 1 or args.start_frame < 0 or args.max_frames < 0 or args.past < 0 or args.future < 0:
        raise ValueError("start/max/past/future must be >=0 and stride must be >=1")
    if args.fps <= 0:
        raise ValueError("fps must be positive")
    projector = GlobalProjector.from_json(Path(args.calibration).expanduser().resolve()) if args.calibration else None
    streams, eef_pose = read_episode(hdf5_path)
    count = min(len(eef_pose), *streams.lengths.values())
    if args.start_frame >= count:
        raise ValueError(f"start-frame={args.start_frame} outside available range [0,{count - 1}]")
    stop = count if args.max_frames == 0 else min(count, args.start_frame + args.max_frames)
    indices = range(args.start_frame, stop, args.stride)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    writer = cv2.VideoWriter(
        str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), args.fps / args.stride, (1280, 720)
    )
    if not writer.isOpened():
        raise RuntimeError(f"cannot open output video: {output_path}")
    try:
        for completed, index in enumerate(indices, start=1):
            writer.write(make_output_frame(
                streams.frame(index), eef_pose, index, args.past, args.future, projector, args.projection_point
            ))
            if completed % 100 == 0:
                print(f"rendered {completed} frames (source frame {index})")
    finally:
        writer.release()
        streams.close()
    print(f"saved={output_path}")
    print(f"source_frames={count} rendered_frames={len(range(args.start_frame, stop, args.stride))}")
    print("global_pixel_overlay=" + ("enabled" if projector else "disabled (provide --calibration)"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
