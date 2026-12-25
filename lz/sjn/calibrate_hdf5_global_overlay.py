#!/usr/bin/env python3
"""Fit a global-camera overlay directly to one recorded HDF5 episode.

Use this when an old episode was recorded before today's camera/base setup.
The tool never starts ROS or touches a robot: click the same *rigid* feature on
each recorded gripper (for example the centre of its fixed mounting plate),
and it fits one camera transform plus that feature's TCP offset for each arm.
The output is directly usable by offline_hdf5_trajectory_replay.py.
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
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation


WINDOW = "SJN recorded-episode overlay calibration"
COLORS = {"left": (0, 0, 255), "right": (255, 0, 0)}  # BGR


def scalar_text(value: Any) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.bytes_):
        return bytes(value).decode("utf-8")
    if isinstance(value, str):
        return value
    if isinstance(value, np.ndarray) and value.shape == ():
        return scalar_text(value.item())
    raise TypeError(f"expected a string-like HDF5 scalar, got {type(value).__name__}")


class RecordedEpisode:
    def __init__(self, path: Path) -> None:
        with h5py.File(path, "r") as h5:
            if "eef_pose" not in h5 or "cameraColor/global_camera" not in h5:
                raise RuntimeError("HDF5 must contain eef_pose and cameraColor/global_camera")
            self.eef = np.asarray(h5["eef_pose"][:], dtype=np.float64)
            payload = scalar_text(h5["cameraColor/global_camera"][()])
        if self.eef.ndim != 2 or self.eef.shape[1] < 14:
            raise RuntimeError(f"expected eef_pose [N,14+], got {self.eef.shape}")
        self._tmp = tempfile.TemporaryDirectory(prefix="sjn_hdf5_global_")
        video_path = Path(self._tmp.name) / "global.mp4"
        video_path.write_bytes(base64.b64decode(payload, validate=True))
        self.capture = cv2.VideoCapture(str(video_path))
        if not self.capture.isOpened():
            raise RuntimeError("OpenCV cannot decode recorded global-camera MP4")
        self.frames = min(len(self.eef), int(round(self.capture.get(cv2.CAP_PROP_FRAME_COUNT))))
        if self.frames < 1:
            raise RuntimeError("recorded episode has no synchronized frames")

    def frame(self, index: int) -> np.ndarray:
        self.capture.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, image = self.capture.read()
        if not ok:
            raise RuntimeError(f"cannot decode global frame {index}")
        return image

    def close(self) -> None:
        self.capture.release()
        self._tmp.cleanup()


def transform(rvec: np.ndarray, tvec: np.ndarray) -> np.ndarray:
    rotation, _ = cv2.Rodrigues(np.asarray(rvec, dtype=np.float64).reshape(3, 1))
    result = np.eye(4, dtype=np.float64)
    result[:3, :3] = rotation
    result[:3, 3] = np.asarray(tvec, dtype=np.float64).reshape(3)
    return result


def solve_side(
    samples: list[dict[str, Any]], k: np.ndarray, d: np.ndarray,
    prior_transform: np.ndarray | None = None, prior_offset: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, Any]]:
    # With a recent calibration as a prior, five well-spread historical clicks
    # are enough to correct a small camera/robot-base displacement.  A full,
    # from-scratch fit still needs twelve observations per arm.
    required = 5 if prior_transform is not None and prior_offset is not None else 12
    if len(samples) < required:
        raise RuntimeError(f"need at least {required} samples for each arm")
    pose = np.asarray([sample["pose"] for sample in samples], dtype=np.float64)
    pixels = np.asarray([sample["pixel"] for sample in samples], dtype=np.float64)
    xyz, rotations = pose[:, :3], Rotation.from_euler("xyz", pose[:, 3:6]).as_matrix()
    if prior_transform is None or prior_offset is None:
        ok, rvec, tvec, inliers = cv2.solvePnPRansac(
            xyz, pixels, k, d, flags=cv2.SOLVEPNP_EPNP, reprojectionError=12.0,
            confidence=0.999, iterationsCount=1000,
        )
        if not ok or inliers is None or len(inliers) < 6:
            raise RuntimeError("initial PnP failed; click a single fixed gripper feature while the arm poses vary")
        initial = np.r_[rvec.reshape(3), tvec.reshape(3), np.zeros(3)]
    else:
        prior_transform = np.asarray(prior_transform, dtype=np.float64).reshape(4, 4)
        rvec, _ = cv2.Rodrigues(prior_transform[:3, :3])
        initial = np.r_[rvec.reshape(3), prior_transform[:3, 3], np.asarray(prior_offset, dtype=np.float64).reshape(3)]

    def pixel_residual(parameters: np.ndarray, indices: np.ndarray) -> np.ndarray:
        marker_offset = parameters[6:9]
        points = xyz[indices] + np.einsum("nij,j->ni", rotations[indices], marker_offset)
        pixels_fit, _ = cv2.projectPoints(points, parameters[:3], parameters[3:6], k, d)
        return (pixels_fit.reshape(-1, 2) - pixels[indices]).reshape(-1)

    def objective(parameters: np.ndarray, indices: np.ndarray) -> np.ndarray:
        values = pixel_residual(parameters, indices)
        if prior_transform is None or prior_offset is None:
            return values
        # A soft camera-pose prior prevents a few clicks from inventing a
        # large, implausible placement change.  Do not constrain the marker
        # offset: a historical video may not contain today's coloured marker,
        # so the user can click a different rigid feature on the gripper.
        regularization = 1.5 * np.r_[
            (parameters[:3] - initial[:3]) / 0.10,
            (parameters[3:6] - initial[3:6]) / 0.06,
        ]
        return np.r_[values, regularization]

    indices = np.arange(len(samples))
    fitted = least_squares(objective, initial, args=(indices,), loss="soft_l1", f_scale=3.0, max_nfev=2000)
    error = np.linalg.norm(pixel_residual(fitted.x, indices).reshape(-1, 2), axis=1)
    inlier_indices = np.flatnonzero(error <= 4.0)
    if len(inlier_indices) < required:
        raise RuntimeError(f"only {len(inlier_indices)}/{len(samples)} clicks are within 4 px; undo wrong clicks and recollect")
    fitted = least_squares(objective, fitted.x, args=(inlier_indices,), max_nfev=2000)
    error = np.linalg.norm(pixel_residual(fitted.x, indices).reshape(-1, 2), axis=1)
    inlier_indices = np.flatnonzero(error <= 4.0)
    if len(inlier_indices) < required:
        raise RuntimeError(f"only {len(inlier_indices)}/{len(samples)} clicks remain within 4 px after refinement")
    return transform(fitted.x[:3], fitted.x[3:6]), {
        "samples": len(samples), "inliers": len(inlier_indices),
        "rms_reprojection_error_px": float(np.sqrt(np.mean(error[inlier_indices] ** 2))),
        "max_reprojection_error_px": float(np.max(error[inlier_indices])),
        "all_point_median_error_px": float(np.median(error)),
        "inlier_sample_numbers": (inlier_indices + 1).astype(int).tolist(),
        "marker_offset_from_link_end_m": fitted.x[6:9].tolist(),
        "reference": (
            "refined from supplied recent calibration using this recorded HDF5 episode"
            if prior_transform is not None else "fitted to this recorded HDF5 episode; clicked rigid gripper feature"
        ),
    }


def load_intrinsics(path: Path) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    section = json.loads(path.read_text(encoding="utf-8")).get("global", {})
    k = np.asarray(section["camera_matrix"], dtype=np.float64).reshape(3, 3)
    d = np.asarray(section.get("distortion_coefficients", []), dtype=np.float64).reshape(-1, 1)
    return k, d, section


def load_prior(path: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    section = json.loads(path.read_text(encoding="utf-8")).get("global", {})
    result: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    for side in ("left", "right"):
        result[side] = (
            np.asarray(section[f"camera_from_{side}_base"], dtype=np.float64).reshape(4, 4),
            np.asarray(section[f"{side}_metrics"]["marker_offset_from_link_end_m"], dtype=np.float64).reshape(3),
        )
    return result


def draw(image: np.ndarray, index: int, total: int, selected: tuple[int, int] | None, samples: dict[str, list[dict[str, Any]]], required: int) -> np.ndarray:
    view = image.copy()
    lines = [
        "Click same rigid gripper feature; l/r save   [, .] one frame   [ ] 30 frames",
        "u undo last   s solve+save   q quit   Do not click moving finger tips.",
        f"frame {index + 1}/{total}; left={len(samples['left'])}, right={len(samples['right'])}; need >={required} each",
    ]
    for row, line in enumerate(lines):
        cv2.putText(view, line, (10, 25 + row * 23), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(view, line, (10, 25 + row * 23), cv2.FONT_HERSHEY_SIMPLEX, 0.52, (255, 255, 255), 1, cv2.LINE_AA)
    if selected is not None:
        cv2.drawMarker(view, selected, (0, 255, 255), cv2.MARKER_CROSS, 18, 2, cv2.LINE_AA)
    for side, values in samples.items():
        for sample in values:
            if sample["frame"] == index:
                cv2.circle(view, tuple(np.rint(sample["pixel"]).astype(int)), 6, COLORS[side], 2, cv2.LINE_AA)
    return view


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hdf5", required=True, type=Path)
    parser.add_argument("--intrinsics", type=Path, default=Path("/home/ubuntu/lz/sjn/global_camera_extrinsics.json"))
    parser.add_argument("--output", type=Path, default=Path("/home/ubuntu/lz/sjn/episode_global_extrinsics.json"))
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument(
        "--prior-calibration", type=Path, default=None,
        help="recent calibration JSON; enables small-displacement auto-refinement from only 5+ clicks per arm",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    episode = RecordedEpisode(args.hdf5.expanduser().resolve())
    try:
        k, d, intrinsic_section = load_intrinsics(args.intrinsics.expanduser().resolve())
        prior = load_prior(args.prior_calibration.expanduser().resolve()) if args.prior_calibration else None
        index = int(np.clip(args.start_frame, 0, episode.frames - 1))
        selected: tuple[int, int] | None = None
        samples: dict[str, list[dict[str, Any]]] = {"left": [], "right": []}

        def mouse(event: int, x: int, y: int, _flags: int, _data: Any) -> None:
            nonlocal selected
            if event == cv2.EVENT_LBUTTONDOWN:
                selected = (int(x), int(y))

        cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
        cv2.setMouseCallback(WINDOW, mouse)
        print(
            "Choose the same fixed feature on each gripper in 5-8 diverse recorded poses per arm."
            if prior else "Choose the same fixed feature on each gripper in 15-25 diverse recorded poses per arm."
        )
        while True:
            image = episode.frame(index)
            if (intrinsic_section.get("image_width"), intrinsic_section.get("image_height")) not in {(None, None), (image.shape[1], image.shape[0])}:
                raise RuntimeError("--intrinsics resolution does not match the recorded global video")
            cv2.imshow(WINDOW, draw(image, index, episode.frames, selected, samples, 5 if prior else 12))
            key = cv2.waitKey(0) & 0xFF
            if key in (ord("q"), 27):
                break
            if key in (ord(","), ord("<")):
                index = max(0, index - 1)
            elif key in (ord("."), ord(">")):
                index = min(episode.frames - 1, index + 1)
            elif key == ord("["):
                index = max(0, index - 30)
            elif key == ord("]"):
                index = min(episode.frames - 1, index + 30)
            elif key in (ord("l"), ord("r")):
                side = "left" if key == ord("l") else "right"
                if selected is None:
                    print("click a feature before saving")
                    continue
                start = 0 if side == "left" else 7
                samples[side].append({"frame": index, "pixel": list(selected), "pose": episode.eef[index, start:start + 6].tolist()})
                print(f"saved {side} frame {index}: pixel={selected}")
            elif key == ord("u"):
                side = "left" if len(samples["left"]) >= len(samples["right"]) else "right"
                if samples[side]:
                    removed = samples[side].pop()
                    print(f"removed {side} frame {removed['frame']}")
            elif key == ord("s"):
                try:
                    left, left_metrics = solve_side(samples["left"], k, d, *(prior["left"] if prior else (None, None)))
                    right, right_metrics = solve_side(samples["right"], k, d, *(prior["right"] if prior else (None, None)))
                    payload = {"global": {
                        "image_width": image.shape[1], "image_height": image.shape[0],
                        "camera_matrix": k.tolist(), "distortion_coefficients": d.reshape(-1).tolist(),
                        "distortion_model": intrinsic_section.get("distortion_model", "plumb_bob"),
                        "camera_from_left_base": left.tolist(), "camera_from_right_base": right.tolist(),
                        "left_metrics": left_metrics, "right_metrics": right_metrics,
                        "source_hdf5": str(args.hdf5.expanduser().resolve()),
                    }}
                    args.output.expanduser().resolve().write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                    print(f"saved episode-specific calibration: {args.output.expanduser().resolve()}")
                    print(json.dumps({"left": left_metrics, "right": right_metrics}, indent=2))
                except Exception as exc:
                    print(f"not saved: {exc}")
    finally:
        episode.close()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
