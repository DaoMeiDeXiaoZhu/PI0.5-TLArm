#!/usr/bin/env python3
"""Interactively calibrate the fixed global camera against the two robot bases.

This tool subscribes only to the global color image, CameraInfo, and the
direct-SDK left/right EEF feedback topics.  It never publishes a control
message.  At each manually held robot pose, click the same visible fixed
marker on the gripper and press ``l`` or ``r``.  After enough well-spread
samples, it jointly fits that marker's fixed TCP offset and the camera pose,
then writes a calibration JSON that
``offline_hdf5_trajectory_replay.py --calibration`` can consume.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys
import time
from typing import Any

import cv2
import numpy as np
import rclpy
from scipy.optimize import least_squares
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import Float64MultiArray


LEFT_POSE_TOPIC = "/tlibot_vr_direct_sdk/arm_pose_left"
RIGHT_POSE_TOPIC = "/tlibot_vr_direct_sdk/arm_pose_right"
WINDOW_NAME = "SJN global-camera extrinsic calibration"


def transform(rotation_vector: np.ndarray, translation: np.ndarray) -> np.ndarray:
    rotation, _ = cv2.Rodrigues(np.asarray(rotation_vector, dtype=np.float64).reshape(3, 1))
    result = np.eye(4, dtype=np.float64)
    result[:3, :3] = rotation
    result[:3, 3] = np.asarray(translation, dtype=np.float64).reshape(3)
    return result


def image_to_bgr(message: Image) -> np.ndarray:
    encoding = (message.encoding or "").lower()
    channels = {"rgb8": 3, "bgr8": 3, "rgba8": 4, "bgra8": 4, "mono8": 1}.get(encoding)
    if channels is None or message.height <= 0 or message.width <= 0 or message.step < message.width * channels:
        raise RuntimeError(f"unsupported image layout: encoding={message.encoding!r}")
    required = int(message.height) * int(message.step)
    raw = np.frombuffer(message.data, dtype=np.uint8)
    if raw.size < required:
        raise RuntimeError("truncated ROS image payload")
    pixels = raw[:required].reshape(message.height, message.step)[:, : message.width * channels]
    pixels = pixels.reshape(message.height, message.width, channels)
    if encoding == "rgb8":
        return np.ascontiguousarray(pixels[:, :, ::-1])
    if encoding == "rgba8":
        return np.ascontiguousarray(pixels[:, :, [2, 1, 0]])
    if encoding == "bgra8":
        return np.ascontiguousarray(pixels[:, :, :3])
    if encoding == "mono8":
        return cv2.cvtColor(pixels, cv2.COLOR_GRAY2BGR)
    return np.ascontiguousarray(pixels)


class CalibrationNode(Node):
    def __init__(self, args: argparse.Namespace) -> None:
        super().__init__("sjn_global_camera_extrinsic_calibration")
        self.image: np.ndarray | None = None
        self.camera_info: CameraInfo | None = None
        self.poses: dict[str, np.ndarray | None] = {"left": None, "right": None}
        self.image_error = ""
        # Set after solving (or loading --calibration).  This is intentionally
        # only a visual check: the node still never publishes robot commands.
        self.validation: dict[str, Any] | None = None
        self.create_subscription(Image, args.image_topic, self._on_image, qos_profile_sensor_data)
        self.create_subscription(CameraInfo, args.camera_info_topic, self._on_camera_info, qos_profile_sensor_data)
        self.create_subscription(Float64MultiArray, args.left_pose_topic, lambda m: self._on_pose("left", m), 10)
        self.create_subscription(Float64MultiArray, args.right_pose_topic, lambda m: self._on_pose("right", m), 10)

    def _on_image(self, message: Image) -> None:
        try:
            self.image = image_to_bgr(message)
            self.image_error = ""
        except Exception as exc:
            self.image_error = str(exc)

    def _on_camera_info(self, message: CameraInfo) -> None:
        self.camera_info = message

    def _on_pose(self, side: str, message: Float64MultiArray) -> None:
        values = np.asarray(message.data, dtype=np.float64)
        if values.size >= 7 and np.isfinite(values[:7]).all() and np.linalg.norm(values[3:7]) > 1e-8:
            self.poses[side] = values[:7].copy()

    def set_validation(self, payload: dict[str, Any]) -> None:
        section = payload.get("global", payload)
        self.validation = {
            "camera_matrix": np.asarray(section["camera_matrix"], dtype=np.float64).reshape(3, 3),
            "distortion": np.asarray(section.get("distortion_coefficients", []), dtype=np.float64).reshape(-1, 1),
            "camera_from_base": {
                "left": np.asarray(section["camera_from_left_base"], dtype=np.float64).reshape(4, 4),
                "right": np.asarray(section["camera_from_right_base"], dtype=np.float64).reshape(4, 4),
            },
            "marker_offset": {
                side: np.asarray(section[f"{side}_metrics"]["marker_offset_from_link_end_m"], dtype=np.float64).reshape(3)
                for side in ("left", "right")
            },
        }

    def projected_marker(self, side: str) -> tuple[int, int] | None:
        """Return the fitted physical-marker pixel for the current live pose."""
        if self.validation is None or self.poses[side] is None:
            return None
        pose = self.poses[side]
        try:
            marker_base = pose[:3] + rotation_matrix_xyzw(pose[3:7]) @ self.validation["marker_offset"][side]
            homogeneous = np.r_[marker_base, 1.0]
            marker_camera = (self.validation["camera_from_base"][side] @ homogeneous)[:3]
            if not np.isfinite(marker_camera).all() or marker_camera[2] <= 1e-6:
                return None
            pixel, _ = cv2.projectPoints(
                marker_camera.reshape(1, 3), np.zeros(3), np.zeros(3),
                self.validation["camera_matrix"], self.validation["distortion"],
            )
            return tuple(np.rint(pixel.reshape(2)).astype(int))
        except (KeyError, ValueError, np.linalg.LinAlgError):
            return None


def annotate(image: np.ndarray, selected: tuple[int, int] | None, samples: dict[str, list[dict[str, Any]]], node: CalibrationNode) -> np.ndarray:
    view = image.copy()
    lines = [
        "Click one fixed visible marker; l=save left, r=save right, u=undo, s=solve+save, q=quit",
        f"left={len(samples['left'])}  right={len(samples['right'])}  selected={selected}",
        "Hold still. Use 15-25 points per arm with varied X/Y/Z and wrist orientation.",
    ]
    for index, line in enumerate(lines):
        cv2.putText(view, line, (12, 28 + index * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(view, line, (12, 28 + index * 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    if selected is not None:
        cv2.drawMarker(view, selected, (0, 255, 255), cv2.MARKER_CROSS, 18, 2, cv2.LINE_AA)
    if node.validation is not None:
        # BGR: left is red and right is blue, matching the offline replay.
        for side, color in (("left", (0, 0, 255)), ("right", (255, 0, 0))):
            pixel = node.projected_marker(side)
            if pixel is None:
                continue
            cv2.circle(view, pixel, 9, color, 2, cv2.LINE_AA)
            cv2.drawMarker(view, pixel, color, cv2.MARKER_CROSS, 15, 2, cv2.LINE_AA)
            cv2.putText(view, f"{side} fitted marker", (pixel[0] + 10, pixel[1] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1, cv2.LINE_AA)
        cv2.putText(view, "LIVE CHECK: circles must cover the physical markers", (12, view.shape[0] - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 220, 255), 2, cv2.LINE_AA)
    if node.image_error:
        cv2.putText(view, node.image_error, (12, view.shape[0] - 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1, cv2.LINE_AA)
    return view


def rotation_matrix_xyzw(quaternion: np.ndarray) -> np.ndarray:
    x, y, z, w = np.asarray(quaternion, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm([x, y, z, w]))
    if norm <= 1e-8:
        raise ValueError("pose has a zero quaternion")
    x, y, z, w = x / norm, y / norm, z / norm, w / norm
    return np.asarray([
        [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
        [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
        [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
    ], dtype=np.float64)


def max_rotation_span_deg(rotations: np.ndarray) -> float:
    reference = rotations[0]
    angles = []
    for rotation in rotations:
        cosine = np.clip((np.trace(rotation @ reference.T) - 1.0) * 0.5, -1.0, 1.0)
        angles.append(float(np.degrees(np.arccos(cosine))))
    return max(angles, default=0.0)


def solve_side(samples: list[dict[str, Any]], camera_matrix: np.ndarray, distortion: np.ndarray) -> tuple[np.ndarray, dict[str, Any]]:
    if len(samples) < 12:
        raise RuntimeError("need at least 12 samples for each arm")
    tcp_positions = np.asarray([sample["xyz_m"] for sample in samples], dtype=np.float64)
    image_points = np.asarray([sample["pixel_uv"] for sample in samples], dtype=np.float64)
    poses = np.asarray([sample.get("pose_xyzw", []) for sample in samples], dtype=np.float64)
    if poses.shape != (len(samples), 7):
        raise RuntimeError("samples have no full xyz+quaternion poses; collect a new calibration with this script")
    rotations = np.asarray([rotation_matrix_xyzw(pose[3:7]) for pose in poses])

    # The prior version forced the user to click an invisible link_end TCP.
    # Here the clicked physical marker may be anywhere fixed on the gripper:
    # marker_base = tcp_base + R_base_tcp * marker_offset_tcp.
    # We jointly fit marker_offset_tcp and camera_from_base.
    ok, rvec, tvec, inliers = cv2.solvePnPRansac(
        tcp_positions, image_points, camera_matrix, distortion, flags=cv2.SOLVEPNP_EPNP,
        reprojectionError=12.0, confidence=0.999, iterationsCount=1000,
    )
    if not ok or inliers is None or len(inliers) < 6:
        raise RuntimeError("initial solvePnPRansac failed; ensure the marker pixel and EEF pose are paired while stationary")

    def residual(parameters: np.ndarray, selected: np.ndarray) -> np.ndarray:
        marker_offset = parameters[6:9]
        object_points = tcp_positions[selected] + np.einsum("nij,j->ni", rotations[selected], marker_offset)
        projected, _ = cv2.projectPoints(object_points, parameters[:3], parameters[3:6], camera_matrix, distortion)
        return (projected.reshape(-1, 2) - image_points[selected]).reshape(-1)

    initial = np.r_[rvec.reshape(3), tvec.reshape(3), np.zeros(3)]
    all_indices = np.arange(len(samples))
    fitted = least_squares(residual, initial, args=(all_indices,), loss="soft_l1", f_scale=3.0, max_nfev=2000)
    errors = np.linalg.norm(residual(fitted.x, all_indices).reshape(-1, 2), axis=1)
    selected = np.flatnonzero(errors <= 4.0)
    if len(selected) < 12:
        raise RuntimeError(
            f"only {len(selected)}/{len(samples)} samples are within 4 px after marker-offset fitting; recollect this arm"
        )
    fitted = least_squares(residual, fitted.x, args=(selected,), loss="linear", max_nfev=2000)
    errors = np.linalg.norm(residual(fitted.x, all_indices).reshape(-1, 2), axis=1)
    selected = np.flatnonzero(errors <= 4.0)
    if len(selected) < 12:
        raise RuntimeError(f"only {len(selected)}/{len(samples)} samples remain within 4 px after refinement")
    rvec, tvec, marker_offset = fitted.x[:3], fitted.x[3:6], fitted.x[6:9]
    return transform(rvec, tvec), {
        "samples": len(samples),
        "inliers": len(selected),
        "rms_reprojection_error_px": float(np.sqrt(np.mean(errors[selected] ** 2))),
        "max_reprojection_error_px": float(np.max(errors[selected])),
        "all_point_median_error_px": float(np.median(errors)),
        "inlier_sample_numbers": (selected + 1).astype(int).tolist(),
        "marker_offset_from_link_end_m": marker_offset.tolist(),
        "max_tcp_orientation_span_deg": max_rotation_span_deg(rotations),
    }


def calibration_payload(camera_info: CameraInfo, samples: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    if camera_info.distortion_model in {"equidistant", "inverse_brown_conrady"}:
        raise RuntimeError(
            f"unsupported CameraInfo distortion_model={camera_info.distortion_model!r}; "
            "start the realsense ROS driver and use its color camera_info"
        )
    camera_matrix = np.asarray(camera_info.k, dtype=np.float64).reshape(3, 3)
    distortion = np.asarray(camera_info.d, dtype=np.float64).reshape(-1, 1)
    if not np.isfinite(camera_matrix).all() or camera_matrix[0, 0] <= 0 or camera_matrix[1, 1] <= 0:
        raise RuntimeError("camera_info has no valid K matrix")
    left, left_metrics = solve_side(samples["left"], camera_matrix, distortion)
    right, right_metrics = solve_side(samples["right"], camera_matrix, distortion)
    return {
        "global": {
            "image_width": int(camera_info.width),
            "image_height": int(camera_info.height),
            "camera_matrix": camera_matrix.tolist(),
            "distortion_coefficients": distortion.reshape(-1).tolist(),
            "distortion_model": str(camera_info.distortion_model),
            "camera_from_left_base": left.tolist(),
            "camera_from_right_base": right.tolist(),
            "left_metrics": left_metrics,
            "right_metrics": right_metrics,
        }
    }


def write_outputs(output: Path, payload: dict[str, Any], samples: dict[str, list[dict[str, Any]]]) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    csv_path = output.with_suffix(".samples.csv")
    with csv_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=["side", "u", "v", "x_m", "y_m", "z_m", "qx", "qy", "qz", "qw", "captured_unix_sec"])
        writer.writeheader()
        for side, values in samples.items():
            for sample in values:
                writer.writerow({
                    "side": side, "u": sample["pixel_uv"][0], "v": sample["pixel_uv"][1],
                    "x_m": sample["xyz_m"][0], "y_m": sample["xyz_m"][1], "z_m": sample["xyz_m"][2],
                    "qx": sample["pose_xyzw"][3], "qy": sample["pose_xyzw"][4],
                    "qz": sample["pose_xyzw"][5], "qw": sample["pose_xyzw"][6],
                    "captured_unix_sec": sample["captured_unix_sec"],
                })
    print(f"saved calibration: {output}")
    print(f"saved samples: {csv_path}")
    print(json.dumps(payload["global"], ensure_ascii=False, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image-topic", default="/global_camera/color/image_raw")
    parser.add_argument("--camera-info-topic", default="/global_camera/color/camera_info")
    parser.add_argument("--left-pose-topic", default=LEFT_POSE_TOPIC)
    parser.add_argument("--right-pose-topic", default=RIGHT_POSE_TOPIC)
    parser.add_argument("--output", default="/home/ubuntu/lz/sjn/global_camera_extrinsics.json")
    parser.add_argument(
        "--calibration", default=None,
        help="existing calibration JSON to visually validate live; press s to replace it with a newly solved one",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    rclpy.init()
    node = CalibrationNode(args)
    if args.calibration:
        try:
            node.set_validation(json.loads(Path(args.calibration).expanduser().read_text(encoding="utf-8")))
            print(f"loaded live-overlay calibration: {Path(args.calibration).expanduser()}")
        except Exception as exc:
            node.destroy_node()
            rclpy.shutdown()
            raise RuntimeError(f"cannot load --calibration: {exc}") from exc
    samples: dict[str, list[dict[str, Any]]] = {"left": [], "right": []}
    selected: tuple[int, int] | None = None

    def on_mouse(event: int, x: int, y: int, _flags: int, _userdata: Any) -> None:
        nonlocal selected
        if event == cv2.EVENT_LBUTTONDOWN:
            selected = (int(x), int(y))

    cv2.namedWindow(WINDOW_NAME, cv2.WINDOW_NORMAL)
    cv2.setMouseCallback(WINDOW_NAME, on_mouse)
    print("Waiting for global image, CameraInfo, and both arm_pose topics. Press h in the window for key help.")
    try:
        while rclpy.ok():
            rclpy.spin_once(node, timeout_sec=0.03)
            if node.image is None:
                blank = np.zeros((480, 640, 3), dtype=np.uint8)
                cv2.putText(blank, "waiting for " + args.image_topic, (20, 240), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 255), 1, cv2.LINE_AA)
                cv2.imshow(WINDOW_NAME, blank)
            else:
                cv2.imshow(WINDOW_NAME, annotate(node.image, selected, samples, node))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("h"):
                print("click one fixed visible marker -> l/r save; vary TCP position and orientation; s solve+save+live-check; q quit")
            if key in (ord("l"), ord("r")):
                side = "left" if key == ord("l") else "right"
                if selected is None or node.image is None or node.camera_info is None or node.poses[side] is None:
                    print(f"cannot save {side}: need selected pixel, image, camera_info, and {side} arm pose")
                    continue
                if node.camera_info.width != node.image.shape[1] or node.camera_info.height != node.image.shape[0]:
                    print("cannot save: CameraInfo resolution does not match displayed image")
                    continue
                samples[side].append({
                    "pixel_uv": [float(selected[0]), float(selected[1])],
                    "xyz_m": node.poses[side][:3].astype(float).tolist(),
                    "pose_xyzw": node.poses[side].astype(float).tolist(),
                    "captured_unix_sec": time.time(),
                })
                print(f"saved {side} sample {len(samples[side])}: pixel={selected}, pose={node.poses[side]}")
            if key == ord("u"):
                side = "left" if len(samples["left"]) >= len(samples["right"]) else "right"
                if samples[side]:
                    samples[side].pop()
                    print(f"removed latest {side} sample")
            if key == ord("s"):
                if node.camera_info is None:
                    print("cannot solve: no CameraInfo yet")
                    continue
                try:
                    payload = calibration_payload(node.camera_info, samples)
                    write_outputs(Path(args.output).expanduser().resolve(), payload, samples)
                    node.set_validation(payload)
                    print("live check enabled: red/blue circles must cover the physical gripper markers")
                except Exception as exc:
                    print(f"calibration not saved: {exc}")
    finally:
        node.destroy_node()
        rclpy.shutdown()
        cv2.destroyAllWindows()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
