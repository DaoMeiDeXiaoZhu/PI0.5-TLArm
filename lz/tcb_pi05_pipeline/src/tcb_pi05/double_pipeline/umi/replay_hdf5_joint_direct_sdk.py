#!/home/ubuntu/miniconda3/envs/tl_lerobot/bin/python
"""Replay UMI HDF5 targets through the direct-SDK control node.

Joint mode reads the 16D `joint` dataset from data.hdf5:

  left_j1..left_j7, left_gripper, right_j1..right_j7, right_gripper

and publishes absolute joint targets to the direct-SDK node:

  /left/rollout/joint_position_absolute_raw
  /right/rollout/joint_position_absolute_raw

Message format is Float64MultiArray:

  [j1_rad, j2_rad, j3_rad, j4_rad, j5_rad, j6_rad, j7_rad, gripper_signal, active]

EEF mode reads the 14D `eef_pose` dataset:

  left_xyz_rpy, left_gripper, right_xyz_rpy, right_gripper

and publishes absolute end-effector targets:

  /left/rollout/eef_pose_absolute_raw
  /right/rollout/eef_pose_absolute_raw

Message format is Float64MultiArray:

  [x, y, z, roll, pitch, yaw, gripper_signal, active]
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import time
from typing import Iterable

ROS_DISTRO = os.environ.get("ROS_DISTRO") or "jazzy"
ROS_SITE_PACKAGES = Path(f"/opt/ros/{ROS_DISTRO}/lib/python3.12/site-packages")
if ROS_SITE_PACKAGES.is_dir() and str(ROS_SITE_PACKAGES) not in sys.path:
    sys.path.insert(0, str(ROS_SITE_PACKAGES))

import h5py  # noqa: E402
import numpy as np  # noqa: E402
import cv2  # noqa: E402
import rclpy  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.qos import qos_profile_sensor_data, qos_profile_system_default  # noqa: E402
from sensor_msgs.msg import JointState  # noqa: E402
from std_msgs.msg import Float32, Float64MultiArray  # noqa: E402


DEFAULT_HDF5 = (
    Path(__file__).resolve().parent
    / "pika_data"
    / "0-26-07-13"
    / "episode0"
    / "data.hdf5"
)

LEFT_JOINT_TOPIC = "/left/rollout/joint_position_absolute_raw"
RIGHT_JOINT_TOPIC = "/right/rollout/joint_position_absolute_raw"
LEFT_EEF_TOPIC = "/left/rollout/eef_pose_absolute_raw"
RIGHT_EEF_TOPIC = "/right/rollout/eef_pose_absolute_raw"
LEFT_GRIPPER_TARGET_TOPIC = "/fd_robot/manipulator/receive_movetgt_left"
RIGHT_GRIPPER_TARGET_TOPIC = "/fd_robot/manipulator/receive_movetgt_right"
ACTUAL_JOINT_STATE_TOPIC = "/tlibot_vr_direct_sdk/actual_joint_states"
CAMERA_VIDEO_KEYS = (
    ("global", "GLOBAL", "cameraColor/global_camera"),
    ("left_wrist", "LEFT WRIST", "cameraColor/left_wrist_camera"),
    ("right_wrist", "RIGHT WRIST", "cameraColor/right_wrist_camera"),
)
DEFAULT_CAMERA_VIEWER = Path(__file__).resolve().parents[1] / "replay_camera_viewer.py"


def load_dataset(path: Path, key: str, width: int) -> np.ndarray:
    if not path.is_file():
        raise FileNotFoundError(path)
    with h5py.File(path, "r") as f:
        if key not in f:
            available: list[str] = []
            f.visititems(lambda name, obj: available.append(name) if isinstance(obj, h5py.Dataset) else None)
            raise KeyError(f"{key!r} not found in {path}; datasets={available}")
        values = np.asarray(f[key][:], dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != width:
        raise ValueError(f"expected {key} shape [N,{width}], got {values.shape}")
    if not np.isfinite(values).all():
        raise ValueError(f"{key} contains NaN or inf")
    return values


def hdf5_scalar_to_string(value: object) -> str:
    if isinstance(value, bytes):
        return value.decode("utf-8")
    if isinstance(value, np.ndarray):
        if value.shape == ():
            return hdf5_scalar_to_string(value.item())
        if value.size == 1:
            return hdf5_scalar_to_string(value.reshape(-1)[0])
    return str(value)


class CameraWindow:
    """Send panels to the GUI-capable system-Python OpenCV viewer."""

    def __init__(self, window_name: str, python_bin: str) -> None:
        if not DEFAULT_CAMERA_VIEWER.is_file():
            raise FileNotFoundError(f"camera viewer helper not found: {DEFAULT_CAMERA_VIEWER}")
        # ``tl_lerobot`` uses a Qt-enabled OpenCV. Importing it can populate
        # QT_* paths for its bundled plugins; passing those paths to the
        # system-Python viewer makes /usr/bin/python load the wrong xcb plugin.
        viewer_env = os.environ.copy()
        for name in (
            "PYTHONHOME",
            "PYTHONPATH",
            "VIRTUAL_ENV",
            "CONDA_PREFIX",
            "CONDA_DEFAULT_ENV",
            "QT_PLUGIN_PATH",
            "QT_QPA_PLATFORM_PLUGIN_PATH",
            "QT_QPA_FONTDIR",
            "LD_LIBRARY_PATH",
        ):
            viewer_env.pop(name, None)
        viewer_env["PYTHONNOUSERSITE"] = "1"
        self._process = subprocess.Popen(
            [python_bin, str(DEFAULT_CAMERA_VIEWER), window_name],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            bufsize=0,
            env=viewer_env,
        )

    def show(self, panel: np.ndarray) -> bool:
        if self._process.stdin is None or self._process.stdout is None:
            raise RuntimeError("camera viewer pipes are unavailable")
        ok, encoded = cv2.imencode(".jpg", panel, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if not ok:
            raise RuntimeError("failed to encode recorded-video panel")
        payload = encoded.tobytes()
        try:
            self._process.stdin.write(struct.pack("!I", len(payload)))
            self._process.stdin.write(payload)
            self._process.stdin.flush()
            status = self._process.stdout.read(1)
        except BrokenPipeError as exc:
            raise RuntimeError("camera viewer exited; check DISPLAY and system OpenCV GUI support") from exc
        if status == b"Q":
            return False
        if status == b"E" or not status:
            raise RuntimeError("camera viewer exited; check DISPLAY and system OpenCV GUI support")
        return True

    def close(self) -> None:
        if self._process.stdin is not None:
            try:
                self._process.stdin.close()
            except Exception:
                pass
        try:
            self._process.terminate()
            self._process.wait(timeout=1.0)
        except Exception:
            try:
                self._process.kill()
            except Exception:
                pass


class Hdf5RecordedVideoPlayback:
    """Decode embedded HDF5 MP4 streams sequentially beside the replay action."""

    def __init__(
        self,
        hdf5_path: Path,
        *,
        start_frame: int,
        stop_frame: int,
        camera_width: int,
        camera_height: int,
        window_name: str,
        viewer_python: str,
    ) -> None:
        self._camera_width = int(camera_width)
        self._camera_height = int(camera_height)
        self._next_frame = int(start_frame)
        self._temp_dir = Path(tempfile.mkdtemp(prefix="tcb705-hdf5-replay-"))
        self._captures: list[tuple[str, str, cv2.VideoCapture]] = []
        self._viewer: CameraWindow | None = None
        try:
            with h5py.File(hdf5_path, "r") as h5:
                for role, label, key in CAMERA_VIDEO_KEYS:
                    if key not in h5:
                        raise KeyError(f"HDF5 recorded video key is missing: {key}")
                    video_b64 = hdf5_scalar_to_string(h5[key][()])
                    if "," in video_b64:
                        video_b64 = video_b64.split(",", 1)[1]
                    try:
                        payload = base64.b64decode(video_b64, validate=True)
                    except Exception as exc:
                        raise RuntimeError(f"failed to decode base64 HDF5 video: {key}") from exc
                    video_path = self._temp_dir / f"{role}.mp4"
                    video_path.write_bytes(payload)
                    capture = cv2.VideoCapture(str(video_path))
                    if not capture.isOpened():
                        raise RuntimeError(f"failed to open decoded HDF5 video: {key}")
                    frame_count = int(round(capture.get(cv2.CAP_PROP_FRAME_COUNT)))
                    if frame_count < stop_frame:
                        raise RuntimeError(
                            f"{key} has only {frame_count} frames, but replay needs frames "
                            f"{start_frame}..{stop_frame - 1}"
                        )
                    if start_frame:
                        capture.set(cv2.CAP_PROP_POS_FRAMES, float(start_frame))
                    self._captures.append((role, label, capture))
            self._viewer = CameraWindow(window_name, viewer_python)
        except Exception:
            self.close()
            raise

    def show(self, frame_index: int) -> bool:
        frame_index = int(frame_index)
        if frame_index < self._next_frame:
            raise RuntimeError(
                f"recorded video frame moved backwards: current={self._next_frame}, requested={frame_index}"
            )
        while self._next_frame < frame_index:
            for _role, label, capture in self._captures:
                ok, _skipped = capture.read()
                if not ok:
                    raise RuntimeError(
                        f"failed to skip recorded HDF5 video frame {self._next_frame}: {label}"
                    )
            self._next_frame += 1
        tiles = []
        for _role, label, capture in self._captures:
            ok, frame_bgr = capture.read()
            if not ok or frame_bgr is None:
                raise RuntimeError(f"failed to decode recorded HDF5 video frame {frame_index}: {label}")
            scale = min(self._camera_width / frame_bgr.shape[1], self._camera_height / frame_bgr.shape[0])
            resized = cv2.resize(
                frame_bgr,
                (max(1, int(round(frame_bgr.shape[1] * scale))), max(1, int(round(frame_bgr.shape[0] * scale)))),
                interpolation=cv2.INTER_AREA,
            )
            tile = np.zeros((self._camera_height, self._camera_width, 3), dtype=np.uint8)
            y0 = (self._camera_height - resized.shape[0]) // 2
            x0 = (self._camera_width - resized.shape[1]) // 2
            tile[y0 : y0 + resized.shape[0], x0 : x0 + resized.shape[1]] = resized
            cv2.putText(tile, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(
                tile,
                f"HDF5 frame {frame_index}",
                (12, self._camera_height - 14),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
            )
            tiles.append(tile)
        self._next_frame += 1
        if self._viewer is None:
            raise RuntimeError("recorded video window is unavailable")
        return self._viewer.show(np.hstack(tiles))

    def close(self) -> None:
        for _role, _label, capture in self._captures:
            try:
                capture.release()
            except Exception:
                pass
        self._captures = []
        if self._viewer is not None:
            self._viewer.close()
            self._viewer = None
        if self._temp_dir.exists():
            shutil.rmtree(self._temp_dir, ignore_errors=True)


def select_window(values: np.ndarray, start_frame: int, max_frames: int) -> tuple[int, int, np.ndarray]:
    if start_frame < 0 or max_frames < 0:
        raise ValueError("start-frame and max-frames must be non-negative")
    stop = len(values) if max_frames == 0 else min(len(values), start_frame + max_frames)
    if start_frame >= stop:
        raise ValueError(f"empty frame window: start={start_frame}, stop={stop}, len={len(values)}")
    return start_frame, stop, values[start_frame:stop]


def video_display_positions(
    start_frame: int,
    stop_frame: int,
    *,
    control_hz: float,
    speed: float,
    max_video_fps: float,
) -> tuple[np.ndarray, float]:
    """Choose source frames so high-speed video is not limited by GUI refresh."""
    display_hz = min(float(control_hz) * float(speed), float(max_video_fps))
    source_frames_per_display = float(control_hz) * float(speed) / display_hz
    positions: list[int] = []
    cursor = float(start_frame)
    while int(cursor) < stop_frame:
        position = min(stop_frame - 1, int(cursor))
        if not positions or position != positions[-1]:
            positions.append(position)
        cursor += source_frames_per_display
    if positions[-1] != stop_frame - 1:
        positions.append(stop_frame - 1)
    return np.asarray(positions, dtype=np.int64), display_hz


def joint_side_slice(side: str) -> slice:
    if side == "left":
        return slice(0, 8)
    if side == "right":
        return slice(8, 16)
    raise ValueError(side)


def eef_side_slice(side: str) -> slice:
    if side == "left":
        return slice(0, 7)
    if side == "right":
        return slice(7, 14)
    raise ValueError(side)


def gripper_signal(opening: float, apply_gripper: bool, open_threshold: float, fixed: float) -> float:
    if not apply_gripper:
        return float(fixed)
    return 0.0 if float(opening) >= float(open_threshold) else 1.0


def build_joint_msg(
    row: np.ndarray,
    side: str,
    *,
    active: bool,
    apply_gripper: bool,
    gripper_open_threshold: float,
    fixed_gripper_signal: float,
) -> Float64MultiArray:
    values = np.asarray(row[joint_side_slice(side)], dtype=np.float64)
    msg = Float64MultiArray()
    msg.data = [
        *[float(x) for x in values[:7]],
        gripper_signal(values[7], apply_gripper, gripper_open_threshold, fixed_gripper_signal),
        1.0 if active else 0.0,
    ]
    return msg


def build_eef_msg(
    row: np.ndarray,
    side: str,
    *,
    active: bool,
    apply_gripper: bool,
    gripper_open_threshold: float,
    fixed_gripper_signal: float,
) -> Float64MultiArray:
    values = np.asarray(row[eef_side_slice(side)], dtype=np.float64)
    msg = Float64MultiArray()
    msg.data = [
        *[float(x) for x in values[:6]],
        gripper_signal(values[6], apply_gripper, gripper_open_threshold, fixed_gripper_signal),
        1.0 if active else 0.0,
    ]
    return msg


def joint_step_stats(rows: np.ndarray, side: str) -> dict[str, float]:
    values = np.asarray(rows[:, joint_side_slice(side)][:, :7], dtype=np.float64)
    if len(values) < 2:
        deltas_deg = np.zeros((1,), dtype=np.float64)
    else:
        deltas_deg = np.max(np.abs(np.diff(values, axis=0)), axis=1) * 180.0 / math.pi
    return {
        "joint_step_deg_max": float(np.max(deltas_deg)),
        "joint_step_deg_p99": float(np.percentile(deltas_deg, 99)),
        "joint_step_deg_p95": float(np.percentile(deltas_deg, 95)),
    }


def eef_step_stats(rows: np.ndarray, side: str) -> dict[str, float]:
    values = np.asarray(rows[:, eef_side_slice(side)], dtype=np.float64)
    if len(values) < 2:
        pos_deltas = np.zeros((1,), dtype=np.float64)
        rot_deltas = np.zeros((1,), dtype=np.float64)
    else:
        pos_deltas = np.linalg.norm(np.diff(values[:, :3], axis=0), axis=1)
        rot_unwrapped = np.unwrap(values[:, 3:6], axis=0)
        rot_deltas = np.linalg.norm(np.diff(rot_unwrapped, axis=0), axis=1)
    return {
        "eef_pos_step_m_max": float(np.max(pos_deltas)),
        "eef_pos_step_m_p99": float(np.percentile(pos_deltas, 99)),
        "eef_pos_step_m_p95": float(np.percentile(pos_deltas, 95)),
        "eef_rot_step_rad_max": float(np.max(rot_deltas)),
        "eef_rot_step_rad_p99": float(np.percentile(rot_deltas, 99)),
        "eef_rot_step_rad_p95": float(np.percentile(rot_deltas, 95)),
    }


def reject_large_steps(rows: np.ndarray, sides: Iterable[str], max_joint_step_deg: float) -> list[str]:
    reasons = []
    for side in sides:
        stats = joint_step_stats(rows, side)
        if stats["joint_step_deg_max"] > max_joint_step_deg:
            reasons.append(
                f"{side} max joint step {stats['joint_step_deg_max']:.3f}deg > {max_joint_step_deg:.3f}deg"
            )
    return reasons


def reject_large_eef_steps(
    rows: np.ndarray,
    sides: Iterable[str],
    max_eef_pos_step_m: float,
    max_eef_rot_step_rad: float,
) -> list[str]:
    reasons = []
    for side in sides:
        stats = eef_step_stats(rows, side)
        if stats["eef_pos_step_m_max"] > max_eef_pos_step_m:
            reasons.append(
                f"{side} max EEF position step {stats['eef_pos_step_m_max']:.4f}m > {max_eef_pos_step_m:.4f}m"
            )
        if stats["eef_rot_step_rad_max"] > max_eef_rot_step_rad:
            reasons.append(
                f"{side} max EEF rotation step {stats['eef_rot_step_rad_max']:.4f}rad > {max_eef_rot_step_rad:.4f}rad"
            )
    return reasons


class ReplayNode(Node):
    def __init__(
        self,
        mode: str,
        left_topic: str,
        right_topic: str,
        left_gripper_target_topic: str,
        right_gripper_target_topic: str,
        actual_joint_states_topic: str,
    ) -> None:
        super().__init__(f"umi_hdf5_{mode}_direct_sdk_replay")
        self.left_pub = self.create_publisher(Float64MultiArray, left_topic, qos_profile_sensor_data)
        self.right_pub = self.create_publisher(Float64MultiArray, right_topic, qos_profile_sensor_data)
        self.left_gripper_target_pub = self.create_publisher(
            # The gripper driver subscribes with reliable QoS.  Keep the
            # high-rate arm target streams best-effort, but publish recorded
            # gripper openings reliably so the two endpoints are compatible.
            Float32, left_gripper_target_topic, qos_profile_system_default
        )
        self.right_gripper_target_pub = self.create_publisher(
            Float32, right_gripper_target_topic, qos_profile_system_default
        )
        self.latest_actual_joint_rad: np.ndarray | None = None
        self.latest_actual_joint_stamp_ns: int | None = None
        self.create_subscription(
            JointState,
            actual_joint_states_topic,
            self._on_actual_joint_state,
            qos_profile_sensor_data,
        )

    def _on_actual_joint_state(self, msg: JointState) -> None:
        if len(msg.position) != 14 or not np.isfinite(np.asarray(msg.position, dtype=np.float64)).all():
            return
        self.latest_actual_joint_rad = np.asarray(msg.position, dtype=np.float64)
        self.latest_actual_joint_stamp_ns = int(msg.header.stamp.sec) * 1_000_000_000 + int(msg.header.stamp.nanosec)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--hdf5", default=str(DEFAULT_HDF5), help="Path to episode data.hdf5")
    parser.add_argument("--mode", choices=("joint", "eef"), default="joint", help="Replay joint targets or end-effector poses")
    parser.add_argument("--key", default=None, help="Dataset key. Defaults to joint for joint mode, eef_pose for eef mode.")
    parser.add_argument("--side", choices=("both", "left", "right"), default="both")
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=0, help="0 means replay to the end")
    parser.add_argument("--control-hz", type=float, default=30.0)
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="timeline multiplier; video-only mode skips source frames above --max-video-fps",
    )
    parser.add_argument(
        "--max-video-fps",
        type=float,
        default=30.0,
        help="maximum displayed FPS for recorded video (default: 30)",
    )
    parser.add_argument("--left-topic", default=None)
    parser.add_argument("--right-topic", default=None)
    parser.add_argument("--max-joint-step-deg", type=float, default=40.0)
    parser.add_argument("--max-eef-pos-step-m", type=float, default=0.05)
    parser.add_argument("--max-eef-rot-step-rad", type=float, default=0.5)
    parser.add_argument("--allow-large-steps", action="store_true")
    parser.set_defaults(apply_gripper=True)
    parser.add_argument("--apply-gripper", dest="apply_gripper", action="store_true", help="Replay gripper from HDF5 joint data")
    parser.add_argument("--no-apply-gripper", dest="apply_gripper", action="store_false", help="Keep grippers open during replay")
    parser.add_argument("--gripper-open-threshold", type=float, default=500.0)
    parser.add_argument(
        "--gripper-command-mode",
        choices=("binary", "target_opening"),
        default="binary",
        help="binary uses the direct-SDK 0/1 field; target_opening publishes raw HDF5 openings as Float32",
    )
    parser.add_argument("--left-gripper-target-topic", default=LEFT_GRIPPER_TARGET_TOPIC)
    parser.add_argument("--right-gripper-target-topic", default=RIGHT_GRIPPER_TARGET_TOPIC)
    parser.add_argument("--gripper-target-min", type=float, default=0.0)
    parser.add_argument("--gripper-target-max", type=float, default=1000.0)
    parser.add_argument(
        "--fixed-gripper-signal",
        type=float,
        default=0.0,
        help="Used when --apply-gripper is not set; direct-SDK maps 0=open, 1=close.",
    )
    parser.add_argument("--pre-inactive-sec", type=float, default=0.5)
    parser.add_argument("--post-inactive-sec", type=float, default=0.5)
    parser.add_argument(
        "--actual-feedback-report",
        type=Path,
        help="write settled actual-SDK encoder feedback versus HDF5 joint targets (joint mode only)",
    )
    parser.add_argument("--actual-joint-states-topic", default=ACTUAL_JOINT_STATE_TOPIC)
    parser.add_argument(
        "--feedback-anchor-count", type=int, default=0,
        help="number of evenly spaced replay frames to settle and compare against actual SDK encoder feedback",
    )
    parser.add_argument(
        "--feedback-settle-sec", type=float, default=1.0,
        help="hold each feedback-anchor target for this long before reading actual SDK feedback",
    )
    parser.add_argument(
        "--show-recorded-videos",
        action="store_true",
        help="show the three original HDF5 MP4 streams synchronized to each replay frame",
    )
    parser.add_argument(
        "--exit-on-video-close",
        action="store_true",
        help="return a nonzero status when q/Esc closes the recorded-video window",
    )
    parser.add_argument("--recorded-video-window", default="TCB705 HDF5 recorded episode")
    parser.add_argument("--camera-width", type=int, default=640)
    parser.add_argument("--camera-height", type=int, default=480)
    parser.add_argument(
        "--camera-viewer-python",
        default="/usr/bin/python3",
        help="GUI-capable Python used for the recorded-video window",
    )
    parser.add_argument("--execute", action="store_true", help="Actually publish joint targets")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.control_hz <= 0 or args.speed <= 0 or args.max_video_fps <= 0:
        raise ValueError("control-hz, speed, and max-video-fps must be positive")
    if args.camera_width <= 0 or args.camera_height <= 0:
        raise ValueError("camera-width and camera-height must be positive")
    if not math.isfinite(args.gripper_target_min) or not math.isfinite(args.gripper_target_max):
        raise ValueError("gripper target limits must be finite")
    if args.actual_feedback_report is not None:
        if not args.execute or args.mode != "joint":
            raise ValueError("--actual-feedback-report requires --execute --mode joint")
        if args.feedback_anchor_count < 1 or args.feedback_settle_sec <= 0:
            raise ValueError("feedback report requires --feedback-anchor-count >= 1 and --feedback-settle-sec > 0")
        if args.actual_feedback_report.exists():
            raise FileExistsError(f"refusing to overwrite feedback report: {args.actual_feedback_report}")

    hdf5_path = Path(args.hdf5).expanduser().resolve()
    key = args.key or ("joint" if args.mode == "joint" else "eef_pose")
    width = 16 if args.mode == "joint" else 14
    left_topic = args.left_topic or (LEFT_JOINT_TOPIC if args.mode == "joint" else LEFT_EEF_TOPIC)
    right_topic = args.right_topic or (RIGHT_JOINT_TOPIC if args.mode == "joint" else RIGHT_EEF_TOPIC)
    values = load_dataset(hdf5_path, key, width)
    start, stop, rows = select_window(values, args.start_frame, args.max_frames)
    video_only = bool(args.show_recorded_videos and not args.execute)
    video_positions, video_display_hz = video_display_positions(
        start,
        stop,
        control_hz=args.control_hz,
        speed=args.speed,
        max_video_fps=args.max_video_fps,
    )
    sides = ["left", "right"] if args.side == "both" else [args.side]
    stats = (
        {side: joint_step_stats(rows, side) for side in sides}
        if args.mode == "joint"
        else {side: eef_step_stats(rows, side) for side in sides}
    )

    report = {
        "hdf5": str(hdf5_path),
        "mode": args.mode,
        "key": key,
        "frames": {"start": start, "stop_exclusive": stop, "count": len(rows)},
        "side": args.side,
        "control_hz": args.control_hz,
        "speed": args.speed,
        "video_display_hz": video_display_hz if args.show_recorded_videos else None,
        "apply_gripper": bool(args.apply_gripper),
        "gripper_command_mode": args.gripper_command_mode,
        "show_recorded_videos": bool(args.show_recorded_videos),
        "topics": {"left": left_topic, "right": right_topic},
        "stats": stats,
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))

    if args.mode == "joint":
        reasons = reject_large_steps(rows, sides, args.max_joint_step_deg)
    else:
        reasons = reject_large_eef_steps(rows, sides, args.max_eef_pos_step_m, args.max_eef_rot_step_rad)
    if args.execute and reasons and not args.allow_large_steps:
        for reason in reasons:
            print(f"REFUSE: {reason}", file=sys.stderr)
        print("Use a smaller frame window or pass --allow-large-steps after checking safety.", file=sys.stderr)
        return 2

    if not args.execute and not args.show_recorded_videos:
        print(f"Dry run only. Add --execute to publish {args.mode} targets.")
        return 0

    recorded_video = (
        Hdf5RecordedVideoPlayback(
            hdf5_path,
            start_frame=start,
            stop_frame=stop,
            camera_width=args.camera_width,
            camera_height=args.camera_height,
            window_name=args.recorded_video_window,
            viewer_python=args.camera_viewer_python,
        )
        if args.show_recorded_videos
        else None
    )
    node: ReplayNode | None = None
    feedback_samples: list[dict[str, object]] = []
    video_closed_by_user = False
    try:
        effective_control_hz = float(args.control_hz) * float(args.speed)
        loop_hz = video_display_hz if video_only else effective_control_hz
        period = 1.0 / loop_hz
        build_msg = build_joint_msg if args.mode == "joint" else build_eef_msg
        inactive_left: Float64MultiArray | None = None
        inactive_right: Float64MultiArray | None = None
        if args.execute:
            rclpy.init(args=None)
            node = ReplayNode(
                args.mode,
                left_topic,
                right_topic,
                args.left_gripper_target_topic,
                args.right_gripper_target_topic,
                args.actual_joint_states_topic,
            )
            # Give DDS discovery time before the first active recorded target.
            time.sleep(0.75)
            inactive_left = build_msg(
                rows[0],
                "left",
                active=False,
                apply_gripper=False,
                gripper_open_threshold=args.gripper_open_threshold,
                fixed_gripper_signal=args.fixed_gripper_signal,
            )
            inactive_right = build_msg(
                rows[0],
                "right",
                active=False,
                apply_gripper=False,
                gripper_open_threshold=args.gripper_open_threshold,
                fixed_gripper_signal=args.fixed_gripper_signal,
            )
            for _ in range(max(1, int(math.ceil(args.pre_inactive_sec * args.control_hz)))):
                if "left" in sides:
                    node.left_pub.publish(inactive_left)
                if "right" in sides:
                    node.right_pub.publish(inactive_right)
                rclpy.spin_once(node, timeout_sec=0.0)
                time.sleep(period)
        else:
            print(
                "Video dry run only: actions are not being published (add --execute for robot replay). "
                f"speed={args.speed:g}x, display_hz={video_display_hz:g}"
            )

        next_t = time.perf_counter()
        published = 0
        frame_indices = video_positions if video_only else np.arange(start, stop, dtype=np.int64)
        feedback_anchors = (
            set(np.linspace(start, stop - 1, min(args.feedback_anchor_count, stop - start), dtype=int).tolist())
            if args.actual_feedback_report is not None
            else set()
        )
        for frame_index in frame_indices:
            frame_index = int(frame_index)
            row = values[frame_index]
            next_t += period
            if node is not None:
                use_target_opening = args.apply_gripper and args.gripper_command_mode == "target_opening"
                arm_apply_gripper = args.apply_gripper and not use_target_opening
                arm_fixed_gripper_signal = -1.0 if use_target_opening else args.fixed_gripper_signal
                left_active_msg: Float64MultiArray | None = None
                right_active_msg: Float64MultiArray | None = None
                if "left" in sides:
                    left_active_msg = build_msg(
                        row,
                        "left",
                        active=True,
                        apply_gripper=arm_apply_gripper,
                        gripper_open_threshold=args.gripper_open_threshold,
                        fixed_gripper_signal=arm_fixed_gripper_signal,
                    )
                    node.left_pub.publish(left_active_msg)
                if "right" in sides:
                    right_active_msg = build_msg(
                        row,
                        "right",
                        active=True,
                        apply_gripper=arm_apply_gripper,
                        gripper_open_threshold=args.gripper_open_threshold,
                        fixed_gripper_signal=arm_fixed_gripper_signal,
                    )
                    node.right_pub.publish(right_active_msg)
                if use_target_opening:
                    left_opening_index = 7 if args.mode == "joint" else 6
                    right_opening_index = 15 if args.mode == "joint" else 13
                    if "left" in sides:
                        node.left_gripper_target_pub.publish(
                            Float32(
                                data=float(
                                    np.clip(
                                        row[left_opening_index],
                                        args.gripper_target_min,
                                        args.gripper_target_max,
                                    )
                                )
                            )
                        )
                    if "right" in sides:
                        node.right_gripper_target_pub.publish(
                            Float32(
                                data=float(
                                    np.clip(
                                        row[right_opening_index],
                                        args.gripper_target_min,
                                        args.gripper_target_max,
                                    )
                                )
                            )
                        )
                rclpy.spin_once(node, timeout_sec=0.0)
                published += 1
                if frame_index in feedback_anchors:
                    settle_deadline = time.monotonic() + args.feedback_settle_sec
                    settle_period = 1.0 / max(1.0, args.control_hz)
                    while time.monotonic() < settle_deadline:
                        # The direct stack deliberately releases a replay input
                        # after a short silence. Re-publish this same target so
                        # an anchor is a real settled encoder measurement, not
                        # the position reached before that release timeout.
                        if left_active_msg is not None:
                            node.left_pub.publish(left_active_msg)
                        if right_active_msg is not None:
                            node.right_pub.publish(right_active_msg)
                        rclpy.spin_once(node, timeout_sec=0.02)
                        time.sleep(settle_period)
                    actual = node.latest_actual_joint_rad
                    target = np.concatenate((row[:7], row[8:15])).astype(np.float64)
                    if actual is None:
                        feedback_samples.append({"frame": frame_index, "status": "missing_actual_feedback"})
                    else:
                        error_deg = np.degrees(actual - target)
                        feedback_samples.append({
                            "frame": frame_index,
                            "status": "ok",
                            "actual_feedback_stamp_ns": node.latest_actual_joint_stamp_ns,
                            "target_joint_rad": target.tolist(),
                            "actual_joint_rad": actual.tolist(),
                            "error_deg": error_deg.tolist(),
                            "abs_error_deg_max": float(np.max(np.abs(error_deg))),
                        })
                    next_t = time.perf_counter()
            if recorded_video is not None and not recorded_video.show(frame_index):
                print("Recorded-video window closed by user; stopping replay.")
                video_closed_by_user = True
                break
            sleep_t = next_t - time.perf_counter()
            if sleep_t > 0:
                time.sleep(sleep_t)
            else:
                next_t = time.perf_counter()

        if node is not None and inactive_left is not None and inactive_right is not None:
            for _ in range(max(1, int(math.ceil(args.post_inactive_sec * args.control_hz)))):
                if "left" in sides:
                    node.left_pub.publish(inactive_left)
                if "right" in sides:
                    node.right_pub.publish(inactive_right)
                rclpy.spin_once(node, timeout_sec=0.0)
                time.sleep(period)
        if args.actual_feedback_report is not None:
            ok_errors = np.asarray([sample["error_deg"] for sample in feedback_samples if sample["status"] == "ok"], dtype=np.float64)
            feedback_report = {
                "hdf5": str(hdf5_path),
                "mode": args.mode,
                "actual_joint_states_topic": args.actual_joint_states_topic,
                "feedback_anchor_count_requested": args.feedback_anchor_count,
                "feedback_settle_sec": args.feedback_settle_sec,
                "joint_order": [
                    *[f"left_j{i}" for i in range(1, 8)],
                    *[f"right_j{i}" for i in range(1, 8)],
                ],
                "samples": feedback_samples,
                "summary": (
                    {
                        "successful_samples": int(len(ok_errors)),
                        "joint_abs_error_deg_p95": np.quantile(np.abs(ok_errors), 0.95, axis=0).tolist(),
                        "joint_abs_error_deg_max": np.max(np.abs(ok_errors), axis=0).tolist(),
                        "joint_abs_error_deg_global_max": float(np.max(np.abs(ok_errors))),
                    }
                    if len(ok_errors)
                    else {"successful_samples": 0}
                ),
            }
            args.actual_feedback_report.parent.mkdir(parents=True, exist_ok=True)
            args.actual_feedback_report.write_text(json.dumps(feedback_report, indent=2) + "\n", encoding="utf-8")
            print(f"wrote actual-feedback report: {args.actual_feedback_report}")
            print(f"{args.mode} replay publish done. published={published}")
    finally:
        if recorded_video is not None:
            recorded_video.close()
        if node is not None:
            node.destroy_node()
            rclpy.shutdown()
    return 130 if video_closed_by_user and args.exit_on_video_close else 0


if __name__ == "__main__":
    raise SystemExit(main())
