#!/usr/bin/env python3
"""Replay recorded dual-arm LeRobot joint-target actions on TCB705.

The replay contract for any compatible dual-arm joint-target dataset is:

    action[0:7]   left arm joint target, radians
    action[7]     left gripper opening, normalized 0..1
    action[8:15]  right arm joint target, radians
    action[15]    right gripper opening, normalized 0..1

The script publishes the recorded absolute targets directly to the current
TCB705 direct-SDK replay topics. It does not run policy inference and does not
apply joint or workspace limits. ``--show-cameras`` displays current ROS camera
topics; ``--show-recorded-videos`` instead displays the three recorded LeRobot
video streams matched to each replayed action frame.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
import struct
import subprocess
import threading
import time


COMBINED_PYTHON = "/home/ubuntu/miniconda3/envs/lerobot_pi05/bin/python"
ROS_DISTRO = os.environ.get("ROS_DISTRO") or "jazzy"
ROS_ROOT = Path(f"/opt/ros/{ROS_DISTRO}")
ROS_LIB_DIR = ROS_ROOT / "lib"
ROS_SITE_PACKAGES = ROS_LIB_DIR / "python3.12" / "site-packages"
BASE_DIR = Path(__file__).resolve().parent
PIPELINE_ROOT = BASE_DIR.parents[2]
LEROBOT_SRC_DIR = PIPELINE_ROOT / "code" / "lerobot" / "src"

DEFAULT_DATASET_ROOT = (
    PIPELINE_ROOT
    / "data"
    / "lerobot_v3"
    / "dual_arm_fold_shorts_joint_target_state16_top140_clean_v1"
)
DEFAULT_DEBUG_DIR = BASE_DIR / "replay_reports"
DEFAULT_CAMERA_VIEWER = BASE_DIR / "replay_camera_viewer.py"
DEFAULT_RECORDED_VIDEO_REPO_ID = "local/tcb705_dual_fold_shorts_joint_target_state16_top140_clean_v1"
DEFAULT_GRIPPER_TARGET_CLOSED = 3.0
DEFAULT_GRIPPER_TARGET_OPEN = 1000.0


def ensure_runtime() -> None:
    current_python = os.path.realpath(sys.executable)
    target_python = os.path.realpath(COMBINED_PYTHON)
    current_ld = os.environ.get("LD_LIBRARY_PATH", "")
    required = [str(ROS_LIB_DIR)] if ROS_LIB_DIR.is_dir() else []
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
for path in (BASE_DIR, LEROBOT_SRC_DIR, ROS_SITE_PACKAGES):
    if path.is_dir() and str(path) not in sys.path:
        sys.path.insert(0, str(path))

import numpy as np  # noqa: E402
import pyarrow.dataset as pads  # noqa: E402
import cv2  # noqa: E402
import rclpy  # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.signals import SignalHandlerOptions  # noqa: E402
from sensor_msgs.msg import Image  # noqa: E402
from std_msgs.msg import Float32, Float64MultiArray  # noqa: E402


def read_episode_actions(dataset_root: Path, episode: int) -> tuple[np.ndarray, np.ndarray]:
    data_dir = dataset_root / "data"
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dataset data directory not found: {data_dir}")
    table = pads.dataset(str(data_dir), format="parquet").to_table(
        filter=pads.field("episode_index") == int(episode),
        columns=["frame_index", "action"],
    )
    if table.num_rows == 0:
        raise RuntimeError(f"Episode {episode} does not exist or contains no frames")
    frames = np.asarray(table["frame_index"].to_pylist(), dtype=np.int64)
    actions = np.asarray(table["action"].to_pylist(), dtype=np.float64)
    order = np.argsort(frames)
    if actions.shape[1:] != (16,):
        raise RuntimeError(f"Expected action shape [N,16], got {actions.shape}")
    return frames[order], actions[order]


def load_total_episodes(dataset_root: Path) -> int:
    info_path = dataset_root / "meta" / "info.json"
    if not info_path.is_file():
        return -1
    return int(json.loads(info_path.read_text(encoding="utf-8")).get("total_episodes", -1))


class DualArmReplayBridge:
    def __init__(
        self,
        left_target_topic: str,
        right_target_topic: str,
        left_gripper_target_topic: str,
        right_gripper_target_topic: str,
        global_image_topic: str,
        left_wrist_image_topic: str,
        right_wrist_image_topic: str,
        camera_width: int,
        camera_height: int,
        show_cameras: bool,
        camera_window: str,
        camera_viewer_python: str,
    ) -> None:
        if not rclpy.ok():
            rclpy.init(args=None, signal_handler_options=SignalHandlerOptions.NO)
        self._lock = threading.Lock()
        self._camera_width = int(camera_width)
        self._camera_height = int(camera_height)
        self._camera_viewer = (
            CameraWindow(camera_window, camera_viewer_python)
            if show_cameras
            else None
        )
        self._camera_frames: dict[str, np.ndarray] = {}
        self._camera_errors: dict[str, str] = {}
        self._camera_topics = {
            "global": global_image_topic,
            "left_wrist": left_wrist_image_topic,
            "right_wrist": right_wrist_image_topic,
        }
        self._node = Node("tcb705_dual_recorded_joint_target_replay")
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self._node)
        self._left_pub = self._node.create_publisher(Float64MultiArray, left_target_topic, 10)
        self._right_pub = self._node.create_publisher(Float64MultiArray, right_target_topic, 10)
        self._left_gripper_target_pub = self._node.create_publisher(
            Float32, left_gripper_target_topic, 10
        )
        self._right_gripper_target_pub = self._node.create_publisher(
            Float32, right_gripper_target_topic, 10
        )
        self._node.create_subscription(
            Image, global_image_topic, lambda msg: self._on_camera("global", msg), 10
        )
        self._node.create_subscription(
            Image, left_wrist_image_topic, lambda msg: self._on_camera("left_wrist", msg), 10
        )
        self._node.create_subscription(
            Image, right_wrist_image_topic, lambda msg: self._on_camera("right_wrist", msg), 10
        )
        self._thread = threading.Thread(target=self._spin, daemon=True, name="dual-replay-ros")
        self._thread.start()
        # Allow DDS discovery before publishing the first recorded target.
        time.sleep(0.75)

    def _spin(self) -> None:
        try:
            self._executor.spin()
        except ExternalShutdownException:
            pass

    @staticmethod
    def _image_msg_to_bgr(msg: Image) -> np.ndarray:
        encoding = (msg.encoding or "").lower()
        channels_by_encoding = {
            "rgb8": 3,
            "bgr8": 3,
            "rgba8": 4,
            "bgra8": 4,
            "8uc3": 3,
            "mono8": 1,
        }
        if encoding not in channels_by_encoding:
            raise RuntimeError(f"unsupported encoding={msg.encoding!r}")
        channels = channels_by_encoding[encoding]
        height, width, step = int(msg.height), int(msg.width), int(msg.step)
        min_step = width * channels
        if height <= 0 or width <= 0 or step < min_step:
            raise RuntimeError(
                f"invalid layout height={height} width={width} step={step} encoding={msg.encoding!r}"
            )
        data = np.frombuffer(msg.data, dtype=np.uint8)
        needed = height * step
        if data.size < needed:
            raise RuntimeError(f"image payload too short: {data.size} < {needed}")
        pixels = data[:needed].reshape(height, step)[:, :min_step].reshape(height, width, channels)
        if encoding in ("rgb8", "8uc3"):
            bgr = pixels[:, :, ::-1]
        elif encoding == "bgr8":
            bgr = pixels[:, :, :3]
        elif encoding == "rgba8":
            bgr = pixels[:, :, [2, 1, 0]]
        elif encoding == "bgra8":
            bgr = pixels[:, :, :3]
        else:  # mono8
            bgr = np.repeat(pixels, 3, axis=2)
        return np.ascontiguousarray(bgr)

    def _on_camera(self, role: str, msg: Image) -> None:
        try:
            frame = self._image_msg_to_bgr(msg)
        except Exception as exc:
            with self._lock:
                self._camera_errors[role] = str(exc)
            return
        with self._lock:
            self._camera_frames[role] = frame
            self._camera_errors.pop(role, None)

    def wait_cameras_ready(self, timeout_sec: float = 5.0) -> None:
        deadline = time.monotonic() + float(timeout_sec)
        roles = ("global", "left_wrist", "right_wrist")
        while time.monotonic() < deadline:
            with self._lock:
                if all(role in self._camera_frames for role in roles):
                    return
                errors = dict(self._camera_errors)
            if errors:
                detail = ", ".join(f"{role}: {error}" for role, error in sorted(errors.items()))
                raise RuntimeError(f"Camera decode failed: {detail}")
            time.sleep(0.02)
        with self._lock:
            missing = [role for role in roles if role not in self._camera_frames]
        raise RuntimeError(f"Timed out waiting for cameras: missing={missing}, topics={self._camera_topics}")

    def show_camera_view(self, window_name: str) -> bool:
        roles = (("global", "GLOBAL"), ("left_wrist", "LEFT WRIST"), ("right_wrist", "RIGHT WRIST"))
        with self._lock:
            frames = {role: frame.copy() for role, _ in roles if (frame := self._camera_frames.get(role)) is not None}
            errors = dict(self._camera_errors)
        tiles = []
        tile_height = self._camera_height
        for role, label in roles:
            frame = frames.get(role)
            if frame is None:
                tile = np.zeros((tile_height, self._camera_width, 3), dtype=np.uint8)
                text = f"{label}: waiting"
                if role in errors:
                    text = f"{label}: {errors[role][:42]}"
                cv2.putText(tile, text, (12, tile_height // 2), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 200, 255), 1)
            else:
                scale = min(self._camera_width / frame.shape[1], tile_height / frame.shape[0])
                resized = cv2.resize(
                    frame,
                    (max(1, int(round(frame.shape[1] * scale))), max(1, int(round(frame.shape[0] * scale)))),
                    interpolation=cv2.INTER_AREA,
                )
                tile = np.zeros((tile_height, self._camera_width, 3), dtype=np.uint8)
                y0 = (tile_height - resized.shape[0]) // 2
                x0 = (self._camera_width - resized.shape[1]) // 2
                tile[y0 : y0 + resized.shape[0], x0 : x0 + resized.shape[1]] = resized
                cv2.putText(tile, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            tiles.append(tile)
        panel = np.hstack(tiles)
        if self._camera_viewer is None:
            return True
        return self._camera_viewer.show(panel)

    def publish_action(
        self,
        action: np.ndarray,
        apply_gripper: bool,
        gripper_command_mode: str,
        gripper_target_closed: float,
        gripper_target_open: float,
    ) -> None:
        action = np.asarray(action, dtype=np.float64).reshape(16)
        use_target_opening = apply_gripper and gripper_command_mode == "target_opening"
        left_gripper = (
            -1.0
            if use_target_opening or not apply_gripper
            else (0.0 if action[7] >= 0.5 else 1.0)
        )
        right_gripper = (
            -1.0
            if use_target_opening or not apply_gripper
            else (0.0 if action[15] >= 0.5 else 1.0)
        )
        left = Float64MultiArray()
        left.data = [*action[:7].tolist(), left_gripper, 1.0]
        right = Float64MultiArray()
        right.data = [*action[8:15].tolist(), right_gripper, 1.0]
        self._left_pub.publish(left)
        self._right_pub.publish(right)
        if use_target_opening:
            span = float(gripper_target_open) - float(gripper_target_closed)
            left_target = float(gripper_target_closed) + span * float(np.clip(action[7], 0.0, 1.0))
            right_target = float(gripper_target_closed) + span * float(np.clip(action[15], 0.0, 1.0))
            self._left_gripper_target_pub.publish(Float32(data=left_target))
            self._right_gripper_target_pub.publish(Float32(data=right_target))

    def close(self) -> None:
        try:
            self._executor.shutdown()
            self._node.destroy_node()
        except Exception:
            pass
        try:
            if self._camera_viewer is not None:
                self._camera_viewer.close()
        except Exception:
            pass


class CameraWindow:
    """Send panels to a GUI-capable system-Python OpenCV process."""

    def __init__(self, window_name: str, python_bin: str) -> None:
        viewer = DEFAULT_CAMERA_VIEWER
        if not viewer.is_file():
            raise FileNotFoundError(f"camera viewer helper not found: {viewer}")
        self._process = subprocess.Popen(
            [python_bin, str(viewer), window_name],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=None,
            bufsize=0,
        )

    def show(self, panel: np.ndarray) -> bool:
        if self._process.stdin is None or self._process.stdout is None:
            raise RuntimeError("camera viewer pipes are unavailable")
        ok, encoded = cv2.imencode(".jpg", panel, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
        if not ok:
            raise RuntimeError("failed to encode camera panel")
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


class RecordedEpisodeVideoPlayback:
    """Decode the recorded three-camera LeRobot video in lockstep with replay."""

    _roles = (
        ("observation.images.global", "GLOBAL"),
        ("observation.images.left_wrist", "LEFT WRIST"),
        ("observation.images.right_wrist", "RIGHT WRIST"),
    )

    def __init__(
        self,
        dataset_root: Path,
        episode: int,
        camera_width: int,
        camera_height: int,
        window_name: str,
        viewer_python: str,
    ) -> None:
        # The stored videos use AV1.  This host's OpenCV cannot decode them,
        # while LeRobot's PyAV reader keeps a sequential decoder cache.
        self._dataset = LeRobotDataset(
            DEFAULT_RECORDED_VIDEO_REPO_ID,
            root=dataset_root,
            return_uint8=True,
            video_backend="pyav",
        )
        episodes = self._dataset.meta.episodes
        row = dict(episodes.select([episode])[0]) if hasattr(episodes, "select") else dict(episodes.iloc[episode])
        self._dataset_start = int(row["dataset_from_index"])
        self._dataset_stop = int(row["dataset_to_index"])
        self._episode = int(episode)
        self._camera_width = int(camera_width)
        self._camera_height = int(camera_height)
        self._viewer = CameraWindow(window_name, viewer_python)

    @staticmethod
    def _to_bgr(image: object) -> np.ndarray:
        array = image.detach().cpu().numpy()  # type: ignore[union-attr]
        if array.ndim != 3 or array.shape[0] != 3:
            raise RuntimeError(f"expected RGB CHW recorded image, got {array.shape}")
        return np.ascontiguousarray(array.transpose(1, 2, 0)[:, :, ::-1])

    def show(self, frame_index: int) -> bool:
        dataset_index = self._dataset_start + int(frame_index)
        if not self._dataset_start <= dataset_index < self._dataset_stop:
            raise RuntimeError(
                f"recorded video frame out of range: episode={self._episode} frame={frame_index}"
            )
        item = self._dataset[dataset_index]
        tiles = []
        for key, label in self._roles:
            if key not in item:
                raise KeyError(f"recorded dataset item has no {key}")
            image = self._to_bgr(item[key])
            scale = min(self._camera_width / image.shape[1], self._camera_height / image.shape[0])
            resized = cv2.resize(
                image,
                (max(1, int(round(image.shape[1] * scale))), max(1, int(round(image.shape[0] * scale)))),
                interpolation=cv2.INTER_AREA,
            )
            tile = np.zeros((self._camera_height, self._camera_width, 3), dtype=np.uint8)
            y0 = (self._camera_height - resized.shape[0]) // 2
            x0 = (self._camera_width - resized.shape[1]) // 2
            tile[y0 : y0 + resized.shape[0], x0 : x0 + resized.shape[1]] = resized
            cv2.putText(tile, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.putText(
                tile,
                f"episode {self._episode} / frame {frame_index}",
                (12, self._camera_height - 14),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 255),
                1,
            )
            tiles.append(tile)
        return self._viewer.show(np.hstack(tiles))

    def close(self) -> None:
        self._viewer.close()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", default=str(DEFAULT_DATASET_ROOT))
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument(
        "--end-episode",
        type=int,
        default=None,
        help="inclusive final episode for continuous recorded-video playback; requires --dry-run when different from --episode",
    )
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=0, help="0 means replay until episode end")
    parser.add_argument("--control-hz", type=float, default=30.0)
    parser.add_argument(
        "--speed",
        type=float,
        default=1.0,
        help="timeline multiplier for both recorded video and published actions; 1=dataset rate, 2=2x, 0.5=half speed",
    )
    parser.add_argument(
        "--max-video-fps",
        type=float,
        default=30.0,
        help="dry-run recorded-video display cap; above this source frames are skipped so high --speed is real (default: 30)",
    )
    parser.add_argument("--left-target-topic", default="/left/rollout/joint_position_absolute_raw")
    parser.add_argument("--right-target-topic", default="/right/rollout/joint_position_absolute_raw")
    parser.add_argument(
        "--gripper-command-mode",
        choices=["binary", "target_opening"],
        default="binary",
        help="binary uses the direct-SDK 0/1 field; target_opening publishes continuous Float32 targets",
    )
    parser.add_argument(
        "--left-gripper-target-topic",
        default="/fd_robot/manipulator/receive_movetgt_left",
    )
    parser.add_argument(
        "--right-gripper-target-topic",
        default="/fd_robot/manipulator/receive_movetgt_right",
    )
    parser.add_argument("--gripper-target-closed", type=float, default=DEFAULT_GRIPPER_TARGET_CLOSED)
    parser.add_argument("--gripper-target-open", type=float, default=DEFAULT_GRIPPER_TARGET_OPEN)
    parser.add_argument("--global-image-topic", default="/global_camera/color/image_raw")
    parser.add_argument("--left-wrist-image-topic", default="/left_wrist_camera/color/image_raw")
    parser.add_argument("--right-wrist-image-topic", default="/right_wrist_camera/color/image_raw")
    display_group = parser.add_mutually_exclusive_group()
    display_group.add_argument(
        "--show-cameras",
        action="store_true",
        help="show current global/left-wrist/right-wrist ROS camera streams during replay",
    )
    display_group.add_argument(
        "--show-recorded-videos",
        action="store_true",
        help="show recorded LeRobot global/left-wrist/right-wrist videos synchronized to replay actions",
    )
    parser.add_argument("--camera-window", default="TCB705 replay cameras")
    parser.add_argument("--recorded-video-window", default="TCB705 recorded episode")
    parser.add_argument("--camera-width", type=int, default=640)
    parser.add_argument("--camera-height", type=int, default=480)
    parser.add_argument(
        "--camera-viewer-python",
        default="/usr/bin/python3",
        help="GUI-capable Python used for the camera window",
    )
    parser.add_argument("--apply-gripper", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--debug-dir", default="")
    return parser


def video_display_positions(
    frame_count: int,
    *,
    control_hz: float,
    speed: float,
    max_video_fps: float,
) -> tuple[np.ndarray, float]:
    """Select source frames to make fast video playback observable on a GUI."""
    display_hz = min(float(control_hz) * float(speed), float(max_video_fps))
    source_frames_per_display = float(control_hz) * float(speed) / display_hz
    positions: list[int] = []
    cursor = 0.0
    while int(cursor) < frame_count:
        position = min(frame_count - 1, int(cursor))
        if not positions or position != positions[-1]:
            positions.append(position)
        cursor += source_frames_per_display
    if positions[-1] != frame_count - 1:
        positions.append(frame_count - 1)
    return np.asarray(positions, dtype=np.int64), display_hz


def main() -> int:
    args = build_parser().parse_args()
    dataset_root = Path(args.dataset_root).expanduser().resolve()
    if not (dataset_root / "meta").is_dir():
        raise FileNotFoundError(f"Dataset meta/ not found: {dataset_root}")
    if args.control_hz <= 0 or args.speed <= 0 or args.max_video_fps <= 0:
        raise ValueError("control-hz, speed, and max-video-fps must be positive")
    if args.start_frame < 0 or args.max_frames < 0:
        raise ValueError("frame arguments must be non-negative")
    if args.camera_width <= 0 or args.camera_height <= 0:
        raise ValueError("camera-width and camera-height must be positive")
    if not np.isfinite(args.gripper_target_closed) or not np.isfinite(args.gripper_target_open):
        raise ValueError("gripper target endpoints must be finite")
    if args.show_cameras and args.dry_run:
        raise ValueError("--show-cameras requires live ROS replay; omit --dry-run")

    end_episode = args.episode if args.end_episode is None else int(args.end_episode)
    if end_episode < args.episode:
        raise ValueError("--end-episode must be greater than or equal to --episode")
    if end_episode != args.episode and not args.dry_run:
        raise ValueError(
            "multi-episode replay is video dry-run only; replay each episode separately on the robot "
            "so the arms can be reset safely between episodes"
        )
    total_episodes = load_total_episodes(dataset_root)
    if total_episodes >= 0 and not (0 <= args.episode <= end_episode < total_episodes):
        raise ValueError(f"episode range out of bounds 0..{total_episodes - 1}: {args.episode}..{end_episode}")

    debug_dir = (
        Path(args.debug_dir).expanduser().resolve()
        if args.debug_dir
        else DEFAULT_DEBUG_DIR / time.strftime("%Y%m%d_%H%M%S")
    )
    debug_dir.mkdir(parents=True, exist_ok=False)
    debug_file = (debug_dir / "replay.jsonl").open("w", encoding="utf-8")
    effective_control_hz = float(args.control_hz * args.speed)
    fast_video_mode = bool(args.dry_run and args.show_recorded_videos)
    video_display_hz = min(effective_control_hz, float(args.max_video_fps))
    (debug_dir / "run_config.json").write_text(
        json.dumps(
            {
                "args": vars(args),
                "dataset_root": str(dataset_root),
                "effective_control_hz": effective_control_hz,
                "video_display_hz": video_display_hz if fast_video_mode else None,
                "camera_topics": {
                    "global": args.global_image_topic,
                    "left_wrist": args.left_wrist_image_topic,
                    "right_wrist": args.right_wrist_image_topic,
                },
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )

    bridge = (
        None
        if args.dry_run
        else DualArmReplayBridge(
            args.left_target_topic,
            args.right_target_topic,
            args.left_gripper_target_topic,
            args.right_gripper_target_topic,
            args.global_image_topic,
            args.left_wrist_image_topic,
            args.right_wrist_image_topic,
            args.camera_width,
            args.camera_height,
            args.show_cameras,
            args.camera_window,
            args.camera_viewer_python,
        )
    )
    published = 0
    stopped = False
    try:
        print(
            f"Replay episodes={args.episode}..{end_episode} control_hz={args.control_hz:g} "
            f"speed={args.speed:g} effective_control_hz={effective_control_hz:g} "
            f"dry_run={args.dry_run} apply_gripper={args.apply_gripper} "
            f"gripper_command_mode={args.gripper_command_mode}"
        )
        print(f"dataset={dataset_root}")
        print(f"topics={args.left_target_topic}, {args.right_target_topic}")
        if args.apply_gripper and args.gripper_command_mode == "target_opening":
            print(
                "gripper_targets="
                f"{args.left_gripper_target_topic}, {args.right_gripper_target_topic}; "
                f"closed={args.gripper_target_closed:g}, open={args.gripper_target_open:g}"
            )
        if fast_video_mode:
            print(
                f"recorded_video_display_hz={video_display_hz:g}; source frames are skipped above this rate "
                "so the requested speed is preserved"
            )
        if args.show_cameras:
            print(
                "camera_topics="
                f"{args.global_image_topic}, {args.left_wrist_image_topic}, {args.right_wrist_image_topic}"
            )
            if bridge is None:
                raise RuntimeError("internal error: live camera mode requires replay bridge")
            bridge.wait_cameras_ready()
            print(f"camera_window={args.camera_window} (press q or Esc to stop replay)")
        if args.show_recorded_videos:
            print(f"recorded_video_window={args.recorded_video_window} (press q or Esc to stop replay)")

        for episode in range(args.episode, end_episode + 1):
            frames, actions = read_episode_actions(dataset_root, episode)
            start = int(args.start_frame) if episode == args.episode else 0
            stop = len(actions) if args.max_frames == 0 else min(len(actions), start + int(args.max_frames))
            if start >= stop:
                raise RuntimeError(
                    f"No frames to replay: episode={episode} start={start}, stop={stop}, episode_len={len(actions)}"
                )
            selected_frames = frames[start:stop]
            selected_actions = actions[start:stop]
            if fast_video_mode:
                positions, loop_hz = video_display_positions(
                    len(selected_frames),
                    control_hz=args.control_hz,
                    speed=args.speed,
                    max_video_fps=args.max_video_fps,
                )
            else:
                positions = np.arange(len(selected_frames), dtype=np.int64)
                loop_hz = effective_control_hz
            period = 1.0 / float(loop_hz)
            recorded_video = (
                RecordedEpisodeVideoPlayback(
                    dataset_root,
                    episode,
                    args.camera_width,
                    args.camera_height,
                    args.recorded_video_window,
                    args.camera_viewer_python,
                )
                if args.show_recorded_videos
                else None
            )
            try:
                print(
                    f"Episode {episode}: source_frames={int(selected_frames[0])}..{int(selected_frames[-1])} "
                    f"count={len(selected_actions)} displayed={len(positions)} loop_hz={loop_hz:g}"
                )
                next_t = time.perf_counter()
                for displayed_step, position in enumerate(positions):
                    frame = selected_frames[int(position)]
                    action = selected_actions[int(position)]
                    next_t += period
                    if recorded_video is not None and not recorded_video.show(int(frame)):
                        print("Replay stopped by recorded-video window key press.")
                        stopped = True
                        break
                    if bridge is not None:
                        if args.show_cameras and not bridge.show_camera_view(args.camera_window):
                            print("Replay stopped by camera window key press.")
                            stopped = True
                            break
                        bridge.publish_action(
                            action,
                            args.apply_gripper,
                            args.gripper_command_mode,
                            args.gripper_target_closed,
                            args.gripper_target_open,
                        )
                        published += 1
                    debug_file.write(
                        json.dumps(
                            {
                                "episode": episode,
                                "displayed_step": displayed_step,
                                "source_frame": int(frame),
                                "action": action.tolist(),
                            },
                            ensure_ascii=False,
                        )
                        + "\n"
                    )
                    debug_file.flush()
                    sleep_t = next_t - time.perf_counter()
                    if sleep_t > 0:
                        time.sleep(sleep_t)
                    else:
                        next_t = time.perf_counter()
                if stopped:
                    break
            finally:
                if recorded_video is not None:
                    recorded_video.close()
        print(f"Replay done. published={published}, report={debug_dir}")
    finally:
        debug_file.close()
        if bridge is not None:
            bridge.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
