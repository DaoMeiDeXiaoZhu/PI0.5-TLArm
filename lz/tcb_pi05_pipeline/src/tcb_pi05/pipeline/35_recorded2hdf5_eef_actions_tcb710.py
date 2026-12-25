#!/usr/bin/env python3
"""Collect a time-aligned 30 Hz TCB710 EEF-delta LeRobot v3 dataset.

The external SpaceMouse stack remains responsible for teleoperation. This
recorder is read-only: it subscribes to measured joints/TCP pose, IK targets,
raw SpaceMouse deltas and gripper commands, and reads both D435 cameras.

For strict observation/action alignment, frame t is buffered until frame t+1.
The policy action is the measured base-frame TCP transition t -> t+1, not a
single raw SpaceMouse message (the raw topic can publish faster than 30 Hz).
"""

from __future__ import annotations

import argparse
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import importlib.util
import math
import os
from pathlib import Path
import shutil
import sys
import threading
import time
from types import ModuleType
from typing import Any


COMBINED_PYTHON = "/home/ubuntu/miniconda3/envs/lerobot_pi05/bin/python"
REQUIRED_LD_DIR = "/home/ubuntu/miniconda3/envs/tcb705/lib"
ROS_DISTRO = os.environ.get("SPACEMOUSE_ROS_DISTRO") or os.environ.get("ROS_DISTRO") or "jazzy"
ROS_ROOT = Path(f"/opt/ros/{ROS_DISTRO}")
ROS_LIB_DIR = ROS_ROOT / "lib"
ROS_PYTHON_SITE_PACKAGES = ROS_LIB_DIR / "python3.12" / "site-packages"
BASE_DIR = Path(__file__).resolve().parent
PIPELINE_ROOT = Path(__file__).resolve().parents[3]
LEROBOT_SRC_DIR = PIPELINE_ROOT / "code" / "lerobot" / "src"
CAMERA_MODULE_PATH = BASE_DIR / "09_collect_spacemouse_episode_tcb710.py"


def ensure_runtime() -> None:
    current_python = os.path.realpath(sys.executable)
    target_python = os.path.realpath(COMBINED_PYTHON)
    current_ld = os.environ.get("LD_LIBRARY_PATH", "")
    required = [REQUIRED_LD_DIR]
    if ROS_LIB_DIR.is_dir():
        required.append(str(ROS_LIB_DIR))
    if current_python == target_python and all(path in current_ld for path in required):
        return
    env = os.environ.copy()
    parts = [part for part in current_ld.split(":") if part]
    env["LD_LIBRARY_PATH"] = ":".join([path for path in required if path not in parts] + parts)
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONPATH", None)
    os.execvpe(COMBINED_PYTHON, [COMBINED_PYTHON, *sys.argv], env)


ensure_runtime()
for path in (BASE_DIR, LEROBOT_SRC_DIR, ROS_PYTHON_SITE_PACKAGES):
    if path.is_dir() and str(path) not in sys.path:
        sys.path.insert(0, str(path))

import numpy as np  # noqa: E402
import rclpy  # noqa: E402
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.signals import SignalHandlerOptions  # noqa: E402
from sensor_msgs.msg import JointState  # noqa: E402
from std_msgs.msg import Float64MultiArray, UInt16  # noqa: E402
from lerobot.datasets.lerobot_dataset import LeRobotDataset  # noqa: E402
from lerobot.utils.constants import ACTION, OBS_STATE  # noqa: E402
from camera_launch import generate_launch_description  # noqa: E402

from tcb710_eef_pipeline_common import (  # noqa: E402
    ACTION_NAMES,
    DATASET_REPO_ID,
    DATASET_ROOT,
    DEFAULT_SAFETY_LIMITS,
    FPS,
    IK_STATUS_NAMES,
    JOINT_NAMES,
    PIPELINE_VERSION,
    STATE_NAMES,
    TASK,
    TCP_POSE_NAMES,
    TIMING_NAMES,
    action_limit_reason,
    eef_delta_from_poses,
    state_from_measurement,
)


def load_module(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module: {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


camera_module = load_module("tcb710_camera_collector", CAMERA_MODULE_PATH)
camera_module.CAMERA_OPEN_ATTEMPTS = 4
step1 = camera_module.step1
step2 = camera_module.step2

DEFAULT_STATE_TOPIC = "/joint_states_single"
DEFAULT_POSE_TOPIC = "/fd_robot/arm_pose_single_left"
DEFAULT_TARGET_TOPIC = "/teleop/joint_targets_single_left"
DEFAULT_RAW_DELTA_TOPIC = "/rollout/cartesian_delta_action_raw"
DEFAULT_GRIPPER_TOPIC = "/fd_robot/fd_gripper_single"
MAX_SOURCE_AGE_SEC = 0.20
CAMERA_WAIT_MS = 25
GRIPPER_POLL_SEC = 0.20


@dataclass
class RosSnapshot:
    joints_deg: list[float]
    pose7: list[float]
    target_joints_deg: list[float] | None
    commanded_gripper: float
    state_age: float
    pose_age: float
    target_age: float
    raw_age: float
    raw_delta_sum: np.ndarray
    raw_count: int
    target_count: int


class RosReadOnlyMonitor:
    def __init__(
        self,
        state_topic: str,
        pose_topic: str,
        target_topic: str,
        raw_delta_topic: str,
        gripper_topic: str,
    ) -> None:
        if not rclpy.ok():
            rclpy.init(args=None, signal_handler_options=SignalHandlerOptions.NO)
        self._lock = threading.Lock()
        self._node = Node("tcb710_eef_lerobot_recorder")
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self._node)
        self._joints: list[float] | None = None
        self._pose: list[float] | None = None
        self._target: list[float] | None = None
        self._gripper_command = 1.0
        self._state_stamp = self._pose_stamp = self._target_stamp = self._raw_stamp = 0.0
        self._raw_sum = np.zeros(6, dtype=np.float64)
        self._raw_count = 0
        self._target_count = 0
        self._node.create_subscription(JointState, state_topic, self._on_state, 20)
        self._node.create_subscription(Float64MultiArray, pose_topic, self._on_pose, 20)
        self._node.create_subscription(JointState, target_topic, self._on_target, 20)
        self._node.create_subscription(Float64MultiArray, raw_delta_topic, self._on_raw_delta, 50)
        self._node.create_subscription(UInt16, gripper_topic, self._on_gripper, 20)
        self._thread = threading.Thread(target=self._spin, daemon=True, name="eef-recorder-ros")
        self._thread.start()
        self._thread = threading.Thread(target=generate_launch_description, daemon=True, name="open_cameras")
        self._thread.start()

    def _spin(self) -> None:
        try:
            self._executor.spin()
        except ExternalShutdownException:
            pass

    def _on_state(self, msg: JointState) -> None:
        if len(msg.position) < 7:
            return
        with self._lock:
            self._joints = [math.degrees(float(value)) for value in msg.position[:7]]
            self._state_stamp = time.monotonic()

    def _on_pose(self, msg: Float64MultiArray) -> None:
        if len(msg.data) < 7:
            return
        pose = [float(value) for value in msg.data[:7]]
        if not np.isfinite(pose).all():
            return
        with self._lock:
            self._pose = pose
            self._pose_stamp = time.monotonic()

    def _on_target(self, msg: JointState) -> None:
        if len(msg.position) < 7:
            return
        with self._lock:
            self._target = [math.degrees(float(value)) for value in msg.position[:7]]
            self._target_stamp = time.monotonic()
            self._target_count += 1

    def _on_raw_delta(self, msg: Float64MultiArray) -> None:
        if len(msg.data) < 6:
            return
        values = np.asarray(msg.data[:6], dtype=np.float64)
        if not np.isfinite(values).all():
            return
        with self._lock:
            self._raw_sum += values
            self._raw_count += 1
            self._raw_stamp = time.monotonic()

    def _on_gripper(self, msg: UInt16) -> None:
        # External topic: 1=close, 0=open. Dataset convention: 0=close, 1=open.
        with self._lock:
            self._gripper_command = 0.0 if int(msg.data) != 0 else 1.0

    def wait_ready(self, timeout_sec: float) -> None:
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            with self._lock:
                ready = self._joints is not None and self._pose is not None
            if ready:
                return
            time.sleep(0.02)
        raise RuntimeError("Timed out waiting for fresh joint state and FK TCP pose")

    def snapshot_and_reset_interval(self, max_age_sec: float) -> RosSnapshot:
        now = time.monotonic()
        with self._lock:
            if self._joints is None or self._pose is None:
                raise RuntimeError("ROS state/pose not ready")
            state_age = now - self._state_stamp
            pose_age = now - self._pose_stamp
            if state_age > max_age_sec or pose_age > max_age_sec:
                raise RuntimeError(
                    f"Stale ROS data: state={state_age:.3f}s pose={pose_age:.3f}s"
                )
            target_age = now - self._target_stamp if self._target_stamp else float("inf")
            raw_age = now - self._raw_stamp if self._raw_stamp else float("inf")
            result = RosSnapshot(
                joints_deg=self._joints.copy(),
                pose7=self._pose.copy(),
                target_joints_deg=None if self._target is None else self._target.copy(),
                commanded_gripper=self._gripper_command,
                state_age=state_age,
                pose_age=pose_age,
                target_age=target_age,
                raw_age=raw_age,
                raw_delta_sum=self._raw_sum.copy(),
                raw_count=self._raw_count,
                target_count=self._target_count,
            )
            self._raw_sum[:] = 0.0
            self._raw_count = 0
            self._target_count = 0
            return result

    def close(self) -> None:
        try:
            self._executor.shutdown()
        except Exception:
            pass
        try:
            self._node.destroy_node()
        except Exception:
            pass


@dataclass
class PendingFrame:
    state: np.ndarray
    joints_deg: np.ndarray
    pose7: np.ndarray
    top_rgb: np.ndarray
    wrist_rgb: np.ndarray
    monotonic_time: float
    top_timestamp_ms: float
    wrist_timestamp_ms: float


def features() -> dict[str, dict[str, Any]]:
    image_shape = (camera_module.CAMERA_HEIGHT, camera_module.CAMERA_WIDTH, 3)
    image_names = ["height", "width", "channels"]
    return {
        OBS_STATE: {"dtype": "float32", "shape": (len(STATE_NAMES),), "names": STATE_NAMES},
        ACTION: {"dtype": "float32", "shape": (len(ACTION_NAMES),), "names": ACTION_NAMES},
        "observation.images.top": {"dtype": "video", "shape": image_shape, "names": image_names},
        "observation.images.wrist": {"dtype": "video", "shape": image_shape, "names": image_names},
        "debug.tcp_pose_before": {
            "dtype": "float32", "shape": (7,), "names": TCP_POSE_NAMES
        },
        "debug.joints_deg": {
            "dtype": "float32", "shape": (7,), "names": JOINT_NAMES
        },
        "debug.joint_target_from_ik": {
            "dtype": "float32", "shape": (7,), "names": JOINT_NAMES
        },
        "debug.joint_delta_from_ik": {
            "dtype": "float32", "shape": (7,), "names": JOINT_NAMES
        },
        "debug.raw_eef_delta_sum": {
            "dtype": "float32", "shape": (6,), "names": ACTION_NAMES[:6]
        },
        "debug.timing": {"dtype": "float32", "shape": (8,), "names": TIMING_NAMES},
        "debug.ik_status": {"dtype": "float32", "shape": (3,), "names": IK_STATUS_NAMES},
    }


class EpisodeWriter:
    def __init__(self, root: Path, repo_id: str, task: str):
        self.root = root
        self.task = task
        self.count = 0
        self.created = not root.exists()
        if self.created:
            self.dataset = LeRobotDataset.create(
                repo_id=repo_id,
                fps=FPS,
                root=root,
                robot_type="tcb710",
                features=features(),
                use_videos=True,
                image_writer_processes=0,
                image_writer_threads=4,
            )
        else:
            self.dataset = LeRobotDataset.resume(
                repo_id=repo_id,
                root=root,
                image_writer_processes=0,
                image_writer_threads=4,
            )
            if int(self.dataset.meta.fps) != FPS:
                raise RuntimeError(f"Existing dataset fps={self.dataset.meta.fps}, expected {FPS}")
        self.episodes_before = self.dataset.num_episodes

    def append(self, pending: PendingFrame, action: np.ndarray, ros: RosSnapshot, lateness_ms: float) -> None:
        target = (
            np.asarray(ros.target_joints_deg, dtype=np.float32)
            if ros.target_joints_deg is not None
            else np.full(7, np.nan, dtype=np.float32)
        )
        joint_delta = target - pending.joints_deg
        timing = np.asarray(
            [
                (time.monotonic() - pending.monotonic_time) * 1000.0,
                ros.state_age * 1000.0,
                ros.pose_age * 1000.0,
                ros.target_age * 1000.0 if np.isfinite(ros.target_age) else -1.0,
                ros.raw_age * 1000.0 if np.isfinite(ros.raw_age) else -1.0,
                pending.top_timestamp_ms,
                pending.wrist_timestamp_ms,
                max(0.0, lateness_ms),
            ],
            dtype=np.float32,
        )
        frame = {
            OBS_STATE: pending.state,
            ACTION: action.astype(np.float32),
            "observation.images.top": pending.top_rgb,
            "observation.images.wrist": pending.wrist_rgb,
            "debug.tcp_pose_before": pending.pose7.astype(np.float32),
            "debug.joints_deg": pending.joints_deg.astype(np.float32),
            "debug.joint_target_from_ik": target,
            "debug.joint_delta_from_ik": joint_delta.astype(np.float32),
            "debug.raw_eef_delta_sum": ros.raw_delta_sum.astype(np.float32),
            "debug.timing": timing,
            "debug.ik_status": np.asarray(
                [ros.raw_count, ros.target_count, float(ros.target_age <= MAX_SOURCE_AGE_SEC)],
                dtype=np.float32,
            ),
            "task": self.task,
        }
        self.dataset.add_frame(frame)
        self.count += 1

    def finish(self, save: bool) -> int:
        count = self.count
        if save and count:
            self.dataset.save_episode()
        else:
            self.dataset.clear_episode_buffer(delete_images=True)
        self.count = 0
        return count

    def close(self) -> None:
        if self.count:
            self.finish(False)
        self.dataset.finalize()
        if self.created and self.saved_episodes == 0:
            shutil.rmtree(self.root, ignore_errors=True)

    @property
    def saved_episodes(self) -> int:
        return max(0, self.dataset.num_episodes - self.episodes_before)


def latest_frame(handle: Any) -> Any | None:
    frame = camera_module.drain_latest_frame(handle)
    if frame is not None:
        return frame
    try:
        return handle.queue.wait_for_frame(CAMERA_WAIT_MS)
    except Exception:
        return None


def prompt(frame_count: int) -> str:
    print(f"\nBuffered frames: {frame_count}")
    print("1=save episode, 2=discard episode, 3=exit, 4=continue")
    while True:
        try:
            choice = input("Select [1/2/3/4]: ").strip()
        except (EOFError, KeyboardInterrupt):
            return "3"
        if choice in {"1", "2", "3", "4"}:
            return choice


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", default=str(DATASET_ROOT))
    parser.add_argument("--repo-id", default=DATASET_REPO_ID)
    parser.add_argument("--task", default=TASK)
    parser.add_argument("--record-hz", type=float, default=float(FPS))
    parser.add_argument("--state-topic", default=DEFAULT_STATE_TOPIC)
    parser.add_argument("--pose-topic", default=DEFAULT_POSE_TOPIC)
    parser.add_argument("--joint-target-topic", default=DEFAULT_TARGET_TOPIC)
    parser.add_argument("--raw-delta-topic", default=DEFAULT_RAW_DELTA_TOPIC)
    parser.add_argument("--gripper-topic", default=DEFAULT_GRIPPER_TOPIC)
    parser.add_argument("--max-source-age-sec", type=float, default=MAX_SOURCE_AGE_SEC)
    parser.add_argument("--max-translation-mm", type=float, default=DEFAULT_SAFETY_LIMITS.max_translation_mm)
    parser.add_argument("--max-rotation-rad", type=float, default=DEFAULT_SAFETY_LIMITS.max_rotation_rad)
    parser.add_argument(
        "--keep-unsafe-frames",
        action="store_true",
        help="Keep transitions beyond action limits; default rejects them.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if abs(args.record_hz - FPS) > 1.0e-6:
        raise RuntimeError(f"This dataset contract requires exactly {FPS}Hz")
    dataset_root = Path(args.dataset_root).expanduser().resolve()
    monitor = writer = None
    top_handle = wrist_handle = None
    gripper_executor: ThreadPoolExecutor | None = None
    gripper_future: Future | None = None
    actual_gripper = 1.0
    rejected = overruns = camera_misses = 0
    try:
        print("=" * 72)
        print(f"{PIPELINE_VERSION}: read-only 30Hz EEF-delta collection")
        print("Start the external SpaceMouse teleop stack before this recorder.")
        print(f"dataset={dataset_root} repo_id={args.repo_id}")
        print("Ctrl+C opens the episode menu.")
        print("=" * 72)
        monitor = RosReadOnlyMonitor(
            args.state_topic,
            args.pose_topic,
            args.joint_target_topic,
            args.raw_delta_topic,
            args.gripper_topic,
        )
        monitor.wait_ready(8.0)
        top_handle, wrist_handle = camera_module.open_cameras()
        writer = EpisodeWriter(dataset_root, args.repo_id, args.task)
        gripper_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="gripper-read")
        try:
            actual_gripper = float(step1.gripper_get_opening_value()) / 1000.0
        except Exception as exc:
            print(f"Warning: initial gripper read failed: {exc}")

        shutdown = False
        while not shutdown:
            pending: PendingFrame | None = None
            next_tick = time.perf_counter()
            print("\nRecording at 30Hz. Press Ctrl+C to pause.")
            try:
                while True:
                    now = time.perf_counter()
                    sleep_sec = next_tick - now
                    if sleep_sec > 0:
                        time.sleep(sleep_sec)
                    tick = time.perf_counter()
                    lateness_ms = (tick - next_tick) * 1000.0
                    if lateness_ms > 1.0:
                        overruns += 1
                    next_tick += 1.0 / args.record_hz
                    if tick > next_tick:
                        next_tick = tick + 1.0 / args.record_hz

                    if gripper_future is not None and gripper_future.done():
                        try:
                            actual_gripper = float(gripper_future.result()) / 1000.0
                        except Exception as exc:
                            print(f"\nWarning: gripper read failed: {exc}")
                        gripper_future = None
                    if gripper_future is None and gripper_executor is not None:
                        gripper_future = gripper_executor.submit(step1.gripper_get_opening_value)

                    try:
                        ros = monitor.snapshot_and_reset_interval(float(args.max_source_age_sec))
                    except RuntimeError as exc:
                        print(f"\rWaiting for fresh ROS data: {exc}", end="", flush=True)
                        pending = None
                        continue
                    top_frame, wrist_frame = latest_frame(top_handle), latest_frame(wrist_handle)
                    if top_frame is None or wrist_frame is None:
                        camera_misses += 1
                        pending = None
                        continue
                    top_rgb = np.asanyarray(top_frame.get_data()).copy()
                    wrist_rgb = np.asanyarray(wrist_frame.get_data()).copy()
                    current = PendingFrame(
                        state=state_from_measurement(ros.joints_deg, actual_gripper, ros.pose7),
                        joints_deg=np.asarray(ros.joints_deg, dtype=np.float32),
                        pose7=np.asarray(ros.pose7, dtype=np.float32),
                        top_rgb=top_rgb,
                        wrist_rgb=wrist_rgb,
                        monotonic_time=time.monotonic(),
                        top_timestamp_ms=float(top_frame.get_timestamp()),
                        wrist_timestamp_ms=float(wrist_frame.get_timestamp()),
                    )
                    if pending is not None:
                        action = eef_delta_from_poses(
                            pending.pose7, current.pose7, ros.commanded_gripper
                        )
                        reason = action_limit_reason(
                            action,
                            limits=type(DEFAULT_SAFETY_LIMITS)(
                                max_translation_mm=float(args.max_translation_mm),
                                max_rotation_rad=float(args.max_rotation_rad),
                                max_joint_delta_deg=DEFAULT_SAFETY_LIMITS.max_joint_delta_deg,
                            ),
                        )
                        if reason and not args.keep_unsafe_frames:
                            rejected += 1
                            if rejected <= 10 or rejected % 25 == 0:
                                print(f"\nRejected transition #{rejected}: {reason}")
                        else:
                            writer.append(pending, action, ros, lateness_ms)
                    pending = current
                    if writer.count and writer.count % 150 == 0:
                        print(
                            f"\rframes={writer.count} rejected={rejected} "
                            f"overruns={overruns} camera_misses={camera_misses}",
                            end="",
                            flush=True,
                        )
            except KeyboardInterrupt:
                print("\nRecording paused; the final observation has no future action and is discarded.")
                while True:
                    choice = prompt(writer.count)
                    if choice == "1":
                        if writer.count == 0:
                            print("No frames to save.")
                            continue
                        count = writer.finish(True)
                        print(f"Saved {count} frames; episodes this run={writer.saved_episodes}")
                    elif choice == "2":
                        count = writer.finish(False)
                        print(f"Discarded {count} frames")
                    elif choice == "3":
                        shutdown = True
                        if writer.count:
                            writer.finish(False)
                        break
                    else:
                        break
        return 0
    except Exception as exc:
        print(f"\nCollection aborted: {exc}")
        return 1
    finally:
        if gripper_executor is not None:
            gripper_executor.shutdown(wait=False, cancel_futures=True)
        if writer is not None:
            writer.close()
        if monitor is not None:
            monitor.close()
        for handle in (wrist_handle, top_handle):
            if handle is not None:
                try:
                    step2.close_camera(handle)
                except Exception:
                    pass
        print(
            f"Collector closed: rejected={rejected} overruns={overruns} "
            f"camera_misses={camera_misses}"
        )


if __name__ == "__main__":
    raise SystemExit(main())
