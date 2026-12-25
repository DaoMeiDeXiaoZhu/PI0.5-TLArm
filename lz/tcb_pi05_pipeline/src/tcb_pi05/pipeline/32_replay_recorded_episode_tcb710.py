#!/usr/bin/env python3
"""Inspect or safely replay a recorded TCB710 joint-state trajectory.

The replay source is debug.joints_deg (the measured joint trajectory), not
policy actions. By default this script only inspects the episode. Hardware
motion requires --execute; gripper commands additionally require
--apply-gripper.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import threading
import time


COMBINED_PYTHON = "/home/ubuntu/miniconda3/envs/lerobot_pi05/bin/python"
ROS_DISTRO = os.environ.get("SPACEMOUSE_ROS_DISTRO") or os.environ.get("ROS_DISTRO") or "jazzy"
ROS_ROOT = Path(f"/opt/ros/{ROS_DISTRO}")
ROS_LIB_DIR = ROS_ROOT / "lib"
ROS_SITE_PACKAGES = ROS_LIB_DIR / "python3.12" / "site-packages"
BASE_DIR = Path(__file__).resolve().parent


def ensure_runtime() -> None:
    current_python = os.path.realpath(sys.executable)
    target_python = os.path.realpath(COMBINED_PYTHON)
    current_ld = os.environ.get("LD_LIBRARY_PATH", "")
    required = [str(ROS_LIB_DIR)] if ROS_LIB_DIR.is_dir() else []
    if current_python == target_python and all(path in current_ld for path in required):
        return
    env = os.environ.copy()
    parts = [part for part in current_ld.split(":") if part]
    env["LD_LIBRARY_PATH"] = ":".join([path for path in required if path not in parts] + parts)
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONPATH", None)
    os.execvpe(COMBINED_PYTHON, [COMBINED_PYTHON, *sys.argv], env)


ensure_runtime()
for path in (BASE_DIR, ROS_SITE_PACKAGES):
    if path.is_dir() and str(path) not in sys.path:
        sys.path.insert(0, str(path))

import numpy as np  # noqa: E402
import pyarrow.dataset as pads  # noqa: E402
import rclpy  # noqa: E402
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.signals import SignalHandlerOptions  # noqa: E402
from sensor_msgs.msg import JointState  # noqa: E402
from std_msgs.msg import UInt16  # noqa: E402

from tcb710_eef_pipeline_common import DATASET_REPO_ID, DATASET_ROOT, FPS  # noqa: E402


JOINT_NAMES = [f"tl_robot_joint{index}" for index in range(1, 8)]
JOINT_LIMITS_DEG = np.asarray(
    [
        [-180.0, 180.0],
        [-90.0, 110.0],
        [-180.0, 180.0],
        [-130.0, 130.0],
        [-180.0, 180.0],
        [-120.0, 120.0],
        [-180.0, 180.0],
    ],
    dtype=np.float64,
)
DEFAULT_STATE_TOPIC = "/joint_states_single"
DEFAULT_TARGET_TOPIC = "/teleop/joint_targets_single_left"
DEFAULT_GRIPPER_TOPIC = "/fd_robot/fd_gripper_single"


class ReplayBridge:
    def __init__(self, state_topic: str, target_topic: str, gripper_topic: str):
        if not rclpy.ok():
            rclpy.init(args=None, signal_handler_options=SignalHandlerOptions.NO)
        self._lock = threading.Lock()
        self._joints_deg: np.ndarray | None = None
        self._state_stamp = 0.0
        self._node = Node("tcb710_recorded_episode_replay")
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self._node)
        self._node.create_subscription(JointState, state_topic, self._on_state, 20)
        self._thread = threading.Thread(target=self._spin, daemon=True, name="episode-replay-ros")
        self._thread.start()
        time.sleep(0.75)
        competing = self._node.get_publishers_info_by_topic(target_topic)
        if competing:
            names = [f"{item.node_namespace}/{item.node_name}" for item in competing]
            self.close()
            raise RuntimeError(
                f"Competing publisher(s) on {target_topic}: {names}. Stop the full "
                "SpaceMouse stack and start only the driver with the pipeline driver command."
            )
        self._target_pub = self._node.create_publisher(JointState, target_topic, 10)
        self._gripper_pub = self._node.create_publisher(UInt16, gripper_topic, 10)

    def _spin(self) -> None:
        try:
            self._executor.spin()
        except ExternalShutdownException:
            pass

    def _on_state(self, msg: JointState) -> None:
        if len(msg.position) < 7:
            return
        if msg.name and all(name in msg.name for name in JOINT_NAMES):
            mapping = {name: value for name, value in zip(msg.name, msg.position)}
            radians = [mapping[name] for name in JOINT_NAMES]
        else:
            radians = msg.position[:7]
        with self._lock:
            self._joints_deg = np.degrees(np.asarray(radians, dtype=np.float64))
            self._state_stamp = time.monotonic()

    def wait_ready(self, timeout_sec: float = 8.0) -> None:
        deadline = time.monotonic() + timeout_sec
        while time.monotonic() < deadline:
            with self._lock:
                if self._joints_deg is not None:
                    return
            time.sleep(0.02)
        raise RuntimeError("Timed out waiting for robot joint state")

    def joints(self, max_age_sec: float = 0.2) -> np.ndarray:
        with self._lock:
            if self._joints_deg is None:
                raise RuntimeError("No robot joint state received")
            age = time.monotonic() - self._state_stamp
            if age > max_age_sec:
                raise RuntimeError(f"Robot joint state is stale: {age:.3f}s")
            return self._joints_deg.copy()

    def publish_joints(self, joints_deg: np.ndarray) -> None:
        msg = JointState()
        msg.header.stamp = self._node.get_clock().now().to_msg()
        msg.name = JOINT_NAMES
        msg.position = np.radians(joints_deg).tolist()
        self._target_pub.publish(msg)

    def publish_gripper(self, command: float) -> None:
        # Dataset: 1=open, 0=close. Driver: UInt16(0)=open, UInt16(1)=close.
        self._gripper_pub.publish(UInt16(data=0 if command > 0.5 else 1))

    def close(self) -> None:
        try:
            self._executor.shutdown()
        except Exception:
            pass
        try:
            self._node.destroy_node()
        except Exception:
            pass


def read_episode(root: Path, episode: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    data_dir = root / "data"
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dataset data directory not found: {data_dir}")
    dataset = pads.dataset(str(data_dir), format="parquet")
    table = dataset.to_table(
        filter=pads.field("episode_index") == episode,
        columns=["frame_index", "debug.joints_deg", "action"],
    )
    if table.num_rows == 0:
        raise RuntimeError(f"Episode {episode} does not exist or contains no frames")
    frames = np.asarray(table["frame_index"].to_pylist(), dtype=np.int64)
    joints = np.asarray(table["debug.joints_deg"].to_pylist(), dtype=np.float64)
    actions = np.asarray(table["action"].to_pylist(), dtype=np.float64)
    order = np.argsort(frames)
    return frames[order], joints[order], actions[order]


def validate_quality_report(root: Path) -> None:
    info_path = root / "meta" / "info.json"
    report_path = root / "meta" / "eef_delta_quality_report.json"
    if not info_path.is_file() or not report_path.is_file():
        raise RuntimeError("Missing dataset info or quality report; run pipeline check first")
    info = json.loads(info_path.read_text(encoding="utf-8"))
    report = json.loads(report_path.read_text(encoding="utf-8"))
    failed = [item for item in report.get("gates", []) if not item.get("passed", False)]
    report_metadata = report.get("metadata") or {}
    if int(report_metadata.get("total_frames", -1)) != int(info.get("total_frames", -2)):
        raise RuntimeError("Quality report is stale; run pipeline check after finishing collection")
    if failed:
        details = "; ".join(f"{item['name']}: {item['detail']}" for item in failed)
        raise RuntimeError(f"Dataset quality gates failed: {details}")


def validate_trajectory(
    joints: np.ndarray, max_step_deg: float, joint_limit_margin_deg: float
) -> np.ndarray:
    if joints.ndim != 2 or joints.shape[1] != 7 or not np.isfinite(joints).all():
        raise RuntimeError(f"Expected finite [N,7] joint trajectory, got {joints.shape}")
    lower = JOINT_LIMITS_DEG[:, 0] + joint_limit_margin_deg
    upper = JOINT_LIMITS_DEG[:, 1] - joint_limit_margin_deg
    if np.any(joints < lower) or np.any(joints > upper):
        raise RuntimeError("Recorded trajectory violates the configured joint-limit margin")
    deltas = np.abs(np.diff(joints, axis=0))
    if deltas.size and float(deltas.max()) > max_step_deg:
        index, joint = np.unravel_index(int(np.argmax(deltas)), deltas.shape)
        raise RuntimeError(
            f"Recorded jump frame {index}->{index + 1} J{joint + 1}="
            f"{deltas[index, joint]:.3f}deg exceeds {max_step_deg:.3f}deg"
        )
    return deltas


def wait_until_close(
    bridge: ReplayBridge, target: np.ndarray, tolerance_deg: float, timeout_sec: float
) -> None:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        error = float(np.max(np.abs(bridge.joints() - target)))
        if error <= tolerance_deg:
            return
        time.sleep(0.05)
    raise RuntimeError(f"Robot did not reach target within {timeout_sec:.1f}s")


def move_to_start(
    bridge: ReplayBridge,
    start: np.ndarray,
    replay_hz: float,
    max_step_deg: float,
    tolerance_deg: float,
) -> None:
    current = bridge.joints()
    difference = start - current
    count = max(1, int(math.ceil(float(np.max(np.abs(difference))) / max_step_deg)))
    print(f"Moving to episode start over {count} interpolated steps...")
    next_tick = time.perf_counter()
    for step in range(1, count + 1):
        ratio = step / count
        bridge.publish_joints(current + difference * ratio)
        next_tick += 1.0 / replay_hz
        time.sleep(max(0.0, next_tick - time.perf_counter()))
    wait_until_close(bridge, start, tolerance_deg, timeout_sec=8.0)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", default=str(DATASET_ROOT))
    parser.add_argument("--repo-id", default=DATASET_REPO_ID)
    parser.add_argument("--episode", type=int, required=True)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--end-frame", type=int, default=-1, help="Exclusive; -1 uses episode end")
    parser.add_argument("--replay-hz", type=float, default=float(FPS))
    parser.add_argument("--max-recorded-step-deg", type=float, default=1.0)
    parser.add_argument("--joint-limit-margin-deg", type=float, default=2.0)
    parser.add_argument("--start-tolerance-deg", type=float, default=2.0)
    parser.add_argument("--max-start-distance-deg", type=float, default=20.0)
    parser.add_argument("--start-move-step-deg", type=float, default=0.2)
    parser.add_argument("--max-tracking-error-deg", type=float, default=5.0)
    parser.add_argument("--execute", action="store_true", help="Actually publish recorded joint targets")
    parser.add_argument("--move-to-start", action="store_true", help="Slowly interpolate to the first pose")
    parser.add_argument("--apply-gripper", action="store_true", help="Replay recorded open/close commands")
    parser.add_argument("--log", default="")
    parser.add_argument("--joint-state-topic", default=DEFAULT_STATE_TOPIC)
    parser.add_argument("--joint-target-topic", default=DEFAULT_TARGET_TOPIC)
    parser.add_argument("--gripper-topic", default=DEFAULT_GRIPPER_TOPIC)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.replay_hz <= 0 or args.replay_hz > FPS:
        raise RuntimeError(f"--replay-hz must be in (0,{FPS}]")
    root = Path(args.dataset_root).expanduser().resolve()
    validate_quality_report(root)
    frames, recorded_joints, actions = read_episode(root, args.episode)
    end = len(frames) if args.end_frame < 0 else min(args.end_frame, len(frames))
    if args.start_frame < 0 or args.start_frame >= end:
        raise RuntimeError("Invalid start/end frame selection")
    frames = frames[args.start_frame:end]
    joints = recorded_joints[args.start_frame:end]
    gripper = actions[args.start_frame:end, 6]
    deltas = validate_trajectory(
        joints, args.max_recorded_step_deg, args.joint_limit_margin_deg
    )
    switches = np.flatnonzero(gripper[1:] != gripper[:-1]) + 1
    print("=" * 72)
    print(f"Episode {args.episode}: frames={len(frames)}, duration={len(frames) / args.replay_hz:.2f}s")
    print(f"frame range: {int(frames[0])}..{int(frames[-1])}")
    print(f"start joints deg: {np.round(joints[0], 3).tolist()}")
    print(f"end joints deg:   {np.round(joints[-1], 3).tolist()}")
    print(
        "max recorded step deg: "
        f"{0.0 if not deltas.size else float(deltas.max()):.4f}"
    )
    print(
        "gripper transitions: "
        + (", ".join(f"frame {int(frames[i])}: {gripper[i - 1]:.0f}->{gripper[i]:.0f}" for i in switches) or "none")
    )
    print("=" * 72)
    if not args.execute:
        print("Inspection complete. No ROS publisher was created and no command was sent.")
        print("Use --execute only after starting the driver-only launcher and checking the workspace.")
        return 0

    bridge = ReplayBridge(args.joint_state_topic, args.joint_target_topic, args.gripper_topic)
    log_handle = None
    try:
        bridge.wait_ready()
        current = bridge.joints()
        start_distance = float(np.max(np.abs(current - joints[0])))
        print(f"Current-to-start maximum joint distance: {start_distance:.3f}deg")
        if start_distance > args.max_start_distance_deg:
            raise RuntimeError(
                f"Start pose is too far away ({start_distance:.3f}deg > "
                f"{args.max_start_distance_deg:.3f}deg)"
            )
        if start_distance > args.start_tolerance_deg:
            if not args.move_to_start:
                raise RuntimeError(
                    f"Robot is not at episode start (error={start_distance:.3f}deg). "
                    "Use --move-to-start only after visually confirming the path is clear."
                )
            move_to_start(
                bridge,
                joints[0],
                args.replay_hz,
                args.start_move_step_deg,
                args.start_tolerance_deg,
            )
        else:
            bridge.publish_joints(joints[0])
        if args.apply_gripper:
            bridge.publish_gripper(gripper[0])
        if args.log:
            log_path = Path(args.log).expanduser().resolve()
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_handle = log_path.open("w", encoding="utf-8")

        print("Replay starts now. Keep the physical E-stop ready.")
        previous_target = joints[0]
        previous_gripper = gripper[0]
        next_tick = time.perf_counter()
        for index, (frame, target, grip) in enumerate(
            zip(frames, joints, gripper, strict=True)
        ):
            current = bridge.joints()
            tracking_error = float(np.max(np.abs(current - previous_target)))
            if tracking_error > args.max_tracking_error_deg:
                raise RuntimeError(
                    f"Tracking error {tracking_error:.3f}deg exceeds limit at frame {frame}"
                )
            bridge.publish_joints(target)
            if args.apply_gripper and grip != previous_gripper:
                bridge.publish_gripper(grip)
                print(f"frame {frame}: gripper {'open' if grip > 0.5 else 'close'}")
            if log_handle is not None:
                log_handle.write(
                    json.dumps(
                        {
                            "replay_index": index,
                            "frame_index": int(frame),
                            "target_joints_deg": target.tolist(),
                            "measured_joints_deg": current.tolist(),
                            "tracking_error_deg": tracking_error,
                            "gripper_command": float(grip),
                        }
                    )
                    + "\n"
                )
                log_handle.flush()
            previous_target = target
            previous_gripper = grip
            next_tick += 1.0 / args.replay_hz
            time.sleep(max(0.0, next_tick - time.perf_counter()))
        wait_until_close(
            bridge, joints[-1], args.start_tolerance_deg, timeout_sec=5.0
        )
        print("Replay complete; driver is holding the final recorded pose.")
        return 0
    except KeyboardInterrupt:
        print("Replay interrupted; target publishing stopped.")
        return 130
    finally:
        if log_handle is not None:
            log_handle.close()
        bridge.close()


if __name__ == "__main__":
    raise SystemExit(main())
