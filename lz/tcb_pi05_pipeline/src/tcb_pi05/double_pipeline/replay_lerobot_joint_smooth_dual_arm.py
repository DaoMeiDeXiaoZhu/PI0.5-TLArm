#!/usr/bin/env python3
"""Replay one LeRobot joint trajectory after optional smoothing/interpolation.

The source dataset is normally 30 Hz and stores absolute joint targets:

    action[0:7]   left arm joints, radians
    action[7]     left gripper, normalized
    action[8:15]  right arm joints, radians
    action[15]    right gripper, normalized

Modes:
  lowpass_spline: Butterworth low-pass the 14 arm joints, then cubic spline.
  spline:         cubic spline only; no low-pass filter.
  raw:            original action frames, no resampling/interpolation.

For the two spline modes, --resample-hz controls the expanded trajectory grid
(default 80 Hz), while --control-hz controls the ROS publish loop (default
100 Hz). The same cubic spline is evaluated at the 100 Hz publish timestamps.
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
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
DEFAULT_REPORT_DIR = BASE_DIR / "replay_reports"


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
    env["LD_LIBRARY_PATH"] = ":".join(
        [path for path in required if path not in parts] + parts
    )
    env.pop("PYTHONHOME", None)
    env.pop("PYTHONPATH", None)
    os.execvpe(COMBINED_PYTHON, [COMBINED_PYTHON, *sys.argv], env)


ensure_runtime()
for path in (BASE_DIR, LEROBOT_SRC_DIR, ROS_SITE_PACKAGES):
    if path.is_dir() and str(path) not in sys.path:
        sys.path.insert(0, str(path))

import numpy as np  # noqa: E402
import pyarrow.dataset as pads  # noqa: E402
import rclpy  # noqa: E402
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor  # noqa: E402
from rclpy.signals import SignalHandlerOptions  # noqa: E402
from scipy.interpolate import CubicSpline  # noqa: E402
from scipy.signal import butter, sosfiltfilt  # noqa: E402
from std_msgs.msg import Float64MultiArray  # noqa: E402


JOINT_INDICES = np.array([0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14])
GRIPPER_INDICES = np.array([7, 15])


def load_fps(dataset_root: Path) -> float:
    info_path = dataset_root / "meta" / "info.json"
    if not info_path.is_file():
        return 30.0
    info = json.loads(info_path.read_text(encoding="utf-8"))
    return float(info.get("fps", 30.0))


def read_episode_actions(
    dataset_root: Path, episode: int, start_frame: int, max_frames: int
) -> tuple[np.ndarray, np.ndarray]:
    data_dir = dataset_root / "data"
    table = pads.dataset(str(data_dir), format="parquet").to_table(
        filter=pads.field("episode_index") == int(episode),
        columns=["frame_index", "action"],
    )
    if table.num_rows == 0:
        raise RuntimeError(f"episode {episode} does not exist or contains no frames")
    frames = np.asarray(table["frame_index"].to_pylist(), dtype=np.int64)
    actions = np.asarray(table["action"].to_pylist(), dtype=np.float64)
    order = np.argsort(frames)
    frames, actions = frames[order], actions[order]
    if actions.ndim != 2 or actions.shape[1] != 16:
        raise RuntimeError(f"expected action shape [N,16], got {actions.shape}")
    start = int(start_frame)
    stop = len(actions) if int(max_frames) == 0 else min(len(actions), start + int(max_frames))
    if start < 0 or start >= stop:
        raise RuntimeError(f"no frames selected: start={start}, stop={stop}, length={len(actions)}")
    return frames[start:stop], actions[start:stop]


def lowpass_joints(
    joints: np.ndarray, input_hz: float, cutoff_hz: float, order: int
) -> np.ndarray:
    if cutoff_hz <= 0:
        return joints.copy()
    nyquist = 0.5 * float(input_hz)
    if cutoff_hz >= nyquist:
        raise ValueError(f"low-pass cutoff must be below Nyquist ({nyquist:g} Hz)")
    if len(joints) < 16:
        print("Warning: trajectory is short; low-pass filter skipped", file=sys.stderr)
        return joints.copy()
    sos = butter(int(order), float(cutoff_hz) / nyquist, btype="lowpass", output="sos")
    try:
        return sosfiltfilt(sos, joints, axis=0).astype(np.float64, copy=False)
    except ValueError as exc:
        print(f"Warning: low-pass filter skipped: {exc}", file=sys.stderr)
        return joints.copy()


def make_times(length: int, hz: float) -> np.ndarray:
    if length < 2:
        raise ValueError("at least two source frames are required")
    return np.arange(length, dtype=np.float64) / float(hz)


def build_trajectory(
    actions: np.ndarray,
    input_hz: float,
    resample_hz: float,
    mode: str,
    cutoff_hz: float,
    filter_order: int,
) -> dict[str, object]:
    source_times = make_times(len(actions), input_hz)
    source_joints = actions[:, JOINT_INDICES]
    source_grippers = actions[:, GRIPPER_INDICES]
    if mode == "raw":
        return {
            "source_times": source_times,
            "source_joints": source_joints,
            "source_grippers": source_grippers,
            "joint_spline": None,
            "resample_times": source_times,
            "resample_actions": actions.copy(),
        }

    fit_joints = source_joints
    if mode == "lowpass_spline":
        fit_joints = lowpass_joints(source_joints, input_hz, cutoff_hz, filter_order)
    joint_spline = CubicSpline(source_times, fit_joints, axis=0, bc_type="natural")
    resample_times = np.arange(
        0.0, source_times[-1] + 0.5 / float(resample_hz), 1.0 / float(resample_hz)
    )
    if resample_times[-1] < source_times[-1] - 1e-9:
        resample_times = np.append(resample_times, source_times[-1])
    else:
        resample_times[-1] = source_times[-1]
    resample_joints = np.asarray(joint_spline(resample_times), dtype=np.float64)
    resample_grippers = np.column_stack(
        [np.interp(resample_times, source_times, source_grippers[:, i]) for i in range(2)]
    )
    resample_actions = np.empty((len(resample_times), 16), dtype=np.float64)
    resample_actions[:, JOINT_INDICES] = resample_joints
    resample_actions[:, GRIPPER_INDICES] = resample_grippers
    return {
        "source_times": source_times,
        "source_joints": source_joints,
        "source_grippers": source_grippers,
        "joint_spline": joint_spline,
        "resample_times": resample_times,
        "resample_actions": resample_actions,
    }


def evaluate_action(trajectory: dict[str, object], t: float, mode: str) -> np.ndarray:
    source_times = trajectory["source_times"]
    if mode == "raw":
        source_actions = trajectory["resample_actions"]
        source_step = float(np.median(np.diff(source_times)))
        index = int(np.clip(np.rint(float(t) / source_step), 0, len(source_actions) - 1))
        return np.asarray(source_actions[index], dtype=np.float64).copy()
    spline = trajectory["joint_spline"]
    joints = np.asarray(spline(np.clip(float(t), 0.0, float(source_times[-1]))), dtype=np.float64)
    grippers = np.array(
        [
            np.interp(float(t), source_times, trajectory["source_grippers"][:, i])
            for i in range(2)
        ],
        dtype=np.float64,
    )
    action = np.empty(16, dtype=np.float64)
    action[JOINT_INDICES] = joints
    action[GRIPPER_INDICES] = grippers
    return action


class ReplayBridge:
    def __init__(self, left_topic: str, right_topic: str) -> None:
        if not rclpy.ok():
            rclpy.init(args=None, signal_handler_options=SignalHandlerOptions.NO)
        self.node = rclpy.create_node("tcb705_joint_smooth_replay")
        self.executor = SingleThreadedExecutor()
        self.executor.add_node(self.node)
        self.left_pub = self.node.create_publisher(Float64MultiArray, left_topic, 10)
        self.right_pub = self.node.create_publisher(Float64MultiArray, right_topic, 10)
        self.thread = threading.Thread(target=self._spin, daemon=True)
        self.thread.start()
        time.sleep(0.75)

    def _spin(self) -> None:
        try:
            self.executor.spin()
        except ExternalShutdownException:
            pass

    def publish(self, action: np.ndarray, apply_gripper: bool) -> None:
        action = np.asarray(action, dtype=np.float64).reshape(16)
        left_gripper = (0.0 if action[7] >= 0.5 else 1.0) if apply_gripper else -1.0
        right_gripper = (0.0 if action[15] >= 0.5 else 1.0) if apply_gripper else -1.0
        left = Float64MultiArray()
        left.data = [*action[:7].tolist(), left_gripper, 1.0]
        right = Float64MultiArray()
        right.data = [*action[8:15].tolist(), right_gripper, 1.0]
        self.left_pub.publish(left)
        self.right_pub.publish(right)

    def close(self) -> None:
        try:
            self.executor.shutdown()
            self.node.destroy_node()
        except Exception:
            pass


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", default=str(DEFAULT_DATASET_ROOT))
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--max-frames", type=int, default=0)
    parser.add_argument("--mode", choices=["lowpass_spline", "spline", "raw"], default="lowpass_spline")
    parser.add_argument("--input-hz", type=float, default=0.0, help="0 means read meta/info.json")
    parser.add_argument("--resample-hz", type=float, default=80.0)
    parser.add_argument("--control-hz", type=float, default=100.0)
    parser.add_argument("--lowpass-cutoff-hz", type=float, default=5.0)
    parser.add_argument("--filter-order", type=int, default=2)
    parser.add_argument("--left-target-topic", default="/left/rollout/joint_position_absolute_raw")
    parser.add_argument("--right-target-topic", default="/right/rollout/joint_position_absolute_raw")
    parser.add_argument("--apply-gripper", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--debug-dir", default="")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.resample_hz <= 0 or args.control_hz <= 0 or args.input_hz < 0:
        raise ValueError("input/resample/control Hz values are invalid")
    if args.filter_order <= 0 or args.lowpass_cutoff_hz < 0:
        raise ValueError("filter order and cutoff must be non-negative/positive")
    dataset_root = Path(args.dataset_root).expanduser().resolve()
    input_hz = float(args.input_hz or load_fps(dataset_root))
    frames, actions = read_episode_actions(dataset_root, args.episode, args.start_frame, args.max_frames)
    trajectory = build_trajectory(
        actions, input_hz, args.resample_hz, args.mode, args.lowpass_cutoff_hz, args.filter_order
    )
    source_times = np.asarray(trajectory["source_times"])
    resample_times = np.asarray(trajectory["resample_times"])
    duration = float(source_times[-1])
    if args.mode == "raw":
        control_times = source_times
    else:
        control_times = np.arange(0.0, duration + 0.5 / args.control_hz, 1.0 / args.control_hz)
        if control_times[-1] > duration:
            control_times[-1] = duration
    report_dir = Path(args.debug_dir).expanduser().resolve() if args.debug_dir else DEFAULT_REPORT_DIR / time.strftime("%Y%m%d_%H%M%S")
    report_dir.mkdir(parents=True, exist_ok=False)
    (report_dir / "run_config.json").write_text(
        json.dumps(
            {
                "args": vars(args),
                "input_hz": input_hz,
                "source_frames": len(actions),
                "source_duration_sec": duration,
                "resampled_hz": args.resample_hz,
                "resampled_frames": len(resample_times),
                "control_hz": args.control_hz,
                "control_frames": len(control_times),
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    debug = (report_dir / "replay.jsonl").open("w", encoding="utf-8")
    bridge = None if args.dry_run else ReplayBridge(args.left_target_topic, args.right_target_topic)
    try:
        print(
            f"Replay episode={args.episode} source_frames={len(actions)} "
            f"mode={args.mode} input_hz={input_hz:g} resample_hz={args.resample_hz:g} "
            f"control_hz={args.control_hz:g} output_frames={len(control_times)} dry_run={args.dry_run}"
        )
        next_t = time.perf_counter()
        publish_hz = input_hz if args.mode == "raw" else args.control_hz
        period = 1.0 / publish_hz
        for index, t in enumerate(control_times):
            action = evaluate_action(trajectory, float(t), args.mode)
            if bridge is not None:
                bridge.publish(action, args.apply_gripper)
            debug.write(
                json.dumps(
                    {
                        "step": index,
                        "trajectory_time_sec": float(t),
                        "source_frame_start": int(frames[0]),
                        "source_frame_end": int(frames[-1]),
                        "action": action.tolist(),
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            next_t += period
            sleep_t = next_t - time.perf_counter()
            if sleep_t > 0:
                time.sleep(sleep_t)
            else:
                next_t = time.perf_counter()
        print(f"Replay done. published={0 if args.dry_run else len(control_times)}, report={report_dir}")
    finally:
        debug.close()
        if bridge is not None:
            bridge.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
