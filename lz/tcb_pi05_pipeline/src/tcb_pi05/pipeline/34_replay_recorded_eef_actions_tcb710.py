#!/usr/bin/env python3
"""Replay recorded TCB710 EEF-delta actions from a training episode.

This script uses the training data's end-effector contract as the replay source:
observation.state[1:4,4:10] for the optional start TCP pose, and action[0:7]
for per-step EEF deltas. It does not use debug.joints_deg as the trajectory.
The ROS driver still accepts joint targets, so each EEF target is solved through
IK immediately before publishing.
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
REQUIRED_LD_DIR = "/home/ubuntu/miniconda3/envs/tcb705/lib"
ROS_DISTRO = os.environ.get("SPACEMOUSE_ROS_DISTRO") or os.environ.get("ROS_DISTRO") or "jazzy"
ROS_ROOT = Path(f"/opt/ros/{ROS_DISTRO}")
ROS_LIB_DIR = ROS_ROOT / "lib"
ROS_SITE_PACKAGES = ROS_LIB_DIR / "python3.12" / "site-packages"
BASE_DIR = Path(__file__).resolve().parent
TL_KIN_ROOT = Path("/home/ubuntu/tl_xh/spacemouse_ros2/tl_kinematics")
TL_LEROBOT_SITE_PACKAGES = Path(
    "/home/ubuntu/miniconda3/envs/tl_lerobot/lib/python3.12/site-packages"
)
TL_LEROBOT_CMEEL_SITE_PACKAGES = (
    TL_LEROBOT_SITE_PACKAGES / "cmeel.prefix/lib/python3.12/site-packages"
)
URDF_PATH = TL_KIN_ROOT / "urdf" / "tcb710_ys.urdf"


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
for path in (
    BASE_DIR,
    TL_KIN_ROOT,
    TL_LEROBOT_SITE_PACKAGES,
    TL_LEROBOT_CMEEL_SITE_PACKAGES,
    ROS_SITE_PACKAGES,
):
    if path.is_dir() and str(path) not in sys.path:
        sys.path.insert(0, str(path))

import numpy as np  # noqa: E402
import pyarrow.dataset as pads  # noqa: E402
import rclpy  # noqa: E402
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor  # noqa: E402
from rclpy.node import Node  # noqa: E402
from rclpy.signals import SignalHandlerOptions  # noqa: E402
from scipy.spatial.transform import Rotation  # noqa: E402
from sensor_msgs.msg import JointState  # noqa: E402
from std_msgs.msg import UInt16  # noqa: E402
from tl_kinematics import RobotKinematics  # noqa: E402

from tcb710_eef_pipeline_common import (  # noqa: E402
    DATASET_REPO_ID,
    DATASET_ROOT,
    DEFAULT_SAFETY_LIMITS,
    FPS,
    action_limit_reason,
    apply_eef_delta,
    components_to_pose7,
    rotation6d_to_rotation,
)


JOINT_NAMES = [f"tl_robot_joint{index}" for index in range(1, 8)]
DEFAULT_STATE_TOPIC = "/joint_states_single"
DEFAULT_TARGET_TOPIC = "/teleop/joint_targets_single_left"
DEFAULT_GRIPPER_TOPIC = "/fd_robot/fd_gripper_single"


class EEFReplayBridge:
    def __init__(self, state_topic: str, target_topic: str, gripper_topic: str):
        if not rclpy.ok():
            rclpy.init(args=None, signal_handler_options=SignalHandlerOptions.NO)
        self._lock = threading.Lock()
        self._joints_deg: np.ndarray | None = None
        self._state_stamp = 0.0
        self._node = Node("tcb710_recorded_eef_action_replay")
        self._executor = SingleThreadedExecutor()
        self._executor.add_node(self._node)
        self._node.create_subscription(JointState, state_topic, self._on_state, 20)
        self._thread = threading.Thread(target=self._spin, daemon=True, name="eef-action-replay-ros")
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

    def publish_target(self, joints_deg: np.ndarray) -> None:
        msg = JointState()
        msg.header.stamp = self._node.get_clock().now().to_msg()
        msg.name = JOINT_NAMES
        msg.position = np.radians(np.asarray(joints_deg, dtype=np.float64)).tolist()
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


class SafeEEFIK:
    def __init__(self, max_joint_delta_deg: np.ndarray, fixed_joints: list[int]):
        if not URDF_PATH.is_file():
            raise FileNotFoundError(f"URDF not found: {URDF_PATH}")
        self.kinematics = RobotKinematics(
            urdf_path=str(URDF_PATH),
            base_frame="tl_robot_link0",
            end_frame="tl_robot_link7",
        )
        self.max_joint_delta = max_joint_delta_deg
        self.fixed_indices = [joint - 1 for joint in fixed_joints]

    def tcp_pose7(self, joints_deg: np.ndarray) -> np.ndarray:
        transform = self.kinematics.fkine(joints_deg, unit="degrees")
        qx, qy, qz, qw = Rotation.from_matrix(transform[:3, :3]).as_quat()
        return np.asarray([*transform[:3, 3], qw, qx, qy, qz], dtype=np.float64)

    def solve_pose(self, current_deg: np.ndarray, pose7: np.ndarray) -> tuple[np.ndarray | None, str | None]:
        position = np.asarray(pose7[:3], dtype=np.float64)
        qw, qx, qy, qz = np.asarray(pose7[3:7], dtype=np.float64)
        target = np.eye(4, dtype=np.float64)
        target[:3, :3] = Rotation.from_quat([qx, qy, qz, qw]).as_matrix()
        target[:3, 3] = position
        solved = self.kinematics.ikine(target, current_deg)
        if solved is None:
            return None, "IK failed"
        solved = np.asarray(solved, dtype=np.float64)
        delta = solved - current_deg
        for index in self.fixed_indices:
            solved[index] = current_deg[index]
            delta[index] = 0.0
        violations = np.flatnonzero(np.abs(delta) > self.max_joint_delta)
        if violations.size:
            detail = ", ".join(
                f"J{index + 1}={delta[index]:+.3f}>{self.max_joint_delta[index]:.3f}deg"
                for index in violations
            )
            return None, f"IK joint delta rejected: {detail}"
        lower = np.degrees(self.kinematics.joint_limits["lower"]) + 1.0
        upper = np.degrees(self.kinematics.joint_limits["upper"]) - 1.0
        if np.any(solved < lower) or np.any(solved > upper):
            return None, "IK target is inside the 1-degree joint-limit margin"
        return solved, None

    def solve_action(self, current_deg: np.ndarray, action: np.ndarray) -> tuple[np.ndarray | None, str | None]:
        current_pose = self.tcp_pose7(current_deg)
        return self.solve_pose(current_deg, apply_eef_delta(current_pose, action))


def read_episode(root: Path, episode: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    data_dir = root / "data"
    if not data_dir.is_dir():
        raise FileNotFoundError(f"Dataset data directory not found: {data_dir}")
    dataset = pads.dataset(str(data_dir), format="parquet")
    table = dataset.to_table(
        filter=pads.field("episode_index") == episode,
        columns=["frame_index", "observation.state", "action"],
    )
    if table.num_rows == 0:
        raise RuntimeError(f"Episode {episode} does not exist or contains no frames")
    frames = np.asarray(table["frame_index"].to_pylist(), dtype=np.int64)
    states = np.asarray(table["observation.state"].to_pylist(), dtype=np.float64)
    actions = np.asarray(table["action"].to_pylist(), dtype=np.float64)
    order = np.argsort(frames)
    return frames[order], states[order], actions[order]


def pose7_from_state10(state: np.ndarray) -> np.ndarray:
    if state.shape != (10,):
        raise RuntimeError(f"Expected state10, got {state.shape}")
    position = state[1:4]
    rotation = rotation6d_to_rotation(state[4:10])
    return components_to_pose7(position, rotation)


def pose_error(current: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    translation_mm = float(np.linalg.norm((current[:3] - target[:3]) * 1000.0))
    current_rot = Rotation.from_quat([current[4], current[5], current[6], current[3]])
    target_rot = Rotation.from_quat([target[4], target[5], target[6], target[3]])
    rotation_rad = float((target_rot * current_rot.inv()).magnitude())
    return translation_mm, rotation_rad


def integrate_target_poses(start_pose: np.ndarray, actions: np.ndarray) -> np.ndarray:
    poses = [start_pose.copy()]
    pose = start_pose.copy()
    for action in actions[:-1]:
        pose = apply_eef_delta(pose, action)
        poses.append(pose.copy())
    return np.asarray(poses, dtype=np.float64)


def wait_until_eef_close(
    bridge: EEFReplayBridge,
    ik: SafeEEFIK,
    target_pose: np.ndarray,
    tolerance_mm: float,
    timeout_sec: float,
) -> None:
    deadline = time.monotonic() + timeout_sec
    while time.monotonic() < deadline:
        current_pose = ik.tcp_pose7(bridge.joints())
        translation_mm, _ = pose_error(current_pose, target_pose)
        if translation_mm <= tolerance_mm:
            return
        time.sleep(0.05)
    raise RuntimeError(f"Robot did not reach start TCP within {timeout_sec:.1f}s")


def move_to_start_eef(
    bridge: EEFReplayBridge,
    ik: SafeEEFIK,
    target_pose: np.ndarray,
    replay_hz: float,
    max_translation_step_mm: float,
    tolerance_mm: float,
) -> None:
    current_joints = bridge.joints()
    current_pose = ik.tcp_pose7(current_joints)
    start_rot = Rotation.from_quat([current_pose[4], current_pose[5], current_pose[6], current_pose[3]])
    target_rot = Rotation.from_quat([target_pose[4], target_pose[5], target_pose[6], target_pose[3]])
    relative_rotvec = (target_rot * start_rot.inv()).as_rotvec()
    translation_mm, _ = pose_error(current_pose, target_pose)
    count = max(1, int(math.ceil(translation_mm / max_translation_step_mm)))
    print(f"Moving to recorded EEF start over {count} interpolated TCP steps...")
    next_tick = time.perf_counter()
    for step in range(1, count + 1):
        ratio = step / count
        position = current_pose[:3] + (target_pose[:3] - current_pose[:3]) * ratio
        rotation = Rotation.from_rotvec(relative_rotvec * ratio) * start_rot
        pose = components_to_pose7(position, rotation)
        current_joints = bridge.joints()
        target_joints, reason = ik.solve_pose(current_joints, pose)
        if target_joints is None:
            raise RuntimeError(f"Move-to-start IK failed at interpolation step {step}: {reason}")
        bridge.publish_target(target_joints)
        next_tick += 1.0 / replay_hz
        time.sleep(max(0.0, next_tick - time.perf_counter()))
    wait_until_eef_close(bridge, ik, target_pose, tolerance_mm, timeout_sec=8.0)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", default=str(DATASET_ROOT))
    parser.add_argument("--repo-id", default=DATASET_REPO_ID)
    parser.add_argument("--episode", type=int, required=True)
    parser.add_argument("--start-frame", type=int, default=0)
    parser.add_argument("--end-frame", type=int, default=-1, help="Exclusive; -1 uses episode end")
    parser.add_argument("--replay-hz", type=float, default=float(FPS))
    parser.add_argument("--max-translation-mm", type=float, default=DEFAULT_SAFETY_LIMITS.max_translation_mm)
    parser.add_argument("--max-rotation-rad", type=float, default=DEFAULT_SAFETY_LIMITS.max_rotation_rad)
    parser.add_argument(
        "--max-joint-delta-deg",
        default=",".join(str(value) for value in DEFAULT_SAFETY_LIMITS.max_joint_delta_deg),
        help="Seven comma-separated IK-result per-step limits in degrees.",
    )
    parser.add_argument("--fixed-joints", nargs="*", type=int, default=[])
    parser.add_argument("--max-start-distance-mm", type=float, default=80.0)
    parser.add_argument("--start-tolerance-mm", type=float, default=8.0)
    parser.add_argument("--start-move-step-mm", type=float, default=2.0)
    parser.add_argument("--execute", action="store_true", help="Actually publish EEF-derived targets")
    parser.add_argument("--move-to-start-eef", action="store_true", help="Move to recorded start TCP pose first")
    parser.add_argument(
        "--relative-to-current",
        action="store_true",
        help="Apply each action to measured current TCP. Default follows cumulative recorded EEF targets.",
    )
    parser.add_argument("--apply-gripper", action="store_true", help="Replay action[6] gripper commands")
    parser.add_argument("--raw-gripper", action="store_true", help="Publish every gripper value instead of transitions only")
    parser.add_argument("--log", default="")
    parser.add_argument("--joint-state-topic", default=DEFAULT_STATE_TOPIC)
    parser.add_argument("--joint-target-topic", default=DEFAULT_TARGET_TOPIC)
    parser.add_argument("--gripper-topic", default=DEFAULT_GRIPPER_TOPIC)
    return parser


def main() -> int:
    args = build_parser().parse_args()
    if args.replay_hz <= 0 or args.replay_hz > FPS:
        raise RuntimeError(f"--replay-hz must be in (0,{FPS}]")
    if args.max_translation_mm <= 0 or args.max_rotation_rad <= 0:
        raise RuntimeError("--max-translation-mm and --max-rotation-rad must be positive")
    if args.max_start_distance_mm <= 0 or args.start_tolerance_mm <= 0 or args.start_move_step_mm <= 0:
        raise RuntimeError("--max-start-distance-mm, --start-tolerance-mm and --start-move-step-mm must be positive")
    joint_limits = np.asarray([float(value) for value in args.max_joint_delta_deg.split(",")])
    if joint_limits.shape != (7,) or np.any(joint_limits <= 0):
        raise RuntimeError("--max-joint-delta-deg must contain seven positive values")
    if any(index < 1 or index > 7 for index in args.fixed_joints):
        raise RuntimeError("--fixed-joints values must be in 1..7")

    root = Path(args.dataset_root).expanduser().resolve()
    frames, states, actions = read_episode(root, args.episode)
    end = len(frames) if args.end_frame < 0 else min(args.end_frame, len(frames))
    if args.start_frame < 0 or args.start_frame >= end:
        raise RuntimeError("Invalid start/end frame selection")
    frames = frames[args.start_frame:end]
    states = states[args.start_frame:end]
    actions = actions[args.start_frame:end]
    if states.ndim != 2 or states.shape[1] != 10:
        raise RuntimeError(f"Expected observation.state shape [N,10], got {states.shape}")
    if actions.ndim != 2 or actions.shape[1] != 7:
        raise RuntimeError(f"Expected action shape [N,7], got {actions.shape}")

    limits = type(DEFAULT_SAFETY_LIMITS)(
        args.max_translation_mm,
        args.max_rotation_rad,
        tuple(joint_limits.tolist()),
    )
    rejected = [(int(frame), action_limit_reason(action, limits)) for frame, action in zip(frames, actions, strict=True)]
    rejected = [(frame, reason) for frame, reason in rejected if reason is not None]
    gripper = actions[:, 6]
    switches = np.flatnonzero(gripper[1:] != gripper[:-1]) + 1
    start_pose = pose7_from_state10(states[0])
    target_poses = integrate_target_poses(start_pose, actions)

    print("=" * 72)
    print(f"Episode {args.episode}: frames={len(frames)}, duration={len(frames) / args.replay_hz:.2f}s")
    print(f"frame range: {int(frames[0])}..{int(frames[-1])}")
    print(f"EEF start pose7 [m,quat]: {np.round(start_pose, 5).tolist()}")
    print(f"EEF final estimate from action integration: {np.round(target_poses[-1], 5).tolist()}")
    print(
        "EEF z range from action integration m: "
        f"start={target_poses[0, 2]:.5f}, min={target_poses[:, 2].min():.5f}, "
        f"max={target_poses[:, 2].max():.5f}, end={target_poses[-1, 2]:.5f}"
    )
    print(
        "action xyz abs max mm: "
        f"{np.max(np.abs(actions[:, :3]), axis=0).round(4).tolist()}, "
        f"rotvec norm max rad: {float(np.linalg.norm(actions[:, 3:6], axis=1).max()):.5f}"
    )
    print(
        "gripper transitions: "
        + (", ".join(f"frame {int(frames[i])}: {gripper[i - 1]:.0f}->{gripper[i]:.0f}" for i in switches) or "none")
    )
    print(f"safety action rejects before IK: {len(rejected)}")
    if rejected[:5]:
        print("first rejects: " + "; ".join(f"frame {frame}: {reason}" for frame, reason in rejected[:5]))
    print("=" * 72)
    if not args.execute:
        print("Inspection complete. No ROS publisher was created and no command was sent.")
        print("Use --execute --move-to-start-eef only after starting the driver-only launcher.")
        return 0
    if rejected:
        raise RuntimeError("Recorded EEF actions exceed configured action limits; inspect output above")

    bridge = EEFReplayBridge(args.joint_state_topic, args.joint_target_topic, args.gripper_topic)
    ik = SafeEEFIK(joint_limits, args.fixed_joints)
    log_handle = None
    try:
        bridge.wait_ready()
        current_pose = ik.tcp_pose7(bridge.joints())
        start_distance_mm, start_rotation_rad = pose_error(current_pose, start_pose)
        print(
            "Current-to-recorded-start EEF error: "
            f"{start_distance_mm:.2f}mm, {start_rotation_rad:.4f}rad"
        )
        if start_distance_mm > args.max_start_distance_mm:
            raise RuntimeError(
                f"Start TCP pose is too far away ({start_distance_mm:.2f}mm > "
                f"{args.max_start_distance_mm:.2f}mm)"
            )
        if start_distance_mm > args.start_tolerance_mm:
            if not args.move_to_start_eef:
                raise RuntimeError(
                    f"Robot is not at recorded EEF start ({start_distance_mm:.2f}mm). "
                    "Use --move-to-start-eef only after visually confirming the path is clear."
                )
            move_to_start_eef(
                bridge,
                ik,
                start_pose,
                args.replay_hz,
                args.start_move_step_mm,
                args.start_tolerance_mm,
            )
        if args.apply_gripper:
            bridge.publish_gripper(gripper[0])
        if args.log:
            log_path = Path(args.log).expanduser().resolve()
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_handle = log_path.open("w", encoding="utf-8")

        mode = "relative-to-current action deltas" if args.relative_to_current else "cumulative recorded EEF targets"
        print(f"EEF action replay starts now ({mode}). Keep the physical E-stop ready.")
        previous_gripper = gripper[0]
        next_tick = time.perf_counter()
        for index, (frame, action, target_pose, grip) in enumerate(
            zip(frames, actions, target_poses, gripper, strict=True)
        ):
            current_joints = bridge.joints()
            if args.relative_to_current:
                target_joints, reason = ik.solve_action(current_joints, action)
            else:
                target_joints, reason = ik.solve_pose(current_joints, target_pose)
            if target_joints is None:
                raise RuntimeError(f"EEF action IK failed at frame {frame}: {reason}")
            bridge.publish_target(target_joints)
            if args.apply_gripper and (args.raw_gripper or grip != previous_gripper):
                bridge.publish_gripper(grip)
                if grip != previous_gripper:
                    print(f"frame {frame}: gripper {'open' if grip > 0.5 else 'close'}")
            if log_handle is not None:
                log_handle.write(
                    json.dumps(
                        {
                            "replay_index": index,
                            "frame_index": int(frame),
                            "eef_action": action.tolist(),
                            "target_pose7": target_pose.tolist(),
                            "mode": mode,
                            "measured_joints_deg": current_joints.tolist(),
                            "target_joints_deg_from_ik": target_joints.tolist(),
                            "gripper_command": float(grip),
                        }
                    )
                    + "\n"
                )
                log_handle.flush()
            previous_gripper = grip
            next_tick += 1.0 / args.replay_hz
            time.sleep(max(0.0, next_tick - time.perf_counter()))
        print("EEF action replay complete; driver is holding the final IK target.")
        return 0
    except KeyboardInterrupt:
        print("EEF action replay interrupted; target publishing stopped.")
        return 130
    finally:
        if log_handle is not None:
            log_handle.close()
        bridge.close()


if __name__ == "__main__":
    raise SystemExit(main())
