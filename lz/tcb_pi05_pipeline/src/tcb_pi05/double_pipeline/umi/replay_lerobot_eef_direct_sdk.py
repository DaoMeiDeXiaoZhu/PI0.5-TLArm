#!/home/ubuntu/miniconda3/envs/tl_lerobot/bin/python
"""Replay an absolute-EEF LeRobot v3 episode through the TCB705 direct-SDK node.

This is the LeRobot counterpart of ``replay_hdf5_joint_direct_sdk.py``.
It reads one episode from a LeRobot v3 dataset and publishes absolute EEF
targets to the replay inputs consumed by
``tl_vr_direct_sdk_teleop_dual.py``.  The direct-SDK node performs EEF -> IK
and sends the resulting joint targets to servoJ.

Supported dataset contracts:

  * state/action width 14: left/right ``xyz + rpy + gripper``;
  * state/action width 16: left/right ``xyz + quaternion(wxyz) + gripper``.

For the current EEF converter, ``observation.state`` is the first pose and
``action`` is the next absolute pose.  The replay trajectory is therefore
``[observation.state[0], action[0], action[1], ...]``.  This reconstructs the
recorded pose sequence instead of replaying the final transition twice.

The script is dry-run by default.  Recorded EEF jumps are retained; the
default behavior only warns when a target step exceeds the advisory limits.
Use ``--reject-large-steps`` to turn that check into a refusal.  With
``--execute`` it publishes:

  /left/rollout/eef_pose_absolute_raw
  /right/rollout/eef_pose_absolute_raw

Each message is ``[x, y, z, roll, pitch, yaw, gripper_signal, active]``.
The direct-SDK node must be running with replay inputs enabled.

Gripper replay defaults to the established binary ``0=open, 1=close`` path.
``--gripper-command-mode recorded_raw`` instead publishes the recorded
per-frame raw opening (normally 0..1000) to the dual Pika driver's continuous
``receive_movetgt_left/right`` topics.  This mode requires the dataset's
``debug.gripper_raw`` and ``debug.next_gripper_raw`` fields and leaves the
binary behavior unchanged for every existing invocation.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import time
from typing import Any, Iterable

import numpy as np
import pyarrow.dataset as pads
import cv2
from scipy.spatial.transform import Rotation

LEROBOT_SRC_DIR = Path(__file__).resolve().parents[4] / "code" / "lerobot" / "src"
if LEROBOT_SRC_DIR.is_dir() and str(LEROBOT_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(LEROBOT_SRC_DIR))
from lerobot.datasets.lerobot_dataset import LeRobotDataset


DEFAULT_DATASET = (
    Path(__file__).resolve().parents[4]
    / "data"
    / "lerobot_v3"
    / "dual_arm_fold_shorts_eef_quaternion_state16_top140_clean_v1"
)
LEFT_TOPIC = "/left/rollout/eef_pose_absolute_raw"
RIGHT_TOPIC = "/right/rollout/eef_pose_absolute_raw"
LEFT_FEEDBACK_TOPIC = "/tlibot_vr_direct_sdk/arm_pose_left"
RIGHT_FEEDBACK_TOPIC = "/tlibot_vr_direct_sdk/arm_pose_right"
LEFT_RAW_GRIPPER_TOPIC = "/fd_robot/manipulator/receive_movetgt_left"
RIGHT_RAW_GRIPPER_TOPIC = "/fd_robot/manipulator/receive_movetgt_right"
DEFAULT_RECORDED_VIDEO_REPO_ID = "local/dual_arm_fold_shorts_eef_quaternion_state16_top140_clean_v1"
DEFAULT_CAMERA_VIEWER = Path(__file__).resolve().parents[1] / "replay_camera_viewer.py"


def _load_info(dataset_root: Path) -> dict[str, Any]:
    path = dataset_root / "meta" / "info.json"
    if not path.is_file():
        raise FileNotFoundError(path)
    info = json.loads(path.read_text(encoding="utf-8"))
    features = info.get("features", {})
    for key in ("observation.state", "action"):
        if key not in features:
            raise KeyError(f"{path}: missing feature {key!r}")
    state_shape = tuple(features["observation.state"].get("shape", []))
    action_shape = tuple(features["action"].get("shape", []))
    state_names = list(features["observation.state"].get("names", []))
    action_names = list(features["action"].get("names", []))
    if state_shape != action_shape or state_shape not in ((14,), (16,)):
        raise ValueError(
            f"unsupported EEF contract: state={state_shape}, action={action_shape}; "
            "expected both [14] or both [16]"
        )
    if state_shape == (14,):
        state_ok = {"left_tcp_roll_rad", "left_tcp_pitch_rad", "left_tcp_yaw_rad"}.issubset(state_names)
        action_ok = {"target_left_tcp_roll_rad", "target_left_tcp_pitch_rad", "target_left_tcp_yaw_rad"}.issubset(
            action_names
        )
    else:
        state_ok = {"left_qw", "left_qx", "left_qy", "left_qz"}.issubset(state_names)
        action_ok = {"target_left_qw", "target_left_qx", "target_left_qy", "target_left_qz"}.issubset(
            action_names
        )
    if not state_ok or not action_ok:
        raise ValueError(
            f"dataset has pose-shaped arrays but is not an absolute EEF contract: "
            f"state_names={state_names[:8]}, action_names={action_names[:8]}"
        )
    return info


def _load_episode(
    dataset_root: Path, episode: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None, np.ndarray | None, dict[str, Any]]:
    info = _load_info(dataset_root)
    data_root = dataset_root / "data"
    if not data_root.is_dir():
        raise FileNotFoundError(data_root)

    columns = ["observation.state", "action", "episode_index", "frame_index"]
    has_recorded_raw = {"debug.gripper_raw", "debug.next_gripper_raw"}.issubset(info["features"])
    if has_recorded_raw:
        columns.extend(["debug.gripper_raw", "debug.next_gripper_raw"])
    table = pads.dataset(data_root, format="parquet").to_table(
        columns=columns,
        filter=pads.field("episode_index") == int(episode),
    )
    if table.num_rows == 0:
        raise ValueError(f"episode {episode} not found under {data_root}")

    frame_index = np.asarray(table["frame_index"].to_pylist(), dtype=np.int64)
    order = np.argsort(frame_index, kind="stable")
    state = np.asarray(table["observation.state"].to_pylist(), dtype=np.float64)[order]
    action = np.asarray(table["action"].to_pylist(), dtype=np.float64)[order]
    raw_gripper = (
        np.asarray(table["debug.gripper_raw"].to_pylist(), dtype=np.float64)[order]
        if has_recorded_raw
        else None
    )
    next_raw_gripper = (
        np.asarray(table["debug.next_gripper_raw"].to_pylist(), dtype=np.float64)[order]
        if has_recorded_raw
        else None
    )
    frame_index = frame_index[order]
    if state.ndim != 2 or action.ndim != 2 or state.shape != action.shape:
        raise ValueError(f"bad episode arrays: state={state.shape}, action={action.shape}")
    if not np.isfinite(state).all() or not np.isfinite(action).all():
        raise ValueError(f"episode {episode} contains NaN or inf")
    if not np.array_equal(frame_index, np.arange(len(frame_index), dtype=np.int64)):
        raise ValueError(
            f"episode {episode} frame_index is not contiguous from zero: "
            f"first={frame_index[:3].tolist()} last={frame_index[-3:].tolist()}"
        )
    if raw_gripper is not None and (
        raw_gripper.shape != (len(state), 2)
        or next_raw_gripper is None
        or next_raw_gripper.shape != raw_gripper.shape
        or not np.isfinite(raw_gripper).all()
        or not np.isfinite(next_raw_gripper).all()
    ):
        raise ValueError(f"episode {episode}: invalid recorded raw gripper arrays")
    return state, action, frame_index, raw_gripper, next_raw_gripper, info


def _pose14_to_pose_components(values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return position [N,2,3], rotations [N,2] from dual-arm state14."""
    if values.shape[1] != 14:
        raise ValueError(values.shape)
    position = np.stack((values[:, 0:3], values[:, 7:10]), axis=1)
    rpy = np.stack((values[:, 3:6], values[:, 10:13]), axis=1)
    rotations = np.empty((len(values), 2), dtype=object)
    for side in range(2):
        converted = Rotation.from_euler("xyz", rpy[:, side], degrees=False)
        for index, rotation in enumerate(converted):
            rotations[index, side] = rotation
    return position, rotations


def _pose16_to_pose14(values: np.ndarray) -> np.ndarray:
    """Convert dual-arm xyz+quaternion(wxyz)+gripper to xyz+rpy+gripper."""
    if values.shape[1] != 16:
        raise ValueError(values.shape)
    output = np.empty((len(values), 14), dtype=np.float64)
    for source_start, output_start in ((0, 0), (8, 7)):
        output[:, output_start : output_start + 3] = values[:, source_start : source_start + 3]
        qwxyz = values[:, source_start + 3 : source_start + 7]
        q_xyzw = qwxyz[:, [1, 2, 3, 0]]
        output[:, output_start + 3 : output_start + 6] = Rotation.from_quat(q_xyzw).as_euler(
            "xyz", degrees=False
        )
        output[:, output_start + 6] = values[:, source_start + 7]
    return output


def to_pose14(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] not in (14, 16):
        raise ValueError(f"expected [N,14] or [N,16], got {values.shape}")
    return values.copy() if values.shape[1] == 14 else _pose16_to_pose14(values)


def build_targets(state: np.ndarray, action: np.ndarray, include_initial_state: bool) -> np.ndarray:
    """Reconstruct the absolute pose trajectory from current state and next target."""
    state14 = to_pose14(state)
    action14 = to_pose14(action)
    if len(state14) != len(action14) or len(state14) == 0:
        raise ValueError(f"state/action length mismatch: {len(state14)} vs {len(action14)}")
    if include_initial_state:
        return np.concatenate((state14[:1], action14), axis=0)
    return action14


def build_recorded_raw_gripper_targets(
    raw_gripper: np.ndarray | None,
    next_raw_gripper: np.ndarray | None,
    include_initial_state: bool,
) -> np.ndarray:
    """Reconstruct the raw left/right opening sequence aligned with EEF targets."""
    if raw_gripper is None or next_raw_gripper is None:
        raise ValueError(
            "--gripper-command-mode recorded_raw requires debug.gripper_raw and "
            "debug.next_gripper_raw in the dataset"
        )
    raw = np.asarray(raw_gripper, dtype=np.float64)
    nxt = np.asarray(next_raw_gripper, dtype=np.float64)
    if raw.ndim != 2 or raw.shape[1] != 2 or nxt.shape != raw.shape or not np.isfinite(raw).all() or not np.isfinite(nxt).all():
        raise ValueError(f"invalid recorded raw gripper arrays: raw={raw.shape}, next={nxt.shape}")
    return np.concatenate((raw[:1], nxt), axis=0) if include_initial_state else nxt.copy()


def build_action_target_gripper_targets(action: np.ndarray, include_initial_state: bool) -> np.ndarray:
    """Reconstruct normalized command targets from a LeRobot action trajectory.

    In the contact-aware converter, these action dimensions are deliberately
    different from HDF5 gripper feedback after cloth contact: they ramp to a
    firm close target while observation.state retains the measured opening.
    """
    values = np.asarray(action, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] not in (14, 16) or not np.isfinite(values).all():
        raise ValueError(f"invalid action array for gripper target replay: {values.shape}")
    indices = (6, 13) if values.shape[1] == 14 else (7, 15)
    targets = values[:, indices]
    if np.any(targets < -1e-4) or np.any(targets > 1.0001):
        raise ValueError(
            "--gripper-command-mode action_target requires normalized action gripper values in [0, 1]"
        )
    targets = np.clip(targets, 0.0, 1.0)
    # The action associated with state[0] is action[0].  Duplicating it aligns
    # with the optional initial arm state target without issuing feedback as a
    # command for one control tick.
    return np.concatenate((targets[:1], targets), axis=0) if include_initial_state else targets.copy()


def normalized_to_raw_gripper_targets(
    normalized: np.ndarray,
    left_closed_raw: float,
    left_open_raw: float,
    right_closed_raw: float,
    right_open_raw: float,
) -> np.ndarray:
    values = np.asarray(normalized, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 2 or not np.isfinite(values).all():
        raise ValueError(f"invalid normalized gripper targets: {values.shape}")
    closed = np.asarray([left_closed_raw, right_closed_raw], dtype=np.float64)
    opened = np.asarray([left_open_raw, right_open_raw], dtype=np.float64)
    if not np.isfinite(closed).all() or not np.isfinite(opened).all():
        raise ValueError("gripper raw calibration values must be finite")
    return closed + np.clip(values, 0.0, 1.0) * (opened - closed)


def _side_slice(side: str) -> slice:
    if side == "left":
        return slice(0, 7)
    if side == "right":
        return slice(7, 14)
    raise ValueError(side)


def _gripper_signal(opening: float, apply_gripper: bool, open_threshold: float, fixed: float) -> float:
    if not apply_gripper:
        return float(fixed)
    return 0.0 if float(opening) >= float(open_threshold) else 1.0


def build_message(
    target: np.ndarray,
    side: str,
    *,
    active: bool,
    apply_gripper: bool,
    gripper_open_threshold: float,
    fixed_gripper_signal: float,
):
    from std_msgs.msg import Float64MultiArray

    values = np.asarray(target[_side_slice(side)], dtype=np.float64)
    message = Float64MultiArray()
    message.data = [
        *[float(value) for value in values[:6]],
        _gripper_signal(values[6], apply_gripper, gripper_open_threshold, fixed_gripper_signal),
        1.0 if active else 0.0,
    ]
    return message


def _pose_step_stats(targets: np.ndarray) -> dict[str, dict[str, float]]:
    position, rotations = _pose14_to_pose_components(targets)
    result: dict[str, dict[str, float]] = {}
    for side_index, side in enumerate(("left", "right")):
        if len(targets) < 2:
            position_steps = np.zeros(1, dtype=np.float64)
            rotation_steps = np.zeros(1, dtype=np.float64)
        else:
            position_steps = np.linalg.norm(np.diff(position[:, side_index], axis=0), axis=1)
            rotation_steps = np.asarray(
                [
                    (rotations[i + 1, side_index] * rotations[i, side_index].inv()).magnitude()
                    for i in range(len(targets) - 1)
                ],
                dtype=np.float64,
            )
        result[side] = {
            "position_step_m_max": float(position_steps.max()),
            "position_step_m_p99": float(np.percentile(position_steps, 99)),
            "rotation_step_rad_max": float(rotation_steps.max()),
            "rotation_step_rad_p99": float(np.percentile(rotation_steps, 99)),
        }
    return result


def _large_step_reasons(
    stats: dict[str, dict[str, float]], max_position_m: float, max_rotation_rad: float
) -> list[str]:
    reasons = []
    for side, values in stats.items():
        if values["position_step_m_max"] > max_position_m:
            reasons.append(
                f"{side} max EEF position step {values['position_step_m_max']:.4f}m > {max_position_m:.4f}m"
            )
        if values["rotation_step_rad_max"] > max_rotation_rad:
            reasons.append(
                f"{side} max EEF rotation step {values['rotation_step_rad_max']:.4f}rad > {max_rotation_rad:.4f}rad"
            )
    return reasons


def _pose_error(target: np.ndarray, feedback: np.ndarray) -> tuple[float, float]:
    """Compare target xyz+rpy to direct-SDK feedback xyz+quat_xyzw."""
    target_rotation = Rotation.from_euler("xyz", target[3:6], degrees=False)
    feedback_rotation = Rotation.from_quat(feedback[3:7])
    translation_mm = float(np.linalg.norm((feedback[:3] - target[:3]) * 1000.0))
    rotation_rad = float((feedback_rotation * target_rotation.inv()).magnitude())
    return translation_mm, rotation_rad


class ReplayNode:
    def __init__(self) -> None:
        import rclpy
        from rclpy.node import Node
        from rclpy.qos import qos_profile_sensor_data, qos_profile_system_default
        from std_msgs.msg import Float32, Float64MultiArray

        class _Node(Node):
            def __init__(self) -> None:
                super().__init__("lerobot_eef_direct_sdk_replay")
                self.left_pub = self.create_publisher(Float64MultiArray, LEFT_TOPIC, qos_profile_sensor_data)
                self.right_pub = self.create_publisher(Float64MultiArray, RIGHT_TOPIC, qos_profile_sensor_data)
                # The dual Pika driver subscribes reliably to these continuous
                # target topics.  Pose topics intentionally remain best-effort
                # sensor data, but using that QoS here would silently drop all
                # recorded raw gripper commands.
                self.left_raw_gripper_pub = self.create_publisher(Float32, LEFT_RAW_GRIPPER_TOPIC, qos_profile_system_default)
                self.right_raw_gripper_pub = self.create_publisher(Float32, RIGHT_RAW_GRIPPER_TOPIC, qos_profile_system_default)
                self.feedback: dict[str, np.ndarray | None] = {"left": None, "right": None}
                self.create_subscription(
                    Float64MultiArray, LEFT_FEEDBACK_TOPIC, self._left_feedback, qos_profile_sensor_data
                )
                self.create_subscription(
                    Float64MultiArray, RIGHT_FEEDBACK_TOPIC, self._right_feedback, qos_profile_sensor_data
                )

            def _set_feedback(self, side: str, message: Float64MultiArray) -> None:
                data = np.asarray(message.data, dtype=np.float64)
                if data.shape == (7,) and np.isfinite(data).all():
                    self.feedback[side] = data

            def _left_feedback(self, message: Float64MultiArray) -> None:
                self._set_feedback("left", message)

            def _right_feedback(self, message: Float64MultiArray) -> None:
                self._set_feedback("right", message)

        self._node = _Node()

    def __getattr__(self, name: str):
        return getattr(self._node, name)


class CameraWindow:
    """Send panels to the GUI-capable system OpenCV viewer process."""

    def __init__(self, window_name: str, python_bin: str) -> None:
        if not DEFAULT_CAMERA_VIEWER.is_file():
            raise FileNotFoundError(f"camera viewer helper not found: {DEFAULT_CAMERA_VIEWER}")
        self._process = subprocess.Popen(
            [python_bin, str(DEFAULT_CAMERA_VIEWER), window_name],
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
            raise RuntimeError("failed to encode recorded-video panel")
        try:
            self._process.stdin.write(struct.pack("!I", len(encoded)))
            self._process.stdin.write(encoded.tobytes())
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
    """Show the three recorded video streams at each EEF replay target."""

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

    def show_target(self, target_index: int) -> bool:
        # EEF targets are [state[0], action[0], ...]. The final action has no
        # separately stored next video frame, so clamp just that display frame.
        dataset_index = min(self._dataset_start + int(target_index), self._dataset_stop - 1)
        item = self._dataset[dataset_index]
        displayed_frame = dataset_index - self._dataset_start
        tiles = []
        for key, label in self._roles:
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
            cv2.putText(tile, f"episode {self._episode} / video frame {displayed_frame}", (12, self._camera_height - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            tiles.append(tile)
        return self._viewer.show(np.hstack(tiles))

    def close(self) -> None:
        self._viewer.close()


def _write_report(path: Path | None, report: dict[str, Any]) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote replay report: {path}")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-root", default=str(DEFAULT_DATASET), help="LeRobot v3 EEF dataset root")
    parser.add_argument("--episode", type=int, default=0)
    parser.add_argument("--side", choices=("both", "left", "right"), default="both")
    parser.add_argument("--start-frame", type=int, default=0, help="Trajectory target index; 0 is recorded initial state")
    parser.add_argument("--max-frames", type=int, default=0, help="0 means replay to the end")
    parser.add_argument("--control-hz", type=float, default=30.0)
    parser.add_argument("--max-eef-pos-step-m", type=float, default=0.05)
    parser.add_argument("--max-eef-rot-step-rad", type=float, default=0.5)
    parser.add_argument(
        "--reject-large-steps",
        action="store_true",
        help="refuse a replay window when an advisory EEF step limit is exceeded",
    )
    parser.add_argument(
        "--allow-large-steps",
        dest="reject_large_steps",
        action="store_false",
        help=argparse.SUPPRESS,
    )
    parser.add_argument("--include-initial-state", dest="include_initial_state", action="store_true")
    parser.add_argument("--no-include-initial-state", dest="include_initial_state", action="store_false")
    parser.set_defaults(include_initial_state=True)
    parser.set_defaults(reject_large_steps=False)
    parser.set_defaults(apply_gripper=True)
    parser.add_argument("--apply-gripper", dest="apply_gripper", action="store_true")
    parser.add_argument("--no-apply-gripper", dest="apply_gripper", action="store_false")
    parser.add_argument(
        "--gripper-command-mode",
        choices=("binary", "recorded_raw", "action_target"),
        default="binary",
        help=(
            "binary keeps the existing 0=open/1=close topic behavior; "
            "recorded_raw publishes the dataset's raw 0..1000 opening values "
            "to the dual gripper driver's continuous target topics; "
            "action_target publishes normalized LeRobot action gripper targets "
            "after mapping through the configured raw closed/open calibration"
        ),
    )
    parser.add_argument("--left-gripper-closed-raw", type=float, default=0.0)
    parser.add_argument("--left-gripper-open-raw", type=float, default=1000.0)
    parser.add_argument("--right-gripper-closed-raw", type=float, default=0.0)
    parser.add_argument("--right-gripper-open-raw", type=float, default=1000.0)
    parser.add_argument("--gripper-open-threshold", type=float, default=0.5)
    parser.add_argument("--fixed-gripper-signal", type=float, default=0.0)
    parser.add_argument("--pre-inactive-sec", type=float, default=0.5)
    parser.add_argument("--post-inactive-sec", type=float, default=0.5)
    parser.add_argument(
        "--show-recorded-videos",
        action="store_true",
        help="show recorded global/left-wrist/right-wrist LeRobot videos synchronized to EEF targets",
    )
    parser.add_argument("--recorded-video-window", default="TCB705 recorded EEF episode")
    parser.add_argument("--camera-width", type=int, default=640)
    parser.add_argument("--camera-height", type=int, default=480)
    parser.add_argument(
        "--camera-viewer-python",
        default="/usr/bin/python3",
        help="GUI-capable Python used for the recorded-video window",
    )
    parser.add_argument("--feedback-report", type=Path, default=None)
    parser.add_argument("--execute", action="store_true", help="Publish targets to the live direct-SDK node")
    return parser


def _select_window(targets: np.ndarray, start_frame: int, max_frames: int) -> np.ndarray:
    if start_frame < 0 or max_frames < 0:
        raise ValueError("start-frame and max-frames must be non-negative")
    stop = len(targets) if max_frames == 0 else min(len(targets), start_frame + max_frames)
    if start_frame >= stop:
        raise ValueError(f"empty target window: start={start_frame}, stop={stop}, len={len(targets)}")
    return targets[start_frame:stop]


def main() -> int:
    args = build_parser().parse_args()
    if args.control_hz <= 0:
        raise ValueError("control-hz must be positive")
    if args.camera_width <= 0 or args.camera_height <= 0:
        raise ValueError("camera-width and camera-height must be positive")
    dataset_root = Path(args.dataset_root).expanduser().resolve()
    state, action, frame_index, raw_gripper, next_raw_gripper, info = _load_episode(dataset_root, args.episode)
    targets = build_targets(state, action, args.include_initial_state)
    targets = _select_window(targets, args.start_frame, args.max_frames)
    continuous_gripper_targets = None
    if args.gripper_command_mode == "recorded_raw":
        if not args.apply_gripper:
            raise ValueError("--gripper-command-mode recorded_raw requires --apply-gripper")
        continuous_gripper_targets = build_recorded_raw_gripper_targets(
            raw_gripper, next_raw_gripper, args.include_initial_state
        )
        continuous_gripper_targets = _select_window(continuous_gripper_targets, args.start_frame, args.max_frames)
        if len(continuous_gripper_targets) != len(targets):
            raise RuntimeError("recorded raw gripper targets are not aligned with EEF targets")
    elif args.gripper_command_mode == "action_target":
        if not args.apply_gripper:
            raise ValueError("--gripper-command-mode action_target requires --apply-gripper")
        normalized_targets = build_action_target_gripper_targets(action, args.include_initial_state)
        normalized_targets = _select_window(normalized_targets, args.start_frame, args.max_frames)
        continuous_gripper_targets = normalized_to_raw_gripper_targets(
            normalized_targets,
            args.left_gripper_closed_raw,
            args.left_gripper_open_raw,
            args.right_gripper_closed_raw,
            args.right_gripper_open_raw,
        )
        if len(continuous_gripper_targets) != len(targets):
            raise RuntimeError("action target gripper targets are not aligned with EEF targets")
    binary_gripper_enabled = bool(args.apply_gripper and args.gripper_command_mode == "binary")
    eef_gripper_fixed_signal = -1.0 if continuous_gripper_targets is not None else args.fixed_gripper_signal
    sides = ["left", "right"] if args.side == "both" else [args.side]
    stats = _pose_step_stats(targets)
    report: dict[str, Any] = {
        "dataset_root": str(dataset_root),
        "episode": args.episode,
        "source_contract": info["features"]["observation.state"].get("names"),
        "action_contract": info["features"]["action"].get("names"),
        "trajectory_semantics": "state[0] followed by absolute action targets",
        "target_frames": len(targets),
        "target_window": {"start": args.start_frame, "stop_exclusive": args.start_frame + len(targets)},
        "control_hz": args.control_hz,
        "side": args.side,
        "apply_gripper": bool(args.apply_gripper),
        "gripper_command_mode": args.gripper_command_mode,
        "binary_gripper_enabled": binary_gripper_enabled,
        "continuous_gripper_raw_range": (
            {
                "left": [float(continuous_gripper_targets[:, 0].min()), float(continuous_gripper_targets[:, 0].max())],
                "right": [float(continuous_gripper_targets[:, 1].min()), float(continuous_gripper_targets[:, 1].max())],
            }
            if continuous_gripper_targets is not None
            else None
        ),
        "stats": {side: stats[side] for side in sides},
        "large_steps_are_retained": True,
        "feedback": {"left": [], "right": []},
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))

    reasons = _large_step_reasons({side: stats[side] for side in sides}, args.max_eef_pos_step_m, args.max_eef_rot_step_rad)
    if reasons:
        for reason in reasons:
            print(f"WARN: {reason}", file=sys.stderr)
        if args.reject_large_steps:
            print("Replay refused by --reject-large-steps; recorded jumps were not removed.", file=sys.stderr)
            _write_report(args.feedback_report, report)
            return 2
        print("Recorded EEF jumps are retained and will be replayed.", file=sys.stderr)

    if not args.execute:
        if args.show_recorded_videos:
            viewer = RecordedEpisodeVideoPlayback(
                dataset_root,
                args.episode,
                args.camera_width,
                args.camera_height,
                args.recorded_video_window,
                args.camera_viewer_python,
            )
            try:
                print(f"recorded_video_window={args.recorded_video_window} (press q or Esc to stop preview)")
                for local_index in range(len(targets)):
                    if not viewer.show_target(args.start_frame + local_index):
                        print("Recorded-video preview stopped by key press.")
                        break
                    time.sleep(1.0 / args.control_hz)
            finally:
                viewer.close()
        print("Dry run only. Add --execute after checking the target step statistics.")
        _write_report(args.feedback_report, report)
        return 0

    import rclpy
    from std_msgs.msg import Float32

    rclpy.init(args=None)
    node = ReplayNode()
    recorded_video = (
        RecordedEpisodeVideoPlayback(
            dataset_root,
            args.episode,
            args.camera_width,
            args.camera_height,
            args.recorded_video_window,
            args.camera_viewer_python,
        )
        if args.show_recorded_videos
        else None
    )
    period = 1.0 / float(args.control_hz)
    inactive_left = build_message(
        targets[0], "left", active=False, apply_gripper=False,
        gripper_open_threshold=args.gripper_open_threshold,
        fixed_gripper_signal=eef_gripper_fixed_signal,
    )
    inactive_right = build_message(
        targets[0], "right", active=False, apply_gripper=False,
        gripper_open_threshold=args.gripper_open_threshold,
        fixed_gripper_signal=eef_gripper_fixed_signal,
    )

    def publish_inactive() -> None:
        if "left" in sides:
            node.left_pub.publish(inactive_left)
        if "right" in sides:
            node.right_pub.publish(inactive_right)
        rclpy.spin_once(node._node, timeout_sec=0.0)

    def collect_feedback(target: np.ndarray, trajectory_index: int) -> None:
        for side in sides:
            feedback = node.feedback[side]
            if feedback is None:
                continue
            side_target = target[_side_slice(side)]
            translation_mm, rotation_rad = _pose_error(side_target, feedback)
            report["feedback"][side].append(
                {
                    "trajectory_index": trajectory_index,
                    "translation_error_mm": translation_mm,
                    "rotation_error_rad": rotation_rad,
                }
            )

    try:
        for _ in range(max(1, int(math.ceil(args.pre_inactive_sec * args.control_hz)))):
            publish_inactive()
            time.sleep(period)

        print("EEF LeRobot replay starts. Keep the physical E-stop ready.")
        if recorded_video is not None:
            print(f"recorded_video_window={args.recorded_video_window} (press q or Esc to stop replay)")
        next_t = time.perf_counter()
        for trajectory_index, target in enumerate(targets):
            next_t += period
            if recorded_video is not None and not recorded_video.show_target(args.start_frame + trajectory_index):
                print("EEF replay stopped by recorded-video window key press.")
                break
            if "left" in sides:
                node.left_pub.publish(
                    build_message(
                        target, "left", active=True, apply_gripper=binary_gripper_enabled,
                        gripper_open_threshold=args.gripper_open_threshold,
                        fixed_gripper_signal=eef_gripper_fixed_signal,
                    )
                )
            if "right" in sides:
                node.right_pub.publish(
                    build_message(
                        target, "right", active=True, apply_gripper=binary_gripper_enabled,
                        gripper_open_threshold=args.gripper_open_threshold,
                        fixed_gripper_signal=eef_gripper_fixed_signal,
                    )
                )
            if continuous_gripper_targets is not None:
                if "left" in sides:
                    node.left_raw_gripper_pub.publish(Float32(data=float(continuous_gripper_targets[trajectory_index, 0])))
                if "right" in sides:
                    node.right_raw_gripper_pub.publish(Float32(data=float(continuous_gripper_targets[trajectory_index, 1])))
            rclpy.spin_once(node._node, timeout_sec=0.0)
            sleep_t = next_t - time.perf_counter()
            if sleep_t > 0:
                time.sleep(sleep_t)
            else:
                next_t = time.perf_counter()
            rclpy.spin_once(node._node, timeout_sec=0.0)
            collect_feedback(target, trajectory_index)

        for _ in range(max(1, int(math.ceil(args.post_inactive_sec * args.control_hz)))):
            publish_inactive()
            time.sleep(period)
        print("EEF LeRobot replay publish done.")
    except KeyboardInterrupt:
        print("EEF LeRobot replay interrupted; target publishing stopped.")
    finally:
        if recorded_video is not None:
            recorded_video.close()
        node.destroy_node()
        rclpy.shutdown()

    for side in sides:
        errors = report["feedback"][side]
        if errors:
            report["feedback"][side + "_summary"] = {
                "samples": len(errors),
                "translation_error_mm_max": max(item["translation_error_mm"] for item in errors),
                "translation_error_mm_p99": float(np.percentile([item["translation_error_mm"] for item in errors], 99)),
                "rotation_error_rad_max": max(item["rotation_error_rad"] for item in errors),
                "rotation_error_rad_p99": float(np.percentile([item["rotation_error_rad"] for item in errors], 99)),
            }
        else:
            report["feedback"][side + "_summary"] = {"samples": 0, "status": "no feedback received"}
    _write_report(args.feedback_report, report)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
