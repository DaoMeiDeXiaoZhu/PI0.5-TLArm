#!/usr/bin/env python3
"""Shared data contract and geometry helpers for the TCB710 EEF-delta pipeline."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy.spatial.transform import Rotation


PIPELINE_VERSION = "tcb710-eef-delta-state10-v2"
ROBOT_TYPE = "tcb710"
TASK = "pick up snack and place it inside the yellow taped area"
FPS = 30

PIPELINE_ROOT = Path(__file__).resolve().parents[3]
DATASET_ROOT = PIPELINE_ROOT / "data" / "lerobot_v3" / "single_arm_pick_place_state10"
DATASET_REPO_ID = "local/tcb710_spacemouse_eef_delta_dual_d435_30hz_state10"

JOINT_NAMES = [f"joint_{index}_deg" for index in range(1, 8)]
STATE_NAMES = [
    "gripper_opening",
    "tcp_x_m",
    "tcp_y_m",
    "tcp_z_m",
    "tcp_rot6d_c0x",
    "tcp_rot6d_c0y",
    "tcp_rot6d_c0z",
    "tcp_rot6d_c1x",
    "tcp_rot6d_c1y",
    "tcp_rot6d_c1z",
]
ACTION_NAMES = [
    "delta_x_mm_base",
    "delta_y_mm_base",
    "delta_z_mm_base",
    "delta_rx_rad_base",
    "delta_ry_rad_base",
    "delta_rz_rad_base",
    "gripper_command",
]
TCP_POSE_NAMES = ["x_m", "y_m", "z_m", "qw", "qx", "qy", "qz"]
TIMING_NAMES = [
    "sample_interval_ms",
    "state_age_ms",
    "pose_age_ms",
    "joint_target_age_ms",
    "raw_delta_age_ms",
    "top_device_timestamp_ms",
    "wrist_device_timestamp_ms",
    "schedule_lateness_ms",
]
IK_STATUS_NAMES = ["raw_delta_messages", "joint_target_messages", "target_was_fresh"]


@dataclass(frozen=True)
class SafetyLimits:
    max_translation_mm: float = 5.0
    max_rotation_rad: float = 0.05
    max_joint_delta_deg: tuple[float, ...] = (0.8, 0.8, 0.8, 0.8, 0.5, 0.7, 0.7)


DEFAULT_SAFETY_LIMITS = SafetyLimits()


def latency_compensated_chunk_index(
    observation_age_sec: float, control_hz: float, chunk_length: int
) -> int:
    if observation_age_sec < 0 or control_hz <= 0 or chunk_length <= 0:
        raise ValueError("observation age, control rate and chunk length must be valid")
    elapsed_steps = int(observation_age_sec * control_hz + 0.5)
    return min(elapsed_steps, chunk_length)


def grasp_close_tcp_z_stats(dataset_root: Path) -> dict[str, float | int]:
    import pyarrow.dataset as pads

    parquet_files = sorted((dataset_root / "data").rglob("*.parquet"))
    if not parquet_files:
        raise FileNotFoundError(f"No dataset parquet files under {dataset_root / 'data'}")
    table = pads.dataset([str(path) for path in parquet_files], format="parquet").to_table(
        columns=["episode_index", "frame_index", "action", "observation.state"]
    )
    episodes = np.asarray(table["episode_index"], dtype=np.int64)
    frames = np.asarray(table["frame_index"], dtype=np.int64)
    actions = np.asarray(table["action"].to_pylist(), dtype=np.float64)
    states = np.asarray(table["observation.state"].to_pylist(), dtype=np.float64)
    close_z = []
    for episode in np.unique(episodes):
        selected = episodes == episode
        order = np.argsort(frames[selected])
        episode_actions = actions[selected][order, 6]
        episode_states = states[selected][order]
        transitions = np.flatnonzero(
            (episode_actions[:-1] >= 0.5) & (episode_actions[1:] < 0.5)
        ) + 1
        if transitions.size:
            close_z.append(float(episode_states[int(transitions[0]), 3]))
    if not close_z:
        raise RuntimeError("Dataset has no open-to-close gripper transitions")
    values = np.asarray(close_z, dtype=np.float64)
    return {
        "count": int(values.size),
        "min": float(values.min()),
        "q01": float(np.percentile(values, 1)),
        "median": float(np.median(values)),
        "q99": float(np.percentile(values, 99)),
        "max": float(values.max()),
        "std": float(values.std()),
    }


def pose7_to_components(pose: Sequence[float]) -> tuple[np.ndarray, Rotation]:
    """Parse [x,y,z,qw,qx,qy,qz] with position in meters."""
    values = np.asarray(pose, dtype=np.float64).reshape(-1)
    if values.size != 7 or not np.isfinite(values).all():
        raise ValueError(f"Expected finite pose7, got shape={values.shape}")
    position = values[:3].copy()
    qw, qx, qy, qz = values[3:]
    rotation = Rotation.from_quat([qx, qy, qz, qw])
    return position, rotation


def components_to_pose7(position: Sequence[float], rotation: Rotation) -> np.ndarray:
    position_array = np.asarray(position, dtype=np.float64).reshape(3)
    qx, qy, qz, qw = rotation.as_quat()
    return np.asarray([*position_array, qw, qx, qy, qz], dtype=np.float64)


def rotation_to_6d(rotation: Rotation) -> np.ndarray:
    """Return the first two rotation-matrix columns, concatenated column-wise."""
    matrix = rotation.as_matrix()
    return np.concatenate([matrix[:, 0], matrix[:, 1]]).astype(np.float64)


def rotation6d_to_rotation(values: Sequence[float]) -> Rotation:
    values_array = np.asarray(values, dtype=np.float64).reshape(6)
    first = values_array[:3]
    second = values_array[3:]
    first_norm = np.linalg.norm(first)
    if first_norm <= 1.0e-9:
        raise ValueError("Invalid rotation6d first column")
    first = first / first_norm
    second = second - first * np.dot(first, second)
    second_norm = np.linalg.norm(second)
    if second_norm <= 1.0e-9:
        raise ValueError("Invalid rotation6d second column")
    second = second / second_norm
    third = np.cross(first, second)
    matrix = np.stack([first, second, third], axis=1)
    return Rotation.from_matrix(matrix)


def state_from_measurement(
    joints_deg: Sequence[float], gripper_opening: float, pose7: Sequence[float]
) -> np.ndarray:
    np.asarray(joints_deg, dtype=np.float64).reshape(7)
    position, rotation = pose7_to_components(pose7)
    state = np.concatenate(
        [[float(np.clip(gripper_opening, 0.0, 1.0))], position, rotation_to_6d(rotation)]
    )
    if state.size != len(STATE_NAMES):
        raise AssertionError(f"State contract mismatch: {state.size} != {len(STATE_NAMES)}")
    return state.astype(np.float32)


def eef_delta_from_poses(
    pose_before: Sequence[float], pose_after: Sequence[float], gripper_command: float
) -> np.ndarray:
    """Compute fixed/base-frame delta matching R_after = R_delta * R_before."""
    position_before, rotation_before = pose7_to_components(pose_before)
    position_after, rotation_after = pose7_to_components(pose_after)
    delta_position_mm = (position_after - position_before) * 1000.0
    delta_rotation = rotation_after * rotation_before.inv()
    delta_rotvec = delta_rotation.as_rotvec()
    return np.asarray(
        [*delta_position_mm, *delta_rotvec, 1.0 if gripper_command > 0.5 else 0.0],
        dtype=np.float32,
    )


def apply_eef_delta(pose: Sequence[float], action: Sequence[float]) -> np.ndarray:
    """Apply [mm, base-frame rotvec, gripper] action to pose7."""
    position, rotation = pose7_to_components(pose)
    action_array = np.asarray(action, dtype=np.float64).reshape(-1)
    if action_array.size < 6:
        raise ValueError("EEF action must contain at least 6 values")
    target_position = position + action_array[:3] * 1.0e-3
    target_rotation = Rotation.from_rotvec(action_array[3:6]) * rotation
    return components_to_pose7(target_position, target_rotation)


def action_limit_reason(
    action: Sequence[float], limits: SafetyLimits = DEFAULT_SAFETY_LIMITS
) -> str | None:
    action_array = np.asarray(action, dtype=np.float64).reshape(-1)
    if action_array.size < 7 or not np.isfinite(action_array).all():
        return "action is not a finite 7-vector"
    max_translation = float(np.max(np.abs(action_array[:3])))
    rotation_norm = float(np.linalg.norm(action_array[3:6]))
    if max_translation > limits.max_translation_mm:
        return (
            f"translation component {max_translation:.3f}mm exceeds "
            f"{limits.max_translation_mm:.3f}mm"
        )
    if rotation_norm > limits.max_rotation_rad:
        return f"rotation norm {rotation_norm:.4f}rad exceeds {limits.max_rotation_rad:.4f}rad"
    return None
