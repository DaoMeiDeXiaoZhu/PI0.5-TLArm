#!/usr/bin/env python3
"""Direct-SDK rollout bridge for 16-D absolute EEF-quaternion PI0.5 models.

Policy contract (per arm): xyz metres, quaternion wxyz, normalized gripper.
The SDK still receives joints only.  This bridge obtains FK from the current
joint state, limits the requested EEF step, uses CuRobo IK plus self-collision
checking, then sends only the resulting joint target through the SDK worker.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import threading
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from tcb705_dual_sdk_infer.common import load_config
from tcb705_dual_sdk_infer.direct_bridge import CameraMonitor, JsonWorker, PolicyClient, RealSenseRig, _check_curobo_target
from tcb705_dual_sdk_infer.dagger_takeover import (
    DaggerTakeover,
    DaggerTakeoverConfig,
    VrUdpListener,
)
from tcb705_dual_sdk_infer.agent_review import AgentGate, AgentReview, AgentReviewConfig, GateConfig, parse_workspace
from tcb705_dual_sdk_infer.local_motion_control import (
    LocalMotionConfig,
    LocalMotionController,
)
from tcb705_dual_sdk_infer.trajectory_smoothing import (
    BoundedCatchupClock,
    CausalJointResampler,
    JointLimitViolation,
    ResamplerLimits,
    limit_joint_action_from_reference,
)


def _rotation_wxyz(values: np.ndarray) -> Rotation:
    quaternion = np.asarray(values, dtype=np.float64)
    if quaternion.shape != (4,) or not np.all(np.isfinite(quaternion)):
        raise ValueError(f"invalid quaternion: {quaternion}")
    norm = float(np.linalg.norm(quaternion))
    if norm <= 1.0e-8:
        raise ValueError("zero quaternion")
    return Rotation.from_quat((quaternion / norm)[[1, 2, 3, 0]])


def _normalize_action(action: list[float] | np.ndarray) -> np.ndarray:
    result = np.asarray(action, dtype=np.float64).reshape(16).copy()
    if not np.all(np.isfinite(result)):
        raise ValueError("EEF action contains NaN or inf")
    for start in (0, 8):
        quaternion = result[start + 3 : start + 7]
        norm = float(np.linalg.norm(quaternion))
        if norm <= 1.0e-8:
            raise ValueError(f"EEF action {start // 8} has a zero quaternion")
        result[start + 3 : start + 7] = quaternion / norm
        result[start + 7] = float(np.clip(result[start + 7], 0.0, 1.0))
    return result


def _limit_eef_step(action: list[float] | np.ndarray, state: np.ndarray, max_position_m: float, max_rotation_rad: float) -> tuple[np.ndarray, dict[str, Any]]:
    """Project both EEF targets toward the current FK pose using one scale."""
    result = _normalize_action(action)
    state = np.asarray(state, dtype=np.float64).reshape(16)
    details: dict[str, Any] = {}
    scales: list[float] = []
    for side, start in (("left", 0), ("right", 8)):
        position_step = float(np.linalg.norm(result[start : start + 3] - state[start : start + 3]))
        current_rotation = _rotation_wxyz(state[start + 3 : start + 7])
        target_rotation = _rotation_wxyz(result[start + 3 : start + 7])
        rotation_step = float((target_rotation * current_rotation.inv()).magnitude())
        scale = 1.0
        if max_position_m > 0.0 and position_step > max_position_m:
            scale = min(scale, max_position_m / position_step)
        if max_rotation_rad > 0.0 and rotation_step > max_rotation_rad:
            scale = min(scale, max_rotation_rad / rotation_step)
        details[side] = {"position_step_m": position_step, "rotation_step_rad": rotation_step, "scale": scale}
        scales.append(scale)
    global_scale = min(scales)
    if global_scale < 1.0:
        for _, start in (("left", 0), ("right", 8)):
            result[start : start + 3] = state[start : start + 3] + global_scale * (result[start : start + 3] - state[start : start + 3])
            current_rotation = _rotation_wxyz(state[start + 3 : start + 7])
            target_rotation = _rotation_wxyz(result[start + 3 : start + 7])
            limited = Rotation.from_rotvec((target_rotation * current_rotation.inv()).as_rotvec() * global_scale) * current_rotation
            xyzw = limited.as_quat()
            result[start + 3 : start + 7] = xyzw[[3, 0, 1, 2]]
    details["global_scale"] = global_scale
    return result, details


def _eef_state_from_joint_state(curobo_worker: JsonWorker, joint_state: np.ndarray) -> np.ndarray:
    joint_state = np.asarray(joint_state, dtype=np.float64).reshape(16)
    fk = curobo_worker.call(
        "fk", left_joints_rad=joint_state[:7].tolist(), right_joints_rad=joint_state[8:15].tolist()
    )
    result: list[float] = []
    for side, gripper_index in (("left", 7), ("right", 15)):
        pose = fk[side]
        position = np.asarray(pose["position_m"], dtype=np.float64)
        quaternion = np.asarray(pose["quaternion_wxyz"], dtype=np.float64)
        if position.shape != (3,) or quaternion.shape != (4,) or not np.all(np.isfinite(position)) or not np.all(np.isfinite(quaternion)):
            raise RuntimeError(f"invalid cuRobo FK result for {side}: {pose}")
        norm = float(np.linalg.norm(quaternion))
        if norm <= 1.0e-8:
            raise RuntimeError(f"cuRobo FK returned zero quaternion for {side}")
        result.extend(position.tolist())
        result.extend((quaternion / norm).tolist())
        result.append(float(np.clip(joint_state[gripper_index], 0.0, 1.0)))
    return np.asarray(result, dtype=np.float32)


def _check_startup_grippers_open(
    joint_state: np.ndarray,
    min_open_normalized: float,
) -> dict[str, float]:
    """Read-only startup gate for a go-home-established gripper state."""
    if not 0.0 <= min_open_normalized <= 1.0:
        raise ValueError("--gripper-open-min-normalized must be in [0, 1]")
    state = np.asarray(joint_state, dtype=np.float64).reshape(16)
    openings = {"left": float(state[7]), "right": float(state[15])}
    failed = {
        side: value
        for side, value in openings.items()
        if not np.isfinite(value) or value < min_open_normalized
    }
    if failed:
        details = ", ".join(f"{side}={openings[side]:.3f}" for side in ("left", "right"))
        raise RuntimeError(
            "startup gripper-open check failed: "
            f"required >= {min_open_normalized:.3f}, measured {details}. "
            "Run EXECUTE=true ./go_home_dual.sh before inference. "
            "No startup gripper command was sent."
        )
    return openings


class ManualGripperControl:
    """Select keyboard-owned grippers or direct continuous policy gripper control."""

    def __init__(self, initial_state: np.ndarray, model_state_mask_value: float, manual_control: bool) -> None:
        initial_state = np.asarray(initial_state, dtype=np.float64).reshape(16)
        self.openings = {
            "left": float(np.clip(initial_state[7], 0.0, 1.0)),
            "right": float(np.clip(initial_state[15], 0.0, 1.0)),
        }
        self.model_state_mask_value = float(np.clip(model_state_mask_value, 0.0, 1.0))
        self.manual_control = bool(manual_control)

    def masked_policy_state(self, eef_state: np.ndarray) -> np.ndarray:
        result = np.asarray(eef_state, dtype=np.float32).copy()
        if self.manual_control:
            result[[7, 15]] = self.model_state_mask_value
        return result

    def target_action(self, joint_action: list[float]) -> list[float]:
        result = [float(value) for value in joint_action]
        if self.manual_control:
            result[7] = self.openings["left"]
            result[15] = self.openings["right"]
        return result

    def process_key(self, key: int | None, hardware_worker: JsonWorker, dry_run: bool) -> bool:
        if not self.manual_control:
            return False
        if key is None:
            return False
        side_by_key = {ord("l"): "left", ord("L"): "left", ord("r"): "right", ord("R"): "right"}
        side = side_by_key.get(key)
        if side is None:
            return False
        # Initial gripper initialization ends open, so the first press closes.
        opening = 0.0 if self.openings[side] >= 0.5 else 1.0
        self.openings[side] = opening
        label = "open" if opening >= 0.5 else "close"
        if not dry_run:
            hardware_worker.call("set_manual_grippers", targets={side: opening})
        print(f"manual gripper: {side} -> {label} (key {'l' if side == 'left' else 'r'})", flush=True)
        return True


def _resolve_rtc_joint_target(
    solution: dict[str, Any],
    planned_joint: np.ndarray,
    manual_grippers: ManualGripperControl,
    max_joint_step_deg: float,
    joint_limits_deg: list[list[float]],
) -> tuple[np.ndarray, dict[str, object] | None, str | None]:
    """Return an executable target, holding safely on any IK-limit rejection."""

    planned = np.asarray(planned_joint, dtype=np.float64).reshape(16)
    if not solution.get("allowed", False):
        return (
            planned.copy(),
            None,
            str(solution.get("reason") or "ik_or_candidate_guard_rejected"),
        )
    candidate = manual_grippers.target_action(solution["joint_action"])
    try:
        safe, report = limit_joint_action_from_reference(
            candidate,
            planned,
            max_joint_step_deg,
            joint_limits_deg,
        )
        return safe, report, None
    except JointLimitViolation as exc:
        return planned.copy(), exc.report, "bridge_hard_joint_limit"


def _execute_eef_actions(
    hardware_worker: JsonWorker,
    curobo_worker: JsonWorker,
    eef_actions: list[list[float]],
    joint_state_before: np.ndarray,
    eef_state_before: np.ndarray,
    control_hz: float,
    max_joint_step_deg: float,
    max_eef_position_m: float,
    max_eef_rotation_rad: float,
    execution_batch_size: int,
    self_collision_enabled: bool,
    vr_style_ik: bool,
    dry_run: bool,
    manual_grippers: ManualGripperControl,
    monitor: CameraMonitor,
    local_motion: LocalMotionController,
) -> dict[str, Any]:
    """Execute short, fully checked batches and correct from measured state.

    CuRobo checks every point before its batch is sent.  SDK state is read only
    at a batch boundary, avoiding several costly SDK round trips per point.
    """
    joint_state = np.asarray(joint_state_before, dtype=np.float32)
    eef_state = np.asarray(eef_state_before, dtype=np.float32)
    executed_joint_actions: list[list[float]] = []
    executed_eef_actions: list[list[float]] = []
    ik_reports: list[dict[str, Any]] = []
    batch_timings: list[dict[str, Any]] = []
    for batch_start in range(0, len(eef_actions), execution_batch_size):
        batch_started = time.monotonic()
        raw_batch = eef_actions[batch_start : batch_start + execution_batch_size]
        batch_timing: dict[str, Any] = {
            "batch_start": batch_start,
            "requested_points": len(raw_batch),
            "points": [],
        }
        planned_joint_state = joint_state.copy()
        planned_eef_state = eef_state.copy()
        candidate_joint_actions: list[list[float]] = []
        limited_batch: list[list[float]] = []
        batch_reports: list[dict[str, Any]] = []

        eef_safeties: list[dict[str, Any]] = []
        for point_offset, raw_action in enumerate(raw_batch):
            point_timing: dict[str, float | int] = {"action_index": batch_start + point_offset}
            key_started = time.monotonic()
            manual_grippers.process_key(monitor.poll_key(), hardware_worker, dry_run)
            point_timing["keyboard_gripper_sec"] = time.monotonic() - key_started
            limit_started = time.monotonic()
            limited_action, eef_safety = _limit_eef_step(
                raw_action, planned_eef_state, max_eef_position_m, max_eef_rotation_rad
            )
            point_timing["eef_step_limit_sec"] = time.monotonic() - limit_started
            if manual_grippers.manual_control:
                # Keyboard mode owns both gripper dimensions; model mode keeps
                # the policy's continuous [0, 1] outputs intact.
                limited_action[[7, 15]] = [manual_grippers.openings["left"], manual_grippers.openings["right"]]
            limited_batch.append(limited_action.astype(float).tolist())
            eef_safeties.append(eef_safety)
            planned_eef_state = limited_action.astype(np.float32)
            batch_timing["points"].append(point_timing)

            if not vr_style_ik:
                ik_started = time.monotonic()
                solution = curobo_worker.call(
                    "solve_eef",
                    left_joints_rad=planned_joint_state[:7].astype(float).tolist(),
                    right_joints_rad=planned_joint_state[8:15].astype(float).tolist(),
                    action=limited_action.astype(float).tolist(),
                )
                point_timing["ik_sec"] = time.monotonic() - ik_started
                report = {"eef_safety": eef_safety, "ik": solution, "timing_sec": point_timing}
                ik_reports.append(report)
                batch_reports.append(report)
                if not solution.get("allowed", False):
                    batch_timing["total_sec"] = time.monotonic() - batch_started
                    batch_timings.append(batch_timing)
                    return {
                        "executed": executed_joint_actions,
                        "executed_eef_actions": executed_eef_actions,
                        "state_after_joint": joint_state.tolist(),
                        "state_after_eef": eef_state.tolist(),
                        "ik_reports": ik_reports,
                        "timing_sec": {"batches": batch_timings},
                        "curobo_blocked": True,
                    }
                if solution.get("resolved_eef_action") is not None:
                    limited_action = np.asarray(solution["resolved_eef_action"], dtype=np.float64)
                    limited_batch[-1] = limited_action.astype(float).tolist()
                    planned_eef_state = limited_action.astype(np.float32)
                candidate = manual_grippers.target_action(solution["joint_action"])
                candidate_joint_actions.append(candidate)
                planned_joint_state = np.asarray(candidate, dtype=np.float32)

        if vr_style_ik:
            ik_started = time.monotonic()
            solution = curobo_worker.call(
                "solve_eef_chunk",
                left_joints_rad=joint_state[:7].astype(float).tolist(),
                right_joints_rad=joint_state[8:15].astype(float).tolist(),
                actions=limited_batch,
            )
            ik_chunk_sec = time.monotonic() - ik_started
            returned_reports = solution.get("ik_reports", [])
            if len(returned_reports) > len(batch_timing["points"]):
                raise RuntimeError(
                    f"CuRobo returned too many VR-style IK reports: {len(returned_reports)} for {len(batch_timing['points'])} requests"
                )
            for point_timing, eef_safety, ik_report in zip(batch_timing["points"], eef_safeties, returned_reports):
                point_timing["ik_chunk_sec"] = ik_chunk_sec
                report = {"eef_safety": eef_safety, "ik": ik_report, "timing_sec": point_timing}
                ik_reports.append(report)
                batch_reports.append(report)
            if not solution.get("allowed", False):
                batch_timing["ik_reports_returned"] = len(returned_reports)
                batch_timing["ik_unattempted_points"] = len(batch_timing["points"]) - len(returned_reports)
                batch_timing["total_sec"] = time.monotonic() - batch_started
                batch_timings.append(batch_timing)
                return {
                    "executed": executed_joint_actions,
                    "executed_eef_actions": executed_eef_actions,
                    "state_after_joint": joint_state.tolist(),
                    "state_after_eef": eef_state.tolist(),
                    "ik_reports": ik_reports,
                    "timing_sec": {"batches": batch_timings},
                    "curobo_blocked": True,
                }
            if len(returned_reports) != len(batch_timing["points"]):
                raise RuntimeError(
                    f"CuRobo accepted a VR-style IK batch but returned {len(returned_reports)} reports for {len(batch_timing['points'])} requests"
                )
            candidate_joint_actions = [manual_grippers.target_action(action) for action in solution["joint_actions"]]

        preview_started = time.monotonic()
        preview = hardware_worker.call(
            "preview_planned_chunk", actions=candidate_joint_actions, max_joint_step_deg=max_joint_step_deg
        )
        batch_timing["sdk_preview_rpc_sec"] = time.monotonic() - preview_started
        batch_timing["sdk_preview_worker_sec"] = preview.get("timing_sec", {})
        safe_batch = [[float(value) for value in action] for action in preview["safe_actions"]]
        for report, safe_joint_action in zip(batch_reports, safe_batch, strict=True):
            collision_started = time.monotonic()
            collision = (
                _check_curobo_target(curobo_worker, safe_joint_action)
                if self_collision_enabled
                else {"allowed": True, "skipped": True, "reason": "self-collision disabled"}
            )
            report["timing_sec"]["self_collision_check_sec"] = time.monotonic() - collision_started
            report["servo_target_collision"] = collision
            if not collision["allowed"]:
                batch_timing["total_sec"] = time.monotonic() - batch_started
                batch_timings.append(batch_timing)
                return {
                    "executed": executed_joint_actions,
                    "executed_eef_actions": executed_eef_actions,
                    "state_after_joint": joint_state.tolist(),
                    "state_after_eef": eef_state.tolist(),
                    "ik_reports": ik_reports,
                    "timing_sec": {"batches": batch_timings},
                    "curobo_blocked": True,
                }

        # Bottom LocalMotion interface: preserve the existing target checks,
        # then transform the actual SDK points with a causal low-pass and cubic
        # Hermite segment.  CuRobo validates every exact transformed point.
        local_motion_started = time.monotonic()
        local_plan = local_motion.plan_batch(
            safe_batch,
            lambda point: _check_curobo_target(curobo_worker, point),
        )
        batch_timing["local_motion_sec"] = time.monotonic() - local_motion_started
        batch_timing["local_motion"] = local_plan["telemetry"]
        for report, local_report in zip(
            batch_reports, local_plan["reports"], strict=False
        ):
            report["local_motion"] = local_report
        if not local_plan["allowed"]:
            batch_timing["local_motion_blocked_index"] = local_plan["blocked_index"]
            batch_timing["total_sec"] = time.monotonic() - batch_started
            batch_timings.append(batch_timing)
            return {
                "executed": executed_joint_actions,
                "executed_eef_actions": executed_eef_actions,
                "state_after_joint": joint_state.tolist(),
                "state_after_eef": eef_state.tolist(),
                "ik_reports": ik_reports,
                "timing_sec": {"batches": batch_timings},
                "curobo_blocked": True,
            }
        local_batch = local_plan["actions"]

        execute_started = time.monotonic()
        execute_request: dict[str, Any] = {
            "actions": local_batch,
            "control_hz": control_hz,
            "dry_run": dry_run,
            "require_local_motion_interface": True,
            "local_motion_checked": True,
        }
        if manual_grippers.manual_control:
            # In keyboard mode the software-owned opening is authoritative;
            # avoid two blocking serial feedback reads after every point.
            execute_request["cached_gripper_openings"] = dict(manual_grippers.openings)
        result = hardware_worker.call("execute_preplanned_chunk", **execute_request)
        batch_timing["sdk_execute_rpc_sec"] = time.monotonic() - execute_started
        batch_timing["sdk_execute_worker_sec"] = result.get("timing_sec", {})
        for report, send_timing in zip(batch_reports, result.get("timing_sec", {}).get("send_actions", []), strict=True):
            report["timing_sec"]["sdk_send"] = send_timing
        executed_joint_actions.extend(result["executed"])
        executed_eef_actions.extend(limited_batch)
        joint_state = np.asarray(result["state_after"], dtype=np.float32)
        fk_started = time.monotonic()
        eef_state = _eef_state_from_joint_state(curobo_worker, joint_state)
        batch_timing["post_send_fk_sec"] = time.monotonic() - fk_started
        batch_timing["total_sec"] = time.monotonic() - batch_started
        batch_timings.append(batch_timing)
    return {
        "executed": executed_joint_actions,
        "executed_eef_actions": executed_eef_actions,
        "state_after_joint": joint_state.tolist(),
        "state_after_eef": eef_state.tolist(),
        "ik_reports": ik_reports,
        "timing_sec": {"batches": batch_timings},
        "curobo_blocked": False,
    }


def _save_episode_video(path: Path, frames: list[np.ndarray], fps: float) -> None:
    """Encode buffered RGB frames to an mp4 file. Runs once, after the control loop
    has already stopped -- never called from the per-tick hot path."""
    if not frames:
        return
    height, width = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(str(path), fourcc, max(float(fps), 1.0), (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"cv2.VideoWriter failed to open {path}")
    try:
        for frame in frames:
            writer.write(cv2.cvtColor(frame, cv2.COLOR_RGB2BGR))
    finally:
        writer.release()
    print(
        f"episode video saved: {path} ({len(frames)} frames @ {fps:.1f}fps, "
        f"{width}x{height})",
        flush=True,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--sdk-python", required=True)
    parser.add_argument("--steps", type=int)
    parser.add_argument("--control-hz", type=float)
    parser.add_argument("--execution-horizon", type=int)
    parser.add_argument("--eef-execution-batch", type=int)
    parser.add_argument("--max-joint-step-deg", type=float)
    parser.add_argument("--max-eef-position-step-m", type=float, default=float(os.environ.get("MAX_TCP_STEP_M", "0.01")))
    parser.add_argument("--max-eef-rotation-step-rad", type=float, default=float(os.environ.get("MAX_TCP_STEP_RAD", "0.20")))
    parser.add_argument("--apply-gripper", action="store_true")
    gripper_mode = parser.add_mutually_exclusive_group()
    gripper_mode.add_argument("--manual-gripper-control", dest="manual_gripper_control", action="store_true")
    gripper_mode.add_argument("--model-gripper-control", dest="manual_gripper_control", action="store_false")
    parser.set_defaults(manual_gripper_control=None)
    parser.add_argument(
        "--preserve-grippers-on-start",
        action="store_true",
        help="do not initialize, open, or otherwise command either gripper before inference",
    )
    parser.add_argument(
        "--require-grippers-open-on-start",
        action="store_true",
        help="read feedback and abort unless both grippers are already open; sends no gripper command",
    )
    parser.add_argument(
        "--gripper-open-min-normalized",
        type=float,
        default=0.90,
        help="minimum normalized feedback for the read-only startup open check",
    )
    parser.add_argument("--show-cameras", action="store_true")
    parser.add_argument(
        "--record-episode-video",
        action="store_true",
        help="Buffer one camera's model-input frames in memory during the run and "
        "encode them to <run_dir>/episode_recording.mp4 once the run finishes. "
        "Frames are only appended to a list on the hot loop (no per-tick encoding), "
        "to avoid reintroducing the ~3ms/tick OpenCV overhead that already pushed the "
        "30Hz camera producer behind the SDK writer (see SHOW_CAMERAS default above).",
    )
    parser.add_argument(
        "--record-episode-video-camera",
        default=None,
        help="feature_key of the camera to record (e.g. observation.images.global). "
        "Defaults to the camera whose role is 'global'.",
    )
    parser.add_argument(
        "--rl-record-dir",
        default=os.environ.get("RL_RECORD_DIR") or None,
        help="RTC path only: record per-step RL transitions (3 cameras letterboxed to 224, policy state, executed "
        "EEF action, DAgger intervention flag) as episode_XXXXXX.npz into this directory. Episodes end when the "
        "capture gate closes; outcome comes from an operator sentinel file in this directory: 'touch SUCCESS', "
        "'touch FAILURE' or 'touch TIMEOUT' (consumed at episode end; none = defaults to 'failure').",
    )
    parser.add_argument(
        "--rl-policy-version",
        default=os.environ.get("RL_POLICY_VERSION", "unknown"),
        help="model registry version id of the checkpoint being run (e.g. v003); stored in every recorded episode so A/B evaluation "
        "and the learner know which model produced it. Take it from `tools/model_registry.py path champion` / the registry manifest.",
    )
    parser.add_argument(
        "--camera-backend",
        choices=("direct_realsense", "ros_topic"),
        default=os.environ.get("CAMERA_BACKEND", "direct_realsense"),
    )
    parser.add_argument(
        "--image-resize-mode",
        choices=("pi05_pad", "stretch"),
        default=os.environ.get("IMAGE_RESIZE_MODE", "pi05_pad"),
        help="pi05_pad matches the aspect-preserving training geometry",
    )
    parser.add_argument("--enable-curobo", action="store_true")
    parser.add_argument("--disable-self-collision", action="store_true")
    parser.add_argument("--vr-style-ik", action="store_true")
    parser.add_argument("--curobo-python")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--run-dir")
    parser.add_argument(
        "--chunk-log-every", type=int, default=30,
        help="print the per-chunk terminal summary every N chunks (default 30, ~1x/s at 30Hz); "
             "every chunk still goes to the full JSONL log regardless. 1 = print every chunk (old behavior).",
    )
    parser.add_argument("--enable-close-hold", action="store_true", default=False)
    parser.add_argument("--close-hold-sides", choices=("left", "right", "both"), default="both")
    parser.add_argument("--close-trigger-normalized", type=float, default=0.05)
    parser.add_argument("--close-complete-raw", type=float, default=30.0)
    parser.add_argument("--close-min-hold-sec", type=float, default=2.0)
    parser.add_argument("--close-timeout-sec", type=float, default=8.0)
    parser.add_argument("--close-gate-position-m", type=float, default=0.02,
                        help="when close-hold is enabled, gate gripper close to open if the "
                             "first EEF action's xyz delta from current state exceeds this "
                             "threshold (prevents closing before the arm arrives)")
    parser.add_argument("--rtc", action="store_true", default=False,
                        help="RTC mode: poll single actions from RTC policy server at model FPS")
    parser.add_argument("--rtc-fps", type=float, default=30.0,
                        help="RTC polling frequency (Hz), must match model training FPS")
    parser.add_argument("--rtc-batch", type=int, default=0,
                        help="RTC mode: accumulate N actions before executing (0 = use execution_batch_size)")
    parser.add_argument("--rtc-stride", type=int, default=int(os.environ.get("RTC_STRIDE", "1")),
                        help="RTC mode: model actions consumed (IK + enqueue) per camera/observation cycle. "
                             "Needed when RTC_FPS exceeds the camera rate (30 Hz): one cycle then consumes N actions "
                             "back-to-back on the --rtc-fps clock. 1 = unchanged behaviour (official one-action cycle).")
    parser.add_argument(
        "--rtc-executable-blend-steps",
        type=int,
        default=int(os.environ.get("RTC_EXECUTABLE_BLEND_STEPS", "16")),
        help="diagnostic record of model-RTC executable overlap blend length",
    )
    parser.add_argument(
        "--rtc-official-semantics",
        action="store_true",
        help="run one RTC action tick per fresh camera observation",
    )
    parser.add_argument(
        "--rtc-state-feedback-hz",
        type=float,
        default=float(os.environ.get("RTC_STATE_FEEDBACK_HZ", "0")),
        help=(
            "measured SDK/FK observation refresh rate in RTC mode; 0 refreshes "
            "on every RTC tick while cameras still refresh on every tick"
        ),
    )
    parser.add_argument(
        "--stream-policy-mode", choices=("rtc", "temporal_blend", "naive"), default="rtc"
    )
    parser.add_argument(
        "--stream-trajectory-mode", choices=("linear", "lowpass", "jerk"), default="linear"
    )
    parser.add_argument("--stream-target-alpha", type=float, default=1.0)
    parser.add_argument("--stream-max-velocity-deg-s", type=float, default=45.0)
    parser.add_argument("--stream-max-acceleration-deg-s2", type=float, default=300.0)
    parser.add_argument("--stream-max-jerk-deg-s3", type=float, default=3000.0)
    parser.add_argument("--stream-response-hz", type=float, default=3.5)
    parser.add_argument(
        "--stream-max-catchup-periods",
        type=float,
        default=4.0,
        help=(
            "maximum recoverable model periods; short batch overhead catches up, "
            "while longer stalls reset instead of burst-polling"
        ),
    )
    parser.add_argument(
        "--stream-prefill-actions", type=int, default=4,
        help="model-rate actions to prepare before starting the fixed-rate SDK writer",
    )
    parser.add_argument("--stream-async-gripper", action="store_true")
    parser.add_argument(
        "--dagger-vr",
        action="store_true",
        help="enable per-arm VR takeover inside the RTC EEF safety pipeline",
    )
    parser.add_argument("--dagger-vr-host", default=os.environ.get("DAGGER_VR_HOST", "127.0.0.1"))
    parser.add_argument("--dagger-vr-port", type=int, default=int(os.environ.get("DAGGER_VR_PORT", "17051")))
    parser.add_argument("--dagger-vr-stale-sec", type=float, default=float(os.environ.get("DAGGER_VR_STALE_SEC", "0.5")))
    parser.add_argument("--dagger-release-grace-sec", type=float, default=float(os.environ.get("DAGGER_RELEASE_GRACE_SEC", "0.25")))
    parser.add_argument("--dagger-translation-scale", type=float, default=float(os.environ.get("DAGGER_TRANSLATION_SCALE", "0.95")))
    parser.add_argument("--dagger-rotation-scale", type=float, default=float(os.environ.get("DAGGER_ROTATION_SCALE", "0.48")))
    parser.add_argument("--dagger-pose-lowpass-alpha", type=float, default=float(os.environ.get("DAGGER_POSE_LOWPASS_ALPHA", "0.75")))
    parser.add_argument("--dagger-gripper-close-threshold", type=float, default=float(os.environ.get("DAGGER_GRIPPER_CLOSE_THRESHOLD", "0.5")))
    parser.add_argument(
        "--agent-review",
        action="store_true",
        default=os.environ.get("AGENT_REVIEW", "false").lower() in ("1", "true"),
        help="enable the asynchronous LLM-agent review/correction layer (RTC path only; see agent_review.py). "
        "Also enabled by AGENT_REVIEW=true in the environment (start_inference.sh is deliberately not touched).",
    )
    parser.add_argument("--agent-review-dir", default=os.environ.get("AGENT_REVIEW_DIR", os.path.expanduser("~/agent_review")))
    parser.add_argument("--agent-review-interval-sec", type=float, default=float(os.environ.get("AGENT_REVIEW_INTERVAL_SEC", "3.0")))
    parser.add_argument("--agent-review-max-age-sec", type=float, default=float(os.environ.get("AGENT_REVIEW_MAX_AGE_SEC", "12.0")))
    parser.add_argument("--agent-review-max-delta-m", type=float, default=float(os.environ.get("AGENT_REVIEW_MAX_DELTA_M", "0.06")))
    parser.add_argument("--agent-review-max-rotation-rad", type=float, default=float(os.environ.get("AGENT_REVIEW_MAX_ROTATION_RAD", "0.35")))
    parser.add_argument("--agent-review-max-speed-m-s", type=float, default=float(os.environ.get("AGENT_REVIEW_MAX_SPEED_M_S", "0.12")))
    parser.add_argument("--agent-review-max-corrections", type=int, default=int(os.environ.get("AGENT_REVIEW_MAX_CORRECTIONS", "20")))
    parser.add_argument("--agent-review-workspace", default=os.environ.get("AGENT_REVIEW_WORKSPACE", ""),
                        help="xmin,ymin,zmin,xmax,ymax,zmax in the EEF action frame; empty = unchecked")
    parser.add_argument(
        "--agent-review-mode",
        choices=("gate", "async"),
        default=os.environ.get("AGENT_REVIEW_MODE", "gate"),
        help="gate = paper-aligned pause-and-review (arms HOLD until the reviewer accepts a prefix of the "
        "pi0.5 proposal); async = legacy periodic snapshots while the policy keeps running",
    )
    parser.add_argument("--agent-review-proposal-len", type=int, default=int(os.environ.get("AGENT_REVIEW_PROPOSAL_LEN", "50")))
    parser.add_argument("--agent-review-max-accept-steps", type=int, default=int(os.environ.get("AGENT_REVIEW_MAX_ACCEPT_STEPS", "50")))
    parser.add_argument("--agent-review-default-accept-steps", type=int, default=int(os.environ.get("AGENT_REVIEW_DEFAULT_ACCEPT_STEPS", "15")))
    parser.add_argument("--agent-review-settle-sec", type=float, default=float(os.environ.get("AGENT_REVIEW_SETTLE_SEC", "0.6")))
    parser.add_argument(
        "--local-motion-lowpass-alpha",
        type=float,
        default=float(os.environ.get("LOCAL_MOTION_LOWPASS_ALPHA", "0.90")),
        help="causal bottom-layer joint low-pass alpha in (0,1]",
    )
    parser.add_argument(
        "--local-motion-spline-horizon-samples",
        type=float,
        default=float(os.environ.get("LOCAL_MOTION_SPLINE_HORIZON_SAMPLES", "1.5")),
        help="current-command to filtered-target cubic Hermite horizon, >=1",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.dry_run == args.execute:
        raise ValueError("choose exactly one of --dry-run or --execute")
    if not args.enable_curobo:
        raise RuntimeError("EEF inference requires --enable-curobo for FK/IK")
    config_path = Path(args.config).resolve()
    config = load_config(config_path)
    rollout = config["rollout"]
    curobo_config = config["curobo"]
    steps = int(args.steps or rollout["steps"])
    control_hz = float(args.control_hz or rollout["control_hz"])
    horizon = int(args.execution_horizon or rollout["execution_horizon"])
    execution_batch_size = int(args.eef_execution_batch or rollout.get("eef_execution_batch", 3))
    max_joint_step = float(args.max_joint_step_deg or rollout["max_joint_step_deg"])
    if steps <= 0 or control_hz <= 0 or horizon <= 0 or max_joint_step <= 0 or execution_batch_size <= 0:
        raise ValueError("steps, control_hz, execution_horizon, eef_execution_batch, and max_joint_step_deg must be positive")
    if args.max_eef_position_step_m <= 0 or args.max_eef_rotation_step_rad <= 0:
        raise ValueError("EEF position and rotation step limits must be positive")
    if args.require_grippers_open_on_start and not args.preserve_grippers_on_start:
        raise ValueError(
            "--require-grippers-open-on-start requires --preserve-grippers-on-start "
            "so inference cannot issue a startup gripper command"
        )
    dry_run = bool(args.dry_run)
    initialize_grippers_env = os.environ.get("INITIALIZE_GRIPPERS_BEFORE_INFERENCE")
    if initialize_grippers_env is None or not initialize_grippers_env.strip():
        initialize_grippers_before_inference = bool(
            config["grippers"].get("initialize_before_inference", False)
        )
    elif initialize_grippers_env.strip().lower() in {"1", "true", "yes", "on"}:
        initialize_grippers_before_inference = True
    elif initialize_grippers_env.strip().lower() in {"0", "false", "no", "off"}:
        initialize_grippers_before_inference = False
    else:
        raise ValueError(
            "INITIALIZE_GRIPPERS_BEFORE_INFERENCE must be true/false, "
            f"got {initialize_grippers_env!r}"
        )
    show_cameras = bool(args.show_cameras or rollout.get("show_cameras", False))
    manual_gripper_control = (
        bool(rollout.get("manual_gripper_control", True))
        if args.manual_gripper_control is None
        else bool(args.manual_gripper_control)
    )
    if manual_gripper_control and not show_cameras:
        raise RuntimeError("manual gripper control requires SHOW_CAMERAS=true so the OpenCV window receives l/r keys")
    dagger_config: DaggerTakeoverConfig | None = None
    if args.dagger_vr:
        if not args.rtc:
            raise RuntimeError("DAgger VR takeover is supported only by the RTC streaming path")
        if manual_gripper_control:
            raise RuntimeError("DAgger VR requires model gripper control for per-side gripper ownership")
        dagger_config = DaggerTakeoverConfig(
            stale_sec=args.dagger_vr_stale_sec,
            release_grace_sec=args.dagger_release_grace_sec,
            translation_scale=args.dagger_translation_scale,
            rotation_scale=args.dagger_rotation_scale,
            pose_lowpass_alpha=args.dagger_pose_lowpass_alpha,
            gripper_close_threshold=args.dagger_gripper_close_threshold,
        )
        dagger_config.validate()
    agent_review_config: AgentReviewConfig | None = None
    if args.agent_review:
        if not args.rtc:
            raise RuntimeError("agent review is supported only by the RTC streaming path")
        if manual_gripper_control:
            raise RuntimeError("agent review requires model gripper control")
        agent_review_config = AgentReviewConfig(
            review_dir=args.agent_review_dir,
            publish_interval_sec=args.agent_review_interval_sec,
            decision_max_age_sec=args.agent_review_max_age_sec,
            max_delta_m=args.agent_review_max_delta_m,
            max_rotation_rad=args.agent_review_max_rotation_rad,
            max_speed_m_s=args.agent_review_max_speed_m_s,
            max_corrections_per_episode=args.agent_review_max_corrections,
            workspace=parse_workspace(args.agent_review_workspace),
        )
        agent_review_config.validate()
    gate_config: GateConfig | None = None
    if agent_review_config is not None and args.agent_review_mode == "gate":
        gate_config = GateConfig(
            proposal_len=args.agent_review_proposal_len,
            max_accept_steps=args.agent_review_max_accept_steps,
            default_accept_steps=args.agent_review_default_accept_steps,
            settle_sec=args.agent_review_settle_sec,
        )
        gate_config.validate()
    model_gripper_mask_value = float(rollout.get("model_gripper_input_mask_value", 0.0))
    run_dir = Path(args.run_dir).resolve() if args.run_dir else Path("runs") / datetime.now().strftime("%Y%m%d_%H%M%S_eef")
    run_dir.mkdir(parents=True, exist_ok=False)

    environment = os.environ.copy()
    sdk_python = Path(args.sdk_python).resolve()
    sdk_lib = sdk_python.parent.parent / "lib"
    sdk_libpython = sdk_lib / "libpython3.10.so.1.0"
    if not sdk_libpython.is_file():
        raise FileNotFoundError(f"TCB SDK requires {sdk_libpython}; set SDK_PYTHON to its Python-3.10 environment")
    environment["LD_LIBRARY_PATH"] = str(sdk_lib) + os.pathsep + environment.get("LD_LIBRARY_PATH", "")
    curobo_python = Path(args.curobo_python or curobo_config["python"]).resolve()
    curobo_root = Path(curobo_config["root"]).resolve()
    if not curobo_python.is_file() or not curobo_root.is_dir():
        raise RuntimeError("cuRobo Python/root is unavailable")
    curobo_environment = os.environ.copy()
    # ~/.local numpy 1.26 would shadow the curobo env's numpy 2.x and break scipy.
    curobo_environment["PYTHONNOUSERSITE"] = "1"
    project_src = str(Path(__file__).resolve().parents[1])
    curobo_environment["PYTHONPATH"] = os.pathsep.join([str(curobo_root), project_src, curobo_environment.get("PYTHONPATH", "")])
    worker = JsonWorker([str(sdk_python), "-u", str(Path(__file__).with_name("sdk_worker.py")), "--config", str(config_path)], environment)
    curobo_command = [str(curobo_python), "-u", str(Path(__file__).with_name("curobo_collision_worker.py")), "--config", str(config_path)]
    if args.disable_self_collision:
        curobo_command.append("--disable-self-collision")
    if args.vr_style_ik:
        curobo_command.extend(("--vr-style", "--control-hz", str(control_hz)))
    curobo_worker = JsonWorker(curobo_command, curobo_environment)
    if args.camera_backend == "ros_topic":
        from tcb705_dual_sdk_infer.ros_camera import RosTopicRig

        ros_cfg = dict(config.get("camera_ros", {}))
        if not ros_cfg:
            raise RuntimeError("camera_backend=ros_topic requires config.camera_ros")
        launch_file = Path(str(ros_cfg.get("launch_file", "launch/tcb705_three_realsense.launch.py"))).expanduser()
        if not launch_file.is_absolute():
            launch_file = Path(__file__).resolve().parents[2] / launch_file
        ros_cfg["launch_file"] = str(launch_file)
        rig = RosTopicRig(
            config["cameras"],
            int(config["policy"]["image_size"]),
            ros_cfg,
            dict(config.get("recording_topics", {})),
            dict(config.get("recording_gate", {})),
            dict(config.get("return_home", {})),
            max_camera_age_sec=float(rollout.get("max_camera_age_sec", 1.0)),
            start_retries=int(rollout.get("camera_open_retries", 3)),
            reopen_delay_sec=float(rollout.get("camera_reopen_delay_sec", 3.0)),
            image_resize_mode=args.image_resize_mode,
        )
    else:
        rig = RealSenseRig(config["cameras"], int(config["policy"]["image_size"]), **{
            "start_timeout_sec": float(rollout.get("camera_start_timeout_sec", 10.0)),
            "start_retries": int(rollout.get("camera_start_retries", 3)),
            "open_retries": int(rollout.get("camera_open_retries", 3)),
            "reopen_delay_sec": float(rollout.get("camera_reopen_delay_sec", 3.0)),
            "image_resize_mode": args.image_resize_mode,
        })
    monitor = CameraMonitor(config["cameras"], show_cameras)
    record_episode_video = bool(args.record_episode_video)
    record_video_camera_key = args.record_episode_video_camera
    if record_episode_video and not record_video_camera_key:
        global_cameras = [c for c in config["cameras"] if str(c.get("role")) == "global"]
        if not global_cameras:
            raise RuntimeError(
                "--record-episode-video-camera was not given and no camera with "
                "role='global' exists in config; pass --record-episode-video-camera explicitly"
            )
        record_video_camera_key = str(global_cameras[0]["feature_key"])
    # Frames are only appended here on the hot loop; the actual (comparatively
    # expensive) video encoding happens once, after the run loop exits, in the
    # `finally` cleanup below -- see --record-episode-video help text.
    episode_video_frames: list[np.ndarray] = []
    rl_recorder = None
    if args.rl_record_dir:
        from tcb705_dual_sdk_infer.rl_transition_recorder import RLTransitionRecorder

        rl_recorder = RLTransitionRecorder(
            args.rl_record_dir, task=config["policy"]["task"], extra_meta={"policy_version": args.rl_policy_version}
        )
        print(f"[rl-record] recording RL transitions to {args.rl_record_dir}", flush=True)

    def _rl_finish_episode(reason: str) -> None:
        # Never let RL bookkeeping disturb robot control.
        if rl_recorder is None:
            return
        try:
            # Default to "failure" (not "unlabeled") when the operator closes an episode without
            # pressing a label key: workflow is "press 1 on success, press nothing (just n) otherwise",
            # so every un-pressed episode still counts as a real (non-intervened) failure instead of
            # being silently dropped as unlabeled/ignored-by-training.
            outcome = "failure"
            for name, label in (("SUCCESS", "success"), ("FAILURE", "failure"), ("TIMEOUT", "timeout")):
                sentinel = Path(args.rl_record_dir) / name
                if sentinel.exists():
                    outcome = label
                    sentinel.unlink()
            steps = len(rl_recorder)
            path = rl_recorder.end_episode(outcome)
            print(f"[rl-record] episode closed ({reason}): {steps} steps, outcome={outcome}, file={path}", flush=True)
        except Exception as exc:  # noqa: BLE001
            print(f"WARNING: [rl-record] failed to close episode: {exc}", flush=True)
    policy = PolicyClient(config["policy"]["zmq_address"])
    dagger_takeover: DaggerTakeover | None = None
    agent_review: AgentReview | None = None  # async mode only
    agent_gate: AgentGate | None = None  # pause-and-review mode only
    ros_state_publisher: Any | None = None
    return_home_requested = threading.Event()
    return_home_request_lock = threading.Lock()
    try:
        if dagger_config is not None:
            dagger_takeover = DaggerTakeover(
                VrUdpListener(args.dagger_vr_host, args.dagger_vr_port),
                dagger_config,
            )
            print(
                "DAgger VR listener ready: "
                f"udp={args.dagger_vr_host}:{args.dagger_vr_port}, "
                f"stale={args.dagger_vr_stale_sec:g}s, "
                f"release_grace={args.dagger_release_grace_sec:g}s",
                flush=True,
            )
        if agent_review_config is not None and gate_config is not None:
            agent_gate = AgentGate(agent_review_config, gate_config)
            print(
                f"Agent GATE ready (pause-and-review): dir={agent_review_config.review_dir}, "
                f"proposal_len={gate_config.proposal_len}, accept<= {gate_config.max_accept_steps} steps, "
                f"max_delta={agent_review_config.max_delta_m:g}m. Arms HOLD until each proposal is reviewed "
                f"(touch {agent_review_config.review_dir}/ABORT to FREEZE)",
                flush=True,
            )
        elif agent_review_config is not None:
            agent_review = AgentReview(agent_review_config)
            print(
                f"Agent review ready: dir={agent_review_config.review_dir}, "
                f"interval={agent_review_config.publish_interval_sec:g}s, "
                f"max_delta={agent_review_config.max_delta_m:g}m, "
                f"max_age={agent_review_config.decision_max_age_sec:g}s "
                f"(touch {agent_review_config.review_dir}/ABORT to release agent control)",
                flush=True,
            )
        status = curobo_worker.call("init")
        print(f"cuRobo EEF FK/IK gate ready: {status['scope']}", flush=True)
        init = worker.call("init")
        joint_state = np.asarray(init["state"], dtype=np.float32)
        eef_state = _eef_state_from_joint_state(curobo_worker, joint_state)
        if args.require_grippers_open_on_start:
            startup_openings = _check_startup_grippers_open(
                joint_state,
                args.gripper_open_min_normalized,
            )
            print(
                "startup gripper-open check passed (read only; no command sent): "
                f"left={startup_openings['left']:.3f}, right={startup_openings['right']:.3f}, "
                f"minimum={args.gripper_open_min_normalized:.3f}",
                flush=True,
            )
        rig.start()
        if not dry_run and args.preserve_grippers_on_start:
            # A grasp may already be established before policy rollout.  Retain the
            # measured gripper openings and issue no startup gripper command.
            print(
                f"preserving current grippers before inference: "
                f"left={joint_state[7]:.2f}, right={joint_state[15]:.2f}",
                flush=True,
            )
        elif not dry_run and initialize_grippers_before_inference:
            print("initializing grippers before EEF inference: open -> close -> open", flush=True)
            initialized = worker.call("initialize_grippers")
            joint_state = np.asarray(initialized["state"], dtype=np.float32)
            eef_state = _eef_state_from_joint_state(curobo_worker, joint_state)
            print(
                "gripper initialization complete; final state is open: "
                f"left={joint_state[7]:.3f}, right={joint_state[15]:.3f}",
                flush=True,
            )
        elif not dry_run and not manual_gripper_control:
            # Model-controlled grippers: ensure they start physically open so the
            # first action's gripper command has a clean reference state.
            print("opening grippers before inference (model control, no full init sequence)", flush=True)
            worker.call("set_manual_grippers", targets={"left": 1.0, "right": 1.0})
            time.sleep(0.3)
            joint_state = np.asarray(worker.call("state")["state"], dtype=np.float32)
            eef_state = _eef_state_from_joint_state(curobo_worker, joint_state)
            print(f"grippers opened: left={joint_state[7]:.2f}, right={joint_state[15]:.2f}", flush=True)
        elif not dry_run and manual_gripper_control:
            # Keyboard control: open grippers so the user starts from a known open state.
            worker.call("set_manual_grippers", targets={"left": 1.0, "right": 1.0})
            time.sleep(0.3)
            joint_state = np.asarray(worker.call("state")["state"], dtype=np.float32)
            eef_state = _eef_state_from_joint_state(curobo_worker, joint_state)
        manual_grippers = ManualGripperControl(eef_state, model_gripper_mask_value, manual_gripper_control)
        local_motion = LocalMotionController(
            joint_state,
            LocalMotionConfig(
                lowpass_alpha=args.local_motion_lowpass_alpha,
                spline_horizon_samples=args.local_motion_spline_horizon_samples,
                require_curobo=True,
            ),
        )
        if args.camera_backend == "ros_topic":
            from tcb705_dual_sdk_infer.ros_camera import RosRobotStatePublisher

            state_publish_hz = float(config.get("recording_topics", {}).get("state_publish_hz", 90.0))
            ros_state_publisher = RosRobotStatePublisher(rig, state_publish_hz)
            ros_state_publisher.update(joint_state, eef_state)
            ros_state_publisher.start()
            print(
                f"legacy DAgger state topics ready: cached actual SDK/FK feedback @ {state_publish_hz:g} Hz",
                flush=True,
            )
        close_hold_enabled = bool(args.enable_close_hold) and not manual_gripper_control
        close_hold_sides: list[str] = ["left", "right"] if args.close_hold_sides == "both" else [args.close_hold_sides]
        was_closing: dict[str, bool] = {side: False for side in close_hold_sides}
        hold_events: list[dict[str, Any]] = []
        rtc_enabled = bool(args.rtc)
        rtc_fps = float(args.rtc_fps)
        rtc_batch = int(args.rtc_batch) if args.rtc_batch > 0 else execution_batch_size
        if args.rtc_stride < 1:
            raise ValueError("--rtc-stride must be >= 1")
        if rtc_enabled and args.rtc_stride > 1:
            rtc_batch = int(args.rtc_stride)
        if rtc_enabled and rtc_fps <= 0:
            raise ValueError("--rtc-fps must be positive")
        if rtc_enabled and rtc_batch <= 0:
            raise ValueError("--rtc-batch (or --eef-execution-batch) must be positive")
        if rtc_enabled and control_hz < rtc_fps:
            raise ValueError("RTC streaming requires control_hz >= rtc_fps")
        if rtc_enabled and not 0.0 < args.stream_target_alpha <= 1.0:
            raise ValueError("--stream-target-alpha must be in (0, 1]")
        if rtc_enabled and args.stream_prefill_actions <= 0:
            raise ValueError("--stream-prefill-actions must be positive")
        if rtc_enabled and args.stream_max_catchup_periods <= 0:
            raise ValueError("--stream-max-catchup-periods must be positive")
        if rtc_enabled and args.rtc_executable_blend_steps < 0:
            raise ValueError("--rtc-executable-blend-steps must be non-negative")
        if rtc_enabled and args.rtc_state_feedback_hz < 0:
            raise ValueError("--rtc-state-feedback-hz must be non-negative")
        if rtc_enabled and args.rtc_official_semantics and rtc_batch != 1 and args.rtc_stride <= 1:
            raise ValueError("official RTC semantics requires --rtc-batch=1")
        run_config = {
            "mode": "eef_quaternion", "dry_run": dry_run, "steps": steps, "control_hz": control_hz,
            "execution_horizon": horizon, "max_joint_step_deg": max_joint_step,
            "eef_execution_batch": execution_batch_size,
            "self_collision_enabled": not args.disable_self_collision,
            "vr_style_ik": bool(args.vr_style_ik),
            "ik_candidate_guard": {
                "joint_limits_deg": config["robot"]["joint_limits_deg"],
                "soft_margin_deg": float(curobo_config.get("joint_limit_soft_margin_deg", 3.0)),
                "max_candidate_step_deg": float(curobo_config.get("max_ik_candidate_step_deg", 20.0)),
                "pose_projection": curobo_config.get("joint_limit_pose_projection", {}),
                "rtc_rejection_behavior": "stream_previous_safe_target_for_one_model_tick",
            },
            "max_eef_position_step_m": args.max_eef_position_step_m,
            "max_eef_rotation_step_rad": args.max_eef_rotation_step_rad,
            "manual_gripper_control": manual_grippers.manual_control,
            "preserve_grippers_on_start": bool(args.preserve_grippers_on_start),
            "require_grippers_open_on_start": bool(args.require_grippers_open_on_start),
            "gripper_open_min_normalized": args.gripper_open_min_normalized,
            "initialize_grippers_before_inference": initialize_grippers_before_inference,
            "image_preprocessing": {
                "camera_backend": args.camera_backend,
                "resize_mode": args.image_resize_mode,
                "image_size": int(config["policy"]["image_size"]),
                "crop_before_resize": True,
                "expected_training_geometry": "aspect_preserving_resize_then_black_pad",
            },
            "legacy_dagger_ros": ({
                "recording_gate": config.get("recording_gate", {}),
                "recording_topics": config.get("recording_topics", {}),
                "return_home": config.get("return_home", {}),
            } if args.camera_backend == "ros_topic" else None),
            "local_motion": {
                "enabled": True,
                "order": ["causal_lowpass", "cubic_hermite", "exact_point_curobo", "sdk"],
                "lowpass_alpha": args.local_motion_lowpass_alpha,
                "spline_horizon_samples": args.local_motion_spline_horizon_samples,
                "exact_output_curobo_required": True,
            },
            "manual_grippers": (
                {"left_key": "l", "right_key": "r", "initial_openings": manual_grippers.openings}
                if manual_grippers.manual_control else None
            ),
            "model_gripper_input_mask_value": (
                manual_grippers.model_state_mask_value if manual_grippers.manual_control else None
            ),
            "close_hold": {
                "enabled": close_hold_enabled,
                "sides": close_hold_sides,
                "trigger_normalized": args.close_trigger_normalized,
                "complete_raw": args.close_complete_raw,
                "min_hold_sec": args.close_min_hold_sec,
                "timeout_sec": args.close_timeout_sec,
                "gate_position_m": args.close_gate_position_m,
            } if close_hold_enabled else None,
            "rtc": {
                "enabled": rtc_enabled,
                "policy_chunk_log": str(run_dir / "policy_chunks.jsonl"),
                "fps": rtc_fps,
                "batch": rtc_batch,
                "policy_mode": args.stream_policy_mode,
                "official_semantics": bool(args.rtc_official_semantics),
                "process_isolated_action_frontend": os.environ.get(
                    "RTC_PROCESS_FRONTEND", "false"
                ).lower() in {"true", "1"},
                "executable_blend_steps": args.rtc_executable_blend_steps,
                "state_feedback_hz": args.rtc_state_feedback_hz,
                "trajectory_mode": args.stream_trajectory_mode,
                "target_alpha": args.stream_target_alpha,
                "prefill_actions": args.stream_prefill_actions,
                "max_catchup_periods": args.stream_max_catchup_periods,
                "async_gripper": bool(args.stream_async_gripper),
                "limits": {
                    "max_velocity_deg_s": args.stream_max_velocity_deg_s,
                    "max_acceleration_deg_s2": args.stream_max_acceleration_deg_s2,
                    "max_jerk_deg_s3": args.stream_max_jerk_deg_s3,
                    "response_hz": args.stream_response_hz,
                },
            } if rtc_enabled else None,
            "dagger_vr": ({
                "enabled": True,
                "udp_host": args.dagger_vr_host,
                "udp_port": args.dagger_vr_port,
                "stale_sec": args.dagger_vr_stale_sec,
                "release_grace_sec": args.dagger_release_grace_sec,
                "translation_scale": args.dagger_translation_scale,
                "rotation_scale": args.dagger_rotation_scale,
                "pose_lowpass_alpha": args.dagger_pose_lowpass_alpha,
                "gripper_close_threshold": args.dagger_gripper_close_threshold,
                "queue_transition": "discard_pending_and_rebase_last_dequeued",
                "command_path": "merged_eef->curobo->joint_limits->resampler->local_motion->sdk",
            } if dagger_takeover is not None else None),
        }
        (run_dir / "run_config.json").write_text(json.dumps(run_config, indent=2) + "\n", encoding="utf-8")
        print(
            f"EEF direct bridge ready: dry_run={dry_run}, steps={steps}, horizon={horizon}, "
            f"eef_execution_batch={execution_batch_size}, self_collision_enabled={not args.disable_self_collision}, "
            f"vr_style_ik={args.vr_style_ik}, manual_gripper_control={manual_grippers.manual_control}, "
            f"close_hold={close_hold_enabled}, rtc={rtc_enabled}, rtc_fps={rtc_fps}, rtc_batch={rtc_batch}, "
            f"dagger_vr={dagger_takeover is not None}, "
            f"stream_policy={args.stream_policy_mode}, trajectory={args.stream_trajectory_mode}, "
            f"image_resize={args.image_resize_mode}, "
            f"local_motion=(lowpass alpha={args.local_motion_lowpass_alpha}, "
            f"cubic horizon={args.local_motion_spline_horizon_samples}, exact-point CuRobo)",
            flush=True,
        )
        with (run_dir / "rollout.jsonl").open("w", encoding="utf-8") as log:
            executed_steps = 0
            chunk_index = 0
            if rtc_enabled:
                # ── RTC streaming pipeline ─────────────────────────────────
                # SDK sends servoJ continuously at control_hz from a background
                # thread while the main thread polls RTC, computes IK, and
                # enqueues actions.  This overlaps IK latency with execution so
                # the arm never stops receiving servoJ commands.
                poll_clock = BoundedCatchupClock(
                    rtc_fps,
                    time.monotonic(),
                    max_catchup_periods=args.stream_max_catchup_periods,
                )
                skipped_ticks = 0

                # Chained state tracking: each action's IK seeds the next.
                planned_joint = joint_state.copy()
                planned_eef = eef_state.copy()

                # Fixed-rate causal resampling.  For 100 Hz execution and a
                # 30 Hz model this emits exactly 3, 3, 4 points per three model
                # actions.  Queue depth never changes trajectory duration.
                resampler = CausalJointResampler(
                    joint_state,
                    output_hz=control_hz,
                    input_hz=rtc_fps,
                    mode=args.stream_trajectory_mode,
                    target_alpha=args.stream_target_alpha,
                    limits=ResamplerLimits(
                        max_velocity_deg_s=args.stream_max_velocity_deg_s,
                        max_acceleration_deg_s2=args.stream_max_acceleration_deg_s2,
                        max_jerk_deg_s3=args.stream_max_jerk_deg_s3,
                        response_hz=args.stream_response_hz,
                    ),
                )
                pending_stream_points: list[list[float]] = []
                prefill_model_actions = 0
                streaming_qsize_last = 0
                poll_clock_resyncs = 0
                last_state_sync_mono = float("-inf")
                last_feedback_sample_count = -1

                # Start streaming on the SDK worker.
                execute_request: dict[str, Any] = {
                    "control_hz": control_hz,
                    "dry_run": dry_run,
                    "async_gripper": bool(args.stream_async_gripper),
                    "state_feedback_hz": (
                        args.rtc_state_feedback_hz
                        if args.rtc_official_semantics
                        else 0.0
                    ),
                    "require_local_motion_interface": True,
                }
                if manual_grippers.manual_control:
                    execute_request["cached_gripper_openings"] = dict(manual_grippers.openings)
                streaming_active = False
                print(
                    f"smooth stream preparing: output={control_hz:.0f} Hz, "
                    f"model={rtc_fps:.0f} Hz, batch={rtc_batch}, "
                    f"prefill={args.stream_prefill_actions}, policy={args.stream_policy_mode}, "
                    f"trajectory={args.stream_trajectory_mode}",
                    flush=True,
                )

                # Helper to stop streaming (for close-hold transitions).
                def _stop_streaming() -> np.ndarray:
                    nonlocal streaming_active
                    if not streaming_active:
                        return joint_state
                    stop_result = worker.call("stop_streaming")
                    streaming_active = False
                    return np.asarray(stop_result["state"], dtype=np.float32)

                # Helper to (re)start streaming.
                def _start_streaming() -> None:
                    nonlocal streaming_active, streaming_qsize_last
                    if streaming_active:
                        return
                    worker.call("start_streaming", **execute_request)
                    streaming_active = True
                    if pending_stream_points:
                        enqueue_report = worker.call(
                            "enqueue_streaming_actions",
                            actions=pending_stream_points,
                            local_motion_checked=True,
                        )
                        streaming_qsize_last = int(enqueue_report["queue_size"])
                        pending_stream_points.clear()
                    # IK/CUDA warm-up may take more than one second before the
                    # first prefill is ready.  Start model time from actual SDK
                    # execution time instead of burst-polling all missed ticks.
                    poll_clock.reset(time.monotonic())
                    print(
                        f"smooth stream started at {control_hz:.0f} Hz with "
                        f"queue={streaming_qsize_last}",
                        flush=True,
                    )

                recording_gate_required = bool(
                    args.camera_backend == "ros_topic"
                    and getattr(rig, "capture_gate_required", False)
                )
                last_recording_active = (
                    bool(rig.recording_active()) if recording_gate_required else True
                )
                home_complete_hold = False
                # Operator pause/start/reset (keyboard, same cv2 window as the l/L/r/R gripper keys and
                # ESC/q quit). p=pause (stop sending motion, hold in place), s=start/resume,
                # n=manual reset (same RTC reset the policy gets at a normal episode boundary). A reset
                # always leaves the bridge paused - the operator must press s to resume inference, so a
                # reset is never silently followed by unattended motion.
                bridge_running = True

                def _reset_episode_chain(reason: str) -> None:
                    """Stop motion and remove all targets belonging to another episode."""
                    nonlocal joint_state, eef_state, planned_joint, planned_eef
                    nonlocal prefill_model_actions, streaming_qsize_last
                    if streaming_active:
                        joint_state = _stop_streaming()
                    else:
                        joint_state = np.asarray(worker.call("state")["state"], dtype=np.float32)
                    eef_state = _eef_state_from_joint_state(curobo_worker, joint_state)
                    planned_joint = joint_state.copy()
                    planned_eef = eef_state.copy()
                    resampler.reset(joint_state)
                    local_motion.reset(joint_state)
                    pending_stream_points.clear()
                    prefill_model_actions = 0
                    streaming_qsize_last = 0
                    poll_clock.reset(time.monotonic())
                    reset_report = policy.rtc_reset()
                    if dagger_takeover is not None:
                        dagger_takeover.reset()
                    if agent_review is not None:
                        agent_review.reset()
                    if agent_gate is not None:
                        agent_gate.reset()
                    if ros_state_publisher is not None:
                        ros_state_publisher.update(joint_state, eef_state)
                    print(
                        f"[recording] {reason}; RTC queue reset drained={reset_report.get('drained', 0)}; "
                        "SDK stream is stopped",
                        flush=True,
                    )

                def _request_return_home() -> tuple[bool, str]:
                    if dry_run:
                        return False, "RTC bridge is dry_run; refusing physical return-home"
                    if recording_gate_required and not rig.recording_active():
                        return False, "recording gate is closed"
                    with return_home_request_lock:
                        if return_home_requested.is_set():
                            return False, "return-home is already pending or running"
                        return_home_requested.set()
                    rig.publish_return_home_status("running")
                    return True, "return-home accepted; RTC/VR will pause and status will report completion"

                def _load_home_pose(path_value: str) -> np.ndarray:
                    payload = json.loads(Path(path_value).read_text(encoding="utf-8"))
                    values = np.asarray(payload.get("positions_rad"), dtype=np.float64)
                    if values.shape != (7,) or not np.all(np.isfinite(values)):
                        raise ValueError(f"invalid return-home pose: {path_value}")
                    return values

                def _execute_return_home() -> bool:
                    """Run the old recorder's return-home service through this sole SDK writer."""
                    nonlocal joint_state, eef_state, planned_joint, planned_eef
                    nonlocal prefill_model_actions, streaming_qsize_last
                    home_cfg = dict(config.get("return_home", {}))
                    try:
                        _reset_episode_chain("return-home requested")
                        left_goal = _load_home_pose(str(home_cfg["left_pose_file"]))
                        right_goal = _load_home_pose(str(home_cfg["right_pose_file"]))
                        limits = np.asarray(config["robot"]["joint_limits_deg"], dtype=np.float64)
                        for side, goal in (("left", left_goal), ("right", right_goal)):
                            goal_deg = np.degrees(goal)
                            if np.any(goal_deg < limits[:, 0]) or np.any(goal_deg > limits[:, 1]):
                                raise RuntimeError(f"{side} return-home goal exceeds joint limits")
                        duration_sec = max(0.1, float(home_cfg.get("duration_sec", 15.0)))
                        home_hz = max(1.0, float(home_cfg.get("hz", 50.0)))
                        max_step_deg = max(0.001, float(home_cfg.get("max_step_deg", 1.0)))
                        tolerance_deg = max(0.01, float(home_cfg.get("completion_tolerance_deg", 2.0)))
                        current_left = joint_state[:7].astype(np.float64)
                        current_right = joint_state[8:15].astype(np.float64)
                        max_delta_deg = max(
                            float(np.max(np.abs(np.degrees(left_goal - current_left)))),
                            float(np.max(np.abs(np.degrees(right_goal - current_right)))),
                        )
                        steps_home = max(
                            1,
                            int(math.ceil(duration_sec * home_hz)),
                            int(math.ceil(max_delta_deg / max_step_deg)),
                        )
                        opened = worker.call(
                            "set_manual_grippers", targets={"left": 1.0, "right": 1.0}
                        )
                        joint_state = np.asarray(opened["state"], dtype=np.float32)
                        eef_state = _eef_state_from_joint_state(curobo_worker, joint_state)
                        if ros_state_publisher is not None:
                            ros_state_publisher.update(joint_state, eef_state)
                        print(
                            f"[return-home] executing {steps_home} points @ {home_hz:g} Hz; "
                            "both grippers opened",
                            flush=True,
                        )
                        for index in range(1, steps_home + 1):
                            alpha = index / steps_home
                            left = current_left + alpha * (left_goal - current_left)
                            right = current_right + alpha * (right_goal - current_right)
                            target = np.asarray(
                                [*left.tolist(), 1.0, *right.tolist(), 1.0], dtype=np.float64
                            )
                            collision = _check_curobo_target(curobo_worker, target.tolist())
                            if not collision.get("allowed", False):
                                raise RuntimeError(
                                    f"return-home CuRobo rejected point {index}/{steps_home}: {collision}"
                                )
                            result = worker.call(
                                "execute_preplanned_chunk",
                                actions=[target.tolist()],
                                control_hz=home_hz,
                                dry_run=False,
                                local_motion_checked=True,
                                require_local_motion_interface=True,
                                cached_gripper_openings={"left": 1.0, "right": 1.0},
                            )
                            joint_state = np.asarray(result["state_after"], dtype=np.float32)
                            eef_state = _eef_state_from_joint_state(curobo_worker, joint_state)
                            if ros_state_publisher is not None:
                                ros_state_publisher.update(joint_state, eef_state)
                        left_error = float(np.max(np.abs(np.degrees(joint_state[:7] - left_goal))))
                        right_error = float(np.max(np.abs(np.degrees(joint_state[8:15] - right_goal))))
                        if max(left_error, right_error) > tolerance_deg:
                            raise RuntimeError(
                                f"return-home final error exceeds {tolerance_deg:g} deg: "
                                f"left={left_error:.3f}, right={right_error:.3f}"
                            )
                        planned_joint = joint_state.copy()
                        planned_eef = eef_state.copy()
                        resampler.reset(joint_state)
                        local_motion.reset(joint_state)
                        pending_stream_points.clear()
                        prefill_model_actions = 0
                        streaming_qsize_last = 0
                        rig.publish_return_home_status("succeeded")
                        print(
                            f"[return-home] succeeded: left_error={left_error:.3f}deg, "
                            f"right_error={right_error:.3f}deg",
                            flush=True,
                        )
                        return True
                    except Exception as exc:
                        rig.publish_return_home_status("failed")
                        print(f"[return-home] failed: {exc}", flush=True)
                        return False
                    finally:
                        return_home_requested.clear()

                if recording_gate_required:
                    rig.set_return_home_handler(_request_return_home)
                    policy.rtc_reset()
                    print(
                        f"legacy TL_record_dagger gate enabled: {rig.recording_gate_topic}; "
                        "RTC/VR motion remains stopped until capture_active=true",
                        flush=True,
                    )

                def _flush_and_rebase_dagger_transition(
                    transition: dict[str, Any],
                ) -> dict[str, Any]:
                    """Cut queued old-source points at a per-arm ownership edge."""
                    nonlocal planned_joint, planned_eef
                    nonlocal prefill_model_actions, streaming_qsize_last
                    clear_report: dict[str, Any]
                    rebase_action: np.ndarray | None = None
                    if streaming_active:
                        clear_report = worker.call("clear_streaming_actions")
                        if clear_report.get("last_action") is not None:
                            rebase_action = np.asarray(
                                clear_report["last_action"], dtype=np.float32
                            )
                    else:
                        clear_report = {
                            "drained": len(pending_stream_points),
                            "queue_size": 0,
                            "last_action": None,
                            "prefill": True,
                        }
                    pending_stream_points.clear()
                    prefill_model_actions = 0
                    streaming_qsize_last = 0
                    if rebase_action is None:
                        # Before the first SDK dequeue, measured startup state is
                        # the only command that has physically taken effect.
                        rebase_action = joint_state.astype(np.float32).copy()
                    planned_joint = rebase_action
                    planned_eef = _eef_state_from_joint_state(
                        curobo_worker, planned_joint
                    )
                    resampler.reset(planned_joint)
                    local_motion.reset(planned_joint)
                    report = {
                        "transitions": transition["transitions"],
                        "modes": transition["modes"],
                        "drained_stream_points": int(clear_report["drained"]),
                        "rebase_joint": planned_joint.astype(float).tolist(),
                    }
                    print(
                        "DAgger source transition: "
                        f"{transition['transitions']}; "
                        f"discarded={clear_report['drained']} queued points; "
                        "RTC/LocalMotion rebased",
                        flush=True,
                    )
                    return report

                try:
                    while executed_steps < steps:
                        # Camera + display once per RTC group. Official mode
                        # enforces a one-action group, so this runs every tick.
                        chunk_wall_started = time.monotonic()
                        camera_started = time.monotonic()
                        images = rig.frames()
                        camera_frames_sec = time.monotonic() - camera_started
                        if record_episode_video:
                            # Cheap in-memory append only -- no encoding here.
                            # See --record-episode-video help text.
                            episode_video_frames.append(images[record_video_camera_key].copy())
                        display_started = time.monotonic()
                        operator_key = monitor.show(images)
                        manual_grippers.process_key(operator_key, worker, dry_run)
                        camera_display_and_key_sec = time.monotonic() - display_started

                        if operator_key in (ord("p"), ord("P")):
                            if bridge_running:
                                bridge_running = False
                                _reset_episode_chain("operator pause (p)")
                                print("[operator] PAUSED - robot holds, no new motion is sent; press 's' to resume", flush=True)
                        elif operator_key in (ord("s"), ord("S")):
                            if not bridge_running:
                                bridge_running = True
                                _reset_episode_chain("operator resume (s)")
                                print("[operator] RESUMED", flush=True)
                        elif operator_key in (ord("1"), ord("0"), ord("t"), ord("T")):
                            # Label the episode CURRENTLY being recorded (touches the same SUCCESS/FAILURE/
                            # TIMEOUT sentinel files _rl_finish_episode() already reads; only meaningful with
                            # --rl-record-dir). Does not close the episode by itself - press n afterward.
                            if rl_recorder is None:
                                print("[operator] label ignored: RL recording is not enabled (no --rl-record-dir)", flush=True)
                            else:
                                name = {ord("1"): "SUCCESS", ord("0"): "FAILURE", ord("t"): "TIMEOUT", ord("T"): "TIMEOUT"}[operator_key]
                                for other in ("SUCCESS", "FAILURE", "TIMEOUT"):
                                    (Path(args.rl_record_dir) / other).unlink(missing_ok=True)
                                (Path(args.rl_record_dir) / name).touch()
                                print(f"[operator] episode labeled {name} (press 'n' to close it and go home)", flush=True)
                        elif operator_key in (ord("n"), ord("N")):
                            # Close out whatever was just labeled (1/0/t above; defaults to "failure" if
                            # nothing was pressed - "press 1 on success, nothing otherwise" workflow).
                            # _execute_return_home() already does the
                            # same reset _reset_episode_chain does, as its first step, then drives a real
                            # ~15s scripted motion back to the configured home pose (joint-limit checked,
                            # per-point CuRobo collision checked). That motion loop does not poll the
                            # keyboard, so once started it can only be stopped by a physical e-stop, not by a
                            # key press - mirror the same dry_run guard _request_return_home() uses, since
                            # _execute_return_home() itself does not.
                            _rl_finish_episode("operator manual reset (n)")
                            if dry_run:
                                print("[operator] reset refused: RTC bridge is --dry-run, refusing physical return-home motion", flush=True)
                            else:
                                print("[operator] manual reset: returning home (~15s scripted motion, NOT interruptible by keyboard mid-move - physical e-stop only)...", flush=True)
                                home_ok = _execute_return_home()
                                bridge_running = False
                                print(
                                    f"[operator] RESET+HOME {'succeeded' if home_ok else 'FAILED - robot may not be at home, check the error above'}"
                                    " - bridge is now PAUSED; press 's' to resume inference",
                                    flush=True,
                                )

                        if not bridge_running:
                            time.sleep(0.02)
                            continue

                        if recording_gate_required:
                            recording_active = bool(rig.recording_active())
                            if return_home_requested.is_set() and recording_active:
                                _execute_return_home()
                                # Match the old hybrid: success or failure both
                                # remain held until TL_record_dagger closes the
                                # current capture gate.
                                home_complete_hold = True
                                last_recording_active = recording_active
                                continue
                            if not recording_active:
                                if last_recording_active:
                                    _rl_finish_episode("capture gate closed")
                                    _reset_episode_chain("capture gate closed")
                                if home_complete_hold:
                                    home_complete_hold = False
                                last_recording_active = False
                                time.sleep(0.02)
                                continue
                            if home_complete_hold:
                                # TL_record_dagger keeps its gate open while it
                                # waits for return-home status and closes it only
                                # after capture_data.py returns.
                                last_recording_active = True
                                time.sleep(0.02)
                                continue
                            if not last_recording_active:
                                _reset_episode_chain("capture gate opened")
                                print("[recording] fresh RTC/VR control enabled for new episode", flush=True)
                            last_recording_active = True

                        # ── Refresh measured observation from hardware ───────
                        # Measured state is sent to the policy, but it must not
                        # replace the future command-chain state while points are
                        # queued.  That old reset was a direct chunk-boundary
                        # discontinuity whenever feedback lagged the command.
                        sync_started = time.monotonic()
                        stream_status: dict[str, Any] = {
                            "queue_size": len(pending_stream_points),
                            "prefill": not streaming_active,
                        }
                        if streaming_active:
                            stream_status = worker.call("streaming_status")
                            streaming_qsize_last = int(stream_status["queue_size"])
                        state_feedback_refreshed = False
                        if args.rtc_official_semantics:
                            feedback_state = stream_status.get("feedback_state")
                            feedback_sample_count = int(
                                stream_status.get("feedback_sample_count", 0)
                            )
                            if (
                                feedback_state is not None
                                and feedback_sample_count != last_feedback_sample_count
                            ):
                                joint_state = np.asarray(
                                    feedback_state, dtype=np.float32
                                )
                                eef_state = _eef_state_from_joint_state(
                                    curobo_worker, joint_state
                                )
                                last_feedback_sample_count = feedback_sample_count
                                state_feedback_refreshed = True
                        else:
                            feedback_period = (
                                0.0
                                if args.rtc_state_feedback_hz <= 0.0
                                else 1.0 / args.rtc_state_feedback_hz
                            )
                            state_feedback_refreshed = (
                                feedback_period <= 0.0
                                or sync_started - last_state_sync_mono >= feedback_period
                            )
                            if state_feedback_refreshed:
                                joint_state = np.asarray(
                                    worker.call("state")["state"], dtype=np.float32
                                )
                                eef_state = _eef_state_from_joint_state(
                                    curobo_worker, joint_state
                                )
                                last_state_sync_mono = time.monotonic()
                        state_sync_sec = time.monotonic() - sync_started
                        if ros_state_publisher is not None:
                            ros_state_publisher.update(joint_state, eef_state)
                        started = time.monotonic()
                        policy_started = time.monotonic()

                        # ── Poll + process actions one at a time ───────────
                        acc_actions: list[np.ndarray] = []
                        rl_points: list[tuple[np.ndarray, bool]] = []
                        rl_obs_state = (
                            manual_grippers.masked_policy_state(eef_state).copy() if rl_recorder is not None else None
                        )
                        qsize_last = 0
                        poll_count = 0
                        batch_joint_actions: list[list[float]] = []
                        batch_eef_actions: list[list[float]] = []
                        batch_stream_actions: list[list[float]] = []
                        ik_reports_chunk: list[dict[str, Any]] = []
                        point_timings: list[dict[str, Any]] = []
                        blocked = False

                        while len(acc_actions) < rtc_batch and (executed_steps + len(acc_actions)) < steps:
                            # Fixed-FPS polling
                            now = time.monotonic()
                            next_t, clock_resynced = poll_clock.next_deadline(
                                now, execution_active=streaming_active
                            )
                            if clock_resynced:
                                # Catch up short per-batch overhead from the
                                # prefilled queue, but never compress a long
                                # camera/IK stall into a large stale-action burst.
                                poll_clock_resyncs += 1
                            sleep_t = next_t - time.monotonic()
                            if sleep_t > 0:
                                time.sleep(sleep_t)
                            poll_count += 1
                            if agent_gate is not None and not agent_gate.wants_poll():
                                # Pause-and-review: freeze the RTC queue/prefix while the
                                # arms hold, wait for review, or execute a reviewed proposal.
                                single_action = None
                            else:
                                single_action, qsize_last = policy.rtc_poll(
                                    config["policy"]["task"],
                                    manual_grippers.masked_policy_state(eef_state),
                                    images,
                                )
                            policy_action_available = single_action is not None
                            gate_ctl: dict[str, Any] | None = None
                            if agent_gate is not None:
                                # Pause-and-review: the gate decides what runs this tick (hold,
                                # an accepted step of the REVIEWED proposal, or a correction). The
                                # live polled action is only collected into the next proposal.
                                single_action, gate_ctl = agent_gate.gate_step(
                                    single_action,
                                    planned_eef,
                                    images,
                                    eef_state,
                                    config["policy"]["task"],
                                )
                                if gate_ctl["rtc_reset"]:
                                    # Next polls = a fresh chunk from the current static view.
                                    policy.rtc_reset()
                            dagger_transition: dict[str, Any] | None = None
                            if dagger_takeover is not None:
                                mode_update = dagger_takeover.update_modes()
                                if mode_update["queue_flush_required"]:
                                    dagger_transition = _flush_and_rebase_dagger_transition(
                                        mode_update
                                    )
                            agent_transition: dict[str, Any] | None = None
                            if agent_review is not None:
                                # A human-owned side (DAgger VR) always wins over the agent.
                                agent_update = agent_review.update_modes(
                                    planned_eef,
                                    blocked_sides=tuple(
                                        mode_update["human_owned"] if dagger_takeover is not None else ()
                                    ),
                                )
                                if agent_update["queue_flush_required"]:
                                    agent_transition = _flush_and_rebase_dagger_transition(agent_update)
                            if single_action is None:
                                if (
                                    (dagger_takeover is not None and dagger_takeover.human_owned())
                                    or (agent_review is not None and agent_review.owned())
                                ):
                                    # Human/agent control must not depend on the CUDA
                                    # queue having a policy action available.
                                    single_action = planned_eef.astype(np.float64).copy()
                                else:
                                    skipped_ticks += 1
                                    if skipped_ticks <= 3 or skipped_ticks % 30 == 0:
                                        print(
                                            f"rtc tick={chunk_index} qsize={qsize_last} "
                                            f"action=None (skipped={skipped_ticks}), waiting for server",
                                            flush=True,
                                        )
                                    if acc_actions:
                                        break
                                    continue
                            skipped_ticks = 0

                            # ── Process one action ─────────────────────────
                            pt: dict[str, Any] = {"action_index": executed_steps + len(acc_actions)}
                            if gate_ctl is not None:
                                pt["agent_gate"] = gate_ctl
                            policy_action = single_action.astype(np.float64).copy()
                            if agent_review is not None:
                                if policy_action_available:
                                    agent_review.note_policy_action(policy_action)
                                # Replaces only the arms the agent owns; the VR merge below
                                # runs after this and therefore always wins on its own arm.
                                policy_action, agent_report = agent_review.merge(policy_action, planned_eef)
                                agent_report["transition"] = agent_transition
                                pt["agent"] = agent_report
                                agent_review.maybe_publish(
                                    images,
                                    eef_state,
                                    planned_eef,
                                    config["policy"]["task"],
                                )
                            raw_action = policy_action.tolist()
                            dagger_report: dict[str, Any] | None = None
                            if dagger_takeover is not None:
                                merged_action, dagger_report = dagger_takeover.merge(
                                    policy_action, planned_eef
                                )
                                raw_action = merged_action.tolist()
                                dagger_report["policy_action_available"] = policy_action_available
                                dagger_report["transition"] = dagger_transition
                                pt["dagger"] = dagger_report

                            # Gripper close gating (per-action)
                            if close_hold_enabled:
                                for side in close_hold_sides:
                                    if was_closing[side]:
                                        continue
                                    base = 0 if side == "left" else 8
                                    dx = float(raw_action[base + 0]) - float(planned_eef[base + 0])
                                    dy = float(raw_action[base + 1]) - float(planned_eef[base + 1])
                                    dz = float(raw_action[base + 2]) - float(planned_eef[base + 2])
                                    delta = float(np.sqrt(dx * dx + dy * dy + dz * dz))
                                    gripper_val = float(raw_action[base + 7])
                                    if delta > args.close_gate_position_m and gripper_val <= args.close_trigger_normalized:
                                        raw_action[base + 7] = 1.0
                                        print(
                                            f"gated {side} gripper close at rtc_chunk={chunk_index} "
                                            f"idx={len(acc_actions)}: "
                                            f"delta={delta:.4f}m > {args.close_gate_position_m}m, "
                                            f"gripper={gripper_val:.4f}",
                                            flush=True,
                                        )

                            # EEF step limit
                            limit_started = time.monotonic()
                            limited_action, eef_safety = _limit_eef_step(
                                raw_action, planned_eef,
                                float(args.max_eef_position_step_m),
                                float(args.max_eef_rotation_step_rad),
                            )
                            pt["eef_step_limit_sec"] = time.monotonic() - limit_started
                            if manual_grippers.manual_control:
                                limited_action[[7, 15]] = [
                                    manual_grippers.openings["left"],
                                    manual_grippers.openings["right"],
                                ]

                            # IK solve
                            ik_started = time.monotonic()
                            solution = curobo_worker.call(
                                "solve_eef",
                                left_joints_rad=planned_joint[:7].astype(float).tolist(),
                                right_joints_rad=planned_joint[8:15].astype(float).tolist(),
                                action=limited_action.astype(float).tolist(),
                            )
                            pt["ik_sec"] = time.monotonic() - ik_started
                            ik_report = {"eef_safety": eef_safety, "ik": solution, "timing_sec": pt}
                            ik_reports_chunk.append(ik_report)
                            if solution.get("resolved_eef_action") is not None:
                                limited_action = np.asarray(
                                    solution["resolved_eef_action"], dtype=np.float64
                                )

                            # Limit from the preceding planned target. Reading
                            # measured joints here would point the command back
                            # toward stale feedback while future points remain in
                            # the SDK queue. The CuRobo worker applies the same
                            # limits first; the bridge fallback is defense in depth
                            # so a mismatch can never terminate a live rollout.
                            safe_joint_np, joint_safety, hold_reason = _resolve_rtc_joint_target(
                                solution,
                                planned_joint,
                                manual_grippers,
                                max_joint_step,
                                config["robot"]["joint_limits_deg"],
                            )
                            if joint_safety is not None:
                                ik_report["joint_safety"] = joint_safety
                            safe_joint = safe_joint_np.tolist()

                            if hold_reason is None:
                                # Self-collision check
                                collision_started = time.monotonic()
                                collision = (
                                    _check_curobo_target(curobo_worker, safe_joint)
                                    if not args.disable_self_collision
                                    else {"allowed": True, "skipped": True, "reason": "self-collision disabled"}
                                )
                                pt["self_collision_check_sec"] = time.monotonic() - collision_started
                                ik_report["servo_target_collision"] = collision
                                if not collision["allowed"]:
                                    hold_reason = "servo_target_collision"

                            if hold_reason is not None:
                                # Consume exactly one model-time action while
                                # continuing the 100 Hz stream at the last safe
                                # target.  A rejected IK point is observable in
                                # the log but cannot starve the SDK queue or kill
                                # the whole inference process.
                                blocked = True
                                limited_action = planned_eef.astype(np.float64).copy()
                                pt.setdefault("self_collision_check_sec", 0.0)
                                ik_report["hold"] = {
                                    "active": True,
                                    "reason": hold_reason,
                                    "stream_model_tick": True,
                                }
                            # Generate fixed-duration 100 Hz targets.  The jerk
                            # mode bounds velocity, acceleration, and jerk; all
                            # modes preserve exact model-time duration.
                            stream_points = resampler.resample(safe_joint)
                            local_motion_started = time.monotonic()
                            local_plan = local_motion.plan_batch(
                                stream_points,
                                lambda point: _check_curobo_target(curobo_worker, point),
                            )
                            pt["local_motion_sec"] = time.monotonic() - local_motion_started
                            pt["local_motion"] = local_plan["telemetry"]
                            pt["local_motion_checks"] = local_plan["reports"]
                            if not local_plan["allowed"]:
                                # The upstream resampler already consumed this
                                # reference. Re-anchor it to the last committed
                                # LocalMotion command; the rejected batch is not
                                # exposed to the SDK queue.
                                resampler.reset(local_motion.output_action)
                                blocked = True
                                break
                            stream_points = local_plan["actions"]
                            batch_stream_actions.extend(stream_points)
                            pt["resampler"] = resampler.telemetry()
                            pt["streaming_enqueued"] = len(stream_points)
                            if streaming_active:
                                enqueue_report = worker.call(
                                    "enqueue_streaming_actions",
                                    actions=stream_points,
                                    local_motion_checked=True,
                                )
                                pt["streaming_qsize"] = enqueue_report["queue_size"]
                                streaming_qsize_last = int(enqueue_report["queue_size"])
                            else:
                                pending_stream_points.extend(stream_points)
                                prefill_model_actions += 1
                                pt["streaming_qsize"] = len(pending_stream_points)
                                streaming_qsize_last = len(pending_stream_points)
                                if (
                                    prefill_model_actions >= args.stream_prefill_actions
                                    or executed_steps + len(acc_actions) + 1 >= steps
                                ):
                                    _start_streaming()

                            # Chain state for next action
                            planned_joint = safe_joint_np.astype(np.float32)
                            planned_eef = _eef_state_from_joint_state(curobo_worker, planned_joint)

                            batch_joint_actions.append(safe_joint)
                            batch_eef_actions.append(limited_action.astype(float).tolist())
                            point_timings.append(pt)
                            acc_actions.append(single_action)
                            if rl_recorder is not None:
                                rl_points.append(
                                    (
                                        np.asarray(limited_action, dtype=np.float32).copy(),
                                        # Intervention flag: human VR OR agent override. Agent-corrected
                                        # steps are not on-policy, so they must not be recorded as such.
                                        bool(
                                            (dagger_takeover is not None and dagger_takeover.human_owned())
                                            or (agent_review is not None and agent_review.owned())
                                            or (gate_ctl is not None and bool(gate_ctl["owned"]))
                                        ),
                                    )
                                )

                        policy_predict_sec = time.monotonic() - policy_started
                        take = len(acc_actions)
                        executed_now = len(batch_joint_actions)

                        if not acc_actions:
                            # Camera tick with no actions produced.
                            record = {
                                "chunk_index": chunk_index, "requested_steps": 0, "executed_steps": 0,
                                "rtc_polls": poll_count, "rtc_qsize": qsize_last,
                                "blocked_by_curobo": blocked,
                                "elapsed_sec": time.monotonic() - started,
                                "timing_sec": {
                                    "camera_frames_sec": camera_frames_sec,
                                    "camera_display_and_key_sec": camera_display_and_key_sec,
                                    "policy_predict_sec": policy_predict_sec,
                                    "chunk_wall_sec": time.monotonic() - chunk_wall_started,
                                },
                            }
                            log.write(json.dumps(record) + "\n")
                            log.flush()
                            chunk_index += 1
                            if blocked:
                                time.sleep(
                                    max(0.0, float(curobo_config.get("retry_sec", 0.2)))
                                )
                            continue

                        # ── Close-hold detection ───────────────────────────
                        hold_result: dict[str, Any] | None = None
                        if close_hold_enabled and not blocked and batch_eef_actions:
                            first_executed = batch_eef_actions[0]
                            newly_closing = [
                                side for side in close_hold_sides
                                if float(first_executed[7 if side == "left" else 15]) <= args.close_trigger_normalized
                                and not was_closing[side]
                            ]
                            if newly_closing:
                                print(
                                    f"close hold triggered at rtc_chunk={chunk_index}: sides={newly_closing}, "
                                    f"left_gripper={first_executed[7]:.4f}, right_gripper={first_executed[15]:.4f}",
                                    flush=True,
                                )
                                # Stop streaming, execute close-hold, restart streaming.
                                joint_state = _stop_streaming()
                                hold_result = worker.call(
                                    "close_hold",
                                    close_sides=newly_closing,
                                    close_target_normalized=0.0,
                                    close_complete_raw=args.close_complete_raw,
                                    min_hold_sec=args.close_min_hold_sec,
                                    timeout_sec=args.close_timeout_sec,
                                    control_hz=control_hz,
                                    dry_run=dry_run,
                                )
                                print(
                                    f"close hold finished: outcome={hold_result['outcome']}, "
                                    f"elapsed={hold_result['elapsed_sec']:.2f}s, "
                                    f"commands_sent={hold_result['close_commands_sent']}, "
                                    f"openings_raw={hold_result['final_openings_raw']}",
                                    flush=True,
                                )
                                hold_events.append({
                                    "chunk_index": chunk_index,
                                    "trigger_sides": newly_closing,
                                    "first_executed_gripper": {"left": first_executed[7], "right": first_executed[15]},
                                    "result": hold_result,
                                })
                                # Re-sync state from hardware after hold.
                                joint_state = np.asarray(worker.call("state")["state"], dtype=np.float32)
                                eef_state = _eef_state_from_joint_state(curobo_worker, joint_state)
                                planned_joint = joint_state.copy()
                                planned_eef = eef_state.copy()
                                resampler.reset(joint_state)
                                local_motion.reset(joint_state)
                                pending_stream_points.clear()
                                prefill_model_actions = 0
                                streaming_qsize_last = 0
                                poll_clock.reset(time.monotonic())

                            for side in close_hold_sides:
                                was_closing[side] = bool(
                                    float(first_executed[7 if side == "left" else 15]) <= args.close_trigger_normalized
                                )

                        # ── Log ────────────────────────────────────────────
                        # Reconstruct raw_actions from accumulated numpy arrays
                        raw_actions = [a.astype(np.float64).tolist() for a in acc_actions]
                        record = {
                            "chunk_index": chunk_index, "requested_steps": take, "executed_steps": executed_now,
                            "rtc_polls": poll_count, "rtc_qsize": qsize_last,
                            "raw_first_eef_action": raw_actions[0] if raw_actions else None,
                            "raw_eef_actions": raw_actions,
                            "dagger_vr": (
                                {
                                    "enabled": True,
                                    "points": [
                                        point.get("dagger") for point in point_timings
                                    ],
                                }
                                if dagger_takeover is not None else None
                            ),
                            "safe_joint_actions": batch_joint_actions,
                            "safe_eef_actions": batch_eef_actions,
                            "stream_joint_actions_100hz": batch_stream_actions,
                            "ik_reports": ik_reports_chunk,
                            "state_after_joint": planned_joint.tolist(),
                            "state_after_eef": planned_eef.tolist(),
                            "manual_gripper_openings": dict(manual_grippers.openings) if manual_grippers.manual_control else None,
                            "model_gripper_input_mask_value": (
                                manual_grippers.model_state_mask_value if manual_grippers.manual_control else None
                            ),
                            "close_hold": hold_result,
                            "blocked_by_curobo": blocked,
                            "elapsed_sec": time.monotonic() - started,
                            "streaming": True,
                            "streaming_qsize": streaming_qsize_last,
                            "sdk_stream_status": stream_status,
                            "rate_ratio": round(control_hz / rtc_fps, 6),
                            "trajectory_mode": args.stream_trajectory_mode,
                            "poll_clock_resyncs": poll_clock_resyncs,
                            "timing_sec": {
                                "camera_frames_sec": camera_frames_sec,
                                "camera_display_and_key_sec": camera_display_and_key_sec,
                                "state_sync_sec": state_sync_sec,
                                "state_feedback_refreshed": state_feedback_refreshed,
                                "policy_predict_sec": policy_predict_sec,
                                "chunk_wall_sec": time.monotonic() - chunk_wall_started,
                                "points": point_timings,
                            },
                        }
                        log.write(json.dumps(record) + "\n")
                        log.flush()
                        executed_steps += executed_now
                        chunk_index += 1
                        if rl_recorder is not None:
                            try:
                                rl_images = {k.split(".")[-1]: v for k, v in images.items()}
                                for rl_action, rl_human in rl_points:
                                    rl_recorder.add(rl_images, rl_obs_state, rl_action, rl_human)
                            except Exception as exc:  # noqa: BLE001
                                print(f"WARNING: [rl-record] add failed: {exc}", flush=True)

                        # Timing summary - throttled so it does not drown out [operator]/[hot-reload]/warning
                        # lines on the same terminal. The full record above already went to the JSONL log
                        # every chunk regardless of this; nothing is lost by printing less often here.
                        def _mean_pt(key: str) -> float:
                            vals = [float(p[key]) for p in point_timings if key in p]
                            return float(np.mean(vals)) if vals else 0.0
                        if args.chunk_log_every <= 1 or chunk_index % args.chunk_log_every == 0:
                            print(
                                f"rtc_chunk={chunk_index} executed={executed_steps}/{steps} "
                                f"batch={take} polls={poll_count} qsize={qsize_last} "
                                f"blocked_by_curobo={blocked} elapsed={record['elapsed_sec']:.3f}s",
                                flush=True,
                            )
                            print(
                                f"timing rtc_chunk={chunk_index}: camera={camera_frames_sec:.3f}s "
                                f"display_key={camera_display_and_key_sec:.3f}s "
                                f"policy={policy_predict_sec:.3f}s "
                                f"per_point: eef_limit={_mean_pt('eef_step_limit_sec'):.4f}s "
                                f"ik={_mean_pt('ik_sec'):.4f}s "
                                f"collision={_mean_pt('self_collision_check_sec'):.4f}s",
                                flush=True,
                            )

                        # A blocked RTC point already emitted a full-duration
                        # hold trajectory. Sleeping here used to drain the SDK
                        # queue and turn one rejection into a visible pause.

                finally:
                    # Always stop streaming, even on error.
                    try:
                        stop_result = worker.call("stop_streaming")
                        joint_state = np.asarray(stop_result["state"], dtype=np.float32)
                        eef_state = _eef_state_from_joint_state(curobo_worker, joint_state)
                        print(
                            f"streaming stopped.  final joint_state[{len(joint_state)}] "
                            f"grippers L={joint_state[7]:.3f} R={joint_state[15]:.3f} "
                            f"timing={stop_result.get('timing', {})}",
                            flush=True,
                        )
                    except Exception:
                        pass
            else:
                # ── Chunk-based main loop (unchanged) ──────────────────────────
                while executed_steps < steps:
                    chunk_wall_started = time.monotonic()
                    camera_started = time.monotonic()
                    images = rig.frames()
                    camera_frames_sec = time.monotonic() - camera_started
                    if record_episode_video:
                        episode_video_frames.append(images[record_video_camera_key].copy())
                    display_started = time.monotonic()
                    manual_grippers.process_key(monitor.show(images), worker, dry_run)
                    camera_display_and_key_sec = time.monotonic() - display_started
                    started = time.monotonic()
                    policy_started = time.monotonic()
                    chunk = policy.predict(config["policy"]["task"], manual_grippers.masked_policy_state(eef_state), images)
                    policy_predict_sec = time.monotonic() - policy_started
                    take = min(horizon, steps - executed_steps, len(chunk))
                    if take <= 0:
                        raise RuntimeError(f"policy returned empty chunk: {chunk.shape}")
                    model_action_chunk = chunk.astype(np.float64).tolist()
                    raw_actions = model_action_chunk[:take]
                    # Gripper close gating: prevent gripper from closing before the arm arrives.
                    if close_hold_enabled:
                        for side in close_hold_sides:
                            if was_closing[side]:
                                continue
                            base = 0 if side == "left" else 8
                            dx = float(raw_actions[0][base + 0]) - float(eef_state[base + 0])
                            dy = float(raw_actions[0][base + 1]) - float(eef_state[base + 1])
                            dz = float(raw_actions[0][base + 2]) - float(eef_state[base + 2])
                            delta = float(np.sqrt(dx * dx + dy * dy + dz * dz))
                            gripper_val = float(raw_actions[0][base + 7])
                            if delta > args.close_gate_position_m and gripper_val <= args.close_trigger_normalized:
                                gated = 0
                                for action in raw_actions:
                                    action[base + 7] = 1.0
                                    gated += 1
                                print(
                                    f"gated {side} gripper close at chunk={chunk_index}: "
                                    f"delta={delta:.4f}m > {args.close_gate_position_m}m, "
                                    f"gripper={gripper_val:.4f}, gated {gated} actions",
                                    flush=True,
                                )
                    execute_started = time.monotonic()
                    result = _execute_eef_actions(
                        worker, curobo_worker, raw_actions, joint_state, eef_state, control_hz, max_joint_step,
                        float(args.max_eef_position_step_m), float(args.max_eef_rotation_step_rad), execution_batch_size,
                        not args.disable_self_collision, args.vr_style_ik, dry_run,
                        manual_grippers, monitor,
                        local_motion,
                    )
                    execute_eef_actions_sec = time.monotonic() - execute_started
                    joint_state = np.asarray(result["state_after_joint"], dtype=np.float32)
                    eef_state = np.asarray(result["state_after_eef"], dtype=np.float32)
                    executed_now = len(result["executed"])
                    blocked = bool(result["curobo_blocked"])

                    # Close-hold detection: freeze arms when policy commands a close transition.
                    hold_result: dict[str, Any] | None = None
                    if close_hold_enabled and not blocked and result["executed_eef_actions"]:
                        first_executed = result["executed_eef_actions"][0]
                        newly_closing = [
                            side for side in close_hold_sides
                            if float(first_executed[7 if side == "left" else 15]) <= args.close_trigger_normalized
                            and not was_closing[side]
                        ]
                        if newly_closing:
                            print(
                                f"close hold triggered at chunk={chunk_index}: sides={newly_closing}, "
                                f"left_gripper={first_executed[7]:.4f}, right_gripper={first_executed[15]:.4f}",
                                flush=True,
                            )
                            hold_result = worker.call(
                                "close_hold",
                                close_sides=newly_closing,
                                close_target_normalized=0.0,
                                close_complete_raw=args.close_complete_raw,
                                min_hold_sec=args.close_min_hold_sec,
                                timeout_sec=args.close_timeout_sec,
                                control_hz=control_hz,
                                dry_run=dry_run,
                            )
                            print(
                                f"close hold finished: outcome={hold_result['outcome']}, "
                                f"elapsed={hold_result['elapsed_sec']:.2f}s, "
                                f"commands_sent={hold_result['close_commands_sent']}, "
                                f"openings_raw={hold_result['final_openings_raw']}",
                                flush=True,
                            )
                            hold_events.append({
                                "chunk_index": chunk_index,
                                "trigger_sides": newly_closing,
                                "first_executed_gripper": {"left": first_executed[7], "right": first_executed[15]},
                                "result": hold_result,
                            })
                            # Read updated state after hold (servoJ during hold may have shifted joints slightly).
                            joint_state = np.asarray(worker.call("state")["state"], dtype=np.float32)
                            eef_state = _eef_state_from_joint_state(curobo_worker, joint_state)
                            local_motion.reset(joint_state)

                        # Update was_closing from the first executed action of this chunk.
                        for side in close_hold_sides:
                            was_closing[side] = bool(
                                float(first_executed[7 if side == "left" else 15]) <= args.close_trigger_normalized
                            )

                    record = {
                        "chunk_index": chunk_index, "requested_steps": take, "executed_steps": executed_now,
                        "raw_first_eef_action": raw_actions[0], "raw_eef_actions": raw_actions,
                        "model_action_chunk": model_action_chunk,
                        "safe_joint_actions": result["executed"],
                        "safe_eef_actions": result["executed_eef_actions"], "ik_reports": result["ik_reports"],
                        "state_after_joint": joint_state.tolist(), "state_after_eef": eef_state.tolist(),
                        "manual_gripper_openings": dict(manual_grippers.openings) if manual_grippers.manual_control else None,
                        "model_gripper_input_mask_value": (
                            manual_grippers.model_state_mask_value if manual_grippers.manual_control else None
                        ),
                        "close_hold": hold_result,
                        "blocked_by_curobo": blocked, "elapsed_sec": time.monotonic() - started,
                        "timing_sec": {
                            "camera_frames_sec": camera_frames_sec,
                            "camera_display_and_key_sec": camera_display_and_key_sec,
                            "policy_predict_sec": policy_predict_sec,
                            "execute_eef_actions_sec": execute_eef_actions_sec,
                            "policy_to_chunk_complete_sec": time.monotonic() - started,
                            "chunk_wall_sec": time.monotonic() - chunk_wall_started,
                            "execution": result["timing_sec"],
                        },
                    }
                    log.write(json.dumps(record) + "\n")
                    log.flush()
                    executed_steps += executed_now
                    chunk_index += 1
                    print(f"chunk={chunk_index} executed={executed_steps}/{steps} requested={take} blocked_by_curobo={blocked} elapsed={record['elapsed_sec']:.3f}s", flush=True)
                    batches = record["timing_sec"]["execution"]["batches"]
                    point_timings = [point for batch in batches for point in batch["points"]]
                    def _mean_timing(key: str) -> float:
                        values = [float(point[key]) for point in point_timings if key in point]
                        return float(np.mean(values)) if values else 0.0
                    def _mean_batch_timing(key: str) -> float:
                        values = [float(batch[key]) for batch in batches if key in batch]
                        return float(np.mean(values)) if values else 0.0
                    def _mean_sdk_send_timing(key: str) -> float:
                        values = [float(point["sdk_send"][key]) for point in point_timings if "sdk_send" in point and key in point["sdk_send"]]
                        return float(np.mean(values)) if values else 0.0
                    def _mean_sdk_worker_timing(key: str) -> float:
                        values = [float(batch["sdk_execute_worker_sec"][key]) for batch in batches if key in batch.get("sdk_execute_worker_sec", {})]
                        return float(np.mean(values)) if values else 0.0
                    print(
                        f"timing chunk={chunk_index}: camera={camera_frames_sec:.3f}s display_key={camera_display_and_key_sec:.3f}s "
                        f"policy={policy_predict_sec:.3f}s eef_limit/pt={_mean_timing('eef_step_limit_sec'):.4f}s "
                        f"ik/pt={_mean_timing('ik_sec'):.4f}s vr_ik/batch={_mean_timing('ik_chunk_sec'):.4f}s "
                        f"collision/pt={_mean_timing('self_collision_check_sec'):.4f}s "
                        f"preview/batch={_mean_batch_timing('sdk_preview_rpc_sec'):.4f}s "
                        f"sdk_send_cycle/pt={_mean_sdk_send_timing('send_cycle_sec'):.4f}s "
                        f"joint_feedback_LR/batch={_mean_sdk_worker_timing('state_after_left_joint_read_sec'):.4f}/"
                        f"{_mean_sdk_worker_timing('state_after_right_joint_read_sec'):.4f}s "
                        f"gripper_feedback_LR/batch={_mean_sdk_worker_timing('state_after_left_gripper_read_sec'):.4f}/"
                        f"{_mean_sdk_worker_timing('state_after_right_gripper_read_sec'):.4f}s "
                        f"sdk_feedback_total/batch={_mean_sdk_worker_timing('state_after_total_sec'):.4f}s "
                        f"fk/batch={_mean_batch_timing('post_send_fk_sec'):.4f}s total/batch={_mean_batch_timing('total_sec'):.4f}s",
                        flush=True,
                    )
                    if blocked:
                        time.sleep(max(0.0, float(curobo_config.get("retry_sec", 0.2))))
        if close_hold_enabled and hold_events:
            closed = sum(1 for e in hold_events if e["result"]["outcome"] == "closed")
            timed_out = sum(1 for e in hold_events if e["result"]["outcome"] == "timeout")
            total_hold_sec = sum(e["result"]["elapsed_sec"] for e in hold_events)
            print(
                f"close hold summary: {len(hold_events)} events ({closed} closed, {timed_out} timeout), "
                f"total hold time {total_hold_sec:.1f}s",
                flush=True,
            )
            (run_dir / "close_hold_events.json").write_text(
                json.dumps(hold_events, indent=2) + "\n", encoding="utf-8"
            )
    except KeyboardInterrupt:
        print("EEF inference stopped by user", flush=True)
        return 0
    finally:
        if record_episode_video:
            try:
                # Use args.* / control_hz / horizon (set before the try: block
                # above) rather than the rtc_enabled/rtc_fps locals, which are
                # only assigned partway through the try body and would raise
                # NameError here if the run failed before reaching them.
                video_fps = float(args.rtc_fps) if args.rtc else float(control_hz) / max(1, horizon)
                _save_episode_video(
                    run_dir / "episode_recording.mp4",
                    episode_video_frames,
                    fps=video_fps,
                )
            except Exception as exc:
                print(f"WARNING: failed to save episode video: {exc}", flush=True)
        _rl_finish_episode("shutdown")
        if ros_state_publisher is not None:
            ros_state_publisher.stop()
        if dagger_takeover is not None:
            dagger_takeover.close()
        if agent_review is not None:
            agent_review.close()
        if agent_gate is not None:
            agent_gate.close()
        policy.close()
        monitor.close()
        rig.close()
        worker.close()
        curobo_worker.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
