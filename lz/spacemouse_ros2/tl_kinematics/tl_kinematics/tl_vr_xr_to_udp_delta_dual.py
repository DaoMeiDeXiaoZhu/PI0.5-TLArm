#!/usr/bin/env python3
"""Read XRoboToolkit controller poses and stream dual-arm Cartesian deltas over UDP.

This process intentionally does not import ROS. XRoboToolkit currently ships a
CPython 3.10 extension, while ROS Jazzy rclpy is built for Python 3.12 on this
machine. A separate ROS bridge receives these UDP packets and publishes the
existing teleop topics.
"""

from __future__ import annotations

import argparse
import json
import socket
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
from scipy.spatial.transform import Rotation


DEFAULT_XROBOTKIT_ROOT = (
    "/home/ubuntu/lz/xrobotoolkit_ws/XRoboToolkit-Teleop-Sample-Python"
)

R_HEADSET_TO_WORLD = np.asarray(
    [
        [0.0, 0.0, -1.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)


def _insert_xrobotoolkit_paths(root: str) -> None:
    root_path = Path(root).expanduser().resolve()
    pybind_path = root_path / "dependencies" / "XRoboToolkit-PC-Service-Pybind"
    for path in (str(pybind_path), str(root_path)):
        if path not in sys.path:
            sys.path.insert(0, path)


def _pose_invalid_reason(pose: Sequence[float]) -> Optional[str]:
    if len(pose) < 7:
        return f"pose too short: {len(pose)} < 7"
    pose_arr = np.asarray(pose[:7], dtype=np.float64)
    if not bool(np.all(np.isfinite(pose_arr))):
        return f"pose contains non-finite values: {pose_arr.tolist()}"
    quat_norm = float(np.linalg.norm(pose_arr[3:7]))
    if quat_norm <= 1.0e-9:
        return f"pose quaternion has zero norm: {pose_arr[3:7].tolist()}"
    return None


def _clamp_vec(vec: np.ndarray, max_norm: float) -> np.ndarray:
    if max_norm <= 0.0:
        return vec
    norm = float(np.linalg.norm(vec))
    if norm <= max_norm or norm <= 1.0e-12:
        return vec
    return vec * (max_norm / norm)


def _advance_rotation(rot: Rotation, rotvec: np.ndarray) -> Rotation:
    if float(np.linalg.norm(rotvec)) <= 1.0e-12:
        return rot
    return Rotation.from_rotvec(rotvec) * rot


def _identity_rotation() -> Rotation:
    return Rotation.identity()


def _deadzone_vec(vec: np.ndarray, deadzone_norm: float) -> np.ndarray:
    if deadzone_norm <= 0.0:
        return vec
    if float(np.linalg.norm(vec)) < deadzone_norm:
        return np.zeros_like(vec)
    return vec


@dataclass
class ControllerConfig:
    side: str
    pose_source: str
    active_trigger: str
    gripper_trigger: str
    reset_button: str


class ControllerDeltaChannel:
    def __init__(
        self,
        cfg: ControllerConfig,
        *,
        translation_scale: float,
        rotation_scale: float,
        active_threshold: float,
        max_delta_mm: float,
        max_delta_rpy_rad: float,
        max_delta_mm_per_sec: float,
        max_delta_rpy_rad_per_sec: float,
        delta_deadzone_mm: float,
        delta_rpy_deadzone_rad: float,
        smoothing_alpha: float,
    ) -> None:
        self.cfg = cfg
        self.translation_scale = float(translation_scale)
        self.rotation_scale = float(rotation_scale)
        self.active_threshold = float(active_threshold)
        self.max_delta_m = float(max_delta_mm) * 1.0e-3
        self.max_delta_rpy_rad = float(max_delta_rpy_rad)
        self.max_delta_m_per_sec = max(0.0, float(max_delta_mm_per_sec)) * 1.0e-3
        self.max_delta_rpy_rad_per_sec = max(0.0, float(max_delta_rpy_rad_per_sec))
        self.delta_deadzone_m = max(0.0, float(delta_deadzone_mm)) * 1.0e-3
        self.delta_rpy_deadzone_rad = max(0.0, float(delta_rpy_deadzone_rad))
        self.smoothing_alpha = min(1.0, max(0.0, float(smoothing_alpha)))
        self.last_reset_pressed = False
        self.last_invalid_pose_log_t = 0.0

    def _warn_invalid_pose(self, reason: str) -> None:
        now = time.monotonic()
        if now - self.last_invalid_pose_log_t >= 2.0:
            self.last_invalid_pose_log_t = now
            print(f"[{self.cfg.side}] waiting for valid VR pose: {reason}")

    def _pose_world(self, xr_client) -> Optional[tuple[np.ndarray, Rotation]]:
        try:
            pose = xr_client.get_pose_by_name(self.cfg.pose_source)
        except Exception as exc:
            self._warn_invalid_pose(f"SDK pose read failed: {exc}")
            return None

        invalid_reason = _pose_invalid_reason(pose)
        if invalid_reason is not None:
            self._warn_invalid_pose(invalid_reason)
            return None

        pos_raw = np.asarray(pose[:3], dtype=np.float64)
        quat = np.asarray(pose[3:7], dtype=np.float64)
        quat = quat / float(np.linalg.norm(quat))
        rot_raw = Rotation.from_quat(quat)
        frame_rot = Rotation.from_matrix(R_HEADSET_TO_WORLD)
        return R_HEADSET_TO_WORLD @ pos_raw, frame_rot * rot_raw * frame_rot.inv()

    def step(self, xr_client) -> tuple[list[float], bool, bool]:
        try:
            active_value = float(xr_client.get_key_value_by_name(self.cfg.active_trigger))
            gripper_value = float(xr_client.get_key_value_by_name(self.cfg.gripper_trigger))
            reset_pressed = bool(xr_client.get_button_state_by_name(self.cfg.reset_button))
        except Exception as exc:
            self._warn_invalid_pose(f"SDK button/trigger read failed: {exc}")
            return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0], False, False
        active = active_value > self.active_threshold

        reset_rising = reset_pressed and not self.last_reset_pressed
        self.last_reset_pressed = reset_pressed

        pose_world = self._pose_world(xr_client)
        if pose_world is None:
            return [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0, gripper_value, float(active)], reset_rising, active

        pos, rot = pose_world
        quat = rot.as_quat()
        return [
            float(pos[0]),
            float(pos[1]),
            float(pos[2]),
            float(quat[0]),
            float(quat[1]),
            float(quat[2]),
            float(quat[3]),
            gripper_value,
            1.0 if active else 0.0,
        ], reset_rising, active


def _payload_has_motion(payload: dict) -> bool:
    for side in ("left", "right"):
        values = payload.get(f"{side}_pose", [])
        if len(values) >= 9 and bool(float(values[8]) > 0.5):
            return True
    return bool(payload.get("left_reset") or payload.get("right_reset"))


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Stream XRoboToolkit dual-controller frame deltas to localhost UDP."
    )
    parser.add_argument("--xrobotoolkit-root", default=DEFAULT_XROBOTKIT_ROOT)
    parser.add_argument("--udp-host", default="127.0.0.1")
    parser.add_argument("--udp-port", type=int, default=17051)
    parser.add_argument("--publish-hz", type=float, default=50.0)
    parser.add_argument("--translation-scale", type=float, default=1.0)
    parser.add_argument("--rotation-scale", type=float, default=1.0)
    parser.add_argument("--active-threshold", type=float, default=0.9)
    parser.add_argument("--max-delta-mm", type=float, default=1.0)
    parser.add_argument("--max-delta-rpy-rad", type=float, default=0.003)
    parser.add_argument("--max-delta-mm-per-sec", type=float, default=0.0)
    parser.add_argument("--max-delta-rpy-rad-per-sec", type=float, default=0.0)
    parser.add_argument("--delta-deadzone-mm", type=float, default=0.05)
    parser.add_argument("--delta-rpy-deadzone-rad", type=float, default=0.0005)
    parser.add_argument("--smoothing-alpha", type=float, default=0.35)
    parser.add_argument("--left-reset-button", default="X")
    parser.add_argument("--right-reset-button", default="A")
    args = parser.parse_args()

    _insert_xrobotoolkit_paths(args.xrobotoolkit_root)
    from xrobotoolkit_teleop.common.xr_client import XrClient

    xr_client = XrClient()
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    dest = (args.udp_host, int(args.udp_port))

    left = ControllerDeltaChannel(
        ControllerConfig(
            side="left",
            pose_source="left_controller",
            active_trigger="left_grip",
            gripper_trigger="left_trigger",
            reset_button=args.left_reset_button,
        ),
        translation_scale=args.translation_scale,
        rotation_scale=args.rotation_scale,
        active_threshold=args.active_threshold,
        max_delta_mm=args.max_delta_mm,
        max_delta_rpy_rad=args.max_delta_rpy_rad,
        max_delta_mm_per_sec=args.max_delta_mm_per_sec,
        max_delta_rpy_rad_per_sec=args.max_delta_rpy_rad_per_sec,
        delta_deadzone_mm=args.delta_deadzone_mm,
        delta_rpy_deadzone_rad=args.delta_rpy_deadzone_rad,
        smoothing_alpha=args.smoothing_alpha,
    )
    right = ControllerDeltaChannel(
        ControllerConfig(
            side="right",
            pose_source="right_controller",
            active_trigger="right_grip",
            gripper_trigger="right_trigger",
            reset_button=args.right_reset_button,
        ),
        translation_scale=args.translation_scale,
        rotation_scale=args.rotation_scale,
        active_threshold=args.active_threshold,
        max_delta_mm=args.max_delta_mm,
        max_delta_rpy_rad=args.max_delta_rpy_rad,
        max_delta_mm_per_sec=args.max_delta_mm_per_sec,
        max_delta_rpy_rad_per_sec=args.max_delta_rpy_rad_per_sec,
        delta_deadzone_mm=args.delta_deadzone_mm,
        delta_rpy_deadzone_rad=args.delta_rpy_deadzone_rad,
        smoothing_alpha=args.smoothing_alpha,
    )

    period = 1.0 / max(float(args.publish_hz), 1.0)
    next_t = time.monotonic()
    last_log_t = 0.0
    seq = 0
    print(
        "VR XR UDP streamer started: "
        f"{dest[0]}:{dest[1]} @ {args.publish_hz:g}Hz, "
        "left_grip/right_grip enable motion, left_trigger/right_trigger gripper, "
        "streaming absolute controller poses for direct-pico IK"
    )
    try:
        while True:
            left_pose, left_reset, left_active = left.step(xr_client)
            right_pose, right_reset, right_active = right.step(xr_client)
            payload = {
                "seq": seq,
                "stamp_ns": time.time_ns(),
                "left_pose": left_pose,
                "right_pose": right_pose,
                "left_reset": left_reset,
                "right_reset": right_reset,
                "left_active": left_active,
                "right_active": right_active,
            }
            sock.sendto(json.dumps(payload, separators=(",", ":")).encode("utf-8"), dest)
            seq += 1

            now = time.monotonic()
            if _payload_has_motion(payload) and now - last_log_t >= 1.0:
                last_log_t = now
                print(
                    "VR pose "
                    f"left={left_pose} right={right_pose} "
                    f"reset=({left_reset},{right_reset})"
                )

            next_t += period
            sleep_s = next_t - time.monotonic()
            if sleep_s > 0.0:
                time.sleep(sleep_s)
            else:
                next_t = time.monotonic()
    except KeyboardInterrupt:
        pass
    finally:
        try:
            xr_client.close()
        except Exception:
            pass
        sock.close()


if __name__ == "__main__":
    main()
