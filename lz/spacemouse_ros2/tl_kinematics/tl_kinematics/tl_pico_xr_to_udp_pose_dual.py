#!/usr/bin/env python3
"""Read Pico XR controller poses and stream dual-arm pose packets over UDP.

This is the TCB705 input half adapted from the Pico reference teleop:
`xrobotoolkit_teleop.common.BaseTeleopController._process_xr_pose`.

It intentionally does not import ROS. The local XRoboToolkit SDK extension is
CPython 3.10, while ROS Jazzy rclpy is normally CPython 3.12 on this machine.
The ROS bridge runs as a separate process.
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


DEFAULT_PICO_XROBOTKIT_ROOT = (
    "/home/ubuntu/lz/pico_/pico_fh_x86_new/src-12-11/src/changhong_pkg/"
    "XRoboToolkit-Teleop-Sample-Python"
)
DEFAULT_PYBIND_ROOT = (
    "/home/ubuntu/lz/xrobotoolkit_ws/XRoboToolkit-Teleop-Sample-Python/"
    "dependencies/XRoboToolkit-PC-Service-Pybind"
)

# Same transform used by /home/ubuntu/lz/pico_:
# xrobotoolkit_teleop/utils/geometry.py:R_HEADSET_TO_WORLD
R_HEADSET_TO_WORLD = np.asarray(
    [
        [0.0, 0.0, -1.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)


def _insert_xrobotoolkit_paths(root: str, pybind_root: str) -> None:
    paths = []
    root_path = Path(root).expanduser().resolve()
    if root_path.is_dir():
        paths.append(root_path)

    pybind_path = Path(pybind_root).expanduser().resolve()
    if pybind_path.is_dir():
        paths.append(pybind_path)

    local_pybind = root_path / "dependencies" / "XRoboToolkit-PC-Service-Pybind"
    if local_pybind.is_dir():
        paths.append(local_pybind)

    for path in reversed(paths):
        path_s = str(path)
        if path_s not in sys.path:
            sys.path.insert(0, path_s)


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


@dataclass
class ControllerConfig:
    side: str
    pose_source: str
    active_trigger: str
    gripper_trigger: str
    reset_button: str


class PicoControllerPoseChannel:
    def __init__(self, cfg: ControllerConfig, *, active_threshold: float) -> None:
        self.cfg = cfg
        self.active_threshold = float(active_threshold)
        self.last_reset_pressed = False
        self.last_invalid_pose_log_t = 0.0

    def _warn_invalid_pose(self, reason: str) -> None:
        now = time.monotonic()
        if now - self.last_invalid_pose_log_t >= 2.0:
            self.last_invalid_pose_log_t = now
            print(f"[{self.cfg.side}] waiting for valid Pico pose: {reason}")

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
            return [
                0.0, 0.0, 0.0,
                0.0, 0.0, 0.0, 1.0,
                gripper_value,
                1.0 if active else 0.0,
            ], reset_rising, active

        pos, rot = pose_world
        quat_xyzw = rot.as_quat()
        return [
            float(pos[0]),
            float(pos[1]),
            float(pos[2]),
            float(quat_xyzw[0]),
            float(quat_xyzw[1]),
            float(quat_xyzw[2]),
            float(quat_xyzw[3]),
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
        description="Stream Pico dual-controller absolute poses to localhost UDP."
    )
    parser.add_argument("--xrobotoolkit-root", default=DEFAULT_PICO_XROBOTKIT_ROOT)
    parser.add_argument("--pybind-root", default=DEFAULT_PYBIND_ROOT)
    parser.add_argument("--udp-host", default="127.0.0.1")
    parser.add_argument("--udp-port", type=int, default=17061)
    parser.add_argument("--publish-hz", type=float, default=100.0)
    parser.add_argument("--active-threshold", type=float, default=0.9)
    parser.add_argument("--left-reset-button", default="X")
    parser.add_argument("--right-reset-button", default="A")
    args = parser.parse_args()

    _insert_xrobotoolkit_paths(args.xrobotoolkit_root, args.pybind_root)
    from xrobotoolkit_teleop.common.xr_client import XrClient

    xr_client = XrClient()
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    dest = (args.udp_host, int(args.udp_port))

    left = PicoControllerPoseChannel(
        ControllerConfig(
            side="left",
            pose_source="left_controller",
            active_trigger="left_grip",
            gripper_trigger="left_trigger",
            reset_button=args.left_reset_button,
        ),
        active_threshold=args.active_threshold,
    )
    right = PicoControllerPoseChannel(
        ControllerConfig(
            side="right",
            pose_source="right_controller",
            active_trigger="right_grip",
            gripper_trigger="right_trigger",
            reset_button=args.right_reset_button,
        ),
        active_threshold=args.active_threshold,
    )

    period = 1.0 / max(float(args.publish_hz), 1.0)
    next_t = time.monotonic()
    last_log_t = 0.0
    seq = 0
    print(
        "Pico XR pose streamer started: "
        f"{dest[0]}:{dest[1]} @ {args.publish_hz:g}Hz, "
        "left_grip/right_grip enable motion, "
        "left_trigger/right_trigger gripper"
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
                    "Pico pose "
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
