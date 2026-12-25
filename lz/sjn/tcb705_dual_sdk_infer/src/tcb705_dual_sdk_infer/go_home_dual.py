#!/usr/bin/env python3
"""Return both TCB705 arms to the proven direct-SDK reset poses.

The implementation follows umi-chunk's NRC servoJ interpolation pattern, but
uses the left/right TCB705 reset pose files used by the direct-SDK teleop
stack. After both arms arrive, it can open and verify both Pika grippers so
inference can start from one known physical state.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from tcb705_dual_sdk_infer.common import load_config

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LEFT_POSE = PROJECT_ROOT / "config" / "reset_pose_left_infer.json"
DEFAULT_RIGHT_POSE = PROJECT_ROOT / "config" / "reset_pose_right_infer.json"


@dataclass
class ArmHandle:
    ctrl_fd: int
    servo_fd: int | None = None


def load_pose_deg(path: Path) -> np.ndarray:
    payload = json.loads(path.read_text(encoding="utf-8"))
    values = payload.get("positions_rad")
    if not isinstance(values, list) or len(values) != 7:
        raise ValueError(f"invalid reset pose: {path}")
    return np.degrees(np.asarray(values, dtype=np.float64))


def calculate_home_plan(
    max_delta_deg: float,
    duration_sec: float,
    hz: float,
    max_step_deg: float,
) -> tuple[int, float]:
    """Return a linear reset plan that is never faster than either limit.

    The VR reset path uses a 10 second, 100 Hz linear current-to-home
    interpolation.  ``duration_sec`` reproduces that nominal velocity here;
    ``max_step_deg`` remains an additional safety bound and may only lengthen
    the motion.
    """
    if duration_sec <= 0.0:
        raise ValueError("--duration-sec must be positive")
    if hz <= 0.0:
        raise ValueError("--hz must be positive")
    if max_step_deg <= 0.0:
        raise ValueError("--max-step-deg must be positive")
    duration_steps = math.ceil(duration_sec * hz)
    step_limit_steps = math.ceil(max(0.0, max_delta_deg) / max_step_deg)
    steps = max(1, duration_steps, step_limit_steps)
    return steps, steps / hz


class DualTcb705Home:
    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        self.robot = config["robot"]
        sys.path.insert(0, str(self.robot["sdk_dir"]))
        import nrc_interface as nrc  # type: ignore

        self.nrc = nrc
        self.arms: dict[str, ArmHandle] = {}
        self.grippers: dict[str, Any] = {}

    def connect_control(self, side: str) -> None:
        fd = self.nrc.connect_robot(self.robot[side]["ip"], "6001")
        if fd <= 0:
            raise RuntimeError(f"{side} control connection failed: fd={fd}")
        self.arms[side] = ArmHandle(ctrl_fd=fd)

    def read_joints_deg(self, side: str) -> np.ndarray:
        position = self.nrc.VectorDouble(7)
        ret = self.nrc.get_current_position(self.arms[side].ctrl_fd, 0, position)
        if ret != self.nrc.SUCCESS:
            raise RuntimeError(f"{side} get_current_position failed: ret={ret}")
        return np.asarray([float(position[index]) for index in range(7)], dtype=np.float64)

    def prepare_servoj(self, side: str) -> None:
        arm = self.arms[side]
        servo_fd = self.nrc.connect_robot(self.robot[side]["ip"], "7000")
        if servo_fd <= 0:
            raise RuntimeError(f"{side} servoJ connection failed: fd={servo_fd}")
        arm.servo_fd = servo_fd
        self.nrc.set_servo_state(servo_fd, 1)
        self.nrc.set_current_mode(servo_fd, 2)
        self.nrc.clear_error(arm.ctrl_fd)
        self.nrc.clear_error(servo_fd)
        self.nrc.set_servo_state(arm.ctrl_fd, 1)
        time.sleep(1.0)
        self.nrc.set_current_mode(arm.ctrl_fd, 2)
        self.nrc.set_speed(arm.ctrl_fd, int(self.robot["speed"]))
        self.nrc.set_servo_poweron(servo_fd)
        self.nrc.open_servoJ(servo_fd, self.robot["vmax"], self.robot["amax"], self.robot["jmax"])

    def servo_j(self, side: str, joints_deg: np.ndarray) -> None:
        servo_fd = self.arms[side].servo_fd
        if servo_fd is None:
            raise RuntimeError(f"{side} servoJ was not prepared")
        ret = self.nrc.set_servoJ_pos(servo_fd, joints_deg.round(3).tolist())
        if ret != self.nrc.SUCCESS:
            raise RuntimeError(f"{side} set_servoJ_pos failed: ret={ret}")

    def connect_grippers(self) -> None:
        # Import lazily so arm-only dry runs do not require the serial stack.
        from tcb705_dual_sdk_infer.sdk_worker import PikaGripper

        settings = self.config["grippers"]
        for side in ("left", "right"):
            if side in self.grippers:
                continue
            side_settings = settings[side]
            self.grippers[side] = PikaGripper(
                side_settings["port"],
                side_settings.get("id", 1),
                settings["baudrate"],
            )

    def open_grippers(
        self,
        *,
        min_open_raw: float,
        attempts: int,
        wait_sec: float,
    ) -> dict[str, float]:
        if not 0.0 <= min_open_raw <= 1000.0:
            raise ValueError("--gripper-open-min-raw must be in [0, 1000]")
        if attempts <= 0:
            raise ValueError("--gripper-open-attempts must be positive")
        if wait_sec < 0.0:
            raise ValueError("--gripper-open-wait-sec must be non-negative")

        self.connect_grippers()
        target = int(self.config["grippers"]["opening_open"])
        last_readings: dict[str, float] = {}
        last_errors: dict[str, str] = {}
        for attempt in range(1, attempts + 1):
            last_errors = {}
            for side in ("left", "right"):
                try:
                    self.grippers[side].set_opening(target)
                except Exception as exc:
                    last_errors[side] = f"command failed: {exc}"
            time.sleep(wait_sec)
            last_readings = {}
            for side in ("left", "right"):
                try:
                    last_readings[side] = float(self.grippers[side].opening())
                except Exception as exc:
                    last_errors[side] = f"feedback failed: {exc}"
            readings_text = ", ".join(
                f"{side}={last_readings[side]:.1f}"
                if side in last_readings else f"{side}=ERROR({last_errors.get(side, 'unknown')})"
                for side in ("left", "right")
            )
            print(
                f"gripper open check {attempt}/{attempts}: target={target}, "
                f"minimum={min_open_raw:.1f}, {readings_text}",
                flush=True,
            )
            if all(last_readings.get(side, -1.0) >= min_open_raw for side in ("left", "right")):
                return last_readings

        details = ", ".join(
            f"{side}={last_readings[side]:.1f}"
            if side in last_readings else f"{side}=ERROR({last_errors.get(side, 'unknown')})"
            for side in ("left", "right")
        )
        raise RuntimeError(
            f"grippers did not reach the required open state >= {min_open_raw:.1f}: {details}"
        )

    def shutdown(self, power_off: bool) -> None:
        for side, gripper in self.grippers.items():
            try:
                gripper.close()
            except Exception as exc:
                print(f"warning: {side} gripper close failed: {exc}", file=sys.stderr)
        self.grippers.clear()
        for side, arm in self.arms.items():
            if arm.servo_fd is not None:
                if power_off:
                    try:
                        self.nrc.set_current_mode(arm.ctrl_fd, 1)
                        self.nrc.set_servo_poweroff(arm.servo_fd)
                    except Exception as exc:
                        print(f"warning: {side} power-off failed: {exc}", file=sys.stderr)
                try:
                    self.nrc.close_servoJ(arm.servo_fd)
                except Exception:
                    pass
                try:
                    self.nrc.disconnect_robot(arm.servo_fd)
                except Exception:
                    pass
            try:
                self.nrc.disconnect_robot(arm.ctrl_fd)
            except Exception:
                pass
        self.arms.clear()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Dual TCB705 direct-SDK go-home.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--left-pose", type=Path, default=DEFAULT_LEFT_POSE)
    parser.add_argument("--right-pose", type=Path, default=DEFAULT_RIGHT_POSE)
    parser.add_argument("--hz", type=float, default=100.0, help="servoJ control-loop frequency (Hz)")
    parser.add_argument(
        "--duration-sec",
        type=float,
        default=10.0,
        help="minimum current-to-home duration; VR reset uses 10 seconds",
    )
    parser.add_argument("--max-step-deg", type=float, default=1.0, help="max joint change per servoJ step (deg)")
    parser.add_argument("--execute", action="store_true", help="send servoJ commands; otherwise print only")
    parser.add_argument("--power-off-after", action="store_true", help="request servo power-off after reaching home")
    parser.add_argument(
        "--open-grippers",
        action="store_true",
        help="after reaching home, command and verify both grippers open",
    )
    parser.add_argument("--gripper-open-min-raw", type=float, default=900.0)
    parser.add_argument("--gripper-open-attempts", type=int, default=3)
    parser.add_argument("--gripper-open-wait-sec", type=float, default=1.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    config = load_config(args.config)
    goal = {"left": load_pose_deg(args.left_pose), "right": load_pose_deg(args.right_pose)}
    limits = np.asarray(config["robot"]["joint_limits_deg"], dtype=np.float64)
    for side, target in goal.items():
        if np.any(target < limits[:, 0]) or np.any(target > limits[:, 1]):
            raise ValueError(f"{side} reset target violates configured joint limits: {target.tolist()}")

    home = DualTcb705Home(config)
    try:
        for side in ("left", "right"):
            home.connect_control(side)
        current = {side: home.read_joints_deg(side) for side in ("left", "right")}
        delta = {side: goal[side] - current[side] for side in ("left", "right")}
        max_delta = max(float(np.max(np.abs(delta[side]))) for side in ("left", "right"))
        steps, duration = calculate_home_plan(
            max_delta,
            args.duration_sec,
            args.hz,
            args.max_step_deg,
        )
        actual_max_step = max_delta / steps
        print("TCB705 dual go-home plan")
        for side in ("left", "right"):
            print(f"{side} current_deg = {current[side].round(3).tolist()}")
            print(f"{side} target_deg  = {goal[side].round(3).tolist()}")
        print(
            f"max_delta_deg={max_delta:.3f}; steps={steps}; "
            f"duration_sec={duration:.3f}; requested_duration_sec={args.duration_sec}; "
            f"actual_max_step_deg={actual_max_step:.4f}; "
            f"max_step_limit_deg={args.max_step_deg}; hz={args.hz}"
        )
        if not args.execute:
            gripper_plan = "then open and verify both grippers" if args.open_grippers else "leave grippers untouched"
            print(f"Dry run only. Add --execute to move, {gripper_plan}.")
            return 0

        for side in ("left", "right"):
            home.prepare_servoj(side)
        started = time.monotonic()
        for index in range(1, steps + 1):
            alpha = index / steps
            for side in ("left", "right"):
                home.servo_j(side, current[side] + alpha * delta[side])
            deadline = started + index / args.hz
            time.sleep(max(0.0, deadline - time.monotonic()))
        final = {side: home.read_joints_deg(side) for side in ("left", "right")}
        print(f"go-home complete: left={final['left'].round(3).tolist()}, right={final['right'].round(3).tolist()}")
        if args.open_grippers:
            openings = home.open_grippers(
                min_open_raw=args.gripper_open_min_raw,
                attempts=args.gripper_open_attempts,
                wait_sec=args.gripper_open_wait_sec,
            )
            print(
                "go-home gripper state verified open: "
                f"left={openings['left']:.1f}, right={openings['right']:.1f}",
                flush=True,
            )
        return 0
    finally:
        home.shutdown(power_off=bool(args.power_off_after and args.execute))


if __name__ == "__main__":
    raise SystemExit(main())
