#!/usr/bin/env python3
"""Python-3.10 hardware worker for direct TCB705 and Pika SDK calls.

Line-delimited JSON on stdin/stdout keeps the CPython-3.10 NRC extension out
of the camera bridge and the Pi0.5 process.
"""

from __future__ import annotations

import argparse
import json
import queue
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any

import numpy as np
import serial

from tcb705_dual_sdk_infer.common import load_config


@dataclass
class Arm:
    ctrl_fd: int
    servo_fd: int


class PikaGripper:
    """Direct implementation of the GripperInspire serial SDK protocol."""

    def __init__(self, port: str, device_id: int, baudrate: int, timeout: float = 0.2) -> None:
        self.device_id = int(device_id)
        self.serial = serial.Serial(port=port, baudrate=int(baudrate), timeout=timeout, write_timeout=timeout)
        self.last_target: int | None = None
        # The Pika protocol is a single request/response exchange on one serial
        # port.  During RTC streaming the bridge now reads gripper feedback
        # (executor thread) at the same time the streaming thread commands the
        # gripper, so serialize all serial traffic through this lock.
        self._lock = threading.Lock()

    def _request(self, command: int, payload: bytes = b"") -> bytes:
        with self._lock:
            body = bytes((int(command),)) + payload
            packet = bytearray((0xEB, 0x90, self.device_id, len(body)))
            packet.extend(body)
            packet.append(sum(packet[2:]) & 0xFF)
            self.serial.reset_input_buffer()
            self.serial.write(packet)
            self.serial.flush()
            time.sleep(0.015)
            # Requests use EB 90 ... checksum, but the real Pika reply observed
            # on this robot is EE 16, device_id, payload_length, payload.  The
            # payload begins with the echoed command (for example D9 for GetCopen)
            # and has no request-style trailing checksum.
            #
            # ``serial.read(64)`` waits for the whole 64-byte buffer (or the
            # timeout) even when this short reply has already arrived.  Read the
            # response header first, then only the advertised payload bytes.
            header = self.serial.read(4)
            if len(header) != 4:
                raise RuntimeError(f"Pika response header too short on {self.serial.port}: {header.hex()}")
            if header[:2] != b"\xEE\x16" or int(header[2]) != self.device_id:
                raise RuntimeError(f"Pika response header invalid on {self.serial.port}: {header.hex()}")
            payload_length = int(header[3])
            if not 1 <= payload_length <= 60:
                raise RuntimeError(f"Pika response payload length invalid on {self.serial.port}: {payload_length}")
            tail = self.serial.read(payload_length)
            reply = header + tail
            if len(tail) != payload_length:
                raise RuntimeError(f"Pika response too short on {self.serial.port}: {reply.hex()}")
            return reply

    def opening(self) -> float:
        reply = self._request(0xD9)
        if reply[4] != 0xD9 or len(reply) < 7:
            raise RuntimeError(f"Pika GetCopen rejected: {reply.hex()}")
        value = int(reply[5]) | (int(reply[6]) << 8)
        if 1000 < value < 2000:
            value = 1000
        if value > 30000:
            value = 0
        return float(value)

    def set_opening(self, target: int) -> None:
        target = int(np.clip(target, 0, 1000))
        reply = self._request(0x54, bytes((target & 0xFF, (target >> 8) & 0xFF)))
        if len(reply) < 6 or reply[4] != 0x54 or reply[5] != 0x01:
            raise RuntimeError(f"Pika SetMoveTgt rejected: {reply.hex()}")
        self.last_target = target

    def close(self) -> None:
        self.serial.close()


class HardwareWorker:
    def __init__(self, config: dict[str, Any]) -> None:
        self.config = config
        robot = config["robot"]
        sys.path.insert(0, robot["sdk_dir"])
        import nrc_interface as nrc  # type: ignore

        self.nrc = nrc
        self.robot = robot
        self.arms: dict[str, Arm] = {}
        self.grippers: dict[str, PikaGripper] = {}
        # A single persistent worker owns gripper feedback I/O.  It is kept
        # separate from the main thread's NRC joint reads, but never issues
        # concurrent requests to the two Pika serial devices.
        self.gripper_feedback_executor = ThreadPoolExecutor(
            max_workers=1, thread_name_prefix="pika-feedback"
        )
        # Streaming state: a background thread continuously sends servoJ at control_hz.
        self._streaming_thread: threading.Thread | None = None
        self._streaming_queue: queue.Queue[list[float] | None] = queue.Queue()
        self._streaming_stop = threading.Event()
        self._streaming_last_action: list[float] | None = None
        self._streaming_cached_gripper: dict[str, float] | None = None
        # Optional latest-value gripper mailbox.  Pika writes take roughly
        # 15 ms per side, so issuing them in the 100 Hz servoJ thread creates
        # arm timing stalls whenever the commanded opening changes.  Smooth
        # launchers opt into this separate writer; the legacy path keeps the
        # old synchronous behavior by default.
        self._streaming_async_gripper = False
        self._streaming_gripper_thread: threading.Thread | None = None
        self._streaming_gripper_stop = threading.Event()
        self._streaming_gripper_event = threading.Event()
        self._streaming_gripper_lock = threading.Lock()
        self._streaming_gripper_target: dict[str, float] | None = None
        self._streaming_tick_count = 0
        self._streaming_late_tick_count = 0
        self._streaming_max_late_sec = 0.0
        self._streaming_empty_tick_count = 0
        self._streaming_empty_streak = 0
        self._streaming_max_empty_streak = 0
        self._streaming_requires_local_motion = False
        # Measured robot feedback is sampled independently from the action
        # producer.  The bridge reads this cache without ever waiting for NRC
        # joint or Pika serial I/O on its 30 Hz action path.
        self._streaming_feedback_thread: threading.Thread | None = None
        self._streaming_feedback_stop = threading.Event()
        self._streaming_feedback_lock = threading.Lock()
        self._streaming_feedback_state: list[float] | None = None
        self._streaming_feedback_monotonic = 0.0
        self._streaming_feedback_sample_count = 0
        self._streaming_feedback_error_count = 0
        self._streaming_feedback_last_error: str | None = None
        self._streaming_feedback_hz = 0.0

    def _init_arm(self, side: str) -> list[float]:
        arm_config = self.robot[side]
        ctrl_fd = self.nrc.connect_robot(arm_config["ip"], "6001")
        servo_fd = self.nrc.connect_robot(arm_config["ip"], "7000")
        if ctrl_fd <= 0 or servo_fd <= 0:
            if ctrl_fd > 0:
                self.nrc.disconnect_robot(ctrl_fd)
            if servo_fd > 0:
                self.nrc.disconnect_robot(servo_fd)
            raise RuntimeError(f"{side} TCB705 connection failed: ctrl={ctrl_fd}, servo={servo_fd}")
        try:
            self.nrc.set_servo_state(servo_fd, 1)
            self.nrc.set_current_mode(servo_fd, 2)
            self.nrc.clear_error(ctrl_fd)
            self.nrc.clear_error(servo_fd)
            self.nrc.set_servo_state(ctrl_fd, 1)
            time.sleep(1.0)
            self.nrc.set_current_mode(ctrl_fd, 2)
            self.nrc.set_speed(ctrl_fd, int(self.robot["speed"]))
            self.nrc.set_servo_poweron(servo_fd)
            self.nrc.open_servoJ(servo_fd, self.robot["vmax"], self.robot["amax"], self.robot["jmax"])
            self.arms[side] = Arm(ctrl_fd=ctrl_fd, servo_fd=servo_fd)
            return self._joints_deg(side)
        except Exception:
            self.nrc.disconnect_robot(servo_fd)
            self.nrc.disconnect_robot(ctrl_fd)
            raise

    def _joints_deg(self, side: str) -> list[float]:
        position = self.nrc.VectorDouble(7)
        ret = self.nrc.get_current_position(self.arms[side].ctrl_fd, 0, position)
        if ret != self.nrc.SUCCESS:
            raise RuntimeError(f"{side} get_current_position failed: {ret}")
        return [float(position[index]) for index in range(7)]

    def _send_local_motion_point(
        self,
        left_deg: Any,
        right_deg: Any,
        *,
        context: str,
    ) -> dict[str, float]:
        """The sole dual-arm servoJ writer used by every SDK motion path.

        Higher layers own CuRobo, causal filtering, and cubic interpolation.
        This final interface independently rejects malformed/out-of-limit rows
        so no alternate caller can bypass the common SDK boundary.
        """
        left = np.asarray(left_deg, dtype=np.float64)
        right = np.asarray(right_deg, dtype=np.float64)
        if left.shape != (7,) or right.shape != (7,):
            raise ValueError(
                f"{context}: LocalMotion requires two 7-D joint targets, "
                f"got left={left.shape}, right={right.shape}"
            )
        if not np.all(np.isfinite(left)) or not np.all(np.isfinite(right)):
            raise ValueError(f"{context}: LocalMotion target contains NaN or inf")
        limits = np.asarray(self.robot["joint_limits_deg"], dtype=np.float64)
        if limits.shape != (7, 2):
            raise RuntimeError(f"invalid configured joint limits: {limits.shape}")
        if np.any(left < limits[:, 0]) or np.any(left > limits[:, 1]):
            raise RuntimeError(f"{context}: left LocalMotion target exceeds limits: {left.tolist()}")
        if np.any(right < limits[:, 0]) or np.any(right > limits[:, 1]):
            raise RuntimeError(f"{context}: right LocalMotion target exceeds limits: {right.tolist()}")

        left_started = time.monotonic()
        left_ret = self.nrc.set_servoJ_pos(
            self.arms["left"].servo_fd, left.round(3).tolist()
        )
        left_sec = time.monotonic() - left_started
        right_started = time.monotonic()
        right_ret = self.nrc.set_servoJ_pos(
            self.arms["right"].servo_fd, right.round(3).tolist()
        )
        right_sec = time.monotonic() - right_started
        if left_ret != self.nrc.SUCCESS or right_ret != self.nrc.SUCCESS:
            raise RuntimeError(
                f"{context}: LocalMotion servoJ failed: left={left_ret}, right={right_ret}"
            )
        return {"left_servoj_sec": left_sec, "right_servoj_sec": right_sec}

    def init(self) -> dict[str, Any]:
        joints = {side: self._init_arm(side) for side in ("left", "right")}
        gripper_config = self.config["grippers"]
        for side in ("left", "right"):
            settings = gripper_config[side]
            self.grippers[side] = PikaGripper(
                settings["port"], settings.get("id", 1), gripper_config["baudrate"]
            )
        state = self.state()
        return {"joints_deg": joints, "state": state}

    def state(self) -> list[float]:
        # The grippers live on separate serial ports from the NRC robot SDK.
        # Read both openings on one background worker while the main thread
        # reads both arms, rather than making feedback latency fully serial.
        gripper_future = self.gripper_feedback_executor.submit(self._read_gripper_openings)
        left = self._joints_deg("left")
        right = self._joints_deg("right")
        left_opening, right_opening, _ = gripper_future.result()
        return [*(np.deg2rad(left).tolist()), float(left_opening), *(np.deg2rad(right).tolist()), float(right_opening)]

    def _read_gripper_openings(self) -> tuple[float, float, dict[str, float]]:
        """Read both Pika openings on one serial-feedback worker thread.

        Each gripper is still accessed serially in this thread, so no two
        requests can overlap on the same serial device.  The thread only
        overlaps gripper I/O with the independent NRC joint-position reads.
        """
        left_started = time.monotonic()
        left_opening = self.grippers["left"].opening() / 1000.0
        left_sec = time.monotonic() - left_started
        right_started = time.monotonic()
        right_opening = self.grippers["right"].opening() / 1000.0
        right_sec = time.monotonic() - right_started
        return float(left_opening), float(right_opening), {
            "left_gripper_read_sec": left_sec,
            "right_gripper_read_sec": right_sec,
        }

    def _safe_targets_from_current(
        self,
        action: list[float],
        current_left: np.ndarray,
        current_right: np.ndarray,
        max_step_deg: float,
    ) -> tuple[np.ndarray, np.ndarray, list[float]]:
        action_np = np.asarray(action, dtype=np.float64)
        if action_np.shape != (16,) or not np.all(np.isfinite(action_np)):
            raise ValueError(f"invalid action, expected finite [16], got {action_np.shape}")
        current_left = np.asarray(current_left, dtype=np.float64).reshape(7)
        current_right = np.asarray(current_right, dtype=np.float64).reshape(7)
        target_left = np.rad2deg(action_np[:7])
        target_right = np.rad2deg(action_np[8:15])
        limits = np.asarray(self.robot["joint_limits_deg"], dtype=np.float64)
        if np.any(target_left < limits[:, 0]) or np.any(target_left > limits[:, 1]):
            raise RuntimeError(f"left target exceeds configured joint limits: {target_left.tolist()}")
        if np.any(target_right < limits[:, 0]) or np.any(target_right > limits[:, 1]):
            raise RuntimeError(f"right target exceeds configured joint limits: {target_right.tolist()}")
        step = max(0.0, float(max_step_deg))
        if step > 0:
            target_left = current_left + np.clip(target_left - current_left, -step, step)
            target_right = current_right + np.clip(target_right - current_right, -step, step)
        safe = [*(np.deg2rad(target_left).tolist()), float(action_np[7]), *(np.deg2rad(target_right).tolist()), float(action_np[15])]
        return target_left, target_right, safe

    def _safe_targets(self, action: list[float], max_step_deg: float) -> tuple[np.ndarray, np.ndarray, list[float]]:
        return self._safe_targets_from_current(
            action,
            np.asarray(self._joints_deg("left"), dtype=np.float64),
            np.asarray(self._joints_deg("right"), dtype=np.float64),
            max_step_deg,
        )

    def _set_gripper_from_action(self, side: str, normalized: float, *, force: bool = False) -> None:
        settings = self.config["grippers"]
        target = round(float(settings["opening_closed"]) + np.clip(normalized, 0.0, 1.0) * (float(settings["opening_open"]) - float(settings["opening_closed"])))
        gripper = self.grippers[side]
        if force or gripper.last_target is None or abs(target - gripper.last_target) >= int(settings["command_deadband"]):
            gripper.set_opening(target)

    def preview_action(self, request: dict[str, Any]) -> dict[str, Any]:
        """Return the joint-limited target without sending a servo command."""
        left, right, safe_action = self._safe_targets(request["action"], float(request["max_joint_step_deg"]))
        return {
            "safe_action": safe_action,
            "left_target_deg": left.tolist(),
            "right_target_deg": right.tolist(),
        }

    def preview_planned_chunk(self, request: dict[str, Any]) -> dict[str, Any]:
        """Plan a short sequence from one measured state, without moving the robot.

        Each point is limited relative to the preceding planned point.  This is
        used only after the EEF bridge has run CuRobo IK for every point.
        """
        actions = request.get("actions")
        if not isinstance(actions, list) or not actions:
            raise ValueError("planned chunk requires non-empty actions")
        max_step_deg = float(request["max_joint_step_deg"])
        started = time.monotonic()
        left_read_started = time.monotonic()
        current_left = np.asarray(self._joints_deg("left"), dtype=np.float64)
        left_joint_read_sec = time.monotonic() - left_read_started
        right_read_started = time.monotonic()
        current_right = np.asarray(self._joints_deg("right"), dtype=np.float64)
        right_joint_read_sec = time.monotonic() - right_read_started
        safe_actions: list[list[float]] = []
        clamp_started = time.monotonic()
        for action in actions:
            left, right, safe = self._safe_targets_from_current(action, current_left, current_right, max_step_deg)
            safe_actions.append(safe)
            current_left, current_right = left, right
        return {
            "safe_actions": safe_actions,
            "timing_sec": {
                "left_joint_read_sec": left_joint_read_sec,
                "right_joint_read_sec": right_joint_read_sec,
                "joint_step_limit_sec": time.monotonic() - clamp_started,
                "total_sec": time.monotonic() - started,
            },
        }

    def execute_preplanned_chunk(self, request: dict[str, Any]) -> dict[str, Any]:
        """Send an already previewed, CuRobo-checked short joint sequence.

        Deliberately does not query joint/gripper feedback between points.  The
        caller receives one measured state at the batch boundary and replans
        from it before the next batch.
        """
        actions = request.get("actions")
        if not isinstance(actions, list) or not actions:
            raise ValueError("preplanned chunk requires non-empty actions")
        dry_run = bool(request["dry_run"])
        local_motion_checked = bool(request.get("local_motion_checked", False))
        if (
            bool(request.get("require_local_motion_interface", False))
            or not dry_run
        ) and not local_motion_checked:
            raise RuntimeError(
                "preplanned chunk rejected: LocalMotion CuRobo/lowpass/cubic gate was not certified"
            )
        control_hz = max(0.1, float(request["control_hz"]))
        cached_openings = request.get("cached_gripper_openings")
        if cached_openings is not None:
            if not isinstance(cached_openings, dict) or set(cached_openings) != {"left", "right"}:
                raise ValueError("cached_gripper_openings must contain exactly left and right")
            cached_openings = {
                side: float(np.clip(float(cached_openings[side]), 0.0, 1.0)) for side in ("left", "right")
            }
        limits = np.asarray(self.robot["joint_limits_deg"], dtype=np.float64)
        started_total = time.monotonic()
        safe_actions: list[list[float]] = []
        prevalidate_started = time.monotonic()
        for action in actions:
            action_np = np.asarray(action, dtype=np.float64)
            if action_np.shape != (16,) or not np.all(np.isfinite(action_np)):
                raise ValueError(f"invalid preplanned action, expected finite [16], got {action_np.shape}")
            left = np.rad2deg(action_np[:7])
            right = np.rad2deg(action_np[8:15])
            if np.any(left < limits[:, 0]) or np.any(left > limits[:, 1]):
                raise RuntimeError(f"left preplanned target exceeds configured joint limits: {left.tolist()}")
            if np.any(right < limits[:, 0]) or np.any(right > limits[:, 1]):
                raise RuntimeError(f"right preplanned target exceeds configured joint limits: {right.tolist()}")
            safe_actions.append(action_np.astype(float).tolist())

        prevalidate_sec = time.monotonic() - prevalidate_started
        started = time.monotonic()
        action_timings: list[dict[str, float]] = []
        for index, action in enumerate(safe_actions, start=1):
            action_started = time.monotonic()
            left_servoj_sec = 0.0
            right_servoj_sec = 0.0
            left_gripper_command_sec = 0.0
            right_gripper_command_sec = 0.0
            if not dry_run:
                servo_timing = self._send_local_motion_point(
                    np.rad2deg(action[:7]),
                    np.rad2deg(action[8:15]),
                    context="execute_preplanned_chunk",
                )
                left_servoj_sec = servo_timing["left_servoj_sec"]
                right_servoj_sec = servo_timing["right_servoj_sec"]
                if cached_openings is None:
                    left_gripper_started = time.monotonic()
                    self._set_gripper_from_action("left", action[7])
                    left_gripper_command_sec = time.monotonic() - left_gripper_started
                    right_gripper_started = time.monotonic()
                    self._set_gripper_from_action("right", action[15])
                    right_gripper_command_sec = time.monotonic() - right_gripper_started
            target_time = started + index / control_hz
            sleep_started = time.monotonic()
            time.sleep(max(0.0, target_time - sleep_started))
            action_timings.append({
                "left_servoj_sec": left_servoj_sec,
                "right_servoj_sec": right_servoj_sec,
                "left_gripper_command_sec": left_gripper_command_sec,
                "right_gripper_command_sec": right_gripper_command_sec,
                "control_sleep_sec": time.monotonic() - sleep_started,
                "send_cycle_sec": time.monotonic() - action_started,
            })
        state_started = time.monotonic()
        left_gripper_read_sec = 0.0
        right_gripper_read_sec = 0.0
        if cached_openings is None:
            # Keep one gripper-feedback thread.  It owns both serial reads,
            # while this thread performs the independent NRC joint reads.
            gripper_future = self.gripper_feedback_executor.submit(self._read_gripper_openings)
            left_joint_started = time.monotonic()
            left = self._joints_deg("left")
            left_joint_read_sec = time.monotonic() - left_joint_started
            right_joint_started = time.monotonic()
            right = self._joints_deg("right")
            right_joint_read_sec = time.monotonic() - right_joint_started
            left_opening, right_opening, gripper_timing = gripper_future.result()
            left_gripper_read_sec = gripper_timing["left_gripper_read_sec"]
            right_gripper_read_sec = gripper_timing["right_gripper_read_sec"]
        else:
            left_joint_started = time.monotonic()
            left = self._joints_deg("left")
            left_joint_read_sec = time.monotonic() - left_joint_started
            right_joint_started = time.monotonic()
            right = self._joints_deg("right")
            right_joint_read_sec = time.monotonic() - right_joint_started
            left_opening = cached_openings["left"]
            right_opening = cached_openings["right"]
        state_after = [*(np.deg2rad(left).tolist()), float(left_opening), *(np.deg2rad(right).tolist()), float(right_opening)]
        return {
            "executed": safe_actions,
            "state_after": state_after,
            "timing_sec": {
                "prevalidate_sec": prevalidate_sec,
                "send_actions": action_timings,
                "state_after_left_joint_read_sec": left_joint_read_sec,
                "state_after_right_joint_read_sec": right_joint_read_sec,
                "state_after_left_gripper_read_sec": left_gripper_read_sec,
                "state_after_right_gripper_read_sec": right_gripper_read_sec,
                "state_after_gripper_feedback_skipped": cached_openings is not None,
                "state_after_gripper_feedback_parallel": cached_openings is None,
                "state_after_total_sec": time.monotonic() - state_started,
                "total_sec": time.monotonic() - started_total,
            },
        }

    def initialize_grippers(self) -> dict[str, Any]:
        """Exercise both Pika grippers before a live inference rollout."""
        settings = self.config["grippers"]
        if bool(settings.get("initialize_left_close_first", False)):
            target = int(settings["opening_closed"])
            print(
                f"gripper initialization: close left gripper first (target={target})",
                file=sys.stderr,
                flush=True,
            )
            self.grippers["left"].set_opening(target)
            time.sleep(max(0.0, float(settings.get("initialize_left_close_wait_sec", 1.0))))
        sequence = (
            ("open", int(settings["opening_open"]), float(settings.get("initialize_open_wait_sec", 1.0))),
            ("close", int(settings["opening_closed"]), float(settings.get("initialize_close_wait_sec", 1.0))),
            ("open", int(settings["opening_open"]), float(settings.get("initialize_final_open_wait_sec", 1.0))),
        )
        for label, target, wait_sec in sequence:
            print(f"gripper initialization: {label} both grippers (target={target})", file=sys.stderr, flush=True)
            for side in ("left", "right"):
                self.grippers[side].set_opening(target)
            time.sleep(max(0.0, wait_sec))
        return {"state": self.state()}

    def set_manual_grippers(self, request: dict[str, Any]) -> dict[str, Any]:
        """Apply an explicit keyboard/manual gripper target, never a policy target."""
        targets = request.get("targets")
        if not isinstance(targets, dict) or not targets:
            raise ValueError("manual gripper command requires non-empty targets mapping")
        settings = self.config["grippers"]
        close_hold_sec = max(0.0, float(settings.get("manual_close_hold_sec", 3.0)))
        close_repeat_hz = max(0.1, float(settings.get("manual_close_repeat_hz", 10.0)))
        close_results: dict[str, int] = {}
        for side, normalized in targets.items():
            if side not in ("left", "right"):
                raise ValueError(f"unknown gripper side: {side}")
            value = float(normalized)
            if not np.isfinite(value):
                raise ValueError(f"{side} manual gripper target is not finite")
            if value > 0.5:
                # Opening is intentionally immediate: a long repeat is only useful while gripping.
                self._set_gripper_from_action(side, value, force=True)
                continue

            # Re-send close commands for the configured hold window.  This bypasses the
            # normal deadband, which otherwise suppresses identical manual-close targets.
            deadline = time.monotonic() + close_hold_sec
            sent = 0
            while True:
                self._set_gripper_from_action(side, value, force=True)
                sent += 1
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    break
                time.sleep(min(1.0 / close_repeat_hz, remaining))
            close_results[side] = sent
        return {"state": self.state(), "manual_close_commands_sent": close_results}

    def close_hold(self, request: dict[str, Any]) -> dict[str, Any]:
        """Freeze both arms and repeatedly send close targets while monitoring Pika feedback.

        Accepts:
          close_sides: list of "left"/"right"
          close_target_normalized: float in [0, 1] — the raw target sent to the gripper
          close_complete_raw: float — feedback raw value threshold for "closed"
          min_hold_sec: float — minimum continuous close-command time before accepting completion
          timeout_sec: float — stop and report timeout after this many seconds (0 = wait forever)
          control_hz: float — servoJ + gripper command rate
        """
        close_sides: list[str] = request["close_sides"]
        if not isinstance(close_sides, list) or not close_sides:
            raise ValueError("close_sides must be a non-empty list")
        for side in close_sides:
            if side not in ("left", "right"):
                raise ValueError(f"unknown close_hold side: {side}")
        close_target = float(np.clip(float(request["close_target_normalized"]), 0.0, 1.0))
        close_complete_raw = float(request["close_complete_raw"])
        min_hold_sec = max(0.0, float(request["min_hold_sec"]))
        timeout_sec = max(0.0, float(request["timeout_sec"]))
        control_hz = max(0.1, float(request["control_hz"]))
        period = 1.0 / control_hz

        # Read frozen joint positions once.
        frozen_left = np.asarray(self._joints_deg("left"), dtype=np.float64)
        frozen_right = np.asarray(self._joints_deg("right"), dtype=np.float64)

        settings = self.config["grippers"]
        closed_raw = float(settings["opening_closed"])
        open_raw = float(settings["opening_open"])
        raw_target = round(closed_raw + close_target * (open_raw - closed_raw))

        started = time.monotonic()
        deadline = time.perf_counter()
        sent = 0
        feedback_satisfied_since: float | None = None
        final_openings: dict[str, float] = {}
        read_timings: list[dict[str, float]] = []
        outcome = "timeout"

        while True:
            # Keep both arms at the frozen pose.
            if not bool(request.get("dry_run", False)):
                servo_timing = self._send_local_motion_point(
                    frozen_left, frozen_right, context="close_hold"
                )
                left_servo_sec = servo_timing["left_servoj_sec"]
                right_servo_sec = servo_timing["right_servoj_sec"]
            else:
                left_servo_sec = right_servo_sec = 0.0

            # Send close commands, bypassing the deadband.
            gripper_cmd_started = time.monotonic()
            gripper_cmd_secs: dict[str, float] = {}
            for side in close_sides:
                side_started = time.monotonic()
                self.grippers[side].set_opening(raw_target)
                self.grippers[side].last_target = raw_target
                gripper_cmd_secs[side] = time.monotonic() - side_started
            gripper_cmd_total_sec = time.monotonic() - gripper_cmd_started
            sent += 1

            # Read gripper openings.
            read_started = time.monotonic()
            left_opening, right_opening, gripper_timing = self._read_gripper_openings()
            read_total_sec = time.monotonic() - read_started

            elapsed = time.monotonic() - started
            final_openings = {"left": left_opening * 1000.0, "right": right_opening * 1000.0}
            all_closed = all(
                final_openings[side] <= close_complete_raw for side in close_sides
            )

            read_timings.append({
                "elapsed_sec": elapsed,
                "left_opening_raw": final_openings["left"],
                "right_opening_raw": final_openings["right"],
                "left_servo_sec": left_servo_sec,
                "right_servo_sec": right_servo_sec,
                **{f"{side}_gripper_cmd_sec": gripper_cmd_secs.get(side, 0.0) for side in ("left", "right")},
                "gripper_cmd_total_sec": gripper_cmd_total_sec,
                "feedback_read_sec": read_total_sec,
                "all_closed": all_closed,
            })

            if all_closed:
                if feedback_satisfied_since is None:
                    feedback_satisfied_since = elapsed
                if elapsed - feedback_satisfied_since >= min_hold_sec:
                    outcome = "closed"
                    break
            else:
                feedback_satisfied_since = None

            if timeout_sec > 0.0 and elapsed >= timeout_sec:
                outcome = "timeout"
                break

            deadline += period
            sleep_t = deadline - time.perf_counter()
            if sleep_t > 0.0:
                time.sleep(sleep_t)
            else:
                deadline = time.perf_counter()

        return {
            "completed": outcome == "closed",
            "outcome": outcome,
            "elapsed_sec": time.monotonic() - started,
            "close_commands_sent": sent,
            "frozen_left_deg": frozen_left.tolist(),
            "frozen_right_deg": frozen_right.tolist(),
            "final_openings_raw": final_openings,
            "timing_sec": {
                "iterations": read_timings,
                "total_sec": time.monotonic() - started,
            },
        }

    # ── Streaming mode ───────────────────────────────────────────────────
    # start_streaming  → kick off a background thread that continuously sends
    #                    servoJ at control_hz from a thread-safe queue.
    # enqueue_streaming_actions → push pre-validated joint actions into the
    #                              streaming queue without blocking.
    # stop_streaming   → drain remaining actions in the queue, stop the
    #                    background thread, and return the final measured state.

    def start_streaming(self, request: dict[str, Any]) -> dict[str, Any]:
        if self._streaming_thread is not None:
            raise RuntimeError("streaming mode is already active")
        control_hz = max(0.1, float(request["control_hz"]))
        dry_run = bool(request["dry_run"])
        self._streaming_requires_local_motion = bool(
            request.get("require_local_motion_interface", False)
        )
        if not dry_run and not self._streaming_requires_local_motion:
            raise RuntimeError(
                "live streaming requires the LocalMotion CuRobo/lowpass/cubic interface"
            )
        cached_openings = request.get("cached_gripper_openings")
        if cached_openings is not None:
            if not isinstance(cached_openings, dict) or set(cached_openings) != {"left", "right"}:
                raise ValueError("cached_gripper_openings must contain exactly left and right")
            self._streaming_cached_gripper = {
                side: float(np.clip(float(cached_openings[side]), 0.0, 1.0))
                for side in ("left", "right")
            }
        else:
            self._streaming_cached_gripper = None
        self._streaming_async_gripper = bool(request.get("async_gripper", False))
        self._streaming_gripper_target = None
        self._streaming_gripper_stop.clear()
        self._streaming_gripper_event.clear()
        self._streaming_tick_count = 0
        self._streaming_late_tick_count = 0
        self._streaming_max_late_sec = 0.0
        self._streaming_empty_tick_count = 0
        self._streaming_empty_streak = 0
        self._streaming_max_empty_streak = 0
        self._streaming_feedback_hz = max(
            0.0, float(request.get("state_feedback_hz", 0.0))
        )
        with self._streaming_feedback_lock:
            self._streaming_feedback_state = None
            self._streaming_feedback_monotonic = 0.0
            self._streaming_feedback_sample_count = 0
            self._streaming_feedback_error_count = 0
            self._streaming_feedback_last_error = None
        self._streaming_feedback_stop.clear()
        self._streaming_stop.clear()
        # Drain any stale items.
        while not self._streaming_queue.empty():
            try:
                self._streaming_queue.get_nowait()
            except queue.Empty:
                break
        if self._streaming_async_gripper and not dry_run:
            self._streaming_gripper_thread = threading.Thread(
                target=self._streaming_gripper_loop,
                name="pika-streaming",
                daemon=True,
            )
            self._streaming_gripper_thread.start()
        if self._streaming_feedback_hz > 0.0:
            self._streaming_feedback_thread = threading.Thread(
                target=self._streaming_feedback_loop,
                args=(self._streaming_feedback_hz,),
                name="sdk-feedback-cache",
                daemon=True,
            )
            self._streaming_feedback_thread.start()
        self._streaming_thread = threading.Thread(
            target=self._streaming_loop,
            args=(control_hz, dry_run),
            name="sdk-streaming",
            daemon=True,
        )
        self._streaming_thread.start()
        return {
            "status": "streaming_started",
            "control_hz": control_hz,
            "async_gripper": self._streaming_async_gripper,
            "state_feedback_hz": self._streaming_feedback_hz,
            "requires_local_motion_interface": self._streaming_requires_local_motion,
        }

    def _streaming_feedback_loop(self, feedback_hz: float) -> None:
        """Refresh measured state without blocking the action producer."""
        period = 1.0 / max(0.1, float(feedback_hz))
        next_t = time.perf_counter()
        while not self._streaming_feedback_stop.is_set():
            try:
                measured = self.state()
                sampled_at = time.monotonic()
                with self._streaming_feedback_lock:
                    self._streaming_feedback_state = list(measured)
                    self._streaming_feedback_monotonic = sampled_at
                    self._streaming_feedback_sample_count += 1
                    self._streaming_feedback_last_error = None
            except Exception as exc:
                with self._streaming_feedback_lock:
                    self._streaming_feedback_error_count += 1
                    self._streaming_feedback_last_error = f"{type(exc).__name__}: {exc}"
                print(
                    f"[streaming] feedback sampling failed: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
            next_t += period
            wait_sec = next_t - time.perf_counter()
            if wait_sec < -period:
                next_t = time.perf_counter() + period
                wait_sec = period
            self._streaming_feedback_stop.wait(timeout=max(0.0, wait_sec))

    def _publish_streaming_gripper_target(self, action: list[float]) -> None:
        if self._streaming_cached_gripper is not None:
            target = dict(self._streaming_cached_gripper)
        else:
            target = {"left": float(action[7]), "right": float(action[15])}
        with self._streaming_gripper_lock:
            self._streaming_gripper_target = target
        self._streaming_gripper_event.set()

    def _streaming_gripper_loop(self) -> None:
        """Send only the newest gripper target, never delaying servoJ ticks."""
        while not self._streaming_gripper_stop.is_set():
            self._streaming_gripper_event.wait(timeout=0.1)
            if self._streaming_gripper_stop.is_set():
                break
            if not self._streaming_gripper_event.is_set():
                continue
            self._streaming_gripper_event.clear()
            with self._streaming_gripper_lock:
                target = None if self._streaming_gripper_target is None else dict(self._streaming_gripper_target)
            if target is None:
                continue
            try:
                self._set_gripper_from_action("left", target["left"])
                self._set_gripper_from_action("right", target["right"])
            except Exception as exc:
                print(f"[streaming] gripper command failed: {exc}", file=sys.stderr, flush=True)

    def _streaming_loop(self, control_hz: float, dry_run: bool) -> None:
        period = 1.0 / control_hz
        next_t = time.perf_counter()
        while not self._streaming_stop.is_set() or not self._streaming_queue.empty():
            try:
                action = self._streaming_queue.get(timeout=max(0.0005, period * 0.1))
                self._streaming_last_action = action
                self._streaming_empty_streak = 0
            except queue.Empty:
                if self._streaming_stop.is_set():
                    break
                action = self._streaming_last_action
                if action is not None:
                    self._streaming_empty_tick_count += 1
                    self._streaming_empty_streak += 1
                    self._streaming_max_empty_streak = max(
                        self._streaming_max_empty_streak,
                        self._streaming_empty_streak,
                    )

            if action is None:
                # No action has ever been enqueued — skip this tick.
                target = next_t
                sleep_t = target - time.perf_counter()
                if sleep_t > 0.0:
                    time.sleep(sleep_t)
                next_t += period
                continue

            if not dry_run:
                try:
                    left_deg = np.rad2deg(np.asarray(action[:7], dtype=np.float64)).round(3).tolist()
                    right_deg = np.rad2deg(np.asarray(action[8:15], dtype=np.float64)).round(3).tolist()
                except Exception:
                    # Malformed action — skip.
                    target = next_t
                    sleep_t = target - time.perf_counter()
                    if sleep_t > 0.0:
                        time.sleep(sleep_t)
                    next_t += period
                    continue
                try:
                    self._send_local_motion_point(
                        left_deg, right_deg, context="streaming"
                    )
                except Exception as exc:
                    # Don't crash the streaming thread — log and continue.
                    print(
                        f"[streaming] LocalMotion send failed: {exc}",
                        file=sys.stderr, flush=True,
                    )
                if self._streaming_async_gripper:
                    self._publish_streaming_gripper_target(action)
                elif self._streaming_cached_gripper is not None:
                    self._set_gripper_from_action("left", self._streaming_cached_gripper["left"])
                    self._set_gripper_from_action("right", self._streaming_cached_gripper["right"])
                else:
                    self._set_gripper_from_action("left", float(action[7]))
                    self._set_gripper_from_action("right", float(action[15]))

            # Pace at control_hz.
            next_t += period
            now = time.perf_counter()
            self._streaming_tick_count += 1
            late_sec = max(0.0, now - next_t)
            if late_sec > 0.0:
                self._streaming_late_tick_count += 1
                self._streaming_max_late_sec = max(self._streaming_max_late_sec, late_sec)
            if next_t < now - period:
                # Drifted more than one period behind — reset.
                next_t = now + period
            elif next_t > now:
                time.sleep(next_t - now)

    def enqueue_streaming_actions(self, request: dict[str, Any]) -> dict[str, Any]:
        actions = request["actions"]
        if not isinstance(actions, list) or not actions:
            raise ValueError("enqueue_streaming_actions requires non-empty actions list")
        if self._streaming_requires_local_motion and not bool(
            request.get("local_motion_checked", False)
        ):
            raise RuntimeError(
                "streaming actions rejected: LocalMotion CuRobo/lowpass/cubic gate was not certified"
            )
        for action in actions:
            arr = np.asarray(action, dtype=np.float64)
            if arr.shape != (16,) or not np.all(np.isfinite(arr)):
                raise ValueError(f"invalid streaming action shape {arr.shape}")
            self._streaming_queue.put(arr.tolist())
        return {"enqueued": len(actions), "queue_size": self._streaming_queue.qsize()}

    def streaming_queue_size(self, _request: dict[str, Any]) -> dict[str, Any]:
        """Return the current streaming queue level (no hardware access)."""
        return {"queue_size": self._streaming_queue.qsize()}

    def streaming_status(self, _request: dict[str, Any]) -> dict[str, Any]:
        """Return queue level and the last dequeued target without hardware I/O."""
        with self._streaming_feedback_lock:
            feedback_state = (
                None
                if self._streaming_feedback_state is None
                else list(self._streaming_feedback_state)
            )
            feedback_monotonic = self._streaming_feedback_monotonic
            feedback_sample_count = self._streaming_feedback_sample_count
            feedback_error_count = self._streaming_feedback_error_count
            feedback_last_error = self._streaming_feedback_last_error
        return {
            "queue_size": self._streaming_queue.qsize(),
            "last_action": None if self._streaming_last_action is None else list(self._streaming_last_action),
            "async_gripper": self._streaming_async_gripper,
            "tick_count": self._streaming_tick_count,
            "late_tick_count": self._streaming_late_tick_count,
            "max_late_ms": self._streaming_max_late_sec * 1000.0,
            "empty_tick_count": self._streaming_empty_tick_count,
            "current_empty_streak": self._streaming_empty_streak,
            "max_empty_streak": self._streaming_max_empty_streak,
            "feedback_state": feedback_state,
            "feedback_sample_count": feedback_sample_count,
            "feedback_age_sec": (
                None
                if feedback_state is None
                else max(0.0, time.monotonic() - feedback_monotonic)
            ),
            "feedback_error_count": feedback_error_count,
            "feedback_last_error": feedback_last_error,
        }

    def clear_streaming_actions(self, _request: dict[str, Any]) -> dict[str, Any]:
        """Discard only pending targets while keeping the 100 Hz writer alive.

        The DAgger bridge calls this at a human/policy ownership edge.  The
        currently dequeued target may finish, but no older policy target can be
        sent on a later tick.  The last sent target is returned as the safe
        command-chain rebase point.
        """
        if self._streaming_thread is None:
            raise RuntimeError("streaming mode is not active")
        drained = 0
        while True:
            try:
                self._streaming_queue.get_nowait()
                drained += 1
            except queue.Empty:
                break
        return {
            "drained": drained,
            "queue_size": self._streaming_queue.qsize(),
            "last_action": (
                None
                if self._streaming_last_action is None
                else list(self._streaming_last_action)
            ),
        }

    def stop_streaming(self, _request: dict[str, Any]) -> dict[str, Any]:
        self._streaming_stop.set()
        self._streaming_feedback_stop.set()
        self._streaming_gripper_stop.set()
        self._streaming_gripper_event.set()
        if self._streaming_thread is not None:
            self._streaming_thread.join(timeout=5.0)
            self._streaming_thread = None
        if self._streaming_gripper_thread is not None:
            self._streaming_gripper_thread.join(timeout=2.0)
            self._streaming_gripper_thread = None
        if self._streaming_feedback_thread is not None:
            self._streaming_feedback_thread.join(timeout=2.0)
            self._streaming_feedback_thread = None
        timing = {
            "tick_count": self._streaming_tick_count,
            "late_tick_count": self._streaming_late_tick_count,
            "max_late_ms": self._streaming_max_late_sec * 1000.0,
            "empty_tick_count": self._streaming_empty_tick_count,
            "max_empty_streak": self._streaming_max_empty_streak,
            "feedback_sample_count": self._streaming_feedback_sample_count,
            "feedback_error_count": self._streaming_feedback_error_count,
        }
        self._streaming_cached_gripper = None
        self._streaming_async_gripper = False
        self._streaming_requires_local_motion = False
        self._streaming_gripper_target = None
        self._streaming_last_action = None
        self._streaming_feedback_hz = 0.0
        # Drain any leftover actions.
        while not self._streaming_queue.empty():
            try:
                self._streaming_queue.get_nowait()
            except queue.Empty:
                break
        return {"state": self.state(), "status": "streaming_stopped", "timing": timing}

    def execute_chunk(self, request: dict[str, Any]) -> dict[str, Any]:
        actions = request["actions"]
        if not actions:
            raise ValueError("empty action chunk")
        control_hz = max(0.1, float(request["control_hz"]))
        max_step_deg = float(request["max_joint_step_deg"])
        dry_run = bool(request["dry_run"])
        if not dry_run:
            raise RuntimeError(
                "legacy execute_chunk live motion is disabled; use the certified "
                "execute_preplanned_chunk LocalMotion path"
            )
        apply_gripper = bool(request["apply_gripper"])
        executed: list[list[float]] = []
        started = time.monotonic()
        for action in actions:
            left, right, safe_action = self._safe_targets(action, max_step_deg)
            if not dry_run:
                self._send_local_motion_point(left, right, context="execute_chunk")
                if apply_gripper:
                    self._set_gripper_from_action("left", safe_action[7])
                    self._set_gripper_from_action("right", safe_action[15])
            executed.append(safe_action)
            target_time = started + len(executed) / control_hz
            time.sleep(max(0.0, target_time - time.monotonic()))
        return {"executed": executed, "state_after": self.state()}

    def shutdown(self) -> None:
        # Stop streaming before closing hardware.
        self._streaming_stop.set()
        self._streaming_feedback_stop.set()
        if self._streaming_thread is not None:
            self._streaming_thread.join(timeout=3.0)
            self._streaming_thread = None
        self._streaming_gripper_stop.set()
        self._streaming_gripper_event.set()
        if self._streaming_gripper_thread is not None:
            self._streaming_gripper_thread.join(timeout=2.0)
            self._streaming_gripper_thread = None
        if self._streaming_feedback_thread is not None:
            self._streaming_feedback_thread.join(timeout=2.0)
            self._streaming_feedback_thread = None
        self.gripper_feedback_executor.shutdown(wait=True, cancel_futures=True)
        for gripper in self.grippers.values():
            try:
                gripper.close()
            except Exception:
                pass
        self.grippers.clear()
        for arm in self.arms.values():
            try:
                self.nrc.close_servoJ(arm.servo_fd)
            except Exception:
                pass
            for fd in (arm.servo_fd, arm.ctrl_fd):
                try:
                    self.nrc.disconnect_robot(fd)
                except Exception:
                    pass
        self.arms.clear()


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args()
    worker = HardwareWorker(load_config(args.config))
    try:
        for raw_line in sys.stdin:
            request: dict[str, Any] = {}
            try:
                request = json.loads(raw_line)
                command = request["command"]
                if command == "init":
                    result = worker.init()
                elif command == "state":
                    result = {"state": worker.state()}
                elif command == "execute_chunk":
                    result = worker.execute_chunk(request)
                elif command == "preview_action":
                    result = worker.preview_action(request)
                elif command == "preview_planned_chunk":
                    result = worker.preview_planned_chunk(request)
                elif command == "execute_preplanned_chunk":
                    result = worker.execute_preplanned_chunk(request)
                elif command == "initialize_grippers":
                    result = worker.initialize_grippers()
                elif command == "set_manual_grippers":
                    result = worker.set_manual_grippers(request)
                elif command == "close_hold":
                    result = worker.close_hold(request)
                elif command == "start_streaming":
                    result = worker.start_streaming(request)
                elif command == "enqueue_streaming_actions":
                    result = worker.enqueue_streaming_actions(request)
                elif command == "streaming_queue_size":
                    result = worker.streaming_queue_size(request)
                elif command == "streaming_status":
                    result = worker.streaming_status(request)
                elif command == "clear_streaming_actions":
                    result = worker.clear_streaming_actions(request)
                elif command == "stop_streaming":
                    result = worker.stop_streaming(request)
                elif command == "shutdown":
                    worker.shutdown()
                    result = {}
                else:
                    raise ValueError(f"unknown command: {command}")
                response = {"id": request.get("id"), "ok": True, "result": result}
            except Exception as exc:
                response = {"id": request.get("id"), "ok": False, "error": str(exc)}
            print(json.dumps(response), flush=True)
    finally:
        worker.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
