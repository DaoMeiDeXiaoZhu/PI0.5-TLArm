#!/usr/bin/env python3
"""Arms-only Python-3.10 SDK worker for replay and capture LocalMotion.

This worker deliberately does not open either Pika serial port.  The existing
VR/capture gripper drivers remain the sole gripper owners, while this process
is the sole NRC servoJ writer for both arms.
"""

from __future__ import annotations

import argparse
import json
import queue
import sys
import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np

from tcb705_dual_sdk_infer.common import load_config


@dataclass
class Arm:
    ctrl_fd: int
    servo_fd: int


class ArmLocalMotionWorker:
    def __init__(self, config: dict[str, Any]) -> None:
        self.robot = config["robot"]
        sys.path.insert(0, self.robot["sdk_dir"])
        import nrc_interface as nrc  # type: ignore

        self.nrc = nrc
        self.arms: dict[str, Arm] = {}
        self._queue: queue.Queue[list[float]] = queue.Queue()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._feedback_thread: threading.Thread | None = None
        self._feedback_lock = threading.Lock()
        self._feedback_sample: dict[str, Any] | None = None
        self._feedback_seq = 0
        self._feedback_tick_count = 0
        self._feedback_error_count = 0
        self._feedback_max_late_sec = 0.0
        self._last_action: list[float] | None = None
        self._tick_count = 0
        self._late_tick_count = 0
        self._max_late_sec = 0.0

    def _joints_deg(self, side: str) -> list[float]:
        position = self.nrc.VectorDouble(7)
        ret = self.nrc.get_current_position(self.arms[side].ctrl_fd, 0, position)
        if ret != self.nrc.SUCCESS:
            raise RuntimeError(f"{side} get_current_position failed: {ret}")
        return [float(position[index]) for index in range(7)]

    def _init_arm(self, side: str) -> list[float]:
        settings = self.robot[side]
        ctrl_fd = self.nrc.connect_robot(settings["ip"], "6001")
        servo_fd = self.nrc.connect_robot(settings["ip"], "7000")
        if ctrl_fd <= 0 or servo_fd <= 0:
            raise RuntimeError(
                f"{side} TCB705 connection failed: ctrl={ctrl_fd}, servo={servo_fd}"
            )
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
            self.nrc.open_servoJ(
                servo_fd,
                self.robot["vmax"],
                self.robot["amax"],
                self.robot["jmax"],
            )
            self.arms[side] = Arm(ctrl_fd=ctrl_fd, servo_fd=servo_fd)
            return self._joints_deg(side)
        except Exception:
            self.nrc.disconnect_robot(servo_fd)
            self.nrc.disconnect_robot(ctrl_fd)
            raise

    def init(self) -> dict[str, Any]:
        joints = {side: self._init_arm(side) for side in ("left", "right")}
        sample = self._read_and_store_feedback()
        return {"joints_deg": joints, **sample}

    def _read_feedback(self) -> dict[str, Any]:
        started_ns = time.time_ns()
        left = np.deg2rad(self._joints_deg("left")).tolist()
        right = np.deg2rad(self._joints_deg("right")).tolist()
        finished_ns = time.time_ns()
        return {
            "state": [*left, 1.0, *right, 1.0],
            # The two arms are read sequentially.  The midpoint is the least
            # biased timestamp for the resulting dual-arm sample.
            "sample_time_unix_ns": (started_ns + finished_ns) // 2,
            "sample_span_ns": finished_ns - started_ns,
        }

    def _read_and_store_feedback(self) -> dict[str, Any]:
        sample = self._read_feedback()
        with self._feedback_lock:
            self._feedback_seq += 1
            stored = {
                **sample,
                "feedback_seq": self._feedback_seq,
            }
            self._feedback_sample = stored
            return {
                **stored,
                "state": list(stored["state"]),
            }

    def state_sample(self) -> dict[str, Any]:
        """Return the latest real encoder sample without touching the SDK."""
        with self._feedback_lock:
            sample = self._feedback_sample
            if sample is not None:
                return {**sample, "state": list(sample["state"])}
        # Initialization and post-stop callers still receive a real sample.
        # During streaming the feedback thread populates this cache before the
        # ROS publisher begins polling it.
        return self._read_and_store_feedback()

    def state(self) -> list[float]:
        return list(self.state_sample()["state"])

    def _send_certified_point(self, action: list[float]) -> None:
        values = np.asarray(action, dtype=np.float64)
        if values.shape != (16,) or not np.all(np.isfinite(values)):
            raise ValueError(f"invalid certified LocalMotion action: {values.shape}")
        limits = np.asarray(self.robot["joint_limits_deg"], dtype=np.float64)
        left = np.rad2deg(values[:7])
        right = np.rad2deg(values[8:15])
        for side, target in (("left", left), ("right", right)):
            if np.any(target < limits[:, 0]) or np.any(target > limits[:, 1]):
                raise RuntimeError(
                    f"{side} certified LocalMotion target exceeds limits: {target.tolist()}"
                )
        left_ret = self.nrc.set_servoJ_pos(
            self.arms["left"].servo_fd, left.round(3).tolist()
        )
        right_ret = self.nrc.set_servoJ_pos(
            self.arms["right"].servo_fd, right.round(3).tolist()
        )
        if left_ret != self.nrc.SUCCESS or right_ret != self.nrc.SUCCESS:
            raise RuntimeError(
                f"LocalMotion servoJ failed: left={left_ret}, right={right_ret}"
            )

    def start_streaming(self, request: dict[str, Any]) -> dict[str, Any]:
        if self._thread is not None or self._feedback_thread is not None:
            raise RuntimeError("streaming already active")
        if not bool(request.get("require_local_motion_interface", False)):
            raise RuntimeError("arms-only live stream requires LocalMotion certification")
        control_hz = max(1.0, float(request["control_hz"]))
        feedback_hz = max(1.0, float(request.get("feedback_hz", control_hz)))
        dry_run = bool(request["dry_run"])
        self._stop.clear()
        self._last_action = None
        self._tick_count = 0
        self._late_tick_count = 0
        self._max_late_sec = 0.0
        self._feedback_tick_count = 0
        self._feedback_error_count = 0
        self._feedback_max_late_sec = 0.0
        # Refresh once synchronously before either periodic thread starts, so
        # the first published sample cannot be stale from initialization.
        self._read_and_store_feedback()
        self._thread = threading.Thread(
            target=self._streaming_loop,
            args=(control_hz, dry_run),
            name="arm-local-motion-stream",
            daemon=True,
        )
        self._feedback_thread = threading.Thread(
            target=self._feedback_loop,
            args=(feedback_hz,),
            name="arm-sdk-feedback",
            daemon=True,
        )
        self._thread.start()
        self._feedback_thread.start()
        return {
            "status": "streaming_started",
            "control_hz": control_hz,
            "feedback_hz": feedback_hz,
        }

    def enqueue(self, request: dict[str, Any]) -> dict[str, Any]:
        if not bool(request.get("local_motion_checked", False)):
            raise RuntimeError("uncertified LocalMotion point rejected")
        actions = request.get("actions")
        if not isinstance(actions, list) or not actions:
            raise ValueError("actions must be a non-empty list")
        for action in actions:
            values = np.asarray(action, dtype=np.float64)
            if values.shape != (16,) or not np.all(np.isfinite(values)):
                raise ValueError(f"invalid LocalMotion action: {values.shape}")
            self._queue.put(values.astype(float).tolist())
        return {"enqueued": len(actions), "queue_size": self._queue.qsize()}

    def _streaming_loop(self, control_hz: float, dry_run: bool) -> None:
        period = 1.0 / control_hz
        next_t = time.perf_counter()
        while not self._stop.is_set() or not self._queue.empty():
            try:
                action = self._queue.get(timeout=max(0.0005, period * 0.1))
                self._last_action = action
            except queue.Empty:
                action = self._last_action
            if action is not None and not dry_run:
                try:
                    self._send_certified_point(action)
                except Exception as exc:
                    print(
                        f"[arm-local-motion] send failed: {exc}",
                        file=sys.stderr,
                        flush=True,
                    )
            next_t += period
            now = time.perf_counter()
            self._tick_count += 1
            late = max(0.0, now - next_t)
            if late > 0.0:
                self._late_tick_count += 1
                self._max_late_sec = max(self._max_late_sec, late)
            if next_t < now - period:
                next_t = now + period
            elif next_t > now:
                time.sleep(next_t - now)

    def _feedback_loop(self, feedback_hz: float) -> None:
        """Sample both real arm encoders independently of ROS/control RPCs."""
        period = 1.0 / feedback_hz
        next_t = time.perf_counter()
        while not self._stop.is_set():
            try:
                self._read_and_store_feedback()
            except Exception as exc:
                self._feedback_error_count += 1
                print(
                    f"[arm-local-motion] feedback read failed: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
            next_t += period
            now = time.perf_counter()
            self._feedback_tick_count += 1
            late = max(0.0, now - next_t)
            if late > 0.0:
                self._feedback_max_late_sec = max(
                    self._feedback_max_late_sec, late
                )
            if next_t < now - period:
                next_t = now + period
            wait_sec = max(0.0, next_t - time.perf_counter())
            if self._stop.wait(wait_sec):
                break

    def status(self) -> dict[str, Any]:
        return {
            "queue_size": self._queue.qsize(),
            "tick_count": self._tick_count,
            "late_tick_count": self._late_tick_count,
            "max_late_ms": self._max_late_sec * 1000.0,
            "feedback_tick_count": self._feedback_tick_count,
            "feedback_error_count": self._feedback_error_count,
            "feedback_max_late_ms": self._feedback_max_late_sec * 1000.0,
            "feedback_seq": self.state_sample()["feedback_seq"],
        }

    def stop_streaming(self) -> dict[str, Any]:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=5.0)
            self._thread = None
        if self._feedback_thread is not None:
            self._feedback_thread.join(timeout=5.0)
            self._feedback_thread = None
        while not self._queue.empty():
            try:
                self._queue.get_nowait()
            except queue.Empty:
                break
        sample = self._read_and_store_feedback()
        return {"status": "streaming_stopped", **sample}

    def shutdown(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3.0)
            self._thread = None
        if self._feedback_thread is not None:
            self._feedback_thread.join(timeout=3.0)
            self._feedback_thread = None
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
    worker = ArmLocalMotionWorker(load_config(args.config))
    try:
        for line in sys.stdin:
            request: dict[str, Any] = {}
            try:
                request = json.loads(line)
                command = request.get("command")
                if command == "init":
                    result = worker.init()
                elif command == "state":
                    result = worker.state_sample()
                elif command == "start_streaming":
                    result = worker.start_streaming(request)
                elif command == "enqueue":
                    result = worker.enqueue(request)
                elif command == "status":
                    result = worker.status()
                elif command == "stop_streaming":
                    result = worker.stop_streaming()
                elif command == "shutdown":
                    worker.shutdown()
                    result = {"status": "shutdown"}
                else:
                    raise ValueError(f"unknown command: {command}")
                response = {"id": request.get("id"), "ok": True, "result": result}
            except Exception as exc:
                response = {
                    "id": request.get("id"),
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            print(json.dumps(response), flush=True)
            if request.get("command") == "shutdown":
                return 0
    except KeyboardInterrupt:
        pass
    worker.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
