#!/usr/bin/env python3
"""Per-arm VR takeover state machine for EEF RTC inference.

The controller only merges EEF targets.  It never opens the robot SDK and it
never sends an arm command; the normal RTC -> CuRobo -> LocalMotion path remains
the sole command path.
"""

from __future__ import annotations

import json
import socket
import threading
import time
from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy.spatial.transform import Rotation


SIDES = ("left", "right")


@dataclass(frozen=True)
class VrSideSnapshot:
    transform: np.ndarray | None
    grip_trigger: float
    fresh: bool
    active: bool
    received_monotonic: float


class _VrSideState:
    def __init__(self) -> None:
        self.transform: np.ndarray | None = None
        self.grip_trigger = 0.0
        self.active = False
        self.received_monotonic = 0.0


class VrUdpListener:
    """Receive the existing XR JSON wire format on one local UDP socket."""

    def __init__(self, host: str, port: int) -> None:
        self._socket = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._socket.setblocking(False)
        self._socket.bind((host, int(port)))
        self._lock = threading.Lock()
        self._states = {side: _VrSideState() for side in SIDES}
        self._last_sequence: int | None = None
        self._running = True
        self._thread = threading.Thread(
            target=self._poll_loop, name="dagger-vr-udp", daemon=True
        )
        self._thread.start()

    def _poll_loop(self) -> None:
        while self._running:
            try:
                packet, _address = self._socket.recvfrom(65535)
            except BlockingIOError:
                time.sleep(0.002)
                continue
            except OSError:
                return
            self._handle_packet(packet)

    def _handle_packet(self, packet: bytes) -> None:
        try:
            payload = json.loads(packet.decode("utf-8"))
        except Exception:
            return
        sequence = payload.get("seq")
        if isinstance(sequence, int):
            if self._last_sequence is not None and sequence <= self._last_sequence:
                return
            self._last_sequence = sequence
        now = time.monotonic()
        with self._lock:
            for side in SIDES:
                pose = payload.get(f"{side}_pose")
                if not isinstance(pose, list) or len(pose) < 9:
                    continue
                pose_array = np.asarray(pose[:7], dtype=np.float64)
                quaternion = pose_array[3:7]
                quaternion_norm = float(np.linalg.norm(quaternion))
                # XR emits an all-zero placeholder while a controller is absent.
                valid = bool(
                    np.all(np.isfinite(pose_array))
                    and quaternion_norm > 1.0e-9
                    and float(np.linalg.norm(pose_array[:3])) > 1.0e-6
                )
                state = self._states[side]
                if valid:
                    transform = np.eye(4, dtype=np.float64)
                    transform[:3, :3] = Rotation.from_quat(
                        quaternion / quaternion_norm
                    ).as_matrix()
                    transform[:3, 3] = pose_array[:3]
                    state.transform = transform
                else:
                    state.transform = None
                state.grip_trigger = float(pose[7])
                state.active = bool(
                    payload.get(f"{side}_active", float(pose[8]) > 0.5)
                )
                state.received_monotonic = now

    def snapshot(self, side: str, stale_sec: float, now: float | None = None) -> VrSideSnapshot:
        current = time.monotonic() if now is None else float(now)
        with self._lock:
            state = self._states[side]
            fresh = bool(
                state.received_monotonic > 0.0
                and current - state.received_monotonic <= float(stale_sec)
            )
            return VrSideSnapshot(
                transform=(
                    state.transform.copy()
                    if fresh and state.transform is not None
                    else None
                ),
                grip_trigger=state.grip_trigger if fresh else 0.0,
                fresh=fresh,
                active=bool(fresh and state.active),
                received_monotonic=(state.received_monotonic if fresh else 0.0),
            )

    def close(self) -> None:
        self._running = False
        try:
            self._socket.close()
        except OSError:
            pass
        self._thread.join(timeout=1.0)


@dataclass(frozen=True)
class DaggerTakeoverConfig:
    stale_sec: float = 0.5
    release_grace_sec: float = 0.25
    translation_scale: float = 0.95
    rotation_scale: float = 0.48
    pose_lowpass_alpha: float = 0.75
    gripper_close_threshold: float = 0.5

    def validate(self) -> None:
        if self.stale_sec <= 0.0:
            raise ValueError("DAgger VR stale timeout must be positive")
        if self.release_grace_sec < 0.0:
            raise ValueError("DAgger release grace must be non-negative")
        if self.translation_scale < 0.0 or self.rotation_scale < 0.0:
            raise ValueError("DAgger VR scales must be non-negative")
        if not 0.0 < self.pose_lowpass_alpha <= 1.0:
            raise ValueError("DAgger pose low-pass alpha must be in (0, 1]")
        if not 0.0 < self.gripper_close_threshold <= 1.0:
            raise ValueError("DAgger gripper threshold must be in (0, 1]")


class _SideTakeover:
    def __init__(self) -> None:
        self.mode = "policy"
        self.release_at: float | None = None
        self.needs_anchor = False
        self.controller_reference_position: np.ndarray | None = None
        self.controller_reference_rotation: Rotation | None = None
        self.eef_reference_position: np.ndarray | None = None
        self.eef_reference_rotation: Rotation | None = None
        self.filtered_controller_position: np.ndarray | None = None
        self.filtered_controller_rotation: Rotation | None = None
        self.last_target: np.ndarray | None = None

    def clear_anchor(self) -> None:
        self.controller_reference_position = None
        self.controller_reference_rotation = None
        self.eef_reference_position = None
        self.eef_reference_rotation = None
        self.filtered_controller_position = None
        self.filtered_controller_rotation = None
        self.last_target = None


class DaggerTakeover:
    """Merge independent left/right VR ownership into a policy EEF action."""

    def __init__(self, listener: Any, config: DaggerTakeoverConfig) -> None:
        config.validate()
        self.listener = listener
        self.config = config
        self._sides = {side: _SideTakeover() for side in SIDES}
        self._snapshots: dict[str, VrSideSnapshot] = {}

    @staticmethod
    def _slice(side: str) -> slice:
        return slice(0, 8) if side == "left" else slice(8, 16)

    def update_modes(self, now: float | None = None) -> dict[str, Any]:
        current = time.monotonic() if now is None else float(now)
        transitions: list[dict[str, str]] = []
        for side in SIDES:
            snapshot = self.listener.snapshot(side, self.config.stale_sec, current)
            self._snapshots[side] = snapshot
            state = self._sides[side]
            previous = state.mode

            if snapshot.fresh and snapshot.active and snapshot.transform is not None:
                if state.mode != "vr":
                    state.mode = "vr"
                    state.release_at = None
                    state.needs_anchor = True
                    state.clear_anchor()
            elif not snapshot.fresh:
                if state.mode in ("vr", "releasing"):
                    state.mode = "hold"
                    state.release_at = None
            else:
                # Only an explicit fresh inactive packet may return a stale HOLD
                # to policy.  A missing UDP stream must never hand control back.
                if state.mode in ("vr", "hold"):
                    state.mode = "releasing"
                    state.release_at = current + self.config.release_grace_sec
                elif state.mode == "releasing" and current >= float(
                    state.release_at if state.release_at is not None else current
                ):
                    state.mode = "policy"
                    state.release_at = None
                    state.needs_anchor = False
                    state.clear_anchor()

            if state.mode != previous:
                transitions.append({"side": side, "from": previous, "to": state.mode})

        return {
            "modes": {side: self._sides[side].mode for side in SIDES},
            "transitions": transitions,
            "queue_flush_required": bool(transitions),
            "human_owned": [
                side for side in SIDES if self._sides[side].mode != "policy"
            ],
        }

    def human_owned(self) -> bool:
        return any(self._sides[side].mode != "policy" for side in SIDES)

    def reset(self) -> None:
        """Drop ownership/anchors at an external recording-gate boundary."""
        self._snapshots.clear()
        for state in self._sides.values():
            state.mode = "policy"
            state.release_at = None
            state.needs_anchor = False
            state.clear_anchor()

    def _filter_controller_pose(
        self, state: _SideTakeover, transform: np.ndarray
    ) -> tuple[np.ndarray, Rotation]:
        position = np.asarray(transform[:3, 3], dtype=np.float64)
        rotation = Rotation.from_matrix(np.asarray(transform[:3, :3], dtype=np.float64))
        alpha = self.config.pose_lowpass_alpha
        if state.filtered_controller_position is None:
            state.filtered_controller_position = position.copy()
            state.filtered_controller_rotation = Rotation.from_matrix(rotation.as_matrix())
            return position, rotation
        filtered_position = (
            (1.0 - alpha) * state.filtered_controller_position + alpha * position
        )
        assert state.filtered_controller_rotation is not None
        delta = (rotation * state.filtered_controller_rotation.inv()).as_rotvec()
        filtered_rotation = (
            Rotation.from_rotvec(alpha * delta) * state.filtered_controller_rotation
        )
        state.filtered_controller_position = filtered_position.copy()
        state.filtered_controller_rotation = Rotation.from_matrix(
            filtered_rotation.as_matrix()
        )
        return filtered_position, filtered_rotation

    def _vr_target(
        self, side: str, reference_eef: np.ndarray, snapshot: VrSideSnapshot
    ) -> np.ndarray:
        state = self._sides[side]
        assert snapshot.transform is not None
        controller_position, controller_rotation = self._filter_controller_pose(
            state, snapshot.transform
        )
        side_reference = np.asarray(reference_eef[self._slice(side)], dtype=np.float64)
        if state.needs_anchor or state.controller_reference_position is None:
            state.controller_reference_position = controller_position.copy()
            state.controller_reference_rotation = Rotation.from_matrix(
                controller_rotation.as_matrix()
            )
            state.eef_reference_position = side_reference[:3].copy()
            state.eef_reference_rotation = Rotation.from_quat(
                side_reference[3:7][[1, 2, 3, 0]]
            )
            state.needs_anchor = False

        assert state.controller_reference_rotation is not None
        assert state.eef_reference_position is not None
        assert state.eef_reference_rotation is not None
        delta_position = (
            controller_position - state.controller_reference_position
        ) * self.config.translation_scale
        delta_rotation = (
            controller_rotation * state.controller_reference_rotation.inv()
        ).as_rotvec() * self.config.rotation_scale
        target_rotation = (
            Rotation.from_rotvec(delta_rotation) * state.eef_reference_rotation
        )
        xyzw = target_rotation.as_quat()
        target = np.empty(8, dtype=np.float64)
        target[:3] = state.eef_reference_position + delta_position
        target[3:7] = xyzw[[3, 0, 1, 2]]
        target[7] = (
            0.0
            if np.isfinite(snapshot.grip_trigger)
            and snapshot.grip_trigger >= self.config.gripper_close_threshold
            else 1.0
        )
        state.last_target = target.copy()
        return target

    def merge(self, policy_action: Any, reference_eef: Any) -> tuple[np.ndarray, dict[str, Any]]:
        merged = np.asarray(policy_action, dtype=np.float64).reshape(16).copy()
        reference = np.asarray(reference_eef, dtype=np.float64).reshape(16)
        sources: dict[str, str] = {}
        for side in SIDES:
            state = self._sides[side]
            snapshot = self._snapshots.get(side)
            target: np.ndarray | None = None
            if (
                state.mode == "vr"
                and snapshot is not None
                and snapshot.active
                and snapshot.transform is not None
            ):
                target = self._vr_target(side, reference, snapshot)
            elif state.mode in ("releasing", "hold"):
                target = (
                    state.last_target.copy()
                    if state.last_target is not None
                    else reference[self._slice(side)].copy()
                )
            if target is not None:
                merged[self._slice(side)] = target
                sources[side] = state.mode
            else:
                sources[side] = "policy"
        return merged, {
            "sources": sources,
            "modes": {side: self._sides[side].mode for side in SIDES},
            "human_owned": [side for side in SIDES if sources[side] != "policy"],
        }

    def close(self) -> None:
        self.listener.close()
