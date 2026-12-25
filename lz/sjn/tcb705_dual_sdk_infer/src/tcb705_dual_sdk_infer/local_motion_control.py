"""Unified bottom-layer LocalMotion filtering and CuRobo gate contract.

The policy/RTC smoother may produce a reference trajectory, but every arm
point sent to the SDK must still pass this layer.  The layer is deliberately
pure: a caller supplies the CuRobo checker callback, making the filter and its
transactional fail-closed behavior testable without CUDA or robot hardware.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Iterable

import numpy as np


JOINT_INDICES = np.asarray(
    [0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14], dtype=np.int64
)
GRIPPER_INDICES = np.asarray([7, 15], dtype=np.int64)
CollisionChecker = Callable[[list[float]], dict[str, Any]]


@dataclass(frozen=True)
class LocalMotionConfig:
    """Parameters for the causal low-pass plus cubic Hermite control layer."""

    lowpass_alpha: float = 0.90
    spline_horizon_samples: float = 1.5
    require_curobo: bool = True

    def validate(self) -> None:
        if not 0.0 < float(self.lowpass_alpha) <= 1.0:
            raise ValueError("LocalMotion lowpass_alpha must be in (0, 1]")
        if float(self.spline_horizon_samples) < 1.0:
            raise ValueError("LocalMotion spline_horizon_samples must be >= 1")


def _as_action(action: Iterable[float]) -> np.ndarray:
    result = np.asarray(action, dtype=np.float64).reshape(16).copy()
    if not np.all(np.isfinite(result)):
        raise ValueError("LocalMotion requires one finite 16-D action")
    result[GRIPPER_INDICES] = np.clip(result[GRIPPER_INDICES], 0.0, 1.0)
    return result


class LocalMotionController:
    """Stateful and transactional bottom-layer arm motion controller.

    For each incoming reference point:
      1. causally low-pass the 14 arm-joint targets;
      2. evaluate a zero-end-velocity cubic Hermite segment from the last
         accepted command to the filtered target;
      3. ask CuRobo to validate the exact resulting SDK point.

    State is committed only if every point in ``plan_batch`` is accepted.  A
    collision error or rejection therefore cannot partially advance the
    software trajectory and cannot leak an unchecked point to the SDK.
    """

    def __init__(
        self,
        initial_action: Iterable[float],
        config: LocalMotionConfig | None = None,
    ) -> None:
        self.config = config or LocalMotionConfig()
        self.config.validate()
        self.reset(initial_action)

    def reset(self, action: Iterable[float]) -> None:
        initial = _as_action(action)
        self.output_action = initial.copy()
        self.filtered_target = initial.copy()

    @property
    def cubic_gain(self) -> float:
        # Cubic Hermite with zero endpoint derivatives is the smoothstep
        # polynomial h01(u) = 3u^2 - 2u^3.
        u = min(1.0, 1.0 / float(self.config.spline_horizon_samples))
        return float(3.0 * u * u - 2.0 * u * u * u)

    def _next_candidate(
        self,
        target: np.ndarray,
        output: np.ndarray,
        filtered: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        next_filtered = target.copy()
        alpha = float(self.config.lowpass_alpha)
        next_filtered[JOINT_INDICES] = (
            alpha * target[JOINT_INDICES]
            + (1.0 - alpha) * filtered[JOINT_INDICES]
        )
        candidate = target.copy()
        candidate[JOINT_INDICES] = output[JOINT_INDICES] + self.cubic_gain * (
            next_filtered[JOINT_INDICES] - output[JOINT_INDICES]
        )
        # Grippers are mechanically rate-limited and remain on their original
        # model timeline; this interface smooths arm LocalMotion only.
        candidate[GRIPPER_INDICES] = target[GRIPPER_INDICES]
        return candidate, next_filtered

    def plan_batch(
        self,
        targets: Iterable[Iterable[float]],
        collision_checker: CollisionChecker | None,
    ) -> dict[str, Any]:
        target_list = [_as_action(target) for target in targets]
        if not target_list:
            raise ValueError("LocalMotion plan_batch requires at least one target")
        if self.config.require_curobo and collision_checker is None:
            raise RuntimeError("LocalMotion requires a CuRobo checker")

        output = self.output_action.copy()
        filtered = self.filtered_target.copy()
        candidates: list[list[float]] = []
        reports: list[dict[str, Any]] = []
        max_reference_delta_deg = 0.0
        max_output_delta_deg = 0.0

        for index, target in enumerate(target_list):
            candidate, next_filtered = self._next_candidate(target, output, filtered)
            reference_delta = np.rad2deg(
                target[JOINT_INDICES] - output[JOINT_INDICES]
            )
            output_delta = np.rad2deg(
                candidate[JOINT_INDICES] - output[JOINT_INDICES]
            )
            max_reference_delta_deg = max(
                max_reference_delta_deg, float(np.max(np.abs(reference_delta)))
            )
            max_output_delta_deg = max(
                max_output_delta_deg, float(np.max(np.abs(output_delta)))
            )
            if collision_checker is None:
                collision = {
                    "allowed": True,
                    "skipped": True,
                    "reason": "CuRobo explicitly optional",
                }
            else:
                try:
                    collision = collision_checker(candidate.astype(float).tolist())
                except Exception as exc:
                    collision = {
                        "allowed": False,
                        "error": f"{type(exc).__name__}: {exc}",
                    }
            report = {
                "index": index,
                "collision": collision,
                "reference_delta_deg_max": float(np.max(np.abs(reference_delta))),
                "output_delta_deg_max": float(np.max(np.abs(output_delta))),
            }
            reports.append(report)
            if not bool(collision.get("allowed", False)):
                return {
                    "allowed": False,
                    "actions": [],
                    "reports": reports,
                    "blocked_index": index,
                    "telemetry": {
                        "lowpass_alpha": self.config.lowpass_alpha,
                        "spline_horizon_samples": self.config.spline_horizon_samples,
                        "cubic_gain": self.cubic_gain,
                        "transaction_committed": False,
                    },
                }
            candidates.append(candidate.astype(float).tolist())
            output = candidate
            filtered = next_filtered

        self.output_action = output
        self.filtered_target = filtered
        return {
            "allowed": True,
            "actions": candidates,
            "reports": reports,
            "blocked_index": None,
            "telemetry": {
                "lowpass_alpha": self.config.lowpass_alpha,
                "spline_horizon_samples": self.config.spline_horizon_samples,
                "cubic_gain": self.cubic_gain,
                "input_points": len(target_list),
                "output_points": len(candidates),
                "max_reference_delta_deg": max_reference_delta_deg,
                "max_output_delta_deg": max_output_delta_deg,
                "transaction_committed": True,
            },
        }
