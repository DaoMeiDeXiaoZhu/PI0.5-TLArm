"""Pure trajectory helpers for the isolated smooth EEF inference paths.

This module deliberately has no robot, camera, CUDA, or ROS dependencies so
the timing and continuity rules can be tested without touching hardware.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


JOINT_INDICES = np.asarray([0, 1, 2, 3, 4, 5, 6, 8, 9, 10, 11, 12, 13, 14], dtype=np.int64)
GRIPPER_INDICES = np.asarray([7, 15], dtype=np.int64)


class JointLimitViolation(RuntimeError):
    """Raised when an IK candidate is outside the configured control limits."""

    def __init__(self, report: dict[str, object]) -> None:
        super().__init__("IK target exceeds configured joint limits")
        self.report = report


def evaluate_arm_joint_candidate(
    candidate_rad: list[float] | np.ndarray,
    reference_rad: list[float] | np.ndarray,
    joint_limits_deg: list[list[float]] | np.ndarray,
    *,
    soft_margin_deg: float = 0.0,
    max_candidate_step_deg: float = 0.0,
) -> dict[str, object]:
    """Reject hard-limit, outward soft-limit, and discontinuous IK candidates.

    The soft margin is directional: a candidate already near a limit may move
    back toward the joint centre.  This prevents a guard from trapping an arm
    at the edge while still stopping the outward motion that caused the TCB705
    wrist to twist into its J6 control limit.
    """

    candidate = np.rad2deg(np.asarray(candidate_rad, dtype=np.float64).reshape(7))
    reference = np.rad2deg(np.asarray(reference_rad, dtype=np.float64).reshape(7))
    limits = np.asarray(joint_limits_deg, dtype=np.float64).reshape(7, 2)
    if not np.all(np.isfinite(candidate)) or not np.all(np.isfinite(reference)):
        raise ValueError("expected finite 7-D joint candidate and reference")
    if np.any(limits[:, 0] >= limits[:, 1]):
        raise ValueError("each joint limit must have lower < upper")

    hard: list[dict[str, object]] = []
    soft_outward: list[dict[str, object]] = []
    discontinuities: list[dict[str, object]] = []
    margin = max(0.0, float(soft_margin_deg))
    max_step = max(0.0, float(max_candidate_step_deg))
    epsilon = 1.0e-9

    for index, (value, previous, (lower, upper)) in enumerate(
        zip(candidate, reference, limits, strict=True), start=1
    ):
        common = {
            "joint": index,
            "candidate_deg": float(value),
            "reference_deg": float(previous),
            "lower_deg": float(lower),
            "upper_deg": float(upper),
        }
        if value < lower or value > upper:
            hard.append(common)
        if margin > 0.0:
            if value - lower < margin and value < previous - epsilon:
                soft_outward.append({**common, "side": "lower", "margin_deg": float(value - lower)})
            if upper - value < margin and value > previous + epsilon:
                soft_outward.append({**common, "side": "upper", "margin_deg": float(upper - value)})
        delta = abs(float(value - previous))
        if max_step > 0.0 and delta > max_step + epsilon:
            discontinuities.append({**common, "delta_deg": delta})

    reasons: list[str] = []
    if hard:
        reasons.append("hard_joint_limit")
    if soft_outward:
        reasons.append("outward_soft_joint_limit")
    if discontinuities:
        reasons.append("ik_branch_discontinuity")
    lower_margins = candidate - limits[:, 0]
    upper_margins = limits[:, 1] - candidate
    return {
        "allowed": not reasons,
        "reason": None if not reasons else "+".join(reasons),
        "soft_margin_deg": margin,
        "max_candidate_step_deg": max_step,
        "minimum_limit_margin_deg": float(np.min(np.minimum(lower_margins, upper_margins))),
        "max_candidate_delta_deg": float(np.max(np.abs(candidate - reference))),
        "hard_limit_violations": hard,
        "soft_limit_outward_violations": soft_outward,
        "continuity_violations": discontinuities,
    }


class FractionalStepScheduler:
    """Return an integer output count while preserving a fractional rate ratio.

    For example, 100 Hz / 30 Hz produces the repeating counts 3, 3, 4 rather
    than changing the trajectory duration with the current queue depth.
    """

    def __init__(self, output_hz: float, input_hz: float) -> None:
        if output_hz <= 0.0 or input_hz <= 0.0:
            raise ValueError("output_hz and input_hz must be positive")
        if output_hz < input_hz:
            raise ValueError("output_hz must be greater than or equal to input_hz")
        self.ratio = float(output_hz) / float(input_hz)
        self.accumulator = 0.0

    def next_count(self) -> int:
        self.accumulator += self.ratio
        count = max(1, int(np.floor(self.accumulator + 1.0e-12)))
        self.accumulator -= count
        return count


class BoundedCatchupClock:
    """Fixed-rate deadlines with bounded catch-up after a long stall."""

    def __init__(
        self,
        frequency_hz: float,
        start_time: float,
        *,
        max_catchup_periods: float = 2.0,
    ) -> None:
        if frequency_hz <= 0.0 or max_catchup_periods <= 0.0:
            raise ValueError("frequency_hz and max_catchup_periods must be positive")
        self.period = 1.0 / float(frequency_hz)
        self.max_catchup_sec = float(max_catchup_periods) * self.period
        self.next_time = float(start_time)

    def reset(self, now: float) -> None:
        self.next_time = float(now)

    def next_deadline(self, now: float, *, execution_active: bool) -> tuple[float, bool]:
        now = float(now)
        resynced = False
        if execution_active and self.next_time < now - self.max_catchup_sec:
            # Make the next deadline immediate, not one extra period away.
            self.next_time = now - self.period
            resynced = True
        self.next_time += self.period
        return self.next_time, resynced


def _as_action(action: list[float] | np.ndarray) -> np.ndarray:
    result = np.asarray(action, dtype=np.float64).reshape(16).copy()
    if not np.all(np.isfinite(result)):
        raise ValueError("expected one finite 16-D action")
    result[GRIPPER_INDICES] = np.clip(result[GRIPPER_INDICES], 0.0, 1.0)
    return result


def limit_joint_action_from_reference(
    action: list[float] | np.ndarray,
    reference: list[float] | np.ndarray,
    max_step_deg: float,
    joint_limits_deg: list[list[float]] | np.ndarray,
) -> tuple[np.ndarray, dict[str, object]]:
    """Limit a joint target from the previous *planned* command, not feedback.

    Hardware feedback remains a tracking/safety observation.  Using it as the
    next command reference while future points are still queued can make the
    command stream jump backward.
    """

    target = _as_action(action)
    previous = _as_action(reference)
    limits = np.asarray(joint_limits_deg, dtype=np.float64).reshape(7, 2)
    target_deg = np.rad2deg(target[JOINT_INDICES]).reshape(2, 7)
    previous_deg = np.rad2deg(previous[JOINT_INDICES]).reshape(2, 7)
    hard_reports = [
        evaluate_arm_joint_candidate(target_deg_side, previous_deg_side, limits)
        for target_deg_side, previous_deg_side in zip(
            np.deg2rad(target_deg), np.deg2rad(previous_deg), strict=True
        )
    ]
    if not all(bool(report["allowed"]) for report in hard_reports):
        raise JointLimitViolation({"allowed": False, "arms": hard_reports})
    step = max(0.0, float(max_step_deg))
    safe_deg = target_deg.copy()
    if step > 0.0:
        safe_deg = previous_deg + np.clip(target_deg - previous_deg, -step, step)
    safe_deg = np.clip(safe_deg, limits[None, :, 0], limits[None, :, 1])
    safe = target.copy()
    safe[JOINT_INDICES] = np.deg2rad(safe_deg.reshape(-1))
    abs_delta = np.abs(safe_deg - previous_deg)
    return safe, {
        "max_requested_step_deg": float(np.max(np.abs(target_deg - previous_deg))),
        "max_safe_step_deg": float(np.max(abs_delta)),
        "clamped_joint_count": int(np.count_nonzero(np.abs(target_deg - previous_deg) > step + 1.0e-9))
        if step > 0.0
        else 0,
    }


def _normalize_wxyz(quaternion: np.ndarray) -> np.ndarray:
    quaternion = np.asarray(quaternion, dtype=np.float64).reshape(4)
    norm = float(np.linalg.norm(quaternion))
    if not np.isfinite(norm) or norm <= 1.0e-8:
        raise ValueError("invalid quaternion")
    return quaternion / norm


def _nlerp_wxyz(old: np.ndarray, new: np.ndarray, new_weight: float) -> np.ndarray:
    old_q = _normalize_wxyz(old)
    new_q = _normalize_wxyz(new)
    if float(np.dot(old_q, new_q)) < 0.0:
        new_q = -new_q
    return _normalize_wxyz((1.0 - new_weight) * old_q + new_weight * new_q)


def blend_action_chunks(
    old_actions: np.ndarray,
    new_actions: np.ndarray,
    blend_steps: int,
    *,
    eef_contract: bool,
    smooth_weights: bool = False,
) -> np.ndarray:
    """Blend predictions for matching future timesteps.

    This is the local, model-independent alternative to RTC guidance.  For EEF
    actions, quaternion hemispheres are aligned before normalized blending.
    """

    old = np.asarray(old_actions, dtype=np.float64)
    new = np.asarray(new_actions, dtype=np.float64)
    if old.ndim != 2 or new.ndim != 2 or old.shape[1] != new.shape[1]:
        raise ValueError(f"chunk shape mismatch: old={old.shape}, new={new.shape}")
    result = new.copy()
    count = min(max(0, int(blend_steps)), len(old), len(new))
    if count == 0:
        return result
    new_weights = np.linspace(0.0, 1.0, count, dtype=np.float64)
    if smooth_weights:
        # Cubic smoothstep has zero slope at both ends.  The first executable
        # points therefore retain the old chunk's incoming velocity instead of
        # immediately turning toward a newly sampled trajectory, while the end
        # also reaches the new chunk without a blend-weight velocity kink.
        new_weights = new_weights * new_weights * (3.0 - 2.0 * new_weights)
    for index, new_weight in enumerate(new_weights):
        result[index] = (1.0 - new_weight) * old[index] + new_weight * new[index]
        if eef_contract:
            for start in (0, 8):
                result[index, start + 3 : start + 7] = _nlerp_wxyz(
                    old[index, start + 3 : start + 7],
                    new[index, start + 3 : start + 7],
                    float(new_weight),
                )
            result[index, GRIPPER_INDICES] = np.clip(result[index, GRIPPER_INDICES], 0.0, 1.0)
    return result


@dataclass(frozen=True)
class ResamplerLimits:
    max_velocity_deg_s: float = 45.0
    max_acceleration_deg_s2: float = 300.0
    max_jerk_deg_s3: float = 3000.0
    response_hz: float = 3.5

    def validate(self) -> None:
        if min(
            self.max_velocity_deg_s,
            self.max_acceleration_deg_s2,
            self.max_jerk_deg_s3,
            self.response_hz,
        ) <= 0.0:
            raise ValueError("all resampler limits must be positive")


class CausalJointResampler:
    """Convert model-rate joint targets into a continuous fixed-rate stream.

    Modes:
      - ``linear``: rate-correct 3/3/4 style linear interpolation.
      - ``lowpass``: causal target low-pass followed by linear interpolation.
      - ``jerk``: causal target low-pass plus a jerk-limited critically damped
        second-order tracker.  This gives the strongest visual smoothing.
    """

    def __init__(
        self,
        initial_action: list[float] | np.ndarray,
        *,
        output_hz: float,
        input_hz: float,
        mode: str,
        target_alpha: float,
        limits: ResamplerLimits,
    ) -> None:
        if mode not in {"linear", "lowpass", "jerk"}:
            raise ValueError(f"unknown trajectory mode: {mode}")
        if not 0.0 < target_alpha <= 1.0:
            raise ValueError("target_alpha must be in (0, 1]")
        limits.validate()
        self.output_hz = float(output_hz)
        self.input_hz = float(input_hz)
        self.dt = 1.0 / self.output_hz
        self.mode = mode
        self.target_alpha = float(target_alpha)
        self.limits = limits
        self.scheduler = FractionalStepScheduler(self.output_hz, self.input_hz)
        self.reset(initial_action)

    def reset(self, action: list[float] | np.ndarray) -> None:
        initial = _as_action(action)
        self.output_action = initial.copy()
        self.filtered_target = initial.copy()
        self.position_deg = np.rad2deg(initial[JOINT_INDICES])
        self.velocity_deg_s = np.zeros(14, dtype=np.float64)
        self.acceleration_deg_s2 = np.zeros(14, dtype=np.float64)

    def _filter_target(self, target: np.ndarray) -> np.ndarray:
        if self.mode == "linear":
            self.filtered_target = target.copy()
            return target
        filtered = target.copy()
        filtered[JOINT_INDICES] = (
            self.target_alpha * target[JOINT_INDICES]
            + (1.0 - self.target_alpha) * self.filtered_target[JOINT_INDICES]
        )
        # Gripper motion is already mechanically slow; retain its model timing.
        filtered[GRIPPER_INDICES] = target[GRIPPER_INDICES]
        self.filtered_target = filtered.copy()
        return filtered

    def _stoppable_acceleration_limit(self, remaining_velocity: np.ndarray) -> np.ndarray:
        """Largest acceleration whose jerk-limited braking stays under vmax.

        A direct velocity clip creates a discontinuous acceleration at the
        speed limit.  This short look-ahead starts reducing acceleration early
        enough that the commanded finite differences remain jerk bounded.
        """
        remaining = np.maximum(0.0, np.asarray(remaining_velocity, dtype=np.float64))
        low = np.zeros_like(remaining)
        high = np.full_like(remaining, self.limits.max_acceleration_deg_s2)
        jerk_step = self.limits.max_jerk_deg_s3 * self.dt
        for _ in range(24):
            candidate = (low + high) * 0.5
            braking_velocity = np.zeros_like(candidate)
            acceleration = candidate.copy()
            # max_acceleration / jerk_step is small (10 ticks with defaults).
            while np.any(acceleration > 1.0e-12):
                braking_velocity += acceleration * self.dt
                acceleration = np.maximum(0.0, acceleration - jerk_step)
            fits = braking_velocity <= remaining
            low = np.where(fits, candidate, low)
            high = np.where(fits, high, candidate)
        return low

    def resample(self, target_action: list[float] | np.ndarray) -> list[list[float]]:
        target = self._filter_target(_as_action(target_action))
        count = self.scheduler.next_count()
        if self.mode in {"linear", "lowpass"}:
            start = self.output_action.copy()
            points = [
                (start * (1.0 - alpha) + target * alpha)
                for alpha in np.linspace(1.0 / count, 1.0, count, dtype=np.float64)
            ]
            for point in points:
                point[GRIPPER_INDICES] = np.clip(point[GRIPPER_INDICES], 0.0, 1.0)
            self.output_action = points[-1].copy()
            self.position_deg = np.rad2deg(self.output_action[JOINT_INDICES])
            if len(points) >= 2:
                self.velocity_deg_s = np.rad2deg(
                    points[-1][JOINT_INDICES] - points[-2][JOINT_INDICES]
                ) / self.dt
            return [point.tolist() for point in points]

        target_deg = np.rad2deg(target[JOINT_INDICES])
        start_grippers = self.output_action[GRIPPER_INDICES].copy()
        omega = 2.0 * np.pi * self.limits.response_hz
        points: list[list[float]] = []
        for tick in range(1, count + 1):
            error_deg = target_deg - self.position_deg
            desired_acceleration = omega * omega * error_deg - 2.0 * omega * self.velocity_deg_s
            desired_acceleration = np.clip(
                desired_acceleration,
                -self.limits.max_acceleration_deg_s2,
                self.limits.max_acceleration_deg_s2,
            )
            max_acceleration_change = self.limits.max_jerk_deg_s3 * self.dt
            positive_limit = self._stoppable_acceleration_limit(
                self.limits.max_velocity_deg_s - self.velocity_deg_s
            )
            negative_limit = self._stoppable_acceleration_limit(
                self.limits.max_velocity_deg_s + self.velocity_deg_s
            )
            desired_acceleration = np.clip(
                desired_acceleration,
                -negative_limit,
                positive_limit,
            )
            self.acceleration_deg_s2 += np.clip(
                desired_acceleration - self.acceleration_deg_s2,
                -max_acceleration_change,
                max_acceleration_change,
            )
            # The envelope should already be reachable by the jerk step; this
            # final clamp only removes floating-point overshoot at the boundary.
            self.acceleration_deg_s2 = np.clip(
                self.acceleration_deg_s2,
                -negative_limit,
                positive_limit,
            )
            self.velocity_deg_s += self.acceleration_deg_s2 * self.dt
            self.position_deg += self.velocity_deg_s * self.dt
            point = self.output_action.copy()
            point[JOINT_INDICES] = np.deg2rad(self.position_deg)
            fraction = tick / count
            point[GRIPPER_INDICES] = (
                start_grippers * (1.0 - fraction) + target[GRIPPER_INDICES] * fraction
            )
            points.append(point.tolist())
        self.output_action = np.asarray(points[-1], dtype=np.float64)
        return points

    def telemetry(self) -> dict[str, float | int | str]:
        return {
            "mode": self.mode,
            "max_abs_velocity_deg_s": float(np.max(np.abs(self.velocity_deg_s))),
            "max_abs_acceleration_deg_s2": float(np.max(np.abs(self.acceleration_deg_s2))),
        }
