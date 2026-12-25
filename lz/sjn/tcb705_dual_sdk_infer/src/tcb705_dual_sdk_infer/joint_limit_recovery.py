"""Pure helpers for projecting EEF motion away from joint limits.

The policy, RTC queue, and LocalMotion stages are intentionally outside this
module.  These helpers only shorten one EEF target when its IK solution would
move farther into a configured joint-limit comfort zone.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def joint_limit_projection_scale(
    candidate_rad: list[float] | np.ndarray,
    reference_rad: list[float] | np.ndarray,
    outward_violations: list[dict[str, Any]],
    joint_limits_deg: list[list[float]] | np.ndarray,
    activation_margin_deg: float,
    *,
    cushion: float = 0.95,
) -> tuple[float, dict[str, Any]]:
    """Return the largest conservative target scale that stays in the comfort zone."""

    candidate = np.rad2deg(np.asarray(candidate_rad, dtype=np.float64).reshape(7))
    reference = np.rad2deg(np.asarray(reference_rad, dtype=np.float64).reshape(7))
    limits = np.asarray(joint_limits_deg, dtype=np.float64).reshape(7, 2)
    margin = max(0.0, float(activation_margin_deg))
    cushion_value = float(cushion)
    if not 0.0 < cushion_value <= 1.0:
        raise ValueError("projection cushion must be in (0, 1]")
    if not np.all(np.isfinite(candidate)) or not np.all(np.isfinite(reference)):
        raise ValueError("candidate and reference joints must be finite")

    scales: list[dict[str, Any]] = []
    for violation in outward_violations:
        index = int(violation["joint"]) - 1
        if not 0 <= index < 7:
            raise ValueError(f"invalid one-based joint index: {index + 1}")
        side = str(violation["side"])
        delta = float(candidate[index] - reference[index])
        if side == "upper":
            boundary = float(limits[index, 1] - margin)
            available = boundary - float(reference[index])
            raw_scale = 0.0 if delta <= 0.0 else available / delta
        elif side == "lower":
            boundary = float(limits[index, 0] + margin)
            available = float(reference[index]) - boundary
            raw_scale = 0.0 if delta >= 0.0 else available / (-delta)
        else:
            raise ValueError(f"invalid joint-limit side: {side!r}")
        scales.append(
            {
                "joint": index + 1,
                "side": side,
                "reference_deg": float(reference[index]),
                "candidate_deg": float(candidate[index]),
                "boundary_deg": boundary,
                "raw_scale": float(raw_scale),
            }
        )
    if not scales:
        return 1.0, {"available": False, "reason": "no_outward_violations"}
    raw_scale = min(float(item["raw_scale"]) for item in scales)
    scale = float(np.clip(raw_scale, 0.0, 1.0))
    if scale < 1.0:
        scale *= cushion_value
    return scale, {
        "available": True,
        "activation_margin_deg": margin,
        "cushion": cushion_value,
        "raw_scale": raw_scale,
        "scale": scale,
        "joints": scales,
    }


def interpolate_pose_wxyz(
    current_position_m: list[float] | np.ndarray,
    current_quaternion_wxyz: list[float] | np.ndarray,
    target_position_m: list[float] | np.ndarray,
    target_quaternion_wxyz: list[float] | np.ndarray,
    scale: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Interpolate one pose with shortest-arc quaternion SLERP."""

    value = float(np.clip(scale, 0.0, 1.0))
    current_position = np.asarray(current_position_m, dtype=np.float64).reshape(3)
    target_position = np.asarray(target_position_m, dtype=np.float64).reshape(3)
    current_q = np.asarray(current_quaternion_wxyz, dtype=np.float64).reshape(4)
    target_q = np.asarray(target_quaternion_wxyz, dtype=np.float64).reshape(4)
    current_q /= np.linalg.norm(current_q)
    target_q /= np.linalg.norm(target_q)
    dot = float(np.dot(current_q, target_q))
    if dot < 0.0:
        target_q = -target_q
        dot = -dot
    dot = float(np.clip(dot, -1.0, 1.0))
    if dot > 0.9995:
        quaternion = current_q + value * (target_q - current_q)
        quaternion /= np.linalg.norm(quaternion)
    else:
        angle = float(np.arccos(dot))
        sine = float(np.sin(angle))
        quaternion = (
            np.sin((1.0 - value) * angle) / sine * current_q
            + np.sin(value * angle) / sine * target_q
        )
        quaternion /= np.linalg.norm(quaternion)
    position = current_position + value * (target_position - current_position)
    return position, quaternion
